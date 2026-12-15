"""Hierarchical aggregation: vehicles -> RSU -> edge server -> cloud.

Topology
--------
* **RSUNode** - road-side unit. Relays vehicle uploads to its edge server and,
  when secure aggregation is enabled, runs the Bonawitz-style masking protocol
  for the vehicles in its coverage so that the edge only ever receives the
  *sum* of the RSU group's (pre-weighted) updates.
* **EdgeServer** - one per spatial region (cluster of RSUs). Scores every
  participant's update (model quality against the cloud's root reference),
  updates the trust module, computes aggregation weights
  ``w_i = a*T_i + b*E_i + g*D_i`` (or a robust rule) and produces the regional
  model. With ``fl.edge_rounds > 1`` the edge iterates several times before the
  cloud is involved.
* **CloudServer** - holds the global model, a small clean *root dataset* used to
  compute the trust reference update (FLTrust-style), the server-side FL
  algorithm (FedAvg/FedProx/FedNova/FedDyn/SCAFFOLD state) and the test set.

Secure aggregation vs. trust (design decision)
----------------------------------------------
Secure aggregation hides individual updates from the edge, but the trust module
needs a per-vehicle *model quality* score and robust weighting needs norms.
TrustFed-IoV resolves this with a **two-phase, sketch-based protocol**:

1. *Phase 1 (sketch)*: every participant uploads a low-dimensional
   Johnson-Lindenstrauss sketch ``S @ delta_i`` (``k = 128`` coordinates, ``S`` a
   public Gaussian matrix derived from the round seed). Cosine similarity and
   norms are approximately preserved by the projection, so the edge computes
   ``model_quality`` against ``S @ delta_ref`` and a norm bound from the
   sketches only - it never sees the full update.
2. The edge updates trust, computes the weights ``w_i`` and a norm-bounding
   factor ``s_i`` and sends them back to each vehicle.
3. *Phase 2 (masked upload)*: each vehicle uploads ``mask(w_i * s_i * delta_i)``
   to its RSU. The RSU group's masks cancel in the sum; masks of vehicles that
   drop out between the phases are removed with the Shamir shares
   (``SecureAggregator.unmask_sum``) and the edge renormalises by the surviving
   weight mass.

Assumption: vehicles compute the sketch from the same update they mask (sketch
consistency). Enforcing it cryptographically (commitments / ZK proofs) is out of
scope; the simulation honours it. Coordinate-wise robust rules (median,
trimmed mean) cannot run on masked data, so under secure aggregation they fall
back to sample-weighted averaging (with a warning); Krum is run on the sketches.
Masked vectors are dense field elements, so phase-2 uploads are charged at
32 bit/coordinate regardless of the compression setting.

Every masking group has at least ``MIN_SECURE_GROUP`` (3) members and is only
unmasked if at least that many survive phase 2, so the edge never learns a
single vehicle's update from a group sum. Groups that would be smaller are
merged; if the edge accepted fewer than three vehicles in total, the round is
skipped for that region.

Differential privacy with secure aggregation (distributed DP)
------------------------------------------------------------
With ``privacy.dp`` the weights become a binary trust *gate* (uniform weights
over the accepted vehicles) and the norm-bounding factor is 1 (DP clipping
already bounds every update). Each vehicle adds Gaussian noise with standard
deviation ``sigma * C / sqrt(MIN_SECURE_GROUP)``, so every group sum the edge can
observe (>= MIN_SECURE_GROUP survivors) carries noise of at least ``sigma * C``
for a sensitivity of ``C``: the released sums satisfy the Gaussian mechanism
with multiplier ``sigma`` for every participant. Without secure aggregation each
vehicle adds the full ``sigma * C`` (local DP), so the guarantee also holds for
robust rules that inspect individual updates.

Algorithm-specific statistics
-----------------------------
* FedNova: each vehicle's update is normalised by its effective local steps
  ``a_i`` *before* the regional sum, ``delta_e = A_e * sum_i w_i delta_i / a_i``
  with ``A_e = sum_i w_i a_i``, so the cloud's FedNova rule over edges equals the
  flat client-level rule for sample weights.
* FedDyn: the edge reports ``delta_sum`` (sum of the accepted vehicles' deltas)
  so the server state follows ``h -= alpha / N * sum_{i in P} delta_i``. Under
  secure aggregation individual deltas are hidden and ``delta_sum`` is
  approximated by ``|P_e| * delta_e`` (exact for uniform weights, i.e. with DP).
* SCAFFOLD: control-variate deltas of accepted vehicles are summed and scaled so
  that ``c += (1/N) * sum_i c_delta_i``. They are sent in plaintext, so SCAFFOLD
  is not covered by the DP / secure-aggregation guarantees (a warning is logged).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from trustfed.config import Config
from trustfed.types import ClientUpdate, TxResult
from trustfed.utils import get_logger

SKETCH_DIM = 128
MIN_SECURE_GROUP = 3
COHORT_FRACTION = 0.5
WEIGHTED_METHODS = ("fedavg", "trust_weighted")

log = get_logger("trustfed.hierarchy")


# --------------------------------------------------------------------------- data
@dataclass
class Contribution:
    """A vehicle's update as it arrives at the edge layer."""

    vid: int
    rsu_id: int
    update: ClientUpdate  # delta = reconstructed (decompressed) update
    energy: float  # energy score E_i in [0, 1]
    data_quality: float  # reported data quality D_i in [0, 1]
    stability: float  # predicted mobility stability in [0, 1]
    malicious: bool = False


@dataclass
class EdgeResult:
    """Outcome of one edge aggregation."""

    edge_id: int
    delta: torch.Tensor | None  # aggregated regional delta (None if nothing received)
    num_samples: int = 0
    num_steps: float = 1.0
    extra: dict = field(default_factory=dict)
    weights: dict[int, float] = field(default_factory=dict)  # effective weights per vid
    quality: dict[int, float] = field(default_factory=dict)
    received: list[int] = field(default_factory=list)  # vids whose update made it into the sum
    # individual (norm-bounded) updates + weights, only when the edge can see them
    updates: list[ClientUpdate] | None = None
    update_weights: np.ndarray | None = None


Uplink = Callable[[int, int], TxResult]


def sketch_matrix(dim: int, k: int, seed: int) -> torch.Tensor:
    """Public JL projection ``(k, dim)`` with N(0, 1/k) entries."""
    g = torch.Generator().manual_seed(int(seed) % (2**63 - 1))
    return torch.randn(k, dim, generator=g) / math.sqrt(k)


def cohort_normalised(
    quality: np.ndarray, min_cohort: int = 3, anchor: float | None = None
) -> tuple[np.ndarray, float | None]:
    """Quality relative to the median of the cohort, clipped to [0, 1].

    With non-IID vehicles even honest updates only have a moderate cosine to the
    root reference (typically 0.1-0.6), so the absolute FLTrust score would
    slowly erode honest trust. Dividing by the cohort median maps a typical
    honest update to ~1 while updates the reference rejects (score 0: sign
    flipping, noise) stay at 0. Robust as long as fewer than half of a cohort
    is malicious.

    Small cohorts cannot estimate the median reliably, so they reuse ``anchor``,
    the anchor of the last sufficiently large cohort (if any). Returns the
    normalised scores and the anchor that should be remembered.
    """
    q = np.asarray(quality, dtype=float)
    pos = q[q > 1e-6]
    if len(q) >= min_cohort and len(pos) >= min_cohort:
        anchor = COHORT_FRACTION * float(np.median(pos))
    if anchor is None or anchor <= 0:
        return np.clip(q, 0.0, 1.0), anchor
    return np.clip(q / anchor, 0.0, 1.0), anchor


# --------------------------------------------------------------------------- RSU
class RSUNode:
    """Road-side unit: relay + per-group secure aggregation."""

    def __init__(self, rsu_id: int, edge_id: int):
        self.rsu_id = rsu_id
        self.edge_id = edge_id

    def secure_sum(
        self,
        vids: list[int],
        vectors: dict[int, torch.Tensor],
        uplink: Uplink,
        threshold_frac: float,
        seed: int,
    ) -> tuple[torch.Tensor | None, list[int], list[TxResult], list[int]]:
        """Run masking for ``vids``.

        Returns ``(sum of survivors, survivors, tx results, failed vids)``.
        ``vectors[vid]`` must already be pre-weighted. Vehicles whose masked
        upload fails are treated as dropouts and their masks are removed via the
        Shamir shares. If fewer than ``max(threshold, MIN_SECURE_GROUP)`` survive,
        the group's sum is not released and ``None`` is returned. Masking runs in
        float64 so that the masks cancel to float32 precision.
        """
        from trustfed.security.privacy import SecureAggregator

        dim = next(iter(vectors.values())).numel()
        t = max(MIN_SECURE_GROUP, math.ceil(threshold_frac * len(vids)))
        agg = SecureAggregator(list(vids), dim, t, seed)
        masked: dict[int, torch.Tensor] = {}
        dropped: list[int] = []
        txs: list[TxResult] = []
        for vid in vids:
            m = agg.mask(vid, vectors[vid].to(torch.float64))
            tx = uplink(vid, 4 * dim)
            txs.append(tx)
            if tx.success:
                masked[vid] = m
            else:
                dropped.append(vid)
        if len(masked) < t or not masked:
            return None, [], txs, dropped
        total = agg.unmask_sum(masked, dropped).to(torch.float32)
        return total, list(masked.keys()), txs, dropped


# --------------------------------------------------------------------------- edge
class EdgeServer:
    """Regional aggregator: trust evaluation + weighted / robust aggregation."""

    def __init__(self, edge_id: int, cfg: Config, trust, rsus: dict[int, RSUNode], c_scale: float = 1.0):
        self.edge_id = edge_id
        self.c_scale = c_scale
        self.cfg = cfg
        self.trust = trust
        self.quality_anchor: float | None = None
        self.rsus = rsus  # rsu_id -> RSUNode belonging to this edge (others created lazily)

    # ............................................................ helpers
    def _rsu(self, rsu_id: int) -> RSUNode:
        if rsu_id not in self.rsus:
            self.rsus[rsu_id] = RSUNode(rsu_id, self.edge_id)
        return self.rsus[rsu_id]

    def _weights(
        self, contribs: list[Contribution], quality: np.ndarray, secure: bool
    ) -> tuple[np.ndarray, str]:
        """Return normalised weights for a weight-based method and the method actually used."""
        from trustfed.security.aggregation import trust_weights

        sec = self.cfg.security
        n = np.array([c.update.num_samples for c in contribs], dtype=float)
        method = sec.aggregation
        if method not in WEIGHTED_METHODS:  # only reached under secure agg
            log.warning("aggregation=%s needs plaintext updates; using fedavg under secure_agg", method)
            method = "fedavg"
        if method == "fedavg":
            w = n / max(n.sum(), 1e-12)
            return w, method
        T = np.array([self.trust.score(c.vid) for c in contribs], dtype=float)
        E = np.array([c.energy for c in contribs], dtype=float)
        D = np.array([c.data_quality for c in contribs], dtype=float)
        w = np.asarray(
            trust_weights(T, E, D, sec.alpha, sec.beta, sec.gamma, threshold=sec.trust_threshold), dtype=float
        )
        # FLTrust-style gate: updates pointing away from the root reference get no weight
        w = w * (quality > 1e-3)
        if w.sum() <= 0:  # nothing trustworthy -> the region keeps its current model
            return np.zeros(len(contribs)), method
        if secure and self.cfg.privacy.dp:
            w = (w > 0).astype(float)  # distributed DP: trust acts as a binary gate
        return w / w.sum(), method

    def _combine(self, deltas: torch.Tensor, w: np.ndarray, contribs: list[Contribution]) -> torch.Tensor:
        """Weighted regional sum; FedNova normalises each delta by its ``a_i`` first."""
        wt = torch.as_tensor(w, dtype=torch.float32)
        if self.cfg.fl.algorithm != "fednova":
            return (wt[:, None] * deltas).sum(0)
        a = torch.tensor(
            [float(c.update.extra.get("a", c.update.num_steps)) for c in contribs], dtype=torch.float32
        ).clamp_min(1e-12)
        a_eff = float((wt * a).sum() / wt.sum().clamp_min(1e-12))
        return a_eff * (wt[:, None] * deltas / a[:, None]).sum(0)

    # ............................................................ main entry
    def aggregate(
        self,
        contribs: list[Contribution],
        dropped: list[int],
        reference: torch.Tensor,
        participation: np.ndarray,
        forwarding: Callable[[int], float],
        reliability: Callable[[int], float],
        round_idx: int,
        uplink: Uplink | None = None,
        tx_log: list[TxResult] | None = None,
    ) -> EdgeResult:
        """Aggregate the updates received by this edge.

        Parameters
        ----------
        contribs:
            Contributions whose first upload succeeded (full update without
            secure aggregation, sketch with it).
        dropped:
            Selected vehicles of this edge whose upload failed (penalised).
        reference:
            Root-dataset reference delta from the cloud.
        participation:
            (V,) participation ratio of every vehicle.
        uplink:
            Phase-2 transfer function, required when ``privacy.secure_agg``.
        """
        from trustfed.security.trust import model_quality

        cfg = self.cfg
        secure = cfg.privacy.secure_agg
        for vid in dropped:
            self.trust.penalise(vid, 0.05)
        res = EdgeResult(edge_id=self.edge_id, delta=None)
        # malformed (non-finite) updates are rejected outright and count as useless
        bad = [c for c in contribs if not torch.isfinite(c.update.delta).all()]
        for c in bad:
            self.trust.update(
                c.vid, forwarding=None, model_quality=0.0, reliability=None, mobility=None, participation=None
            )
        contribs = [c for c in contribs if torch.isfinite(c.update.delta).all()]
        if not contribs:
            return res

        deltas = torch.stack([c.update.delta.float() for c in contribs])
        dim = deltas.shape[1]
        if secure:
            S = sketch_matrix(dim, min(SKETCH_DIM, dim), cfg.seed * 7919 + round_idx * 31 + self.edge_id)
            view = deltas @ S.T  # (n, k) - the only thing the edge sees
            ref_view = S @ reference.float()
        else:
            view, ref_view = deltas, reference.float()
        quality = np.asarray(model_quality(view, ref_view), dtype=float)
        trust_quality, self.quality_anchor = cohort_normalised(quality, anchor=self.quality_anchor)

        # ---- trust update for every participant
        for c, q in zip(contribs, trust_quality):
            self.trust.update(
                c.vid,
                forwarding=float(np.clip(forwarding(c.vid), 0, 1)),
                model_quality=float(np.clip(q, 0, 1)),
                reliability=float(np.clip(reliability(c.vid), 0, 1)),
                mobility=float(np.clip(c.stability, 0, 1)),
                participation=float(np.clip(participation[c.vid], 0, 1)),
            )
        res.quality = {c.vid: float(q) for c, q in zip(contribs, quality)}

        # ---- norm bounding (median norm of the received updates / sketches)
        norms = view.norm(dim=1).numpy()
        bound = float(np.median(norms)) if len(norms) else 0.0
        scale = np.where(norms > bound, bound / np.maximum(norms, 1e-12), 1.0)

        method = cfg.security.aggregation
        n = np.array([c.update.num_samples for c in contribs], dtype=float)
        steps = np.array([c.update.num_steps for c in contribs], dtype=float)

        if not secure:
            if method in WEIGHTED_METHODS:
                w, _ = self._weights(contribs, quality, secure=False)
                if w.sum() <= 0:
                    return res
                if method == "trust_weighted":
                    bounded = deltas * torch.as_tensor(scale, dtype=torch.float32)[:, None]
                else:
                    bounded = deltas
                agg = self._combine(bounded, w, contribs)
                res.updates = []
                for c, b in zip(contribs, bounded):
                    u = c.update
                    res.updates.append(
                        ClientUpdate(
                            u.vid,
                            b.clone(),
                            u.num_samples,
                            u.train_loss,
                            u.num_steps,
                            u.extra,
                            u.upload_bytes,
                            u.malicious,
                        )
                    )
                res.update_weights = w
            else:
                from trustfed.security.aggregation import robust_aggregate

                agg, w = robust_aggregate(method, deltas, n, None, cfg.security)
                w = np.asarray(w, dtype=float)
                if w.sum() > 0:
                    w = w / w.sum()
            res.delta = agg
            res.received = [c.vid for c in contribs]
            surv_w = w
            surv = contribs
        else:
            if method == "krum":
                from trustfed.security.aggregation import krum

                f = int(np.floor(cfg.security.trim_ratio * len(contribs)))
                _, chosen = krum(view, f, multi=max(1, len(contribs) - f))
                w = np.zeros(len(contribs))
                w[np.asarray(chosen, dtype=int)] = 1.0
                w /= max(w.sum(), 1e-12)
                scale = np.ones(len(contribs))
            else:
                w, used = self._weights(contribs, quality, secure=True)
                if w.sum() <= 0:
                    return res
                if used != "trust_weighted" or cfg.privacy.dp:
                    scale = np.ones(len(contribs))
            # phase 2: each vehicle uploads mask(w_i * s_i * delta_i) to its RSU
            groups: dict[int, list[int]] = {}
            idx = {c.vid: i for i, c in enumerate(contribs)}
            for c in contribs:
                if w[idx[c.vid]] > 0:
                    groups.setdefault(c.rsu_id, []).append(c.vid)
            # tiny RSU groups would leak their member's update -> merge into one edge-level group
            merged: dict[int, list[int]] = {}
            small: list[int] = []
            for rid, vids in groups.items():
                if len(vids) >= MIN_SECURE_GROUP:
                    merged[rid] = vids
                else:
                    small.extend(vids)
            if small:
                if len(small) >= MIN_SECURE_GROUP:
                    merged[-1] = small
                elif merged:  # too few stragglers for their own group: join the smallest group
                    target = min(merged, key=lambda k: len(merged[k]))
                    merged[target] = merged[target] + small
                else:  # fewer than MIN_SECURE_GROUP accepted vehicles: nothing can be released
                    return res
            nova = cfg.fl.algorithm == "fednova"
            a_all = np.array([float(c.update.extra.get("a", c.update.num_steps)) for c in contribs])
            total = torch.zeros(dim)
            survivors: list[int] = []
            for rid, vids in merged.items():
                vecs = {
                    v: deltas[idx[v]]
                    * float(w[idx[v]] * scale[idx[v]] / (max(a_all[idx[v]], 1e-12) if nova else 1.0))
                    for v in vids
                }
                rsu = self._rsu(rid)
                seed = cfg.seed * 100003 + round_idx * 1009 + self.edge_id * 101 + rid + 1
                s, ok, txs, failed = rsu.secure_sum(vids, vecs, uplink, cfg.privacy.shamir_threshold, seed)
                if tx_log is not None:
                    tx_log.extend(txs)
                for vid in failed:  # only the vehicle whose own upload failed is penalised
                    self.trust.penalise(vid, 0.05)
                if s is not None:
                    total += s
                    survivors.extend(ok)
            if not survivors:
                return res
            mass = float(sum(w[idx[v]] for v in survivors))
            res.delta = total / max(mass, 1e-12)
            if nova:
                res.delta = res.delta * float(sum(w[idx[v]] * a_all[idx[v]] for v in survivors) / mass)
            res.received = survivors
            surv = [contribs[idx[v]] for v in survivors]
            surv_w = np.array([w[idx[v]] for v in survivors]) / max(mass, 1e-12)

        res.weights = {c.vid: float(x) for c, x in zip(surv, surv_w)}
        # statistics only over *accepted* updates (weight > 0): rejected attackers and
        # over-claiming free riders must not inflate the region's cloud weight or
        # leak into the FedDyn / SCAFFOLD server state
        acc = [(c, float(x)) for c, x in zip(surv, surv_w) if x > 0]
        if not acc:
            res.delta = None
            return res
        acc_c = [c for c, _ in acc]
        acc_w = np.array([x for _, x in acc])
        sidx = [contribs.index(c) for c in acc_c]
        res.num_samples = int(n[sidx].sum())
        res.num_steps = float(np.average(steps[sidx], weights=acc_w))
        # FedNova: effective local steps of the regional update, A_e = sum_i w_i a_i
        a = np.array([float(c.update.extra.get("a", c.update.num_steps)) for c in acc_c])
        res.extra["a"] = float(np.average(a, weights=acc_w))
        # FedDyn: sum of the accepted deltas (approximated under secure aggregation)
        if secure:
            res.extra["delta_sum"] = res.delta * float(len(acc_c))
        else:
            res.extra["delta_sum"] = torch.stack([c.update.delta.float() for c in acc_c]).sum(0)
        res.extra["n_accepted"] = len(acc_c)
        # SCAFFOLD: the server does c += (1/N_agg) * sum(c_delta) over the updates it
        # receives. Scaling the region's *sum* of control deltas by N_agg / V (N_agg =
        # aggregation points known to the server) makes this equal to the exact
        # client-level rule c += (1/V) * sum_i c_delta_i.
        cds = [c.update.extra["c_delta"] for c in acc_c if "c_delta" in c.update.extra]
        if cds:
            res.extra["c_delta"] = torch.stack(cds).sum(0) * self.c_scale
        return res


# --------------------------------------------------------------------------- cloud
class CloudServer:
    """Global model owner: root reference, server algorithm and evaluation."""

    def __init__(self, cfg: Config, model: nn.Module, algorithm, trainer, root_X, root_y):
        self.cfg = cfg
        self.model = model
        self.algorithm = algorithm
        self.trainer = trainer
        self.root_X = root_X
        self.root_y = root_y
        self.root_state: dict = {}
        self._ref_cache: dict[int, torch.Tensor] = {}

    def reference(self, start_vec: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """Reference update obtained by training on the clean root dataset from ``start_vec``."""
        key = hash(start_vec.numpy().tobytes())
        if key not in self._ref_cache:
            upd = self.trainer.train(
                self.model, start_vec, self.root_X, self.root_y, self.root_state, self.algorithm.state, rng
            )
            self._ref_cache = {key: upd.delta.detach().float()}
        return self._ref_cache[key]

    def aggregate(self, global_vec: torch.Tensor, edge_results: list[EdgeResult], flat: bool) -> torch.Tensor:
        """Combine edge results into the new global vector via the FL algorithm.

        Hierarchical mode: each edge contributes one "super update" (its
        regional delta, sample count, mean local steps), weighted by samples.
        Flat mode: when the single aggregation point could see individual
        updates under a weight-based rule they are passed straight to the
        algorithm (so FedNova/SCAFFOLD/FedDyn keep per-client semantics).
        """
        edge_results = [r for r in edge_results if r.delta is not None]
        if not edge_results:
            return global_vec.clone()
        if flat and len(edge_results) == 1 and edge_results[0].updates is not None:
            r = edge_results[0]
            return self.algorithm.aggregate(global_vec, r.updates, r.update_weights)
        supers = [
            ClientUpdate(
                vid=-(r.edge_id + 1),
                delta=r.delta,
                num_samples=max(r.num_samples, 1),
                train_loss=0.0,
                num_steps=max(1, int(round(r.num_steps))),
                extra=dict(r.extra),
            )
            for r in edge_results
        ]
        return self.algorithm.aggregate(global_vec, supers, None)
