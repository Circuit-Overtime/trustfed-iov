"""Communication-efficient update encoding for bandwidth-limited V2I links.

* **Top-k sparsification** (Aji & Heafield, 2017; Lin et al., "Deep gradient
  compression", ICLR 2018): only the ``k = ceil(ratio * d)`` largest-magnitude
  coordinates are sent as (int32 index, float32 value) pairs.
* **Stochastic uniform quantisation** (QSGD, Alistarh et al., NeurIPS 2017):
  with per-tensor scale :math:`s = \\max_j |v_j|` and :math:`L = 2^{b-1} - 1`
  levels, each value is encoded as a sign plus a level
  :math:`\\ell_j \\in \\{0..L\\}` rounded up with probability
  :math:`L|v_j|/s - \\lfloor L|v_j|/s \\rfloor`, hence
  :math:`\\mathbb E[\\hat v] = v` (unbiased); ``b`` bits per value + 32-bit scale.
* **Error feedback** (Seide et al., Interspeech 2014; Stich et al., NeurIPS
  2018; Karimireddy et al., ICML 2019): the compression error of each vehicle
  is kept in a residual and added to its next update, so no information is
  lost permanently and the long-run sum of transmitted updates tracks the
  dense sum.
* :class:`AdaptiveFrequency` - event-triggered communication (e.g. LAG,
  Chen et al., NeurIPS 2018): a vehicle skips an upload when its update has
  barely changed since the last one it sent and its channel is poor.
"""

from __future__ import annotations

import math

import torch

from trustfed.config import CompressionConfig

METHODS = ("none", "topk", "quant", "topk_quant")
_FLOAT_BITS = 32
_INDEX_BITS = 32


class Compressor:
    """Encode / decode flat updates and account for their size on the wire.

    Parameters
    ----------
    cfg:
        Compression configuration.
    seed:
        Seed of the stochastic-rounding generator (reproducibility).
    """

    def __init__(self, cfg: CompressionConfig, seed: int = 0) -> None:
        if cfg.method not in METHODS:
            raise ValueError(f"unknown compression method: {cfg.method}")
        if cfg.method in ("quant", "topk_quant") and not 2 <= cfg.quant_bits <= 16:
            raise ValueError("quant_bits must be in [2, 16]")
        self.cfg = cfg
        self.residual: dict[int, torch.Tensor] = {}
        self._gen = torch.Generator().manual_seed(int(seed))

    # ----------------------------------------------------------- primitives
    def _quantise(self, v: torch.Tensor) -> tuple[torch.Tensor, float]:
        levels = 2 ** (self.cfg.quant_bits - 1) - 1
        scale = float(v.abs().max()) if v.numel() else 0.0
        if scale == 0.0:
            return torch.zeros(v.shape, dtype=torch.int16), 0.0
        u = v.abs() / scale * levels
        low = torch.floor(u)
        up = torch.rand(v.shape, generator=self._gen) < (u - low)
        q = (low + up.to(low.dtype)) * torch.sign(v)
        return q.to(torch.int16), scale

    def _dequantise(self, q: torch.Tensor, scale: float) -> torch.Tensor:
        levels = 2 ** (self.cfg.quant_bits - 1) - 1
        return q.to(torch.float32) * (scale / levels)

    # ------------------------------------------------------------------ API
    def compress(self, vid: int, delta: torch.Tensor) -> tuple[dict, int]:
        """Encode ``delta`` of vehicle ``vid``.

        Returns
        -------
        (payload, nbytes)
            ``payload`` is consumed by :meth:`decompress`; ``nbytes`` is the
            size of the encoded message on the wire.
        """
        method = self.cfg.method
        d = delta.numel()
        v = delta.detach().reshape(-1).to(torch.float32)
        if method == "none":
            return {"method": "none", "dim": d, "values": v.clone()}, math.ceil(d * _FLOAT_BITS / 8)

        use_ef = self.cfg.error_feedback
        if use_ef and vid in self.residual:
            v = v + self.residual[vid]
        payload: dict = {"method": method, "dim": d}
        bits = 0
        if method in ("topk", "topk_quant"):
            k = max(1, min(d, math.ceil(self.cfg.topk_ratio * d)))
            idx = torch.topk(v.abs(), k, sorted=False).indices.to(torch.int64)
            vals = v[idx]
            payload["idx"] = idx
            bits += k * _INDEX_BITS
        else:
            vals = v
        if method in ("quant", "topk_quant"):
            q, scale = self._quantise(vals)
            payload["q"], payload["scale"] = q, scale
            bits += vals.numel() * self.cfg.quant_bits + _FLOAT_BITS
        else:
            payload["values"] = vals.clone()
            bits += vals.numel() * _FLOAT_BITS
        if use_ef:
            self.residual[vid] = v - self.decompress(payload)
        return payload, math.ceil(bits / 8)

    def decompress(self, payload: dict) -> torch.Tensor:
        """Reconstruct the dense ``float32`` update from a payload."""
        method, d = payload["method"], payload["dim"]
        if method == "none":
            return payload["values"].clone()
        vals = self._dequantise(payload["q"], payload["scale"]) if "q" in payload else payload["values"]
        if "idx" in payload:
            out = torch.zeros(d, dtype=torch.float32)
            out[payload["idx"]] = vals.to(torch.float32)
            return out
        return vals.to(torch.float32).clone()

    def dense_bytes(self, dim: int) -> int:
        """Size of an uncompressed float32 update."""
        return math.ceil(dim * _FLOAT_BITS / 8)

    def reset(self, vid: int | None = None) -> None:
        """Drop the error-feedback residual of ``vid`` (or of everyone)."""
        if vid is None:
            self.residual.clear()
        else:
            self.residual.pop(vid, None)


class AdaptiveFrequency:
    """Skip uploads that carry little new information over a poor channel.

    A vehicle skips when

    .. math:: \\frac{\\lVert\\Delta_t - \\Delta_{last}\\rVert}{\\lVert\\Delta_{last}\\rVert} < \\text{threshold}
              \\quad\\text{and}\\quad \\mathrm{SNR} < \\text{snr\\_poor},

    but never more than ``max_skips`` consecutive times (staleness bound).

    Parameters
    ----------
    threshold:
        Relative-change threshold (``CompressionConfig.adaptive_threshold``).
    snr_poor:
        SNR (dB) below which the channel is considered poor.
    max_skips:
        Maximum number of consecutive skipped uploads per vehicle.
    """

    def __init__(self, threshold: float, snr_poor: float = 15.0, max_skips: int = 3) -> None:
        self.threshold = float(threshold)
        self.snr_poor = float(snr_poor)
        self.max_skips = int(max_skips)
        self._last: dict[int, torch.Tensor] = {}
        self._skips: dict[int, int] = {}
        self.skipped = 0
        self.sent = 0

    def should_send(self, vid: int, delta: torch.Tensor, snr_db: float) -> bool:
        """Decide whether ``vid`` uploads ``delta`` this round (records the decision)."""
        d = delta.detach().reshape(-1).to(torch.float32)
        last = self._last.get(vid)
        if last is not None and last.numel() == d.numel():
            rel = float((d - last).norm() / (last.norm() + 1e-12))
            if rel < self.threshold and snr_db < self.snr_poor and self._skips.get(vid, 0) < self.max_skips:
                self._skips[vid] = self._skips.get(vid, 0) + 1
                self.skipped += 1
                return False
        self._last[vid] = d.clone()
        self._skips[vid] = 0
        self.sent += 1
        return True
