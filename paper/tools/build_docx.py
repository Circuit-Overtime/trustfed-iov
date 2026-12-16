"""Build the project report (Word + PDF) in the university template format.

Pipeline
--------
1. Inline the chapter files of ``body.tex`` and pre-number the equations
   (``\\eqref`` is resolved here because pandoc does not number equations).
2. Derive ``build/reference.docx`` from the template: body text, headings,
   captions and references styled as in the department format
   (Times New Roman 12 pt, justified, 1.5 line spacing).
3. Convert the LaTeX body to ``build/body.docx`` with pandoc
   (numbered citations via ``jisu-numeric.csl``).
4. Post-process the body: "Chapter N" labels before chapter titles,
   "Figure c.k:" / "Table c.k:" caption prefixes, right-aligned equation
   numbers and gridded tables.
5. Fill the template's front matter (cover, bonafide certificate,
   acknowledgement) from ``metadata.yaml`` and merge it with the body: the
   abstract stays in the unnumbered front-matter section, chapters start the
   page-numbered section.
6. Render a PDF with LibreOffice, read the printed page numbers and fill the
   CONTENT / LIST OF FIGURES / LIST OF TABLES tables, then render again.

Usage::

    python paper/tools/build_docx.py            # -> paper/build/report.docx + report.pdf
"""

from __future__ import annotations

import copy
import re
import subprocess
import sys
from pathlib import Path

import docx
import yaml
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
TEMPLATE = ROOT / "template.docx"
if not TEMPLATE.exists():
    TEMPLATE = ROOT.parent / "Project Report Format.docx"
FONT = "Times New Roman"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

UNNUMBERED = {"Abstract", "References"}


def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


# --------------------------------------------------------------------------- 1. LaTeX
def inline_inputs(path: Path) -> str:
    text = path.read_text(encoding="utf-8")

    def repl(m: re.Match) -> str:
        name = m.group(1)
        f = ROOT / (name if name.endswith(".tex") else name + ".tex")
        return inline_inputs(f)

    return re.sub(r"^[ \t]*\\input\{([^}]+)\}", repl, text, flags=re.M)


def number_equations(tex: str) -> tuple[str, list[str]]:
    """Return tex with \\eqref resolved and the list of equation numbers in order."""
    numbers: list[str] = []
    labels: dict[str, str] = {}
    chapter = 0
    eq = 0
    pos = 0
    token = re.compile(r"\\chapter(\*?)\{|\\begin\{equation\}(.*?)\\end\{equation\}", re.S)
    for m in token.finditer(tex):
        if m.group(0).startswith("\\chapter"):
            if not m.group(1):
                chapter += 1
                eq = 0
            continue
        eq += 1
        num = f"{chapter}.{eq}"
        numbers.append(num)
        for lab in re.findall(r"\\label\{([^}]+)\}", m.group(2)):
            labels[lab] = num
        pos = m.end()
    del pos

    def ref(m: re.Match) -> str:
        lab = m.group(1)
        if lab not in labels:
            log(f"WARNING: unknown equation label {lab}")
            return "(?)"
        return f"({labels[lab]})"

    tex = re.sub(r"\\eqref\{([^}]+)\}", ref, tex)
    tex = re.sub(r"\\ref\{(eq:[^}]+)\}", lambda m: ref(m)[1:-1], tex)
    return tex, numbers


# --------------------------------------------------------------------------- 2. styles
def _para_style(styles, name: str, base: str | None = None):
    try:
        st = styles[name]
    except KeyError:
        st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        if base:
            st.base_style = styles[base]
    return st


def _fmt(st, size=12, bold=None, italic=None, align=None, spacing=None, before=None, after=None, color=None):
    st.font.name = FONT
    rpr = st.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), FONT)
    st.font.size = Pt(size)
    if bold is not None:
        st.font.bold = bold
    if italic is not None:
        st.font.italic = italic
    st.font.color.rgb = color or RGBColor(0, 0, 0)
    pf = st.paragraph_format
    if align is not None:
        pf.alignment = align
    if spacing is not None:
        pf.line_spacing = spacing
    if before is not None:
        pf.space_before = Pt(before)
    if after is not None:
        pf.space_after = Pt(after)


def make_reference_doc() -> Path:
    d = docx.Document(str(TEMPLATE))
    s = d.styles
    J, C, L = WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT
    _fmt(_para_style(s, "Body Text", "Normal"), 12, align=J, spacing=1.5, before=0, after=8)
    _fmt(_para_style(s, "First Paragraph", "Body Text"), 12, align=J, spacing=1.5, before=0, after=8)
    _fmt(_para_style(s, "Compact", "Body Text"), 12, align=J, spacing=1.5, before=0, after=2)
    _fmt(s["Heading 1"], 16, bold=True, align=C, spacing=1.15, before=6, after=18)
    _fmt(s["Heading 2"], 14, bold=True, align=L, spacing=1.15, before=12, after=6)
    _fmt(s["Heading 3"], 12, bold=True, align=L, spacing=1.15, before=10, after=4)
    _fmt(_para_style(s, "Heading 4", "Normal"), 12, bold=True, italic=True, align=L, before=8, after=4)
    _fmt(
        _para_style(s, "Image Caption", "Normal"), 11, italic=False, align=C, spacing=1.0, before=4, after=12
    )
    _fmt(
        _para_style(s, "Table Caption", "Normal"), 11, italic=False, align=C, spacing=1.0, before=12, after=4
    )
    _fmt(_para_style(s, "Captioned Figure", "Normal"), 12, align=C, spacing=1.0, before=6, after=0)
    _fmt(_para_style(s, "Figure", "Normal"), 12, align=C, spacing=1.0)
    _fmt(_para_style(s, "Bibliography", "Normal"), 12, align=J, spacing=1.15, before=0, after=6)
    _fmt(
        _para_style(s, "Chapter Label", "Normal"),
        22,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.RIGHT,
        spacing=1.5,
        after=6,
    )
    src = _para_style(s, "Source Code", "Normal")
    src.font.name = "Courier New"
    src.font.size = Pt(10)
    src.paragraph_format.alignment = L
    src.paragraph_format.line_spacing = 1.0
    out = BUILD / "reference.docx"
    d.save(str(out))
    return out


# --------------------------------------------------------------------------- 3. pandoc
def run_pandoc(tex: str, reference: Path) -> Path:
    src = BUILD / "body.pre.tex"
    src.write_text(tex, encoding="utf-8")
    out = BUILD / "body.docx"
    cmd = [
        "pandoc",
        str(src),
        "-f",
        "latex",
        "-o",
        str(out),
        "--reference-doc",
        str(reference),
        "--citeproc",
        "--csl",
        str(ROOT / "jisu-numeric.csl"),
        "--bibliography",
        str(ROOT / "references.bib"),
        "--number-sections",
        "--resource-path",
        str(ROOT),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    for line in res.stderr.splitlines():
        log("pandoc: " + line)
    if res.returncode != 0:
        sys.exit(res.returncode)
    return out


# --------------------------------------------------------------------------- 4. body post-processing
def _text(p_el) -> str:
    return "".join(t.text or "" for t in p_el.iter(qn("w:t")))


def _set_text(p_el, new: str) -> None:
    ts = list(p_el.iter(qn("w:t")))
    if not ts:
        return
    ts[0].text = new
    ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for t in ts[1:]:
        t.text = ""


def _drop_section_number(p_el) -> None:
    """Remove pandoc's "N<tab>" section-number runs from a chapter heading."""
    runs = list(p_el.iter(qn("w:r")))
    for k, r in enumerate(runs):
        rs = r.find(qn("w:rPr") + "/" + qn("w:rStyle"))
        if rs is not None and rs.get(qn("w:val")) == "SectionNumber":
            r.getparent().remove(r)
            if k + 1 < len(runs) and runs[k + 1].find(qn("w:tab")) is not None and not _text(runs[k + 1]):
                runs[k + 1].getparent().remove(runs[k + 1])
            return


def _style_name(doc, p) -> str:
    try:
        return p.style.name
    except Exception:
        return ""


def _page_break_before(p) -> None:
    p.paragraph_format.page_break_before = True


def _fit_table(tbl, text_width: int) -> None:
    """Full text width, columns proportional to their longest cell (pandoc gives equal narrow columns)."""
    n = len(tbl.columns)
    longest = [10] * n
    for row in tbl.rows:
        for k, cell in enumerate(row.cells[:n]):
            longest[k] = max(longest[k], min(40, len(cell.text.strip())))
    total = sum(longest)
    widths = [int(text_width * w / total) for w in longest]
    tblpr = tbl._tbl.tblPr
    tblw = tblpr.find(qn("w:tblW"))
    if tblw is None:
        tblw = OxmlElement("w:tblW")
        tblpr.append(tblw)
    tblw.set(qn("w:w"), str(text_width))
    tblw.set(qn("w:type"), "dxa")
    layout = tblpr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblpr.append(layout)
    layout.set(qn("w:type"), "fixed")
    grid = tbl._tbl.tblGrid
    for col, w in zip(grid.findall(qn("w:gridCol")), widths):
        col.set(qn("w:w"), str(w))
    for row in tbl.rows:
        for cell, w in zip(row.cells[:n], widths):
            tcpr = cell._tc.get_or_add_tcPr()
            tcw = tcpr.find(qn("w:tcW"))
            if tcw is None:
                tcw = OxmlElement("w:tcW")
                tcpr.insert(0, tcw)
            tcw.set(qn("w:w"), str(w))
            tcw.set(qn("w:type"), "dxa")
    nxt = tbl._tbl.getnext()
    if nxt is not None and nxt.tag == qn("w:p"):
        docx.text.paragraph.Paragraph(nxt, None).paragraph_format.space_before = Pt(10)


def _table_grid(tbl) -> None:
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(tbl.rows):
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(10.5)
                    r.font.name = FONT
                    if i == 0:
                        r.font.bold = True


def _number_equation(p_el, number: str, text_width_twips: int) -> bool:
    """Turn a display-math paragraph into: [tab] math [tab] (number) with tab stops."""
    omp = p_el.find(f"{{{M_NS}}}oMathPara")
    if omp is None:
        return False
    omaths = omp.findall(f"{{{M_NS}}}oMath")
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p_el.insert(0, ppr)
    tabs = OxmlElement("w:tabs")
    for val, pos in (("center", text_width_twips // 2), ("right", text_width_twips)):
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), val)
        tab.set(qn("w:pos"), str(pos))
        tabs.append(tab)
    ppr.append(tabs)
    jc = ppr.find(qn("w:jc"))
    if jc is not None:
        ppr.remove(jc)

    def run(text=None, tab=False):
        r = OxmlElement("w:r")
        if tab:
            r.append(OxmlElement("w:tab"))
        if text:
            t = OxmlElement("w:t")
            t.text = text
            r.append(t)
        return r

    idx = list(p_el).index(omp)
    p_el.remove(omp)
    items = [run(tab=True)] + omaths + [run(tab=True), run(text=f"({number})")]
    for k, it in enumerate(items):
        p_el.insert(idx + k, it)
    return True


def postprocess_body(path: Path, eq_numbers: list[str]) -> dict:
    d = docx.Document(str(path))
    sec = d.sections[-1]
    text_width = int((sec.page_width - sec.left_margin - sec.right_margin) / 635)  # EMU -> twips
    chapters: list[tuple[str, str]] = []  # (label, title)
    figures: list[tuple[str, str]] = []
    tables: list[tuple[str, str]] = []
    chap = 0
    fig = tab = 0
    eq_iter = iter(eq_numbers)
    body = d.element.body
    for el in list(body.iterchildren()):
        if el.tag == qn("w:tbl"):
            continue
        if el.tag != qn("w:p"):
            continue
        p = docx.text.paragraph.Paragraph(el, d._body)
        style = _style_name(d, p)
        text = _text(el).strip()
        if style == "Heading 1":
            _drop_section_number(el)
            title = _text(el).strip()
            if title in UNNUMBERED:
                _page_break_before(p)
                chapters.append(("", title))
                continue
            chap += 1
            fig = tab = 0
            label = d.add_paragraph(f"Chapter {chap}", style="Chapter Label")
            el.addprevious(label._p)
            _page_break_before(label)
            chapters.append((f"Chapter {chap}", title))
        elif style == "Image Caption":
            fig += 1
            num = f"{chap}.{fig}"
            _set_text(el, f"Figure {num}: {text}")
            figures.append((num, text))
        elif style == "Table Caption":
            tab += 1
            num = f"{chap}.{tab}"
            _set_text(el, f"Table {num}: {text}")
            tables.append((num, text))
        elif el.find(f".//{{{M_NS}}}oMathPara") is not None:
            num = next(eq_iter, None)
            if num is None:
                log("WARNING: more display equations than \\begin{equation} environments")
            else:
                _number_equation(el, num, text_width)
    # list items (and other unstyled paragraphs) would fall back to the template's Calibri "Normal"
    for el in body.iter(qn("w:p")):
        ppr = el.find(qn("w:pPr"))
        if ppr is None:
            ppr = OxmlElement("w:pPr")
            el.insert(0, ppr)
        if ppr.find(qn("w:pStyle")) is None:
            ps = OxmlElement("w:pStyle")
            ps.set(qn("w:val"), "Compact")
            ppr.insert(0, ps)
    for t in d.tables:
        _table_grid(t)
        _fit_table(t, text_width)
    d.save(str(path))
    return {"chapters": chapters, "figures": figures, "tables": tables}


# --------------------------------------------------------------------------- 5. front matter
def _replace_in_paragraph(p_el, mapping: list[tuple[str, str]], exact: dict[str, str]) -> None:
    """Replace placeholders run by run; collapse runs only for plain (non text-box) paragraphs."""
    for t in p_el.iter(qn("w:t")):
        if not t.text:
            continue
        if t.text in exact:
            t.text = exact[t.text]
            continue
        for old, new in mapping:
            if old in t.text:
                t.text = t.text.replace(old, new)
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    if p_el.find(".//" + qn("w:txbxContent")) is not None:
        return
    full = _text(p_el)
    if any(old in full for old, _ in mapping):  # placeholder split over runs
        for old, new in mapping:
            full = full.replace(old, new)
        _set_text(p_el, full)


def _remove_watermark(d: docx.Document) -> None:
    """Drop the template's "EXAMPLE FORMAT" WordArt from every header."""
    for rel in d.part.rels.values():
        if not rel.reltype.endswith("/header"):
            continue
        root = rel.target_part.element
        for r in list(root.iter(qn("w:r"))):
            xml = r.xml if hasattr(r, "xml") else ""
            if "EXAMPLE FORMAT" in xml:
                r.getparent().remove(r)


def _shrink_title(p_el, title: str) -> None:
    """Long titles take three lines at 22 pt and push the cover onto a second page."""
    if len(title) <= 60:
        return
    for sz in p_el.iter(qn("w:sz"), qn("w:szCs")):
        sz.set(qn("w:val"), "36")


def fill_front_matter(meta: dict) -> docx.Document:
    d = docx.Document(str(BUILD / "reference.docx"))  # the template with the report's styles
    _remove_watermark(d)
    members = list(meta["members"])
    while len(members) < 5:
        members.append({"name": "", "roll": "", "jisu_id": ""})
    sup = meta["supervisor"]
    pron = sup.get("pronoun", "his")
    common = [
        ("Project Title", meta["title"]),
        ("minor project report", meta["report_type"]),
        ("Subject: Major Project-II (YCS 8201)", meta["subject"]),
        ("Name of the Supervisor", sup["name"]),
        ("Name of Supervisor", sup["name"]),
        ("Designation of the Supervisor", sup["designation"]),
        ("June 2026", meta["month_year"]),
        ("for his guidance", f"for {pron} guidance"),
        ("grateful for his attention", f"grateful for {pron} attention"),
    ]
    exact = {"Designation": sup["designation"]}
    current: int | None = None
    for p_el in d.element.body.iter(qn("w:p")):
        full = _text(p_el)
        s = full.strip()
        m = re.fullmatch(r"Name of Member[- ]?(\d)", s)
        if m:
            current = int(m.group(1)) - 1
            _set_text(p_el, members[current]["name"])
            continue
        if current is not None and re.fullmatch(r"Roll No:\s*", s):
            v = members[current]["roll"]
            _set_text(p_el, f"Roll No: {v}" if members[current]["name"] else "")
            continue
        if current is not None and re.fullmatch(r"JISU ID:\s*", s):
            v = members[current]["jisu_id"]
            _set_text(p_el, f"JISU ID: {v}" if members[current]["name"] else "")
            continue
        if current is not None and s.startswith("(Roll no:"):
            mm = members[current]
            _set_text(p_el, f"(Roll no: {mm['roll']}, JISU ID: {mm['jisu_id']})" if mm["name"] else "")
            continue
        if s == "Project Title":
            _set_text(p_el, meta["title"])
            _shrink_title(p_el, meta["title"])
            continue
        if s.startswith("Bachelor of Technology in Computer Science and Engineering, 4"):
            _set_text(p_el, meta["programme"])
            continue
        if re.fullmatch(r"4\s*th\s*Year,\s*7\s*h?\s*Semester", s):
            _set_text(p_el, meta["semester_line"])
            continue
        if s == "Designation":
            _set_text(p_el, sup["designation"])
            continue
        if s == "Professor & HOD":
            _set_text(p_el, meta["hod"]["designation"])
            continue
        if s == "Prof. Sandip Roy":
            _set_text(p_el, meta["hod"]["name"])
            continue
        _replace_in_paragraph(p_el, common, exact)
    if len(meta["title"]) > 60:
        _tighten_cover(d, meta["month_year"])
    return d


def _tighten_cover(d: docx.Document, month: str) -> None:
    """Make the cover's blank lines smaller so a three-line title still fits on one page."""
    for el in d.element.body:
        if el.tag != qn("w:p"):
            continue
        if _text(el).strip() == month:
            break
        if (
            _text(el).strip()
            or el.find(".//" + qn("w:drawing")) is not None
            or el.find(".//" + qn("w:pict")) is not None
        ):
            continue
        ppr = el.find(qn("w:pPr"))
        if ppr is None:
            ppr = OxmlElement("w:pPr")
            el.insert(0, ppr)
        rpr = ppr.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            ppr.append(rpr)
        for tag in ("w:sz", "w:szCs"):
            for old in rpr.findall(qn(tag)):
                rpr.remove(old)
            e = OxmlElement(tag)
            e.set(qn("w:val"), "14")
            rpr.append(e)


def _paragraph_index(body, predicate) -> int:
    for i, el in enumerate(body):
        if el.tag == qn("w:p") and predicate(el):
            return i
    raise ValueError("paragraph not found")


def merge(front: docx.Document, body_path: Path) -> docx.Document:
    """Append the body after the front matter; the abstract goes before the section break."""
    from docxcompose.composer import Composer

    body = front.element.body
    children = list(body)
    i_abs = _paragraph_index(children, lambda e: _text(e).strip() == "Abstract")
    i_sect = next(
        i
        for i, el in enumerate(children)
        if i > i_abs and el.tag == qn("w:p") and el.find(".//" + qn("w:sectPr")) is not None
    )
    # drop the template's own abstract page, chapter and references placeholders
    for el in children[i_abs:]:
        if el is children[i_sect] or el.tag == qn("w:sectPr"):
            continue
        body.remove(el)
    sect_p = children[i_sect]
    # the section-break paragraph only carries the sectPr
    for r in list(sect_p.iter(qn("w:r"))):
        r.getparent().remove(r)

    comp = Composer(front)
    comp.append(docx.Document(str(body_path)))
    merged = comp.doc
    body = merged.element.body
    children = list(body)
    sect_idx = children.index(sect_p)
    appended = [el for el in children[sect_idx + 1 :] if el.tag != qn("w:sectPr")]
    # remove sectPr elements that came with the appended body (keep the template's)
    for el in appended:
        for sp in el.findall(".//" + qn("w:sectPr")):
            sp.getparent().remove(sp)
    # move the abstract (first Heading 1 up to the "Chapter 1" label) before the section break
    first_chapter = next(
        (
            k
            for k, el in enumerate(appended)
            if el.tag == qn("w:p") and re.fullmatch(r"Chapter 1", _text(el).strip())
        ),
        len(appended),
    )
    for el in appended[:first_chapter]:
        sect_p.addprevious(el)
    # the first chapter starts the numbered section: no extra page break needed
    return merged


# --------------------------------------------------------------------------- 6. lists + page numbers
def _set_cell(cell, text: str, bold: bool = False, align=WD_ALIGN_PARAGRAPH.LEFT) -> None:
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    for extra in cell.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    run = p.add_run(text)
    run.font.name = FONT
    run.font.size = Pt(12)
    run.font.bold = bold
    p.paragraph_format.alignment = align
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(2)


def _resize_rows(tbl, n_data: int) -> None:
    rows = tbl.rows
    proto = copy.deepcopy(rows[1]._tr)
    for r in list(rows)[1:]:
        r._tr.getparent().remove(r._tr)
    for _ in range(n_data):
        tbl._tbl.append(copy.deepcopy(proto))


def fill_lists(d: docx.Document, info: dict, pages: dict) -> None:
    content, figs, tabs = d.tables[0], d.tables[1], d.tables[2]
    C = WD_ALIGN_PARAGRAPH.CENTER
    rows = [("", "Abstract"), ("", "Acknowledgement"), ("", "List of Figures"), ("", "List of Tables")]
    rows += [(lab, title) for lab, title in info["chapters"] if title not in UNNUMBERED]
    rows += [("", "References")]
    _resize_rows(content, len(rows))
    for r, (lab, title) in zip(content.rows[1:], rows):
        _set_cell(r.cells[0], lab, bold=True, align=C)
        _set_cell(r.cells[1], title, bold=True)
        _set_cell(r.cells[2], pages.get(("toc", title), ""), align=C)
    for tbl, items, kind in ((figs, info["figures"], "Figure"), (tabs, info["tables"], "Table")):
        _resize_rows(tbl, max(1, len(items)))
        for r, (num, cap) in zip(tbl.rows[1:], items):
            _set_cell(r.cells[0], f"{kind} {num}", bold=True, align=C)
            _set_cell(r.cells[1], cap)
            _set_cell(r.cells[2], pages.get((kind, num), ""), align=C)


def to_pdf(docx_path: Path) -> Path:
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(BUILD), str(docx_path)],
        check=True,
        capture_output=True,
    )
    return docx_path.with_suffix(".pdf")


def _roman(n: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def read_pages(pdf: Path, info: dict) -> dict:
    """Map items to printed page numbers (front matter: roman, by physical page)."""
    txt = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True
    ).stdout
    pages = txt.split("\f")
    pages_map: dict = {}
    printed: list[str] = []
    for k, pg in enumerate(pages):
        m = re.search(r"(\d+)\s*\|\s*Page", pg)
        printed.append(m.group(1) if m else _roman(k + 1))

    def find(pattern: str, start: int = 0) -> int | None:
        rx = re.compile(pattern, re.M)
        for k in range(start, len(pages)):
            if rx.search(pages[k]):
                return k
        return None

    front = {
        "Acknowledgement": r"^\s*ACKNOWLEDGEMENT\s*$",
        "List of Figures": r"^\s*LIST OF FIGURES\s*$",
        "List of Tables": r"^\s*LIST OF TABLES\s*$",
    }
    for title, pat in front.items():
        k = find(pat)
        if k is not None:
            pages_map[("toc", title)] = printed[k]
    k_ack = find(front["Acknowledgement"]) or 0
    k = find(r"^\s*Abstract\s*$", k_ack)
    if k is not None:
        pages_map[("toc", "Abstract")] = printed[k]
    last = k or 0
    for lab, title in info["chapters"]:
        if title in UNNUMBERED:
            continue
        k = find(rf"^\s*{re.escape(lab)}\s*$", last)
        if k is not None:
            pages_map[("toc", title)] = printed[k]
            last = k
    k = find(r"^\s*References\s*$", last)
    if k is not None:
        pages_map[("toc", "References")] = printed[k]
    for kind, items in (("Figure", info["figures"]), ("Table", info["tables"])):
        for num, _ in items:
            k = find(rf"{kind}\s+{re.escape(num)}:", last if False else 0)
            # skip the list pages themselves (they also contain "Figure 4.1")
            k = find(rf"^\s*{kind}\s+{re.escape(num)}:", (pages_map and find(r"^\s*Chapter 1\s*$") or 0))
            if k is not None:
                pages_map[(kind, num)] = printed[k]
    return pages_map


# --------------------------------------------------------------------------- main
def main() -> None:
    BUILD.mkdir(exist_ok=True)
    meta = yaml.safe_load((ROOT / "metadata.yaml").read_text(encoding="utf-8"))
    log("inlining chapters and numbering equations")
    tex, eqs = number_equations(inline_inputs(ROOT / "body.tex"))
    log("preparing reference styles")
    ref = make_reference_doc()
    log("running pandoc")
    body = run_pandoc(tex, ref)
    info = postprocess_body(body, eqs)
    log(
        f"{len(info['chapters'])} headings, {len(info['figures'])} figures, {len(info['tables'])} tables, {len(eqs)} equations"
    )
    out = BUILD / "report.docx"
    pages: dict = {}
    for attempt in range(2):
        front = fill_front_matter(meta)
        merged = merge(front, body)
        fill_lists(merged, info, pages)
        merged.save(str(out))
        log(f"rendering PDF (pass {attempt + 1})")
        pdf = to_pdf(out)
        pages = read_pages(pdf, info)
    log(f"done: {out.relative_to(ROOT.parent)} and {pdf.relative_to(ROOT.parent)}")
    missing = [k for k in [("toc", t) for _, t in info["chapters"]] if k not in pages]
    if missing:
        log(f"WARNING: no page number found for {missing}")


if __name__ == "__main__":
    main()
