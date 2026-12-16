# Project report

The report is written in LaTeX and converted to Word in the department's template format.

| File | Purpose |
|---|---|
| `chapters/*.tex` | abstract and chapters 1–7 |
| `references.bib` | bibliography |
| `metadata.yaml` | title, team members, supervisor, subject (fills the cover, certificate and acknowledgement) |
| `body.tex` | pandoc entry point (abstract + chapters + references) |
| `report.tex` | stand-alone LaTeX version of the same chapters |
| `jisu-numeric.csl` | numbered citation / reference style |
| `tools/make_figures.py` | draws the block diagrams (Graphviz) and copies result plots from `results/paper` |
| `tools/build_docx.py` | builds `build/report.docx` and `build/report.pdf` |
| `slides/slides.html` | presentation deck (19 slides, 4:3, speaker notes in `<aside class="notes">`) |
| `slides/build_slides.py` | renders the deck with headless Firefox into `build/slides/TrustFed-IoV.pptx` and `.pdf` |

## Build

Requirements: pandoc ≥ 3, LibreOffice (`soffice`), Graphviz (`dot`), poppler-utils (`pdftotext`),
and `python-docx`, `docxcompose`, `pyyaml` in the project's virtual environment.

```bash
cd paper
make figures   # diagrams + result plots -> figures/
make docx      # -> build/report.docx, build/report.pdf
make slides    # -> build/slides/TrustFed-IoV.pptx, .pdf (needs Firefox and python-pptx)
```

The deck can also be presented straight from the browser: open `slides/slides.html`, press `p` for
present mode and use the arrow keys. `build_slides.py --only 9 13` re-renders only the slides given.

The template is read from `paper/template.docx`, or from `../Project Report Format.docx` if that file is missing.
It is not committed to the repository.

`build_docx.py`:

1. inlines the chapters and numbers the equations per chapter;
2. converts the LaTeX to Word with pandoc, using styles derived from the template;
3. adds the "Chapter N" labels, the "Figure c.k:" / "Table c.k:" captions and the equation numbers;
4. fills the template's cover, certificate and acknowledgement from `metadata.yaml`, and appends the abstract and chapters;
5. renders the document with LibreOffice and fills in the contents, figures and tables lists with page numbers.

## Writing conventions (required by the converter)

- Each chapter starts with `\chapter{Title}\label{ch:...}`; use `\section` / `\subsection`.
- Display maths only in `equation` environments, each with a `\label{eq:...}`; refer with `\eqref`.
- Figures and tables: `\caption` + `\label` (table captions before the `tabular`); booktabs rules; no `multirow` / `multicolumn`.
- Cite with `\cite{key}` using keys from `references.bib`.
