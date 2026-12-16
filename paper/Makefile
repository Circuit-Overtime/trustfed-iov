PY ?= ../.venv/bin/python

.PHONY: all figures docx slides ieee pdf clean

all: figures docx

figures:
	$(PY) tools/make_figures.py

docx:
	$(PY) tools/build_docx.py

slides:
	$(PY) slides/build_slides.py

# IEEE two-column paper -> build/ieee/trustfed-iov.pdf
ieee:
	cd ieee && latexmk -pdf -interaction=nonstopmode -halt-on-error trustfed-iov.tex
	mkdir -p build/ieee && cp ieee/trustfed-iov.pdf build/ieee/

# LaTeX version (pdflatex + bibtex), e.g. for Overleaf-style output
pdf:
	pdflatex -output-directory build report.tex && cp references.bib build/ && cd build && bibtex report && cd .. \
	  && pdflatex -output-directory build report.tex && pdflatex -output-directory build report.tex

clean:
	rm -rf build
