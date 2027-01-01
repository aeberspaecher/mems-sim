# Build "A Guided Tour of MEMS and MEMS Design".
#   make            figures (if their scripts changed), the book and the solutions
#   make figures    only the figures (needs mems_sim and LaTeX)
#   make solutions  the separate PDF of solutions to the problems
#   make install    copy both PDF files into ../docs/_static for the web site
#   make check      recompute numbers printed in the text (needs pytest)
#   make clean      remove LaTeX by-products
PY ?= python3
FIG_SRC := $(wildcard figures/src/fig_*.py)
FIG_DONE := $(patsubst figures/src/fig_%.py,build/fig_%.done,$(FIG_SRC))
DIRS := build/chapters build/frontmatter
LATEX := mkdir -p $(DIRS) && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build

all: build/book.pdf build/solutions.pdf

figures: $(FIG_DONE)

# one script draws all figures of a chapter
build/fig_%.done: figures/src/fig_%.py figures/src/bookstyle.py
	mkdir -p build
	cd figures/src && PYTHONPATH=../../.. $(PY) fig_$*.py
	touch $@

tex/notebooks.tex: ../notebooks/names.json ../notebooks/toc.json scripts/make_notebook_names.py
	$(PY) scripts/make_notebook_names.py

build/book.pdf: book.tex tex/*.tex frontmatter/*.tex chapters/*.tex bib/*.bib $(FIG_DONE) tex/notebooks.tex
	$(LATEX) book.tex

solutions: build/solutions.pdf

build/solutions.pdf: build/book.pdf solutions.tex solutions/*.tex
	mkdir -p $(DIRS)
	TEXINPUTS=.:./build//: latexmk -g -pdf -interaction=nonstopmode -halt-on-error -outdir=build solutions.tex

install: all
	cp build/book.pdf ../docs/_static/mems-book.pdf
	cp build/solutions.pdf ../docs/_static/mems-book-solutions.pdf

check:
	$(PY) -m pytest -q ../test/test_book.py

clean:
	rm -rf build

.PHONY: all figures solutions install check clean
