# A Guided Tour of MEMS and MEMS Design

The LaTeX source of the book that belongs to mems-sim: first MEMS in general
(materials, fabrication, mechanics, transducers), then their design (from a
specification to masks, tolerances and yield), then a tour of devices. It can be
read without a computer and without the notebooks. The built files are
[`docs/_static/mems-book.pdf`](../docs/_static/mems-book.pdf) and the
[solutions to the problems](../docs/_static/mems-book-solutions.pdf).

Layout, style and build follow
[A Guided Tour of Modern Optics](https://github.com/aeberspaecher/optics-book).

## Building

Requirements: TeX Live with `latexmk`, `biber` and the `newpx`, `koma-script`,
`biblatex`, `siunitx` and `tcolorbox` packages (on Debian or Ubuntu:
`texlive-latex-extra texlive-fonts-extra texlive-science texlive-bibtex-extra
texlive-plain-generic biber latexmk`), and for the figures mems-sim itself with
gmsh.

    make            # figures whose scripts changed, the book and the solutions
    make install    # copy both PDF files to docs/_static
    make check      # recompute numbers printed in the text
    make clean

Figures are committed as PDF, so a change of the text needs only LaTeX. After a
fresh clone `make` would draw all of them again, which takes about ten minutes;
`make -t figures` marks them as done.

## Layout

| Path | Content |
|---|---|
| `book.tex`, `solutions.tex` | main files |
| `tex/preamble.tex` | packages, style, boxes, problem lists |
| `tex/chapters.tex` | parts and the order of chapters |
| `tex/notebooks.tex`, `tex/notebook_table.tex` | names of the notebooks, written by `scripts/make_notebook_names.py` |
| `frontmatter/`, `chapters/`, `solutions/` | the text, one file per chapter |
| `figures/src/fig_*.py` | one script per chapter; `bookstyle.py` holds the common style |
| `figures/pdf/` | the figures |
| `bib/mems.bib` | literature |

A notebook is named with `\notebook{500}` (or `\Notebook`, `\nb`), which prints its
number and name and links to the web page. Numbers in the text that can be computed
are checked by `test/test_book.py`.
