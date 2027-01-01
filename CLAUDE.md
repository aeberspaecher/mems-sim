# Notes for Claude

## Refer to notebooks by number and name

Always name a notebook by its number **and** its name, never by the number
alone: "notebook 301 (comb drive)", as a link "notebook
[301 (comb drive)](301_comb_drive.ipynb)". The names are in
`notebooks/names.json`. `test/test_notebook_references.py` checks this.

## Numbering of the notebooks

Three digits: part, chapter, place in the chapter. A new notebook takes the
next free number of its chapter. Add it to `notebooks/toc.json` and
`notebooks/names.json`, then run `python scripts/make_notebook_index.py` and
fill in its row in `notebooks/README.md`. `test/test_notebook_toc.py` checks
this. Notebooks are committed with their outputs.

## Rules of the package

- Code, docstrings and notebooks are in English, the concept in
  `docs/konzept` is in German.
- Units: µm, µN, MPa, kg, s, V, pF (`mems_sim/units.py`).
- Modules share data types (`Layout`, `Process`, `Solid`, `Mesh`,
  `ReducedModel`), not internals.
- Every file format has a test that reads the file with a foreign tool.
- GPL and AGPL programs (KLayout, gmsh, CalculiX) stay optional.
- Numbers carry their source. An assumption is called an assumption.
- Layouts show intuitive names: layers in the legend (`plot.LAYER_NAMES`), bond
  pads through `Layout.contacts`, other parts with `plot.tag()`.
- Show results as figures where possible. Animate modes (`plot.swing()`) only
  where the motion shows more than a picture; it costs about 1 MB.
- Notebooks compare with a calculation by hand wherever one exists: beam and
  plate theory, masses on springs, coupled oscillators, energy methods.
