# Changelog

## 0.4.0

Stage 4 of the concept: tolerances and yield.

- `variation`: variables with distribution, correlation and a division of the
  scatter among lot, wafer, place on the wafer and chip; whole lots; tables of
  runs for other programs
- `surrogate`: polynomial models from a few dozen runs with their error;
  influences with interactions (Sobol indices)
- `yields`: specifications, yield with a confidence interval that respects
  lots, causes of loss, gain of a smaller tolerance
- wafer maps, influences with interactions and gains in `plot`
- 4 notebooks, documentation on GitHub Pages

## 0.3.0

First version: stages 0 to 3 of the concept.

- layouts, GDSII and OASIS, element library, materials with sources
- meshes of bricks and tetrahedra, finite elements with residual stress,
  modes and buckling, beam model, CalculiX as a second solver
- process model with two generic processes, cross sections, design rules,
  mask sets
- electrostatics with field solution, pull-in, gas damping, noise, reduced
  models, export to SPICE
- folded-beam resonator, accelerometer, stress test structures
- Monte Carlo and linear influences of the process tolerances
- 16 notebooks
