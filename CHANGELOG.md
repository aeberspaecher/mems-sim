# Changelog

## Unreleased

- `wafer`: thermal stress, Stoney's formula in both directions, wafers with films on both faces, large bow, the bow after every
  step of a process, and `shifted()` for a process at another temperature or on a stretched chip
- `package`: a chip on glue on a carrier, with a pedestal or further layers: laminate theory, shear lag and finite elements
- `fem`: `static()` and `stress()` take a change of the temperature, `thermal_load()`; also `piezoresistive.surface_stress()`
- `plates`: `Laminate.free_state()` and `layer_stress()` for residual stress and temperature; `Plate(mirror=...)`, also for
  free plates with large deflection
- `devices.PressureSensor.chip()`, `plot.package()`
- `materials`: alumina, borosilicate glass, circuit board (FR4), epoxy, silicone, mould compound
- notebooks 111 (film stress and wafer bow), 112 (package stress) and 512 (pressure sensor in its package)
- `materials`: copper and titanium; the piezoelectric films AlScN (32 % scandium) and ZnO; the bulk ceramics KNN, BaTiO3,
  PZT-4, PZT-5A and PZT-5H. `"PZT"` stays the film it was
- notebook 330 (piezoelectric films) compares the piezoelectric materials as actuators and sensors
- notebook 203 (processes at a glance): the three processes that come with the package, step by step and in labelled cuts
  through devices made with them
- `plot.cross_section(handle=...)` squeezes the thick handle wafer of the SOI processes
- notebook 102 (reduced-order models) and chapter 13 of the book explain the reduction as a projection on a basis, in bras and kets, with a
  bar as the example: eigenmodes give the partial fractions of its exact response, Krylov's shapes its continued fraction

## 0.13.0

Reduced models with several modes in the circuit of the layout.

- `circuit.Extraction.circuit()` takes a `rom.CoupledModel`: the SPICE netlist holds all modes together with the lines and
  parasitic capacitors of the layout. Also `circuit(rom=...)` of a recipe and of `devices.Gyroscope`
- `Circuit.small_signal()` of such a circuit gives a `circuit.CoupledSignal` with one branch of R, L and C per mode, plain
  SPICE elements and the admittance; damping and a constant rotation may couple the branches
- `rom.CoupledModel.transduction()`; `to_spice()` refuses electrodes with the names of its own nodes
- schematics list the modes of a coupled model
- notebook 342 (reduced models with parasitics)

## 0.12.0

Reduced models with several coupled modes.

- `rom.CoupledModel`: any number of coupled coordinates with outputs and electrodes that read several of them. Modes,
  frequency response, noise, rest position, pull-in, linearization at a voltage, motion in time, rotation (Coriolis force),
  state space and SPICE. Also for masses on springs written down by hand
- `reduction.FullModel`: reduces a `fem.ElasticModel` or a `frames.Frame` by Krylov's method, Craig-Bampton or modes;
  finds the smallest model for a band and a tolerance, and `check()` compares it with the full model
- `gyro.System` also holds the forces of an acceleration (`load`)
- notebook 102 (reduced-order models), and a section in chapter 13 of the book

## 0.11.0

- the book *A Guided Tour of MEMS and MEMS Design* in `book/`: a textbook for self-study in LaTeX with 19 chapters, worked
  examples, problems and a second PDF with their solutions. `test/test_book.py` recomputes numbers printed in the text.
  The booklet stays in the documentation as a first read; its PDF is gone
- corrected the journal of the reference for `devices.PiezoMirror` (Sensors 2020)

## 0.10.0

Stage 7 of the concept: large deflection, contact, design for yield, more devices, booklet.

- `nonlinear`: equilibria of any `ElasticModel` with large rotations, by load or by prescribed displacement;
  electrodes that pull flexible parts; rigid walls with contact and with glued nodes; vibration around an
  equilibrium; formulas for pull-in (M-TEST), snapping beams, clamped beams and stiction
- `study.Robust`: scatter, yield and margin as goals or limits of `study.optimize()`, which can now also `maximize`
- `devices.BistableBeam`, `devices.Switch`, and the recipe `compensated_resonator` after US 6,744,174
- `rom`: cubic spring (`cubic`, `backbone()`, `amplitudes()`, also in SPICE), stops that bounce in `transient()`
- `fem`: planes of symmetry (`mirror`); `mesh`: `Mesh.bent()`
- fixed: plates of the beam model kept the mass as drawn when lines came out narrower. Now they lose their rim, which
  matters for plates with many holes. Frequencies in processes with a loss of width and all scatter of frequencies change a little.
- the booklet *One sensor, from idea to yield*, in the documentation and as a PDF
- notebooks 140 (large deflection), 141 (contact and stiction), 410 (design against line width),
  411 (accelerometer for the best yield), 503 (shock and stops), 540 (bistable beam) and 541 (electrostatic switch)

## 0.9.0

Devices of your own, and design studies.

- `recipe`: a device from named parts (plates, springs, combs, electrodes, membranes, resistors,
  piezoelectric meanders), written in Python or YAML. `Recipe` checks for loose pieces, short circuits and broken
  rules, reports the main numbers, and works like the built-in devices
- `options` (arrangements) and `vary` (ranges) in a recipe, `study.optimize()` finds the best sizes for
  every arrangement
- `python -m mems_sim.recipe my_device.yaml` prints problems and numbers, `--schema` the format as JSON Schema
- finished recipes: accelerometer, gyroscope, pressure sensor, electrostatic mirror, piezoelectric mirror after
  DE 10 2018 215 528 A1, and a family of four suspensions
- `electrostatics.tilting_plate()`: a plate that turns, for reduced models and SPICE
- `materials`: PZT
- `elements`: fingers and trusses overlap the parts they join, so that no polygons only share an edge
- `frames`: equal beams are calculated once, about twice as fast
- new dependencies `pyyaml` and `threadpoolctl`
- notebooks 010 (build your own device) to 016 (piezoelectric mirror with torsion bars)

## 0.8.0

Equivalent circuits with parasitics.

- `circuit`: conductors of a layout and their names, capacitance by overlap,
  between side walls and at edges, resistance of lines and springs, implanted
  resistors; circuits with the moving mass as SPICE netlists, nonlinear or with
  plain R, L, C around a bias
- `Device.circuit()` for the resonator, accelerometer, pressure sensor, mirror and gyroscope
- `plot.schematic()` draws a circuit, `plot.nets()` the conductors of a layout
- `process`: films have a `resistivity`, `Process.stacks()` gives the regions with the same films
- `electrostatics.Scaled`: a share of a capacitor
- fixed: the metal lines of `PressureSensor` lay beside the insulating oxide and
  were short-circuited through the silicon. Stress and output did not change.
- notebooks 340 (parasitics from the layout) and 341 (equivalent circuits in SPICE)

## 0.7.0

Stage 6 of the concept: rate sensors.

- `gyro`: Coriolis coupling, distance of the modes, bandwidth, noise, quadrature,
  tuning by voltage, simulation in time with demodulation, SPICE; works with
  the beam model and with finite elements
- `Gyroscope`: decoupled gyroscope in the style of METU, with an error for the width of each beam
- layouts show names for layers and bond pads (`Layout.contacts`, `plot.tag()`);
  13 older notebooks updated
- fixed: `layout.offset()` could cut a slit into polygons with holes when shrinking them,
  and `layout.boolean()` could lose area around holes. The results of the older
  notebooks did not change.
- notebooks 530 (decoupled gyroscope) and 531 (quadrature error)

## 0.6.0

Stage 5b of the concept: strength and stability.

- `strength`: principal stresses with their directions, a check of each film
  with the criterion of its material, probability of fracture by the weakest link
- `materials`: strength of seven materials with its source, size and scatter
- `plates`: large deflection and behaviour after buckling (`Plate.large()`),
  critical stress (`Plate.buckling()`), graded meshes
- `layout.fillet()` rounds corners, `Mesh.from_gmsh(size=...)` refines them
- `plot.swing()` shows modes in motion, as in notebooks
  101 (folded-beam resonator) and 520 (piezoelectric mirror)
- notebooks 130 (stress and strength), 131 (fracture probability),
  132 (buckling and large deflection) and 511 (burst pressure)

## 0.5.0

Stage 5 of the concept: piezoresistive and piezoelectric devices.

- `plates`: thin plates of stacked films, static, modes, stress, charge
- `piezoresistive`: coefficients of silicon, resistors, bridge, four-terminal
  elements
- `piezo`: finite elements with displacement and potential, charges, modes with
  open and shorted electrodes
- `PressureSensor` and `PiezoMirror`; process `piezo_soi`; aluminium nitride and
  platinum
- 5 notebooks; formulas by hand also in notebooks 202 (deep etching of SOI) and
  500 (capacitive accelerometer)
- fixed: `Frame` took the shear modulus of the wafer plane for the torsion of
  silicon beams. Tall silicon beams came out too soft, a folded spring of the
  mirror by 22 %; polysilicon was not affected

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
