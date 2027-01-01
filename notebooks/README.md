# Example notebooks

These Jupyter notebooks explain MEMS with pictures and numbers and show the
modules of mems-sim at work. They are stored with their outputs, so the
figures can be seen without running anything (e.g. directly on GitHub).

The hundreds digit of a number is the part, the tens digit the chapter, the
last digit the place in the chapter. The parts and chapters are listed in
[`toc.json`](toc.json), the short names in [`names.json`](names.json).

## Overview by part

<!-- toc:overview-start -->
- **0xx Start here** (000–099)
  - Orientation: [000 from parameters to a device](000_from_parameters_to_a_device.ipynb), [001 units, scaling and materials](001_units_scaling_materials.ipynb), [002 files for other tools](002_files_for_other_tools.ipynb)
  - Build your own device: [010 build your own device](010_build_your_own_device.ipynb), [011 accelerometer from parts](011_accelerometer_from_parts.ipynb), [012 gyroscope from parts](012_gyroscope_from_parts.ipynb), [013 pressure sensor from parts](013_pressure_sensor_from_parts.ipynb), [014 micromirror from parts](014_micromirror_from_parts.ipynb), [015 design study](015_design_study.ipynb), [016 piezoelectric mirror with torsion bars](016_piezoelectric_mirror_with_torsion_bars.ipynb)
- **1xx Mechanics** (100–199)
  - Springs and modes: [100 beams and springs](100_beams_and_springs.ipynb), [101 folded-beam resonator](101_folded_beam_resonator.ipynb), [102 reduced-order models](102_reduced_order_models.ipynb)
  - Residual stress and package stress: [110 residual stress and buckling](110_residual_stress_buckling.ipynb), [111 film stress and wafer bow](111_film_stress_and_wafer_bow.ipynb), [112 package stress](112_package_stress.ipynb)
  - Plates: [120 plates and membranes](120_plates_and_membranes.ipynb)
  - Strength and stability: [130 stress and strength](130_stress_and_strength.ipynb), [131 fracture probability](131_fracture_probability.ipynb), [132 buckling and large deflection](132_buckling_and_large_deflection.ipynb)
  - Large deflection and contact: [140 large deflection](140_large_deflection_and_snap_through.ipynb), [141 contact and stiction](141_contact_and_stiction.ipynb)
- **2xx Process and masks** (200–299)
  - Making structures: [200 process and cross sections](200_process_and_cross_sections.ipynb), [201 design rules and mask sets](201_design_rules_and_mask_sets.ipynb), [202 deep etching of SOI](202_deep_etching_of_soi.ipynb), [203 processes at a glance](203_processes_at_a_glance.ipynb)
  - Measuring the process: [210 test structures for stress](210_test_structures_for_stress.ipynb)
- **3xx Transducers** (300–399)
  - Electrostatics: [300 parallel plate and pull-in](300_parallel_plate_and_pull_in.ipynb), [301 comb drive](301_comb_drive.ipynb)
  - Damping and noise: [310 damping and thermal noise](310_damping_and_thermal_noise.ipynb)
  - Piezoresistance: [320 piezoresistors and bridge](320_piezoresistors_and_bridge.ipynb)
  - Piezoelectricity: [330 piezoelectric films](330_piezoelectric_films.ipynb)
  - Equivalent circuits: [340 parasitics from the layout](340_parasitics_from_the_layout.ipynb), [341 equivalent circuits in SPICE](341_equivalent_circuits_in_spice.ipynb), [342 reduced models with parasitics](342_reduced_models_with_parasitics.ipynb)
- **4xx Variation and yield** (400–499)
  - Scatter and influences: [400 process scatter and influences](400_process_scatter_influences.ipynb), [401 wafer maps and correlated scatter](401_wafer_maps_correlated_scatter.ipynb), [402 surrogate models](402_surrogate_models.ipynb), [403 influences with interactions](403_influences_with_interactions.ipynb)
  - Design for yield: [410 design against line width](410_design_against_line_width.ipynb), [411 accelerometer for the best yield](411_accelerometer_for_the_best_yield.ipynb)
- **5xx Devices** (500–599)
  - Acceleration: [500 capacitive accelerometer](500_capacitive_accelerometer.ipynb), [501 accelerometer with readout circuit](501_accelerometer_with_readout_circuit.ipynb), [502 yield of the accelerometer](502_yield_of_the_accelerometer.ipynb), [503 shock and stops](503_shock_and_stops.ipynb)
  - Pressure: [510 piezoresistive pressure sensor](510_piezoresistive_pressure_sensor.ipynb), [511 burst pressure](511_burst_pressure.ipynb), [512 pressure sensor in its package](512_pressure_sensor_in_its_package.ipynb)
  - Mirrors: [520 piezoelectric mirror](520_piezoelectric_mirror.ipynb)
  - Rate of rotation: [530 decoupled gyroscope](530_decoupled_gyroscope.ipynb), [531 quadrature error](531_quadrature_error.ipynb)
  - Switches: [540 bistable beam](540_bistable_beam.ipynb), [541 electrostatic switch](541_electrostatic_switch.ipynb)
<!-- toc:overview-end -->

## All notebooks

<!-- toc:table-start -->
### 0xx Start here

| Notebook | Modules | Contents |
|---|---|---|
| [000 from parameters to a device](000_from_parameters_to_a_device.ipynb) | `devices`, `process`, `rom` | a comb-driven resonator from the mask to its response in air |
| [001 units, scaling and materials](001_units_scaling_materials.ipynb) | `units`, `materials` | why small machines are different; film data with sources; anisotropy of silicon |
| [002 files for other tools](002_files_for_other_tools.ipynb) | `layout`, `geometry`, `mesh`, `calculix`, `rom` | GDSII, OASIS, STEP, VTU, MSH, INP, SPICE and JSON, read back by other programs |
| [010 build your own device](010_build_your_own_device.ipynb) | `recipe`, `elements`, `frames` | a device from named parts in Python or YAML, checks that explain mistakes, coupled masses against theory, variants in one file |
| [011 accelerometer from parts](011_accelerometer_from_parts.ipynb) | `recipe`, `rom`, `circuit` | mass, folded springs and fingers step by step; by hand, beams, finite elements; charge amplifier with parasitics in ngspice |
| [012 gyroscope from parts](012_gyroscope_from_parts.ipynb) | `recipe`, `gyro`, `circuit` | L-shaped springs set two frequencies; drive as a resonant circuit; signal and tuning |
| [013 pressure sensor from parts](013_pressure_sensor_from_parts.ipynb) | `recipe`, `plates`, `piezoresistive`, `circuit` | membrane by plate theory, bridge, noise and bandwidth in ngspice, size against linearity |
| [014 micromirror from parts](014_micromirror_from_parts.ipynb) | `recipe`, `fem`, `rom`, `circuit` | torsion bars, tilt and pull-in by hand and with finite elements, linear drive, step response in ngspice |
| [015 design study](015_design_study.ipynb) | `study`, `recipe`, `frames` | four kinds of springs, each with its best sizes; stress drift by hand; check in three dimensions |
| [016 piezoelectric mirror with torsion bars](016_piezoelectric_mirror_with_torsion_bars.ipynb) | `recipe`, `study`, `piezo` | four arrangements after a patent application, tilt by hand, equivalent circuit, smallest voltage for 4°, price of thickness |

### 1xx Mechanics

| Notebook | Modules | Contents |
|---|---|---|
| [100 beams and springs](100_beams_and_springs.ipynb) | `elements`, `frames`, `fem` | cantilever against theory; crab legs, folded flexures and serpentines compared |
| [101 folded-beam resonator](101_folded_beam_resonator.ipynb) | `devices`, `fem`, `calculix` | design for 30 kHz, modes, convergence, second solver |
| [102 reduced-order models](102_reduced_order_models.ipynb) | `reduction`, `rom` | two joined plates: masses on springs, full and reduced model; error against size; modes that avoid each other; beating; a mirror that tilts and sinks |
| [110 residual stress and buckling](110_residual_stress_buckling.ipynb) | `fem`, `frames` | frequency under stress, buckling, folded springs |
| [111 film stress and wafer bow](111_film_stress_and_wafer_bow.ipynb) | `wafer`, `plates` | thermal stress; Stoney's formula and its limits; stress from a measured bow; bow after every step of a process; large bow: bowl and rolled-up wafer |
| [112 package stress](112_package_stress.ipynb) | `package`, `wafer` | bimetal, shear lag and finite elements against measured warpage; choice of glue and carrier; drift of resonators and of the zero of an accelerometer |
| [120 plates and membranes](120_plates_and_membranes.ipynb) | `plates`, `fem` | square membranes against plate theory, tension, stacks of films |
| [130 stress and strength](130_stress_and_strength.ipynb) | `strength`, `fem`, `layout` | principal stresses against Mohr's circle, safety margin per film, corners, stress at holes |
| [131 fracture probability](131_fracture_probability.ipynb) | `strength`, `materials` | weakest link, size effect, prediction of published tests |
| [132 buckling and large deflection](132_buckling_and_large_deflection.ipynb) | `plates` | von Kármán plates against Levy and by hand, critical stress, shape after buckling |
| [140 large deflection](140_large_deflection_and_snap_through.ipynb) | `nonlinear`, `rom`, `devices` | elastica; a beam that must stretch; resonance that leans over; a curved beam that snaps, all against formulas |
| [141 contact and stiction](141_contact_and_stiction.ipynb) | `nonlinear` | beam on a stop, beam lying on the wafer, adhesion from measured free lengths, longest beam that frees itself |

### 2xx Process and masks

| Notebook | Modules | Contents |
|---|---|---|
| [200 process and cross sections](200_process_and_cross_sections.ipynb) | `process` | film stack, step by step cross sections, release, tolerances |
| [201 design rules and mask sets](201_design_rules_and_mask_sets.ipynb) | `drc`, `masks` | rule check, wafer map, alignment marks, files for the mask shop, KLayout |
| [202 deep etching of SOI](202_deep_etching_of_soi.ipynb) | `process`, `fem` | thick single crystal structures, sloped walls, etching from the back |
| [203 processes at a glance](203_processes_at_a_glance.ipynb) | `process`, `plot`, `devices` | the three processes compared, step by step and in labelled cuts through devices |
| [210 test structures for stress](210_test_structures_for_stress.ipynb) | `devices`, `fem` | bridges, rings, pointers and cantilevers that show residual stress |

### 3xx Transducers

| Notebook | Modules | Contents |
|---|---|---|
| [300 parallel plate and pull-in](300_parallel_plate_and_pull_in.ipynb) | `electrostatics`, `rom` | balance, pull-in, motion in time, spring softening, fringing fields |
| [301 comb drive](301_comb_drive.ipynb) | `electrostatics`, `devices` | field between fingers, linear drive, sideways stability |
| [310 damping and thermal noise](310_damping_and_thermal_noise.ipynb) | `damping` | squeeze and slide films, six measured plates, pressure, noise |
| [320 piezoresistors and bridge](320_piezoresistors_and_bridge.ipynb) | `piezoresistive`, `plates` | directions, doping, bridge, the element of the MPX100 against data sheet and COMSOL |
| [330 piezoelectric films](330_piezoelectric_films.ipynb) | `piezo`, `plates` | a measured bimorph, best thickness and electrode, coupling against beam theory, nine materials compared |
| [340 parasitics from the layout](340_parasitics_from_the_layout.ipynb) | `circuit`, `electrostatics` | conductors of a layout, plates, edges and squares by hand, a check in three dimensions, where the capacitance of a sensor goes |
| [341 equivalent circuits in SPICE](341_equivalent_circuits_in_spice.ipynb) | `circuit`, `devices` | schematics and netlists from the masks, motional R, L, C by hand, ngspice, what parasitics do to an accelerometer |
| [342 reduced models with parasitics](342_reduced_models_with_parasitics.ipynb) | `circuit`, `reduction`, `rom` | a filter of two joined plates: one R, L, C per mode by hand, one netlist of modes and layout, current past the plates through a badly grounded wafer; a mirror that tilts and sinks |

### 4xx Variation and yield

| Notebook | Modules | Contents |
|---|---|---|
| [400 process scatter and influences](400_process_scatter_influences.ipynb) | `scatter` | Monte Carlo, yield, which tolerance matters |
| [401 wafer maps and correlated scatter](401_wafer_maps_correlated_scatter.ipynb) | `variation`, `yields`, `masks` | lots, wafers and chips; wafer maps; why an interval needs lots |
| [402 surrogate models](402_surrogate_models.ipynb) | `surrogate`, `variation`, `fem` | 30 finite element runs for 100 000 chips, the error, where it fails, runs from other programs |
| [403 influences with interactions](403_influences_with_interactions.ipynb) | `surrogate`, `yields` | Sobol indices, a known test, correlated variables, from influence to measure |
| [410 design against line width](410_design_against_line_width.ipynb) | `study`, `recipe`, `variation` | a lattice that loses mass as its springs lose stiffness, rule by hand, search for the smallest scatter, what it costs |
| [411 accelerometer for the best yield](411_accelerometer_for_the_best_yield.ipynb) | `study`, `surrogate`, `yields` | yield as the goal of the search, where the reserve goes, check with a surrogate |

### 5xx Devices

| Notebook | Modules | Contents |
|---|---|---|
| [500 capacitive accelerometer](500_capacitive_accelerometer.ipynb) | `devices`, `rom`, `fem`, `scatter` | a complete sensor in the style of US 5,345,824 |
| [501 accelerometer with readout circuit](501_accelerometer_with_readout_circuit.ipynb) | `rom` | the sensor in a half bridge, solved by ngspice |
| [502 yield of the accelerometer](502_yield_of_the_accelerometer.ipynb) | `variation`, `surrogate`, `yields`, `devices` | specification, yield of 750 wafers, causes of loss, better process or better design |
| [503 shock and stops](503_shock_and_stops.ipynb) | `rom`, `devices`, `strength` | shock response spectrum, stops that bounce, landing speed, stress, does it let go again |
| [510 piezoresistive pressure sensor](510_piezoresistive_pressure_sensor.ipynb) | `devices`, `plates`, `piezoresistive`, `yields` | masks, stress, output by hand and in three dimensions, tolerances |
| [511 burst pressure](511_burst_pressure.ipynb) | `plates`, `strength`, `surrogate` | measured membranes, signal against strength, risk as part of the yield |
| [512 pressure sensor in its package](512_pressure_sensor_in_its_package.ipynb) | `package`, `piezoresistive`, `devices` | stress around the cavity, zero of the bridge by hand and in three dimensions, drift with temperature, glass pedestal and soft glue |
| [520 piezoelectric mirror](520_piezoelectric_mirror.ipynb) | `devices`, `piezo`, `frames` | a published mirror, two coupled masses by hand, resonance, steering |
| [530 decoupled gyroscope](530_decoupled_gyroscope.ipynb) | `devices`, `gyro` | modes in motion, two coupled oscillators by hand, bandwidth, noise against a published value, from motion to rate |
| [531 quadrature error](531_quadrature_error.ipynb) | `gyro`, `frames`, `fem` | L springs by hand, 24 measured sensors, every spring of the gyroscope, equal legs, yield, turned crystal |
| [540 bistable beam](540_bistable_beam.ipynb) | `devices`, `nonlinear`, `strength` | two stable positions, energy, when a beam is bistable, stress, scatter of the etch |
| [541 electrostatic switch](541_electrostatic_switch.ipynb) | `devices`, `nonlinear`, `variation` | pull-in against published values, closing, landing and release, energy method by hand, scatter |
<!-- toc:table-end -->

## Running the notebooks

<!-- docs:running-start -->
```bash
pip install -e ".[notebooks]"
jupyter lab notebooks/
```

Each notebook runs in about a minute or less. Some steps use optional tools
and are skipped without them, except where noted:

| Tool | Notebooks | Install with |
|---|---|---|
| gmsh (needed) | 210 test structures for stress | `pip install gmsh`, system library libGLU |
| CalculiX | 002 files for other tools, 101 folded-beam resonator | `apt install calculix-ccx` |
| ngspice | 002 files for other tools, 341 equivalent circuits in SPICE, 342 reduced models with parasitics, 501 accelerometer with readout circuit | `apt install ngspice` |
| KLayout, build123d, meshio | 002 files for other tools, 201 design rules and mask sets | `pip install klayout build123d meshio` |

To run all notebooks and store their outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```
<!-- docs:running-end -->

## License

BSD 3-Clause, see [LICENSE](../LICENSE).
