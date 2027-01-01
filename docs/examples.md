# Examples

The example notebooks explain the physics and show the modules at work, and
compare the numerics with formulas, other programs or measurements wherever
there are any. They are shown here with their stored outputs;
to run them yourself, see [Running the notebooks](#running-the-notebooks).

The notebooks are numbered in reading order: the hundreds digit is the
part, the tens digit the chapter, the last digit the place in the chapter.

## 0xx Start here

One device from its parameters to the response, the units and materials, the files that connect mems-sim with other tools, and how to build and optimize devices of your own.

### Orientation (000–002)

Read the first notebook for the big picture.

- {doc}`000 From parameters to a device <notebooks/000_from_parameters_to_a_device>`
- {doc}`001 Units, scaling and materials <notebooks/001_units_scaling_materials>`
- {doc}`002 Files for other tools <notebooks/002_files_for_other_tools>`

### Build your own device (010–016)

Put a device together from named parts, in Python or in a text file, and let a design study choose its sizes. Each example is checked by hand and followed to its electrical side.

- {doc}`010 Build your own device <notebooks/010_build_your_own_device>`
- {doc}`011 Accelerometer from parts <notebooks/011_accelerometer_from_parts>`
- {doc}`012 Gyroscope from parts <notebooks/012_gyroscope_from_parts>`
- {doc}`013 Pressure sensor from parts <notebooks/013_pressure_sensor_from_parts>`
- {doc}`014 Micromirror from parts <notebooks/014_micromirror_from_parts>`
- {doc}`015 Design study <notebooks/015_design_study>`
- {doc}`016 Piezoelectric mirror with torsion bars <notebooks/016_piezoelectric_mirror_with_torsion_bars>`

```{toctree}
:hidden:
:caption: 0xx Start here

notebooks/000_from_parameters_to_a_device
notebooks/001_units_scaling_materials
notebooks/002_files_for_other_tools
notebooks/010_build_your_own_device
notebooks/011_accelerometer_from_parts
notebooks/012_gyroscope_from_parts
notebooks/013_pressure_sensor_from_parts
notebooks/014_micromirror_from_parts
notebooks/015_design_study
notebooks/016_piezoelectric_mirror_with_torsion_bars
```

## 1xx Mechanics

Springs, modes, residual stress, plates, strength, large deflection and contact, with fast models and three-dimensional finite elements side by side.

### Springs and modes (100–102)

From a single cantilever to a complete resonator, and from a large model to a small one.

- {doc}`100 Beams and springs <notebooks/100_beams_and_springs>`
- {doc}`101 Folded-beam resonator <notebooks/101_folded_beam_resonator>`
- {doc}`102 Reduced-order models <notebooks/102_reduced_order_models>`

### Residual stress and package stress (110–112)

What the stress of a film does to the wafer and after the release, and what the package adds.

- {doc}`110 Residual stress and buckling <notebooks/110_residual_stress_buckling>`
- {doc}`111 Film stress and wafer bow <notebooks/111_film_stress_and_wafer_bow>`
- {doc}`112 Package stress <notebooks/112_package_stress>`

### Plates (120)

Membranes and stacks of films, compared with plate theory.

- {doc}`120 Plates and membranes <notebooks/120_plates_and_membranes>`

### Strength and stability (130–132)

When a part yields, breaks or buckles.

- {doc}`130 Stress and strength <notebooks/130_stress_and_strength>`
- {doc}`131 Fracture probability <notebooks/131_fracture_probability>`
- {doc}`132 Buckling and large deflection <notebooks/132_buckling_and_large_deflection>`

### Large deflection and contact (140–141)

What happens when a part turns, stretches, snaps or touches.

- {doc}`140 Large deflection <notebooks/140_large_deflection_and_snap_through>`
- {doc}`141 Contact and stiction <notebooks/141_contact_and_stiction>`

```{toctree}
:hidden:
:caption: 1xx Mechanics

notebooks/100_beams_and_springs
notebooks/101_folded_beam_resonator
notebooks/102_reduced_order_models
notebooks/110_residual_stress_buckling
notebooks/111_film_stress_and_wafer_bow
notebooks/112_package_stress
notebooks/120_plates_and_membranes
notebooks/130_stress_and_strength
notebooks/131_fracture_probability
notebooks/132_buckling_and_large_deflection
notebooks/140_large_deflection_and_snap_through
notebooks/141_contact_and_stiction
```

## 2xx Process and masks

From drawn polygons to a built structure and to the files for the mask shop.

### Making structures (200–203)

Film stacks, design rules, mask sets and deep etching.

- {doc}`200 Process and cross sections <notebooks/200_process_and_cross_sections>`
- {doc}`201 Design rules and mask sets <notebooks/201_design_rules_and_mask_sets>`
- {doc}`202 Deep etching of SOI <notebooks/202_deep_etching_of_soi>`
- {doc}`203 Processes at a glance <notebooks/203_processes_at_a_glance>`

### Measuring the process (210)

Structures that make the residual stress visible.

- {doc}`210 Test structures for stress <notebooks/210_test_structures_for_stress>`

```{toctree}
:hidden:
:caption: 2xx Process and masks

notebooks/200_process_and_cross_sections
notebooks/201_design_rules_and_mask_sets
notebooks/202_deep_etching_of_soi
notebooks/203_processes_at_a_glance
notebooks/210_test_structures_for_stress
```

## 3xx Transducers

Electrostatic, piezoresistive and piezoelectric transducers, the gas that damps the motion, and the circuit that a sensor is for its electronics.

### Electrostatics (300–301)

Closing gaps and sliding combs.

- {doc}`300 Parallel plate and pull-in <notebooks/300_parallel_plate_and_pull_in>`
- {doc}`301 Comb drive <notebooks/301_comb_drive>`

### Damping and noise (310)

Gas films, compared with measurements.

- {doc}`310 Damping and thermal noise <notebooks/310_damping_and_thermal_noise>`

### Piezoresistance (320)

Stress becomes a voltage.

- {doc}`320 Piezoresistors and bridge <notebooks/320_piezoresistors_and_bridge>`

### Piezoelectricity (330)

Voltage becomes motion, and motion becomes charge.

- {doc}`330 Piezoelectric films <notebooks/330_piezoelectric_films>`

### Equivalent circuits (340–342)

Lines, pads and the moving mass as a netlist for the circuit designer.

- {doc}`340 Parasitics from the layout <notebooks/340_parasitics_from_the_layout>`
- {doc}`341 Equivalent circuits in SPICE <notebooks/341_equivalent_circuits_in_spice>`
- {doc}`342 Reduced models with parasitics <notebooks/342_reduced_models_with_parasitics>`

```{toctree}
:hidden:
:caption: 3xx Transducers

notebooks/300_parallel_plate_and_pull_in
notebooks/301_comb_drive
notebooks/310_damping_and_thermal_noise
notebooks/320_piezoresistors_and_bridge
notebooks/330_piezoelectric_films
notebooks/340_parasitics_from_the_layout
notebooks/341_equivalent_circuits_in_spice
notebooks/342_reduced_models_with_parasitics
```

## 4xx Variation and yield

How the tolerances of the process spread a device, which one matters, and how many chips are good.

### Scatter and influences (400–403)

Monte Carlo, lots and wafers, fast models for slow simulations, and the ranking of influences.

- {doc}`400 Process scatter and influences <notebooks/400_process_scatter_influences>`
- {doc}`401 Wafer maps and correlated scatter <notebooks/401_wafer_maps_correlated_scatter>`
- {doc}`402 Surrogate models <notebooks/402_surrogate_models>`
- {doc}`403 Influences with interactions <notebooks/403_influences_with_interactions>`

### Design for yield (410–411)

The search of the design study with the scatter of the process as its goal.

- {doc}`410 Design against line width <notebooks/410_design_against_line_width>`
- {doc}`411 Accelerometer for the best yield <notebooks/411_accelerometer_for_the_best_yield>`

```{toctree}
:hidden:
:caption: 4xx Variation and yield

notebooks/400_process_scatter_influences
notebooks/401_wafer_maps_correlated_scatter
notebooks/402_surrogate_models
notebooks/403_influences_with_interactions
notebooks/410_design_against_line_width
notebooks/411_accelerometer_for_the_best_yield
```

## 5xx Devices

Complete sensors, a mirror and switches.

### Acceleration (500–503)

A capacitive sensor, its circuit, its yield and a fall.

- {doc}`500 Capacitive accelerometer <notebooks/500_capacitive_accelerometer>`
- {doc}`501 Accelerometer with readout circuit <notebooks/501_accelerometer_with_readout_circuit>`
- {doc}`502 Yield of the accelerometer <notebooks/502_yield_of_the_accelerometer>`
- {doc}`503 Shock and stops <notebooks/503_shock_and_stops>`

### Pressure (510–512)

A membrane with four resistors, its strength and its package.

- {doc}`510 Piezoresistive pressure sensor <notebooks/510_piezoresistive_pressure_sensor>`
- {doc}`511 Burst pressure <notebooks/511_burst_pressure>`
- {doc}`512 Pressure sensor in its package <notebooks/512_pressure_sensor_in_its_package>`

### Mirrors (520)

Tilting light with aluminium nitride.

- {doc}`520 Piezoelectric mirror <notebooks/520_piezoelectric_mirror>`

### Rate of rotation (530–531)

A vibrating mass feels the Coriolis force, and every flaw of its springs.

- {doc}`530 Decoupled gyroscope <notebooks/530_decoupled_gyroscope>`
- {doc}`531 Quadrature error <notebooks/531_quadrature_error>`

### Switches (540–541)

Devices that jump on purpose.

- {doc}`540 Bistable beam <notebooks/540_bistable_beam>`
- {doc}`541 Electrostatic switch <notebooks/541_electrostatic_switch>`

```{toctree}
:hidden:
:caption: 5xx Devices

notebooks/500_capacitive_accelerometer
notebooks/501_accelerometer_with_readout_circuit
notebooks/502_yield_of_the_accelerometer
notebooks/503_shock_and_stops
notebooks/510_piezoresistive_pressure_sensor
notebooks/511_burst_pressure
notebooks/512_pressure_sensor_in_its_package
notebooks/520_piezoelectric_mirror
notebooks/530_decoupled_gyroscope
notebooks/531_quadrature_error
notebooks/540_bistable_beam
notebooks/541_electrostatic_switch
```

## Running the notebooks

```{include} ../notebooks/README.md
:start-after: <!-- docs:running-start -->
:end-before: <!-- docs:running-end -->
```
