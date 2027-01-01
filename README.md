# mems-sim

<!-- docs:about-start -->
mems-sim designs and simulates micro-electromechanical systems (MEMS) in
Python. One set of parameters runs through the whole chain: masks, process,
mechanics, transducer, sensor, tolerances.
<!-- docs:about-end -->

**[Documentation](https://aeberspaecher.github.io/mems-sim/)** with all notebooks and the API reference.

![A capacitive accelerometer from one parameter set: masks, structure after release, sense mode, capacitance, frequency response, influence of tolerances](docs/images/readme_overview.png)

```python
from mems_sim import devices, drc, process

pdk = process.load("surface_poly")                   # film stack, rules, tolerances
sensor = devices.Accelerometer(gap=2.0, plate=(54, 540))

drc.check(sensor.layout, pdk)                        # design rules: []
sensor.layout.write("sensor.gds", pdk.layermap)      # masks
sensor.solid(pdk).write_step("sensor.step")          # built structure, for CAD
sensor.fem(pdk, h=40).modes(4).frequency             # 3D finite elements
rom = sensor.rom(pdk)                                # mass, spring, damper, capacitors
rom.noise()                                          # g/√Hz
rom.to_spice("sensor.sub")                           # for the circuit designer
```

How many chips will be good, and what costs the others? A few dozen runs give a
fast model, and that one makes whole lots:

![Yield of the accelerometer: wafer map, yield of 30 lots, causes of loss, gain when a tolerance is halved](docs/images/yield.png)

The limits and tolerances behind this picture are assumptions, see notebook
[502 (yield of the accelerometer)](notebooks/502_yield_of_the_accelerometer.ipynb).

Sensors and actuators can also be piezoresistive or piezoelectric. Results are
compared with formulas and with published values:

![Pressure sensor and piezoelectric mirror: stress and resistors, output, tilted mirror, frequencies against published values](docs/images/piezo.png)

See notebooks [510 (piezoresistive pressure sensor)](notebooks/510_piezoresistive_pressure_sensor.ipynb)
and [520 (piezoelectric mirror)](notebooks/520_piezoelectric_mirror.ipynb).

Will it hold? Metals yield, silicon breaks at its worst flaw. Stresses, strengths
with their sources and the statistics of fracture, compared with plate theory and
with published tests:

![Strength: stress at a hole, large deflection of a plate against a table, strength of bars with holes, burst pressure of a membrane](docs/images/strength.png)

The burst pressure on the right shows the limit: strengths from the literature were
far too careful for that membrane. See notebook
[511 (burst pressure)](notebooks/511_burst_pressure.ipynb).

Rotation is measured with a vibrating mass. A few nanometres of width in one spring
already look like a fast turn. Folded springs with equally long legs avoid most of it:

![Gyroscope: masks with names, quadrature against the difference of the leg lengths, quadrature against measured sensors](docs/images/gyro.png)

See notebooks [530 (decoupled gyroscope)](notebooks/530_decoupled_gyroscope.ipynb) and
[531 (quadrature error)](notebooks/531_quadrature_error.ipynb).

What does the circuit designer get? The masks also give the electrical side: which
parts are one conductor, the resistance of lines and springs, and the capacitance
of everything that lies on top of or beside something else. Out come a schematic
and netlists for ngspice, nonlinear or with plain R, L and C:

```python
circuit = sensor.circuit(pdk)
circuit.draw(ax)                                     # schematic
circuit.to_spice("sensor.sub")                       # nonlinear, for any voltage
circuit.small_signal(upper=5, lower=5).to_spice("sensor_ac.sub")
```

![Accelerometer: conductors in colours with their capacitance to the wafer, and the equivalent circuit](docs/images/circuit.png)

See notebooks [340 (parasitics from the layout)](notebooks/340_parasitics_from_the_layout.ipynb)
and [341 (equivalent circuits in SPICE)](notebooks/341_equivalent_circuits_in_spice.ipynb).

Is your device not among the built-in ones? Put it together from named parts, in Python or as a text file:

```yaml
name: shuttle
parameters: {L: 150, w: 2}
steps:
  - plate: mass
    size: [100, 100]
    hole: 4
  - path: arm                     # four folded springs
    at: [mass.top, mass.bottom]
    shift: [-44, 44]
    route: [L, outward, 12, back, L - 20]
    width: w
  - anchor: foot
    at: arm.end
  - comb: drive
    at: mass.right
    fingers: 8
```

`python -m mems_sim.recipe shuttle.yaml` checks it and prints its frequencies, and a design study
finds the best arrangement and sizes. See notebooks [010 (build your own device)](notebooks/010_build_your_own_device.ipynb)
and [015 (design study)](notebooks/015_design_study.ipynb).

![One text file, four springs: straight, folded, L-shaped and the flexure](docs/images/recipe.png)

## Modules

| | Modules | What they do |
|---|---|---|
| Design | `layout`, `elements`, `devices`, `recipe`, `study` | polygons on named layers, GDSII and OASIS; springs, combs, plates, anchors, marks; complete devices and test structures; devices of your own from named parts in Python or YAML; the best arrangement and sizes |
| Making | `process`, `drc`, `masks` | deposit, etch, release, tolerances; design rules; wafer, alignment marks, one file per mask |
| Mechanics | `geometry`, `mesh`, `fem`, `frames`, `plates`, `strength`, `materials` | solids and STEP; bricks and tetrahedra; deflection, stress, residual stress, modes, buckling; fast beam model; plates and stacks of films, also with large deflection; principal stress, safety margin, probability of fracture |
| Transducers | `electrostatics`, `piezoresistive`, `piezo`, `damping`, `rom`, `gyro`, `circuit` | capacitance and force, field solution, pull-in; resistors and bridge; coupled finite elements for piezoelectric films; gas films and noise; reduced model in time and frequency; Coriolis force, quadrature and noise of rate sensors; conductors, parasitics and equivalent circuits from the masks |
| Yield | `scatter`, `variation`, `surrogate`, `yields` | quick Monte Carlo; lots, wafers and correlations; fast models from a few runs; influences with interactions; yield with confidence limits |
| Exchange | `calculix`, `plot` | CalculiX as a second solver; figures |

The modules share only plain data types, so each can be used alone:

![Formats: GDSII, OASIS, STEP, VTU, MSH, INP, SPICE, JSON](docs/images/exchange.png)

## Install

```bash
git clone https://github.com/aeberspaecher/mems-sim
cd mems-sim
pip install -e ".[plot,io]"
```

Python 3.11 or later. Extras: `plot` (matplotlib), `io` (mesh files), `cad`
(STEP), `gmsh` (tetrahedra, AGPL), `notebooks`, `docs`, `test`. The core needs
only numpy, scipy, gdstk and scikit-fem, all under permissive licenses.

## Learn

Start with the notebook
[000 from parameters to a device](notebooks/000_from_parameters_to_a_device.ipynb),
or pick one from the [list of 40 notebooks](notebooks/README.md). They are
stored with their figures.

## How far to trust it

<!-- docs:status-start -->
| Part | Checked against | Result |
|---|---|---|
| finite elements | beam theory, clamped beam | within 1 % |
| finite elements with residual stress | CalculiX, same mesh | within 0.5 % |
| beam model | finite elements, five springs | within 4 to 15 % in frequency |
| plates | Timoshenko's series, clamped and hinged square | within 0.1 % with 16 elements per side |
| plates with large deflection | table of Levy (NACA 1942), up to 1.8 thicknesses | within 0.6 % |
| buckling of plates | Timoshenko and Gere | within 0.1 % |
| stress at a hole | fit of Heywood, five sizes | within 2 % |
| fracture, size effect | silicon carbide bars with two kinds of holes (NASA) | 11 and 7 % too low |
| burst pressure of a silicon membrane | 7.8 bar with round, 3.2 bar with sharp edge (Ngo et al. 2008) | 1.1 bar with strengths from bending tests |
| piezoresistive element | data sheet of the MPX100, 60 mV | 43 mV, or 69 mV without the loss by doping |
| pressure sensor | edge stress in a published simulation, 138 MPa | 140 MPa |
| coupled piezoelectric elements | measured bimorph, 116 nm (Sinha et al. 2009) | 103 nm |
| piezoelectric mirror | published simulation of a second design (Meinel et al. 2020) | five frequencies within 2 % |
| electrostatics | plate formulas; fit of Sakurai and Tamaru for a strip | exact; within 6 % |
| parasitic capacitance from the masks | finite volumes in three dimensions, three fingers of 30 µm | 5 to 8 % too low, 16 % for a pair behind another |
| equivalent circuit | ngspice, nonlinear and linear netlist | within 0.01 % |
| gas damping | six measured perforated plates (arXiv:0802.3076) | 6 to 21 % too low |
| accelerometer | published ADXL50 figures | 5.55 N/m (5.6), 60 fF without fringing (60) |
| gyroscope, thermal noise | 1.71 °/h/√Hz, quality "a few thousands" (Tatar et al. 2012) | the same at a quality of 2260 |
| gyroscope, quadrature of L springs | 24 measured sensors, 1210 °/s, frequency not published | 730 to 3600 °/s for 3 to 15 kHz |
| gyroscope, quadrature of folded springs | finite elements; METU 438 °/s for 0.4 µm | within 7 % at unequal legs; 2080 °/s, or 47 °/s with equal legs |
| influences | Ishigami function, exact Sobol indices | within 0.01 |
| confidence of the yield | 600 simulated productions each of 5, 12 and 30 lots | contains the true yield in 92 to 93 % of them (95 % intended) |
| files | KLayout, OpenCascade, meshio, CalculiX, ngspice | same numbers |

The dimensions of the accelerometer were chosen to meet the two published
figures, so that row is a check of consistency, not a prediction. The paper on the
mirror does not give the size of actuators and springs. Three dimensions were
fitted to design 1 for an assumed fourth; design 2 followed from that. With
other values of the fourth the errors reach 6 %. The tip of the actuator moves
by 40 nm/V, against 29 measured.

The springs of the METU gyroscope are published without lengths and shape. The size of
the quadrature is therefore checked, not its exact value.

Limits: linear mechanics (large deflection only for plates, no contact), no fatigue, strengths of other processes than yours, electrostatics in
two dimensions, parasitics that do not change with the motion, rigid plates in the beam model. The process descriptions are
generic. Film data come from a published handbook of 2001 where the file says
so; the other numbers are assumptions, and so is the division of the scatter
among lots, wafers and chips, except for one published furnace measurement. Use the design kit of your foundry for
real masks.
<!-- docs:status-end -->

## Plan

Stages 0 to 6 of the [concept (in German)](docs/konzept/README.md) are built:
foundation, mechanics, process and masks, electrostatics, yield, piezoresistive
and piezoelectric devices, strength and stability, gyroscopes. Next come the
advanced topics (7).

## License

[BSD 3-Clause](LICENSE)
