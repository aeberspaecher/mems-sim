# Modules

![Formats that connect mems-sim with other tools](images/exchange.png)

The chain runs from left to right through a few data types. Enter or leave it
wherever a file format fits.

| Data type | Made by | Used by |
|---|---|---|
| `layout.Layout` | `elements`, `devices`, `Layout.read()` | `process`, `drc`, `masks` |
| `recipe.Recipe` | Python, YAML files, `recipe.load()` | everything a device of `devices` is good for, `study` |
| `geometry.Solid` | `Process.build()`, `geometry.extrude()` | `mesh`, STEP |
| `mesh.Mesh` | `Mesh.from_solid()`, `Mesh.from_gmsh()`, `Mesh.read()` | `fem`, `calculix` |
| `fem.Modes` | `ElasticModel.modes()`, `Frame.modes()` | `rom` |
| `rom.ReducedModel` | `ReducedModel.from_modes()`, `devices` | SPICE, state space |
| `rom.CoupledModel` | `reduction.FullModel.reduce()` from a `Frame` or an `ElasticModel`, or by hand from matrices | SPICE, state space |
| `gyro.RateSensor` | `gyro.analyse()` from a `Frame` or an `ElasticModel`, `devices.Gyroscope` | time signals, SPICE, `surrogate` |
| `circuit.Extraction` | `circuit.extract()` from a `Layout` and a `Process` | `plot.nets()`, `Extraction.circuit()` |
| `circuit.Circuit` | `Extraction.circuit()`, `Device.circuit()` | schematic, SPICE |
| table of deviations | `Variation.sample()`, `design()`, `wafers()`, `read_runs()` | `surrogate`, `yields`, CSV |

## A device from a text file

`recipe` builds a device from named parts. The file is data, so people and programs can write it, and
a formula in it can only calculate. `options` switch between arrangements, `vary` gives ranges, and
`study.optimize()` searches both. `Recipe.model()` picks the mechanics: beams for a mass on
springs, plate theory for a membrane, finite elements for a mirror.

## Two models of the mechanics

`frames` describes beams and rigid plates and answers in milliseconds: use it
to choose dimensions and for Monte Carlo. `fem` resolves the structure in
three dimensions: use it to check, for stress, and wherever a plate bends.
In between, `plates` handles membranes and stacks of films with few unknowns.

Meshes of bricks (`Mesh.from_solid()`) fit outlines along x and y. Round and
slanted outlines need tetrahedra (`Mesh.from_gmsh()`).

Both `fem` and `frames` are linear. `plates.Plate.large()` stretches a plate that
bends by more than about a quarter of its thickness, and follows it after buckling.

## Large deflection and contact

`nonlinear.Nonlinear` takes any `ElasticModel` and finds equilibria where it turns
or stretches. `static()` raises a load, `path()` prescribes a displacement and returns
the load that belongs to it. Use `path()` where something snaps: curved beams, pull-in.
`Wall` is a flat rigid obstacle, `Electrode` an electrode that pulls each patch of the
structure by its own gap.

Results go back to the simple models: `fit_spring()` turns a path into a linear
and a cubic spring constant, and `ReducedModel(cubic=...)` uses them in time, in frequency and in SPICE.
`ReducedModel.transient(stop=..., bounce=...)` adds mechanical stops.

## From a large model to a small one

`rom.ReducedModel` is one mode. `rom.CoupledModel` has several that damping, electrodes or a rotation couple, e.g. the
tilt and the sinking of a mirror. `reduction.FullModel` makes one from finite elements or beams:

```python
full = FullModel(model, {"left": (on_left_plate, "x"), "right": (on_right_plate, "x")})
small = full.reduce(band=200e3, tol=1e-3)     # the smallest model that is good enough up to 200 kHz
print(full.check(small, 200e3))               # frequencies and response against the full model
```

The outputs are all that the small model knows of the large one: name every place where an electrode pulls or a sensor
reads. `check()` measures the error of the reduction, not that of the mesh. `CoupledModel.to_spice()` writes the mechanics alone,
`Extraction.circuit()` puts it into the lines and parasitic capacitors of the layout.

## Design for yield

`study.Robust` wraps the function that measures a device. It moves every tolerance up and down and returns the
scatter, the yield and the `margin`, the distance to the nearest limit in standard deviations.
`study.optimize(..., maximize="margin")` then searches the device with the best yield.

## From stress to strength

`strength` takes stresses as plain arrays with six components per point, or three
for a plate. They can come from `fem`, `plates` or any other program.
`check()` compares each film with the right criterion, `failure_probability()`
gives the risk of a brittle part as a number that fits `surrogate` and `yields`.
The strengths are part of `materials`; measured ones go in as
``Strength(value, modulus, area, source)``.

## From the film to the wafer, from the package to the device

`wafer.Wafer` bends under its films, `wafer.flow()` follows the bow through a `Process`.
`package.Package` is a chip on glue on a carrier. Its results enter the other models in three ways:

- `strain()` goes into `wafer.shifted()`, which returns a `Process` with other film stresses. Every
  device and every `Recipe` takes it, for an even strain,
- `surface_stress()`, or the stress from `solve()`, goes into `piezoresistive` or into
  ``PressureSensor.output(stress=...)``,
- `displacement()` gives the motion of anchors, for the zero of a capacitive sensor.

`ElasticModel.static(temperature=...)` heats any finite element model evenly.

## From stress to voltage and back

`piezoresistive` takes the stress as a function of the position,
``stress(xy)``. It comes from `plates.Plate.stress()`, from `fem` through
`surface_stress()`, or from any other program. `piezo` extends the finite
elements by the electric potential; its modes fit `rom` and its charges a
circuit.

## From motion to rate

`gyro.analyse()` takes any model of `frames` or `fem` and two functions that
select the nodes of the drive part and of the sense part. It holds the drive
motion, adds the Coriolis force and returns a `RateSensor` with few numbers:
frequencies, mass, coupling, quadrature. Measured numbers can go in directly,
``RateSensor(15400, 16600, 1.7e-7, .38, 3.5)``.

## From masks to a circuit

`circuit.extract()` needs only a `Layout` and a `Process`, also for a layout from
a GDSII file. Films with a `resistivity` conduct, films that touch are one
conductor, and a bond pad in `Layout.contacts` gives it its name. Two pads on
one conductor that should be apart show a short circuit. `Extraction.circuit()`
adds the mechanics of a `ReducedModel` or a `CoupledModel`; the names of its electrodes are matched
with conductors. All moving parts are one conductor. Implanted resistors are given as `circuit.Implant`.

`Circuit.to_spice()` writes the nonlinear subcircuit for ngspice,
`Circuit.small_signal()` the linear one around a bias for any SPICE, with one branch of
R, L and C per mode. A `Recipe` takes a model with several modes as `circuit(rom=...)`.

## Names in layouts

`Layout.contacts` holds the names of bond pads, `plot.layout()` writes them
into the picture. `elements.pad(..., name="Mass")` fills it, `plot.tag()` labels
anything else.

## From tolerances to yield

`variation` draws chips, `surrogate` replaces the slow simulation, `yields`
counts. Each step takes plain arrays, so a simulation in another program or
measured chips can enter anywhere:

- `Variation.write_runs()` writes a CSV table of runs, `Variation.read_runs()`
  takes it back with the results as further columns,
- `Variation.evaluate(..., map=pool.map)` spreads the runs over processes,
- `yields.estimate()` and `yields.levels()` accept measured values.

`scatter` is the short way for a first look at one device.

## Processes

Three processes come with the package: `surface_poly`, `soi` and `piezo_soi`. Notebook
[203 (processes at a glance)](notebooks/203_processes_at_a_glance.ipynb) compares them and cuts through devices of each.

## Your own process

Save a process with `Process.save()`, change the numbers in the JSON file and
read it with `Process.read()`. Film names, mask names and layer numbers are
free; `devices` expects the names of `surface_poly`, and the pressure
sensor and the mirror those of `piezo_soi`.
