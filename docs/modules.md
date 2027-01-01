# Modules

![Formats that connect mems-sim with other tools](images/exchange.png)

The chain runs from left to right through a few data types. Enter or leave it
wherever a file format fits.

| Data type | Made by | Used by |
|---|---|---|
| `layout.Layout` | `elements`, `devices`, `Layout.read()` | `process`, `drc`, `masks` |
| `geometry.Solid` | `Process.build()`, `geometry.extrude()` | `mesh`, STEP |
| `mesh.Mesh` | `Mesh.from_solid()`, `Mesh.from_gmsh()`, `Mesh.read()` | `fem`, `calculix` |
| `fem.Modes` | `ElasticModel.modes()`, `Frame.modes()` | `rom` |
| `rom.ReducedModel` | `ReducedModel.from_modes()`, `devices` | SPICE, state space |
| table of deviations | `Variation.sample()`, `design()`, `wafers()`, `read_runs()` | `surrogate`, `yields`, CSV |

## Two models of the mechanics

`frames` describes beams and rigid plates and answers in milliseconds: use it
to choose dimensions and for Monte Carlo. `fem` resolves the structure in
three dimensions: use it to check, for stress, and wherever a plate bends.
In between, `plates` handles membranes and stacks of films with few unknowns.

Meshes of bricks (`Mesh.from_solid()`) fit outlines along x and y. Round and
slanted outlines need tetrahedra (`Mesh.from_gmsh()`).

Both `fem` and `frames` are linear. `plates.Plate.large()` is the exception: it
stretches the plate when it bends by more than about a quarter of its thickness,
and it follows a plate after buckling.

## From stress to strength

`strength` takes stresses as plain arrays with six components per point, or three
for a plate. They can come from `fem`, `plates` or any other program.
`check()` compares each film with the right criterion, `failure_probability()`
gives the risk of a brittle part as a number that fits `surrogate` and `yields`.
The strengths are part of `materials`; measured ones go in as
``Strength(value, modulus, area, source)``.

## From stress to voltage and back

`piezoresistive` takes the stress as a function of the position,
``stress(xy)``. It comes from `plates.Plate.stress()`, from `fem` through
`surface_stress()`, or from any other program. `piezo` extends the finite
elements by the electric potential; its modes fit `rom` and its charges a
circuit.

## From tolerances to yield

`variation` draws chips, `surrogate` replaces the slow simulation, `yields`
counts. Each step takes plain arrays, so a simulation in another program or
measured chips can enter anywhere:

- `Variation.write_runs()` writes a CSV table of runs, `Variation.read_runs()`
  takes it back with the results as further columns,
- `Variation.evaluate(..., map=pool.map)` spreads the runs over processes,
- `yields.estimate()` and `yields.levels()` accept measured values.

`scatter` is the short way for a first look at one device.

## Your own process

Save a process with `Process.save()`, change the numbers in the JSON file and
read it with `Process.read()`. Film names, mask names and layer numbers are
free; `devices` expects the names of `surface_poly`, and the pressure
sensor and the mirror those of `piezo_soi`.
