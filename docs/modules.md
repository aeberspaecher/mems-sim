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

Meshes of bricks (`Mesh.from_solid()`) fit outlines along x and y. Round and
slanted outlines need tetrahedra (`Mesh.from_gmsh()`).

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
free; `devices` expects the names of `surface_poly`.
