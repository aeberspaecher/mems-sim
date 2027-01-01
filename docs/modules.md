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

## Two models of the mechanics

`frames` describes beams and rigid plates and answers in milliseconds: use it
to choose dimensions and for Monte Carlo. `fem` resolves the structure in
three dimensions: use it to check, for stress, and wherever a plate bends.

Meshes of bricks (`Mesh.from_solid()`) fit outlines along x and y. Round and
slanted outlines need tetrahedra (`Mesh.from_gmsh()`).

## Your own process

Save a process with `Process.save()`, change the numbers in the JSON file and
read it with `Process.read()`. Film names, mask names and layer numbers are
free; `devices` expects the names of `surface_poly`.
