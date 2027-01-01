# Installation

```bash
git clone https://github.com/aeberspaecher/mems-sim
cd mems-sim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[plot,io]"
```

Python 3.11 or later is needed.

| Extra | Adds | License of the tool |
|---|---|---|
| `plot` | figures (matplotlib) | permissive |
| `io` | mesh files (meshio) | MIT |
| `cad` | STEP files (build123d) | Apache-2.0 |
| `gmsh` | tetrahedra for round outlines | AGPL |
| `notebooks` | JupyterLab | permissive |
| `test`, `docs` | development; `test` includes KLayout | KLayout: GPL |

Two programs are found if they are on the path. On Debian and Ubuntu:

```bash
sudo apt install calculix-ccx ngspice libglu1-mesa   # the last one is for gmsh
```

Run the tests with `pip install -e ".[test,io,cad,gmsh]"` and
`python -m pytest -n auto`. Tests of missing tools are skipped.
