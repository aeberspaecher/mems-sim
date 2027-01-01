"""CalculiX as a second solver.

`write_deck()` writes an input file in the Abaqus format with the mesh,
materials, residual stress, supports and steps: CalculiX runs it, and Abaqus
reads the same keywords. `modes()` and `static()` run CalculiX (the program
``ccx`` must be installed) and return the same results as `fem.ElasticModel`,
so a design can be checked with an independent code::

    ours = ElasticModel(mesh).modes(4)
    theirs = calculix.modes(mesh, 4)

Bricks become C3D20, tetrahedra C3D10. The residual stress enters as a
thermal strain, followed by a modal step on the stressed structure.
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .units import G

_HEX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
_TET_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def available():
    """Whether CalculiX is installed.

    Returns
    -------
    available : bool
        True if the program ``ccx`` is on the path.
    """
    return shutil.which("ccx") is not None


def _quadratic(mesh):
    edges = np.array(_HEX_EDGES if mesh.cells.shape[1] == 8 else _TET_EDGES)
    e = np.sort(mesh.cells[:, edges].reshape(-1, 2), axis=1)
    pairs, inverse = np.unique(e, axis=0, return_inverse=True)
    n = len(mesh.points)
    points = np.r_[mesh.points, mesh.points[pairs].mean(1)]
    cells = np.c_[mesh.cells, n + inverse.reshape(len(mesh.cells), -1)]
    fixed = np.zeros(n, bool)
    fixed[mesh.fixed] = True
    fixed = np.r_[fixed, fixed[pairs].all(1)]
    return points, cells, np.nonzero(fixed)[0]


def write_deck(mesh, path, steps, prestress=True):
    """Write an input deck.

    Parameters
    ----------
    mesh : mesh.Mesh
        The mesh.
    path : str or Path
        File name ending in .inp.
    steps : list of (str, object)
        ``("modes", n)`` or ``("static", (ax, ay, az))`` with the inertial
        load in units of g.
    prestress : bool
        Apply the residual stress of the films first. Gradients over the
        thickness are not supported.

    Returns
    -------
    path : Path
        The file.
    """
    path = Path(path)
    points, cells, fixed = _quadratic(mesh)
    if prestress and any(b.gradient for b in mesh.bodies):
        raise NotImplementedError("the deck carries uniform residual stress only, not gradients")
    stressed = prestress and any(b.stress for b in mesh.bodies)
    kind = "C3D20" if mesh.cells.shape[1] == 8 else "C3D10"
    with open(path, "w", encoding="ascii") as f:
        f.write("** mems-sim; units um, uN, MPa, kg, s\n*NODE, NSET=NALL\n")
        f.writelines(f"{i},{x:.9g},{y:.9g},{z:.9g}\n" for i, (x, y, z) in enumerate(points, 1))
        for b in range(len(mesh.bodies)):
            sel = np.nonzero(mesh.body == b)[0]
            if not len(sel):
                continue
            f.write(f"*ELEMENT, TYPE={kind}, ELSET=BODY{b}\n")
            for e in sel:
                nodes = [str(e + 1)] + [str(q + 1) for q in cells[e]]
                f.write(",".join(nodes[:15]) + ("," if len(nodes) > 15 else "") + "\n")
                if len(nodes) > 15:
                    f.write(",".join(nodes[15:]) + "\n")
        for b, body in enumerate(mesh.bodies):
            if not (mesh.body == b).any():
                continue
            C = body.material.C[np.ix_([0, 1, 2, 5, 4, 3], [0, 1, 2, 5, 4, 3])]       # order 11 22 33 12 13 23
            lower = [C[i, j] for i in range(6) for j in range(i + 1)]
            f.write(f"*MATERIAL, NAME=MAT{b}\n*ELASTIC, TYPE=ANISO\n")
            f.write(",".join(f"{v:.9g}" for v in lower[:8]) + "\n")
            f.write(",".join(f"{v:.9g}" for v in lower[8:16]) + "\n")
            f.write(",".join(f"{v:.9g}" for v in lower[16:]) + "\n")
            f.write(f"*DENSITY\n{body.material.rho:.9e}\n")
            if stressed:
                # eigenstrain of a biaxial stress: -S σ0
                s = np.linalg.solve(body.material.C, [body.stress, body.stress, 0, 0, 0, 0])
                f.write(f"*EXPANSION, TYPE=ORTHO, ZERO=0\n{-s[0]:.9e},{-s[1]:.9e},{-s[2]:.9e}\n")
            f.write(f"*SOLID SECTION, ELSET=BODY{b}, MATERIAL=MAT{b}\n")
        f.write("*NSET, NSET=NFIX\n" + "".join(f"{i + 1},\n" for i in fixed) + "*BOUNDARY\nNFIX,1,3\n")
        if stressed:
            f.write("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL,0\n")
        for name, value in steps:
            if name == "modes":
                if stressed:
                    f.write("*STEP, NLGEOM\n*STATIC\n*TEMPERATURE\nNALL,1\n*END STEP\n*STEP, PERTURBATION\n")
                else:
                    f.write("*STEP\n")
                f.write(f"*FREQUENCY\n{int(value)}\n*NODE FILE\nU\n*END STEP\n")
            elif name == "static":
                a = np.asarray(value, float)
                size = np.linalg.norm(a)
                f.write("*STEP\n*STATIC\n*DLOAD\n")
                for b in range(len(mesh.bodies)):
                    if (mesh.body == b).any():
                        f.write(f"BODY{b},GRAV,{size*G:.9g},{','.join(f'{q:.9g}' for q in a/size)}\n")
                f.write("*NODE PRINT, NSET=NALL\nU\n*END STEP\n")
            else:
                raise ValueError(f"unknown step {name!r}")
    return path


def _run(mesh, steps, prestress, folder):
    if not available():
        raise RuntimeError("CalculiX is not installed (the program ccx is not on the path)")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(folder or tmp)
        write_deck(mesh, d/"job.inp", steps, prestress)
        r = subprocess.run(["ccx", "-i", "job"], cwd=d, capture_output=True, text=True)
        if r.returncode or "*ERROR" in r.stdout:
            raise RuntimeError("CalculiX failed:\n" + r.stdout[-2000:])
        return (d/"job.dat").read_text()


def modes(mesh, n=6, prestress=True, folder=None):
    """Eigenfrequencies with CalculiX.

    Parameters
    ----------
    mesh : mesh.Mesh
        The mesh.
    n : int
        Number of modes.
    prestress : bool
        Include the residual stress of the films.
    folder : str or Path, optional
        Keep the files in this folder.

    Returns
    -------
    frequency : ndarray, shape (n,)
        Eigenfrequencies [Hz].
    """
    text = _run(mesh, [("modes", n)], prestress, folder)
    part = text[text.index("E I G E N V A L U E   O U T P U T"):text.index("P A R T I C I P A T I O N")]
    rows = re.findall(r"^\s+\d+\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s*$", part, re.M)
    return np.array([float(r[2]) for r in rows])


def static(mesh, acceleration, folder=None):
    """Deflection under a uniform inertial load with CalculiX.

    Parameters
    ----------
    mesh : mesh.Mesh
        The mesh.
    acceleration : sequence of 3 floats
        Load in units of g.
    folder : str or Path, optional
        Keep the files in this folder.

    Returns
    -------
    u : ndarray, shape (n, 3)
        Displacement of the nodes of the mesh [µm].
    """
    text = _run(mesh, [("static", acceleration)], False, folder)
    rows = re.findall(r"^\s+(\d+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s+([-\d.E+]+)\s*$", text, re.M)
    u = np.zeros((len(mesh.points), 3))
    for i, *v in rows:
        if int(i) <= len(u):
            u[int(i) - 1] = [float(q) for q in v]
    return u
