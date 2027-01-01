"""Finite element meshes of a `geometry.Solid`, and mesh files.

`Mesh.from_solid()` needs nothing but the outlines: it lays grid lines
through every vertex, fills the gaps with lines no further apart than `h`
and keeps the bricks inside the material. That is exact for outlines along
x and y, and thin beams need only one brick across their width because the
elements are quadratic (`fem`). Oblique and round outlines become stairs;
use `Mesh.from_gmsh()` for them (tetrahedra, needs gmsh).

The mesh holds the structure that moves. The nodes where it touches one of
the other films of the solid are listed in `Mesh.fixed`.

`Mesh.write()` and `Mesh.read()` go through meshio, so VTU for ParaView, INP
for Abaqus and CalculiX, MSH for Gmsh and many more formats work.
"""

import warnings
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .layout import inside

# meshio and VTK order of the nodes of a brick, as (x, y, z) corners
_HEX = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
HEX_FACES = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
TET_FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


@dataclass
class Mesh:
    """Nodes, elements and what they are made of.

    Parameters
    ----------
    points : ndarray, shape (n, 3)
        Nodes [µm].
    cells : ndarray, shape (m, 8) or (m, 4)
        Bricks (in VTK order) or tetrahedra.
    body : ndarray of int, shape (m,)
        Index into `bodies` for each element.
    bodies : list of geometry.Body
        Material, residual stress and film name.
    fixed : ndarray of int
        Nodes held by the surroundings.
    """

    points: np.ndarray
    cells: np.ndarray
    body: np.ndarray
    bodies: list = field(default_factory=list)
    fixed: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    # ------------------------------------------------------------ making
    @classmethod
    def from_solid(cls, solid, films=None, h=20.0, hz=None, refine=1, keep=None, grade=True):
        """Mesh a solid with bricks.

        For outlines along x and y. Slanted and round edges turn into steps
        that may hang together only at their corners; this gives a warning,
        and `from_gmsh()` is the better choice.

        Parameters
        ----------
        solid : geometry.Solid
            Structure and supports.
        films : str or sequence of str, optional
            The films that move, by default all but ``"support"``. They are
            held where they touch another film.
        h : float or callable
            Largest spacing of the grid lines in x and y [µm], or a function
            of the position ``h(x, axis)`` with axis 0 or 1. A spring needs
            about eight elements along each straight piece for an error of
            the stiffness below 2 %.
        hz : float, optional
            Largest spacing along z, by default one layer per body.
        refine : int
            Split every cell again into this many parts in x and y.
        keep : (float, float), optional
            Keep only the connected piece at this point, e.g. the proof mass
            without the fixed fingers.
        grade : bool
            Add short elements next to the edges of the supports, where a
            film on an anchor gives way a little.

        Returns
        -------
        mesh : Mesh
            The mesh.
        """
        if films is None:
            films = [f for f in solid.films if f != "support"]
        films = [films] if isinstance(films, str) else list(films)
        moving = [b for b in solid.bodies if b.film in films]
        if not moving:
            raise ValueError(f"no body of the films {films}; the solid has {solid.films}")
        rest = [b for b in solid.bodies if b.film not in films]
        if keep is not None:
            moving, rest = _piece(moving, rest, keep)
        P = np.concatenate([p for b in moving for p in b.polygons])
        lo, hi = P.min(0), P.max(0)
        if any((np.abs(np.roll(p, 1, 0) - p).min(1) > 1e-3).any() for b in moving for p in b.polygons):
            warnings.warn("slanted or round edges become steps of bricks, which is too soft; use Mesh.from_gmsh()",
                          stacklevel=2)
        edges = np.concatenate([_corners(p) for p, _ in _contacts(moving, rest)] + [np.zeros((0, 2))])
        V = np.r_[P, edges]
        t = max(b.z1 - b.z0 for b in moving)
        grid = []
        for a in (0, 1):
            v = np.unique(np.round(V[(V[:, a] >= lo[a] - 1e-6) & (V[:, a] <= hi[a] + 1e-6), a], 6))
            if grade:
                # the clamped edge is not rigid: a few short elements next to it
                near = np.unique(np.round(edges[:, a], 6))
                extra = np.concatenate([near + s*t for s in (-1.5, -.5, .5, 1.5)])
                extra = extra[(extra > lo[a]) & (extra < hi[a])]
                if len(extra):
                    v = np.r_[v, extra[np.abs(extra[:, None] - v[None]).min(1) > .24*t]]
            grid.append(_lines(v, h if not callable(h) else (lambda x, a=a: h(x, a)), refine))
        z = np.unique(np.round([q for b in moving for q in (b.z0, b.z1)], 6))
        z = _lines(z, hz or np.inf, 1)
        X, Y = grid
        cx, cy, cz = ((g[1:] + g[:-1])/2 for g in (X, Y, z))
        # not quite the centres: those can lie on the seam of a polygon with a hole and count as outside
        ax, ay = (g[:-1] + q*np.diff(g) for g, q in ((X, .487), (Y, .513)))
        xy = np.stack(np.meshgrid(ax, ay, indexing="ij"), -1).reshape(-1, 2)
        fill = np.full((len(cx), len(cy), len(cz)), -1)
        for i, b in enumerate(moving):
            m = inside(xy, b.polygons).reshape(len(cx), len(cy))
            fill[np.ix_(range(len(cx)), range(len(cy)), (cz > b.z0) & (cz < b.z1))] = np.where(
                m[..., None], i, fill[:, :, (cz > b.z0) & (cz < b.z1)])
        I, J, K = np.nonzero(fill >= 0)
        ny, nz = len(Y), len(z)
        idx = ((I[:, None] + _HEX[:, 0])*ny + J[:, None] + _HEX[:, 1])*nz + K[:, None] + _HEX[:, 2]
        used, cells = np.unique(idx, return_inverse=True)
        cells = cells.reshape(idx.shape)
        points = np.c_[X[used//(ny*nz)], Y[used//nz % ny], z[used % nz]]
        mesh = cls(points, cells, fill[I, J, K], moving)
        if keep is not None:
            mesh = mesh.component(keep)
        mesh.fixed = mesh._touching(rest)
        return mesh

    @classmethod
    def from_gmsh(cls, solid, films=None, h=10.0, h_min=None, keep=None, curvature=12, size=None):
        """Mesh a solid with tetrahedra (needs gmsh).

        Parameters
        ----------
        solid : geometry.Solid
            Structure and supports.
        films : str or sequence of str, optional
            The films that move, as in `from_solid()`.
        h : float
            Largest edge length [µm].
        h_min : float, optional
            Smallest edge length, by default h/10.
        keep : (float, float), optional
            Keep only the connected piece at this point.
        curvature : float
            Not used for polygons with short edges, which set the size
            themselves; kept for smooth outlines.
        size : callable, optional
            Edge length [µm] at a point (x, y, z), to refine corners and
            holes. Lengths stay between `h_min` and `h`.

        Returns
        -------
        mesh : Mesh
            The mesh.
        """
        import gmsh

        from .geometry import loops
        if films is None:
            films = [f for f in solid.films if f != "support"]
        films = [films] if isinstance(films, str) else list(films)
        moving = [b for b in solid.bodies if b.film in films]
        rest = [b for b in solid.bodies if b.film not in films]
        if keep is not None:
            moving, rest = _piece(moving, rest, keep)
        started = not gmsh.isInitialized()
        if started:
            gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("mems")
        try:
            occ = gmsh.model.occ
            vol, owner = [], []
            for i, b in enumerate(moving):
                for outline, holes in loops(b.polygons):
                    rings = []
                    for ring in [outline] + holes:
                        pts = [occ.addPoint(x, y, b.z0) for x, y in ring]
                        rings.append(occ.addCurveLoop([occ.addLine(pts[k - 1], pts[k]) for k in range(len(pts))]))
                    face = occ.addPlaneSurface(rings)
                    out = occ.extrude([(2, face)], 0, 0, b.z1 - b.z0)
                    vol += [t for t in out if t[0] == 3]
                    owner.append(i)
            # print the outlines of the supports on the undersides, so that the mesh has nodes along them
            marks = []
            for polygon, z in _contacts(moving, rest):
                for outline, holes in loops([polygon]):
                    rings = []
                    for ring in [outline] + holes:
                        pts = [occ.addPoint(x, y, z) for x, y in ring]
                        rings.append(occ.addCurveLoop([occ.addLine(pts[k - 1], pts[k]) for k in range(len(pts))]))
                    marks.append((2, occ.addPlaneSurface(rings)))
            parts = occ.fragment(vol, marks)[1][:len(vol)] if len(vol) > 1 or marks else [vol]
            occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h_min or h/10)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
            if size is not None:
                gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
                gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: float(size((x, y, z))))
            gmsh.model.mesh.generate(3)
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            where = {t: i for i, t in enumerate(tags)}
            cells, body = [], []
            for i, part in zip(owner, parts):
                for dim, tag in part:
                    types, _, nodes = gmsh.model.mesh.getElements(dim, tag)
                    for t, n in zip(types, nodes):
                        if t == 4:
                            cells.append(np.array([where[q] for q in n]).reshape(-1, 4))
                            body.append(np.full(len(cells[-1]), i))
        finally:
            gmsh.model.remove()
            if started:
                gmsh.finalize()
        cells, body = np.concatenate(cells), np.concatenate(body)
        used, cells = np.unique(cells, return_inverse=True)
        mesh = cls(np.asarray(xyz).reshape(-1, 3)[used], cells.reshape(-1, 4), body, moving)
        if keep is not None:
            mesh = mesh.component(keep)
        mesh.fixed = mesh._touching(rest)
        return mesh

    def _touching(self, bodies, tol=1e-6):
        """Nodes on the surface of other bodies."""
        from .layout import offset
        hit = np.zeros(len(self.points), bool)
        x, y, z = self.points.T
        for b in bodies:
            m = (z >= b.z0 - tol) & (z <= b.z1 + tol)
            if m.any():
                m[m] = inside(self.points[m, :2], offset(b.polygons, 1e-3))
                hit |= m
        return np.nonzero(hit)[0]

    # ------------------------------------------------------------ parts
    def subset(self, cells):
        """The mesh with some of its elements.

        Parameters
        ----------
        cells : ndarray of bool or int
            Elements to keep.

        Returns
        -------
        mesh : Mesh
            A new mesh.
        """
        c = self.cells[cells]
        used, new = np.unique(c, return_inverse=True)
        fixed = np.nonzero(np.isin(used, self.fixed))[0]
        return Mesh(self.points[used], new.reshape(c.shape), self.body[cells], self.bodies, fixed)

    def components(self):
        """Connected pieces.

        Returns
        -------
        label : ndarray of int, shape (m,)
            Number of the piece of each element.
        """
        n, k = len(self.points), self.cells.shape[1]
        A = sparse.coo_matrix((np.ones(self.cells.size), (np.repeat(self.cells[:, 0], k), self.cells.ravel())), (n, n))
        return connected_components(A, directed=False)[1][self.cells[:, 0]]

    def component(self, xy):
        """The connected piece nearest to a point.

        Parameters
        ----------
        xy : (float, float)
            Point in the plane [µm].

        Returns
        -------
        mesh : Mesh
            A new mesh.
        """
        label = self.components()
        centre = self.points[self.cells].mean(1)[:, :2]
        return self.subset(label == label[np.argmin(((centre - xy)**2).sum(1))])

    def bent(self, shape):
        """The mesh of a part that is made curved, from that of a straight one.

        Bricks follow the curve instead of turning into steps.

        Parameters
        ----------
        shape : callable
            ``shape(x)`` takes positions, shape (n, 3), and returns the new ones.

        Returns
        -------
        mesh : Mesh
            With the same elements; faces across the curve must stay flat.
        """
        return replace(self, points=np.asarray(shape(self.points.copy()), float))

    @property
    def volumes(self):
        """Volume of each element [µm³]."""
        p = self.points[self.cells]
        if p.shape[1] == 4:
            return np.abs(np.linalg.det(p[:, 1:] - p[:, :1]))/6
        # five tetrahedra, exact for flat faces
        return sum(np.abs(np.linalg.det(p[:, [a, b, c]] - p[:, [d]]))/6
                   for a, b, c, d in ((1, 3, 4, 0), (1, 3, 6, 2), (1, 4, 6, 5), (3, 4, 6, 7), (1, 3, 4, 6)))

    @property
    def mass(self):
        """Mass of the meshed structure [kg]."""
        rho = np.array([b.material.rho for b in self.bodies])
        return float((self.volumes*rho[self.body]).sum())

    def surface(self):
        """Outer faces.

        Returns
        -------
        faces : ndarray, shape (k, 4) or (k, 3)
            Node numbers, counterclockwise seen from outside.
        cell : ndarray of int, shape (k,)
            Element behind each face.
        """
        F = HEX_FACES if self.cells.shape[1] == 8 else TET_FACES
        f = self.cells[:, F].reshape(-1, F.shape[1])
        key = np.sort(f, axis=1)
        _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
        i = np.sort(first[count == 1])
        return f[i], i//len(F)

    # ------------------------------------------------------------ files
    def to_meshio(self, **fields):
        """The mesh as a meshio object (needs meshio).

        Parameters
        ----------
        **fields : ndarray
            Values per node (length n) or per element (length m).

        Returns
        -------
        mesh : meshio.Mesh
            Cells carry the field ``body``.
        """
        import meshio
        kind = "hexahedron" if self.cells.shape[1] == 8 else "tetra"
        point = {k: np.asarray(v) for k, v in fields.items() if len(v) == len(self.points)}
        cell = {k: [np.asarray(v)] for k, v in fields.items() if len(v) != len(self.points)}
        return meshio.Mesh(self.points, [(kind, self.cells)], point_data=point,
                           cell_data={"body": [self.body], **cell})

    def write(self, path, **fields):
        """Write a mesh file; the suffix sets the format (needs meshio).

        Parameters
        ----------
        path : str or Path
            File name, e.g. ``"mode.vtu"`` or ``"mesh.inp"``.
        **fields : ndarray
            Values per node or element, for formats that carry them.

        Returns
        -------
        path : str or Path
            The file.
        """
        self.to_meshio(**fields).write(str(path))
        return path

    @classmethod
    def read(cls, path, bodies, body=None, fixed=()):
        """Read a mesh made by another tool (needs meshio).

        Parameters
        ----------
        path : str or Path
            File name.
        bodies : sequence of geometry.Body
            Materials of the elements.
        body : ndarray of int, optional
            Index into `bodies` per element; by default the field ``body`` of
            the file, or 0.
        fixed : sequence of int
            Fixed nodes.

        Returns
        -------
        mesh : Mesh
            The mesh, with bricks or linear tetrahedra.
        """
        import meshio
        m = meshio.read(str(path))
        kind = "hexahedron" if "hexahedron" in m.cells_dict else "tetra"
        cells = m.cells_dict[kind].astype(int)
        if body is None:
            data = m.cell_data_dict.get("body", {})
            body = np.asarray(data[kind], int) if kind in data else np.zeros(len(cells), int)
        return cls(np.asarray(m.points, float), cells, np.asarray(body), list(bodies), np.asarray(fixed, int))


def _piece(moving, rest, xy):
    """Cut the bodies down to the connected outline at a point, and what holds it."""
    from .layout import boolean
    outline = boolean([p for b in moving for p in b.polygons], [], "or")
    hit = [i for i, p in enumerate(outline) if inside([xy], [p])[0]]
    i = hit[0] if hit else int(np.argmin([((p - xy)**2).sum(1).min() for p in outline]))
    piece = [outline[i]]
    cut = [(b, boolean(b.polygons, piece, "and")) for b in moving]
    moving = [replace(b, polygons=p) for b, p in cut if p]
    lo, hi = min(b.z0 for b in moving), max(b.z1 for b in moving)
    cut = [(b, boolean(b.polygons, piece, "and")) for b in rest if b.z1 >= lo - 1e-6 and b.z0 <= hi + 1e-6]
    return moving, [replace(b, polygons=p) for b, p in cut if p]


def _corners(polygon, shortest=.5):
    """Ends of the longer sides along x and y; the arcs that an undercut leaves are dropped."""
    d = np.roll(polygon, -1, 0) - polygon
    straight = (np.abs(d).min(1) < 1e-3) & (np.abs(d).max(1) > shortest)
    return polygon[straight | np.roll(straight, 1)]


def _contacts(moving, rest):
    """Where the undersides of the structure rest on other bodies: (polygon, z)."""
    from .layout import boolean
    return [(p, r.z1) for r in rest for b in moving if abs(r.z1 - b.z0) < 1e-6
            for p in boolean(r.polygons, b.polygons, "and")]


def _lines(values, h, refine):
    """Grid lines through the values, with gaps of at most h between them."""
    v = np.unique(np.round(values, 6))
    v = v[np.r_[True, np.diff(v) > 1e-4]]
    out = [v[:1]]
    for a, b in zip(v[:-1], v[1:]):
        size = h((a + b)/2) if callable(h) else h
        n = max(1, int(np.ceil((b - a)/size - 1e-9)))*refine
        out.append(np.linspace(a, b, n + 1)[1:])
    return np.concatenate(out)
