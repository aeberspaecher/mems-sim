"""Layouts: polygons on named mask layers, and GDSII and OASIS files.

A `Layout` maps layer names to polygons (arrays of x, y in µm) and carries
named `Port` objects, the points where elements connect. Layouts are
immutable in use: every operation returns a new one, and ``a + b`` puts two
on top of each other.

Polygon operations go through gdstk. Files are read and written with a layer
map, name to ``(layer, datatype)``; `process.Process.layermap` has the one
of a process.
"""

import contextlib
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import gdstk
import numpy as np

PRECISION = 1e-4            #: grid of polygon operations [µm]


def as_polygons(shapes):
    """Shapes as a list of vertex arrays.

    Parameters
    ----------
    shapes : gdstk.Polygon, array or sequence of them
        Polygons; an array of shape (n, 2) is one polygon.

    Returns
    -------
    polygons : list of ndarray, shape (n, 2)
        Vertices.
    """
    if isinstance(shapes, gdstk.Polygon):
        return [shapes.points]
    if isinstance(shapes, np.ndarray) and shapes.ndim == 2:
        return [np.asarray(shapes, float)]
    return [p.points if isinstance(p, gdstk.Polygon) else np.asarray(p, float) for p in shapes]


def boolean(a, b, operation):
    """Boolean operation on two sets of polygons.

    Parameters
    ----------
    a, b : sequence of polygons
        The operands.
    operation : {"or", "and", "not", "xor"}
        ``"not"`` is a without b.

    Returns
    -------
    polygons : list of ndarray
        The result; holes are cut open (keyhole polygons).
    """
    a, b = as_polygons(a), as_polygons(b)
    return _boolean(a, b, operation)


@contextlib.contextmanager
def _quiet():
    """gdstk prints its complaints past Python, straight to the error output."""
    try:
        keep = os.dup(2)
    except OSError:                                                     # no error output at all
        yield
        return
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(keep, 2)
        os.close(keep)
        os.close(null)


def _boolean(a, b, operation, depth=0):
    """gdstk sometimes cannot link a hole with the outline around it; then the plane is cut in two."""
    with warnings.catch_warnings(record=True) as found, _quiet():
        warnings.simplefilter("always")
        out = [p.points for p in gdstk.boolean(a, b, operation, precision=PRECISION)]
    if not found:
        return out
    if depth > 8:
        raise RuntimeError("the polygons cannot be combined")
    P = np.concatenate([np.asarray(p) for p in [*a, *b]])
    Q = np.concatenate([np.asarray(p) for p in (b if len(b) else a)])
    axis, (lo, hi) = depth % 2, (P.min(0) - 1, P.max(0) + 1)
    at = (Q[:, axis].min() + Q[:, axis].max())/2 if depth < 2 else (lo[axis] + hi[axis])/2
    out = []
    for low, high in ((lo[axis], at), (at, hi[axis])):
        x0, x1 = lo.copy(), hi.copy()
        x0[axis], x1[axis] = low, high
        half = [np.array([x0, [x1[0], x0[1]], x1, [x0[0], x1[1]]])]
        out += _boolean(_boolean(a, half, "and", depth + 1), _boolean(b, half, "and", depth + 1) if len(b) else [],
                        operation, depth + 1)
    return out


def offset(polygons, distance, join="miter"):
    """Grow or shrink polygons.

    Parameters
    ----------
    polygons : sequence of polygons
        They are merged first.
    distance : float
        Shift of the edges [µm], negative to shrink.
    join : {"miter", "bevel", "round"}
        Shape of the corners.

    Returns
    -------
    polygons : list of ndarray
        The result.
    """
    polygons = as_polygons(polygons)
    if not polygons:
        return []
    merged = boolean(polygons, [], "or")
    if distance < 0 and any(len(np.unique(np.round(p, 4), axis=0)) < len(p) for p in merged):
        # a hole hangs on the outline by a seam, which could open: let the surroundings grow instead
        P = np.concatenate(merged)
        lo, hi = P.min(0) + 2*distance, P.max(0) - 2*distance
        box = [np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])]
        return boolean(box, offset(boolean(box, merged, "not"), -distance, join), "not")
    merged = [gdstk.Polygon(p) for p in merged]
    return [p.points for p in gdstk.offset(merged, distance, join=join, tolerance=2 if join == "miter" else .01,
                                           precision=PRECISION, use_union=True)]


def fillet(polygons, radius, where=None):
    """Round the corners of polygons.

    A sharp inner corner concentrates stress without limit in a linear model,
    so a strength can only be given for a rounded one.

    Parameters
    ----------
    polygons : sequence of polygons
        They are merged first.
    radius : float
        Radius [µm]; where an edge is too short for it, a smaller one.
    where : sequence of polygons, optional
        Only the corners inside these.

    Returns
    -------
    polygons : list of ndarray
        The rounded polygons, for meshes of tetrahedra.
    """
    out = []
    for p in boolean(polygons, [], "or"):
        q = gdstk.Polygon(p)
        hit = np.ones(len(p), bool) if where is None else inside(p, offset(as_polygons(where), 1e-3))
        q.fillet([radius if h else 0.0 for h in hit], tolerance=radius*2e-3)
        out.append(q.points)
    return out


def area(polygons):
    """Area covered by polygons (overlaps count once).

    Parameters
    ----------
    polygons : sequence of polygons
        The polygons.

    Returns
    -------
    area : float
        Area [µm²].
    """
    return float(sum(p.area() for p in gdstk.boolean(as_polygons(polygons), [], "or", precision=PRECISION)))


def inside(points, polygons):
    """Which points lie in any of the polygons.

    Parameters
    ----------
    points : array, shape (n, 2)
        Points [µm].
    polygons : sequence of polygons
        The polygons.

    Returns
    -------
    inside : ndarray of bool, shape (n,)
        True for points inside.
    """
    polygons = as_polygons(polygons)
    points = np.asarray(points, float).reshape(-1, 2)
    if not polygons or not len(points):
        return np.zeros(len(points), bool)
    return np.asarray(gdstk.inside([tuple(p) for p in points], [gdstk.Polygon(p) for p in polygons]))


def rect(cx, cy, w, h):
    """A rectangle about its centre.

    Parameters
    ----------
    cx, cy : float
        Centre [µm].
    w, h : float
        Width along x and height along y [µm].

    Returns
    -------
    polygon : ndarray, shape (4, 2)
        Vertices.
    """
    return np.array([[cx - w/2, cy - h/2], [cx + w/2, cy - h/2], [cx + w/2, cy + h/2], [cx - w/2, cy + h/2]], float)


def disk(cx, cy, radius, inner=0.0, n=64):
    """A disk or ring.

    Parameters
    ----------
    cx, cy : float
        Centre [µm].
    radius, inner : float
        Outer and inner radius [µm].
    n : int
        Number of vertices of the circle.

    Returns
    -------
    polygons : list of ndarray
        One polygon for a disk, a keyhole polygon for a ring.
    """
    a = np.linspace(0, 2*np.pi, n, endpoint=False)
    c = np.c_[np.cos(a), np.sin(a)]
    outer = [[cx, cy] + radius*c]
    return boolean(outer, [[cx, cy] + inner*c], "not") if inner else outer


@dataclass(frozen=True)
class Port:
    """A connection point.

    Parameters
    ----------
    x, y : float
        Position [µm].
    angle : float
        Direction out of the element [rad].
    """

    x: float
    y: float
    angle: float = 0.0

    @property
    def xy(self):
        """Position as an array."""
        return np.array([self.x, self.y])


@dataclass
class Layout:
    """Polygons on named layers, with ports.

    Parameters
    ----------
    layers : dict of str to sequence of polygons, optional
        Polygons by layer name.
    ports : dict of str to Port, optional
        Connection points.
    name : str
        Cell name in files.
    contacts : dict of str to (float, float), optional
        Names of bond pads and other contacts and where to write them in a
        figure [µm].
    """

    layers: dict = field(default_factory=dict)
    ports: dict = field(default_factory=dict)
    name: str = "TOP"
    contacts: dict = field(default_factory=dict)

    def __post_init__(self):
        self.layers = {k: as_polygons(v) for k, v in self.layers.items()}

    def __getitem__(self, layer):
        return self.layers.get(layer, [])

    def __add__(self, other):
        layers = {k: self[k] + other[k] for k in list(self.layers) + [k for k in other.layers if k not in self.layers]}
        return Layout(layers, {**self.ports, **other.ports}, self.name,
                      {**self.contacts, **other.contacts})

    def __radd__(self, other):
        return self if other == 0 else NotImplemented

    def add(self, layer, *shapes):
        """The layout with more polygons.

        Parameters
        ----------
        layer : str
            Layer name.
        *shapes : polygons or sequences of polygons
            What to add.

        Returns
        -------
        layout : Layout
            A new layout.
        """
        return self + Layout({layer: [p for s in shapes for p in as_polygons(s)]})

    def renamed(self, name):
        """The layout with another cell name.

        Parameters
        ----------
        name : str
            New name.

        Returns
        -------
        layout : Layout
            A copy.
        """
        return Layout(self.layers, self.ports, name, self.contacts)

    def transformed(self, dx=0.0, dy=0.0, angle=0.0, mirror_x=False):
        """Mirror, then rotate about the origin, then shift.

        Parameters
        ----------
        dx, dy : float
            Shift [µm].
        angle : float
            Rotation, counterclockwise [rad].
        mirror_x : bool
            Mirror first, x to -x.

        Returns
        -------
        layout : Layout
            A new layout; ports move along.
        """
        c, s = np.round([np.cos(angle), np.sin(angle)], 15)
        M = np.array([[c, -s], [s, c]]) @ np.diag([-1 if mirror_x else 1, 1])
        ports = {}
        for k, p in self.ports.items():
            x, y = M @ p.xy + [dx, dy]
            ports[k] = Port(x, y, (np.pi - p.angle if mirror_x else p.angle) + angle)
        layers = {k: [(q @ M.T + [dx, dy])[::-1 if mirror_x else 1] for q in v] for k, v in self.layers.items()}
        contacts = {k: tuple(float(q) for q in M @ np.asarray(p, float) + [dx, dy]) for k, p in self.contacts.items()}
        return Layout(layers, ports, self.name, contacts)

    def merged(self):
        """The layout with overlapping polygons of each layer united.

        Returns
        -------
        layout : Layout
            A new layout.
        """
        return Layout({k: boolean(v, [], "or") for k, v in self.layers.items() if v}, self.ports, self.name,
                      self.contacts)

    def area(self, layer):
        """Area of a layer.

        Parameters
        ----------
        layer : str
            Layer name.

        Returns
        -------
        area : float
            Area [µm²], overlaps counted once.
        """
        return area(self[layer])

    @property
    def bbox(self):
        """Bounding box ``(x0, y0, x1, y1)`` of all layers [µm]."""
        pts = [p for v in self.layers.values() for p in v]
        if not pts:
            return (0.0, 0.0, 0.0, 0.0)
        P = np.concatenate(pts)
        return (*P.min(0).tolist(), *P.max(0).tolist())

    def cell(self, layermap):
        """The layout as a gdstk cell.

        Parameters
        ----------
        layermap : dict of str to (int, int)
            Layer and datatype of each layer name.

        Returns
        -------
        cell : gdstk.Cell
            The cell.
        """
        missing = [k for k in self.layers if k not in layermap]
        if missing:
            raise KeyError(f"no layer number for {', '.join(missing)}")
        cell = gdstk.Cell(self.name)
        for k, v in self.layers.items():
            cell.add(*(gdstk.Polygon(p, *layermap[k]) for p in v))
        return cell

    def write(self, path, layermap):
        """Write a GDSII or OASIS file (by the suffix .gds or .oas).

        Parameters
        ----------
        path : str or Path
            File name.
        layermap : dict of str to (int, int)
            Layer and datatype of each layer name.

        Returns
        -------
        path : Path
            The file.
        """
        lib = gdstk.Library("mems-sim", unit=1e-6, precision=1e-9)
        lib.add(self.cell(layermap))
        return write_library(lib, path)

    @classmethod
    def read(cls, path, layermap, cell=None):
        """Read a GDSII or OASIS file, flattened.

        Parameters
        ----------
        path : str or Path
            File name.
        layermap : dict of str to (int, int)
            Layer and datatype of each layer name; other layers are named
            ``"layer/datatype"``.
        cell : str, optional
            Cell to read, the top cell by default.

        Returns
        -------
        layout : Layout
            The polygons, in µm whatever the unit of the file.
        """
        reader = gdstk.read_oas if Path(path).suffix.lower() == ".oas" else gdstk.read_gds
        lib = reader(str(path), unit=1e-6)
        if cell is None:
            tops = lib.top_level()
            if len(tops) != 1:
                raise ValueError(f"the file has the top cells {[c.name for c in tops]}, choose one with cell=")
            top = tops[0]
        else:
            top = {c.name: c for c in lib.cells}[cell]
        names = {tuple(v): k for k, v in layermap.items()}
        layers = {}
        for p in top.get_polygons():
            key = (p.layer, p.datatype)
            layers.setdefault(names.get(key, f"{key[0]}/{key[1]}"), []).append(p.points)
        return cls(layers, name=top.name)


def stepped_disk(cx, cy, radius, step):
    """A disk with an outline of steps along x and y, of the right area.

    Meshes of bricks follow such an outline exactly.

    Parameters
    ----------
    cx, cy : float
        Centre [µm].
    radius : float
        Radius [µm].
    step : float
        Size of the steps [µm].

    Returns
    -------
    polygons : list of ndarray
        The disk.
    """
    n = max(int(round(radius/step)), 2)
    y = np.linspace(-radius, radius, 2*n + 1)
    mid = (y[1:] + y[:-1])/2
    half = np.sqrt(radius**2 - mid**2)
    # widths on the same grid as the heights
    half = np.maximum(np.round(half/radius*n), 1)*radius/n
    shape = boolean([rect(cx, cy + m, 2*a, y[1] - y[0]) for m, a in zip(mid, half)], [], "or")
    scale = np.sqrt(np.pi*radius**2/area(shape))
    return [(p - [cx, cy])*scale + [cx, cy] for p in shape]


def write_library(lib, path):
    """Write a gdstk library as GDSII or OASIS.

    Parameters
    ----------
    lib : gdstk.Library
        The library.
    path : str or Path
        File name ending in .gds or .oas.

    Returns
    -------
    path : Path
        The file.
    """
    path = Path(path)
    if path.suffix.lower() == ".oas":
        lib.write_oas(str(path))
    elif path.suffix.lower() == ".gds":
        lib.write_gds(str(path))
    else:
        raise ValueError("the file name must end in .gds or .oas")
    return path
