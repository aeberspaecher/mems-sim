"""Three-dimensional geometry: bodies with vertical walls.

A `Solid` is a list of `Body` objects, each a set of polygons extruded from
z0 to z1 with a material and the residual stress of its film.
`process.Process.build()` makes one from a layout; `extrude()` is the short
way for a single film. `mesh.Mesh.from_solid()` turns it into finite
elements and `Solid.write_step()` into a CAD file.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from . import materials
from .layout import area, as_polygons, offset


@dataclass(frozen=True, eq=False)
class Body:
    """Polygons extruded along z.

    Parameters
    ----------
    polygons : list of ndarray
        Outline in the xy plane [µm].
    z0, z1 : float
        Lower and upper surface [µm].
    material : Material
        The material.
    film : str
        Name of the film the body belongs to.
    stress : float
        Biaxial residual stress of the film before release [MPa], tension
        positive.
    gradient : float
        Change of that stress per thickness, dσ/dz [MPa/µm], zero at the
        middle of the film.
    z_mid : float, optional
        Middle of the film [µm], by default that of the body.
    """

    polygons: list
    z0: float
    z1: float
    material: materials.Material
    film: str = "film"
    stress: float = 0.0
    gradient: float = 0.0
    z_mid: float | None = None

    @property
    def volume(self):
        """Volume [µm³]."""
        return area(self.polygons)*(self.z1 - self.z0)


@dataclass
class Solid:
    """Bodies, some of which move and some of which hold them.

    Parameters
    ----------
    bodies : list of Body
        The bodies; they must not overlap.
    """

    bodies: list = field(default_factory=list)

    def __add__(self, other):
        return Solid(self.bodies + other.bodies)

    @property
    def films(self):
        """Names of the films, from the bottom up."""
        return list(dict.fromkeys(b.film for b in sorted(self.bodies, key=lambda b: b.z0)))

    def select(self, *films):
        """The bodies of some films.

        Parameters
        ----------
        *films : str
            Film names.

        Returns
        -------
        solid : Solid
            The selected bodies.
        """
        return Solid([b for b in self.bodies if b.film in films])

    def without(self, *films):
        """The bodies of all other films.

        Parameters
        ----------
        *films : str
            Film names to leave out.

        Returns
        -------
        solid : Solid
            The remaining bodies.
        """
        return Solid([b for b in self.bodies if b.film not in films])

    def with_stress(self, stress, film=None):
        """The solid with another residual stress.

        Parameters
        ----------
        stress : float
            Biaxial stress [MPa].
        film : str, optional
            Only this film, by default all.

        Returns
        -------
        solid : Solid
            A new solid.
        """
        return Solid([replace(b, stress=stress) if film in (None, b.film) else b for b in self.bodies])

    def volume(self, film=None):
        """Volume of the solid or of a film.

        Parameters
        ----------
        film : str, optional
            Film name, by default everything.

        Returns
        -------
        volume : float
            Volume [µm³].
        """
        return sum(b.volume for b in self.bodies if film in (None, b.film))

    def mass(self, film=None):
        """Mass of the solid or of a film.

        Parameters
        ----------
        film : str, optional
            Film name, by default everything.

        Returns
        -------
        mass : float
            Mass [kg].
        """
        return sum(b.volume*b.material.rho for b in self.bodies if film in (None, b.film))

    def to_build123d(self):
        """The bodies as CAD solids (needs build123d).

        Returns
        -------
        compound : build123d.Compound
            One labelled solid per polygon.
        """
        import build123d as bd
        parts = []
        for b in self.bodies:
            for k, (outline, holes) in enumerate(loops(b.polygons)):
                face = bd.make_face(bd.Polyline(*outline.tolist(), close=True))
                for h in holes:
                    face -= bd.make_face(bd.Polyline(*h.tolist(), close=True))
                solid = bd.extrude(face, amount=b.z1 - b.z0, dir=(0, 0, 1)).moved(bd.Location((0, 0, b.z0)))
                solid.label = f"{b.film}_{k}"
                parts.append(solid)
        return bd.Compound(children=parts, label="mems")

    def write_step(self, path, scale=1.0):
        """Write a STEP file (needs build123d).

        Parameters
        ----------
        path : str or Path
            File name.
        scale : float
            Factor on all lengths. STEP files carry mm, and CAD kernels
            resolve about 1e-6 mm: the default writes 1 µm as 1 mm, 1e-3
            keeps the true size.

        Returns
        -------
        path : str or Path
            The file.
        """
        import build123d as bd
        part = self.to_build123d()
        bd.export_step(part if scale == 1 else part.scale(scale), str(path))
        return path


def loops(polygons):
    """Outlines and holes of polygons, without keyhole cuts.

    Parameters
    ----------
    polygons : sequence of polygons
        Polygons, holes cut open as GDSII needs it.

    Returns
    -------
    loops : list of (ndarray, list of ndarray)
        Outline and holes of each connected piece.
    """
    from .layout import boolean, inside, rect
    solid = boolean(polygons, [], "or")
    if not solid:
        return []
    P = np.concatenate(solid)
    (x0, y0), (x1, y1) = P.min(0), P.max(0)
    w, h = x1 - x0, y1 - y0
    frame = [rect((x0 + x1)/2, (y0 + y1)/2, 3*w, 3*h)]
    # the complement has one piece around everything; the other pieces are the holes
    holes = [q for q in boolean(frame, solid, "not") if q[:, 0].min() > x0 - w/2]
    filled = boolean(solid, holes, "or")
    out = []
    for f in filled:
        mine = [q for q in holes if inside([_interior(q)], [f])[0]]
        out.append((_clean(f), [_clean(q) for q in mine]))
    return out


def _clean(p, tol=1e-6):
    """Drop repeated and collinear vertices."""
    p = p[np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > tol]
    a, b = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
    return p[np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) > tol*np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)]


def _interior(p):
    """A point inside a simple polygon."""
    from .layout import inside
    for i in range(len(p)):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        for q in ((a + b + c)/3, b + 1e-3*((a + c)/2 - b)):
            if inside([q], [p])[0]:
                return q
    return p.mean(0)


def extrude(layout, layer, thickness, material="polySi", gap=2.0, anchor=None, stress=0.0, support="SiO2",
            film=None):
    """A single film above a gap, the short way without a process.

    Parameters
    ----------
    layout : Layout
        The layout.
    layer : str
        Layer of the film.
    thickness : float
        Film thickness [µm].
    material : str or Material
        Material of the film.
    gap : float
        Height of the gap below the film [µm].
    anchor : str, optional
        Layer of the posts that hold the film, by default ``"ANCHOR"`` if
        the layout has it.
    stress : float
        Biaxial residual stress [MPa].
    support : str or Material
        Material of the posts.
    film : str, optional
        Film name, by default the layer name.

    Returns
    -------
    solid : Solid
        Film and posts (film name ``"support"``).
    """
    from .layout import boolean
    anchor = anchor or "ANCHOR"
    bodies = [Body(boolean(layout[layer], [], "or"), gap, gap + thickness, materials.get(material), film or layer,
                   stress)]
    if layout[anchor]:
        bodies.append(Body(boolean(layout[anchor], [], "or"), 0.0, gap, materials.get(support), "support"))
    return Solid(bodies)


__all__ = ["Body", "Solid", "extrude", "loops", "as_polygons", "offset"]
