"""Strength: how far a structure is from breaking, and how likely it breaks.

Metals yield. The von Mises stress against the yield strength decides, and
one number is enough. Silicon, oxide, nitride and aluminium nitride are
brittle at room temperature: they break without warning where the largest
principal stress pulls at a small flaw. Their strength scatters, and a large
surface is weaker than a small one, because it is more likely to have a bad
flaw. The weakest link theory of Weibull describes both::

    P = 1 - exp(-∫ (σ/σ₀)^m dA)

Materials carry a `Strength` with its source (`materials.Material.strength`).

- `principal()` gives principal stresses and directions, `fem.von_mises()`
  the equivalent stress,
- `check()` compares each film of a finite element model with the criterion
  that fits its material,
- `failure_probability()` takes stress at points with an area each. These
  come from `surface_points()` for a mesh, from `plate_points()` for a
  plate, or from any other program,
- `effective_area()` turns a stress field into the area that would be as
  risky under its largest stress.

Flaws are taken to sit at the surface, which holds for etched silicon.
Several tensile principal stresses act independently, and compression does no
harm. Fatigue and the growth of cracks in humid air are left out. At a sharp
corner the stress of a linear model has no limit: it grows with each finer
mesh, and a number from there means nothing. Round the corner
(`layout.fillet()`) before asking for its strength.
"""

from dataclasses import dataclass

import numpy as np

from . import materials
from .fem import von_mises


def principal(stress):
    """Principal stresses and their directions.

    Parameters
    ----------
    stress : ndarray, shape (..., 6) or (..., 3)
        Stress as xx, yy, zz, yz, xz, xy, or xx, yy, xy in a plane.

    Returns
    -------
    value : ndarray, shape (..., 3) or (..., 2)
        Principal stresses, largest first.
    direction : ndarray, shape (..., 3, 3) or (..., 2, 2)
        ``direction[..., k, :]`` is the unit vector of the k-th one.
    """
    s = np.asarray(stress, float)
    plane = s.shape[-1] == 3
    S = s[..., [0, 2, 2, 1]] if plane else s[..., [0, 5, 4, 5, 1, 3, 4, 3, 2]]
    n = 2 if plane else 3
    bad = ~np.isfinite(S).all(-1)
    value, vector = np.linalg.eigh(np.where(bad[..., None], 0.0, S).reshape(s.shape[:-1] + (n, n)))
    value = np.where(bad[..., None], np.nan, value[..., ::-1])
    return value, np.swapaxes(vector, -1, -2)[..., ::-1, :]


def demand(stress, strength):
    """The stress that counts for a material.

    Parameters
    ----------
    stress : ndarray, shape (..., 6) or (..., 3)
        Stress [MPa].
    strength : materials.Strength
        Of the material.

    Returns
    -------
    s : ndarray
        Von Mises stress of a metal, largest tension of a brittle material
        (0 under compression) [MPa].
    """
    s = np.asarray(stress, float)
    if strength.brittle:
        return np.maximum(principal(s)[0][..., 0], 0)
    if s.shape[-1] == 3:
        x, y, xy = np.moveaxis(s, -1, 0)
        return np.sqrt(x**2 - x*y + y**2 + 3*xy**2)
    return von_mises(s)


@dataclass
class Check:
    """Result of `check()` for one film.

    Parameters
    ----------
    film : str
        Name of the film.
    material : str
        Name of its material.
    criterion : str
        ``"von Mises"`` or ``"principal"``.
    stress : float
        Largest stress of this kind [MPa].
    position : ndarray, shape (3,)
        Where it is [µm].
    limit : float
        Yield strength, or for a brittle material the stress that this
        surface survives with the given probability [MPa].
    factor : float
        `limit` divided by `stress`; below 1 the film is at risk.
    """

    film: str
    material: str
    criterion: str
    stress: float
    position: np.ndarray
    limit: float
    factor: float

    def __str__(self):
        return (f"{self.film} ({self.material}): {self.criterion} {self.stress:.0f} MPa, "
                f"limit {self.limit:.0f} MPa, factor {self.factor:.2f}")


def check(model, stress, probability=1e-4):
    """Compare every film of a model with its strength.

    Parameters
    ----------
    model : fem.ElasticModel
        The model.
    stress : ndarray, shape (n, 6)
        Stress at the nodes of its mesh, e.g. from `ElasticModel.stress()`
        [MPa].
    probability : float
        Accepted probability of fracture for a brittle film.

    Returns
    -------
    checks : list of Check
        One per film whose material has a strength, smallest factor first.
    """
    mesh, out = model.mesh, []
    for film in dict.fromkeys(b.film for b in mesh.bodies):
        numbers = [i for i, b in enumerate(mesh.bodies) if b.film == film]
        material = mesh.bodies[numbers[0]].material
        S = material.strength
        if S is None:
            continue
        nodes = np.unique(mesh.cells[np.isin(mesh.body, numbers)])
        s = demand(stress[nodes], S)
        k = int(s.argmax())
        limit = S.value
        if S.brittle:
            at, area = surface_points(mesh, stress, film)
            limit = S.allowed(probability, effective_area(at, area, S.modulus))
        out.append(Check(film, material.name, "principal" if S.brittle else "von Mises", float(s[k]),
                         mesh.points[nodes[k]], float(limit), float(limit/s[k]) if s[k] > 0 else np.inf))
    return sorted(out, key=lambda q: q.factor)


# ------------------------------------------------------------------ weakest link
def _tension(stress, modulus):
    """Largest tension, and the sum over the principal stresses of (σ/σ_max)^m at each point."""
    v = np.maximum(np.nan_to_num(principal(stress)[0]), 0)
    top = v.max(initial=0)
    return top, ((v/top)**modulus).sum(-1) if top > 0 else np.zeros(v.shape[:-1])


def effective_area(stress, area, modulus):
    """Area that is as risky under the largest stress as the whole surface.

    Parameters
    ----------
    stress : ndarray, shape (k, 6) or (k, 3)
        Stress at points of the surface [MPa].
    area : ndarray, shape (k,)
        Area that belongs to each point [µm²].
    modulus : float
        Weibull modulus.

    Returns
    -------
    A : float
        Effective area [µm²], 0 if nothing is under tension.
    """
    return float(_tension(stress, modulus)[1] @ np.asarray(area, float))


def failure_probability(stress, area, strength, load=1.0):
    """Probability that a brittle surface breaks.

    Parameters
    ----------
    stress : ndarray, shape (k, 6) or (k, 3)
        Stress at points of the surface [MPa].
    area : ndarray, shape (k,)
        Area that belongs to each point [µm²].
    strength : materials.Strength
        Of the material.
    load : float or ndarray
        Factors on the stress, for a curve over the load.

    Returns
    -------
    P : float or ndarray
        Probability, shape of `load`.
    """
    if not strength.brittle:
        raise ValueError("a metal yields; compare the von Mises stress with the yield strength")
    top, share = _tension(stress, strength.modulus)
    P = strength.probability(np.asarray(load, float)*top, float(share @ np.asarray(area, float)))
    return float(P) if np.ndim(load) == 0 else P


def surface_points(mesh, stress, film=None):
    """Stress on the surface of a mesh, ready for `failure_probability()`.

    Parameters
    ----------
    mesh : mesh.Mesh
        The mesh.
    stress : ndarray, shape (n, 6)
        Stress at its nodes [MPa].
    film : str, optional
        Only the outer faces of this film.

    Returns
    -------
    stress : ndarray, shape (k, 6)
        Interpolated to points inside the faces.
    area : ndarray, shape (k,)
        Area of each point [µm²].
    """
    faces, cell = mesh.surface()
    if film is not None:
        own = np.array([b.film == film for b in mesh.bodies])[mesh.body[cell]]
        faces = faces[own]
    X, S = mesh.points[faces], np.asarray(stress)[faces]
    if faces.shape[1] == 3:
        N = np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4]])/6
        A = np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)[None]/6
        return np.einsum("qk,fka->qfa", N, S).reshape(-1, 6), np.repeat(A, 3, 0).ravel()
    g, gw = np.polynomial.legendre.leggauss(3)
    points, areas = [], []
    for s, ws in zip((g + 1)/2, gw/2):
        for t, wt in zip((g + 1)/2, gw/2):
            N = np.array([(1 - s)*(1 - t), s*(1 - t), s*t, (1 - s)*t])
            ds, dt = np.array([t - 1, 1 - t, t, -t]), np.array([s - 1, -s, s, 1 - s])
            points.append(np.einsum("k,fka->fa", N, S))
            areas.append(ws*wt*np.linalg.norm(np.cross(np.einsum("k,fkx->fx", ds, X),
                                                       np.einsum("k,fkx->fx", dt, X)), axis=1))
    return np.concatenate(points), np.concatenate(areas)


def plate_points(plate, w, inplane=None, side="both", n=3):
    """Stress on the surfaces of a plate, ready for `failure_probability()`.

    Parameters
    ----------
    plate : plates.Plate
        The plate.
    w : ndarray
        Deflection from `static()` or `large()`.
    inplane : ndarray, optional
        Second result of `large()`.
    side : {"both", "upper", "lower"}
        Which surface.
    n : int
        Points per element and direction.

    Returns
    -------
    stress : ndarray, shape (k, 3)
        xx, yy, xy [MPa].
    area : ndarray, shape (k,)
        Area of each point [µm²].
    """
    if side not in ("both", "upper", "lower"):
        raise ValueError('side is "both", "upper" or "lower"')
    g, gw = np.polynomial.legendre.leggauss(n)
    s, t = (q.ravel() for q in np.meshgrid((g + 1)/2, (g + 1)/2, indexing="ij"))
    weight = np.outer(gw/2, gw/2).ravel()
    low = plate.xy[plate.cells[:, 0]]
    xy = (low[:, None] + np.stack([s, t], 1)[None]*plate.size[:, None]).reshape(-1, 2)
    area = (plate.size.prod(1)[:, None]*weight).ravel()
    bottom = plate.laminates[0].z[0]
    heights = {"upper": [None], "lower": [bottom], "both": [None, bottom]}[side]
    return np.concatenate([plate.stress(w, xy, z, inplane) for z in heights]), np.tile(area, len(heights))


def strength_of(material):
    """Strength of a material.

    Parameters
    ----------
    material : str or Material
        The material.

    Returns
    -------
    strength : materials.Strength
        Its strength.
    """
    m = materials.get(material)
    if m.strength is None:
        raise ValueError(f"no strength is known for {m.name}; give the material one: "
                         "replace(material, strength=Strength(...))")
    return m.strength
