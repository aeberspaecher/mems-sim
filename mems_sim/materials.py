"""Materials: elastic constants, density, thermal expansion, permittivity.

`get()` returns a `Material` from ``data/materials.json``; every entry names
its source. Thin film properties depend on the process, so treat the values
as starting points and replace them by measured ones with
`Material.replace()`.

`Strength` says when a material yields or breaks; `strength` works with it.
It depends on surface and etching even more than on the material.

Single crystal silicon is anisotropic. `Material.rotated()` turns the
crystal: `silicon()` gives a (100) wafer whose x axis is along <110> (the
wafer flat, the usual layout direction) or <100>.
"""

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files
from math import gamma

import numpy as np

from .units import GPA, KG_M3

_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def isotropic_stiffness(E, nu):
    """Stiffness matrix of an isotropic material in Voigt notation.

    Parameters
    ----------
    E : float
        Young's modulus [MPa].
    nu : float
        Poisson ratio.

    Returns
    -------
    C : ndarray, shape (6, 6)
        Order xx, yy, zz, yz, xz, xy, with engineering shear strains.
    """
    lam, mu = E*nu/((1 + nu)*(1 - 2*nu)), E/(2*(1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(6), np.arange(6)] += [2*mu]*3 + [mu]*3
    return C


def cubic_stiffness(c11, c12, c44):
    """Stiffness matrix of a cubic crystal along its cube axes.

    Parameters
    ----------
    c11, c12, c44 : float
        Elastic constants [MPa].

    Returns
    -------
    C : ndarray, shape (6, 6)
        Voigt notation.
    """
    C = np.zeros((6, 6))
    C[:3, :3] = c12
    C[np.arange(6), np.arange(6)] = [c11]*3 + [c44]*3
    return C


def hexagonal_stiffness(c11, c12, c13, c33, c44):
    """Stiffness of a hexagonal crystal, or of a film with fibre texture.

    Parameters
    ----------
    c11, c12, c13, c33, c44 : float
        Elastic constants [MPa], the sixfold axis along z.

    Returns
    -------
    C : ndarray, shape (6, 6)
        Voigt order xx, yy, zz, yz, xz, xy, engineering shear strains.
    """
    C = np.diag([c11, c11, c33, c44, c44, (c11 - c12)/2]).astype(float)
    C[0, 1] = C[1, 0] = c12
    C[:2, 2] = C[2, :2] = c13
    return C


def rotate_stiffness(C, R):
    """Stiffness of a rotated body.

    Parameters
    ----------
    C : ndarray, shape (6, 6)
        Stiffness in the axes of the crystal.
    R : ndarray, shape (3, 3)
        Rotation matrix: column j is the crystal axis j in layout axes.

    Returns
    -------
    C : ndarray, shape (6, 6)
        Stiffness in layout axes.
    """
    T = np.empty((3, 3, 3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, m) in enumerate(_VOIGT):
            T[i, j, k, m] = T[j, i, k, m] = T[i, j, m, k] = T[j, i, m, k] = C[a, b]
    T = np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, T)
    return np.array([[T[i, j, k, m] for k, m in _VOIGT] for i, j in _VOIGT])


@dataclass(frozen=True)
class Strength:
    """Strength of a material.

    Parameters
    ----------
    value : float
        Yield strength of a metal. Of a brittle material the characteristic
        strength: the stress at which 63 % of specimens with the surface
        `area` have broken [MPa].
    modulus : float, optional
        Weibull modulus of a brittle material: the larger, the smaller the
        scatter. None for a metal.
    area : float, optional
        Surface under tension in the test [µm²].
    source : str
        Where the numbers come from.
    """

    value: float
    modulus: float | None = None
    area: float | None = None
    source: str = ""

    @property
    def brittle(self):
        """Whether the material breaks instead of yielding."""
        return self.modulus is not None

    def characteristic(self, area):
        """Characteristic strength of a surface of another size.

        Parameters
        ----------
        area : float
            Surface under uniform tension, or the effective area [µm²].

        Returns
        -------
        s : float
            Strength [MPa].
        """
        return self.value*(self.area/np.asarray(area, float))**(1/self.modulus)

    def probability(self, stress, area):
        """Probability that a surface under uniform tension breaks.

        Parameters
        ----------
        stress : float or ndarray
            Tension [MPa].
        area : float
            Surface [µm²].

        Returns
        -------
        P : float or ndarray
            Probability.
        """
        return -np.expm1(-area/self.area*(np.maximum(stress, 0)/self.value)**self.modulus)

    def allowed(self, probability, area):
        """Tension that a surface survives with a given probability of fracture.

        Parameters
        ----------
        probability : float
            Accepted probability of fracture.
        area : float
            Surface [µm²].

        Returns
        -------
        s : float
            Tension [MPa], infinite without a surface under tension.
        """
        if area <= 0:
            return np.inf
        return float(self.characteristic(area)*(-np.log1p(-probability))**(1/self.modulus))

    def mean(self, area):
        """Mean strength of a surface.

        Parameters
        ----------
        area : float
            Surface under uniform tension [µm²].

        Returns
        -------
        s : float
            Mean [MPa].
        """
        return float(self.characteristic(area)*gamma(1 + 1/self.modulus))


@dataclass(frozen=True, eq=False)
class Material:
    """A linear elastic material.

    Parameters
    ----------
    name : str
        Name, also used as the key in meshes and exports.
    C : ndarray, shape (6, 6)
        Stiffness in Voigt notation [MPa].
    rho : float
        Density [kg/µm³].
    cte : float
        Linear thermal expansion [1/K].
    eps_r : float
        Relative permittivity.
    color : str
        Colour in plots.
    source : str
        Where the numbers come from.
    e : ndarray, shape (3, 6), optional
        Piezoelectric stress constants [C/m² = pC/µm²]: the charge
        displacement along x, y, z per strain in Voigt notation. The film is
        polar along z and alike in all directions of the plane.
    eps : ndarray, shape (3,), optional
        Relative permittivity along x, y, z at constant strain, by default
        `eps_r` in all directions.
    strength : Strength, optional
        When it breaks or yields.
    """

    name: str
    C: np.ndarray
    rho: float
    cte: float = 0.0
    eps_r: float = 1.0
    color: str = "#999999"
    source: str = ""
    e: np.ndarray | None = None
    eps: np.ndarray | None = None
    strength: Strength | None = None

    @property
    def e31f(self):
        """Transverse constant of a film that is free to get thicker [C/m²]."""
        C = self.C
        return 0.0 if self.e is None else float(self.e[2, 0] - C[0, 2]/C[2, 2]*self.e[2, 2])

    @property
    def d31(self):
        """In-plane strain of the free film per field along z [µm/V; 1e-6 = 1 pm/V]."""
        return 0.0 if self.e is None else float(np.linalg.solve(self.C, self.e[2])[0])

    def with_d31(self, d31):
        """A piezoelectric material with another transverse effect.

        Parameters
        ----------
        d31 : float
            New value, e.g. from a measurement [µm/V].

        Returns
        -------
        material : Material
            e31 is changed, e33 and e15 are kept.
        """
        if self.e is None:
            raise ValueError(f"{self.name} is not piezoelectric")
        e, C = self.e.copy(), self.C
        e[2, :2] = d31*(C[0, 0] + C[0, 1] - 2*C[0, 2]**2/C[2, 2]) + C[0, 2]/C[2, 2]*e[2, 2]
        return replace(self, e=e)

    def youngs_modulus(self, direction=(1, 0, 0)):
        """Young's modulus for uniaxial stress along a direction.

        Parameters
        ----------
        direction : sequence of 3 floats
            Direction in layout axes (need not be normalized).

        Returns
        -------
        E : float
            Young's modulus [MPa].
        """
        n = np.asarray(direction, float)/np.linalg.norm(direction)
        s = np.array([n[i]*n[j] for i, j in _VOIGT])
        e = np.linalg.solve(self.C, s)              # engineering shear strains
        return 1/(s*e*[1, 1, 1, 1, 1, 1]).sum()

    @property
    def E(self):
        """Young's modulus along x [MPa]."""
        return self.youngs_modulus()

    @property
    def nu(self):
        """Poisson ratio -ε_yy/ε_xx for stress along x."""
        S = np.linalg.inv(self.C)
        return -S[1, 0]/S[0, 0]

    @property
    def shear_modulus(self):
        """Shear modulus in the xy plane [MPa]."""
        return self.C[5, 5]

    @property
    def biaxial_modulus(self):
        """In-plane stress per equal biaxial strain of a free film [MPa]."""
        S = np.linalg.inv(self.C)
        return 1/(S[0, 0] + S[0, 1])

    def rotated(self, angle):
        """The material turned about z (the wafer normal).

        Parameters
        ----------
        angle : float
            Angle of the crystal axes against the layout axes [rad].

        Returns
        -------
        material : Material
            The rotated material.
        """
        c, s = np.cos(angle), np.sin(angle)
        return replace(self, C=rotate_stiffness(self.C, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])))

    def replace(self, E=None, nu=None, **changes):
        """A copy with other values.

        Parameters
        ----------
        E, nu : float, optional
            New isotropic constants [MPa]; a value that is not given is kept.
        **changes
            Other fields, e.g. ``rho``.

        Returns
        -------
        material : Material
            The changed copy.
        """
        if E is not None or nu is not None:
            changes["C"] = isotropic_stiffness(self.E if E is None else E, self.nu if nu is None else nu)
        return replace(self, **changes)

    def scaled(self, factor):
        """A copy with all stiffnesses multiplied by a factor.

        Parameters
        ----------
        factor : float
            Factor on the stiffness matrix.

        Returns
        -------
        material : Material
            The changed copy.
        """
        return replace(self, C=self.C*factor)


@lru_cache(None)
def _database():
    data = json.loads((files("mems_sim")/"data"/"materials.json").read_text(encoding="utf-8"))
    out = {}
    for name, d in data.items():
        C = (cubic_stiffness(*(c*GPA for c in d["cubic_gpa"])) if "cubic_gpa" in d
             else hexagonal_stiffness(*(c*GPA for c in d["hexagonal_gpa"])) if "hexagonal_gpa" in d
             else isotropic_stiffness(d["E_gpa"]*GPA, d["nu"]))
        e = eps = None
        if "e31_e33_e15" in d:
            e31, e33, e15 = d["e31_e33_e15"]
            e = np.array([[0, 0, 0, 0, e15, 0], [0, 0, 0, e15, 0, 0], [e31, e31, e33, 0, 0, 0]], float)
            eps = np.array(d["eps"], float)
        out[name] = Material(name, C, d["density"]*KG_M3, d["cte"], d["eps_r"], d["color"], d["source"], e, eps,
                             Strength(**d["strength"]) if "strength" in d else None)
    return out


def names():
    """Names of the materials in the database.

    Returns
    -------
    names : list of str
        Names that `get()` accepts.
    """
    return list(_database())


def get(name):
    """A material of the database.

    ``"Si"`` is returned for the usual orientation, see `silicon()`.

    Parameters
    ----------
    name : str or Material
        Name; a `Material` is passed through.

    Returns
    -------
    material : Material
        The material.
    """
    if isinstance(name, Material):
        return name
    if name not in _database():
        raise KeyError(f"unknown material {name!r}, the database has {', '.join(names())}")
    return silicon() if name == "Si" else _database()[name]


def silicon(x_axis="110"):
    """Single crystal silicon of a (100) wafer.

    Parameters
    ----------
    x_axis : {"110", "100"}
        Crystal direction along the x axis of the layout.

    Returns
    -------
    material : Material
        Anisotropic silicon.
    """
    if x_axis not in ("110", "100"):
        raise ValueError('x_axis must be "110" or "100"')
    Si = _database()["Si"]
    return Si.rotated(np.pi/4) if x_axis == "110" else Si
