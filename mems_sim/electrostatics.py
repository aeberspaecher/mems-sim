"""Capacitance, electrostatic force and pull-in.

`Capacitor` objects give the capacitance of a transducer as a function of
the displacement, with first and second derivative:

- `ParallelPlate`: a plate above an electrode, or a finger beside another,
- `CombDrive`: fingers that slide into each other,
- `Sum`: several of them on one electrode, `Scaled`: a share of one.

The force at the voltage V is V²C'(x)/2 and the spring constant changes by
-V²C''(x)/2. `equilibrium()` and `pull_in()` solve the balance with a
mechanical spring.

`CrossSection` solves Laplace's equation in a cross section with finite
elements. It gives the capacitance matrix per length including all fringing
fields, which the formulas above only estimate.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse.linalg import splu

from .units import EPS0


class Capacitor:
    """Base class: capacitance as a function of the displacement x."""

    def C(self, x=0.0):
        """Capacitance [pF].

        Parameters
        ----------
        x : float or ndarray
            Displacement [µm].

        Returns
        -------
        C : float or ndarray
            Capacitance.
        """
        raise NotImplementedError

    def dC(self, x=0.0):
        """Derivative dC/dx [pF/µm].

        Parameters
        ----------
        x : float or ndarray
            Displacement [µm].

        Returns
        -------
        dC : float or ndarray
            Derivative.
        """
        raise NotImplementedError

    def d2C(self, x=0.0):
        """Second derivative [pF/µm²].

        Parameters
        ----------
        x : float or ndarray
            Displacement [µm].

        Returns
        -------
        d2C : float or ndarray
            Derivative.
        """
        raise NotImplementedError

    def force(self, V, x=0.0):
        """Force towards larger x [µN].

        Parameters
        ----------
        V : float
            Voltage [V].
        x : float
            Displacement [µm].

        Returns
        -------
        F : float
            Force.
        """
        return V**2*self.dC(x)/2

    def softening(self, V, x=0.0):
        """Electrostatic spring constant, negative for attraction [N/m].

        Parameters
        ----------
        V : float
            Voltage [V].
        x : float
            Displacement [µm].

        Returns
        -------
        k : float
            To be added to the mechanical spring constant.
        """
        return -V**2*self.d2C(x)/2

    def __add__(self, other):
        return Sum([self, other])

    #: largest displacement at which the model holds [µm]
    limit = np.inf


@dataclass
class ParallelPlate(Capacitor):
    """Plate that moves towards an electrode.

    Parameters
    ----------
    area : float
        Overlap area, of all plates together [µm²].
    gap : float
        Gap at rest [µm].
    direction : {1, -1}
        1 if a positive displacement closes the gap.
    fringe : float
        Constant part that does not change with the gap [pF].
    factor : float
        Correction of the area for fringing fields.
    eps_r : float
        Relative permittivity of the gap.
    """

    area: float
    gap: float
    direction: int = 1
    fringe: float = 0.0
    factor: float = 1.0
    eps_r: float = 1.0

    def __post_init__(self):
        self.limit = self.gap if self.direction > 0 else np.inf
        self._a = EPS0*self.eps_r*self.area*self.factor

    def C(self, x=0.0):
        """See `Capacitor.C()`."""
        return self._a/(self.gap - self.direction*x) + self.fringe

    def dC(self, x=0.0):
        """See `Capacitor.dC()`."""
        return self.direction*self._a/(self.gap - self.direction*x)**2

    def d2C(self, x=0.0):
        """See `Capacitor.d2C()`."""
        return 2*self._a/(self.gap - self.direction*x)**3

    def spice(self, x):
        """Capacitance and derivative as SPICE expressions.

        Parameters
        ----------
        x : str
            Expression for the displacement [µm].

        Returns
        -------
        C, dC : str
            Expressions [pF], [pF/µm].
        """
        g = f"({self.gap:.9g}-({self.direction})*{x})"
        return f"({self._a:.9g}/{g}+{self.fringe:.9g})", f"(({self.direction})*{self._a:.9g}/({g}*{g}))"


@dataclass
class CombDrive(Capacitor):
    """Interdigitated comb, see `elements.comb_drive()`.

    Parameters
    ----------
    n : int
        Number of moving fingers; each has two gaps.
    thickness : float
        Film thickness [µm].
    gap : float
        Gap between the fingers [µm].
    overlap : float
        Overlap at rest [µm].
    direction : {1, -1}
        1 if a positive displacement increases the overlap.
    fringe : float
        Constant capacitance [pF].
    factor : float
        Correction for fringing fields above and below the fingers; see
        `comb_factor()`.
    """

    n: int
    thickness: float
    gap: float
    overlap: float
    direction: int = 1
    fringe: float = 0.0
    factor: float = 1.0

    def __post_init__(self):
        self._s = 2*self.n*EPS0*self.thickness/self.gap*self.factor

    def C(self, x=0.0):
        """See `Capacitor.C()`."""
        return self._s*(self.overlap + self.direction*x) + self.fringe

    def dC(self, x=0.0):
        """See `Capacitor.dC()`."""
        return self.direction*self._s*np.ones_like(x, float) if np.ndim(x) else self.direction*self._s

    def d2C(self, x=0.0):
        """See `Capacitor.d2C()`."""
        return np.zeros_like(x, float) if np.ndim(x) else 0.0

    def spice(self, x):
        """See `ParallelPlate.spice()`."""
        return (f"({self._s:.9g}*({self.overlap:.9g}+({self.direction})*{x})+{self.fringe:.9g})",
                f"({self.direction*self._s:.9g})")


@dataclass
class Sum(Capacitor):
    """Capacitors in parallel.

    Parameters
    ----------
    parts : list of Capacitor
        The parts.
    """

    parts: list = field(default_factory=list)

    def __post_init__(self):
        self.limit = min((p.limit for p in self.parts), default=np.inf)

    def C(self, x=0.0):
        """See `Capacitor.C()`."""
        return sum(p.C(x) for p in self.parts)

    def dC(self, x=0.0):
        """See `Capacitor.dC()`."""
        return sum(p.dC(x) for p in self.parts)

    def d2C(self, x=0.0):
        """See `Capacitor.d2C()`."""
        return sum(p.d2C(x) for p in self.parts)

    def spice(self, x):
        """See `ParallelPlate.spice()`."""
        C, d = zip(*(p.spice(x) for p in self.parts))
        return "(" + "+".join(C) + ")", "(" + "+".join(d) + ")"


@dataclass
class Scaled(Capacitor):
    """A share or a multiple of a capacitor.

    Parameters
    ----------
    part : Capacitor
        The capacitor.
    factor : float
        Factor on its capacitance.
    """

    part: Capacitor
    factor: float

    def __post_init__(self):
        self.limit = self.part.limit

    def C(self, x=0.0):
        """See `Capacitor.C()`."""
        return self.factor*self.part.C(x)

    def dC(self, x=0.0):
        """See `Capacitor.dC()`."""
        return self.factor*self.part.dC(x)

    def d2C(self, x=0.0):
        """See `Capacitor.d2C()`."""
        return self.factor*self.part.d2C(x)

    def spice(self, x):
        """See `ParallelPlate.spice()`."""
        return tuple(f"({self.factor:.9g}*{q})" for q in self.part.spice(x))


# ---------------------------------------------------------------- balance with a spring
def tilting_plate(width, inner, outer, gap, lever, direction=1, factor=1.0, n=6):
    """Plate that turns above an electrode, as a capacitor of the height of its edge.

    Each strip of the plate is a parallel plate whose gap changes with its
    distance from the axis. The integral over the strips, which is
    ε b/θ ln((g - θ a₁)/(g - θ a₂)), is done with Gauss points. So the result
    works like any other capacitor, also in `rom` and in SPICE.

    Parameters
    ----------
    width : float
        Length of the electrode along the axis [µm].
    inner, outer : float
        Distances of its edges from the axis [µm], not negative.
    gap : float
        Gap of the level plate [µm].
    lever : float
        Distance from the axis at which the displacement is measured [µm].
    direction : {1, -1}
        1 if a positive displacement closes the gap.
    factor : float
        Correction of the area, for holes or fringing fields.
    n : int
        Number of Gauss points.

    Returns
    -------
    capacitor : Sum
        The capacitor.
    """
    if not 0 <= inner < outer:
        raise ValueError("the electrode needs 0 <= inner < outer")
    s, weight = np.polynomial.legendre.leggauss(n)
    arm = (inner + outer + s*(outer - inner))/2/lever
    strip = weight/2*(outer - inner)*width
    return Sum([ParallelPlate(a/q, gap/q, direction, factor=factor) for a, q in zip(strip, arm)])


def voltage_at(k, capacitor, x, load=0.0):
    """Voltage that holds a displacement.

    Parameters
    ----------
    k : float
        Spring constant [N/m].
    capacitor : Capacitor
        The transducer.
    x : float or ndarray
        Displacement [µm].
    load : float
        Further force towards larger x [µN].

    Returns
    -------
    V : float or ndarray
        Voltage [V], nan where the force would have to push.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(2*(k*np.asarray(x) - load)/capacitor.dC(x))


def pull_in(k, capacitor, load=0.0, n=2000):
    """Pull-in: the largest voltage with a stable position.

    Parameters
    ----------
    k : float
        Spring constant [N/m].
    capacitor : Capacitor
        The transducer; it must close a gap.
    load : float
        Further force [µN].
    n : int
        Points of the search.

    Returns
    -------
    V : float
        Pull-in voltage [V], infinity if nothing snaps in.
    x : float
        Displacement at pull-in [µm].
    """
    if not np.isfinite(capacitor.limit):
        return np.inf, np.nan
    x0 = load/k
    if x0 >= capacitor.limit:
        return 0.0, x0
    x = x0 + (capacitor.limit - x0)*np.linspace(0, 1, n + 1)[1:-1]
    V = voltage_at(k, capacitor, x, load)
    i = int(np.nanargmax(V))
    lo, hi = x[max(i - 1, 0)], x[min(i + 1, len(x) - 1)]
    r = minimize_scalar(lambda q: -voltage_at(k, capacitor, q, load), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-10*capacitor.limit})
    return float(-r.fun), float(r.x)


def equilibrium(k, capacitor, V, load=0.0):
    """Stable position at a voltage.

    Parameters
    ----------
    k : float
        Spring constant [N/m].
    capacitor : Capacitor
        The transducer.
    V : float
        Voltage [V].
    load : float
        Further force [µN].

    Returns
    -------
    x : float
        Displacement [µm], nan above the pull-in voltage.
    """
    def balance(x):
        return k*x - load - capacitor.force(V, x)
    Vp, xp = pull_in(k, capacitor, load)
    if V > Vp:
        return np.nan
    x0 = load/k
    if np.isfinite(xp):
        return float(brentq(balance, x0, xp + 1e-12)) if balance(xp) > 0 else float(xp)
    # no gap closes: the force grows at most linearly
    step = max(abs(capacitor.force(V, x0))/k, 1e-12)
    lo, hi = x0 - 2*step, x0 + 2*step
    while balance(lo)*balance(hi) > 0:
        lo, hi = lo - step, hi + step
    return float(brentq(balance, lo, hi))


def strip_capacitance(width, thickness, gap):
    """Capacitance per length of a strip above a ground plane, with fringing.

    The fit of Sakurai and Tamaru (IEEE Trans. Electron Devices 30, 183,
    1983), made for interconnects; compare it with `CrossSection`.

    Parameters
    ----------
    width, thickness, gap : float
        Section of the strip and its height above the plane [µm].

    Returns
    -------
    C : float
        Capacitance per length [pF/µm].
    """
    return EPS0*(1.15*width/gap + 2.80*(thickness/gap)**0.222)


# ---------------------------------------------------------------- field solution
@dataclass
class CrossSection:
    """Electrostatics of conductors with rectangular sections.

    The sides of the box are mirrors (no field crosses them), which also
    describes one period of a symmetric comb; a side named in `ground` is at
    0 V.

    Parameters
    ----------
    conductors : dict of str to list of (x0, z0, x1, z1)
        Rectangles [µm] of each conductor.
    box : (float, float, float, float)
        Limits of the field ``(x0, z0, x1, z1)`` [µm].
    ground : tuple of {"bottom", "top", "left", "right"}
        Sides of the box at 0 V. The charge on them is not part of the
        matrix; it follows from the sum of a row.
    dielectrics : list of (x0, z0, x1, z1, eps_r)
        Rectangles filled with an insulator.
    h : float, optional
        Smallest cell, next to edges [µm], by default 1/12 of the smallest
        feature.
    """

    conductors: dict
    box: tuple
    ground: tuple = ("bottom",)
    dielectrics: list = field(default_factory=list)
    h: float | None = None

    def __post_init__(self):
        from skfem import Basis, BilinearForm, ElementQuad2, MeshQuad
        rects = [r for v in self.conductors.values() for r in v]
        x0, z0, x1, z1 = self.box
        X = [x0, x1] + [q for r in rects + self.dielectrics for q in (r[0], r[2])]
        Z = [z0, z1] + [q for r in rects + self.dielectrics for q in (r[1], r[3])]
        gx, gz = (_graded(np.clip(v, a, b), self.h) for v, a, b in ((X, x0, x1), (Z, z0, z1)))
        m = MeshQuad.init_tensor(gx, gz)
        c = m.p[:, m.t].mean(1)
        inside = np.zeros(c.shape[1], bool)
        for r in rects:
            inside |= (c[0] > r[0]) & (c[0] < r[2]) & (c[1] > r[1]) & (c[1] < r[3])
        eps = np.ones(c.shape[1])
        for r in self.dielectrics:
            eps[(c[0] > r[0]) & (c[0] < r[2]) & (c[1] > r[1]) & (c[1] < r[3])] = r[4]
        keep = np.nonzero(~inside)[0]
        m, eps = m.restrict(keep), eps[keep]
        self.basis = Basis(m, ElementQuad2(), intorder=4)
        e = eps[:, None]
        self._K = BilinearForm(lambda u, v, w: EPS0*e*(u.grad[0]*v.grad[0] + u.grad[1]*v.grad[1])).assemble(
            self.basis).tocsr()
        X = self.basis.doflocs
        tol = 1e-7*max(x1 - x0, z1 - z0)
        self._on = {}
        for name, rs in self.conductors.items():
            hit = np.zeros(X.shape[1], bool)
            for r in rs:
                hit |= (X[0] > r[0] - tol) & (X[0] < r[2] + tol) & (X[1] > r[1] - tol) & (X[1] < r[3] + tol)
            self._on[name] = np.nonzero(hit)[0]
        side = {"bottom": X[1] < z0 + tol, "top": X[1] > z1 - tol, "left": X[0] < x0 + tol, "right": X[0] > x1 - tol}
        zero = np.zeros(X.shape[1], bool)
        for s in self.ground:
            zero |= side[s]
        self._zero = np.nonzero(zero)[0]
        fixed = np.unique(np.concatenate([self._zero] + list(self._on.values())))
        self._free = np.setdiff1d(np.arange(X.shape[1]), fixed)
        self._lu = splu(self._K[self._free][:, self._free].tocsc())

    def potential(self, **voltages):
        """Potential for given voltages.

        Parameters
        ----------
        **voltages : float
            Voltage of each conductor [V], 0 if not given.

        Returns
        -------
        phi : ndarray
            Potential at the nodes of `basis` [V].
        """
        phi = np.zeros(self._K.shape[0])
        for name, V in voltages.items():
            phi[self._on[name]] = V
        phi[self._free] = -self._lu.solve(self._K[self._free] @ phi)
        return phi

    def capacitance_matrix(self):
        """Maxwell capacitance matrix per length.

        Returns
        -------
        C : ndarray, shape (n, n)
            Charge on conductor i per volt on conductor j [pF/µm]; off the
            diagonal the entries are negative. Order as in `conductors`.
        """
        names = list(self.conductors)
        phi = np.array([self.potential(**{n: 1.0}) for n in names])
        return phi @ (self._K @ phi.T)

    def capacitance(self, a, b=None):
        """Capacitance between two conductors, or of one to ground.

        Parameters
        ----------
        a, b : str
            Names; without b the capacitance to the grounded sides.

        Returns
        -------
        C : float
            Capacitance per length [pF/µm], positive.
        """
        C, names = self.capacitance_matrix(), list(self.conductors)
        i = names.index(a)
        return float(C[i].sum() if b is None else -C[i, names.index(b)])

    def grid(self, phi):
        """Potential on the corners of the mesh, for plots.

        Parameters
        ----------
        phi : ndarray
            Solution of `potential()`.

        Returns
        -------
        x, z : ndarray, shape (n,)
            Corners [µm].
        triangles : ndarray, shape (m, 3)
            Triangles for ``matplotlib.tricontourf``.
        value : ndarray, shape (n,)
            Potential [V].
        """
        m = self.basis.mesh
        t = m.t.T
        return m.p[0], m.p[1], np.r_[t[:, [0, 1, 2]], t[:, [0, 2, 3]]], phi[self.basis.nodal_dofs[0]]


def _graded(values, h=None, grow=1.35):
    """Grid lines through the values, fine next to them and coarse between."""
    v = np.unique(np.round(values, 9))
    h = h or np.diff(v).min()/12
    out = [v[:1]]
    for a, b in zip(v[:-1], v[1:]):
        half, s, d = [], h, 0.0
        while d + s < (b - a)/2:
            d += s
            half.append(d)
            s *= grow
        half = np.array(half)*(b - a)/2/(half[-1] + s/2) if half else np.zeros(0)
        out.append(np.r_[a + half, b - half[::-1], b])
    return np.unique(np.concatenate(out))


def comb_factor(width, thickness, gap, height=None, h=None):
    """Fringing factor of a comb from the field in its cross section.

    Parameters
    ----------
    width, thickness, gap : float
        Section of the fingers and gap between them [µm].
    height : float, optional
        Height above a ground plane [µm]; by default there is none.
    h : float, optional
        Smallest cell [µm].

    Returns
    -------
    factor : float
        Capacitance between neighbouring fingers over ε₀ t/g, for
        `CombDrive`.
    """
    # half a moving and half a fixed finger, mirrored at both sides
    z = height if height is not None else 6*(thickness + gap + width)
    top = z + thickness + 6*(thickness + gap + width)
    s = CrossSection({"a": [(0, z, width/2, z + thickness)],
                      "b": [(width/2 + gap, z, width + gap, z + thickness)]},
                     (0, 0, width + gap, top), ground=("bottom",) if height is not None else (), h=h)
    return s.capacitance("a", "b")/(EPS0*thickness/gap)
