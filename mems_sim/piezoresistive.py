"""Piezoresistors: resistance under stress, bridge, four-terminal elements.

The resistance of silicon changes with stress, by far more than the change
of its shape would do. Three coefficients describe it (`Coefficients`).
`silicon()` has the values of C. S. Smith, Phys. Rev. 94, 42 (1954), for low
doping; for p-type it applies the empirical fit of Harley and Kenny for the
loss of sensitivity at high doping::

    c = silicon("p", doping=3e18)
    c.longitudinal, c.transverse           # for a resistor along <110>

Two models of an element, as for the other transducers:

- `Resistor`: a line with a width; averages the stress along its path,
- `SheetElement`: any shape in the plane with contacts, by a field solution
  with the anisotropic resistivity. It covers four-terminal elements, which
  measure the shear stress with one piece of silicon.

`bridge()` turns four resistors into a voltage. Stress comes as a function
``stress(xy)`` that returns xx, yy, xy in layout axes [MPa]: from
`plates.Plate.stress()` or, through `surface_stress()`, from `fem`.

The wafer is (100) silicon with the x axis along <110>, as usual. Only
stress in the plane counts. Temperature is not included: the values hold at
room temperature.
"""

from dataclasses import dataclass, replace

import numpy as np

from .layout import as_polygons, inside
from .units import KB

_TPA = 1e-5                     # 1e-11/Pa in 1/MPa


@dataclass(frozen=True)
class Coefficients:
    """Piezoresistive coefficients of silicon.

    Parameters
    ----------
    p11, p12, p44 : float
        Coefficients in the axes of the crystal [1/MPa].
    x_axis : {"110", "100"}
        Crystal direction along the x axis of the layout.
    source : str
        Where the numbers come from.
    """

    p11: float
    p12: float
    p44: float
    x_axis: str = "110"
    source: str = ""

    def __post_init__(self):
        if self.x_axis not in ("110", "100"):
            raise ValueError('x_axis must be "110" or "100"')

    def scaled(self, factor):
        """All coefficients times a factor.

        Parameters
        ----------
        factor : float
            The factor.

        Returns
        -------
        coefficients : Coefficients
            A new set.
        """
        return replace(self, p11=self.p11*factor, p12=self.p12*factor, p44=self.p44*factor)

    def change(self, stress):
        """Relative change of the resistivity.

        Parameters
        ----------
        stress : array_like, shape (..., 3)
            xx, yy, xy in layout axes [MPa].

        Returns
        -------
        d : ndarray, shape (..., 2, 2)
            Symmetric tensor Δρ/ρ in layout axes: a resistor along the unit
            vector t changes by t·d·t.
        """
        s = np.asarray(stress, float)
        S = np.stack([s[..., [0, 2]], s[..., [2, 1]]], -2)
        c = np.sqrt(.5) if self.x_axis == "110" else 1.0
        q = np.sqrt(1 - c*c)
        R = np.array([[c, q], [-q, c]])                     # layout to crystal axes
        S = R @ S @ R.T
        d = np.empty(S.shape)
        d[..., 0, 0] = self.p11*S[..., 0, 0] + self.p12*S[..., 1, 1]
        d[..., 1, 1] = self.p11*S[..., 1, 1] + self.p12*S[..., 0, 0]
        d[..., 0, 1] = d[..., 1, 0] = self.p44*S[..., 0, 1]
        return R.T @ d @ R

    @property
    def longitudinal(self):
        """Coefficient for stress along a resistor in x [1/MPa]."""
        return float(self.change([1.0, 0, 0])[0, 0])

    @property
    def transverse(self):
        """Coefficient for stress across a resistor in x [1/MPa]."""
        return float(self.change([0, 1.0, 0])[0, 0])


def doping_factor(doping):
    """Loss of sensitivity of p-type silicon at high doping.

    Parameters
    ----------
    doping : float
        Boron concentration [1/cm³].

    Returns
    -------
    P : float
        Factor on the coefficients, at most 1: log10(1.53e22^a/N^a) with
        a = 0.2014, the fit of Harley and Kenny as given in
        PMC2768329 [N in 1/cm³].
    """
    return float(np.clip(0.2014*np.log10(1.53e22/np.asarray(doping, float)), 0, 1))


def silicon(kind="p", doping=None, x_axis="110"):
    """Coefficients of silicon at room temperature.

    Parameters
    ----------
    kind : {"p", "n"}
        Type of the doping.
    doping : float, optional
        Boron concentration [1/cm³], only for p-type; by default low.
    x_axis : {"110", "100"}
        Crystal direction along the x axis of the layout.

    Returns
    -------
    coefficients : Coefficients
        The values of Smith (1954).
    """
    if kind not in ("p", "n"):
        raise ValueError('kind is "p" or "n"')
    if kind == "n" and doping is not None:
        raise ValueError("the fit for high doping holds for p-type only")
    p = (6.6, -1.1, 138.1) if kind == "p" else (-102.2, 53.4, -13.6)
    c = Coefficients(*(q*_TPA for q in p), x_axis, "C. S. Smith, Phys. Rev. 94, 42 (1954)")
    return c if doping is None else c.scaled(doping_factor(doping))


@dataclass
class Resistor:
    """A resistor along a path.

    Parameters
    ----------
    path : array, shape (k, 2) or list of such arrays
        Centre line [µm]; several pieces are connected in series by leads
        that do not count.
    width : float
        Width [µm].
    sheet : float
        Sheet resistance [Ω].
    """

    path: object
    width: float
    sheet: float = 200.0

    @property
    def pieces(self):
        """List of the centre lines."""
        p = self.path
        return [np.asarray(q, float) for q in (p if np.ndim(p[0]) == 2 else [p])]

    @property
    def resistance(self):
        """Resistance without stress [Ω]; corners count with their full length."""
        return self.sheet*sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in self.pieces)/self.width

    def change(self, stress, coefficients, n=8, across=3):
        """Relative change of the resistance, averaged over the path.

        Parameters
        ----------
        stress : callable
            ``stress(xy)`` returns xx, yy, xy at points [MPa].
        coefficients : Coefficients
            Of the silicon.
        n, across : int
            Points along each straight piece, and across the width.

        Returns
        -------
        r : float
            ΔR/R.
        """
        g, w = np.polynomial.legendre.leggauss(n)
        q, v = np.polynomial.legendre.leggauss(across)
        total = length = 0.0
        for p in self.pieces:
            for a, b in zip(p[:-1], p[1:]):
                L = np.linalg.norm(b - a)
                t = (b - a)/L
                x = (a + b)/2 + g[:, None, None]/2*(b - a) + q[None, :, None]*self.width/2*np.array([-t[1], t[0]])
                d = coefficients.change(stress(x.reshape(-1, 2)))
                r = np.einsum("i,kij,j->k", t, d, t).reshape(n, across)
                total += L*(w @ r @ v)/4
                length += L
        return float(total/length)


def bridge(changes, supply=1.0):
    """Voltage of a full bridge.

    Parameters
    ----------
    changes : sequence of 4 floats
        ΔR/R of the resistors in the order around the bridge. The first and
        third should rise when the others fall.
    supply : float
        Supply voltage [V].

    Returns
    -------
    V : float
        Output voltage [V], without approximation for small changes.
    """
    r1, r2, r3, r4 = 1 + np.asarray(changes, float)
    # supply to r2 and r3, ground below r1 and r4
    return float(supply*(r1/(r1 + r2) - r4/(r3 + r4)))


def thermal_noise(resistance, temperature=300.0):
    """Thermal noise of a resistor, or of a bridge of equal resistors.

    Parameters
    ----------
    resistance : float
        Resistance between the output terminals [Ω].
    temperature : float
        Temperature [K].

    Returns
    -------
    v : float
        Voltage noise density [V/√Hz]. Resistors also have 1/f noise, which
        depends on the quality of the silicon and is not included.
    """
    return float(np.sqrt(4*KB*1e-12*temperature*resistance))


class SheetElement:
    """A thin conducting shape with contacts.

    Parameters
    ----------
    outline : sequence of polygons
        The shape [µm].
    contacts : dict of str to polygons
        Areas that are kept at one potential.
    sheet : float
        Sheet resistance [Ω].
    angle : float
        Direction of the grid [rad]; choose it so that the edges follow the
        grid lines.
    h : float
        Size of the grid cells [µm].
    """

    def __init__(self, outline, contacts, sheet=200.0, angle=0.0, h=1.0):
        from scipy import sparse
        self._sparse = sparse
        c, s = np.cos(angle), np.sin(angle)
        self._R = np.array([[c, -s], [s, c]])               # grid to layout
        shape = [p @ self._R for p in as_polygons(outline)]
        P = np.concatenate(shape)
        lo, hi = P.min(0), P.max(0)
        n = np.maximum(np.round((hi - lo)/h).astype(int), 1)
        X, Y = (np.linspace(lo[a], hi[a], n[a] + 1) for a in (0, 1))
        self._d = np.array([X[1] - X[0], Y[1] - Y[0]])
        mid = np.stack(np.meshgrid((X[1:] + X[:-1])/2, (Y[1:] + Y[:-1])/2, indexing="ij"), -1).reshape(-1, 2)
        i, j = np.nonzero(inside(mid, shape).reshape(*n))
        ny = n[1] + 1
        idx = np.stack([i*ny + j, (i + 1)*ny + j, (i + 1)*ny + j + 1, i*ny + j + 1], 1)
        used, self.cells = np.unique(idx, return_inverse=True)
        self.cells = self.cells.reshape(idx.shape)
        grid = np.c_[X[used//ny], Y[used % ny]]
        self.xy = grid @ self._R.T                          #: nodes in layout axes [µm]
        self.sheet = sheet
        self.contacts = {}
        for name, polygons in contacts.items():
            hit = np.nonzero(inside(self.xy, _grown(polygons)))[0]
            if not len(hit):
                raise ValueError(f"contact {name!r} lies outside the element")
            self.contacts[name] = hit

    def solve(self, voltage, stress=None, coefficients=None):
        """Potential and currents.

        Parameters
        ----------
        voltage : dict of str to float
            Potential of contacts [V]; contacts that are left out carry no
            current and take their own potential.
        stress : callable, optional
            ``stress(xy)`` returns xx, yy, xy at points [MPa].
        coefficients : Coefficients, optional
            Needed with `stress`.

        Returns
        -------
        phi : ndarray, shape (n,)
            Potential of the nodes `xy` [V].
        voltages : dict of str to float
            Potential of every contact [V].
        currents : dict of str to float
            Current into every contact [A].
        """
        sparse = self._sparse
        m, n = len(self.cells), len(self.xy)
        rho = np.tile(np.eye(2), (m, 1, 1))
        if stress is not None:
            d = coefficients.change(stress(self.xy[self.cells].mean(1)))
            rho = rho + self._R.T @ d @ self._R
        sigma = np.linalg.inv(rho)/self.sheet
        K = np.zeros((m, 4, 4))
        g = np.array([.5 - np.sqrt(1/12), .5 + np.sqrt(1/12)])
        for s in g:
            for t in g:
                B = np.array([[-(1 - t), 1 - t, t, -t], [-(1 - s), -s, s, 1 - s]])/self._d[:, None]
                K += B.T @ sigma @ B*self._d.prod()/4
        i, j = np.repeat(self.cells, 4, 1).ravel(), np.tile(self.cells, (1, 4)).ravel()
        K = sparse.coo_matrix((K.ravel(), (i, j)), (n, n)).tocsr()
        column = np.full(n, -1)
        for k, nodes in enumerate(self.contacts.values()):
            column[nodes] = k
        k = len(self.contacts)
        inner = np.nonzero(column < 0)[0]
        column[inner] = k + np.arange(len(inner))
        P = sparse.csr_matrix((np.ones(n), (np.arange(n), column)), (n, k + len(inner)))
        A = (P.T @ K @ P).tocsc()
        names = list(self.contacts)
        known = np.array([names.index(c) for c in voltage])
        free = np.setdiff1d(np.arange(A.shape[0]), known)
        v = np.zeros(A.shape[0])
        v[known] = list(voltage.values())
        from scipy.sparse.linalg import spsolve
        v[free] = spsolve(A[free][:, free], -A[free][:, known] @ v[known])
        I = A @ v
        return P @ v, dict(zip(names, map(float, v[:k]))), dict(zip(names, map(float, I[:k])))


def surface_stress(model, u, z=None, temperature=0.0):
    """The stress at a surface of a finite element model, as a function.

    Parameters
    ----------
    model : fem.ElasticModel
        The model.
    u : ndarray
        Its displacement.
    z : float, optional
        Height of the surface [µm], by default the top of the mesh.
    temperature : float
        Change of the temperature that `u` contains [K].

    Returns
    -------
    stress : callable
        ``stress(xy)`` returns xx, yy, xy in layout axes [MPa], linear
        between the nodes of the mesh.
    """
    from scipy.interpolate import LinearNDInterpolator
    x = model.mesh.points
    z = x[:, 2].max() if z is None else z
    on = np.abs(x[:, 2] - z) < 1e-6
    if on.sum() < 3:
        raise ValueError(f"the mesh has no surface at z = {z}")
    return LinearNDInterpolator(x[on, :2], model.stress(u, temperature=temperature)[on][:, [0, 1, 5]])


def _grown(polygons):
    from .layout import offset
    return offset(as_polygons(polygons), 1e-3)
