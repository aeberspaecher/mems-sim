"""Thin plates of several films: the fast model for membranes and actuators.

`Laminate` is a stack of films. It knows its bending stiffness, its neutral
plane, its tension from residual stress, how a free piece of it stretches and
curls under residual stress and temperature, and the bending moment that a
voltage across a piezoelectric film makes. `Plate` is a plate of one or more
laminates with finite elements for thin plates (bicubic, conforming)::

    si = Laminate([("Si", 20.0)])
    p = Plate([rect(0, 0, 1000, 1000)], si, h=100)
    w = p.static(pressure=0.1)               # MPa
    p.stress(w, [[450, 0]])                  # at the upper surface
    p.modes(4).frequency

It solves pressure, acceleration, voltage, residual tension and modes in
milliseconds. `fem` and `piezo` check it in three dimensions.

`static()` is linear: it holds while the deflection stays below about a
quarter of the thickness. Beyond that the plate stretches and becomes
stiffer, and `large()` takes over (von Kármán's theory, with edges that
cannot move inwards). Under compression a plate buckles: `buckling()` gives
the stress, `large()` the shape afterwards. Shear deformation is left out, which matters when the span is less
than about 20 thicknesses. Edges are rigid clamps, hinges or free; the film
slides freely in its plane except in `large()`, so a stress gradient or a
voltage bends the plate but does not tension it.

Outlines along x and y are exact; others become steps.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from . import materials
from .fem import _splu
from .layout import as_polygons, inside
from .mesh import _lines
from .units import G

_P = [0, 1, 5]                  # in-plane components of the Voigt notation
_Z = [2, 3, 4]


class Laminate:
    """A stack of films.

    Parameters
    ----------
    layers : sequence of tuple
        From the bottom up: material, thickness [µm] and, if wanted, the
        biaxial residual stress [MPa].
    offset : float
        Height of the lower surface [µm]. It matters only where laminates
        with different layers join: give all of them the same reference.

    Attributes
    ----------
    A, B, D : ndarray, shape (3, 3)
        Stiffness against stretching, coupling, and bending about z = 0.
    bending : ndarray, shape (3, 3)
        Bending stiffness when the plate may slide in its plane [µN µm].
    tension : float
        Force per width from residual stress if the edges hold it [N/m].
    mass : float
        Mass per area [kg/µm²].
    """

    def __init__(self, layers, offset=0.0):
        self.layers = [(materials.get(q[0]), float(q[1]), float(q[2]) if len(q) > 2 else 0.0) for q in layers]
        self.z = offset + np.r_[0, np.cumsum([t for _, t, _ in self.layers])]
        self.Q = [_plane_stress(m.C) for m, _, _ in self.layers]
        a, b = self.z[:-1], self.z[1:]
        self.A = sum(q*(v - u) for q, u, v in zip(self.Q, a, b))
        self.B = sum(q*(v**2 - u**2)/2 for q, u, v in zip(self.Q, a, b))
        self.D = sum(q*(v**3 - u**3)/3 for q, u, v in zip(self.Q, a, b))
        self.bending = self.D - self.B @ np.linalg.solve(self.A, self.B)
        self.tension = float(sum(s*t for _, t, s in self.layers))
        self.mass = float(sum(m.rho*t for m, t, _ in self.layers))

    @classmethod
    def of(cls, process, films, offset=0.0):
        """The films of a process.

        Parameters
        ----------
        process : Process
            Gives thickness, material and residual stress.
        films : sequence of str
            Film names from the bottom up.
        offset : float
            Height of the lower surface [µm].

        Returns
        -------
        laminate : Laminate
            The stack.
        """
        steps = [process.film(f) for f in films]
        return cls([(s.material, s.thickness, s.stress) for s in steps], offset)

    @property
    def thickness(self):
        """Total thickness [µm]."""
        return self.z[-1] - self.z[0]

    @property
    def neutral(self):
        """Height of the neutral plane for bending along x [µm]."""
        return float(self.B[0, 0]/self.A[0, 0])

    def piezo_moment(self, layer=None):
        """Bending moment per width and voltage.

        The voltage is that of the upper against the lower side of the film.

        Parameters
        ----------
        layer : int, optional
            Number of the piezoelectric layer, by default the only one.

        Returns
        -------
        m : ndarray, shape (3,)
            Moments for the curvatures along x, y and the twist [µN/V],
            about the neutral plane.
        """
        i = self._piezo(layer)
        m, t, _ = self.layers[i]
        e = m.e[2, _P] - m.C[np.ix_(_P, _Z)] @ np.linalg.solve(m.C[np.ix_(_Z, _Z)], m.e[2, _Z])
        mid = (self.z[i] + self.z[i + 1])/2
        return e*mid - self.B @ np.linalg.solve(self.A, e)

    def capacitance(self, layer=None):
        """Capacitance per area of a piezoelectric layer, held flat.

        Parameters
        ----------
        layer : int, optional
            Number of the piezoelectric layer, by default the only one.

        Returns
        -------
        c : float
            Capacitance per area [pF/µm²].
        """
        from .units import EPS0
        i = self._piezo(layer)
        m, t, _ = self.layers[i]
        # the film is free to get thicker, which adds a little to the permittivity
        return float(EPS0*m.eps[2] + m.e[2, _Z] @ np.linalg.solve(m.C[np.ix_(_Z, _Z)], m.e[2, _Z]))/t

    def _piezo(self, layer):
        have = [i for i, (m, _, _) in enumerate(self.layers) if m.e is not None]
        if layer is None:
            if len(have) != 1:
                raise ValueError(f"{len(have)} piezoelectric layers: say which")
            return have[0]
        if layer not in have:
            raise ValueError(f"layer {layer} is not piezoelectric")
        return layer

    def curvature(self, voltage=0.0, layer=None):
        """Curvature of a free piece of the laminate.

        Parameters
        ----------
        voltage : float
            Voltage of the upper against the lower side of the layer [V].
        layer : int, optional
            Number of the piezoelectric layer.

        Returns
        -------
        kappa : ndarray, shape (3,)
            Curvatures -w_xx, -w_yy and -2 w_xy [1/µm].
        """
        return -np.linalg.solve(self.bending, self.piezo_moment(layer))*voltage

    def _held(self, temperature):
        """Stress of each layer while the laminate is held flat [MPa]."""
        return [s*np.array([1, 1, 0]) - q @ [1, 1, 0]*m.cte*temperature
                for (m, _, s), q in zip(self.layers, self.Q)]

    def free_state(self, temperature=0.0):
        """How a free piece stretches and curls by its residual stress and a change of the temperature.

        Classical theory of laminates: for two layers it is Timoshenko's
        bimetal, for a thin film on a thick wafer Stoney's formula.

        Parameters
        ----------
        temperature : float
            Change of the temperature [K].

        Returns
        -------
        strain : ndarray, shape (3,)
            Strain xx, yy, xy at z = 0, thermal expansion included.
        kappa : ndarray, shape (3,)
            Curvatures -w_xx, -w_yy and -2 w_xy [1/µm].
        """
        held, a, b = self._held(temperature), self.z[:-1], self.z[1:]
        N = sum(s*(v - u) for s, u, v in zip(held, a, b))
        M = sum(s*(v**2 - u**2)/2 for s, u, v in zip(held, a, b))
        q = np.linalg.solve(np.block([[self.A, self.B], [self.B, self.D]]), -np.r_[N, M])
        return q[:3], q[3:]

    def layer_stress(self, strain, kappa, temperature=0.0):
        """Stress at the lower and the upper surface of every layer.

        Parameters
        ----------
        strain, kappa : ndarray, shape (3,)
            From `free_state()`.
        temperature : float
            Change of the temperature that they contain [K].

        Returns
        -------
        stress : ndarray, shape (layers, 2, 3)
            xx, yy, xy [MPa], residual stress included.
        """
        return np.array([[s + q @ (strain + z*np.asarray(kappa)) for z in (u, v)]
                         for s, q, u, v in zip(self._held(temperature), self.Q, self.z[:-1], self.z[1:])])


def _plane_stress(C):
    """In-plane stiffness of a film whose surface carries no stress."""
    return C[np.ix_(_P, _P)] - C[np.ix_(_P, _Z)] @ np.linalg.solve(C[np.ix_(_Z, _Z)], C[np.ix_(_Z, _P)])


@dataclass
class PlateModes:
    """Eigenmodes of a plate.

    Parameters
    ----------
    frequency : ndarray, shape (k,)
        Eigenfrequencies [Hz]; negative if the plate has buckled.
    shape : ndarray, shape (k, 4 n)
        Mode shapes in the coordinates of `Plate.static()`, with unit modal
        mass.
    """

    frequency: np.ndarray
    shape: np.ndarray


class Plate:
    """A thin plate.

    Parameters
    ----------
    outline : sequence of polygons
        The part that moves [µm].
    laminate : Laminate
        Its films.
    patches : sequence of (polygons, Laminate)
        Parts with other films, e.g. below an electrode; later ones win.
    h : float or callable
        Largest element [µm], or a function of the position ``h(x, axis)``
        with axis 0 or 1, e.g. to refine the edges for `large()`.
    edge : {"clamped", "hinged", "free"}
        What holds the rim.
    hold : sequence of polygons, optional
        Only the rim inside these polygons is held, the rest is free.
    mirror : dict of str to float, optional
        Planes of symmetry, such as ``{"x": 0.0, "y": 0.0}`` for a quarter of
        the plate. A free plate with both planes stands on their crossing,
        so that `static()` and `large()` can solve it.

    Attributes
    ----------
    xy : ndarray, shape (n, 2)
        Nodes [µm].
    """

    def __init__(self, outline, laminate, patches=(), h=50.0, edge="clamped", hold=None, mirror=None):
        if edge not in ("clamped", "hinged", "free"):
            raise ValueError(f"unknown edge {edge!r}")
        outline = as_polygons(outline)
        patches = [(as_polygons(p), q) for p, q in patches]
        lo = np.min([p.min(0) for p in outline], 0)
        hi = np.max([p.max(0) for p in outline], 0)
        V = np.concatenate([q for p in [outline] + [p for p, _ in patches] for q in p])
        V = V[((V >= lo - 1e-6) & (V <= hi + 1e-6)).all(1)]
        X, Y = (self._grid(V[:, a], (lambda x, a=a: h(x, a)) if callable(h) else h) for a in (0, 1))
        cx, cy = (X[1:] + X[:-1])/2, (Y[1:] + Y[:-1])/2
        c = np.stack(np.meshgrid(cx, cy, indexing="ij"), -1).reshape(-1, 2)
        keep = inside(c, outline)
        i, j = np.nonzero(keep.reshape(len(cx), len(cy)))
        ny = len(Y)
        idx = np.stack([i*ny + j, (i + 1)*ny + j, (i + 1)*ny + j + 1, i*ny + j + 1], 1)
        used, self.cells = np.unique(idx, return_inverse=True)
        self.cells = self.cells.reshape(idx.shape)
        self.xy = np.c_[X[used//ny], Y[used % ny]]
        self.size = np.c_[X[i + 1] - X[i], Y[j + 1] - Y[j]]
        self.laminates = [laminate] + [q for _, q in patches]
        self.kind = np.zeros(len(i), int)
        for k, (p, _) in enumerate(patches, 1):
            self.kind[inside(c[keep], p)] = k
        self._assemble()
        self._hold(edge, hold, mirror or {})
        self._lu = None

    @staticmethod
    def _grid(v, h):
        v = np.unique(np.round(v, 6))
        # outlines with many short sides: no grid line for every vertex
        v = v[np.r_[True, np.diff(v) > h/8]] if len(v) > 40 and not callable(h) else v
        return _lines(v, h, 1)

    # ------------------------------------------------------------ set up
    def _shape(self, s, t):
        """Values and derivatives of the 16 functions at a point of every element: (6, m, 16)."""
        def hermite(s, L):
            one = np.ones_like(L)
            f = [(1 - 3*s**2 + 2*s**3)*one, (s - 2*s**2 + s**3)*L, (3*s**2 - 2*s**3)*one, (s**3 - s**2)*L]
            d = [(-6*s + 6*s**2)/L, (1 - 4*s + 3*s**2)*one, (6*s - 6*s**2)/L, (3*s**2 - 2*s)*one]
            c = [(-6 + 12*s)/L**2, (-4 + 6*s)/L, (6 - 12*s)/L**2, (6*s - 2)/L]
            return [np.stack(q, 1) for q in (f, d, c)]
        a, b = hermite(s, self.size[:, 0]), hermite(t, self.size[:, 1])
        # per node: w, w_x, w_y, w_xy
        ix = np.array([0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 0, 1, 0, 1])
        iy = np.array([0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3])
        return np.stack([a[p][:, ix]*b[q][:, iy] for p, q in ((0, 0), (1, 0), (0, 1), (2, 0), (0, 2), (1, 1))])

    def _assemble(self):
        g, gw = np.polynomial.legendre.leggauss(4)
        g, gw = (g + 1)/2, gw/2
        m = len(self.cells)
        D = np.stack([q.bending for q in self.laminates])[self.kind]
        N = np.array([q.tension for q in self.laminates])[self.kind]
        rho = np.array([q.mass for q in self.laminates])[self.kind]
        K, T, M = (np.zeros((m, 16, 16)) for _ in range(3))
        F, C = np.zeros((m, 16)), np.zeros((m, 3, 16))
        for s, ws in zip(g, gw):
            for t, wt in zip(g, gw):
                w, wx, wy, wxx, wyy, wxy = self._shape(s, t)
                dA = (ws*wt*self.size.prod(1))[:, None, None]
                B = np.stack([-wxx, -wyy, -2*wxy], 1)
                K += B.transpose(0, 2, 1) @ D @ B*dA
                T += (wx[:, :, None]*wx[:, None] + wy[:, :, None]*wy[:, None])*N[:, None, None]*dA
                M += w[:, :, None]*w[:, None]*rho[:, None, None]*dA
                F += w*dA[:, :, 0]
                C += B*dA
        self._dof = (4*self.cells[:, :, None] + np.arange(4)).reshape(m, 16)
        self._load, self._curv = F, C
        self.K, self.T, self.M = (self._matrix(q) for q in (K, T, M))

    def _matrix(self, Ke):
        n = 4*len(self.xy)
        i, j = np.repeat(self._dof, 16, 1).ravel(), np.tile(self._dof, (1, 16)).ravel()
        return sparse.coo_matrix((Ke.ravel(), (i, j)), (n, n)).tocsc()

    def _hold(self, edge, hold, mirror):
        held = np.zeros((len(self.xy), 4), bool)
        fixed = np.zeros((len(self.xy), 4), bool)     # the same for displacement in the plane
        if edge != "free":
            sides = np.stack([self.cells, np.roll(self.cells, -1, 1)], 2).reshape(-1, 2)
            _, first, count = np.unique(np.sort(sides, 1), axis=0, return_index=True, return_counts=True)
            sides = sides[first[count == 1]]
            if hold is not None:
                sides = sides[inside(self.xy[sides].mean(1), _grown(hold))]
            for a in (0, 1):                          # sides along x, along y
                on = sides[np.abs(self.xy[sides[:, 0], 1 - a] - self.xy[sides[:, 1], 1 - a]) < 1e-9].ravel()
                held[on, 0] = held[on, 1 + a] = True
                fixed[on, 0] = fixed[on, 1 + a] = True
                if edge == "clamped":
                    held[on] = True
        if (edge == "free" or not fixed.any()) and not mirror:
            fixed[0, 0] = True                        # no rigid motion
        planes = []
        for axis, at in mirror.items():
            a = "xy".index(axis)
            on = np.abs(self.xy[:, a] - at) < 1e-6
            if not on.any():
                raise ValueError(f"the plate has no nodes at {axis} = {at}")
            # even in this direction: the deflection and the displacement along the plane; odd: the one across
            held[on, 1 + a] = held[on, 3] = True
            planes.append((a, on))
        if edge == "free" and len(planes) == 2:
            held[planes[0][1] & planes[1][1], 0] = True
        self.free = np.nonzero(~held.ravel())[0]
        inplane = []
        for u in (0, 1):
            f = fixed.copy()
            for a, on in planes:
                f[on, 0] |= u == a
                f[on, 2 - a] |= u == a                # its derivative along the plane
                f[on, 1 + a] |= u != a
                f[on, 3] |= u != a
            inplane.append(np.nonzero(~f.ravel())[0])
        self._inplane = tuple(inplane)

    # ------------------------------------------------------------ solutions
    def _stiffness(self, prestress):
        K = self.K + self.T if prestress else self.K
        return K[self.free][:, self.free].tocsc()

    def load(self, pressure=0.0, acceleration=0.0):
        """Forces of a pressure and an acceleration.

        Parameters
        ----------
        pressure : float
            Pressure from above [MPa].
        acceleration : float
            Inertial load along z [g].

        Returns
        -------
        f : ndarray, shape (4 n,)
            Nodal loads.
        """
        rho = np.array([q.mass for q in self.laminates])[self.kind]
        f = np.zeros(4*len(self.xy))
        np.add.at(f, self._dof, self._load*(acceleration*G*rho - pressure)[:, None])
        return f

    def piezo_load(self, patch, layer=None):
        """Forces per volt on a piezoelectric layer.

        Parameters
        ----------
        patch : int
            Number of the patch below the electrode, from 1; 0 is the rest
            of the plate.
        layer : int, optional
            Number of the piezoelectric layer in its laminate.

        Returns
        -------
        f : ndarray, shape (4 n,)
            Nodal loads per volt of the upper against the lower electrode.
        """
        f = np.zeros(4*len(self.xy))
        on = self.kind == patch
        np.add.at(f, self._dof[on], -np.einsum("a,mai->mi", self.laminates[patch].piezo_moment(layer), self._curv[on]))
        return f

    def static(self, pressure=0.0, acceleration=0.0, load=None, prestress=True):
        """Static deflection.

        Parameters
        ----------
        pressure : float
            Pressure from above [MPa].
        acceleration : float
            Inertial load along z [g].
        load : ndarray, optional
            Further loads, e.g. voltage times `piezo_load()`.
        prestress : bool
            Include the tension of the films.

        Returns
        -------
        w : ndarray, shape (4 n,)
            For each node the deflection along z and its derivatives w_x,
            w_y, w_xy; ``w[::4]`` is the deflection [µm].
        """
        f = self.load(pressure, acceleration) + (0 if load is None else load)
        w = np.zeros(len(f))
        w[self.free] = splu(self._stiffness(prestress)).solve(f[self.free])
        return w

    def modes(self, n=4, prestress=True):
        """Eigenmodes.

        Parameters
        ----------
        n : int
            Number of modes.
        prestress : bool
            Include the tension of the films.

        Returns
        -------
        modes : PlateModes
            Sorted by frequency.
        """
        K, M = self._stiffness(prestress), self.M[self.free][:, self.free]
        # a small shift keeps a free plate solvable
        shift = -1e-6*K.diagonal().sum()/M.diagonal().sum() if self.free.size == self.K.shape[0] else 0.0
        lu = splu((K - shift*M).tocsc())
        op = LinearOperator(K.shape, matvec=lu.solve, dtype=float)
        lam, V = eigsh(K, n, M, sigma=shift, OPinv=op, v0=np.random.default_rng(0).standard_normal(K.shape[0]))
        o = np.argsort(lam)
        W = np.zeros((n, self.K.shape[0]))
        W[:, self.free] = V[:, o].T
        return PlateModes(np.sign(lam[o])*np.sqrt(np.abs(lam[o]))/(2*np.pi), W)

    def buckling(self, n=1):
        """Factors on the residual stress at which the plate buckles.

        Parameters
        ----------
        n : int
            Number of buckling modes.

        Returns
        -------
        factor : ndarray, shape (n,)
            Positive factors, smallest first. Below 1 the plate has buckled;
            infinity means no stress of this sign buckles it.
        shape : ndarray, shape (n, 4 n_nodes)
            Shapes, largest deflection 1.
        """
        K, T = self.K[self.free][:, self.free].tocsc(), self.T[self.free][:, self.free]
        op = LinearOperator(K.shape, matvec=splu(K).solve, dtype=float)
        W = np.zeros((n, self.K.shape[0]))
        if not np.abs(T.data).max(initial=0):
            return np.full(n, np.inf), W
        mu, V = eigsh(-T, n, K, which="LA", Minv=op, v0=np.random.default_rng(0).standard_normal(K.shape[0]))
        o = np.argsort(-mu)
        W[:, self.free] = V[:, o].T
        W /= np.abs(W[:, ::4]).max(1)[:, None]
        with np.errstate(divide="ignore"):
            return np.where(mu[o] > 1e-12, 1/np.maximum(mu[o], 1e-300), np.inf), W

    def large(self, pressure=0.0, acceleration=0.0, load=None, prestress=True, start=None, tol=1e-8):
        """Static deflection that also stretches the plate.

        Solves the equations of von Kármán with Newton's method. Held edges
        cannot move in the plane, in the height of the neutral plane of the
        first laminate.

        Parameters
        ----------
        pressure : float
            Pressure from above [MPa].
        acceleration : float
            Inertial load along z [g].
        load : ndarray, optional
            Further loads on the deflection.
        prestress : bool
            Include the residual stress of the films.
        start : ndarray, shape (4 n,), optional
            First guess of the deflection. Without one and without a load, a
            plate that has buckled starts from its first buckling shape.
        tol : float
            Largest relative change in the last step.

        Returns
        -------
        w : ndarray, shape (4 n,)
            Deflection as from `static()`.
        inplane : ndarray, shape (2, 4 n)
            Displacement along x and y, in the same form; `stress()` takes
            it.
        """
        n = 4*len(self.xy)
        f = np.zeros(3*n)
        f[:n] = self.load(pressure, acceleration) + (0 if load is None else load)
        q = np.zeros(3*n)
        free = np.r_[self.free, n + self._inplane[0], 2*n + self._inplane[1]]
        if start is None and prestress and not f.any():
            factor, shape = self.buckling()
            if factor[0] < 1:
                # height of a buckled plate, from the energy of one wave
                start = shape[0]*self.laminates[0].thickness*1.2*np.sqrt(1/factor[0] - 1)
        if start is not None:
            q[:n] = start
        elif f.any():
            # a sheet without stiffness in bending is a better guess than the linear solution
            w = self.static(pressure, acceleration, load, prestress and (self.T.diagonal() >= 0).all())
            t = min(q.thickness for q in self.laminates)
            q[:n] = w/(1 + .6*(np.abs(w[::4]).max()/t)**(2/3))
        moving = np.r_[np.zeros(n, bool), np.ones(2*n, bool)][free]
        # in-plane displacement that belongs to the first guess
        K, r = self._tangent(q, prestress)
        q[free[moving]] -= _splu(K[free[moving]][:, free[moving]]).solve(r[free[moving]])
        K, r = self._tangent(q, prestress)
        size = np.linalg.norm((r - f)[free])
        for _ in range(60):
            d = np.zeros(3*n)
            d[free] = _splu(K[free][:, free]).solve((f - r)[free])
            biggest = np.abs(q[:n:4]).max() + 1e-12
            step = min(1.0, 2*biggest/max(np.abs(d[:n:4]).max(), 1e-300)) if q.any() else 1.0
            for _ in range(8):
                new = q + step*d
                K, r = self._tangent(new, prestress)
                now = np.linalg.norm((r - f)[free])
                if now < 2*size or now < 1e-9*np.linalg.norm(f):
                    break
                step /= 2
            q, size = new, now
            if step == 1 and np.abs(d[:n:4]).max() < tol*np.abs(q[:n:4]).max() + 1e-14:
                return q[:n], q[n:].reshape(2, n)
        raise RuntimeError("no solution found: try a smaller load first and pass its deflection as start")

    def _tangent(self, q, prestress):
        """Stiffness and internal forces for deflection and displacement in the plane."""
        z0 = self.laminates[0].neutral
        A, B, D, N0, M0 = [], [], [], [], []
        for lam in self.laminates:
            A.append(lam.A)
            B.append(lam.B - z0*lam.A)
            D.append(lam.D - 2*z0*lam.B + z0**2*lam.A)
            s = np.array([s for _, _, s in lam.layers])*bool(prestress)
            t = np.diff(lam.z)
            N0.append((s*t).sum()*np.array([1, 1, 0]))
            M0.append((s*t*((lam.z[1:] + lam.z[:-1])/2 - z0)).sum()*np.array([1, 1, 0]))
        S = np.stack([np.block([[a, b], [b, d]]) for a, b, d in zip(A, B, D)])[self.kind]
        S0 = np.stack([np.r_[a, b] for a, b in zip(N0, M0)])[self.kind]
        n, m = 4*len(self.xy), len(self.cells)
        dof = np.concatenate([self._dof, self._dof + n, self._dof + 2*n], 1)
        qe = q[dof]
        g, gw = np.polynomial.legendre.leggauss(4)
        K, R = np.zeros((m, 48, 48)), np.zeros((m, 48))
        for s, ws in zip((g + 1)/2, gw/2):
            for t, wt in zip((g + 1)/2, gw/2):
                _, px, py, pxx, pyy, pxy = self._shape(s, t)
                wx, wy = (px*qe[:, :16]).sum(1), (py*qe[:, :16]).sum(1)
                E = np.zeros((m, 6, 48))
                E[:, 0, 16:32], E[:, 1, 32:], E[:, 2, 16:32], E[:, 2, 32:] = px, py, py, px
                strain = np.einsum("mai,mi->ma", E, qe)
                strain[:, 0] += wx**2/2
                strain[:, 1] += wy**2/2
                strain[:, 2] += wx*wy
                E[:, 0, :16], E[:, 1, :16] = wx[:, None]*px, wy[:, None]*py
                E[:, 2, :16] = wx[:, None]*py + wy[:, None]*px
                E[:, 3, :16], E[:, 4, :16], E[:, 5, :16] = -pxx, -pyy, -2*pxy
                strain[:, 3:] = np.einsum("mai,mi->ma", E[:, 3:, :16], qe[:, :16])
                F = np.einsum("mab,mb->ma", S, strain) + S0
                dA = ws*wt*self.size.prod(1)
                K += E.transpose(0, 2, 1) @ (S @ E)*dA[:, None, None]
                R += np.einsum("mai,ma->mi", E, F)*dA[:, None]
                xx, yy = px[:, :, None]*px[:, None], py[:, :, None]*py[:, None]
                xy = px[:, :, None]*py[:, None]
                K[:, :16, :16] += (xx*F[:, 0, None, None] + yy*F[:, 1, None, None]
                                   + (xy + xy.transpose(0, 2, 1))*F[:, 2, None, None])*dA[:, None, None]
        i, j = np.repeat(dof, 48, 1).ravel(), np.tile(dof, (1, 48)).ravel()
        r = np.zeros(3*n)
        np.add.at(r, dof, R)
        return sparse.coo_matrix((K.ravel(), (i, j)), (3*n, 3*n)).tocsr(), r

    def charge(self, w, patch, voltage=0.0, layer=None):
        """Charge on the upper electrode of a piezoelectric layer.

        Parameters
        ----------
        w : ndarray, shape (4 n,)
            Deflection from `static()` or a mode shape.
        patch : int
            Number of the patch below the electrode.
        voltage : float
            Voltage of the electrode [V].
        layer : int, optional
            Number of the piezoelectric layer in its laminate.

        Returns
        -------
        q : float
            Charge [pC].
        """
        area = self.size[self.kind == patch].prod(1).sum()
        return float(self.laminates[patch].capacitance(layer)*area*voltage + self.piezo_load(patch, layer) @ w)

    # ------------------------------------------------------------ results
    def at(self, w, xy):
        """Deflection and its derivatives at points.

        Parameters
        ----------
        w : ndarray, shape (4 n,)
            Deflection from `static()`.
        xy : ndarray, shape (k, 2)
            Points [µm].

        Returns
        -------
        values : ndarray, shape (k, 6)
            w, w_x, w_y, w_xx, w_yy, w_xy; NaN outside the plate.
        cell : ndarray of int, shape (k,)
            Element of each point, -1 outside.
        """
        xy = np.atleast_2d(np.asarray(xy, float))
        p0 = self.xy[self.cells[:, 0]]
        out, cell = np.full((len(xy), 6), np.nan), np.full(len(xy), -1)
        for k, q in enumerate(xy):
            r = (q - p0)/self.size
            e = np.nonzero(((r > -1e-9) & (r < 1 + 1e-9)).all(1))[0]
            if len(e):
                cell[k] = e[0]
                one = object.__new__(Plate)
                one.size = self.size[e[:1]]
                out[k] = one._shape(*r[e[0]])[:, 0] @ w[self._dof[e[0]]]
        return out, cell

    def stress(self, w, xy, z=None, inplane=None):
        """Stress at points.

        Parameters
        ----------
        w : ndarray, shape (4 n,)
            Deflection from `static()`.
        xy : ndarray, shape (k, 2)
            Points [µm].
        z : float, optional
            Height, by default the upper surface of the laminate [µm].
        inplane : ndarray, shape (2, 4 n), optional
            Displacement in the plane from `large()`. Without it, only the
            stress from bending.

        Returns
        -------
        stress : ndarray, shape (k, 3)
            xx, yy, xy [MPa], without residual stress.
        """
        v, cell = self.at(w, xy)
        out = np.full((len(v), 3), np.nan)
        if inplane is not None:
            (ux, uy), z0 = (self.at(q, xy)[0][:, 1:3] for q in inplane), self.laminates[0].neutral
            strain = np.c_[ux[:, 0] + v[:, 1]**2/2, uy[:, 1] + v[:, 2]**2/2, ux[:, 1] + uy[:, 0] + v[:, 1]*v[:, 2]]
        for k in np.nonzero(cell >= 0)[0]:
            lam = self.laminates[self.kind[cell[k]]]
            kappa = -v[k, 3:]*[1, 1, 2]
            top = lam.z[-1] if z is None else z
            i = int(np.clip(np.searchsorted(lam.z, top - 1e-9) - 1, 0, len(lam.Q) - 1))
            if inplane is None:
                out[k] = lam.Q[i] @ (top*kappa - np.linalg.solve(lam.A, lam.B @ kappa))
            else:
                out[k] = lam.Q[i] @ (strain[k] + (top - z0)*kappa)
        return out


def _grown(polygons):
    from .layout import offset
    return offset(as_polygons(polygons), 1e-3)
