"""Large deflection, contact and pull-in of any solid.

`fem` is linear: it keeps the stiffness of the structure as it was drawn.
That fails when a clamped beam moves by more than its own thickness, when it
snaps into another shape, or when it lands on something. `Nonlinear`
takes the same mesh and follows the motion::

    model = Nonlinear(device.fem(pdk))
    state = model.static(acceleration=(0, 0, -5000), walls=[Wall("z", 0.0)])
    state.u, state.reaction                   # displacement, forces of the wall

    path = model.path(model.point("z", (0, 0)), [-.5, -1, -1.5], load)
    path.factor                               # the load at each displacement

Two ways to load:

- `Nonlinear.static()` turns up given loads. It stops with an error where the
  structure snaps.
- `Nonlinear.path()` prescribes one displacement and returns the load that
  belongs to it. So it also passes the unstable part between two stable
  shapes, as in a test with a stiff probe.

Loads are forces, accelerations, residual stress, or an `Electrode`, whose
force depends on the local gap. Obstacles are `Wall` objects: flat, rigid,
without friction.

Strains are Green's, stresses follow Hooke's law (St. Venant and Kirchhoff).
That holds for large rotations with small strains, which is all that silicon
survives. Forces keep their direction when the structure turns.

Formulas to compare with: `clamped_cubic()`, `snap_forces()`,
`beam_pull_in()`, `stiction_length()`, `adhesion_energy()`.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from .fem import AXES, ElasticModel, _splu
from .units import EPS0, G


class NoConvergence(RuntimeError):
    """No equilibrium was found: the structure snaps, or the step is too large."""


@dataclass(frozen=True)
class Wall:
    """A flat rigid obstacle across one axis, without friction.

    Parameters
    ----------
    axis : {"x", "y", "z"}
        Normal of the wall.
    at : float
        Position along the axis [µm].
    side : {1, -1}
        Where the structure is: 1 above the wall (larger coordinate), -1 below.
    where : callable, optional
        ``where(x)`` selects the nodes that can touch it, by their position
        before the motion, shape (n, 3). By default all.
    stuck : callable, optional
        ``stuck(x)`` selects nodes that stay on the wall whatever pulls at
        them, for adhesion.
    """

    axis: str
    at: float
    side: int = 1
    where: object = None
    stuck: object = None


class Electrode:
    """A flat electrode that attracts the faces of the structure in front of it.

    Each piece of the surface counts as a small plate capacitor with its own
    gap. Good while the surface is nearly parallel to the electrode and wider
    than the gap; `factor` can add the field at the edges.

    Parameters
    ----------
    model : ElasticModel
        The mechanical model.
    at : float
        Position of the surface of the conductor along the axis [µm].
    axis : {"x", "y", "z"}
        Normal of the electrode.
    side : {1, -1}
        Where the structure is, 1 above.
    where : callable, optional
        ``where(x)`` selects faces by their centre, shape (k, 3), e.g. those
        over the electrode.
    dielectric : float
        Thickness of an insulator on the electrode divided by its
        permittivity [µm].
    factor : float
        Force with the field at the edges divided by that without.
    """

    def __init__(self, model, at, axis="z", side=1, where=None, dielectric=0.0, factor=1.0):
        i = AXES[axis]

        def faces(x, n):
            pick = n[:, i]*side < -.99
            return pick & np.asarray(where(x), bool) if where else pick
        share = model.pressure_load(1.0, faces).reshape(-1, 3)[:, i]*side
        self.nodes = np.nonzero(share > 0)[0]
        if not len(self.nodes):
            raise ValueError("no face lies in front of the electrode")
        self.area = share[self.nodes]
        self.dofs = 3*self.nodes + i
        self.start = (model.nodes[self.nodes, i] - at)*side + dielectric
        self.side, self.factor, self.size = side, factor, 3*model.n_nodes

    def gap(self, u):
        """Gap in front of each node, the insulator included as air [µm].

        Parameters
        ----------
        u : ndarray, shape (N, 3)
            Displacement.

        Returns
        -------
        gap : ndarray
            For the nodes `nodes`.
        """
        return self.start + self.side*np.ravel(u)[self.dofs]

    def capacitance(self, u=0.0):
        """Capacitance [pF].

        Parameters
        ----------
        u : ndarray, shape (N, 3), optional
            Displacement.

        Returns
        -------
        C : float
            Without the field at the edges.
        """
        g = self.start if np.ndim(u) == 0 else self.gap(u)
        return float(EPS0*(self.area/g).sum())

    def _force(self, u):
        """Force and its derivative for 1 V², on `dofs`."""
        g = np.maximum(self.gap(u), 1e-3*self.start)
        p = self.factor*EPS0*self.area/2/g**2
        return -self.side*p, 2*p/g


@dataclass
class State:
    """An equilibrium.

    Parameters
    ----------
    u : ndarray, shape (N, 3)
        Displacement of all nodes [µm]; those of the mesh come first.
    factor : float
        Factor on the load, for an electrode the square of the voltage [V²].
    reaction : ndarray, shape (N, 3)
        Forces of the walls on the nodes [µN].
    stable : bool
        Whether the structure stays there under a constant load.
    dead : ndarray, optional
        The forces that were not scaled [µN].
    """

    u: np.ndarray
    factor: float = 1.0
    reaction: np.ndarray = None
    stable: bool = True
    dead: np.ndarray = field(default=None, repr=False)

    @property
    def touching(self):
        """Nodes on a wall."""
        return np.nonzero(np.abs(self.reaction).max(1) > 0)[0]


@dataclass
class Path:
    """Equilibria along a prescribed displacement.

    Parameters
    ----------
    x : ndarray
        The prescribed displacement [µm].
    states : list of State
        One for each value of `x`.
    """

    x: np.ndarray
    states: list = field(repr=False)

    @property
    def factor(self):
        """Load factor of each state."""
        return np.array([s.factor for s in self.states])

    @property
    def voltage(self):
        """Voltage of each state, if an electrode is the load; nan where no voltage holds it."""
        f = self.factor
        return np.sqrt(np.where(f >= 0, f, np.nan))

    def snap(self):
        """Loads at which the structure jumps.

        Returns
        -------
        up, down : float
            First maximum of the load on the way out, and the lowest load after it: below it a
            structure that has snapped comes back. nan if there is none.
        """
        f = self.factor
        top = [i for i in range(1, len(f) - 1) if f[i] > f[i - 1] and f[i] >= f[i + 1]]
        if not top:
            return np.nan, np.nan
        low = top[0] + int(np.argmin(f[top[0]:]))

        def fine(i):
            if not 0 < i < len(f) - 1:
                return float(f[i])
            p = np.polyfit(self.x[i - 1:i + 2] - self.x[i], f[i - 1:i + 2], 2)
            return float(np.polyval(p, -p[1]/2/p[0]))
        corner = any(len(s.touching) for s in self.states[max(low - 1, 0):low + 2])
        return fine(top[0]), float(f[low]) if corner else fine(low)


class Nonlinear:
    """Equilibrium with large rotations, walls and electrodes.

    Parameters
    ----------
    model : ElasticModel
        Mesh, material and supports. Its residual stress counts unless
        `residual` is False.
    residual : bool
        Include the residual stress of the films.
    """

    def __init__(self, model, residual=True):
        if not isinstance(model, ElasticModel):
            raise TypeError("needs an ElasticModel")
        self.model = model
        self.residual = residual and model.has_residual_stress
        self._n = 3*model.n_nodes
        self._dofs = (3*model._edof[:, :, None] + np.arange(3)).reshape(len(model._edof), -1)
        self._pattern = None

    # ------------------------------------------------------------ helpers
    def point(self, axis, where):
        """A displacement to prescribe or to read: the mean over some nodes.

        Parameters
        ----------
        axis : {"x", "y", "z"}
            Direction.
        where : callable or sequence of 2 or 3 floats
            ``where(x)`` selects nodes by their position, shape (n, 3). Or a
            position: the nearest node, for two numbers the nearest in the plane
            at half the height.

        Returns
        -------
        c : ndarray
            Weights; ``c @ u.ravel()`` is the displacement.
        """
        X = self.model.nodes
        if callable(where):
            pick = np.asarray(where(X), bool)
        else:
            p = np.array([*where, X[:, 2].min()/2 + X[:, 2].max()/2][:3] if len(where) == 2 else where, float)
            pick = np.arange(len(X)) == np.argmin(((X - p)**2).sum(1))
        if not pick.any():
            raise ValueError("no node there")
        c = np.zeros(self._n)
        c[3*np.nonzero(pick)[0] + AXES[axis]] = 1/pick.sum()
        return c

    def _internal(self, u, tangent=True):
        """Internal forces and tangent stiffness."""
        m = self.model
        f, Ke = np.zeros(self._n), []
        u = u.reshape(-1, 3)
        self._folded = False
        for e in m._chunks(len(m._edof), 200):
            g = np.moveaxis(m._grad[:, :, e], (0, 1), (2, 3))                # (ne, nq, nb, 3)
            ne, nq, nb, _ = g.shape
            H = np.einsum("eqbj,ebi->eqij", g, u[m._edof[e]], optimize=True)
            F = H + np.eye(3)
            self._folded |= bool((np.linalg.det(F) < .2).any())
            E = (H + np.swapaxes(H, 2, 3) + np.swapaxes(H, 2, 3) @ H)/2
            strain = np.stack([E[..., 0, 0], E[..., 1, 1], E[..., 2, 2], 2*E[..., 1, 2], 2*E[..., 0, 2], 2*E[..., 0, 1]], -1)
            C = m._C[m.mesh.body[e]]
            S = np.einsum("eab,eqb->eqa", C, strain)
            if self.residual:
                S = S + m._sigma0(e)
            B = np.empty((ne, nq, 6, nb, 3))
            for a, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
                B[:, :, a] = g[..., i, None]*F[:, :, None, :, j]
                if i != j:
                    B[:, :, a] += g[..., j, None]*F[:, :, None, :, i]
            B = B.reshape(ne, nq, 6, -1)
            w = m._dx[e]
            np.add.at(f, self._dofs[e], np.einsum("eqaj,eqa,eq->ej", B, S, w, optimize=True))
            if not tangent:
                continue
            CB = np.matmul(C[:, None], B)*w[:, :, None, None]
            K = np.matmul(B.reshape(ne, nq*6, -1).transpose(0, 2, 1), CB.reshape(ne, nq*6, -1))
            T = S[..., [0, 5, 4, 5, 1, 3, 4, 3, 2]].reshape(ne, nq, 3, 3)
            gT = np.matmul(g, T)*w[:, :, None, None]
            k = np.einsum("eqbi,eqci->ebc", gT, g, optimize=True)
            K = K.reshape(ne, nb, 3, nb, 3)
            for i in range(3):
                K[:, :, i, :, i] += k
            Ke.append(K.reshape(ne, 3*nb, 3*nb))
        return f, self._scatter(np.concatenate(Ke)) if tangent else None

    def _scatter(self, Ke):
        """Sparse matrix; the pattern is found once."""
        from scipy import sparse
        if self._pattern is None:
            d, k = self._dofs, self._dofs.shape[1]
            key = np.repeat(d, k, 1).ravel().astype(np.int64) + self._n*np.tile(d, (1, k)).ravel()
            used, inverse = np.unique(key, return_inverse=True)
            start = np.searchsorted(used, self._n*np.arange(self._n + 1, dtype=np.int64))
            self._pattern = inverse, (used % self._n).astype(np.int32), start.astype(np.int32)
        inverse, rows, start = self._pattern
        return sparse.csc_matrix((np.bincount(inverse, Ke.ravel()), rows, start), (self._n, self._n))

    def _obstacles(self, walls):
        """Degrees of freedom that can touch, their limits, and those that stick."""
        X = self.model.nodes
        mesh_side = np.zeros(self._n)
        limit = np.zeros(self._n)
        stuck = np.zeros(self._n, bool)
        free = np.zeros(self._n, bool)
        free[self.model.free] = True
        for w in walls:
            if self.model.mesh.cells.shape[1] != 8:
                raise ValueError("contact needs a mesh of bricks: forces at the corners of quadratic tetrahedra vanish")
            i = AXES[w.axis]
            pick = np.ones(len(X), bool) if w.where is None else np.asarray(w.where(X), bool)
            x, face = X[:, i]*w.side, np.zeros(len(X), bool)
            face[self._facing(i, -w.side)] = True
            d = 3*np.nonzero(pick & face)[0] + i
            d = d[free[d]]
            if np.any(mesh_side[d] == -w.side):
                raise ValueError("a node lies between two walls: give each wall its own nodes with `where`")
            mesh_side[d], limit[d] = w.side, w.at*w.side - x[d//3]
            if w.stuck is not None:
                stuck[d] = np.asarray(w.stuck(X[d//3]), bool)
        d = np.nonzero(mesh_side)[0]
        return d, mesh_side[d], limit[d], stuck[d]

    def _facing(self, i, sign):
        """Nodes on outer faces that look along an axis."""
        m, e = self.model, np.eye(3)[i]
        f = m.pressure_load(1.0, lambda x, n: n @ e*sign > .5).reshape(-1, 3)
        return np.nonzero(np.abs(f).max(1) > 0)[0]

    # ------------------------------------------------------------ Newton
    def _newton(self, u, factor, dead, load, obstacles, control=None, value=0.0, tol=1e-7, tries=40):
        """One equilibrium, by Newton's method with an active set for the walls."""
        d, side, limit, stuck = obstacles
        free = np.zeros(self._n, bool)
        free[self.model.free] = True
        electrode = load if isinstance(load, Electrode) else None
        u = u.copy()
        on = stuck | (side*u[d] <= limit + 1e-12)
        size = np.ptp(self.model.nodes, 0).max()
        settled = 0                                                       # steps without a change of the contact
        for it in range(tries + 160):
            f, K = self._internal(u)
            q = np.zeros(self._n)
            if electrode is not None:
                p, slope = electrode._force(u)
                np.add.at(q, electrode.dofs, p)
                diag = K.diagonal()
                np.add.at(diag, electrode.dofs, -factor*slope)
                K.setdiag(diag)
            elif load is not None:
                q = load
            r = dead + factor*q - f
            go = free.copy()
            go[d[on]] = False
            I = np.nonzero(go)[0]
            du = np.zeros(self._n)
            du[d[on]] = side[on]*limit[on] - u[d[on]]
            try:
                lu = _splu(K[I][:, I])
            except RuntimeError as error:
                raise NoConvergence(str(error)) from None
            du[I] = lu.solve(r[I] - (K[I] @ du))
            new, step = factor, 0.0
            if control is not None:
                b = np.zeros(self._n)
                b[I] = lu.solve(q[I])
                s = control @ b
                if abs(s) < 1e-300:
                    raise NoConvergence("the load does not move the controlled point")
                step = (value - control @ (u + du))/s
                du += step*b
                new = factor + step
            big = np.abs(du).max()
            if not np.isfinite(big) or big > 2*size:
                raise NoConvergence("the steps grow")
            u += du
            factor = new
            # push of the wall, from the linear equations just solved: the residual itself is
            # useless here as long as the rotations are not in balance
            push = -(r + step*q - K @ du)[d]*side
            was, on = on, stuck | np.where(on, push > 0, side*u[d] < limit - 1e-12)
            same = np.array_equal(on, was)
            settled += same
            if (big < tol and same and it) or settled > tries:
                break
        if not (big < tol and same):
            raise NoConvergence(f"no equilibrium after {it + 1} steps")
        f, K = self._internal(u)
        if self._folded:
            raise NoConvergence("an element is turned inside out")        # a false equilibrium, far from the start
        r = dead - f
        if electrode is not None:
            p, slope = electrode._force(u)
            np.add.at(r, electrode.dofs, factor*p)
        elif load is not None:
            r = r + factor*load
        push = np.zeros(self._n)
        push[d[on]] = -r[d[on]]
        # at a fixed load: as many negative pivots as unstable directions
        return State(u.reshape(-1, 3), float(factor), push.reshape(-1, 3), bool((lu.U.diagonal() > 0).all()), dead)

    def _dead(self, acceleration, load):
        f = np.zeros(self._n) if load is None or isinstance(load, Electrode) else np.array(load, float).ravel()
        if acceleration is not None:
            f = f + self.model.acceleration_load(np.asarray(acceleration, float)*G)
        return f

    def static(self, acceleration=None, load=None, electrode=None, voltage=0.0, walls=(), steps=5, start=None):
        """Equilibrium under given loads, which are turned up in steps.

        Parameters
        ----------
        acceleration : sequence of 3 floats, optional
            Inertial load in units of g.
        load : ndarray, optional
            Nodal forces, e.g. of `ElasticModel.pressure_load()` [µN].
        electrode : Electrode, optional
            With the `voltage` [V].
        voltage : float
            Voltage of the electrode [V].
        walls : sequence of Wall
            Obstacles.
        steps : int
            Steps at the beginning; a step that fails is halved.
        start : State, optional
            Begin there instead of at rest, and go from its loads to the new ones.

        Returns
        -------
        state : State
            The equilibrium.

        Raises
        ------
        NoConvergence
            The structure snaps on the way, see `path()`.
        """
        full, obstacles = self._dead(acceleration, load), self._obstacles(walls)
        u, before, V0 = np.zeros(self._n), np.zeros(self._n), 0.0
        if start is not None:
            u, V0 = start.u.ravel(), start.factor if electrode is not None else 0.0
            before = full if start.dead is None else start.dead
        done, step, state = 0.0, 1/steps, None
        while done < 1 - 1e-12:
            s = min(done + step, 1.0)
            try:
                state = self._newton(u, V0 + s*(voltage**2 - V0), before + s*(full - before), electrode, obstacles)
            except NoConvergence:
                step /= 2
                if step < 1/steps/64:
                    raise NoConvergence(f"no equilibrium beyond {100*done:.1f} % of the load: the structure snaps there, "
                                        "follow it with path()") from None
                continue
            u, done = state.u.ravel(), s
        return state

    def path(self, control, values, load, dead=None, walls=(), start=None):
        """Follow a prescribed displacement and find the load for it.

        Parameters
        ----------
        control : ndarray
            What is prescribed, from `point()`.
        values : sequence of float
            Its values in order [µm].
        load : ndarray or Electrode
            The load that is scaled: nodal forces for a factor of 1, or an
            electrode, for which the factor is the square of the voltage.
        dead : ndarray, optional
            Nodal forces that stay constant [µN].
        walls : sequence of Wall
            Obstacles.
        start : State, optional
            Begin there instead of at rest.

        Returns
        -------
        path : Path
            The states.
        """
        obstacles = self._obstacles(walls)
        load = load if isinstance(load, Electrode) else np.asarray(load, float).ravel()
        dead = self._dead(None, dead)
        if start is None:
            start = self.static(load=dead, walls=walls, steps=1) if self.residual or dead.any() else State(np.zeros((self._n//3, 3)), 0.0)
        u, factor, now = start.u.ravel(), start.factor, float(control @ start.u.ravel())
        last, out = None, []
        for goal in values:
            todo = [float(goal)]
            while todo:
                v = todo[-1]
                # first guess: go on as before
                guess = u if last is None or v == now else u + (u - last[0])*np.clip((v - now)/(now - last[1]), -1, 1.5)
                try:
                    try:
                        s = self._newton(guess, factor, dead, load, obstacles, control, v)
                    except NoConvergence:
                        s = self._newton(u, factor, dead, load, obstacles, control, v)
                except NoConvergence:
                    if len(todo) > 7:
                        raise NoConvergence(f"lost the path between {now:.4g} and {v:.4g} µm") from None
                    todo.append((now + v)/2)
                    continue
                if abs(v - now) > 1e-12:
                    last = (u, now)
                u, factor, now = s.u.ravel(), s.factor, v
                todo.pop()
            out.append(s)
        return Path(np.asarray(values, float), out)

    # ------------------------------------------------------------ around a state
    def modes(self, state, n=4, electrode=None):
        """Small vibrations around an equilibrium.

        Parameters
        ----------
        state : State
            The equilibrium; nodes on a wall stay there.
        n : int
            Number of modes.
        electrode : Electrode, optional
            The one at the voltage of the state.

        Returns
        -------
        modes : fem.Modes
            With the stiffness of the deformed structure.
        """
        m = self.model
        _, K = self._internal(state.u.ravel())
        if electrode is not None:
            diag = K.diagonal()
            np.add.at(diag, electrode.dofs, -state.factor*electrode._force(state.u.ravel())[1])
            K.setdiag(diag)
        hold = np.abs(state.reaction.ravel()) > 0 if state.reaction is not None else np.zeros(self._n, bool)
        I = m.free[~hold[m.free]]
        K, M = K[I][:, I], m.M[I][:, I]
        lu = _splu(K)
        v0 = np.random.default_rng(0).standard_normal(len(I))
        lam, V = eigsh(K, n, M, sigma=0, OPinv=LinearOperator(K.shape, matvec=lu.solve, dtype=float), v0=v0)
        full = np.zeros((self._n, n))
        full[I] = V
        return m._pack(lam, full[m.free])

    def stress(self, state):
        """Stress at the nodes of the mesh, in the axes that turn with the material.

        Parameters
        ----------
        state : State
            An equilibrium.

        Returns
        -------
        stress : ndarray, shape (n, 6)
            xx, yy, zz, yz, xz, xy [MPa], second Piola-Kirchhoff stress. For small
            strains it is the true stress along the turned axes.
        """
        m = self.model
        out, count = np.zeros((len(m.mesh.points), 6)), np.zeros(len(m.mesh.points))
        for e in m._chunks(len(m._edof)):
            H = np.einsum("bjeq,ebi->eqij", m._grad[:, :, e], state.u[m._edof[e]], optimize=True)
            E = (H + np.swapaxes(H, 2, 3) + np.swapaxes(H, 2, 3) @ H)/2
            strain = np.stack([E[..., 0, 0], E[..., 1, 1], E[..., 2, 2], 2*E[..., 1, 2], 2*E[..., 0, 2], 2*E[..., 0, 1]], -1)
            s = np.einsum("eab,eqb->eqa", m._C[m.mesh.body[e]], strain)
            m._to_corners(e, s + m._sigma0(e) if self.residual else s, out, count)
        return out/count[:, None]


def fit_spring(x, force):
    """Spring constants of a measured or calculated curve.

    Parameters
    ----------
    x, force : ndarray
        Displacement [µm] and force [µN], through the origin.

    Returns
    -------
    k, k3 : float
        Of ``F = k x + k3 x³`` [N/m] and [N/m/µm²], for `rom.ReducedModel`.
    """
    x = np.asarray(x, float)
    # relative errors count, so that the small displacements fix k
    A, b = np.stack([np.ones_like(x), x**2], 1), np.asarray(force, float)/x
    return tuple(float(q) for q in np.linalg.lstsq(A, b, rcond=None)[0])


# ------------------------------------------------------------ formulas
def clamped_cubic(length, width, thickness, E):
    """Spring of a beam clamped at both ends that carries a force in the middle.

    The middle plane must stretch when the beam bends. For the shape
    (1 - cos 2πx/L)/2 the force is ``F = k x + k3 x³``.

    Parameters
    ----------
    length, width : float
        Length, and size across the motion [µm].
    thickness : float
        Size along the motion [µm].
    E : float
        Young's modulus [MPa].

    Returns
    -------
    k, k3 : float
        [N/m] and [N/m/µm²]. Their ratio is ``3/(4 t²)``: the spring doubles
        when the beam moves by 1.15 times its thickness.
    """
    I = width*thickness**3/12
    k = 2*np.pi**4*E*I/length**3
    return float(k), float(np.pi**4*E*width*thickness/8/length**3)


def snap_forces(length, width, thickness, rise, E):
    """Bistable curved beam of Qiu, Lang and Slocum.

    A beam made in the shape ``h/2 (1 - cos 2πx/L)``, clamped at both ends and
    pushed in the middle, which must not turn.
    J. Microelectromech. Syst. 13, 137 (2004).

    Parameters
    ----------
    length, width : float
        Span, and size across the motion [µm].
    thickness : float
        Size along the motion [µm].
    rise : float
        Height h of the curve [µm].
    E : float
        Young's modulus [MPa].

    Returns
    -------
    top, bottom : float
        Largest force on the way, and the force that holds it back from
        returning [µN]. Valid for ``rise/thickness`` above about 6.
    """
    f = E*width*thickness**3/12*rise/length**3
    return float(740*f), float(370*f)


def beam_pull_in(length, width, thickness, gap, E, nu=0.0, stress=0.0, ends="fixed"):
    """Pull-in voltage of a beam above a flat electrode.

    The closed form of Osterberg and Senturia, M-TEST, J. Microelectromech.
    Syst. 6, 107 (1997), fitted to simulations.

    Parameters
    ----------
    length, width, thickness : float
        The beam [µm].
    gap : float
        Distance to the electrode [µm].
    E, nu : float
        Young's modulus [MPa] and Poisson's ratio. A beam more than five
        times wider than thick is stiffened by the factor 1/(1 - ν²).
    stress : float
        Residual stress [MPa], counted by (1 - ν) for a fixed beam.
    ends : {"fixed", "free"}
        Held at both ends, or at one.

    Returns
    -------
    V : float
        Pull-in voltage [V]; 0 for a beam that has buckled.
    """
    plate = E/(1 - nu**2) if width > 5*thickness else E
    g1, g2, g3 = (2.79, .97, .42) if ends == "fixed" else (.07, 1.0, .42)
    S = stress*(1 - nu)*thickness*gap**3 if ends == "fixed" else 0.0
    B = plate*thickness**3*gap**3
    edge = 1 + g3*gap/width
    if S == 0:
        c = 4*g1/g2**2
        return float(np.sqrt(c*B/(EPS0*length**4*edge)))
    q = g2*np.sqrt(12*abs(S)/B)*length/2
    D = 1 + 2*(1 - np.cosh(q))/(q*np.sinh(q)) if S > 0 else 1 - 2*(1 - np.cos(q))/(q*np.sin(q))
    V2 = g1*S/(EPS0*length**2*D*edge)
    return float(np.sqrt(V2)) if V2 > 0 and (S > 0 or q < np.pi) else 0.0


def adhesion_energy(free, thickness, gap, E):
    """Adhesion from the free length of a cantilever that sticks to the wafer.

    The beam leaves the anchor and lies flat from the distance `free` on. Its
    bending energy falls when it peels, the adhesion asks for the same energy.

    Parameters
    ----------
    free : float
        Length that does not touch [µm].
    thickness, gap : float
        Of the beam [µm].
    E : float
        Young's modulus [MPa].

    Returns
    -------
    energy : float
        Work of adhesion [J/m²].
    """
    return float(1.5*E*thickness**3*gap**2/free**4)


def stiction_length(thickness, gap, E, energy, ends="free"):
    """Longest beam that comes free of the wafer by itself.

    Parameters
    ----------
    thickness, gap : float
        Of the beam [µm].
    E : float
        Young's modulus [MPa].
    energy : float
        Work of adhesion [J/m²].
    ends : {"free", "fixed"}
        Cantilever, or held at both ends.

    Returns
    -------
    length : float
        [µm]. A cantilever that only touches with its tip peels off below
        this length.
    """
    c = 3/8 if ends == "free" else 24.0
    return float((c*E*thickness**3*gap**2/energy)**.25)
