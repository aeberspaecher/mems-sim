"""Model order reduction: from a hundred thousand unknowns to a handful.

`FullModel` takes the matrices of a `fem.ElasticModel` or a `frames.Frame` and
the displacements that matter, its `outputs`: the places where sensors read and
electrodes pull. `FullModel.reduce()` projects the matrices on a few shapes and
returns a `rom.CoupledModel`. With the shapes as columns of V the displacements are
u = V q. The forces that are left over must do no work on any shape (Galerkin), so the
reduced matrices are Vᵀ K V and Vᵀ M V, and the static answer is the one on the
basis that is nearest to the full one, measured in elastic energy. Three choices of the shapes:

- ``"krylov"``: the static shapes of forces on the outputs and of
  accelerations, then the shapes that the inertia of those causes, and so on.
  Each step matches two more terms of the response in powers of ω². It
  knows nothing of modes that the outputs do not see. The default, as it mostly
  needs the fewest shapes.
- ``"craig-bampton"``: the static shape that belongs to each output, held at
  1 µm while the other outputs stay at zero, and the eigenmodes with all outputs
  held. Exact for static forces on the outputs. Here an output may be the
  mean over a plate; Craig and Bampton (AIAA J. 6, 1313, 1968) hold single nodes. The
  first coordinates are the outputs themselves, which shows the masses and the springs between
  them. A heavy part between the outputs should be an output too: held in
  place by nothing but its springs it needs many modes.
- ``"modal"``: the lowest eigenmodes, for comparison. It misses the static
  compliance of all modes left out.

`FullModel.check()` compares with the full model: the eigenfrequencies in a
band, and the response between them. Given a band instead of a size,
`reduce()` takes the smallest model that passes the check.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh

from .fem import AXES, _splu
from .rom import CoupledModel

METHODS = ("craig-bampton", "krylov", "modal")


def reading(model, where, axis, tilt=None, lever=1.0):
    """Row that reads the mean displacement or the tilt of a part.

    Parameters
    ----------
    model : fem.ElasticModel or frames.Frame
        The mechanics.
    where : callable
        ``where(x)`` selects the nodes; x has shape (n, 3) for finite elements and
        (n, 2) for a frame.
    axis : {"x", "y", "z"}
        Direction of the displacement.
    tilt : {"x", "y", "z"}, optional
        Read how the displacement grows along this axis instead of its mean:
        ``reading(m, plate, "z", tilt="x")`` is the tilt of a plate.
    lever : float
        Distance from the axis of the tilt [µm]. The reading is the
        displacement there; with 1 it is the angle in rad.

    Returns
    -------
    row : ndarray, shape (3 N,)
        Weights of the displacements of all nodes, ordered x, y, z node by node.
    """
    x = np.asarray(model.xy, float) if hasattr(model, "xy") else model.nodes
    hit = np.nonzero(where(x))[0]
    if not len(hit):
        raise ValueError("no nodes at the chosen place")
    row = np.zeros(3*len(x))
    if tilt is None:
        row[3*hit + AXES[axis]] = 1/len(hit)
        return row
    arm = x[hit, AXES[tilt]] - x[hit, AXES[tilt]].mean()
    if not np.ptp(arm) > 0:
        raise ValueError(f"the nodes do not extend along {tilt}")
    row[3*hit + AXES[axis]] = lever*arm/(arm @ arm)
    return row


@dataclass
class Check:
    """Comparison of a reduced with the full model.

    Parameters
    ----------
    full, reduced : ndarray, shape (k,)
        Eigenfrequencies of the full model in the band, and those of the reduced
        model that belong to them [Hz]; nan where it has no such mode. That does no harm
        if the outputs do not see the mode: else the response is wrong too.
    captured : ndarray, shape (k,)
        Share of each full mode that is found in modes of the reduced model within 20 % of
        its frequency, 0 to 1. Below one half the mode counts as missing.
    at : ndarray, shape (m,)
        Frequencies between the modes where the responses are compared [Hz], the
        first is 0.
    response : ndarray, shape (m,)
        Relative error of the response of all outputs there, the larger one of that to
        forces on the outputs and that to accelerations.
    """

    full: np.ndarray
    reduced: np.ndarray
    captured: np.ndarray
    at: np.ndarray
    response: np.ndarray

    @property
    def frequency_error(self):
        """Largest relative error of the frequencies of modes that the model has."""
        e = np.abs(self.reduced/self.full - 1)
        return float(np.nanmax(e)) if np.isfinite(e).any() else 0.0

    @property
    def response_error(self):
        """Largest relative error of the response."""
        return float(self.response.max())

    @property
    def error(self):
        """The larger of both errors."""
        return max(self.frequency_error, self.response_error)

    def __str__(self):
        lines = ["full [Hz]    reduced [Hz]   error"]
        for a, b in zip(self.full, self.reduced):
            lines.append(f"{a:<12.6g} " + (f"{b:<14.6g} {b/a - 1:.1e}" if np.isfinite(b) else "missing"))
        return "\n".join(lines + [f"response: {self.response_error:.1e} at most, static {self.response[0]:.1e}"])


class FullModel:
    """A large linear model with its outputs, ready to be reduced.

    Factorizations, modes and responses are kept, so that many reductions
    of the same model cost little more than one.

    Parameters
    ----------
    model : fem.ElasticModel or frames.Frame
        The mechanics.
    outputs : dict of str to (callable, str) or ndarray
        Displacements of interest: ``(where, axis)`` for the mean of some nodes, or
        a row from `reading()`.
    rayleigh : (float, float)
        Damping matrix α M + β K, with α [1/s] and β [s]. Quality factors of
        modes are easier to set afterwards, with `CoupledModel.damped()`.
    prestress : bool
        Include the residual stress of the films.

    Attributes
    ----------
    size : int
        Number of unknowns.
    """

    def __init__(self, model, outputs, rayleigh=(0.0, 0.0), prestress=True):
        if not outputs:
            raise ValueError("a reduction needs at least one output")
        self.system, self.rayleigh = model.system(prestress), rayleigh
        self.names = list(outputs)
        rows = [v if isinstance(v, np.ndarray) else reading(model, *v) for v in outputs.values()]
        #: rows of the outputs for the unknowns, one per column
        self.D = np.stack([self.system.T.T @ r for r in rows], axis=1)
        self.size = self.system.K.shape[0]
        self._lu = _splu(self.system.K)
        self._static = self._lu.solve(self.D)
        self._modes, self._bases, self._responses, self._made = None, {}, {}, {}

    # ------------------------------------------------------------ full model
    def _eigen(self, n, apply=None):
        """Lowest n modes; ``apply`` stands for the inverse of the stiffness."""
        K, M = self.system.K, self.system.M
        start = np.random.default_rng(0).standard_normal(self.size)
        if n > self.size - 2:
            raise ValueError(f"a model with {self.size} unknowns is too small for {n} modes")
        op = LinearOperator(K.shape, matvec=apply or self._lu.solve, dtype=float)
        lam, V = eigsh(K, n, M, sigma=0, OPinv=op, v0=op.matvec(M @ start))
        o = np.argsort(lam)
        return lam[o], V[:, o]

    def modes(self, band):
        """Modes of the full model up to a frequency, and at least one above it.

        Parameters
        ----------
        band : float
            Frequency [Hz].

        Returns
        -------
        frequency : ndarray, shape (k,)
            Frequencies [Hz].
        shape : ndarray, shape (size, k)
            Modes in the unknowns of the system, unit modal mass.
        """
        n = 6
        while self._modes is None or self._modes[0][-1] <= band:
            n = n if self._modes is None else min(2*len(self._modes[0]), self.size - 2)
            if self._modes is not None and n <= len(self._modes[0]):
                break
            lam, V = self._eigen(min(n, self.size - 2))
            if lam[0] <= 0:
                raise ValueError("the structure has buckled: its stiffness is not positive")
            self._modes = np.sqrt(lam)/(2*np.pi), V
        f, V = self._modes
        k = min(np.searchsorted(f, band, "right") + 1, len(f))
        return f[:k], V[:, :k]

    def _forces(self):
        """Loads: a force on each output, then accelerations along x, y, z."""
        return np.c_[self.D, self.system.load]

    def response(self, frequency):
        """Response of the full model, from one factorization per frequency.

        Parameters
        ----------
        frequency : float
            Frequency [Hz].

        Returns
        -------
        H : ndarray, shape (outputs, outputs + 3)
            Displacement of each output per force on each output [µm/µN] and per
            acceleration along x, y, z [µm per µm/s²]; complex with Rayleigh damping.
        """
        return self._response(float(frequency), *self.rayleigh)

    def _response(self, f, a, b):
        if (f, a, b) not in self._responses:
            s, w, B = self.system, 2*np.pi*f, self._forces()
            if not w:
                X = self._lu.solve(B)
            elif a or b:
                X = _splu(((1 + 1j*w*b)*s.K + (1j*w*a - w**2)*s.M).astype(complex)).solve(B.astype(complex))
            else:
                X = _splu(s.K - w**2*s.M).solve(B)
            self._responses[f, a, b] = self.D.T @ X
        return self._responses[f, a, b]

    # ------------------------------------------------------------ bases
    def _held(self):
        """Static shapes of the outputs at 1 µm, without outputs that follow from others."""
        F = self.D.T @ self._static
        d = 1/np.sqrt(np.diag(F))
        keep = []
        for i in range(len(F)):                                  # Gram-Schmidt in the energy
            k = keep + [i]
            if np.linalg.eigvalsh((F*d*d[:, None])[np.ix_(k, k)])[0] > 1e-9:
                keep = k
        X = np.linalg.solve(F[np.ix_(keep, keep)], self._static[:, keep].T).T
        return X, self.D[:, keep]

    def _basis(self, method, n):
        """Shapes of a method and the projected matrices, at least n where there are so many."""
        if method not in METHODS:
            raise ValueError(f"no method {method!r}: choose one of {', '.join(METHODS)}")
        have = self._bases.get(method)
        if have is None or have[0].shape[1] < n and not have[1]:
            V = getattr(self, "_" + method.replace("-", "_"))(n)
            s = self.system
            K, M = V.T @ (s.K @ V), V.T @ (s.M @ V)
            self._bases[method] = V, V.shape[1] < n, (K + K.T)/2, (M + M.T)/2, V.T @ (s.C @ V)
        return self._bases[method]

    def _modal(self, n):
        return self._eigen(min(n, self.size - 2))[1]

    def _craig_bampton(self, n):
        X, D = self._held()
        inner = min(n, self.size - 2) - X.shape[1]
        if inner < 1:
            return X

        def apply(f):
            """Shape under forces f while the outputs are held."""
            u = self._lu.solve(f)
            return u - X @ (D.T @ u)
        return np.c_[X, self._eigen(min(inner, self.size - X.shape[1] - 2), apply)[1]]

    def _krylov(self, n):
        M = self.system.M
        V = np.zeros((self.size, 0))
        X = self._lu.solve(self._forces())
        while V.shape[1] < n:
            new = []
            for x in X.T:
                size = np.sqrt(x @ (M @ x))
                for _ in range(2):                               # twice is enough for orthogonality
                    x = x - V @ (V.T @ (M @ x))
                left = np.sqrt(max(x @ (M @ x), 0.0))
                if left > 1e-8*size and size > 0:
                    V = np.c_[V, x/left]
                    new.append(x/left)
            if not new:
                break
            X = self._lu.solve(M @ np.stack(new, axis=1))
        return V

    # ------------------------------------------------------------ reduction
    def reduce(self, size=None, band=None, tol=1e-3, method="krylov", largest=80, **more):
        """A small model with the same outputs.

        Parameters
        ----------
        size : int, optional
            Number of coordinates. With Craig-Bampton the first ones are the
            outputs themselves.
        band : float, optional
            Without a size: take the smallest model whose `check()` up to this frequency [Hz] passes.
        tol : float
            Largest relative error of frequencies and responses.
        method : {"krylov", "craig-bampton", "modal"}
            Choice of the shapes, see the module.
        largest : int
            Where the search for a size gives up.
        **more
            Further fields of the model, e.g. `electrodes` or `name`.

        Returns
        -------
        model : rom.CoupledModel
            The reduced model.
        """
        if (size is None) == (band is None):
            raise ValueError("give either the size or the band")
        if size is not None:
            V, *_ = self._basis(method, size)
            if V.shape[1] < size:
                raise ValueError(f"{method} finds only {V.shape[1]} shapes")
            return self._project(method, size, **more)
        self._points(band)
        n, top, best = 1, 16, (np.inf, 0)
        while n <= largest:
            count = self._basis(method, min(top, largest))[0].shape[1]
            while n <= min(count, top):
                error = self._compare(*self._small(method, n), band).error
                if error <= tol:
                    return self._project(method, n, **more)
                best = min(best, (error, n))
                n += 1
            if count < top:
                break
            top *= 2
        raise ValueError(f"no model with up to {n - 1} coordinates reaches the tolerance; the best has {best[1]} and an "
                         f"error of {best[0]:.1e}")

    def _small(self, method, n):
        V, _, K, M, _ = self._bases[method]
        return V[:, :n], K[:n, :n], M[:n, :n]

    def _project(self, method, n, **more):
        V, K, M = self._small(method, n)
        C = self._bases[method][4][:n, :n]
        a, b = self.rayleigh
        basis = (self.system.T @ V).reshape(-1, 3, n)
        # the nodes do not tell all unknowns, e.g. the rotations of a frame
        self._made[id(basis)] = basis, V
        return CoupledModel(M, K, dict(zip(self.names, self.D.T @ V)), a*M + b*K, V.T @ self.system.load, coriolis=C,
                            basis=basis, **more)

    # ------------------------------------------------------------ check
    def _points(self, band):
        """Frequencies between the modes in a band, the widest gaps first, and 0."""
        f, _ = self.modes(band)
        edge = np.r_[0, f]
        middle = (edge[1:] + edge[:-1])/2
        wide = np.diff(edge)/middle
        # above the last mode the band may end before the middle of the gap
        ok = (middle <= band) & (wide > .02)
        best = np.argsort(-wide*ok, kind="stable")[:min(8, ok.sum())]
        return np.r_[0, np.sort(middle[best])]

    def check(self, model, band):
        """Compare a reduced model with this one.

        Damping is left out on both sides. The responses are compared between the
        resonances, where they stay finite.

        Parameters
        ----------
        model : rom.CoupledModel
            A model from `reduce()` of this object.
        band : float
            Highest frequency [Hz].

        Returns
        -------
        check : Check
            Errors of the frequencies and of the response.
        """
        if id(model.basis) not in self._made:
            raise ValueError("the model was not reduced from this one")
        return self._compare(self._made[id(model.basis)][1], model.stiffness, model.mass, band)

    def _compare(self, V, K, M, band):
        f, full = self.modes(band)
        inside = f <= band
        f, full = f[inside], full[:, inside]
        lam, q = eigh(K, M)
        mine = np.sqrt(np.maximum(lam, 0))/(2*np.pi)
        far = np.abs(np.log(np.maximum(mine, 1e-300)/f[:, None]))
        # modes of equal frequency mix, so all neighbours count
        captured = ((full.T @ (self.system.M @ V) @ q)**2*(far < .2)).sum(1)
        seen = np.nonzero(captured > .5)[0]
        out = np.full(len(f), np.nan)
        if len(seen):
            i, j = linear_sum_assignment(far[seen])
            out[seen[i]] = mine[j]
        L, B = self.D.T @ V, V.T @ self._forces()
        at, errors, n = self._points(band), [], self.D.shape[1]
        for a in at:
            H = self._response(float(a), 0.0, 0.0)
            d = L @ np.linalg.solve(K - (2*np.pi*a)**2*M, B) - H
            errors.append(max(np.linalg.norm(d[:, p])/np.linalg.norm(H[:, p]) for p in (slice(0, n), slice(n, None))
                              if np.linalg.norm(H[:, p]) > 0))
        return Check(f, out, captured, at, np.array(errors))
