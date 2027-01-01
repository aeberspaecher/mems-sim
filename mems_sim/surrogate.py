"""Surrogate models and influences with interactions.

A finite element run takes seconds, a yield estimate needs 100 000 chips. A
`Surrogate` closes the gap: a polynomial in the deviations of the variables,
fitted to a few dozen runs::

    var = Variation(pdk).screen(simulation)
    model = fit(simulation, var)
    model(var.sample(100_000))["frequency"]
    model.influences("frequency")

The polynomials are orthonormal for the distribution of each variable
(polynomial chaos). The variance of the result is then the sum of the squared
coefficients, and the **influence** of a variable is the sum of those in
which it appears: its Sobol index, without further simulations. `first` is
what it does alone, `total` includes all interactions, so the totals may add
up to more than 1.

Variables that are correlated have no influence of their own; they are
treated as one group.

The error comes from leaving out each run in turn and predicting it from the
others. It is small for smooth results. It says nothing about steps and
kinks, such as a contact, and not much about the far tails: the runs cover
about ± 2 to 3 σ.
"""

from dataclasses import dataclass
from itertools import product
from math import comb

import numpy as np

from .variation import Variation


@dataclass
class Influence:
    """Influence of one variable, or of a group of correlated ones.

    Parameters
    ----------
    label : str
        Name of the variable.
    share : float
        Share of the variance with all interactions (total Sobol index).
    first : float
        Share without interactions (first order Sobol index).
    slope : float
        Mean change of the result per σ of the variable; 0 for groups.
    """

    label: str
    share: float
    first: float
    slope: float


def _basis(variable, degree):
    """Coefficients of orthonormal polynomials, lowest power first, in rows."""
    x, w = np.polynomial.legendre.leggauss(400)
    if variable.distribution == "normal":
        x, w = np.polynomial.hermite_e.hermegauss(degree + 1)
        w = w/w.sum()
    else:
        if variable.distribution == "uniform":
            x, w = 3*x, w/2
        else:
            x, w = 3*x, w*np.exp(-4.5*x**2)
            w = w/w.sum()
    V = np.vander(x, degree + 1, increasing=True)
    # Cholesky of the moment matrix turns powers into orthonormal polynomials
    return np.linalg.inv(np.linalg.cholesky((V*w[:, None]).T @ V))


def terms(k, degree):
    """Powers of all polynomial terms up to a total degree.

    Parameters
    ----------
    k : int
        Number of variables.
    degree : int
        Largest sum of the powers.

    Returns
    -------
    powers : ndarray of int, shape (n, k)
        One row per term, the constant first.
    """
    rows = [np.zeros(k, int)]
    for _ in range(degree):
        rows += [r + e for r in rows for e in np.eye(k, dtype=int)]
        rows = list({tuple(r): r for r in rows}.values())
    return np.array(sorted(rows, key=lambda r: (r.sum(), tuple(-r))))


class Surrogate:
    """Polynomial model of one or more results.

    Parameters
    ----------
    variation : Variation
        The variables.
    d : ndarray, shape (n, k)
        Deviations of the runs.
    result : dict of str to ndarray
        Results of the runs, as from `Variation.evaluate()` or
        `Variation.read_runs()`.
    degree : int, optional
        Largest degree. By default the one from 1 to 4 with the smallest
        error, for each result.
    """

    def __init__(self, variation, d, result, degree=None):
        self.variation = variation
        d = np.atleast_2d(np.asarray(d, float))
        n, k = d.shape
        if k != len(variation.variables):
            raise ValueError(f"{k} columns for {len(variation.variables)} variables")
        self.runs, self.result = d, {m: np.asarray(y, float) for m, y in result.items()}
        degrees = [degree] if degree else [p for p in range(1, 5) if 1.3*comb(k + p, p) <= n]
        if not degrees or comb(k + degrees[-1], degrees[-1]) >= n:
            raise ValueError(f"{n} runs are too few for {k} variables")
        self._inverse = np.linalg.inv(variation.L)
        #: root mean square error of a prediction, per result
        self.error = {}
        self._parts = {}
        fits = []
        for p in degrees:
            powers = terms(k, p)
            A = self._matrix(d, powers)
            Q, R = np.linalg.qr(A)
            fits.append((powers, Q, R, np.minimum((Q**2).sum(1), 1 - 1e-12)))
        for name, y in self.result.items():
            if y.shape != (n,) or not np.isfinite(y).all():
                raise ValueError(f"{name}: one finite number per run is needed")
            best = None
            for powers, Q, R, h in fits:
                b = Q.T @ y
                e = np.sqrt(np.mean(((y - Q @ b)/(1 - h))**2))
                if best is None or e < best[0]:
                    best = e, powers, np.linalg.solve(R, b)
            self.error[name], *self._parts[name] = best

    @property
    def names(self):
        """Names of the results."""
        return list(self._parts)

    def degree(self, name):
        """Degree of the polynomial of a result.

        Parameters
        ----------
        name : str
            The result.

        Returns
        -------
        degree : int
            Its total degree.
        """
        return int(self._parts[name][0].sum(1).max())

    def _matrix(self, d, powers):
        u = d @ self._inverse.T
        p = powers.max()
        out = np.ones((len(u), len(powers)))
        for i, v in enumerate(self.variation.variables):
            f = np.vander(u[:, i], p + 1, increasing=True) @ _basis(v, p).T
            out *= f[:, powers[:, i]]
        return out

    def __call__(self, d, chunk=50_000):
        """Predict chips.

        Parameters
        ----------
        d : ndarray, shape (..., k)
            Deviations in units of σ.
        chunk : int
            Chips that are computed at the same time.

        Returns
        -------
        result : dict of str to ndarray, shape (...)
            The results.
        """
        d = np.asarray(d, float)
        flat = d.reshape(-1, d.shape[-1])
        out = {name: np.empty(len(flat)) for name in self.names}
        for i in range(0, len(flat), chunk):
            A = {}
            for name, (powers, c) in self._parts.items():
                if len(powers) not in A:
                    A[len(powers)] = self._matrix(flat[i:i + chunk], powers)
                out[name][i:i + chunk] = A[len(powers)] @ c
        return {name: y.reshape(d.shape[:-1]) for name, y in out.items()}

    def mean(self, name):
        """Mean of a result over independent chips.

        Parameters
        ----------
        name : str
            The result.

        Returns
        -------
        mean : float
            The constant term.
        """
        return float(self._parts[name][1][0])

    def sigma(self, name):
        """Standard deviation of a result over independent chips.

        Parameters
        ----------
        name : str
            The result.

        Returns
        -------
        sigma : float
            Root of the sum of the squared coefficients.
        """
        return float(np.sqrt((self._parts[name][1][1:]**2).sum()))

    def influences(self, name=None):
        """Influences on a result, largest first.

        Parameters
        ----------
        name : str, optional
            The result; not needed if there is only one.

        Returns
        -------
        influences : list of Influence
            One per variable or group of correlated variables.
        """
        powers, c = self._parts[self._one(name)]
        total = (c[1:]**2).sum()
        if not total:
            return []
        out = []
        for g in self.variation.groups():
            uses = powers[:, g].any(1)
            others = np.delete(powers, g, 1).any(1)
            slope = 0.0
            if len(g) == 1:
                unit = (powers.sum(1) == 1) & uses
                slope = float(c[unit][0]*_basis(self.variation.variables[g[0]], 1)[1, 1])
            out.append(Influence(" + ".join(self.variation.names[i] for i in g), float((c[uses]**2).sum()/total),
                                 float((c[uses & ~others]**2).sum()/total), slope))
        return sorted(out, key=lambda q: -q.share)

    def interactions(self, name=None):
        """Shares of the variance that belong to pairs of variables.

        Parameters
        ----------
        name : str, optional
            The result; not needed if there is only one.

        Returns
        -------
        labels : list of str
            Variables or groups.
        shares : ndarray, shape (g, g)
            What a variable does alone on the diagonal, the interaction of
            exactly two beside it (symmetric).
        """
        powers, c = self._parts[self._one(name)]
        total = (c[1:]**2).sum()
        groups = self.variation.groups()
        used = np.stack([powers[:, g].any(1) for g in groups], 1)
        S = np.zeros((len(groups),)*2)
        for i, j in product(range(len(groups)), repeat=2):
            want = np.zeros(len(groups), bool)
            want[[i, j]] = True
            S[i, j] = (c[(used == want).all(1)]**2).sum()/total if total else 0.0
        return [" + ".join(self.variation.names[i] for i in g) for g in groups], S

    def _one(self, name):
        if name is None:
            if len(self._parts) > 1:
                raise ValueError(f"which result: {', '.join(self._parts)}?")
            name = self.names[0]
        return name


def fit(simulation, variation, runs=None, degree=None, seed=0, map=map):
    """Run a simulation and fit a surrogate.

    Parameters
    ----------
    simulation : callable
        ``simulation(process, **extra)``, see `Variation.evaluate()`.
    variation : Variation
        The variables, best after `Variation.screen()`.
    runs : int, optional
        Number of runs, by default twice the number of terms of a quadratic
        polynomial, and at least 12.
    degree : int, optional
        Largest degree, see `Surrogate`.
    seed : int
        Seed of the design.
    map : callable
        Runs the simulation for all chips, e.g. of a `multiprocessing.Pool`.

    Returns
    -------
    surrogate : Surrogate
        The model.
    """
    if not isinstance(variation, Variation):
        raise TypeError("variation must be a Variation")
    runs = runs or max(12, 2*comb(len(variation.variables) + 2, 2))
    d = variation.design(runs, seed)
    return Surrogate(variation, d, variation.evaluate(simulation, d, map), degree)
