"""What varies, and how chips of a lot resemble each other.

A `Variable` is one number that differs from chip to chip: a film thickness,
a residual stress, a line width, or anything else that a simulation takes.
`Variation` collects them, draws random chips and runs a simulation::

    var = Variation(process.load("surface_poly"))
    d = var.sample(1000)                       # independent chips
    result = var.evaluate(simulation, d)       # dict of arrays

Random numbers are **deviations** in units of σ, one column per variable, so
a chip is a row such as ``[0.3, -1.2, ...]``. All other modules of the yield
chain (`surrogate`, `yields`) exchange this table. `Variation.write_runs()`
stores it with physical values as CSV, for a simulation in another program.

The variance of every variable is divided among levels (`LEVELS`):

- ``lot``: the same for all wafers of a lot,
- ``wafer``: the same for all chips of a wafer,
- ``radial``: a fixed pattern on every wafer, different at centre and edge,
- ``smooth``: random, but alike for neighbouring chips,
- ``chip``: different for every chip.

`Variation.wafers()` uses the levels, `Variation.sample()` draws every chip
from a lot of its own.

The default division rests on one published measurement: 21 runs of an
oxidation furnace with 47 % of the variance between runs, 34 % between
places in the furnace and 18 % within (NIST/SEMATECH e-Handbook of
Statistical Methods, section 3.5.1.4). That it holds for other steps, and how
the rest is divided on the wafer, are assumptions. Use your own data.
"""

import csv
import dataclasses
import inspect
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from .scatter import tolerances

LEVELS = ("lot", "wafer", "radial", "smooth", "chip")
#: default division of the variance, see the module docstring
SHARES = {"lot": 0.47, "wafer": 0.34, "radial": 0.06, "smooth": 0.07, "chip": 0.06}
_CUT = (ndtr(-3.0), ndtr(3.0))


@dataclass(frozen=True)
class Variable:
    """One number that varies.

    Parameters
    ----------
    name : str
        Name. If the variable is not part of the process, the simulation
        gets it as an argument of this name, with ``_`` for spaces.
    tol : float
        Tolerance: 3σ for a normal distribution, half the width for a
        uniform one.
    nominal : float
        Nominal value.
    step : int, optional
        Number of the process step that it changes.
    field : str, optional
        Field of this step, e.g. ``"thickness"``.
    distribution : {"normal", "cut", "uniform"}
        ``"cut"`` is a normal distribution without the values beyond the
        tolerance, as after an inspection.
    shares : dict of str to float
        Division of the variance among the `LEVELS`; the sum is 1.
    edge : {1, -1}
        Sign of the radial pattern: whether the value is larger at the edge
        of the wafer or in its centre.
    """

    name: str
    tol: float
    nominal: float = 0.0
    step: int | None = None
    field: str | None = None
    distribution: str = "normal"
    shares: dict = dataclasses.field(default_factory=lambda: dict(SHARES))
    edge: int = 1

    def __post_init__(self):
        if self.distribution not in ("normal", "cut", "uniform"):
            raise ValueError(f"unknown distribution {self.distribution!r}")
        if set(self.shares) - set(LEVELS) or min(self.shares.values()) < 0 or abs(sum(self.shares.values()) - 1) > 1e-9:
            raise ValueError(f"{self.name}: shares must be a division of 1 among {', '.join(LEVELS)}")
        if self.edge not in (1, -1):
            raise ValueError("edge is 1 or -1")

    def shape(self, z):
        """Deviations with the distribution of the variable.

        Parameters
        ----------
        z : array_like
            Standard normal numbers.

        Returns
        -------
        d : ndarray
            Deviations; the value is nominal + d tol/3.
        """
        z = np.asarray(z, float)
        if self.distribution == "normal":
            return z
        if self.distribution == "uniform":
            return 6*ndtr(z) - 3
        return ndtri(_CUT[0] + (_CUT[1] - _CUT[0])*ndtr(z))


class Variation:
    """Everything that varies.

    Parameters
    ----------
    process : Process
        The nominal process.
    variables : list of Variable, optional
        By default all tolerances of the process with the default division.
    extra : list of Variable
        Further variables, e.g. ones the process does not know.
    correlation : dict of (str, str) to float
        Correlation coefficients between pairs of variables. Both must be
        normal and have the same shares.
    length : float
        Distance over which the smooth part changes [µm].
    """

    def __init__(self, process, variables=None, extra=(), correlation=None, length=20e3):
        if variables is None:
            variables, seen = [], set()
            for label, i, name, tol in tolerances(process):
                label = f"{label}, step {i}" if label in seen else label
                seen.add(label)
                variables.append(Variable(label, tol, getattr(process.steps[i], name), i, name))
        self.process = process
        self.variables = list(variables) + list(extra)
        self.correlation = dict(correlation or {})
        self.length = length
        if len(set(self.names)) < len(self.names):
            raise ValueError("two variables have the same name")
        self.R = np.eye(len(self.variables))
        for (a, b), r in self.correlation.items():
            i, j = self.index(a), self.index(b)
            u, v = self.variables[i], self.variables[j]
            if {u.distribution, v.distribution} != {"normal"}:
                raise ValueError(f"{a} and {b}: only normal variables can be correlated")
            if u.shares != v.shares:
                raise ValueError(f"{a} and {b}: correlated variables need the same shares")
            self.R[i, j] = self.R[j, i] = r
        if np.linalg.eigvalsh(self.R).min() < 1e-9:
            raise ValueError("the correlations contradict each other")
        #: correlated = L @ independent
        self.L = np.linalg.cholesky(self.R)

    def __repr__(self):
        return f"Variation({self.process.name}: {', '.join(self.names)})"

    @property
    def names(self):
        """Names of the variables."""
        return [v.name for v in self.variables]

    def index(self, name):
        """Column of a variable.

        Parameters
        ----------
        name : str
            Its name.

        Returns
        -------
        i : int
            The column.
        """
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"no variable {name!r}; there are {', '.join(self.names)}") from None

    def only(self, names):
        """The variation of some variables, the others stay nominal.

        Parameters
        ----------
        names : sequence of str
            The variables to keep.

        Returns
        -------
        variation : Variation
            A smaller one.
        """
        for n in names:
            self.index(n)
        # partners of a correlation that are dropped do not matter for the rest
        return Variation(self.process, [v for v in self.variables if v.name in names],
                         correlation={p: r for p, r in self.correlation.items() if set(p) <= set(names)},
                         length=self.length)

    def changed(self, name, **values):
        """The variation with other properties of one variable.

        Parameters
        ----------
        name : str
            The variable.
        **values
            New fields, e.g. ``tol=0.05``.

        Returns
        -------
        variation : Variation
            A new one.
        """
        i = self.index(name)
        v = [replace(u, **values) if k == i else u for k, u in enumerate(self.variables)]
        return Variation(self.process, v, correlation=self.correlation, length=self.length)

    def groups(self):
        """Variables that are connected by correlations.

        Returns
        -------
        groups : list of list of int
            Columns; groups are independent of each other.
        """
        from scipy.sparse.csgraph import connected_components
        n, label = connected_components(self.R != 0, directed=False)
        return [list(np.flatnonzero(label == g)) for g in range(n)]

    # ------------------------------------------------------------ random chips
    def shape(self, z):
        """Deviations from correlated standard normal numbers.

        Parameters
        ----------
        z : ndarray, shape (..., k)
            One column per variable.

        Returns
        -------
        d : ndarray, shape (..., k)
            Deviations in units of σ.
        """
        return np.stack([v.shape(z[..., i]) for i, v in enumerate(self.variables)], -1)

    def sample(self, n, seed=0):
        """Chips that have nothing in common, each from its own lot.

        Parameters
        ----------
        n : int
            Number of chips.
        seed : int
            Seed of the random numbers.

        Returns
        -------
        d : ndarray, shape (n, k)
            Deviations in units of σ.
        """
        return self.shape(np.random.default_rng(seed).normal(size=(n, len(self.variables))) @ self.L.T)

    def design(self, n, seed=0):
        """Chips for a surrogate model, spread more evenly than random ones.

        Parameters
        ----------
        n : int
            Number of runs.
        seed : int
            Seed of the Latin hypercube.

        Returns
        -------
        d : ndarray, shape (n, k)
            Deviations in units of σ.
        """
        from scipy.stats import qmc
        u = qmc.LatinHypercube(len(self.variables), seed=seed, optimization="random-cd").random(n)
        return self.shape(ndtri(u) @ self.L.T)

    def wafers(self, xy, radius, lots=10, wafers=25, seed=0):
        """Chips of complete wafers.

        Parameters
        ----------
        xy : ndarray, shape (m, 2)
            Places of the chips [µm], e.g. from `masks.MaskSet.sites()`.
        radius : float
            Usable radius of the wafer [µm]; the radial pattern has mean 0
            and variance 1 on this circle.
        lots, wafers : int
            Number of lots, and of wafers in each.
        seed : int
            Seed of the random numbers.

        Returns
        -------
        d : ndarray, shape (lots, wafers, m, k)
            Deviations in units of σ. The radial patterns of all variables
            lie on top of each other, so on a wafer even independent
            variables are slightly correlated.
        """
        xy = np.asarray(xy, float)
        rng = np.random.default_rng(seed)
        k, m = len(self.variables), len(xy)
        s = {q: np.sqrt([v.shares.get(q, 0.0) for v in self.variables]) for q in LEVELS}
        z = s["lot"]*(rng.normal(size=(lots, 1, 1, k)) @ self.L.T)
        z = z + s["wafer"]*(rng.normal(size=(lots, wafers, 1, k)) @ self.L.T)
        z = z + s["chip"]*(rng.normal(size=(lots, wafers, m, k)) @ self.L.T)
        pattern = np.sqrt(3)*(2*(xy**2).sum(1)/radius**2 - 1)
        z += pattern[:, None]*s["radial"]*[v.edge for v in self.variables]
        if s["smooth"].any():
            dist2 = ((xy[:, None] - xy[None])**2).sum(2)
            w, Q = np.linalg.eigh(np.exp(-dist2/(2*self.length**2)))
            use = w > 1e-6*w.max()
            root = Q[:, use]*np.sqrt(w[use])
            g = rng.normal(size=(lots, wafers, k, use.sum())) @ root.T
            z += s["smooth"]*(np.swapaxes(g, 2, 3) @ self.L.T)
        return self.shape(z)

    # ------------------------------------------------------------ simulation
    def values(self, d):
        """Physical values.

        Parameters
        ----------
        d : ndarray, shape (..., k)
            Deviations.

        Returns
        -------
        x : ndarray, shape (..., k)
            Nominal value plus deviation.
        """
        return np.array([v.nominal for v in self.variables]) + np.asarray(d)*[v.tol/3 for v in self.variables]

    def realize(self, d):
        """The process of one chip.

        Parameters
        ----------
        d : ndarray, shape (k,)
            Deviations.

        Returns
        -------
        process : Process
            The process with the values of this chip.
        extra : dict of str to float
            Values of the variables outside the process.
        """
        steps, extra = list(self.process.steps), {}
        for v, x in zip(self.variables, self.values(d)):
            if v.step is None:
                extra[v.name.replace(" ", "_")] = float(x)
            else:
                steps[v.step] = replace(steps[v.step], **{v.field: float(x)})
        return replace(self.process, steps=steps), extra

    def evaluate(self, simulation, d, map=map):
        """Simulate chips.

        Parameters
        ----------
        simulation : callable
            ``simulation(process, **extra)`` returns a number or a dict of
            numbers.
        d : ndarray, shape (n, k)
            Deviations.
        map : callable
            Runs the simulation for all chips, e.g. the `map` of a
            `multiprocessing.Pool`.

        Returns
        -------
        result : dict of str to ndarray
            One array per result; a single number is called ``"result"``.
        """
        rows = list(map(_Run(self, simulation), np.atleast_2d(d)))
        return {name: np.array([r[name] for r in rows]) for name in rows[0]}

    def screen(self, simulation, level=1e-4, map=map):
        """Find the variables that matter, with one run for each.

        All variables are moved away from their nominal value first, so that
        one that only acts together with another is found as well.

        Parameters
        ----------
        simulation : callable
            See `evaluate()`.
        level : float
            Variables are dropped if their share of the squared changes is
            smaller than this in every result.
        map : callable
            See `evaluate()`.

        Returns
        -------
        variation : Variation
            The variables that matter.
        """
        k = len(self.variables)
        d = np.full((k + 1, k), 0.8)
        d[np.arange(k), np.arange(k)] = -1.1
        y = np.stack(list(self.evaluate(simulation, d, map).values()), 1)
        change = (y[:-1] - y[-1])**2
        total = change.sum(0)
        share = (change/np.where(total > 0, total, 1)).max(1)
        keep = [n for n, s in zip(self.names, share) if s > level]
        if not keep:
            raise ValueError("no variable changes the result")
        return self.only(keep)

    # ------------------------------------------------------------ files
    def write_runs(self, path, d):
        """Write chips as a CSV table for another program.

        Parameters
        ----------
        path : str or Path
            File name.
        d : ndarray, shape (n, k)
            Deviations.

        Returns
        -------
        path : Path
            The file: number of the run and physical values.
        """
        path = Path(path)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", *self.names])
            w.writerows([i, *map(repr, row)] for i, row in enumerate(self.values(d).tolist()))
        return path

    def read_runs(self, path):
        """Read a CSV table of runs, with the results of another program.

        Parameters
        ----------
        path : str or Path
            File name. Columns with names of variables are physical values,
            all others except ``run`` are results.

        Returns
        -------
        d : ndarray, shape (n, k)
            Deviations.
        result : dict of str to ndarray
            The results.
        """
        with Path(path).open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        table = {n: np.array([float(r[n]) for r in rows]) for n in rows[0]}
        missing = set(self.names) - set(table)
        if missing:
            raise ValueError(f"{path} has no column {', '.join(sorted(missing))}")
        d = np.stack([(table[v.name] - v.nominal)/(v.tol/3) for v in self.variables], 1)
        return d, {n: y for n, y in table.items() if n not in self.names and n != "run"}

    def save(self, path):
        """Write the variables as JSON; the process has its own file.

        Parameters
        ----------
        path : str or Path
            File name.

        Returns
        -------
        path : Path
            The file.
        """
        path = Path(path)
        path.write_text(json.dumps({
            "process": self.process.name, "length": self.length, "variables": [asdict(v) for v in self.variables],
            "correlation": [[a, b, r] for (a, b), r in self.correlation.items()]}, indent=1, ensure_ascii=False),
            encoding="utf-8")
        return path

    @classmethod
    def read(cls, path, process):
        """Read variables from JSON.

        Parameters
        ----------
        path : str or Path
            File name.
        process : Process
            The process they belong to.

        Returns
        -------
        variation : Variation
            The variation.
        """
        q = json.loads(Path(path).read_text(encoding="utf-8"))
        if q["process"] != process.name:
            raise ValueError(f"{path} belongs to the process {q['process']!r}, not {process.name!r}")
        return cls(process, [Variable(**v) for v in q["variables"]], length=q["length"],
                   correlation={(a, b): r for a, b, r in q["correlation"]})


class _Run:
    """One simulation; a class so that other processes can receive it."""

    def __init__(self, variation, simulation):
        self.variation, self.simulation = variation, simulation

    def __call__(self, d):
        process, extra = self.variation.realize(d)
        if extra:
            p = inspect.signature(self.simulation).parameters
            if not any(q.kind is q.VAR_KEYWORD for q in p.values()) and set(extra) - set(p):
                raise TypeError(f"the simulation has no argument {', '.join(sorted(set(extra) - set(p)))}")
        y = self.simulation(process, **extra)
        return y if isinstance(y, dict) else {"result": y}
