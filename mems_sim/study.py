"""Design studies: the best topology, and the best parameters for each.

A `recipe.Recipe` says what may change, its `options` and the ranges in
`vary`. You say what you want: a function that measures a device, one of its
numbers to make small, and limits for the others::

    def measure(r):
        m = r.frame(pdk).modes(4)
        return {"frequency": m.frequency[m.along("x")], "area": r.footprint}

    results = optimize(family, measure, minimize="area",
                       limits={"frequency": (19e3, 21e3)})
    print(table(results))
    results[0].best.fem(pdk).modes()        # the check in 3D

For every topology `optimize()` searches the parameters with differential
evolution. It needs no derivatives, and it copes with devices that cannot be
built. Use fast models in `measure`, such as the beam model of `frames`: a
study needs some hundred devices per topology. Then check the winners with the
finite elements of `fem`.

A real process scatters. `Robust` wraps the function that measures, and the same
search then finds the device with the best yield, or the one whose limits are the
most standard deviations away::

    robust = Robust(measure, variation, specs)      # measure(recipe, process)
    results = optimize(family, robust, maximize="margin", limits={"area": (None, .2)})

The search is random, with a fixed seed. It can miss the optimum: run it again
with another seed or more `effort` before you trust a close decision.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import differential_evolution
from threadpoolctl import threadpool_limits

from .recipe import Recipe, RecipeError
from .variation import _Run


@dataclass
class Result:
    """What a study found for one topology.

    Parameters
    ----------
    topology : dict
        The chosen options.
    best : Recipe or None
        The best device, None if none could be built.
    numbers : dict of str to float
        What was measured on it.
    fulfilled : bool
        Whether it keeps all limits and has no problems.
    complaints : list of str
        Limits it misses, and problems.
    history : list of (dict, dict, bool)
        Every device that was measured: parameters, numbers, and whether it
        keeps all limits without problems.
    tried : int
        Number of different parameter sets, with those that could not be built.
    """

    topology: dict
    best: Recipe | None
    numbers: dict
    fulfilled: bool
    complaints: list
    history: list = field(default_factory=list, repr=False)
    tried: int = 0

    @property
    def name(self):
        """The options in short."""
        return ", ".join(str(v) for v in self.topology.values()) or (self.best.name if self.best else "device")


class Robust:
    """A function for `optimize()` that looks at the scatter of the process.

    Each variable is moved by ± one step around the nominal process. Together with the nominal
    device this gives a parabola for every number in every variable, and with
    it thousands of chips in a moment. All devices are judged on the same chips, so that
    small differences between devices count.

    Parameters
    ----------
    measure : callable
        ``measure(recipe, process, **extra)`` returns a dict of numbers, see `Variation.evaluate()`.
    variation : variation.Variation
        What scatters. Leave out what does not matter, see `Variation.screen()`: every variable
        costs two more runs per device.
    specs : sequence of yields.Spec
        The limits of a good chip.
    step : float
        Step in standard deviations.
    chips : int
        Number of chips.
    seed : int
        Start of the random numbers.

    Notes
    -----
    Returned are the nominal numbers, for each number with a limit ``"σ of …"``, its standard
    deviation, and

    - ``"yield"``: share of chips within all limits. It knows nothing of two
      variables that act together; check the winner with `surrogate.fit()`.
    - ``"margin"``: distance of the mean to the nearest limit in standard deviations. Use it
      first: it still has a slope where no chip is good, or all are.
    """

    def __init__(self, measure, variation, specs, step=1.5, chips=4096, seed=0):
        self.measure, self.variation, self.specs = measure, variation, list(specs)
        self.step, self.chips, self.seed = step, chips, seed

    def _fit(self, recipe):
        """Value, slope and curvature of every number in every variable."""
        k = len(self.variation.variables)
        d = np.r_[np.zeros((1, k)), self.step*np.eye(k), -self.step*np.eye(k)]
        run = _Run(self.variation, lambda p, **extra: self.measure(recipe, p, **extra))
        rows = [run(q) for q in d]
        out = {}
        for n in rows[0]:
            y = np.array([float(q[n]) for q in rows])
            up, down = y[1:k + 1], y[k + 1:]
            out[n] = y[0], (up - down)/2/self.step, (up + down - 2*y[0])/2/self.step**2
        return out

    def chip_values(self, recipe):
        """Numbers of all chips.

        Parameters
        ----------
        recipe : Recipe
            The device.

        Returns
        -------
        values : dict of str to ndarray, shape (chips,)
            From the parabolas.
        """
        d = self.variation.sample(self.chips, seed=self.seed)
        return {n: y0 + d @ a + d**2 @ b for n, (y0, a, b) in self._fit(recipe).items()}

    def __call__(self, recipe):
        d = self.variation.sample(self.chips, seed=self.seed)
        fits = self._fit(recipe)
        out = {n: q[0] for n, q in fits.items()}
        good, margin = np.ones(self.chips, bool), np.inf
        for s in self.specs:
            y0, a, b = fits[s.name]
            y = y0 + d @ a + d**2 @ b
            if not np.isfinite(y).all():
                good[:], margin = False, -1e6
                out[f"σ of {s.name}"] = np.inf
                continue
            good &= s.passes(y)
            sigma = max(float(y.std()), 1e-12*max(abs(y0), 1e-300))
            out[f"σ of {s.name}"] = sigma
            margin = min(margin, (s.high - y.mean())/sigma, (y.mean() - s.low)/sigma)
        out["margin"], out["yield"] = float(margin), float(good.mean())
        return out


def misses(numbers, limits):
    """Which limits are missed, and by how much.

    Parameters
    ----------
    numbers : dict of str to float
        Measured values.
    limits : dict of str to (float or None, float or None)
        Lowest and highest allowed value of each.

    Returns
    -------
    misses : dict of str to float
        Distance to the limit, relative to it; empty if all are kept.
    """
    out = {}
    for k, (low, high) in limits.items():
        v = numbers[k]
        if not np.isfinite(v):
            out[k] = np.inf
        elif low is not None and v < low:
            out[k] = (low - v)/max(abs(low), 1e-30)
        elif high is not None and v > high:
            out[k] = (v - high)/max(abs(high), 1e-30)
    return out


def _search(recipe, measure, goal, sign, limits, process, effort, seed):
    """Differential evolution over the ranges of one topology."""
    names = list(recipe.ranges)
    seen, history = {}, []
    top = {"cost": (4, 0.0), "recipe": None, "numbers": {}, "complaints": ["no device could be built"]}

    def cost(x):
        values = {}
        for k, v in zip(names, x):
            low, high, step = recipe.ranges[k]
            # on the grid of allowed values, which starts at the lowest one
            v = low + step*np.clip(round((v - low)/step), 0, np.floor((high - low)/step + 1e-9))
            values[k] = round(float(v), 6) if step % 1 or low % 1 else int(round(v))
        key = tuple(values.values())
        if key in seen:
            return seen[key]
        # ranks: 0 good, 1 with problems, 2 misses limits, 3 cannot be built; within a rank a number below 1
        try:
            r = recipe.changed(**values)
            n = {k: float(v) for k, v in measure(r).items()}
        except (RecipeError, np.linalg.LinAlgError) as error:
            seen[key] = 3.5
            if top["recipe"] is None:
                top["complaints"] = [str(error)]
            return 3.5
        bad = misses(n, limits)
        if bad or not np.isfinite(n[goal]):
            far = sum(min(v, 1e6) for v in bad.values())
            rank, rest = 2, far/(1 + far)
            words = [f"{k} = {n[k]:.4g} misses its limits" for k in bad] or [f"{goal} is no number"]
        else:
            words = r.problems(process)
            rank, rest = (1 if words else 0), .5 + np.arctan(sign*n[goal]/scale(n[goal]))/np.pi
        history.append((values, n, rank == 0))
        if (rank, rest) < top["cost"]:
            top.update(cost=(rank, rest), recipe=r, numbers=n, complaints=words)
        seen[key] = rank + .999*rest
        return seen[key]

    first = []

    def scale(v):
        """Size of the first good value, so that the numbers stay away from the ends."""
        first.append(abs(v) or 1.0)
        return first[0]

    if names:
        bounds = [recipe.ranges[k][:2] for k in names]
        # the sizes in the recipe are a first guess, often a good one
        own = [float(np.clip(recipe.values[k], *recipe.ranges[k][:2])) for k in names]
        differential_evolution(cost, bounds, popsize=6, maxiter=max(int(18*effort), 1), tol=1e-3, seed=seed, polish=False,
                               init="sobol", x0=own, mutation=(.4, .9), recombination=.8)
    else:
        cost([])
    return Result(recipe.topology, top["recipe"], top["numbers"], top["cost"][0] == 0, top["complaints"], history, len(seen))


class _Job:
    """One topology, for `map` of a process pool."""

    def __init__(self, *more):
        self.more = more

    def __call__(self, data):
        # the matrices are small: several threads for each would only get in each other's way
        with threadpool_limits(1):
            return _search(Recipe.from_dict(data), *self.more)


def optimize(recipe, measure, minimize=None, limits=None, process=None, effort=1.0, seed=0, map=map, maximize=None):
    """Find the best parameters for every topology of a recipe.

    Parameters
    ----------
    recipe : Recipe or list of Recipe
        A recipe with `options` and ranges (`vary`), or several recipes with
        ranges, e.g. from a function that draws them.
    measure : callable
        ``measure(recipe)`` returns a dict of numbers.
    minimize : str
        The number to make small.
    limits : dict of str to (float or None, float or None), optional
        Lowest and highest allowed value of other numbers.
    process : Process, optional
        For the check by `Recipe.problems()`.
    effort : float
        Length of the search; 2 takes twice as many devices.
    seed : int
        Start of the random numbers.
    map : callable, optional
        For example ``multiprocessing.Pool().map``, to treat the topologies at
        the same time. `measure` must be a function of a module then.
    maximize : str, optional
        The number to make large, instead of `minimize`.

    Returns
    -------
    results : list of Result
        One per topology: those that keep all limits first, each group from
        the best to the worst.
    """
    recipes = [q for r in ([recipe] if isinstance(recipe, Recipe) else recipe) for q in r.topologies()]
    if (minimize is None) == (maximize is None):
        raise ValueError("say what to minimize or what to maximize")
    goal, sign = (minimize, 1) if maximize is None else (maximize, -1)
    job = _Job(measure, goal, sign, dict(limits or {}), process, effort, seed)
    results = list(map(job, [r.to_dict() for r in recipes]))
    return sorted(results, key=lambda q: (not q.fulfilled, q.best is None, sign*q.numbers.get(goal, sign*np.inf)))


def table(results):
    """The results as text.

    Parameters
    ----------
    results : list of Result
        From `optimize()`.

    Returns
    -------
    text : str
        A line per topology with the best parameters and the numbers.
    """
    rows = [["topology", "fulfilled", "devices", "best parameters", "numbers"]]
    for r in results:
        best = {k: r.best.parameters[k] for k in r.best.ranges} if r.best else {}
        rows.append([r.name, "yes" if r.fulfilled else "no", str(r.tried), ", ".join(f"{k}={v}" for k, v in best.items()),
                     ", ".join(f"{k}={v:.4g}" for k, v in r.numbers.items())])
    wide = [max(len(q[i]) for q in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(q, wide)).rstrip() for q in rows)


def front(results, x, y):
    """The best compromises between two numbers, both to be small.

    Parameters
    ----------
    results : list of Result
        From `optimize()`.
    x, y : str
        Names of two numbers.

    Returns
    -------
    front : list of (dict, dict, dict)
        Topology, parameters and numbers of every good device that no other one
        beats in both numbers, sorted by `x`.
    """
    good = [(r.topology, p, n) for r in results for p, n, ok in r.history if ok]
    out = []
    for q in sorted(good, key=lambda q: (q[2][x], q[2][y])):
        if not out or q[2][y] < out[-1][2][y]:
            out.append(q)
    return out
