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

The search is random, with a fixed seed. It can miss the optimum: run it again
with another seed or more `effort` before you trust a close decision.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import differential_evolution
from threadpoolctl import threadpool_limits

from .recipe import Recipe, RecipeError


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


def _search(recipe, measure, minimize, limits, process, effort, seed):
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
        if bad or not np.isfinite(n[minimize]):
            far = sum(min(v, 1e6) for v in bad.values())
            rank, rest = 2, far/(1 + far)
            words = [f"{k} = {n[k]:.4g} misses its limits" for k in bad] or [f"{minimize} is no number"]
        else:
            words = r.problems(process)
            rank, rest = (1 if words else 0), .5 + np.arctan(n[minimize]/scale(n[minimize]))/np.pi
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


def optimize(recipe, measure, minimize, limits=None, process=None, effort=1.0, seed=0, map=map):
    """Find the best parameters for every topology of a recipe.

    Parameters
    ----------
    recipe : Recipe or list of Recipe
        A recipe with `options` and ranges (`vary`), or several recipes with
        ranges, e.g. from a function that draws them.
    measure : callable
        ``measure(recipe)`` returns a dict of numbers.
    minimize : str
        The number to make small. Return a negative value to make one large.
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

    Returns
    -------
    results : list of Result
        One per topology: those that keep all limits first, each group from
        the best to the worst.
    """
    recipes = [q for r in ([recipe] if isinstance(recipe, Recipe) else recipe) for q in r.topologies()]
    job = _Job(measure, minimize, dict(limits or {}), process, effort, seed)
    results = list(map(job, [r.to_dict() for r in recipes]))
    return sorted(results, key=lambda q: (not q.fulfilled, q.best is None, q.numbers.get(minimize, np.inf)))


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
