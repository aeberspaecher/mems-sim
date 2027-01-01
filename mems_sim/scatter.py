"""How process tolerances spread a result: sensitivities and Monte Carlo.

The functions take any ``quantity(process)`` that returns a number, e.g.
``lambda p: device.frame(p).modes(1).frequency[0]``. This is the small
version for design work. Correlated wafers are in `variation`, models for slow
simulations and influences with interactions in `surrogate`, yield with
confidence limits in `yields`.
"""

from dataclasses import dataclass, replace

import numpy as np

from .process import Deposit, Etch

_FIELDS = {Deposit: (("thickness", "tol_thickness"), ("stress", "tol_stress")), Etch: (("loss", "tol_loss"),)}


def tolerances(process):
    """All toleranced numbers of a process.

    Parameters
    ----------
    process : Process
        The process.

    Returns
    -------
    items : list of (str, int, str, float)
        Label, number of the step, field and tolerance (3σ).
    """
    out = []
    for i, s in enumerate(process.steps):
        for name, tol in _FIELDS.get(type(s), ()):
            if getattr(s, tol):
                what = s.film if isinstance(s, Deposit) else s.mask
                out.append((f"{what} {'line width' if name == 'loss' else name}", i, name, getattr(s, tol)))
    return out


def _shifted(process, i, name, d):
    steps = list(process.steps)
    steps[i] = replace(steps[i], **{name: getattr(steps[i], name) + d})
    return replace(process, steps=steps)


@dataclass
class Influence:
    """Influence of one tolerance.

    Parameters
    ----------
    label : str
        What varies.
    slope : float
        Change of the result per unit of the parameter.
    sigma : float
        Standard deviation of the parameter.
    share : float
        Share of the variance of the result, linear.
    """

    label: str
    slope: float
    sigma: float
    share: float


def influences(quantity, process):
    """Linear influence of every tolerance, largest first.

    Parameters
    ----------
    quantity : callable
        ``quantity(process)`` returns a number.
    process : Process
        The nominal process.

    Returns
    -------
    influences : list of Influence
        Those with an effect. The standard deviation of the result is the
        root of the sum of (slope sigma)².
    """
    rows = []
    for label, i, name, tol in tolerances(process):
        s = tol/3
        slope = (quantity(_shifted(process, i, name, s)) - quantity(_shifted(process, i, name, -s)))/(2*s)
        rows.append((label, slope, s))
    total = sum((a*s)**2 for _, a, s in rows)
    if not total:
        return []
    out = [Influence(n, a, s, (a*s)**2/total) for n, a, s in rows]
    return sorted((r for r in out if r.share > 1e-9), key=lambda r: -r.share)


def monte_carlo(quantity, process, n=200, seed=0):
    """Results of randomly made devices.

    Parameters
    ----------
    quantity : callable
        ``quantity(process)`` returns a number or an array.
    process : Process
        The nominal process.
    n : int
        Number of devices.
    seed : int
        Seed of the random numbers.

    Returns
    -------
    values : ndarray, shape (n, ...)
        The results.
    """
    rng = np.random.default_rng(seed)
    return np.array([quantity(process.sample(rng)) for _ in range(n)])
