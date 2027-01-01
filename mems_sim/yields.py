"""Yield: how many chips meet the specification, how sure, and why not.

::

    specs = [Spec("frequency", 27, 33), Spec("pull_in", low=5)]
    y = estimate(model(var.wafers(xy, radius)), specs)
    print(y)                         # 91.3 % (88.0 to 94.1 %)
    what_if(model, specs)            # gain when one tolerance is halved

The functions take a dict of arrays, from a `surrogate.Surrogate`, from
`Variation.evaluate()` or from measured chips. The first axis of the arrays
is the lot if there is more than one axis.

**Confidence.** Chips of one lot share their fate. Counted as independent
they give an interval that is far too narrow. With lots the interval
therefore comes from the scatter between lots. It covers the limited number
of simulated chips, not errors of the model or of the assumed tolerances. In
tests with a known yield the 95 % interval contained it in 92 to 93 % of the
cases, because the yields of lots are not normally distributed.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Spec:
    """Limits of one result.

    Parameters
    ----------
    name : str
        The result.
    low, high : float
        Limits; leave one out for a one-sided specification.
    unit : str
        Unit, for labels.
    """

    name: str
    low: float = -np.inf
    high: float = np.inf
    unit: str = ""

    def passes(self, y):
        """Whether chips meet the specification.

        Parameters
        ----------
        y : ndarray
            The result.

        Returns
        -------
        ok : ndarray of bool
            False as well for a result that is not a number.
        """
        return (np.asarray(y) >= self.low) & (np.asarray(y) <= self.high)

    def __str__(self):
        u = f" {self.unit}" if self.unit else ""
        if np.isinf(self.low):
            return f"{self.name} ≤ {self.high:g}{u}"
        if np.isinf(self.high):
            return f"{self.name} ≥ {self.low:g}{u}"
        return f"{self.name} {self.low:g} to {self.high:g}{u}"


@dataclass
class Yield:
    """A yield with its uncertainty.

    Parameters
    ----------
    value : float
        Share of good chips.
    low, high : float
        Confidence interval.
    lots : ndarray
        Yield of each lot; empty for independent chips.
    fails : dict of str to float
        Share of all chips that miss each specification.
    alone : dict of str to float
        Share of all chips that miss only this specification: what the yield
        would gain without it.
    good : ndarray of bool
        The chips.
    """

    value: float
    low: float
    high: float
    lots: np.ndarray
    fails: dict
    alone: dict
    good: np.ndarray

    def __str__(self):
        return f"{100*self.value:.1f} % ({100*self.low:.1f} to {100*self.high:.1f} %)"


def interval(good, n, confidence=0.95):
    """Confidence interval of a share of independent chips.

    Parameters
    ----------
    good, n : int
        Good chips, and all chips.
    confidence : float
        Probability that the interval contains the true share.

    Returns
    -------
    low, high : float
        Interval of Clopper and Pearson; it is valid for few chips, and for
        none or all good.
    """
    r = stats.binomtest(int(good), int(n)).proportion_ci(confidence, method="exact")
    return float(r.low), float(r.high)


def estimate(result, specs, confidence=0.95):
    """Yield of chips.

    Parameters
    ----------
    result : dict of str to ndarray
        Results, all of the same shape: chips, or lots × … × chips.
    specs : sequence of Spec
        What a good chip has to meet.
    confidence : float
        For the interval.

    Returns
    -------
    yield_ : Yield
        The yield. With lots, the interval follows from Student's t for the
        mean of the lots, in the logit scale, which keeps it between 0 and 1.
    """
    ok = np.stack([s.passes(result[s.name]) for s in specs])
    good = ok.all(0)
    n, value = good.size, float(good.mean())
    lots = good.reshape(len(good), -1).mean(1) if good.ndim > 1 else np.array([])
    if good.ndim > 1 and len(lots) < 2:
        raise ValueError("one lot says nothing about the next: simulate several")
    if len(lots) and 0 < value < 1 and np.ptp(lots) > 0:
        t = stats.t.ppf((1 + confidence)/2, len(lots) - 1)
        half = t*lots.std(ddof=1)/np.sqrt(len(lots))/(value*(1 - value))
        logit = np.log(value/(1 - value))
        low, high = (float(1/(1 + np.exp(-(logit + s*half)))) for s in (-1, 1))
    elif len(lots):
        low, high = interval(round(value*len(lots)), len(lots), confidence)      # all lots equal: count lots
        low, high = min(low, value), max(high, value)
    else:
        low, high = interval(good.sum(), n, confidence)
    fails, alone = {}, {}
    for i, s in enumerate(specs):
        fails[s.name] = fails.get(s.name, 0.0) + float((~ok[i]).mean())
        alone[s.name] = alone.get(s.name, 0.0) + float((~ok[i] & np.delete(ok, i, 0).all(0)).mean())
    return Yield(value, low, high, lots, fails, alone, good)


def levels(y):
    """Division of the variance of a result between lots, wafers and chips.

    Parameters
    ----------
    y : ndarray, shape (lots, wafers, chips)
        The result, simulated or measured.

    Returns
    -------
    shares : dict of str to float
        ``"lot"``, ``"wafer"`` and ``"chip"`` from the nested analysis of
        variance. A component that comes out negative counts as zero.
    """
    y = np.asarray(y, float)
    L, W, C = y.shape
    wafer = y.mean(2)
    lot = wafer.mean(1)
    ms_chip = ((y - wafer[..., None])**2).sum()/(L*W*(C - 1))
    ms_wafer = C*((wafer - lot[:, None])**2).sum()/(L*(W - 1))
    ms_lot = C*W*((lot - lot.mean())**2).sum()/(L - 1)
    v = {"lot": max((ms_lot - ms_wafer)/(C*W), 0.0), "wafer": max((ms_wafer - ms_chip)/C, 0.0), "chip": ms_chip}
    total = sum(v.values())
    return {k: float(q/total) if total else 0.0 for k, q in v.items()}


@dataclass
class Gain:
    """What a measure would bring.

    Parameters
    ----------
    label : str
        The variable.
    value : float
        Yield after the measure.
    gain : float
        Change of the yield.
    """

    label: str
    value: float
    gain: float


def what_if(model, specs, d=None, scale=0.5, shift=0.0):
    """Yield if one tolerance at a time were smaller, largest gain first.

    Parameters
    ----------
    model : Surrogate
        Gives the results.
    specs : sequence of Spec
        The specification.
    d : ndarray, shape (..., k), optional
        Chips as deviations, by default 100 000 independent ones. The same
        chips serve all cases, so the gains are less noisy than the yields.
    scale : float
        Factor on the deviations of the variable.
    shift : float
        Change of its mean [σ].

    Returns
    -------
    gains : list of Gain
        One per variable.
    """
    d = model.variation.sample(100_000) if d is None else np.asarray(d, float)

    def good(q):
        y = model(q)
        return float(np.all([s.passes(y[s.name]) for s in specs], 0).mean())
    base, out = good(d), []
    for i, name in enumerate(model.variation.names):
        q = d.copy()
        q[..., i] = scale*q[..., i] + shift
        v = good(q)
        out.append(Gain(name, v, v - base))
    return sorted(out, key=lambda g: -g.gain)
