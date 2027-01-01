"""Variation, surrogate models, influences and yield."""

import csv
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import stats

from mems_sim import devices, masks, process, surrogate, yields
from mems_sim.surrogate import Surrogate
from mems_sim.variation import SHARES, Variable, Variation
from mems_sim.yields import Spec

PDK = process.load("surface_poly")
ONE = {"chip": 1.0}


def free(*names, **more):
    """Variables that belong to no process."""
    return [Variable(n, 3.0, shares=ONE, **more) for n in names]


def sites(pitch=5e3, radius=45e3):
    q = np.arange(-20, 21)*pitch
    xy = np.stack(np.meshgrid(q, q), -1).reshape(-1, 2)
    return xy[np.hypot(*xy.T) < radius]


# ------------------------------------------------------------ variation
def test_variables_of_a_process():
    var = Variation(PDK)
    assert len(var.names) == 20
    d = np.zeros(20)
    assert var.realize(d)[0] == PDK
    d[var.index("poly1 stress")] = 3
    d[var.index("POLY1 line width")] = -3
    p, extra = var.realize(d)
    assert p.film("poly1").stress == pytest.approx(PDK.film("poly1").stress + PDK.film("poly1").tol_stress)
    assert p.etch_of("POLY1").loss == pytest.approx(PDK.etch_of("POLY1").loss - .15) and extra == {}
    with pytest.raises(KeyError):
        var.index("poly9 stress")


def test_distributions():
    z = np.random.default_rng(1).normal(size=200_000)
    for name, cdf in (("normal", stats.norm.cdf), ("uniform", lambda x: stats.uniform.cdf(x, -3, 6)),
                      ("cut", lambda x: stats.truncnorm.cdf(x, -3, 3))):
        d = Variable("a", 1, distribution=name).shape(z)
        assert stats.kstest(d, cdf).statistic < 0.005, name
    assert np.abs(Variable("a", 1, distribution="cut").shape([-9, 9])).max() <= 3 + 1e-9


def test_bad_variables():
    with pytest.raises(ValueError, match="division"):
        Variable("a", 1, shares={"lot": .5})
    with pytest.raises(ValueError, match="distribution"):
        Variable("a", 1, distribution="triangle")
    with pytest.raises(ValueError, match="contradict"):
        Variation(PDK, free("a", "b", "c"), correlation={("a", "b"): .9, ("b", "c"): .9, ("a", "c"): -.9})
    with pytest.raises(ValueError, match="normal"):
        Variation(PDK, free("a") + free("b", distribution="uniform"), correlation={("a", "b"): .9})
    with pytest.raises(ValueError, match="same name"):
        Variation(PDK, free("a", "a"))


def test_correlation():
    var = Variation(PDK, free("a", "b", "c"), correlation={("a", "c"): -.8})
    for d in (var.sample(50_000), var.design(500), var.wafers(sites(), 45e3, 20, 10).reshape(-1, 3)):
        R = np.corrcoef(d.T)
        assert R[0, 2] == pytest.approx(-.8, abs=.04) and abs(R[0, 1]) < .08
    assert var.groups() == [[0, 2], [1]]
    assert var.only(["a", "b"]).groups() == [[0], [1]]


def test_levels_on_wafers():
    xy = sites()
    var = Variation(PDK, [Variable("a", 3.0)])
    d = var.wafers(xy, 45e3, lots=150, wafers=20)[..., 0]
    assert d.shape == (150, 20, len(xy))
    assert d.std() == pytest.approx(1, rel=.06)
    found = yields.levels(d)
    assert found["lot"] == pytest.approx(SHARES["lot"], abs=.07)
    # the smooth part is not independent from chip to chip, so some of it counts as wafer
    assert found["lot"] + found["wafer"] == pytest.approx(SHARES["lot"] + SHARES["wafer"], abs=.05)


def test_radial_and_smooth_patterns():
    xy = sites()
    r = np.hypot(*xy.T)
    up, down = (Variation(PDK, [Variable("a", 3.0, shares={"radial": 1.0}, edge=e)]).wafers(xy, 45e3, 2, 1)[0, 0, :, 0]
                for e in (1, -1))
    assert np.corrcoef(up, r)[0, 1] > .9 and np.allclose(up, -down)
    assert up.std() == pytest.approx(1, rel=.1) and abs(up.mean()) < .1
    d = Variation(PDK, [Variable("a", 3.0, shares={"smooth": 1.0})], length=15e3).wafers(xy, 45e3, 40, 50)[..., 0]
    d = d.reshape(-1, len(xy))
    c = np.corrcoef(d.T)[np.argmin(r)]
    for dist in (5e3, 15e3, 30e3):
        assert c[np.isclose(r, dist)].mean() == pytest.approx(np.exp(-dist**2/(2*15e3**2)), abs=.05)


def test_evaluate_extra_and_map():
    var = Variation(PDK, extra=[Variable("the offset", 3.0, 5.0)])

    def simulation(p, the_offset):
        return {"t": p.film("poly1").thickness, "o": the_offset}
    d = var.sample(20)
    a = var.evaluate(simulation, d)
    assert np.allclose(a["o"], 5 + d[:, -1]) and np.allclose(a["t"], 2 + .05*d[:, var.index("poly1 thickness")])
    with ThreadPoolExecutor(2) as pool:
        b = var.evaluate(simulation, d, map=pool.map)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    with pytest.raises(TypeError, match="the_offset"):
        var.evaluate(lambda p: 1.0, d)


def test_screen_finds_pure_interactions():
    var = Variation(PDK, free("a", "b", "c", "d"))
    kept = var.screen(lambda p, a, b, c, d: a*b + c**2 + 1e-5*d)
    assert kept.names == ["a", "b", "c"]
    with pytest.raises(ValueError, match="no variable"):
        var.screen(lambda p, **x: 1.0)


def test_files(tmp_path):
    var = Variation(PDK, extra=free("x", "y"), correlation={("x", "y"): .5}, length=1e4)
    back = Variation.read(var.save(tmp_path/"v.json"), PDK)
    assert back.variables == var.variables and np.array_equal(back.R, var.R) and back.length == 1e4
    with pytest.raises(ValueError, match="belongs"):
        Variation.read(tmp_path/"v.json", process.load("soi"))
    # another program reads the table and adds a column
    d = var.sample(8)
    with var.write_runs(tmp_path/"runs.csv", d).open() as f:
        rows = list(csv.DictReader(f))
    assert float(rows[3]["poly1 thickness"]) == pytest.approx(2 + .05*d[3, var.index("poly1 thickness")])
    with (tmp_path/"done.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, [*rows[0], "stress"])
        w.writeheader()
        w.writerows({**r, "stress": 2*float(r["x"])} for r in reversed(rows))
    e, result = var.read_runs(tmp_path/"done.csv")
    assert np.allclose(e, d[::-1]) and np.allclose(result["stress"], 2*d[::-1, -2]) and list(result) == ["stress"]


# ------------------------------------------------------------ surrogate and influences
def test_polynomials_are_orthonormal():
    for kind in ("normal", "uniform", "cut"):
        v = Variable("a", 3.0, distribution=kind)
        d = v.shape(stats.norm.ppf((np.arange(400_000) + .5)/400_000))
        P = np.vander(d, 4, increasing=True) @ surrogate._basis(v, 3).T
        assert np.allclose(P.T @ P/len(d), np.eye(4), atol=.01), kind


def test_ishigami():
    """The standard test of sensitivity analysis, with known indices."""
    a, b = 7.0, 0.1
    var = Variation(PDK, [Variable(n, np.pi, distribution="uniform", shares=ONE) for n in "xyz"])
    d = var.design(600)
    x, y, z = var.values(d).T
    s = Surrogate(var, d, {"f": np.sin(x) + a*np.sin(y)**2 + b*z**4*np.sin(x)}, degree=9)
    V1, V2, V13 = (1 + b*np.pi**4/5)**2/2, a**2/8, b**2*np.pi**8*8/225
    V = V1 + V2 + V13
    assert s.sigma("f")**2 == pytest.approx(V, rel=.01) and s.mean("f") == pytest.approx(a/2, rel=.01)
    got = {i.label: (i.first, i.share) for i in s.influences()}
    for name, want in (("x", (V1/V, (V1 + V13)/V)), ("y", (V2/V, V2/V)), ("z", (0, V13/V))):
        assert got[name] == pytest.approx(want, abs=.01)
    labels, S = s.interactions()
    assert S[0, 2] == S[2, 0] == pytest.approx(V13/V, abs=.01) and S[0, 1] < .01


def test_linear_and_group():
    var = Variation(PDK, free("a", "b", "c"), correlation={("a", "b"): .6})
    d = var.design(40)
    s = Surrogate(var, d, {"f": 5 + 2*d[:, 0] + d[:, 1] - 3*d[:, 2]})
    assert s.degree("f") == 1 or s.error["f"] < 1e-9
    group = 4 + 1 + 2*2*.6
    rows = s.influences("f")
    assert [r.label for r in rows] == ["c", "a + b"]
    assert rows[1].share == pytest.approx(group/(group + 9)) and rows[0].slope == pytest.approx(-3)
    assert s.sigma("f") == pytest.approx(np.sqrt(group + 9)) and s.mean("f") == pytest.approx(5)


def test_error_is_honest():
    var = Variation(PDK, free("a", "b"))
    d = var.design(30)

    def f(d):
        return np.exp(.5*d[..., 0])*(2 + np.sin(d[..., 1]))
    s = Surrogate(var, d, {"f": f(d)})
    new = var.sample(4000, seed=5)
    rms = np.sqrt(np.mean((s(new)["f"] - f(new))**2))
    assert rms < 3*s.error["f"] and s.error["f"] < 3*rms
    assert s(new.reshape(4, 10, 100, 2))["f"].shape == (4, 10, 100)
    with pytest.raises(ValueError, match="too few"):
        Surrogate(var, d[:3], {"f": f(d[:3])}, degree=2)
    with pytest.raises(ValueError, match="finite"):
        Surrogate(var, d, {"f": np.full(30, np.nan)})


def test_surrogate_of_a_resonator():
    r = devices.FoldedBeamResonator(pads=False)

    def simulation(p):
        m = r.frame(p).modes(4)
        return {"f": m.frequency[m.along("x")]}
    var = Variation(PDK).screen(simulation)
    assert set(var.names) >= {"POLY1 line width"} and len(var.names) < 6
    s = surrogate.fit(simulation, var)
    new = var.sample(60, seed=3)
    true = var.evaluate(simulation, new)["f"]
    assert np.abs(s(new)["f"]/true - 1).max() < .005
    assert s.influences("f")[0].label == "POLY1 line width"


# ------------------------------------------------------------ yield
def test_yield_of_independent_chips():
    var = Variation(PDK, free("a", "b"))
    d = var.sample(100_000)
    y = yields.estimate({"a": d[:, 0], "b": d[:, 1]}, [Spec("a", -2, 2), Spec("b", high=1)])
    pa, pb = 2*stats.norm.cdf(2) - 1, stats.norm.cdf(1)
    assert y.low < pa*pb < y.high and y.high - y.low < .01
    assert y.fails == pytest.approx({"a": 1 - pa, "b": 1 - pb}, abs=.005)
    assert y.alone == pytest.approx({"a": (1 - pa)*pb, "b": (1 - pb)*pa}, abs=.005)
    assert yields.interval(20, 20)[0] == pytest.approx(.025**(1/20)) and yields.interval(20, 20)[1] == 1
    assert not Spec("a", 0, 1).passes(np.nan)


def test_interval_with_lots_covers_the_truth():
    """Most intervals contain the true yield (93 % of 600), the naive ones do not (31 %)."""
    var = Variation(PDK, [Variable("a", 3.0)])
    truth = 2*stats.norm.cdf(1.5) - 1
    xy = sites(15e3)
    hit = naive = 0
    for seed in range(200):
        d = var.wafers(xy, 45e3, lots=12, wafers=5, seed=seed)[..., 0]
        y = yields.estimate({"a": d}, [Spec("a", -1.5, 1.5)])
        hit += y.low < truth < y.high
        low, high = yields.interval(y.good.sum(), y.good.size)
        naive += low < truth < high
    assert hit/200 > .88 and naive/200 < .5
    with pytest.raises(ValueError, match="one lot"):
        yields.estimate({"a": d[:1]}, [Spec("a", 0)])


def test_all_good_lots():
    y = yields.estimate({"a": np.zeros((10, 3, 5))}, [Spec("a", -1, 1)])
    assert y.value == y.high == 1 and y.low == pytest.approx(.025**.1)


def test_what_if():
    var = Variation(PDK, free("a", "b"))
    d = var.design(20)
    s = Surrogate(var, d, {"f": 2*d[:, 0] + .5*d[:, 1]})
    spec = [Spec("f", -2, 2)]

    def p(sigma, mean=0):
        return np.diff(stats.norm.cdf([-2, 2], mean, sigma))[0]
    now = p(np.hypot(2, .5))
    g = yields.what_if(s, spec)
    assert [q.label for q in g] == ["a", "b"]
    assert g[0].gain == pytest.approx(p(np.hypot(1, .5)) - now, abs=.006)
    worse = {q.label: q.value for q in yields.what_if(s, spec, scale=1, shift=1)}
    assert worse["a"] == pytest.approx(p(np.hypot(2, .5), 2), abs=.006)


def test_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mems_sim import plot
    m = masks.MaskSet(PDK, die=(8000, 8000))
    xy, _ = m.sites()
    var = Variation(PDK, free("a", "b"))
    d = var.wafers(xy, 45e3, 2, 2)
    s = Surrogate(var, var.design(20), {"f": var.design(20).prod(1)})
    fig, ax = plt.subplots(1, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = s(d)["f"]
        plot.wafer_map(ax[0], xy, y[0, 0], m.die, 50e3, good=y[0, 0] > 0, label="f")
        plot.influences(ax[1], s.influences())
        plot.gains(ax[2], yields.what_if(s, [Spec("f", -1, 1)], d))
        fig.canvas.draw()
    assert len(ax[1].patches) == 4
    plt.close(fig)
