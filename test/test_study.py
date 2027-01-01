"""Design studies."""

import numpy as np
import pytest

from mems_sim import process, recipe, study
from mems_sim.variation import Variable, Variation
from mems_sim.yields import Spec


def measure(r):
    m = r.frame(n=2).modes(4)
    return {"frequency": m.frequency[m.along("x")]/1e3, "area": r.footprint/1e6}


@pytest.fixture(scope="module")
def results():
    family = recipe.load("suspensions")
    data = family.to_dict()
    data["options"]["spring"] = ["folded", "L_shaped"]
    data["steps"] = [s for s in data["steps"] if "when" not in s or set(np.atleast_1d(s["when"]["spring"])) & {"folded", "L_shaped"}]
    for s in data["steps"]:
        if "when" in s:
            s["when"]["spring"] = [v for v in np.atleast_1d(s["when"]["spring"]).tolist() if v != "straight"]
    return study.optimize(recipe.Recipe.from_dict(data), measure, "area", {"frequency": (19.0, 21.0)}, effort=.4)


def test_finds_devices_within_the_limits(results):
    assert all(r.fulfilled and r.best.problems() == [] and 19 <= r.numbers["frequency"] <= 21 for r in results)
    assert results[0].numbers["area"] <= results[1].numbers["area"]
    # better than the best of its own first random devices
    for r in results:
        good = [n["area"] for _, n, ok in r.history if ok]
        assert r.numbers["area"] == min(good)


def test_table_and_front(results):
    assert "folded" in study.table(results)
    front = study.front(results, "area", "frequency")
    f = [n["frequency"] for _, _, n in front]
    assert f == sorted(f, reverse=True)


def test_limit_that_cannot_be_kept():
    r = recipe.load("suspensions").changed(spring="folded").to_dict()
    r.pop("vary"), r.update(options={})
    r["steps"] = [{k: v for k, v in s.items() if k != "when"} for s in r["steps"] if "folded" in np.atleast_1d(s.get("when", {}).get("spring", "folded"))]
    one, = study.optimize(recipe.Recipe.from_dict(r), measure, "area", {"frequency": (500.0, None)})
    assert not one.fulfilled and "frequency" in one.complaints[0]


def test_misses():
    assert study.misses({"a": 1.0, "b": 5.0}, {"a": (2.0, None), "b": (None, 6.0)}) == {"a": .5}


def test_robust_against_a_formula():
    """A number of known scatter, and a limit in the tail of a normal distribution."""
    pdk = process.load("surface_poly")
    r = recipe.load("suspensions")
    var = Variation(pdk, extra=[Variable("drift", .3)]).only(["poly1 thickness", "drift"])
    tol = var.variables[var.index("poly1 thickness")].tol

    def quick(r, p, drift=0.0):
        return {"y": 10*p.film("poly1").thickness + drift**2, "z": 1.0}
    robust = study.Robust(quick, var, [Spec("y", high=10*pdk.film("poly1").thickness + 2*10*tol/3)], chips=20000)
    q = robust(r)
    assert q["y"] == pytest.approx(10*pdk.film("poly1").thickness)
    assert q["σ of y"] == pytest.approx(np.hypot(10*tol/3, np.sqrt(2)*.01), rel=.03)
    assert q["margin"] == pytest.approx(2, abs=.1)
    assert q["yield"] == pytest.approx(.977, abs=.005)
    assert len(robust.chip_values(r)["y"]) == 20000


def test_maximize_compensates_the_line_width():
    """US 6,744,174: a light lattice and wide springs forgive the line width."""
    family = recipe.load("compensated_resonator")
    pdk = family.pdk
    assert family.problems() == []

    def f(r, p):
        m = r.frame(p, n=1).modes(3)
        return {"frequency": m.frequency[m.along("x")]/1e3, "calm": 0.0}

    def slope(r):
        loss = pdk.etch_of("POLY1").loss
        a, b = (f(r, pdk.changed(mask="POLY1", loss=loss + d))["frequency"] for d in (-.05, .05))
        return 1000*(b/a - 1)
    # springs of 8.7 µm with lines of 2.2 µm against lines of 6 µm in the same plate
    calm = family.changed(cells=21, hole=13.0, wall=2.2, L=341, w=8.7)
    plain = family.changed(cells=21, hole=9.2, wall=6.0, L=341, w=8.7)
    assert abs(slope(calm)) < .2*abs(slope(plain))
    for more in ({}, {"minimize": "x", "maximize": "y"}):
        with pytest.raises(ValueError):
            study.optimize(family, lambda r: {"x": 1.0}, **more)
    family.vary(w=(4, 9))
    best = study.optimize(family, lambda r: {"w": r.values["w"]}, maximize="w", effort=.3)[0]
    assert best.numbers["w"] > 8.5
