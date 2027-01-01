"""Design rules, also against KLayout, and the mask set."""

import json

import numpy as np
import pytest

from mems_sim import devices, drc, elements as el, masks, process
from mems_sim.layout import Layout, area, boolean, disk, rect

PDK = process.load("surface_poly")


def kinds(layout, rules=PDK):
    return [(v.rule["rule"], v.rule.get("layer", v.rule.get("inner"))) for v in drc.check(layout, rules)]


def test_width_and_space():
    bad = Layout({"POLY1": [rect(0, 0, 50, 1.9), rect(0, 5, 50, 4)]})
    assert kinds(bad) == [("width", "POLY1")]
    assert drc.space([rect(0, 0, 50, 2), rect(0, 3.9, 50, 2)], 2)
    good = Layout({"POLY1": [rect(0, 0, 50, 2), rect(0, 4, 50, 2)]})
    assert kinds(good) == []


def test_notch_and_neck():
    notch = boolean([rect(0, 0, 40, 40)], [rect(0, 15, 1.5, 10)], "not")
    assert area(drc.space(notch, 2)) == pytest.approx(15, rel=.02)
    neck = [rect(-20, 0, 20, 20), rect(20, 0, 20, 20), rect(0, 0, 30, 1)]
    assert area(drc.width(neck, 2)) == pytest.approx(20, rel=.02)


def test_enclosure():
    L = Layout({"POLY1": [rect(0, 0, 20, 20)], "ANCHOR1": [rect(0, 0, 18.5, 10)]})
    assert kinds(L) == [("enclosure", "ANCHOR1")]
    L = Layout({"POLY1": [rect(0, 0, 20, 20)], "ANCHOR1": [rect(0, 0, 18, 10)]})
    assert kinds(L) == []


def test_release():
    assert kinds(Layout({"POLY1": [rect(0, 0, 60, 60)]})) == [("release", "POLY1")]
    holes = el.holes(60, 60, 4, 20)
    assert kinds(Layout({"POLY1": [rect(0, 0, 60, 60)], "HOLE1": holes})) == []


def test_unknown_rule():
    with pytest.raises(ValueError, match="unknown rule"):
        drc.check(Layout(), [{"rule": "taste"}])


def test_devices_keep_the_rules():
    assert kinds(devices.FoldedBeamResonator(plate=(100, 90), fingers=8).layout) == []
    assert kinds(devices.Accelerometer(gap=2.0, plate=(54, 540)).layout) == []
    # the 1.3 µm gaps of the default design need a finer process
    assert kinds(devices.Accelerometer().layout) == [("space", "POLY1")]


@pytest.mark.parametrize("seed", range(4))
def test_klayout_finds_the_same(seed):
    """Random rectangles: both tools agree on whether width and space are kept."""
    db = pytest.importorskip("klayout.db")
    rng = np.random.default_rng(seed)
    for _ in range(25):
        p = [rect(*rng.integers(0, 40, 2)/2, *rng.integers(2, 20, 2)/2) for _ in range(5)]
        r = db.Region()
        for q in p:
            r.insert(db.Polygon([db.Point(*(int(round(c*1000)) for c in v)) for v in q]))
        r.merge()
        # square metrics, as the offset with mitred corners; opposite edges only
        opt = {"whole_edges": False, "metrics": db.Region.Projection}
        w = r.width_check(1900, **opt).count() > 0
        s = r.space_check(1900, **opt).count() > 0
        assert bool(drc.width(p, 1.9)) == w
        if s:
            assert drc.space(p, 1.9)


def maskset():
    m = masks.MaskSet(PDK, name="T")
    m.add(devices.FoldedBeamResonator().layout, "RES", 2)
    m.add(el.guckel_ring(100, 5).layout, "RING")
    return m


def test_sites_fit_on_the_wafer():
    m = maskset()
    xy, marks = m.sites()
    corner = np.hypot(np.abs(xy[:, 0]) + m.die[0]/2, np.abs(xy[:, 1]) + m.die[1]/2)
    assert corner.max() <= m.wafer/2 - m.edge
    assert len(xy) == len(np.unique(xy, axis=0)) and len(marks) == 2
    n = np.bincount(m.assignment())
    assert n[0]/n[1] == pytest.approx(2, rel=.01)


def test_files(tmp_path):
    m = maskset()
    files = m.write(tmp_path)
    info = json.loads(files[-1].read_text())
    assert info["sites"] == len(m.sites()[0])
    tone = {q["mask"]: q["tone"] for q in info["masks"]}
    assert tone["POLY1"] == "clear" and tone["ANCHOR1"] == "dark"
    db = pytest.importorskip("klayout.db")
    k = db.Layout()
    k.read(str(files[0]))
    assert k.top_cell().name == "WAFER"
    poly = db.Region(k.top_cell().begin_shapes_rec(k.find_layer(45, 0))).merged().area()*k.dbu**2
    count = np.bincount(m.assignment())
    expect = sum(c*area(d[1]["POLY1"]) for c, d in zip(count, m.designs)) + 2*area(m.marks()["POLY1"])
    assert poly == pytest.approx(expect, rel=1e-4)


def test_back_side_mask_is_turned_over(tmp_path):
    soi = process.load("soi")
    m = masks.MaskSet(soi, name="B")
    m.add(Layout({"TRENCH": [rect(0, 0, 400, 400), rect(600, 0, 200, 200)], "DEVICE": [rect(0, 0, 900, 900)]}), "D")
    m.write(tmp_path)
    L = Layout.read(next(tmp_path.glob("*TRENCH.gds")), {"M": (1, 0)})
    # in the cell of a die the small window lies at +x, seen from behind at -x
    c = np.array([p.mean(0) for p in L["M"] if 190 < np.ptp(p[:, 0]) < 210 and 190 < np.ptp(p[:, 1]) < 210])
    big = np.array([p.mean(0) for p in L["M"] if 390 < np.ptp(p[:, 0]) < 410 and 390 < np.ptp(p[:, 1]) < 410])
    d = c[:, None] - big[None]
    near = d[np.arange(len(c)), np.abs(d).sum(2).argmin(1)]
    assert np.allclose(near, [-600, 0], atol=.01)


def test_design_must_fit():
    m = masks.MaskSet(PDK, die=(100, 100))
    with pytest.raises(ValueError, match="the die only"):
        m.add(Layout({"POLY1": disk(0, 0, 80)}), "X")
