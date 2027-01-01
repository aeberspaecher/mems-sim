"""Process model: thickness, steps, release, files."""

import numpy as np
import pytest

from mems_sim import process
from mems_sim.layout import Layout, rect
from mems_sim.process import Deposit, Etch, Process, Release


def simple(**poly):
    return Process("test", [Deposit("oxide", "SiO2", 2.0), Etch(("oxide",), "ANCHOR", keep=False),
                            Deposit("poly", "polySi", 1.5, **poly), Etch(("poly",), "POLY"),
                            Release("oxide", 20.0)], {"ANCHOR": (1, 0), "POLY": (2, 0)})


LAY = Layout({"ANCHOR": [rect(0, 0, 10, 10)], "POLY": [rect(20, 0, 60, 14)]})


def test_bridge_from_anchor_to_free_end():
    s = simple().build(LAY)
    assert s.films == ["substrate", "poly"]
    z = [(b.z0, b.z1) for b in s.select("poly").bodies]
    assert min(z)[0] == 0 and max(q[1] for q in z) == 3.5
    # on the oxide the film is 1.5 thick, and the anchor hole (7 µm left after the side walls) has 1.5 on its floor
    assert s.volume("poly") == pytest.approx(60*14*1.5 + 2*(10*10 - 7*7), rel=1e-6)


def test_conformal_film_joins_the_step():
    """The structure on the anchor and on the oxide is one piece."""
    from mems_sim.mesh import Mesh
    m = Mesh.from_solid(simple().build(LAY), "poly")
    assert len(np.unique(m.components())) == 1 and len(m.fixed)


def test_undercut_leaves_covered_oxide():
    wide = Layout({"ANCHOR": [], "POLY": [rect(0, 0, 100, 100)]})
    s = simple().build(wide)
    left = s.select("oxide")
    assert left.volume() == pytest.approx(2*60*60, rel=.01)
    assert not s.changed if hasattr(s, "changed") else True


def test_line_width_loss():
    p = simple().changed(mask="POLY", loss=.4)
    s = p.build(Layout({"ANCHOR": [], "POLY": [rect(0, 0, 30, 5)]}))
    assert s.volume("poly") == pytest.approx(29.6*4.6*1.5)


def test_sloped_wall():
    p = Process("t", [Deposit("si", "Si", 20.0, conformal=False), Etch(("si",), "M", slope=2.0)], {"M": (1, 0)})
    s = p.build(Layout({"M": [rect(0, 0, 30, 100)]}), slices=5)
    d = np.tan(np.radians(2))*10
    assert s.volume("si") == pytest.approx(20*(30 + 2*d)*(100 + 2*d), rel=2e-3)
    widths = [np.ptp(np.concatenate(b.polygons)[:, 0]) for b in sorted(s.select("si").bodies, key=lambda b: b.z1)]
    assert widths[0] > widths[-1]
    x = p.cross_section(Layout({"M": [rect(0, 0, 30, 100)]}), (-25, 0), (25, 0))
    t = x.thickness("si")
    assert np.interp(25, x.x, t) == 20
    assert np.interp(25 + 16.5, x.x, t) == 0


def test_back_side_etch():
    pdk = process.load("soi")
    L = Layout({"DEVICE": [rect(0, 0, 200, 200)], "TRENCH": [rect(0, 0, 100, 100)]})
    s = pdk.build(L)
    assert s.volume("handle") == pytest.approx((220**2 - 100**2)*400, rel=1e-6)
    from mems_sim.layout import inside
    for b in s.select("box").bodies:
        assert not inside([(0, 0), (45, 45)], b.polygons).any()


def test_cross_section_thickness_and_rounding():
    x = simple().cross_section(LAY, (-20, 0), (60, 0), upto=3)
    t = x.thickness("poly")
    assert np.interp(5 + 60, x.x, t) == pytest.approx(1.5)
    assert t.max() > 1.5                                        # thicker on the side wall
    # measured at right angles to the surface the film is 1.5 µm everywhere
    _, _, lo, hi = x.films[-1]
    for i in range(0, len(x.x), 97):
        d = np.hypot(x.x - x.x[i], lo - hi[i]).min()
        assert d >= 1.5 - .05


def test_cross_section_and_solid_agree_on_flat_parts():
    pdk = process.load("surface_poly")
    from mems_sim.devices import FoldedBeamResonator
    L = FoldedBeamResonator(plate=(100, 60)).layout
    x = pdk.cross_section(L, (-60, 5), (60, 5))
    top = [b.z1 for b in pdk.build(L).select("poly1").bodies]
    assert max(top) == pytest.approx(x.films[[f[0] for f in x.films].index("poly1")][3].max(), abs=.05)


def test_save_and_read(tmp_path):
    for name in ("surface_poly", "soi"):
        p = process.load(name)
        q = Process.read(p.save(tmp_path/"p.json"))
        assert q == p
        assert p.source


def test_sample_spread():
    p = process.load("surface_poly")
    rng = np.random.default_rng(1)
    t = np.array([p.sample(rng).film("poly1").thickness for _ in range(800)])
    assert t.mean() == pytest.approx(2, abs=.01) and t.std() == pytest.approx(.05, rel=.1)


def test_changed_needs_a_step():
    with pytest.raises(KeyError, match="no step"):
        process.load("soi").changed(film="nope", stress=1)
    with pytest.raises(KeyError, match="unknown process"):
        process.load("nope")


def test_step_file(tmp_path):
    bd = pytest.importorskip("build123d")
    s = simple().build(LAY).select("poly")
    s.write_step(tmp_path/"a.step")
    assert bd.import_step(str(tmp_path/"a.step")).volume == pytest.approx(s.volume(), rel=1e-6)


def test_cross_section_keeps_oxide_out_of_reach():
    """The release works in the plane: the cut shows what `build()` leaves."""
    wide = Layout({"ANCHOR": [], "POLY": [rect(0, 0, 100, 100)]})
    for y, length in ((0, 60), (35, 0)):
        x = simple().cross_section(wide, (-60, y), (60, y))
        t = x.thickness("oxide")
        assert t.mean()*120 == pytest.approx(2*length, abs=.5)


def test_cross_section_with_a_squeezed_handle():
    plt = pytest.importorskip("matplotlib.pyplot")
    from mems_sim import plot
    pdk = process.load("soi")
    lay = Layout({"DEVICE": [rect(0, 0, 100, 100)]})
    fig, ax = plt.subplots()
    plot.cross_section(ax, pdk.cross_section(lay, (-60, 0), (60, 0)), handle=20)
    heights = {c.get_label(): c.get_paths()[0].vertices[:, 1] for c in ax.collections if c.get_paths()}
    handle = next(z for name, z in heights.items() if "(handle)" in name)
    device = next(z for name, z in heights.items() if "(device)" in name)
    assert (handle.min(), handle.max()) == pytest.approx((-20, 0))
    assert (device.min(), device.max()) == pytest.approx((2, 27))
    assert ax.get_yticklabels()[0].get_text() == "−400"
    surface = process.load("surface_poly").cross_section(Layout({"POLY1": [rect(0, 0, 50, 50)]}), (-30, 0), (30, 0))
    with pytest.raises(ValueError, match="handle"):
        plot.cross_section(ax, surface, handle=20)
    plt.close(fig)
