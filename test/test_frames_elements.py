"""The beam model against formulas and finite elements, for every spring."""

import numpy as np
import pytest

from mems_sim import elements as el, materials
from mems_sim.fem import ElasticModel
from mems_sim.frames import Frame, polygon_moments, torsion_constant
from mems_sim.geometry import extrude
from mems_sim.layout import boolean, rect
from mems_sim.mesh import Mesh

E = materials.get("polySi").E


def test_moments_of_a_plate_with_a_hole():
    p = boolean([rect(3, 1, 10, 6)], [rect(3, 1, 2, 4)], "not")
    A, c, (xx, yy, xy) = polygon_moments(p)
    assert A == pytest.approx(52) and c == pytest.approx([3, 1])
    assert xx == pytest.approx((6*1000 - 4*8)/12) and yy == pytest.approx((10*216 - 2*64)/12)
    assert xy == pytest.approx(0, abs=1e-6)


def test_torsion_constant():
    assert torsion_constant(2, 2) == pytest.approx(.1406*16, rel=1e-3)
    assert torsion_constant(2, 200) == pytest.approx(200*8/3, rel=.01)


def test_cantilever_and_guided_beam():
    F = Frame(2, shear=False)
    F.beam([(0, 0), (100, 0)], 3)
    F.fix(0, 0)
    assert F.stiffness("y", (100, 0)) == pytest.approx(3*E*2*27/12/1e6)
    assert F.stiffness("z", (100, 0)) == pytest.approx(3*E*3*8/12/1e6)
    assert F.stiffness("x", (100, 0)) == pytest.approx(E*6/100)
    K = F.stiffness(None, (100, 0))
    assert K[1, 1] == pytest.approx(12*E*2*27/12/1e6)              # no rotation


def test_clamped_beam_modes():
    F = Frame(2, shear=False)
    F.beam([(0, 0), (100, 0)], 3, n=12)
    F.fix(0, 0)
    F.fix(100, 0)
    f = F.modes(2).frequency
    rho = materials.get("polySi").rho
    assert f[0] == pytest.approx(22.3733/(2*np.pi)*np.sqrt(E*4/12/rho)/1e4, rel=2e-3)
    assert f[1] == pytest.approx(22.3733/(2*np.pi)*np.sqrt(E*9/12/rho)/1e4, rel=2e-3)


def test_stress_in_a_clamped_beam():
    F = Frame(2, stress=-10)
    F.beam([(0, 0), (100, 0)], 3)
    F.fix(0, 0)
    F.fix(100, 0)
    assert F.axial_forces() == pytest.approx(-10*.78*6)


def test_plate_expansion_adds_to_the_stress():
    """Beams on both sides of a free plate also carry the misfit of the plate."""
    F = Frame(2, stress=-10)
    for s in (-1, 1):
        F.beam([(50*s, 0), (150*s, 0)], 3)
        F.fix(150*s, 0)
    F.plate([rect(0, 0, 100, 20)], [(-50, 0), (50, 0)])
    assert F.axial_forces() == pytest.approx(-10*.78*6*300/200)


def springs():
    plate = (60.0, 40.0)
    W, H = plate
    corners = [(a*W/2, b*(H/2 - 5)) for a in (-1, 1) for b in (-1, 1)]
    crab = el.plate(W, H, corners)
    for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        crab += el.crab_leg(a*W/2, b*(H/2 - 5), b*60, a*40, 2)
    fold = el.plate(W, H, [(s*18, d*H/2) for s in (-1, 1) for d in (-1, 1)])
    fold += el.folded_flexure(0, H/2, 100, 2, 12) + el.folded_flexure(0, -H/2, 100, 2, 12, direction=-1)
    snake = el.plate(W, H, [(0, H/2), (0, -H/2)])
    snake += el.serpentine(0, H/2, 5, 60, 8, 2) + el.serpentine(0, -H/2, 5, 60, 8, 2, direction=-1)
    hair = el.plate(W, H, corners)
    for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        hair += el.hairpin(a*W/2, b*(H/2 - 5), a*80, 16, 2, direction=b)
    for b in (-1, 1):
        hair += el.anchor(0, b*(H/2 + 11), (W, 10))
    tilt = el.plate(W, H, [(0, H/2), (0, -H/2)]) + el.torsion_bars(H/2, 80, 2)
    return {"crab leg": crab, "folded": fold, "serpentine": snake, "hairpin": hair, "torsion": tilt}


@pytest.mark.parametrize("name, tol", [("crab leg", .05), ("folded", .06), ("serpentine", .08), ("hairpin", .15),
                                       ("torsion", .06)])
def test_frame_against_fem(name, tol):
    """The lowest modes of both models; corners and anchors make the difference."""
    e = springs()[name]
    a = e.frame(2).modes(3).frequency
    b = ElasticModel(Mesh.from_solid(extrude(e.layout, "POLY1", 2, anchor="ANCHOR1"), h=15, keep=(0, 0))).modes(3)
    assert a == pytest.approx(b.frequency, rel=tol)


def test_folded_flexure_relaxes_stress():
    e = springs()["folded"]
    straight = el.plate(60, 40, [(-30, 0), (30, 0)])
    for s in (-1, 1):
        straight += el.beam((s*30, 0), (s*130, 0), 2) + el.clamp(s*130, 0)

    def shift(q, axis):
        f = [q.frame(2, stress=s).modes(6) for s in (0, -10)]
        k = [m.frequency[m.along(axis)] for m in f]
        return abs(k[1]/k[0] - 1)
    assert shift(e, "x") < .03
    assert shift(straight, "y") > 4*shift(e, "x")


def test_transform_keeps_the_mechanics():
    e = springs()["crab leg"]
    a = e.frame(2).modes(4).frequency
    for t in (e.transformed(50, 20, np.pi/2), e.transformed(mirror_x=True), e.transformed(angle=.3)):
        assert t.frame(2).modes(4).frequency == pytest.approx(a, rel=1e-6)


def test_line_width_loss_softens():
    e = springs()["folded"]
    k = [e.frame(2, width_loss=d).stiffness("x") for d in (0, .2)]
    assert k[1]/k[0] == pytest.approx(.9**3, rel=.01)


def test_service_elements():
    from mems_sim import process
    layers = process.load("surface_poly").layermap
    for e in (el.pad(0, 0, to=[(100, 0), (100, 50)]), el.alignment_cross(0, 0), el.vernier(0, 0), el.label("A1", 0, 0),
              el.pointer(100, 3, 8, 60), el.guckel_ring(50, 4), el.disk_plate(20), el.electrode(10, 10)):
        assert set(e.layout.layers) <= set(layers)
        assert all(len(p) >= 3 for v in e.layout.layers.values() for p in v)


def test_holes_keep_their_margin():
    h = el.holes(100, 50, 4, 20, margin=10)
    P = np.concatenate(h)
    assert P[:, 0].max() <= 40 and P[:, 1].max() <= 15


def test_plate_loses_mass_at_its_edges():
    """Narrower lines take the same area from a perforated plate as an inward offset of the polygons."""
    from mems_sim import devices
    from mems_sim.layout import area, offset
    d = devices.FoldedBeamResonator(pads=False)
    loss = .2
    f0, f1 = (d.element.frame(2.0, "polySi", width_loss=q) for q in (0.0, loss))
    for a, b, (poly, _) in zip(f0._plates, f1._plates, d.element.plates):
        rho = materials.get("polySi").rho
        assert a[2] - b[2] == pytest.approx(rho*2*(area(poly) - area(offset(poly, -loss/2))), rel=1e-6)
