"""Stress against strength, statistics of fracture, buckling and large deflection of plates."""
import io

import numpy as np
import pytest

from mems_sim import materials, strength
from mems_sim.fem import ElasticModel, von_mises
from mems_sim.geometry import Body, Solid
from mems_sim.layout import area, boolean, disk, fillet, rect
from mems_sim.materials import Strength
from mems_sim.mesh import Mesh
from mems_sim.plates import Laminate, Plate

SQUARE = [rect(0, 0, 1000, 1000)]


# ------------------------------------------------------------------ stress
def test_principal_stress_follows_mohr():
    s = np.array([[80., 0, 0, 0, 0, 30]])
    value, direction = strength.principal(s)
    r = np.hypot(40, 30)
    assert value[0] == pytest.approx([40 + r, 0, 40 - r], abs=1e-9)
    angle = np.degrees(np.arctan2(direction[0, 0, 1], direction[0, 0, 0])) % 180
    assert angle == pytest.approx(.5*np.degrees(np.arctan2(30, 40)), abs=1e-6)
    assert strength.principal(s[:, [0, 1, 5]])[0][0, 0] == pytest.approx(40 + r)          # a plate: xx, yy, xy


def test_demand_depends_on_the_material():
    s = np.array([[0., 0, 0, 0, 0, 100], [-200., 0, 0, 0, 0, 0]])
    assert strength.demand(s, Strength(350.)) == pytest.approx(von_mises(s))
    brittle = strength.demand(s, Strength(600., 5., 1e6))
    assert brittle == pytest.approx([100, 0], abs=1e-9)                                  # compression does not break it


def test_every_strength_has_a_source():
    known = [materials.get(n).strength for n in materials.names()]
    known = [S for S in known if S is not None]
    assert len(known) >= 7
    for S in known:
        assert S.value > 0 and len(S.source) > 20
        assert (S.modulus is None) == (S.area is None)


# ------------------------------------------------------------------ weakest link
def test_weibull_scaling_and_inverse():
    S = Strength(1000., 10., 1e4)
    assert S.probability(1000., 1e4) == pytest.approx(1 - np.exp(-1))
    assert S.characteristic(1e5) == pytest.approx(1000*10**-.1)
    assert S.probability(S.allowed(1e-6, 3e3), 3e3) == pytest.approx(1e-6, rel=1e-6)


def test_bent_beam_effective_area_by_hand():
    L, b, t, m = 200., 30., 10., 5.2
    mesh = Mesh.from_solid(Solid([Body([rect(L/2, 0, L, b)], 0, t, materials.get("Si"), "beam")]), h=5, hz=1)
    s = np.zeros((len(mesh.points), 6))
    s[:, 0] = (1 - mesh.points[:, 0]/L)*(2*mesh.points[:, 2]/t - 1)
    at, size = strength.surface_points(mesh, s)
    hand = L*b/(m + 1) + L*t/(m + 1)**2 + b*t/2/(m + 1)
    assert strength.effective_area(at, size, m) == pytest.approx(hand, rel=.02)
    S = Strength(600., m, 1e6)
    assert strength.failure_probability(at, size, S, 1500.) == pytest.approx(S.probability(1500., hand), rel=.03)


def test_check_uses_one_criterion_per_film():
    solid = Solid([Body([rect(0, 0, 100, 100)], 0, 5, materials.get("Si"), "silicon"),
                   Body([rect(0, 0, 40, 40)], 5, 6, materials.get("Al"), "metal")])
    mesh = Mesh.from_solid(solid, h=10)
    model = ElasticModel(mesh, np.nonzero(np.abs(mesh.points[:, :2]).max(1) > 50 - 1e-6)[0])
    s = model.stress(model.static(load=model.pressure_load(.5, lambda x, n: n[:, 2] > .5)))
    found = {q.film: q for q in strength.check(model, s)}
    assert found["silicon"].criterion == "principal" and found["metal"].criterion == "von Mises"
    assert found["metal"].limit == materials.get("Al").strength.value
    for q in found.values():
        assert q.factor == pytest.approx(q.limit/q.stress)
    twice = {q.film: q for q in strength.check(model, 2*s)}
    assert twice["silicon"].factor == pytest.approx(found["silicon"].factor/2)


def test_plate_and_solid_see_the_same_risk():
    """Clamped membrane as a plate and as finite elements."""
    si, a, t = materials.get("Si"), 400., 10.
    plate = Plate([rect(0, 0, a, a)], Laminate([(si, t)]), h=50)
    w = plate.static(pressure=.1)
    at, size = strength.plate_points(plate, w)
    mesh = Mesh.from_solid(Solid([Body([rect(0, 0, a, a)], 0, t, si, "m")]), h=20, hz=5)
    model = ElasticModel(mesh, np.nonzero(np.abs(mesh.points[:, :2]).max(1) > a/2 - 1e-6)[0])
    s = model.stress(model.static(load=model.pressure_load(.1, lambda x, n: n[:, 2] > .5)))
    assert plate.stress(w, [[a/2, 0]])[0, 0] == pytest.approx(.308*.1*(a/t)**2, rel=.04)
    risk = [strength.failure_probability(p, q, si.strength, 10.) for p, q in ((at, size), strength.surface_points(mesh, s))]
    assert risk[1] == pytest.approx(risk[0], rel=.35)                                      # goes with the stress to the power 5.2


# ------------------------------------------------------------------ notches
def test_fillet_changes_only_the_chosen_corner():
    shape = boolean([rect(0, 0, 20, 100), rect(40, 40, 100, 20)], [], "or")
    one = fillet(shape, 5, [rect(10, 30, 6, 6)])
    assert area(one) - area(shape) == pytest.approx((1 - np.pi/4)*25, rel=.02)            # an inner corner gets filled
    assert area(fillet([rect(0, 0, 20, 20)], 5)) == pytest.approx(400 - (4 - np.pi)*25, rel=1e-3)


def test_hole_against_heywood():
    pytest.importorskip("gmsh")
    W, d = 200., 70.
    strip = boolean([rect(0, 0, 500, W)], disk(0, 0, d/2, n=160), "not")
    mesh = Mesh.from_gmsh(Solid([Body(strip, 0, 4, materials.get("polySi"), "a")]), h=25, h_min=1.5,
                          size=lambda x: 2.5 + .25*max(np.hypot(x[0], x[1]) - d/2, 0))
    model = ElasticModel(mesh, np.nonzero(mesh.points[:, 0] < -250 + 1e-6)[0])
    s = model.stress(model.static(load=model.pressure_load(-1., lambda x, n: x[:, 0] > 249)))
    top = strength.principal(s[np.abs(mesh.points[:, 0]) < 180])[0].max()
    q = 1 - d/W
    assert top*q == pytest.approx(2 + .284*q - .6*q**2 + 1.32*q**3, rel=.03)


# ------------------------------------------------------------------ plates
def test_large_deflection_against_levy():
    """Hinged square with edges that cannot move, NACA report 740 (1942), ν = 0.316."""
    E, t = 160e3, 10.
    plate = Plate(SQUARE, Laminate([(materials.Material("p", materials.isotropic_stiffness(E, .316), 2e-15), t)]), h=125, edge="hinged")
    for load, w in ((51.4, .952), (278.5, 1.846)):
        got = plate.large(pressure=load*E*t**4/1e12)[0]
        assert np.abs(got[::4]).max()/t == pytest.approx(w, rel=.01)
    small = plate.large(pressure=1e-6)[0]
    assert small[::4].min() == pytest.approx(plate.static(pressure=1e-6)[::4].min(), rel=1e-4)


@pytest.mark.parametrize("edge, k", [("hinged", 2.), ("clamped", 5.30)])
def test_plate_buckles_as_timoshenko_says(edge, k):
    m, t = materials.get("polySi"), 5.
    critical = k*np.pi**2*m.E*t**2/12/(1 - m.nu**2)/1e6
    plate = Plate(SQUARE, Laminate([(m, t, -1.)]), h=125, edge=edge)
    assert plate.buckling()[0][0] == pytest.approx(critical, rel=2e-3)


def test_buckled_plate_against_one_wave():
    m, t = materials.get("polySi"), 5.
    critical = 2*np.pi**2*m.E*t**2/12/(1 - m.nu**2)/1e6
    for over in (.9, 1.3, 4.):
        plate = Plate(SQUARE, Laminate([(m, t, -over*critical)]), h=125, edge="hinged")
        w = np.abs(plate.large()[0][::4]).max()/t
        hand = np.sqrt(max(over - 1, 0)/(3*(1 - m.nu**2)*(1/8 + 1/(4*(1 - m.nu)))))
        assert w == pytest.approx(hand, rel=.04, abs=1e-3)


# ------------------------------------------------------------------ pictures
def test_swing_is_a_picture_that_moves():
    pytest.importorskip("matplotlib")
    from PIL import Image

    from mems_sim import plot
    mesh = Mesh.from_solid(Solid([Body([rect(50, 0, 100, 20)], 0, 4, materials.get("polySi"), "b")]), h=10)
    o = ElasticModel(mesh, np.nonzero(mesh.points[:, 0] < 1e-6)[0]).modes(2)
    a = plot.swing(mesh, o.shape, ["1", "2"], columns=2, frames=4, dpi=40)
    picture = Image.open(io.BytesIO(a._repr_png_()))
    assert picture.format == "PNG" and picture.n_frames == 6
