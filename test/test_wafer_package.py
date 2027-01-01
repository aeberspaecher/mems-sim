"""Film stress, wafer bow and package stress against Stoney, Timoshenko, Freund, plates and finite elements."""

import numpy as np
import pytest

from mems_sim import devices, materials, process, wafer
from mems_sim.fem import ElasticModel
from mems_sim.geometry import Body, Solid
from mems_sim.layout import rect
from mems_sim.mesh import Mesh
from mems_sim.package import Package
from mems_sim.plates import Laminate, Plate
from mems_sim.wafer import Wafer

POLY = materials.get("polySi")
SI = materials.get("Si")


def bimetal(a, h1, b, h2, temperature):
    """Timoshenko 1925, with biaxial moduli: curvature of two layers, a below b, positive for a bowl."""
    m, n = h1/h2, a.biaxial_modulus/b.biaxial_modulus
    return (a.cte - b.cte)*temperature*6*(1 + m)**2/((h1 + h2)*(3*(1 + m)**2 + (1 + m*n)*(m**2 + 1/(m*n))))


# ---------------------------------------------------------------- temperature in the models

def test_free_body_expands_without_stress():
    b = Body([rect(0, 0, 10, 10)], 0, 4, materials.get("Cu"))
    mesh = Mesh.from_solid(Solid([b]), h=5)
    m = ElasticModel(mesh, fixed=np.abs(mesh.points).max(1) < 1e-9, mirror={"x": 0.0, "y": 0.0})
    u = m.static(temperature=100)
    assert u[:len(mesh.points)] == pytest.approx(100*b.material.cte*mesh.points, abs=1e-9)
    assert np.abs(m.stress(u, temperature=100)).max() < 1e-6


def test_clamped_bar_is_compressed():
    b = Body([rect(0, 0, 100, 4)], 0, 2, POLY)
    mesh = Mesh.from_solid(Solid([b]), h=5)
    m = ElasticModel(mesh, fixed=np.abs(mesh.points[:, 0]) > 50 - 1e-6)
    s = m.stress(m.static(temperature=50), temperature=50)
    middle = np.abs(mesh.points[:, 0]) < 10
    assert s[middle, 0] == pytest.approx(-POLY.E*POLY.cte*50, rel=.02)


def test_laminate_is_timoshenkos_bimetal():
    cu = materials.get("Cu")
    for h1, h2 in ((100, 100), (300, 50)):
        lam = Laminate([(SI, h1), (cu, h2)])
        strain, kappa = lam.free_state(-100)
        assert -kappa[0] == pytest.approx(bimetal(SI, h1, cu, h2, -100), rel=1e-3)
        # no net force and no net moment
        s = lam.layer_stress(strain, kappa, -100)[:, :, 0]
        t, z = np.diff(lam.z), lam.z
        assert (s.mean(1)*t).sum() == pytest.approx(0, abs=1e-6)
        M = sum(q*(a*(2*u + v) + b*(u + 2*v))/6 for (a, b), q, u, v in zip(s, t, z[:-1], z[1:]))
        assert M == pytest.approx(0, abs=1e-4)


# ---------------------------------------------------------------- wafer

def test_thin_film_is_stoney():
    w = Wafer(675, 150e3, front=[("Si3N4", .1, 1000)])
    by_hand = 6*1000*.1*(75e3)**2/(2*SI.biaxial_modulus*675**2)
    assert w.bow() == pytest.approx(by_hand, rel=2e-3)
    assert wafer.film_stress(w.bow(), .1, 675, 150e3) == pytest.approx(1000, rel=2e-3)
    assert w.stress()["front"][0] == pytest.approx(1000, rel=2e-3)


def test_back_side_film_cancels():
    f = ("SiO2", 1, -300)
    w = Wafer(front=[f], back=[f])
    assert w.bow() == pytest.approx(0, abs=1e-9)
    assert w.stress()["front"] == pytest.approx(w.stress()["back"])
    assert Wafer(front=[f]).bow() < 0                           # compression on the front: a dome
    assert Wafer(back=[f]).bow() > 0
    assert Wafer(front=[(*f, .5)]).bow() == pytest.approx(Wafer(front=[f]).bow()/2, rel=2e-3)


def test_temperature_changes_film_stress():
    al = materials.get("Al")
    by_hand = al.E/(1 - al.nu)*(al.cte - SI.cte)
    assert wafer.thermal_stress("Al", -1) == pytest.approx(by_hand)
    w = Wafer(front=[("Al", .5, 0)])
    assert w.stress(-100)["front"][0] == pytest.approx(100*by_hand, rel=5e-3)


def test_large_bow_follows_freund():
    h, R = 675.0, 75e3
    unit = 4*h/R**2                                            # curvature with K = 1
    for S in (.1, .5, 1.0):
        w = Wafer(h, 2*R, front=[(POLY, .01, S*unit*POLY.biaxial_modulus*h**2/6/.01)], material=POLY)
        K = w.shape()/unit
        assert K[0] == pytest.approx(K[1], rel=1e-4)
        assert K[0]*(1 + (1 - POLY.nu)*K[0]**2) == pytest.approx(S, rel=1e-3)
    assert w.critical()/unit == pytest.approx(1/np.sqrt(1 + POLY.nu), rel=1e-3)
    beyond = Wafer(h, 2*R, front=[(POLY, .01, 2*unit*POLY.biaxial_modulus*h**2/6/.01)], material=POLY)
    a, b = beyond.shape()/unit
    assert a > 2 and b < .6                                    # rolled up


@pytest.mark.parametrize("S", [.1, 1.0])
def test_large_bow_against_plate(S):
    h, R = 675.0, 75e3
    t = np.linspace(0, np.pi/2, 40)
    force = S*4*h/R**2*POLY.biaxial_modulus*h**2/6
    w = Wafer(h, 2*R, front=[(POLY, 1, force)], material=POLY)
    plate = Plate([np.r_[[[0, 0]], np.c_[R*np.cos(t), R*np.sin(t)]]], w.laminate, h=R/8, edge="free",
                  mirror={"x": 0.0, "y": 0.0})
    x, y = plate.xy.T
    k = w.shape()[0]
    start = np.stack([k*(x**2 + y**2)/2, k*x, k*y, 0*x], 1).ravel()
    u, _ = plate.large(start=start)
    i = np.argmax(np.where(y < 1, x, 0))
    assert 2*u[4*i]/x[i]**2 == pytest.approx(k, rel=.08 if S == 1 else .01)
    assert w.bow()/w.bow(large=True) == pytest.approx(1.4 if S == 1 else 1.008, rel=.01)


def test_flow_superposes_thin_films():
    pdk = process.load("surface_poly")
    stages = wafer.flow(pdk)
    force = sum(pdk.film(f).stress*pdk.film(f).thickness for f in pdk.films)
    assert stages[-1].curvature == pytest.approx(wafer.stoney(force, 500), rel=.02)
    assert stages[0].name == "deposit nitride"
    furnace = wafer.flow(pdk, both=("nitride",))
    assert furnace[0].bow == pytest.approx(0, abs=1e-6)
    with pytest.raises(ValueError, match="no film"):
        wafer.flow(pdk, both=("gold",))


def test_flow_with_layout_and_silicon_on_insulator():
    pdk = process.load("surface_poly")
    d = devices.FoldedBeamResonator()
    part = wafer.flow(pdk, d.layout)
    assert part[-1].cover["nitride"] == pytest.approx(1)
    assert 0 < part[-1].cover["poly1"] < .6
    assert next(s for s in part if s.name == "deposit oxide1").cover["oxide1"] > 1
    assert part[-1].cover.get("oxide1", 0) < .2
    soi = process.load("soi")
    one, two = wafer.flow(soi), wafer.flow(soi, both=("box",))
    assert one[1].bow < -300 and abs(two[1].bow) < 1e-6
    thick = wafer.flow(soi, thickness=800)
    assert one[1].bow/thick[1].bow == pytest.approx(4, rel=.02)


def test_shifted_process():
    """Stretched anchors: a clamped beam keeps E times the strain, and the frequency follows by theory."""
    pdk = process.load("surface_poly").changed(film="poly1", stress=0.0)
    new = wafer.shifted(pdk, strain=1e-5)
    assert new.film("poly1").stress*(1 - POLY.nu) == pytest.approx(POLY.E*1e-5)
    warm = wafer.shifted(pdk, temperature=100).film("poly1").stress
    assert warm == pytest.approx(POLY.biaxial_modulus*(SI.cte - POLY.cte)*100)


# ---------------------------------------------------------------- package

def test_package_matches_finite_elements():
    p = Package(("Si", 380), ("epoxy", 25), ("Cu", 200), size=10000)
    model, u, stress = p.solve(25)
    x = model.mesh.points
    top = np.nonzero((np.abs(x[:, 2] - x[:, 2].max()) < 1e-6) & (x[:, 1] < 1e-6))[0]
    top = top[np.argsort(x[top, 0])]
    assert u[top[0], 2] - u[top[-1], 2] == pytest.approx(p.warpage(25), rel=.01)
    assert stress([[1, 1]])[0, 0] == pytest.approx(p.surface_stress(25)([[0, 0]])[0, 0], rel=.01)
    # the corners of the quarter mirror each other
    a, b = stress([[3000, 2000], [-3000, 2000]])
    assert a[:2] == pytest.approx(b[:2]) and a[2] == pytest.approx(-b[2])


def test_shear_lag_by_hand():
    """Equal layers that cannot bend against each other: the formula without the library."""
    p = Package(("Si", 400), ("epoxy", 30), ("alumina", 1000), size=3000)
    al, ep = materials.get("alumina"), materials.get("epoxy")
    M1, M2, h1, h0, h2 = SI.biaxial_modulus, al.biaxial_modulus, 400, 30, 1000
    d = h0 + (h1 + h2)/2
    give = h0/ep.shear_modulus + h1/(3*SI.C[4, 4]) + h2/(3*al.shear_modulus)
    lam = 1/(M1*h1) + 1/(M2*h2) + 12*d**2/(M1*h1**3 + M2*h2**3)
    assert p.transfer_length == pytest.approx(np.sqrt(give/lam), rel=1e-3)
    assert p.share(1500) == pytest.approx(0, abs=1e-12)
    assert p.share(0) == pytest.approx(1 - 1/np.cosh(1500/p.transfer_length))
    assert p.share(2000) == 0


def test_soft_glue_frees_the_chip():
    hard = Package(("Si", 400), ("epoxy", 30), ("FR4", 1000))
    soft = Package(("Si", 400), ("silicone", 100), ("FR4", 1000))
    assert abs(soft.strain(25)) < .01*abs(hard.strain(25))
    (_, _, s), (_, _, h) = soft.solve(25), hard.solve(25)
    assert abs(s([[1, 1]])[0, 0]) < .05*abs(h([[1, 1]])[0, 0])


def test_pedestal_keeps_the_strain_away():
    bare = Package(("Si", 400), ("epoxy", 30), ("alumina", 1000), size=1400)
    glass = Package(("Si", 400), ("epoxy", 30), ("alumina", 1000), size=1400, pedestal=("borosilicate", 1000))
    assert "pedestal" in glass.solid().films
    (_, _, a), (_, _, b) = bare.solve(25), glass.solve(25)
    assert abs(b([[1, 1]])[0, 0]) < .7*abs(a([[1, 1]])[0, 0])


def test_measured_chip_warpage():
    """Data sheet of Loctite Ablestik 84-1LMISR4: 0.38 mm of silicon on 0.2 mm of copper, 19, 32 and 51 µm."""
    for size, measured in ((7600, 19), (10200, 32), (12700, 51)):
        w = Package(("Si", 380), ("epoxy", 25), ("Cu", 200), size=size, stress_free=120).warpage(25)
        assert 1.05 < w/measured < 1.25


def test_displacement_and_cavity():
    p = Package(("Si", 400), ("epoxy", 30), ("FR4", 1000), size=3000)
    e = p.strain(25)
    assert p.displacement(50, 25) == pytest.approx(50*e, rel=.02)
    assert p.displacement(-50, 25) == pytest.approx(-p.displacement(50, 25))
    with pytest.raises(ValueError, match="smaller"):
        Package(size=3000, carrier_size=2000)
    sensor, pdk = devices.PressureSensor(), process.load("piezo_soi")
    solid = Package(size=1400).solid(sensor.chip(pdk))
    assert set(solid.films) == {"carrier", "glue", "handle", "box", "device"}
    assert solid.volume("handle") < .8*700**2*400
    assert min(b.z0 for b in solid.bodies) == 0


def test_package_shifts_the_zero_of_a_pressure_sensor():
    """The stress at the resistors, put into the bridge by hand."""
    sensor, pdk = devices.PressureSensor(), process.load("piezo_soi").changed(film="device", thickness=20.0)
    chip = sensor.chip(pdk)

    def zero(glue):
        _, _, stress = Package(glue=glue, carrier=("FR4", 1000), size=1400).solve(25, chip=chip, h=100)
        return sensor.output(pdk, 0, stress=stress), stress
    hard, stress = zero(("epoxy", 30))
    r, t, _ = stress([[-467, 1]])[0]                           # across and along the edge, at the left resistor
    c = sensor.coefficients
    assert hard == pytest.approx((c.longitudinal - c.transverse)/2*(r - t), rel=.1)
    assert abs(zero(("silicone", 100))[0]) < .02*abs(hard)
