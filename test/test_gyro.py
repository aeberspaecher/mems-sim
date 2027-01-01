"""Rate sensors: Coriolis coupling, quadrature and the numbers that follow."""
import shutil
import subprocess

import numpy as np
import pytest

from mems_sim import devices, drc, electrostatics as es, gyro, process
from mems_sim.fem import ElasticModel
from mems_sim.frames import Frame
from mems_sim.geometry import Body, Solid
from mems_sim.gyro import RateSensor
from mems_sim.layout import area, boolean, rect
from mems_sim.materials import Material, isotropic_stiffness
from mems_sim.mesh import Mesh

PDK = process.load("soi").changed(film="device", thickness=35.0)
METU = RateSensor(15400., 16600., 1.686e-7, 6.4e-8/1.686e-7, 3.5, sense_quality=2000.)


ISO = Material("m", isotropic_stiffness(160e3, .22), 2.3e-15)


def crab(shin=5.0, error=0.0):
    """A square mass on four L springs; the shins set the stiffness along x, `error` widens one."""
    F = Frame(30.0, ISO)
    ends = [(a, b) for a in (100, -100) for b in (100, -100)]
    F.plate([rect(0, 0, 200, 200)], ends)
    for i, (x, y) in enumerate(ends):
        c = np.array([2.5*x, y])
        e = c + [0, 1.5*y]
        F.beam([(x, y), c], 4, 4)
        F.beam([c, e], shin + (error if i == 0 else 0), 4)
        F.fix(*e)
    return F


def plate(x):
    return np.abs(x[:, :2]).max(1) < 100 + 1e-6


def test_free_mass_has_full_coupling():
    F = crab()
    s, o = gyro.analyse(F, plate, plate), F.modes(6)
    assert s.coupling == pytest.approx(1, rel=.1)                      # the springs carry some of the mass
    assert s.mass == pytest.approx(o.mass, rel=.2)
    assert abs(s.quadrature) < 1e-3
    assert s.split == pytest.approx(o.frequency[o.along("y")] - o.frequency[o.along("x")])


def test_quadrature_of_two_oscillators():
    """The stiffness between x and y, seen from the plate alone, against the whole model."""
    F = crab(error=.05)
    s = gyro.analyse(F, plate, plate)
    K = np.linalg.inv(np.linalg.inv(F.stiffness())[:2, :2])
    assert gyro.spring_coupling(s.quadrature, s.mass, s.drive_frequency, s.coupling) == pytest.approx(K[0, 1], rel=.1)


def test_frame_and_finite_elements_agree():
    F = crab(error=.4)
    P = [rect(0, 0, 200, 200)]
    for x in (1, -1):
        for y in (1, -1):
            w = 5.4 if x == y == 1 else 5.0
            P += [rect(x*(175 + w/4), y*100, 150 + w/2, 4), rect(x*250, y*(175 - 1), w, 152)]
    mesh = Mesh.from_solid(Solid([Body(P, 0, 30, ISO, "m")]), h=20)
    E = ElasticModel(mesh, np.nonzero(np.abs(mesh.points[:, 1]) > 250 - 1e-6)[0])
    a, b = gyro.analyse(F, plate, plate), gyro.analyse(E, plate, plate)
    assert b.coupling == pytest.approx(a.coupling, rel=.02)
    assert b.mass == pytest.approx(a.mass, rel=.02)
    assert b.drive_frequency == pytest.approx(a.drive_frequency, rel=.03)
    assert b.quadrature == pytest.approx(a.quadrature, rel=.1)


# ------------------------------------------------------------------ two oscillators
def test_scale_factor_and_bandwidth_by_hand():
    wd, ws = (2*np.pi*f for f in (METU.drive_frequency, METU.sense_frequency))
    hand = 2*METU.coupling*wd*3.5*np.pi/180/(ws**2 - wd**2)
    assert METU.scale_factor() == pytest.approx(hand, rel=1e-4)
    assert METU.bandwidth() == pytest.approx(.541*METU.split, rel=.02)
    matched = RateSensor(15e3, 15e3, 1e-7, sense_quality=1000.)
    assert matched.bandwidth() == pytest.approx(15e3/2000, rel=.01)    # half the width of the resonance


def test_noise_of_the_published_sensor():
    """Tatar et al. 2012: 1.71 °/h/√Hz mechanical, quality factor "a few thousands"."""
    n = METU.noise()*3600
    assert METU.sense_quality*(n/1.71)**2 == pytest.approx(2240, rel=.1)


def test_motion_in_time_gives_back_rate_and_quadrature():
    s = RateSensor(15e3, 16e3, 1e-7, .7, 3., quadrature=40., sense_quality=60.)
    t = np.arange(0, .012, 1/15e3/24)
    _, y = s.simulate(t, 25.)
    rate, quad = s.demodulate(t, y, periods=40)
    mid = len(t)*3//4
    assert rate[mid] == pytest.approx(25, abs=.3)
    assert quad[mid] == pytest.approx(40, abs=.3)
    assert s.demodulate(t, y, phase=2., periods=40)[0][mid] - rate[mid] == pytest.approx(-s.bias(2.), abs=.2) or \
        s.demodulate(t, y, phase=2., periods=40)[0][mid] - rate[mid] == pytest.approx(s.bias(2.), abs=.2)


def test_matching_voltage():
    c = es.ParallelPlate(3e4, 2.5, 1) + es.ParallelPlate(3e4, 2.5, -1)
    V = gyro.matching_voltage(METU, c, split=50.)
    assert METU.softened(c.softening(V)).split == pytest.approx(50, abs=.1)
    with pytest.raises(ValueError):
        gyro.matching_voltage(RateSensor(2e4, 1e4, 1e-7), c)


@pytest.mark.skipif(not shutil.which("ngspice"), reason="needs ngspice")
def test_spice(tmp_path):
    s = RateSensor(15e3, 16e3, 1e-7, .7, 3., quadrature=40., sense_quality=20.)
    s.to_spice(tmp_path/"g.lib")
    (tmp_path/"a.cir").write_text("* rate\n.include g.lib\nVr r 0 25\nX1 r x y gyro\n.tran .3u 5m 4m .3u uic\n"
                                  ".control\nrun\nwrdata out.txt v(y)\n.endc\n.end\n")
    subprocess.run(["ngspice", "-b", "a.cir"], cwd=tmp_path, check=True, capture_output=True)
    y = np.loadtxt(tmp_path/"out.txt")[:, 1]
    assert np.abs(y).max() == pytest.approx(s.scale_factor()*np.hypot(25, 40), rel=.03)


# ------------------------------------------------------------------ the device
def test_gyroscope_near_the_published_frequencies():
    s = devices.Gyroscope().sensor(PDK)
    assert s.drive_frequency == pytest.approx(15400, rel=.03)          # thesis of Tatar, 15.0 to 15.5 kHz
    assert s.sense_frequency == pytest.approx(16600, rel=.01)
    assert abs(s.quadrature) < 1e-3


def test_equal_legs_forgive_errors():
    q = [devices.Gyroscope(post=p, errors={16: -.1}).sensor(PDK).quadrature for p in (0., 28.)]
    assert abs(q[0]) > 20*abs(q[1])
    twice = devices.Gyroscope(post=0., errors={16: -.2}).sensor(PDK).quadrature
    assert twice == pytest.approx(2*q[0], rel=.05)


def test_gyroscope_masks_and_build():
    g = devices.Gyroscope()
    found = drc.check(g.layout, PDK)
    assert {v.rule["rule"] for v in found} <= {"release"}              # the fixed parts are meant to stay attached
    assert not boolean([p for v in found for p in v.polygons], [rect(0, 0, 1840, 900), rect(0, 0, 900, 1800)], "and")
    assert {"Mass", "Drive\ncomb +"} <= set(g.layout.contacts)
    solid = g.solid(PDK).select("device")
    drawn = area(g.layout["DEVICE"])
    assert sum(area(b.polygons) for b in solid.bodies) == pytest.approx(drawn, rel=.02)
    mesh = g.mesh(PDK, h=200)
    assert len(mesh.fixed) and np.ptp(mesh.points[:, 0]) < 2*g.layout.bbox[2]


def test_a_perfect_device_has_no_quadrature_in_finite_elements():
    """The mirrored springs cancel; a slit of the polygon functions once gave 96 °/s here."""
    d = devices.Gyroscope()
    s = d.sensor(PDK, model=d.fem(PDK, h=80))
    assert abs(s.quadrature) < .1
