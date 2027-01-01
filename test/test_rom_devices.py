"""Reduced models, their SPICE export, devices and scatter."""

import shutil
import subprocess

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from mems_sim import devices as dv, electrostatics as es, process, scatter
from mems_sim.rom import ReducedModel
from mems_sim.units import FF, G, UG

PDK = process.load("surface_poly")


def model(**k):
    return ReducedModel(1e-9, 1.0, 6e-6, {"p": es.ParallelPlate(1e4, 2, 1), "n": es.ParallelPlate(1e4, 2, -1),
                                          "c": es.CombDrive(20, 2, 2, 10)}, **k)


def test_response_and_noise():
    m = model()
    assert abs(m.response(0)) == pytest.approx(1e-9*G)
    assert abs(m.response(m.frequency))/abs(m.response(0)) == pytest.approx(m.quality)
    b = m.bandwidth()
    assert abs(m.response(b))/abs(m.response(0)) == pytest.approx(1/np.sqrt(2))


def test_pull_in_matches_the_plate():
    m = ReducedModel(1e-9, 1.5, 0, {"e": es.ParallelPlate(1e4, 2)})
    assert m.pull_in("e") == pytest.approx(es.pull_in(1.5, es.ParallelPlate(1e4, 2))[0], rel=2e-4)
    assert m.equilibrium(e=4.0) == pytest.approx(es.equilibrium(1.5, es.ParallelPlate(1e4, 2), 4.0))


def test_symmetric_bias_softens():
    """Both sides at V: k_eff = k - 2 ε A V²/g³, and pull-in where it vanishes."""
    m = model()
    k = 1 - 2*es.EPS0*1e4*9/8
    assert m.biased(p=3, n=3).stiffness == pytest.approx(k)
    assert m.pull_in(["p", "n"]) == pytest.approx(np.sqrt(8/(2*es.EPS0*1e4)), rel=1e-3)


def test_pull_in_under_acceleration():
    m = model()
    assert m.pull_in("p", acceleration=50) < m.pull_in("p")


def test_transient_reaches_equilibrium_and_linear_response():
    m = model()
    x, _ = m.transient(np.linspace(0, 6e-3, 50), p=3)
    assert x[-1] == pytest.approx(m.equilibrium(p=3), rel=1e-4)
    f = 2000
    t = np.linspace(0, 6/f, 400)
    x, _ = m.transient(t, acceleration=lambda s: np.cos(2*np.pi*f*s))
    last = t > 5/f
    assert np.abs(x[last]).max() == pytest.approx(abs(m.response(f)), rel=.02)


def test_transient_snaps_in():
    m = model()
    x, _ = m.transient(np.linspace(0, 3e-3, 200), p=1.1*m.pull_in("p"))
    assert np.isnan(x[-1]) and np.nanmax(x) > 1


def test_state_space():
    A, B, C, D = model().state_space()
    r = solve_ivp(lambda t, y: A @ y + B[:, 0], (0, 5e-3), [0, 0], method="LSODA", rtol=1e-8)
    assert (C @ r.y[:, -1])[0] == pytest.approx(1e-9*G, rel=1e-3)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_moves_the_same_way(tmp_path):
    """Nonlinear motion under acceleration and two voltages, and the current into an electrode."""
    m = model(gain=.9)
    t = np.linspace(0, 1e-3, 201)
    x, v = m.transient(t, acceleration=lambda s: 15*np.sin(2*np.pi*3e3*s), p=3.0, c=5.0)
    m.to_spice(tmp_path/"s.sub", parasitic=.1)
    (tmp_path/"s.cir").write_text(f"""test
.include {tmp_path}/s.sub
Xs acc x 0 p n c sensor
Va acc 0 SIN(0 15 3000)
Vp p 0 3
Vn n 0 0
Vc c 0 5
.ic v(x)=0 v(xs.v)=0
.options reltol=1e-6
.tran 2u 1m 0 0.5u uic
.control
run
wrdata {tmp_path}/out.txt v(x) i(vp)
.endc
.end
""")
    r = subprocess.run(["ngspice", "-b", str(tmp_path/"s.cir")], capture_output=True, text=True)
    assert (tmp_path/"out.txt").exists(), r.stdout + r.stderr
    d = np.loadtxt(tmp_path/"out.txt")
    assert np.abs(np.interp(t, d[:, 0], d[:, 1]) - x).max() < 5e-3*np.abs(x).max()
    i = -3*m.electrodes["p"].dC(x)*v*1e-12                       # into the electrode, seen by the source
    late = t > 1e-4
    assert np.abs(np.interp(t, d[:, 0], d[:, 3]) - i)[late].max() < .02*np.abs(i).max()


# ---------------------------------------------------------------- devices
def test_resonator_models_agree():
    r = dv.FoldedBeamResonator(plate=(100, 90), fingers=8)
    a = r.frame(PDK).modes(4)
    b = r.fem(PDK, h=30).modes(4)
    assert a.frequency[a.along("x")] == pytest.approx(b.frequency[b.along("x")], rel=.03)
    m = r.rom(PDK)
    assert m.frequency == pytest.approx(a.frequency[a.along("x")], rel=1e-6)
    assert m.electrodes["right"].dC() == -m.electrodes["left"].dC()


def test_resonator_needs_room_for_its_fingers():
    with pytest.raises(ValueError, match="fingers need a plate"):
        dv.FoldedBeamResonator(plate=(100, 30), fingers=8).element()


def test_accelerometer_matches_published_numbers():
    """ADXL50 in MIT 6.777, lecture 24: about 5.6 N/m and about 60 fF without fringing, 42 cells."""
    a = dv.Accelerometer()
    assert a.cells == 42 and a.test_cells == 12
    k = a.frame(PDK).stiffness("y")
    assert k == pytest.approx(5.6, rel=.05)
    plain = es.ParallelPlate(a.cells*a.overlap*2.0, a.gap)
    assert plain.C()/FF == pytest.approx(60, rel=.05)
    m = a.rom(PDK)
    assert .1 < m.mass/UG < .3
    up, low = (m.capacitance(n, 10) for n in ("upper", "lower"))
    assert up > low
    assert m.capacitance("upper", 0) == pytest.approx(m.capacitance("lower", 0))


def test_electrodes_of_the_accelerometer_are_separate_nets():
    """Poly0 lines and anchors join what belongs together and nothing else."""
    from mems_sim.layout import boolean, inside
    a = dv.Accelerometer()
    L = a.layout
    nets = boolean(L["POLY0"], [], "or")
    assert len(nets) == 9                                        # 4 sense, 4 test, shield with the mass
    mass = a.element.plates[0][0]
    fixed = [p for p in boolean(L["POLY1"], [], "or") if not boolean([p], mass, "and")]
    assert len(fixed) == 2*(42 + 12) + 9                         # fixed fingers and pads
    posts = boolean(L["ANCHOR1"], [], "or")
    for p in fixed:
        under = [i for i, n in enumerate(nets) for q in posts if inside([q.mean(0)], [p])[0]
                 and inside([q.mean(0)], [n])[0]]
        assert len(under) == 1


def test_accelerometer_fem_along_the_sense_axis():
    a = dv.Accelerometer(cells=6, test_cells=0, plate=(54, 200), pads=False)
    f, g = a.frame(PDK).modes(6), a.fem(PDK, h=40).modes(6)
    assert f.frequency[f.along("y")] == pytest.approx(g.frequency[g.along("y")], rel=.07)


def test_test_structures():
    from mems_sim import drc
    for e in (dv.cantilevers([50, 100, 200]), dv.bridges([100, 200]), dv.guckel_rings([60, 90]), dv.pointers()):
        assert drc.check(e.layout, PDK) == []
    s = dv.buckling_stress(np.array([200.0, 400.0]), 2.0)
    assert s[0] == pytest.approx(4*s[1]) and s[0] < 0
    # longer than critical: unstable in the beam model
    e = dv.bridges([200.0])
    assert e.frame(2, stress=.95*s[0]).modes(1).frequency[0] > 0
    assert e.frame(2, stress=1.05*s[0], n=8).modes(1).frequency[0] < 0


def test_influences_and_monte_carlo():
    r = dv.FoldedBeamResonator()

    def f(p):
        m = r.frame(p).modes(4)
        return m.frequency[m.along("x")]
    rows = scatter.influences(f, PDK)
    assert rows[0].label == "POLY1 line width" and rows[0].share > .9
    assert sum(q.share for q in rows) == pytest.approx(1)
    sigma = np.sqrt(sum((q.slope*q.sigma)**2 for q in rows))
    v = scatter.monte_carlo(f, PDK, 300)
    assert v.std() == pytest.approx(sigma, rel=.15)


# ---------------------------------------------------------------- cubic spring, stops
def test_cubic_spring():
    m = ReducedModel(1e-9, 1.0, 1e-7, cubic=.5)
    # free vibration in time, almost without damping, against the first harmonic
    t = np.linspace(0, 20/m.frequency, 40001)
    x, _ = ReducedModel(1e-9, 1.0, 1e-10, cubic=.5).transient(t, x0=.6)
    up = t[1:][(x[:-1] < 0) & (x[1:] >= 0)]
    assert 1/np.diff(up)[:3].mean() == pytest.approx(m.backbone(.6), rel=2e-3)
    # at rest
    F = 2.0
    y = m.equilibrium(F/(1e-9*G))
    assert y + .5*y**3 == pytest.approx(F, rel=1e-6)
    e = ReducedModel(1e-9, 1.0, 1e-7, {"p": es.ParallelPlate(1e4, 2, 1)}, cubic=.5)
    step = 1e-4/(1e-9*G)
    move = e.equilibrium(step, p=3.0) - e.equilibrium(-step, p=3.0)
    assert e.biased(p=3.0).stiffness == pytest.approx(2e-4/move, rel=1e-4)
    # three amplitudes above the resonance, one below; each satisfies the balance of forces
    for f, n in ((.9, 1), (1.15, 3)):
        a = m.amplitudes(f*m.frequency, .02)
        assert len(a) == n
        w = 2*np.pi*f*m.frequency
        assert np.allclose(a*np.hypot(1 - 1e-9*w**2 + .375*a**2, 1e-7*w), .02, rtol=1e-6)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_knows_the_cubic_spring(tmp_path):
    m = ReducedModel(1e-9, 1.0, 6e-6, {"p": es.ParallelPlate(1e4, 2, 1)}, cubic=.8)
    m.to_spice(tmp_path/"s.sub")
    (tmp_path/"s.cir").write_text(f"""test
.include {tmp_path}/s.sub
Xs acc x 0 p sensor
Va acc 0 PWL(0 0 1m 80)
Vp p 0 2
.tran 2u 2m
.control
run
wrdata {tmp_path}/out.txt v(x)
.endc
.end
""")
    r = subprocess.run(["ngspice", "-b", str(tmp_path/"s.cir")], capture_output=True, text=True)
    assert (tmp_path/"out.txt").exists(), r.stdout + r.stderr
    assert np.loadtxt(tmp_path/"out.txt")[-1, 1] == pytest.approx(m.equilibrium(80, p=2.0), rel=1e-3)


def test_bounce():
    m = ReducedModel(1e-9, 1.0, 0.0)
    t = np.linspace(0, 2/m.frequency, 20001)
    a = 3/(1e-9*G)                                                # a force of 3 µN
    x, v = m.transient(t, acceleration=a, stop=(-1, 1))
    assert np.isnan(x[-1])
    hit = np.nonzero(np.isfinite(x))[0][-1]
    assert v[hit] == pytest.approx(np.sqrt((2*3*1 - 1)/1e-9), rel=1e-2)             # energy
    x, v = m.transient(t, acceleration=a, stop=(-1, 1), bounce=.5)
    assert np.isfinite(x).all() and x.max() <= 1 + 1e-9
    assert v[hit + 2:].min() == pytest.approx(-.5*v[hit], rel=2e-2)
    assert x[-1] == pytest.approx(1)                              # rests on the stop
