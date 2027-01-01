"""Models with several coupled modes, and the reduction of large models to them."""

import shutil
import subprocess

import numpy as np
import pytest

from mems_sim import devices as dv, electrostatics as es, gyro, materials, process
from mems_sim.fem import ElasticModel
from mems_sim.frames import Frame
from mems_sim.geometry import extrude
from mems_sim.layout import Layout, boolean, rect
from mems_sim.mesh import Mesh
from mems_sim.reduction import FullModel, reading
from mems_sim.rom import CoupledModel, ReducedModel
from mems_sim.units import G, KB

# two square plates, each on four beams along y, joined by one more beam
A, L, W, T, P = 100.0, 100.0, 2.0, 4.0, 20.0
MID, END = A/2 + L + P/2, A + 2*L + P                                # centres of the plates, outer posts
LC = 2*L + P                                                       # length of the joining beam
POLY = materials.get("polySi")


def pair_frame():
    F = Frame(T)
    for s in (1, -1):
        ends = [(0, s*LC/2)]
        for x in (-40, 40):
            for a, b in ((MID + A/2, MID + A/2 + L), (MID - A/2, P/2)):
                F.beam([(x, s*a), (x, s*b)], W)
                F.fix(x, s*b)
                ends.append((x, s*a))
        F.plate([rect(0, s*MID, A, A)], ends)
    F.beam([(0, -LC/2), (0, LC/2)], W)
    return F


def pair_fem(h=25):
    posts = [rect(x, y, P, P) for x in (-40, 40) for y in (0, END, -END)]
    parts = [rect(0, s*MID, A, A) for s in (1, -1)] + [rect(0, 0, W, LC)]
    parts += [rect(x, s*(MID + d*(A/2 + L/2 + 2.5)), W, L + 5) for x in (-40, 40) for s in (1, -1) for d in (1, -1)]
    lay = Layout({"P": boolean(parts + posts, [], "or"), "ANCHOR": posts})
    return ElasticModel(Mesh.from_solid(extrude(lay, "P", T), h=h))


def plate(s):
    return lambda x: np.abs(x[:, :2] - [0, s*MID]).max(1) <= A/2 + 1e-6


OUT = {"upper": (plate(1), "x"), "lower": (plate(-1), "x")}


@pytest.fixture(scope="module")
def fem():
    return FullModel(pair_fem(), OUT)


@pytest.fixture(scope="module")
def frame():
    return FullModel(pair_frame(), OUT)


def springs(m=1e-10, k=20.0, kc=.5, electrodes=None):
    """Two masses on springs, and a spring between them."""
    return CoupledModel(np.eye(2)*m, [[k + kc, -kc], [-kc, k + kc]], {"a": [1, 0], "b": [0, 1]},
                        load=[[m, 0, 0], [m, 0, 0]], electrodes=electrodes or {})


# ---------------------------------------------------------------- coupled model
def test_one_coordinate_is_the_simple_model():
    cap = es.ParallelPlate(1e4, 2)
    one = ReducedModel(1e-9, 1.0, 6e-6, {"e": cap})
    m = CoupledModel([[1e-9]], [[1.0]], {"u": [1]}, [[6e-6]], [[1e-9, 0, 0]], {"e": (cap, "u")})
    f = np.array([0, 3e3, 5e3, 9e3])
    assert m.response(f, "u", "x") == pytest.approx(one.response(f))
    assert m.equilibrium((5, 0, 0), e=2.0)["u"] == pytest.approx(one.equilibrium(5, e=2.0))
    assert m.pull_in("e") == pytest.approx(one.pull_in("e"))
    assert m.capacitance("e", e=3.0) == pytest.approx(one.capacitance("e", e=3.0))
    assert m.biased(e=3.0).frequency[0] == pytest.approx(one.biased(e=3.0).frequency)
    t = np.linspace(0, 1e-3, 100)
    x, _ = one.transient(t, lambda s: 20*np.sin(2e4*s), e=3.0)
    assert m.transient(t, lambda s: (20*np.sin(2e4*s), 0, 0), e=3.0)["u"] == pytest.approx(x, rel=1e-4, abs=1e-6)


def test_modes_and_beating_of_two_masses():
    """Modes at √(k/m) and √((k + 2 kc)/m); released on one side, the motion wanders to the other."""
    m = springs()
    w1, w2 = np.sqrt(20/1e-10), np.sqrt(21/1e-10)
    assert m.frequency*2*np.pi == pytest.approx([w1, w2])
    t = np.linspace(0, 2*np.pi/(w2 - w1), 400)
    x = m.transient(t, start=np.array([.1, 0]))
    assert x["a"] == pytest.approx(.05*(np.cos(w1*t) + np.cos(w2*t)), abs=2e-5)
    assert x["b"] == pytest.approx(.05*(np.cos(w1*t) - np.cos(w2*t)), abs=2e-5)


def test_bias_keeps_the_modes_apart():
    """A softened spring on one side: 2 x 2 eigenvalues, never closer than 2 kc."""
    cap = es.ParallelPlate(2000, 2)
    m = springs(electrodes={"e": [(cap, "a"), (es.ParallelPlate(2000, 2, -1), "a")]})
    for V in (5.0, 15.0):
        d = -2*cap.softening(V)
        s = 20.5 - d/2 + np.array([-1, 1])*np.sqrt(d**2/4 + .5**2)
        assert m.biased(e=V).frequency*2*np.pi == pytest.approx(np.sqrt(s/1e-10))


def test_pull_in_of_a_plate_that_tilts_and_sinks():
    """One electrode below a whole plate reads its height; a soft tilt does not matter, one below the edge does."""
    k, tilt = 1.0, .2
    cap = es.ParallelPlate(1e4, 2)

    def m(weights):
        return CoupledModel(np.eye(2)*1e-9, np.diag([k, tilt]), {"lift": [1, 0], "tilt": [0, 1]}, electrodes={"e": (cap, weights)})
    assert m("lift").pull_in("e") == pytest.approx(es.pull_in(k, cap)[0], rel=2e-4)
    # both springs in series: compliance 1/k + 1/tilt
    assert m({"lift": 1, "tilt": 1}).pull_in("e") == pytest.approx(es.pull_in(1/(1/k + 1/tilt), cap)[0], rel=2e-4)
    assert m({"lift": 1, "tilt": 1}).equilibrium(e=99.0)["lift"] != m("lift").equilibrium()["lift"]


def test_damping_noise_and_state_space():
    m = springs().damped([50, 200])
    f = m.frequency
    # at its resonance each mode moves Q times as far
    both = {"a": .5, "b": .5}
    assert abs(m.response(f[0], both, "x")) == pytest.approx(50*abs(m.response(0, both, "x")), rel=1e-9)
    # equipartition: the mean square is kT times the static compliance
    grid = np.linspace(0, 3*f[1], 60001)
    power = np.trapezoid(m.noise(grid, "a")**2, grid) if hasattr(np, "trapezoid") else np.trapz(m.noise(grid, "a")**2, grid)
    assert power == pytest.approx(KB*300*m.response(0, "a", "a").real, rel=.01)
    A_, B, C, D = m.state_space(("x", "a"))
    s = 2j*np.pi*.9*f[0]
    H = C @ np.linalg.solve(s*np.eye(4) - A_, B) + D
    assert H == pytest.approx(np.array([[m.response(.9*f[0], o, d) for d in ("x", "a")] for o in ("a", "b")]))


def test_wrong_names():
    with pytest.raises(ValueError, match="directions"):
        CoupledModel([[1.0]], [[1.0]], {"x": [1]})
    with pytest.raises(KeyError, match="no output c"):
        springs(electrodes={"e": (es.ParallelPlate(1, 1), "c")})
    with pytest.raises(KeyError, match="no electrode"):
        springs().pull_in("e")


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_moves_the_same_way(tmp_path):
    """Two modes, a voltage on one mass, acceleration, and a rotation that couples both."""
    m = springs(electrodes={"left": (es.ParallelPlate(2000, 2), "a"), "both": (es.CombDrive(20, 2, 2, 10), {"a": .5, "b": .5})})
    m = CoupledModel(m.mass, m.stiffness, m.outputs, m.damped(20).damping, m.load, m.electrodes, [[0, -1e-10], [1e-10, 0]])
    t = np.linspace(0, 1e-4, 201)
    x = m.transient(t, lambda s: (500*np.sin(4e5*s), 0, 0), rate=3e6, left=15.0, both=20.0)
    assert np.abs(x["b"]).max() > .01
    still = m.transient(t, lambda s: (500*np.sin(4e5*s), 0, 0), left=15.0, both=20.0)
    assert np.abs(x["b"] - still["b"]).max() > .1*np.abs(x["b"]).max()
    m.to_spice(tmp_path/"s.sub", parasitic=.1)
    (tmp_path/"s.cir").write_text(f"""test
.include {tmp_path}/s.sub
Xs ax 0 0 rate 0 xa xb left both device
Va ax 0 SIN(0 500 {4e5/2/np.pi:.12g})
Vr rate 0 3e6
Vl left 0 15
Vb both 0 20
.ic v(xs.q0)=0 v(xs.q1)=0 v(xs.v0)=0 v(xs.v1)=0
.options reltol=1e-6
.tran 50n 100u 0 50n uic
.control
run
wrdata {tmp_path}/out.txt v(xa) v(xb)
.endc
.end
""")
    r = subprocess.run(["ngspice", "-b", str(tmp_path/"s.cir")], capture_output=True, text=True)
    assert (tmp_path/"out.txt").exists(), r.stdout + r.stderr
    d = np.loadtxt(tmp_path/"out.txt")
    for column, name in ((1, "a"), (3, "b")):
        assert np.abs(np.interp(t, d[:, 0], d[:, column]) - x[name]).max() < 1e-2*np.abs(x[name]).max()


# ---------------------------------------------------------------- reduction
def test_two_coordinates_are_two_masses_on_springs(frame):
    """Beam theory: k = 4·12EI/L³, kc = 12EI/Lc³, and 13/35 of the mass of each beam moves with its plate."""
    EI = POLY.E*T*W**3/12
    k, kc = 48*EI/L**3, 12*EI/LC**3
    m = frame.reduce(2, method="craig-bampton")
    assert m.stiffness == pytest.approx(np.array([[k + kc, -kc], [-kc, k + kc]]), rel=3e-3)
    beam = POLY.rho*W*T
    own, shared = POLY.rho*T*A**2 + 13/35*beam*(4*L + LC), 9/70*beam*LC
    assert m.mass == pytest.approx(np.array([[own, shared], [shared, own]]), rel=5e-3)
    assert m.load[:, 0] == pytest.approx([own + shared]*2, rel=.02)
    assert m.outputs["upper"] == pytest.approx([1, 0], abs=1e-9)


@pytest.mark.parametrize("method", ["craig-bampton", "krylov", "modal"])
def test_reduced_finite_elements(fem, method):
    m = fem.reduce(band=250e3, method=method)
    c = fem.check(m, 250e3)
    assert fem.size > 1e4 and len(m.mass) < 25
    assert c.error <= 1e-3
    assert c.reduced[:2] == pytest.approx(c.full[:2], rel=1e-3)
    assert m.frequency[0] >= c.full[0]*(1 - 1e-6)                        # Rayleigh: never below the true one
    f = 70e3
    assert m.response(f, "upper", "lower") == pytest.approx(fem.response(f)[0, 1], rel=5e-3)
    assert m.response(f, "upper", "x") == pytest.approx(fem.response(f)[0, 2]*G, rel=5e-3)


def test_static_forces_on_the_outputs_are_exact(fem):
    for method in ("craig-bampton", "krylov"):
        m = fem.reduce(2, method=method)
        H = np.array([[m.response(0, a, b).real for b in OUT] for a in OUT])
        assert H == pytest.approx(fem.response(0)[:, :2], rel=1e-6)
    low = fem.reduce(2, method="modal")
    assert low.response(0, "upper", "upper").real < fem.response(0)[0, 0]*(1 - 1e-4)


def test_error_falls_with_the_size(fem):
    e = [fem.check(fem.reduce(n, method="krylov"), 1e5).error for n in (2, 8, 14)]
    assert e[0] > 10*e[1] and e[1] < 1e-4 and e[2] <= 1.1*max(e[1], 1e-7)


def test_check_finds_a_wrong_model(fem):
    m = fem.reduce(6)
    m.stiffness = m.stiffness*1.1
    assert fem.check(m, 1e5).error > .04
    assert "missing" in str(fem.check(fem.reduce(2), 250e3))
    with pytest.raises(ValueError, match="not reduced from this one"):
        fem.check(springs(), 1e5)
    with pytest.raises(ValueError, match="no model with up to"):
        fem.reduce(band=250e3, tol=1e-9, method="modal", largest=8)


def test_rayleigh_damping_goes_along():
    full = FullModel(pair_frame(), OUT, rayleigh=(1e4, 1e-9))
    m = full.reduce(14)
    for f in (50e3, m.frequency[0], 90e3):
        assert m.response(f, "upper", "lower") == pytest.approx(full.response(f)[0, 1], rel=5e-3)


def test_outputs_that_follow_from_each_other():
    """Three places on one rigid plate that only moves and turns: no more shapes than there are motions."""
    def at(y):
        return lambda x: np.abs(x - [40, y]).max(1) < 1e-6
    full = FullModel(pair_frame(), {"top": (at(MID + A/2), "x"), "bottom": (at(MID - A/2), "x"),
                                    "mean": (lambda x: at(MID + A/2)(x) | at(MID - A/2)(x), "x")})
    m = full.reduce(2)
    f = m.equilibrium(forces={"top": 1.0})
    assert f["mean"] == pytest.approx((f["top"] + f["bottom"])/2)
    assert f["top"] == pytest.approx(full.response(0)[0, 0], rel=1e-6)


def test_tilt_of_a_torsion_mirror():
    """GJ/L of two bars against the reduced tilt stiffness."""
    from mems_sim.frames import torsion_constant
    F = Frame(2.0)
    ends = [(0, 50), (0, -50)]
    for s in (1, -1):
        F.beam([(0, 50*s), (0, 110*s)], 2.0)
        F.fix(0, 110*s)
    corners = [(x, y) for x in (-60, 60) for y in (-50, 50)]
    F.plate([rect(0, 0, 120, 100)], ends + corners)
    rim = reading(F, lambda x: np.abs(np.abs(x[:, 0]) - 60) < 1e-6, "z", tilt="x", lever=60)
    m = FullModel(F, {"edge": rim}).reduce(1, method="craig-bampton")
    k = 2*POLY.E/2/(1 + POLY.nu)*torsion_constant(2, 2)/60/60**2
    assert m.stiffness[0, 0] == pytest.approx(k, rel=1e-3)


def test_gyroscope_with_all_its_modes():
    """Coriolis force and quadrature of a model with 8 modes against `gyro.analyse()`."""
    g, soi = dv.Gyroscope(errors={0: .05}), process.load("soi")
    frame, drive, sense = g.frame(soi), g._place("x"), g._place("y")
    s = gyro.analyse(frame, drive, sense, 1.0)
    full = FullModel(frame, {"drive": (drive, "x"), "sense": (sense, "y")})
    m = full.reduce(8)
    f = s.drive_frequency*(1 + 1e-6)

    def ratio(rate):
        """Motion of the sense part per drive motion, with the drive forced."""
        return m.response(f, "sense", "drive", rate)/m.response(f, "drive", "drive", rate)
    assert abs(ratio(1) - ratio(0)) == pytest.approx(s.scale_factor(), rel=1e-3)
    assert ratio(0).real/abs(ratio(1) - ratio(0)) == pytest.approx(s.quadrature, rel=1e-3)
