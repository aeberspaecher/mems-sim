"""Equivalent circuits: conductors, parasitics, resistance, SPICE."""

import shutil
import subprocess

import numpy as np
import pytest

from mems_sim import circuit as ci, devices as dv, electrostatics as es, elements as el, plot, process
from mems_sim.layout import Layout, rect
from mems_sim.units import EPS0

PDK = process.load("surface_poly")
SPICE = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
NITRIDE = EPS0*7.5/.6                                                  # pF/µm² from the lowest film to the wafer


@pytest.fixture(scope="module")
def resonator():
    return dv.FoldedBeamResonator(plate=(100, 90), fingers=8)


@pytest.fixture(scope="module")
def circuit(resonator):
    return resonator.circuit(PDK)


# ---------------------------------------------------------------- conductors
def test_names_for_spice():
    assert ci.node_name("Sense\nupper\nright") == "sense_upper_right"
    assert ci.node_name("Drive\ncomb −") == "drive_comb_minus"
    assert ci.node_name("Drive comb +") == "drive_comb_plus"
    assert ci.node_name("1st") == "n1st"


def test_conductors_join_through_anchors_only():
    line, top = rect(0, 0, 40, 10), rect(15, 0, 40, 6)
    apart = ci.extract(Layout({"POLY0": [line], "POLY1": [top]}), PDK)
    joined = ci.extract(Layout({"POLY0": [line], "POLY1": [top], "ANCHOR1": [rect(5, 0, 4, 4)]}), PDK)
    assert sorted(apart.nets) == ["poly0", "poly1", "substrate"]
    assert sorted(joined.nets) == ["poly1", "substrate"]
    # plates with 2 µm of air between them
    assert apart.capacitance("poly0", "poly1", "overlap") == pytest.approx(EPS0*25*6/2)
    assert joined.capacitance("poly1", "substrate", "overlap") > NITRIDE*400


def test_contacts_name_conductors():
    lay = Layout({"POLY0": [rect(0, 0, 40, 10)]}, contacts={"Left": (-15, 0), "Right": (15, 0), "Nothing": (0, 50)})
    with pytest.warns(UserWarning, match="Nothing"):
        x = ci.extract(lay, PDK)
    assert x.net("Right").name == "left" and x.net("left").label == "Left"
    with pytest.raises(KeyError):
        x.net("middle")


# ---------------------------------------------------------------- capacitance
def test_bond_pad_by_hand():
    x = ci.extract(el.pad(0, 0, 80, name="A").layout, PDK)
    assert x.capacitance("a", kind="overlap") == pytest.approx(6400*NITRIDE, rel=1e-6)


def test_line_against_its_field():
    x = ci.extract(Layout({"POLY0": [rect(0, 0, 1000, 5)]}), PDK)
    s = es.CrossSection({"l": [(0, .6, 2.5, 1.1)]}, (0, 0, 40, 30), dielectrics=[(0, 0, 40, .6, 7.5)])
    assert x.capacitance("poly0") == pytest.approx(2000*s.capacitance("l"), rel=.01)


@pytest.mark.parametrize("gap", [1, 3])
def test_comb_against_its_field(gap):
    lay = Layout({"POLY1": [rect(0, i*(3 + gap), 100, 3) for i in range(7)]},
                 contacts={str(i): (0, i*(3 + gap)) for i in range(7)})
    C = ci.extract(lay, PDK).capacitance("n3", "n4")
    # the nitride counts as 0.6/7.5 µm of air
    assert C == pytest.approx(EPS0*200/gap*es.comb_factor(3, 2, gap, 2 + .6/7.5), rel=.015)
    assert ci.extract(lay, PDK, fringe=False).capacitance("n3", "n4") == pytest.approx(EPS0*200/gap)


def test_three_fingers_against_three_dimensions():
    """Values of a finite volume solution in three dimensions, 340 (parasitics from the layout)."""
    lay = Layout({"POLY1": [rect(x, y, 30, 3) for x, y in ((0, 0), (10, 5), (0, 10))]},
                 contacts={"a": (0, 0), "b": (10, 5), "c": (0, 10)})
    x = ci.extract(lay, PDK)
    for a, b, C in (("a", "b", .333e-3), ("a", "c", .0514e-3), ("a", "substrate", 1.076e-3), ("b", "substrate", .926e-3)):
        assert .8 < x.capacitance(a, b)/C < 1.05


def test_matrix_and_table_agree():
    x = ci.extract(el.pad(0, 0, 80, name="A").layout + el.pad(100, 0, 80, name="B").layout, PDK)
    names, C = x.matrix()
    assert np.allclose(C, C.T)
    for r in x.table():
        assert C[names.index(r["a"]), names.index(r["b"])] == pytest.approx(r["C"])
        assert sum(r[k] for k in ci.KINDS) == pytest.approx(r["C"])


# ---------------------------------------------------------------- resistance
def test_line_by_counting_squares():
    path = [(0, 0), (300, 0), (300, 200)]
    lay = Layout({"POLY0": el._strip(path, 5)}, contacts={"a": (10, 0), "b": (300, 190)})
    # the contacts are squares of 20 µm
    by_hand = ci.line_resistance([(20, 0), (300, 0), (300, 180)], 5, 30)
    assert ci.extract(lay, PDK).resistance("a") == pytest.approx(by_hand, rel=.03)


def test_spread_line_shows_a_third():
    x = ci.extract(Layout({"POLY0": [rect(0, 0, 1000, 5)]}, contacts={"a": (-490, 0)}), PDK)
    assert x.resistance("a") == pytest.approx(30*980/5/3, rel=.03)


def test_thinner_film_has_more_resistance():
    lay = Layout({"POLY0": [rect(0, 0, 1000, 5)]}, contacts={"a": (-490, 0)})
    a, b = (ci.extract(lay, PDK.changed(film="poly0", thickness=t)).resistance("a") for t in (.5, .25))
    assert b == pytest.approx(2*a, rel=1e-3)


# ---------------------------------------------------------------- circuit
def test_circuit_keeps_all_capacitance(resonator, circuit):
    x = ci.extract(resonator.layout, PDK)
    total = sum(c.C for c in x.couplings)
    got = sum(C for *_, C in circuit.capacitors) + sum(float(c.C(0)) for _, c in circuit.moving.values())
    assert got == pytest.approx(total, rel=1e-3)
    assert set(circuit.pins) == {"mass", "left_comb", "right_comb", "substrate"}
    assert all(C > 0 for *_, C in circuit.capacitors)


def test_springs_dominate_the_resistance_of_the_mass(resonator, circuit):
    """By hand: four folded springs in parallel, each with an outer and an inner beam."""
    R = next(R for a, b, R in circuit.resistors if a == "mass")
    beams = 10*(150 + 136)/2/4
    assert beams < R < 4*beams
    assert R > ci.line_resistance([(0, -270), (0, -60)], 10, 30)*.5 + beams*.9


def test_two_conductors_share_an_electrode():
    d = dv.Accelerometer(plate=(54, 200), cells=8, test_cells=4)
    c = d.circuit(PDK)
    rom = d.rom(PDK)
    upper = [cap for e, cap in c.moving.values() if e == "upper"]
    assert len(upper) == 2
    assert sum(cap.C(.1) for cap in upper) == pytest.approx(rom.electrodes["upper"].C(.1))


def test_pressure_sensor_has_a_bridge():
    d = dv.PressureSensor()
    c = d.circuit(process.load("piezo_soi"))
    ends = {frozenset(q[:2]): q[2] for q in c.resistors if "silicon" not in q[0]}
    assert set(ends) == {frozenset(q) for q in (("supply", "output_a"), ("output_a", "ground"), ("ground", "output_b"),
                                                ("output_b", "supply"))}
    # upper resistor: 96 µm between the leads, and about 15 squares of leads at 10 Ω
    assert ends[frozenset(("supply", "output_a"))] == pytest.approx(200*96/8 + 150, rel=.02)


def test_mirror_actuator_by_hand():
    d, pdk = dv.PiezoMirror(), process.load("piezo_soi")
    x = ci.extract(d.layout, pdk)
    A = sum(Layout({"m": x.nets[n].films["metal"]}).area("m") for n in ("actuator_1",))
    got = x.capacitance("actuator_1", "silicon_common", "overlap")
    assert got == pytest.approx(EPS0*11*A/.5, rel=.02)


def test_small_signal_by_hand(resonator, circuit):
    """Comb drive: η = V ε₀ 2 n t f/g, L = m/η², C = η²/k, R = b/η²."""
    rom = resonator.rom(PDK)
    V = 30
    s = circuit.small_signal(right=-V, left=-V)
    eta = V*rom.electrodes["right"].dC(0)
    assert s.L == pytest.approx(1e12*rom.mass/eta**2)
    assert s.C == pytest.approx(eta**2/rom.stiffness)
    assert s.R == pytest.approx(1e12*rom.damping/eta**2)
    assert 1/(2*np.pi*np.sqrt(s.L*s.C*1e-12)) == pytest.approx(rom.frequency)
    with pytest.raises(ValueError, match="bias"):
        circuit.small_signal()


def test_schematic(circuit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    circuit.draw(ax)
    text = " ".join(t.get_text() for t in ax.texts)
    assert "Left comb" in text and "fF" in text and "Ω" in text
    plt.close(fig)
    assert plot.quantity(59.8e-15, "F") == "59.8 fF"
    assert plot.quantity(999.96, "Ω") == "1 kΩ"


# ---------------------------------------------------------------- SPICE
def spice(folder, text):
    (folder/"t.cir").write_text(text)
    r = subprocess.run(["ngspice", "-b", "t.cir"], capture_output=True, text=True, cwd=folder)
    assert (folder/"out.txt").exists(), r.stdout + r.stderr
    return np.loadtxt(folder/"out.txt")


@SPICE
def test_ngspice_small_signal(tmp_path, circuit):
    """Nonlinear circuit at its bias, linear circuit and our own solution are the same."""
    V, f0 = 30, circuit.rom.frequency
    s = circuit.small_signal(right=-V, left=-V)
    circuit.to_spice(tmp_path/"a.sub")
    s.to_spice(tmp_path/"b.sub")
    nets = [{"left_comb": f"l{i}", "right_comb": f"r{i}", "mass": f"m{i}", "substrate": "0"} for i in (1, 2)]
    a, b = (" ".join(n[p] for p in circuit.pins) for n in nets)
    d = spice(tmp_path, f"""test
.include a.sub
.include b.sub
Xa 0 x1 {a} resonator
Xb 0 x2 {b} resonator_ac
Vl1 l1 0 dc 0 ac 1
Vl2 l2 0 dc 0 ac 1
Vr1 r1 0 0
Vr2 r2 0 0
Vm1 m1 0 {V}
Vm2 m2 0 0
.control
ac lin 41 {.97*f0} {1.03*f0}
wrdata out.txt i(vl1) i(vl2) i(vr1) i(vr2) v(x1) v(x2)
.endc
.end
""")
    z = [d[:, 3*i + 1] + 1j*d[:, 3*i + 2] for i in range(6)]
    Y = s.admittance(d[:, 0], ["left_comb", "right_comb"])
    for p, q, y in ((z[0], z[1], -Y[:, 0, 0]), (z[2], z[3], -Y[:, 1, 0])):
        assert np.abs(p - y).max() < 1e-4*np.abs(y).max()
        assert np.abs(q - y).max() < 1e-4*np.abs(y).max()
    assert np.abs(z[4] - z[5]).max() < 1e-4*np.abs(z[5]).max()


@SPICE
def test_ngspice_large_signal(tmp_path, circuit):
    """The lines are fast against the motion, so it is that of the reduced model."""
    circuit.to_spice(tmp_path/"a.sub")
    n = {"left_comb": "0", "right_comb": "r", "mass": "0", "substrate": "0"}
    d = spice(tmp_path, f"""test
.include a.sub
X a x {' '.join(n[p] for p in circuit.pins)} resonator
Va a 0 SIN(0 2 5000)
Vr r 0 40
.ic v(x)=0
.options reltol=1e-6
.tran 2u 0.4m 0 0.1u uic
.control
run
wrdata out.txt v(x)
.endc
.end
""")
    t = np.linspace(0, 4e-4, 101)
    x, _ = circuit.rom.transient(t, acceleration=lambda s: 2*np.sin(2*np.pi*5e3*s), right=40.0)
    assert np.abs(np.interp(t, d[:, 0], d[:, 1]) - x).max() < .01*np.abs(x).max()
