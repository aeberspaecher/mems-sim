"""Plates, piezoresistors, piezoelectric films and the devices made of them."""
import numpy as np
import pytest

from mems_sim import devices, drc, materials, piezoresistive as pr, process
from mems_sim.frames import Frame
from mems_sim.geometry import Body, Solid
from mems_sim.layout import rect
from mems_sim.mesh import Mesh
from mems_sim.piezo import PiezoModel, coupling
from mems_sim.plates import Laminate, Plate
from mems_sim.units import EPS0

SQUARE = [rect(0, 0, 1000, 1000)]


# ------------------------------------------------------------------ plates
@pytest.mark.parametrize("edge, deflection, frequency", [("clamped", .00126532, 35.985), ("hinged", .00406235, 19.7392)])
def test_square_plate_against_timoshenko(edge, deflection, frequency):
    m = materials.get("polySi")
    D = m.E*20**3/12/(1 - m.nu**2)
    p = Plate(SQUARE, Laminate([(m, 20.)]), h=125, edge=edge)
    w = p.static(pressure=.1)
    assert w[::4].min() == pytest.approx(-deflection*.1*1e12/D, rel=2e-3)
    assert 2e6*np.pi*p.modes(1).frequency[0]/np.sqrt(D/(m.rho*20)) == pytest.approx(frequency, rel=1e-3)


def test_stress_at_the_edge_of_a_membrane():
    m = materials.get("polySi")
    p = Plate(SQUARE, Laminate([(m, 20.)]), h=62.5)
    w = p.static(pressure=.1)
    # Timoshenko: bending moment 0.0513 q a² at the middle of the edges
    assert p.stress(w, [[500, 0]])[0, 0] == pytest.approx(6*.0513*.1*50**2, rel=.02)
    assert np.isnan(p.stress(w, [[600, 0]])).all()


def test_tension_lifts_the_frequency():
    flat, tight = (Plate(SQUARE, Laminate([("polySi", 2., s)]), h=125).modes(1).frequency[0] for s in (0., 100.))
    # a tight membrane: f = sqrt(σ/ρ)/(√2 a), and the clamped edge adds a little
    string = np.sqrt(100/materials.get("polySi").rho)/(2**.5*1000)
    assert flat < .5*tight and string < tight < 1.1*string


def test_laminate_of_one_material_is_a_plate():
    m = materials.get("polySi")
    one, two = Laminate([(m, 3.)]), Laminate([(m, 1.), (m, 2.)], offset=7.)
    assert np.allclose(one.bending, two.bending)
    assert two.neutral == pytest.approx(8.5)


def test_thin_film_bends_the_wafer_like_stoney():
    al, si = materials.get("AlN"), materials.get("Si")
    lam = Laminate([(si, 400.), (al, .5)])
    # Stoney with the transverse coefficient e31f as film stress times thickness per volt
    M = si.biaxial_modulus
    assert abs(lam.curvature(1.)[0]) == pytest.approx(6*abs(al.e31f)/(M*400**2), rel=.01)


# --------------------------------------------------------------- piezo FEM
def _bimorph(h=2.0):
    """Sinha et al., Transducers 2009: 18 µm × 4 µm, two films of 100 nm."""
    al = materials.get("AlN").with_d31(-1.92e-6)
    stack = [("Pt", .05), (al, .1), ("Pt", .05), (al, .1), ("Pt", .05)]
    z, R = np.cumsum([0] + [t for _, t in stack]), [rect(9, 0, 18, 4)]
    solid = Solid([Body(R, z[i], z[i + 1], materials.get(m), f"f{i}") for i, (m, _) in enumerate(stack)])
    mesh = Mesh.from_solid(solid, h=h)
    model = PiezoModel(mesh, {"low": (R, z[1]), "a": (R, z[2]), "b": (R, z[3]), "top": (R, z[4])},
                       fixed=np.nonzero(mesh.points[:, 0] < 1e-9)[0])
    return Laminate(stack), model


def test_bimorph_against_laminate_and_measurement():
    lam, model = _bimorph()
    r = model.solve_coupled({"low": 0, "a": 6., "b": 6., "top": 0})
    tip = r.u[np.argmin(((model.nodes - [18, 0, .175])**2).sum(1)), 2]*1e3
    free = (lam.curvature(6., 1) - lam.curvature(6., 3))[0]*18**2/2*1e3
    assert abs(tip) == pytest.approx(abs(free), rel=.06)
    assert abs(tip) == pytest.approx(116, rel=.15)                     # measured [nm]
    assert sum(r.charge.values()) == pytest.approx(0, abs=1e-9*abs(r.charge["a"]) + 1e-12)


def test_reciprocity_and_floating_electrode():
    _, model = _bimorph(3.)
    hold = {"low": 0, "a": 0, "b": 0, "top": 0}
    f = np.zeros((model.n_nodes, 3))
    tip = np.argmin(((model.nodes - [18, 0, .175])**2).sum(1))
    f[tip, 2] = 1e-3
    by_force = model.solve_coupled(hold, load=f.ravel())
    by_volt = model.solve_coupled(hold | {"a": 1.})
    # Maxwell: u per volt at constant force = charge per force at constant voltage
    assert by_volt.u[tip, 2]*1e-3 == pytest.approx(by_force.charge["a"], rel=1e-6)
    open_ = model.solve_coupled(hold | {"a": None}, load=f.ravel())
    assert open_.charge["a"] == pytest.approx(0, abs=1e-12)
    assert abs(open_.u[tip, 2]) < abs(by_force.u[tip, 2])


def test_open_electrode_stiffens():
    _, model = _bimorph(3.)
    short, open_ = (model.modes(1, floating=q).frequency[0] for q in ((), ("a",)))
    assert 0 < coupling(short, open_) < .05


def test_modal_charge_gives_the_static_deflection():
    _, model = _bimorph(3.)
    m = model.modes(4)
    q = model.modal_charge(m, "a")
    static = (q[:, None]*m.shape[:, :, 2]/(2*np.pi*m.frequency[:, None])**2).sum(0)
    u = model.solve_coupled({"low": 0, "a": 1., "b": 0, "top": 0}).u[:m.shape.shape[1], 2]
    assert static[np.abs(u).argmax()] == pytest.approx(u[np.abs(u).argmax()], rel=.05)


def test_piezo_model_refuses_wrong_electrodes():
    _, model = _bimorph(6.)
    with pytest.raises(ValueError, match="each electrode"):
        model.solve_coupled({"a": 1.})
    with pytest.raises(ValueError, match="touches no"):
        PiezoModel(model.mesh, {"x": ([rect(50, 50, 1, 1)], .15)}, fixed=[0, 1, 2, 3])


def test_aluminium_nitride_coefficients():
    al = materials.get("AlN")
    assert -2.6e-6 < al.d31 < -1.9e-6
    assert -1.1 < al.e31f < -.8                                      # measured films: about -1.05 C/m²
    assert al.with_d31(-2e-6).d31 == pytest.approx(-2e-6)


# d31, d33, d15 in pm/V. PZT: Berlincourt, Morgan technical publication TP-226. KNN: Zhang et al. 2009. BaTiO3: Wedlock 1964
@pytest.mark.parametrize("name, published", [
    ("PZT-4", (-123, 289, 496)), ("PZT-5A", (-171, 374, 584)), ("PZT-5H", (-274, 593, 741)),
    ("KNN", (-32, 90, 125)), ("BaTiO3", (-78, 190, 270))])
def test_strain_constants_follow_from_stress_constants(name, published):
    """d = e C⁻¹ against measured values that are not in the database."""
    m = materials.get(name)
    d = np.linalg.solve(m.C, m.e.T).T*1e6
    assert (d[2, 0], d[2, 2], d[0, 4]) == pytest.approx(published, rel=.05)


def test_free_permittivity_of_pzt():
    """A free ceramic stores more charge than a clamped one: ε^T = ε^S + d e, against TP-226."""
    for name, free in (("PZT-4", 1300), ("PZT-5A", 1700), ("PZT-5H", 3400)):
        m = materials.get(name)
        d = np.linalg.solve(m.C, m.e.T).T
        assert m.eps[2] + d[2] @ m.e[2]/EPS0 == pytest.approx(free, rel=.03)


def test_scandium_makes_aluminium_nitride_stronger_and_softer():
    al, sc = materials.get("AlN"), materials.get("AlScN")
    assert sc.e31f < 2*al.e31f
    # Lu et al., APL Mater. 2018, from the curvature of wafers; c12 and c13 carry the largest errors
    assert sc.biaxial_modulus == pytest.approx(371e3, rel=.15)


@pytest.mark.parametrize("name", ["AlScN", "ZnO", "KNN", "BaTiO3", "PZT-4", "PZT-5A", "PZT-5H"])
def test_cantilever_of_every_material_against_laminate(name):
    # wide against the film: at 10 µm the film relaxes at its free sides and the beam bends 5 % less
    R, film = [rect(50, 0, 100, 40)], materials.get(name)
    solid = Solid([Body(R, 0, 5, materials.get("Si"), "si"), Body(R, 5, 6, film, "film")])
    mesh = Mesh.from_solid(solid, h=5)
    model = PiezoModel(mesh, {"low": (R, 5), "top": (R, 6)}, fixed=np.nonzero(mesh.points[:, 0] < 1e-9)[0])
    u = model.solve_coupled({"low": 0., "top": 1.}).u
    tip = u[np.argmin(((model.nodes - [100, 0, 0])**2).sum(1)), 2]
    assert abs(tip) == pytest.approx(abs(Laminate([("Si", 5.), (film, 1.)]).curvature(1.)[0])*100**2/2, rel=.015)


# ---------------------------------------------------------- piezoresistors
def test_smith_coefficients_along_110():
    p, n = pr.silicon("p"), pr.silicon("n")
    # (π11 + π12 ± π44)/2 of Smith 1954 in 1/MPa
    assert p.longitudinal == pytest.approx(71.8e-5, rel=.01)
    assert p.transverse == pytest.approx(-66.3e-5, rel=.01)
    assert n.longitudinal == pytest.approx(-31.2e-5, rel=.02)
    assert pr.silicon("p", x_axis="100").longitudinal == pytest.approx(6.6e-5, rel=.01)


def test_doping_lowers_the_effect():
    f = [pr.doping_factor(q) for q in (1e17, 1e18, 1e19, 1e20)]
    assert f == sorted(f, reverse=True) and 0 < f[-1] < .6 and f[0] <= 1.05


def test_resistor_follows_the_stress_along_its_path():
    c = pr.silicon("p")
    along = pr.Resistor(np.array([[0, 0], [100, 0]]), 5.)
    across = pr.Resistor(np.array([[0, 0], [0, 100]]), 5.)

    def stress(xy):
        return np.c_[np.full(len(xy), 50.), np.zeros((len(xy), 2))]
    assert along.change(stress, c) == pytest.approx(50*c.longitudinal)
    assert across.change(stress, c) == pytest.approx(50*c.transverse)
    assert along.resistance == pytest.approx(along.sheet*20)


def test_bridge():
    assert pr.bridge([0, 0, 0, 0], 5.) == pytest.approx(0)
    assert pr.bridge([.01, -.01, .01, -.01], 5.) == pytest.approx(.05)
    assert pr.bridge([.01, .01, .01, .01], 5.) == pytest.approx(0)
    assert pr.thermal_noise(1000.) == pytest.approx(4.07e-9, rel=.01)


def test_sheet_element_is_a_resistor():
    X = pr.SheetElement([rect(0, 0, 40, 10)], {"a": [rect(-20.5, 0, 1, 10)], "b": [rect(20.5, 0, 1, 10)]}, h=1.)
    _, _, i = X.solve({"a": 1., "b": 0.})
    assert abs(1/i["a"]) == pytest.approx(4*200, rel=.06)


# ----------------------------------------------------------------- devices
@pytest.fixture(scope="module")
def pdk():
    return process.load("piezo_soi")


@pytest.mark.parametrize("device", [devices.PressureSensor(), devices.PiezoMirror(), devices.PiezoMirror(steps=50.)])
def test_layouts_follow_the_rules(pdk, device):
    assert [str(v) for v in drc.check(device.layout, pdk)] == []


def test_pressure_sensor(pdk):
    p = pdk.changed(film="device", thickness=20.)
    s = devices.PressureSensor()
    V = s.output(p, .1, supply=5.)
    assert V == pytest.approx(5*.0321, rel=.02)
    assert s.output(p, .2, supply=5.) == pytest.approx(2*V, rel=.01)
    assert abs(s.output(p, .1, supply=5., shift=(8., 0.)) - V) < .03*V
    change = [r.change(lambda q: np.full((len(q), 3), 1.), s.coefficients) for r in s.resistors()]
    assert np.ptp(change) < 1e-12                                   # equal stress everywhere leaves the bridge balanced


def test_pressure_sensor_in_three_dimensions(pdk):
    p = pdk.changed(film="device", thickness=20.)
    s = devices.PressureSensor()
    m = s.fem(p, h=100)
    u = m.static(load=s.pressure_load(m, .1))
    V = s.output(p, .1, stress=pr.surface_stress(m, u))
    assert V == pytest.approx(s.output(p, .1), rel=.12)


def meinel(pdk):
    """Films as built by Meinel et al. 2020."""
    al = materials.get("AlN").with_d31(-2e-6)
    return (pdk.changed(film="device", thickness=18.5).changed(film="aln", thickness=.6, material=al)
            .changed(film="metal", thickness=.5, stress=0.).changed(mask="SOI", loss=1.5))


@pytest.mark.parametrize("spring, published", [((10., 10.), (8315, 14139, 14139, 19835, 19835)),
                                               ((10., 7.5), (7491, 13738, 12140, 20043, 18261))])
def test_mirror_frequencies_of_both_published_designs(pdk, spring, published):
    M, p = devices.PiezoMirror(spring=spring), meinel(pdk)
    F = M.frame(p)
    o = F.modes(12)
    n = M.mode_numbers(o, F)
    f = o.frequency[[n["piston"][0], n["about x"][0], n["about y"][0], n["about x"][1], n["about y"][1]]]
    assert f == pytest.approx(published, rel=.025)


def test_mirror_tilts_and_lifts(pdk):
    M, p = devices.PiezoMirror(), meinel(pdk)
    z, x, y = M.tilt(p, {"A1": 1., "A3": -1.})
    assert abs(z) < 1e-9
    # one actuator alone, as measured in the paper: 10.6 nm/V at the edge next to it, 12 in its simulation
    z, x, _ = M.tilt(p, {"A1": 1.})
    assert 1e3*abs(z - 350*x) == pytest.approx(10.6, rel=.15)
    z, x, y = M.tilt(p, dict.fromkeys(M.electrodes, 1.))
    assert abs(z) > .01 and np.hypot(x, y) < 1e-9


def test_mirror_mesh_and_electrodes(pdk):
    M = devices.PiezoMirror(steps=100.)
    m = M.piezo(meinel(pdk), h=300.)
    assert set(m.electrodes) == {"silicon", *M.electrodes}
    n = [len(m.electrodes[n]) for n in M.electrodes]
    assert min(n) > 100 and max(n) < 1.1*min(n)                     # the contact pad adds grid lines on one side


def test_actuator_must_fit():
    with pytest.raises(ValueError, match="touch"):
        drc.check(devices.PiezoMirror(actuator=(1500., 233.)).layout, process.load("piezo_soi"))


# -------------------------------------------------------------- beam model
def test_torsion_of_a_silicon_beam_uses_both_shear_moduli():
    """A cranked lever: the crank turns the beam, whose sides are upright."""
    si, w, t, L = materials.get("Si"), 8.5, 18.5, 600.
    mesh = Mesh.from_solid(Solid([Body([rect(L/2, 0, L, w)], 0, t, si, "a")]), h=20, hz=5, refine=2)
    from mems_sim.fem import ElasticModel
    m = ElasticModel(mesh, np.nonzero(mesh.points[:, 0] < 1e-6)[0])
    end = mesh.points[:, 0] > L - 1e-6
    f = np.zeros((m.n_nodes, 3))
    top, low = (np.nonzero(end & (np.abs(mesh.points[:, 2] - q) < 1e-6))[0] for q in (t, 0))
    f[top, 1], f[low, 1] = -1/len(top), 1/len(low)                  # moment t about x
    u = m.static(load=f.ravel())
    turn = (u[low, 1].mean() - u[top, 1].mean())/t
    F = Frame(t, si)
    F.beam([(0, 0), (L, 0)], w)
    F.fix(0, 0)
    fast = F.static(forces={(L, 0): [0, 0, 0, t, 0, 0]}, rotations=True)[F.node(L, 0), 3]
    assert fast == pytest.approx(turn, rel=.04)
