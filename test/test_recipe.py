"""Recipes: devices from named parts."""

import json

import numpy as np
import pytest
import yaml

from mems_sim import devices, electrostatics as es, materials, process, recipe
from mems_sim.recipe import Recipe, RecipeError, evaluate
from mems_sim.units import EPS0

NAMES = ("shuttle", "accelerometer", "gyro", "pressure_sensor", "mirror", "piezo_mirror", "suspensions")


def shuttle():
    """The file recipe_shuttle.yaml, written in Python."""
    r = Recipe("shuttle", L=150, w=2)
    r.plate("mass", size=[100, 100], hole=4)
    r.path("arm", at=["mass.top", "mass.bottom"], shift=[-44, 44], route=["L", "outward", 12, "back", "L - 20"],
           width="w", cross_width="3*w")
    r.anchor("foot", at="arm.end")
    r.comb("drive", at="mass.right", fingers=8)
    r.comb("sense", at="mass.left", fingers=8)
    r.shield("ground", size=[110, 168])
    r.pad("Mass", at=[0, -270], to="ground.contact")
    r.pad("Drive", at=[190, 0], to="drive.contact")
    r.pad("Sense", at=[-190, 0], to="sense.contact")
    return r


@pytest.mark.parametrize("name", NAMES)
def test_finished_recipes_are_sound(name):
    r = recipe.load(name)
    for q in r.topologies():
        assert q.problems() == []
    assert Recipe.from_yaml(r.to_yaml()).to_dict() == r.to_dict()


@pytest.mark.parametrize("name", NAMES)
def test_schema_accepts_the_files(name):
    """jsonschema is the foreign tool for this format."""
    jsonschema = pytest.importorskip("jsonschema")
    data = yaml.safe_load(recipe.load(name).to_yaml())
    jsonschema.validate(data, recipe.schema())
    data["steps"][0]["colour"] = "red"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(data, recipe.schema())


def test_python_and_yaml_are_the_same():
    a, b = shuttle(), recipe.load("shuttle")
    assert a.to_dict() == b.to_dict()
    assert a.report()["modes"] == b.report()["modes"]


def test_shuttle_against_beam_theory():
    r = shuttle()
    pdk = process.load("surface_poly")
    f = pdk.film("poly1")
    E = materials.get("polySi").E
    k = 4*12*E*f.thickness*2**3/12/(150**3 + 130**3)
    assert r.frame(pdk).stiffness("x") == pytest.approx(k, rel=.03)


def test_same_as_the_built_in_accelerometer():
    pdk = process.load("surface_poly")
    r = recipe.load("accelerometer")
    d = devices.Accelerometer(gap=2, cells=42, test_cells=0, plate=(54, r.values["H"]))
    a, b = r.rom(pdk, "y"), d.rom(pdk)
    assert a.frequency == pytest.approx(b.frequency, rel=1e-3)
    assert a.capacitance("sense_plus") == pytest.approx(b.capacitance("upper"), rel=1e-3)


def test_same_as_the_built_in_pressure_sensor():
    r = recipe.load("pressure_sensor").changed(side=1000)
    assert r.output(.1) == pytest.approx(devices.PressureSensor().output(r.pdk, .1), rel=.01)


def test_formulas_can_only_calculate():
    assert evaluate("2*a + max(a, 1)", {"a": 3}) == 9
    for bad in ("__import__('os')", "a.real", "open('x')", "[1, 2]", "2**10**10"):
        with pytest.raises(RecipeError):
            evaluate(bad, {"a": 1})


def test_mistakes_are_named():
    r = shuttle()
    with pytest.raises(RecipeError, match="did you mean 'right'"):
        r.comb("extra", at="mass.rigth", fingers=8)
    with pytest.raises(RecipeError, match="does not fit"):
        r.comb("extra", at="mass.top", fingers=40)
    loose = Recipe("loose", L=100).plate("mass", size=(50, 50), hole=4).path("arm", at="mass.top", route=["L"])
    assert "float away" in loose.problems()[0]
    r.pad("wrong", at=(0, -260), to=["drive.contact", "sense.contact"], via=[(0, -215)])
    assert any("short circuit" in p for p in r.problems())
    with pytest.raises(RecipeError):
        Recipe.from_yaml("name: a\nname: b\nsteps: []")


def test_changed_keeps_the_original():
    r = shuttle()
    q = r.changed(L=200)
    assert (r.values["L"], q.values["L"]) == (150, 200)
    assert q.frame().stiffness("x") < r.frame().stiffness("x")


def test_topologies():
    r = recipe.load("suspensions")
    assert [q.topology["spring"] for q in r.topologies()] == ["straight", "folded", "L_shaped", "flexure"]
    with pytest.raises(RecipeError):
        r.changed(spring="rubber")


def test_gds_is_read_by_klayout(tmp_path):
    db = pytest.importorskip("klayout.db")
    r = recipe.load("gyro")
    path = tmp_path/"gyro.gds"
    r.layout.write(path, r.pdk.layermap)
    lay = db.Layout()
    lay.read(str(path))
    area = sum(db.Region(lay.top_cell().begin_shapes_rec(i)).merged().area()
               for i in lay.layer_indexes() if lay.get_info(i).layer == r.pdk.layermap["POLY1"][0])*lay.dbu**2
    from mems_sim.layout import area as of
    assert area == pytest.approx(of(r.layout["POLY1"]), rel=1e-6)


def test_command_line(tmp_path, capsys):
    path = tmp_path/"s.yaml"
    shuttle().save(path)
    assert recipe.main([str(path), "--set", "L=200", "--gds", str(tmp_path/"s.gds")]) == 0
    report = yaml.safe_load(capsys.readouterr().out)
    assert report["parameters"]["L"] == 200 and report["problems"] == [] and (tmp_path/"s.gds").stat().st_size
    path.write_text("name: s\nsteps:\n  - plate: m\n    size: [50, 50]\n")
    assert recipe.main([str(path)]) == 1
    capsys.readouterr()
    assert recipe.main(["--schema", "--json"]) == 0
    assert "steps" in json.loads(capsys.readouterr().out)["properties"]


# ------------------------------------------------------------ mirrors
def test_tilting_plate_against_the_integral():
    c = es.tilting_plate(100, 3, 58, 2.0, 60)
    th = .012
    assert c.C(60*th) == pytest.approx(EPS0*100/th*np.log((2 - 3*th)/(2 - 58*th)), rel=1e-6)
    h = 1e-4
    assert c.dC(.5) == pytest.approx((c.C(.5 + h) - c.C(.5 - h))/2/h, rel=1e-6)


def test_mirror_chooses_finite_elements_and_tilts():
    r = recipe.load("mirror")
    assert r.mechanics == "finite elements" and recipe.load("gyro").mechanics == "beams"
    model = r.model()
    modes = model.modes(4)
    assert r.mode_names(model, modes)[:2] == ["about y", "along z"]
    rom = r.rom(axis="about y", modes=(model, modes))
    # one coordinate against height and two tilts, which also lets the plate sink
    assert rom.equilibrium(left=6)/60 == pytest.approx(-r.pose(model=model, left=6)[2], rel=.04)
    full = r.pull_in("left", model=model)
    assert .85 < full/rom.pull_in("left") < 1


def test_torsion_bars_keep_the_mirror_down():
    """What DE 10 2018 215 528 A1 claims: the bars lift the up-and-down mode above the tilt."""
    r = recipe.load("piezo_mirror")
    found = {}
    for q in r.topologies():
        F = q.frame(n=2)
        m = F.modes(4)
        names = q.mode_names(F, m)
        found[tuple(q.topology.values())] = m.frequency[names.index("along z")]/m.frequency[names.index("about x")]
    assert min(found["bars", "four"], found["bars", "two"]) > 1.5
    assert max(found["none", "four"], found["none", "two"]) < 1


def test_meander_turns_as_by_hand():
    """Without bars and with springs at one side the angles of the limbs add up."""
    r = recipe.load("piezo_mirror").changed(torsion="none", springs="two")
    F, p = r.frame(n=1), r.values
    stiffer, _, moment = r._coating(r.pdk, p["b"])
    E = materials.get("Si").youngs_modulus((0, 1, 0))
    length = p["L"] - p["gap"] + (p["n"] - 1)*(p["L"] - p["gap"] - p["link"])
    by_hand = moment*length/(E*p["b"]*p["t"]**3/12*stiffer)
    tilt = r.plate_motion(F, F.static(forces=r.drive(1.0)))[3]
    assert abs(tilt) == pytest.approx(abs(by_hand), rel=.01)


# ------------------------------------------------------------ electrical side
def test_circuits_know_the_electrodes():
    c = recipe.load("accelerometer").circuit()
    assert set(c.moving) >= {"plus_left_i", "minus_right_i"} and c.mass.startswith("mass")
    b = recipe.load("pressure_sensor").circuit(fringe=False)
    assert [r for *_, r in b.resistors[:4]] == pytest.approx([2500]*4, rel=.05)
