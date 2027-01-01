"""Finite elements against beam theory, and against CalculiX."""

from dataclasses import replace

import numpy as np
import pytest

from mems_sim import calculix, materials
from mems_sim.fem import ElasticModel, von_mises
from mems_sim.geometry import extrude
from mems_sim.layout import Layout, rect
from mems_sim.mesh import Mesh
from mems_sim.units import G

L, W, T = 100.0, 2.0, 2.0
POLY = materials.get("polySi")


def beam(stress=0.0, both=True, w=W, t=T, length=L, mesh=Mesh.from_solid, **options):
    """A beam between posts; the parts on the posts are as long as the beam is thick."""
    posts = [rect(-length/2 - 5, 0, 10, w + 2)] + ([rect(length/2 + 5, 0, 10, w + 2)] if both else [])
    x1 = length/2 + (10 if both else 0)
    lay = Layout({"P": [rect((x1 - length/2 - 10)/2, 0, x1 + length/2 + 10, w)], "ANCHOR": posts})
    return mesh(extrude(lay, "P", t, stress=stress), **options)


def rigid(mesh):
    """Model with ideal clamps at x = ±L/2 instead of the compliant anchors."""
    return ElasticModel(mesh, fixed=np.abs(mesh.points[:, 0]) >= L/2 - 1e-6)


def test_clamped_beam_frequency():
    f = rigid(beam(h=5)).modes(2).frequency
    exact = 22.3733/(2*np.pi)*np.sqrt(POLY.E*T**2/12/POLY.rho)/L**2
    assert f == pytest.approx(exact, rel=.01)


def test_cantilever_deflection_and_stress():
    m = ElasticModel(beam(both=False, h=10), fixed=beam(both=False, h=10).points[:, 0] <= -L/2 + 1e-6)
    u = m.static([0, 0, 1000])
    q, I = POLY.rho*W*T*1000*G, W*T**3/12
    assert u[:, 2].max() == pytest.approx(q*L**4/(8*POLY.E*I), rel=.02)
    s = m.stress(u)
    x = m.mesh.points
    top = np.abs(x[:, 2] - 4) < 1e-6
    x0 = x[np.argmin(np.abs(x[:, 0])), 0]  # the mesh plane closest to the middle
    at = top & (np.abs(x[:, 0] - x0) < 1e-6)
    assert s[at, 0].mean() == pytest.approx(-q*(L/2 - x0)**2/2*(T/2)/I, rel=.02)


def test_gmsh_and_bricks_agree():
    pytest.importorskip("gmsh", exc_type=(ImportError, OSError))
    a = ElasticModel(beam(h=5)).modes(2).frequency
    b = ElasticModel(beam(h=2.5, mesh=Mesh.from_gmsh)).modes(2).frequency
    assert a == pytest.approx(b, rel=.01)


def test_film_stress_in_a_clamped_and_a_free_beam():
    """A clamped narrow beam keeps (1 - ν)σ along its axis, a free one nothing."""
    m = ElasticModel(beam(stress=50, h=10))
    _, s = m.residual_state()
    mid = np.abs(m.mesh.points[:, 0]) < 15
    assert s[mid, 0].mean() == pytest.approx(50*(1 - POLY.nu), rel=.01)
    assert np.abs(s[mid, 1]).max() < 2
    m = ElasticModel(beam(stress=50, both=False, h=10))
    _, s = m.residual_state()
    assert np.abs(s[np.abs(m.mesh.points[:, 0]) < 15]).max() < .5


@pytest.mark.parametrize("stress", [-15, 40])
def test_frequency_of_a_stressed_beam(stress):
    m = rigid(beam(stress=stress, h=5))
    f0, f1 = m.modes(1, prestress=False).frequency[0], m.modes(1).frequency[0]
    # Rayleigh quotient of the clamped beam: f² = f0² (1 + 0.0246 N L²/(EI))
    N = stress*(1 - POLY.nu)*W*T
    assert (f1/f0)**2 == pytest.approx(1 + .0246*N*L**2/(POLY.E*W*T**3/12), rel=5e-3)


def test_euler_buckling():
    factor, _ = rigid(beam(stress=-10, h=5)).buckling(1)
    euler = np.pi**2*POLY.E*T**2/(3*L**2)
    assert factor[0]*10*(1 - POLY.nu) == pytest.approx(euler, rel=.01)
    f = rigid(beam(stress=-10*factor[0]*1.05, h=5)).modes(1).frequency[0]
    assert f < 0


def test_tension_does_not_buckle():
    assert ElasticModel(beam(stress=10, h=10)).buckling(1)[0][0] > 1e3     # only dimples next to the anchors


def test_stress_gradient_bends_a_cantilever():
    mesh = beam(both=False, h=10)
    mesh.bodies = [replace(b, gradient=10.0) for b in mesh.bodies]
    u = ElasticModel(mesh).static(residual=True)
    R = POLY.biaxial_modulus/10
    tip = np.abs(mesh.points[:, 0] - L/2) < 1e-6
    assert u[:len(tip)][tip, 2].mean() == pytest.approx(L**2/(2*R), rel=.03)


def test_pressure_on_a_square_membrane():
    """Clamped square plate: w = 0.00126 p a⁴/D."""
    a, t = 200.0, 4.0
    frame = [rect(0, s*(a/2 + 10), a + 40, 20) for s in (-1, 1)] + [rect(s*(a/2 + 10), 0, 20, a) for s in (-1, 1)]
    m = ElasticModel(Mesh.from_solid(extrude(Layout({"P": [rect(0, 0, a + 40, a + 40)], "ANCHOR": frame}), "P", t),
                                     h=20))
    f = m.pressure_load(.01, lambda x, n: (n[:, 2] > .9) & (np.abs(x[:, :2]).max(1) < a/2))
    assert f.reshape(-1, 3)[:, 2].sum() == pytest.approx(-.01*a*a)
    w = -m.static(load=f)[:, 2].min()
    assert w == pytest.approx(.00126*.01*a**4/(POLY.E*t**3/12/(1 - POLY.nu**2)), rel=.06)            # the frame gives way a little


def test_mass_and_participation():
    m = ElasticModel(beam(h=10))
    q = m.modes(8)
    assert m.mass == pytest.approx(m.mesh.mass)
    assert .5 < q.effective_mass[:, 2].sum() < 1
    assert q.along("z") in (0, 1)


def test_nothing_holds_it():
    mesh = beam(h=20)
    mesh.fixed = np.zeros(0, int)
    with pytest.raises(ValueError, match="nothing holds"):
        ElasticModel(mesh)


def test_von_mises():
    assert von_mises([3, 0, 0, 0, 0, 0]) == pytest.approx(3)
    assert von_mises([0, 0, 0, 0, 0, 1]) == pytest.approx(np.sqrt(3))
    assert von_mises([5, 5, 5, 0, 0, 0]) == pytest.approx(0)


def test_mesh_files_round_trip(tmp_path):
    pytest.importorskip("meshio")
    mesh = beam(h=10)
    for suffix in (".vtu", ".inp", ".msh"):
        mesh.write(tmp_path/f"m{suffix}", **({"u": mesh.points} if suffix == ".vtu" else {}))
        back = Mesh.read(tmp_path/f"m{suffix}", mesh.bodies, fixed=mesh.fixed)
        assert np.allclose(back.points, mesh.points)
        assert ElasticModel(back).modes(1).frequency == pytest.approx(ElasticModel(mesh).modes(1).frequency)


needs_ccx = pytest.mark.skipif(not calculix.available(), reason="CalculiX is not installed")


@needs_ccx
@pytest.mark.parametrize("stress, material", [(0, "polySi"), (-15, "polySi"), (40, "Si")])
def test_calculix_agrees(stress, material):
    mesh = beam(stress=stress, h=5)
    mesh.bodies = [replace(b, material=materials.get(material)) for b in mesh.bodies]
    assert calculix.modes(mesh, 3) == pytest.approx(ElasticModel(mesh).modes(3).frequency, rel=6e-3)


@needs_ccx
def test_calculix_static():
    mesh = beam(both=False, h=10)
    a = ElasticModel(mesh).static([0, 300, 1000])[:len(mesh.points)]
    assert np.abs(calculix.static(mesh, [0, 300, 1000]) - a).max() < .01*np.abs(a).max()


def test_round_outlines_need_tetrahedra():
    """Steps of bricks are far too soft: warn; with tetrahedra a ring turns tension into buckling of its bar."""
    pytest.importorskip("gmsh", exc_type=(ImportError, OSError))
    from mems_sim import devices
    solid = extrude(devices.guckel_rings([150]).layout, "POLY1", 2.0, anchor="ANCHOR1", stress=10.0)
    with pytest.warns(UserWarning, match="from_gmsh"):
        Mesh.from_solid(solid)
    model = ElasticModel(Mesh.from_gmsh(solid, h=10))
    _, s = model.residual_state()
    bar = np.hypot(*(model.mesh.points[:, :2] - model.mesh.points[:, :2].mean(0)).T) < 15
    assert s[bar, 1].mean() < 0
    euler = -devices.buckling_stress(270, 2.0)                  # if the ring passed on all of the tension
    assert euler < 10*model.buckling(1)[0][0] < 3*euler
