"""Large deflection, electrostatics and contact."""

import numpy as np
import pytest

from mems_sim import devices, drc, materials, process
from mems_sim.fem import ElasticModel
from mems_sim.geometry import Body, Solid
from mems_sim.layout import rect
from mems_sim.mesh import Mesh
from mems_sim.nonlinear import (Electrode, NoConvergence, Nonlinear, Wall, adhesion_energy, beam_pull_in, clamped_cubic,
                                fit_spring, snap_forces, stiction_length)

E = 169e3


def beam(L, w, t, h, ends=1, z=0.0, nu=0.0, stress=0.0, **options):
    film = materials.get("polySi").replace(E=E, nu=nu)
    m = Mesh.from_solid(Solid([Body([rect(L/2, 0, L, w)], z, z + t, film, "poly1", stress)]), h=h)
    x = m.points[:, 0]
    m.fixed = np.nonzero((x < 1e-6) | ((x > L - 1e-6) & (ends == 2)))[0]
    return ElasticModel(m, **options)


def point_load(model, x):
    at = np.abs(model.nodes[:, 0] - x) < 1e-6
    f = np.zeros_like(model.nodes)
    f[at, 2] = -1/at.sum()
    return f.ravel(), at


@pytest.fixture(scope="module")
def cantilever():
    return Nonlinear(beam(200.0, 10.0, 2.0, 10.0))


def test_elastica(cantilever):
    # K. E. Bisshopp, D. C. Drucker, Q. Appl. Math. 3, 272 (1945): deflection of the tip for F L²/EI
    f, tip = point_load(cantilever.model, 200.0)
    for a, w in ((1, .3017), (5, .7138)):
        s = cantilever.static(load=a*E*10*8/12/200**2*f, steps=5)
        assert -s.u[tip, 2].mean()/200 == pytest.approx(w, rel=.006)
        assert s.stable


def test_small_load_is_linear(cantilever):
    s = cantilever.static(acceleration=(0, 0, -50), steps=1)
    assert np.allclose(s.u, cantilever.model.static((0, 0, -50)), atol=2e-3*np.abs(s.u).max())


def test_beam_held_at_both_ends():
    model = Nonlinear(beam(300.0, 10.0, 2.0, 12.5, 2))
    c = model.point("z", lambda x: np.abs(x[:, 0] - 150) < 1e-6)
    x = np.array([.05, .5, 1.0, 1.5, 2.0])
    p = model.path(c, x, c)
    k, k3 = fit_spring(x, p.factor)
    hand = clamped_cubic(300.0, 10.0, 2.0, E)
    assert k == pytest.approx(192*E*10*8/12/300**3, rel=.01)
    assert k3 == pytest.approx(hand[1], rel=.12)
    # the spring that the modes see is the slope of the force
    f0 = model.modes(model.static(steps=1), 1).frequency[0]
    assert f0 == pytest.approx(model.model.modes(1).frequency[0], rel=1e-4)
    stiff = model.modes(p.states[-1], 1).frequency[0]
    assert stiff > 1.3*f0


@pytest.mark.parametrize("L, stress, published", [(250, 0, 40.1), (250, 100, 57.6), (350, -25, 13.7)])
def test_pull_in_of_fixed_beams(L, stress, published):
    # three-dimensional results in Micromachines 1, 68 (2010), table 2, after Osterberg and Senturia
    model = Nonlinear(beam(L, 50.0, 3.0, L/16, 2, z=1.0, nu=.06, stress=stress))
    gate = Electrode(model.model, 0.0)
    c = np.zeros(3*model.model.n_nodes)
    c[gate.dofs] = gate.area/gate.area.sum()
    p = model.path(c, -np.linspace(.05, .35, 7), gate)
    assert np.sqrt(p.snap()[0]) == pytest.approx(published, rel=.02)
    assert beam_pull_in(L, 50, 3, 1, E, .06, stress) == pytest.approx(published, rel=.02)
    assert gate.capacitance() == pytest.approx(8.854e-6*L*50/1.0, rel=1e-3)
    assert p.states[0].stable and not p.states[-1].stable


def test_beam_on_a_stop(cantilever):
    L, EI, g = 200.0, E*10*8/12, .5
    f, at = point_load(cantilever.model, L/2)
    stop = Wall("z", -g, where=lambda x: x[:, 0] > L - 1e-6)
    for F in (.3, 3.0, 6.0):
        s = cantilever.static(load=F*f, walls=[stop], steps=1)
        R = max(5/16*F - 3*EI*g/L**3, 0)
        assert s.reaction[:, 2].sum() == pytest.approx(R, rel=.02, abs=1e-9)
        assert -s.u[at, 2].mean() == pytest.approx(F*L**3/24/EI - R*5*L**3/48/EI, rel=.01)
        assert len(s.touching) == (0 if R == 0 else 3)


def test_beam_lies_down():
    model = Nonlinear(beam(400.0, 10.0, 2.0, 8.0))
    load = model.model.pressure_load(.03, lambda x, n: n[:, 2] > .9)
    s = model.static(load=load, walls=[Wall("z", -2.0)], steps=3)
    x = model.model.nodes[s.touching, 0]
    assert x.min() == pytest.approx((72*E*10*8/12*2/.3)**.25, abs=8)
    assert x.max() == pytest.approx(400)                                  # the free end does not stand up
    assert (s.reaction[:, 2] >= 0).all()
    low = model.model.nodes[:, 2] < 1e-6
    assert s.u[low, 2].min() > -2 - 1e-6


def test_stiction():
    # de Boer and Michalske 1999: 172.4 µm free length, 2.3 µm thick, 1.8 µm gap, 11.6 mJ/m²
    assert 1e3*adhesion_energy(172.4, 2.3, 1.8, 170e3) == pytest.approx(11.6, rel=.03)
    # Tas et al. 1996: 310 µm and 880 µm
    assert stiction_length(10, 4, 150e3, .1) == pytest.approx(310, rel=.02)
    assert stiction_length(10, 4, 150e3, .1, ends="fixed") == pytest.approx(880, rel=.02)
    # the energy of a beam that is glued down beyond s
    U = []
    for s in (96.0, 104.0):
        m = Mesh.from_solid(Solid([Body([rect(.625*s, 0, 1.25*s, 20)], 0, 2.3, materials.get("polySi").replace(E=170e3, nu=0.0), "poly1")]),
                            h=lambda x, axis, s=s: s/24 if axis == 0 else 10.0)
        m.fixed = np.nonzero(m.points[:, 0] < 1e-6)[0]
        q = Nonlinear(ElasticModel(m)).static(walls=[Wall("z", -1.8, where=lambda x, s=s: x[:, 0] > s - 1e-6, stuck=lambda x: x[:, 0] > 0)], steps=1)
        U.append(.5*(q.reaction*q.u).sum())
    assert (U[0] - U[1])/8/20 == pytest.approx(adhesion_energy(100.0, 2.3, 1.8, 170e3), rel=.06)


def test_snap_is_reported():
    m = beam(300.0, 10.0, 2.0, 15.0, 2).mesh.bent(lambda p: p + np.c_[0*p[:, 0], 0*p[:, 0], 5*(1 - np.cos(2*np.pi*p[:, 0]/300))])
    m.fixed = np.nonzero((m.points[:, 0] < 1e-6) | (m.points[:, 0] > 300 - 1e-6))[0]
    model = Nonlinear(ElasticModel(m))
    c = model.point("z", lambda x: np.abs(x[:, 0] - 150) < 1e-6)
    p = model.path(c, -np.arange(1, 20, 1.5), -c)
    assert p.factor[-3] < p.factor.max()
    f, _ = point_load(model.model, 150.0)
    below = model.static(load=.9*p.factor.max()*f, steps=4)
    above = model.static(load=1.1*p.factor.max()*f, steps=4)              # lands on the other side
    assert below.u[:, 2].min() > -5 and above.u[:, 2].min() < -15


def test_mirror_gives_the_whole():
    whole = beam(100.0, 10.0, 2.0, 5.0, 2)
    half = Mesh.from_solid(Solid([Body([rect(25, 0, 50, 10)], 0, 2, materials.get("polySi").replace(E=E, nu=0.0), "poly1")]), h=5.0)
    half.fixed = np.nonzero(half.points[:, 0] < 1e-6)[0]
    part = ElasticModel(half, mirror={"x": 50.0})
    assert part.modes(1).frequency[0] == pytest.approx(whole.modes(1).frequency[0], rel=1e-6)
    with pytest.raises(ValueError):
        ElasticModel(half, mirror={"x": 21.3})


def test_bent_mesh_keeps_its_volume():
    m = Mesh.from_solid(Solid([Body([rect(0, 0, 100, 10)], 0, 2, materials.get("polySi"), "poly1")]), h=10.0)
    b = m.bent(lambda p: p + np.c_[0*p[:, 0], .002*p[:, 0]**2, 0*p[:, 0]])
    assert b.volumes.sum() == pytest.approx(2000, rel=1e-9)
    assert m.points[:, 1].max() == 5.0                                    # the first mesh is not changed


def test_hopeless_load_is_reported(cantilever):
    with pytest.raises(NoConvergence):
        cantilever.static(load=1e9*point_load(cantilever.model, 200.0)[0], steps=1)


# ---------------------------------------------------------------- devices
def test_bistable_beam():
    # J. Qiu et al., J. Microelectromech. Syst. 13, 137 (2004): 740 and 370 EIh/L³ for one beam
    pdk = process.load("soi").changed(film="device", thickness=490.0)
    d = devices.BistableBeam()
    way = np.array([5, 8, 10, 12, 40, 80, 105, 110, 113, 117, 119.0])
    _, p = d.push(pdk, way)
    top, hold = d.forces(pdk)
    assert top == pytest.approx(2*snap_forces(3000, 490, 6, 60, 168.9e3)[0], rel=.01)
    assert p.factor[:4].max() == pytest.approx(top, rel=.05)
    assert -p.factor.min() == pytest.approx(hold, rel=.15)
    assert p.factor[-1] > 0 and p.states[-1].stable                       # the second position holds
    low = devices.BistableBeam(rise=9.0).push(pdk, 9*np.array([.1, .4, .8, 1.2, 1.5, 1.8]), imperfection=.02)[1]
    assert low.factor.min() > 0                                           # h/t = 1.5 comes back


def test_switch():
    pdk = process.load("surface_poly")
    d = devices.Switch()
    assert drc.check(d.layout, pdk) == []
    model, gate, p = d.close(pdk, h=12.0, points=12)
    touch = np.array([len(s.touching) > 0 for s in p.states])
    first = int(touch.argmax())
    assert 36 < p.voltage[:first].max() < 41                              # between two formulas, see notebook 541 (electrostatic switch)
    film = pdk.film("poly1")
    si = materials.get("polySi")
    assert p.voltage[:first].max() > beam_pull_in(300, 30, film.thickness, 2.0, si.E, si.nu, film.stress)
    assert p.voltage[first:].max() > 1.7*p.voltage[:first].max()
    assert {"Gate left", "Gate right", "Contact", "Beam"} <= set(d.layout.contacts)
