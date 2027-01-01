"""Transducers, fields, gas films and noise."""

import numpy as np
import pytest

from mems_sim import damping, electrostatics as es
from mems_sim.units import EPS0, G, MU_AIR, P_ATM


@pytest.mark.parametrize("c", [es.ParallelPlate(1e4, 2, 1, .1, 1.1), es.ParallelPlate(1e4, 2, -1),
                               es.CombDrive(20, 2, 2, 10, -1, .01, 1.5),
                               es.ParallelPlate(1e3, 2) + es.CombDrive(5, 2, 2, 10)])
def test_derivatives(c):
    h = 1e-4
    for x in (-.5, 0, .6):
        assert c.dC(x) == pytest.approx((c.C(x + h) - c.C(x - h))/(2*h), rel=1e-6)
        assert c.d2C(x) == pytest.approx((c.dC(x + h) - c.dC(x - h))/(2*h), rel=1e-6, abs=1e-12)


def test_pull_in_of_a_plate():
    k, A, g = 1.5, 1e4, 2.0
    V, x = es.pull_in(k, es.ParallelPlate(A, g))
    assert V == pytest.approx(np.sqrt(8*k*g**3/(27*EPS0*A)), rel=1e-6)
    assert x == pytest.approx(g/3, rel=1e-4)
    assert np.isnan(es.equilibrium(k, es.ParallelPlate(A, g), 1.01*V))
    x = es.equilibrium(k, es.ParallelPlate(A, g), .9*V)
    assert k*x == pytest.approx(es.ParallelPlate(A, g).force(.9*V, x))


def test_comb_has_no_pull_in():
    c = es.CombDrive(20, 2, 2, 10)
    assert es.pull_in(1, c)[0] == np.inf
    assert es.equilibrium(1, c, 30) == pytest.approx(20*EPS0*2/2*900)


def test_field_between_plates():
    s = es.CrossSection({"a": [(0, 2, 50, 4)]}, (0, 0, 50, 4))
    assert s.capacitance("a") == pytest.approx(EPS0*25, rel=1e-9)
    s = es.CrossSection({"a": [(0, 2, 50, 4)]}, (0, 0, 50, 4), dielectrics=[(0, 0, 50, 1, 4.0)])
    assert s.capacitance("a") == pytest.approx(EPS0*50/(1 + 1/4), rel=1e-9)


def test_strip_with_fringing():
    """Field solution against the fit of Sakurai and Tamaru (6 % accuracy)."""
    s = es.CrossSection({"a": [(-5, 2, 5, 4)]}, (-80, 0, 80, 80))
    assert s.capacitance("a") == pytest.approx(es.strip_capacitance(10, 2, 2), rel=.06)


def test_capacitance_matrix():
    s = es.CrossSection({"a": [(-6, 2, -1, 4)], "b": [(1, 2, 6, 4)]}, (-30, 0, 30, 30))
    C = s.capacitance_matrix()
    assert C == pytest.approx(C.T) and C[0, 1] < 0 and C[0, 0] == pytest.approx(C[1, 1])
    phi = s.potential(a=2.0, b=1.0)
    assert phi.max() <= 2 + 1e-9 and phi.min() >= -1e-9


def test_comb_factor_limits():
    assert es.comb_factor(3, 50, 1) == pytest.approx(1, abs=.05)        # deep fingers: little fringing
    assert es.comb_factor(2, 2, 2) > 1.5
    assert es.comb_factor(2, 2, 2, 2) < es.comb_factor(2, 2, 2)         # the plane takes field lines


def test_squeeze_film_limits():
    mu = MU_AIR
    eff = damping.effective_viscosity(1.0)
    strip, _ = damping.squeeze_film(5, 2000, 1, edge=False)
    assert strip == pytest.approx(eff*5**3*2000, rel=.005)
    square, _ = damping.squeeze_film(50, 50, 1, edge=False)
    assert square == pytest.approx(.4217*eff*50**4, rel=.005)           # Σ of the square plate
    b, k = damping.squeeze_film(100, 100, 1, 1e11, edge=False)
    assert k == pytest.approx(P_ATM*1e4, rel=.02) and b < 1e-3*square   # the gas is trapped
    assert eff < mu


def test_cutoff_of_the_squeeze_film():
    f = np.array([1e2, 1e9])
    b, k = damping.squeeze_film(100, 100, 2, f)
    assert b[1] < b[0] and k[1] > k[0]


# A. Somà and G. De Pasquale, "Identification of Test Structures for Reduced Order Modeling of the Squeeze Film
# Damping in MEMS", arXiv:0802.3076: polysilicon plates 15 µm thick, 1.6 µm above the substrate, in air.
# length, width, hole, space between holes [µm], measured damping [N s/m]
SOMA = {"A": (372.4, 66.4, 5.0, 5.2, 4.738e-5), "B": (363.9, 63.9, 6.1, 3.9, 1.946e-5),
        "C": (373.8, 64.8, 7.3, 3.0, 9.863e-6), "D": (369.5, 63.5, 7.9, 2.3, 7.609e-6),
        "E": (363.8, 123.8, 6.2, 3.8, 3.822e-5), "F": (363.8, 243.8, 6.2, 3.8, 6.744e-5)}


@pytest.mark.parametrize("name", SOMA)
def test_perforated_plates_against_measurement(name):
    a, b, hole, space, measured = SOMA[name]
    assert damping.perforated_plate(a*b, 1.6, hole, hole + space, 15) == pytest.approx(measured, rel=.25)


def test_slide_film_and_noise():
    assert damping.slide_film(1e4, 100) == pytest.approx(MU_AIR*100, rel=.01)
    # 1 µg, Q = 10 at 10 kHz: a = sqrt(4 kT ω0/(m Q)) in SI
    m, w = 1e-9, 2*np.pi*1e4
    b = m*w/10
    si = np.sqrt(4*1.380649e-23*300*w/(m*10))/(G*1e-6)
    assert damping.brownian_acceleration(m, b) == pytest.approx(si)
    assert damping.quality_factor(m, b, m*w**2) == pytest.approx(10)
