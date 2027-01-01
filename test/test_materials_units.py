"""Units and material data."""

import numpy as np
import pytest

from mems_sim import materials, units


def test_units_fit_together():
    # a 1 m³ block of water-like density: 1000 kg/m³ = 1e-15 kg/µm³
    assert 1000*units.KG_M3*1e18 == pytest.approx(1000)
    # 1 pF at 1 V stores 0.5 pJ; EPS0 in SI: F/m = 1e12 pF/1e6 µm
    assert units.EPS0 == pytest.approx(8.8541878128e-12*1e12/1e6)
    assert units.KB == pytest.approx(1.380649e-23*1e12)
    assert units.P_ATM == pytest.approx(101325*units.PA)


@pytest.mark.parametrize("direction, E", [((1, 0, 0), 169e3), ((1, 1, 0), 130e3)])
def test_silicon_young_modulus(direction, E):
    """169 GPa along <110>, 130 GPa along <100> of a (100) wafer."""
    assert materials.silicon("110").youngs_modulus(direction) == pytest.approx(E, rel=.01)


def test_rotation_keeps_isotropic():
    m = materials.get("polySi")
    assert np.allclose(m.rotated(.4).C, m.C)
    assert m.E == pytest.approx(160e3) and m.nu == pytest.approx(.22)
    assert m.biaxial_modulus == pytest.approx(160e3/.78)


def test_rotation_there_and_back():
    m = materials.silicon("100")
    assert np.allclose(m.rotated(.3).rotated(-.3).C, m.C)
    assert np.allclose(m.rotated(np.pi/2).C, m.C)


def test_every_material_has_a_source():
    for n in materials.names():
        m = materials.get(n)
        assert len(m.source) > 20 and m.rho > 0
        assert np.linalg.eigvalsh(m.C).min() > 0


def test_unknown_material():
    with pytest.raises(KeyError, match="unknown material"):
        materials.get("unobtainium")


def test_replace():
    m = materials.get("polySi").replace(E=150e3)
    assert m.E == pytest.approx(150e3) and m.nu == pytest.approx(.22)
    assert m.scaled(1.1).E == pytest.approx(165e3)


def test_copper_and_titanium():
    cu, ti = materials.get("Cu"), materials.get("Ti")
    assert not cu.strength.brittle and ti.strength is None             # only a tensile strength is known for titanium
    # speed of sound in a thin rod, handbook values of the bulk metals: 3.8 and 5.1 km/s
    assert np.sqrt(cu.E/cu.rho)*1e-9 == pytest.approx(3.75, rel=.05)
    assert np.sqrt(ti.E/ti.rho)*1e-9 == pytest.approx(5.08, rel=.05)
