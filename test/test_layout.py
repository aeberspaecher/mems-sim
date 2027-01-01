"""Layouts, polygon operations and mask files."""

import numpy as np
import pytest

from mems_sim import devices, process
from mems_sim.layout import Layout, Port, area, boolean, disk, inside, offset, rect

MAP = {"A": (1, 0), "B": (2, 5)}


def test_boolean_and_area():
    a, b = [rect(0, 0, 10, 10)], [rect(0, 0, 4, 4)]
    ring = boolean(a, b, "not")
    assert area(ring) == pytest.approx(84)
    assert list(inside([(0, 0), (4, 4), (9, 9)], ring)) == [False, True, False]
    assert area(a + a) == pytest.approx(100)


def test_offset_of_a_ring_moves_both_edges():
    ring = boolean([rect(0, 0, 10, 10)], [rect(0, 0, 4, 4)], "not")
    assert area(offset(ring, .5)) == pytest.approx(11**2 - 3**2, rel=1e-4)
    assert area(offset(ring, -.5)) == pytest.approx(9**2 - 5**2, rel=1e-4)


def test_disk():
    assert area(disk(0, 0, 10, n=256)) == pytest.approx(np.pi*100, rel=1e-3)
    assert area(disk(0, 0, 10, 5, n=256)) == pytest.approx(np.pi*75, rel=1e-3)


def test_transform_order_and_ports():
    L = Layout({"A": [rect(2, 0, 2, 1)]}, {"p": Port(3, 0, 0)})
    q = L.transformed(10, 0, np.pi/2)
    assert q.bbox == pytest.approx((9.5, 1, 10.5, 3))
    assert q.ports["p"].xy == pytest.approx([10, 3]) and q.ports["p"].angle == pytest.approx(np.pi/2)
    m = L.transformed(mirror_x=True)
    assert m.bbox == pytest.approx((-3, -.5, -1, .5)) and m.ports["p"].x == -3


@pytest.mark.parametrize("suffix", [".gds", ".oas"])
def test_round_trip(tmp_path, suffix):
    L = Layout({"A": boolean([rect(0, 0, 10, 10)], [rect(0, 0, 4, 4)], "not"), "B": [rect(.123, 0, 1, 2)]})
    f = L.write(tmp_path/f"x{suffix}", MAP)
    back = Layout.read(f, MAP)
    assert set(back.layers) == {"A", "B"}
    for k in "AB":
        assert area(boolean(L[k], back[k], "xor")) < 1e-2


def test_missing_layer_number(tmp_path):
    with pytest.raises(KeyError, match="no layer number for C"):
        Layout({"C": [rect(0, 0, 1, 1)]}).write(tmp_path/"x.gds", MAP)


@pytest.mark.parametrize("suffix", [".gds", ".oas"])
def test_klayout_reads_the_same_shapes(tmp_path, suffix):
    """A device goes through a file into KLayout without a change."""
    db = pytest.importorskip("klayout.db")
    pdk = process.load("surface_poly")
    L = devices.FoldedBeamResonator(plate=(100, 90), fingers=8).layout
    f = L.write(tmp_path/f"res{suffix}", pdk.layermap)
    k = db.Layout()
    k.read(str(f))
    assert k.dbu == pytest.approx(.001)
    for name, v in L.layers.items():
        region = db.Region(k.top_cell().begin_shapes_rec(k.find_layer(*pdk.layermap[name])))
        region.merge()
        assert region.area()*k.dbu**2 == pytest.approx(area(v), rel=1e-4)
        assert region.bbox().width()*k.dbu == pytest.approx(np.ptp(np.concatenate(v)[:, 0]), abs=2e-3)
