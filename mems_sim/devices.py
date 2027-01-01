"""Complete devices built from `elements`.

Every device is a dataclass of its design parameters. It knows its
`element` (layout and beam model) and takes a `process.Process` for
everything else::

    res = FoldedBeamResonator(length=150, width=2)
    pdk = process.load("surface_poly")
    res.layout.write("resonator.gds", pdk.layermap)     # the mask
    res.frame(pdk).modes()                              # milliseconds
    res.fem(pdk).modes()                                # the check in 3D

- `FoldedBeamResonator`: laterally driven resonator on folded flexures,
- `Accelerometer`: differential capacitive sensor with gap-closing combs in
  the style of US 5,345,824 and the ADXL50,
- `cantilevers()`, `bridges()`, `guckel_rings()`, `pointers()`: arrays of
  test structures for residual stress, with the formulas to read them.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from . import damping, elements as el, electrostatics as es
from .fem import ElasticModel
from .layout import Layout, area as polygon_area, rect
from .mesh import Mesh
from .rom import ReducedModel


class Device:
    """What all devices share. Subclasses define `_element()`."""

    film = "poly1"          #: structural film
    mask = "POLY1"          #: its mask
    keep = (0.0, 0.0)       #: a point on the moving part

    def _element(self):
        raise NotImplementedError

    @cached_property
    def element(self):
        """Layout and mechanics."""
        return self._element()

    @property
    def layout(self):
        """The mask layout."""
        return self.element.layout

    def solid(self, process):
        """The built structure.

        Parameters
        ----------
        process : Process
            The process.

        Returns
        -------
        solid : Solid
            All films.
        """
        return process.build(self.layout)

    def mesh(self, process, h=20.0, **options):
        """Finite element mesh of the moving part.

        Parameters
        ----------
        process : Process
            The process.
        h : float
            Largest element in the plane [µm].
        **options
            Further arguments of `Mesh.from_solid()`.

        Returns
        -------
        mesh : Mesh
            The mesh.
        """
        return Mesh.from_solid(self.solid(process).select(self.film) + self._supports(process), self.film, h=h,
                               keep=self.keep, **options)

    def _supports(self, process):
        """Films below, cut down to what the structure stands on."""
        solid = self.solid(process)
        return solid.without(self.film, *process.films[process.films.index(self.film) + 1:])

    def fem(self, process, h=20.0, **options):
        """Three-dimensional finite element model.

        Parameters
        ----------
        process : Process
            The process.
        h : float
            Largest element in the plane [µm].
        **options
            Further arguments of `Mesh.from_solid()`.

        Returns
        -------
        model : ElasticModel
            The model.
        """
        return ElasticModel(self.mesh(process, h, **options))

    def frame(self, process, **options):
        """Fast beam model.

        Parameters
        ----------
        process : Process
            Gives thickness, material, residual stress and line width loss.
        **options
            Further arguments of `elements.Element.frame()`.

        Returns
        -------
        frame : Frame
            The model.
        """
        f = process.film(self.film)
        return self.element.frame(f.thickness, f.material, f.stress, process.etch_of(self.mask).loss, **options)


@dataclass
class FoldedBeamResonator(Device):
    """Plate on folded flexures that moves along x, with two comb drives.

    Parameters
    ----------
    plate : (float, float)
        Size of the plate [µm].
    length, width : float
        Length and width of the flexure beams [µm].
    pitch : float
        Distance between the beams [µm].
    fingers : int
        Moving fingers per comb, 0 for none.
    finger : (float, float)
        Length and width of the fingers [µm].
    gap, overlap : float
        Gap and overlap of the fingers [µm].
    hole, hole_pitch : float
        Etch holes in the plate [µm].
    pads : bool
        Draw the shield under the plate, lines and bond pads.
    """

    plate: tuple = (100.0, 40.0)
    length: float = 150.0
    width: float = 2.0
    pitch: float = 14.0
    fingers: int = 0
    finger: tuple = (30.0, 3.0)
    gap: float = 2.0
    overlap: float = 15.0
    hole: float = 4.0
    hole_pitch: float = 20.0
    pads: bool = True

    def _element(self):
        w, h = self.plate
        attach = [(s*1.5*self.pitch, d*h/2) for s in (-1, 1) for d in (-1, 1)]
        moving, fixed = [], el.Element()
        if self.fingers:
            for s in (-1, 1):
                # the comb is made along y and turned to point along ±x
                m, f = el.comb_drive(self.fingers, *self.finger, self.gap, self.overlap)
                turn = -s*np.pi/2
                moving += Layout({"m": m}).transformed(s*w/2, 0, turn)["m"]
                f = f.transformed(s*w/2, 0, turn)
                f.layout.ports = {"right" if s > 0 else "left": f.layout.ports["comb"]}
                fixed += f
        need = self.fingers*2*(self.finger[1] + self.gap)
        if need > h:
            raise ValueError(f"{self.fingers} fingers need a plate at least {need:.0f} µm high")
        out = el.plate(w, h, attach, self.hole, self.hole_pitch, extra=moving)
        out += sum((el.folded_flexure(0, d*h/2, self.length, self.width, self.pitch, direction=d) for d in (-1, 1)),
                   el.Element())
        out = out + fixed
        if self.pads:
            out += el.electrode(w - 6, h + 32)                          # shield, joins the anchors of the plate
            low = -h/2 - self.length - 75
            out += el.pad(0, low, to=[(0, 0)])
            if self.fingers:
                for s in (-1, 1):
                    xc = s*(w/2 + 2*self.finger[0] - self.overlap + 4)
                    out += el.pad(xc + s*75, 0, to=[(xc, 0)])
        out.layout.name = "RESONATOR"
        return out

    def rom(self, process, modes=None, pressure=None, fringing=True):
        """Reduced model with the comb drives ``"right"`` and ``"left"``.

        Parameters
        ----------
        process : Process
            The process.
        modes : Modes, optional
            Modes of a finite element model, by default of the beam model.
        pressure : float, optional
            Gas pressure [MPa], by default that of the atmosphere.
        fringing : bool
            Take the fringing factor from a field solution.

        Returns
        -------
        model : ReducedModel
            The model.
        """
        fast = self.frame(process) if modes is None else None
        modes = fast.modes(6) if modes is None else modes
        points = None
        if fast is not None:
            points = np.array([abs(y) <= self.plate[1]/2 + 1e-6 for _, y in fast.xy])
        t, loss = process.film(self.film).thickness, process.etch_of(self.mask).loss
        gas = {} if pressure is None else {"pressure": pressure}
        below = process.film("oxide1").thickness
        b = damping.slide_film(polygon_area(self.element.plates[0][0]), below, **gas)
        electrodes = {}
        if self.fingers:
            g = self.gap + loss
            factor = es.comb_factor(self.finger[1] - loss, t, g, below) if fringing else 1.0
            for name, d in (("right", 1), ("left", -1)):
                electrodes[name] = es.CombDrive(self.fingers, t, g, self.overlap, d, factor=factor)
            b += damping.slide_film(4*self.fingers*t*self.overlap, g, **gas)
        return ReducedModel.from_modes(modes, "x", points=points, damping=b, electrodes=electrodes, name="resonator")


@dataclass
class Accelerometer(Device):
    """Differential capacitive accelerometer, sensitive along y.

    A long perforated plate on four hairpin springs carries fingers on both
    sides. Each one stands between two fixed fingers: an acceleration closes
    one gap and opens the other. A second group of cells at the upper end
    pulls the mass for a self test.

    The general layout follows US 5,345,824 (Analog Devices) and the ADXL50.
    The published numbers are 42 sense and 12 self-test cells, about 60 fF
    and about 5.6 N/m. All other default dimensions are choices of mems-sim
    that lead to these values.

    Parameters
    ----------
    plate : (float, float)
        Size of the plate [µm].
    cells, test_cells : int
        Sense and self-test cells, both sides together (even numbers).
    finger : (float, float)
        Length and width of the moving fingers [µm].
    overlap : float
        Overlap of the fingers [µm].
    gap, gap_back : float
        Gap inside a cell and between cells [µm].
    spring : (float, float)
        Length and width of the hairpin beams [µm].
    spring_pitch : float
        Distance between the two beams of a hairpin [µm].
    hole, hole_pitch : float
        Etch holes [µm].
    pads : bool
        Draw lines and bond pads.
    """

    plate: tuple = (54.0, 450.0)
    cells: int = 42
    test_cells: int = 12
    finger: tuple = (115.0, 3.0)
    overlap: float = 104.0
    gap: float = 1.3
    gap_back: float = 3.0
    spring: tuple = (97.0, 2.0)
    spring_pitch: float = 12.0
    hole: float = 4.0
    hole_pitch: float = 18.0
    pads: bool = True

    @property
    def cell_pitch(self):
        """Length of a cell along y [µm]."""
        return 3*self.finger[1] + 2*self.gap + self.gap_back

    def _element(self):
        W, H = self.plate
        n, nt = self.cells//2, self.test_cells//2
        split = 8.0 if nt else 0.0
        need = (n + nt)*self.cell_pitch + split
        if need > H - 4:
            raise ValueError(f"the cells need a plate at least {need + 4:.0f} µm long")
        y_sense = -need/2 + n*self.cell_pitch/2
        y_test = need/2 - nt*self.cell_pitch/2
        moving, fixed = [], el.Element()
        ports = {}
        for s, side in ((1, "right"), (-1, "left")):
            for count, yc, name in ((n, y_sense, "sense"), (nt, y_test, "test")):
                if not count:
                    continue
                m, f = el.gap_comb(count, *self.finger, self.gap, self.gap_back, self.overlap, s*W/2, yc, s)
                moving += m
                ports.update({f"{name}_{k}_{side}": p for k, p in f.layout.ports.items()})
                f.layout.ports = {}
                fixed += f
        L, w = self.spring
        y0 = H/2 - 2*w
        attach = [(a*W/2, b*y0) for a in (-1, 1) for b in (-1, 1)]
        out = el.plate(W, H, attach, self.hole, self.hole_pitch, extra=moving)
        pitch = self.spring_pitch + 2*w
        for b in (-1, 1):
            for a in (-1, 1):
                out += el.hairpin(a*W/2, b*y0, a*L, pitch, w, direction=b)
            out += el.anchor(0, b*(y0 + pitch), (W, 12.0))
        out += fixed
        # the shield below the moving part is at its potential and joins its anchors
        out += el.electrode(W + 2*(self.finger[0] - self.overlap) - 4, 2*(y0 + pitch) + 16)
        out.layout.ports = ports
        if self.pads:
            out += self._pads(ports, y0 + pitch)
        out.layout.name = "ACCELEROMETER"
        return out

    def _pads(self, ports, top):
        """Lines to six bond pads: both electrodes of each group, and the mass."""
        out = el.Element()
        size = 80.0
        H = self.plate[1]
        xs = max(abs(p.x) for p in ports.values())
        drop = top + 60
        for side, s in (("right", 1), ("left", -1)):
            # sense lines leave at the bottom, self-test lines at the top
            n = self.cells//2
            for k, name in enumerate(("upper", "lower")):
                p = ports[f"sense_{name}_{side}"]
                y1 = p.y - n*self.cell_pitch
                x = s*(xs - 50 + 110*k)
                out += el.pad(x, -drop - 30, size, [(x, -drop + 25 + 20*(1 - k)), (p.x, -drop + 25 + 20*(1 - k)),
                                                    (p.x, y1 + 1)], 9.0)
                if self.test_cells:
                    p = ports[f"test_{name}_{side}"]
                    out += el.pad(x, drop + 30, size, [(x, drop - 25 - 20*(1 - k)), (p.x, drop - 25 - 20*(1 - k)),
                                                       (p.x, p.y - 1)], 9.0)
        out += el.pad(0, -drop - 30, size, [(0, -H/2)], 20.0)
        return out

    def rom(self, process, modes=None, pressure=None, parasitic=0.0):
        """Reduced model.

        The electrodes are ``"upper"`` and ``"lower"`` (sense) and
        ``"test_upper"`` and ``"test_lower"``; positive displacement is
        towards the upper ones.

        Parameters
        ----------
        process : Process
            The process.
        modes : Modes, optional
            Modes of a finite element model, by default of the beam model.
        pressure : float, optional
            Gas pressure [MPa], by default that of the atmosphere.
        parasitic : float
            Constant capacitance added to each sense electrode [pF].

        Returns
        -------
        model : ReducedModel
            The model.
        """
        points = None
        if modes is None:
            frame = self.frame(process)
            modes = frame.modes(6)
            points = np.array([abs(x) <= self.plate[0]/2 + 1e-6 and abs(y) <= self.plate[1]/2 for x, y in frame.xy])
        t, loss = process.film(self.film).thickness, process.etch_of(self.mask).loss
        below = process.film("oxide1").thickness
        g = self.gap + loss
        fringe = es.comb_factor(self.finger[1] - loss, t, g, below)
        A = self.overlap*t
        electrodes = {}
        for prefix, n, extra in (("", self.cells, parasitic), ("test_", self.test_cells, 0.0)):
            if n:
                for name, d in (("upper", 1), ("lower", -1)):
                    electrodes[prefix + name] = es.ParallelPlate(n*A, g, d, fringe=extra, factor=fringe)
        gas = {} if pressure is None else {"pressure": pressure}
        cells = self.cells + self.test_cells
        b = 2*cells*damping.squeeze_film(self.overlap, t, g, **gas)[0]
        b += damping.slide_film(self.moving_area, below, **gas)
        return ReducedModel.from_modes(modes, "y", points=points, damping=b, electrodes=electrodes,
                                       name="accelerometer")

    @cached_property
    def moving_area(self):
        """Area of the plate with its fingers [µm²]."""
        return polygon_area(self.element.plates[0][0])


# ---------------------------------------------------------------- test structures
def cantilevers(lengths, width=10.0, pitch=None, size=40.0, layer="POLY1", anchor="ANCHOR1"):
    """Cantilevers of different lengths on one anchor: they show bending.

    A stress gradient dσ/dz bends them to the radius `curvature_radius()`;
    the deflection of the tip is L²/(2R).

    Parameters
    ----------
    lengths : sequence of float
        Lengths [µm].
    width : float
        Width [µm].
    pitch : float, optional
        Distance between the beams, by default twice the width [µm].
    size : float
        Width of the anchor [µm].
    layer, anchor : str
        Layers.

    Returns
    -------
    element : Element
        The array; the beams start at x = 0.
    """
    pitch = pitch or 2*width
    y = (np.arange(len(lengths)) - (len(lengths) - 1)/2)*pitch
    out = el.anchor(-size/2, 0, (size, len(lengths)*pitch), layer=layer, anchor=anchor)
    for q, L in zip(y, lengths):
        out += el.beam((0, q), (L, q), width, layer) + el.clamp(0, q)
    return out


def curvature_radius(gradient, material="polySi"):
    """Radius to which a stress gradient bends a free film.

    Parameters
    ----------
    gradient : float
        dσ/dz of the biaxial stress [MPa/µm].
    material : str or Material
        The film.

    Returns
    -------
    R : float
        Radius [µm], positive for bending upwards.
    """
    from .materials import get
    return get(material).biaxial_modulus/gradient


def bridges(lengths, width=10.0, pitch=None, size=30.0, layer="POLY1", anchor="ANCHOR1"):
    """Beams clamped at both ends: the longer ones buckle under compression.

    The shortest buckled one gives the strain, see `buckling_stress()`.

    Parameters
    ----------
    lengths : sequence of float
        Lengths [µm].
    width : float
        Width [µm].
    pitch : float, optional
        Distance between the beams, by default the larger of 2 widths and
        the anchor size plus 6 µm [µm].
    size : float
        Size of the anchors [µm].
    layer, anchor : str
        Layers.

    Returns
    -------
    element : Element
        The array, centred on x = 0.
    """
    pitch = pitch or max(2*width, size + 6)
    out = el.Element()
    for i, L in enumerate(lengths):
        y = (i - (len(lengths) - 1)/2)*pitch
        out += el.beam((-L/2, y), (L/2, y), width, layer) + el.clamp(-L/2, y) + el.clamp(L/2, y)
        for s in (-1, 1):
            out += el.anchor(s*(L/2 + size/2), y, size, layer=layer, anchor=anchor)
    return out


def buckling_stress(length, thickness, material="polySi"):
    """Residual stress at which a clamped beam buckles out of the plane.

    Euler's load for a beam that is wider than thick. The film stress is
    biaxial; released, the beam keeps (1 - ν) of it along its axis.

    Parameters
    ----------
    length : float
        Length [µm].
    thickness : float
        Film thickness (or the width, if that is smaller) [µm].
    material : str or Material
        The film.

    Returns
    -------
    stress : float
        Biaxial film stress [MPa], negative.
    """
    from .materials import get
    m = get(material)
    strain = np.pi**2*thickness**2/(3*np.asarray(length, float)**2)
    return -strain*m.biaxial_modulus


def guckel_rings(radii, width=30.0, beam_width=4.0, size=20.0, layer="POLY1", anchor="ANCHOR1"):
    """A row of Guckel rings, see `elements.guckel_ring()`.

    The ring has to be much stiffer than the crossbar: a narrow ring gives
    way and hardly loads the bar.

    Parameters
    ----------
    radii : sequence of float
        Mean radii [µm].
    width : float
        Width of the rings [µm].
    beam_width : float
        Width of the crossbars [µm].
    size : float
        Size of the anchors [µm].
    layer, anchor : str
        Layers.

    Returns
    -------
    element : Element
        The rings along x.
    """
    out, x = el.Element(), 0.0
    for r in radii:
        x += r + size
        out += el.guckel_ring(r, width, beam_width, size, x=x, layer=layer, anchor_layer=anchor)
        x += r + size + 10
    return out


def pointers(length=200.0, width=3.0, offset=8.0, arm=100.0, **options):
    """A pointer gauge with a fixed scale at its tip.

    Parameters
    ----------
    length, width, offset, arm : float
        See `elements.pointer()` [µm].
    **options
        Further arguments of `elements.pointer()`.

    Returns
    -------
    element : Element
        The gauge with a comb of reference marks.
    """
    out = el.pointer(length, width, offset, arm, **options)
    layer, post = options.get("layer", "POLY1"), options.get("anchor_layer", "ANCHOR1")
    y = arm + 5.0
    marks = [rect(k*6.0, y + (6 if k % 5 == 0 else 4), 3.0, 12.0 if k % 5 == 0 else 8.0) for k in range(-10, 11)]
    bar = rect(0, y + 18, 130, 14)
    return out + el.Element(Layout({layer: marks + [bar], post: [rect(0, y + 19, 122, 6)]}))


def pointer_deflection(stress, length, offset, arm, material="polySi"):
    """Deflection of the tip of a pointer gauge, for ideal hinges.

    Parameters
    ----------
    stress : float
        Biaxial residual stress [MPa].
    length, offset, arm : float
        Dimensions as in `elements.pointer()` [µm].
    material : str or Material
        The film.

    Returns
    -------
    d : float
        Displacement along x [µm]. Real beams resist bending, so the
        deflection is smaller; `fem` gives the factor.
    """
    from .materials import get
    free = -stress/get(material).biaxial_modulus*length           # how far each beam tip moves inwards
    return 2*free*arm/offset
