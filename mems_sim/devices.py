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
- `PressureSensor`: square membrane with four piezoresistors in a bridge,
- `PiezoMirror`: round mirror between four aluminium nitride actuators, in
  the style of Meinel et al. 2020,
- `Gyroscope`: rate sensor with separate drive and sense plates, after the
  decoupled gyroscopes of METU,
- `BistableBeam`: double curved beam that snaps between two positions, after
  Qiu, Lang and Slocum 2004,
- `Switch`: bridge that an electrode pulls onto a contact,
- `cantilevers()`, `bridges()`, `guckel_rings()`, `pointers()`: arrays of
  test structures for residual stress, with the formulas to read them.
"""

from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from . import circuit as ci, damping, elements as el, electrostatics as es, materials, piezoresistive as pr
from .fem import ElasticModel
from .frames import Frame
from .geometry import Body, Solid
from .gyro import analyse
from .layout import Layout, Port, area as polygon_area, boolean, disk, offset, rect, stepped_disk
from .mesh import Mesh
from .nonlinear import Electrode, Nonlinear, Wall, snap_forces
from .piezo import PiezoModel
from .plates import Laminate, Plate
from .process import Release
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

    def circuit(self, process, **options):
        """Equivalent circuit with the parasitics of the layout.

        Parameters
        ----------
        process : Process
            The process.
        **options
            Further arguments of `circuit.extract()`.

        Returns
        -------
        circuit : circuit.Circuit
            Resistors and capacitors, with the mechanics if the device has
            a reduced model.
        """
        return ci.extract(self.layout, process, **options).circuit(name=self.layout.name.lower())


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
            out += el.pad(0, low, to=[(0, 0)], name="Mass")
            if self.fingers:
                for s in (-1, 1):
                    xc = s*(w/2 + 2*self.finger[0] - self.overlap + 4)
                    out += el.pad(xc + s*75, 0, to=[(xc, 0)], name="Right comb" if s > 0 else "Left comb")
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

    def circuit(self, process, rom=None, **options):
        """Equivalent circuit with the parasitics of the layout.

        Parameters
        ----------
        process : Process
            The process.
        rom : ReducedModel, optional
            Another mechanical model than `rom()`.
        **options
            Further arguments of `circuit.extract()`.

        Returns
        -------
        circuit : circuit.Circuit
            With one pin per bond pad and one for the substrate.
        """
        x = ci.extract(self.layout, process, **options)
        names = {"right": "Right comb", "left": "Left comb"} if self.fingers else {}
        return x.circuit(rom or self.rom(process), names, name="resonator")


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
                                                    (p.x, y1 + 1)], 9.0,
                              name=f"Sense\n{name}\n{side}")
                if self.test_cells:
                    p = ports[f"test_{name}_{side}"]
                    out += el.pad(x, drop + 30, size, [(x, drop - 25 - 20*(1 - k)), (p.x, drop - 25 - 20*(1 - k)),
                                                       (p.x, p.y - 1)], 9.0, name=f"Self-test\n{name}\n{side}")
        out += el.pad(0, -drop - 30, size, [(0, -H/2)], 20.0, name="Mass,\nshield")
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

    def circuit(self, process, rom=None, **options):
        """Equivalent circuit with the parasitics of the layout.

        Parameters
        ----------
        process : Process
            The process.
        rom : ReducedModel, optional
            Another mechanical model than `rom()`.
        **options
            Further arguments of `circuit.extract()`.

        Returns
        -------
        circuit : circuit.Circuit
            With one pin per bond pad and one for the substrate.
        """
        x = ci.extract(self.layout, process, **options)
        names = {("test_" if g == "Self-test" else "") + k: [f"{g} {k} {s}" for s in ("right", "left")]
                 for g, n in (("Sense", self.cells), ("Self-test", self.test_cells)) if n for k in ("upper", "lower")}
        return x.circuit(rom or self.rom(process), names, name="accelerometer")


@dataclass
class PressureSensor(Device):
    """Square silicon membrane with four piezoresistors in a full bridge.

    Each resistor sits at the middle of an edge, where the stress is
    largest, and all four run along x. The left and the right one are
    stressed along their length, the lower and the upper one across it: for
    p-type silicon the first two rise when the others fall.

    Uses the process ``"piezo_soi"``, or another one with the same names.

    Parameters
    ----------
    side : float
        Side of the membrane [µm].
    strip : float
        Length of a strip of a resistor; each resistor has two [µm].
    width : float
        Width of the strips [µm].
    spacing : float
        Distance of the two strips of the left and right resistors [µm].
    inset : float
        Distance of the resistors from the edge of the membrane [µm].
    doping : float
        Boron concentration of the resistors [1/cm³].
    sheet : float
        Sheet resistance of the resistors [Ω].
    frame_width : float
        Silicon around the membrane [µm].
    """

    film = "device"
    mask = "SOI"

    side: float = 1000.0
    strip: float = 50.0
    width: float = 8.0
    spacing: float = 24.0
    inset: float = 8.0
    doping: float = 3e18
    sheet: float = 200.0
    frame_width: float = 200.0

    def resistors(self, shift=(0.0, 0.0)):
        """The four resistors, in the order around the bridge.

        Parameters
        ----------
        shift : (float, float)
            Displacement against the membrane, e.g. from the alignment of
            the mask on the back [µm].

        Returns
        -------
        resistors : list of piezoresistive.Resistor
            Left, lower, right, upper.
        """
        a, L, s = self.side/2, self.strip, self.spacing/2
        x0 = a - self.inset
        move = np.asarray(shift, float)
        left = [np.array([[-x0, q], [-x0 + L, q]]) + move for q in (s, -s)]
        right = [np.array([[x0 - L, q], [x0, q]]) + move for q in (s, -s)]
        edge = x0 - self.width/2
        low, high = ([np.array([[-L, q], [L, q]]) + move] for q in (-edge, edge))
        return [pr.Resistor(p, self.width, self.sheet) for p in (left, low, right, high)]

    def _element(self):
        a, w, s, L = self.side/2, self.width, self.spacing/2, self.strip
        x0, chip = a - self.inset, a + self.frame_width
        out, far, pad = a + 30.0, a + self.frame_width/2 + 20, 80.0
        res = [p for r in self.resistors() for q in r.pieces for p in el._strip(q, w)]
        lead, metal = [], []
        for d in (-1, 1):
            # the link of the two strips, and the leads across the edge of the membrane
            lead.append(rect(d*(x0 - L - 3), 0, 10, 2*s + w))
            for q in (s, -s):
                lead.append(rect(d*(x0 + out - 2)/2, q, out - x0 + 16, w))
                k = np.sign(q)
                metal += el._strip([(d*(out + 2), q), (d*(out + 2), k*far), (d*far, k*far)], 12)
            edge = d*(x0 - w/2)
            for q in (-1, 1):
                lead += el._strip([(q*(L - 2), edge), (q*(L + 10), edge), (q*(L + 10), d*(out + 7))], w)
                metal += el._strip([(q*(L + 10), d*(out + 2)), (q*far, d*(out + 2)), (q*far, d*far)], 12)
        metal += [rect(x*far, y*far, pad, pad) for x in (-1, 1) for y in (-1, 1)]
        # below all metal, so that it touches nothing but the leads
        oxide = [rect(q*(a + self.frame_width/2 + 7), 0, self.frame_width - 26, 2*chip - 12) for q in (-1, 1)]
        oxide += [rect(0, q*(a + self.frame_width/2 + 7), 2*chip - 12, self.frame_width - 26) for q in (-1, 1)]
        # contact windows: metal touches the leads
        windows = [rect(d*(out + 2), q, 8, 8) for d in (-1, 1) for q in (s, -s)]
        windows += [rect(q*(L + 10), d*(out + 2), 8, 8) for d in (-1, 1) for q in (-1, 1)]
        oxide = boolean(oxide, windows, "not")
        lay = Layout({"SOI": [rect(0, 0, 2*chip, 2*chip)], "TRENCH": [rect(0, 0, self.side, self.side)],
                      "RESISTOR": res, "LEAD": lead, "PADOXIDE": oxide, "PADMETAL": metal}, name="PRESSURE",
                     contacts={"Supply": (-far, far), "Output A": (far, far), "Output B": (-far, -far), "Ground": (far, -far)})
        return el.Element(lay)

    @property
    def coefficients(self):
        """Piezoresistive coefficients at the doping of the resistors."""
        return pr.silicon("p", self.doping)

    def plate(self, process, h=None):
        """Fast model of the membrane.

        Parameters
        ----------
        process : Process
            Gives thickness, material and the size of the opening.
        h : float, optional
            Largest element, by default a sixteenth of the side [µm].

        Returns
        -------
        plate : Plate
            Clamped plate.
        """
        side = self.side + process.etch_of("TRENCH").loss
        return Plate([rect(0, 0, side, side)], Laminate.of(process, [self.film]), h=h or side/16)

    def output(self, process, pressure, supply=1.0, shift=(0.0, 0.0), stress=None):
        """Output voltage of the bridge.

        Parameters
        ----------
        process : Process
            The process.
        pressure : float
            Pressure from above [MPa].
        supply : float
            Supply voltage [V].
        shift : (float, float)
            Displacement of the resistors against the membrane [µm].
        stress : callable, optional
            Stress at the surface from another model, e.g.
            `piezoresistive.surface_stress()`, by default that of
            `plate()`.

        Returns
        -------
        V : float
            Output [V].
        """
        if stress is None:
            p = self.plate(process)
            w = p.static(pressure=pressure)

            def stress(xy):
                # a resistor that reaches over the edge feels nothing there
                return np.nan_to_num(p.stress(w, xy))
        c = self.coefficients
        return pr.bridge([r.change(stress, c) for r in self.resistors(shift)], supply)

    def pressure_load(self, model, pressure):
        """Pressure on the membrane of a finite element model.

        Parameters
        ----------
        model : fem.ElasticModel
            From `fem()`.
        pressure : float
            Pressure from above [MPa].

        Returns
        -------
        f : ndarray
            Nodal forces.
        """
        a = self.side/2
        return model.pressure_load(pressure, lambda x, n: (n[:, 2] > .5) & (np.abs(x[:, :2]).max(1) < a))

    def chip(self, process):
        """The silicon of the chip with its cavity, for `package.Package.fem()`.

        Parameters
        ----------
        process : Process
            The process.

        Returns
        -------
        solid : geometry.Solid
            Films ``"handle"``, ``"box"`` and ``"device"`` without residual
            stress. Metal and oxide on top are left out, and so are the few
            micrometres of oxide that the release removes at the edge.
        """
        steps = [replace(s, undercut=0.0) if isinstance(s, Release) else s for s in process.steps]
        masks = Layout({k: self.layout[k] for k in ("SOI", "TRENCH")})
        return replace(process, steps=steps).build(masks, margin=0).select("handle", "box", self.film).with_stress(0.0)

    def circuit(self, process, lead=10.0, junction=0.0, **options):
        """Equivalent circuit: the bridge with its leads and the capacitance to the silicon.

        Parameters
        ----------
        process : Process
            The process.
        lead : float
            Sheet resistance of the highly doped leads [Ω], an assumption.
        junction : float
            Capacitance of the implants to the silicon per area [pF/µm²].
        **options
            Further arguments of `circuit.extract()`.

        Returns
        -------
        circuit : circuit.Circuit
            Without pressure. The silicon is the pin ``silicon``.
        """
        implants = {"RESISTOR": ci.Implant("RESISTOR", self.sheet, self.film, junction),
                    "LEAD": ci.Implant("LEAD", lead, self.film, junction)}
        x = ci.extract(self.layout, process, names={"Silicon": (0.0, 0.0)}, implants=implants, **options)
        return x.circuit(name="pressure")


@dataclass
class PiezoMirror(Device):
    """Round mirror held by four aluminium nitride bending actuators.

    The actuators run along the sides of a square around the mirror like the
    vanes of a pinwheel. A meander spring joins the tip of each to the rim of
    the mirror. Opposite actuators driven against each other tilt it.

    The arrangement follows Meinel et al., Sensors 2020
    (PMC7698969): mirror of 700 µm, four actuators, S-shaped springs, 18.5 µm
    of silicon. That paper does not give the length and width of the
    actuators and springs. The defaults were fitted to three simulated
    frequencies of its design 1 and are otherwise choices of mems-sim.

    Uses the process ``"piezo_soi"``, or another one with the same names.

    Parameters
    ----------
    radius : float
        Radius of the mirror [µm].
    actuator : (float, float)
        Length and width of the actuators [µm].
    spring : (float, float)
        Width as drawn of the springs at the lower and upper, and at the
        left and right actuator [µm].
    reach : float
        Distance from the axis of the mirror at which a spring turns back
        [µm].
    gap : float
        Distance between mirror and actuators, bridged by the spring [µm].
    cavity : float
        Half the side of the opening [µm].
    steps : float
        Draw the mirror with steps of this size instead of a circle, for
        meshes of bricks; 0 for the circle [µm].
    """

    film = "device"
    mask = "SOI"

    radius: float = 350.0
    actuator: tuple = (1263.0, 233.0)
    spring: tuple = (10.0, 10.0)
    reach: float = 276.0
    gap: float = 70.0
    cavity: float = 880.0
    steps: float = 0.0

    #: names of the electrodes: at the lower, right, upper and left side
    electrodes = ("A1", "A2", "A3", "A4")

    @staticmethod
    def _turn(p, k):
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[k]
        return np.asarray(p, float) @ np.array([[c, s], [-s, c]])

    def _lines(self):
        """Centre lines of the lower actuator: bar, link to the spring, spring."""
        L, W = self.actuator
        y, inner, p = self.radius + self.gap + W/2, self.radius + self.gap, self.gap/3
        x = -self.cavity + L - 15
        return ([(-self.cavity, -y), (x, -y)], [(x, -y), (x, -inner)],
                [(x, -inner), (x, -inner + p), (-self.reach, -inner + p), (-self.reach, -inner + 2*p),
                 (0, -inner + 2*p), (0, -self.radius)])

    def _mirror(self):
        r = self.radius
        return stepped_disk(0, 0, r, self.steps) if self.steps else disk(0, 0, r)

    def _coated(self, k, edge, out):
        """Rectangle on actuator k, `edge` from its sides and `out` beyond the clamp."""
        L, W = self.actuator
        y = self.radius + self.gap + W/2
        x0, x1 = -self.cavity - out, -self.cavity + L - edge
        return self._turn(rect((x0 + x1)/2, -y, x1 - x0, W - 2*edge), k)

    def _element(self):
        L, W = self.actuator
        y, chip = self.radius + self.gap + W/2, self.cavity + 130.0
        if y + W/2 > self.cavity - 20 or L > 2*self.cavity - 20:
            raise ValueError("the actuators do not fit into the opening")
        if L - self.cavity > y - W/2 - 10:
            raise ValueError("the tips of the actuators touch the next ones")
        bar, link, spring = self._lines()
        soi = boolean([rect(0, 0, 2*chip, 2*chip)], [rect(0, 0, 2*self.cavity, 2*self.cavity)], "not")
        soi += self._mirror()
        aln, metal = [], []
        for k in range(4):
            soi.append(self._turn(rect(-self.cavity + L/2 - 5, -y, L + 10, W), k))
            soi += [self._turn(p, k) for p in el._strip(spring[:-1] + [(0, -self.radius + 12)], self.spring[k % 2])]
            soi.append(self._turn(rect(spring[0][0], -(self.radius + self.gap) - 1, self.spring[k % 2], 6), k))
            aln.append(self._coated(k, 5.0, 115.0))
            metal.append(self._coated(k, 9.0, 105.0))
        metal.append(rect(chip - 60, chip - 60, 80, 80))                       # contact to the silicon below
        metal += offset(self._mirror(), -5.0)
        lay = Layout({"SOI": boolean(soi, [], "or"), "PZFILM": aln, "PADMETAL": metal,
                      "TRENCH": [rect(0, 0, 2*self.cavity, 2*self.cavity)]}, name="MIRROR",
                     contacts={f"Actuator {k + 1}": tuple(self._turn([(-self.cavity - 50, -y)], k)[0]) for k in range(4)})
        lay.contacts["Silicon\n(common)"] = (chip - 60, chip - 60)
        beams, fixed, rim = [], [], []
        for k in range(4):
            beams += [(self._turn(bar, k), W), (self._turn(spring, k), self.spring[k % 2])]
            fixed.append(tuple(self._turn([bar[0]], k)[0]))
            rim.append(self._turn([(0, -self.radius)], k)[0])
        return el.Element(lay, beams, [(self._mirror(), np.array(rim))], fixed)

    def _coating(self, process):
        """Factors of the films on the actuators, and moment per volt on their ends."""
        W = self.actuator[1]
        si, full = Laminate.of(process, [self.film]), Laminate.of(process, [self.film, "aln", "metal"])
        part = (W - 18)/W                                   # the films leave the sides free
        free = np.linalg.inv(full.bending)
        bending = 1 + part*(np.linalg.inv(si.bending)[0, 0]/free[0, 0] - 1)
        mass = 1 + part*(full.mass/si.mass - 1)
        return bending, mass, (free @ full.piezo_moment())[0]/free[0, 0]*(W - 18)

    def frame(self, process, n=3):
        """Fast model: beams with their films, and a rigid mirror.

        Parameters
        ----------
        process : Process
            The process.
        n : int
            Elements per straight piece of the springs.

        Returns
        -------
        frame : Frame
            The model.
        """
        f, loss = process.film(self.film), process.etch_of(self.mask).loss
        bending, mass, _ = self._coating(process)
        metal = process.film("metal")
        F = Frame(f.thickness, f.material)
        bar, link, spring = self._lines()
        W = self.actuator[1]
        for k in range(4):
            F.beam(self._turn(bar, k), W - loss, 2*n, bending, mass)
            F.beam(self._turn(link, k), W/2, 1, mass=1e-3)            # part of the actuator, already counted
            F.beam(self._turn(spring, k), self.spring[k % 2] - loss, n)
            F.fix(*self._turn([bar[0]], k)[0])
        rim = [self._turn([(0, -self.radius)], k)[0] for k in range(4)]
        F.plate(self._mirror(), rim,
                materials.get(metal.material).rho*metal.thickness*np.pi*(self.radius - 5)**2)
        return F

    def drive(self, process, voltages):
        """Forces of the actuators for `Frame.static()`.

        Parameters
        ----------
        process : Process
            The process.
        voltages : dict of str to float
            Voltage of the upper electrodes ``"A1"`` to ``"A4"`` [V].

        Returns
        -------
        forces : dict
            Moments at the tips.
        """
        m = self._coating(process)[2]
        out = {}
        for name, V in voltages.items():
            k = self.electrodes.index(name)
            d = self._turn([(1.0, 0.0)], k)[0]
            out[tuple(self._turn([self._lines()[0][1]], k)[0])] = [0, 0, 0, m*V*d[1], -m*V*d[0], 0]
        return out

    def tilt(self, process, voltages):
        """Static position of the mirror, from the fast model.

        Parameters
        ----------
        process : Process
            The process.
        voltages : dict of str to float
            Voltage of the upper electrodes [V].

        Returns
        -------
        z, about_x, about_y : float
            Height of the centre [µm] and tilt [rad].
        """
        F = self.frame(process)
        u = F.static(forces=self.drive(process, voltages), rotations=True)
        i = [F.node(*self._turn([(0, -self.radius)], k)[0]) for k in range(4)]
        return float(u[i, 2].mean()), float(u[i[0], 3]), float(u[i[0], 4])

    def mode_numbers(self, modes, frame):
        """Which modes lift and tilt the mirror.

        Parameters
        ----------
        modes : fem.Modes
            From `frame()`.
        frame : Frame
            The model.

        Returns
        -------
        numbers : dict of str to list of int
            ``"piston"``, ``"about x"`` and ``"about y"``, lowest first. The
            first tilt moves mostly the mirror, the second mostly the
            actuators.
        """
        i = [frame.node(*self._turn([(0, -self.radius)], k)[0]) for k in range(4)]
        out = {"piston": [], "about x": [], "about y": []}
        for k, s in enumerate(modes.shape):
            low, right, high, left = s[i, 2]
            move = {"piston": abs(low + right + high + left)/4, "about x": abs(high - low)/2,
                    "about y": abs(right - left)/2}
            name = max(move, key=move.get)
            if move[name] > .02*np.abs(s).max():
                out[name].append(k)
        return out

    def mesh(self, process, h=60.0, **options):
        """Finite element mesh of mirror, springs and actuators with their films.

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
            The mesh. Set `steps` for a mirror that bricks can follow.
        """
        return Mesh.from_solid(self.solid(process), [self.film, "aln", "metal"], h=h, keep=self.keep, grade=False, **options)

    def piezo(self, process, h=60.0, **options):
        """Coupled finite element model.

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
        model : PiezoModel
            With the electrodes ``"A1"`` to ``"A4"`` and ``"silicon"``.
        """
        mesh = self.mesh(process, h, **options)
        z0 = next(b.z0 for b in mesh.bodies if b.film == "aln")
        z1 = next(b.z1 for b in mesh.bodies if b.film == "aln")
        loss = process.etch_of("PADMETAL").loss
        tops = {n: (offset([self._coated(k, 9.0, 105.0)], -loss/2), z1) for k, n in enumerate(self.electrodes)}
        return PiezoModel(mesh, {"silicon": ([rect(0, 0, 1e5, 1e5)], z0), **tops})


# ---------------------------------------------------------------- test structures
@dataclass
class Gyroscope(Device):
    """Angular rate sensor with separate drive and sense parts, for SOI.

    The proof mass in the middle can move along x and y. Two drive plates at its
    left and right can only move along x, two sense plates above and below only
    along y. So the drive motion reaches the sense plates only through the
    proof mass, and unequal springs cause little quadrature.

    The principle is that of the decoupled gyroscopes of METU, Ankara. Beam
    width, thickness, gap and proof mass follow E. Tatar's thesis (2010) and the
    paper of Tatar et al. (2012). Neither gives lengths of springs; those here
    lead to the published frequencies. The arrangement of the plates is a choice
    of mems-sim.

    Parameters
    ----------
    proof : float
        Side of the square proof mass [µm].
    side : float
        Width of the drive and sense plates [µm].
    link : float
        Length of the beams from the proof mass to the plates [µm].
    hairpin : float
        Distance from the drive plates to the turn of their folded springs [µm].
    fold : float
        Distance between their two beams [µm].
    post : float
        Height of the posts on which the outer beams of these springs start
        [µm]. The inner beams end 28 µm from the plate. With posts of the
        same height both have the same length, and an error of a width then
        hardly pushes the plate along y.
    beam : float
        Length of the straight springs of the sense plates [µm].
    width : float
        Width of all beams as drawn [µm].
    fingers : int
        Moving fingers of each drive comb, 0 for none.
    finger : (float, float)
        Length and width of the fingers [µm].
    gap, overlap : float
        Gap and overlap of the fingers [µm].
    sense_gap : float
        Gap between the sense plates and their electrodes [µm].
    hole, hole_pitch : float
        Etch holes, not needed where the handle is open [µm].
    errors : dict of int to float
        Deviations of the width of single beams [µm], by their number in
        `springs`.
    """

    proof: float = 900.0
    side: float = 250.0
    link: float = 200.0
    hairpin: float = 164.0
    fold: float = 24.0
    post: float = 28.0
    beam: float = 158.0
    width: float = 4.4
    fingers: int = 60
    finger: tuple = (40.0, 4.0)
    gap: float = 2.5
    overlap: float = 20.0
    sense_gap: float = 2.5
    hole: float = 0.0
    hole_pitch: float = 0.0
    errors: dict = field(default_factory=dict)

    film = "device"
    mask = "DEVICE"

    @property
    def _edges(self):
        """Half the proof mass, inner and outer edge of the plates."""
        a = self.proof/2
        return a, a + self.link, a + self.link + self.side

    @cached_property
    def springs(self):
        """Group and centre line of every beam: a list of (str, ndarray).

        The groups are ``"drive link"`` (proof mass to drive plate), ``"sense
        link"``, ``"drive spring"`` (folded) and ``"sense spring"``.
        """
        a, b, c = self._edges
        out = []
        for s in (1, -1):
            for v in (.93*a, .6*a, -.6*a, -.93*a):
                out.append(("drive link", [(s*a, v), (s*b, v)]))
        for s in (1, -1):
            for v in (.93*a, .6*a, -.6*a, -.93*a):
                out.append(("sense link", [(v, s*a), (v, s*b)]))
        end = a + self.hairpin
        for s in (1, -1):
            for d in (1, -1):
                for x, back in ((b + 14, b + 14 + self.fold), (c - 14, c - 14 - self.fold)):
                    out.append(("drive spring", [(s*x, d*(a + self.post)), (s*x, d*end)]))
                    out.append(("drive spring", [(s*back, d*end), (s*back, d*(a + 28))]))
        for s in (1, -1):
            for d in (1, -1):
                for y in (b + 30, c - 30):
                    out.append(("sense spring", [(d*a, s*y), (d*(a + self.beam), s*y)]))
        return [(name, np.array(p, float)) for name, p in out]

    def _element(self):
        a, b, c = self._edges
        end, w = a + self.hairpin, self.width
        if self.gap <= 0 or end + 30 > b + 30 + self.side:
            raise ValueError("the folded springs are too long for the plates")
        ends = {name: np.concatenate([p for g, p in self.springs if g == name]) for name in
                ("drive link", "sense link", "drive spring", "sense spring")}
        out = el.Element()

        def add(polygons, *points):
            p = np.concatenate(points)
            out.layout.layers.setdefault(self.mask, []).extend(polygons)
            out.plates.append((polygons, p))

        def plate(x, y, dx, dy, extra=()):
            poly = [rect(x, y, dx, dy)]
            if self.hole:
                poly = boolean(poly, el.holes(dx, dy, self.hole, self.hole_pitch, x=x, y=y), "not")
            return poly + list(extra)

        def at(name, where):
            p = ends[name]
            return p[where(p[:, 0], p[:, 1])]
        near = 1e-6
        links = np.concatenate([ends["drive link"], ends["sense link"]])
        add(plate(0, 0, 2*a, 2*a), links[np.abs(links).max(1) < a + near])
        fixed = el.Element(Layout({self.mask: []}))
        for s in (1, -1):
            extra = []
            if self.fingers:
                m, f = el.comb_drive(self.fingers, *self.finger, self.gap, self.overlap, spine=60, layer=self.mask,
                                     anchor_layer="_")
                turn = -s*np.pi/2
                extra = Layout({"m": m}).transformed(s*c, 0, turn)["m"]
                f = f.transformed(s*c, 0, turn)
                fixed.layout.layers[self.mask] += f.layout[self.mask]
                fixed.layout.ports["right" if s > 0 else "left"] = f.layout.ports["comb"]
            if self.post:
                extra += [rect(s*x, d*(a + self.post/2), 12, self.post) for x in (b + 14, c - 14) for d in (1, -1)]
            add(plate(s*(b + c)/2, 0, self.side, 2*a, extra),
                at("drive link", lambda x, y, s=s: np.abs(x - s*b) < near),
                at("drive spring", lambda x, y, s=s: (x*s > 0) & (np.abs(np.abs(y) - a - self.post) < near) & (np.abs(x - s*(b + c)/2) > self.side/2 - 15)))
        for s in (1, -1):
            add(plate(0, s*(b + c)/2, 2*a, self.side),
                at("sense link", lambda x, y, s=s: np.abs(y - s*b) < near),
                at("sense spring", lambda x, y, s=s: (y*s > 0) & (np.abs(np.abs(x) - a) < near)))
            y = s*(c + self.sense_gap)
            fixed.layout.layers[self.mask].append(rect(0, y + s*50, 2*a - 24, 100))
            fixed.layout.ports["top" if s > 0 else "bottom"] = Port(0, y + s*100, s*np.pi/2)
        for i, (name, p) in enumerate(self.springs):
            out += el.beam(*p, w + self.errors.get(i, 0.0), layer=self.mask)
            if name == "sense spring":
                out += el.clamp(*p[1])
            elif name == "drive spring" and abs(p[1][1]) < end - near:
                out += el.clamp(*p[1])
        # the piece at the turn of each folded spring moves as a small plate
        solid = []
        for s in (1, -1):
            for d in (1, -1):
                for x in (b + 14 + self.fold/2, c - 14 - self.fold/2):
                    poly = [rect(s*x, d*(end + 6), self.fold + w + 4, 12)]
                    add(poly, [(s*(x - self.fold/2), d*end), (s*(x + self.fold/2), d*end)])
                # solid corner with a tongue between the folded springs, and a foot where they end
                tongue = (b + c)/2
                x0, y0, far = a + self.beam, end + 30, c + 260
                solid += [rect(s*(x0 + far)/2, d*(y0 + far)/2, far - x0, far - y0),
                          rect(s*tongue, d*(a + 12 + end + 32)/2, self.side - 56 - 2*self.fold, end - a + 20),
                          rect(s*tongue, d*(a + 12 + 8), self.side - 12 - 2*self.fold, 16)]
        out.layout.layers[self.mask] += boolean(solid, [], "or")
        out += fixed
        # the handle is open below everything that moves; the tongues hang from the corners
        x0, y0, reach = a + self.beam, end + 30, c + self.finger[0] + 4
        hole = [rect(0, 0, 2*x0, 2*c + 12), rect(0, 0, 2*c + 8, 2*y0), rect(0, 0, 2*reach, 2*a + 8)]
        out.layout.layers["TRENCH"] = boolean(hole, [], "or")
        metal = [rect(s*(c + 150), d*(c + 150), 120, 120) for s in (1, -1) for d in (1, -1)]
        metal += [rect(0, s*(c + self.sense_gap + 50), 120, 60) for s in (1, -1)]
        out.layout.layers["METAL"] = metal
        out.layout.contacts = {"Mass": (c + 150, c + 150), "Sense\nelectrode +": (0, c + self.sense_gap + 50),
                               "Sense\nelectrode −": (0, -c - self.sense_gap - 50)}
        if self.fingers:
            out.layout.contacts |= {"Drive\ncomb +": (c + 90, 0), "Drive\ncomb −": (-c - 90, 0)}
        out.layout.name = "GYROSCOPE"
        return out

    def mesh(self, process, h=50.0, **options):
        """Finite element mesh of the moving part, without the combs.

        The solid corners are cut off where they stand on the handle. The
        fingers would need many elements and add 1 % to the mass.

        Parameters
        ----------
        process : Process
            The process.
        h : float
            Largest element in the plane [µm]; the beams need at least four
            along their length.
        **options
            Further arguments of `Mesh.from_solid()`.

        Returns
        -------
        mesh : Mesh
            The mesh.
        """
        if self.fingers:
            return replace(self, fingers=0).mesh(process, h, **options)
        window = offset(self.layout["TRENCH"], 24.0)
        solid = self.solid(process).select(self.film)
        bodies = [replace(b, polygons=boolean(b.polygons, window, "and")) for b in solid.bodies]
        return Mesh.from_solid(Solid(bodies) + self._supports(process), self.film, h=h, keep=self.keep, **options)

    def _place(self, axis, side=0):
        """Selects the nodes of the drive (x) or the sense plates (y)."""
        a, b, c = self._edges
        i = 0 if axis == "x" else 1

        def where(x):
            r = x[:, i]*side if side else np.abs(x[:, i])
            return (r > b - 1e-6) & (r < c + 1e-6) & (np.abs(x[:, 1 - i]) < a + 1e-6)
        return where

    def sensor(self, process, model=None, amplitude=3.5, quality=2000.0, **options):
        """Reduced model with both modes, the Coriolis coupling and the quadrature.

        Parameters
        ----------
        process : Process
            The process.
        model : ElasticModel, optional
            Finite elements from `fem()`, by default the beam model.
        amplitude : float
            Drive amplitude [µm].
        quality : float
            Quality factor of the sense mode.
        **options
            Further arguments of `gyro.analyse()`.

        Returns
        -------
        sensor : gyro.RateSensor
            The sensor.
        """
        model = self.frame(process) if model is None else model
        s = analyse(model, self._place("x"), self._place("y"), amplitude, **options)
        return replace(s, sense_quality=quality)

    def electrodes(self, process):
        """Sense capacitors: a dict with ``"top"`` and ``"bottom"``.

        Parameters
        ----------
        process : Process
            The process.

        Returns
        -------
        electrodes : dict of str to electrostatics.ParallelPlate
            For a displacement along +y.
        """
        loss = process.etch_of(self.mask).loss
        area = (self.proof - 24)*process.film(self.film).thickness
        return {n: es.ParallelPlate(area, self.sense_gap + loss, d) for n, d in (("top", 1), ("bottom", -1))}

    def circuit(self, process, sensor=None, rom=None, **options):
        """Equivalent circuit of the sense mode with the parasitics of the layout.

        Parameters
        ----------
        process : Process
            The process.
        sensor : gyro.RateSensor, optional
            Another model than `sensor()`.
        rom : CoupledModel, optional
            Several modes instead of the sense mode, e.g. from `reduction`. Its electrodes
            can be ``"top"``, ``"bottom"`` (sense) and ``"right"``, ``"left"`` (drive combs).
        **options
            Further arguments of `circuit.extract()`.

        Returns
        -------
        circuit : circuit.Circuit
            The input ``acc`` is an acceleration of the sense plates: put
            the Coriolis acceleration 2 Ω v there, times the coupling. With a coupled
            model the input ``rate`` is the rotation itself.
        """
        if rom is None:
            s = sensor or self.sensor(process)
            w = 2*np.pi*s.sense_frequency
            rom = ReducedModel(s.mass, s.mass*w**2, s.mass*w/s.sense_quality, self.electrodes(process), name="gyroscope")
        x = ci.extract(self.layout, process, **options)
        names = {"top": "Sense electrode +", "bottom": "Sense electrode −", "right": "Drive comb +", "left": "Drive comb −"}
        return x.circuit(rom, names, name="gyroscope")


@dataclass
class BistableBeam(Device):
    """Double curved beam that stays in two positions without power, for SOI or a whole wafer.

    Two parallel beams are etched in the shape ``h/2 (1 + cos 2πx/L)`` and
    joined in the middle, so that the middle cannot turn. Pushed along -y they
    snap through and stay there. After J. Qiu, J. H. Lang, A. H. Slocum, "A
    curved-beam bistable mechanism", J. Microelectromech. Syst. 13, 137 (2004),
    and US 6,911,891. Length, rise and the etched thickness of 6 µm are theirs;
    distance and length of the joint are choices of mems-sim.

    Parameters
    ----------
    length : float
        Span L [µm].
    width : float
        Width of each beam in the plane as drawn [µm].
    rise : float
        Height h of the curve [µm]. Above 2.3 times the width the beam is
        bistable, above about 6 times the formulas of `nonlinear.snap_forces()` hold.
    spacing : float
        Distance between the two beams [µm].
    joint : float
        Length of the block that joins them [µm].
    """

    length: float = 3000.0
    width: float = 6.4
    rise: float = 60.0
    spacing: float = 40.0
    joint: float = 80.0

    film = "device"
    mask = "DEVICE"

    def curve(self, x):
        """Height of the beams above the line through their ends.

        Parameters
        ----------
        x : ndarray
            Position along the span, 0 in the middle [µm].

        Returns
        -------
        y : ndarray
            [µm].
        """
        return self.rise/2*(1 + np.cos(2*np.pi*np.asarray(x)/self.length))

    def _element(self):
        L, w, s = self.length, self.width, self.spacing/2
        x = np.linspace(-L/2, L/2, 121)
        within = np.abs(x) < self.joint/2
        ends = np.array([-self.joint/2, self.joint/2])
        out = el.Element()
        poly = []
        for d in (-s, s):
            y, slope = self.curve(x) + d, -self.rise*np.pi/L*np.sin(2*np.pi*x/L)
            n = np.stack([-slope, np.ones_like(x)], 1)/np.sqrt(1 + slope**2)[:, None]*w/2
            c = np.stack([x, y], 1)
            poly.append(np.r_[c + n, (c - n)[::-1]])
            for part, tip in ((x[(x < 0) & ~within], ends[0]), (x[(x > 0) & ~within], ends[1])):
                q = np.r_[part, tip] if tip < 0 else np.r_[tip, part]
                out.beams.append((np.stack([q, self.curve(q) + d], 1), w))
            out.fixed += [(-L/2, d), (L/2, d)]
        top = float(self.curve(ends).min())
        block = [rect(0, (top + self.rise)/2, self.joint, 2*s + self.rise - top)]
        out.plates.append((block, np.array([(e, top + d) for e in ends for d in (-s, s)])))
        side = 2*s + w + 120
        posts = [rect(q*(L/2 + 100), 0, 200, side) for q in (-1, 1)]
        out.layout = Layout({self.mask: boolean(poly + block + posts, [], "or"),
                             "TRENCH": [rect(0, 0, L, 2*(self.rise + 2*s + 60))],
                             "METAL": [rect(q*(L/2 + 100), 0, 100, 60) for q in (-1, 1)]}, name="BISTABLE")
        out.layout.contacts = {"Left post": (-L/2 - 100, 0), "Right post": (L/2 + 100, 0)}
        return out

    def mesh(self, process, h=75.0, imperfection=0.1, **options):
        """Finite element mesh with bricks that follow the curve.

        Parameters
        ----------
        process : Process
            The process.
        h : float
            Length of the elements [µm].
        imperfection : float
            Height of a small wave ``1 - cos 4πx/L`` on the beams [µm]. The snap
            adds such a wave, so the largest force depends on it.
        **options
            Further arguments of `Mesh.from_solid()`.

        Returns
        -------
        mesh : Mesh
            The two beams and their joint, with ideal clamps at the ends.
        """
        f, L = process.film(self.film), self.length
        w, s = self.width - process.etch_of(self.mask).loss, self.spacing
        flat = [rect(0, d*s/2, L, w) for d in (-1, 1)] + [rect(0, 0, self.joint, s + w)]
        solid = Solid([Body(boolean(flat, [], "or"), 0.0, f.thickness, materials.get(f.material), self.film, f.stress)])
        m = Mesh.from_solid(solid, h=h, **options)
        m.fixed = np.nonzero(np.abs(m.points[:, 0]) > L/2 - 1e-6)[0]

        def shape(p):
            p[:, 1] += self.curve(p[:, 0]) + imperfection/2*(1 - np.cos(4*np.pi*p[:, 0]/L))
            return p
        return m.bent(shape)

    def push(self, process, travel, h=75.0, **options):
        """Force of a stiff probe that pushes the middle.

        Parameters
        ----------
        process : Process
            The process.
        travel : sequence of float
            Way of the middle along -y [µm], in rising order.
        h : float
            Length of the elements [µm].
        **options
            Further arguments of `mesh()`.

        Returns
        -------
        model : nonlinear.Nonlinear
            The model.
        path : nonlinear.Path
            Its states; ``path.factor`` is the force along -y [µN].
        """
        model = Nonlinear(self.fem(process, h, **options))
        c = model.point("y", lambda x: np.abs(x[:, 0]) <= self.joint/2 + 1e-6)
        return model, model.path(c, -np.asarray(travel, float), -c)

    def forces(self, process):
        """Largest force on the way and holding force, by the formulas of Qiu et al.

        Parameters
        ----------
        process : Process
            The process.

        Returns
        -------
        top, bottom : float
            For both beams [µN].
        """
        f = process.film(self.film)
        E = materials.get(f.material).youngs_modulus((1, 0, 0))
        one = snap_forces(self.length, f.thickness, self.width - process.etch_of(self.mask).loss, self.rise, E)
        return 2*one[0], 2*one[1]


@dataclass
class Switch(Device):
    """Bridge that an electrode pulls onto a contact.

    A beam of the first polysilicon between two anchors. Two electrodes pull it
    down until bumps in its middle land on a contact line. The bumps stop it
    before it touches the electrodes, so no insulator is needed. The numbers are
    choices of mems-sim within the rules of ``surface_poly``.

    Parameters
    ----------
    length, width : float
        The beam [µm].
    contact : float
        Width of the contact line [µm].
    clearance : float
        Distance between the electrodes and the contact line or the anchors [µm].
    bump : float
        Side of the two square bumps [µm].
    pads : bool
        Draw lines and bond pads.
    """

    length: float = 300.0
    width: float = 30.0
    contact: float = 12.0
    clearance: float = 6.0
    bump: float = 4.0
    pads: bool = True

    def _element(self):
        L, w, c = self.length, self.width, self.contact
        if self.electrode_length <= 0:
            raise ValueError("no room for the electrodes")
        out = el.beam((-L/2, 0), (L/2, 0), w)
        out += el.clamp(-L/2, 0) + el.clamp(L/2, 0)
        for s in (-1, 1):
            out += el.anchor(s*(L/2 + 15), 0, (30, w + 20))
            out += el.electrode(38, w + 28, x=s*(L/2 + 15))
            out += el.electrode(self.electrode_length, w + 8, x=s*self.electrode_centre)
        out += el.Element(Layout({"POLY0": [rect(0, 0, c, w + 40)],
                                "DIMPLE": [rect(0, s*w/4, self.bump, self.bump) for s in (-1, 1)]}))
        if self.pads:
            x, y = self.electrode_centre, w/2 + 90
            out += el.pad(0, -y - 20, to=[(0, 0)], name="Contact")
            out += el.pad(L/2 + 110, 0, to=[(L/2 + 15, 0)], name="Beam")
            out += el.pad(x, y + 30, to=[(x, 0)], name="Gate right")
            out += el.pad(-x, y + 30, to=[(-x, 0)], name="Gate left")
        out.layout.name = "SWITCH"
        return out

    @property
    def electrode_length(self):
        """Length of each electrode along the beam [µm]."""
        return self.length/2 - self.contact/2 - 2*self.clearance

    @property
    def electrode_centre(self):
        """Distance of their middle from that of the beam [µm]."""
        return self.contact/2 + self.clearance + self.electrode_length/2

    def heights(self, process):
        """Gap above the electrodes, and travel until the bumps touch.

        Parameters
        ----------
        process : Process
            The process.

        Returns
        -------
        gap, travel : float
            [µm].
        """
        gap = process.film("oxide1").thickness
        return gap, gap - process.etch_of("DIMPLE").depth

    def quarter(self, process, h=8.0, **options):
        """Finite elements of one quarter, x and y above 0.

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
            The other three follow by symmetry.
        """
        L, w = self.length, self.width
        window = [rect(L/4 + 4, w/4 + 5, L/2 + 8, w/2 + 10)]
        solid = self.solid(process).select(self.film) + self._supports(process)
        cut = Solid([replace(b, polygons=boolean(b.polygons, window, "and")) for b in solid.bodies
                     if boolean(b.polygons, window, "and")])
        return ElasticModel(Mesh.from_solid(cut, self.film, h=h, **options), mirror={"x": 0.0, "y": 0.0})

    def close(self, process, h=8.0, points=24, **options):
        """Follow the beam until it lies on the contact, and press on.

        Parameters
        ----------
        process : Process
            The process.
        h : float
            Largest element [µm].
        points : int
            Number of states.
        **options
            Further arguments of `quarter()`.

        Returns
        -------
        model : nonlinear.Nonlinear
            The model of one quarter.
        electrode : nonlinear.Electrode
            The electrodes below it: a quarter of the capacitance.
        path : nonlinear.Path
            States with the mean displacement above the electrodes as the
            prescribed one; ``path.voltage`` and ``path.snap()`` give the voltages.
        """
        model = Nonlinear(self.quarter(process, h, **options))
        gap, _ = self.heights(process)
        top = process.film("poly0").thickness + (process.film("nitride").thickness if "nitride" in process.films else 0.0)
        a, b = self.electrode_centre - self.electrode_length/2, self.electrode_centre + self.electrode_length/2
        gate = Electrode(model.model, top, where=lambda x: (x[:, 0] > a) & (x[:, 0] < b))
        c = np.zeros(3*model.model.n_nodes)
        c[gate.dofs] = gate.area/gate.area.sum()
        wall = self.wall(process)
        rest = model.static(walls=[wall], steps=1)
        start = float(c @ rest.u.ravel())
        # beyond the contact the beam between it and the anchors sags further
        way = np.linspace(0, .62*gap, points + 1)[1:]
        return model, gate, model.path(c, start - way, gate, walls=[wall], start=replace(rest, factor=0.0))

    def wall(self, process):
        """The contact line as an obstacle for the bumps.

        Parameters
        ----------
        process : Process
            The process.

        Returns
        -------
        wall : nonlinear.Wall
            For `nonlinear.Nonlinear`.
        """
        top = process.film("poly0").thickness + (process.film("nitride").thickness if "nitride" in process.films else 0.0)
        low = top + self.heights(process)[1] + 1e-3
        return Wall("z", top, where=lambda x: (x[:, 2] < low) & (np.abs(x[:, 0]) < self.contact/2))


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
