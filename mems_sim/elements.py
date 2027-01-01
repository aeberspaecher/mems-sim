"""The element library: springs, combs, plates, anchors, marks.

Every function returns an `Element`: its layout, and its mechanics as centre
lines of beams, rigid plates and clamped points. Elements add up, and the
sum still knows both sides:

- `Element.layout` goes to the mask,
- `Element.frame()` gives the fast model (`frames.Frame`),
- with a process or `geometry.extrude()` the layout becomes the solid for
  `fem`.

Layer names default to the structural film ``"POLY1"`` and its anchors
``"ANCHOR1"``; pass ``layer=`` and ``anchor=`` for another process.

Springs: `beam()`, `crab_leg()`, `folded_flexure()`, `hairpin()`,
`serpentine()`, `torsion_bars()`. Plates: `plate()`, `disk_plate()`. Electrodes:
`comb_drive()`, `gap_comb()`, `electrode()`. Test structures: `ring()`,
`guckel_ring()`, `pointer()`. Service: `anchor()`, `pad()`,
`alignment_cross()`, `vernier()`, `label()`.
"""

from dataclasses import dataclass, field

import gdstk
import numpy as np

from .frames import Frame
from .geometry import loops
from .layout import Layout, Port, boolean, disk, rect


@dataclass
class Element:
    """Layout and mechanics of a part.

    Parameters
    ----------
    layout : Layout
        Polygons and ports.
    beams : list of (ndarray, float)
        Centre lines [µm] and widths [µm].
    plates : list of (list of ndarray, ndarray)
        Outlines of rigid plates and the points where beams join them.
    fixed : list of (float, float)
        Clamped points.
    """

    layout: Layout = field(default_factory=Layout)
    beams: list = field(default_factory=list)
    plates: list = field(default_factory=list)
    fixed: list = field(default_factory=list)

    def __add__(self, other):
        return Element(self.layout + other.layout, self.beams + other.beams, self.plates + other.plates,
                       self.fixed + other.fixed)

    def __radd__(self, other):
        return self if other == 0 else NotImplemented

    def transformed(self, dx=0.0, dy=0.0, angle=0.0, mirror_x=False):
        """Mirror, then rotate about the origin, then shift.

        Parameters
        ----------
        dx, dy : float
            Shift [µm].
        angle : float
            Rotation, counterclockwise [rad].
        mirror_x : bool
            Mirror first, x to -x.

        Returns
        -------
        element : Element
            A new element.
        """
        def move(p):
            return Layout({"p": [np.atleast_2d(np.asarray(p, float))]}).transformed(dx, dy, angle, mirror_x)["p"][0]
        flip = -1 if mirror_x else 1
        return Element(self.layout.transformed(dx, dy, angle, mirror_x),
                       [(move(p)[::flip], w) for p, w in self.beams],
                       [([move(q) for q in poly], move(pts)[::flip]) for poly, pts in self.plates],
                       [tuple(move(p)[0]) for p in self.fixed])

    def _rim(self, i, poly, d):
        """Area that a plate loses when every edge moves in by d."""
        known = self.__dict__.setdefault("_rims", {})
        if i not in known:
            length = corner = 0.0
            for outline, holes in loops(poly):
                for k, p in enumerate([outline, *holes]):
                    e = np.roll(p, -1, 0) - p
                    a = np.arctan2(e[:, 1], e[:, 0])
                    turn = (a - np.roll(a, 1) + np.pi) % (2*np.pi) - np.pi
                    # convex corners of the outline, and the opposite sign for holes
                    corner += np.tan(turn/2).sum()*np.sign(turn.sum())*(1 if k == 0 else -1)
                    length += np.hypot(*e.T).sum()
            known[i] = length, corner
        length, corner = known[i]
        return length*d - corner*d**2

    def frame(self, thickness, material="polySi", stress=0.0, width_loss=0.0, n=4, extra_mass=0.0):
        """The beam model of the element.

        Parameters
        ----------
        thickness : float
            Film thickness [µm].
        material : str or Material
            Film material.
        stress : float
            Biaxial residual stress [MPa].
        width_loss : float
            Amount by which every line comes out narrower than drawn [µm].
            Plates lose the mass of their rim, which counts when they have many
            holes or fingers.
        n : int
            Elements per straight beam.
        extra_mass : float
            Mass added to the first plate [kg].

        Returns
        -------
        frame : Frame
            The model.
        """
        F = Frame(thickness, material, stress)
        for p, w in self.beams:
            F.beam(p, w - width_loss, n)
        for i, (poly, pts) in enumerate(self.plates):
            lost = F.material.rho*thickness*self._rim(i, poly, width_loss/2) if width_loss else 0.0
            F.plate(poly, pts, (extra_mass if i == 0 else 0.0) - lost)
        for p in self.fixed:
            F.fix(*p)
        return F


def _strip(points, width):
    """Polygons of a line of constant width with square corners."""
    return [p.points for p in gdstk.FlexPath([tuple(p) for p in points], width, joins="miter").to_polygons()]


def _beam(points, width, layer):
    points = np.asarray(points, float)
    return Element(Layout({layer: _strip(points, width)}), beams=[(points, float(width))])


# ---------------------------------------------------------------- springs
def beam(p0, p1, width, layer="POLY1"):
    """A straight beam.

    Parameters
    ----------
    p0, p1 : (float, float)
        Ends of the centre line [µm].
    width : float
        Width [µm].
    layer : str
        Layer of the film.

    Returns
    -------
    element : Element
        The beam, held by nothing.
    """
    return _beam([p0, p1], width, layer)


def anchor(x, y, size=10.0, overlap=2.0, layer="POLY1", anchor="ANCHOR1"):
    """A square anchor that clamps the film to the substrate.

    Parameters
    ----------
    x, y : float
        Centre [µm].
    size : float or (float, float)
        Size of the film on the anchor [µm].
    overlap : float
        Distance from the film edge to the anchor hole [µm].
    layer, anchor : str
        Layers of the film and of the anchor hole.

    Returns
    -------
    element : Element
        The anchor. It clamps nothing by itself: beams end at its edge, see
        `clamp()`.
    """
    w, h = np.broadcast_to(size, 2)
    return Element(Layout({layer: [rect(x, y, w, h)], anchor: [rect(x, y, w - 2*overlap, h - 2*overlap)]}))


def clamp(x, y):
    """A clamped point of the beam model, without layout.

    Parameters
    ----------
    x, y : float
        End of a beam at the edge of an anchor [µm].

    Returns
    -------
    element : Element
        Only mechanics.
    """
    return Element(fixed=[(x, y)])


def crab_leg(x, y, shin, thigh, width, width_shin=None, size=10.0, layer="POLY1", anchor_layer="ANCHOR1"):
    """An L-shaped spring: thigh along x, then shin along y to an anchor.

    Parameters
    ----------
    x, y : float
        Where the spring leaves the plate [µm].
    shin : float
        Length along y, with the sign of the direction [µm].
    thigh : float
        Length along x, with the sign of the direction [µm].
    width : float
        Width of the thigh [µm].
    width_shin : float, optional
        Width of the shin, by default the same [µm].
    size : float
        Size of the anchor [µm].
    layer, anchor_layer : str
        Layers.

    Returns
    -------
    element : Element
        Spring with its anchor.
    """
    ws = width if width_shin is None else width_shin
    sx, sy = np.sign(thigh), np.sign(shin)
    c = (x + thigh, y)
    end = (x + thigh, y + shin)
    return (_beam([(x, y), c], width, layer) + Element(Layout({layer: [rect(*c, ws, width)]}))
            + _beam([c, end], ws, layer) + clamp(*end)
            + anchor(end[0], end[1] + sy*size/2, size, layer=layer, anchor=anchor_layer)) if sx else Element()


def folded_flexure(x, y, length, width, pitch, truss_width=None, direction=1, size=10.0, layer="POLY1",
                   anchor_layer="ANCHOR1"):
    """Half a folded flexure: two outer beams, a truss and two inner beams.

    The plate moves along x. The outer beams go from the plate along y to
    the truss, the inner ones from the truss back to an anchor between them.
    Residual stress can relax because the truss is free. To leave room for
    the anchor the inner beams are ``size + 4`` µm shorter than the outer
    ones.

    Parameters
    ----------
    x, y : float
        Middle of the plate edge at which the spring sits [µm].
    length : float
        Length of the beams [µm].
    width : float
        Width of the beams [µm].
    pitch : float
        Distance between neighbouring beams [µm]; the outer ones stand at
        ±1.5 pitch, the inner ones at ±0.5 pitch.
    truss_width : float, optional
        Width of the truss, by default 4 times the beam width [µm].
    direction : {1, -1}
        Spring above (+y) or below (-y) the plate.
    size : float
        Height of the anchor; its near edge lies 2 µm + size from the
        plate [µm].
    layer, anchor_layer : str
        Layers.

    Returns
    -------
    element : Element
        The spring with its anchor.
    """
    d, wt = direction, truss_width or 4*width
    top = y + d*length
    ya = y + d*(size + 4)                                         # edge of the anchor
    out = Element()
    for s in (-1, 1):
        out += _beam([(x + 1.5*s*pitch, y), (x + 1.5*s*pitch, top)], width, layer)
        out += _beam([(x + .5*s*pitch, top), (x + .5*s*pitch, top - d*length + d*(size + 4))], width, layer)
        # across the joints: polygons that only share an edge may stay separate
        out += Element(Layout({layer: [rect(x + 1.5*s*pitch, top, width, 1), rect(x + .5*s*pitch, top, width, 1),
                                       rect(x + .5*s*pitch, ya, width, 1)]}))
        out += clamp(x + .5*s*pitch, ya)
    nodes = [(x + q*pitch, top) for q in (-1.5, -.5, .5, 1.5)]
    truss = [rect(x, top + d*wt/2, 3*pitch + width, wt)]
    out += Element(Layout({layer: truss}), plates=[(truss, np.array(nodes))])
    return out + anchor(x, ya - d*size/2, (pitch + width + 4, size), layer=layer, anchor=anchor_layer)


def hairpin(x, y, length, pitch, width, direction=1, link=None, layer="POLY1"):
    """A beam that runs out along x and comes back: a folded spring.

    Parameters
    ----------
    x, y : float
        Where the spring leaves the plate [µm].
    length : float
        Length of both beams, negative to run along -x [µm].
    pitch : float
        Distance between them [µm].
    width : float
        Width of the beams [µm].
    direction : {1, -1}
        The second beam lies above (+y) or below the first.
    link : float, optional
        Width of the piece that joins them, by default 3 times the width
        [µm].
    layer : str
        Layer.

    Returns
    -------
    element : Element
        The spring, clamped at ``(x, y + direction*pitch)``; the anchor is
        up to the caller.
    """
    lw, s, d = link or 3*width, np.sign(length), direction
    xe = x + length
    out = _beam([(x, y), (xe, y)], width, layer) + _beam([(xe, y), (xe, y + d*pitch)], lw, layer)
    out += _beam([(xe, y + d*pitch), (x, y + d*pitch)], width, layer) + clamp(x, y + d*pitch)
    return out + Element(Layout({layer: [rect(xe, y + d*pitch/2, lw, pitch + width)]})) if s else out


def serpentine(x, y, n, span, pitch, width, direction=1, size=10.0, layer="POLY1", anchor_layer="ANCHOR1"):
    """A meander spring along y with an anchor at its end.

    Parameters
    ----------
    x, y : float
        Start at the plate [µm].
    n : int
        Number of long pieces.
    span : float
        Length of the long pieces along x [µm].
    pitch : float
        Distance between the long pieces [µm].
    width : float
        Line width [µm].
    direction : {1, -1}
        Along +y or -y.
    size : float
        Size of the anchor [µm].
    layer, anchor_layer : str
        Layers.

    Returns
    -------
    element : Element
        Spring with its anchor.
    """
    d, side = direction, 1
    pts = [(x, y), (x, y + d*pitch)]
    yy = y + d*pitch
    for i in range(n):
        pts.append((x + side*span/2, yy))
        if i < n - 1:
            yy += d*pitch
            pts.append((x + side*span/2, yy))
            side = -side
    # the last piece ends in the middle again
    pts[-1] = (x, yy)
    pts.append((x, yy + d*pitch))
    end = pts[-1]
    return (_beam(pts, width, layer) + clamp(*end)
            + anchor(end[0], end[1] + d*size/2, size, layer=layer, anchor=anchor_layer))


def torsion_bars(half_height, length, width, size=10.0, x=0.0, layer="POLY1", anchor_layer="ANCHOR1"):
    """Two bars along y that hold a tilting plate.

    Parameters
    ----------
    half_height : float
        Half the height of the plate [µm].
    length, width : float
        Length and width of each bar [µm].
    size : float
        Size of the anchors [µm].
    x : float
        Position of the axis [µm].
    layer, anchor_layer : str
        Layers.

    Returns
    -------
    element : Element
        Bars with their anchors.
    """
    out = Element()
    for s in (-1, 1):
        a, b = s*half_height, s*(half_height + length)
        out += _beam([(x, a), (x, b)], width, layer) + clamp(x, b)
        out += anchor(x, b + s*size/2, size, layer=layer, anchor=anchor_layer)
    return out


# ---------------------------------------------------------------- plates
def holes(w, h, size, pitch, margin=None, x=0.0, y=0.0):
    """Etch holes on a square grid in a rectangle.

    Parameters
    ----------
    w, h : float
        Size of the rectangle [µm].
    size, pitch : float
        Side of the holes and their distance [µm].
    margin : float, optional
        Least distance from a hole to the edge, by default ``pitch - size``.
    x, y : float
        Centre [µm].

    Returns
    -------
    polygons : list of ndarray
        The holes.
    """
    margin = pitch - size if margin is None else margin
    nx, ny = (int(np.floor((q - 2*margin - size)/pitch + 1e-9)) + 1 for q in (w, h))
    return [rect(x + (i - (nx - 1)/2)*pitch, y + (j - (ny - 1)/2)*pitch, size, size)
            for i in range(nx) for j in range(ny)]


def plate(w, h, attach=(), hole=0.0, pitch=0.0, x=0.0, y=0.0, extra=(), layer="POLY1"):
    """A rectangular plate, perforated if it has to be freed by etching.

    Parameters
    ----------
    w, h : float
        Size [µm].
    attach : array, shape (k, 2)
        Points where beams join it [µm].
    hole, pitch : float
        Side and distance of the etch holes [µm], 0 for none.
    x, y : float
        Centre [µm].
    extra : sequence of polygons
        Parts that move with the plate, e.g. comb fingers.
    layer : str
        Layer.

    Returns
    -------
    element : Element
        The plate.
    """
    poly = [rect(x, y, w, h)]
    if hole:
        poly = boolean(poly, holes(w, h, hole, pitch, x=x, y=y), "not")
    poly = poly + list(extra)
    return Element(Layout({layer: poly}), plates=[(poly, np.asarray(attach, float).reshape(-1, 2))])


def disk_plate(radius, attach=(), x=0.0, y=0.0, n=96, layer="POLY1"):
    """A round plate, e.g. a mirror.

    Parameters
    ----------
    radius : float
        Radius [µm].
    attach : array, shape (k, 2)
        Points where beams join it [µm].
    x, y : float
        Centre [µm].
    n : int
        Vertices of the circle.
    layer : str
        Layer.

    Returns
    -------
    element : Element
        The plate.
    """
    poly = disk(x, y, radius, n=n)
    return Element(Layout({layer: poly}), plates=[(poly, np.asarray(attach, float).reshape(-1, 2))])


# ---------------------------------------------------------------- electrodes
def comb_drive(n, length, width, gap, overlap, x=0.0, y=0.0, direction=1, spine=8.0, layer="POLY1",
               anchor_layer="ANCHOR1"):
    """Interdigitated comb: force along the fingers, independent of position.

    Parameters
    ----------
    n : int
        Number of moving fingers.
    length, width : float
        Length and width of the fingers [µm].
    gap : float
        Gap between neighbouring fingers [µm].
    overlap : float
        Overlap of the fingers at rest [µm].
    x, y : float
        Middle of the edge the moving fingers start from [µm].
    direction : {1, -1}
        Fingers along +y or -y.
    spine : float
        Width of the bar that joins the fixed fingers [µm].
    layer, anchor_layer : str
        Layers.

    Returns
    -------
    moving : list of ndarray
        Moving fingers, for ``plate(extra=...)``.
    fixed : Element
        Fixed comb with its anchor and the port ``"comb"``.
    """
    d, pitch = direction, 2*(width + gap)
    xm = x + (np.arange(n) - (n - 1)/2)*pitch
    moving = [rect(q, y + d*length/2, width, length) for q in xm]
    xf = x + (np.arange(n + 1) - n/2)*pitch
    tip = y + d*(length - overlap)
    base = tip + d*length
    # half a micrometre into the bar: polygons that only share an edge may stay separate
    fingers = [rect(q, (tip + base)/2 + d*.25, width, length + .5) for q in xf]
    w = n*pitch + width
    bar = rect(x, base + d*spine/2, w, spine)
    fixed = Element(Layout({layer: fingers + [bar], anchor_layer: [rect(x, base + d*spine/2, w - 4, spine - 4)]},
                           {"comb": Port(x, base + d*spine, d*np.pi/2)}))
    return moving, fixed


def gap_comb(n, length, width, gap, gap_back, overlap, x=0.0, y=0.0, side=1, pad=9.0, layer="POLY1",
             anchor_layer="ANCHOR1", bus="POLY0", clearance=2.0):
    """Differential gap-closing comb: the plate moves along y, fingers along x.

    Every moving finger stands between two fixed ones on separate
    electrodes: one gap closes while the other opens.

    Parameters
    ----------
    n : int
        Number of moving fingers.
    length, width : float
        Length and width of the fingers [µm].
    gap : float
        Gap to both fixed fingers of the same cell [µm].
    gap_back : float
        Gap between the fixed fingers of neighbouring cells [µm].
    overlap : float
        Overlap of the fingers [µm].
    x, y : float
        Middle of the plate edge the fingers start from [µm].
    side : {1, -1}
        Fingers along +x or -x.
    pad : float
        Side of the anchor of each fixed finger [µm].
    layer, anchor_layer : str
        Layers.
    bus : str or None
        Layer of the lines that join the fingers of each electrode below
        their anchors.
    clearance : float
        Least distance between the pads and passing fingers [µm].

    Returns
    -------
    moving : list of ndarray
        Moving fingers.
    fixed : Element
        Both electrodes with their anchors and lines. The ports
        ``"upper"`` and ``"lower"`` are the upper ends of the two lines.
    """
    pitch = 3*width + 2*gap + gap_back
    yc = y + (np.arange(n) - (n - 1)/2)*pitch
    s = side
    moving = [rect(x + s*length/2, q, length, width) for q in yc]
    x0 = x + s*(length - overlap)
    tall = min(pad, pitch - width - 2*clearance)                     # height of an anchor pad
    if tall < 7:
        raise ValueError("the cells are too short for the anchor pads of the fixed fingers: increase gap_back")
    fingers, posts, lines, ports = [], [], [], {}
    for sign, name, shift in ((1, "upper", 0.0), (-1, "lower", pad + 3.0)):
        far = x + s*(length + 4 + shift)
        for q in yc:
            fingers.append(rect((x0 + far)/2 + s*.25, q + sign*(width + gap), abs(far - x0) + .5, width))
            # the long fingers of the lower electrode pass between the pads of the upper one
            yp = q + pitch/2 - (width + gap) if name == "upper" else q - (width + gap)
            fingers.append(rect(far + s*pad/2, yp, pad, tall))
            posts.append(rect(far + s*pad/2, yp, pad - 4, tall - 4))
        bottom, top = yc[0] - pitch/2, yc[-1] + pitch/2
        lines.append(rect(far + s*pad/2, (bottom + top)/2, pad, top - bottom))
        ports[name] = Port(far + s*pad/2, top, np.pi/2)
    layers = {layer: fingers, anchor_layer: posts}
    if bus:
        layers[bus] = lines
    return moving, Element(Layout(layers, ports))


def electrode(w, h, x=0.0, y=0.0, layer="POLY0"):
    """A rectangular electrode below the structure.

    Parameters
    ----------
    w, h : float
        Size [µm].
    x, y : float
        Centre [µm].
    layer : str
        Layer.

    Returns
    -------
    element : Element
        Only layout.
    """
    return Element(Layout({layer: [rect(x, y, w, h)]}))


# ---------------------------------------------------------------- test structures
def _arc(x, y, radius, n):
    a = np.linspace(0, 2*np.pi, n + 1)
    p = np.c_[x + radius*np.cos(a), y + radius*np.sin(a)]
    p[-1] = p[0]
    return p


def guckel_ring(radius, width, beam_width=None, size=14.0, x=0.0, y=0.0, n=48, layer="POLY1",
                anchor_layer="ANCHOR1"):
    """Ring with a crossbar: shows tensile stress by buckling of the bar.

    The ring is anchored at its two points on the x axis, the bar runs along
    y. Tension pulls the anchored points apart, the ring becomes oval and
    squeezes the bar. That needs a ring much stiffer than the bar.

    Parameters
    ----------
    radius : float
        Mean radius [µm].
    width : float
        Width of the ring [µm].
    beam_width : float, optional
        Width of the crossbar, by default that of the ring [µm].
    size : float
        Size of the anchors [µm].
    x, y : float
        Centre [µm].
    n : int
        Straight pieces of the ring, a multiple of 4.
    layer, anchor_layer : str
        Layers.

    Returns
    -------
    element : Element
        The ring.
    """
    wb = beam_width or width
    c = _arc(x, y, radius, n)
    ring_ = disk(x, y, radius + width/2, radius - width/2, n)
    out = Element(Layout({layer: ring_}), beams=[(c, float(width))])
    out += _beam([(x, y - radius), (x, y + radius)], wb, layer)
    for s in (-1, 1):
        px = x + s*radius
        out += clamp(px, y) + anchor(px + s*(size/2 - width/2), y, size, layer=layer, anchor=anchor_layer)
    return out


def pointer(length, width, offset, arm, arm_width=None, size=14.0, x=0.0, y=0.0, layer="POLY1",
            anchor_layer="ANCHOR1"):
    """Rotating strain gauge: two offset beams turn a pointer.

    The beams lie along x, one from the left at y + offset/2, one from the
    right at y - offset/2. When they expand or shrink they turn the pointer,
    which reaches along +y.

    Parameters
    ----------
    length, width : float
        Length and width of the two beams [µm].
    offset : float
        Distance between their centre lines [µm].
    arm : float
        Length of the pointer from the middle [µm].
    arm_width : float, optional
        Width of the pointer, by default that of the beams [µm].
    size : float
        Size of the anchors [µm].
    x, y : float
        Centre [µm].
    layer, anchor_layer : str
        Layers.

    Returns
    -------
    element : Element
        The gauge with the port ``"tip"``.
    """
    wa = arm_width or width
    out = _beam([(x, y - offset/2), (x, y + offset/2), (x, y + arm)], wa, layer)
    for s, yy in ((-1, y + offset/2), (1, y - offset/2)):
        end = x + s*length
        out += _beam([(end, yy), (x, yy)], width, layer) + clamp(end, yy)
        out += anchor(end + s*size/2, yy, size, layer=layer, anchor=anchor_layer)
    out.layout.ports["tip"] = Port(x, y + arm, np.pi/2)
    return out


# ---------------------------------------------------------------- service
def pad(x, y, size=80.0, to=None, trace=10.0, line="POLY0",
        stack=(("ANCHOR1", 4.0), ("POLY1", 2.0), ("POLY1_POLY2_VIA", 5.0), ("POLY2", 3.0), ("METAL", 6.0)),
        name=None):
    """A bond pad on a buried line.

    Parameters
    ----------
    x, y : float
        Centre [µm].
    size : float
        Side of the pad on the layer of the line [µm].
    to : sequence of (float, float), optional
        Corners of the line from the pad to its end [µm].
    trace : float
        Width of the line [µm].
    line : str
        Layer of the line.
    stack : sequence of (str, float)
        Layers above it, with their distance from the edge [µm].
    name : str, optional
        What the pad connects to, for figures.

    Returns
    -------
    element : Element
        Only layout.
    """
    L = {line: [rect(x, y, size, size)]}
    for k, m in stack:
        L[k] = [rect(x, y, size - 2*m, size - 2*m)]
    if to is not None:
        L[line] = L[line] + _strip([(x, y)] + [tuple(p) for p in to], trace)
    return Element(Layout(L, contacts={name: (x, y)} if name else {}))


def alignment_cross(x, y, size=100.0, width=10.0, clearance=4.0, inner="POLY0", outer="POLY1"):
    """Cross in one layer inside a cross-shaped window of the next.

    Parameters
    ----------
    x, y : float
        Centre [µm].
    size, width : float
        Length and width of the arms [µm].
    clearance : float
        Gap between the cross and the window [µm].
    inner, outer : str
        Layer of the cross and of the plate with the window.

    Returns
    -------
    element : Element
        Only layout.
    """
    cross = [rect(x, y, size, width), rect(x, y, width, size)]
    c = 2*clearance
    window = [rect(x, y, size + c, width + c), rect(x, y, width + c, size + c)]
    frame = boolean([rect(x, y, size + 6*c, size + 6*c)], window, "not")
    return Element(Layout({inner: boolean(cross, [], "or"), outer: frame}))


def vernier(x, y, n=5, pitch=10.0, step=0.2, width=4.0, length=20.0, lower="POLY0", upper="POLY1"):
    """Two scales that read the overlay error between two layers.

    The upper scale has a slightly larger pitch. The line that matches gives
    the misalignment along x: line k means k times `step`.

    Parameters
    ----------
    x, y : float
        Centre [µm].
    n : int
        Lines on each side of the middle.
    pitch : float
        Pitch of the lower scale [µm].
    step : float
        Difference of the pitches, the resolution [µm].
    width, length : float
        Size of the lines [µm].
    lower, upper : str
        Layers.

    Returns
    -------
    element : Element
        Only layout.
    """
    k = np.arange(-n, n + 1)
    grow = np.where(k % 5 == 0, 1.5, 1.0)
    return Element(Layout({
        lower: [rect(x + i*pitch, y - 1 - g*length/2, width, g*length) for i, g in zip(k, grow)],
        upper: [rect(x - i*(pitch + step), y + 1 + g*length/2, width, g*length) for i, g in zip(k, grow)]}))


def label(text, x, y, size=20.0, layer="POLY1"):
    """Text as polygons.

    Parameters
    ----------
    text : str
        The text.
    x, y : float
        Lower left corner [µm].
    size : float
        Height of a line [µm].
    layer : str
        Layer.

    Returns
    -------
    element : Element
        Only layout.
    """
    return Element(Layout({layer: [p.points for p in gdstk.text(text, size, (x, y))]}))
