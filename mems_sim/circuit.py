"""Equivalent circuits: conductors, resistance and parasitic capacitance from the masks.

`extract()` reads a layout and its process and finds the conductors (nets),
what connects them and what couples them:

- films that touch belong to one conductor; its name comes from the bond pad
  on it (`Layout.contacts`),
- **overlap**: conductors on top of each other, with all insulating films in
  between, as plate capacitors,
- **sidewall**: edges of a film that face each other across a gap,
- **fringe**: the field from an edge to the conductor below, beyond the plate
  capacitor. Both edge terms come from field solutions of the cross section
  (`electrostatics.CrossSection`) with the true widths, gap and films below,
- **resistance** of lines, springs and electrodes from the current in the
  films, each as a sheet.

`Extraction.circuit()` makes a `Circuit` from it: every line becomes a
resistor with its capacitance split between both ends, and a
`rom.ReducedModel` with one mode, or a `rom.CoupledModel` with several, adds
the moving capacitors and the mechanics. A circuit goes to SPICE in two forms,
`Circuit.to_spice()` with the nonlinear transducers, and
`Circuit.small_signal()` with plain R, L, C and controlled sources around a
bias, one branch per mode. `Circuit.draw()` draws the schematic.

Left out: inductance, the resistance of contacts and of the wafer, corners
in three dimensions, edges that face each other in different films, and any
change of the parasitics with the motion.
"""

import re
import warnings
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from . import electrostatics as es, materials
from .rom import CoupledModel
from .geometry import _interior, loops
from .layout import area, boolean, inside, offset
from .units import EPS0, G

KINDS = ("overlap", "sidewall", "fringe")


def node_name(text):
    """A name that SPICE accepts.

    Parameters
    ----------
    text : str
        E.g. the name of a bond pad.

    Returns
    -------
    name : str
        Lower case letters, digits and underscores; a plus or minus at the
        end becomes ``"plus"`` or ``"minus"``.
    """
    s = re.sub(r"[-−–]\s*$", " minus", str(text).strip()).replace("+", " plus ")
    s = re.sub(r"[^0-9a-z]+", "_", s.lower()).strip("_")
    return s if s and not s[0].isdigit() else "n" + s


@dataclass(frozen=True)
class Implant:
    """A doped layer at the surface of a film, isolated from it by its junction.

    Parameters
    ----------
    mask : str
        Mask layer of the implant.
    sheet : float
        Sheet resistance [Ω].
    host : str
        Film it lies in.
    capacitance : float
        Capacitance of the junction per area [pF/µm²].
    """

    mask: str
    sheet: float
    host: str = "device"
    capacitance: float = 0.0


@dataclass(eq=False)
class Net:
    """One conductor.

    Parameters
    ----------
    name : str
        Name for SPICE, see `node_name()`.
    films : dict of str to list of ndarray
        Its polygons in each film.
    contacts : dict of str to (float, float)
        Bond pads on it, as named in the layout.
    """

    name: str
    films: dict
    contacts: dict = field(default_factory=dict)

    @property
    def label(self):
        """Name for figures."""
        return " ".join(next(iter(self.contacts), self.name).split())


@dataclass(eq=False)
class Coupling:
    """Capacitance between two conductors at one place.

    Parameters
    ----------
    a, b : str
        Names of the nets.
    film_a, film_b : str
        The films in which the field ends.
    kind : {"overlap", "sidewall", "fringe"}
        Where it comes from.
    C : float
        Capacitance [pF].
    polygons : list of ndarray
        The overlap.
    points, values : ndarray, shape (n, 2) and (n,)
        Middle of each piece of an edge [µm] and its share [pF].
    """

    a: str
    b: str
    film_a: str
    film_b: str
    kind: str
    C: float
    polygons: list = field(default_factory=list)
    points: np.ndarray | None = None
    values: np.ndarray | None = None


# ---------------------------------------------------------------- extraction
def extract(layout, process, names=None, implants=None, fringe=True, reach=None, **build):
    """Find the conductors of a layout and the capacitance between them.

    Parameters
    ----------
    layout : Layout
        The masks.
    process : Process
        The films; those with a resistivity conduct.
    names : dict of str to (float, float), optional
        Further contacts, by a point on the conductor [µm].
    implants : dict of str to Implant, optional
        Doped layers by name.
    fringe : bool
        Solve for the field at the edges. Without it sidewalls count as plate
        capacitors and there is no fringe.
    reach : float, optional
        Largest gap of a sidewall capacitor [µm], by default 20 or four film
        thicknesses, whichever is more.
    **build
        Further arguments of `Process.stacks()`.

    Returns
    -------
    extraction : Extraction
        Conductors and couplings.
    """
    implants = implants or {}
    regions = process.stacks(layout, **build)
    eps, sheet = {"substrate": None}, {"substrate": 0.0}
    for f in process.films:
        s = process.film(f)
        eps[f] = materials.get(s.material).eps_r
        if s.resistivity is not None:
            sheet[f] = s.resistivity/s.thickness
    for name, m in implants.items():
        if m.host not in sheet:
            raise ValueError(f"the host {m.host!r} of the implant {name!r} does not conduct")
        regions = _implant(regions, name, layout[m.mask], m.host, implants)
        sheet[name] = m.sheet
    regions = [(p, s, _boxes(p)) for p, s in regions]

    # conductors: the connected pieces of each film, joined where films touch
    shapes = {}
    for p, s, _ in regions:
        for f in dict.fromkeys(q[0] for q in s if q[0] in sheet):
            shapes.setdefault(f, []).extend(p)
    pieces = [(f, [q]) for f, p in shapes.items() for q in offset(p, 2e-3)]
    boxes = _boxes([p[0] for _, p in pieces])
    parent = list(range(len(pieces)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def piece(f, xy):
        """Number of the piece of a film at a point, or None."""
        for i in np.nonzero(_hit(boxes, [*xy, *xy]))[0]:
            if pieces[i][0] == f and inside([xy], pieces[i][1])[0]:
                return i
        return None
    touch = {}
    for p, s, _ in regions:
        for (f, _, top), (g, low, _) in zip(s[:-1], s[1:]):
            if f in sheet and g in sheet and low - top < 1e-6 and not _junction(f, g, implants):
                touch.setdefault((f, g), []).extend(p)
    for (f, g), p in touch.items():
        for q in p:
            xy = _interior(q)
            i, j = piece(f, xy), piece(g, xy)
            if i is not None and j is not None:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(len(pieces)):
        groups.setdefault(root(i), []).append(i)

    # names, from the contacts on the top film at their place
    found, used = {}, set()
    for text, xy in {**layout.contacts, **(names or {})}.items():
        xy = tuple(float(q) for q in xy)
        stack = next((s for p, s, _ in regions if inside([xy], p)[0]), ())
        top = next((f for f, *_ in reversed(stack) if f in sheet), None)
        i = None if top in (None, "substrate") else piece(top, xy)
        if i is None:
            warnings.warn(f"there is no conductor at the contact {text!r}", stacklevel=2)
        else:
            found.setdefault(root(i), {})[text] = xy
    order = ["substrate"] + process.films
    for name, m in implants.items():
        order.insert(order.index(m.host) + 1, name)
    nets, count = [], {}
    for r, members in groups.items():
        films = {}
        for i in sorted(members, key=lambda i: order.index(pieces[i][0])):
            films.setdefault(pieces[i][0], []).extend(pieces[i][1])
        contacts = found.get(r, {})
        base = [f for f in films if f in ("substrate", "handle")]
        if contacts:
            name = node_name(next(iter(contacts)))
        elif base:
            name = "substrate"
        else:
            name = node_name(max(films, key=order.index))
        same = name
        while name in used:
            count[same] = count.get(same, 1) + 1
            name = f"{same}_{count[same]}"
        used.add(name)
        nets.append(Net(name, films, contacts))
    first = [*layout.contacts, *(names or {})]
    nets.sort(key=lambda n: (min((first.index(c) for c in n.contacts), default=len(first)), n.name))

    out = Extraction({n.name: n for n in nets}, [], sheet, touch)
    _overlaps(out, regions, sheet, eps, implants)
    for f in shapes:
        if f not in ("substrate", "handle") and f not in implants:
            t = process.film(f).thickness
            _edges(out, regions, f, t, sheet, eps, fringe, reach or max(20.0, 4*t))
    return out


def _implant(regions, name, mask, host, implants):
    """Put a doped layer of no thickness on top of its host."""
    out = []
    for p, s in regions:
        at = max((i for i, q in enumerate(s) if q[0] == host), default=None)
        hit = boolean(p, mask, "and") if at is not None and len(mask) else []
        if not hit:
            out.append((p, s))
            continue
        z = s[at][2]
        while at + 1 < len(s) and s[at + 1][0] in implants:
            at += 1
        out.append((hit, s[:at + 1] + ((name, z, z),) + s[at + 1:]))
        rest = boolean(p, mask, "not")
        if rest:
            out.append((rest, s))
    return out


def _junction(f, g, implants):
    return g in implants and implants[g].host == f


def _boxes(polygons):
    return np.array([[*p.min(0), *p.max(0)] for p in polygons]) if len(polygons) else np.zeros((0, 4))


def _hit(boxes, box):
    """Which boxes meet another one."""
    return ((boxes[:, 0] <= box[2]) & (boxes[:, 2] >= box[0]) & (boxes[:, 1] <= box[3]) & (boxes[:, 3] >= box[1]))


def _overlaps(out, regions, sheet, eps, implants):
    """Plate capacitors between conductors on top of each other."""
    by_film = {}
    for n in out.nets.values():
        for f, p in n.films.items():
            by_film.setdefault(f, []).append((n.name, p, _boxes(p)))

    def split(p, f):
        """The part of polygons on each net of a film."""
        b = _boxes(p)
        b = [*b[:, :2].min(0), *b[:, 2:].max(0)]
        for name, q, boxes in by_film[f]:
            near = np.nonzero(_hit(boxes, b))[0]
            r = boolean(p, [q[i] for i in near], "and") if len(near) else []
            if r:
                yield name, r
    found = {}
    for p, s, _ in regions:
        at = [i for i, q in enumerate(s) if q[0] in sheet]
        for i, j in zip(at[:-1], at[1:]):
            (f, _, z0), (g, z1, _) = s[i], s[j]
            if _junction(f, g, implants):
                density = implants[g].capacitance
            elif z1 - z0 < 1e-6:
                continue
            else:
                density = EPS0/_electrical_height(s[i + 1:j], z0, z1, eps)
            if not density:
                continue
            for a, pa in split(p, f):
                for b, pb in split(pa, g):
                    if a != b:
                        found.setdefault((b, a, g, f), []).append((area(pb)*density, pb))
    for (b, a, g, f), v in found.items():
        out.couplings.append(Coupling(b, a, g, f, "overlap", sum(c for c, _ in v), [q for _, p in v for q in p]))


def _electrical_height(between, z0, z1, eps):
    """Thickness over permittivity of all that lies between two conductors."""
    solid = sum(b - a for _, a, b in between)
    return sum((b - a)/eps[f] for f, a, b in between) + (z1 - z0 - solid)


def _outline(polygons):
    """Edges of polygons: start, end and outward normal."""
    P, Q, N = [], [], []
    for outer, holes in loops(polygons):
        for p, sign in [(outer, 1)] + [(h, -1) for h in holes]:
            q = np.roll(p, -1, 0)
            turn = np.sign(np.sum(p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0]))*sign
            d = q - p
            L = np.linalg.norm(d, axis=1)
            k = L > 1e-3
            P.append(p[k])
            Q.append(q[k])
            N.append(turn*np.c_[d[k, 1], -d[k, 0]]/L[k, None])
    return np.concatenate(P), np.concatenate(Q), np.concatenate(N)


def _edges(out, regions, film, thickness, sheet, eps, fringe, reach):
    """Sidewall and fringe capacitance of all edges of a film."""
    nets = [n for n in out.nets.values() if film in n.films]
    edges = [_outline(offset(n.films[film], -2e-3)) for n in nets]
    P, Q, N = (np.concatenate([e[i] for e in edges]) for i in range(3))
    owner = np.repeat(np.arange(len(nets)), [len(e[0]) for e in edges])
    far = 1e9
    rows = []                                        # x, y, nx, ny, length, gap, own width, other width, owner, other
    for i in range(len(P)):
        L = np.linalg.norm(Q[i] - P[i])
        t, n = (Q[i] - P[i])/L, N[i]
        turn = N @ n
        sa, sb = (P - P[i]) @ t, (Q - P[i]) @ t
        da, db = (P - P[i]) @ n, (Q - P[i]) @ n
        lo, hi = np.minimum(sa, sb), np.maximum(sa, sb)
        near = (np.minimum(da, db) < 2*reach) & (np.maximum(da, db) > -2*reach) & (hi > 1e-3) & (lo < L - 1e-3) \
            & (np.abs(turn) > .05)
        k = np.nonzero(near)[0]
        cuts = np.unique(np.round(np.clip(np.r_[0, L, lo[k], hi[k]], 0, L), 3))
        cuts = np.r_[cuts[:-1][np.diff(cuts) > 2e-3], L]
        cuts[0] = 0
        # long pieces are divided, so that their place on a line is known
        cuts = np.concatenate([np.linspace(a, b, int((b - a)//20) + 2)[:-1] for a, b in zip(cuts[:-1], cuts[1:])] + [[L]])
        mid, size = (cuts[1:] + cuts[:-1])/2, np.diff(cuts)
        over = (lo[k] < mid[:, None]) & (hi[k] > mid[:, None])
        with np.errstate(divide="ignore", invalid="ignore"):
            d = da[k] + (mid[:, None] - sa[k])/(sb[k] - sa[k])*(db[k] - da[k])
        ahead = np.where(over & (turn[k] < 0) & (d > 1e-3), d, far)
        behind = np.where(over & (turn[k] < 0) & (d < -1e-3) & (owner[k] == owner[i]), -d, far)
        if not len(k):
            ahead = behind = np.full((len(mid), 1), far)
            k = np.array([i])
            d, over = ahead, np.zeros((len(mid), 1), bool)
        j = ahead.argmin(1)
        gap = ahead[np.arange(len(mid)), j]
        other = np.where(gap < reach, owner[k[j]], -1)
        back = np.where(over & (turn[k] > 0) & (d > gap[:, None]), d - gap[:, None], far).min(1)
        for m in range(len(mid)):
            x = P[i] + mid[m]*t
            rows.append((*x, *n, size[m], min(gap[m], reach), behind[m].min(), back[m], owner[i], other[m]))
    if not rows:
        return
    R = np.array(rows)
    xy, n, length, gap = R[:, :2], R[:, 2:4], R[:, 4], R[:, 5]
    me, other = R[:, 8].astype(int), R[:, 9].astype(int)
    # what lies below, just outside the edge
    stack_in = _stack_at(regions, xy - 1e-2*n)
    outside = xy + n*np.minimum(gap/2, 1.0)[:, None]
    stack_out = _stack_at(regions, outside)
    below, films = np.full(len(R), -1), [()]*len(R)
    everyone = list(out.nets.values())
    ask = {}
    for i, (a, b) in enumerate(zip(stack_in, stack_out)):
        z = next((q[1] for q in a if q[0] == film), None)
        if z is None:
            continue
        under = [q for q in b if q[2] <= z + 1e-6]
        at = next((u for u in range(len(under) - 1, -1, -1) if under[u][0] in sheet), None)
        if at is None:
            continue
        g, _, top = under[at]
        layers = tuple((round(q[2] - q[1], 3), eps[q[0]]) for q in under[at + 1:])
        films[i] = layers + ((round(z - top - sum(q[0] for q in layers), 3), 1.0),)
        ask.setdefault(g, []).append(i)
    ground = {}
    for g, idx in ask.items():
        for k, net in enumerate(everyone):
            if g in net.films:
                hit = inside(outside[idx], net.films[g])
                for i in np.array(idx)[hit]:
                    below[i], ground[i] = k, g
    side, down = {}, {}
    for i in range(len(R)):
        height = sum(q[0] for q in films[i])
        own = [n.name for n in nets]
        b = own[other[i]] if other[i] >= 0 else None
        a = own[me[i]]
        g = everyone[below[i]].name if below[i] >= 0 else None
        if (b is None or b == a) and (g is None or g == a or not fringe):
            continue
        if fringe and (g is None or height > .02):
            cap = 3*(thickness + min(height, 10*thickness))
            widths = [_digits(min(q/2, cap)) for q in (R[i, 6], R[i, 7])]
            Cs, Cg = _pattern(widths[0], _digits(gap[i]), widths[1] if b else None, _digits(thickness), films[i])
        else:
            Cs, Cg = EPS0*thickness/gap[i], 0.0
        if b is not None and b != a:
            # each of the two edges that face each other adds its half
            side.setdefault(tuple(sorted((a, b))), []).append((xy[i] + n[i]*gap[i]/2, Cs*length[i]/2))
        if g is not None and g != a:
            down.setdefault((a, g, ground[i]), []).append((xy[i], Cg*length[i]))
    for (a, b), v in side.items():
        c = np.array([q[1] for q in v])
        out.couplings.append(Coupling(a, b, film, film, "sidewall", float(c.sum()), [], np.array([q[0] for q in v]), c))
    for (a, b, g), v in down.items():
        c = np.array([q[1] for q in v])
        out.couplings.append(Coupling(a, b, film, g, "fringe", float(c.sum()), [], np.array([q[0] for q in v]), c))


def _digits(x):
    return float(f"{x:.3g}")


def _stack_at(regions, xy):
    """The films at points."""
    out = [()]*len(xy)
    left = np.arange(len(xy))
    for p, s, b in regions:
        q = xy[left]
        near = ((q[:, 0] >= b[:, 0].min()) & (q[:, 0] <= b[:, 2].max()) & (q[:, 1] >= b[:, 1].min())
                & (q[:, 1] <= b[:, 3].max()))
        hit = np.zeros(len(left), bool)
        hit[near] = inside(q[near], p)
        for i in left[hit]:
            out[i] = s
        left = left[~hit]
        if not len(left):
            break
    return out


@lru_cache(4096)
def _pattern(own, gap, other, thickness, below):
    """Capacitance per length of an edge, from the field in its cross section.

    Parameters
    ----------
    own, other : float
        Half widths of the line and of the one that faces it [µm]; mirrors
        stand there. Without `other` the mirror stands at the end of the gap.
    gap, thickness : float
        [µm].
    below : tuple of (float, float)
        Thickness and permittivity of the layers down to the next conductor,
        empty if there is none.

    Returns
    -------
    side, fringe : float
        To the neighbour, and to the conductor below beyond the plate
        capacitor of the half width [pF/µm].
    """
    height = sum(t for t, _ in below)
    size = thickness + min(gap, 4*thickness) + min(own, 4*thickness)
    z = height if below else 4*size
    right = own + gap + (other or 0.0)
    lines = {"a": [(0, z, own, z + thickness)]}
    if other is not None:
        lines["b"] = [(own + gap, z, right, z + thickness)]
    layers, at = [], 0.0
    for t, e in below:
        if e != 1 and t > 0:
            layers.append((0, at, right, at + t, e))
        at += t
    fine = min([gap, thickness, own] + [t for t, _ in below if t > 0] + ([other] if other else []))/5
    s = es.CrossSection(lines, (0, 0, right, z + thickness + 4*size), ground=("bottom",) if below else (),
                        dielectrics=layers, h=fine)
    C = s.capacitance_matrix()
    plate = EPS0*own/sum(t/e for t, e in below) if below else 0.0
    return (-float(C[0, 1]) if other is not None else 0.0), (max(float(C[0].sum()) - plate, 0.0) if below else 0.0)


# ---------------------------------------------------------------- result
@dataclass(eq=False)
class Extraction:
    """Conductors of a layout and the capacitance between them.

    Parameters
    ----------
    nets : dict of str to Net
        The conductors.
    couplings : list of Coupling
        Capacitance between them, by place and origin.
    sheet : dict of str to float
        Sheet resistance of each conducting film [Ω].
    touch : dict of (str, str) to list of ndarray
        Where two films touch.
    """

    nets: dict
    couplings: list
    sheet: dict
    touch: dict

    def __post_init__(self):
        self._sheets = {}

    def net(self, name):
        """A conductor by its name, or by the name of a contact on it.

        Parameters
        ----------
        name : str
            Name of the net or of the contact.

        Returns
        -------
        net : Net
            The conductor.
        """
        if name in self.nets:
            return self.nets[name]
        for n in self.nets.values():
            if name in n.contacts or node_name(name) in [n.name] + [node_name(c) for c in n.contacts]:
                return n
        raise KeyError(f"there is no conductor {name!r}, only {', '.join(self.nets)}")

    def capacitance(self, a, b=None, kind=None):
        """Capacitance between two conductors, or of one to all others.

        Parameters
        ----------
        a, b : str
            Names; without b the sum over all others.
        kind : {"overlap", "sidewall", "fringe"}, optional
            Only this part.

        Returns
        -------
        C : float
            Capacitance [pF].
        """
        a = self.net(a).name
        b = None if b is None else self.net(b).name
        return float(sum(c.C for c in self.couplings if a in (c.a, c.b) and (b is None or b in (c.a, c.b))
                         and kind in (None, c.kind)))

    def matrix(self):
        """Capacitances between all conductors.

        Returns
        -------
        names : list of str
            The conductors.
        C : ndarray, shape (n, n)
            Capacitance between each two [pF], positive, zero on the
            diagonal.
        """
        names = list(self.nets)
        C = np.zeros((len(names), len(names)))
        for c in self.couplings:
            i, j = names.index(c.a), names.index(c.b)
            C[i, j] += c.C
            C[j, i] += c.C
        return names, C

    def table(self, least=0.0):
        """Capacitances by pair, the largest first.

        Parameters
        ----------
        least : float
            Leave out pairs below this [pF].

        Returns
        -------
        rows : list of dict
            Keys ``a``, ``b``, ``C``, ``overlap``, ``sidewall``, ``fringe``
            [pF].
        """
        rows = {}
        for c in self.couplings:
            k = tuple(sorted((c.a, c.b), key=list(self.nets).index))
            r = rows.setdefault(k, {"a": k[0], "b": k[1], "C": 0.0, **dict.fromkeys(KINDS, 0.0)})
            r["C"] += c.C
            r[c.kind] += c.C
        return sorted((r for r in rows.values() if r["C"] >= least), key=lambda r: -r["C"])

    # ------------------------------------------------------------ resistance
    def _sheet(self, name):
        net = self.net(name)
        if net.name not in self._sheets:
            self._sheets[net.name] = _Sheet(net, self.sheet, self.touch)
        return self._sheets[net.name]

    def resistance(self, name, a=None, b=None):
        """Resistance within one conductor.

        Parameters
        ----------
        name : str
            The conductor.
        a, b : str or (float, float), optional
            Contact or point [µm]; by default the first two contacts, or the
            only one and the capacitance of the net: then the value is the
            series resistance that this spread capacitance shows from the
            pad.

        Returns
        -------
        R : float
            Resistance [Ω].
        """
        net, s = self.net(name), self._sheet(name)
        contacts = list(net.contacts)
        if b is None and len(contacts) < 2 and (a is None or a in contacts):
            return s.series(net.contacts[contacts[0]], self._weights(net.name))[0]
        ends = [net.contacts.get(q, q) for q in (contacts[0] if a is None else a, contacts[1] if b is None else b)]
        phi = s.harmonic(ends)
        return 1/s.current(phi)[0, 0] if len(ends) == 2 else np.inf

    def _weights(self, name, partners=None, kinds=KINDS):
        """Capacitance at each cell of a net, towards some other nets."""
        s, w = self._sheet(name), 0.0
        for c in self.couplings:
            other = c.b if c.a == name else c.a if c.b == name else None
            if other and (partners is None or other in partners) and c.kind in kinds:
                w = w + s.spread(c, c.film_a if c.a == name else c.film_b)
        return w if np.ndim(w) else np.ones(s.n)/s.n

    # ------------------------------------------------------------ circuit
    def circuit(self, rom=None, electrodes=None, mass=None, least=1e-5, name="sensor"):
        """The equivalent circuit.

        A conductor with one pad becomes a resistor between the pad and an
        inner node, and its capacitance is shared between both as the
        voltage falls along it. With several pads there is a resistor
        between each two of them. The substrate is one node.

        Parameters
        ----------
        rom : ReducedModel or CoupledModel, optional
            Mechanics and moving capacitors. What the extraction finds
            between mass and electrode beyond them is a fixed capacitor. All
            moving parts of a coupled model are one conductor.
        electrodes : dict of str to str or list of str, optional
            Conductors of each electrode of the model, by default those of
            the same name. Several conductors share the capacitor as their
            extracted capacitances, in a coupled model each of its parts. Where they pull
            at different places, make them electrodes of their own.
        mass : str, optional
            Conductor of the moving mass, by default ``"mass"`` or the one
            whose name starts with it.
        least : float
            Leave out fixed capacitors below this [pF].
        name : str
            Name of the subcircuit.

        Returns
        -------
        circuit : Circuit
            The circuit.
        """
        active = {}
        if rom is not None:
            if mass is None:
                mass = next((n for n in self.nets if n.startswith("mass")), None)
                if mass is None:
                    raise ValueError("name the conductor of the mass with mass=")
            mass = self.net(mass).name
            for e, cap in rom.electrodes.items():
                some = (electrodes or {}).get(e, e)
                some = [self.net(q).name for q in ([some] if isinstance(some, str) else some)]
                C = np.array([self.capacitance(q, mass) for q in some])
                share = C/C.sum() if C.sum() > 0 else np.full(len(C), 1/len(C))
                for q, s in zip(some, share):
                    if q in active:
                        raise ValueError(f"the conductor {q!r} belongs to two electrodes")
                    active[q] = (e, cap, float(s))
        # nodes of each net and how a charge on its cells divides among them
        nodes, shares, resistors = {}, {}, []
        for n in self.nets.values():
            if n.name == "substrate" or not n.contacts:
                nodes[n.name], shares[n.name] = [n.name], None
                continue
            s = self._sheet(n.name)
            pads = [node_name(c) for c in n.contacts] if len(n.contacts) > 1 else [n.name]
            if len(pads) > 1:
                phi = s.harmonic(list(n.contacts.values()))
                Y = s.current(phi)
                resistors += [(pads[i], pads[j], -1/Y[i, j]) for i in range(len(pads)) for j in range(i)
                              if Y[i, j] < -1e-4*np.abs(Y).max()]
                nodes[n.name], shares[n.name] = pads, phi
                continue
            partners = None if n.name not in active and n.name != mass else {mass} if n.name in active else set(active)
            # where the moving capacitors are: the walls for lateral electrodes, else the overlap
            w = self._weights(n.name, partners or None, ("sidewall", "overlap"))
            R, v = s.series(next(iter(n.contacts.values())), w)
            if R < 1e-9:
                nodes[n.name], shares[n.name] = pads, None
                continue
            inner = np.clip(v/R, 0, 1)
            nodes[n.name], shares[n.name] = [pads[0], pads[0] + "_i"], np.array([1 - inner, inner])
            resistors.append((pads[0], pads[0] + "_i", R))
        home = {k: n for n, v in nodes.items() for k in v}
        fixed = {}
        for c in self.couplings:
            split = []
            for q, f in ((c.a, c.film_a), (c.b, c.film_b)):
                split.append(np.ones(1) if shares[q] is None else shares[q] @ self._sheet(q).spread(c, f)/c.C)
            for i, x in zip(nodes[c.a], split[0]):
                for j, y in zip(nodes[c.b], split[1]):
                    k = tuple(sorted((i, j)))
                    fixed[k] = fixed.get(k, 0.0) + c.C*x*y
        # a few per cent of a pair at a further node only make the circuit longer
        pairs = {}
        for k in fixed:
            pairs.setdefault(frozenset(home[q] for q in k), []).append(k)
        for keys in pairs.values():
            top, total = max(keys, key=fixed.get), sum(fixed[k] for k in keys)
            for k in keys:
                if fixed[k] < .05*total:
                    fixed[top] += fixed.pop(k)
        moving = {}
        for q, (e, cap, s) in active.items():
            a, b = nodes[q][-1], nodes[mass][-1]
            k = tuple(sorted((a, b)))
            whole = self.capacitance(q, mass)
            # the moving capacitor replaces its share of what was found, the rest stays
            model = s*_undeflected(cap)
            rest = whole - model
            if rest < -.1*whole:
                warnings.warn(f"the model gives {model:.3g} pF between {q} and {mass}, the layout only "
                              f"{whole:.3g} pF", stacklevel=2)
            outer = [p for p in fixed if p != k and {home[p[0]], home[p[1]]} == {q, mass}]
            spread = sum(fixed[p] for p in outer)
            fixed[k] = max(rest - spread, 0.0)
            for p in outer:
                fixed[p] *= min(max(rest, 0.0)/spread, 1.0) if spread else 0.0
            moving[a] = (e, es.Scaled(cap, s) if isinstance(cap, es.Capacitor) else [(es.Scaled(p, s), r) for p, r in _parts(cap)])
        pins = [p for n in self.nets.values() if n.contacts for p in
                (nodes[n.name] if len(n.contacts) > 1 else nodes[n.name][:1])]
        if "substrate" in self.nets:
            pins.append("substrate")
        labels = {(node_name(c) if len(n.contacts) > 1 else n.name): " ".join(c.split())
                  for n in self.nets.values() for c in list(n.contacts)[:None if len(n.contacts) > 1 else 1]}
        return Circuit(name, pins, resistors, [(a, b, C) for (a, b), C in fixed.items() if C >= least and a != b],
                       moving, nodes[mass][-1] if rom is not None else None, rom, {**labels, "substrate": "Substrate"})


class _Sheet:
    """Current in one conductor: its films as sheets on a grid along x and y."""

    def __init__(self, net, sheet, touch, parts=3):
        names = list(net.films)
        P = {f: offset(net.films[f], -2e-3) for f in names}
        V = np.concatenate([p for q in P.values() for p in q])
        grids = []
        for k in range(2):
            # the contacts, squares of 20 µm, have their own lines
            pads = np.array([c[k] + d for c in net.contacts.values() for d in (-10, 10)])
            pads = pads[(pads > V[:, k].min()) & (pads < V[:, k].max())]
            v = np.unique(np.round(np.r_[V[:, k], pads], 2))
            v = v[np.r_[True, np.diff(v) > .05]]
            grids.append(_cells(v, parts))
        gx, gy = grids
        self.x, self.y = (gx[1:] + gx[:-1])/2, (gy[1:] + gy[:-1])/2
        dx, dy = np.diff(gx), np.diff(gy)
        nx, ny = len(dx), len(dy)
        xy = np.stack(np.meshgrid(self.x, self.y, indexing="ij"), -1).reshape(-1, 2)
        size = np.outer(dx, dy).ravel()
        self.films, self.shapes = names, [P[f] for f in names]
        on = {f: inside(xy, P[f]) for f in names}
        # films that touch share a node
        number = np.full((len(names), len(xy)), -1)
        for i, f in enumerate(names):
            new = on[f].copy()
            for j, g in enumerate(names[:i]):
                both = touch.get((f, g), []) + touch.get((g, f), [])
                if both:
                    hit = np.zeros(len(xy), bool)
                    idx = np.nonzero(on[f] & on[g])[0]
                    hit[idx] = inside(xy[idx], both)
                    k = hit & new
                    number[i, k] = number[j, k]
                    new &= ~k
            number[i, new] = number.max() + 1 + np.arange(new.sum())
        I, J, Y = [], [], []
        for i, f in enumerate(names):
            R = max(sheet[f], 1e-6)
            m = number[i].reshape(nx, ny)
            for a, b, g in ((m[:-1], m[1:], dy[None, :]/((dx[:-1] + dx[1:])[:, None]/2)),
                            (m[:, :-1], m[:, 1:], dx[:, None]/((dy[:-1] + dy[1:])[None, :]/2))):
                g = np.broadcast_to(g, a.shape)/R
                k = (a >= 0) & (b >= 0)
                I.append(a[k])
                J.append(b[k])
                Y.append(g[k])
        I, J, Y = (np.concatenate(q) for q in (I, J, Y))
        self.n = n = number.max() + 1
        K = coo_matrix((np.r_[Y, Y, -Y, -Y], (np.r_[I, J, I, J], np.r_[I, J, J, I])), shape=(n, n)).tocsr()
        # cells without any way to the rest keep a tiny conductance, so that the system can be solved
        self.K = K + diags(np.full(n, 1e-12))
        self.number, self.xy, self.size = number, xy, size
        self._cells = {}

    def _pad(self, xy, half=10.0):
        """Nodes at a contact: a square on the top film there."""
        xy = np.asarray(xy, float)
        d = np.abs(self.xy - xy).max(1)
        for i in range(len(self.films) - 1, -1, -1):
            if inside([xy], self.shapes[i])[0]:
                on = self.number[i] >= 0
                return np.unique(self.number[i, on & (d <= max(half, d[on].min() + 1e-6))])
        raise ValueError(f"there is no conductor at {tuple(xy.tolist())}")

    def harmonic(self, ends):
        """Potential for 1 V at each of several contacts and 0 V at the others."""
        pads = [self._pad(e) for e in ends]
        phi = np.zeros((len(pads), self.n))
        for i, p in enumerate(pads):
            phi[i, p] = 1
        free = np.setdiff1d(np.arange(self.n), np.concatenate(pads))
        if len(free):
            lu = splu(self.K[free][:, free].tocsc())
            phi[:, free] = -lu.solve((self.K[free] @ phi.T)).T
        return phi

    def current(self, phi):
        """Conductance matrix of contacts from their potentials [1/Ω]."""
        return phi @ (self.K @ phi.T)

    def series(self, pad, weights):
        """Resistance from a pad to a spread current, and the potential for 1 A."""
        w = weights/weights.sum()
        p = self._pad(pad)
        free = np.setdiff1d(np.arange(self.n), p)
        v = np.zeros(self.n)
        if len(free):
            v[free] = splu(self.K[free][:, free].tocsc()).solve(w[free])
        return float(w @ v), v

    def spread(self, coupling, film):
        """A coupling divided among the nodes, the sum is its capacitance."""
        key = (id(coupling), film)
        if key in self._cells:
            return self._cells[key]
        i = self.films.index(film)
        cells = np.nonzero(self.number[i] >= 0)[0]
        out = np.zeros(self.n)
        if coupling.polygons:
            hit = cells[inside(self.xy[cells], coupling.polygons)]
            if len(hit):
                np.add.at(out, self.number[i, hit], self.size[hit]/self.size[hit].sum()*coupling.C)
            else:
                P = np.array([p.mean(0) for p in coupling.polygons])
                k = cells[cKDTree(self.xy[cells]).query(P)[1]]
                np.add.at(out, self.number[i, k], coupling.C/len(k))
        else:
            k = cells[cKDTree(self.xy[cells]).query(coupling.points)[1]]
            np.add.at(out, self.number[i, k], coupling.values)
        self._cells[key] = out
        return out


def _cells(v, parts):
    """Grid lines through the values, `parts` in the short gaps, coarser inside long ones."""
    gap = np.diff(v)
    most = (v[-1] - v[0])/16
    out = [v]
    for i, d in enumerate(gap):
        s = min(min(d, *gap[max(i - 1, 0):i + 2])/parts, most)
        half, at = [], s
        while at < d/2 - s/2:
            half.append(at)
            s = min(2*s, most)
            at += s
        half = np.array(half)
        out += [v[i] + half, v[i + 1] - half]
        if d/2 - (half[-1] if len(half) else 0) > .3*s:
            out.append([v[i] + d/2])
    return np.unique(np.concatenate(out))


# ---------------------------------------------------------------- circuit
def _parts(electrode):
    """An electrode of a coupled model as a list of capacitors with their readings."""
    return [electrode] if isinstance(electrode, tuple) else electrode


def _undeflected(electrode):
    """Capacitance of an electrode of either model before anything moves [pF]."""
    return float(electrode.C(0.0) if isinstance(electrode, es.Capacitor) else sum(c.C(0.0) for c, _ in _parts(electrode)))


@dataclass
class Circuit:
    """Resistors, capacitors and a moving mass between named nodes.

    `Extraction.circuit()` makes one; parts of the package or the board can
    be added to the lists, e.g. ``c.capacitors.append(("mass", "0", 1.5))``.

    Parameters
    ----------
    name : str
        Name of the subcircuit.
    pins : list of str
        Nodes that can be reached from outside.
    resistors : list of (str, str, float)
        Nodes and resistance [Ω].
    capacitors : list of (str, str, float)
        Nodes and capacitance [pF].
    moving : dict of str to (str, Capacitor)
        Electrode of the model and moving capacitor at each node. With a coupled model
        a list of capacitors with their readings, as in `rom.CoupledModel`.
    mass : str, optional
        Node of the moving mass.
    rom : ReducedModel or CoupledModel, optional
        The mechanics.
    labels : dict of str to str
        Names of the pins for figures.
    """

    name: str
    pins: list
    resistors: list = field(default_factory=list)
    capacitors: list = field(default_factory=list)
    moving: dict = field(default_factory=dict)
    mass: str | None = None
    rom: object = None
    labels: dict = field(default_factory=dict)

    @property
    def nodes(self):
        """All nodes, the pins first."""
        more = [n for a, b, _ in self.resistors + self.capacitors for n in (a, b)] + list(self.moving)
        return list(dict.fromkeys(self.pins + more + ([self.mass] if self.mass else [])))

    @property
    def undeflected(self):
        """Capacitance of the moving capacitors before anything moves, by node [pF]."""
        return {n: _undeflected(c) for n, (_, c) in self.moving.items()}

    def _motion_pins(self):
        """Pins of the mechanics."""
        if self.rom is None:
            return []
        if not isinstance(self.rom, CoupledModel):
            return ["acc", "x"]
        out = ["ax", "ay", "az", "rate", *(f"x_{k}" for k in self.rom.outputs)]
        twice = {p.lower() for p in out} & {n.lower() for n in self.nodes}
        if twice:
            raise ValueError(f"{', '.join(sorted(twice))} is both a pin of the mechanics and a conductor: rename one")
        return out

    def _core(self, name=""):
        """The mechanics with one electrode per node."""
        return replace(self.rom, electrodes={n: c for n, (_, c) in self.moving.items()}, name=name)

    def _passive(self):
        lines = [f"R{i + 1} {a} {b} {R:.6g}" for i, (a, b, R) in enumerate(self.resistors)]
        lines += [f"C{i + 1} {a} {b} {C:.6g}p" for i, (a, b, C) in enumerate(self.capacitors)]
        # a conductor without a contact needs a way for direct current
        held = {*self.pins, self.mass, *self.moving, *(n for a, b, _ in self.resistors for n in (a, b))}
        return lines + [f"Rfloat{i + 1} {n} 0 1e12" for i, n in enumerate(n for n in self.nodes if n not in held)]

    def _header(self, text):
        out = [f"* mems-sim equivalent circuit: {text}", "* pins:"]
        return out + [f"*   {p:<28s} {self.labels.get(p, '')}".rstrip().replace("−", "-").encode("ascii", "replace").decode()
                      for p in self.pins]

    def to_spice(self, path=None):
        """SPICE subcircuit with the nonlinear transducers (ngspice).

        Pins: with a mechanical model first ``acc`` (1 V per g) and ``x``
        (1 V per µm), with a coupled one ``ax``, ``ay``, ``az``, ``rate`` (1 V per °/s)
        and ``x_...`` for each output. Then those of `pins`. Connect ``substrate`` to what
        the package does with it, mostly ground.

        Parameters
        ----------
        path : str or Path, optional
            File to write.

        Returns
        -------
        text : str
            The subcircuit.
        """
        lines, motion = self._header("large signals"), self._motion_pins()
        if self.rom is not None:
            lines += self._core(self.name + "_core").to_spice().splitlines()
        lines.append(f".subckt {self.name} {' '.join(motion + self.pins)}")
        if self.rom is not None:
            # the core has the mass before its outputs when there are several
            at = 4 if isinstance(self.rom, CoupledModel) else 2
            lines.append(f"Xcore {' '.join(motion[:at] + [self.mass] + motion[at:] + list(self.moving))} {self.name}_core")
        text = "\n".join(lines + self._passive() + [f".ends {self.name}"]) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="ascii")
        return text

    def small_signal(self, reference=None, rate=0.0, **bias):
        """The circuit for small signals around a bias.

        Parameters
        ----------
        reference : str, optional
            Node or electrode whose transduction scales L, C and R, by
            default the strongest one. With a coupled model the strongest one
            for each mode, also for modes that the given one does not see.
        rate : float
            Constant rotation about z [°/s], for a coupled model.
        **bias : float
            Voltage of each electrode of the model against the mass [V].

        Returns
        -------
        model : SmallSignal or CoupledSignal
            Linear circuit, the latter for a coupled model.
        """
        if self.rom is None:
            raise ValueError("the circuit has no mechanical model")
        unknown = set(bias) - set(self.rom.electrodes)
        if unknown:
            raise KeyError(f"the model has no electrode {', '.join(sorted(unknown))}")
        if isinstance(self.rom, CoupledModel):
            return self._modal_signal(reference, rate, bias)
        if rate:
            raise ValueError("a rotation needs a CoupledModel")
        x = self.rom.equilibrium(**bias)
        k = self.rom.biased(**bias).stiffness
        eta = {n: bias.get(e, 0.0)*float(c.dC(x)) for n, (e, c) in self.moving.items()}
        if not any(eta.values()):
            raise ValueError("without a bias voltage the motion makes no current")
        if reference is None:
            reference = max(eta, key=lambda n: abs(eta[n]))
        reference = next((n for n, (e, _) in self.moving.items() if reference in (n, e)), None)
        if reference is None or not eta[reference]:
            raise ValueError("the reference electrode needs a bias voltage")
        rest = {n: float(c.C(x)) for n, (_, c) in self.moving.items()}
        return SmallSignal(self, x, k, eta, rest, reference)

    def _modal_signal(self, reference, rate, bias):
        core, volt = self._core(), {n: bias.get(e, 0.0) for n, (e, _) in self.moving.items()}
        model = core.biased(**volt)
        V = model.modes()[1]
        eta = {n: e @ V for n, e in core.transduction(**volt).items()}
        most = max((np.abs(e).max() for e in eta.values()), default=0.0)
        if not most:
            raise ValueError("without a bias voltage the motion makes no current")
        chosen = next((n for n, (e, _) in self.moving.items() if reference in (n, e)), None)
        if reference is not None and (chosen is None or not eta[chosen].any()):
            raise ValueError("the reference electrode needs a bias voltage")
        names = []
        for j in range(V.shape[1]):
            best = max(eta, key=lambda n: abs(eta[n][j]))
            best = chosen if chosen and abs(eta[chosen][j]) > 1e-6*abs(eta[best][j]) else best
            names.append(best if abs(eta[best][j]) > 1e-9*most else None)
        return CoupledSignal(self, core.equilibrium(**volt), model, eta, {n: core.capacitance(n, **volt) for n in volt},
                             names, rate)

    def draw(self, ax, least=None):
        """Draw the schematic.

        Parameters
        ----------
        ax : matplotlib axes
            Where to draw.
        least : float, optional
            Leave out fixed capacitors below this [pF], by default a
            thousandth of the largest; the figure says how many.

        Returns
        -------
        ax : matplotlib axes
            The axis.
        """
        from .plot import schematic
        return schematic(ax, self, least)


class _Linear:
    """What both linear circuits share: `circuit`, `rest` and the matrices of the motion."""

    def admittance(self, frequency, pins=None):
        """Admittance matrix between pins.

        Parameters
        ----------
        frequency : float or ndarray, shape (n,)
            Frequency [Hz].
        pins : list of str, optional
            Pins of the matrix, by default all. The others, often the
            substrate, are held at 0 V.

        Returns
        -------
        Y : complex ndarray, shape (n, p, p)
            Current into pin i per volt at pin j [1/Ω].
        """
        c = self.circuit
        nodes = [n for n in c.nodes if n != "0"]
        at = {n: i for i, n in enumerate(nodes)}
        m = len(nodes)
        eta, M, D, K = self._motion()
        g, cap, e = np.zeros((m, m)), np.zeros((m, m)), np.zeros((m, len(M)))

        def stamp(M, a, b, v):
            for i, j, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                if i in at and j in at:
                    M[at[i], at[j]] += s*v
        for a, b, R in c.resistors:
            stamp(g, a, b, 1/R)
        for a, b, C in c.capacitors:
            stamp(cap, a, b, 1e-12*C)
        for n, C in self.rest.items():
            stamp(cap, n, c.mass, 1e-12*C)
            e[at[n]] += eta[n]
            e[at[c.mass]] -= eta[n]
        s = 2j*np.pi*np.atleast_1d(np.asarray(frequency, float))[:, None, None]
        Y = g + s*cap + 1e-12*s*(e @ np.linalg.solve(M*s**2 + D*s + K, np.broadcast_to(e.T, (len(s),) + e.T.shape)))
        keep = [at[p] for p in (c.pins if pins is None else pins)]
        rest = [i for i in range(m) if nodes[i] not in c.pins]
        out = Y[:, keep][:, :, keep]
        if rest:
            inner = Y[:, rest][:, :, rest] + 1e-15*np.eye(len(rest))
            out = out - Y[:, keep][:, :, rest] @ np.linalg.solve(inner, Y[:, rest][:, :, keep])
        return out


@dataclass
class SmallSignal(_Linear):
    """A circuit linearized at a bias: the motion as a series R, L, C.

    The electrode `reference` sees the motion as the branch R, L, C in
    parallel to its capacitor (Butterworth and Van Dyke). Others couple to it
    by the ratio of their transduction.

    Parameters
    ----------
    circuit : Circuit
        The full circuit.
    x : float
        Displacement at the bias [µm].
    stiffness : float
        Spring constant with the electrostatic part [N/m].
    eta : dict of str to float
        Transduction V·dC/dx at each node [pC/µm = µN/V].
    rest : dict of str to float
        Capacitance of the moving capacitors at the bias [pF].
    reference : str
        Node that scales L, C and R.
    """

    circuit: Circuit
    x: float
    stiffness: float
    eta: dict
    rest: dict
    reference: str

    @property
    def L(self):
        """Motional inductance m/η² [H]."""
        return 1e12*self.circuit.rom.mass/self.eta[self.reference]**2

    @property
    def C(self):
        """Motional capacitance η²/k [pF]."""
        return self.eta[self.reference]**2/self.stiffness

    @property
    def R(self):
        """Motional resistance b/η² [Ω]."""
        return 1e12*self.circuit.rom.damping/self.eta[self.reference]**2

    @property
    def frequency(self):
        """Resonance [Hz]."""
        return float(np.sqrt(self.stiffness/self.circuit.rom.mass)/(2*np.pi))

    def _motion(self):
        """Transduction at each node, and mass, damping and stiffness as matrices."""
        rom = self.circuit.rom
        return self.eta, np.array([[rom.mass]]), np.array([[rom.damping]]), np.array([[self.stiffness]])

    def to_spice(self, path=None):
        """SPICE subcircuit of plain R, L, C, E and F elements.

        It has the pins of `Circuit.to_spice()` and runs in any SPICE.
        Voltages and ``x`` are the changes against the bias; the bias itself
        is not applied.

        Parameters
        ----------
        path : str or Path, optional
            File to write.

        Returns
        -------
        text : str
            The subcircuit.
        """
        c, e0 = self.circuit, self.eta[self.reference]
        name = c.name + "_ac"
        lines = c._header(f"small signals, f0 = {self.frequency:.6g} Hz")
        lines += ["* V(acc) in g, V(x) in um; the current in the branch Lm Rm Cm is the velocity",
                  f".subckt {name} acc x {' '.join(c.pins)}"]
        lines += [f"Ce{i + 1} {n} {c.mass} {C:.6g}p" for i, (n, C) in enumerate(self.rest.items())]
        lines.append(f"Ea f0 0 acc 0 {c.rom.gain*c.rom.mass*G/e0:.9g}")
        last = "f0"
        for i, (n, e) in enumerate(self.eta.items()):
            if e:
                lines += [f"Ee{i + 1} f{i + 1} {last} {n} {c.mass} {e/e0:.9g}", f"Fe{i + 1} {n} {c.mass} Vm {e/e0:.9g}"]
                last = f"f{i + 1}"
        lines += [f"Lm {last} m1 {self.L:.9g}", f"Rm m1 m2 {self.R:.9g}", f"Cm m2 m3 {self.C:.9g}p",
                  "Vm m3 0 0", f"Ex x 0 m2 m3 {e0/self.stiffness:.9g}", "Rx x 0 1e9"]
        text = "\n".join(lines + c._passive() + [f".ends {name}"]) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="ascii")
        return text


@dataclass
class CoupledSignal(_Linear):
    """A circuit with a `rom.CoupledModel`, linearized at a bias: one series R, L, C per mode.

    The modes are those at the bias. Each one is a branch beside the
    capacitor of the electrode that sees it best; the other electrodes couple
    to it by the ratio of their transduction, whose sign says whether they
    move in step. Damping or a rotation that couples two modes becomes a
    voltage in one branch from the current in the other.

    Parameters
    ----------
    circuit : Circuit
        The full circuit.
    x : dict of str to float
        Displacement of each output at the bias [µm].
    model : CoupledModel
        The mechanics with the stiffness at the bias.
    eta : dict of str to ndarray, shape (n,)
        Transduction at each node for the modes with a modal mass of 1 kg,
        V·dC/dq [pC/(µm √kg)].
    rest : dict of str to float
        Capacitance of the moving capacitors at the bias [pF].
    reference : list of (str or None)
        Node that scales L, C and R of each mode. None for a mode that no
        electrode sees: its branch is scaled at will and touches the others only
        by damping and rotation.
    rate : float
        Constant rotation about z [°/s].
    """

    circuit: Circuit
    x: dict
    model: CoupledModel
    eta: dict
    rest: dict
    reference: list
    rate: float = 0.0

    def __post_init__(self):
        f, V = self.model.modes()
        self._w2, self._shape = (2*np.pi*f)**2, V
        self._damping = V.T @ (self.model.damping + 2*np.radians(self.rate)*self.model.coriolis) @ V
        most = max(np.abs(e).max() for e in self.eta.values())
        self._scale = np.array([most if n is None else self.eta[n][j] for j, n in enumerate(self.reference)])

    @property
    def frequency(self):
        """Frequencies of the modes at the bias [Hz]."""
        return np.sqrt(self._w2)/(2*np.pi)

    @property
    def L(self):
        """Motional inductance of each mode [H]."""
        return 1e12/self._scale**2

    @property
    def C(self):
        """Motional capacitance of each mode [pF]."""
        return self._scale**2/self._w2

    @property
    def R(self):
        """Motional resistance of each mode [Ω]."""
        return np.diag(self.transfer)

    @property
    def transfer(self):
        """Voltage in the branch of one mode per current in another [Ω], with `R` on the diagonal."""
        return 1e12*self._damping/np.outer(self._scale, self._scale)

    def ratio(self, node):
        """Transduction of a node against that of the reference, per mode.

        Parameters
        ----------
        node : str
            Node or electrode.

        Returns
        -------
        ratio : ndarray, shape (n,)
            1 or -1 for an equal electrode that moves in step or against.
        """
        node = next((n for n, (e, _) in self.circuit.moving.items() if node in (n, e)), node)
        return self.eta[node]/self._scale

    def _motion(self):
        return self.eta, np.eye(len(self._w2)), self._damping, np.diag(self._w2)

    def to_spice(self, path=None):
        """SPICE subcircuit of plain R, L, C, E, F and H elements.

        It has the pins of `Circuit.to_spice()` and runs in any SPICE.
        Voltages and displacements are the changes against the bias; the
        bias itself is not applied. The pin ``rate`` does nothing: the
        rotation is part of the elements.

        Parameters
        ----------
        path : str or Path, optional
            File to write.

        Returns
        -------
        text : str
            The subcircuit.
        """
        c, e0, modes = self.circuit, self._scale, range(len(self._w2))
        name = c.name + "_ac"
        lines = c._header(f"small signals, modes at {', '.join(f'{f:.6g}' for f in self.frequency)} Hz")
        lines += ["* V(ax), V(ay), V(az) in g, V(x_...) in um; the current in Lm<i> is the velocity of mode i",
                  f".subckt {name} {' '.join(c._motion_pins() + c.pins)}", "Rrate rate 0 1e9"]
        lines += [f"Ce{i + 1} {n} {c.mass} {C:.6g}p" for i, (n, C) in enumerate(self.rest.items())]
        load, transfer = self._shape.T @ self.model.load*G/e0[:, None], self.transfer
        # what counts: voltages against the largest, and resistances against the impedance of both modes
        size = np.sqrt(1e12*np.sqrt(self._w2)/e0**2)
        for j in modes:
            last, steps = "0", 0

            def source(kind, control, value):
                """One more source in series with the branch."""
                nonlocal last, steps
                steps += 1
                lines.append(f"{kind}{j}_{steps} f{j}_{steps} {last} {control} {value:.9g}")
                last = f"f{j}_{steps}"
            for a in range(3):
                if abs(load[j, a]) > 1e-9*np.abs(load).max():
                    source("Ea", f"a{'xyz'[a]} 0", load[j, a])
            for i, (n, e) in enumerate(self.eta.items()):
                e = e[j]/e0[j]
                if abs(e) > 1e-9:
                    source("Ee", f"{n} {c.mass}", e)
                    lines.append(f"Fe{j}_{i + 1} {n} {c.mass} Vm{j} {e:.9g}")
            for k in modes:
                if k != j and abs(transfer[j, k]) > 1e-9*size[j]*size[k]:
                    source("Hm", f"Vm{k}", -transfer[j, k])
            end = f"m1_{j}" if transfer[j, j] else f"m2_{j}"
            lines += [f"Lm{j} {last} {end} {self.L[j]:.9g}", f"Cm{j} m2_{j} m3_{j} {self.C[j]:.9g}p", f"Vm{j} m3_{j} 0 0"]
            if transfer[j, j]:
                lines.append(f"Rm{j} m1_{j} m2_{j} {transfer[j, j]:.9g}")
        for i, (k, r) in enumerate(self.model.outputs.items()):
            part = (r @ self._shape)*e0/self._w2
            use, last = [j for j in modes if abs(part[j]) > 1e-9*np.abs(part).max()], f"x_{k}"
            for j in use:
                low = "0" if j == use[-1] else f"s{i}_{j}"
                lines.append(f"Ex{i}_{j} {last} {low} m2_{j} m3_{j} {part[j]:.9g}")
                last = low
            lines.append(f"Rx{i} x_{k} 0 1e9")
        text = "\n".join(lines + c._passive() + [f".ends {name}"]) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="ascii")
        return text


def line_resistance(points, width, sheet, corner=0.5587):
    """Resistance of a line by counting squares.

    A right-angled corner counts 1 - 2 ln 2/π = 0.559 squares instead of one.

    Parameters
    ----------
    points : array, shape (n, 2)
        Corners of the centre line [µm].
    width : float
        Width [µm].
    sheet : float
        Sheet resistance [Ω].
    corner : float
        Squares per corner.

    Returns
    -------
    R : float
        Resistance [Ω].
    """
    p = np.asarray(points, float)
    n = len(p) - 2
    return float(sheet*(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()/width - n*(1 - corner)))
