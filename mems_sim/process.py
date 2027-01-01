"""Process model: from masks and a process flow to the built structure.

A `Process` is a list of steps, `Deposit`, `Etch` and `Release`, with the
mask layers they use, the design rules and the scatter of the process. It
can be saved as JSON, so a process is data and not code.

Two views of the result:

- `Process.build()` gives the three-dimensional `geometry.Solid`. The model
  splits the wafer into regions with the same stack. Films follow steps
  (conformal deposition) with box-shaped corners; line width loss, sloped
  etch profiles, undercut and buried holes are included.
- `Process.cross_section()` computes the profile along a cut with rounded
  corners, as the deposition really makes them.

`load()` has three generic processes: ``"surface_poly"``, polysilicon surface
micromachining with the published numbers of the MUMPs process, and
``"soi"``, deep etching of a silicon-on-insulator wafer, and
``"piezo_soi"``, the same with aluminium nitride and implanted resistors.
None replaces the design kit of a foundry.

Scatter: `Process.sample()` draws a process with random thickness, line
width and stress from the tolerances of the steps.
"""

import json
from dataclasses import asdict, dataclass, field, replace
from importlib.resources import files
from pathlib import Path

import numpy as np

from . import materials
from .geometry import Body, Solid
from .layout import area, boolean, inside, offset, rect


@dataclass(frozen=True)
class Deposit:
    """Deposit a film on everything.

    Parameters
    ----------
    film : str
        Name of the film.
    material : str
        Material in the database.
    thickness : float
        Thickness [µm].
    stress : float
        Biaxial residual stress [MPa], tension positive.
    gradient : float
        Stress gradient dσ/dz [MPa/µm].
    conformal : bool
        Cover side walls with the same thickness; otherwise the film only
        grows upwards.
    tol_thickness, tol_stress : float
        Tolerances (3σ) [µm], [MPa].
    resistivity : float, optional
        Resistivity [Ω µm], the sheet resistance times the thickness; by
        default the film is an insulator. Only `circuit` uses it.
    """

    film: str
    material: str
    thickness: float
    stress: float = 0.0
    gradient: float = 0.0
    conformal: bool = True
    tol_thickness: float = 0.0
    tol_stress: float = 0.0
    resistivity: float | None = None


@dataclass(frozen=True)
class Etch:
    """Etch films through a mask.

    Parameters
    ----------
    films : tuple of str
        Films that are removed; the etch stops on all others.
    mask : str
        Mask layer.
    keep : bool
        True: the drawn shapes remain (a film pattern). False: the drawn
        shapes are opened (holes).
    holes : str, optional
        Layer with holes inside the drawn shapes, when `keep` is set.
    loss : float
        Loss of line width [µm]: lines get narrower, openings wider by this
        amount.
    slope : float
        Deviation of the side wall from vertical [degrees], positive when
        the film is wider at its bottom.
    side : {"front", "back"}
        Side of the wafer.
    depth : float, optional
        Etch only this deep instead of through the films [µm].
    tol_loss : float
        Tolerance of the line width (3σ) [µm].
    """

    films: tuple
    mask: str
    keep: bool = True
    holes: str | None = None
    loss: float = 0.0
    slope: float = 0.0
    side: str = "front"
    depth: float | None = None
    tol_loss: float = 0.0


@dataclass(frozen=True)
class Release:
    """Remove a sacrificial film from below the structure.

    Parameters
    ----------
    film : str
        The sacrificial film.
    undercut : float
        How far the etch reaches under a cover from every opening [µm].
    """

    film: str
    undercut: float = 1e3


_STEPS = {"deposit": Deposit, "etch": Etch, "release": Release}


@dataclass
class Process:
    """A process flow.

    Parameters
    ----------
    name : str
        Name.
    steps : list of Deposit, Etch or Release
        The flow.
    layermap : dict of str to (int, int)
        GDSII layer and datatype of each mask.
    rules : list of dict
        Design rules, see `drc`.
    dark : tuple of str
        Masks whose drawn shapes are openings in the chrome.
    substrate : str
        Material of the wafer.
    wafer : float
        Thickness of the wafer [µm]; it lies below z = 0. Zero if the wafer
        is one of the films.
    source : str
        Where the numbers come from.
    """

    name: str
    steps: list
    layermap: dict
    rules: list = field(default_factory=list)
    dark: tuple = ()
    substrate: str = "Si"
    wafer: float = 500.0
    source: str = ""

    # ------------------------------------------------------------ access
    def film(self, name):
        """The deposition step of a film.

        Parameters
        ----------
        name : str
            Film name.

        Returns
        -------
        step : Deposit
            The step.
        """
        for s in self.steps:
            if isinstance(s, Deposit) and s.film == name:
                return s
        raise KeyError(f"{self.name} has no film {name!r}")

    @property
    def films(self):
        """Names of the deposited films in their order."""
        return [s.film for s in self.steps if isinstance(s, Deposit)]

    def etch_of(self, mask):
        """The first etch step that uses a mask.

        Parameters
        ----------
        mask : str
            Mask layer.

        Returns
        -------
        step : Etch
            The step.
        """
        return next(s for s in self.steps if isinstance(s, Etch) and mask in (s.mask, s.holes))

    def changed(self, film=None, mask=None, **values):
        """The process with other values in a step.

        Parameters
        ----------
        film : str, optional
            Change the deposition of this film.
        mask : str, optional
            Change the etch with this mask.
        **values
            New fields, e.g. ``stress=-20``.

        Returns
        -------
        process : Process
            A new process.
        """
        def hit(s):
            return (isinstance(s, Deposit) and s.film == film) or (isinstance(s, Etch) and s.mask == mask)
        if not any(hit(s) for s in self.steps):
            raise KeyError(f"{self.name} has no step for film {film!r} or mask {mask!r}")
        return replace(self, steps=[replace(s, **values) if hit(s) else s for s in self.steps])

    def sample(self, rng):
        """A random instance of the process within its tolerances.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random numbers.

        Returns
        -------
        process : Process
            Thickness, stress and line width loss are normally distributed
            with σ = tolerance/3, independently of each other.
        """
        out = []
        for s in self.steps:
            if isinstance(s, Deposit):
                s = replace(s, thickness=s.thickness + rng.normal()*s.tol_thickness/3,
                            stress=s.stress + rng.normal()*s.tol_stress/3)
            elif isinstance(s, Etch):
                s = replace(s, loss=s.loss + rng.normal()*s.tol_loss/3)
            out.append(s)
        return replace(self, steps=out)

    # ------------------------------------------------------------ files
    def save(self, path):
        """Write the process as JSON.

        Parameters
        ----------
        path : str or Path
            File name.

        Returns
        -------
        path : Path
            The file.
        """
        kind = {v: k for k, v in _STEPS.items()}
        d = asdict(self)
        d["steps"] = [{"step": kind[type(s)], **{k: v for k, v in asdict(s).items()
                                                if v != type(s).__dataclass_fields__[k].default}} for s in self.steps]
        path = Path(path)
        path.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def read(cls, path):
        """Read a process from JSON.

        Parameters
        ----------
        path : str or Path
            File name.

        Returns
        -------
        process : Process
            The process.
        """
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        steps = []
        for s in d["steps"]:
            s = dict(s)
            kind = _STEPS[s.pop("step")]
            if "films" in s:
                s["films"] = tuple(s["films"])
            steps.append(kind(**s))
        d.update(steps=steps, layermap={k: tuple(v) for k, v in d["layermap"].items()}, dark=tuple(d.get("dark", ())))
        return cls(**d)

    # ------------------------------------------------------------ building
    def _mask(self, layout, step, extra=0.0):
        """Where the etch attacks: polygons that remain, or that open."""
        if step.keep:
            drawn = layout[step.mask]
            if step.holes and layout[step.holes]:
                drawn = boolean(drawn, layout[step.holes], "not")
            return offset(drawn, -step.loss/2 + extra) if (step.loss or extra) else boolean(drawn, [], "or")
        drawn = layout[step.mask]
        return offset(drawn, step.loss/2 - extra) if (step.loss or extra) else boolean(drawn, [], "or")

    def build(self, layout, margin=10.0, window=None, slices=4, upto=None):
        """Build the structure.

        Parameters
        ----------
        layout : Layout
            The masks.
        margin : float
            Wafer area around the layout [µm].
        window : (float, float, float, float), optional
            Only this part of the wafer, ``(x0, y0, x1, y1)`` [µm].
        slices : int
            Steps in z that stand for a sloped side wall.
        upto : int, optional
            Stop after this many steps.

        Returns
        -------
        solid : Solid
            One body per film, height and residual stress; the wafer is the
            film ``"substrate"``.
        """
        regions = self.stacks(layout, margin, window, slices, upto)
        pieces = {}
        for poly, stack in regions:
            for film, a, b in stack:
                pieces.setdefault((film, a, b), []).extend(poly)
        mats = {"substrate": (materials.get(self.substrate), None)}
        mats.update({s.film: (materials.get(s.material), s) for s in self.steps if isinstance(s, Deposit)})
        bodies = []
        for (film, a, b), poly in sorted(pieces.items(), key=lambda q: (q[0][1], q[0][2])):
            m, s = mats[film]
            bodies.append(Body(boolean(poly, [], "or"), a, b, m, film, s.stress if s else 0.0,
                               s.gradient if s else 0.0))
        return Solid(bodies)

    def stacks(self, layout, margin=10.0, window=None, slices=4, upto=None):
        """What lies on top of what: the wafer split into regions with the same films.

        Parameters
        ----------
        layout, margin, window, slices, upto
            As in `build()`.

        Returns
        -------
        regions : list of (list of ndarray, tuple of (str, float, float))
            Polygons of each region and its films from the bottom up, with
            lower and upper surface [µm].
        """
        x0, y0, x1, y1 = window or np.add(layout.bbox, [-margin, -margin, margin, margin])
        world = [rect((x0 + x1)/2, (y0 + y1)/2, x1 - x0, y1 - y0)]
        # regions: (polygons, stack), stack = tuple of (film, z0, z1) from the bottom up
        regions = [(world, (("substrate", -self.wafer, 0.0),) if self.wafer else ())]
        for step in self.steps[:upto]:
            if isinstance(step, Deposit):
                regions = self._deposit(regions, step)
            elif isinstance(step, Etch):
                regions = self._etch(regions, step, layout, slices)
            else:
                regions = self._release(regions, step)
            regions = _merge(regions)
        return regions

    def _deposit(self, regions, step):
        d = step.thickness
        tops = sorted({_top(s) for _, s in regions}, reverse=True)
        if not step.conformal or len(tops) == 1:
            return [(p, s + ((step.film, _top(s), _top(s) + d),)) for p, s in regions]
        out, left = [], regions
        # higher ground first: within the distance d of it the surface rises to its level
        for z in tops:
            high = [q for p, s in regions if _top(s) == z for q in p]
            near = offset(high, d)
            rest = []
            for p, s in left:
                inner = boolean(p, near, "and") if _top(s) < z else (p if _top(s) == z else [])
                outer = boolean(p, near, "not") if _top(s) < z else ([] if _top(s) == z else p)
                if inner:
                    out.append((inner, s + ((step.film, _top(s), z + d),)))
                if outer:
                    rest.append((outer, s))
            left = rest
        return out

    def _etch(self, regions, step, layout, slices):
        films = set(step.films)
        if step.slope:
            total = step.depth or max((b - a for _, s in regions for f, a, b in s if f in films), default=0)
            edges = np.linspace(0, total, slices + 1)
            shifts = np.tan(np.radians(step.slope))*(edges[1:] + edges[:-1])/2
            levels = [(edges[i], edges[i + 1], self._mask(layout, step, shifts[i])) for i in range(slices)]
        else:
            levels = [(0.0, step.depth or np.inf, self._mask(layout, step))]
        # the depth counts from the surface the etch starts on
        work = [(p, s, _exposed(s, films, step.side)) for p, s in regions]
        for a, b, mask in levels:
            new = []
            for p, s, surface in work:
                if surface is None:
                    new.append((p, s, None))
                    continue
                opened = boolean(p, mask, "not" if step.keep else "and")
                closed = boolean(p, mask, "and" if step.keep else "not")
                if closed:
                    new.append((closed, s, surface))
                if opened:
                    new.append((opened, _cut(s, films, surface, a, b, step.side), surface))
            work = new
        return [(p, s) for p, s, _ in work]

    def _release(self, regions, step):
        f = step.film
        access = []
        for p, s in regions:
            mine = [(a, b) for g, a, b in s if g == f]
            if mine and f in (s[-1][0], s[0][0]):
                access += p
            elif not mine and not any(b > min((a for _, t in regions for g, a, _ in t if g == f), default=0) + 1e-9
                                      for _, a, b in s):
                access += p
        if not access:
            return regions
        reach = offset(access, step.undercut, join="round") if step.undercut < 1e3 else None
        out = []
        for p, s in regions:
            clean = tuple(q for q in s if q[0] != f)
            if len(clean) == len(s):
                out.append((p, s))
                continue
            if reach is None:
                out.append((p, clean))
                continue
            etched, kept = boolean(p, reach, "and"), boolean(p, reach, "not")
            if etched:
                out.append((etched, clean))
            if kept:
                out.append((kept, s))
        return out

    # ------------------------------------------------------------ cross section
    def cross_section(self, layout, p0, p1, n=2001, upto=None):
        """Profile of the films along a cut, with rounded corners.

        Parameters
        ----------
        layout : Layout
            The masks.
        p0, p1 : (float, float)
            Ends of the cut [µm].
        n : int
            Points along the cut.
        upto : int, optional
            Stop after this many steps.

        Returns
        -------
        section : CrossSection
            The profile.
        """
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        x = np.linspace(0, np.linalg.norm(p1 - p0), n)
        P = p0 + np.linspace(0, 1, n)[:, None]*(p1 - p0)
        h = np.zeros(n)
        films = []                                              # [film, material, bottom, top]
        for number, step in enumerate(self.steps[:upto]):
            if isinstance(step, Deposit):
                top = _grow(x, h, step.thickness) if step.conformal else h + step.thickness
                films.append([step.film, step.material, h.copy(), top])
            elif isinstance(step, Etch):
                start = h.copy()
                if step.side == "back":
                    hit = inside(P, self._mask(layout, step))
                    hit = ~hit if step.keep else hit
                    for f in films:
                        if f[0] in step.films:
                            f[2] = np.where(hit, f[3], f[2])
                    continue
                # how deep the etch goes at each point, from the slope of the wall
                steps = np.linspace(0, 1, 9)
                deep = step.depth or max((np.max(f[3] - f[2]) for f in films if f[0] in step.films), default=0)
                reach = np.zeros(n)
                if step.slope:
                    for q in steps[1:]:
                        m = inside(P, self._mask(layout, step, np.tan(np.radians(step.slope))*q*deep))
                        reach = np.where(~m if step.keep else m, q*deep, reach)
                    reach = np.where(reach >= deep*(1 - 1e-9), step.depth or np.inf, reach)
                else:
                    m = inside(P, self._mask(layout, step))
                    reach = np.where(~m if step.keep else m, step.depth or np.inf, 0.0)
                for f in reversed(films):
                    above = np.max([g[3] for g in films if g is not f and g[3] is not None] + [np.full(n, -np.inf)], 0)
                    if f[0] in step.films:
                        open_ = f[3] >= above - 1e-9
                        f[3] = np.where(open_, np.maximum(f[2], np.minimum(f[3], start - reach)), f[3])
            else:
                # what the acid reaches is decided in the plane of the wafer, not along the cut
                left = self.build(layout, step.undercut + 10, upto=number + 1).select(step.film).bodies \
                    if step.undercut < 1e3 else []
                stays = inside(P, [q for b in left for q in b.polygons]) if left else np.zeros(n, bool)
                for f in films:
                    if f[0] == step.film:
                        f[3] = np.where(stays, f[3], f[2])
                films = [f for f in films if f[0] != step.film or stays.any()]
            h = np.max([f[3] for f in films] + [np.zeros(n)], axis=0)
        return CrossSection(x, [tuple(f) for f in films], self.substrate)


@dataclass
class CrossSection:
    """Films along a cut.

    Parameters
    ----------
    x : ndarray
        Position along the cut [µm].
    films : list of (str, str, ndarray, ndarray)
        Film, material, lower and upper surface [µm].
    substrate : str
        Material of the wafer below z = 0.
    """

    x: np.ndarray
    films: list
    substrate: str = "Si"

    def thickness(self, film):
        """Thickness of a film along the cut.

        Parameters
        ----------
        film : str
            Film name.

        Returns
        -------
        t : ndarray
            Thickness [µm], 0 where the film is missing.
        """
        return sum((top - bottom for name, _, bottom, top in self.films if name == film), np.zeros(len(self.x)))


def _grow(x, h, d):
    """Surface at the distance d from the surface h(x): an envelope of circles."""
    dx = x[1] - x[0]
    out = h + d
    for k in range(1, int(d/dx) + 1):
        r = np.sqrt(max(d*d - (k*dx)**2, 0))
        out[k:] = np.maximum(out[k:], h[:-k] + r)
        out[:-k] = np.maximum(out[:-k], h[k:] + r)
    return out


def _top(stack):
    return stack[-1][2] if stack else 0.0


def _exposed(stack, films, side):
    """Level at which the etch meets one of its films, or None."""
    if not stack:
        return None
    f, a, b = stack[-1] if side == "front" else stack[0]
    return (b if side == "front" else a) if f in films else None


def _cut(stack, films, surface, a, b, side):
    """Remove the films between the depths a and b below the surface."""
    lo, hi = (surface - b, surface - a) if side == "front" else (surface + a, surface + b)
    out, blocked = [], False
    for q in (reversed(stack) if side == "front" else stack):
        f, z0, z1 = q
        if f not in films:
            blocked = True
        if blocked:
            out.append(q)
            continue
        if z1 > hi + 1e-9:
            out.append((f, max(z0, hi), z1))
        if z0 < lo - 1e-9:
            out.append((f, z0, min(z1, lo)))
    return tuple(sorted(out, key=lambda q: q[1]))


def _merge(regions):
    """Join regions with the same stack."""
    out = {}
    for p, s in regions:
        key = tuple((f, round(a, 6), round(b, 6)) for f, a, b in s)
        out.setdefault(key, []).extend(p)
    merged = []
    for s, p in out.items():
        p = boolean(p, [], "or")
        if area(p) > 1e-6:
            merged.append((p, s))
    return merged


def load(name):
    """A generic process that comes with the package.

    Parameters
    ----------
    name : {"surface_poly", "soi", "piezo_soi"}
        Process name.

    Returns
    -------
    process : Process
        The process.
    """
    path = files("mems_sim")/"data"/f"process_{name}.json"
    if not path.is_file():
        raise KeyError(f'unknown process {name!r}, there are "surface_poly", "soi" and "piezo_soi"')
    return Process.read(path)
