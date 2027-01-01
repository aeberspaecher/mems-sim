"""Your own device, step by step: a recipe of parameters and named parts.

A `Recipe` is a list of steps. Each one adds a part, and says where it goes
by the name of a part that is already there::

    r = Recipe("shuttle", L=150, w=2)
    r.plate("mass", size=(100, 60), hole=4, pitch=20)
    r.path("arm", at=["mass.top", "mass.bottom"], shift=[-40, 40], route=["L"], width="w")
    r.anchor("foot", at="arm.end")
    r.comb("drive", at="mass.right", fingers=5)

    r.problems()                # [] or sentences that say what is wrong
    r.report()                  # mass, stiffness, modes, electrodes
    r.changed(L=200)            # the same device with longer arms

Numbers may be formulas of the parameters, such as ``"2*w + 1"``. A recipe is
a `devices.Device`, so masks, solid, finite elements and reduced model work as
for the built-in ones.

The same recipe is a text file in YAML, where every step starts with what it
adds and how the part is called::

    name: shuttle
    parameters:
      L: 150          # length of the arms
      w: 2
    steps:
      - plate: mass
        size: [100, 60]
        hole: 4
      - path: arm
        at: [mass.top, mass.bottom]
        shift: [-40, 40]
        route: [L]
        width: w
      - anchor: foot
        at: arm.end

`Recipe.read()` and `Recipe.save()` handle such files, and `schema()` describes
them for a program or a language model that writes recipes. From the command
line::

    python -m mems_sim.recipe shuttle.yaml --set L=200 --gds shuttle.gds
    python -m mems_sim.recipe --schema

**Families of devices.** A recipe can say what a design study may change:
`options` choose between topologies, `vary` gives the range of parameters.
A step with `when` exists only for some options::

    options:
      spring: [straight, folded]      # the first one is used
    vary:
      L: [60, 250]
    steps:
      - path: arm
        when: {spring: straight}
        ...

``r.changed(spring="folded", L=120)`` picks a member, `Recipe.topologies()`
lists them all, and `study.optimize()` searches for the best.

**Places.** ``"mass.top"`` is the middle of the upper edge of the part
``mass``; `shift` moves along the edge, towards +x or +y. Plates and anchors
have the edges ``left``, ``right``, ``top`` and ``bottom``, a path has an
``end``, and whatever has an electric contact has a ``contact``. A list of
places or of shifts makes one copy for each. ``"arm.end"`` then means the ends
of all copies and ``"arm.2.end"`` that of the second.

**Two processes.** The first step decides. After a `rim` come plates, paths and
piezoelectric meanders in the thick silicon of ``"piezo_soi"``, after a `membrane`
come resistors in the same process. Everything else uses the layers of
``"surface_poly"``. The entry `films` changes the films of the process, for example
their thickness.

`load()` has finished recipes: ``"shuttle"``, ``"accelerometer"``, ``"gyro"``,
``"pressure_sensor"``, ``"mirror"`` and ``"piezo_mirror"``, and the family
``"suspensions"``.

**Which mechanics.** Beam elements with rigid plates are right for stiff masses
on thin springs, as in accelerometers and gyroscopes. `report()` takes them for
these. A mirror bends and its supports are short and wide, so there `report()`
uses finite elements, and a membrane is a plate.

All edges run along x and y. What the beam model leaves out is listed in
`frames`.
"""

import argparse
import ast
import difflib
import inspect
import itertools
import json
import operator
import re
import sys
from dataclasses import dataclass, field, replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import yaml

from . import circuit as circuits, damping, drc, electrostatics as es, elements as el, materials, piezoresistive as pr, process as processes
from .devices import Device
from .fem import ElasticModel
from .frames import Frame, polygon_moments
from .layout import Layout, area, boolean, inside, offset, rect
from .mesh import Mesh
from .piezo import PiezoModel
from .plates import Laminate, Plate
from .rom import ReducedModel

KINDS = ("plate", "path", "anchor", "folded_flexure", "serpentine", "comb", "gap_comb", "electrode", "shield", "pad",
         "membrane", "resistor", "rim", "piezo_meander")
_SOI = ("membrane", "rim")                               # a recipe for piezo_soi starts with one of them
_WITH = {"membrane": ("membrane", "resistor"), "rim": ("rim", "plate", "path", "piezo_meander")}
_LAP = .5                                               # parts that are joined overlap by this much in the masks [µm]
_FILMS = ("POLY1", "SOI", "RESISTOR", "LEAD")       # where parts must not meet
_EDGES = {"right": (1, 0), "top": (0, 1), "left": (-1, 0), "bottom": (0, -1)}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCTIONS = {"sqrt": np.sqrt, "min": min, "max": max, "abs": abs, "floor": np.floor, "ceil": np.ceil}


class _Loader(yaml.SafeLoader):
    """YAML without surprises: a repeated entry is an error."""


def _mapping(loader, node):
    keys = [loader.construct_object(k) for k, _ in node.value]
    for i, k in enumerate(keys):
        if k in keys[:i]:
            raise yaml.constructor.ConstructorError(None, None, f"the entry {k!r} appears twice", node.value[i][0].start_mark)
    return loader.construct_mapping(node, deep=True)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _flow(value):
    """A value on one line of YAML."""
    return yaml.safe_dump(value, default_flow_style=True, width=float("inf"), allow_unicode=True).removesuffix("\n...\n").strip()


class RecipeError(ValueError):
    """A step that cannot be built; the message names the step and the remedy."""


def _hint(word, known):
    close = difflib.get_close_matches(str(word), list(known), 1)
    return f"did you mean {close[0]!r}?" if close else f"known: {', '.join(known) or 'none yet'}"


def evaluate(expression, names=None):
    """Value of a number or a formula.

    Only arithmetic is allowed, so a formula from an unknown source cannot run
    code.

    Parameters
    ----------
    expression : float or str
        A number, or a formula with ``+ - * / **``, brackets, `sqrt`, `min`,
        `max`, `abs`, `floor` and `ceil`.
    names : dict of str to (float or str), optional
        Parameters; they may be formulas of each other.

    Returns
    -------
    value : float
        The value.
    """
    names = names or {}

    def value(e, busy):
        if isinstance(e, (int, float, np.number)) and not isinstance(e, bool):
            return float(e)
        if not isinstance(e, str):
            raise RecipeError(f"{e!r} is neither a number nor a formula")
        try:
            return walk(ast.parse(e.strip(), mode="eval").body, e, busy)
        except (SyntaxError, ZeroDivisionError, OverflowError, TypeError, RecursionError) as error:
            raise RecipeError(f"cannot work out {e!r}: {error.args[0] if error.args else error}") from None

    def walk(n, e, busy):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id in busy:
                raise RecipeError(f"the parameter {n.id!r} depends on itself")
            if n.id not in names:
                raise RecipeError(f"unknown parameter {n.id!r} in {e!r}; {_hint(n.id, names)}")
            return value(names[n.id], (*busy, n.id))
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](walk(n.left, e, busy), walk(n.right, e, busy))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](walk(n.operand, e, busy))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCTIONS and not n.keywords:
            return float(_FUNCTIONS[n.func.id](*(walk(a, e, busy) for a in n.args)))
        raise RecipeError(f"only arithmetic is allowed in {e!r}")

    v = value(expression, ())
    if isinstance(v, complex) or not np.isfinite(v):
        raise RecipeError(f"{expression!r} is not a finite number")
    return v


# ---------------------------------------------------------------- what the steps leave behind
@dataclass
class _Place:
    """A point of a part: position, direction out of it, half the edge, side on which copies lie, width of a path."""

    part: str
    xy: np.ndarray
    out: np.ndarray
    half: float = 0.0
    side: float = 1.0
    kind: str = "edge"
    width: float = 0.0

    @property
    def along(self):
        """Direction of positive shifts."""
        return np.abs(self.out[::-1])


@dataclass
class _Part:
    """One copy of a step."""

    key: str
    step: str
    kind: str
    layout: Layout = field(default_factory=Layout)      # without the fingers that move with a plate
    places: dict = field(default_factory=dict)
    moving: list = field(default_factory=list)          # of a comb: the fingers on the plate
    plate: list = field(default_factory=list)           # outline of a plate
    attach: list = field(default_factory=list)          # where beams join a plate
    beams: list = field(default_factory=list)
    trusses: list = field(default_factory=list)
    fixed: list = field(default_factory=list)
    joined: set = field(default_factory=set)            # parts it is meant to touch
    info: dict = field(default_factory=dict)


def _stitch(place, width):
    """A small piece across a joint. Polygons that only share an edge may come apart in a mask file."""
    return rect(*place.xy, *(2*_LAP*np.abs(place.out) + width*place.along))


def _rotated(element, place):
    """An element made along +y at the origin, moved to an edge."""
    return element.transformed(*place.xy, np.arctan2(place.out[1], place.out[0]) - np.pi/2)


class Recipe(Device):
    """A device made of named parts.

    Parameters
    ----------
    name : str
        Name, also of the cell in mask files.
    **parameters : float or str
        Numbers the steps can use, or formulas of other parameters.
    """

    def __init__(self, name="device", **parameters):
        for k in parameters:
            self._check_name(k)
        self.name = name
        self._parameters = dict(parameters)
        self.values = {k: evaluate(v, parameters) for k, v in parameters.items()}   #: parameters as numbers
        self.steps = []                                 #: the steps as plain data
        self.options = {}                               #: topologies: name to list, the first one is used
        self.film_changes = {}                          #: changes of the films of the process
        self.ranges = {}                                #: parameter to (lowest, highest, step)
        self._parts = {}

    @staticmethod
    def _check_name(k):
        if not isinstance(k, str) or not k.isidentifier() or k in _FUNCTIONS:
            raise RecipeError(f"{k!r} cannot be the name of a parameter")

    # ------------------------------------------------------------ data
    @property
    def parameters(self):
        """The parameters as given; `changed()` gives a recipe with others."""
        return dict(self._parameters)

    @property
    def topology(self):
        """The chosen value of every option."""
        return {k: v[0] for k, v in self.options.items()}

    @property
    def _names(self):
        """What formulas may use: parameters and options that are numbers."""
        return {**self._parameters, **{k: v for k, v in self.topology.items() if type(v) in (int, float)}}

    def option(self, name, values):
        """Declare a choice between topologies.

        Steps added with ``when={name: value}`` exist only for that value, or
        for a list of values. An option that is a number can be used in formulas.

        Parameters
        ----------
        name : str
            Name of the option.
        values : list
            The choices, as words or numbers. The first one is used;
            `changed()` picks another.

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        self._check_name(name)
        if name in self._parameters:
            raise RecipeError(f"{name!r} is already a parameter")
        if self.steps:
            raise RecipeError("declare the options before the first step")
        if not isinstance(values, (list, tuple)) or not values or not all(isinstance(v, (str, int, float)) for v in values):
            raise RecipeError(f"option {name!r} needs a list of words or numbers")
        if len(set(values)) < len(values):
            raise RecipeError(f"option {name!r} has a value twice")
        self.options[name] = list(values)
        return self

    def vary(self, **ranges):
        """Say in which range a design study may change parameters.

        Parameters
        ----------
        **ranges : (float, float) or (float, float, float)
            Lowest and highest value of a parameter, and the step between
            allowed values, by default 0.1. Use 1 for a number of fingers.

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        for k, v in ranges.items():
            if k not in self._parameters:
                raise RecipeError(f"{self.name} has no parameter {k!r}; {_hint(k, self._parameters)}")
            if isinstance(v, str) or np.ndim(v) != 1 or len(v) not in (2, 3) or not all(
                    isinstance(q, (int, float)) for q in v):
                raise RecipeError(f"the range of {k!r} must be [lowest, highest] or [lowest, highest, step]")
            low, high, step = (*v, .1)[:3]
            if not low < high or step <= 0:
                raise RecipeError(f"the range of {k!r} must go from a lower to a higher value in positive steps")
            self.ranges[k] = (low, high, step)
        return self

    def films(self, **changes):
        """Change films of the process for this device.

        Parameters
        ----------
        **changes : dict
            For each film its new values, such as
            ``device={"thickness": "t"}`` or ``aln={"material": "PZT"}``. See
            `process.Deposit` for the names; numbers can be formulas.

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        fields = processes.Deposit.__dataclass_fields__
        for film, values in changes.items():
            if not isinstance(values, dict):
                raise RecipeError(f"film {film!r} needs entries such as thickness")
            for k, v in values.items():
                if k not in fields or k == "film":
                    raise RecipeError(f"film {film!r} has no value {k!r}; {_hint(k, [f for f in fields if f != 'film'])}")
                if k not in ("material", "conformal"):
                    self._n(v, f"{k} of {film}", 0 if k == "thickness" else None)
            self.film_changes[film] = {**self.film_changes.get(film, {}), **values}
        return self

    @property
    def pdk(self):
        """The process with the changes of `films()`."""
        out = processes.load(self.process)
        for film, values in self.film_changes.items():
            try:
                out = out.changed(film=film, **{k: v if k in ("material", "conformal") else self._n(v, k)
                                                for k, v in values.items()})
            except KeyError:
                raise RecipeError(f"{out.name} has no film {film!r}; {_hint(film, out.films)}") from None
        return out

    def topologies(self):
        """All combinations of the options.

        Returns
        -------
        recipes : list of Recipe
            One per combination, the chosen one first.
        """
        return [self.changed(**dict(zip(self.options, c))) for c in itertools.product(*self.options.values())]

    def __repr__(self):
        lines = [f"Recipe {self.name!r}"]
        lines += [f"  {k}: {v[0]}, or {', '.join(map(str, v[1:]))}" for k, v in self.options.items()]
        lines += [f"  {k} = {v}" + ("  ({:g} to {:g})".format(*self.ranges[k]) if k in self.ranges else "")
                  for k, v in self._parameters.items()]
        for s in self.steps:
            (kind, name), *rest = s.items()
            lines.append(f"  {name}: {kind}({', '.join(f'{k}={_flow(v)}' for k, v in rest)})")
        return "\n".join(lines)

    def to_dict(self):
        """The recipe as plain data.

        Returns
        -------
        data : dict
            ``name``, ``parameters`` and ``steps``, and ``options`` and
            ``vary`` if there are any, ready for YAML or JSON.
        """
        d = {"name": self.name}
        if self.options:
            d["options"] = self.options
        d["parameters"] = self._parameters
        if self.film_changes:
            d["films"] = self.film_changes
        if self.ranges:
            d["vary"] = {k: v[:2] if v[2] == .1 else v for k, v in self.ranges.items()}
        return json.loads(json.dumps({**d, "steps": self.steps}, default=lambda v: v.tolist()))

    @classmethod
    def from_dict(cls, data):
        """Build a recipe from plain data.

        Parameters
        ----------
        data : dict
            As `to_dict()` returns it; `schema()` describes it.

        Returns
        -------
        recipe : Recipe
            The recipe.
        """
        if not isinstance(data, dict):
            raise RecipeError("a recipe is an object with name, parameters and steps")
        known = ("name", "options", "parameters", "films", "vary", "steps")
        odd = [k for k in data if k not in known]
        if odd:
            raise RecipeError(f"unknown entry {odd[0]!r}; {_hint(odd[0], known)}")
        parameters, steps = data.get("parameters", {}), data.get("steps", [])
        options, ranges = data.get("options", {}), data.get("vary", {})
        if not all(isinstance(q, dict) for q in (parameters, options, ranges)) or not isinstance(steps, list):
            raise RecipeError("options, parameters and vary must be 'name: value' entries, and steps a list")
        out = cls(str(data.get("name", "device")))
        out.__init__(out.name, **parameters)
        for k, v in options.items():
            out.option(k, v)
        out.films(**data.get("films", {}))
        out.vary(**ranges)
        for i, s in enumerate(steps, 1):
            if not isinstance(s, dict) or not s or not all(isinstance(k, str) for k in s):
                raise RecipeError(f"step {i} must start with a kind and a name, e.g. 'plate: mass'")
            kind = next((k for k in s if k in KINDS), None)
            if kind is None:
                first = next(iter(s))
                raise RecipeError(f"step {i}: there is no part of the kind {first!r}; {_hint(first, KINDS)}")
            out.add(kind, s[kind], **{k: v for k, v in s.items() if k != kind})
        return out

    def save(self, path):
        """Write the recipe as YAML.

        Parameters
        ----------
        path : str or Path
            File name.

        Returns
        -------
        path : Path
            The file.
        """
        path = Path(path)
        path.write_text(self.to_yaml(), encoding="utf-8")
        return path

    def to_yaml(self):
        """The recipe as YAML text.

        Returns
        -------
        text : str
            The content of a file; comments of a file it came from are lost.
        """
        lines, d = [f"name: {_flow(self.name)}"], self.to_dict()
        for entry in ("options", "parameters", "films", "vary"):
            if d.get(entry):
                lines += [f"{entry}:"] + [f"  {k}: {_flow(v)}" for k, v in d[entry].items()]
        lines.append("steps:" if self.steps else "steps: []")
        for s in self.steps:
            lines += [f"  {' ' if i else '-'} {k}: {_flow(v)}" for i, (k, v) in enumerate(s.items())]
        return "\n".join(lines) + "\n"

    @classmethod
    def from_yaml(cls, text):
        """Build a recipe from YAML text.

        Parameters
        ----------
        text : str
            Content of a recipe file. JSON is valid YAML and works as well.

        Returns
        -------
        recipe : Recipe
            The recipe.
        """
        try:
            return cls.from_dict(yaml.load(text, Loader=_Loader))
        except yaml.YAMLError as error:
            raise RecipeError(f"this is not valid YAML: {' '.join(str(error).split())}") from None

    @classmethod
    def read(cls, path):
        """Read a recipe from a YAML file.

        Parameters
        ----------
        path : str or Path
            File name.

        Returns
        -------
        recipe : Recipe
            The recipe.
        """
        return cls.from_yaml(Path(path).read_text(encoding="utf-8"))

    def changed(self, **parameters):
        """The same recipe with other parameters or options.

        Parameters
        ----------
        **parameters : float or str
            New values of existing parameters, and choices of options.

        Returns
        -------
        recipe : Recipe
            A new recipe.
        """
        d = self.to_dict()
        for k, v in parameters.items():
            if k in self.options:
                if v not in self.options[k]:
                    raise RecipeError(f"option {k!r} has no choice {v!r}; {_hint(v, map(str, self.options[k]))}")
                d["options"][k] = [v] + [q for q in self.options[k] if q != v]
            elif k in self._parameters:
                d["parameters"][k] = v
            else:
                raise RecipeError(f"{self.name} has no parameter {k!r}; {_hint(k, [*self._parameters, *self.options])}")
        return type(self).from_dict(d)

    # ------------------------------------------------------------ steps
    def add(self, kind, name, when=None, **arguments):
        """Add a part by the name of its kind, as the steps in a file do.

        Parameters
        ----------
        kind : str
            One of `KINDS`, the methods below.
        name : str
            Name of the new part. Steps that exclude each other by `when` may
            share a name.
        when : dict, optional
            Options this step belongs to, such as ``{"spring": "folded"}`` or
            ``{"spring": ["folded", "straight"]}``. For others it is skipped.
        **arguments
            Arguments of that method.

        Returns
        -------
        recipe : Recipe
            The recipe itself. After an error it is unchanged.
        """
        if kind not in KINDS:
            raise RecipeError(f"{name}: there is no part of the kind {kind!r}; {_hint(kind, KINDS)}")
        where = f"{kind} {name!r}"
        first = next(iter(self.steps[0])) if self.steps else kind
        allowed = _WITH.get(first) or [k for k in KINDS if k not in ("membrane", "resistor", "rim", "piezo_meander")]
        if kind not in allowed:
            hint = "must come after a membrane or a rim" if first == kind else f"does not go with a recipe that starts with a {first}"
            raise RecipeError(f"{where}: this part {hint}")
        if not isinstance(name, str) or not name.isidentifier():
            raise RecipeError(f"{where}: a name consists of letters, digits and _ and does not start with a digit")
        active = self._chosen(where, when)
        if active and any(p.step == name for p in self._parts.values()):
            raise RecipeError(f"{where}: this name is taken")
        known = {k: p for k, p in inspect.signature(getattr(Recipe, kind)).parameters.items() if k not in ("self", "name")}
        for k in arguments:
            if k not in known:
                raise RecipeError(f"{where}: unknown argument {k!r}; {_hint(k, known)}")
        for k, p in known.items():
            if p.default is p.empty and k not in arguments:
                raise RecipeError(f"{where}: the argument {k!r} is missing")
        full = {k: arguments.get(k, p.default) for k, p in known.items()}
        try:
            parts = getattr(self, f"_make_{kind}")(name, **full) if active else []
        except RecipeError as error:
            raise RecipeError(f"{where}: {error}") from None
        except (TypeError, ValueError, IndexError) as error:
            raise RecipeError(f"{where}: {error}") from error
        for p in parts:
            self._parts[p.key] = p
        used = {k: v for k, v in full.items() if k in arguments and (known[k].default is known[k].empty
                                                                     or v != known[k].default)}
        plain = json.dumps(used, default=lambda v: v.tolist())           # numpy numbers and arrays as plain ones
        self.steps.append({kind: name, **({"when": dict(when)} if when else {}), **json.loads(plain)})
        self.__dict__.pop("element", None)
        self.__dict__.pop("_loose_found", None)
        return self

    def _chosen(self, where, when):
        """Whether a step belongs to the chosen topology."""
        if when is None:
            return True
        if not isinstance(when, dict):
            raise RecipeError(f"{where}: when needs options and their values, e.g. {{spring: folded}}")
        for k, v in when.items():
            if k not in self.options:
                raise RecipeError(f"{where}: there is no option {k!r}; {_hint(k, self.options)}")
            for q in v if isinstance(v, list) else [v]:
                if q not in self.options[k]:
                    raise RecipeError(f"{where}: option {k!r} has no choice {q!r}; {_hint(q, map(str, self.options[k]))}")
        return all(self.options[k][0] in (v if isinstance(v, list) else [v]) for k, v in when.items())

    def plate(self, name, size, at=(0, 0), hole=0, pitch=20):
        """Add a stiff plate, the moving mass.

        Parameters
        ----------
        name : str
            Name of the part.
        size : (float, float)
            Width along x and height along y [µm].
        at : (float, float) or place
            Centre [µm], or the end of a path the plate hangs on.
        hole, pitch : float
            Side and distance of the etch holes [µm], 0 for none. A plate
            wider than about 40 µm needs them to come free.

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("plate", name, size=size, at=at, hole=hole, pitch=pitch)

    def path(self, name, at, route=None, width=2, shift=0, to=None, cross_width=None):
        """Add a beam, straight or with right angles: the springs.

        Parameters
        ----------
        name : str
            Name of the part.
        at : place or list of places
            Where it starts, e.g. ``"mass.top"``.
        route : list
            Lengths [µm] and directions in turn, e.g. ``[100, "outward", 12,
            "back", 80]``. It starts ``"forward"``, away from the part.
            ``"outward"`` is along the edge, away from its middle (for a shift
            of 0 towards +x or +y), ``"inward"`` the opposite. May be left out
            with `to`.
        width : float
            Width [µm].
        shift : float or list
            Distance of the start from the middle of the edge [µm].
        to : place or list of places
            A plate or anchor where the path ends.
        cross_width : float
            Width of the pieces that run outward or inward [µm], by default
            `width`. Wide ones make a folded spring behave like the formula.

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("path", name, at=at, route=route, width=width, shift=shift, to=to, cross_width=cross_width)

    def anchor(self, name, at, size=12):
        """Add a foot that holds the film on the wafer.

        Parameters
        ----------
        name : str
            Name of the part.
        at : (float, float) or place or list of places
            Centre [µm], or the end of a path.
        size : float or (float, float)
            Size along x and y [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("anchor", name, at=at, size=size)

    def folded_flexure(self, name, at, length, width=2, pitch=14, truss_width=None, size=10):
        """Add a folded spring with its anchor; it is soft along the edge.

        Parameters
        ----------
        name : str
            Name of the part.
        at : place or list of places
            Edge of a plate.
        length, width : float
            Length and width of the beams [µm].
        pitch : float
            Distance between the beams [µm]; the outer two join the plate at
            1.5 times this distance from the middle of the edge.
        truss_width : float
            Width of the piece that joins the beams [µm], by default 4 widths.
        size : float
            Height of the anchor [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("folded_flexure", name, at=at, length=length, width=width, pitch=pitch, truss_width=truss_width,
                        size=size)

    def serpentine(self, name, at, turns, span, pitch=8, width=2, shift=0, size=12):
        """Add a meander spring with its anchor.

        Parameters
        ----------
        name : str
            Name of the part.
        at : place or list of places
            Edge of a plate.
        turns : int
            Number of long pieces.
        span : float
            Length of the long pieces [µm].
        pitch : float
            Distance between them [µm].
        width : float
            Width of the line [µm].
        shift : float or list
            Distance from the middle of the edge [µm].
        size : float
            Size of the anchor [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("serpentine", name, at=at, turns=turns, span=span, pitch=pitch, width=width, shift=shift, size=size)

    def comb(self, name, at, fingers, length=30, width=3, gap=2, overlap=15, shift=0):
        """Add a comb drive: an electrode that pulls a plate away from its edge.

        Parameters
        ----------
        name : str
            Name of the part and of the electrode.
        at : place or list of places
            Edge of a plate. Copies count as one electrode.
        fingers : int
            Number of moving fingers.
        length, width : float
            Length and width of the fingers [µm].
        gap, overlap : float
            Gap and overlap of the fingers [µm].
        shift : float or list
            Distance from the middle of the edge [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("comb", name, at=at, fingers=fingers, length=length, width=width, gap=gap, overlap=overlap,
                        shift=shift)

    def gap_comb(self, name, at, fingers, length=60, width=3, gap=2, gap_back=3, overlap=50, shift=0):
        """Add a differential comb: the plate moves along the edge and closes gaps.

        It has the two electrodes ``<name>_plus`` and ``<name>_minus``. Motion
        towards +x or +y closes the gaps to the first.

        Parameters
        ----------
        name : str
            Name of the part.
        at : place or list of places
            Edge of a plate. Copies count as one pair of electrodes.
        fingers : int
            Number of moving fingers.
        length, width : float
            Length and width of the fingers [µm].
        gap, gap_back : float
            Gap to the two fixed fingers of a cell, and between cells [µm].
        overlap : float
            Overlap of the fingers [µm].
        shift : float or list
            Distance from the middle of the edge [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("gap_comb", name, at=at, fingers=fingers, length=length, width=width, gap=gap, gap_back=gap_back,
                        overlap=overlap, shift=shift)

    def electrode(self, name, under, margin=2, side="all", gap=6):
        """Add an electrode on the wafer that pulls a plate down.

        Parameters
        ----------
        name : str
            Name of the part and of the electrode.
        under : str
            Name of the plate.
        margin : float
            How far the electrode stays inside the edge of the plate [µm].
        side : {"all", "left", "right", "top", "bottom"}
            Half of the plate the electrode lies under. One half tilts it.
        gap : float
            Distance between the electrodes of two halves [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("electrode", name, under=under, margin=margin, side=side, gap=gap)

    def shield(self, name, size, at=(0, 0)):
        """Add a conducting area on the wafer at the potential of the mass.

        Without it the wafer pulls a plate down when a comb is on. It must
        reach below an anchor of the moving part.

        Parameters
        ----------
        name : str
            Name of the part.
        size : (float, float)
            Size along x and y [µm].
        at : (float, float)
            Centre [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("shield", name, size=size, at=at)

    def pad(self, name, at, to, via=(), size=80, trace=8):
        """Add a bond pad with a line on the wafer to one or more contacts.

        Parameters
        ----------
        name : str
            Name of the part.
        at : (float, float)
            Centre [µm].
        to : place or list of places
            What to connect, e.g. ``"drive.contact"``; a `gap_comb` has the
            contacts ``plus`` and ``minus``.
        via : list of (float, float)
            Corners of the line on its way [µm].
        size : float
            Side of the pad [µm].
        trace : float
            Width of the line [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("pad", name, at=at, to=to, via=via, size=size, trace=trace)

    def membrane(self, name, size, at=(0, 0), rim=200):
        """Add a silicon membrane over a cavity etched from the back.

        Parameters
        ----------
        name : str
            Name of the part.
        size : (float, float)
            Width along x and height along y [µm].
        at : (float, float)
            Centre [µm].
        rim : float
            Width of the silicon around it [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("membrane", name, size=size, at=at, rim=rim)

    def resistor(self, name, at, length=50, width=8, inset=8, spacing=24, sheet=200, doping=3e18):
        """Add a piezoresistor at an edge of a membrane, with two bond pads.

        It runs along x. At the left and right edge it has two strips side by
        side, at the top and bottom edge one strip of twice the length. One
        resistor at each of the four edges makes a bridge.

        Parameters
        ----------
        name : str
            Name of the part.
        at : place or list of places
            Edge of a membrane.
        length, width : float
            Length and width of a strip [µm].
        inset : float
            Distance from the edge of the membrane [µm].
        spacing : float
            Distance of the two strips [µm].
        sheet : float
            Sheet resistance [Ω].
        doping : float
            Boron concentration [1/cm³].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("resistor", name, at=at, length=length, width=width, inset=inset, spacing=spacing, sheet=sheet,
                        doping=doping)

    def rim(self, name, opening, width=300):
        """Add the frame of thick silicon around an opening etched from the back.

        Its edges ``left``, ``right``, ``top`` and ``bottom`` are those of the
        opening; parts start there and go inwards.

        Parameters
        ----------
        name : str
            Name of the part.
        opening : (float, float)
            Width along x and height along y of the opening [µm].
        width : float
            Width of the frame [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("rim", name, opening=opening, width=width)

    def piezo_meander(self, name, at, to, shift, limbs=4, length=1000, width=150, gap=30, link=60):
        """Add a folded spring of piezoelectric limbs that turns a plate.

        The first limb starts at the rim, and each next one lies closer to the
        middle. Neighbouring limbs get opposite voltages, so that one bends up
        and the next one down and their angles add. The springs at the opposite
        edge of the rim have the opposite sign.

        Parameters
        ----------
        name : str
            Name of the part.
        at : place or list of places
            Edge of the rim at which the first limb starts.
        to : str
            Name of the plate.
        shift : float or list
            Distance of the first limb from the middle of the edge [µm].
        limbs : int
            Number of limbs.
        length, width : float
            Length and width of the limbs [µm].
        gap : float
            Gap between them [µm].
        link : float
            Width of the pieces that join them [µm].

        Returns
        -------
        recipe : Recipe
            The recipe itself.
        """
        return self.add("piezo_meander", name, at=at, to=to, shift=shift, limbs=limbs, length=length, width=width, gap=gap,
                        link=link)

    # ------------------------------------------------------------ helpers of the steps
    def _n(self, value, what, least=None):
        """A number; with `least` it must be larger than that."""
        v = evaluate(value, self._names)
        if least is not None and v <= least:
            raise RecipeError(f"{what} is {v:g}, it must be larger than {least:g}")
        return v

    def _count(self, value, what):
        v = self._n(value, what, 0)
        if abs(v - round(v)) > 1e-9:
            raise RecipeError(f"{what} is {v:g}, it must be a whole number (use floor() in a formula)")
        return int(round(v))

    def _pair(self, value, what, least=None):
        if isinstance(value, str) or np.ndim(value) != 1 or len(value) != 2:
            raise RecipeError(f"{what} must be two numbers, not {value!r}")
        return np.array([self._n(v, what, least) for v in value])

    def _find(self, step):
        found = [p for p in self._parts.values() if step in (p.step, p.key)]
        if not found:
            raise RecipeError(f"there is no part {step!r}; {_hint(step, dict.fromkeys(p.step for p in self._parts.values()))}")
        return found

    def _is_point(self, at):
        return not isinstance(at, str) and len(at) == 2 and not any(isinstance(q, str) and "." in q for q in at)

    def _places(self, at, kinds=()):
        """All places a reference means."""
        refs = [at] if isinstance(at, str) else list(at)
        out = []
        for ref in refs:
            if not isinstance(ref, str) or "." not in ref:
                raise RecipeError(f"{ref!r} is no place; write part.place, e.g. 'mass.top'")
            step, _, place = ref.rpartition(".")
            for p in self._find(step):
                if place not in p.places:
                    raise RecipeError(f"{step!r} has no place {place!r}; {_hint(place, p.places)}")
                if kinds and p.kind not in kinds:
                    raise RecipeError(f"{ref!r} belongs to a {p.kind}, this needs a {' or '.join(kinds)}")
                out.append(p.places[place])
        return out

    def _starts(self, at, shift=0, kinds=(), room=0.0):
        """Places with their shifts, one per copy; `room` is the half width that must fit on the edge."""
        shifts = [self._n(s, "shift") for s in (shift if isinstance(shift, (list, tuple, np.ndarray)) else [shift])]
        out = []
        for p in self._places(at, kinds):
            for s in shifts:
                if p.kind == "end" and s:
                    raise RecipeError("a shift needs an edge, not the end of a path")
                if p.kind == "contact":
                    raise RecipeError(f"a contact of {p.part!r} is for pads; use one of its edges")
                if p.kind == "edge" and abs(s) + room > p.half + 1e-6:
                    raise RecipeError(f"it does not fit on the edge of {p.part!r}: it reaches {abs(s) + room:g} µm from the "
                                      f"middle, and the edge ends at {p.half:g} µm")
                out.append(replace(p, xy=p.xy + s*p.along, side=np.sign(s) or p.side))
        if not out:
            raise RecipeError("no place given")
        return out

    @staticmethod
    def _keys(name, items):
        return [name] if len(items) == 1 else [f"{name}.{i + 1}" for i in range(len(items))]

    def _join(self, place, part):
        """Note that a part is fastened at a place."""
        other = self._parts[place.part]
        part.joined.add(other.key)
        if other.kind == "plate":
            other.attach.append(place.xy)
        elif other.kind in ("anchor", "rim"):
            other.fixed.append(tuple(place.xy))

    @staticmethod
    def _edge_places(key, c, size):
        return {k: _Place(key, c + np.array(d)*size/2, np.array(d, float), size[1 if d[0] else 0]/2)
                for k, d in _EDGES.items()}

    # ------------------------------------------------------------ making the parts
    def _make_plate(self, name, size, at, hole, pitch):
        size = self._pair(size, "size", 0)
        hole, pitch = self._n(hole, "hole", -1e-9), self._n(pitch, "pitch", 0)
        if hole and pitch <= hole:
            raise RecipeError(f"the pitch of the holes ({pitch:g}) must be larger than the holes ({hole:g})")
        if self._is_point(at):
            centres, ends = [self._pair(at, "at")], [None]
        else:
            ends = self._starts(at, kinds=("path",))
            centres = [p.xy + p.out*size/2 for p in ends]
        out = []
        for key, c, end in zip(self._keys(name, centres), centres, ends):
            e = el.plate(*size, hole=hole, pitch=pitch, x=c[0], y=c[1], layer=self.mask)
            p = _Part(key, name, "plate", e.layout, self._edge_places(key, c, size), plate=e.plates[0][0],
                      info={"size": size, "centre": c, "hole": hole, "pitch": pitch})
            if end is not None:
                p.layout = p.layout.add(self.mask, _stitch(end, end.width))
                p.attach.append(end.xy)
                p.joined.add(end.part)
            out.append(p)
        return out

    def _make_path(self, name, at, route, width, shift, to, cross_width):
        w = self._n(width, "width", 0)
        wide = w if cross_width is None else self._n(cross_width, "cross_width", 0)
        starts = self._starts(at, shift, ("plate", "anchor", "path", "rim"), w/2)
        ends = [None]*len(starts) if to is None else self._starts(to, shift, ("plate", "anchor", "rim"), w/2)
        if len(ends) != len(starts):
            raise RecipeError(f"{len(starts)} starts but {len(ends)} ends")
        if route is None and to is None:
            raise RecipeError("give a route, or the place where it ends with to=")
        if route is not None and (isinstance(route, str) or not np.iterable(route)):
            route = [route]
        out = []
        for key, a, b in zip(self._keys(name, starts), starts, ends):
            ways = {"forward": a.out, "back": -a.out, "outward": a.side*a.along, "inward": -a.side*a.along}
            points, d, turned, pieces = [a.xy], "forward", True, []
            for q in route if route is not None else [float((b.xy - a.xy) @ a.out)]:
                if isinstance(q, str) and q in ways:
                    if q != d and np.allclose(ways[q], -ways[d]):
                        raise RecipeError(f"the route turns from {d} straight to {q}; put a piece across in between")
                    d, turned = q, True
                    continue
                if isinstance(q, str) and q.isidentifier() and q not in self._names:
                    raise RecipeError(f"{q!r} in the route is neither a direction nor a parameter; "
                                      f"{_hint(q, [*ways, *self._names])}")
                if not turned:
                    raise RecipeError("two lengths follow each other in the route; put a direction in between")
                points.append(points[-1] + ways[d]*self._n(q, "a length of the route", 0))
                pieces.append(wide if d in ("outward", "inward") else w)
                turned = False
            if not pieces or turned:
                raise RecipeError("the route must end with a length")
            points = np.array(points)
            if b is not None and np.abs(points[-1] - b.xy).max() > 1e-3:
                dx, dy = b.xy - points[-1]
                raise RecipeError(f"the path misses its end at {b.part!r} by {dx:g} µm along x and {dy:g} µm along y")
            shapes = []
            for i, pw in enumerate(pieces):
                e = (points[i + 1] - points[i])/np.linalg.norm(points[i + 1] - points[i])
                # reach over the corner by half the width of the neighbour
                p = points[i] - e*(pieces[i - 1]/2 if i else 0)
                q = points[i + 1] + e*(pieces[i + 1]/2 if i + 1 < len(pieces) else 0)
                shapes.append(rect(*(p + q)/2, *(np.abs(q - p) + pw*np.abs(e[::-1]))))
            shapes.append(_stitch(a, w))
            if b is not None:
                shapes.append(_stitch(b, pieces[-1]))
            part = _Part(key, name, "path", Layout({self.mask: shapes}),
                         {"end": _Place(key, points[-1], e, 0.0, a.side, "end", pieces[-1])},
                         beams=[(points[i:i + 2], pw) for i, pw in enumerate(pieces)], info={"start": a, "stop": b})
            out.append(part)
        for p in out:                                                   # only when nothing went wrong
            self._join(p.info["start"], p)
            if p.info["stop"] is not None:
                self._join(p.info["stop"], p)
        return out

    def _make_anchor(self, name, at, size):
        size = self._pair(size, "size", 4) if np.ndim(size) else np.full(2, self._n(size, "size", 4))
        if self._is_point(at):
            centres, ends = [self._pair(at, "at")], [None]
        else:
            ends = self._starts(at, kinds=("path",))
            centres = [p.xy + p.out*size/2 for p in ends]
        out = []
        for key, c, end in zip(self._keys(name, centres), centres, ends):
            p = _Part(key, name, "anchor", el.anchor(*c, size).layout,
                      {**self._edge_places(key, c, size), "contact": _Place(key, c, np.zeros(2), kind="contact")})
            if end is not None:
                p.layout = p.layout.add("POLY1", _stitch(end, end.width))
                p.fixed.append(tuple(end.xy))
                p.joined.add(end.part)
            out.append(p)
        return out

    def _spring(self, name, starts, element, foot, joints, width):
        """Copies of a spring from the element library."""
        out = []
        for key, a in zip(self._keys(name, starts), starts):
            e = _rotated(element, a)
            c = _rotated(el.Element(Layout({"p": [np.array([foot])]})), a).layout["p"][0][0]
            lay = e.layout.add("POLY1", [_stitch(replace(a, xy=a.xy + s*a.along), width) for s in joints])
            out.append(_Part(key, name, "spring", lay, {"contact": _Place(key, c, np.zeros(2), kind="contact")},
                             beams=e.beams, trusses=e.plates, fixed=e.fixed, joined={a.part}))
            for s in joints:
                self._parts[a.part].attach.append(a.xy + s*a.along)
        return out

    def _make_folded_flexure(self, name, at, length, width, pitch, truss_width, size):
        L, w, p, size = (self._n(v, k, 0) for v, k in ((length, "length"), (width, "width"), (pitch, "pitch"), (size, "size")))
        wt = None if truss_width is None else self._n(truss_width, "truss_width", 0)
        if L <= size + 4:
            raise RecipeError(f"the length must be larger than size + 4 = {size + 4:g} µm")
        starts = self._starts(at, 0, ("plate",), 1.5*p + w/2)
        return self._spring(name, starts, el.folded_flexure(0, 0, L, w, p, wt, size=size), (0, 4 + size/2), (-1.5*p, 1.5*p), w)

    def _make_serpentine(self, name, at, turns, span, pitch, width, shift, size):
        n = self._count(turns, "turns")
        span, pitch, w, size = (self._n(v, k, 0) for v, k in ((span, "span"), (pitch, "pitch"), (width, "width"),
                                                              (size, "size")))
        starts = self._starts(at, shift, ("plate",), w/2)
        e = el.serpentine(0, 0, n, span, pitch, w, size=size)
        return self._spring(name, starts, e, (0, e.fixed[0][1] + size/2), (0.0,), w)

    def _make_comb(self, name, at, fingers, length, width, gap, overlap, shift):
        n = self._count(fingers, "fingers")
        L, w, g, o = (self._n(v, k, 0) for v, k in ((length, "length"), (width, "width"), (gap, "gap"), (overlap, "overlap")))
        if o >= L:
            raise RecipeError(f"the overlap ({o:g}) must be smaller than the length of the fingers ({L:g})")
        starts = self._starts(at, shift, ("plate",), ((n - 1)*2*(w + g) + w)/2)
        moving, fixed = el.comb_drive(n, L, w, g, o)
        moving = [q + np.array([0, -_LAP])*(q[:, 1:] < 1e-9) for q in moving]
        out = []
        for key, a in zip(self._keys(name, starts), starts):
            m, f = (_rotated(q, a) for q in (el.Element(Layout({"m": moving})), fixed))
            c = a.xy + a.out*(2*L - o + 4)
            out.append(_Part(key, name, "comb", Layout(f.layout.layers),
                             {"contact": _Place(key, c, np.zeros(2), kind="contact")}, m.layout["m"], joined={a.part},
                             info={"plate": a.part, "axis": "xy"[int(abs(a.out[1]))], "direction": int(a.out.sum()),
                                   "fingers": n, "width": w, "gap": g, "overlap": o}))
        return out

    def _make_gap_comb(self, name, at, fingers, length, width, gap, gap_back, overlap, shift):
        n = self._count(fingers, "fingers")
        L, w, g, gb, o = (self._n(v, k, 0) for v, k in ((length, "length"), (width, "width"), (gap, "gap"),
                                                        (gap_back, "gap_back"), (overlap, "overlap")))
        if o >= L:
            raise RecipeError(f"the overlap ({o:g}) must be smaller than the length of the fingers ({L:g})")
        starts = self._starts(at, shift, ("plate",), n*(3*w + 2*g + gb)/2)
        moving, fixed = el.gap_comb(n, L, w, g, gb, o)
        moving = [q + np.array([-_LAP, 0])*(q[:, :1] < 1e-9) for q in moving]
        out = []
        for key, a in zip(self._keys(name, starts), starts):
            # made along +x with "upper" towards +y; turned so that "upper" stays on the positive side
            flip, angle = {(1, 0): (False, 0), (-1, 0): (True, 0), (0, 1): (True, -np.pi/2), (0, -1): (False, -np.pi/2)}[
                tuple(int(q) for q in a.out)]
            m, f = (q.transformed(*a.xy, angle, flip) for q in (Layout({"m": moving}), fixed.layout))
            places = {k: _Place(key, f.ports[q].xy, np.zeros(2), kind="contact")
                      for k, q in (("plus", "upper"), ("minus", "lower"))}
            out.append(_Part(key, name, "gap_comb", Layout(f.layers), places, m["m"], joined={a.part},
                             info={"plate": a.part, "axis": "xy"[int(abs(a.out[0]))], "fingers": n, "width": w, "gap": g,
                                   "overlap": o}))
        return out

    def _make_electrode(self, name, under, margin, side, gap):
        plates = self._find(under)
        if any(p.kind != "plate" for p in plates):
            raise RecipeError(f"{under!r} is no plate")
        if side != "all" and side not in _EDGES:
            raise RecipeError(f"side is {side!r}; {_hint(side, ['all', *_EDGES])}")
        margin, gap = self._n(margin, "margin"), self._n(gap, "gap", 0)
        out = []
        for key, p in zip(self._keys(name, plates), plates):
            size, c = p.info["size"] - 2*margin, p.info["centre"]
            if side != "all":                                            # the half beyond the middle
                d = np.array(_EDGES[side], float)
                half = np.where(d != 0, (size - gap)/2, size)
                c, size = c + d*(half + gap)/2, half
            if size.min() <= 0:
                raise RecipeError("the margin leaves nothing of the electrode")
            out.append(_Part(key, name, "electrode", Layout({"POLY0": [rect(*c, *size)]}),
                             {"contact": _Place(key, c, np.zeros(2), kind="contact")}, info={"plate": p.key, "axis": "z"}))
        return out

    def _make_shield(self, name, size, at):
        c = self._pair(at, "at")
        return [_Part(name, name, "shield", Layout({"POLY0": [rect(*c, *self._pair(size, "size", 0))]}),
                      {"contact": _Place(name, c, np.zeros(2), kind="contact")})]

    def _make_pad(self, name, at, to, via, size, trace):
        at, size, trace = self._pair(at, "at"), self._n(size, "size", 12), self._n(trace, "trace", 0)
        via = [self._pair(v, "via") for v in via]
        ends = self._places(to)
        if any(p.kind != "contact" for p in ends):
            raise RecipeError("a pad connects to contacts, e.g. 'foot.contact'")
        e = sum((el.pad(*at, size, [*via, p.xy], trace, name=name.replace("_", " ")) for p in ends), el.Element())
        return [_Part(name, name, "pad", e.layout.merged(), info={"centre": at, "to": [to] if isinstance(to, str) else list(to)})]

    def _make_membrane(self, name, size, at, rim):
        if self._parts:
            raise RecipeError("a recipe has one membrane, and it is the first part")
        size, c, rim = self._pair(size, "size", 0), self._pair(at, "at"), self._n(rim, "rim", 0)
        return [_Part(name, name, "membrane", Layout({"SOI": [rect(*c, *(size + 2*rim))], "TRENCH": [rect(*c, *size)]}),
                      self._edge_places(name, c, size), info={"size": size, "centre": c, "rim": rim})]

    def _make_resistor(self, name, at, length, width, inset, spacing, sheet, doping):
        L, w, inset, gap, sheet, doping = (self._n(v, k, 0) for v, k in (
            (length, "length"), (width, "width"), (inset, "inset"), (spacing, "spacing"), (sheet, "sheet"),
            (doping, "doping")))
        pad, out = 80.0, []
        starts = self._starts(at, 0, ("membrane",), L + 16)
        rim = self._parts[starts[0].part].info["rim"]
        if rim < pad + 50:
            raise RecipeError(f"the bond pads need a rim of at least {pad + 50:g} µm, not {rim:g}")
        for key, a in zip(self._keys(name, starts), starts):
            def q(u, v, a=a):
                """Point u outside the edge and v along it."""
                return a.xy + u*a.out + v*a.along

            def box(u0, u1, v0, v1):
                p = np.array([q(u0, v0), q(u1, v1)])
                return rect(*p.mean(0), *np.abs(p[1] - p[0]))
            if a.out[0]:                                                 # two strips along x, joined at the inner end
                centres = [np.array([q(-inset - L, v), q(-inset, v)]) for v in (-gap/2, gap/2)]
                lead = [box(-inset - L - 8, -inset - L + 2, -(gap + w)/2, (gap + w)/2)]
                lead += [box(-inset - 2, 34, v - w/2, v + w/2) for v in (-gap/2, gap/2)]
                tap = gap/2
            else:                                                        # one strip along the edge
                centres, tap = [np.array([q(-inset - w/2, -L), q(-inset - w/2, L)])], L + 10
                lead = [box(-inset - w, 34, k*tap - w/2, k*tap + w/2) for k in (-1, 1)]
                lead += [box(-inset - w, -inset, *sorted((k*(L - 2), k*tap))) for k in (-1, 1)]
            strips = [p for line in centres for p in el._strip(line, w)]
            wide = max(tap, pad/2 + 10)
            metal = [box(24, 36, *sorted((k*(tap - 6), k*(wide + 6)))) for k in (-1, 1)]
            metal += [box(24, 24 + pad, k*wide - pad/2, k*wide + pad/2) for k in (-1, 1)]
            metal = boolean(metal, [box(20, 24 + pad, -5, 5)], "not")     # keep the two pads apart
            oxide = boolean([box(12, 36 + pad, -wide - pad/2 - 12, wide + pad/2 + 12)],
                            [box(26, 34, k*tap - 4, k*tap + 4) for k in (-1, 1)], "not")
            edge = next(k for k, d in _EDGES.items() if np.allclose(d, a.out))
            out.append(_Part(key, name, "resistor", Layout(
                {"RESISTOR": strips, "LEAD": lead, "PADOXIDE": oxide, "PADMETAL": metal},
                contacts={f"{name} {edge} {i}": tuple(q(24 + pad/2, k*wide)) for i, k in ((1, -1), (2, 1))}), joined={a.part},
                             info={"edge": edge, "sheet": sheet,
                                   "resistor": pr.Resistor(centres, w, sheet), "doping": doping}))
        return out

    def _make_rim(self, name, opening, width):
        if self._parts:
            raise RecipeError("a recipe has one rim, and it is the first part")
        size, w = self._pair(opening, "opening", 0), self._n(width, "width", 0)
        ring = boolean([rect(0, 0, *(size + 2*w))], [rect(0, 0, *size)], "not")
        places = {k: _Place(name, np.array(d)*size/2, -np.array(d, float), size[1 if d[0] else 0]/2) for k, d in _EDGES.items()}
        return [_Part(name, name, "rim", Layout({"SOI": ring, "TRENCH": [rect(0, 0, *size)]}), places,
                      info={"size": size, "centre": np.zeros(2), "rim": w})]

    def _make_piezo_meander(self, name, at, to, shift, limbs, length, width, gap, link):
        n = self._count(limbs, "limbs")
        L, w, g, b = (self._n(v, k, 0) for v, k in ((length, "length"), (width, "width"), (gap, "gap"), (link, "link")))
        if w <= 18:
            raise RecipeError("the limbs must be wider than 18 µm to carry the films")
        if L <= g + 2*b + 20:
            raise RecipeError("the limbs are too short for their links")
        starts = self._starts(at, shift, ("rim",), w/2)
        target = self._find(to)
        if len(target) != 1 or target[0].kind != "plate":
            raise RecipeError(f"{to!r} is no plate")
        plate, out = target[0], []
        for key, a in zip(self._keys(name, starts), starts):
            inward = -a.side*a.along
            def q(u, v, a=a, inward=inward):
                """Point u away from the rim and v towards the middle."""
                return a.xy + u*a.out + v*inward

            def box(u0, u1, v0, v1):
                p = np.array([q(u0, v0), q(u1, v1)])
                return rect(*p.mean(0), *np.abs(p[1] - p[0]))
            shapes, film, metal, lines, beams = [], [], [], [], []
            for i in range(n):
                v, low = i*(w + g), 0.0 if i == 0 else g
                shapes.append(box(low - (_LAP if i == 0 else 0), L, v - w/2, v + w/2))
                # the bending length reaches from link to link; the sign changes from limb to limb
                line = np.array([q(0.0 if i == 0 else g + b/2, v), q(L - b/2, v)])
                lines.append((line[::-1] if i % 2 else line, w, (1 if a.out[1] + a.out[0] < 0 else -1)*(-1)**i))
                u0, u1 = low + (5 if i == 0 else b), L - b
                film.append(box(u0, u1, v - w/2 + 5, v + w/2 - 5))
                metal.append(box(u0 + 4, u1 - 4, v - w/2 + 9, v + w/2 - 9))
                if i < n - 1:
                    far = L if i % 2 == 0 else g + b
                    shapes.append(box(far - b, far, v, v + w + g))
                    beams.append((np.array([q(far - b/2, v), q(far - b/2, v + w + g)]), b))
            # from the last limb to the plate
            far, v = L if n % 2 else g + b, (n - 1)*(w + g)
            end = q(far - b/2, v)
            edge = plate.places[next(k for k, d in _EDGES.items() if np.allclose(d, -inward))]
            reach = float((edge.xy - end) @ inward)
            if reach < w/2 + g - 1e-6:
                raise RecipeError(f"{n} limbs of {w:g} µm do not fit between the start and {to!r}: {w/2 + g - reach:.4g} µm are missing")
            if abs((end - edge.xy) @ edge.along) + b/2 > edge.half + 1e-6:
                raise RecipeError(f"the last limb ends {abs((end - edge.xy) @ edge.along) + b/2:.4g} µm from the middle of the edge of "
                                  f"{to!r}, which is only {edge.half:.4g} µm long to each side")
            stop = end + reach*inward
            shapes.append(box(far - b, far, v, v + reach + _LAP))
            beams.append((np.array([end, stop]), b))
            out.append(_Part(key, name, "piezo_meander", Layout({"SOI": shapes, "PZFILM": film, "PADMETAL": metal}),
                             beams=beams, fixed=[tuple(a.xy)], joined={a.part, plate.key}, info={"limbs": lines, "stop": stop}))
        for p in out:
            plate.attach.append(p.info["stop"])
        return out

    # ------------------------------------------------------------ the device
    @property
    def process(self):
        """Name of the process whose layers the parts use."""
        return "piezo_soi" if self.steps and next(iter(self.steps[0])) in _SOI else "surface_poly"

    @property
    def film(self):
        """Structural film."""
        return "device" if self.process == "piezo_soi" else "poly1"

    @property
    def mask(self):
        """Mask of the structural film."""
        return "SOI" if self.process == "piezo_soi" else "POLY1"

    def _pdk(self, process):
        return self.pdk if process is None else process

    def solid(self, process=None):
        """The built structure, see `devices.Device.solid()`.

        Parameters
        ----------
        process : Process, optional
            The process, by default `pdk`.

        Returns
        -------
        solid : Solid
            All films.
        """
        return super().solid(self._pdk(process))

    def mesh(self, process=None, h=20.0, **options):
        """Mesh of the moving part, see `devices.Device.mesh()`.

        Parameters
        ----------
        process : Process, optional
            The process, by default `pdk`.
        h : float
            Largest element in the plane [µm].
        **options
            Further arguments of `Mesh.from_solid()`.

        Returns
        -------
        mesh : Mesh
            The mesh, for a piezoelectric device with its films.
        """
        if not any(p.kind == "piezo_meander" for p in self._parts.values()):
            return super().mesh(self._pdk(process), h, **options)
        return Mesh.from_solid(self.solid(process), [self.film, "aln", "metal"], h=h, keep=self.keep,
                               **{"grade": False, **options})

    def fem(self, process=None, h=20.0, **options):
        """Finite elements, see `devices.Device.fem()`.

        Parameters
        ----------
        process : Process, optional
            The process, by default `pdk`.
        h : float
            Largest element in the plane [µm].
        **options
            Further arguments of `Mesh.from_solid()`.

        Returns
        -------
        model : ElasticModel
            The model; with `piezo_meander` parts a `piezo.PiezoModel` with the
            electrodes ``"plus"``, ``"minus"`` and ``"silicon"``.
        """
        mesh = self.mesh(process, h, **options)
        electrodes = {"plus": [], "minus": []}
        for p in self._parts.values():
            for (_, _, sign), metal in zip(p.info.get("limbs", []), p.layout["PADMETAL"]):
                electrodes["plus" if sign > 0 else "minus"].append(metal)
        if not any(electrodes.values()):
            return ElasticModel(mesh)
        loss = self._pdk(process).etch_of("PADMETAL").loss
        film = next(b for b in mesh.bodies if b.film == "aln")
        return PiezoModel(mesh, {"silicon": ([rect(0, 0, 1e6, 1e6)], film.z0),
                                 **{k: (offset(v, -loss/2), film.z1) for k, v in electrodes.items() if v}})

    def _element(self):
        parts = list(self._parts.values())
        if not parts:
            raise RecipeError(f"{self.name} has no parts yet")
        out = el.Element()
        for p in parts:
            out += el.Element(p.layout + Layout({"POLY1": p.moving} if p.moving else {}), p.beams, p.trusses, p.fixed)
        mine = []
        for p in parts:
            if p.kind == "plate":
                fingers = [q for c in parts if c.info.get("plate") == p.key for q in c.moving]
                mine.append((p.plate + fingers, np.concatenate([np.array(p.attach, float).reshape(-1, 2), self._corners(p)])))
        out.plates = mine + out.plates                                   # the first plate is the mass
        out.layout.name = re.sub(r"\W", "_", self.name).upper()
        return out

    @staticmethod
    def _corners(plate):
        """Corners of a plate. They hold nothing, but show how it turns."""
        return plate.info["centre"] + plate.info["size"]/2*np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])

    @property
    def keep(self):
        """A point on the moving part, for the mesh."""
        for p in self._parts.values():
            if p.kind == "plate":                                       # at its edge, where no hole is
                return tuple(p.info["centre"] + [0, .5 - p.info["size"][1]/2])
            if p.kind == "membrane":
                return tuple(p.info["centre"])
        for p in self._parts.values():
            if p.beams:
                return tuple(np.mean(p.beams[0][0], 0))
        raise RecipeError(f"{self.name} has no part that moves")

    def frame(self, process=None, **options):
        """Fast beam model, see `devices.Device.frame()`.

        Parameters
        ----------
        process : Process
            The process.
        **options
            Further arguments of `elements.Element.frame()`.

        Returns
        -------
        frame : Frame
            The model.
        """
        loose = self._loose()
        if loose:
            raise RecipeError(loose[0])
        process = self._pdk(process)
        if self.process != "piezo_soi":
            return super().frame(process, **options)
        f, loss, n = process.film(self.film), process.etch_of(self.mask).loss, options.get("n", 4)
        F = Frame(f.thickness, f.material)
        films = {w: self._coating(process, w) for w in self._limb_widths()}
        for p in self._parts.values():
            for q, w in p.beams:
                F.beam(q, w - loss, n)
            for q, w, _ in p.info.get("limbs", []):
                F.beam(q, w - loss, n, *films[w][:2])
            for q in p.fixed:
                F.fix(*q)
        for poly, points in self.element.plates:
            F.plate(poly, points)
        return F

    @property
    def mechanics(self):
        """The model that fits the device: ``"plate"`` for a membrane, ``"finite elements"`` for a
        mirror, and ``"beams"`` for a mass on springs."""
        kinds = {p.kind for p in self._parts.values()}
        return ("plate" if "membrane" in kinds else
                "finite elements" if kinds & {"electrode", "piezo_meander"} else "beams")

    def model(self, process=None, mechanics=None):
        """The mechanical model that fits the device.

        A plate that tilts above electrodes or on piezoelectric springs gets
        finite elements, because its bending and the joints of its springs
        count. A mass on slender springs gets beams.

        Parameters
        ----------
        process : Process, optional
            The process.
        mechanics : {"beams", "finite elements"}, optional
            Another choice than `mechanics`.

        Returns
        -------
        model : Frame or ElasticModel
            The model, for finite elements with five of them across the first plate.
        """
        mechanics = mechanics or self.mechanics
        if mechanics == "plate":
            return self.diaphragm(process)
        if mechanics not in ("beams", "finite elements"):
            raise RecipeError(f"no model {mechanics!r}; {_hint(mechanics, ['beams', 'finite elements'])}")
        return self.frame(process) if mechanics == "beams" else self.fem(process, min(self._plates()[0].info["size"])/5)

    def _limb_widths(self):
        return {w for p in self._parts.values() for _, w, _ in p.info.get("limbs", [])}

    @staticmethod
    def _coating(process, width):
        """Factors of the films on stiffness and mass of a limb, and its moment per volt."""
        si, full = Laminate.of(process, ["device"]), Laminate.of(process, ["device", "aln", "metal"])
        part = (width - 18)/width                                      # the films leave the sides free
        free = np.linalg.inv(full.bending)
        return (1 + part*(np.linalg.inv(si.bending)[0, 0]/free[0, 0] - 1), 1 + part*(full.mass/si.mass - 1),
                (free @ full.piezo_moment())[0]/free[0, 0]*(width - 18))

    def drive(self, voltage, process=None):
        """Forces of the piezoelectric meanders for `Frame.static()`.

        Parameters
        ----------
        voltage : float
            Voltage on the electrodes ``"plus"``, and with the other sign on
            ``"minus"`` [V].
        process : Process, optional
            The process.

        Returns
        -------
        forces : dict
            Moments at the ends of the limbs.
        """
        process, out = self._pdk(process), {}
        films = {w: self._coating(process, w) for w in self._limb_widths()}
        for p in self._parts.values():
            for q, w, sign in p.info.get("limbs", []):
                e = (q[1] - q[0])/np.linalg.norm(q[1] - q[0])
                m = films[w][2]*voltage*sign
                for point, k in ((q[0], -1), (q[1], 1)):
                    at = tuple(np.round(point, 6))
                    out[at] = out.get(at, np.zeros(6)) + k*m*np.array([0, 0, 0, e[1], -e[0], 0])
        return out

    def plate_motion(self, model, shapes):
        """How the first plate moves: shifts and turns of the best rigid body.

        Parameters
        ----------
        model : frames.Frame or fem.ElasticModel
            The model the shapes come from.
        shapes : ndarray, shape (..., n, 3)
            Displacements, e.g. ``modes.shape``, or ``static()``.

        Returns
        -------
        motion : ndarray, shape (..., 6)
            Shifts along x, y, z [µm] and turns about x, y, z [rad], for shapes
            in µm.
        """
        p = self._plates()[0]
        if hasattr(model, "xy"):
            hit = [model.node(*q) for q in self._corners(p)]
            xy = np.array(model.xy)[hit]
        else:
            points = model.mesh.points
            # one layer of nodes; those of all other parts at the same place do not count
            on = inside(points[:, :2], offset(p.plate, .01))
            hit = np.nonzero(on & (points[:, 2] < points[on, 2].min() + 1e-3))[0]
            xy = points[hit, :2]
        x, y = (xy - p.info["centre"]).T
        o, e = np.zeros_like(x), np.ones_like(x)
        A = np.stack([np.c_[e, o, o, o, o, -y], np.c_[o, e, o, o, o, x], np.c_[o, o, e, y, -x, o]], 1).reshape(-1, 6)
        U = np.asarray(shapes)[..., hit, :]
        return np.linalg.lstsq(A, U.reshape(*U.shape[:-2], -1).T.reshape(len(A), -1), rcond=None)[0].T.reshape(*U.shape[:-2], 6)

    def mode_names(self, model, modes):
        """What the first plate does in each mode.

        Parameters
        ----------
        model : frames.Frame or fem.ElasticModel
            The model.
        modes : fem.Modes
            Its modes.

        Returns
        -------
        names : list of str
            ``"along x"`` to ``"along z"``, ``"about x"`` to ``"about z"``, or
            ``"other parts"`` if the plate has less than 5 % of the kinetic energy.
        """
        q = self.plate_motion(model, modes.shape[:, :None if hasattr(model, "xy") else len(model.mesh.points)])
        size, process = self._plates()[0].info["size"], self.pdk
        f = process.film(self.film)
        m = materials.get(f.material).rho*f.thickness*area(self._plates()[0].plate)
        r2 = np.array([size[1]**2, size[0]**2, (size**2).sum()])/12
        energy = m*q**2*np.r_[1, 1, 1, r2]                             # shapes have unit modal mass
        words = [f"{a} {b}" for a in ("along", "about") for b in "xyz"]
        return [words[int(e.argmax())] if e.max() > .05 else "other parts" for e in energy]

    def parts(self):
        """Polygons of every part by role, for drawings with names.

        Returns
        -------
        parts : list of (str, str, Layout)
            Name of the part, role and layout. The roles are ``"moving"``,
            ``"spring"``, ``"anchor"``, ``"electrode"``, ``"resistor"``, ``"piezo"``,
            ``"piezo_minus"`` and ``"wiring"``.
        """
        role = {"plate": "moving", "path": "spring", "spring": "spring", "anchor": "anchor", "comb": "electrode",
                "gap_comb": "electrode", "electrode": "electrode", "shield": "wiring", "pad": "wiring",
                "resistor": "resistor"}
        out = []
        for p in self._parts.values():
            if p.kind == "membrane":
                out += [(p.key, "anchor", Layout({"SOI": boolean(p.layout["SOI"], p.layout["TRENCH"], "not")})),
                        (p.key, "moving", Layout({"SOI": p.layout["TRENCH"]}))]
                continue
            if p.kind == "piezo_meander":
                out += [(p.key, "spring", Layout({"SOI": p.layout["SOI"]})),
                        (p.key, "piezo", Layout({"PADMETAL": [q for q, (_, _, k) in zip(p.layout["PADMETAL"], p.info["limbs"])
                                                              if k > 0]})),
                        (p.key, "piezo_minus", Layout({"PADMETAL": [q for q, (_, _, k) in zip(
                            p.layout["PADMETAL"], p.info["limbs"]) if k < 0]}))]
                continue
            if p.kind == "rim":
                out.append((p.key, "anchor", Layout({"SOI": p.layout["SOI"]})))
                continue
            if p.kind == "resistor":
                out += [(p.key, "wiring", Layout({k: p.layout[k] for k in ("LEAD", "PADMETAL")})),
                        (p.key, "resistor", Layout({"RESISTOR": p.layout["RESISTOR"]}))]
                continue
            out.append((p.key, role[p.kind], p.layout))
            if p.moving:
                out.append((p.info["plate"], "moving", Layout({"POLY1": p.moving})))
        return out

    def labels(self):
        """Where to write the name of each step in a drawing.

        Returns
        -------
        labels : list of (str, float, float)
            Name, with the number of copies, and position at the first copy
            [µm].
        """
        out = []
        for s in self.steps:
            kind, name = next(iter(s.items()))
            if not self._chosen(name, s.get("when")):
                continue
            copies = self._find(name)
            p = copies[0]
            box = Layout({**p.layout.layers, "moving": p.moving}).bbox
            x, y = (box[0] + box[2])/2, (box[1] + box[3])/2
            if kind == "path":                                          # on the longest piece
                x, y = max((q for q, _ in p.beams), key=lambda q: np.ptp(q, 0).max()).mean(0)
            elif kind == "pad":
                x, y = p.info["centre"]
            elif kind == "rim":
                y = box[3] - p.info["rim"]/2
            elif kind == "shield":                                      # its middle is below the mass
                y = box[3]
            out.append((name + (f" ({len(copies)}×)" if len(copies) > 1 else ""), float(x), float(y)))
        return out

    @property
    def footprint(self):
        """Area of the rectangle around all masks [µm²]."""
        x0, y0, x1, y1 = self.layout.bbox
        return float((x1 - x0)*(y1 - y0))

    # ------------------------------------------------------------ checks
    def _touched(self, polygons):
        """Names of the parts that polygons touch."""
        return [p.key for p in self._parts.values()
                if boolean([q for v in p.layout.layers.values() for q in v] + p.moving, polygons, "and")]

    def _loose(self):
        """Pieces of the structure that no anchor holds; the answer is kept until a step is added."""
        if "_loose_found" not in self.__dict__:
            self._loose_found = self._find_loose()
        return self._loose_found

    def _find_loose(self):
        L = self.layout
        if self.process == "piezo_soi":
            rest = boolean(L["SOI"], L["TRENCH"], "not")
            loose = [q for q in boolean(L["SOI"], [], "or") if not boolean([q], rest, "and")]
            return [f"nothing holds {', '.join(self._touched(offset([q], -.1)))}: it would fall out of the opening"
                    for q in loose]
        out = []
        for q in boolean(L["POLY1"], [], "or"):
            if not boolean([q], L["ANCHOR1"], "and"):
                names = self._touched(offset([q], -.1))
                out.append(f"no anchor holds {', '.join(names)}: it would float away after the release")
        return out

    def _touching(self):
        """Parts that meet although no step joins them."""
        solid = {p.key: [q for k in _FILMS for q in p.layout[k]] + p.moving for p in self._parts.values()}
        solid = {k: v for k, v in solid.items() if v}
        box = {k: np.array([np.concatenate(v).min(0) - .02, np.concatenate(v).max(0) + .02]) for k, v in solid.items()}
        keys, out = list(solid), []
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if (box[a][0] > box[b][1]).any() or (box[b][0] > box[a][1]).any():
                    continue
                # joined parts overlap a little at the joint, others must not even touch
                joined = b in self._parts[a].joined or a in self._parts[b].joined
                if joined and "resistor" in (self._parts[a].kind, self._parts[b].kind):
                    continue                                             # it lies on the membrane
                both = boolean(solid[a] if joined else offset(solid[a], .02), solid[b], "and")
                if joined:
                    both = offset(both, -.6*_LAP - .2) if both else []       # drops what is thinner than a joint
                if both:
                    x, y = np.concatenate(both).mean(0)
                    out.append(f"{a} and {b} run into each other at ({x:.1f}, {y:.1f})")
        return out

    def _shorts(self):
        """Electrodes that are connected with each other or with the mass."""
        L = self.layout
        films = [boolean(L[k], [], "or") for k in ("POLY1", "POLY0")]
        group = list(range(len(films[0]) + len(films[1])))

        def root(i):
            while group[i] != i:
                i = group[i]
            return i

        def where(polygons):
            return [i for i, q in enumerate(films[0] + films[1]) if boolean([q], polygons[i >= len(films[0])], "and")]
        for hole in boolean(L["ANCHOR1"], [], "or"):
            hit = where(([hole], [hole]))
            for i in hit[1:]:
                group[root(i)] = root(hit[0])
        nets, names = {}, {}
        for p in self._parts.values():
            if p.kind == "plate":
                mine = [("the moving part", (offset(p.plate, -.2), []))]
            elif p.kind == "comb":
                mine = [(p.step, (offset(p.layout["POLY1"], -.2), []))]
            elif p.kind == "gap_comb":
                mine = [(f"{p.step}_{k}", ([], [rect(*p.places[k].xy, 2, 2)])) for k in ("plus", "minus")]
            elif p.kind in ("electrode", "shield"):
                mine = [(p.step, ([], offset(p.layout["POLY0"], -.2)))]
            else:
                continue
            for name, polygons in mine:
                names.setdefault(name, p.kind)
                nets.setdefault(name, set()).update(root(i) for i in where(polygons))
        out, mass = [], nets.get("the moving part", set())
        for i, a in enumerate(nets):
            for b in list(nets)[i + 1:]:
                if nets[a] & nets[b] and "shield" not in (names[a], names[b]):
                    out.append(f"{a} and {b} are connected: a short circuit")
        for k, kind in names.items():
            if kind == "shield":
                if mass and not nets[k] & mass:
                    out.append(f"the shield {k} is not connected with the moving part; make it reach below an anchor")
                out += [f"{q} and {k} are connected: a short circuit" for q in nets
                        if names[q] not in ("shield", "plate") and nets[q] & nets[k]]
        return out

    def problems(self, process=None):
        """Everything that speaks against making the device, in plain words.

        Checked are pieces without an anchor, parts that run into each other,
        short circuits and the design rules of the process.

        Parameters
        ----------
        process : Process, optional
            The process, by default the one in `process`.

        Returns
        -------
        problems : list of str
            Empty if nothing was found.
        """
        try:
            out = self._loose() + self._touching() + self._shorts()
        except RecipeError as error:
            return [str(error)]
        for v in drc.check(self.layout, self._pdk(process)):
            names = self._touched(offset(v.polygons, .05))
            out.append(f"{v.text}; parts: {', '.join(names)}")
        return out

    # ------------------------------------------------------------ results
    def _electrodes(self, process, plate, axis):
        """Capacitors that act on a plate along an axis, and their gas films."""
        t, loss = process.film(self.film).thickness, process.etch_of(self.mask).loss
        below = process.film("oxide1").thickness
        found, b = {}, 0.0
        for p in self._parts.values():
            i = p.info
            if i.get("plate") != plate.key or i.get("axis") != axis:
                continue
            if p.kind == "electrode":
                A = area(boolean(p.layout["POLY0"], plate.plate, "and"))    # a plate that stays level
                found.setdefault(p.step, []).append(es.ParallelPlate(A, below, -1))
                continue
            g, n = i["gap"] + loss, i["fingers"]
            factor = _comb_factor(i["width"] - loss, t, g, below)
            if p.kind == "comb":
                found.setdefault(p.step, []).append(es.CombDrive(n, t, g, i["overlap"], i["direction"], factor=factor))
                b += damping.slide_film(4*n*t*i["overlap"], g)
            else:
                for k, d in (("plus", 1), ("minus", -1)):
                    found.setdefault(f"{p.step}_{k}", []).append(es.ParallelPlate(n*i["overlap"]*t, g, d, factor=factor))
                b += 2*n*damping.squeeze_film(i["overlap"], t, g)[0]
        return {k: v[0] if len(v) == 1 else es.Sum(v) for k, v in found.items()}, b

    def _plates(self):
        plates = [p for p in self._parts.values() if p.kind == "plate"]
        if not plates:
            raise RecipeError(f"{self.name} has no plate to take as the mass")
        return plates

    def _tilting(self, model):
        """Compliance of the first plate in height and both tilts."""
        if hasattr(model, "xy"):
            return np.linalg.inv(model.stiffness())[2:5, 2:5]
        poly, xy = self.element.plates[0][0], model.nodes[:, :2]
        x, y = (xy - polygon_moments(poly)[1]).T
        w = np.abs(model.acceleration_load([0, 0, 1.0]).reshape(-1, 3)[:, 2])*inside(xy, offset(poly, .01))
        loads = np.zeros((3, len(xy), 3))                                # a unit force and two unit moments
        loads[:, :, 2] = w/w.sum(), w*y/(w @ y**2), -w*x/(w @ x**2)
        return np.array([[np.sum(a*u) for a in loads] for u in map(lambda f: model.solve(f.ravel()), loads)])

    def _wells(self, process, model=None):
        """What `pose()` needs: stiffness for height and two tilts, and for each electrode below the
        first plate its points (height per pose) and areas."""
        first, centre = self._plates()[0], polygon_moments(self.element.plates[0][0])[1]
        F = self._tilting(model or self.model(process))
        wells = {}
        for p in self._parts.values():
            if p.kind != "electrode" or p.info["plate"] != first.key:
                continue
            shape = boolean(p.layout["POLY0"], first.plate, "and")
            (x0, y0), (x1, y1) = np.concatenate(shape).min(0), np.concatenate(shape).max(0)
            n = 60
            x, y = (np.repeat((np.arange(n) + .5)/n, n)*(x1 - x0) + x0, np.tile((np.arange(n) + .5)/n, n)*(y1 - y0) + y0)
            x, y = np.c_[x, y][inside(np.c_[x, y], shape)].T - centre[:, None]
            wells[p.step] = np.c_[np.ones_like(x), y, -x], area(shape)/len(x)
        return np.linalg.inv(F), wells

    def _settle(self, model, gap, voltages):
        K, wells = model
        for k in voltages:
            if k not in wells:
                raise RecipeError(f"no electrode {k!r} below the first plate; {_hint(k, wells)}")
        q = np.zeros(3)
        for s in np.linspace(0, 1, 9)[1:]:                               # raise the voltages together
            for _ in range(60):
                f, H = -K @ q, K.copy()
                for k, V in voltages.items():
                    B, a = wells[k]
                    g = gap + B @ q
                    if g.min() <= 0:
                        return np.full(3, np.nan)
                    e = es.EPS0*a*(s*V)**2
                    f -= e/2*(B/g[:, None]**2).sum(0)
                    H -= e*(B.T/g**3) @ B
                # stable only while the softened stiffness stays positive
                if np.linalg.eigvalsh(H)[0] <= 0:
                    return np.full(3, np.nan)
                d = np.linalg.solve(H, f)
                q = q + d
                if np.abs(d*[1, 100, 100]).max() < 1e-9:
                    break
            else:
                return np.full(3, np.nan)
        return q

    def pose(self, process=None, model=None, **voltages):
        """Where electrodes below the first plate pull it: height and tilt.

        The plate is rigid, and the field at every point is that of two
        parallel plates.

        Parameters
        ----------
        process : Process, optional
            The process.
        model : Frame or ElasticModel, optional
            Model that gives the stiffness, by default `model()`.
        **voltages : float
            Voltage of each `electrode` [V], the others are at 0 V.

        Returns
        -------
        pose : ndarray, shape (3,)
            Height [µm] and rotations about x and y [rad]; not a number when
            the plate snaps down.
        """
        process = self._pdk(process)
        return self._settle(self._wells(process, model), process.film("oxide1").thickness, voltages)

    def pull_in(self, electrode, process=None, model=None):
        """Voltage at which an electrode below the first plate snaps it down.

        Parameters
        ----------
        electrode : str
            Name of an `electrode`.
        process : Process, optional
            The process.
        model : Frame or ElasticModel, optional
            Model that gives the stiffness, by default `model()`.

        Returns
        -------
        V : float
            Pull-in voltage [V], with tilt; infinity if above 1 kV.
        """
        process = self._pdk(process)
        model, gap = self._wells(process, model), process.film("oxide1").thickness
        lo, hi = 0.0, 1.0
        while np.isfinite(self._settle(model, gap, {electrode: hi})[0]):
            lo, hi = hi, 2*hi
            if hi > 1e3:
                return np.inf
        while hi - lo > 1e-4*hi:
            mid = (lo + hi)/2
            lo, hi = (mid, hi) if np.isfinite(self._settle(model, gap, {electrode: mid})[0]) else (lo, mid)
        return (lo + hi)/2

    # ------------------------------------------------------------ membranes
    def diaphragm(self, process=None, h=None):
        """Plate model of the membrane.

        Parameters
        ----------
        process : Process, optional
            The process.
        h : float, optional
            Largest element, by default a sixteenth of the shorter side [µm].

        Returns
        -------
        plate : Plate
            Clamped plate.
        """
        p = next((p for p in self._parts.values() if p.kind == "membrane"), None)
        if p is None:
            raise RecipeError(f"{self.name} has no membrane")
        process = self._pdk(process)
        size = p.info["size"] + process.etch_of("TRENCH").loss
        return Plate([rect(*p.info["centre"], *size)], Laminate.of(process, [self.film]), h=h or min(size)/16)

    def resistance_changes(self, pressure, process=None):
        """Relative change of every resistor.

        Parameters
        ----------
        pressure : float
            Pressure from above [MPa].
        process : Process, optional
            The process.

        Returns
        -------
        changes : dict of str to float
            ΔR/R of each resistor.
        """
        plate = self.diaphragm(process)
        w = plate.static(pressure=pressure)
        return {p.key: float(p.info["resistor"].change(lambda xy: np.nan_to_num(plate.stress(w, xy)),
                                                       pr.silicon("p", p.info["doping"])))
                for p in self._parts.values() if p.kind == "resistor"}

    def output(self, pressure, process=None, supply=1.0):
        """Output of the bridge of four resistors, one at each edge.

        Parameters
        ----------
        pressure : float
            Pressure from above [MPa].
        process : Process, optional
            The process.
        supply : float
            Supply voltage [V].

        Returns
        -------
        V : float
            Output [V].
        """
        at = {p.info["edge"]: p.key for p in self._parts.values() if p.kind == "resistor"}
        if sorted(at) != sorted(_EDGES) or sum(p.kind == "resistor" for p in self._parts.values()) != 4:
            raise RecipeError("a bridge needs one resistor at each of the four edges")
        d = self.resistance_changes(pressure, process)
        return float(pr.bridge([d[at[k]] for k in ("left", "bottom", "right", "top")], supply))

    def rom(self, process=None, axis="x", modes=None, mode=None):
        """Reduced model of the first plate, or of the whole for given modes.

        It holds the electrodes that act on the first plate along the axis.
        Damping counts the gas below this plate and between the fingers of
        these electrodes, at atmospheric pressure.

        Parameters
        ----------
        process : Process
            The process.
        axis : {"x", "y", "z", "about x", "about y"}
            Direction of the motion, or the axis of a tilt. The coordinate of a
            tilt is the height of the edge of the plate at +y or +x [µm].
        modes : Modes, optional
            Modes of a finite element model, by default of the beam model. For a tilt they
            come from `model()`, and another model goes in as ``(model, modes)``.
        mode : int, optional
            Number of the mode, by default the one that moves most mass along
            the axis.

        Returns
        -------
        model : ReducedModel
            The model.
        """
        process, plates = self._pdk(process), self._plates()
        first, nodes = plates[0], None
        if axis in ("about x", "about y"):
            return self._tilt_rom(process, axis, modes, mode)
        if modes is None:
            frame = self.frame(process)
            modes = frame.modes(6*len(plates))
            nodes = [frame.node(*q) for q in first.attach]
        electrodes, b = self._electrodes(process, first, axis)
        below, i = process.film("oxide1").thickness, first.info
        if axis != "z":
            b += damping.slide_film(area(self.element.plates[0][0]), below)
        elif i["hole"]:
            t = process.film(self.film).thickness
            b += damping.perforated_plate(i["size"].prod(), below, i["hole"], i["pitch"], t)
        else:
            b += damping.squeeze_film(*i["size"], below)[0]
        return ReducedModel.from_modes(modes, axis, points=nodes, mode=mode, damping=b, electrodes=electrodes,
                                       name=re.sub(r"\W", "_", self.name))

    def _tilt_rom(self, process, axis, modes, mode):
        """`rom()` for a plate that turns; the coordinate is the height of its edge."""
        first, below = self._plates()[0], process.film("oxide1").thickness
        arm = "yx".index(axis[-1])                                       # 0: the arms of the plate go along x
        model, modes = modes or (None, None)
        if model is None:
            model = self.model(process)
            modes = model.modes(6)
        if mode is None:
            names = self.mode_names(model, modes)
            if axis not in names:
                raise RecipeError(f"none of the lowest modes turns {first.key!r} {axis}")
            mode = names.index(axis)
        q = self.plate_motion(model, modes.shape[mode][:None if hasattr(model, "xy") else len(model.mesh.points)])
        size, centre = first.info["size"], first.info["centre"]
        lever = size[arm]/2
        m = 1/(q[4 - arm]*lever)**2
        electrodes = {}
        for p in self._parts.values():
            if p.kind != "electrode" or p.info["plate"] != first.key:
                continue
            shape = boolean(p.layout["POLY0"], first.plate, "and")
            lo, hi = (f(np.concatenate(shape), 0) - centre for f in (np.min, np.max))
            full = area(shape)/np.prod(hi - lo)                          # less than 1 because of the holes
            electrodes[p.step] = es.Sum([
                es.tilting_plate((hi - lo)[1 - arm], max(a, 0.0), b, below, lever, d, full)
                for a, b, d in ((lo[arm], hi[arm], -1), (-hi[arm], -lo[arm], 1)) if b > 0])
        if first.info["hole"]:                                           # every hole drains its own cell
            t = process.film(self.film).thickness
            b = damping.perforated_plate(size.prod(), below, first.info["hole"], first.info["pitch"], t)/3
        else:                                                            # a long strip: µ L w³/g³ and µ L w⁵/60g³
            b = damping.squeeze_film(*size, below)[0]/15
        return ReducedModel(m, (2*np.pi*modes.frequency[mode])**2*m, b, electrodes, 0.0, re.sub(r"\W", "_", self.name))

    def _piezo_report(self, model, process, r):
        """Motion and charge at 10 V on "plus" and -10 V on "minus"."""
        if hasattr(model, "xy"):
            q, out = self.plate_motion(model, model.static(forces=self.drive(10.0, process))), {}
        else:
            volt = {"silicon": 0.0, **{k: 10.0 if k == "plus" else -10.0 for k in model.electrodes if k != "silicon"}}
            result = model.solve_coupled(volt)
            q = self.plate_motion(model, result.u[:len(model.mesh.points)])
            out = {"capacitance_pF": {k: r(result.charge[k]/v) for k, v in volt.items() if v}}
        return {"tilt_about_x_deg": r(np.degrees(q[3])), "tilt_about_y_deg": r(np.degrees(q[4])), "lift_um": r(q[2]), **out}

    def circuit(self, process=None, rom=None, lead=10.0, **options):
        """Equivalent circuit with the parasitics of the layout, see `circuit`.

        Parameters
        ----------
        process : Process, optional
            The process.
        rom : ReducedModel or CoupledModel, optional
            The mechanics, by default `rom()` along the first axis that has
            electrodes. For a mirror give ``rom(axis="about y")``, or a model with several
            modes from `reduction` whose electrodes have the names of the steps.
        lead : float
            Sheet resistance of the highly doped leads of a `resistor` [Ω], an
            assumption.
        **options
            Further arguments of `circuit.extract()`.

        Returns
        -------
        circuit : circuit.Circuit
            With a pin for each bond pad. Resistors are at their value without pressure.
        """
        process, parts = self._pdk(process), list(self._parts.values())
        sheets = [p.info["sheet"] for p in parts if p.kind == "resistor"]
        if sheets:
            options = {"names": {"Silicon": tuple(self.keep)}, "implants": {
                "RESISTOR": circuits.Implant("RESISTOR", sheets[0], self.film), "LEAD": circuits.Implant("LEAD", lead, self.film)}, **options}
        x = circuits.extract(self.layout, process, **options)
        axis = next((a for a in "xyz" if any(p.info.get("axis") == a for p in parts)), None)
        if rom is None and (axis is None or self.process == "piezo_soi"):
            return x.circuit(name=re.sub(r"\W", "_", self.name))
        electrodes, mass = {}, None
        for p in parts:
            for to in p.info.get("to", ()) if p.kind == "pad" else ():
                words = to.split(".")
                step = next(q for q in parts if q.step == words[0])
                if step.kind in ("comb", "electrode", "gap_comb"):
                    key = step.step + (f"_{words[-1]}" if step.kind == "gap_comb" else "")
                    electrodes.setdefault(key, []).append(p.key.replace("_", " "))
                else:
                    mass = mass or p.key.replace("_", " ")
        rom = self.rom(process, axis) if rom is None else rom
        return x.circuit(rom, {k: v for k, v in electrodes.items() if k in rom.electrodes}, mass=mass,
                         name=re.sub(r"\W", "_", self.name))

    def report(self, process=None, modes=4, mechanics=None):
        """The device in numbers.

        Parameters
        ----------
        process : Process
            The process.
        modes : int
            Number of modes to list.
        mechanics : {"beams", "finite elements"}, optional
            The model to use, by default the one that fits, see `model()`.

        Returns
        -------
        report : dict
            Plain data. If pieces are loose it holds only the
            problems. The unit is part of each key. ``None`` as pull-in voltage
            means none below 1 kV along the axis of the electrode. A membrane is
            reported at a pressure of 0.1 MPa, by the theory of thin plates.
        """
        def r(v):
            return float(f"{v:.4g}")
        process = self._pdk(process)
        out = {"name": self.name, "process": process.name, "parameters": {k: r(v) for k, v in self.values.items()},
               "problems": self.problems(process)}
        if not self._parts or self._loose():
            return out
        if next(iter(self.steps[0])) == "membrane":
            out["mechanics"] = "plate"
            plate = self.diaphragm(process)
            w = plate.static(pressure=.1)
            x0, y0, x1, y1 = self.layout.bbox
            c, size = (next(iter(self._parts.values())).info[k] for k in ("centre", "size"))
            out.update(size_um=[r(x1 - x0), r(y1 - y0)], first_mode_Hz=r(plate.modes(1).frequency[0]),
                       deflection_at_100kPa_um=r(plate.at(w, [c])[0][0, 0]),
                       edge_stress_at_100kPa_MPa=r(np.abs(plate.stress(w, c + np.array([[size[0]/2 - .01, 0],
                                                                                         [0, size[1]/2 - .01]]))).max()),
                       resistance_change_at_100kPa={k: r(v) for k, v in self.resistance_changes(.1, process).items()})
            if len(out["resistance_change_at_100kPa"]) == 4:
                out["bridge_output_at_100kPa_mV_per_V"] = r(1e3*self.output(.1, process))
            return out
        out["mechanics"] = mechanics or self.mechanics
        model = self.model(process, mechanics)
        m = model.modes(modes)
        x0, y0, x1, y1 = self.layout.bbox
        out.update(size_um=[r(x1 - x0), r(y1 - y0)], moving_mass_kg=r(m.mass))
        plates = [p for p in self._parts.values() if p.kind == "plate"]
        if plates:
            out["stiffness_N_per_m"] = {a: r(model.stiffness(a)) for a in "xyz"}
        names = self.mode_names(model, m) if plates else [None]*modes
        out["modes"] = [{"frequency_Hz": r(f), "plate_moves": k} for f, k in zip(m.frequency, names)]
        if any(p.kind == "piezo_meander" for p in self._parts.values()):
            out["at_10V"] = self._piezo_report(model, process, r)
        out["electrodes"] = {}
        for axis in "xyz" if plates else "":
            if not any(p.info.get("plate") == plates[0].key and p.info.get("axis") == axis for p in self._parts.values()):
                continue
            rom = self.rom(process, axis, None if out["mechanics"] == "beams" else m)
            for k in rom.electrodes:
                V = self.pull_in(k, process, model) if axis == "z" else rom.pull_in(k)
                out["electrodes"][k] = {"acts_along": axis, "capacitance_pF": r(rom.capacitance(k)),
                                        "force_at_10V_uN": r(rom.electrodes[k].force(10.0)),
                                        "pull_in_V": r(V) if np.isfinite(V) else None}
        return out


_factors = {}


def _comb_factor(*numbers):
    """`electrostatics.comb_factor()`, remembered: designs often share the cross section of their fingers."""
    if numbers not in _factors:
        _factors[numbers] = es.comb_factor(*numbers)
    return _factors[numbers]


def load(name):
    """A finished recipe to start from.

    Parameters
    ----------
    name : str
        ``"shuttle"``, ``"accelerometer"``, ``"gyro"``, ``"pressure_sensor"`` or ``"mirror"``.

    Returns
    -------
    recipe : Recipe
        The recipe.
    """
    folder = files("mems_sim")/"data"
    known = sorted(f.name[7:-5] for f in folder.iterdir() if f.name.startswith("recipe_"))
    if name not in known:
        raise RecipeError(f"no recipe {name!r}; {_hint(name, known)}")
    return Recipe.from_yaml((folder/f"recipe_{name}.yaml").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- the format
_NUMBER = {"type": ["number", "string"]}
_PLACE = {"type": "string", "pattern": r"^\w+(\.\d+)?\.\w+$"}
_PLACES = {"anyOf": [_PLACE, {"type": "array", "items": _PLACE, "minItems": 1}]}
_POINT = {"type": "array", "items": _NUMBER, "minItems": 2, "maxItems": 2}
_TYPES = {("piezo_meander", "to"): {"type": "string"}, ("rim", "opening"): _POINT, "at": _PLACES, "to": _PLACES, "route": {"type": "array", "items": _NUMBER, "minItems": 1},
          "shift": {"anyOf": [_NUMBER, {"type": "array", "items": _NUMBER, "minItems": 1}]},
          "via": {"type": "array", "items": _POINT}, "under": {"type": "string"},
          ("plate", "size"): _POINT, ("shield", "size"): _POINT, ("anchor", "size"): {"anyOf": [_NUMBER, _POINT]},
          ("plate", "at"): {"anyOf": [_POINT, _PLACES]}, ("anchor", "at"): {"anyOf": [_POINT, _PLACES]},
          ("shield", "at"): _POINT, ("pad", "at"): _POINT, ("membrane", "at"): _POINT, ("membrane", "size"): _POINT,
          "side": {"enum": ["all", *_EDGES]}}


def _described(method):
    """First line and arguments of a docstring."""
    doc = inspect.getdoc(method)
    block = doc.split("----------\n", 1)[1].split("\n\nReturns", 1)[0]
    found, names = {}, []
    for line in block.splitlines():
        if line and not line.startswith(" "):
            names = [n.strip() for n in line.split(" : ")[0].split(",")]
            found.update(dict.fromkeys(names, ""))
        else:
            for n in names:
                found[n] = f"{found[n]} {line.strip()}".strip()
    head = doc.split("\n\nParameters\n", 1)[0]
    return " ".join(head.split()), found


def schema():
    """JSON Schema of a recipe, with the description of every part.

    Returns
    -------
    schema : dict
        For a validator, or for a language model as the format of its answer.
    """
    steps = []
    for kind in KINDS:
        method = getattr(Recipe, kind)
        text, arguments = _described(method)
        properties, needed = {}, [kind]
        when = {"type": "object", "description": "Options this step belongs to, with a value or a list of values; for "
                                                 "others it is skipped."}
        for k, p in inspect.signature(method).parameters.items():
            if k == "self":
                continue
            if k == "name":
                properties[kind] = {"type": "string", "pattern": r"^[^\W\d]\w*$", "description": arguments[k]}
                properties["when"] = when
                continue
            properties[k] = {**_TYPES.get((kind, k), _TYPES.get(k, _NUMBER)), "description": arguments[k]}
            if p.default is p.empty:
                needed.append(k)
            elif p.default is not None:
                properties[k]["default"] = list(p.default) if isinstance(p.default, tuple) else p.default
        steps.append({"type": "object", "description": text, "properties": properties, "required": needed,
                      "additionalProperties": False})
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "mems-sim recipe",
            "description": "A MEMS device as a list of steps. Lengths are in µm. A number can be a formula of the "
                           "parameters, such as \"2*w + 1\". Each step starts with the kind of part and its "
                           "name. A place is written part.place: plates and anchors have the "
                           "edges left, right, top and bottom, a path has an end, electrodes, springs and anchors have a "
                           "contact. Parts can only refer to parts of earlier steps.",
            "type": "object", "additionalProperties": False, "required": ["name", "steps"],
            "properties": {"name": {"type": "string"},
                           "options": {"type": "object", "description": "Choices between topologies, used by the entry "
                                       "'when' of steps. The first value is the one that is built.",
                                       "additionalProperties": {"type": "array", "minItems": 1,
                                                                "items": {"type": ["string", "number"]}}},
                           "parameters": {"type": "object", "additionalProperties": _NUMBER},
                           "films": {"type": "object", "description": "Changes of films of the process: thickness, stress, "
                                     "material. surface_poly has poly0, oxide1, poly1; piezo_soi has device (the silicon), "
                                     "aln (the piezoelectric film) and metal.",
                                     "additionalProperties": {"type": "object", "additionalProperties": _NUMBER}},
                           "vary": {"type": "object", "description": "Ranges for a design study: lowest and highest value "
                                    "of a parameter, and the step between allowed values (0.1 if left out).",
                                    "additionalProperties": {"type": "array", "items": {"type": "number"}, "minItems": 2,
                                                             "maxItems": 3}},
                           "steps": {"type": "array", "items": {"oneOf": steps}}}}


def main(arguments=None):
    """The command line: report on a recipe, or print the format.

    Parameters
    ----------
    arguments : list of str, optional
        By default those of the program.

    Returns
    -------
    code : int
        0 if the recipe has no problems, otherwise 1.
    """
    a = argparse.ArgumentParser(prog="python -m mems_sim.recipe", description="Check a recipe and print its numbers.")
    a.add_argument("file", nargs="?", help="recipe (YAML)")
    a.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="change a parameter or an option")
    a.add_argument("--mechanics", choices=["beams", "finite elements"], help="model to use, by default the one that fits")
    a.add_argument("--process", help="name of a process or a JSON file, by default the one the parts need")
    a.add_argument("--gds", help="write the masks to this file (.gds or .oas)")
    a.add_argument("--schema", action="store_true", help="print the format of recipes as JSON Schema")
    a.add_argument("--json", action="store_true", help="print JSON instead of YAML")
    o = a.parse_args(arguments)

    def show(data):
        print(json.dumps(data, indent=1, ensure_ascii=False) if o.json else
              yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=None, width=110).rstrip())
    if o.schema:
        show(schema())
        return 0
    if not o.file:
        a.error("give a recipe, or --schema")
    try:
        recipe = Recipe.read(o.file)
        if o.set:
            recipe = recipe.changed(**dict(s.split("=", 1) for s in o.set))
        name = o.process or recipe.process
        pdk = processes.Process.read(name) if name.endswith(".json") else processes.load(name)
        report = recipe.report(pdk, mechanics=o.mechanics)
        if o.gds:
            recipe.layout.write(o.gds, pdk.layermap)
    except (RecipeError, OSError) as error:
        report = {"problems": [str(error)]}
    show(report)
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
