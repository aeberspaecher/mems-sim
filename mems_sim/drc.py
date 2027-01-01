"""Design rule check: what a mask layout must keep to be made.

Rules are dictionaries, kept in `process.Process.rules`:

- ``{"rule": "width", "layer": A, "min": w}``: no part of A is narrower,
- ``{"rule": "space", "layer": A, "min": s}``: no gap in A is narrower,
- ``{"rule": "enclosure", "outer": A, "inner": B, "min": e}``: where B
  overlaps A, A reaches at least e beyond it,
- ``{"rule": "release", "layer": A, "anchor": B, "holes": H, "open": O,
  "max": r}``: every point of A lies within r of an edge or a hole, so that
  the etch frees it; what is anchored by B or opened from below by O is left
  out.

`check()` returns the violations with the polygons that break a rule. The
checks work on areas (shrink and grow back), so a slit that only touches at
a corner goes unnoticed: run the deck of the foundry before ordering masks.
"""

from dataclasses import dataclass

import numpy as np

from .layout import area, boolean, offset

_EPS = 2e-3                     # below the grid of any mask, above that of the boolean operations


@dataclass
class Violation:
    """A broken design rule.

    Parameters
    ----------
    rule : dict
        The rule.
    polygons : list of ndarray
        Where it is broken.
    """

    rule: dict
    polygons: list

    @property
    def text(self):
        """One line that says what is wrong."""
        r = self.rule
        what = {"width": "{layer} is narrower than {min} µm", "space": "gap in {layer} is narrower than {min} µm",
                "enclosure": "{outer} encloses {inner} by less than {min} µm",
                "release": "{layer} is further than {max} µm from an etch opening"}[r["rule"]]
        x, y = np.concatenate(self.polygons).mean(0) if len(self.polygons) == 1 else self.polygons[0].mean(0)
        n = len(self.polygons)
        return what.format(**r) + f" ({n} place{'s' if n > 1 else ''}, first at {x:.1f}, {y:.1f})"

    def __str__(self):
        return self.text


def _solid(polygons, smallest=_EPS):
    """Drop slivers from rounding."""
    if not polygons:
        return []
    core = offset(polygons, -smallest/2)
    return [p for p in offset(core, smallest/2) if area([p]) > smallest**2] if core else []


def width(polygons, minimum):
    """Parts narrower than a minimum.

    Parameters
    ----------
    polygons : sequence of polygons
        The layer.
    minimum : float
        Minimum width [µm].

    Returns
    -------
    polygons : list of ndarray
        The narrow parts.
    """
    d = minimum/2 - _EPS
    return _solid(boolean(polygons, offset(offset(polygons, -d), d + _EPS/4), "not")) if polygons else []


def space(polygons, minimum):
    """Gaps narrower than a minimum.

    Parameters
    ----------
    polygons : sequence of polygons
        The layer.
    minimum : float
        Minimum space [µm].

    Returns
    -------
    polygons : list of ndarray
        The narrow gaps.
    """
    d = minimum/2 - _EPS
    return _solid(boolean(offset(offset(polygons, d), -d - _EPS/4), polygons, "not")) if polygons else []


def enclosure(outer, inner, minimum):
    """Parts of inner shapes too close to the edge of outer ones.

    Parameters
    ----------
    outer, inner : sequence of polygons
        The layers.
    minimum : float
        Minimum distance [µm].

    Returns
    -------
    polygons : list of ndarray
        The parts of `inner` within that distance of the edge; parts that
        stick out are included, inner shapes without any overlap are not.
    """
    if not outer or not inner:
        return []
    bad = boolean(inner, offset(outer, -minimum + _EPS), "not")
    touching = [p for p in boolean(inner, [], "or") if boolean([p], outer, "and")]
    return _solid(boolean(bad, touching, "and")) if bad and touching else []


def unreleased(layout, rule):
    """Parts of a film that the release etch does not reach.

    Parameters
    ----------
    layout : Layout
        The layout.
    rule : dict
        A rule of the kind ``"release"``.

    Returns
    -------
    polygons : list of ndarray
        The parts that stay attached.
    """
    film = layout[rule["layer"]]
    if rule.get("holes") and layout[rule["holes"]]:
        film = boolean(film, layout[rule["holes"]], "not")
    if not film:
        return []
    far = offset(film, -rule["max"], join="round")
    for key in ("anchor", "open"):
        if rule.get(key) and layout[rule[key]] and far:
            # an anchored pad may stay on its oxide
            if key == "anchor":
                far = [p for p in far if not boolean([p], layout[rule[key]], "and")]
            else:
                far = boolean(far, layout[rule[key]], "not")
    return _solid(far) if far else []


def check(layout, rules):
    """Check a layout.

    Parameters
    ----------
    layout : Layout
        The layout.
    rules : Process or list of dict
        The rules.

    Returns
    -------
    violations : list of Violation
        Empty if the layout keeps all rules.
    """
    out = []
    for r in getattr(rules, "rules", rules):
        kind = r["rule"]
        if kind in ("width", "space"):
            bad = {"width": width, "space": space}[kind](layout[r["layer"]], r["min"])
        elif kind == "enclosure":
            bad = enclosure(layout[r["outer"]], layout[r["inner"]], r["min"])
        elif kind == "release":
            bad = unreleased(layout, r)
        else:
            raise ValueError(f"unknown rule {kind!r}")
        if bad:
            out.append(Violation(r, bad))
    return out
