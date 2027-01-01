"""Common style for the figures of the book.

Every figure is a vector PDF typeset with LaTeX in the fonts of the book
(Palatino text and maths, Euler e and i), sized to the text block so that
it is included at 100 % and its lettering matches the captions. Images
(colour maps of fields) are embedded as rasters at 300 dpi.
"""
import pathlib

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "pdf"

# Text block of the book: A4, DIV=11, BCOR=8mm (see book.tex).
TEXTWIDTH = 5.78  # inches
FULL = TEXTWIDTH
HALF = 0.49 * TEXTWIDTH

# A small, colour-blind safe palette (Okabe-Ito order, darkened blue first).
BLUE = "#1F4E79"
ORANGE = "#D55E00"
GREEN = "#009E73"
SKY = "#56B4E9"
PURPLE = "#8E5BA8"
YELLOW = "#E69F00"
GREY = "#7F7F7F"
CYCLE = [BLUE, ORANGE, GREEN, PURPLE, SKY, YELLOW, GREY]

PREAMBLE = r"""
\usepackage[T1]{fontenc}
\usepackage{newpxtext}
\usepackage[varbb]{newpxmath}
\usepackage{bm}
\usepackage{siunitx}
\DeclareMathAlphabet\matheuler{U}{eur}{m}{n}
\newcommand{\ee}{\matheuler{e}}
\newcommand{\ii}{\matheuler{i}}
\newcommand{\dd}{\mathrm{d}}
\renewcommand{\vec}[1]{\bm{#1}}
"""


def setup():
    """Fonts, sizes and colours of the book."""
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": PREAMBLE,
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
        "savefig.dpi": 300,
        "figure.dpi": 150,
        "image.interpolation": "none",
        "pdf.fonttype": 42,
    })


def save(fig, name):
    """Write figures/pdf/<name>.pdf."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", path)


# --- helpers ---------------------------------------------------------------
def title(ax, letter, text=""):
    """Panel letter and a short title, left aligned."""
    ax.set_title(f"({letter}) {text}".rstrip(), loc="left")


def bare(ax, equal=True):
    """An axis for a sketch: no frame, equal scales."""
    ax.axis("off")
    if equal:
        ax.set_aspect("equal")


def anchor(ax, x, y, w, h, **more):
    """Hatched block: fixed to the wafer."""
    ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=GREY, hatch="/////", lw=0.6, **more))


def block(ax, x, y, w, h, color=BLUE, alpha=1.0, **more):
    """Filled rectangle from its lower left corner."""
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=color, ec="none", alpha=alpha, **more))


def spring(ax, x0, x1, y, turns=6, size=0.12, color="k", lw=0.9):
    """Zigzag spring along x."""
    n = 2*turns
    x = np.r_[x0, np.linspace(x0 + 0.12*(x1 - x0), x1 - 0.12*(x1 - x0), n), x1]
    v = np.r_[0, [size*(-1)**k for k in range(n)], 0]
    ax.plot(x, y + v, color=color, lw=lw, solid_joinstyle="round")


def arrow(ax, p, q, color="k", lw=0.9, style="-|>"):
    """Arrow from p to q."""
    ax.annotate("", q, p, arrowprops={"arrowstyle": style, "color": color, "lw": lw, "shrinkA": 0, "shrinkB": 0,
                                      "mutation_scale": 7})


LAYERS = {"POLY0": (GREY, "electrodes, shield"), "POLY1": (BLUE, "moving polysilicon"), "ANCHOR1": (YELLOW, "anchors"),
          "DEVICE": (BLUE, "silicon"), "SOI": (BLUE, "silicon"), "TRENCH": (YELLOW, "opening from the back"),
          "PZFILM": (GREEN, "piezoelectric film"), "METAL": (ORANGE, "metal"), "PADMETAL": (ORANGE, "metal"),
          "RESISTOR": (GREEN, "resistors"), "LEAD": (SKY, "leads")}


def masks(ax, lay, layers, alpha=0.85, names=None, pale=()):
    """Masks of a layout with names that need no explanation."""
    from matplotlib.collections import PolyCollection
    handles = []
    for key in layers:
        color, name = LAYERS[key]
        color = "#e8eef4" if key in pale else color
        polygons = [np.asarray(p) for p in lay.layers.get(key, [])]
        # holes of a polygon with cuts are kept: each polygon is drawn as it is written to the mask
        ax.add_collection(PolyCollection(polygons, facecolors=color, edgecolors="none", alpha=alpha))
        handles.append(plt.Rectangle((0, 0), 1, 1, fc=color, alpha=alpha, label=(names or {}).get(key, name)))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    return handles


def scale_bar(ax, x, y, length, text, lw=1.5):
    """Scale bar with its length below."""
    ax.plot([x, x + length], [y, y], color="k", lw=lw, solid_capstyle="butt")
    ax.annotate(text, (x + length/2, y), (0, -3), textcoords="offset points", ha="center", va="top", fontsize=7)


setup()
