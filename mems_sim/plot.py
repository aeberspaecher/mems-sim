"""Plots: layouts, cross sections, meshes with fields, mode shapes, chips.

Needs matplotlib. Every function draws into an axis and returns it.
"""

import warnings

import numpy as np

from . import materials
from .layout import Layout

BLUE, ORANGE, AQUA, YELLOW, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#008a17", "#6a4ce2",
                                                  "#dc3c3d")
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"
LAYER_COLORS = {
    "POLY0": "#8a8f98", "DIMPLE": "#ee7fac", "ANCHOR1": YELLOW, "ANCHOR": YELLOW, "POLY1": BLUE, "HOLE1": "#ffffff",
    "POLY1_POLY2_VIA": VIOLET, "ANCHOR2": "#ee7fac", "POLY2": AQUA, "HOLE2": "#ffffff", "METAL": ORANGE,
    "DEVICE": BLUE, "HOLES": "#ffffff", "TRENCH": YELLOW,
    "SOI": BLUE, "PADOXIDE": "#fdf1d6", "PZFILM": AQUA, "PADMETAL": ORANGE, "RESISTOR": VIOLET, "LEAD": "#ee7fac"}
FILM_COLORS = {"substrate": "#c9ccd1", "handle": "#c9ccd1", "nitride": AQUA, "poly0": "#8a8f98", "oxide1": "#fbdca0",
               "poly1": BLUE, "oxide2": "#fdf1d6", "poly2": "#84b9f3", "metal": ORANGE, "box": "#fbdca0",
               "device": BLUE, "support": "#fbdca0", "padoxide": "#fdf1d6", "aln": AQUA}

#: what the layers of the process files are, for people who do not know their names
LAYER_NAMES = {
    "POLY0": "Lower polysilicon: lines, shield", "DIMPLE": "Dimples", "ANCHOR1": "Anchor to the substrate",
    "ANCHOR": "Anchor", "POLY1": "Moving polysilicon", "HOLE1": "Etch holes",
    "POLY1_POLY2_VIA": "Contact between polysilicon films", "ANCHOR2": "Anchor of the upper polysilicon",
    "POLY2": "Upper polysilicon", "HOLE2": "Etch holes, upper film", "METAL": "Metal",
    "DEVICE": "Silicon structure", "HOLES": "Etch holes", "TRENCH": "Opening from the back", "SOI": "Silicon structure",
    "PADOXIDE": "Insulating oxide", "PZFILM": "Piezoelectric film", "PADMETAL": "Metal", "RESISTOR": "Piezoresistor",
    "LEAD": "Highly doped leads"}
FILM_NAMES = {
    "handle": "Silicon handle wafer", "nitride": "Insulating nitride", "poly0": "Lower polysilicon",
    "oxide1": "Sacrificial oxide", "poly1": "Moving polysilicon", "oxide2": "Second sacrificial oxide",
    "poly2": "Upper polysilicon", "metal": "Metal", "box": "Buried oxide", "device": "Silicon structure",
    "padoxide": "Insulating oxide", "aln": "Aluminium nitride"}


def _name(key, names):
    return f"{names[key]} ({key})" if key in names else key


def style():
    """Set the look of all plots: quiet axes and a light grid."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 100, "font.size": 11, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2,
        "legend.frameon": False, "figure.constrained_layout.use": True,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", GREEN, VIOLET])})


def sequential():
    """Blue colour map for magnitudes.

    Returns
    -------
    cmap : matplotlib colormap
        Light to dark.
    """
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("mems_seq", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])


def diverging():
    """Blue to red colour map for signed values.

    Returns
    -------
    cmap : matplotlib colormap
        Grey in the middle.
    """
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("mems_div", ["#1757ac", BLUE, "#efefef", "#ec4647", "#a32626"])


def _bare(ax):
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def layout(ax, lay, layers=None, alpha=0.75, legend=True, scale_bar=True, violations=(), contacts=True):
    """Draw the masks of a layout.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    lay : Layout or elements.Element
        The layout.
    layers : sequence of str, optional
        Layers from the bottom up, by default the usual order.
    alpha : float
        Opacity.
    legend, scale_bar : bool
        What to add.
    violations : sequence of drc.Violation
        Marked in red.
    contacts : bool
        Write the names of bond pads and other contacts, see
        `Layout.contacts`.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch
    lay = lay if isinstance(lay, Layout) else lay.layout
    lay = lay.merged()
    order = [k for k in LAYER_COLORS if k in lay.layers] + [k for k in lay.layers if k not in LAYER_COLORS]
    # holes in the substrate-side layers would hide below the structure: draw anchors last
    order = [k for k in order if not k.startswith("ANCHOR")] + [k for k in order if k.startswith("ANCHOR")]
    layers = [k for k in (layers or order) if lay[k]]
    for k in layers:
        c = LAYER_COLORS.get(k, GREY)
        ax.add_collection(PolyCollection(lay[k], facecolor=c, edgecolor="none", alpha=alpha))
    for v in violations:
        ax.add_collection(PolyCollection(v.polygons, facecolor=RED, edgecolor=RED, lw=1.5))
    x0, y0, x1, y1 = lay.bbox
    m = .04*max(x1 - x0, y1 - y0)
    ax.set(xlim=(x0 - m, x1 + m), ylim=(y0 - m, y1 + m), aspect="equal")
    _bare(ax)
    if legend:
        ax.legend(handles=[Patch(color=LAYER_COLORS.get(k, GREY), alpha=alpha, label=_name(k, LAYER_NAMES))
                           for k in layers],
                  loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    if scale_bar:
        _scale(ax, x0, y0 - m/2, x1 - x0)
    if contacts:
        for name, xy in lay.contacts.items():
            tag(ax, name, *xy)
    return ax


def tag(ax, name, x, y, **options):
    """A short name in a layout, readable on every layer.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    name : str
        The text.
    x, y : float
        Its middle [µm].
    **options
        Further arguments of ``ax.text()``.
    """
    from matplotlib.patheffects import withStroke
    ax.text(x, y, name, **{"ha": "center", "va": "center", "fontsize": 9, "fontweight": "bold", "color": INK,
                           "clip_on": True, "zorder": 9, "path_effects": [withStroke(linewidth=3, foreground="white")],
                           **options})


def _scale(ax, x, y, width):
    size = width/4
    p = 10**np.floor(np.log10(size))
    L = p*max(q for q in (1, 2, 5) if q*p <= size)
    ax.plot([x, x + L], [y, y], color=INK, lw=3, solid_capstyle="butt")
    ax.annotate(f"{L:g} µm", (x + L/2, y), xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                fontsize=9, annotation_clip=False)


def cross_section(ax, section, legend=True, substrate=1.0, exaggeration=None, handle=None):
    """Draw the films along a cut.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    section : process.CrossSection
        The profile.
    legend : bool
        Name the films.
    substrate : float
        Thickness of wafer to show [µm].
    exaggeration : float, optional
        Stretch of the z axis against x; by default the axis fills the
        frame.
    handle : float, optional
        For processes on a silicon-on-insulator wafer: squeeze the thick
        film ``"handle"`` to this height [µm], so that it fits into one
        picture with the thin films. The axis then counts from the top of
        the handle wafer, and the height of the wafer is written into it.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    x, films = section.x, section.films
    if handle:
        full = next((b.max() for name, _, _, b in films if name == "handle"), 0)
        if not full:
            raise ValueError('only a section with the film "handle" can be drawn with handle=...')

        def squeeze(z):
            return np.where(z < full, (z/full - 1)*handle, z - full)
        films = [(name, mat, squeeze(a), squeeze(b)) for name, mat, a, b in films]
        substrate = handle
    else:
        ax.fill_between(x, -substrate, 0, color=FILM_COLORS["substrate"], lw=0, label="wafer")
    for name, mat, a, b in films:
        c = FILM_COLORS.get(name, materials.get(mat).color)
        ax.fill_between(x, a, b, where=b > a + 1e-9, color=c, lw=0, 
                        label=_name(name, FILM_NAMES) if (b > a + 1e-9).any() else None)
    top = max([b.max() for *_, b in films] + [0])
    ax.set(xlim=(x[0], x[-1]), ylim=(-substrate, top*1.08 + .1), xlabel="along the cut [µm]", ylabel="z [µm]")
    if handle:
        ax.set_ylabel("above the handle [µm]")
        ax.set_yticks([-handle, *(t for t in ax.get_yticks() if 0 <= t <= top)])
        ax.set_yticklabels([f"−{full:g}", *(f"{t:g}" for t in ax.get_yticks()[1:])])
    if exaggeration:
        ax.set_aspect(exaggeration)
    ax.grid(False)
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=9)
    return ax


def top_view(ax, mesh, values=None, u=None, scale=None, cmap=None, limits=None, label="", outline=True,
             colorbar=True):
    """A mesh seen from above, coloured by nodal values.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    mesh : Mesh
        The mesh.
    values : ndarray, shape (n,), optional
        Values at the nodes.
    u : ndarray, shape (n, 3), optional
        Displacement to draw the deformed shape.
    scale : float, optional
        Factor on it, by default 8 % of the size of the structure for the
        largest displacement.
    cmap : colormap, optional
        By default blue, or diverging if the values have both signs.
    limits : (float, float), optional
        Range of the colours.
    label : str
        Label of the colour bar.
    outline : bool
        Show the undeformed shape in grey.
    colorbar : bool
        Draw a colour bar.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.collections import PolyCollection
    faces, _ = mesh.surface()
    P = mesh.points[faces]
    n = np.cross(P[:, 1] - P[:, 0], P[:, -1] - P[:, 0])
    up = n[:, 2] > 1e-9*np.linalg.norm(n, axis=1)
    faces = faces[up][np.argsort(P[up][:, :, 2].mean(1))]
    xy = mesh.points[:, :2]
    size = np.ptp(xy, axis=0).max()
    if u is not None:
        u = np.asarray(u)[:len(xy)]
        biggest = np.abs(u[:, :2]).max()
        if scale is None:
            scale = .08*size/biggest if biggest > 1e-12 else 0
        if outline:
            ax.add_collection(PolyCollection(xy[faces], facecolor="#ececec", edgecolor="#ececec", lw=.5))
        xy = xy + scale*u[:, :2]
    if values is None:
        ax.add_collection(PolyCollection(xy[faces], facecolor="#9dc8f7", edgecolor=BLUE, lw=.4))
    else:
        v = np.asarray(values)[:len(xy)]
        both = v.min() < -1e-3*np.abs(v).max() and v.max() > 1e-3*np.abs(v).max()
        if limits is None:
            limits = (-np.abs(v).max(), np.abs(v).max()) if both else (v.min(), v.max())
        pc = PolyCollection(xy[faces], array=v[faces].mean(1), cmap=cmap or (diverging() if both else sequential()),
                            edgecolor="face", lw=.3)
        pc.set_clim(*limits)
        ax.add_collection(pc)
        if colorbar:
            cb = ax.figure.colorbar(pc, ax=ax, shrink=.8, pad=.02)
            cb.set_label(label)
            cb.outline.set_visible(False)
    lo, hi = np.minimum(xy.min(0), mesh.points[:, :2].min(0)), np.maximum(xy.max(0), mesh.points[:, :2].max(0))
    m = .03*size
    ax.set(xlim=(lo[0] - m, hi[0] + m), ylim=(lo[1] - m, hi[1] + m), aspect="equal")
    _bare(ax)
    return ax


def mesh3d(ax, mesh, values=None, u=None, scale=None, z_scale=1.0, cmap=None, limits=None, label="", edge=None,
           colorbar=True, view=(35, -60), color=None, zoom=1.25):
    """A mesh in perspective.

    Parameters
    ----------
    ax : matplotlib 3D axes
        Made with ``projection="3d"``.
    mesh : Mesh
        The mesh.
    values : ndarray, shape (n,), optional
        Values at the nodes.
    u : ndarray, shape (n, 3), optional
        Displacement.
    scale : float, optional
        Factor on the displacement, by default 10 % of the size for the
        largest one.
    z_scale : float
        Stretch of the z axis.
    cmap : colormap, optional
        As in `top_view()`.
    limits : (float, float), optional
        Range of the colours.
    label : str
        Label of the colour bar.
    edge : str, optional
        Colour of the element edges, none by default.
    colorbar : bool
        Draw a colour bar.
    view : (float, float)
        Elevation and azimuth [degrees].
    color : str, optional
        Single colour when there are no values.
    zoom : float
        Magnification; long and thin structures leave room for more.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    faces, _ = mesh.surface()
    X = mesh.points.copy()
    size = np.ptp(X, axis=0).max()
    if u is not None:
        u = np.asarray(u)[:len(X)]
        X = X + (scale if scale is not None else .1*size/max(np.abs(u).max(), 1e-30))*u*[1, 1, 1/z_scale]
    X = X*[1, 1, z_scale]
    P = X[faces]
    n = np.cross(P[:, 1] - P[:, 0], P[:, -1] - P[:, 0])
    n = n/np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    light = .62 + .38*np.clip(n @ (np.array([.3, -.5, .81])), 0, 1)
    if values is None:
        rgb = np.tile(to_rgb(color or "#5a9de8"), (len(P), 1))
    else:
        v = np.asarray(values)[:len(X)]
        both = v.min() < -1e-3*np.abs(v).max() and v.max() > 1e-3*np.abs(v).max()
        lo, hi = limits or ((-np.abs(v).max(), np.abs(v).max()) if both else (v.min(), v.max()))
        cm = cmap or (diverging() if both else sequential())
        rgb = cm(np.clip((v[faces].mean(1) - lo)/max(hi - lo, 1e-300), 0, 1))[:, :3]
        if colorbar:
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize
            cb = ax.figure.colorbar(ScalarMappable(Normalize(lo, hi), cm), ax=ax, shrink=.6, pad=.0)
            cb.set_label(label)
            cb.outline.set_visible(False)
    shade = np.clip(rgb*light[:, None], 0, 1)
    ax.add_collection3d(Poly3DCollection(P, facecolors=shade, edgecolors=edge or shade, linewidths=.2))
    _frame3d(ax, X, view, zoom)
    return ax


class Animation:
    """Pictures that run in a loop, as `swing()` returns them.

    A notebook shows it as an animated PNG: it runs in the browser, on GitHub
    and in the documentation, and where nothing moves the first picture stays.

    Parameters
    ----------
    pictures : sequence of PIL.Image.Image
        The pictures in their order.
    seconds : float
        Duration of one round [s].
    """

    def __init__(self, pictures, seconds):
        self.pictures, self.seconds = list(pictures), seconds

    def save(self, path, format=None):
        """Write the animation to a file.

        Parameters
        ----------
        path : str or file
            File name ending in ``.png`` or ``.gif``, or an open file.
        format : str, optional
            "png" or "gif", for an open file.
        """
        first, *rest = self.pictures
        first.save(path, format=format, save_all=True, append_images=rest, loop=0,
                   duration=round(1000*self.seconds/len(self.pictures)))

    def _repr_png_(self):
        from io import BytesIO
        out = BytesIO()
        self.save(out, "png")
        return out.getvalue()


def swing(mesh, shapes, titles=(), values=None, title="", columns=3, figsize=None, frames=8, seconds=1.6, dpi=72, **more):
    """Modes that swing, side by side in perspective.

    Parameters
    ----------
    mesh : Mesh
        The mesh.
    shapes : sequence of ndarray, shape (n, 3)
        Mode shapes, e.g. ``modes.shape[:6]``.
    titles : sequence of str
        One per shape.
    values : sequence of ndarray, shape (n,), optional
        Values for the colours at the largest displacement, by default its
        size. The colours do not change during the motion.
    title : str
        Title of the whole figure.
    columns : int
        Pictures per row.
    figsize : (float, float), optional
        Size of the figure [inch].
    frames : int
        Pictures from one turning point to the other.
    seconds : float
        Duration of a period [s], the same for all modes.
    dpi : float
        Resolution.
    **more
        For `mesh3d()`, e.g. `view` or `zoom`.

    Returns
    -------
    animation : Animation
        Shown by a notebook if it is the last line of a cell.
    """
    import matplotlib.pyplot as plt
    from PIL import Image
    shapes = [np.asarray(s)[:len(mesh.points)] for s in shapes]
    rows = -(-len(shapes)//columns)
    fig = plt.figure(figsize=figsize or (4.4*columns, 3.6*rows), dpi=dpi)
    faces, _ = mesh.surface()
    stretch = np.array([1, 1, more.get("z_scale", 1.0)])
    if values is not None:
        top = max(np.abs(v).max() for v in values)
        both = min(np.min(v) for v in values) < -1e-3*top
        more = {"cmap": diverging() if both else sequential(), **more}
    moving = []
    for i, s in enumerate(shapes):
        ax = fig.add_subplot(rows, columns, i + 1, projection="3d")
        size = np.linalg.norm(s, axis=1)
        u = .1*np.ptp(mesh.points, axis=0).max()*s/np.abs(s).max()
        v = size if values is None else np.asarray(values[i])
        v = v/np.abs(v).max()
        mesh3d(ax, mesh, v, u, scale=1.0, colorbar=False,
               **{"limits": (-1 if values is not None and both else 0, 1), **more})
        rest = mesh.points*stretch
        _frame3d(ax, np.concatenate([rest + u, rest - u]), more.get("view", (35, -60)), more.get("zoom", 1.25))
        if i < len(titles):
            ax.set_title(titles[i])
        moving.append((ax.collections[-1], rest, u))
    if title:
        fig.suptitle(title, x=.01, ha="left")
    pictures = []
    for s in np.cos(np.linspace(0, np.pi, frames)):
        for faces3d, rest, u in moving:
            faces3d.set_verts((rest + s*u)[faces])
        fig.canvas.draw()
        pictures.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        if len(pictures) == 1:                       # the layout stays as it is for the first picture
            fig.set_layout_engine("none")
    plt.close(fig)
    pictures = [p.quantize(64, dither=Image.Dither.NONE) for p in pictures]
    return Animation(pictures + pictures[-2:0:-1], seconds)


def solid3d(ax, solid, films=None, z_scale=1.0, view=(35, -60), h=1e9, clip=None, zoom=1.25):
    """A solid in perspective, one colour per film.

    Parameters
    ----------
    ax : matplotlib 3D axes
        Made with ``projection="3d"``.
    solid : Solid
        The solid.
    films : sequence of str, optional
        Films to show, by default all but the wafer.
    z_scale : float
        Stretch of the z axis.
    view : (float, float)
        Elevation and azimuth [degrees].
    h : float
        Largest tile [µm]; smaller tiles hide each other more reliably.
    clip : (float, float, float, float), optional
        Show only ``(x0, y0, x1, y1)``, e.g. to look inside.
    zoom : float
        Magnification.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from dataclasses import replace

    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from .geometry import Solid
    from .layout import boolean, rect
    from .mesh import Mesh
    films = list(films or [f for f in solid.films if f not in ("substrate", "handle")])
    bodies = solid.select(*films).bodies
    if clip is not None:
        x0, y0, x1, y1 = clip
        box = [rect((x0 + x1)/2, (y0 + y1)/2, x1 - x0, y1 - y0)]
        bodies = [replace(b, polygons=boolean(b.polygons, box, "and")) for b in bodies]
        bodies = [b for b in bodies if b.polygons]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # steps are good enough for a picture
        m = Mesh.from_solid(Solid(bodies), films, h=h)
    faces, cell = m.surface()
    X = m.points*[1, 1, z_scale]
    P = X[faces]
    n = np.cross(P[:, 1] - P[:, 0], P[:, -1] - P[:, 0])
    n = n/np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    light = .62 + .38*np.clip(n @ np.array([.3, -.5, .81]), 0, 1)
    film = np.array([films.index(b.film) for b in m.bodies])[m.body[cell]]
    rgb = np.array([to_rgb(FILM_COLORS.get(f, "#999999")) for f in films])[film]*light[:, None]
    ax.add_collection3d(Poly3DCollection(P, facecolors=rgb, edgecolors=rgb, linewidths=.2))
    _frame3d(ax, X, view, zoom)
    shown = sorted(set(film))
    ax.legend(handles=[Patch(color=FILM_COLORS.get(films[i], "#999999"), label=_name(films[i], FILM_NAMES))
                       for i in shown], fontsize=9,
              loc="upper left")
    return ax


def _frame3d(ax, X, view, zoom):
    lo, hi = X.min(0), X.max(0)
    size = np.maximum(hi - lo, 1e-9)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.set_box_aspect(np.maximum(size, .01*size.max()), zoom=zoom)
    ax.view_init(*view)
    ax.set_axis_off()


def plate(ax, plate_, values=None, cmap=None, limits=None, label="", colorbar=True):
    """A plate seen from above, coloured by nodal values.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    plate_ : plates.Plate
        The plate.
    values : ndarray
        One value per node, or a result of `Plate.static()` whose deflection
        is then drawn.
    cmap : str or Colormap, optional
        By default blue for one sign and two colours for both.
    limits : (float, float), optional
        Ends of the colour scale.
    label : str
        Label of the colour bar.
    colorbar : bool
        Draw the colour bar.

    Returns
    -------
    artist : matplotlib artist
        The coloured surface.
    """
    v = np.asarray(values, float)
    if len(v) == 4*len(plate_.xy):
        v = v[::4]
    if limits is None:
        top = np.nanmax(np.abs(v)) or 1.0
        both = np.nanmin(v) < -1e-3*top and np.nanmax(v) > 1e-3*top
        limits = (-top, top) if both else (np.nanmin(v), np.nanmax(v))
    signs = limits[0] < 0 < limits[1]
    cmap = cmap or (diverging() if signs else sequential() if limits[0] >= 0 else sequential().reversed())
    # four triangles per cell around its middle: no direction is preferred
    c, n = plate_.cells, len(plate_.xy)
    mid = n + np.arange(len(c))
    tri = np.concatenate([np.c_[c[:, i], c[:, (i + 1) % 4], mid] for i in range(4)])
    xy = np.r_[plate_.xy, plate_.xy[c].mean(1)]
    art = ax.tripcolor(*xy.T, tri, np.r_[v, v[c].mean(1)], shading="gouraud", cmap=cmap,
                       vmin=limits[0], vmax=limits[1], rasterized=True)
    if colorbar:
        bar = ax.figure.colorbar(art, ax=ax, shrink=.75, label=label)
        bar.outline.set_visible(False)
    ax.set_aspect("equal")
    _bare(ax)
    return art


def frame(ax, frame_, u=None, scale=None, labels=False):
    """The beam model: beams as lines, plates as areas.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    frame_ : frames.Frame
        The model.
    u : ndarray, shape (n, 3), optional
        Displacement of the nodes.
    scale : float, optional
        Factor on it, by default 10 % of the size.
    labels : bool
        Number the nodes.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.collections import LineCollection, PolyCollection
    X = np.array(frame_.xy)
    size = np.ptp(X, axis=0).max()
    seg = np.array([[i, j] for i, j, _ in frame_._beams])
    for poly, _, _ in frame_._plates:
        ax.add_collection(PolyCollection(poly, facecolor="#cfe4fb" if u is None else "#ededed", edgecolor="none"))
    if u is not None:
        ax.add_collection(LineCollection(X[seg], color="#c2c2c2", lw=1.2))
        d = np.asarray(u)[:, :2]
        d = d*(scale if scale is not None else .1*size/max(np.abs(d).max(), 1e-30))
        for poly, nodes, _ in frame_._plates:
            # rigid motion that follows from the nodes on the plate: shift and a small rotation
            c, m = X[nodes].mean(0), d[nodes].mean(0)
            r = X[nodes] - c
            turn = np.sum(r[:, 0]*d[nodes][:, 1] - r[:, 1]*d[nodes][:, 0])/max(np.sum(r**2), 1e-30)
            moved = [p + m + turn*np.c_[-(p - c)[:, 1], (p - c)[:, 0]] for p in poly]
            ax.add_collection(PolyCollection(moved, facecolor="#9dc8f7", edgecolor="none", alpha=.8))
        X = X + d
    ax.add_collection(LineCollection(X[seg], color=BLUE, lw=2))
    fixed = X[sorted(frame_._fixed)]
    ax.plot(fixed[:, 0], fixed[:, 1], "s", color=YELLOW, ms=8, mec="white")
    if labels:
        for i, p in enumerate(X):
            ax.annotate(str(i), p, fontsize=7)
    ax.autoscale_view()
    ax.set_aspect("equal")
    _bare(ax)
    return ax


def field(ax, section, phi, levels=21, lines=True, cmap=None, label="potential [V]"):
    """Potential in a cross section.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    section : electrostatics.CrossSection
        The problem.
    phi : ndarray
        Its solution.
    levels : int
        Number of colours.
    lines : bool
        Draw equipotential lines.
    cmap : colormap, optional
        Colours.
    label : str
        Label of the colour bar.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.patches import Rectangle
    x, z, tri, v = section.grid(phi)
    c = ax.tricontourf(x, z, tri, v, levels, cmap=cmap or sequential())
    if lines:
        ax.tricontour(x, z, tri, v, levels, colors="white", linewidths=.5)
    for rs in section.conductors.values():
        for r in rs:
            ax.add_patch(Rectangle(r[:2], r[2] - r[0], r[3] - r[1], fc="#3a3f47", ec="none"))
    for r in section.dielectrics:
        ax.add_patch(Rectangle(r[:2], r[2] - r[0], r[3] - r[1], fc="none", ec=GREY, ls="--"))
    cb = ax.figure.colorbar(c, ax=ax, shrink=.8, pad=.02)
    cb.set_label(label)
    cb.outline.set_visible(False)
    ax.set(aspect="equal", xlabel="x [µm]", ylabel="z [µm]")
    ax.grid(False)
    return ax


def wafer(ax, maskset):
    """Where the designs sit on the wafer.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    maskset : masks.MaskSet
        The mask set.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle, Patch

    from .layout import rect
    xy, marks = maskset.sites()
    which = maskset.assignment()
    R = maskset.wafer/2
    ax.add_patch(Circle((0, 0), R/1e3, fc="#f4f4f4", ec="#c2c2c2"))
    ax.add_patch(Circle((0, 0), (R - maskset.edge)/1e3, fc="none", ec="#c2c2c2", ls="--"))
    colors = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", GREEN, VIOLET]
    handles = []
    for i, (name, _, _) in enumerate(maskset.designs):
        ax.add_collection(PolyCollection([rect(*p, *maskset.die)/1e3 for p in xy[which == i]],
                                         facecolor=colors[i % 7], edgecolor="white", lw=.3))
        handles.append(Patch(color=colors[i % 7], label=f"{name}: {(which == i).sum()}"))
    ax.add_collection(PolyCollection([rect(*p, *maskset.die)/1e3 for p in marks], facecolor=INK))
    handles.append(Patch(color=INK, label="alignment"))
    ax.set(xlim=(-R/1e3*1.03, R/1e3*1.03), ylim=(-R/1e3*1.03, R/1e3*1.03), aspect="equal", xlabel="x [mm]",
           ylabel="y [mm]")
    ax.grid(False)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1, 1), fontsize=9)
    return ax


def influences(ax, items, n=6):
    """Bars of the influences from `scatter` or `surrogate`.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    items : list of scatter.Influence or surrogate.Influence
        The influences. If they know their interactions, a light part of the
        bar shows them.
    n : int
        Number of bars.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    items = items[:n]
    y = np.arange(len(items))[::-1]
    share = np.array([100*i.share for i in items])
    first = np.array([100*getattr(i, "first", i.share) for i in items])
    ax.barh(y, first, .6, color=BLUE, label="alone")
    if (share - first).max(initial=0) > .5:
        ax.barh(y, share - first, .6, left=first, color="#9cc6f7", label="together with others")
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9, borderaxespad=.2)
    for q, s in zip(y, share):
        ax.text(s + 1.5, q, f"{s:.0f} %" if s >= 1 else "< 1 %", va="center", fontsize=10)
    ax.set_yticks(y, [i.label for i in items])
    ax.set(xlim=(0, 112), xlabel="share of the variance [%]")
    ax.grid(axis="y", visible=False)
    return ax


def wafer_map(ax, xy, values, die, radius, good=None, limits=None, cmap=None, label="", colorbar=True):
    """Results of the chips of one wafer.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    xy : ndarray, shape (m, 2)
        Centres of the chips [µm].
    values : ndarray, shape (m,)
        What the colour shows.
    die : (float, float)
        Size of a chip [µm].
    radius : float
        Radius of the wafer [µm].
    good : ndarray of bool, optional
        Chips that meet the specification; the others get a dark cross.
    limits : (float, float), optional
        Range of the colours, by default that of the values.
    cmap : colormap, optional
        By default `sequential()`.
    label : str
        Label of the colour bar.
    colorbar : bool
        Draw a colour bar.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Circle

    from .layout import rect
    xy, R = np.asarray(xy), radius/1e3
    ax.add_patch(Circle((0, 0), R, fc="#f4f4f4", ec="#c2c2c2"))
    c = PolyCollection([rect(*p, *die)/1e3 for p in xy], array=np.asarray(values, float), cmap=cmap or sequential(),
                       edgecolor="face", lw=.4)         # hides uneven seams between small chips
    c.set_clim(*(limits or (np.min(values), np.max(values))))
    ax.add_collection(c)
    if good is not None and not np.all(good):
        bad = xy[~np.asarray(good)]/1e3
        h = np.array(die)/1e3*.28
        ax.plot(*np.concatenate([[bad - h, bad + h, np.full_like(bad, np.nan)],
                                 [bad + h*[1, -1], bad - h*[1, -1], np.full_like(bad, np.nan)]]
                                ).transpose(1, 0, 2).reshape(-1, 2).T, color=INK, lw=1)
    ax.set(xlim=(-R*1.03, R*1.03), ylim=(-R*1.03, R*1.03), aspect="equal")
    _bare(ax)
    if colorbar:
        ax.figure.colorbar(c, ax=ax, label=label, shrink=.8)
    return ax


def gains(ax, items, n=6):
    """Bars of the yield that measures would bring.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    items : list of yields.Gain
        From `yields.what_if()`.
    n : int
        Number of bars.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    items = items[:n]
    y = np.arange(len(items))[::-1]
    g = np.array([100*i.gain for i in items])
    ax.barh(y, g, .6, color=[AQUA if q >= 0 else RED for q in g])
    room = .02*max(np.ptp(np.append(g, 0)), 1e-9)
    for q, v, i in zip(y, g, items):
        ax.text(max(v, 0) + room, q, f"{v:+.1f} → {100*i.value:.1f} %", va="center", fontsize=10)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_yticks(y, [i.label for i in items])
    ax.set(xlim=(min(g.min(), 0)*1.1, max(g.max(), .5)*1.45), xlabel="change of the yield [percentage points]")
    ax.grid(axis="y", visible=False)
    return ax


# ---------------------------------------------------------------- circuits
def quantity(value, unit, digits=3):
    """A number with a prefix, e.g. ``"59.8 fF"``.

    Parameters
    ----------
    value : float
        Value in the unit.
    unit : str
        E.g. ``"F"``.
    digits : int
        Significant digits.

    Returns
    -------
    text : str
        The text.
    """
    if not value or not np.isfinite(value):
        return f"{value:g} {unit}"
    k = int(np.clip(np.floor(np.log10(abs(value)*(1 + .5*10.0**-digits))/3), -6, 3))
    return f"{float(f'{value/1e3**k:.{digits}g}'):g} {['a', 'f', 'p', 'n', 'µ', 'm', '', 'k', 'M', 'G'][k + 6]}{unit}"


def nets(ax, extraction, films=None, values=True, substrate="substrate"):
    """Draw the conductors of a layout, each in its own colour.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    extraction : circuit.Extraction
        From `circuit.extract()`.
    films : sequence of str, optional
        Films to show, by default all but the wafer.
    values : bool
        Write the capacitance to the substrate below each name.
    substrate : str
        Conductor these values count against.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.collections import PolyCollection
    colors = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac", GREEN, VIOLET, RED, "#6aabf1", "#8a8f98"]
    boxes, n = [], 0
    for net in extraction.nets.values():
        if net.name == substrate:
            continue
        c = colors[n % len(colors)] if net.contacts else "#c9ccd1"
        n += bool(net.contacts)
        for f, p in net.films.items():
            if f not in ("substrate", "handle") and (films is None or f in films):
                ax.add_collection(PolyCollection(p, facecolor=c, edgecolor="none", alpha=.55))
                boxes += [[*q.min(0), *q.max(0)] for q in p]
        for name, xy in net.contacts.items():
            text = name
            if values and substrate in extraction.nets and name == next(iter(net.contacts)):
                text += f"\n{quantity(extraction.capacitance(net.name, substrate)*1e-12, 'F')}"
            tag(ax, text, *xy)
    boxes = np.array(boxes)
    lo, hi = boxes[:, :2].min(0), boxes[:, 2:].max(0)
    m = .04*(hi - lo).max()
    ax.set(xlim=(lo[0] - m, hi[0] + m), ylim=(lo[1] - m, hi[1] + m), aspect="equal")
    _bare(ax)
    _scale(ax, lo[0], lo[1] - m/2, hi[0] - lo[0])
    return ax


def package(ax, pack, temperature=None, scale=None):
    """Draw a cut through a package with the names of its layers.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    pack : package.Package
        The package.
    temperature : float, optional
        Draw it bent at this temperature [°C], by the shear lag model.
    scale : float, optional
        Exaggeration of the bending, by default so that it is easy to see.

    Returns
    -------
    ax : matplotlib axes
        The axis; z = 0 is the bottom.
    """
    layers = [(f"Below {i}", *q, pack.carrier_size[0]) for i, q in reversed(list(enumerate(pack.below, 1)))]
    layers += [("Carrier", *pack.carrier, pack.carrier_size[0]), ("Glue", *pack.glue, pack.size[0])]
    layers += [("Pedestal", *pack.pedestal, pack.size[0])] if pack.pedestal else []
    layers += [("Chip", *pack.chip, pack.size[0])]
    total = sum(q[2] for q in layers)
    X = np.linspace(0, pack.carrier_size[0]/2, 200)
    fall = np.zeros(len(X))
    if temperature is not None:
        fall = np.array([pack.warpage(temperature, 2*x) for x in np.minimum(X, pack.size[0]/2)])
        slope = (fall[X <= pack.size[0]/2][-1] - fall[X <= pack.size[0]/2][-2])/(X[1] - X[0])
        fall += slope*np.maximum(X - pack.size[0]/2, 0)             # beyond the chip the carrier stays straight
        scale = scale or _round(.25*total/max(np.abs(fall).max(), 1e-12))
        fall = fall*scale
    z = 0.0
    for name, material, t, wide in layers:
        m = materials.get(material)
        x = X[X <= wide/2 + 1e-9]
        x, f = np.r_[-x[::-1], x], np.r_[fall[:len(x)][::-1], fall[:len(x)]]
        ax.fill_between(x, z - f, z + t - f, color=m.color, lw=.6, ec="white")
        end = z + t/2 - f[-1]
        ax.annotate(f"{name}: {m.name}, {t:g} µm", (wide/2, end), (pack.carrier_size[0]*.53, z + t/2 - fall[-1]),
                    va="center", color=INK, fontsize=10,
                    arrowprops={"arrowstyle": "-", "color": GREY, "lw": .8} if name == "Glue" or wide < X[-1]*2 else None)
        z += t
    if temperature is not None:
        ax.set_title(f"{temperature:g} °C, bending × {scale:g}")
    ax.set_aspect("equal")
    _bare(ax)
    return ax


def _round(x):
    """One digit."""
    d = 10.0**np.floor(np.log10(x))
    return float(np.floor(x/d)*d)


def _resistor(ax, x, y, text, upright=False, color=INK):
    from matplotlib.patches import Rectangle
    w, h = (.24, .6) if upright else (.6, .24)
    ax.add_patch(Rectangle((x - w/2, y - h/2), w, h, fc="white", ec=color, lw=1.5, zorder=4))
    _value(ax, x + (.2 if upright else 0), y + (0 if upright else .2), text, upright)


def _capacitor(ax, x, y, text, upright=True, color=INK, arrow=False):
    d, h = .07, .22
    a = np.array([[-h, d], [h, d]])
    for s in (1, -1):
        p = a*[1, s]
        p = p if upright else p[:, ::-1]
        ax.plot(x + p[:, 0], y + p[:, 1], color=color, lw=2.5, solid_capstyle="butt", zorder=5)
    w, v = (h, 2*d - .02) if upright else (2*d - .02, h)
    ax.add_patch(_blank(x, y, w if upright else .12, .12 if upright else v))
    if arrow:
        ax.annotate("", (x + .26, y + .3), (x - .26, y - .3), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2},
                    zorder=6)
    _value(ax, x + (.3 if upright else 0), y + (0 if upright else .32), text, upright, color)


def _blank(x, y, w, h):
    from matplotlib.patches import Rectangle
    return Rectangle((x - w/2, y - h/2), w, h, fc="white", ec="none", zorder=4)


def _value(ax, x, y, text, right, color=INK):
    from matplotlib.patheffects import withStroke
    ax.text(x, y, text, fontsize=8, ha="left" if right else "center", va="center" if right else "bottom", color=color,
            zorder=7, path_effects=[withStroke(linewidth=2.5, foreground="white")])


def _wire(ax, *points, color=INK):
    ax.plot(*np.array(points, float).T, color=color, lw=1.3, solid_capstyle="round", zorder=3)


def _dot(ax, x, y):
    ax.plot([x], [y], "o", color=INK, ms=4, zorder=6)


def _earth(ax, x, y):
    for w, d in ((.16, 0), (.1, .06), (.04, .12)):
        ax.plot([x - w, x + w], [y - d, y - d], color=INK, lw=1.3, zorder=3)


def schematic(ax, circuit, least=None):
    """Draw an equivalent circuit.

    Each pin is a row with its resistor; the conductor of the mass, or
    without one the conductor with the largest capacitances, is the line at
    the right. Capacitors between the same two conductors are drawn as one,
    only those to the substrate stay apart at both ends of a resistor.
    Moving capacitors are blue with an arrow, their value is that at rest.
    The symbol with three bars is the substrate.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw; about 0.55 inch of height per row is enough.
    circuit : circuit.Circuit
        The circuit.
    least : float, optional
        Leave out fixed capacitors below this [pF], by default a thousandth
        of the largest.

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    c, sub = circuit, "substrate"
    pin = {n: n[:-2] if n.endswith("_i") and n[:-2] in c.pins else n for n in c.nodes}
    inner = {p: n for n, p in pin.items() if n != p}
    largest = max((C for *_, C in c.capacitors), default=0.0)
    least = largest*1e-3 if least is None else least
    ground, pairs = {}, {}
    for a, b, C in c.capacitors:
        if sub in (a, b):
            n = b if a == sub else a
            ground[n] = ground.get(n, 0.0) + C
        else:
            k = frozenset((pin[a], pin[b]))
            pairs[k] = pairs.get(k, 0.0) + C
    moving = {pin[n]: C for n, C in c.undeflected.items()}
    names = [n for n in dict.fromkeys(pin.values()) if n != sub]
    sums = {n: sum(C for k, C in pairs.items() if n in k) for n in names}
    linked = {n for a, b, _ in c.resistors if pin[a] != pin[b] for n in (pin[a], pin[b])}
    hub = pin[c.mass] if c.mass else max((n for n in names if n not in linked), key=sums.get, default=None)
    if hub and not sums[hub] and not c.mass:
        hub = None
    left_out = sum(C < least for C in pairs.values()) + sum(C < least for C in ground.values())
    pairs = {k: C for k, C in pairs.items() if C >= least}
    # neighbours in the drawing are those with the strongest coupling
    links = {tuple(k): ("C", C) for k, C in pairs.items() if hub not in k}
    links.update({(pin[a], pin[b]): ("R", R) for a, b, R in c.resistors if pin[a] != pin[b]})
    rows, todo = [], [n for n in names if n != hub]
    while todo:
        last = rows[-1] if rows else None
        rank = {n: max((v if t == "C" else 1e6/v for k, (t, v) in links.items() if last in k and n in k), default=0)
                for n in todo}
        rows.append(max(todo, key=rank.get))
        todo.remove(rows[-1])
    both = any(pairs.get(frozenset((n, hub)), 0) and moving.get(n) for n in rows)
    step, y = 1.6 if both else 1.25, {}
    for i, n in enumerate(rows):
        y[n] = -i*step
    order = sorted(links, key=lambda k: abs(y[k[0]] - y[k[1]]))
    columns = []                                     # each link gets the first column that is free between its rows
    place = {}
    for k in order:
        lo, hi = sorted((y[k[0]], y[k[1]]))
        col = next((i for i, used in enumerate(columns) if all(hi <= a or lo >= b for a, b in used)), None)
        if col is None:
            columns.append([])
            col = len(columns) - 1
        columns[col].append((lo, hi))
        place[k] = col
    x_link, wide = 4.3, 1.2
    x_hub = x_link + wide*len(columns) + 1.3
    # a fixed capacitor below the last moving one needs room for its value
    last = rows and pairs.get(frozenset((rows[-1], hub)), 0) and moving.get(rows[-1])
    low = -step*(len(rows) - 1) - ((1.85 if last else 1.5) if hub else .6)

    def shunt(n, x, yy):
        if ground.get(n, 0) >= least and ground.get(n, 0) > 0:
            _dot(ax, x, yy)
            _wire(ax, (x, yy), (x, yy - .62))
            _capacitor(ax, x, yy - .36, quantity(ground[n]*1e-12, "F"))
            _earth(ax, x, yy - .62)

    def line(n, yy, end):
        """A pin with its resistor, drawn from the left up to `end`."""
        ax.plot([0], [yy], "o", mfc="white", mec=INK, ms=6, zorder=6)
        ax.text(-.15, yy, c.labels.get(n, n), ha="right", va="center", fontsize=9, fontweight="bold", color=INK)
        _wire(ax, (.07, yy), (end, yy))
        shunt(n, .6, yy)
        if n in inner:
            R = next(R for a, b, R in c.resistors if {a, b} == {n, inner[n]})
            _resistor(ax, 2.0, yy, quantity(R, "Ω"))
            shunt(inner[n], 3.0, yy)
    for n in rows:
        C, m = pairs.get(frozenset((n, hub)), 0.0), moving.get(n, 0.0)
        ends = [x_link + wide*place[k] for k in links if n in k]
        line(n, y[n], x_hub if C or m else max(ends + [3.0 if n in inner else .6]))
        x = x_hub - .75
        if m:
            _capacitor(ax, x, y[n], quantity(m*1e-12, "F"), False, BLUE, True)
            if C:
                # the fixed part in parallel, below the moving one
                yy = y[n] - .55
                _wire(ax, (x - .45, y[n]), (x - .45, yy), (x + .45, yy), (x + .45, y[n]))
                _dot(ax, x - .45, y[n])
                _dot(ax, x + .45, y[n])
                _capacitor(ax, x, yy, "", False)
                _value(ax, x, yy - .5, quantity(C*1e-12, "F"), False)
        elif C:
            _capacitor(ax, x, y[n], quantity(C*1e-12, "F"), False)
        if C or m:
            _dot(ax, x_hub, y[n])
    for k, (kind, v) in links.items():
        x, (a, b) = x_link + wide*place[k], (y[k[0]], y[k[1]])
        _wire(ax, (x, a), (x, b))
        _dot(ax, x, a)
        _dot(ax, x, b)
        mid = max(a, b) - step/2
        if kind == "C":
            _capacitor(ax, x, mid, quantity(v*1e-12, "F"))
        else:
            _resistor(ax, x, mid, quantity(v, "Ω"), True)
    right = x_hub + .3
    if hub:
        yy = low + .55
        line(hub, yy, x_hub)
        _wire(ax, (x_hub, yy), (x_hub, 0))
    if c.rom is not None:
        right = _mechanics(ax, c.rom, x_hub, -step*(len(rows) - 1)/2)
    if left_out:
        ax.text(x_hub, low - .5, f"{left_out} capacitors below {quantity(least*1e-12, 'F')} are not drawn", fontsize=8,
                color=GREY, ha="right")
    ax.set(xlim=(-1.9, right), ylim=(low - .65, .65), aspect="equal")
    _bare(ax)
    return ax


def _mechanics(ax, rom, x0, y0):
    """Mass, spring and damper beside the circuit; returns the right end."""
    from matplotlib.patches import Rectangle

    from .rom import CoupledModel
    x = x0 + .9
    ax.plot([x0 + .05, x - .05], [y0, y0], color=BLUE, lw=1.3, ls=":", zorder=3)
    ax.add_patch(Rectangle((x, y0 - .45), .8, .9, fc="#e3effc", ec=BLUE, lw=1.5, zorder=4))
    ax.text(x + .4, y0, "mass", ha="center", va="center", fontsize=8, color=INK, zorder=6)
    s, wall = x + .8, x + 2.1
    z = np.r_[0, .2, np.linspace(.27, 1.03, 8), 1.1, 1.3]
    ax.plot(s + z, y0 + .25 + np.r_[0, 0, .1*(-1)**np.arange(8), 0, 0], color=BLUE, lw=1.3)
    d = y0 - .25
    _wire(ax, (s, d), (s + .6, d), color=BLUE)
    _wire(ax, (s + .6, d - .1), (s + .6, d + .1), color=BLUE)
    _wire(ax, (s + .45, d + .15), (s + .8, d + .15), (s + .8, d - .15), (s + .45, d - .15), color=BLUE)
    _wire(ax, (s + .8, d), (wall, d), color=BLUE)
    ax.plot([wall, wall], [y0 - .5, y0 + .5], color=INK, lw=2.5)
    ax.annotate("", (x + .75, y0 + .7), (x + .05, y0 + .7), arrowprops={"arrowstyle": "-|>", "color": BLUE, "lw": 1.3})
    several = isinstance(rom, CoupledModel)
    ax.text(x + .4, y0 + .75, ", ".join(rom.outputs) if several else "x, acc", ha="center", va="bottom", fontsize=8, color=BLUE)
    if several:
        f, n = rom.frequency, min(len(rom.mass), 4)
        lines = [f"{len(f)} mode{'s' * (len(f) > 1)}", *(f"f{'₁₂₃₄'[i]} = {quantity(abs(f[i]), 'Hz')}" for i in range(n))]
        lines += ["..."]*(len(f) > n)
    else:
        lines = [f"m = {quantity(rom.mass*1e3, 'g')}", f"k = {rom.stiffness:.3g} N/m",
                 f"f₀ = {quantity(abs(rom.frequency), 'Hz')}", f"Q = {float(f'{rom.quality:.3g}'):g}"]
    ax.text(x, y0 - .65, "\n".join(lines), va="top", fontsize=8, color=INK, linespacing=1.4)
    return wall + .2


# ---------------------------------------------------------------- recipes
ROLE_COLORS = {"wiring": "#c3c8cf", "electrode": ORANGE, "anchor": YELLOW, "spring": AQUA, "moving": BLUE,
               "resistor": VIOLET, "piezo": RED, "piezo_minus": VIOLET}
ROLE_NAMES = {"wiring": "wiring on the wafer", "electrode": "fixed electrode", "anchor": "anchor, held by the wafer",
              "spring": "spring", "moving": "moving part", "resistor": "resistor",
              "piezo": "piezo film, +V", "piezo_minus": "piezo film, −V"}


def parts(ax, recipe, names=True, legend=True, scale_bar=True, view=None):
    """Draw a recipe with its parts coloured by what they do and labelled by name.

    Parameters
    ----------
    ax : matplotlib axes
        Where to draw.
    recipe : recipe.Recipe
        The recipe.
    names : bool or sequence of str
        Write the names at the parts, or only these names.
    legend, scale_bar : bool
        What to add.
    view : (float, float, float, float), optional
        Part of the layout to show, ``(x0, y0, x1, y1)`` [µm].

    Returns
    -------
    ax : matplotlib axes
        The axis.
    """
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch
    pieces = recipe.parts()
    soi = any(r == "resistor" for _, r, _ in pieces)          # a membrane: what lies on top must stay visible
    for i, role in enumerate(ROLE_COLORS):
        # wiring lies below the structure, on a membrane it lies on top
        z = 1 + (6 if soi and role == "wiring" else i)
        z += 6 if soi and role == "resistor" else 0
        for _, r, lay in pieces:
            if r == role:
                polygons = [p for v in lay.merged().layers.values() for p in v]
                ax.add_collection(PolyCollection(polygons, facecolor=ROLE_COLORS[role], zorder=z,
                                                 # thin springs stay visible in small pictures
                                                 edgecolor=ROLE_COLORS[role] if role == "spring" else "none", lw=.8,
                                                 alpha=.35 if soi and role in ("moving", "anchor") else 1))
    x0, y0, x1, y1 = view or recipe.layout.bbox
    m = 0 if view else .05*max(x1 - x0, y1 - y0)
    ax.set(xlim=(x0 - m, x1 + m), ylim=(y0 - m, y1 + m), aspect="equal")
    _bare(ax)
    for name, x, y in recipe.labels() if names else []:
        if (names is True or name.split(" ")[0] in names) and x0 <= x <= x1 and y0 <= y <= y1:
            tag(ax, name.replace("_", " "), x, y, zorder=20)
    if legend:
        there = [r for r in ROLE_COLORS if any(q == r for _, q, _ in pieces)]
        label = {**ROLE_NAMES, **({"anchor": "thick rim", "moving": "membrane", "wiring": "leads and bond pads"} if soi else {})}
        ax.legend(handles=[Patch(color=ROLE_COLORS[r], label=label[r]) for r in there[::-1]], loc="upper left",
                  bbox_to_anchor=(1.0, 1.0), fontsize=9)
    if scale_bar and not view:
        _scale(ax, x0, y0 - m/2, x1 - x0)
    return ax
