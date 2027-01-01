"""Chapter 12: the accelerometer designed on paper, and a search."""
import multiprocessing

import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, YELLOW, bare, masks, plt, save, scale_bar, title
from mems_sim import devices, plot, process, recipe, study

pdk = process.load("surface_poly")
d = devices.Accelerometer(plate=(100, 540), gap=2.0, spring=(150, 2.0), pads=False)
model = d.fem(pdk, h=40)
modes = model.modes(4)
fig = plt.figure(figsize=(FULL, 3.0))
ax = fig.add_axes([0, .1, .36, .82])
h = masks(ax, d.layout, ["POLY0", "POLY1", "ANCHOR1"])
x0, y0, x1, y1 = d.layout.bbox
scale_bar(ax, x0, y0 - 18, 100, r"100\,\textmu m")
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(.5, .0), ncols=1, fontsize=7)
title(ax, "a")
order = np.argsort(modes.frequency)[:2]
for k, i in enumerate(order):
    a = fig.add_axes([.34 + .33*k, .0, .33, .92], projection="3d")
    size = np.linalg.norm(modes.shape[i], axis=1)
    plot.mesh3d(a, model.mesh, size/size.max(), modes.shape[i], scale=45/size.max(), colorbar=False, cmap=plt.cm.Blues, view=(38, -55), zoom=1.3)
    for q in a.collections:
        q.set_rasterized(True)
    a.set_title(("(b) up and down" if i == modes.along("z") else "(b) sense mode" if k == 0 else "sense mode") + rf", {modes.frequency[i]/1e3:.1f}\,kHz", loc="left")
save(fig, "ch12_design")
plt.close(fig)
del model, modes

# --- the loop and the comparison of four springs ------------------------------
family = recipe.load("suspensions")
film = pdk.film("poly1")
STRESS = [pdk.changed(film="poly1", stress=film.stress + q) for q in (-10.0, 10.0)]


def along_x(r, p):
    m = r.frame(p).modes(4)
    return m.frequency[m.along("x")]


def measure(r):
    low, high = (along_x(r, p) for p in STRESS)
    f = (low + high)/2
    return {"area": r.footprint/1e6, "frequency": f/1e3, "drift": 100*abs(high - low)/f if f > 0 else np.inf}


with multiprocessing.get_context("fork").Pool(3) as pool:
    found = study.optimize(family, measure, minimize="area", limits={"frequency": (19.5, 20.5), "drift": (None, 2.0)}, effort=1.0, map=pool.map)
fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.3), constrained_layout=True, width_ratios=[1.15, 1])
a = ax[0]
bare(a, equal=False)
boxes = [(0, 3, "specification", GREY), (0, 2, "sizes", BLUE), (0, 1, "fast model", BLUE), (0, 0, "all limits met?", BLUE), (1.35, 0, "finite elements", GREEN), (1.35, 1, "scatter, yield", GREEN),
         (1.35, 2, "masks", YELLOW)]
for x, y, s, c in boxes:
    a.text(x, y, s, ha="center", va="center", fontsize=8, bbox={"boxstyle": "round,pad=.35", "fc": "w", "ec": c, "lw": 1.1})
for p, q in (((0, 2.72), (0, 2.28)), ((0, 1.72), (0, 1.28)), ((0, .72), (0, .28)), ((.5, 0), (.84, 0)), ((1.35, .28), (1.35, .72)), ((1.35, 1.28), (1.35, 1.72))):
    a.annotate("", q, p, arrowprops={"arrowstyle": "-|>", "lw": .9, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
a.annotate("", (-.28, 2), (-.5, 0), arrowprops={"arrowstyle": "-|>", "lw": .9, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7, "connectionstyle": "arc3,rad=-.45"})
a.text(-.86, 1, "no", fontsize=8, ha="center", va="center")
a.text(.66, .16, "yes", fontsize=8, ha="center")
a.set(xlim=(-1, 2), ylim=(-.4, 3.4))
b = ax[1]
for r in found:
    m = measure(r.best)
    name = r.best.topology["spring"].replace("_", "-")
    print(name, r.fulfilled, {k: float(v) for k, v in m.items()})
    b.semilogy(m["area"]*1e3, max(m["drift"], 1e-3), "o", color=BLUE if r.fulfilled else ORANGE, ms=5)
    b.annotate(name if r.fulfilled else rf"{name}, {m['frequency']:.0f}\,kHz", (m["area"]*1e3, max(m["drift"], 1e-3)), (6, 0), textcoords="offset points", va="center", fontsize=8)
b.set_xlim(75, 120)
b.axhspan(2, 1e3, color=ORANGE, alpha=.12, lw=0)
b.text(.97, .93, "not allowed", transform=b.transAxes, ha="right", va="top", fontsize=8, color=ORANGE)
b.set(xlabel=r"area [$10^{-3}$\,mm$^2$]", ylabel=r"drift for $\pm$10\,MPa [\%]")
save(fig, "ch12_search")
