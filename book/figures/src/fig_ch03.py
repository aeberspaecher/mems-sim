"""Chapter 3: etching, surface micromachining, masks."""
import numpy as np
from bookstyle import BLUE, FULL, GREY, ORANGE, SKY, bare, block, masks, plt, save, scale_bar, title
from mems_sim import devices, process
from mems_sim.layout import Layout, rect

SI, MASK = "#B9C4CF", ORANGE
fig, ax = plt.subplots(1, 4, figsize=(FULL, 1.35), constrained_layout=True)
names = ("acid", "ions", "KOH", "Bosch process")
for k, (a, name) in enumerate(zip(ax, names)):
    block(a, -1.5, -1.6, 3, 1.6, SI)
    w = .35
    if k == 0:
        th = np.linspace(np.pi, 2*np.pi, 60)
        xs, ys = np.r_[-w + .7*np.cos(th[th < 1.5*np.pi]), w + .7*np.cos(th[th >= 1.5*np.pi])], np.r_[.7*np.sin(th[th < 1.5*np.pi]), .7*np.sin(th[th >= 1.5*np.pi])]
        a.fill(xs, ys, "w")
    elif k == 1:
        block(a, -w, -1.1, 2*w, 1.1, "w")
    elif k == 2:
        d = 1.0
        o = .9
        t = o - d/np.sqrt(2)
        a.fill([-o, -t, t, o], [0, -d, -d, 0], "w")
        w = o
        a.text(-.08, -.25, r"$54.7^\circ$", fontsize=7, ha="center")
    else:
        y = np.linspace(0, -1.4, 400)
        x = .22 + .05*np.abs(np.sin(y*np.pi/.14))
        a.fill_betweenx(y, -x, x, color="w", lw=0)
        w = .24
    for s in (-1, 1):
        x0 = w if s > 0 else -1.5
        block(a, x0, 0, 1.5 - w, .13, MASK)
    bare(a)
    a.set(xlim=(-1.5, 1.5), ylim=(-1.6, .3))
    title(a, "abcd"[k], name)
save(fig, "ch03_etch")

pdk = process.load("surface_poly")
lay = Layout({"POLY0": [rect(8, 0, 40, 20)], "ANCHOR1": [rect(-28, 0, 9, 14)], "DIMPLE": [rect(24, 0, 3, 3)], "POLY1": [rect(-1, 0, 66, 20)]})
COL = {"substrate": "#D9DDE2", "nitride": "#2E8B6F", "poly0": GREY, "oxide1": "#F6E3B4", "poly1": BLUE}
fig, ax = plt.subplots(3, 1, figsize=(FULL, 3.0), constrained_layout=True, sharex=True)
stop = [1 + max(i for i, s in enumerate(pdk.steps) if getattr(s, "mask", None) == m) for m in ("ANCHOR1", "POLY1")]
for a, upto, name, letter in zip(ax, (*stop, None), ("oxide with an anchor window", "polysilicon, patterned", "released"), "abc"):
    sec = pdk.cross_section(lay, (-45, 0), (45, 0), upto=upto)
    block(a, -45, -1.2, 90, 1.2, COL["substrate"])
    for film, _, low, high in sec.films:
        a.fill_between(sec.x - 45, low, high, where=high > low + 1e-9, color=COL.get(film, SKY), lw=0)
    a.set(xlim=(-45, 45), ylim=(-1.2, 5.3), yticks=[0, 2, 4])
    a.tick_params(top=False, right=False, bottom=letter == "c")
    for s in ("top", "right", "bottom"):
        a.spines[s].set_visible(False)
    title(a, letter, name)
ax[1].set_ylabel(r"height [\textmu m]")
ax[2].set_xlabel(r"along the cut [\textmu m]")
ax[2].annotate("electrode", (8, .9), (8, 1.9), fontsize=7, ha="center", va="center", arrowprops={"arrowstyle": "-", "lw": .5, "shrinkA": 0})
ax[2].text(0, 3.9, "free plate", color="w", fontsize=7, ha="center", va="center")
ax[2].annotate("anchor", (-28, 2.1), (-41, 4.3), fontsize=7, arrowprops={"arrowstyle": "-", "lw": .5})
ax[2].annotate("dimple", (24, 1.35), (36, 1.0), fontsize=7, arrowprops={"arrowstyle": "-", "lw": .5})
ax[0].text(41, 1.5, "oxide", fontsize=7, ha="center", va="center")
save(fig, "ch03_surface")

d = devices.Accelerometer(pads=False)
fig, ax = plt.subplots(1, 2, figsize=(FULL, 3.7), constrained_layout=True, width_ratios=[1, 1.35])
h = masks(ax[0], d.layout, ["POLY0", "POLY1", "ANCHOR1"])
scale_bar(ax[0], -190, -262, 100, r"100\,\textmu m")
title(ax[0], "a")
masks(ax[1], d.layout, ["POLY0", "POLY1", "ANCHOR1"])
ax[1].set(xlim=(-5, 172), ylim=(128, 262))
for text, xy, to in (("folded spring", (80, 236), (105, 255)), ("anchor", (14, 247), (50, 259)), ("holes", (10, 180), (62, 219)),
                     ("moving finger", (100, 178), (105, 219)), ("fixed fingers", (137, 167), (150, 209))):
    ax[1].annotate(text, xy, to, fontsize=7, ha="center", arrowprops={"arrowstyle": "-", "lw": .6, "shrinkA": 0, "shrinkB": 0},
                   bbox={"fc": "w", "ec": "none", "pad": 1})
ax[1].text(19, 180, "plate", color="w", fontsize=7, ha="center", va="center", rotation=90)
title(ax[1], "b")
fig.legend(handles=h, loc="outside lower center", ncols=3, fontsize=8)
save(fig, "ch03_masks")
