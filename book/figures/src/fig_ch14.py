"""Chapter 14: influences, and wafers."""
import numpy as np
from bookstyle import BLUE, FULL, GREY, ORANGE, plt, save, title
from matplotlib.collections import PatchCollection
from mems_sim import devices, elements as el, masks, process, scatter, surrogate
from mems_sim.variation import Variation

pdk = process.load("surface_poly")
W, H = 100.0, 40.0
straight = el.plate(W, H, [(a*W/2, b*14) for a in (-1, 1) for b in (-1, 1)], 4, 20)
for a in (-1, 1):
    for b in (-1, 1):
        straight += el.beam((a*W/2, b*14), (a*(W/2 + 170), b*14), 2) + el.clamp(a*(W/2 + 170), b*14)
folded = devices.FoldedBeamResonator(plate=(W, H), length=175, pads=False)


def straight_f(p):
    film = p.film("poly1")
    m = straight.frame(film.thickness, film.material, film.stress, p.etch_of("POLY1").loss).modes(4)
    return m.frequency[m.along("y")]


def folded_f(p):
    m = folded.frame(p).modes(6)
    return m.frequency[m.along("x")]


def name(label):
    """Name of a tolerance in words."""
    for word, text in (("stress", "film stress"), ("width", "line width"), ("loss", "line width"), ("thickness", "thickness")):
        if word in label:
            return text
    return label


fig, ax = plt.subplots(2, 2, figsize=(FULL, 2.9), constrained_layout=True, width_ratios=[1.5, 1], sharex="col")
bins = np.linspace(.3, 1.5, 61)
for row, f, c, text in zip(ax, (straight_f, folded_f), (ORANGE, BLUE), ("straight beams", "folded springs")):
    v = scatter.monte_carlo(f, pdk, 1000)
    rel = np.where(v > 0, v, np.nan)/f(pdk)
    good = np.mean(np.abs(v/f(pdk) - 1) < .1)
    row[0].axvspan(.9, 1.1, color="#e4e4e4", lw=0, zorder=0)
    row[0].hist(rel, bins, color=c)
    row[0].margins(y=.22)
    row[0].text(.32, .96, rf"{text}: {100*good:.3g}\,\% good", transform=row[0].get_xaxis_transform(), fontsize=8, va="top")
    row[0].set(ylabel="devices", xlim=(.3, 1.5))
    items = scatter.influences(f, pdk)[:3]
    print(text, good, np.nanstd(rel), [(i.label, round(i.share, 3)) for i in items])
    row[1].barh(range(len(items)), [100*i.share for i in items], .6, color=c)
    for k, i in enumerate(items):
        row[1].text(100*i.share + 2, k, rf"{100*i.share:.0f}\,\%" if i.share > .01 else r"$<1\,$\%", va="center", fontsize=8)
    row[1].set_yticks(range(len(items)), [name(i.label) for i in items])
    row[1].tick_params(axis="y", length=0)
    row[1].invert_yaxis()
    row[1].set_xlim(0, 125)
ax[1, 0].set_xlabel("frequency / frequency as designed")
ax[1, 1].set_xlabel(r"influence [\% of the variance]")
title(ax[0, 0], "a")
title(ax[0, 1], "b")
save(fig, "ch14_influences")


def simulation(p):
    return {"frequency": folded_f(p)}


die = 3.0
mset = masks.MaskSet(pdk, die=(1e3*die, 1e3*die))
xy, _ = mset.sites()
var = Variation(pdk).screen(simulation)
model = surrogate.fit(simulation, var)
f = model(var.wafers(xy, mset.wafer/2 - mset.edge, lots=2, wafers=2, seed=6))["frequency"]
f = 100*(f/f.mean() - 1)
fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.0), constrained_layout=True)
for a, w, text in zip(ax, (f[0, 0], f[0, 1], f[1, 0]), ("lot 1, wafer 1", "lot 1, wafer 2", "lot 2, wafer 1")):
    col = PatchCollection([plt.Rectangle(q/1e3 - die/2, .92*die, .92*die) for q in xy], cmap="RdBu_r")
    col.set_array(w)
    col.set_clim(-8, 8)
    a.add_collection(col)
    a.add_patch(plt.Circle((0, 0), mset.wafer/2e3, fc="none", ec=GREY, lw=.8))
    a.set(xlim=(-51, 51), ylim=(-51, 51), aspect="equal")
    a.axis("off")
    a.set_title(text, fontsize=8)
fig.colorbar(col, ax=ax, label=r"frequency, deviation [\%]", aspect=14)
save(fig, "ch14_wafers")
print("wafer means", f.mean(-1), "range", f.min(), f.max())
