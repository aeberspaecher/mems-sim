"""Draws docs/images/gyro.png: gyroscope with names, quadrature against leg lengths and measured sensors.

Run from the repository root: ``python docs/images/make_gyro_figure.py``.
Numbers as in notebooks 530 (decoupled gyroscope) and 531 (quadrature error).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mems_sim import devices, plot, process

plot.style()
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), width_ratios=[1.15, 1, 1])
pdk = process.load("soi").changed(film="device", thickness=35.0)

# ------------------------------------------------------------ masks
ax, lay = axes[0], devices.Gyroscope().layout
plot.layout(ax, lay, layers=["TRENCH", "DEVICE", "METAL"], contacts=False)
ax.legend(handles=ax.get_legend().legend_handles, loc="upper center", bbox_to_anchor=(.5, -.03), ncols=3, fontsize=8)
ax.set_title("Decoupled gyroscope, masks")
for name, x, y in (("Proof mass", 0, 0), ("Drive\nplate", 765, 0), ("Drive\nplate", -765, 0),
                   ("Sense plate", 0, 765), ("Sense plate", 0, -765), ("Anchor", 850, 900)):
    plot.tag(ax, name, x, y)

# ------------------------------------------------------------ legs of the folded springs
ax, posts = axes[1], np.array([0., 7., 14., 21., 28., 35.])


def sensitivity(post, **fem):
    """Quadrature per nanometre of error in the outer beam [°/s]."""
    d = devices.Gyroscope(post=post, hairpin=150 + post/2, errors={16: -.1})
    return d.sensor(pdk, model=d.fem(pdk, **fem) if fem else None).quadrature/100


ax.plot(28 - posts, [sensitivity(p) for p in posts], "o-", color=plot.BLUE, label="beam model")
ax.plot([28, 0], [sensitivity(p, h=50) for p in (0., 28.)], "D", color=plot.ORANGE, ms=9, label="finite elements")
ax.axhline(438/400, color=plot.INK, ls=":", lw=1)
ax.text(28, 438/400 - .1, "METU, worst spring", fontsize=9, ha="right", va="top")
ax.axhline(0, color=plot.GREY, lw=.8)
ax.set(xlabel="outer minus inner leg of the folded spring [µm]", ylabel="quadrature [°/s per nm of width error]",
       title="Equal legs forgive errors of the width")
ax.legend(loc="upper left")

# ------------------------------------------------------------ L springs, 24 sensors
ax, f = axes[2], np.linspace(1, 15, 50)
lean = .224*np.sqrt(8/2)*.003                            # slope per leg from notebook 531 (quadrature error)
ax.plot(f, np.degrees(np.pi*f*1e3*lean), color=plot.BLUE, label="model, widths scatter by 0.3 %")
ax.axhline(1210, color=plot.ORANGE, label="24 measured sensors")
ax.set(xlabel="frequency [kHz], not published", ylabel="quadrature, root mean square [°/s]", ylim=(0, None),
       title="Another sensor, on L springs")
ax.legend(loc="upper left")
fig.savefig(Path(__file__).parent / "gyro.png", dpi=110)
