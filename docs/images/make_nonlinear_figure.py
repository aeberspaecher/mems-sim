"""Draws docs/images/nonlinear.png: snap-through, a switch that lands on its contact, a design against the line width.

Run from the repository root: ``python docs/images/make_nonlinear_figure.py`` (one minute).
Numbers as in notebooks 410 (design against line width), 540 (bistable beam) and 541 (electrostatic switch).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mems_sim import devices, plot, process, recipe

plot.style()
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

# ------------------------------------------------------------ bistable beam
ax, pdk, beam = axes[0], process.load("soi").changed(film="device", thickness=490.0), devices.BistableBeam()
way = np.r_[1, 3, 6, 8, 10, 13, np.arange(20, 101, 10), 106, 110, 113, 115, 117, 119]
_, path = beam.push(pdk, way)
top, hold = beam.forces(pdk)
ax.plot(np.r_[0, way], np.r_[0, path.factor/1e3], "o-", color=plot.BLUE, ms=5, label="finite elements")
ax.plot([.16*60, 1.92*60], [top/1e3, -hold/1e3], "D", color=plot.ORANGE, ms=8, label="formulas of Qiu et al. 2004")
ax.axhline(0, color=plot.GREY, lw=.8)
ax.set(xlabel="way of the middle [µm]", ylabel="force [mN]", title="A curved beam snaps through and stays")
ax.legend(fontsize=9, loc="upper right")

# ------------------------------------------------------------ switch
ax, switch = axes[1], devices.Switch()
_, _, path = switch.close(process.load("surface_poly"))
V, x = path.voltage, path.x[0] - path.x
touch = np.array([len(s.touching) > 0 for s in path.states])
k = int(touch.argmax())
ax.plot(V, x, color=plot.GREY, lw=1)
ax.plot(V[~touch], x[~touch], "o", color=plot.BLUE, label="free")
ax.plot(V[touch], x[touch], "o", color=plot.ORANGE, label="on the contact")
ax.text(V[:k].max() + 1.5, .42, f"closes at {V[:k].max():.0f} V", va="center", fontsize=9)
ax.text(V[k:].max() + 1.5, x[k + V[k:].argmax()], f"collapses\nat {V[k:].max():.0f} V", va="center", fontsize=9)
ax.set(xlabel="voltage [V]", ylabel="mean displacement [µm]", title="A switch: pull-in, landing, second pull-in", xlim=(15, 97))
ax.invert_yaxis()
ax.legend(fontsize=9, loc="lower left")

# ------------------------------------------------------------ line width
ax, family = axes[2], recipe.load("compensated_resonator")
pdk, d = family.pdk, np.linspace(-.3, .3, 7)
loss = pdk.etch_of("POLY1").loss
for name, c, v in (("smallest area, 0.04 mm²", plot.GREY, dict(cells=7, hole=4.0, wall=2.1, L=291, w=3.7)),
                   ("smallest scatter, 0.38 mm²", plot.BLUE, dict(cells=21, hole=12.9, wall=2.2, L=341, w=8.7))):
    r, f = family.changed(**v), []
    for q in d:
        m = r.frame(pdk.changed(mask="POLY1", loss=loss + q), n=2).modes(6)
        f.append(m.frequency[m.along("x")])
    ax.plot(d, 100*(np.array(f)/f[3] - 1), "o-", color=c, label=name)
    print(name, f[3])
ax.axvspan(-.15, .15, color="#dddddd", zorder=0, label="process, 3σ")
ax.set(xlabel="lines narrower by [µm]", ylabel="change of the frequency [%]", title="A resonator that forgives the line width")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(Path(__file__).with_name("nonlinear.png"), dpi=110)
