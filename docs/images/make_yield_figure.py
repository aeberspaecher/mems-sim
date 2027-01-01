"""Draws docs/images/yield.png: the accelerometer in production.

Run from the repository root: ``python docs/images/make_yield_figure.py``.
Limits and tolerances as in notebook 502 (yield of the accelerometer).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mems_sim import devices, masks, plot, process, surrogate, yields
from mems_sim.units import FF
from mems_sim.variation import Variable, Variation
from mems_sim.yields import Spec

plot.style()
pdk = process.load("surface_poly")
sensor = devices.Accelerometer(pads=False)
specs = [Spec("signal", 49.5, 55), Spec("resonance", 25, 28.5), Spec("noise", high=150), Spec("pull-in", low=6.7),
         Spec("offset", -12, 12)]


def simulation(p, finger_mismatch=0.0):
    rom = sensor.rom(p)
    return {"signal": (rom.capacitance("upper", 1.0) - rom.capacitance("lower", 1.0))/FF*1e3,
            "resonance": rom.frequency/1e3, "noise": rom.noise()*1e6, "pull-in": rom.pull_in(["upper", "lower"]),
            "offset": finger_mismatch/rom.equilibrium(1.0)}


var = Variation(pdk, extra=[Variable("finger mismatch", 0.006, shares={"chip": 1.0})]).screen(simulation)
model = surrogate.fit(simulation, var, runs=40)
m = masks.MaskSet(pdk, die=(3000, 3000))
xy, _ = m.sites()
d = var.wafers(xy, m.wafer/2 - m.edge, lots=30, wafers=25, seed=2)
result = model(d)
y = yields.estimate(result, specs)

fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), width_ratios=[1, 1.15])
share = y.good.mean(-1)
lot, w = np.unravel_index(np.abs(share - .8).argmin(), share.shape)
plot.wafer_map(axes[0, 0], xy, result["resonance"][lot, w], m.die, m.wafer/2, y.good[lot, w], label="resonance [kHz]")
axes[0, 0].set_title(f"One of 750 wafers, {100*y.good[lot, w].mean():.0f} % good")
ax = axes[0, 1]
ax.bar(np.arange(1, 31), 100*np.sort(y.lots)[::-1], .7, color=plot.BLUE)
ax.axhspan(100*y.low, 100*y.high, color=plot.GRID, zorder=0)
ax.set(xlabel="lot, sorted", ylabel="yield [%]", ylim=(0, 100), title=f"Yield {y}")
ax.grid(axis="x", visible=False)
ax = axes[1, 0]
order = sorted(specs, key=lambda s: -y.fails[s.name])
k = np.arange(5)[::-1]
ax.barh(k, [100*y.fails[s.name] for s in order], .6, color=plot.ORANGE)
for q, s in zip(k, order):
    ax.text(100*y.fails[s.name] + .1, q, f"{100*y.fails[s.name]:.1f} %", va="center", fontsize=10)
ax.set_yticks(k, [s.name for s in order])
ax.set(xlabel="chips that miss the limit [%]", title="What goes wrong")
ax.grid(axis="y", visible=False)
plot.gains(axes[1, 1], yields.what_if(model, specs, d))
axes[1, 1].set_title("What helps: one tolerance halved")
out = Path(__file__).with_name("yield.png")
fig.savefig(out, dpi=150)
print(out)
