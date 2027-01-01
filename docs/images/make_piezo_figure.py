"""Draws docs/images/piezo.png: the pressure sensor and the piezoelectric mirror.

Run from the repository root: ``python docs/images/make_piezo_figure.py``.
Numbers as in notebooks 510 (piezoresistive pressure sensor) and 520
(piezoelectric mirror).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mems_sim import devices, materials, plot, process

plot.style()
base = process.load("piezo_soi")
fig = plt.figure(figsize=(15, 9))

# ------------------------------------------------------------ pressure sensor
sensor, pdk = devices.PressureSensor(), base.changed(film="device", thickness=20.0)
ax = fig.add_subplot(2, 3, 1)
plot.layout(ax, sensor.layout, legend=False)
ax.set_title("Pressure sensor: masks")
plate = sensor.plate(pdk)
s = plate.stress(plate.static(pressure=.1), plate.xy)
ax = fig.add_subplot(2, 3, 2)
plot.plate(ax, plate, s[:, 0] - s[:, 1], label="MPa")
for r in sensor.resistors():
    for p in r.pieces:
        ax.plot(*np.asarray(p).T, color=plot.INK, lw=3)
ax.set_title("Stress along x minus y at 1 bar; black: resistors")
ax = fig.add_subplot(2, 3, 3)
bar = np.linspace(0, 2, 5)
for t, c in ((15, plot.AQUA), (20, plot.BLUE), (30, plot.ORANGE)):
    q = base.changed(film="device", thickness=float(t))
    ax.plot(bar, [5e3*sensor.output(q, .1*b) for b in bar], "o-", color=c, label=f"membrane {t} µm")
ax.set(xlabel="pressure [bar]", ylabel="output [mV] at 5 V", title="Bridge")
ax.legend()

# --------------------------------------------------------------------- mirror
pdk = (base.changed(film="device", thickness=18.5)
       .changed(film="aln", thickness=.6, material=materials.get("AlN").with_d31(-2e-6))
       .changed(film="metal", thickness=.5, stress=0.).changed(mask="SOI", loss=1.5))
ax = fig.add_subplot(2, 3, 4)
plot.layout(ax, devices.PiezoMirror().layout, legend=False)
ax.set_title("Piezoelectric mirror: masks")
for name in ax.texts:
    name.set(fontsize=7.5, clip_on=False)
model = devices.PiezoMirror(steps=50.0).piezo(pdk, h=300)
u = model.solve_coupled({"silicon": 0., "A1": 1., "A2": 0., "A3": -1., "A4": 0.}).u[:len(model.mesh.points)]
ax = fig.add_subplot(2, 3, 5, projection="3d")
plot.mesh3d(ax, model.mesh, u[:, 2]*1e3, u, scale=4000, label="nm", view=(40, -60), zoom=1.0)
ax.set_title("±1 V on two actuators, three-dimensional")
ax = fig.add_subplot(2, 3, 6)
m = devices.PiezoMirror(spring=(10.0, 7.5))
F = m.frame(pdk)
o = F.modes(12)
n = m.mode_numbers(o, F)
ours = o.frequency[[n["piston"][0], n["about y"][0], n["about x"][0], n["about y"][1], n["about x"][1]]]
theirs = np.array([7491, 12140, 13738, 18261, 20043])
k = np.arange(5)
ax.bar(k - .2, theirs/1e3, .36, color=plot.INK, label="published simulation")
ax.bar(k + .2, ours/1e3, .36, color=plot.BLUE, label="mems-sim")
for i in k:
    ax.text(i, max(ours[i], theirs[i])/1e3 + .3, f"{100*(ours[i]/theirs[i] - 1):+.1f} %", ha="center", fontsize=10)
ax.set_xticks(k, ["piston", "tilt y", "tilt x", "act. y", "act. x"])
ax.set(ylabel="frequency [kHz]", ylim=(0, 26), title="Design 2, predicted after a fit to design 1")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", fontsize=10)
fig.savefig(Path(__file__).with_name("piezo.png"), dpi=110)
