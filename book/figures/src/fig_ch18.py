"""Chapter 18: gyroscope and quadrature."""
from dataclasses import replace

import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, masks, plt, save, scale_bar, title
from mems_sim import devices, gyro, plot, process

pdk = process.load("soi").changed(film="device", thickness=35.0)
device = devices.Gyroscope()
model = device.fem(pdk, h=50)
modes = model.modes(2)
fast = device.sensor(pdk)
fig = plt.figure(figsize=(FULL, 4.6))
a = fig.add_axes([0, .4, .56, .57])
h = masks(a, device.layout, ["DEVICE", "METAL"])
for p, q in (("proof mass", (0, 0)), ("drive\nplate", (765, 0)), ("drive\nplate", (-765, 0)), ("sense plate", (0, 765)), ("sense plate", (0, -765))):
    a.text(*q, p, color="w", fontsize=7.5, ha="center", va="center")
x0, y0, x1, y1 = device.layout.bbox
scale_bar(a, x0, y0 - 50, 500, r"500\,\textmu m")
a.legend(handles=h, loc="upper right", bbox_to_anchor=(1, .02), ncols=2, fontsize=7)
title(a, "a")
for k, name in enumerate(("drive mode", "sense mode")):
    c = fig.add_axes([.56, .69 - .33*k, .44, .29], projection="3d")
    u = modes.shape[k]
    size = np.linalg.norm(u, axis=1)
    plot.mesh3d(c, model.mesh, size/size.max(), u, scale=130/size.max(), colorbar=False, cmap=plt.cm.Blues, view=(60, -70), zoom=1.1)
    for q in c.collections:
        q.set_rasterized(True)
    fig.text(.57, .955 - .33*k, ("(b) " if k == 0 else "") + rf"{name}, {modes.frequency[k]/1e3:.1f}\,kHz", fontsize=9)
d = fig.add_axes([.1, .09, .36, .22])
C = device.electrodes(pdk)
both = C["top"] + C["bottom"]
tuned = [fast.softened(both.softening(gyro.matching_voltage(fast, both, s))) for s in (1200, 800, 500, 300, 200, 100)]
b = np.linspace(40, 700, 100)
d.plot(b, 1e6*fast.coupling*3.5*np.radians(1)/(2*np.pi*b/.54), color=GREY, lw=.9, ls="--", label="by hand")
d.plot([q.bandwidth() for q in tuned], [q.scale_factor()*1e6 for q in tuned], "o", color=BLUE, ms=4, label="model")
d.set(xlabel="bandwidth [Hz]", ylabel=r"pm per $^\circ$/s", xlim=(0, 700), ylim=(0, 75))
d.legend(loc="upper right")
title(d, "c")
e = fig.add_axes([.6, .09, .36, .22])
f = np.linspace(0, 700, 400)
for s, col in ((500, BLUE), (200, ORANGE)):
    q = fast.softened(both.softening(gyro.matching_voltage(fast, both, s)))
    e.plot(f, q.scale_factor(f)*1e6, color=col, label=rf"{s}\,Hz apart")
    e.plot(q.bandwidth(), q.scale_factor(q.bandwidth())*1e6, "o", color=col, ms=4)
e.set(xlabel="frequency of the rate [Hz]", ylabel=r"pm per $^\circ$/s", xlim=(0, 700), ylim=(0, 200))
e.legend(loc="upper center", bbox_to_anchor=(.45, 1))
title(e, "d")
save(fig, "ch18_gyro")
plt.close(fig)
del model, modes

fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.2), constrained_layout=True, width_ratios=[1, 1.35, 1.1])
t = np.linspace(0, 2, 300)
a = ax[0]
a.plot(t, np.sin(2*np.pi*t), color=GREY)
a.plot(t, .6*np.cos(2*np.pi*t) - 2.1, color=BLUE)
a.plot(t, .6*np.sin(2*np.pi*t) - 3.9, color=ORANGE)
for y, s, c in ((1.15, "drive motion", GREY), (-1.35, "Coriolis force", BLUE), (-3.15, "quadrature", ORANGE)):
    a.text(2, y + .07, s, color=c, fontsize=7, ha="right")
a.set(xlabel="periods", yticks=[], xlim=(0, 2), ylim=(-4.8, 1.8))
title(a, "a")
live = replace(tuned[2], quadrature=300.0, sense_quality=40.0)
time = np.arange(0, .030, 1/live.drive_frequency/24)
x, y = live.simulate(time, lambda s: 100.0*(s > .015))
r, quad = live.demodulate(time, y, periods=30)
ms = 1e3*time
mid = (ms > 1) & (ms < 29)
b = ax[1]
b.plot(ms, 100.*(ms > 15), color=GREY, lw=.9, ls="--")
b.plot(ms[mid], r[mid], color=BLUE)
b.plot(ms[mid], quad[mid], color=ORANGE)
b.text(2, 255, "with displacement: quadrature", color=ORANGE, fontsize=7)
b.text(2, -25, "with velocity: rate", color=BLUE, fontsize=7)
b.set(xlabel="time [ms]", ylabel=r"$^\circ$/s", xlim=(0, 30), ylim=(-40, 340))
title(b, "b")
posts = np.array([0, 7, 14, 21, 28, 35])
found = []
for p in posts:
    g = devices.Gyroscope(post=float(p), hairpin=150 + .5*float(p))
    n = g.sensor(pdk)
    at = {"drive_frequency": n.drive_frequency, "sense_frequency": n.sense_frequency}
    first = [k for k, _ in g.springs].index("drive spring")
    found.append([replace(g, errors={first + i: -.01}).sensor(pdk, **at).quadrature/10 for i in range(2)])
found = np.abs(found)
print("quadrature per nm", found)
c = ax[2]
c.plot(28 - posts, found[:, 0], "o-", color=BLUE, ms=3.5, label="one leg")
c.plot(28 - posts, found[:, 1], "o-", color=GREEN, ms=3.5, label="other leg")
c.axvline(0, color=GREY, lw=.6, ls="--")
c.set(xlabel=r"difference of the legs [\textmu m]", ylabel=r"quadrature [$^\circ$/s]", ylim=(0, None))
c.legend(loc="upper left")
title(c, "c")
save(fig, "ch18_quadrature")
