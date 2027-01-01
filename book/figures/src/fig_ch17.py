"""Chapter 17: the pressure sensor."""
import numpy as np
from bookstyle import BLUE, FULL, GREY, masks, plt, save, scale_bar, title
from mems_sim import devices, process

pdk = process.load("piezo_soi").changed(film="device", thickness=20.0, tol_thickness=0.5)
s = devices.PressureSensor()
fig = plt.figure(figsize=(FULL, 2.9), constrained_layout=True)
gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1])
a = fig.add_subplot(gs[:, 0])
print({k: len(v) for k, v in s.layout.layers.items()}, list(s.layout.contacts))
h = masks(a, s.layout, [k for k in ("TRENCH", "PADMETAL", "LEAD", "RESISTOR") if k in s.layout.layers], names={"TRENCH": "membrane"}, pale=("TRENCH",))
for p in s.layout.layers["TRENCH"]:
    p = np.asarray(p)
    a.plot(*np.r_[p, p[:1]].T, color=GREY, lw=.6)
x0, y0, x1, y1 = s.layout.bbox
scale_bar(a, -250, y0 - 60, 500, r"500\,\textmu m")
a.legend(handles=h, loc="lower right", bbox_to_anchor=(1.02, -.16), ncols=4, fontsize=7)
for name, (x, y) in s.layout.contacts.items():
    a.annotate(name.replace("\n", " "), (x, y), (0, 7 if y > 0 else -13), textcoords="offset points", ha="center", fontsize=7)
title(a, "a")
plate = s.plate(pdk, h=20)
w = plate.static(pressure=.1)
x = np.linspace(.5, 200, 120)
b = fig.add_subplot(gs[0, 1])
b.axvspan(s.inset, s.inset + s.strip, color="#e4e4e4", lw=0)
b.plot(x, plate.stress(w, np.c_[x - s.side/2, 0*x])[:, 0], color=BLUE)
b.axhline(0, color=GREY, lw=.5)
b.text(s.inset + s.strip/2, -22, "resistor", fontsize=7, ha="center")
b.set(xlabel=r"distance from the edge [\textmu m]", ylabel=r"$\sigma_x$ [MPa]", xlim=(0, 200), ylim=(-30, 90))
title(b, "b")
c = fig.add_subplot(gs[1, 1])
p = np.linspace(0, 2, 9)
out = [1e3*s.output(pdk, .1*q) for q in p]
c.plot(p, out, color=BLUE)
c.set(xlabel="pressure [bar]", ylabel="output [mV/V]", xlim=(0, 2), ylim=(0, None))
title(c, "c")
print("mV/V/bar", out[4], s.inset, s.strip)
save(fig, "ch17_pressure")
