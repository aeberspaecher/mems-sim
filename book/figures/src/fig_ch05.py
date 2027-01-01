"""Chapter 5: a square membrane, and large deflection."""
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, plt, save, title
from mems_sim import devices, process
from mems_sim.plates import Laminate, Plate
from mems_sim.layout import rect

pdk = process.load("piezo_soi").changed(film="device", thickness=20.0)
plate = devices.PressureSensor().plate(pdk)
w = plate.static(pressure=.1)
n = 61
v = np.linspace(-499.5, 499.5, n)
X, Y = np.meshgrid(v, v)
xy = np.c_[X.ravel(), Y.ravel()]
W = np.abs(plate.at(w, xy)[0][:, 0]).reshape(n, n)
S = plate.stress(w, xy)[:, 0].reshape(n, n)
fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.3), constrained_layout=True, width_ratios=[1, 1, 1.1])
ext = [-.5, .5, -.5, .5]
for a, Z, cmap, lim, label, letter, name in ((ax[0], W, "Blues", (0, W.max()), r"\textmu m", "a", "deflection"),
                                             (ax[1], S, "RdBu_r", (-80, 80), "MPa", "b", r"stress $\sigma_x$")):
    im = a.imshow(Z, extent=ext, origin="lower", cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="bilinear")
    cb = fig.colorbar(im, ax=a, location="bottom", aspect=18, pad=.03)
    cb.set_label(label, labelpad=1)
    a.set(xticks=[], yticks=[])
    title(a, letter, name)
c = ax[2]
m = n//2
c.plot(v/1e3, W[m]/W.max(), color=BLUE, label="deflection")
c.plot(v/1e3, S[m]/S.max(), color=ORANGE, label="stress")
c.axhline(0, color=GREY, lw=.5)
c.set(xlabel="$x$ [mm]", ylabel="relative to the maximum", xlim=(-.5, .5), ylim=(-.75, 1.1))
c.legend(loc="lower center", fontsize=7, bbox_to_anchor=(.5, .32))
title(c, "c")
save(fig, "ch05_plate")
print("deflection", W.max(), "edge", S.max(), "centre", S[m, m])

fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.4), constrained_layout=True)
u = np.linspace(0, 2.5, 200)
a = ax[0]
a.plot(u, u, color=GREY, ls="--", label="linear")
a.plot(u, u + .75*u**3, color=BLUE, label="with stretching")
a.plot([1/np.sqrt(.75)], [2/np.sqrt(.75)], "o", color=ORANGE, ms=4)
a.annotate("twice the linear force", (1.155, 2.31), (-6, 8), textcoords="offset points", ha="right", fontsize=7)
a.set(xlabel="deflection / thickness", ylabel="$F/(kh)$", xlim=(0, 2.5), ylim=(0, 10))
a.legend(loc="upper left")
title(a, "a", "clamped beam")
b = ax[1]
t, side, E, nu = 2., 400., 160e3, .22
P = Plate([rect(0, 0, side, side)], Laminate([("polySi", t)]), h=20.)
load = np.geomspace(3, 3000, 13)*E*t**4/side**4
state, got = None, []
for p in load:
    state, _ = P.large(pressure=p, prestress=False, start=state)
    got.append(np.abs(P.at(state, [(0, 0)])[0][0, 0])/t)
x = load*side**4/(E*t**4)
y = np.geomspace(1, 5000, 100)
b.loglog(y, .00126*12*(1 - nu**2)*y, color=GREY, ls="--", label="linear")
b.loglog(y, .318*y**(1/3), color=GREEN, ls=":", label="balloon")
b.loglog(x, got, "o-", color=BLUE, ms=3, label="numerical")
b.set(xlabel="$pa^4/(Et^4)$", ylabel="deflection / thickness", xlim=(2, 5000), ylim=(.03, 12))
b.legend(loc="upper left")
title(b, "b", "clamped square plate")
save(fig, "ch05_large")
