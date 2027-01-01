"""Chapter 7: buckling, a bistable beam, stiction."""
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, anchor, arrow, bare, plt, save, title
from mems_sim import devices, process

fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.1), constrained_layout=True)
q = np.linspace(-1, 2, 400)
ax[0].plot(q, np.sqrt(1 + q), color=BLUE)
ax[0].axvline(0, color=GREY, lw=.5)
ax[0].set(xlabel=r"$\sigma/\sigma_\mathrm{c}$", ylabel="$f/f_0$", xlim=(-1.3, 2), ylim=(0, 1.8))
title(ax[0], "a")
p = np.linspace(1, 2, 300)
for s in (1, -1):
    ax[1].plot(p, s*2/np.sqrt(3)*np.sqrt(p - 1), color=BLUE)
ax[1].plot([0, 1], [0, 0], color=BLUE)
ax[1].plot([1, 2], [0, 0], color=GREY, ls="--", lw=.8)
ax[1].text(1.5, .08, "unstable", color=GREY, fontsize=7, ha="center")
ax[1].set(xlabel=r"$|\sigma|/\sigma_\mathrm{c}$", ylabel="$u_0/h$", xlim=(0, 2))
title(ax[1], "b")
pdk = process.load("soi").changed(film="device", thickness=490.)
way = np.r_[1, 3, 6, 8, 10, 13, np.arange(20, 101, 10), 106, 110, 113, 115, 116, 117, 118, 119, 121]
_, path = devices.BistableBeam().push(pdk, way)
f = np.r_[0, path.factor/1e3]
w = np.r_[0, way]
ax[2].plot(w, f, color=BLUE)
ax[2].axhline(0, color=GREY, lw=.5)
rest = np.interp(0, f[w > 109], w[w > 109])
ax[2].plot([0, rest], [0, 0], "o", color=ORANGE, ms=4, clip_on=False, zorder=5)
ax[2].set(xlabel=r"way of the middle [\textmu m]", ylabel="force [mN]", xlim=(0, 125), ylim=(-3, 6))
title(ax[2], "c")
save(fig, "ch07_buckling")
print("bistable", f.max(), f.min(), rest)

fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.1), constrained_layout=True, width_ratios=[1.1, 1])
a = ax[0]
s = np.linspace(0, 1, 100)
a.plot(np.r_[s*.62, 1], np.r_[.5*(1 - 3*s**2 + 2*s**3) + .03, .03], color=BLUE, lw=3)
a.plot([-.1, 1.1], [0, 0], color=GREY, lw=1)
anchor(a, -.1, 0, .1, .62)
arrow(a, (0, -.1), (.62, -.1), style="<|-|>")
a.text(.31, -.2, "$s$", ha="center")
arrow(a, (.07, .0), (.07, .5), style="<|-|>")
a.text(.09, .2, "$g$")
a.text(.81, .12, "stuck", ha="center", fontsize=8, color=ORANGE)
a.plot([.62, 1], [.0, .0], color=ORANGE, lw=2)
bare(a, equal=False)
a.set(xlim=(-.12, 1.12), ylim=(-.25, .9))
title(a, "a")
t = np.geomspace(.5, 20, 50)
for g, c in ((.1, ORANGE), (.01, BLUE), (.001, GREEN)):       # J/m2 is 1e0 MPa um
    ax[1].loglog(t, (3/8*160e3*t**3*4/g)**.25, color=c, label=rf"{1e3*g:g}\,mJ/m$^2$")
ax[1].plot(2, (3/8*160e3*8*4/.1)**.25, "o", color=ORANGE, ms=4)
ax[1].set(xlabel=r"thickness [\textmu m]", ylabel=r"longest cantilever [\textmu m]", xlim=(.5, 20), ylim=(15, 2000))
ax[1].set_xticks([1, 10], ["1", "10"])
ax[1].set_yticks([100, 1000], ["100", "1000"])
ax[1].legend(loc="upper left")
title(ax[1], "b")
save(fig, "ch07_stiction")
