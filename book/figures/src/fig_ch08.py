"""Chapter 8: pull-in, and the field of a comb."""
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, arrow, bare, block, plt, save, title
from mems_sim.electrostatics import CrossSection

fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.2), constrained_layout=True)
x = np.linspace(0, .9, 300)
a = ax[0]
a.plot(x, x, color="k", lw=1)
for v, c in ((.7, BLUE), (1, GREEN), (1.2, ORANGE)):
    a.plot(x, 4/27*v**2/(1 - x)**2, color=c, label=rf"{100*v:.0f}\,\%")
a.plot(1/3, 1/3, "o", color=GREEN, ms=4)
a.text(.1, .03, "spring", fontsize=8)
a.set(xlabel="$x/g$", ylabel="force $/kg$", xlim=(0, .9), ylim=(0, 1))
a.legend(loc="upper left", title="$V/V_\\mathrm{PI}$", title_fontsize=8)
title(a, "a")
v = np.sqrt(27/4*x*(1 - x)**2)
s = x <= 1/3
b = ax[1]
b.plot(v[s], x[s], color=BLUE)
b.plot(v[~s], x[~s], color=GREY, ls="--")
b.plot(1, 1/3, "o", color=ORANGE, ms=4)
b.text(.08, .62, "unstable", fontsize=8, color=GREY)
b.text(.35, .09, "stable", fontsize=8, color=BLUE)
b.set(xlabel=r"$V/V_\mathrm{PI}$", ylabel="$x/g$", xlim=(0, 1.15), ylim=(0, 1))
title(b, "b")
c = ax[2]
c.plot(v[s], np.sqrt(1 - 2*x[s]/(1 - x[s])), color=BLUE)
c.set(xlabel=r"$V/V_\mathrm{PI}$", ylabel="$f/f_0$", xlim=(0, 1.15), ylim=(0, 1.1))
title(c, "c")
save(fig, "ch08_pullin")

fig, ax = plt.subplots(1, 2, figsize=(FULL, 1.95), constrained_layout=True, width_ratios=[1, 1.5])
a = ax[0]
bare(a)
block(a, 0, -1, 2.2, 17)
block(a, 27, -1, 2.2, 17, ORANGE)
for k in range(4):
    block(a, 2.2, 4.4*k, 15, 1.2)
for k in range(3):
    block(a, 11, 4.4*k + 2.2, 16, 1.2, ORANGE)
arrow(a, (11, 15.6), (17.2, 15.6), style="<|-|>")
a.text(14.1, 16.4, r"$\ell$", ha="center")
a.annotate("gap $g$", (14, 6.1), (6, 7.6), fontsize=7, ha="center", va="center", arrowprops={"arrowstyle": "-", "lw": .5, "shrinkA": 0})
arrow(a, (19.5, 13.8), (25, 13.8), BLUE, 1.5)
a.text(22, 14.8, "$F$", color=BLUE, ha="center")
a.annotate("moving", (1.1, -2.6), color=BLUE, ha="center", fontsize=8)
a.annotate("fixed", (28, -2.6), color=ORANGE, ha="center", fontsize=8)
a.set(xlim=(-1.5, 31), ylim=(-3.5, 18.5))
title(a, "a")
b = ax[1]
# one period: half a moving finger, gap, fixed finger, gap, half a moving finger
w, g, t, z0 = 2., 2., 2., 2.
cell = CrossSection({"moving": [(0, z0, w/2, z0 + t), (1.5*w + 2*g, z0, 2*w + 2*g, z0 + t)],
                     "fixed": [(w/2 + g, z0, 1.5*w + g, z0 + t)]}, (0, 0, 2*w + 2*g, 10), h=.15)
X, Z, T, val = cell.grid(cell.potential(fixed=1.))
im = None
for shift in (0, 8):
    im = b.tricontourf(X + shift, Z, T, val, levels=np.linspace(0, 1, 21), cmap="Blues")
    b.tricontour(X + shift, Z, T, val, levels=np.linspace(.1, .9, 9), colors="w", linewidths=.5)
    for xs, c in (((shift, shift + 1), BLUE), ((shift + 3, shift + 5), ORANGE), ((shift + 7, shift + 8), BLUE)):
        block(b, xs[0], z0, xs[1] - xs[0], t, c)
b.axhline(0, color="k", lw=2)
b.set(xlim=(0, 16), ylim=(0, 7), xlabel=r"across the fingers [\textmu m]", ylabel=r"height [\textmu m]", aspect="equal")
fig.colorbar(im, ax=b, location="right", ticks=[0, .5, 1], aspect=14, label="potential")
title(b, "b")
save(fig, "ch08_comb")
print("comb cell C [fF/um]", cell.capacitance("moving", "fixed")*1e3, "plates", 2*8.854e-3*t/g)
