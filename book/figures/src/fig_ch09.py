"""Chapter 9: piezoresistance and piezoelectric films."""
import matplotlib.patches as mp
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, arrow, bare, plt, save, title
from mems_sim.plates import Laminate

fig = plt.figure(figsize=(FULL, 2.5), constrained_layout=True)
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.1])
a = fig.add_subplot(gs[0], projection="polar")
p11, p12, p44 = 6.6, -1.1, 138.1
p = np.linspace(0, 2*np.pi, 721)
q = p + np.pi/4
f = 2*(np.sin(q)*np.cos(q))**2
pl, pt = p11 + (p12 + p44 - p11)*f, p12 - (p12 + p44 - p11)*f
for v, c in ((pl, BLUE), (pt, ORANGE)):
    a.plot(p, np.where(v > 0, v, np.nan), color=c)
    a.plot(p, np.where(v < 0, -v, np.nan), color=c, ls="--")
a.set_rlim(0, 80)
a.set_rticks([20, 40, 60])
a.set_rlabel_position(45)
a.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
a.set_xticklabels([r"$\langle110\rangle$", r"$\langle100\rangle$", "", "", "", "", "", ""])
a.grid(lw=.4)
a.set_title(r"(a) $10^{-11}$/Pa", loc="left")
b = fig.add_subplot(gs[1])
bare(b)
N, E_, S, W = (0, 1), (1, 0), (0, -1), (-1, 0)
for p0, p1, up in ((W, N, True), (N, E_, False), (E_, S, True), (S, W, False)):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    b.plot(*np.c_[p0, p0 + .28*d], color="k", lw=.9)
    b.plot(*np.c_[p0 + .72*d, p1], color="k", lw=.9)
    ang = np.degrees(np.arctan2(d[1], d[0]))
    c = p0 + d/2
    n = np.array([-d[1], d[0]])/np.hypot(*d)
    r = mp.Rectangle(c - .22*d - .09*n, .44*np.hypot(*d), .18, angle=ang, fc=BLUE if up else ORANGE, ec="none")
    b.add_patch(r)
    out = c*1.62
    b.text(*out, "$R(1+r)$" if up else "$R(1-r)$", ha="center", va="center", fontsize=8, color=BLUE if up else ORANGE)
for pt_ in (N, E_, S, W):
    b.plot(*pt_, "o", color="k", ms=3)
b.plot([0, 0], [1, 1.25], color="k", lw=.9)
b.text(0, 1.3, r"supply $V_\mathrm{s}$", ha="center", fontsize=8)
b.plot([0, 0], [-1, -1.2], color="k", lw=.9)
b.plot([-.14, .14], [-1.2, -1.2], color="k", lw=.9)
b.plot([-.08, .08], [-1.26, -1.26], color="k", lw=.9)
b.plot([-1, -.25], [0, 0], color="k", lw=.9)
b.plot([.25, 1], [0, 0], color="k", lw=.9)
b.text(0, 0, r"$rV_\mathrm{s}$", ha="center", va="center", fontsize=9)
b.set(xlim=(-1.5, 1.5), ylim=(-1.35, 1.5))
title(b, "b")
save(fig, "ch09_piezoresistance")

fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.1), constrained_layout=True)
a = ax[0]
x = np.linspace(-1, 1, 100)
for y0, c, off in ((.95, 0, 1), (0, .28, 1)):
    y = y0 + c*x**2
    a.fill_between(x, y, y + .25, color=GREY, lw=0)
    a.fill_between(x, y + .25, y + .34, color=GREEN, lw=0)
a.text(0, 1.38, "film, 0 V", ha="center", fontsize=8, color=GREEN)
a.text(0, .45, "$V$", ha="center", fontsize=8, color=GREEN)
arrow(a, (.95, .66), (.55, .47), GREEN)
arrow(a, (-.95, .66), (-.55, .47), GREEN)
a.text(0, -.2, "silicon", ha="center", fontsize=8, color=GREY)
bare(a, equal=False)
a.set(xlim=(-1.1, 1.1), ylim=(-.3, 1.6))
title(a, "a")
t = np.geomspace(.1, 20, 80)
k = [abs(Laminate([("Si", h), ("AlN", .5)]).curvature(1.)) for h in t]
k = np.array([float(np.max(np.abs(v))) for v in k])
ax[1].semilogx(t, k*1e6, color=BLUE)
m = k.argmax()
ax[1].plot(t[m], k[m]*1e6, "o", color=ORANGE, ms=4)
ax[1].set(xlabel=r"silicon [\textmu m]", ylabel=r"$\kappa/V$ [1/(m\,V)]", xlim=(.1, 20), ylim=(0, None))
ax[1].set_xticks([.1, 1, 10], ["0.1", "1", "10"])
title(ax[1], "b")
print("best silicon", t[m], k[m]*1e6)
r = np.linspace(0, 1, 200)
c = ax[2]
y = 1 - 2*r**2                          # (kappa_r + kappa_t)/2 of a clamped round plate
c.plot(r, y, color=BLUE)
c.fill_between(r, y, where=y > 0, color=BLUE, alpha=.25, lw=0)
c.fill_between(r, y, where=y < 0, color=ORANGE, alpha=.25, lw=0)
c.axhline(0, color=GREY, lw=.5)
c.axvline(1/np.sqrt(2), color=GREY, lw=.7, ls="--")
c.text(.69, .8, r"$r = a/\sqrt2$", ha="right", fontsize=8)
c.set(xlabel="$r/a$", ylabel="curvature / centre", xlim=(0, 1), ylim=(-1.1, 1.1))
title(c, "c")
save(fig, "ch09_piezofilm")
