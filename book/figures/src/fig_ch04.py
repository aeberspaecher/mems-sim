"""Chapter 4: beams, and suspensions of a plate."""
import numpy as np
from bookstyle import BLUE, FULL, GREY, ORANGE, YELLOW, anchor, arrow, bare, block, plt, save, title
from mems_sim import elements as el

fig, ax = plt.subplots(2, 3, figsize=(FULL, 2.5), constrained_layout=True, height_ratios=[1.5, 1])
s = np.linspace(0, 1, 100)
shape = ((3*s**2 - s**3)/2, 3*s**2 - 2*s**3, np.where(s < .5, 3*(2*s)**2 - 2*(2*s)**3, 3*(2 - 2*s)**2 - 2*(2 - 2*s)**3))
moment = (1 - s, .5 - s, np.where(s < .5, .5 - 2*s, 2*s - 1.5))
names, ks = ("cantilever", "guided", "clamped"), (r"$k = 3EI/L^3$", r"$k = 12EI/L^3$", r"$k = 192EI/L^3$")
for k in range(3):
    a = ax[0, k]
    bare(a, equal=False)
    a.plot(s, 0*s, color=GREY, lw=.7, ls="--")
    a.plot(s, .5*shape[k], color=BLUE, lw=2.2, solid_capstyle="butt")
    anchor(a, -.09, -.22, .09, .44)
    if k == 1:
        block(a, 1, .28, .1, .44, BLUE, .5)
    if k == 2:
        anchor(a, 1, -.22, .09, .44)
    x = (1, 1.05, .5)[k]
    arrow(a, (x, .78 if k == 1 else .56), (x, 1.05), ORANGE, 1.4)
    a.text(x - .05, .9, "$F$", color=ORANGE, ha="right", va="center")
    a.text(.02, 1.0, ks[k], fontsize=8, va="center", ha="left") if k < 2 else a.text(.58, 1.0, ks[k], fontsize=8, va="center")
    a.set(xlim=(-.12, 1.15), ylim=(-.3, 1.1))
    title(a, "abc"[k], names[k])
    b = ax[1, k]
    b.fill_between(s, moment[k], color=ORANGE, alpha=.35, lw=0)
    b.plot(s, moment[k], color=ORANGE)
    b.axhline(0, color=GREY, lw=.5)
    b.set(xlim=(-.12, 1.15), ylim=(-.65, 1.1), xticks=[0, 1], xlabel="$x/L$")
    b.xaxis.labelpad = -8
ax[1, 0].set_ylabel("$M/FL$")
ax[1, 2].set_yticks([-.5, 0, .5, 1], ["", "", "", ""])
ax[1, 2].text(.5, .62, "$M/(FL/4)$", fontsize=8, ha="center")
ax[1, 2].set_ylim(-.65, 1.1)
save(fig, "ch04_beams")

# suspensions: shapes by hand (cubic beams), stiffness against stress from the beam model
S = 3*s**2 - 2*s**3
fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.35), constrained_layout=True, width_ratios=[1.35, 1, 1.15])


def outline(a, x, y, w, h):
    """Dashed outline of a body at rest."""
    a.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec=GREY, lw=.7, ls="--"))


a, b = ax[:2]
u = 14
for sx in (-1, 1):
    for sy in (-1, 1):
        a.plot(sx*(25 + 75*s), sy*14 + 0*s, color=GREY, lw=.7, ls="--")
        a.plot(sx*(25 + 75*s), sy*14 + u*(1 - S), color=BLUE, lw=1.6)
        block(a, sx*104 - 5, sy*14 - 5, 10, 10, YELLOW)
block(a, -25, -20 + u, 50, 40)
outline(a, -25, -20, 50, 40)
L = 75
for sy in (-1, 1):
    for sx in (-1, 1):
        # inner beam from the anchor to the truss, outer beam back to the plate
        b.plot([sx*12]*2, [sy*26, sy*(26 + L)], color=GREY, lw=.7, ls="--")
        b.plot([sx*38]*2, [sy*26, sy*(26 + L)], color=GREY, lw=.7, ls="--")
        b.plot(sx*12 + u*.5*S, sy*(26 + L*s), color=BLUE, lw=1.6)
        b.plot(sx*38 + u - u*.5*S, sy*(26 + L*s), color=BLUE, lw=1.6)
        b.plot([sx*38 + u]*2, [sy*12, sy*26], color=BLUE, lw=4, solid_capstyle="butt")
        block(b, sx*12 - 5, sy*24 - 5, 10, 10, YELLOW)
    block(b, -42 + u*.5, sy*(26 + L) - 3, 84, 6)
block(b, -52 + u, -13, 104, 26)
outline(b, -52, -13, 104, 26)
for a in ax[:2]:
    bare(a)
title(ax[0], "a", "straight")
title(ax[1], "b", "folded")
# anchors in the way of the plate are between its arms: the plate moves sideways only
W, Lb = 60., 150.
straight = el.plate(W, 40, [(a*W/2, b*14) for a in (-1, 1) for b in (-1, 1)])
for a in (-1, 1):
    for b in (-1, 1):
        straight += el.beam((a*W/2, b*14), (a*(W/2 + Lb), b*14), 2) + el.clamp(a*(W/2 + Lb), b*14)
folded = el.plate(W, 40, [(a*25., b*20) for a in (-1, 1) for b in (-1, 1)])
for a in (-1, 1):
    for b in (-1, 1):
        folded += el.beam((a*25., b*20), (a*25., b*(20 + Lb)), 2) + el.beam((a*25., b*(20 + Lb)), (a*13., b*(20 + Lb)), 8)
        folded += el.beam((a*13., b*(20 + Lb)), (a*13., b*20), 2) + el.clamp(a*13., b*20)
sig = np.linspace(-40, 40, 17)
c = ax[2]
for e, axis, col, name in ((straight, "y", ORANGE, "straight"), (folded, "x", BLUE, "folded")):
    k = np.array([e.frame(2.0, "polySi", q).stiffness(axis) for q in sig])
    c.plot(sig, k/k[8], color=col, label=name)
c.axhline(0, color=GREY, lw=.5)
c.set(xlabel="film stress [MPa]", ylabel="stiffness / without stress", xlim=(-40, 40))
c.legend(loc="upper left")
title(c, "c")
save(fig, "ch04_springs")
