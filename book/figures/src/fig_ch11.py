"""Chapter 11: circuits."""
import numpy as np
from bookstyle import BLUE, FULL, GREY, bare, plt, save, title
from mems_sim import devices, process


def wire(a, *p, color="k"):
    a.plot(*np.array(p, float).T, color=color, lw=.9, solid_joinstyle="round")


def dot(a, x, y):
    a.plot(x, y, "o", color="k", ms=2.5)


def cap(a, x, y, color="k", across=True):
    """Capacitor; `across`: the wire runs along y."""
    for s in (-.1, .1):
        a.plot(*((x - .3, x + .3), (y + s, y + s)) if across else ((x + s, x + s), (y - .3, y + .3)), color=color, lw=1.6)


def ground(a, x, y):
    for k, w in enumerate((.28, .18, .08)):
        a.plot([x - w, x + w], [y - .09*k]*2, color="k", lw=.9)


fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.15), constrained_layout=True, width_ratios=[1, 1.15, 1.1])
a = ax[0]
bare(a)
wire(a, (0, 4), (2.2, 4), (2.2, 3.7))
wire(a, (.8, 4), (.8, 2.1))
cap(a, .8, 2.0)
wire(a, (.8, 1.9), (.8, 0))
q = np.linspace(0, 4*np.pi, 200)
a.plot(2.2 + .16*np.abs(np.sin(q/1)), 3.7 - q/(4*np.pi)*.9, color=BLUE, lw=1.1)
wire(a, (2.2, 2.8), (2.2, 2.5))
a.add_patch(plt.Rectangle((2.05, 1.7), .3, .8, fc="w", ec=BLUE, lw=1.1))
wire(a, (2.2, 1.7), (2.2, 1.1))
cap(a, 2.2, 1.0, BLUE)
wire(a, (2.2, .9), (2.2, 0), (0, 0))
dot(a, .8, 4)
dot(a, .8, 0)
for x, y in ((0, 4), (0, 0)):
    a.plot(x, y, "o", mfc="w", mec="k", ms=3.5)
for y, s in ((3.25, r"$m/\eta^2$"), (2.1, r"$b/\eta^2$"), (1.0, r"$\eta^2/k$")):
    a.text(2.65, y, s, va="center", fontsize=8, color=BLUE)
a.text(.38, 2, "$C_0$", va="center", ha="right", fontsize=8)
a.set(xlim=(-.35, 4), ylim=(-.4, 4.4))
title(a, "a")

pdk = process.load("surface_poly")
c = devices.FoldedBeamResonator(plate=(100, 190), fingers=18).circuit(pdk)
small = c.small_signal(right=-40., left=-40.)
f0 = c.rom.frequency
f = np.linspace(.85*f0, 1.15*f0, 600)
Y = np.abs(small.admittance(f, ["left_comb", "right_comb"]))*1e9
b = ax[1]
b.semilogy(f/1e3, Y[:, 0, 0], color=GREY, label="driven comb")
b.semilogy(f/1e3, Y[:, 1, 0], color=BLUE, label="second comb")
b.set(xlabel="frequency [kHz]", ylabel="current [nA] for 1 V", xlim=(f[0]/1e3, f[-1]/1e3), ylim=(1e-2, 1e4))
b.legend(loc="upper right")
title(b, "b")
print("parasitic pF", np.median(Y[:, 0, 0])*1e-9/2/np.pi/f0*1e12, "peak nS", Y[:, 1, 0].max(), "L", small.L, "C", small.C, "R", small.R, f0)

a = ax[2]
bare(a)
wire(a, (0, 4), (1.2, 4), (1.2, 3.1))
cap(a, 1.2, 3.0, BLUE)
wire(a, (1.2, 2.9), (1.2, 1.1))
cap(a, 1.2, 1.0, BLUE)
wire(a, (1.2, .9), (1.2, 0), (0, 0))
wire(a, (1.2, 2), (4, 2))
wire(a, (2.6, 2), (2.6, 1.1))
cap(a, 2.6, 1.0, GREY)
wire(a, (2.6, .9), (2.6, .2))
ground(a, 2.6, .2)
dot(a, 1.2, 2)
dot(a, 2.6, 2)
for x, y in ((0, 4), (0, 0), (4, 2)):
    a.plot(x, y, "o", mfc="w", mec="k", ms=3.5)
a.text(.05, 3.55, r"$+V_\mathrm{c}$", fontsize=8, ha="center")
a.text(.05, .3, r"$-V_\mathrm{c}$", fontsize=8, ha="center")
a.text(1.65, 3, "$C_1$", va="center", fontsize=8, color=BLUE)
a.text(.75, 1, "$C_2$", va="center", ha="right", fontsize=8, color=BLUE)
a.text(3.05, 1, r"$C_\mathrm{p}$", va="center", fontsize=8, color=GREY)
a.text(3.9, 2.3, r"$V_\mathrm{out}$", ha="center", fontsize=8)
a.text(1.35, 2.22, "mass", fontsize=7)
a.set(xlim=(-.5, 4.5), ylim=(-.4, 4.4))
title(a, "c")
save(fig, "ch11_circuit")
