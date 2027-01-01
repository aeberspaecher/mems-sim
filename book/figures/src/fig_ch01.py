"""Chapter 1: scaling, and a mass on a spring."""
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, arrow, bare, block, plt, save, spring, title

g, rho, eps0, E = 9.81, 2330., 8.854e-12, 160e9

L = np.logspace(-6, -1, 200)
fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.5), constrained_layout=True)
for F, c, name, at in ((rho*g*L**3, BLUE, "weight", 2e-5), (eps0/2*(3e6)**2*L**2, ORANGE, "electric force", 2e-6),
                       (4*.072*L, GREEN, "surface tension", 2e-6)):
    ax[0].loglog(L, F, color=c)
    k = np.abs(L - at).argmin()
    slope = np.degrees(np.arctan(np.log10(F[k + 9]/F[k])/np.log10(L[k + 9]/L[k])*.235))
    ax[0].text(L[k], F[k]*3, name, color=c, fontsize=8, rotation=slope, rotation_mode="anchor")
ax[0].set(xlabel="edge length [m]", ylabel="force [N]", xlim=(1e-6, 1e-1), ylim=(1e-15, 1e2))
title(ax[0], "a", "forces on a silicon cube")
f = .1615*(L/100)/L**2*np.sqrt(E/rho)
sag = 1.5*rho*g*L**4/E/(L/100)**2/(L/100)          # relative to the thickness
ax[1].loglog(L, f, color=BLUE)
ax[1].loglog(L, sag, color=ORANGE)
ax[1].annotate("frequency [Hz]", (3e-4, f[np.abs(L - 3e-4).argmin()]), (4, 4), textcoords="offset points", color=BLUE, fontsize=8)
ax[1].annotate("sag / thickness", (2e-4, sag[np.abs(L - 2e-4).argmin()]), (8, -8), textcoords="offset points", color=ORANGE, fontsize=8)
ax[1].set(xlabel="length of the cantilever [m]", xlim=(1e-6, 1e-1))
title(ax[1], "b", "a cantilever, $t = L/100$")
save(fig, "ch01_scaling")

fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.3), constrained_layout=True, width_ratios=[1, 1.1])
a = ax[0]
bare(a)
for y, x, name in ((1.6, 0, "at rest"), (0, -.45, r"accelerated")):
    a.plot([0, 0, 4, 4, 0], [y, y + 1.1, y + 1.1, y, y], color=GREY, lw=1)
    spring(a, 0, 1.6 + x, y + .55)
    block(a, 1.6 + x, y + .2, 1.1, .7)
    a.text(2.15 + x, y + .55, "$m$", color="w", ha="center", va="center")
    a.text(.7 + x/2, y + .8, "$k$", ha="center", fontsize=8)
    a.text(4.1, y + .55, name, va="center", fontsize=8)
a.plot([1.6, 1.6], [0, 2.7], color=GREY, lw=.6, ls=":")
arrow(a, (1.6, 0.1), (1.15, .1))
a.text(1.78, .03, "$x$", fontsize=8)
arrow(a, (1.5, -.25), (2.9, -.25), ORANGE, 1.4)
a.text(3., -.32, "$a$", color=ORANGE)
a.set(xlim=(-.1, 5.4), ylim=(-.5, 2.8))
title(a, "a")
f = np.logspace(1.5, 6, 100)
x = g/(2*np.pi*f)**2*1e9
b = ax[1]
b.loglog(f, x, color=BLUE)
for q, name in ((1e3, "1 kHz: 250 nm"), (26.6e3, "26.6 kHz: 0.35 nm")):
    b.plot(q, g/(2*np.pi*q)**2*1e9, "o", color=ORANGE, ms=4)
    b.annotate(name, (q, g/(2*np.pi*q)**2*1e9), (5, 3), textcoords="offset points", ha="left", va="bottom", fontsize=8)
b.axhline(.235, color=GREY, lw=.7, ls="--")
b.text(40, .07, "distance of two atoms in silicon", fontsize=7, color=GREY)
b.set(xlabel="resonance frequency [Hz]", ylabel=r"displacement at 1\,$g$ [nm]", xlim=(30, 1e6))
title(b, "b")
save(fig, "ch01_mass_spring")
