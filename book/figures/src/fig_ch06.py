"""Chapter 6: resonance and coupled oscillators."""
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, anchor, bare, block, plt, save, spring, title

u = np.logspace(-1, 1, 1200)
fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.2), constrained_layout=True)
t = np.linspace(0, 20, 1500)
for Q, c in ((.5, GREY), (.707, BLUE), (5, GREEN), (100, ORANGE)):
    H = 1/(1 - u**2 + 1j*u/Q)
    ax[0].loglog(u, abs(H), color=c)
    ax[1].semilogx(u, -np.degrees(np.angle(H)), color=c, label=f"${Q:g}$")
    if Q < 100:
        r = np.roots([1, 1/Q, 1 + 0j])
        r = r if Q != .5 else np.array([-1 + 1e-4j, -1 - 1e-4j])
        ax[2].plot(t, (1 + (r[1]*np.exp(r[0]*t) - r[0]*np.exp(r[1]*t))/(r[0] - r[1])).real, color=c)
ax[0].set(xlabel=r"$\omega/\omega_0$", ylabel="amplitude / static", xlim=(.1, 10), ylim=(.007, 200))
ax[1].set(xlabel=r"$\omega/\omega_0$", ylabel="delay [degrees]", xlim=(.1, 10), ylim=(0, 180), yticks=[0, 45, 90, 135, 180])
ax[1].legend(loc="upper left", title="$Q$", title_fontsize=8)
ax[2].set(xlabel=r"$\omega_0t$", ylabel="position / final position", xlim=(0, 20), ylim=(0, 1.9))
title(ax[2], "c", "step")
title(ax[0], "a", "amplitude")
title(ax[1], "b", "phase")
save(fig, "ch06_response")

fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.0), constrained_layout=True, width_ratios=[1.3, 1.1, .85])
a = ax[0]
bare(a)
for y, name, d in ((1.35, "in phase", (1, 1)), (0, "in antiphase", (-1, 1))):
    anchor(a, -.2, y, .2, .8)
    anchor(a, 6, y, .2, .8)
    block(a, 1.5, y + .1, .8, .6)
    block(a, 3.7, y + .1, .8, .6)
    spring(a, 0, 1.5, y + .4, 5, .1)
    spring(a, 2.3, 3.7, y + .4, 4, .1, ORANGE)
    spring(a, 4.5, 6, y + .4, 5, .1)
    for x, s in zip((1.9, 4.1), d):
        a.annotate("", (x + .3*s, y + .4), (x - .3*s, y + .4), arrowprops={"arrowstyle": "-|>", "color": "w", "lw": 1.2, "mutation_scale": 7})
    a.text(3, y - .22, name, ha="center", fontsize=8)
a.text(.75, 2.0, "$k$", ha="center", fontsize=8)
a.text(3, 2.0, r"$k_\mathrm{c}$", ha="center", fontsize=8, color=ORANGE)
a.text(5.25, 2.0, "$k$", ha="center", fontsize=8)
a.set(xlim=(-.3, 6.3), ylim=(-.4, 2.25))
title(a, "a")
b = ax[1]
x = np.linspace(-.1, .1, 201)
kc = .02                     # coupling over spring
lo, hi = [], []
for q in x:
    w = np.linalg.eigvalsh(np.array([[1 - q + kc, -kc], [-kc, 1 + q + kc]]))
    lo.append(np.sqrt(w[0]))
    hi.append(np.sqrt(w[1]))
b.plot(100*x, lo, color=BLUE)
b.plot(100*x, hi, color=ORANGE)
b.plot(100*x, np.sqrt(1 - x + kc), color=GREY, lw=.7, ls="--")
b.plot(100*x, np.sqrt(1 + x + kc), color=GREY, lw=.7, ls="--")
b.annotate("", (0, hi[100]), (0, lo[100]), arrowprops={"arrowstyle": "<|-|>", "lw": .8, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})
b.text(.6, 1.0095, r"$\omega_0 k_\mathrm{c}/k$", fontsize=8, va="center")
b.set(xlabel=r"detuning $\Delta k/k$ [\%]", ylabel=r"$\omega/\omega_0$", xlim=(-10, 10))
title(b, "b")
c = ax[2]
z = np.linspace(0, 1, 200)
for k, lam in enumerate((1.8751, 4.6941, 7.8548)):
    r = (np.cosh(lam) + np.cos(lam))/(np.sinh(lam) + np.sin(lam))
    y = np.cosh(lam*z) - np.cos(lam*z) - r*(np.sinh(lam*z) - np.sin(lam*z))
    y0 = -1.15*k
    c.plot(z, 0*z + y0, color=GREY, lw=.7, ls="--")
    c.plot(z, y0 + .42*y/abs(y).max(), color=BLUE, lw=1.8)
    c.plot(z, y0 - .42*y/abs(y).max(), color=BLUE, lw=.8, alpha=.35)
    anchor(c, -.09, y0 - .3, .09, .6)
    c.text(1.05, y0, ("$1$", "$6.3$", "$17.5$")[k], fontsize=8, va="center")
bare(c, equal=False)
c.set(xlim=(-.12, 1.3))
title(c, "c")
save(fig, "ch06_coupled")
