"""Chapter 2: silicon as a crystal, and film stress."""
import numpy as np
from bookstyle import BLUE, FULL, GREY, ORANGE, YELLOW, arrow, bare, block, plt, save, title

c11, c12, c44 = 165.5, 63.9, 79.5
s11, s12, s44 = (c11 + c12)/((c11 - c12)*(c11 + 2*c12)), -c12/((c11 - c12)*(c11 + 2*c12)), 1/c44
fig = plt.figure(figsize=(FULL, 2.6), constrained_layout=True)
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35])
ax = fig.add_subplot(gs[0], projection="polar")
p = np.linspace(0, 2*np.pi, 400)                    # angle to the flat, <110>
q = p + np.pi/4
E = 1/(s11 - 2*(s11 - s12 - s44/2)*(np.cos(q)*np.sin(q))**2)
ax.plot(p, E, color=BLUE)
ax.plot(p, 0*p + 160, color=ORANGE, lw=.9, ls="--")
ax.set_rlim(0, 180)
ax.set_rticks([50, 100, 150])
ax.set_rlabel_position(22)
ax.set_xticks(np.radians([0, 45, 90, 135, 180, 225, 270, 315]))
ax.set_xticklabels([r"$\langle110\rangle$", r"$\langle100\rangle$", "", "", "", "", "", ""])
ax.grid(lw=.4)
ax.set_title("(a) silicon; dashed: polysilicon", loc="left")
b = fig.add_subplot(gs[1])
mats = [("silicon", 2330, 169, 1, 4), ("polysilicon", 2330, 160, 1, -9), ("oxide", 2200, 73, 1, 4), ("nitride", 3000, 290, 1, 3), ("aluminium", 2700, 70, 1, -4),
        ("gold", 19300, 78, 0, 6), ("AlN", 3260, 283, 1, -6), ("steel", 7850, 210, 1, 2), ("diamond", 3510, 1050, 1, -2)]
for name, r, e, side, dy in mats:
    b.plot(r, e, "o", color=GREY if name in ("steel", "diamond") else BLUE, ms=4)
    b.annotate(name, (r, e), (6 if side else 0, dy), textcoords="offset points", fontsize=8, ha="left" if side else "center")
r = np.array([1500, 30000.])
for c in (2e3, 5e3, 1e4, 2e4):
    b.plot(r, r*c**2/1e9, color=GREY, lw=.5, ls="--")
    x = min(27000, 1100e9/c**2)
    if 1600 < x and x*c**2/1e9 > 40:
        b.text(x*.9, x*c**2/1e9*.94, rf"{c/1e3:g}\,km/s", fontsize=6.5, color=GREY, rotation=38, ha="right", va="bottom")
b.set(xscale="log", yscale="log", xlim=(1500, 30000), ylim=(40, 1500), xlabel=r"density [kg/m$^3$]", ylabel="Young's modulus [GPa]")
b.set_xticks([2000, 5000, 10000, 20000], ["2000", "5000", "10000", "20000"])
b.set_xticks([], minor=True)
b.set_yticks([50, 100, 200, 500, 1000], ["50", "100", "200", "500", "1000"])
title(b, "b", "stiff and light")
save(fig, "ch02_silicon")

fig, ax = plt.subplots(1, 3, figsize=(FULL, 1.45), constrained_layout=True)
a = ax[0]
x = np.linspace(-1, 1, 100)
for y0, h, c in ((0, .16, GREY), (.16, .05, ORANGE)):
    y = .25*x**2 + y0
    a.fill_between(x, y, y + h, color=c, lw=0)
arrow(a, (.75, .46), (.3, .33), ORANGE)
arrow(a, (-.75, .46), (-.3, .33), ORANGE)
a.text(0, .5, "film", color=ORANGE, ha="center", fontsize=8)
a.text(0, -.17, "wafer", color=GREY, ha="center", fontsize=8)
title(a, "a")
b = ax[1]
for k, L in enumerate((.5, .8, 1.1, 1.4, 1.7)):
    y = -.28*k
    for s in (-1, 1):
        block(b, s*L/2 - .07, y - .07, .14, .14, YELLOW)
    t = np.linspace(-L/2, L/2, 60)
    up = 0 if L < 1 else .09*np.sqrt(L - .95)
    b.plot(t, y + up*(1 + np.cos(2*np.pi*t/L)), color=BLUE, lw=1.4)
title(b, "b")
c = ax[2]
block(c, -.15, 0, .2, .25, YELLOW)
t = np.linspace(0, 1.6, 50)
c.plot(t, .25 + .17*t**2, color=BLUE, lw=2)
c.plot(t, .25 + 0*t, color=GREY, lw=.6, ls=":")
c.plot([-.2, 1.7], [0, 0], color=GREY)
arrow(c, (1.6, .25), (1.6, .25 + .17*1.6**2), style="<|-|>")
c.text(1.66, .42, "$h$", fontsize=8)
title(c, "c")
for q in ax:
    bare(q)
save(fig, "ch02_film_stress")
