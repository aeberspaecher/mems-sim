"""Chapter 13: finite elements of a bar, projection on a basis, and stress in a corner."""
import numpy as np
from bookstyle import BLUE, FULL, GREY, ORANGE, plt, save, title
from scipy.linalg import eigh


def bar(n, order):
    """Lowest frequency of a fixed bar over the exact one, pi/2."""
    h = 1/n
    if order == 1:
        k, m = np.array([[1, -1], [-1, 1]])/h, h/6*np.array([[2, 1], [1, 2]])
    else:
        k, m = np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]])/3/h, h/30*np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]])
    N = order*n + 1
    K, M = np.zeros((2, N, N))
    for e in range(n):
        s = slice(order*e, order*e + order + 1)
        K[s, s] += k
        M[s, s] += m
    return np.sqrt(eigh(K[1:, 1:], M[1:, 1:], eigvals_only=True)[0])/(np.pi/2) - 1


fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.2), constrained_layout=True)
n = np.array([1, 2, 4, 8, 16])
a = ax[0]
for order, c, name in ((1, ORANGE, "linear"), (2, BLUE, "quadratic")):
    a.loglog(n, [100*bar(q, order) for q in n], "o-", color=c, ms=3.5, label=name)
a.set(xlabel="elements", ylabel=r"error of the frequency [\%]", ylim=(1e-5, 200))
a.set_xticks(n, [str(q) for q in n])
a.minorticks_off()
a.legend(loc="upper right")
title(a, "a")
x = np.linspace(0, 1, 100)
b = ax[1]
b.plot(x, 2*(x - x**2/2), color=GREY, lw=1, ls="--")
b.plot([0, .5, 1], [0, .75, 1], "o-", color=BLUE, ms=3.5)
b.plot(x, 1 - x, color=GREY, lw=1, ls="--")
b.plot([0, .5, .5, 1], [.75, .75, .25, .25], color=ORANGE)
b.text(.6, .68, "$u/u_2$", color=BLUE, fontsize=8)
b.text(.14, .9, r"$\sigma A/qL$", color=ORANGE, fontsize=8)
b.text(.06, .05, "dashed: exact", color=GREY, fontsize=7)
b.set(xlabel="$x/L$", xlim=(0, 1), ylim=(0, 1.08))
title(b, "b")

# projection: elongations of two springs, two bases of the continuous bar, and the response of its end
proj, panel = plt.subplots(1, 3, figsize=(FULL, 2.3), constrained_layout=True, width_ratios=[1.15, 1, 1.15])
a = panel[0]
exact, shadow = np.array([3, 1])/8, np.array([1, 1])/4
turn = np.linspace(0, 2*np.pi, 200)
for r in np.hypot(*(exact - shadow))*np.array([.5, 1, 1.5]):
    a.plot(exact[0] + r*np.cos(turn), exact[1] + r*np.sin(turn), color=GREY, lw=.5)
a.plot([0, .5], [0, .5], color=BLUE)
a.plot(*np.transpose([exact, shadow]), color=ORANGE, ls="--")
corner = shadow + .03*np.array([[1, -1], [2, 0], [1, 1]])/np.sqrt(2)
a.plot(*corner.T, color=GREY, lw=.7)
a.plot(*exact, "o", color=ORANGE, ms=4)
a.plot(*shadow, "o", color=BLUE, ms=4)
a.text(exact[0] + .015, exact[1] - .035, "true", color=ORANGE, fontsize=8)
a.text(shadow[0] - .02, shadow[1] + .015, "reduced", color=BLUE, fontsize=8, ha="right")
a.text(.33, .42, r"$q\,\vert v\rangle$", color=BLUE, fontsize=8, ha="right")
a.set(xlabel="$e_1$", ylabel="$e_2$", xlim=(0, .52), ylim=(-.06, .46), aspect="equal")
title(a, "a")
b = panel[1]
x = np.linspace(0, 1, 100)
second = x/2 - x**3/6                                     # answer to the inertia of x ...
second -= x*3*(1/6 - 1/30)                                # ... without its share of x
for i, (mode, krylov) in enumerate(((np.sin(np.pi*x/2), x), (-np.sin(3*np.pi*x/2), -second/np.abs(second).max()))):
    b.plot(x, mode, color=ORANGE, label=None if i else "eigenmodes")
    b.plot(x, krylov, color=BLUE, label=None if i else "Krylov")
b.axhline(0, color=GREY, lw=.5)
b.set(xlabel="$x/L$", xlim=(0, 1), ylim=(-1.1, 1.9))
b.legend(loc="upper left")
title(b, "b")
c = panel[2]
z = np.linspace(.02, 3.2, 1200)
true = np.tan(z)/z
modal = sum(2/(((i - .5)*np.pi)**2 - z**2) for i in (1, 2))
krylov = 1/(1 - z**2/(3 - z**2/(5 - z**2/7)))
for y, col in ((modal, ORANGE), (krylov, BLUE)):
    e = 100*np.abs(y/true - 1)
    e[np.abs(z - np.pi/2) < .02] = np.nan                 # the resonance itself
    c.semilogy(2*z/np.pi, e, color=col)
c.axvline(1, color=GREY, lw=.7, ls=":")
c.text(.1, 20, "two modes", color=ORANGE, fontsize=8)
c.text(1.08, 2e-3, "two Krylov\nshapes", color=BLUE, fontsize=8, va="center")
c.set(xlabel="$f/f_1$", ylabel=r"error at the end [\%]", xlim=(0, 1.9), ylim=(1e-5, 1e3))
title(c, "c")
save(proj, "ch13_projection")

from mems_sim import materials, strength  # noqa: E402
from mems_sim.fem import ElasticModel  # noqa: E402
from mems_sim.geometry import Body, Solid  # noqa: E402
from mems_sim.mesh import Mesh  # noqa: E402
from mems_sim.layout import boolean, fillet, rect  # noqa: E402

L_shape = boolean([rect(0, 0, 20, 100), rect(40, 40, 100, 20)], [], "or")


def corner_stress(polygons, fine):
    """Largest tension near the inner corner of a loaded bracket."""
    m = Mesh.from_gmsh(Solid([Body(polygons, 0, 2, materials.get("polySi"), "a")]), h=8, h_min=fine,
                       size=lambda x: fine + .3*np.hypot(x[0] - 10, x[1] - 30))
    model = ElasticModel(m, np.nonzero(m.points[:, 1] < -50 + 1e-6)[0])
    s = model.stress(model.static(load=model.pressure_load(1.0, lambda x, nrm: (nrm[:, 1] < -.9) & (x[:, 0] > 50))))
    return strength.principal(s[np.hypot(m.points[:, 0] - 10, m.points[:, 1] - 30) < 8])[0][:, 0].max()


sizes = np.array([4, 2, 1, .6])
sharp = np.array([corner_stress(L_shape, q) for q in sizes])
rounded = np.array([corner_stress(fillet(L_shape, 5, [rect(10, 30, 6, 6)]), q) for q in sizes])
c = ax[2]
c.semilogx(sizes, sharp/rounded[-1], "o-", color=ORANGE, ms=3.5, label="sharp")
c.semilogx(sizes, rounded/rounded[-1], "o-", color=BLUE, ms=3.5, label=r"radius 5\,\textmu m")
c.invert_xaxis()
c.set_xticks(sizes, [f"{q:g}" for q in sizes])
c.minorticks_off()
c.set(xlabel=r"element at the corner [\textmu m]", ylabel="largest stress, relative", ylim=(0, None))
c.legend(loc="lower left")
title(c, "c")
save(fig, "ch13_fem")
print("sharp", sharp/rounded[-1], "round", rounded/rounded[-1])
