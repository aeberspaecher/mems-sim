"""Chapter 13: finite elements of a bar, and stress in a corner."""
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
