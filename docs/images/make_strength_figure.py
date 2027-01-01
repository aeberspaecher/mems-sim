"""Draws docs/images/strength.png: stress, large deflection, fracture and burst pressure.

Run from the repository root: ``python docs/images/make_strength_figure.py``
(needs gmsh). Numbers as in notebooks 130 (stress and strength), 131 (fracture
probability), 132 (buckling and large deflection) and 511 (burst pressure).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mems_sim import materials, plot, strength
from mems_sim.fem import ElasticModel
from mems_sim.geometry import Body, Solid
from mems_sim.layout import boolean, disk, rect
from mems_sim.mesh import Mesh
from mems_sim.plates import Laminate, Plate

plot.style()
fig, axes = plt.subplots(2, 2, figsize=(13, 8))

# ------------------------------------------------------------ stress at a hole
W, d = 200.0, 70.0
strip = boolean([rect(0, 0, 500, W)], disk(0, 0, d/2, n=160), "not")
mesh = Mesh.from_gmsh(Solid([Body(strip, 0, 4, materials.get("polySi"), "strip")]), h=15, h_min=1,
                      size=lambda x: 2 + .2*max(np.hypot(x[0], x[1]) - d/2, 0))
model = ElasticModel(mesh, np.nonzero(mesh.points[:, 0] < -250 + 1e-6)[0])
s = model.stress(model.static(load=model.pressure_load(-1.0, lambda x, n: x[:, 0] > 249)))
plot.top_view(axes[0, 0], mesh, strength.principal(s)[0][:, 0], label="stress / applied")
axes[0, 0].set(title="Largest principal stress at a hole", xlim=(-170, 170))

# ------------------------------------------------------------ large deflection
E, t = 160e3, 10.0
iso = materials.Material("plate", materials.isotropic_stiffness(E, .316), 2.33e-15)
plate = Plate([rect(0, 0, 1000, 1000)], Laminate([(iso, t)]), h=100, edge="hinged")
load = np.r_[1, 5, np.linspace(10, 300, 14)]
ax = axes[0, 1]
ax.plot(load, [np.abs(plate.large(pressure=q*E*t**4/1e12)[0][::4]).max()/t for q in load], color=plot.BLUE, label="mems-sim")
ax.plot([14.78, 51.4, 132, 278.5], [.485, .952, 1.402, 1.846], "D", color=plot.INK, label="table of Levy, 1942")
ax.plot(load, np.abs(plate.static(pressure=E*t**4/1e12)[::4]).max()/t*load, ":", color=plot.GREY, label="linear")
ax.set(xlabel="pressure, p a⁴ / E t⁴", ylabel="deflection / thickness", title="Square plate with large deflection", ylim=(0, 2.4))
ax.legend(loc="lower right")

# ------------------------------------------- silicon carbide, notebook 131 (fracture probability)
ax = axes[1, 0]
measured = [(710, 660, 770), (1380, 1230, 1550), (1740, 1390, 2180)]
for k, ((v, low, high), own) in enumerate(zip(measured, (710, 1226, 1610))):
    ax.errorbar(k - .08, v, yerr=[[v - low], [high - v]], fmt="D", color=plot.INK, capsize=6, label=None if k else "measured (NASA)")
    ax.plot(k + .08, own, "o", color=plot.ORANGE, ms=9, label=None if k else "mems-sim")
ax.set_xticks(range(3), ["no hole (given)", "round hole", "elliptical hole"])
ax.set(ylabel="strength at the edge [MPa]", title="Silicon carbide: predicted from bars without hole", ylim=(0, 2400))
ax.legend(loc="upper left")
ax.grid(axis="x", visible=False)

# -------------------------------------------------------- notebook 511 (burst pressure)
ax = axes[1, 1]
bars = (1.1, 3.2, 7.8)
ax.bar(["strengths from\nbending tests", "measured,\nsharp edge", "measured,\nround edge"], bars, .55, color=[plot.BLUE, plot.INK, plot.INK])
for k, v in enumerate(bars):
    ax.text(k, v + .12, f"{v}", ha="center")
ax.set(ylabel="burst pressure [bar]", title="Silicon membrane of 5.5 mm × 19 µm", ylim=(0, 9))
ax.grid(axis="x", visible=False)
fig.savefig(Path(__file__).with_name("strength.png"), dpi=110)
