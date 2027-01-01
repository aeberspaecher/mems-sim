"""Draw exchange.png: which formats connect mems-sim with other tools."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from mems_sim import plot

plot.style()
rows = [("layout.Layout", "GDSII, OASIS", "KLayout, mask shop", "both"),
        ("process.Process", "JSON", "any editor", "both"),
        ("geometry.Solid", "STEP", "CAD, commercial simulators", "out"),
        ("mesh.Mesh", "VTU, MSH, INP", "ParaView, Gmsh, meshio", "both"),
        ("fem, calculix", "INP deck", "CalculiX", "both"),
        ("rom.ReducedModel", "SPICE, state space", "ngspice, control toolboxes", "out")]
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.set(xlim=(0, 11), ylim=(0, len(rows) + .7))
ax.axis("off")
for x, text in ((1.6, "in mems-sim"), (5.3, "format"), (9.1, "other tools")):
    ax.text(x, len(rows) + .35, text, ha="center", color=plot.GREY)
for i, (kind, form, tool, way) in enumerate(rows):
    y = len(rows) - .5 - i
    for x, w, text, fc, ec in ((1.6, 2.9, kind, "#e3effc", plot.BLUE), (5.3, 2.3, form, "white", "#c2c2c2"),
                               (9.1, 3.4, tool, "#f4f4f4", "#c2c2c2")):
        ax.add_patch(FancyBboxPatch((x - w/2, y - .28), w, .56, boxstyle="round,pad=0,rounding_size=.1", fc=fc, ec=ec))
        ax.text(x, y, text, ha="center", va="center")
    for a, b in ((3.1, 4.1), (6.5, 7.35)):
        ax.annotate("", (b, y), (a, y), arrowprops={"arrowstyle": "<->" if way == "both" else "->", "color": plot.BLUE, "lw": 1.8})
fig.savefig(Path(__file__).with_name("exchange.png"), dpi=150)
