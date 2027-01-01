"""Draw readme_overview.png: one parameter set from the mask to the sensor."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mems_sim import devices, plot, process, scatter
from mems_sim.units import FF

plot.style()
plt.rcParams.update({"figure.constrained_layout.use": True, "font.size": 10})
pdk = process.load("surface_poly")
sensor = devices.Accelerometer()
fig = plt.figure(figsize=(13, 8.2))
grid = fig.add_gridspec(2, 3, height_ratios=[1.25, 1])

ax = fig.add_subplot(grid[0, 0])
plot.layout(ax, sensor.layout, legend=False)
ax.set_title("1  Masks")
for name in ax.texts:
    name.set_fontsize(6)

ax = fig.add_subplot(grid[0, 1], projection="3d")
plot.solid3d(ax, sensor.solid(pdk), films=["poly0", "poly1"], z_scale=3, h=25, clip=(-60, 120, 170, 290), view=(42, -60),
             zoom=1.2)
ax.get_legend().remove()
ax.set_title("2  Process: the structure after release")

ax = fig.add_subplot(grid[0, 2], projection="3d")
model = devices.Accelerometer(pads=False).fem(pdk, h=40)
modes = model.modes(3)
i = modes.along("y")
size = np.abs(modes.shape[i][:, 1])
plot.mesh3d(ax, model.mesh, size/size.max(), modes.shape[i], scale=25/size.max(), colorbar=False, view=(50, -50), zoom=1.08)
ax.set_title(f"3  Mechanics: sense mode at {modes.frequency[i]/1e3:.1f} kHz")

rom = sensor.rom(pdk)
ax = fig.add_subplot(grid[1, 0])
g = np.linspace(-50, 50, 51)
for name, c in (("upper", plot.BLUE), ("lower", plot.ORANGE)):
    ax.plot(g, [rom.capacitance(name, q)/FF for q in g], color=c, label=name)
ax.set(xlabel="acceleration [g]", ylabel="capacitance [fF]", title="4  Transducer: two capacitors")
ax.legend(loc="center right")

ax = fig.add_subplot(grid[1, 1])
f = np.logspace(3, 5.3, 300)
ax.loglog(f, np.abs(rom.response(f))*1e3)
ax.set(xlabel="frequency [Hz]", ylabel="nm per g", title=f"5  Sensor: Q = {rom.quality:.1f}, {rom.noise()*1e6:.0f} µg/√Hz")

ax = fig.add_subplot(grid[1, 2])


def signal(p):
    m = sensor.rom(p)
    return (m.capacitance("upper", 1.0) - m.capacitance("lower", 1.0))/FF


plot.influences(ax, scatter.influences(signal, pdk), 3)
ax.set_title("6  Tolerances: what moves the signal")
fig.savefig(Path(__file__).with_name("readme_overview.png"), dpi=150)
