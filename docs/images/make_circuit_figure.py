"""Draws docs/images/circuit.png: conductors of the accelerometer and its equivalent circuit.

Run from the repository root: ``python docs/images/make_circuit_figure.py``.
Numbers as in notebooks 340 (parasitics from the layout) and 341 (equivalent circuits in SPICE).
"""

from pathlib import Path

import matplotlib.pyplot as plt

from mems_sim import circuit, devices, plot, process

plot.style()
pdk, sensor = process.load("surface_poly"), devices.Accelerometer()
fig, ax = plt.subplots(1, 2, figsize=(15, 9.2), width_ratios=[1, 1.45])
plot.nets(ax[0], circuit.extract(sensor.layout, pdk))
ax[0].set_title("Conductors from the masks, with capacitance to the wafer")
sensor.circuit(pdk).draw(ax[1])
ax[1].set_title("Equivalent circuit, also as SPICE netlist")
fig.savefig(Path(__file__).parent/"circuit.png", dpi=110)
