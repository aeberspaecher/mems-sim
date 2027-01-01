"""Chapter 16: shock and stops."""
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, plt, save, title
from mems_sim import devices, process
from mems_sim.units import G

sensor = devices.Accelerometer(pads=False)
rom = sensor.rom(process.load("surface_poly"))
f0 = rom.frequency
free = rom.__class__(rom.mass, rom.stiffness, 1e-4*np.sqrt(rom.mass*rom.stiffness), gain=rom.gain)


def half_sine(a, T):
    """Shock of the peak a [g] and the duration T [s]."""
    return lambda t: a*np.sin(np.pi*t/T) if 0 < t < T else 0.0


def reach(model, T, a=100.0):
    """Largest displacement after a shock."""
    return np.nanmax(np.abs(model.transient(np.linspace(0, T + 2/f0, 1200), half_sine(a, T))[0]))


fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.4), constrained_layout=True, width_ratios=[1, 1.3])
static = 100*G/(2*np.pi*f0)**2
ratio = np.geomspace(.06, 8, 40)
a = ax[0]
v = np.array([reach(free, r/f0)/static for r in ratio])
a.semilogx(ratio, v, color=BLUE, label="no damping")
a.semilogx(ratio, [reach(rom, r/f0)/static for r in ratio], color=GREEN, label=rf"$Q = {rom.quality:.1f}$")
a.semilogx(ratio[ratio < .45], 4*ratio[ratio < .45], color=GREY, lw=.8, ls="--")
a.axhline(1, color=GREY, lw=.8, ls="--")
a.set(xlabel="duration / period of the sensor", ylabel=r"largest $x\,\omega_0^2/a$", ylim=(0, 2), xlim=(.06, 8))
a.set_xticks([.1, 1], ["0.1", "1"])
a.legend(loc="lower right")
title(a, "a")
print("largest", v.max(), ratio[v.argmax()])
b = ax[1]
t = np.linspace(0, 200e-6, 5000)
shock = half_sine(15000, 100e-6)
x0, _ = rom.transient(t, shock)
x1, v1 = rom.transient(t, shock, stop=(-1., 1.), bounce=.5)
b.plot(1e6*t, x0, color=GREY, label="without stops")
b.plot(1e6*t, x1, color=BLUE, label="with stops")
for s in (-1, 1):
    b.axhline(s, color="k", lw=1.5)
    b.axhline(s*1.3, color=ORANGE, lw=.9, ls="--")
b.text(198, 1.4, "fingers touch", color=ORANGE, fontsize=7, ha="right")
b.text(198, .7, "stop", fontsize=7, ha="right")
b.annotate(rf"up to {np.nanmax(x0):.1f}\,\textmu m", (20, 2.25), (34, 1.75), fontsize=7, color=GREY, arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": .7})
b.set(xlabel=r"time [\textmu s]", ylabel=r"displacement [\textmu m]", xlim=(0, 200), ylim=(-2.9, 2.3))
b.legend(loc="lower right")
title(b, "b")
print("free", np.nanmin(x0), np.nanmax(x0))
save(fig, "ch16_shock")
