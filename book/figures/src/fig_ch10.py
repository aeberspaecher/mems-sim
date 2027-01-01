"""Chapter 10: damping by gas, and thermal noise."""
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, plt, save, title
from mems_sim import damping

fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.2), constrained_layout=True)
g = np.geomspace(.5, 20, 60)
sq = np.array([damping.squeeze_film(100, 100, q)[0] for q in g])
sl = np.array([damping.slide_film(1e4, q) for q in g])
ax[0].loglog(g, sq, color=BLUE)
ax[0].loglog(g, sl, color=ORANGE)
ax[0].text(3.2, 1.2e-4, "squeezing", color=BLUE, fontsize=8)
ax[0].text(.6, 7e-9, "sliding", color=ORANGE, fontsize=8)
ax[0].set(xlabel=r"gap [\textmu m]", ylabel="damping [kg/s]", xlim=(.5, 20), ylim=(1e-9, 1e-2))
ax[0].set_xticks([1, 10], ["1", "10"])
title(ax[0], "a")
print("2 um", np.interp(2, g, sq), np.interp(2, g, sl))
f = np.geomspace(1e3, 1e8, 120)
b, k = damping.squeeze_film(100, 100, 2., f)
ax[1].loglog(f/1e3, k, color=ORANGE, label="spring")
ax[1].loglog(f/1e3, 2*np.pi*f*b, color=BLUE, label="brake")
j = np.nonzero(k > 2*np.pi*f*b)[0][0]
ax[1].set(xlabel="frequency [kHz]", ylabel="force / displacement [N/m]", xlim=(1, 1e5), ylim=(1e-2, 1e4))
ax[1].legend(loc="upper left")
title(ax[1], "b")
print("crossing kHz", f[j]/1e3, "formula", 2*np.pi**2/12*.101325*4/(1.8e-11*1e4)/2/np.pi/1e3)
h = np.linspace(2, 14, 60)
d = np.array([damping.perforated_plate(1e4, 2., q, 20., 2.) for q in h])
c = ax[2]
c.semilogy(h, d/d[0], color=GREEN)
c.set(xlabel=r"hole side [\textmu m], pitch 20", ylabel=r"damping / at 2\,\textmu m", xlim=(2, 14), ylim=(1e-3 if d[-1]/d[0] < 1e-2 else 1e-2, 1))
title(c, "c")
save(fig, "ch10_damping")

rng = np.random.default_rng(1)
fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.2), constrained_layout=True, width_ratios=[1.2, 1, 1])
# exact step of the noisy oscillator in units of 1/w0 and the rms position
from scipy.linalg import expm  # noqa: E402

dt, n = .1, 4000
for Q, col, off in ((1, ORANGE, 4), (50, BLUE, -4)):
    A = np.array([[0, 1], [-1, -1/Q]])
    M = expm(A*dt)
    C = np.eye(2) - M @ M.T
    R = np.linalg.cholesky(C + 1e-15*np.eye(2))
    y = np.zeros((n, 2))
    y[0] = rng.normal(size=2)
    for i in range(1, n):
        y[i] = M @ y[i - 1] + R @ rng.normal(size=2)
    t = np.arange(n)*dt/2/np.pi
    ax[0].plot(t, y[:, 0] + off, color=col, lw=.6)
    ax[0].axhline(off, color=GREY, lw=.4)
    u = np.geomspace(.05, 5, 800)
    H = 1/abs(1 - u**2 + 1j*u/Q)
    ax[1].loglog(u, np.sqrt(4/Q)*H, color=col, label=f"$Q = {Q}$")
ax[0].set(xlabel="periods", ylabel=r"$x/x_\mathrm{rms}$", xlim=(0, 40), yticks=[-6, -4, -2, 2, 4, 6], ylim=(-8, 8))
ax[0].set_yticklabels(["$-2$", "0", "2", "$-2$", "0", "2"])
title(ax[0], "a")
ax[1].set(xlabel=r"$\omega/\omega_0$", ylabel=r"density $\times\sqrt{\omega_0}/x_\mathrm{rms}$", xlim=(.05, 5), ylim=(3e-3, 50))
ax[1].legend(loc="upper left")
title(ax[1], "b")
m = np.geomspace(1e-2, 1e3, 50)                       # ug
for Q, col in ((1, ORANGE), (50, BLUE), (1000, GREEN)):
    a = np.sqrt(4*1.380649e-23*300*2*np.pi*5e3/(m*1e-9*Q))/9.81*1e6
    ax[2].loglog(m, a, color=col, label=f"${Q}$")
ax[2].set(xlabel=r"mass [\textmu g]", ylabel=r"noise [\textmu$g/\sqrt{\mathrm{Hz}}$]", xlim=(1e-2, 1e3), ylim=(3e-2, 1e3))
ax[2].legend(loc="upper right", title="$Q$", title_fontsize=8)
title(ax[2], "c")
save(fig, "ch10_noise")
