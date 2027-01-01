"""Chapter 19: mirror, switch and latch."""
import numpy as np
from bookstyle import BLUE, FULL, GREEN, GREY, ORANGE, anchor, bare, block, masks, plt, save, scale_bar, title
from mems_sim import devices, materials, plot, process

base = process.load("piezo_soi")
pdk = (base.changed(film="device", thickness=18.5)
       .changed(film="aln", thickness=.6, material=materials.get("AlN").with_d31(-2e-6))
       .changed(film="metal", thickness=.5, stress=0.).changed(mask="SOI", loss=1.5))
mirror = devices.PiezoMirror()
print({k: len(v) for k, v in mirror.layout.layers.items()}, mirror.layout.contacts)
fig = plt.figure(figsize=(FULL, 2.5))
a = fig.add_axes([0, .1, .36, .8])
h = masks(a, mirror.layout, [k for k in ("SOI", "PZFILM", "METAL", "PADMETAL") if k in mirror.layout.layers][:3])
a.text(0, 0, "mirror", color="w", fontsize=7.5, ha="center", va="center")
x0, y0, x1, y1 = mirror.layout.bbox
scale_bar(a, x0, y0 - 60, 500, r"500\,\textmu m")
a.legend(handles=h, loc="upper right", bbox_to_anchor=(1.06, -.03), ncols=3, fontsize=6.5, columnspacing=.8, handlelength=1)
title(a, "a")
model = devices.PiezoMirror(steps=50.0).piezo(pdk, h=300)
modes = model.modes(4)
print("modes", modes.frequency)
for k, (i, name) in enumerate(((0, "up and down"), (1, "tilting"))):
    c = fig.add_axes([.35 + .23*k, .08, .25, .8], projection="3d")
    u = modes.shape[i]
    size = np.linalg.norm(u, axis=1)
    plot.mesh3d(c, model.mesh, size/size.max(), u, scale=190/size.max(), colorbar=False, cmap=plt.cm.Blues, view=(28, -60), zoom=1.15)
    for q in c.collections:
        q.set_rasterized(True)
    fig.text(.37 + .23*k, .935, ("(b) " if k == 0 else "") + rf"{name}, {modes.frequency[i]/1e3:.1f}\,kHz", fontsize=8)
c = fig.add_axes([.84, .05, .16, .84])
bare(c, equal=False)


def vertical(x, y0, y1, color):
    """Zigzag spring along y."""
    n = 10
    y = np.r_[y0, np.linspace(y0 + .12*(y1 - y0), y1 - .12*(y1 - y0), n), y1]
    c.plot(x + np.r_[0, [.16*(-1)**k for k in range(n)], 0], y, color=color, lw=.9)


anchor(c, -.6, -.25, 1.2, .25)
vertical(0, 0, 1, "k")
block(c, -.5, 1, 1, .5, GREEN)
vertical(0, 1.5, 2.5, "k")
block(c, -.5, 2.5, 1, .6, BLUE)
c.text(0, 2.8, "mirror/4", color="w", ha="center", va="center", fontsize=7)
c.text(0, 1.25, "arm", color="w", ha="center", va="center", fontsize=7)
c.text(.3, 2, "spring", fontsize=7, va="center")
c.text(.3, .5, "$3EI/L^3$", fontsize=7, va="center")
c.set(xlim=(-.7, 1.1), ylim=(-.3, 3.3))
title(c, "c")
save(fig, "ch19_mirror")
plt.close(fig)
del model, modes

pdk = process.load("surface_poly")
s = devices.Switch()
model, gate, path = s.close(pdk)
V, way = path.voltage, path.x[0] - path.x
touch = np.array([len(q.touching) > 0 for q in path.states])
first = int(touch.argmax())
gap, travel = s.heights(pdk)
middle = np.array([-q.u[np.linalg.norm(model.model.nodes[:, :2], axis=1).argmin(), 2] for q in path.states])
print("closes", V[:first].max(), "opens", V[first - 1:first + 1].min(), "gap", gap, travel)
mesh = model.model.mesh
n = len(mesh.points)
L = s.length
fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.2), constrained_layout=True, width_ratios=[1.25, 1, 1])
a = ax[0]
t = pdk.film("poly1").thickness
# the middle line of the upper surface
line = (mesh.points[:, 1] < 1e-6) & (mesh.points[:, 0] < L/2 + 1e-6)
up = mesh.points[line, 2] > np.median(mesh.points[line, 2])
idx = np.nonzero(line)[0]
closed = path.states[min(first + 1, len(path.states) - 1)]
for state, y0, name in ((path.states[0], 5.2, "open"), (closed, 0, "closed")):
    o = idx[np.argsort(mesh.points[idx, 0])]
    xs = np.unique(mesh.points[o, 0].round(3))
    w = np.array([np.mean(state.u[o[np.abs(mesh.points[o, 0] - q) < 2e-3], 2]) for q in xs])
    xx, ww = np.r_[-xs[::-1], xs], np.r_[w[::-1], w]
    ww = 0*ww if name == "open" else ww
    a.fill_between(xx, y0 + gap + ww, y0 + gap + t + ww, color=BLUE, lw=0)
    for k in (-1, 1):
        block(a, k*(L/2 + 12) - 12, y0, 24, gap + t, BLUE)
        block(a, k*s.electrode_centre - s.electrode_length/2, y0, s.electrode_length, .35, ORANGE)
    block(a, -s.contact/2, y0, s.contact, gap - travel, GREY)
    a.plot([-L/2 - 26, L/2 + 26], [y0, y0], color=GREY, lw=.8)
    a.text(-L/2 - 24, y0 + gap + t + .35, name, fontsize=8)
a.text(s.electrode_centre + 20, 5.2 - .75, "electrode", fontsize=7, ha="center", color=ORANGE)
a.text(0, 5.2 - .75, "contact", fontsize=7, ha="center", color=GREY)
bare(a, equal=False)
a.set(ylim=(-.9, 10.3))
title(a, "a")
b = ax[1]
k0 = int(V[:first].argmax())
k1 = first + int(V[first:].argmax())
low = np.linspace(0, .95, 10)            # below the first state the way goes with V^2
b.plot(np.r_[low*V[0], V[:k0 + 1]], np.r_[low**2*middle[0], middle[:k0 + 1]], color=BLUE)
b.plot(V[k0:first + 1], middle[k0:first + 1], color=GREY, ls="--")
b.plot(V[first:k1 + 1], middle[first:k1 + 1], color=ORANGE)
b.text(8, .25, "open", color=BLUE, fontsize=8)
b.text(50, 1.2, "closed", color=ORANGE, fontsize=8)
b.invert_yaxis()
b.set(xlabel="voltage [V]", ylabel=r"displacement [\textmu m]", xlim=(0, 82))
title(b, "b")
way = np.r_[1, 3, 6, 8, 10, 13, np.arange(20, 101, 10), 106, 110, 113, 115, 116, 117, 118, 119, 121]
_, p = devices.BistableBeam().push(process.load("soi").changed(film="device", thickness=490.), way)
f = np.r_[0, p.factor/1e3]
w = np.r_[0, way]
c = ax[2]
c.plot(w, f, color=BLUE)
c.axhline(0, color=GREY, lw=.5)
c.fill_between(w, f, where=f > 0, interpolate=True, color=BLUE, alpha=.15, lw=0)
rest = np.interp(0, f[w > 109], w[w > 109])
c.plot([0, rest], [0, 0], "o", color=ORANGE, ms=4, clip_on=False, zorder=5)
c.set(xlabel=r"way of the middle [\textmu m]", ylabel="force [mN]", xlim=(0, 125), ylim=(-3, 6))
title(c, "c")
save(fig, "ch19_switch")
