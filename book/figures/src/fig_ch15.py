"""Chapter 15: yield of the accelerometer, and centring of a design."""
import numpy as np
from bookstyle import BLUE, FULL, GREY, ORANGE, plt, save, title
from mems_sim import devices, masks, process, recipe, study, surrogate, yields
from mems_sim.units import FF
from mems_sim.variation import Variable, Variation
from mems_sim.yields import Spec

pdk = process.load("surface_poly")
sensor = devices.Accelerometer(pads=False)
specs = [Spec("signal", 49.5, 55), Spec("resonance", 25, 28.5), Spec("noise", high=150), Spec("pull-in", low=6.7), Spec("offset", -12, 12)]


def simulation(p, finger_mismatch=0.0):
    rom = sensor.rom(p)
    dC = rom.capacitance("upper", 1.0) - rom.capacitance("lower", 1.0)
    return {"signal": dC/FF*1e3, "resonance": rom.frequency/1e3, "noise": rom.noise()*1e6,
            "pull-in": rom.pull_in(["upper", "lower"]), "offset": finger_mismatch/rom.equilibrium(1.0)}


mismatch = Variable("finger mismatch", 0.006, shares={"chip": 1.0})
var = Variation(pdk, extra=[mismatch]).screen(simulation)
model = surrogate.fit(simulation, var, runs=40)
names = var.names
table = np.array([[{i.label: i.share for i in model.influences(s.name)}[n] for n in names] for s in specs])
WORDS = {"stress": "stress", "width": "line\nwidth", "loss": "line\nwidth", "thickness": "thickness", "mismatch": "finger\nmismatch"}


def word(label):
    """Name of a tolerance in words."""
    text = next((t for k, t in WORDS.items() if k in label), label)
    return ("oxide\n" if "oxide" in label else "film\n" if text in ("stress", "thickness") else "") + text


print(names)
fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.3), constrained_layout=True, width_ratios=[1.15, 1])
a = ax[0]
a.imshow(100*table, cmap="Blues", vmin=0, vmax=110, aspect="auto")
for (i, j), v in np.ndenumerate(table):
    a.text(j, i, f"{100*v:.0f}" if v > .005 else "--", ha="center", va="center", color="w" if v > .5 else "k", fontsize=8)
a.set_xticks(range(len(names)), [word(n) for n in names], fontsize=7)
a.set_yticks(range(len(specs)), [s.name for s in specs])
a.tick_params(length=0)
title(a, "a")
mset = masks.MaskSet(pdk, die=(3000, 3000))
xy, _ = mset.sites()
y = yields.estimate(model(var.wafers(xy, mset.wafer/2 - mset.edge, lots=30, wafers=25, seed=2)), specs)
b = ax[1]
b.axhspan(100*y.low, 100*y.high, color="#e4e4e4", lw=0)
b.bar(np.arange(1, 31), 100*np.sort(y.lots)[::-1], .7, color=BLUE)
b.axhline(100*y.value, color=ORANGE, lw=1)
b.set(xlabel="lot, sorted", ylabel=r"yield [\%]", ylim=(0, 100), xlim=(0, 31))
b.tick_params(top=False)
title(b, "b")
save(fig, "ch15_yield")
print("yield", y.value, y.low, y.high, y.lots.min(), y.lots.max(), y.fails)

# --- centring: the design of notebook 411 (accelerometer for the best yield) ---
data = recipe.load("accelerometer").to_dict()
data["steps"] = [s for s in data["steps"] if "pad" not in s]
start = recipe.Recipe.from_dict(data)
start.vary(L=(70, 170, 1), w=(2, 3.5), W=(40, 100, 1), finger=(2, 4))
limits = [Spec("signal", 17), Spec("resonance", 25), Spec("noise", high=135), Spec("pull-in", 11), Spec("offset", -12, 12)]


def measure(r, p=pdk, finger_mismatch=0.0):
    rom = r.rom(p, "y")
    dC = rom.capacitance("sense_plus", 1.0) - rom.capacitance("sense_minus", 1.0)
    return {"signal": dC/FF*1e3, "resonance": rom.frequency/1e3, "noise": rom.noise()*1e6,
            "pull-in": np.sqrt(rom.stiffness/-sum(c.softening(1.0, 0.0) for c in rom.electrodes.values())),
            "offset": finger_mismatch/rom.equilibrium(1.0), "area": r.footprint/1e6}


var = Variation(pdk, extra=[mismatch]).screen(lambda p, **more: measure(start, p, **more))
robust = study.Robust(measure, var, limits)
first = robust(start)
found = study.optimize(start, robust, maximize="margin", limits={"area": (None, first["area"])}, process=pdk, effort=.9)[0]
second = robust(found.best)
print("start", first["yield"], first["margin"], "best", second["yield"], second["margin"], {k: found.best.values[k] for k in ("L", "w", "W", "finger")})


def margins(r):
    """Distance of each result from its nearest limit [sigma]."""
    v, out = robust.chip_values(r), []
    for s in limits:
        q = v[s.name]
        d = [(g - q.mean())*k/q.std() for g, k in ((s.high, 1), (s.low, -1)) if g is not None and np.isfinite(g)]
        out.append(min(d))
    return out


fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.4), constrained_layout=True, width_ratios=[1, 1.15])
a = ax[0]
rng = np.random.default_rng(3)
cloud = rng.normal(size=(400, 2)) @ np.array([[.55, .25], [0, .45]])
a.add_patch(plt.Polygon([(0, 0), (6, 0), (6, 3.6), (2.6, 6), (0, 6)], fc="#e8eef4", ec=GREY, lw=.8))
for at, c, n in (((.45, .5), ORANGE, "as found"), ((2.9, 2.6), BLUE, "centred")):
    p = cloud + at
    a.plot(*p.T, ".", color=c, ms=1.8, alpha=.7)
    a.plot(*at, "o", color="k", ms=3)
a.text(1.5, .15, "first", color=ORANGE, fontsize=8)
a.text(3.6, 4.0, "second", color=BLUE, fontsize=8)
a.text(.25, 5.5, "all limits met", fontsize=8, color=GREY)
a.set(xlim=(-1.6, 6.6), ylim=(-1.4, 6.6), xlabel="one size", ylabel="another size", xticks=[], yticks=[])
title(a, "a")
b = ax[1]
k = np.arange(len(limits))
for j, (r, c, n) in enumerate(((start, GREY, "start"), (found.best, BLUE, "centred"))):
    m = margins(r)
    print(n, np.round(m, 1))
    b.barh(k + .2*(2*j - 1), m, .36, color=c, label=n)
b.set_yticks(k, [s.name for s in limits])
b.tick_params(axis="y", length=0)
b.invert_yaxis()
b.set_xlabel(r"distance to the limit [$\sigma$]")
b.legend(loc="lower right")
title(b, "b")
save(fig, "ch15_centering")
