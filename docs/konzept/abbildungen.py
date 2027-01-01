"""Zeichnet alle Abbildungen des Konzepts nach bilder/. Erst probe.py laufen lassen (probe.npz)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
import gdstk

INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#008a17", "#6a4ce2"
PALE = {BLUE: "#e3effc", ORANGE: "#fdebe2", AQUA: "#dcf5f0", VIOLET: "#e9e5fb", GREY: "#f0f0f0", YELLOW: "#fdf1d6"}
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK})

def save(fig, name):
    for a in fig.axes: a.set_title(de(a.get_title(loc="left")), loc="left")
    fig.savefig(f"bilder/{name}.png", dpi=200, facecolor="white"); plt.close(fig)

def de(t):
    import re
    return re.sub(r"(?<=\d)\.(?=\d)", ",", t)

def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, w), ylim=(0, h)); ax.axis("off")
    return fig, ax

def box(ax, x, y, w, h, c, head, lines="", fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.1", fc=PALE[c], ec=c, lw=1.4))
    ax.text(x+.15, y+h-.14, head, va="top", weight="bold", fontsize=fs)
    if lines: ax.text(x+.15, y+h-.42, lines, va="top", fontsize=fs-1.5, color=INK, linespacing=1.35)

def arrow(ax, a, b, c=GREY, **k):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, shrinkA=0, shrinkB=0, **k))

# ---------------------------------------------------------------- 1 Roadmap
def roadmap():
    S = [(GREY, "0", "Fundament", "Paket, CI, Einheiten, Materialdaten", "Schnittstellen und Datentypen stehen"),
         (BLUE, "1", "Durchstich", "Parameter → GDS → 3D-Netz → Moden, Spannung", "Resonator mit gefalteter Feder"),
         (BLUE, "2", "Prozess und Masken", "Schichtaufbau, Ätzen, Design-Regeln, Maskensatz", "Teststrukturen: Balken, Ringe, Zeiger"),
         (AQUA, "3", "Elektrostatik", "Kammantrieb, Pull-in, Dämpfung, Rauschen", "Beschleunigungssensor (US 5,345,824)"),
         (AQUA, "4", "Toleranzen und Yield", "Monte Carlo, Einflussstärken, Wafer-Karten", "Yield des Beschleunigungssensors"),
         (ORANGE, "5", "Piezo-Effekte", "Piezoresistiv, piezoelektrisch, Platten", "Drucksensor und AlN-Mikrospiegel"),
         (ORANGE, "6", "Drehrate", "Coriolis, Modenabstand, Quadratur", "Stimmgabel-Gyroskop (US 5,349,855)"),
         (VIOLET, "7", "Ausbau", "Nichtlinear, Kontakt, Optimierung", "DMD-Spiegel, Begleitbüchlein")]
    fig, ax = canvas(6.4, 8.9); y = 8.05
    ax.text(.25, 8.62, "Ausbaustufen", fontsize=15, weight="bold", va="center")
    ax.plot([.55, .55], [.5, 7.65], color="#c2c2c2", lw=3, zorder=0)
    for c, n, head, what, demo in S:
        ax.add_patch(Circle((.55, y-.42), .24, fc=c, ec="white", lw=2)); ax.text(.55, y-.43, n, color="white", weight="bold", ha="center", va="center")
        box(ax, 1, y-.92, 5.2, .96, c, head, f"{what}\n▶ {demo}"); y -= 1.04
    save(fig, "01_ausbaustufen")

# ---------------------------------------------------------------- 2 Architektur
def architecture():
    fig, ax = canvas(6.4, 7.9)
    ax.text(.25, 7.6, "Ein Parametersatz, eine Kette", fontsize=15, weight="bold", va="center")
    R = [(BLUE, "Design", "layout · elements", "Parameter, Elemente, Bauteil"),
         (BLUE, "Masken", "masks · drc", "GDSII/OASIS, Regeln, Maskensatz"),
         (YELLOW, "Prozess", "process · materials", "Schichten, Ätzen, Streuung → 3D-Geometrie"),
         (AQUA, "FEM", "mesh · fem", "Auslenkung, Spannung, Eigenfrequenz"),
         (ORANGE, "Wandler", "transducers · damping", "elektrostatisch, piezoresistiv, piezoelektrisch"),
         (VIOLET, "Sensor", "rom · devices", "Empfindlichkeit, Rauschen, Bandbreite"),]
    y = 6.35
    for i, (c, h, mod, t) in enumerate(R):
        box(ax, .3, y, 4.3, .82, c, h, t); ax.text(4.48, y+.68, mod, ha="right", va="top", fontsize=9, color=GREY, family="monospace")
        if i < 5: arrow(ax, (2.4, y), (2.4, y-.2))
        y -= 1.02
    box(ax, .3, .2, 5.8, .82, GREY, "Monte Carlo und Yield", "Ersatzmodelle, Verteilungen, Einflussstärken")
    ax.text(5.98, .88, "tolerancing", ha="right", va="top", fontsize=9, color=GREY, family="monospace")
    arrow(ax, (2.4, 1.25), (2.4, 1.02))
    ax.plot([5.4, 5.4], [1.02, 6.76], color=GREY, lw=1.6)
    for yy in (6.76, 4.72): arrow(ax, (5.4, yy), (4.6, yy))
    ax.text(5.55, 3.2, "Streuung zurück in Design und Prozess", rotation=90, va="center", fontsize=10, color=GREY)
    save(fig, "02_architektur")

# ---------------------------------------------------------------- 3 Prozess (kleiner Emulator)
MAT = {"Si": "#8a8f98", "Nitrid": "#00b894", "Poly0": "#9dc8f7", "Oxid1": "#fbdca0", "Poly1": "#257de0"}
def grow(x, h, d):
    """Isotrope Abscheidung: Hüllkurve von Kreisen mit Radius d auf der Oberfläche."""
    n = int(d/(x[1]-x[0])); out = h+d
    for k in range(-n, n+1):
        s = k*(x[1]-x[0]); out = np.maximum(out, np.interp(x+s, x, h)+np.sqrt(max(d*d-s*s, 0)))
    return out
def process():
    x = np.linspace(0, 40, 4001); h = np.zeros_like(x); L = []          # (Name, unten, oben)
    snap = []
    def dep(name, d):
        nonlocal h; new = grow(x, h, d); L.append([name, h.copy(), new]); h = new
    def etch(name, open_):
        nonlocal h
        for l in L:
            if l[0] == name: l[2] = np.where(open_, l[1], l[2])
        h = np.max([l[2] for l in L], axis=0)
    def shot(t): snap.append((t, [(n, a.copy(), b.copy()) for n, a, b in L]))
    dep("Nitrid", .6); dep("Poly0", .5); etch("Poly0", (x < 16) | (x > 34)); shot("1  Nitrid und Poly0")
    dep("Oxid1", 2.); shot("2  Opferoxid abscheiden")
    etch("Oxid1", (x > 5) & (x < 10)); shot("3  Anker ätzen")
    dep("Poly1", 2.); shot("4  Poly1 konform abscheiden")
    etch("Poly1", (x < 2.5) | (x > 36)); shot("5  Poly1 strukturieren")
    L[:] = [l for l in L if l[0] != "Oxid1"]; shot("6  Freiätzen: Balken ist frei")
    fig, axs = plt.subplots(3, 2, figsize=(6.4, 6.6), sharex=True, sharey=True)
    for ax, (t, ls) in zip(axs.flat, snap):
        ax.fill_between(x, -1, 0, color=MAT["Si"], lw=0)
        for n, a, b in ls: ax.fill_between(x, a, b, where=b > a+1e-9, color=MAT[n], lw=0)
        ax.set_title(t, fontsize=10.5); ax.set(xlim=(0, 40), ylim=(-1, 6)); ax.tick_params(length=0); ax.set_yticks([0, 2, 4])
    for ax in axs[-1]: ax.set_xlabel("x [µm]")
    for ax in axs[:, 0]: ax.set_ylabel("z [µm]")
    fig.legend([Rectangle((0, 0), 1, 1, color=c) for c in MAT.values()], MAT, loc="lower center", ncol=5, frameon=False, fontsize=9.5, handlelength=1.2, columnspacing=1.2)
    fig.suptitle("Prozessmodell: vom Schichtplan zum Querschnitt", x=.02, ha="left", fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, .05, 1, 1)); save(fig, "03_prozess")

# ---------------------------------------------------------------- 4 FEM
def fem():
    from probe import Model
    m = Model(); f, U = m.modes()
    b = m.b; nd = b.nodal_dofs; p = m.m.p; top = np.isclose(p[2], 2.)
    q = m.m.t[:, :]; quads = []
    for e in q.T:
        v = e[top[e]]; c = p[:2, v].mean(1); quads.append(v[np.argsort(np.arctan2(p[1, v]-c[1], p[0, v]-c[0]))])
    quads = np.array(quads)
    def draw(ax, u, val, amp, side=False):
        X = p+amp*u
        from matplotlib.collections import PolyCollection
        ax.add_collection(PolyCollection([np.c_[p[0, v], p[1, v]] for v in quads], fc="none", ec="#c2c2c2", lw=.4))
        pc = PolyCollection([np.c_[X[0, v], X[1, v]] for v in quads], array=val[quads].mean(1), cmap=SEQ, ec="face", lw=.3)
        ax.add_collection(pc); ax.set(xlim=(-210, 210), ylim=(-85, 85), aspect="equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        return pc
    from matplotlib.colors import LinearSegmentedColormap
    SEQ = LinearSegmentedColormap.from_list("s", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
    fig, axs = plt.subplots(4, 1, figsize=(6.4, 9.6))
    from probe import L as LB
    rects = [gdstk.rectangle((-50, -50), (50, 50))]+[gdstk.rectangle((s*50, y-1), (s*(50+LB), y+1)) for s in (-1, 1) for y in (-45, 45)]
    anchors = [gdstk.rectangle((s*200-8, y-8), (s*200+8, y+8)) for s in (-1, 1) for y in (-45, 45)]
    ax = axs[0]
    for g in gdstk.boolean(rects, [], "or"): ax.add_patch(Polygon(g.points, fc="#9dc8f7", ec=BLUE, lw=1))
    for g in anchors: ax.add_patch(Polygon(g.points, fc="#fbdca0", ec=YELLOW, lw=1))
    ax.set(xlim=(-210, 210), ylim=(-85, 85), aspect="equal"); ax.axis("off"); ax.set_title("Maske: Platte 100 × 100 µm an vier Balken, 150 × 2 × 2 µm")
    ax.text(0, 0, "Poly1", ha="center", va="center"); ax.text(200, 62, "Anker", ha="right", fontsize=10)
    share = [(U[nd[1], i]**2).sum()/(U[nd, i]**2).sum() for i in range(4)]; i = int(np.argmax(share))
    u = U[nd, i]; u = u/np.abs(u).max(); pc = draw(axs[1], u, np.linalg.norm(u, axis=0), 18)
    axs[1].set_title(f"Eigenmode in der Ebene: {f[i]/1e3:.1f} kHz"); cb = fig.colorbar(pc, ax=axs[1], shrink=.8, pad=.02); cb.set_label("|u| (normiert)"); cb.outline.set_visible(False)
    j = [k for k in range(4) if k != i][1]
    u = U[nd, j]; u = u/np.abs(u).max(); pc = draw(axs[2], u*0, u[2], 0); pc.set_cmap(DIV()); pc.set_clim(-1, 1)
    axs[2].set_title(f"Kippmode aus der Ebene: {f[j]/1e3:.1f} kHz"); cb = fig.colorbar(pc, ax=axs[2], shrink=.8, pad=.02); cb.set_label("u_z (normiert)"); cb.outline.set_visible(False)
    from skfem import LinearForm, Basis, ElementHex1
    from probe import RHO
    g = 1000*9.81e6; F = LinearForm(lambda v, _: RHO*g*v[1]).assemble(b); us = m.static(F); S = m.stress(us)
    vm = np.sqrt(.5*((S[0,0]-S[1,1])**2+(S[1,1]-S[2,2])**2+(S[2,2]-S[0,0])**2)+3*(S[0,1]**2+S[1,2]**2+S[0,2]**2))
    sb = Basis(m.m, ElementHex1(), intorder=4); vn = sb.project(vm)[sb.nodal_dofs[0]]
    un = us[nd]; print("1000 g: u", np.abs(un[1]).max(), "um, vM", vm.max(), "MPa")
    pc = draw(axs[3], un, np.maximum(vn, 0), 18/np.abs(un).max()); axs[3].set_title(f"Statisch bei 1000 g: {np.abs(un[1]).max():.1f} µm Auslenkung (überhöht)")
    cb = fig.colorbar(pc, ax=axs[3], shrink=.8, pad=.02); cb.set_label("v. Mises [MPa]"); cb.outline.set_visible(False)
    fig.tight_layout(); save(fig, "04_fem")
def DIV():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("d", [BLUE, "#efefef", "#ec4647"])

# ---------------------------------------------------------------- 5 Eigenspannung und Yield
def model():
    """Ersatzmodell f^2(w, s, E) aus den FEM-Läufen; gibt die normierte Frequenz als Funktion zurück."""
    d = np.load("probe.npz"); W, S, F = d["W"], d["S"], d["F"]
    ww, ss = np.meshgrid(W, S, indexing="ij"); ok = F > 0
    B = lambda w, s: np.stack([w**3, s*w, w**4, s*w**2], -1)
    y = (F/1e3)**2; c, *_ = np.linalg.lstsq(B(ww, ss)[ok]/y[ok][:, None], np.ones(ok.sum()), rcond=None)
    print("Ersatzmodell, größter Fehler in f:", np.abs(np.sqrt(B(ww, ss)[ok]@c)/np.sqrt(y[ok])-1).max())
    f2 = lambda w, s, e: (B(w, s*0)@c)*e+((B(w, s)-B(w, s*0))@c)
    straight = lambda z: np.sqrt(np.maximum(f2(2+SIG[0]*z[0], -10+SIG[1]*z[1], 1+SIG[2]*z[2]), 0)/f2(np.array(2.), np.array(-10.), 1))
    free = lambda z: np.sqrt(f2(2+SIG[0]*z[0], 0*z[1], 1+SIG[2]*z[2])/f2(np.array(2.), np.array(0.), 1))
    return d, free, straight
SIG = (.05, 10/3, .02)          # Linienbreite [µm], Eigenspannung [MPa], E-Modul (relativ)

def yield_():
    d, ffree, fstraight = model(); n = 200_000; z = np.random.default_rng(1).standard_normal((3, n))
    free, straight = ffree(z), fstraight(z)
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 7.4))
    ax = axs[0]; ss = np.linspace(-20, 20, 200); from probe import beam
    ax.axvspan(-20, 0, color=PALE[YELLOW], lw=0); ax.plot(ss, [beam(s0=v)/1e3 for v in ss], color=BLUE, lw=2, label="Balkentheorie")
    ax.plot(d["s"], d["fs"][:, 0]/1e3, "o", ms=8, color=ORANGE, mec="white", mew=1.5, label="3D-FEM")
    ax.text(-19.5, 52, "Spanne laut\nMUMPs-Handbuch", fontsize=9.5, va="top"); ax.legend(frameon=False, loc="lower right")
    ax.set(xlabel="Eigenspannung der Schicht [MPa]   (negativ = Druck)", ylabel="Eigenfrequenz [kHz]", ylim=(0, 58), xlim=(-20.6, 20.6)); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_title("Eigenspannung verschiebt den geraden Balken stark")
    ax = axs[1]; bins = np.linspace(.6, 1.4, 81); ax.axvspan(.9, 1.1, color="#f0f0f0", lw=0)
    for v, col, lab in ((free, BLUE, "spannungsfreie Aufhängung"), (straight, ORANGE, "gerade Balken")):
        yl = np.mean(abs(v-1) < .1); print(lab, yl, v.std())
        ax.hist(v, bins, histtype="step", lw=2, color=col, weights=np.full(n, 100/n), label=f"{lab}: Yield {100*yl:.0f} %")
    ax.set(xlabel="Eigenfrequenz / Sollwert", ylabel="Anteil je 1 % Breite [%]", xlim=(.6, 1.4)); ax.set_title("Yield für ±10 % Frequenztoleranz (simuliert)")
    ax.set_ylim(0, ax.get_ylim()[1]*1.35); ax.legend(frameon=False, loc="upper left")
    ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); fig.tight_layout(); save(fig, "05_yield")

# ---------------------------------------------------------------- 6 Elemente
R = lambda x, y, w, h: gdstk.rectangle((x-w/2, y-h/2), (x+w/2, y+h/2))
def put(ax, polys, fc="#9dc8f7", ec=BLUE, merge=True):
    for g in (gdstk.boolean(polys, [], "or") if merge else polys): ax.add_patch(Polygon(g.points, fc=fc, ec=ec, lw=.8))
def anc(ax, polys): put(ax, polys, "#fbdca0", YELLOW)
def comb(x0, y0, n, pitch, w, ln, up=1, off=0):
    return [R(x0+(i-(n-1)/2)*pitch+off, y0+up*ln/2, w, ln) for i in range(n)]
def elements():
    def crab(ax):
        put(ax, [R(0, 0, 34, 34)]+[R(sx*30, sy*15, 28, 1.8) for sx in (-1, 1) for sy in (-1, 1)]+[R(sx*44, sy*27, 1.8, 26) for sx in (-1, 1) for sy in (-1, 1)])
        anc(ax, [R(sx*44, sy*42, 8, 8) for sx in (-1, 1) for sy in (-1, 1)])
    def fold(ax):
        put(ax, [R(0, 0, 60, 16)]+[R(sx*a, sy*24, 1.8, 36) for sx in (-1, 1) for a in (24,) for sy in (-1, 1)]+[R(sx*12, sy*29, 1.8, 26) for sx in (-1, 1) for sy in (-1, 1)]+[R(sx*18, sy*42, 14, 3) for sx in (-1, 1) for sy in (-1, 1)])
        anc(ax, [R(sx*12, sy*15, 7, 6) for sx in (-1, 1) for sy in (-1, 1)])
    def serp(ax):
        p = [R(0, 36-i*12, 50, 2) for i in range(7)]+[R((24 if i % 2 else -24), 30-i*12, 2, 14) for i in range(6)]
        put(ax, p+[R(24, 41, 2, 10)]+[R(-24, -41, 2, 10)]); anc(ax, [R(24, 45, 10, 8), R(-24, -45, 10, 8)])
    def combd(ax):
        put(ax, [R(0, 34, 90, 10)]+comb(0, 29, 8, 11, 3, 38, -1)); anc(ax, [R(0, -34, 90, 10)]+comb(0, -29, 7, 11, 3, 38, 1))
    def para(ax):
        put(ax, [R(0, 0, 10, 90)]+[R(20, y, 32, 2.5) for y in (-32, 0, 32)]); anc(ax, [R(30, y+4.5, 32, 2.5) for y in (-32, 0, 32)]+[R(46, 0, 5, 84)])
        put(ax, [R(-20, y, 32, 2.5) for y in (-32, 0, 32)]); anc(ax, [R(-30, y+4.5, 32, 2.5) for y in (-32, 0, 32)]+[R(-46, 0, 5, 84)])
    def tors(ax):
        put(ax, [R(0, 0, 54, 54), R(0, 0, 3, 88)]); anc(ax, [R(0, 43, 16, 9), R(0, -43, 16, 9)])
    def perf(ax):
        put(ax, [R(0, 0, 84, 84)]); put(ax, [R(-30+i*15, -30+j*15, 6, 6) for i in range(5) for j in range(5)], "white")
    def rotor(ax):
        put(ax, [gdstk.ellipse((0, 0), 42)]); put(ax, [gdstk.ellipse((0, 0), 35)], "white"); put(ax, [gdstk.ellipse((0, 0), 7)]+[gdstk.rectangle((5, -1), (35.5, 1)).rotate(a) for a in np.arange(4)*np.pi/2+np.pi/4]); anc(ax, [gdstk.ellipse((0, 0), 5)])
    def guck(ax):
        put(ax, [gdstk.rectangle((-46, -1.2), (46, 1.2)), gdstk.ellipse((0, 0), 20, inner_radius=17.5)]); anc(ax, [R(-44, 0, 8, 12), R(44, 0, 8, 12)])
    def membr(ax):
        put(ax, [R(0, 0, 84, 84)], "#e3effc"); put(ax, [R(0, 0, 62, 62)])
        put(ax, [R(0, 28, 12, 2.5), R(0, -28, 12, 2.5), R(28, 0, 12, 2.5), R(-28, 0, 12, 2.5)], ORANGE, ORANGE)
    def pads(ax):
        for i in (-28, 0, 28): put(ax, [R(i, 20, 20, 20), R(i, -14, 3, 50)], "#fbdca0", YELLOW)
    def marks(ax):
        put(ax, [R(-20, 10, 34, 6), R(-20, 10, 6, 34)], ORANGE, ORANGE)
        put(ax, [R(8+i*5, -28, 2, 20 if i % 4 == 0 else 12) for i in range(8)]+[R(-36+i*5, -28, 2, 12) for i in range(7)]); put(ax, [R(25, 15, 20, 20)], "none", BLUE)
    items = [("Gefaltete Feder", fold), ("Krabbenbein", crab), ("Mäanderfeder", serp), ("Torsionsbalken", tors), ("Kammantrieb", combd), ("Plattenkamm", para),
             ("Lochplatte", perf), ("Membran + Widerstände", membr), ("Radfeder", rotor), ("Guckel-Ring", guck), ("Bondpads", pads), ("Justiermarken", marks)]
    fig, axs = plt.subplots(4, 3, figsize=(6.4, 8.9))
    for ax, (t, fn) in zip(axs.flat, items):
        fn(ax); ax.set(xlim=(-52, 52), ylim=(-52, 52), aspect="equal"); ax.axis("off"); ax.set_title(t, fontsize=10, loc="center")
    fig.legend([Rectangle((0, 0), 1, 1, fc=f, ec=e) for f, e in (("#9dc8f7", BLUE), ("#fbdca0", YELLOW), (ORANGE, ORANGE))], ["beweglich / Struktur", "fest / Metall", "Widerstand, Marke"], loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle("Elementbibliothek: erste zwölf Bausteine", x=.02, ha="left", fontsize=13, weight="bold"); fig.tight_layout(rect=(0, .035, 1, 1)); save(fig, "06_elemente")

# ---------------------------------------------------------------- 7 Beispiele
def examples():
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 7.5))
    a = axs[0, 0]
    put(a, [R(0, 0, 12, 76)]+[R(sx*18, y, 26, 1.8) for sx in (-1, 1) for y in np.arange(-24, 25, 12)]+[R(0, sy*38, 80, 1.8) for sy in (-1, 1)])
    anc(a, [R(sx*42, sy*38, 8, 8) for sx in (-1, 1) for sy in (-1, 1)]+[R(sx*27, y+o, 26, 1.8) for sx in (-1, 1) for y in np.arange(-24, 25, 12) for o in (-3.5, 3.5)])
    a.annotate("", (0, 20), (0, -20), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.6))
    a = axs[0, 1]
    for s in (-1, 1):
        put(a, [R(s*22, 0, 24, 30)]+[R(s*(22+d), sy*24, 1.6, 20) for d in (-9, 9) for sy in (-1, 1)]+comb(s*22, 0, 0, 1, 1, 1)+[R(s*36, y, 5, 1.6) for y in np.arange(-12, 13, 6)])
        anc(a, [R(s*43, 0, 5, 30)]+[R(s*39, y, 5, 1.6) for y in np.arange(-9, 10, 6)]+[R(s*5, 0, 4, 24)])
        put(a, [R(0, s*35, 64, 3)]); a.annotate("", (s*30, 0), (s*14, 0), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.6))
        put(a, [R(0, s*40, 1.6, 8)]); anc(a, [R(0, s*46, 12, 6)])
    a = axs[1, 0]
    a.add_patch(Polygon([(-46, -34), (-46, 10), (46, 10), (46, -34), (38, -34), (24, 4), (-24, 4), (-38, -34)], fc="#9dc8f7", ec=BLUE, lw=.8))
    put(a, [R(s*21, 9, 8, 2.5) for s in (-1, 1)], ORANGE, ORANGE); xs = np.linspace(-24, 24, 60); a.plot(xs, 7-7*(1-(xs/24)**2)**2, color=INK, lw=1.2, ls="--")
    for q in np.linspace(-20, 20, 5): a.annotate("", (q, 13), (q, 30), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    a.text(0, 34, "Druck p", ha="center", fontsize=10); a.text(0, -22, "Membran", ha="center", fontsize=10)
    a = axs[1, 1]
    put(a, [gdstk.ellipse((0, 0), 22)]+[R(s*29, 0, 18, 2) for s in (-1, 1)]); put(a, [R(s*38, 0, 3, 60) for s in (-1, 1)]); anc(a, [R(s*40, sy*34, 16, 10) for s in (-1, 1) for sy in (-1, 1)])
    put(a, [R(s*38, sy*16, 8, 22) for s in (-1, 1) for sy in (-1, 1)], ORANGE, ORANGE); a.plot([-50, 50], [0, 0], color=INK, lw=1, ls="-.")
    for ax, t, c in zip(axs.flat, ("Beschleunigung", "Drehrate", "Druck", "Mikrospiegel"),
        ("Analog Devices, US 5,345,824\n56 Zellen, rund 0,1 pF", "Draper, US 5,349,855\nModenabstand etwa 5 %", "Tran et al. 2018\n2900 µm Membran, 16 µm dick", "Meinel et al. 2020, AlN\nØ 0,7 mm, Kippmode 14,1 kHz")):
        ax.set(xlim=(-52, 52), ylim=(-52, 52), aspect="equal"); ax.axis("off"); ax.set_title(t, loc="center"); ax.text(0, -56, c, ha="center", va="top", fontsize=9, color=GREY)
    fig.suptitle("Vier Referenzdesigns (Prinzipskizzen)", x=.02, ha="left", fontsize=13, weight="bold"); fig.subplots_adjust(.02, .1, .98, .88, .08, .32); save(fig, "07_beispiele")

# ---------------------------------------------------------------- 8 Wandler
def transducers():
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 6.6))
    a = axs[0, 0]; put(a, [R(0, 14, 70, 6)]); anc(a, [R(0, -14, 70, 6)]); a.annotate("", (0, 10), (0, -10), arrowprops=dict(arrowstyle="<->", color=INK)); a.text(4, 0, "Spalt g", va="center", fontsize=10)
    a = axs[0, 1]; put(a, [R(-40, -6, 12, 40)], "#c2c2c2", GREY); u = np.linspace(0, 1, 40); yb = -14*u**2
    a.fill_between(-34+74*u, yb-4, yb+4, fc="#9dc8f7", ec=BLUE); a.plot(-32+16*u, 4.6-14*(u*.2)**2, color=ORANGE, lw=5); a.annotate("", (40, -32), (40, -18), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5)); a.text(-28, 12, "Widerstand R", fontsize=10)
    a = axs[1, 0]; put(a, [R(0, -8, 80, 12)]); put(a, [R(0, 3, 80, 8)], "#c9bff5", VIOLET); put(a, [R(0, 8.5, 80, 2), R(0, -1.2, 80, 1.6)], "#fbdca0", YELLOW); a.text(0, 3, "AlN / PZT", ha="center", va="center", fontsize=9.5); a.text(0, -8.5, "Silizium", ha="center", va="center", fontsize=9.5); a.text(0, 16, "Spannung V", ha="center", fontsize=10)
    a = axs[1, 1]; x = np.linspace(0, 1, 200); v = np.sqrt(6.75*x*(1-x)**2); s = x <= 1/3
    a.plot(v[s], x[s], color=BLUE, lw=2.2); a.plot(v[~s], x[~s], color=BLUE, lw=1.6, ls=":"); a.plot([1], [1/3], "o", ms=8, color=ORANGE, mec="white"); a.text(.72, .3, "Pull-in\nbei x = g/3", ha="right", fontsize=10, va="bottom"); a.text(.28, .9, "instabil", fontsize=10)
    a.set(xlabel="V / V_pull-in", ylabel="Auslenkung x / g", xlim=(0, 1.1), ylim=(0, 1.02)); a.grid(color=GRID)
    for ax, t, c in zip(axs.flat[:3], ("Elektrostatisch", "Piezoresistiv", "Piezoelektrisch"), (r"$C=\varepsilon A/g$,  $F=\varepsilon AV^2/2g^2$", r"$\Delta R/R=\pi_l\sigma_l+\pi_t\sigma_t$", r"$D=e\,S+\varepsilon E$,  $T=c\,S-e^{T}E$")):
        ax.set(xlim=(-50, 50), ylim=(-50, 50), aspect="equal"); ax.axis("off"); ax.set_title(t, loc="center"); ax.text(0, -44, c, ha="center", fontsize=11)
    axs[1, 1].set_title("Pull-in der Plattenkapazität", loc="center")
    fig.suptitle("Wandlermodelle", x=.02, ha="left", fontsize=13, weight="bold"); fig.tight_layout(); save(fig, "08_wandler")

# ---------------------------------------------------------------- 9 Einflussstärken
def influence():
    _, free, straight = model(); n = 200_000; rng = np.random.default_rng(2); A, Bz = rng.standard_normal((2, 3, n))
    names = ["Linienbreite\n±0,15 µm (3σ)", "Eigenspannung\n±10 MPa (3σ)", "E-Modul\n±6 % (3σ)"]
    ok = lambda v: 100*np.mean(abs(v-1) < .1)
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 7.2)); yy = np.arange(3)[::-1]
    for fn, c, lab, o in ((straight, ORANGE, "gerade Balken", .19), (free, BLUE, "spannungsfreie Aufhängung", -.19)):
        fa, fb = fn(A), fn(Bz); T = []
        for i in range(3):
            C = A.copy(); C[i] = Bz[i]; T.append(50*np.mean((fa-fn(C))**2)/fa.var())       # Jansen: Gesamtanteil
        print(lab, "Gesamtanteile [%]", np.round(T, 1), "Yield", ok(fa))
        axs[0].barh(yy+o, T, .34, color=c, label=lab)
        for y, t in zip(yy+o, T): axs[0].text(t+1.5, y, f"{t:.0f} %", va="center", fontsize=10)
    axs[0].set_yticks(yy, names); axs[0].set(xlim=(0, 112), xlabel="Anteil an der Varianz der Eigenfrequenz [%]"); axs[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .02), fontsize=10)
    axs[0].set_title("Einflussstärken: woher kommt die Streuung?")
    base = ok(straight(A)); Y = [base]
    for i in range(3): C = A.copy(); C[i] *= .5; Y.append(ok(straight(C)))
    print("Yield bei halber Streuung", np.round(Y, 1)); yy = np.arange(4)[::-1]
    axs[1].barh(yy, Y, .5, color=["#c2c2c2"]+[ORANGE]*3); axs[1].set_yticks(yy, ["Ausgangslage", "Linienbreite\nhalbiert", "Eigenspannung\nhalbiert", "E-Modul\nhalbiert"])
    for y, t in zip(yy, Y): axs[1].text(t+1.5, y, f"{t:.0f} %", va="center", fontsize=10)
    axs[1].set(xlim=(0, 112), xlabel="Yield der geraden Balken, ±10 % Frequenztoleranz [%]"); axs[1].set_title("Was bringt es, eine Streuung zu halbieren?")
    for a in axs: a.tick_params(axis="y", length=0, labelcolor=INK); a.grid(axis="x", color=GRID, lw=.8); a.set_axisbelow(True)
    fig.tight_layout(); save(fig, "09_einflussstaerken")

# ---------------------------------------------------------------- 10 Schnittstellen
def interfaces():
    fig, ax = canvas(6.4, 7.6); ax.text(.25, 7.3, "Modular: jede Stufe ist austauschbar", fontsize=14, weight="bold", va="center")
    ax.text(.25, 6.95, "Datentyp im Kern", fontsize=10, color=GREY); ax.text(3.05, 6.95, "Format und Gegenstelle", fontsize=10, color=GREY)
    R = [(BLUE, "Layout", "Polygone je Ebene", "GDSII, OASIS", "KLayout, gdsfactory, Foundry"),
         (YELLOW, "Prozess", "Schichtplan, Streuung", "YAML / JSON", "eigene PDKs, ViennaPS"),
         (AQUA, "Geometrie", "Körper je Material", "STEP", "FreeCAD, build123d, Kauf-CAD"),
         (AQUA, "Netz und Felder", "Knoten, u, Spannung", "MSH, INP, VTU", "Gmsh, CalculiX, Abaqus, ParaView"),
         (ORANGE, "Reduziertes Modell", "M, D, K, Kapazitäten", "SPICE, Verilog-A, FMU", "ngspice, Simulink, Systemsimulation"),
         (VIOLET, "Stichproben", "Parameter und Ergebnis", "CSV, Parquet", "SALib, pandas, optiSLang, JMP")]
    y = 5.95
    for c, h, t, f, g in R:
        box(ax, .25, y, 2.25, .82, c, h, t); ax.annotate("", (3.0, y+.41), (2.5, y+.41), arrowprops=dict(arrowstyle="<|-|>", color=GREY, lw=1.6, shrinkA=0, shrinkB=0))
        box(ax, 3.0, y, 3.15, .82, GREY, f, g); y -= 1.0
    ax.text(.25, .5, "Spiegelverformung geht zusätzlich direkt an pyoptics (Wellenfront, Scan).", fontsize=10)
    save(fig, "10_schnittstellen")

if __name__ == "__main__":
    for f in (roadmap, architecture, process, fem, yield_, elements, examples, transducers, influence, interfaces): f()
