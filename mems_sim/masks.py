"""The mask set of a wafer: dies, streets, alignment marks, mask frames.

`MaskSet` places dies on a wafer, adds alignment marks for every pair of
layers and writes

- one GDSII or OASIS file with the whole wafer, built from cells, so that
  the file stays small,
- one file per mask with its title and the chrome already in the right tone,
- a list of the masks for the order (``masks.json``).

Masks are laid out as seen on the wafer from the front. Shops usually want
the chrome side down: the option `mirror` turns the single masks over. A
back side mask is always turned over, because it is used from behind.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import gdstk
import numpy as np

from . import drc
from .elements import alignment_cross, label, vernier
from .layout import Layout, boolean, rect, write_library


@dataclass
class MaskSet:
    """Dies on a wafer.

    Parameters
    ----------
    process : Process
        Gives the layers, their numbers and which masks are dark.
    die : (float, float)
        Size of a die [µm].
    street : float
        Width of the dicing street [µm].
    wafer : float
        Diameter of the wafer [µm].
    edge : float
        Width of the unused edge [µm].
    name : str
        Name of the mask set, written on the masks.
    """

    process: object
    die: tuple = (2000.0, 2000.0)
    street: float = 100.0
    wafer: float = 100e3
    edge: float = 5e3
    name: str = "MEMS"
    designs: list = field(default_factory=list)

    def add(self, layout, name=None, share=1):
        """Add a design, centred on its die.

        Parameters
        ----------
        layout : Layout
            The design.
        name : str, optional
            Name of the cell, by default that of the layout.
        share : int
            How often it appears in the repeating order of the dies.
        """
        x0, y0, x1, y1 = layout.bbox
        if x1 - x0 > self.die[0] or y1 - y0 > self.die[1]:
            raise ValueError(f"the design is {x1 - x0:.0f} x {y1 - y0:.0f} µm, the die only "
                             f"{self.die[0]:.0f} x {self.die[1]:.0f} µm")
        name = name or layout.name
        if name in [d[0] for d in self.designs]:
            raise ValueError(f"there is already a design {name!r}")
        self.designs.append((name, layout.transformed(-(x0 + x1)/2, -(y0 + y1)/2).renamed(name), share))

    @property
    def pitch(self):
        """Distance of the dies along x and y [µm]."""
        return np.add(self.die, self.street)

    def sites(self):
        """Dies that lie completely on the usable wafer.

        Returns
        -------
        xy : ndarray, shape (n, 2)
            Centres [µm], without the two alignment sites.
        marks : ndarray, shape (2, 2)
            Centres of the alignment sites left and right [µm].
        """
        R = self.wafer/2 - self.edge
        px, py = self.pitch
        nx, ny = int(R//px) + 1, int(R//py) + 1
        i, j = np.meshgrid(np.arange(-nx, nx + 1), np.arange(-ny, ny + 1), indexing="ij")
        xy = np.c_[i.ravel()*px, j.ravel()*py]
        fits = np.hypot(np.abs(xy[:, 0]) + self.die[0]/2, np.abs(xy[:, 1]) + self.die[1]/2) <= R
        xy = xy[fits]
        row = np.abs(xy[:, 1]) < 1e-9
        if row.sum() < 2:
            raise ValueError("the wafer is too small for two alignment sites")
        right = xy[row, 0].max()*0.75//px*px
        marks = np.array([[-right, 0.0], [right, 0.0]]) if right else np.array([[-px, 0.0], [px, 0.0]])
        keep = (np.abs(xy[:, None] - marks[None]).max(2) > 1e-6).all(1)
        return xy[keep], marks

    def assignment(self):
        """Which design sits on which site.

        Returns
        -------
        design : ndarray of int
            Index into `designs` for each site.
        """
        order = np.repeat(np.arange(len(self.designs)), [d[2] for d in self.designs])
        return order[np.arange(len(self.sites()[0])) % len(order)]

    def marks(self):
        """Alignment marks of all layers against the first one used.

        Returns
        -------
        layout : Layout
            A cross and two verniers (x and y) per layer, with names.
        """
        layers = [k for k in self.process.layermap if any(k in (getattr(s, "mask", None),) for s in self.process.steps)]
        base, out = layers[0], Layout()
        others = layers[1:]
        cols = int(np.ceil(np.sqrt(len(others))))
        for n, k in enumerate(others):
            x, y = (n % cols)*420.0, -(n//cols)*330.0
            out += alignment_cross(x, y, inner=base, outer=k).layout
            v = vernier(0, 0, width=5.0, pitch=12.0, lower=base, upper=k).layout
            out += v.transformed(x + 170, y + 40) + v.transformed(x + 170, y - 50, np.pi/2)
            out += label(f"{base}-{k}", x - 70, y + 90, 16, base).layout
        x0, y0, x1, y1 = out.bbox
        return out.transformed(-(x0 + x1)/2, -(y0 + y1)/2).renamed("MARKS")

    def check(self):
        """Design rules of all designs.

        Returns
        -------
        violations : dict of str to list of drc.Violation
            Only designs with violations.
        """
        out = {name: drc.check(layout, self.process) for name, layout, _ in self.designs}
        return {k: v for k, v in out.items() if v}

    def library(self):
        """The wafer as a gdstk library.

        Returns
        -------
        lib : gdstk.Library
            Top cell ``"WAFER"`` with references to the designs; the
            outline of wafer and dies is on layer 1000.
        """
        lib = gdstk.Library("mems-sim", unit=1e-6, precision=1e-9)
        xy, marks = self.sites()
        top = gdstk.Cell("WAFER")
        which = self.assignment()
        outline = gdstk.Cell("DIE_OUTLINE")
        w, h = self.die
        outline.add(gdstk.FlexPath([(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2), (-w/2, -h/2)], 2.0, layer=1000))
        lib.add(outline)
        for i, (name, layout, _) in enumerate(self.designs):
            cell = layout.cell(self.process.layermap)
            cell.add(gdstk.Reference(outline))
            lib.add(cell)
            top.add(*(gdstk.Reference(cell, tuple(p)) for p in xy[which == i]))
        cell = self.marks().cell(self.process.layermap)
        lib.add(cell)
        top.add(*(gdstk.Reference(cell, tuple(p)) for p in marks))
        top.add(gdstk.ellipse((0, 0), self.wafer/2, inner_radius=self.wafer/2 - 20, tolerance=5, layer=1000))
        lib.add(top)
        return lib

    def masks(self):
        """What to order.

        Returns
        -------
        masks : list of dict
            Name, layer, tone and use of each mask in the order of the
            process.
        """
        used = {k for _, lay, _ in self.designs for k in lay.layers if lay[k]}
        out = []
        for s in self.process.steps:
            for k in (getattr(s, "mask", None), getattr(s, "holes", None)):
                if k is None:
                    continue
                out.append({"mask": k, "layer": list(self.process.layermap[k]),
                            "tone": "dark" if k in self.process.dark else "clear",
                            "side": s.side, "films": list(s.films), "used": k in used,
                            "drawn": "openings in the film" if k in self.process.dark else "film that remains"})
        return out

    def write(self, folder, mirror=False, suffix=".gds", single=True):
        """Write all files.

        Parameters
        ----------
        folder : str or Path
            Folder, made if necessary.
        mirror : bool
            Turn the single front side masks over (chrome down).
        suffix : {".gds", ".oas"}
            File format.
        single : bool
            Write a file per mask as well.

        Returns
        -------
        files : list of Path
            What was written.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        lib = self.library()
        out = [write_library(lib, folder/f"{self.name}_wafer{suffix}")]
        plan = self.masks()
        if single:
            for n, m in enumerate(plan, 1):
                if m["used"]:
                    path = folder/f"{self.name}_{n:02d}_{m['mask']}{suffix}"
                    out.append(write_library(self._single(lib, m, mirror), path))
                    m["file"] = path.name
        xy, _ = self.sites()
        which = self.assignment()
        info = {"name": self.name, "process": self.process.name, "wafer_um": self.wafer, "die_um": list(self.die),
                "street_um": self.street, "dies": {d[0]: int((which == i).sum()) for i, d in enumerate(self.designs)},
                "sites": len(xy), "mirrored": bool(mirror), "masks": plan}
        path = folder/f"{self.name}_masks.json"
        path.write_text(json.dumps(info, indent=1), encoding="utf-8")
        return out + [path]

    def _single(self, lib, m, mirror):
        """One mask: the layer on layer 1, title and corner marks."""
        layer, datatype = m["layer"]
        new = gdstk.Library("mems-sim", unit=1e-6, precision=1e-9)
        cells = {}
        for c in lib.cells:
            if c.name in ("WAFER", "DIE_OUTLINE"):
                continue
            q = gdstk.Cell(c.name)
            q.add(*(gdstk.Polygon(p.points, 1) for p in c.get_polygons(layer=layer, datatype=datatype)))
            cells[c.name] = q
            new.add(q)
        wafer = gdstk.Cell("LAYOUT")
        for r in {c.name: c for c in lib.cells}["WAFER"].references:
            wafer.add(gdstk.Reference(cells[r.cell.name], r.origin))
        new.add(wafer)
        top = gdstk.Cell(f"MASK_{m['mask']}")
        flip = mirror != (m["side"] == "back")
        top.add(gdstk.Reference(wafer, rotation=np.pi if flip else 0, x_reflection=flip))
        R = self.wafer/2
        title = label(f"{self.name}  {m['mask']}  {m['tone']} field", -0.9*R, R + 3e3, 2.5e3, "t").layout["t"]
        corners = [rect(a*(R + 5e3), b*(R + 5e3), *s) for a in (-1, 1) for b in (-1, 1) for s in ((2e3, 200), (200, 2e3))]
        top.add(*(gdstk.Polygon(p, 1) for p in title + boolean(corners, [], "or")))
        new.add(top)
        return new
