"""Figures of the first read, taken out of the notebooks.

    python scripts/make_booklet.py           # docs/booklet/*.png

The text is docs/booklet.md. A figure ``booklet/502_4.png`` is the picture number 4, counted from 0, that notebook
502 (yield of the accelerometer) holds as output. The documentation takes the figures in the same way on every build, so
they are not stored a second time. The full book has its own folder, book/.
"""

import base64
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT/"docs"/"booklet.md"


def pictures(number):
    """PNG outputs of a notebook, in order."""
    path, = (ROOT/"notebooks").glob(f"{number}_*.ipynb")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return [base64.b64decode(o["data"]["image/png"]) for c in cells for o in c.get("outputs", []) if "image/png" in o.get("data", {})]


def wanted():
    """Figures that the text names: (notebook, number of the picture)."""
    return [(n, int(k)) for n, k in re.findall(r"\(booklet/(\d{3})_(\d+)\.png\)", TEXT.read_text(encoding="utf-8"))]


def write_figures(folder=ROOT/"docs"/"booklet"):
    """Write the figures that the text needs."""
    folder.mkdir(exist_ok=True)
    for n, k in wanted():
        (folder/f"{n}_{k}.png").write_bytes(pictures(n)[k])


if __name__ == "__main__":
    write_figures()
