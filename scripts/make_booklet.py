"""Booklet: figures out of the notebooks, and the PDF.

    python scripts/make_booklet.py           # docs/booklet/*.png and docs/_static/mems-sim-booklet.pdf

The text is docs/booklet.md. A figure ``booklet/502_4.png`` is the picture number 4, counted from 0, that notebook
502 (yield of the accelerometer) holds as output. The documentation takes the figures in the same way on every build, so
they are not stored a second time. The PDF needs pandoc and Chromium.
"""

import base64
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT = ROOT/"docs"/"booklet.md"
PDF = ROOT/"docs"/"_static"/"mems-sim-booklet.pdf"
SITE = "https://aeberspaecher.github.io/mems-sim/"

STYLE = """
@page { size: A4; margin: 19mm 20mm 18mm; @bottom-center { content: counter(page); font: 9pt Inter, Helvetica, Arial, sans-serif; color: #777; } }
@page :first { @bottom-center { content: ""; } }
body { font: 10.5pt/1.5 Inter, "Helvetica Neue", Helvetica, Arial, sans-serif; color: #1a1a1a; }
h1 { font-size: 30pt; line-height: 1.12; margin: 42mm 0 4mm; }
h2 { font-size: 16pt; margin: 9mm 0 2mm; break-after: avoid; color: #1f5fb0; }
p { margin: 0 0 2.6mm; orphans: 3; widows: 3; }
figure { margin: 4mm 0 5mm; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 74mm; }
figure img[src*="200_1"] { max-height: 125mm; }
#cover img { max-width: 100%; margin-top: 12mm; }
figcaption { font-size: 9pt; color: #555; margin-top: 1mm; }
table { border-collapse: collapse; width: 100%; margin: 3mm 0 5mm; font-size: 9.5pt; break-inside: avoid; }
th { text-align: left; border-bottom: 1.2pt solid #1a1a1a; padding: 1.2mm 2mm 1.2mm 0; }
td { border-bottom: .5pt solid #ccc; padding: 1.2mm 2mm 1.2mm 0; vertical-align: top; }
pre { background: #f4f5f7; padding: 3mm 4mm; font-size: 9pt; line-height: 1.4; break-inside: avoid; }
a { color: #1f5fb0; text-decoration: none; }
math { font-size: 112%; }
math[display="block"] { margin: 3.5mm 0; font-size: 122%; }
#cover { break-after: page; }
"""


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


def write_pdf():
    """Typeset the text with pandoc and print it with Chromium."""
    write_figures()
    text = re.sub(r"```\{raw\} html.*?```\n", "", TEXT.read_text(encoding="utf-8"), flags=re.S)
    text = re.sub(r"\((notebooks/[^)]+)\.ipynb\)", rf"({SITE}\1.html)", text)
    head, rest = text.split("\n## 1.", 1)
    cover = head + "\n\n![](images/readme_overview.png)\n"
    text = f"::: {{#cover}}\n{cover}\n:::\n\n## 1.{rest}"
    page = TEXT.parent/"_booklet.html"
    subprocess.run(["pandoc", "-f", "markdown", "-t", "html5", "--mathml", "-o", str(page)],
                   input=text, text=True, check=True)
    page.write_text(f"<!doctype html><html lang='en'><meta charset='utf-8'><title>One sensor, from idea to yield</title><style>{STYLE}</style>"
                    + page.read_text(encoding="utf-8") + "</html>", encoding="utf-8")
    PDF.parent.mkdir(exist_ok=True)
    browser = os.environ.get("CHROMIUM") or next(filter(None, map(shutil.which, ("chromium", "chromium-browser", "google-chrome"))), None)
    if browser is None:
        raise SystemExit("no Chromium found; give its path in the variable CHROMIUM")
    subprocess.run([browser, "--headless", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={PDF}", page.as_uri()], check=True,
                   capture_output=True)
    page.unlink()


if __name__ == "__main__":
    write_figures() if "--figures" in sys.argv else write_pdf()
