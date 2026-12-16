"""Build the presentation (PowerPoint + PDF) from slides.html.

Each <section class="slide"> in slides.html is rendered to a PNG with headless Firefox
(slides.html#render-N shows only slide N), then:

* build/slides/TrustFed-IoV.pptx : one full-bleed picture per slide at 10 in x 7.5 in (4:3,
  the department format), with the slide's <aside class="notes"> as speaker notes;
* build/slides/TrustFed-IoV.pdf  : the same pages as a PDF.

Usage::

    python paper/slides/build_slides.py            # all slides
    python paper/slides/build_slides.py --only 3 9 # re-render selected slides, then rebuild

Requirements: Firefox, and python-pptx + Pillow in the project's virtual environment.
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Inches

HERE = Path(__file__).resolve().parent
SRC = HERE / "slides.html"
OUT = HERE.parent / "build" / "slides"
NAME = "TrustFed-IoV"
WIDTH, HEIGHT = 960, 720  # CSS px = 10 in x 7.5 in at 96 dpi
SCALE = 2  # render at 2x for crisp text when projected


def parse_slides(text: str) -> list[dict]:
    """Title and speaker notes of every slide, in order."""
    slides = []
    for m in re.finditer(r'<section class="slide[^"]*"([^>]*)>(.*?)</section>', text, re.S):
        title = re.search(r'data-title="([^"]*)"', m.group(1))
        notes = re.search(r'<aside class="notes">(.*?)</aside>', m.group(2), re.S)
        plain = re.sub(r"<[^>]+>", "", notes.group(1)) if notes else ""
        slides.append(
            {
                "title": html.unescape(title.group(1)) if title else "",
                "notes": " ".join(html.unescape(plain).split()),
            }
        )
    return slides


def find_firefox() -> str:
    for name in ("firefox", "firefox-esr"):
        path = shutil.which(name)
        if path:
            return path
    sys.exit("Firefox not found: it is needed to render the slides.")


def render(index: int, firefox: str, profile: Path, png: Path) -> None:
    """Screenshot slide `index` (1-based) of slides.html into `png`."""
    url = f"{SRC.as_uri()}#render-{index}"
    cmd = [
        firefox,
        "--headless",
        "--no-remote",
        "--profile",
        str(profile),
        f"--window-size={WIDTH},{HEIGHT}",
        "--screenshot",
        str(png),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if not png.exists():
        sys.exit(f"slide {index}: Firefox produced no screenshot\n{res.stderr[-2000:]}")
    with Image.open(png) as im:
        size = im.size
    expected = (WIDTH * SCALE, HEIGHT * SCALE)
    if size != expected:
        with Image.open(png) as im:
            im.convert("RGB").resize(expected, Image.LANCZOS).save(png)


def make_profile(root: Path) -> Path:
    """A throw-away Firefox profile that renders at SCALE device pixels per CSS pixel."""
    profile = root / "profile"
    profile.mkdir(parents=True, exist_ok=True)
    (profile / "user.js").write_text(
        f'user_pref("layout.css.devPixelsPerPx", "{SCALE}.0");\n'
        'user_pref("browser.shell.checkDefaultBrowser", false);\n'
        'user_pref("datareporting.policy.dataSubmissionEnabled", false);\n',
        encoding="utf-8",
    )
    return profile


def build_pptx(pngs: list[Path], slides: list[dict], path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    for png, meta in zip(pngs, slides):
        slide = prs.slides.add_slide(blank)
        pic = slide.shapes.add_picture(str(png), 0, 0, width=prs.slide_width, height=prs.slide_height)
        pic.name = meta["title"] or png.stem
        pic._element.nvPicPr.cNvPr.set("descr", meta["title"])  # alt text
        if meta["notes"]:
            slide.notes_slide.notes_text_frame.text = meta["notes"]
    prs.core_properties.title = NAME
    prs.save(str(path))


def build_pdf(pngs: list[Path], path: Path) -> None:
    pages = [Image.open(p).convert("RGB") for p in pngs]
    pages[0].save(str(path), save_all=True, append_images=pages[1:], resolution=96.0 * SCALE)
    for p in pages:
        p.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", type=int, nargs="*", help="re-render only these slide numbers (1-based)")
    args = ap.parse_args()

    slides = parse_slides(SRC.read_text(encoding="utf-8"))
    if not slides:
        sys.exit("no <section class=\"slide\"> found in slides.html")
    png_dir = OUT / "png"
    png_dir.mkdir(parents=True, exist_ok=True)
    firefox = find_firefox()

    wanted = set(args.only or range(1, len(slides) + 1))
    # Firefox from a snap can only read and write under the home directory, so the
    # temporary profile lives next to the build output instead of in /tmp.
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        profile = make_profile(Path(tmp))
        for i in range(1, len(slides) + 1):
            png = png_dir / f"slide-{i:02d}.png"
            if i in wanted or not png.exists():
                png.unlink(missing_ok=True)
                render(i, firefox, profile, png)
                print(f"rendered slide {i:2d}/{len(slides)}  {slides[i - 1]['title']}")
    for stale in sorted(png_dir.glob("slide-*.png"))[len(slides) :]:
        stale.unlink()

    pngs = [png_dir / f"slide-{i:02d}.png" for i in range(1, len(slides) + 1)]
    pptx_path, pdf_path = OUT / f"{NAME}.pptx", OUT / f"{NAME}.pdf"
    build_pptx(pngs, slides, pptx_path)
    build_pdf(pngs, pdf_path)
    print(f"wrote {pptx_path.relative_to(HERE.parents[1])} and {pdf_path.relative_to(HERE.parents[1])}")


if __name__ == "__main__":
    main()
