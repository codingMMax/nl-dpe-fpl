#!/usr/bin/env python3
"""render_page.py: PNG files of the page source (results/dpe_vs_dsp.html), for a look at the page before a publish.
The script adds the HTML frame that the publish step adds, opens the file in headless Chrome (light and dark theme)
and writes dsp_study/work/tmp/page_render/page_<theme>_<k>.png: parts of 1,400 px height at 2 times the scale.
Without the web fonts Chrome uses the fallback fonts. Run it with the Python that has PIL:
  atlas/.venv/bin/python dsp_study/scripts/render_page.py [--page FILE] [--height 5600] [--part 1400]
Exit 1: Chrome failed or wrote no image."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from PIL import Image

STUDY = Path(__file__).resolve().parents[1]        # dsp_study/
PAGE = STUDY / "results" / "dpe_vs_dsp.html"
OUT = STUDY / "work" / "tmp" / "page_render"
CHROME = "google-chrome"
WIDTH, SCALE = 1100, 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--height", type=int, default=5600, help="the height of the window in px: the part of the page in the image")
    ap.add_argument("--part", type=int, default=1400, help="the height of one output part in px")
    ap.add_argument("--page", default=str(PAGE), help="the page source to render (default results/dpe_vs_dsp.html)")
    a = ap.parse_args(argv)
    if a.height <= 0 or a.part <= 0:
        ap.error("the heights must be above 0")
    OUT.mkdir(parents=True, exist_ok=True)
    src = Path(a.page).read_text(encoding="utf-8")
    for theme in ("light", "dark"):
        html, shot = OUT / f"page_{theme}.html", OUT / f"page_{theme}.png"
        html.write_text(f'<!doctype html><html data-theme="{theme}"><head><meta charset="utf-8">'
                        '<meta name="viewport" content="width=device-width, initial-scale=1"></head><body>\n'
                        f"{src}\n</body></html>\n", encoding="utf-8")
        if shot.exists():
            shot.write_bytes(b"")                  # an old image must not pass as the image of this run
        cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               "--hide-scrollbars", f"--force-device-scale-factor={SCALE}", f"--user-data-dir={OUT / 'chrome'}",
               f"--window-size={WIDTH},{a.height}", f"--screenshot={shot}", f"file://{html}"]
        with open(OUT / f"chrome_{theme}.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=180).returncode
        if rc != 0 or not shot.exists() or shot.stat().st_size == 0:
            print(f"{theme}: Chrome failed (exit {rc}); log {OUT / f'chrome_{theme}.log'}")
            return 1
        im = Image.open(shot)
        step = a.part * SCALE
        parts = []
        for k, y in enumerate(range(0, im.size[1], step)):
            p = OUT / f"page_{theme}_{k}.png"
            im.crop((0, y, im.size[0], min(im.size[1], y + step))).save(p)
            parts.append(p.name)
        print(f"{theme}: {im.size[0]}x{im.size[1]} px, {len(parts)} parts in {OUT}: {' '.join(parts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
