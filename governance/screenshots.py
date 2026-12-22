"""Screenshots of the dashboard for the README and the report, taken with headless Chrome (needs google-chrome or chromium
and Pillow; not needed by anything else in the project).

    python -m governance.screenshots    # writes docs/img/dashboard_top.png, docs/img/dashboard_day.png and
                                        # report/figures/fig_dashboard_day.png from results/dashboard.html

Sections are found by the page's thick black section rules, so the crops follow the layout rather than fixed pixels.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
WIDTH, SCALE = 1240, 2


def chrome() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        if shutil.which(name):
            return name
    raise RuntimeError("no headless Chrome or Chromium found")


def capture(html: Path, out: Path, height: int = 3000, width: int = WIDTH) -> None:
    subprocess.run([chrome(), "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size={width},{height}", f"--force-device-scale-factor={SCALE}",
                    "--virtual-time-budget=8000", f"--screenshot={out}", html.resolve().as_uri()],
                   check=True, capture_output=True, timeout=120)


def first_drawing_row(img, start: int, end: int) -> int:
    """The top of the timeline drawing: the first row where the phase dividers begin, i.e. a few thin dark columns spread
    across the width that stay dark in the same place for the next 20 rows (text never does)."""
    g = img.convert("L")
    px = g.load()
    w = g.size[0]
    dark = lambda y: frozenset(x for x in range(w) if px[x, y] < 60)
    for y in range(start, end - 20):
        cols = dark(y)
        if 2 <= len(cols) <= 16 and max(cols) - min(cols) > 0.3 * w and all(cols <= dark(y + k) for k in (5, 10, 20)):
            return y
    return start


def section_rules(img) -> List[int]:
    """Rows where a full-width black rule starts (the 6px border-top of each section)."""
    g = img.convert("L")
    w, h = g.size
    px = g.load()
    rows, last = [], -100
    for y in range(h):
        dark = sum(1 for x in range(0, w, 8) if px[x, y] < 40)
        if dark > 0.95 * (w // 8) and y - last > 20:
            rows.append(y)
        if dark > 0.95 * (w // 8):
            last = y
    return rows


def main() -> None:
    from PIL import Image
    html = ROOT / "results" / "dashboard.html"
    img_dir, fig_dir = ROOT / "docs" / "img", ROOT / "report" / "figures"
    img_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        shot = Path(d) / "page.png"
        capture(html, shot)
        page = Image.open(shot).convert("RGB")
    rules = section_rules(page)                              # rules[0] = top of the demo-day section, rules[1] = its end
    top, day_start, day_end = 0, rules[0], rules[1]
    page.crop((0, top, page.width, day_end)).save(img_dir / "dashboard_top.png")
    day = page.crop((0, day_start + 6 * SCALE, page.width, day_end))
    day.save(img_dir / "dashboard_day.png")
    # The report figure: the same section rendered at 640 px wide, so its labels stay readable in one IEEE column;
    # heading and note cut off (the caption carries them), side gutters trimmed.
    with tempfile.TemporaryDirectory() as d:
        shot = Path(d) / "narrow.png"
        capture(html, shot, height=3200, width=640)
        narrow = Image.open(shot).convert("RGB")
    r = section_rules(narrow)
    y0 = first_drawing_row(narrow, r[0] + 6 * SCALE, r[1])   # the phase lines start at the top of the timeline drawing
    m = 16 * SCALE
    narrow.crop((m, y0 - 2 * SCALE, narrow.width - m, y0 + 232 * SCALE)).save(fig_dir / "fig_dashboard_day.png")
    print("wrote", img_dir / "dashboard_top.png", img_dir / "dashboard_day.png", fig_dir / "fig_dashboard_day.png")


if __name__ == "__main__":  # pragma: no cover
    main()
