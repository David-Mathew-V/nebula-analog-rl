"""Minimal SVG plotting.

matplotlib is a heavy dependency to pull in just to draw four curves into an
HTML report, and its SVG output does not inline cleanly.  These ~200 lines
cover exactly what the report needs: linear and log axes, several series,
shaded spec windows and horizontal spec lines.

Colours live in a ``<style>`` block with a ``prefers-color-scheme`` override so
the plots stay legible on a dark background.  Class names are prefixed against
collisions with the host page.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence

#: Series palette. Index N is available as class ``nspN`` (stroke) and
#: ``nsfN`` (fill, for shaded spans and spec labels).
_PALETTE = ("#2e5c8a", "#b5651d", "#3f7d4f", "#8a4a7d", "#7a8494")
_PALETTE_DARK = ("#7ab4ea", "#e0a25e", "#72c48c", "#c98fbd", "#9aa4b2")

#: Several plots are inlined into one HTML page, so clip-path ids must not
#: collide. A process-wide counter is enough -- ids only have to be unique
#: within a document.
_PLOT_SEQ = itertools.count(1)


def _style() -> str:
    light = "\n".join(
        f".nsp{i}{{stroke:{c};fill:none}} .nsf{i}{{fill:{c};stroke:none}}"
        for i, c in enumerate(_PALETTE)
    )
    dark = "\n".join(
        f"  .nsp{i}{{stroke:{c}}} .nsf{i}{{fill:{c}}}"
        for i, c in enumerate(_PALETTE_DARK)
    )
    return f"""
.nsax {{ stroke:#6b7484; fill:none; }}
.nsgr {{ stroke:#d8dde5; fill:none; }}
.nstx {{ fill:#6b7484; stroke:none; }}
.nsti {{ fill:#1c2331; stroke:none; }}
{light}
@media (prefers-color-scheme: dark) {{
  .nsgr {{ stroke:#2a313c; }}
  .nstx {{ fill:#9aa4b2; }}
  .nsti {{ fill:#e6eaf0; }}
{dark}
}}
"""


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return [lo, hi]
    raw = (hi - lo) / max(n, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw / mag <= m:
            step = m * mag
            break
    else:
        step = 10 * mag
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi * (1 + 1e-9):
        out.append(round(v, 12))
        v += step
    return out or [lo, hi]


def _decade_ticks(lo: float, hi: float) -> list[float]:
    if lo <= 0:
        lo = hi / 1e6 if hi > 0 else 1.0
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    return [10.0**k for k in range(int(a), int(b) + 1)]


def _fmt(v: float) -> str:
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 1e9:
        return f"{v / 1e9:g}G"
    if av >= 1e6:
        return f"{v / 1e6:g}M"
    if av >= 1e3:
        return f"{v / 1e3:g}k"
    if av >= 1:
        return f"{v:g}"
    if av >= 1e-3:
        return f"{v * 1e3:g}m"
    if av >= 1e-6:
        return f"{v * 1e6:g}u"
    if av >= 1e-9:
        return f"{v * 1e9:g}n"
    return f"{v:g}"


def line_plot_svg(series: Sequence[dict], *, xlabel: str = "", ylabel: str = "",
                  title: str = "", xlog: bool = False, width: int = 620,
                  height: int = 320, hlines: Iterable[tuple[float, str]] = (),
                  xspans: Iterable[tuple[float, float]] = (),
                  yspans: Iterable[tuple[float, float]] = (),
                  xlim: tuple[float, float] | None = None,
                  ylim: tuple[float, float] | None = None) -> str:
    """``series`` items: ``{"x": [...], "y": [...], "label": str, "palette": int}``."""
    pad_l, pad_r, pad_t, pad_b = 62, 18, 34, 46
    w, h = width - pad_l - pad_r, height - pad_t - pad_b

    xs = [v for s in series for v in s["x"] if math.isfinite(v)]
    ys = [v for s in series for v in s["y"] if math.isfinite(v)]
    if not xs or not ys:
        return f'<svg width="{width}" height="{height}"></svg>'

    x0, x1 = xlim if xlim else (min(xs), max(xs))
    y0, y1 = ylim if ylim else (min(ys), max(ys))
    for lo, hi in yspans:
        y0, y1 = min(y0, lo), max(y1, hi)
    for yv, _ in hlines:
        y0, y1 = min(y0, yv), max(y1, yv)
    if y1 <= y0:
        y1 = y0 + 1.0
    margin = 0.08 * (y1 - y0)
    y0, y1 = y0 - margin, y1 + margin
    if xlog:
        positive = [v for v in xs if v > 0]
        x0 = max(x0, min(positive)) if positive else 1.0

    def px(v: float) -> float:
        if xlog:
            lv, l0, l1 = math.log10(max(v, 1e-30)), math.log10(x0), math.log10(x1)
            t = (lv - l0) / max(l1 - l0, 1e-12)
        else:
            t = (v - x0) / max(x1 - x0, 1e-12)
        return pad_l + t * w

    def py(v: float) -> float:
        t = (v - y0) / max(y1 - y0, 1e-12)
        return pad_t + (1.0 - t) * h

    clip = f"nsclip{next(_PLOT_SEQ)}"
    P: list[str] = []
    add = P.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" font-family="ui-sans-serif,system-ui,sans-serif">')
    add(f"<style>{_style()}</style>")
    add(f'<defs><clipPath id="{clip}"><rect x="{pad_l}" y="{pad_t}" '
        f'width="{w}" height="{h}"/></clipPath></defs>')
    if title:
        add(f'<text x="{pad_l}" y="20" font-size="13" font-weight="600" '
            f'class="nsti">{title}</text>')

    for lo, hi in yspans:
        add(f'<rect x="{pad_l}" y="{py(hi)}" width="{w}" '
            f'height="{abs(py(lo) - py(hi))}" class="nsf0" opacity="0.12"/>')
    for lo, hi in xspans:
        add(f'<rect x="{px(lo)}" y="{pad_t}" width="{abs(px(hi) - px(lo))}" '
            f'height="{h}" class="nsf0" opacity="0.12"/>')

    xticks = _decade_ticks(x0, x1) if xlog else _nice_ticks(x0, x1)
    for t in xticks:
        if not (x0 <= t <= x1):
            continue
        X = px(t)
        add(f'<line x1="{X}" y1="{pad_t}" x2="{X}" y2="{pad_t + h}" class="nsgr" '
            f'stroke-width="1"/>')
        add(f'<text x="{X}" y="{pad_t + h + 18}" font-size="10" '
            f'text-anchor="middle" class="nstx">{_fmt(t)}</text>')
    for t in _nice_ticks(y0, y1):
        if not (y0 <= t <= y1):
            continue
        Y = py(t)
        add(f'<line x1="{pad_l}" y1="{Y}" x2="{pad_l + w}" y2="{Y}" class="nsgr" '
            f'stroke-width="1"/>')
        add(f'<text x="{pad_l - 8}" y="{Y + 4}" font-size="10" text-anchor="end" '
            f'class="nstx">{_fmt(t)}</text>')

    for yv, lbl in hlines:
        Y = py(yv)
        add(f'<line x1="{pad_l}" y1="{Y}" x2="{pad_l + w}" y2="{Y}" class="nsp1" '
            f'stroke-width="1.4" stroke-dasharray="6 4"/>')
        if lbl:
            add(f'<text x="{pad_l + w - 4}" y="{Y - 5}" font-size="10" '
                f'text-anchor="end" class="nsf1">{lbl}</text>')

    # Clip the traces to the axes box: an explicit ylim is a zoom, and without
    # clipping the out-of-range part of a curve is drawn over the labels.
    add(f'<g clip-path="url(#{clip})">')
    for i, s in enumerate(series):
        cls = f'nsp{s.get("palette", i) % len(_PALETTE)}'
        pts = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in
                       zip(s["x"], s["y"], strict=False)
                       if math.isfinite(x) and math.isfinite(y))
        if not pts:
            continue
        dash = ' stroke-dasharray="5 4"' if s.get("dashed") else ""
        add(f'<polyline points="{pts}" class="{cls}" '
            f'stroke-width="{s.get("width", 2.0)}"{dash}/>')
    add("</g>")

    add(f'<rect x="{pad_l}" y="{pad_t}" width="{w}" height="{h}" class="nsax" '
        f'stroke-width="1.2"/>')
    if xlabel:
        add(f'<text x="{pad_l + w / 2}" y="{height - 8}" font-size="11" '
            f'text-anchor="middle" class="nstx">{xlabel}</text>')
    if ylabel:
        add(f'<text transform="translate(14,{pad_t + h / 2}) rotate(-90)" '
            f'font-size="11" text-anchor="middle" class="nstx">{ylabel}</text>')

    lx, ly = pad_l + 10, pad_t + 14
    for i, s in enumerate(series):
        if not s.get("label"):
            continue
        cls = f'nsp{s.get("palette", i) % len(_PALETTE)}'
        add(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" '
            f'class="{cls}" stroke-width="2.4"/>')
        add(f'<text x="{lx + 24}" y="{ly}" font-size="11" class="nsti">'
            f'{s["label"]}</text>')
        ly += 16

    add("</svg>")
    return "\n".join(P)
