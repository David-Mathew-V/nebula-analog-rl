"""Annotated schematic export (SVG).

The deliverable asks for "the final schematic and resulting specs", so the
framework draws what it designed rather than dumping a netlist and leaving the
reader to imagine it.  Values, node names and the key operating-point numbers
are annotated directly on the drawing.

Pure string generation -- no drawing library, no fonts to embed, and the output
drops straight into the HTML report or opens in any browser.

Colours come from a ``<style>`` block with a ``prefers-color-scheme`` override
rather than from inline attributes.  Inline colours would make the drawing
invisible on a dark background, and a schematic you cannot read is not a
deliverable.  Class names are prefixed so the stylesheet cannot collide with
the host page when the SVG is inlined into the report.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .params import Design, fmt_eng

_STYLE = """
.nsw  { stroke: #3b4252; fill: none; }
.nsd  { stroke: #2e5c8a; fill: none; }
.nsf  { fill: #3b4252; stroke: none; }
.nst  { fill: #1c2331; stroke: none; }
.nsm  { fill: #6b7484; stroke: none; }
.nsa  { fill: #b5651d; stroke: none; }
.nsbox{ stroke: #6b7484; fill: none; }
@media (prefers-color-scheme: dark) {
  .nsw  { stroke: #9aa4b2; }
  .nsd  { stroke: #7ab4ea; }
  .nsf  { fill: #9aa4b2; }
  .nst  { fill: #e6eaf0; }
  .nsm  { fill: #9aa4b2; }
  .nsa  { fill: #e0a25e; }
  .nsbox{ stroke: #48505d; }
}
"""


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
def _wire(x1: float, y1: float, x2: float, y2: float,
          cls: str = "nsw", width: float = 1.6) -> str:
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'class="{cls}" stroke-width="{width}"/>')


def _dot(x: float, y: float) -> str:
    return f'<circle cx="{x}" cy="{y}" r="3" class="nsf"/>'


def _mono(x: float, y: float, text: str, size: int = 12, cls: str = "nst",
          anchor: str = "start") -> str:
    return (f'<text x="{x}" y="{y}" font-size="{size}" class="{cls}" '
            f'text-anchor="{anchor}" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace">{text}</text>')


def _label(x: float, y: float, text: str, size: int = 11, cls: str = "nst",
           *, anchor: str = "start", weight: str = "normal") -> str:
    return (f'<text x="{x}" y="{y}" font-size="{size}" class="{cls}" '
            f'text-anchor="{anchor}" font-weight="{weight}" '
            f'font-family="ui-sans-serif,system-ui,sans-serif">{text}</text>')


def _nmos(x: float, y: float, label: str, sub: str = "",
          mirror: bool = False) -> str:
    """NMOS symbol. ``(x, y)`` is the channel centre.

    Unmirrored: gate on the left, drain/source column at ``x + 16``.
    Mirrored:   gate on the right, drain/source column at ``x - 16``.

    The right-hand half of a differential pair is drawn mirrored so both gates
    face outward.  Otherwise the second input has to be routed back across the
    degeneration network, and a wire crossing RS reads as if it connects to it.
    """
    s = -1.0 if mirror else 1.0

    def X(dx: float) -> float:
        return x + s * dx

    g = [
        _wire(X(-34), y, X(-14), y),                          # gate lead
        _wire(X(-14), y - 16, X(-14), y + 16, "nsd", 2.2),    # gate plate
        _wire(X(-6), y - 16, X(-6), y + 16, "nsd", 2.2),      # channel
        _wire(X(-6), y - 14, X(16), y - 14),                  # drain
        _wire(X(16), y - 14, X(16), y - 30),
        _wire(X(-6), y + 14, X(16), y + 14),                  # source
        _wire(X(16), y + 14, X(16), y + 30),
        _wire(X(-6), y, X(16), y, "nsw", 1.2),                # bulk, source-referred
        f'<polygon points="{X(6)},{y-4} {X(6)},{y+4} {X(14)},{y}" class="nsf"/>',
        _mono(X(24), y - 2, label, 12, "nst", "end" if mirror else "start"),
    ]
    if sub:
        g.append(_mono(X(24), y + 12, sub, 10, "nsm", "end" if mirror else "start"))
    return "\n".join(g)


def _res_v(x: float, y: float, h: float, label: str) -> str:
    """Vertical resistor from (x, y) down h pixels."""
    n, seg = 6, h / 6.0
    pts = [f"{x},{y}"]
    for i in range(n):
        pts.append(f"{x + (8 if i % 2 == 0 else -8)},{y + seg * (i + 0.5)}")
    pts.append(f"{x},{y + h}")
    return (f'<polyline points="{" ".join(pts)}" class="nsd" stroke-width="1.8"/>'
            + _mono(x + 14, y + h / 2, label, 11))


def _res_h(x: float, y: float, w: float, label: str) -> str:
    n, seg = 6, w / 6.0
    pts = [f"{x},{y}"]
    for i in range(n):
        pts.append(f"{x + seg * (i + 0.5)},{y + (8 if i % 2 == 0 else -8)}")
    pts.append(f"{x + w},{y}")
    return (f'<polyline points="{" ".join(pts)}" class="nsd" stroke-width="1.8"/>'
            + _mono(x + w / 2 - 30, y - 16, label, 11))


def _cap_h(x: float, y: float, w: float, label: str) -> str:
    mid = x + w / 2
    return "".join([
        _wire(x, y, mid - 5, y),
        _wire(mid - 5, y - 12, mid - 5, y + 12, "nsd", 2.4),
        _wire(mid + 5, y - 12, mid + 5, y + 12, "nsd", 2.4),
        _wire(mid + 5, y, x + w, y),
        _mono(mid - 30, y + 30, label, 11),
    ])


# --------------------------------------------------------------------------- #
def ctle_schematic_svg(design: Design, annotations: Mapping[str, Any] | None = None,
                       title: str = "CTLE + 1-tap DFE",
                       width: int = 940, height: int = 620) -> str:
    """Annotated SVG schematic of the designed equaliser."""
    a = annotations or {}
    L: list[str] = []
    add = L.append

    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{title}">')
    add(f"<style>{_STYLE}</style>")
    add(_label(24, 30, title, 17, "nst", weight="600"))

    # Branch columns carry the drains and sources. Devices are placed so that
    # their drain/source terminal lands exactly on the column: the left device
    # sits 16 px left of it, the mirrored right device 16 px right.
    col_l, col_r = 266.0, 486.0
    x_l, x_r = col_l - 16, col_r + 16   # M1 / M2 (M2 mirrored)
    x_m = 140.0                          # mirror reference
    col_m = x_m + 16
    y_vdd, y_rd, y_out = 70.0, 100.0, 210.0
    y_dev, y_src, y_tail, y_gnd = 250.0, 300.0, 400.0, 470.0
    rail_l, rail_r = 96.0, 780.0

    # ---- rails ------------------------------------------------------------ #
    add(_wire(rail_l, y_vdd, rail_r, y_vdd))
    add(_label(rail_l - 4, y_vdd - 8, "VDD", 12, "nsa", weight="600"))
    add(_wire(rail_l, y_gnd, rail_r, y_gnd))
    add(_label(rail_l - 4, y_gnd + 18, "GND", 12, "nsa", weight="600"))

    # ---- load resistors --------------------------------------------------- #
    for x, name in ((col_l, "RD1"), (col_r, "RD2")):
        add(_wire(x, y_vdd, x, y_rd))
        add(_res_v(x, y_rd, 80, f'{name} = {fmt_eng(design["rd"], "Ω")}'))
        add(_wire(x, y_rd + 80, x, y_dev - 30))

    # ---- outputs ----------------------------------------------------------- #
    add(_dot(col_l, y_out))
    add(_dot(col_r, y_out))
    add(_wire(col_l, y_out, 170, y_out))
    add(_label(166, y_out - 8, "OUTN", 11, "nsa", anchor="end", weight="600"))
    add(_wire(col_r, y_out, 720, y_out))
    add(_label(724, y_out - 8, "OUTP", 11, "nsa", weight="600"))

    # ---- input pair --------------------------------------------------------- #
    w1 = fmt_eng(design["w1"], "m").replace(" ", "")
    l1 = fmt_eng(design["l1"], "m").replace(" ", "")
    add(_nmos(x_l, y_dev, "M1", f"{w1}/{l1}"))
    add(_nmos(x_r, y_dev, "M2", f"{w1}/{l1}", mirror=True))
    add(_wire(x_l - 34, y_dev, 170, y_dev))
    add(_label(166, y_dev - 8, "INP", 11, "nsa", anchor="end", weight="600"))
    add(_wire(x_r + 34, y_dev, 640, y_dev))
    add(_label(644, y_dev - 8, "INN", 11, "nsa", weight="600"))

    # ---- degeneration -------------------------------------------------------- #
    add(_wire(col_l, y_dev + 30, col_l, y_src))
    add(_wire(col_r, y_dev + 30, col_r, y_src))
    add(_dot(col_l, y_src))
    add(_dot(col_r, y_src))
    add(_res_h(col_l, y_src, col_r - col_l, f'RS = {fmt_eng(design["rs"], "Ω")}'))
    add(_wire(col_l, y_src, col_l, y_src + 46))
    add(_wire(col_r, y_src, col_r, y_src + 46))
    add(_cap_h(col_l, y_src + 46, col_r - col_l, f'CS = {fmt_eng(design["cs"], "F")}'))

    # ---- tail sources --------------------------------------------------------- #
    wt = fmt_eng(design["wt"], "m").replace(" ", "")
    lt = fmt_eng(design["lt"], "m").replace(" ", "")
    half = fmt_eng(design["itail"] / 2, "A")
    add(_wire(col_l, y_src + 46, col_l, y_tail - 30))
    add(_wire(col_r, y_src + 46, col_r, y_tail - 30))
    add(_nmos(x_l, y_tail, "M3A", f"{wt}/{lt}"))
    add(_nmos(x_r, y_tail, "M3B", f"{wt}/{lt}", mirror=True))
    add(_wire(col_l, y_tail + 30, col_l, y_gnd))
    add(_wire(col_r, y_tail + 30, col_r, y_gnd))
    add(_label(col_l + 8, y_tail + 58, f"ITAIL/2 = {half} each", 10, "nsm"))

    # ---- mirror reference ------------------------------------------------------ #
    i_ref = design["itail"] / 16.0  # (ITAIL/2) / mirror ratio 8
    add(_wire(col_m, y_vdd, col_m, y_tail - 60))
    add(_label(col_m - 22, y_tail - 68, f'IREF = {fmt_eng(i_ref, "A")}', 10, "nsm",
               anchor="end"))
    add(f'<circle cx="{col_m}" cy="{y_tail - 46}" r="14" class="nsd" '
        f'stroke-width="1.8"/>')
    add(_wire(col_m, y_tail - 56, col_m, y_tail - 38, "nsd"))
    add(f'<polygon points="{col_m-5},{y_tail-44} {col_m+5},{y_tail-44} '
        f'{col_m},{y_tail-36}" class="nsf"/>')
    add(_wire(col_m, y_tail - 32, col_m, y_tail - 30))
    add(_nmos(x_m, y_tail, "MREF", "1/8 x M3"))
    add(_wire(col_m, y_tail + 30, col_m, y_gnd))
    # diode connection, then the shared gate bus out to both tail devices
    add(_wire(x_m - 34, y_tail, x_m - 34, y_tail - 20))
    add(_wire(x_m - 34, y_tail - 20, col_m, y_tail - 20))
    add(_dot(col_m, y_tail - 20))
    add(_wire(x_m - 34, y_tail, x_r + 34, y_tail))
    add(_label(x_m - 38, y_tail - 26, "VB", 11, "nsa", anchor="end", weight="600"))

    # ---- DFE block --------------------------------------------------------------- #
    # Sits below the input routing so nothing crosses its annotations.
    bx, by = 660.0, 360.0
    add(f'<rect x="{bx}" y="{by}" width="216" height="96" rx="8" class="nsd" '
        f'stroke-width="1.8" stroke-dasharray="5 3"/>')
    add(_label(bx + 14, by + 24, "1-tap DFE", 12, "nst", weight="600"))
    add(_label(bx + 14, by + 44, f'w1 = {design["dfe_w1"]:.3f} (norm.)', 11))
    tap = a.get("dfe_tap_v")
    if tap is not None:
        add(_label(bx + 14, by + 62, f"Vtap = {fmt_eng(abs(float(tap)), 'V')}", 11))
    add(_label(bx + 14, by + 80, "summer + latch (behavioural)", 10, "nsm"))
    add(_dot(720, y_out))
    add(_wire(720, y_out, 720, by))  # OUTP tap down into the summer

    # ---- annotation box ------------------------------------------------------------ #
    if a:
        ax, ay = 24.0, 500.0
        rows = [
            ("gm", fmt_eng(a.get("gm", float("nan")), "S")),
            ("gm/ID", f'{a.get("gm_id", float("nan")):.1f} S/A'),
            ("boost", f'{a.get("boost_lf_db", float("nan")):.1f} dB'),
            ("f_zero", fmt_eng(a.get("f_zero", float("nan")), "Hz")),
            ("f_pole1", fmt_eng(a.get("f_pole1", float("nan")), "Hz")),
            ("f_pole2", fmt_eng(a.get("f_pole2", float("nan")), "Hz")),
            ("VOUT,dc", fmt_eng(a.get("vout_dc", float("nan")), "V")),
            ("VDS-VDSAT", fmt_eng(a.get("sat_margin", float("nan")), "V")),
        ]
        add(f'<rect x="{ax}" y="{ay}" width="{width - 48}" height="88" rx="8" '
            f'class="nsbox" stroke-width="1"/>')
        add(_label(ax + 12, ay + 20, "operating point", 11, "nsm", weight="600"))
        for i, (k, v) in enumerate(rows):
            cx = ax + 12 + (i % 4) * 225
            cy = ay + 44 + (i // 4) * 22
            add(_label(cx, cy, k, 11, "nsm"))
            add(_label(cx + 96, cy, v, 11))

    add("</svg>")
    return "\n".join(L)


def save_schematic(design: Design, path: str | Path,
                   annotations: Mapping[str, Any] | None = None,
                   title: str = "CTLE + 1-tap DFE") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(ctle_schematic_svg(design, annotations, title), encoding="utf-8")
    return p
