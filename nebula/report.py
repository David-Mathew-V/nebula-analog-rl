"""Self-contained HTML design report.

One file, no external assets, opens in any browser: spec results with margins,
the annotated schematic, the equalised frequency response, the pulse response
with its cursors, the eye contour, and the full PVT corner table.

The report is explicit about provenance.  Every number carries the backend that
produced it, and if the run used the surrogate the banner says so -- a report
that looks like sign-off but is not is worse than no report.
"""

from __future__ import annotations

import html
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .params import fmt_eng
from .plotting import line_plot_svg
from .schematic import ctle_schematic_svg
from .signoff import SignoffResult
from .sim.base import EvalContext

_CSS = """
:root { color-scheme: light dark;
  --bg:#ffffff; --fg:#1c2331; --muted:#6b7484; --line:#e2e6ec;
  --card:#f7f9fb; --pass:#1f7a4d; --fail:#b3261e; --accent:#2e5c8a; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14181f; --fg:#e6eaf0; --muted:#9aa4b2; --line:#2a313c;
          --card:#1b2028; --pass:#5bd08e; --fail:#ff8a80; --accent:#7ab4ea; } }
* { box-sizing:border-box; }
body { margin:0; padding:32px 20px 72px; background:var(--bg); color:var(--fg);
  font:15px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif; }
main { max-width:1080px; margin:0 auto; }
h1 { font-size:26px; margin:0 0 4px; }
h2 { font-size:18px; margin:38px 0 12px; padding-bottom:6px;
     border-bottom:1px solid var(--line); }
.sub { color:var(--muted); margin:0 0 20px; font-size:14px; }
.banner { display:inline-block; padding:8px 16px; border-radius:8px;
  font-weight:650; letter-spacing:.02em; margin:6px 0 18px; }
.banner.pass { background:color-mix(in srgb, var(--pass) 16%, transparent); color:var(--pass); }
.banner.fail { background:color-mix(in srgb, var(--fail) 16%, transparent); color:var(--fail); }
.note { background:var(--card); border-left:3px solid var(--accent);
  padding:10px 14px; border-radius:0 6px 6px 0; margin:8px 0; font-size:14px; }
table { width:100%; border-collapse:collapse; font-size:14px; margin:6px 0 4px; }
th,td { text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); }
th { color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase;
     letter-spacing:.04em; }
td.num,th.num { text-align:right; font-variant-numeric:tabular-nums;
                font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
.pass { color:var(--pass); font-weight:650; }
.fail { color:var(--fail); font-weight:650; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:18px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px;
        padding:14px; overflow-x:auto; }
.scroll { overflow-x:auto; }
figure { margin:0; }
figcaption { color:var(--muted); font-size:12.5px; margin-top:6px; }
code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13px; }
"""


def _esc(x: Any) -> str:
    return html.escape(str(x))


def _fmt_value(s, v: float) -> str:
    if s.units in ("Hz", "W", "F", "Vrms", "V", "m^2"):
        shown = fmt_eng(v, s.units if s.units != "m^2" else "")
        if s.units == "m^2":
            shown = f"{v * 1e12:.0f} um^2"
        return shown
    return f"{v:.3f} {s.units}".strip()


def _spec_rows(result: SignoffResult) -> str:
    rows = []
    nominal = result.nominal_metrics.as_dict()
    for s in result.sheet:
        v = result.worst.as_dict().get(s.name, float("nan"))
        vn = nominal.get(s.name, float("nan"))
        m = result.margins.get(s.name, float("nan"))
        if s.setpoint is not None:
            e = s.setpoint_error(vn)
            ok = m >= 0 and s.setpoint_met(vn)
            target = s.target_pretty()
            sp = _fmt_value(s, s.setpoint)
            status = f"{'PASS' if ok else 'FAIL'} ({e * 100:.2f}%)"
        else:
            ok = m >= 0
            target = s.pretty()
            sp = "-"
            status = "PASS" if ok else "FAIL"
        rows.append(
            f"<tr><td>{_esc(s.name)}</td><td>{_esc(s.description)}</td>"
            f"<td class='num'>{_esc(target)}</td>"
            f"<td class='num'>{_esc(sp)}</td>"
            f"<td class='num'>{_esc(_fmt_value(s, v))}</td>"
            f"<td class='num'>{_esc(_fmt_value(s, vn))}</td>"
            f"<td class='num'>{m:+.3f}</td>"
            f"<td class='{'pass' if ok else 'fail'}'>"
            f"{_esc(status)}</td></tr>"
        )
    return "\n".join(rows)


def _tracking_rows(result: SignoffResult) -> str:
    nominal = result.nominal_metrics.as_dict()
    rows = []
    for s in result.sheet:
        if s.setpoint is None:
            continue
        v = nominal.get(s.name, float("nan"))
        e = s.setpoint_error(v)
        ok = s.setpoint_met(v)
        lo, hi = s.setpoint_band()
        tier = ("IDEAL" if e <= 0.01 else "ACCEPTED" if e <= s.tol
                else "NOT MET")
        rows.append(
            f"<tr><td>{_esc(s.name)}</td>"
            f"<td class='num'>{_esc(_fmt_value(s, s.setpoint))}</td>"
            f"<td class='num'>±{s.tol * 100:g}% "
            f"({_esc(_fmt_value(s, lo))} .. {_esc(_fmt_value(s, hi))})</td>"
            f"<td class='num'>{_esc(_fmt_value(s, v))}</td>"
            f"<td class='num'>{e * 100:+.2f}%</td>"
            f"<td class='{'pass' if ok else 'fail'}'>{tier}</td></tr>"
        )
    return "\n".join(rows)


def _design_rows(result: SignoffResult, ctx: EvalContext) -> str:
    rows = []
    for p in ctx.space:  # type: ignore[union-attr]
        v = result.design[p.name]
        rows.append(f"<tr><td><code>{_esc(p.name)}</code></td>"
                    f"<td>{_esc(p.doc)}</td>"
                    f"<td class='num'>{_esc(fmt_eng(v, p.units))}</td></tr>")
    return "\n".join(rows)


def _corner_rows(result: SignoffResult) -> str:
    keys = [s.name for s in result.sheet]
    head = ("<tr><th>corner</th>"
            + "".join(f"<th class='num'>{_esc(k)}</th>" for k in keys)
            + "<th>status</th></tr>")
    body = []
    for m in result.per_corner:
        d = m.as_dict()
        cells = []
        bad = False
        for k in keys:
            mg = result.sheet[k].margin(d.get(k, float("nan")))
            bad = bad or mg < 0
            cells.append(f"<td class='num {'fail' if mg < 0 else ''}'>"
                         f"{d.get(k, float('nan')):.4g}</td>")
        status = ("<td class='fail'>INVALID</td>" if not m.valid else
                  f"<td class='{'fail' if bad else 'pass'}'>"
                  f"{'FAIL' if bad else 'PASS'}</td>")
        body.append(f"<tr><td><code>{_esc(m.corner)}</code></td>"
                    + "".join(cells) + status + "</tr>")
    return head + "\n".join(body)


def _annotation_cards(ann: Mapping[str, Any]) -> str:
    order = [
        ("gm", "S", "input-pair transconductance"),
        ("gm_id", "", "gm/ID (S/A) - inversion level"),
        ("ic", "", "inversion coefficient"),
        ("boost_lf_db", "dB", "1 + gm*RS/2"),
        ("f_zero", "Hz", "degeneration zero"),
        ("f_pole1", "Hz", "degeneration pole"),
        ("f_pole2", "Hz", "output pole"),
        ("ft", "Hz", "device fT"),
        ("vout_dc", "V", "output common mode"),
        ("vs_dc", "V", "source node"),
        ("sat_margin", "V", "VDS - VDSAT of M1/M2"),
        ("tail_margin", "V", "tail saturation margin"),
        ("cin", "F", "input capacitance"),
        ("cl", "F", "output load capacitance"),
        ("main_cursor", "V", "pulse main cursor"),
        ("post_cursor1", "V", "first post-cursor (pre-DFE)"),
        ("post_cursor1_res", "V", "first post-cursor (post-DFE)"),
        ("dfe_tap_v", "V", "DFE tap amplitude"),
        ("channel_loss_nyquist_db", "dB", "channel loss at Nyquist"),
    ]
    rows = []
    for key, unit, doc in order:
        if key not in ann:
            continue
        v = ann[key]
        if not isinstance(v, (int, float)):
            continue
        shown = fmt_eng(v, unit) if unit in ("S", "Hz", "V", "F") else f"{v:.3g} {unit}".strip()
        rows.append(f"<tr><td><code>{_esc(key)}</code></td><td>{_esc(doc)}</td>"
                    f"<td class='num'>{_esc(shown)}</td></tr>")
    return "\n".join(rows)


# --------------------------------------------------------------------------- #
def build_html_report(result: SignoffResult, ctx: EvalContext) -> str:
    c = result.curves
    sheet = result.sheet

    resp_plot = line_plot_svg(
        [
            {"x": c["f"], "y": c["channel_db"], "label": "channel", "palette": 4},
            {"x": c["f"], "y": c["equalizer_db"], "label": "CTLE", "palette": 0},
            {"x": c["f"], "y": c["combined_db"], "label": "channel + CTLE",
             "palette": 1, "width": 2.6},
        ],
        xlabel="frequency (Hz)", ylabel="magnitude (dB)", xlog=True,
        title=f"Frequency response ({c.get('source', 'model')})",
        xspans=[(sheet["fpeak"].lo, sheet["fpeak"].hi)]
        if "fpeak" in sheet.names else [],
        ylim=(-28, 12), width=620, height=330,
    ) if c.get("f") else ""

    eye_plot = line_plot_svg(
        [{"x": c["eye_contour_ui"], "y": c["eye_contour_v"],
          "label": "worst-case opening", "palette": 0}],
        xlabel="sampling phase (UI from peak)", ylabel="eye opening (V)",
        title="Eye contour after CTLE + 1-tap DFE",
        hlines=[(sheet["eye_v"].lo, f'spec {sheet["eye_v"].lo * 1e3:.0f} mV')]
        if "eye_v" in sheet.names else [],
        width=620, height=330,
    ) if c.get("eye_contour_ui") else ""

    pulse_plot = line_plot_svg(
        [{"x": c["pulse_t_ui"], "y": c["pulse_v"], "label": "pulse response",
          "palette": 1}],
        xlabel="time (UI from main cursor)", ylabel="output (V)",
        title="Single-bit pulse response", xlim=(-4, 12),
        width=620, height=330,
    ) if c.get("pulse_t_ui") else ""

    schematic = ctle_schematic_svg(result.design, result.annotations,
                                   title=f"CTLE + 1-tap DFE | {sheet.name}")

    if result.all_met:
        tier = f" - setpoint tier {result.setpoint_tier}" if result.setpoint_tier else ""
        banner = ("<div class='banner pass'>ALL SPECS MET across "
                  f"{len(result.per_corner)} PVT corners{tier}</div>")
    else:
        bad = [k for k, v in result.margins.items() if v < 0]
        if not result.setpoints_met:
            bad += [f"{k}:setpoint" for k, v in result.tracking.items()
                    if v > result.sheet[k].tol]
        banner = ("<div class='banner fail'>SPECS NOT MET: "
                  + _esc(", ".join(bad)) + "</div>")

    notes = "\n".join(f"<div class='note'>{_esc(n)}</div>" for n in result.notes)
    op = ctx.operating

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nebula design report - {_esc(sheet.name)}</title>
<style>{_CSS}</style></head><body><main>

<h1>Automated analog equaliser design</h1>
<p class="sub">{_esc(sheet.name)} &middot; {op.data_rate / 1e9:g} Gb/s NRZ &middot;
Nyquist {op.nyquist / 1e9:g} GHz &middot; PDK <code>{_esc(ctx.pdk.name)}</code> &middot;
evaluator <code>{_esc(result.backend)}</code> &middot; corner set
<code>{_esc(result.stage)}</code> ({len(result.per_corner)} corners) &middot;
{result.wall_clock_s:.1f}&nbsp;s</p>
{banner}
{notes}

<h2>Specification results (worst case over PVT)</h2>
<div class="scroll"><table>
<tr><th>spec</th><th>description</th><th class="num">range/target</th>
<th class="num">setpoint</th><th class="num">worst case</th>
<th class="num">nominal</th><th class="num">margin</th><th>status</th></tr>
{_spec_rows(result)}
</table></div>
<p class="sub">Margin is normalised and signed: positive means the spec is met,
and the magnitude is the fraction of slack. For <code>peaking_db</code> and
<code>fpeak</code> the status also requires the nominal value to sit within the
setpoint tolerance (1% ideal, 5% hard cap).</p>

<h2>Setpoint tracking (nominal corner)</h2>
<div class="scroll"><table>
<tr><th>spec</th><th class="num">setpoint</th><th class="num">band</th>
<th class="num">nominal</th><th class="num">error</th><th>tier</th></tr>
{_tracking_rows(result)}
</table></div>
<p class="sub">Tight tolerances apply at nominal only: other PVT corners need
only stay inside the wide range. The 1% tier is the target; 5% is the hard
acceptance cap.</p>

<h2>Final sizing</h2>
<div class="scroll"><table>
<tr><th>parameter</th><th>role</th><th class="num">value</th></tr>
{_design_rows(result, ctx)}
</table></div>

<h2>Schematic</h2>
<div class="card">{schematic}</div>

<h2>Response, pulse and eye</h2>
<div class="grid">
  <figure class="card">{resp_plot}
    <figcaption>The CTLE boost is placed to flatten the channel's loss slope
    through Nyquist. The shaded band is the required tuning range for the
    peak.</figcaption></figure>
  <figure class="card">{eye_plot}
    <figcaption>Worst-case (peak-distortion) eye opening versus sampling phase.
    Horizontal opening is the contiguous width above zero; vertical opening is
    the maximum.</figcaption></figure>
  <figure class="card">{pulse_plot}
    <figcaption>Single-bit response after the channel and the CTLE. The 1-tap
    DFE cancels the first post-cursor; what remains is residual ISI.</figcaption>
  </figure>
</div>

<h2>Operating point</h2>
<div class="scroll"><table>
<tr><th>quantity</th><th>meaning</th><th class="num">value</th></tr>
{_annotation_cards(result.annotations)}
</table></div>

<h2>PVT corners</h2>
<div class="scroll"><table>{_corner_rows(result)}</table></div>

<h2>Method</h2>
<p class="sub">
Eye metrics come from peak distortion analysis of the pulse response rather
than a PRBS transient: for a linear channel the worst data pattern is known in
closed form, so one AC sweep gives the worst-case eye at a fraction of the
cost. Noise is the output noise integrated over
{op.noise_f_lo / 1e6:g}&nbsp;MHz&ndash;{op.noise_f_hi / 1e9:g}&nbsp;GHz and
referred to the input by the gain at Nyquist. HD3 is a coherent FFT of a short
{op.hd3_test_freq / 1e6:g}&nbsp;MHz single-tone transient at
{op.hd3_test_amp * 1e3:g}&nbsp;mV differential peak. Area is estimated from
device geometry, sheet resistance and capacitor density with a
{ctx.pdk.area_overhead:g}&times; layout overhead.
</p>

</main></body></html>
"""


def write_html_report(result: SignoffResult, ctx: EvalContext,
                      path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(build_html_report(result, ctx), encoding="utf-8")
    return p
