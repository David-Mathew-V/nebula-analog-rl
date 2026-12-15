"""Full-PVT verification and artifact generation.

Everything the problem statement lists as a deliverable is produced here:

* the final sizing (``design.json``) and the SPICE deck that produced it;
* the resulting specs at every PVT corner, with worst case highlighted;
* the annotated schematic (``schematic.svg``);
* the HTML report with frequency response, pulse response and eye contour.

Sign-off never uses surrogate numbers when a simulator is available, and when
one is not available every artifact says so in plain text rather than quietly
presenting model output as measured data.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import METRIC_KEYS, Metrics
from .netlist import build_deck
from .params import Design
from .pda import interp_response
from .pdk import Corner, corner_set
from .schematic import save_schematic
from .sim.base import EvalContext, make_backend
from .sim.evaluator import DesignEvaluator, EvalResult
from .sim.surrogate import SurrogateBackend
from .specs import SpecSheet


@dataclass
class SignoffResult:
    design: Design
    sheet: SpecSheet
    worst: Metrics
    per_corner: list[Metrics]
    margins: dict[str, float]
    all_met: bool
    backend: str
    stage: str
    corners: list[Corner] = field(default_factory=list)
    curves: dict[str, Any] = field(default_factory=dict)
    annotations: dict[str, Any] = field(default_factory=dict)
    wall_clock_s: float = 0.0
    notes: list[str] = field(default_factory=list)
    #: Nominal-corner metrics and setpoint verdict.  ``range_met`` covers all
    #: corners; ``setpoints_met`` is the nominal-only tracking requirement.
    nominal: Metrics | None = None
    setpoints: dict[str, float] = field(default_factory=dict)
    tracking: dict[str, float] = field(default_factory=dict)
    range_met: bool = True
    setpoints_met: bool = True
    setpoint_tier: str | None = None

    @property
    def nominal_metrics(self) -> Metrics:
        return self.nominal if self.nominal is not None else self.per_corner[0] \
            if self.per_corner else self.worst

    # ------------------------------------------------------------------ #
    def corner_table(self) -> str:
        cols = ["corner"] + [k for k in METRIC_KEYS if k in self.sheet.names]
        rows = [cols]
        for m in self.per_corner:
            rows.append([m.corner] + [f"{getattr(m, k):.4g}" for k in cols[1:]])
        rows.append(["WORST"] + [f"{getattr(self.worst, k):.4g}" for k in cols[1:]])
        widths = [max(len(r[i]) for r in rows) for i in range(len(cols))]
        out = []
        for i, r in enumerate(rows):
            out.append("  ".join(c.ljust(widths[j]) for j, c in enumerate(r)).rstrip())
            if i == 0:
                out.append("  ".join("-" * w for w in widths))
        return "\n".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "design": self.design,
            "specs": self.sheet.to_dict(),
            "worst_case": self.worst.as_dict(),
            "margins": self.margins,
            "all_met": self.all_met,
            "range_met": self.range_met,
            "setpoints_met": self.setpoints_met,
            "setpoints": self.setpoints,
            "tracking": self.tracking,
            "setpoint_tier": self.setpoint_tier,
            "nominal": self.nominal_metrics.as_dict(),
            "backend": self.backend,
            "stage": self.stage,
            "per_corner": [{"corner": m.corner, "valid": m.valid,
                            "fail_reason": m.fail_reason, **m.as_dict()}
                           for m in self.per_corner],
            "annotations": {k: v for k, v in self.annotations.items()
                            if isinstance(v, (int, float, str, bool))},
            "wall_clock_s": self.wall_clock_s,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
def _curves(design: Design, ctx: EvalContext, sheet: SpecSheet,
            backend: Any, corner: Corner) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Frequency response, pulse response and eye contour for the report."""
    notes: list[str] = []
    sur = SurrogateBackend(ctx)
    ss = sur.small_signal(design, corner)
    h_model = sur.response(ss, ctx.freqs)

    h_plot, source = h_model, "analytic model"
    raw = None
    getter = getattr(backend, "ac_response", None)
    if getter is None and hasattr(backend, "spice"):
        getter = getattr(getattr(backend, "spice", None), "ac_response", None)
    if getter is not None:
        raw = getter(design, corner)
    if raw is not None:
        f_raw, h_raw = raw
        h_plot, source = interp_response(ctx.freqs, f_raw, h_raw), "ngspice .ac"
    else:
        notes.append("frequency-response plot uses the analytic model "
                     "(no simulator response available)")

    eye = ctx.analyzer.eye(h_plot, design["dfe_w1"], keep_waveform=True)
    ref = ctx.analyzer.reference_eye()

    # Plot band: two decades either side of Nyquist. Going out to the FFT
    # Nyquist (80 GHz) buries a 5 dB CTLE boost inside a 60 dB vertical range.
    f = ctx.freqs
    band = (f > 0.02 * ctx.operating.nyquist) & (f < 6.0 * ctx.operating.nyquist)
    ch_db = 20 * np.log10(np.maximum(np.abs(ctx.analyzer.h_ch[band]), 1e-9))
    eq_db = 20 * np.log10(np.maximum(np.abs(h_plot[band]), 1e-9))

    curves = {
        "source": source,
        "f": f[band].tolist(),
        "channel_db": ch_db.tolist(),
        "equalizer_db": eq_db.tolist(),
        "combined_db": (ch_db + eq_db).tolist(),
        "eye_contour_ui": eye.contour_ui.tolist(),
        "eye_contour_v": eye.contour_v.tolist(),
        "pulse_t_ui": (eye.pulse_t / ctx.operating.ui).tolist(),
        "pulse_v": eye.pulse_v.tolist(),
        "reference_eye_h": ref.eye_h,
        "reference_eye_v": ref.eye_v,
    }
    ann = dict(ss.extra)
    ann.update({
        "gm": ss.gm, "gm_id": ss.op1.gm_id, "ic": ss.op1.ic,
        "boost_lf_db": 20 * np.log10(max(ss.boost_lf, 1e-9)),
        "f_zero": ss.f_zero, "f_pole1": ss.f_pole1, "f_pole2": ss.f_pole2,
        "vout_dc": ss.vout_dc, "vs_dc": ss.vs_dc, "sat_margin": ss.sat_margin,
        "tail_margin": ss.tail_margin, "ft": ss.op1.ft, "cin": ss.cin,
        "cl": ss.cl, "dfe_tap_v": eye.dfe_tap_v,
        "main_cursor": eye.main_cursor, "post_cursor1": eye.post_cursor1,
        "post_cursor1_res": eye.post_cursor1_res,
        "channel_loss_nyquist_db": ctx.channel.insertion_loss_at(ctx.operating.nyquist),
    })
    return curves, ann, notes


# --------------------------------------------------------------------------- #
def run_signoff(design: Design, sheet: SpecSheet, ctx: EvalContext,
                backend: str = "surrogate", stage: str = "full",
                outdir: str | Path | None = None,
                backend_kwargs: dict[str, Any] | None = None) -> SignoffResult:
    t0 = time.time()
    be = make_backend(backend, ctx, **(backend_kwargs or {}))
    ev = DesignEvaluator(be, sheet, ctx, stage=stage, cache=None)

    res: EvalResult = ev.signoff(design, stage=stage)
    corners = corner_set(stage, vdd_nom=ctx.operating.vdd, vdd_tol=ctx.pdk.vdd_tol)
    nominal = corners[0]

    curves, ann, notes = _curves(design, ctx, sheet, be, nominal)
    if backend == "surrogate":
        notes.append("BACKEND = surrogate: these are analytic-model numbers, "
                     "not SPICE sign-off. Re-run with --backend ngspice against "
                     "a real PDK before taping out.")
    if hasattr(be, "spice_available") and not be.spice_available:  # hybrid w/o ngspice
        notes.append("hybrid backend fell back to the surrogate: ngspice was not found.")

    out = SignoffResult(
        design=dict(design), sheet=sheet, worst=res.worst,
        per_corner=res.per_corner, margins=res.margins, all_met=res.all_met,
        backend=backend, stage=stage, corners=corners, curves=curves,
        annotations=ann, wall_clock_s=time.time() - t0, notes=notes,
        nominal=res.nominal, setpoints={s.name: s.setpoint for s in sheet
                                        if s.setpoint is not None},
        tracking=dict(res.tracking), range_met=res.range_met,
        setpoints_met=res.setpoints_ok, setpoint_tier=res.setpoint_tier,
    )

    if outdir is not None:
        write_artifacts(out, ctx, outdir)
    ev.close()
    return out


# --------------------------------------------------------------------------- #
def write_artifacts(result: SignoffResult, ctx: EvalContext,
                    outdir: str | Path) -> Path:
    """Write design, netlist, schematic, JSON results and the HTML report."""
    from .report import write_html_report

    d = Path(outdir)
    d.mkdir(parents=True, exist_ok=True)

    (d / "design.json").write_text(json.dumps(result.design, indent=2), encoding="utf-8")
    (d / "signoff.json").write_text(json.dumps(result.to_dict(), indent=2, default=str),
                                    encoding="utf-8")
    result.sheet.save(d / "specs.json")

    op = ctx.operating
    for corner in result.corners[: min(len(result.corners), 5)]:
        deck = build_deck(result.design, corner, ctx.pdk, cload=op.cload,
                          dfe_summer_cap=ctx.dfe_summer_cap,
                          r_source=ctx.r_source_diff, mirror_ratio=ctx.mirror_ratio,
                          hd3_freq=op.hd3_test_freq, hd3_amp=op.hd3_test_amp,
                          noise_lo=op.noise_f_lo, noise_hi=op.noise_f_hi)
        (d / f"netlist_{corner.key}.sp").write_text(deck, encoding="utf-8")

    save_schematic(result.design, d / "schematic.svg", result.annotations,
                   title=f"CTLE + 1-tap DFE  |  {result.sheet.name}")
    (d / "spec_table.txt").write_text(
        result.sheet.table(result.worst.as_dict()) + "\n\n" + result.corner_table(),
        encoding="utf-8")
    write_html_report(result, ctx, d / "report.html")
    return d
