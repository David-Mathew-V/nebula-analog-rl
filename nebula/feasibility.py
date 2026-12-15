"""Is the requested setpoint pair reachable at all?

A setpoint run can fail for two very different reasons:

* the setpoint pair itself is outside what this topology / design space / PDK
  can deliver, or
* the setpoint pair is reachable, but not *simultaneously* with the other six
  specs at full PVT.

Neither is a proof of physical impossibility -- it is a statement about one
search budget in one design space -- and the report says so explicitly.  When
the primary run fails, :func:`assess` re-runs two constrained searches:

``target_first``
    chase only ``peaking_db``/``fpeak`` and report which other specs break.
``specs_first``
    satisfy the other six specs at *full PVT* and get as close to the
    setpoints as the remaining freedom allows.

The pair of answers, plus the verdict matrix, tells the user which side of the
conflict is actually binding.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .analytic import analytic_design, coordinate_refine
from .metrics import Metrics
from .optimize import Objective
from .params import Design
from .sim.base import EvalContext
from .sim.evaluator import EvalResult
from .specs import SETPOINT_TOL, SpecSheet

#: Verdict labels, in the order they are tested.
FEASIBLE = "FEASIBLE"
FEASIBLE_LATE = "FEASIBLE (late)"
CONFLICT = "CONFLICT"
TARGET_UNREACHABLE = "TARGET_UNREACHABLE"
OTHER_SPECS_UNREACHABLE = "OTHER_SPECS_UNREACHABLE"
NOTHING_VALID = "NOTHING_VALID"


@dataclass
class Alternative:
    kind: str
    design: Design
    result: EvalResult
    metrics: dict[str, float] = field(default_factory=dict)
    tracking: dict[str, float] = field(default_factory=dict)
    other_failures: list[str] = field(default_factory=list)
    all_met: bool = False
    verified_full: bool = False

    @property
    def worst_tracking(self) -> float:
        return max(self.tracking.values()) if self.tracking else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "design": self.design,
            "metrics": self.metrics,
            "tracking": self.tracking,
            "worst_tracking": self.worst_tracking,
            "other_failures": self.other_failures,
            "all_met": self.all_met,
            "verified_full": self.verified_full,
            "margins": self.result.margins,
        }


@dataclass
class FeasibilityReport:
    verdict: str
    primary: EvalResult | None = None
    primary_tracking: dict[str, float] = field(default_factory=dict)
    alt_target: Alternative | None = None
    alt_specs: Alternative | None = None
    promoted: Alternative | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    wall_clock_s: float = 0.0

    @property
    def feasible(self) -> bool:
        return self.verdict in (FEASIBLE, FEASIBLE_LATE)

    @property
    def promoted_design(self) -> Design | None:
        if self.verdict == FEASIBLE_LATE and self.promoted is not None:
            return self.promoted.design
        return None

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "feasible": self.feasible,
            "primary_tracking": self.primary_tracking,
            "evidence": self.evidence,
            "notes": self.notes,
            "wall_clock_s": self.wall_clock_s,
            "alt_target": self.alt_target.to_dict() if self.alt_target else None,
            "alt_specs": self.alt_specs.to_dict() if self.alt_specs else None,
            "promoted": self.promoted.to_dict() if self.promoted else None,
        }

    def summary(self) -> str:
        lines = [f"VERDICT : {self.verdict}"]
        if self.primary_tracking:
            err = ", ".join(f"{k} {100 * v:+.2f}%"
                            for k, v in self.primary_tracking.items())
            lines.append(f"PRIMARY : {err}")
        ev = self.evidence
        if ev:
            lines.append(
                f"EVIDENCE: restarts={ev.get('restarts_run', '?')} "
                f"best_err={100 * ev.get('best_error', 0.0):.2f}% "
                f"stalled={ev.get('stalled', False)} "
                f"elapsed={ev.get('seconds', 0.0):.1f}s"
            )
        for a in (self.alt_target, self.alt_specs):
            if a is None:
                continue
            err = ", ".join(f"{k} {100 * v:+.2f}%"
                            for k, v in a.tracking.items())
            status = "all other specs PASS" if not a.other_failures else \
                "FAIL: " + ", ".join(a.other_failures)
            lines.append(f"{a.kind:<12} {err}  | {status}")
        for n in self.notes:
            lines.append(f"note: {n}")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
def _tracked_names(sheet: SpecSheet) -> list[str]:
    return [s.name for s in sheet if s.setpoint is not None]


def _other_failures(sheet: SpecSheet, metrics: MappingLike) -> list[str]:
    tracked = set(_tracked_names(sheet))
    out = []
    for s in sheet:
        if s.name in tracked:
            continue
        m = s.margin(metrics.get(s.name, float("nan")))
        if m < 0.0:
            out.append(s.name)
    return out


def _tracked_range_ok(sheet: SpecSheet, metrics: MappingLike) -> bool:
    """Are the tracked specs inside their wide range (ignoring the six)?"""
    for s in sheet:
        if s.setpoint is None:
            continue
        if s.margin(metrics.get(s.name, float("nan"))) < 0.0:
            return False
    return True


MappingLike = dict[str, float]


def _evaluate_full(design: Design, sheet: SpecSheet, ctx: EvalContext,
                   backend: str, stage: str) -> EvalResult:
    """Full-PVT evaluation with no escalation, for verification only."""
    from .sim.base import make_backend
    from .sim.evaluator import DesignEvaluator

    be = make_backend(backend, ctx)
    ev = DesignEvaluator(be, sheet, ctx, stage=stage, cache=None)
    try:
        return ev.signoff(design, stage=stage)
    finally:
        ev.close()


class _Stalled(Exception):
    """Raised internally to stop a search that has stopped making progress."""


def _search(objective: Objective, sheet: SpecSheet, ctx: EvalContext,
            seed: int, evals: int, rounds: int,
            restart: int = 0, stall_evals: int = 20
            ) -> tuple[Design, EvalResult | None]:
    """Analytic start + coordinate refinement, with a small random fallback.

    The budget is expressed in design evaluations; ``coordinate_refine`` spends
    most of it.  Each restart perturbs the analytic start so independent runs
    actually explore different basins instead of repeating the same answer.

    A stall guard aborts a restart when the best setpoint error has not moved
    by more than 0.2 percentage points in ``stall_evals`` evaluations.  That is
    the "give up" signal: continuing buys noise, not a better answer.
    """
    rng = np.random.default_rng(seed + 101 * restart)
    d0 = analytic_design(sheet, ctx)
    if restart:
        d0 = objective.space.sample(rng, around=d0,
                                    spread=min(0.1 * restart, 0.4))

    state = {"best": float("inf"), "no_gain": 0, "stalled": False}

    def score(d):
        s = objective(d)
        r = objective.best_result
        err = (max(r.tracking.values())
               if r is not None and getattr(r, "tracking", None) else 0.0)
        if err < state["best"] - 0.002:
            state["best"] = err
            state["no_gain"] = 0
        else:
            state["no_gain"] += 1
        if stall_evals and state["no_gain"] >= stall_evals:
            state["stalled"] = True
            raise _Stalled
        return s

    try:
        coordinate_refine(d0, score, objective.space, rounds=rounds)
    except _Stalled:
        pass

    # If refinement left the analytic basin cold, spend the remainder on a few
    # random seeds.  Cheap, and it is what turns "one local minimum" into a
    # credible infeasibility claim.  No point after a stall, though.
    if not state["stalled"]:
        remaining = max(0, evals - objective.n_evals)
        per_seed = 1 + rounds * 2 * len(objective.space)
        for _ in range(max(0, remaining // max(per_seed, 1))):
            objective(objective.space.sample(rng))
    return objective.best_design or objective.space.default(), \
        objective.best_result


def _run_primary_restarts(sheet: SpecSheet, ctx: EvalContext, backend: str,
                          stage: str, seed: int, restarts: int,
                          evals: int, rounds: int,
                          primary: EvalResult | None,
                          primary_design: Design | None = None,
                          stall_window: int = 20) -> tuple[
                              Design | None, EvalResult | None, dict[str, Any]]:
    """Independent tries at the *combined* problem, with stall detection."""
    best = primary
    best_design = primary_design
    best_err = (max(primary.tracking.values()) if primary and primary.tracking
                else float("inf"))
    start_err = best_err
    no_gain = 0
    run = 0
    t0 = time.time()
    for run in range(1, max(restarts, 1) + 1):
        obj = Objective(sheet, ctx, backend, stage=stage, mode="combined")
        try:
            d, res = _search(obj, sheet, ctx, seed, evals, rounds,
                             restart=run)
        finally:
            obj.close()
        if res is None:
            continue
        err = max(res.tracking.values()) if res.tracking else 0.0
        if err < best_err - 0.002:
            no_gain = 0
        else:
            no_gain += 1
        if err < best_err:
            best, best_design, best_err = res, d, err
        if best is not None and best.all_met:
            break
        if no_gain >= stall_window:
            break
    evidence = {
        "restarts_run": run,
        "restarts_requested": restarts,
        "best_error": best_err,
        "start_error": start_err,
        "stalled": bool(no_gain >= stall_window),
        "seconds": time.time() - t0,
        "evals_per_restart": evals,
        "stall_window": stall_window,
    }
    return best_design, best, evidence


def assess(design: Design, sheet: SpecSheet, ctx: EvalContext,
           primary: EvalResult | None, backend: str = "surrogate",
           stage: str = "full", refine_stage: str = "fast",
           restarts: int = 3, evals: int = 150, rounds: int = 6,
           seed: int = 0) -> FeasibilityReport:
    """Decide feasibility and, when the primary failed, build both alternates."""
    t0 = time.time()
    tracked = _tracked_names(sheet)
    notes: list[str] = []

    if primary is not None and primary.all_met:
        return FeasibilityReport(
            verdict=FEASIBLE, primary=primary,
            primary_tracking=dict(primary.tracking),
            evidence={"restarts_run": 0, "best_error": 0.0,
                      "seconds": time.time() - t0},
        )

    if not tracked:
        notes.append("no setpoints configured; nothing to assess")
        return FeasibilityReport(verdict=NOTHING_VALID, primary=primary,
                                 notes=notes,
                                 wall_clock_s=time.time() - t0)

    outside = [s.name for s in sheet
               if s.setpoint is not None and not (s.lo <= s.setpoint <= s.hi)]
    if outside:
        notes.append("setpoint outside the declared range for "
                     f"{', '.join(outside)}; the range gate cannot pass")

    # Re-run the combined problem a few times so "unreachable" is not one
    # unlucky local minimum.
    best_design, best_primary, evidence = _run_primary_restarts(
        sheet, ctx, backend, refine_stage, seed, restarts, evals, rounds,
        primary, primary_design=design)

    if best_primary is not None and best_primary.all_met:
        # Promotion must survive the full corner set, not just the screening
        # set the restarts searched on.
        cand = best_design or design
        full = _evaluate_full(cand, sheet, ctx, backend, stage)
        if full.all_met:
            promoted = Alternative(
                kind="target_first", design=cand,
                result=full, metrics=full.worst.as_dict(),
                tracking=dict(full.tracking), other_failures=[],
                all_met=True, verified_full=True)
            return FeasibilityReport(
                verdict=FEASIBLE_LATE, primary=full,
                primary_tracking=dict(full.tracking),
                alt_target=promoted, promoted=promoted,
                evidence=evidence, notes=notes,
                wall_clock_s=time.time() - t0,
            )
        best_design, best_primary = cand, full

    # ----- Alternate A: chase the setpoints only ------------------------- #
    obj_a = Objective(sheet, ctx, backend, stage=refine_stage,
                      mode="target_first")
    try:
        d_a, res_a = _search(obj_a, sheet, ctx, seed + 1, evals, rounds)
    finally:
        obj_a.close()
    # Report A's collateral damage on the full PVT set, not the screening set.
    res_a_full = _evaluate_full(d_a, sheet, ctx, backend, stage)
    alt_a = _make_alt("target_first", d_a, res_a_full, sheet,
                      full=res_a_full)

    # ----- Alternate B: satisfy the other six at full PVT ---------------- #
    obj_b = Objective(sheet, ctx, backend, stage=refine_stage,
                      mode="specs_first")
    try:
        d_b, res_b = _search(obj_b, sheet, ctx, seed + 2, evals, rounds)
    finally:
        obj_b.close()
    # Verify on the full PVT set, not the screening set.
    res_b_full = _evaluate_full(d_b, sheet, ctx, backend, stage)
    alt_b = _make_alt("specs_first", d_b, res_b_full, sheet,
                      full=res_b_full)

    a_target = (alt_a.worst_tracking <= SETPOINT_TOL
                and _tracked_range_ok(sheet, alt_a.metrics))
    a_valid = bool(alt_a.result.valid)
    b_others = not alt_b.other_failures
    b_valid = bool(alt_b.result.valid)

    b_target = (alt_b.worst_tracking <= SETPOINT_TOL
                and _tracked_range_ok(sheet, alt_b.metrics))
    a_others = not alt_a.other_failures
    promoted: Alternative | None = None

    if a_valid and a_target and a_others:
        # A turned out to satisfy everything: the primary found a local
        # minimum, not an infeasible problem.
        verdict, promoted = FEASIBLE_LATE, alt_a
    elif b_valid and b_others and b_target:
        # Same for B: it met the other specs *and* the setpoint band.
        verdict, promoted = FEASIBLE_LATE, alt_b
    elif not a_valid and not b_valid:
        verdict = NOTHING_VALID
    elif b_others:
        # B found a design that at least meets everything else.
        verdict = CONFLICT if a_target else TARGET_UNREACHABLE
    elif a_valid and a_target:
        verdict = OTHER_SPECS_UNREACHABLE
    else:
        verdict = NOTHING_VALID

    if promoted is not None:
        notes.append(f"the {promoted.kind} alternate satisfies every "
                     "requirement; promoting it")

    if verdict == TARGET_UNREACHABLE:
        notes.append(
            f"no design met both the ±{SETPOINT_TOL * 100:g}% setpoint band "
            "and the spec range, even ignoring the other specs")
    elif verdict == OTHER_SPECS_UNREACHABLE:
        notes.append(
            "the setpoint pair is reachable, but only by giving up specs "
            "that full-PVT sign-off requires")
    elif verdict == CONFLICT:
        notes.append(
            "both halves are individually reachable, but no single design "
            "satisfies both")
    elif verdict == NOTHING_VALID:
        notes.append("no valid bias point was found for one or both alternates")

    if verdict not in (FEASIBLE, FEASIBLE_LATE):
        notes.append(
            "'unreachable' is scoped to this topology, design space, PDK and "
            "search budget -- not a claim of physical impossibility")

    return FeasibilityReport(
        verdict=verdict, primary=best_primary,
        primary_tracking=(dict(best_primary.tracking) if best_primary else {}),
        alt_target=alt_a, alt_specs=alt_b, promoted=promoted,
        evidence=evidence, notes=notes, wall_clock_s=time.time() - t0,
    )


def _make_alt(kind: str, design: Design, res: EvalResult | None,
              sheet: SpecSheet,
              full: EvalResult | None = None) -> Alternative:
    use = full or res
    if use is None:
        return Alternative(kind=kind, design=design,
                           result=_invalid_result(), all_met=False)
    metrics = use.worst.as_dict()
    return Alternative(
        kind=kind, design=dict(design), result=use, metrics=metrics,
        tracking=dict(use.tracking),
        other_failures=_other_failures(sheet, metrics),
        all_met=bool(use.all_met), verified_full=full is not None,
    )


def _invalid_result() -> EvalResult:
    return EvalResult(worst=Metrics.invalid("feasibility search found nothing"),
                      margins={})


# --------------------------------------------------------------------------- #
def write_artifacts(report: FeasibilityReport, sheet: SpecSheet,
                    ctx: EvalContext, outdir: str | Path, backend: str,
                    stage: str) -> Path:
    """Write the verdict plus both alternate designs and their reports."""
    from .signoff import run_signoff

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feasibility.json").write_text(
        json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")

    for alt, sub in ((report.alt_target, "alt_target"),
                     (report.alt_specs, "alt_specs")):
        if alt is None:
            continue
        d = out / sub
        d.mkdir(parents=True, exist_ok=True)
        (d / "design.json").write_text(
            json.dumps(alt.design, indent=2), encoding="utf-8")
        try:
            run_signoff(alt.design, sheet, ctx, backend=backend, stage=stage,
                        outdir=d)
        except Exception as exc:  # pragma: no cover - defensive
            (d / "error.txt").write_text(str(exc), encoding="utf-8")
    return out
