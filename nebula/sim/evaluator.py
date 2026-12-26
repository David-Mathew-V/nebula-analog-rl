"""Corner orchestration: the object the RL environment actually talks to.

Two mechanisms keep the simulation budget under control.

**Short-circuit on the nominal corner.**  The nominal corner is always a member
of every corner set, so a design that fails at nominal *cannot* pass worst
case.  Evaluating the remaining corners after a nominal failure buys nothing,
so we stop.  This is an exact early exit, not an approximation -- the pass/fail
verdict is identical.  On a typical training run it removes 60-80% of all
corner simulations, because most of what the agent proposes early on is bad.

**Corner escalation.**  Training starts at the nominal corner alone and widens
to the full PVT set only after the agent can reliably pass the current set.
Paying for 21 corners while the agent still cannot get the peaking frequency
right is pure waste; paying for them at the end is mandatory.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..metrics import Metrics
from ..params import Design
from ..pdk import ESCALATION, Corner, corner_set
from ..specs import SpecSheet
from .base import EvalContext, SimBackend
from .cache import CachedBackend, ResultCache


@dataclass
class EvalResult:
    worst: Metrics
    per_corner: list[Metrics] = field(default_factory=list)
    margins: dict[str, float] = field(default_factory=dict)
    all_met: bool = False
    stage: str = "nominal"
    short_circuited: bool = False
    #: Nominal-corner metrics (``per_corner[0]`` when available).  Setpoint
    #: tracking is a nominal-only requirement, so it is checked here, not on
    #: the worst-case merged metrics.
    nominal: Metrics | None = None
    #: Relative setpoint error per tracked spec, at the nominal corner.
    tracking: dict[str, float] = field(default_factory=dict)
    setpoints_ok: bool = True
    #: ``1`` at the target, ``0`` at the tolerance edge, negative outside.
    setpoint_margin: float = 1.0
    setpoint_tier: str | None = None

    @property
    def valid(self) -> bool:
        return self.worst.valid

    @property
    def nominal_metrics(self) -> Metrics:
        return self.nominal if self.nominal is not None else self.worst

    @property
    def range_met(self) -> bool:
        return self.worst.valid and all(m >= 0.0 for m in self.margins.values())

    @property
    def min_margin(self) -> float:
        return min(self.margins.values()) if self.margins else -1.0

    @property
    def quality(self) -> float:
        """Combined margin used to rank candidates (range and setpoint)."""
        return min(self.min_margin, self.setpoint_margin)

    @property
    def failures(self) -> list[str]:
        out = [k for k, v in self.margins.items() if v < 0.0]
        if not self.setpoints_ok:
            out += [f"{k}:setpoint" for k in self.tracking]
        return out


class DesignEvaluator:
    """Evaluates a design over a PVT corner set and reports worst case."""

    def __init__(self, backend: SimBackend, sheet: SpecSheet, ctx: EvalContext,
                 stage: str = "nominal", cache: ResultCache | None = None,
                 successes_to_escalate: int = 8):
        self.sheet = sheet
        self.ctx = ctx
        self.backend = CachedBackend(backend, cache) if cache is not None else backend
        self.raw_backend = backend
        self.set_sheet(sheet)
        self.stage_index = max(0, ESCALATION.index(stage) if stage in ESCALATION else 0)
        self.successes_to_escalate = int(successes_to_escalate)
        self._success_run = 0

        self.n_design_evals = 0
        self.n_corner_sims = 0
        self.n_corner_sims_skipped = 0
        self.sim_seconds = 0.0

    # ------------------------------------------------------------------ #
    @property
    def stage(self) -> str:
        return ESCALATION[self.stage_index]

    def corners(self) -> list[Corner]:
        op = self.ctx.operating
        return corner_set(self.stage, vdd_nom=op.vdd,
                          vdd_tol=self.ctx.pdk.vdd_tol)

    def set_stage(self, stage: str) -> None:
        self.stage_index = ESCALATION.index(stage)
        self._success_run = 0

    def set_sheet(self, sheet: SpecSheet) -> None:
        """Point the evaluator and backend at a new (possibly randomised) sheet."""
        self.sheet = sheet
        setter = getattr(self.raw_backend, "update_sheet", None)
        if callable(setter):
            setter(sheet)

    def update_context(self, ctx: EvalContext) -> None:
        """Retarget the backend in place, preserving calibration and caches."""
        self.ctx = ctx
        self.backend.update_context(ctx)

    def record_episode(self, success: bool) -> bool:
        """Advance the corner ladder after consecutive successful episodes.

        Escalation is deliberately episode-level: success terminates an
        episode immediately, so a per-evaluation counter could only increment
        once per episode and was reset by every failed step in the next one.
        That made the original streak practically unreachable.

        Returns True when the stage moved.
        """
        if success:
            self._success_run += 1
        else:
            self._success_run = 0
        if (self._success_run >= self.successes_to_escalate
                and self.stage_index < len(ESCALATION) - 1):
            self.stage_index += 1
            self._success_run = 0
            return True
        return False

    # ------------------------------------------------------------------ #
    def margin_of(self, metric_name: str, value: float) -> float:
        """Raises KeyError for metrics with no spec, which is what tells
        :meth:`Metrics.worst_case` to average them instead of picking a worst
        case that would be meaningless."""
        return self.sheet[metric_name].margin(value)

    def evaluate(self, design: Design, corners: list[Corner] | None = None,
                 short_circuit: bool = True, escalate: bool = True) -> EvalResult:
        cs = corners if corners is not None else self.corners()
        self.n_design_evals += 1

        first = self.backend.evaluate(design, cs[0])
        self.n_corner_sims += 1
        self.sim_seconds += first.sim_time

        records = [first]
        short = False
        nominal_ok = first.valid and self.sheet.all_met(first.as_dict())
        if len(cs) > 1:
            if short_circuit and not nominal_ok:
                self.n_corner_sims_skipped += len(cs) - 1
                short = True
            else:
                rest = self.backend.evaluate_many(design, cs[1:])
                records.extend(rest)
                self.n_corner_sims += len(rest)
                self.sim_seconds += sum(r.sim_time for r in rest)

        worst = (records[0] if len(records) == 1
                 else Metrics.worst_case(records, self.margin_of))
        margins = self.sheet.margins(worst.as_dict())
        nominal = first
        nominal_dict = nominal.as_dict()
        range_ok = worst.valid and all(m >= 0.0 for m in margins.values())
        setpoints_ok = self.sheet.setpoints_met(nominal_dict)
        all_met = range_ok and setpoints_ok

        res = EvalResult(
            worst=worst, per_corner=records, margins=margins,
            all_met=all_met, stage=self.stage, short_circuited=short,
            nominal=nominal, tracking=self.sheet.setpoint_errors(nominal_dict),
            setpoints_ok=setpoints_ok,
            setpoint_margin=self.sheet.setpoint_min_margin(nominal_dict),
            setpoint_tier=self.sheet.tracking_tier(nominal_dict),
        )
        # ``escalate`` is retained for call-site compatibility; stage
        # transitions are driven by ``record_episode`` at episode end.
        return res

    # ------------------------------------------------------------------ #
    def signoff(self, design: Design, stage: str = "full") -> EvalResult:
        """Full-PVT evaluation with no short-circuiting and no escalation."""
        op = self.ctx.operating
        cs = corner_set(stage, vdd_nom=op.vdd, vdd_tol=self.ctx.pdk.vdd_tol)
        backend = self.raw_backend
        if hasattr(backend, "signoff"):
            records = backend.signoff(design, cs)  # type: ignore[attr-defined]
        else:
            records = backend.evaluate_many(design, cs)
        worst = Metrics.worst_case(records, self.margin_of)
        margins = self.sheet.margins(worst.as_dict())
        nominal_dict = records[0].as_dict()
        range_ok = worst.valid and all(m >= 0 for m in margins.values())
        setpoints_ok = self.sheet.setpoints_met(nominal_dict)
        return EvalResult(
            worst=worst, per_corner=records, margins=margins,
            all_met=range_ok and setpoints_ok, stage=stage,
            nominal=records[0], tracking=self.sheet.setpoint_errors(nominal_dict),
            setpoints_ok=setpoints_ok,
            setpoint_margin=self.sheet.setpoint_min_margin(nominal_dict),
            setpoint_tier=self.sheet.tracking_tier(nominal_dict),
        )

    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, float]:
        total = self.n_corner_sims + self.n_corner_sims_skipped
        cache = getattr(self.backend, "cache", None)
        out = {
            "design_evals": self.n_design_evals,
            "corner_sims": self.n_corner_sims,
            "corner_sims_skipped": self.n_corner_sims_skipped,
            "short_circuit_saving": (self.n_corner_sims_skipped / total) if total else 0.0,
            "sim_seconds": self.sim_seconds,
            "stage": self.stage,
        }
        if cache is not None:
            out.update({f"cache_{k}": v for k, v in cache.stats().items()})
        return out

    def close(self) -> None:
        self.backend.close()
