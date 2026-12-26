"""Surrogate in the loop, SPICE on the leash.

The agent gets surrogate speed for the millions of steps that make up a
training run, while SPICE periodically re-anchors the surrogate so the two do
not drift apart.  Three rules keep this honest:

1. **Anchor on the good designs.**  Re-anchoring on random junk teaches the
   calibration nothing; anchors are only spent on designs whose surrogate
   metrics are close to meeting the specs, which is where accuracy matters.
2. **Never report a surrogate number as sign-off.**  :meth:`signoff` always
   runs SPICE, and the report labels every number with its source.
3. **Degrade loudly, not silently.**  If ngspice is missing the backend still
   works, but ``spice_available`` is False and every consumer says so.
"""

from __future__ import annotations

import warnings

from ..metrics import METRIC_KEYS, Metrics
from ..params import Design
from ..pdk import Corner
from ..specs import SpecSheet
from .base import EvalContext, SimBackend
from .calibrate import CORRECTION_MODE, Calibration
from .surrogate import SurrogateBackend


class HybridBackend(SimBackend):
    name = "hybrid"

    def __init__(self, ctx: EvalContext, spice_every: int = 1000,
                 ema: float = 0.25, anchor_margin: float = -0.15,
                 sheet: SpecSheet | None = None,
                 calibration: Calibration | None = None, **spice_kwargs):
        super().__init__(ctx)
        self.calibration = calibration if calibration is not None else Calibration()
        self.surrogate = SurrogateBackend(ctx, self.calibration)
        self.spice_every = int(spice_every)
        self.ema = float(ema)
        self.anchor_margin = float(anchor_margin)
        self.sheet = sheet
        self.n_evals = 0
        self.n_valid_evals = 0
        self.n_anchors = 0
        self.n_anchor_checks = 0
        self.n_anchor_skips = 0
        self._valid_since_anchor = 0
        self.spice: SimBackend | None = None
        try:
            from .ngspice import NgspiceBackend

            self.spice = NgspiceBackend(ctx, **spice_kwargs)
        except Exception as exc:
            warnings.warn(
                f"hybrid backend: SPICE unavailable ({exc}); running surrogate-only. "
                "Results will not be sign-off quality.",
                RuntimeWarning, stacklevel=2,
            )

    @property
    def spice_available(self) -> bool:
        return self.spice is not None

    def update_sheet(self, sheet: SpecSheet) -> None:
        """Track the active spec sheet used to decide whether to anchor.

        Anchors are reserved for designs close to passing the *current* sheet;
        randomised training changes the sheet between episodes, so the gate
        must follow it.
        """
        self.sheet = sheet

    def _within_anchor_margin(self, raw: Metrics) -> bool:
        """True when raw corrected surrogate metrics are near the spec."""
        if self.sheet is None:
            return True
        worst_margin = float("inf")
        for spec in self.sheet:
            value = getattr(raw, spec.name, float("nan"))
            if value == value:
                if CORRECTION_MODE.get(spec.name) == "add":
                    value = value + self.calibration.add.get(spec.name, 0.0)
                else:
                    value = value * self.calibration.mul.get(spec.name, 1.0)
            worst_margin = min(worst_margin, spec.margin(value))
        if worst_margin == float("inf"):
            return True
        return worst_margin >= self.anchor_margin

    # ------------------------------------------------------------------ #
    def evaluate(self, design: Design, corner: Corner) -> Metrics:
        # Calibration.update expects the *raw* surrogate prediction; feeding
        # it the already-corrected metrics double-counts the correction and
        # converges to half the residual.  Apply the correction only after
        # any anchor for this evaluation has folded in fresh SPICE data.
        raw = self.surrogate.evaluate(design, corner, calibrate=False)
        self.n_evals += 1
        if raw.valid:
            self.n_valid_evals += 1
            if self.spice is not None and self.spice_every > 0:
                self._valid_since_anchor += 1
                if self._valid_since_anchor >= self.spice_every:
                    self._valid_since_anchor = 0
                    self.n_anchor_checks += 1
                    if self._within_anchor_margin(raw):
                        self._anchor(design, corner, raw)
                    else:
                        self.n_anchor_skips += 1
        m = self.calibration.apply(raw)
        m.extra["source"] = "surrogate"
        return m

    def update_context(self, ctx: EvalContext) -> None:
        """Switch use case while keeping calibration and anchor counters."""
        self.ctx = ctx
        self.surrogate.update_context(ctx)
        if self.spice is not None:
            self.spice.update_context(ctx)

    def cache_tag(self) -> str:
        # Calibration updates change surrogate outputs, so cached values from
        # before an anchor must not be reused.
        return f"cal{self.calibration.n_updates}"

    def _anchor(self, design: Design, corner: Corner, surrogate_m: Metrics) -> None:
        try:
            spice_m = self.spice.evaluate(design, corner)  # type: ignore[union-attr]
        except Exception as exc:  # pragma: no cover - simulator flakiness
            warnings.warn(f"SPICE anchor failed: {exc}", RuntimeWarning, stacklevel=2)
            return
        if not spice_m.valid:
            return
        self.calibration.update(surrogate_m, spice_m, self.ema)
        self.n_anchors += 1

    def stats(self) -> dict[str, float]:
        """Anchor count and current per-metric calibration values for logging."""
        out: dict[str, float] = {
            "hybrid_anchors": float(self.n_anchors),
            "hybrid_anchor_checks": float(self.n_anchor_checks),
            "hybrid_anchor_skips": float(self.n_anchor_skips),
        }
        for k in METRIC_KEYS:
            if CORRECTION_MODE.get(k) == "add":
                out[f"calibration_add_{k}"] = float(
                    self.calibration.add.get(k, 0.0))
            else:
                out[f"calibration_mul_{k}"] = float(
                    self.calibration.mul.get(k, 1.0))
            err = self.calibration.rel_error.get(k)
            out[f"calibration_err_{k}"] = (
                float(err) if err is not None else float("nan"))
        return out

    # ------------------------------------------------------------------ #
    def signoff(self, design: Design, corners: list[Corner]) -> list[Metrics]:
        """Always SPICE when available; surrogate only as an explicit fallback."""
        if self.spice is not None:
            return self.spice.evaluate_many(design, corners)
        out = self.surrogate.evaluate_many(design, corners)
        for m in out:
            m.extra["source"] = "surrogate (SPICE unavailable)"
        return out

    def close(self) -> None:
        if self.spice is not None:
            self.spice.close()
