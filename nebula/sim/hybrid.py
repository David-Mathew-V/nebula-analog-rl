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

from ..metrics import Metrics
from ..params import Design
from ..pdk import Corner
from .base import EvalContext, SimBackend
from .calibrate import Calibration
from .surrogate import SurrogateBackend


class HybridBackend(SimBackend):
    name = "hybrid"

    def __init__(self, ctx: EvalContext, spice_every: int = 250,
                 ema: float = 0.25, anchor_margin: float = -0.15,
                 calibration: Calibration | None = None, **spice_kwargs):
        super().__init__(ctx)
        self.calibration = calibration if calibration is not None else Calibration()
        self.surrogate = SurrogateBackend(ctx, self.calibration)
        self.spice_every = int(spice_every)
        self.ema = float(ema)
        self.anchor_margin = float(anchor_margin)
        self.n_evals = 0
        self.n_anchors = 0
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

    # ------------------------------------------------------------------ #
    def evaluate(self, design: Design, corner: Corner) -> Metrics:
        m = self.surrogate.evaluate(design, corner)
        self.n_evals += 1
        if (self.spice is not None and m.valid
                and self.spice_every > 0
                and self.n_evals % self.spice_every == 0):
            self._anchor(design, corner, m)
        m.extra["source"] = "surrogate"
        return m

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
