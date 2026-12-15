"""Residual calibration of the surrogate against SPICE.

The surrogate gets the *shape* of the design space right but is systematically
off in absolute terms -- typically optimistic on bandwidth (it has one output
pole, BSIM has several) and pessimistic on distortion.  A single scalar
correction per metric removes most of that bias, which is all the agent needs:
it optimises a ranking, so a consistent offset matters far more than scatter.

Corrections are applied as
    additive     for metrics already in dB or in UI
    multiplicative for everything else
and are updated with an exponential moving average so that one noisy SPICE
run cannot swing the surrogate.

This is intentionally *not* a learned neural surrogate.  A per-metric scalar is
auditable, cannot hallucinate a design that does not exist, and needs a handful
of SPICE points rather than thousands.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..metrics import METRIC_KEYS, Metrics

#: How each metric's residual is represented.
CORRECTION_MODE: dict[str, str] = {
    "dc_gain_db": "add",
    "peaking_db": "add",
    "fpeak": "mul",
    "bw_3db": "mul",
    "hd3_db": "add",
    "noise_rms": "mul",
    "power": "mul",
    "area": "mul",
    "eye_h": "add",
    "eye_v": "mul",
}

#: Corrections outside these bounds indicate the surrogate is structurally
#: wrong for that design rather than merely biased; clamping keeps a bad SPICE
#: point from poisoning the model.
_MUL_CLAMP = (0.2, 5.0)
_ADD_CLAMP = (-20.0, 20.0)


@dataclass
class Calibration:
    """Per-metric residual correction, learned from SPICE observations."""

    add: dict[str, float] = field(default_factory=dict)
    mul: dict[str, float] = field(default_factory=dict)
    n_updates: int = 0
    rel_error: dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    def apply(self, m: Metrics) -> Metrics:
        if not m.valid:
            return m
        for k in METRIC_KEYS:
            v = getattr(m, k)
            if v is None or v != v:
                continue
            if CORRECTION_MODE.get(k) == "add":
                setattr(m, k, v + self.add.get(k, 0.0))
            else:
                setattr(m, k, v * self.mul.get(k, 1.0))
        return m

    # ------------------------------------------------------------------ #
    def update(self, surrogate: Metrics, spice: Metrics, ema: float = 0.25) -> None:
        """Fold one (surrogate, SPICE) pair into the running correction."""
        if not (surrogate.valid and spice.valid):
            return
        self.n_updates += 1
        for k in METRIC_KEYS:
            a, b = getattr(surrogate, k), getattr(spice, k)
            if a is None or b is None or a != a or b != b:
                continue
            if CORRECTION_MODE.get(k) == "add":
                delta = b - a
                if not (_ADD_CLAMP[0] <= delta <= _ADD_CLAMP[1]):
                    continue
                cur = self.add.get(k, 0.0)
                self.add[k] = (1 - ema) * cur + ema * delta
            else:
                if a == 0 or not math.isfinite(a) or b <= 0:
                    continue
                ratio = b / a
                if not (_MUL_CLAMP[0] <= ratio <= _MUL_CLAMP[1]):
                    continue
                cur = self.mul.get(k, 1.0)
                self.mul[k] = math.exp((1 - ema) * math.log(cur) + ema * math.log(ratio))
            denom = abs(b) if abs(b) > 1e-15 else 1.0
            err = abs(b - a) / denom
            self.rel_error[k] = (1 - ema) * self.rel_error.get(k, err) + ema * err

    def update_batch(self, pairs: Iterable[tuple[Metrics, Metrics]],
                     ema: float = 0.25) -> None:
        for s, p in pairs:
            self.update(s, p, ema)

    # ------------------------------------------------------------------ #
    def report(self) -> str:
        lines = [f"calibration after {self.n_updates} SPICE anchors",
                 f"{'metric':<14}{'correction':>14}{'rel err':>10}"]
        for k in METRIC_KEYS:
            if CORRECTION_MODE.get(k) == "add":
                c = f"{self.add.get(k, 0.0):+.3f}"
            else:
                c = f"x{self.mul.get(k, 1.0):.3f}"
            e = self.rel_error.get(k)
            lines.append(f"{k:<14}{c:>14}{('-' if e is None else f'{e * 100:.1f}%'):>10}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"add": self.add, "mul": self.mul, "n_updates": self.n_updates,
                "rel_error": self.rel_error}

    @staticmethod
    def from_dict(d: dict) -> Calibration:
        return Calibration(add=dict(d.get("add", {})), mul=dict(d.get("mul", {})),
                           n_updates=int(d.get("n_updates", 0)),
                           rel_error=dict(d.get("rel_error", {})))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> Calibration:
        p = Path(path)
        if not p.exists():
            return Calibration()
        return Calibration.from_dict(json.loads(p.read_text(encoding="utf-8")))
