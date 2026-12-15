"""Reward shaping.

The agent optimises one scalar, so this file *is* the specification as far as
learning is concerned.  Four properties are non-negotiable.

**Bounded and normalised.**  The shaped term is a weighted mean of per-spec
margins clipped to ``[-1, 0]``.  Clipping at zero is the key detail: exceeding
a spec earns nothing, so the agent cannot buy reward by driving power to zero
while the eye stays shut.  It has to fix the *worst* spec, which is exactly how
a designer prioritises.

**A gradient out of the invalid region.**  A design whose bias point collapses
gets a large negative reward, but scaled by *how badly* it collapsed, so there
is a downhill path back to validity.  A flat penalty here creates a plateau the
agent cannot escape, which is the most common failure mode of naive analog RL
reward functions.

**Time pressure.**  A per-step penalty plus episode termination on success
means the return is maximised by reaching a passing design in as few
simulations as possible -- the "lowest design time" requirement in the problem
statement, expressed as something the optimiser can actually see.

**Margin, then figure of merit.**  Once every spec passes, extra reward comes
first from margin (which is what buys PVT robustness) and only then from power.
Ordering it the other way produces designs that pass nominal and fail SS/125C.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .sim.evaluator import EvalResult
from .specs import SpecSheet


@dataclass
class RewardConfig:
    success_bonus: float = 10.0
    margin_bonus: float = 2.0  #: extra reward for slack beyond the spec edge
    margin_cap: float = 0.20  #: slack past this stops paying (avoids over-design)
    power_bonus: float = 1.0  #: figure of merit, only after all specs pass
    step_penalty: float = 0.05
    invalid_penalty: float = -2.0
    invalid_severity_scale: float = 0.3
    margin_clip: float = 1.0
    #: Weight of the setpoint-tracking term inside ``potential``.  The term is
    #: zero at the target and ``-tracking_scale`` at the tolerance edge; past
    #: the edge it keeps growing (up to ``tracking_clip``) so a far-away design
    #: still has a downhill path back toward the target.
    tracking_scale: float = 2.0
    tracking_clip: float = 3.0
    potential_shaping: bool = False  #: reward = gamma*Phi(s') - Phi(s)
    gamma: float = 0.99


class RewardFunction:
    def __init__(self, sheet: SpecSheet, cfg: RewardConfig | None = None):
        self.sheet = sheet
        self.cfg = cfg or RewardConfig()
        self._wsum = sum(s.weight for s in sheet) or 1.0

    # ------------------------------------------------------------------ #
    def potential(self, margins: Mapping[str, float],
                  tracking: Mapping[str, float] | None = None) -> float:
        """Weighted mean of clipped margins, in ``[-1, 0]``.

        When ``tracking`` (relative setpoint errors) is supplied, a second
        weighted term pulls the tracked specs onto their setpoints.  It is
        exactly zero at the target, grows linearly with the normalised error,
        and is capped by ``tracking_clip`` so the shaping stays bounded.
        """
        c = self.cfg
        total = 0.0
        for s in self.sheet:
            m = margins.get(s.name, -1.0)
            total += s.weight * max(-c.margin_clip, min(0.0, m))
        phi = total / self._wsum

        if tracking:
            pen = 0.0
            for s in self.sheet:
                if s.setpoint is None:
                    continue
                e = tracking.get(s.name)
                if e is None or e != e:
                    continue
                e_norm = e / max(s.tol, 1e-9)
                pen += s.weight * min(c.tracking_clip, e_norm)
            phi -= c.tracking_scale * pen / self._wsum
        return phi

    def slack(self, margins: Mapping[str, float]) -> float:
        """Weighted mean of positive margins, saturating at ``margin_cap``."""
        c = self.cfg
        total = 0.0
        for s in self.sheet:
            m = margins.get(s.name, 0.0)
            total += s.weight * max(0.0, min(m, c.margin_cap))
        return total / (self._wsum * c.margin_cap)

    # ------------------------------------------------------------------ #
    def __call__(self, result: EvalResult, prev_potential: float | None = None
                 ) -> tuple[float, dict[str, Any]]:
        c = self.cfg
        info: dict[str, Any] = {}

        if not result.valid:
            severity = float(result.worst.extra.get("severity", 1.0))
            r = c.invalid_penalty - c.invalid_severity_scale * min(severity, 5.0)
            info.update(shaped=r, phi=-1.0, success=False,
                        invalid=True, reason=result.worst.fail_reason)
            return r - c.step_penalty, info

        phi = self.potential(result.margins, result.tracking)
        info["phi"] = phi
        info["tracking"] = dict(result.tracking)
        info["setpoint_tier"] = result.setpoint_tier

        if result.all_met:
            fom = 0.0
            try:
                p_target = self.sheet["power"].hi
                p = result.worst.power
                fom = c.power_bonus * max(0.0, min(1.0, 1.0 - p / max(p_target, 1e-12)))
            except KeyError:
                pass
            r = c.success_bonus + c.margin_bonus * self.slack(result.margins) + fom
            info.update(shaped=r, success=True, invalid=False, fom=fom)
            return r - c.step_penalty, info

        if c.potential_shaping and prev_potential is not None:
            r = c.gamma * phi - prev_potential
        else:
            r = phi
        info.update(shaped=r, success=False, invalid=False)
        return r - c.step_penalty, info

    # ------------------------------------------------------------------ #
    def describe(self) -> str:
        c = self.cfg
        return (
            f"shaped in [-1,0] (weighted clipped margins) "
            f"- {c.tracking_scale}x setpoint tracking | success +{c.success_bonus} "
            f"+ up to {c.margin_bonus} margin + up to {c.power_bonus} power FOM | "
            f"invalid {c.invalid_penalty} scaled by severity | "
            f"step penalty {c.step_penalty}"
        )
