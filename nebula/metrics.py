"""The measurement vector produced by any simulation backend."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

#: Order matters: this is the layout of the metric block inside the RL
#: observation vector, so it must stay stable across a training run.
METRIC_KEYS: tuple[str, ...] = (
    "dc_gain_db",
    "peaking_db",
    "fpeak",
    "bw_3db",
    "hd3_db",
    "noise_rms",
    "power",
    "area",
    "eye_h",
    "eye_v",
)

#: Scales used to map raw metrics into roughly [-1, 1] for the policy network.
#: (value / scale) for linear entries, log10(value / scale) for log entries.
_OBS_SCALE: dict[str, tuple[str, float]] = {
    "dc_gain_db": ("lin", 20.0),
    "peaking_db": ("lin", 12.0),
    "fpeak": ("log", 2.0e9),
    "bw_3db": ("log", 4.0e9),
    "hd3_db": ("lin", 40.0),
    "noise_rms": ("log", 1.5e-3),
    "power": ("log", 15.0e-3),
    "area": ("log", 0.05e-6),
    "eye_h": ("lin", 0.5),
    "eye_v": ("lin", 0.2),
}


def normalise_metric(name: str, value: float | None) -> float:
    """Map one raw metric (or a target value) to the observation scale.

    Using the same map for measurements and goals keeps them directly
    comparable inside the policy network, and keeps every input on a roughly
    O(1) scale instead of letting raw SI values or ``log10(1 + target)``
    dominate.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return -2.0  # sentinel: unmeasurable
    try:
        mode, scale = _OBS_SCALE[name]
    except KeyError:
        # Custom specs outside the built-in metric set still need a bounded
        # encoding; fall back to a signed log compression.
        x = math.copysign(math.log10(1.0 + abs(float(value))), float(value))
        return float(max(-4.0, min(4.0, x)))
    if mode == "log":
        x = math.log10(max(abs(float(value)), 1e-18) / scale)
    else:
        x = float(value) / scale
    return float(max(-4.0, min(4.0, x)))


@dataclass
class Metrics:
    """Simulated performance of one design at one corner (or worst-case).

    All values are SI unless noted.  ``valid`` is False when the operating
    point is unusable (device out of saturation, simulator non-convergence,
    negative headroom); the reward function treats that as a hard failure
    without trying to interpret the numbers.
    """

    dc_gain_db: float = float("nan")
    peaking_db: float = float("nan")
    fpeak: float = float("nan")
    bw_3db: float = float("nan")
    hd3_db: float = float("nan")
    noise_rms: float = float("nan")
    power: float = float("nan")
    area: float = float("nan")
    eye_h: float = float("nan")
    eye_v: float = float("nan")

    # -- diagnostics, not part of the observation -------------------------- #
    valid: bool = True
    fail_reason: str = ""
    corner: str = "tt"
    sim_time: float = 0.0  #: wall-clock seconds spent producing this record
    n_sims: int = 0  #: number of simulator invocations
    extra: dict[str, Any] = field(default_factory=dict)

    # --------------------------------------------------------------------- #
    def as_dict(self) -> dict[str, float]:
        return {k: getattr(self, k) for k in METRIC_KEYS}

    def full_dict(self) -> dict[str, Any]:
        return asdict(self)

    def obs_vector(self) -> list[float]:
        """Normalised metric block for the observation."""
        return [normalise_metric(k, getattr(self, k)) for k in METRIC_KEYS]

    @staticmethod
    def invalid(reason: str, corner: str = "tt") -> Metrics:
        m = Metrics(valid=False, fail_reason=reason, corner=corner)
        # Deliberately pessimistic placeholders so that any code path that
        # reads the numbers without checking ``valid`` still sees a failure.
        m.dc_gain_db = -40.0
        m.peaking_db = 0.0
        m.fpeak = 1.0e6
        m.bw_3db = 1.0e6
        m.hd3_db = 0.0
        m.noise_rms = 1.0
        m.power = 1.0
        m.area = 1.0
        m.eye_h = 0.0
        m.eye_v = 0.0
        return m

    # --------------------------------------------------------------------- #
    @staticmethod
    def worst_case(
        records: list[Metrics],
        margin_fn: Callable[[str, float], float] | None = None,
    ) -> Metrics:
        """Collapse per-corner records into a single worst-case record.

        For each metric independently we keep the value from whichever corner
        has the *smallest normalised margin*, i.e. the value that is hardest to
        live with.  Selecting per metric rather than per corner is deliberate:
        a design must survive the union of all corner-worst behaviours, and
        real corner sets rarely have one universally dominant corner.

        ``margin_fn(metric_name, value) -> float`` comes from the spec sheet.
        Metrics with no matching spec (``dc_gain_db``, ``bw_3db``) are reported
        as the mean across corners, purely for diagnostics.
        """
        if not records:
            return Metrics.invalid("no corners evaluated")
        bad = [r for r in records if not r.valid]
        if bad:
            out = Metrics.invalid(bad[0].fail_reason, bad[0].corner)
            out.sim_time = sum(r.sim_time for r in records)
            out.n_sims = sum(r.n_sims for r in records)
            out.extra["per_corner"] = {r.corner: r.as_dict() for r in records}
            # Carry the *worst* severity through the aggregation.  Without
            # this the key is silently lost here, every invalid design scores
            # the same constant in Objective, and the "gradient out of the
            # invalid region" the reward is built around is flat -- a plateau
            # that coordinate refinement and SAC both stall on.  A design 2 mV
            # short of saturation must score better than one 200 mV short.
            sev = [float(r.extra["severity"]) for r in bad
                   if "severity" in r.extra]
            if sev:
                out.extra["severity"] = max(sev)
            return out

        out = Metrics(corner="worst")
        for k in METRIC_KEYS:
            vals = [getattr(r, k) for r in records]
            vals = [v for v in vals if v == v]  # drop NaN
            if not vals:
                setattr(out, k, float("nan"))
                continue
            if margin_fn is None:
                setattr(out, k, sum(vals) / len(vals))
            else:
                try:
                    setattr(out, k, min(vals, key=lambda v: margin_fn(k, v)))
                except KeyError:
                    setattr(out, k, sum(vals) / len(vals))
        out.sim_time = sum(r.sim_time for r in records)
        out.n_sims = sum(r.n_sims for r in records)
        out.extra["per_corner"] = {r.corner: r.as_dict() for r in records}
        return out
