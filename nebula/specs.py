"""Specification sheet: the *target* the agent is asked to hit.

A ``SpecSheet`` is the single source of truth for what "done" means.  It is
consumed by the reward function, by the observation builder (the agent is goal
conditioned on the spec vector, so one trained policy generalises to new spec
sheets) and by the sign-off report.

Normalised margin convention
----------------------------
Every spec exposes ``margin(value) -> float`` with the sign convention

    margin > 0   spec is met, magnitude = how much slack
    margin == 0  exactly on the boundary
    margin < 0   spec is violated, magnitude = how badly

The magnitude is normalised so that specs with wildly different units (mW,
mVrms, dB, UI) can be summed into a single scalar reward without one of them
dominating.  Two normalisations are supported:

``relative``  m = (target - value) / (|target| + |value|)      -- unitless quantities
``absolute``  m = (target - value) / norm                       -- dB-like quantities

Relative normalisation is the AutoCkt convention and is well behaved for
strictly positive quantities.  It misbehaves for quantities that can change
sign or that live on a log axis already (dB), so those specs declare an
explicit ``norm``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from .metrics import normalise_metric

_EPS = 1e-12

#: Metrics whose setpoint is tracked per run rather than only bounded.
TRACKED_SPECS: tuple[str, ...] = ("peaking_db", "fpeak")
#: Preferred relative setpoint error (the "1%" target).
SETPOINT_IDEAL: float = 0.01
#: Hard cap on the relative setpoint error (the "widening to 5%" allowance).
SETPOINT_TOL: float = 0.05


class SpecKind(str, Enum):
    """Direction of the constraint."""

    MAX = "max"  #: value must be <= hi
    MIN = "min"  #: value must be >= lo
    RANGE = "range"  #: lo <= value <= hi


@dataclass(frozen=True)
class Spec:
    """One constraint on one measurable quantity.

    Attributes
    ----------
    name:
        Key of the metric in :class:`nebula.metrics.Metrics`.
    kind:
        MAX / MIN / RANGE.
    lo, hi:
        Bounds in ``units``.  ``lo`` is ignored for MAX, ``hi`` for MIN.
    norm:
        If set, use absolute normalisation with this divisor.  Required for
        quantities expressed in dB (where "relative" is meaningless) and for
        anything that may legitimately be negative.
    weight:
        Relative importance in the aggregate reward.
    critical:
        Critical specs must hold at *every* PVT corner.  Non-critical specs are
        checked at the nominal corner only.  (Area, for example, is a layout
        quantity and does not vary with PVT.)
    """

    name: str
    kind: SpecKind
    lo: float = float("-inf")
    hi: float = float("inf")
    units: str = ""
    norm: float | None = None
    weight: float = 1.0
    critical: bool = True
    description: str = ""
    #: Optional per-run target.  When set (only for :data:`TRACKED_SPECS`), the
    #: design is pushed to this value, not merely anywhere inside ``[lo, hi]``.
    setpoint: float | None = None
    #: Relative tolerance around ``setpoint`` (0.01 = 1%).  ``None`` means the
    #: sheet-level default :data:`SETPOINT_TOL`.
    rel_tol: float | None = None

    # ------------------------------------------------------------------ #
    # margin
    # ------------------------------------------------------------------ #
    def _norm_gap(self, target: float, value: float, sign: float) -> float:
        """Normalise ``sign * (target - value)``."""
        gap = sign * (target - value)
        if self.norm is not None:
            return gap / self.norm
        return gap / (abs(target) + abs(value) + _EPS)

    def margin(self, value: float) -> float:
        """Normalised signed margin; positive means the spec is satisfied."""
        if value is None or value != value:  # None or NaN
            return -1.0
        if self.kind is SpecKind.MAX:
            return self._norm_gap(self.hi, value, +1.0)
        if self.kind is SpecKind.MIN:
            return self._norm_gap(self.lo, value, -1.0)
        # RANGE: distance to the nearest violated edge, or slack to the
        # closest edge when inside the window.
        below = self._norm_gap(self.lo, value, -1.0)  # >0 when value > lo
        above = self._norm_gap(self.hi, value, +1.0)  # >0 when value < hi
        return min(below, above)

    def met(self, value: float) -> bool:
        return self.margin(value) >= 0.0

    # ------------------------------------------------------------------ #
    # setpoint tracking (peaking_db / fpeak only)
    # ------------------------------------------------------------------ #
    @property
    def tol(self) -> float:
        return self.rel_tol if self.rel_tol is not None else SETPOINT_TOL

    def setpoint_error(self, value: float) -> float:
        """Relative distance from the setpoint; 0 at the target, 1 at ``tol``."""
        if self.setpoint is None:
            return 0.0
        if value is None or value != value:
            return float("inf")
        return abs(float(value) - self.setpoint) / max(abs(self.setpoint), _EPS)

    def setpoint_met(self, value: float, tol: float | None = None) -> bool:
        if self.setpoint is None:
            return True
        return self.setpoint_error(value) <= (self.tol if tol is None else tol)

    def setpoint_band(self) -> tuple[float, float] | None:
        if self.setpoint is None:
            return None
        d = self.tol * abs(self.setpoint)
        return self.setpoint - d, self.setpoint + d

    def setpoint_margin(self, value: float, tol: float | None = None) -> float:
        """``1`` at the target, ``0`` at the tolerance edge, negative outside."""
        if self.setpoint is None:
            return 1.0
        t = self.tol if tol is None else tol
        return 1.0 - self.setpoint_error(value) / max(t, _EPS)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @property
    def target(self) -> float:
        """A single representative number, for goal conditioning / display."""
        if self.setpoint is not None:
            return self.setpoint
        if self.kind is SpecKind.MAX:
            return self.hi
        if self.kind is SpecKind.MIN:
            return self.lo
        return 0.5 * (self.lo + self.hi)

    def pretty(self) -> str:
        if self.kind is SpecKind.MAX:
            return f"<= {self.hi:g} {self.units}".strip()
        if self.kind is SpecKind.MIN:
            return f">= {self.lo:g} {self.units}".strip()
        return f"{self.lo:g} .. {self.hi:g} {self.units}".strip()

    def target_pretty(self) -> str:
        """Target column: the setpoint band when tracked, else the range."""
        if self.setpoint is None:
            return self.pretty()
        lo, hi = self.setpoint_band()  # type: ignore[misc]
        return (f"{self.setpoint:g} ±{self.tol * 100:g}% "
                f"({lo:g}..{hi:g}) {self.units}").strip()

    def to_dict(self) -> dict[str, Any]:
        d = {
            "name": self.name,
            "kind": self.kind.value,
            "units": self.units,
            "weight": self.weight,
            "critical": self.critical,
            "description": self.description,
        }
        if self.lo != float("-inf"):
            d["lo"] = self.lo
        if self.hi != float("inf"):
            d["hi"] = self.hi
        if self.norm is not None:
            d["norm"] = self.norm
        if self.setpoint is not None:
            d["setpoint"] = self.setpoint
        if self.rel_tol is not None:
            d["rel_tol"] = self.rel_tol
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Spec:
        return Spec(
            name=d["name"],
            kind=SpecKind(d["kind"]),
            lo=float(d.get("lo", float("-inf"))),
            hi=float(d.get("hi", float("inf"))),
            units=d.get("units", ""),
            norm=(float(d["norm"]) if d.get("norm") is not None else None),
            weight=float(d.get("weight", 1.0)),
            critical=bool(d.get("critical", True)),
            description=d.get("description", ""),
            setpoint=(float(d["setpoint"]) if d.get("setpoint") is not None else None),
            rel_tol=(float(d["rel_tol"]) if d.get("rel_tol") is not None else None),
        )


@dataclass
class Operating:
    """Everything about the *use case* that is not a pass/fail constraint."""

    data_rate: float = 5.0e9  #: Gb/s NRZ  (PCIe Gen2)
    vdd: float = 1.2  #: nominal supply, V
    temp: float = 27.0  #: nominal junction temperature, degC
    tx_swing_vppd: float = 0.8  #: transmitter differential swing, Vpp-diff
    cload: float = 50e-15  #: single-ended load capacitance at each output, F
    csource: float = 30e-15  #: package/ESD cap at the input, F
    hd3_test_freq: float = 100e6  #: linearity test tone, Hz
    hd3_test_amp: float = 0.10  #: linearity test amplitude, V (diff peak)
    noise_f_lo: float = 10e6  #: input-referred noise integration band, Hz
    noise_f_hi: float = 5.0e9
    channel_length_in: float = 9.0  #: FR4 trace length, inches
    ber_target: float = 1e-12

    @property
    def ui(self) -> float:
        """Unit interval, seconds."""
        return 1.0 / self.data_rate

    @property
    def nyquist(self) -> float:
        return 0.5 * self.data_rate

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Operating:
        known = {k: v for k, v in d.items() if k in Operating.__dataclass_fields__}
        return Operating(**known)


@dataclass
class SpecSheet:
    """An ordered collection of specs plus the operating context."""

    specs: list[Spec] = field(default_factory=list)
    operating: Operating = field(default_factory=Operating)
    name: str = "unnamed"

    # ------------------------------------------------------------------ #
    def __iter__(self) -> Iterable[Spec]:
        return iter(self.specs)

    def __len__(self) -> int:
        return len(self.specs)

    def __getitem__(self, key: str | int) -> Spec:
        if isinstance(key, int):
            return self.specs[key]
        for s in self.specs:
            if s.name == key:
                return s
        raise KeyError(key)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    # ------------------------------------------------------------------ #
    def margins(self, metrics: Mapping[str, float]) -> dict[str, float]:
        return {s.name: s.margin(metrics.get(s.name, float("nan"))) for s in self.specs}

    def all_met(self, metrics: Mapping[str, float]) -> bool:
        return all(m >= 0.0 for m in self.margins(metrics).values())

    def failures(self, metrics: Mapping[str, float]) -> list[str]:
        return [n for n, m in self.margins(metrics).items() if m < 0.0]

    # ------------------------------------------------------------------ #
    # setpoint tracking
    # ------------------------------------------------------------------ #
    def with_setpoints(self, setpoints: Mapping[str, float],
                       rel_tol: float | None = None) -> SpecSheet:
        """Return a copy where tracked specs carry a concrete target."""
        new = []
        for s in self.specs:
            if s.name in setpoints:
                kwargs = {"setpoint": float(setpoints[s.name])}
                if rel_tol is not None:
                    kwargs["rel_tol"] = float(rel_tol)
                new.append(replace(s, **kwargs))
            else:
                new.append(s)
        return SpecSheet(new, self.operating, self.name)

    def sample_setpoints(self, rng, names: Iterable[str] = TRACKED_SPECS,
                         tol: float = SETPOINT_TOL,
                         spread: float = 1.0) -> SpecSheet:
        """Draw new targets inside the range for the tracked specs.

        The draw is clamped to the interior so the whole ``±tol`` band fits
        inside ``[lo, hi]``; otherwise the tracking and range rules could
        contradict each other for targets sampled at an edge.

        ``spread`` in ``[0, 1]`` narrows the draw around the centre of the
        valid interior (geometric centre for positive log-scaled specs such as
        ``fpeak``).  Training uses a small spread first and widens it to 1.0.
        """
        import math

        spread = max(0.0, min(1.0, float(spread)))
        out: dict[str, float] = {}
        for name in names:
            try:
                s = self[name]
            except KeyError:
                continue
            if s.kind is not SpecKind.RANGE:
                continue
            lo, hi = s.lo, s.hi
            if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
                continue
            if lo > 0:
                lo_i, hi_i = lo * (1.0 + tol), hi * (1.0 - tol)
            else:
                span = hi - lo
                lo_i, hi_i = lo + tol * span, hi - tol * span
            if hi_i <= lo_i:
                lo_i = hi_i = 0.5 * (lo + hi)
            if name == "fpeak" and lo_i > 0:
                a, b = math.log(lo_i), math.log(hi_i)
                mid, half = 0.5 * (a + b), 0.5 * (b - a) * spread
                out[name] = float(math.exp(rng.uniform(mid - half, mid + half)))
            else:
                mid, half = 0.5 * (lo_i + hi_i), 0.5 * (hi_i - lo_i) * spread
                out[name] = float(rng.uniform(mid - half, mid + half))
        return self.with_setpoints(out, rel_tol=tol)

    def setpoint_errors(self, metrics: Mapping[str, float]) -> dict[str, float]:
        return {s.name: s.setpoint_error(metrics.get(s.name, float("nan")))
                for s in self.specs if s.setpoint is not None}

    def setpoints_met(self, metrics: Mapping[str, float],
                      tol: float | None = None) -> bool:
        return all(s.setpoint_met(metrics.get(s.name, float("nan")), tol)
                   for s in self.specs if s.setpoint is not None)

    def setpoint_min_margin(self, metrics: Mapping[str, float],
                            tol: float | None = None) -> float:
        margins = [s.setpoint_margin(metrics.get(s.name, float("nan")), tol)
                   for s in self.specs if s.setpoint is not None]
        return min(margins) if margins else 1.0

    def tracking_tier(self, metrics: Mapping[str, float]) -> str | None:
        """IDEAL / ACCEPTED / NOT MET for the worst tracked spec, or None."""
        tracked = [s for s in self.specs if s.setpoint is not None]
        if not tracked:
            return None
        worst = max(tracked, key=lambda s: s.setpoint_error(
            metrics.get(s.name, float("nan"))))
        e = worst.setpoint_error(metrics.get(worst.name, float("nan")))
        if e <= SETPOINT_IDEAL:
            return "IDEAL"
        if e <= worst.tol:
            return "ACCEPTED"
        return "NOT MET"

    def goal_vector(self) -> list[float]:
        """Normalised target values, used to goal-condition the policy.

        Every target uses the same per-metric scale as the measurement
        observation block, so the policy can compare "where it is" with
        "where it is asked to be" directly and all eight goals are O(1).
        """
        return [normalise_metric(s.name, s.target) for s in self.specs]

    def setpoint_observation(
        self, metrics: Mapping[str, float] | None = None
    ) -> list[float]:
        """Fixed-width tracking block: ``(normalised_error, margin)`` per spec.

        ``error`` is ``setpoint_error / tol`` (0 at the target, 1 at the
        tolerance edge, clipped at 4); ``margin`` is the signed setpoint margin
        (1 at target, 0 at the edge, negative outside, clipped to [-2, 2]).
        The width depends only on :data:`TRACKED_SPECS` so the observation
        layout is stable whether or not a sheet has setpoints.
        """
        import math

        out: list[float] = []
        for name in TRACKED_SPECS:
            try:
                s = self[name]
            except KeyError:
                s = None
            if s is None or s.setpoint is None:
                out.extend((0.0, 0.0))
                continue
            value = float("nan") if metrics is None else metrics.get(
                name, float("nan"))
            if value is None or not math.isfinite(float(value)):
                out.extend((4.0, -2.0))
                continue
            err = min(s.setpoint_error(value) / max(s.tol, _EPS), 4.0)
            margin = max(-2.0, min(2.0, s.setpoint_margin(value)))
            out.extend((float(err), float(margin)))
        return out

    def context_vector(self, channel=None) -> list[float]:
        """The *use case*, as three normalised numbers for the policy.

        ``goal_vector`` carries the eight spec bounds and nothing else, so a
        policy trained with a randomised data rate could not see that the data
        rate had changed: the task became partially observed and the agent
        could only learn an average.  These three close that gap.

        Nyquist and the channel's loss at Nyquist are what actually set the
        design problem -- how much boost is needed and over what bandwidth.
        """
        import math

        op = self.operating
        loss_db = 0.0
        if channel is not None:
            loss_db = channel.insertion_loss_at(op.nyquist)
        return [
            math.log10(op.nyquist / 1e9),          # decades above 1 GHz
            loss_db / 10.0,                        # channel loss at Nyquist
            op.channel_length_in / 10.0,
        ]

    # ------------------------------------------------------------------ #
    def rescaled(self, **overrides: float) -> SpecSheet:
        """Return a copy with individual spec bounds overridden.

        ``sheet.rescaled(power=0.010)`` tightens the power budget to 10 mW.
        Used by the spec-randomisation curriculum during training so the agent
        learns a *family* of designs rather than a single point solution.
        """
        new: list[Spec] = []
        for s in self.specs:
            if s.name not in overrides:
                new.append(s)
                continue
            v = float(overrides[s.name])
            if s.kind is SpecKind.MAX:
                new.append(replace(s, hi=v))
            elif s.kind is SpecKind.MIN:
                new.append(replace(s, lo=v))
            else:
                new.append(s)
        return SpecSheet(new, self.operating, self.name)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "operating": self.operating.to_dict(),
            "specs": [s.to_dict() for s in self.specs],
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> SpecSheet:
        return SpecSheet(
            specs=[Spec.from_dict(s) for s in d["specs"]],
            operating=Operating.from_dict(d.get("operating", {})),
            name=d.get("name", "unnamed"),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> SpecSheet:
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml  # optional dependency, only for YAML configs

            return SpecSheet.from_dict(yaml.safe_load(text))
        return SpecSheet.from_dict(json.loads(text))

    def table(self, metrics: Mapping[str, float] | None = None) -> str:
        """Human-readable spec table, optionally annotated with results."""
        tracked = any(s.setpoint is not None for s in self.specs)
        if metrics is None:
            if tracked:
                rows = [("SPEC", "RANGE", "SETPOINT", "DESCRIPTION")]
                rows += [(s.name, s.pretty(),
                          s.target_pretty() if s.setpoint is not None else "-",
                          s.description) for s in self.specs]
            else:
                rows = [("SPEC", "TARGET", "DESCRIPTION")]
                rows += [(s.name, s.pretty(), s.description) for s in self.specs]
        elif tracked:
            rows = [("SPEC", "RANGE", "SETPOINT", "ACTUAL", "MARGIN", "ERR", "")]
            for s in self.specs:
                v = metrics.get(s.name, float("nan"))
                m = s.margin(v)
                if s.setpoint is not None:
                    e = s.setpoint_error(v)
                    ok = m >= 0 and s.setpoint_met(v)
                    rows.append(
                        (s.name, s.pretty(), s.target_pretty(),
                         f"{v:.4g} {s.units}".strip(), f"{m:+.3f}",
                         f"{e * 100:.2f}%", "PASS" if ok else "FAIL")
                    )
                else:
                    rows.append(
                        (s.name, s.pretty(), "-", f"{v:.4g} {s.units}".strip(),
                         f"{m:+.3f}", "-", "PASS" if m >= 0 else "FAIL")
                    )
        else:
            rows = [("SPEC", "TARGET", "ACTUAL", "MARGIN", "")]
            for s in self.specs:
                v = metrics.get(s.name, float("nan"))
                m = s.margin(v)
                rows.append(
                    (s.name, s.pretty(), f"{v:.4g} {s.units}".strip(),
                     f"{m:+.3f}", "PASS" if m >= 0 else "FAIL")
                )
        n = len(rows[0])
        widths = [max(len(r[i]) for r in rows) for i in range(n)]
        lines = []
        for i, r in enumerate(rows):
            lines.append("  ".join(c.ljust(widths[j]) for j, c in enumerate(r)).rstrip())
            if i == 0:
                lines.append("  ".join("-" * w for w in widths).rstrip())
        return "\n".join(lines)


# ---------------------------------------------------------------------- #
# The problem-statement spec sheet
# ---------------------------------------------------------------------- #
def pcie_gen2_ctle() -> SpecSheet:
    """The spec sheet transcribed from the Nebula analog problem statement.

    Nyquist 2.5 GHz; HF peaking boost 3-12 dB tunable over 1.25-2.5 GHz;
    1-stage CTLE with source degeneration + 1-tap DFE; NRZ; HD3 < -30 dB at
    100 MHz differential input; input-referred noise < 1.5 mVrms over
    10 MHz-5 GHz; power < 15 mW; area < 0.05 mm^2 (130 nm PDK); eye opening
    > 0.4 UI horizontally and > 100 mV vertically; met across PVT.
    """
    specs = [
        Spec("peaking_db", SpecKind.RANGE, lo=3.0, hi=12.0, units="dB", norm=6.0,
             weight=1.0, description="HF boost of the CTLE at its peak"),
        Spec("fpeak", SpecKind.RANGE, lo=1.25e9, hi=2.5e9, units="Hz",
             weight=1.0, description="Peaking frequency, tunable band"),
        Spec("hd3_db", SpecKind.MAX, hi=-30.0, units="dBc", norm=10.0,
             weight=1.2, description="3rd harmonic distortion, 100 MHz tone"),
        Spec("noise_rms", SpecKind.MAX, hi=1.5e-3, units="Vrms",
             weight=1.2, description="Input-referred noise, 10 MHz - 5 GHz"),
        Spec("power", SpecKind.MAX, hi=15.0e-3, units="W",
             weight=1.0, description="Total supply power"),
        Spec("area", SpecKind.MAX, hi=0.05e-6, units="m^2", weight=0.5,
             critical=False, description="Active + passive silicon area"),
        Spec("eye_h", SpecKind.MIN, lo=0.40, units="UI",
             weight=1.5, description="Horizontal eye opening after CTLE+DFE"),
        Spec("eye_v", SpecKind.MIN, lo=0.100, units="V",
             weight=1.5, description="Vertical eye opening after CTLE+DFE"),
    ]
    return SpecSheet(specs, Operating(), name="pcie_gen2_ctle_dfe")
