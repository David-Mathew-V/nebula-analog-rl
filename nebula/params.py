"""Design variables and the action -> geometry mapping.

The action space is a fixed-length box in ``[-1, 1]`` (what SAC's tanh-squashed
policy naturally emits).  Two mappings from action to physical sizing are
supported:

``delta`` (default)
    The action is a *step* applied to the current sizing, geometric for
    log-scaled variables and linear otherwise.  This makes the problem a
    genuine sequential MDP -- the state carries the current sizing, and the
    agent learns a local search operator that transfers across spec sheets.

``absolute``
    The action *is* the sizing.  Turns the task into a contextual bandit.
    Faster to a first solution on easy sheets, worse at fine tuning.

All sizing variables that span decades (W, R, C, I) live on a log axis.  This
matters more than any other single modelling choice: a linear axis wastes ~90%
of the policy's output range on the top decade, and the optimiser cannot make
proportional moves in the bottom decade.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Design = dict[str, float]


# --------------------------------------------------------------------------- #
def fmt_eng(value: float, unit: str = "", digits: int = 3) -> str:
    """Engineering notation: 1.23e-6 -> '1.23 u'."""
    if value is None or value != value:
        return "nan"
    if value == 0:
        return f"0 {unit}".strip()
    prefixes = {-15: "f", -12: "p", -9: "n", -6: "u", -3: "m", 0: "",
                3: "k", 6: "M", 9: "G", 12: "T"}
    exp = int(math.floor(math.log10(abs(value)) / 3.0) * 3)
    exp = max(-15, min(12, exp))
    scaled = value / (10.0**exp)
    return f"{scaled:.{digits}g} {prefixes[exp]}{unit}".strip()


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Param:
    name: str
    lo: float
    hi: float
    default: float
    scale: str = "log"  #: "log" or "lin"
    units: str = ""
    doc: str = ""

    def clip(self, v: float) -> float:
        return min(self.hi, max(self.lo, v))

    def to_unit(self, v: float) -> float:
        """Physical value -> [-1, 1]."""
        v = self.clip(v)
        if self.scale == "log":
            t = math.log(v / self.lo) / math.log(self.hi / self.lo)
        else:
            t = (v - self.lo) / (self.hi - self.lo)
        return 2.0 * t - 1.0

    def from_unit(self, u: float) -> float:
        """[-1, 1] -> physical value.

        Clipped on the way out: ``lo * (hi/lo)**1.0`` overshoots ``hi`` by an
        ulp in floating point, which is enough to trip a bounds assertion or an
        ``.lib`` range check downstream.
        """
        t = 0.5 * (max(-1.0, min(1.0, u)) + 1.0)
        if self.scale == "log":
            return self.clip(self.lo * (self.hi / self.lo) ** t)
        return self.clip(self.lo + t * (self.hi - self.lo))

    @property
    def span_log(self) -> float:
        return math.log(self.hi / self.lo) if self.scale == "log" else (self.hi - self.lo)


class DesignSpace:
    """Ordered collection of :class:`Param`."""

    def __init__(self, params: Sequence[Param]):
        self.params = list(params)
        self._index = {p.name: i for i, p in enumerate(self.params)}

    # -- basics ---------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self.params)

    def __iter__(self):
        return iter(self.params)

    def __getitem__(self, key: str | int) -> Param:
        if isinstance(key, int):
            return self.params[key]
        return self.params[self._index[key]]

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    # -- conversions ------------------------------------------------------ #
    def default(self) -> Design:
        return {p.name: p.default for p in self.params}

    def clip(self, design: Mapping[str, float]) -> Design:
        return {p.name: p.clip(float(design[p.name])) for p in self.params}

    def to_unit(self, design: Mapping[str, float]) -> list[float]:
        return [p.to_unit(float(design[p.name])) for p in self.params]

    def from_unit(self, u: Sequence[float]) -> Design:
        return {p.name: p.from_unit(float(u[i])) for i, p in enumerate(self.params)}

    def to_vector(self, design: Mapping[str, float]) -> list[float]:
        return [float(design[p.name]) for p in self.params]

    def from_vector(self, v: Sequence[float]) -> Design:
        return {p.name: p.clip(float(v[i])) for i, p in enumerate(self.params)}

    # -- sampling --------------------------------------------------------- #
    def sample(self, rng: Any, around: Mapping[str, float] | None = None,
               spread: float = 1.0) -> Design:
        """Uniform sample in unit space, optionally localised around a design."""
        if around is None:
            return self.from_unit([rng.uniform(-1.0, 1.0) for _ in self.params])
        centre = self.to_unit(around)
        return self.from_unit(
            [max(-1.0, min(1.0, c + rng.uniform(-spread, spread))) for c in centre]
        )

    # -- action application ------------------------------------------------ #
    def apply_action(self, design: Mapping[str, float], action: Sequence[float],
                     mode: str = "delta", rate: float = 0.15) -> Design:
        """Map a policy action onto a new design.

        In ``delta`` mode ``rate`` is the fraction of the *full* parameter span
        traversed by a saturated action, i.e. ``rate=0.15`` lets a single step
        move a variable across 15% of its decade range.  Small enough for fine
        tuning, large enough to cross the space in ~13 steps.
        """
        if mode == "absolute":
            return self.from_unit(action)
        cur = self.to_unit(design)
        new = [max(-1.0, min(1.0, cur[i] + rate * float(action[i])))
               for i in range(len(self.params))]
        return self.from_unit(new)

    # -- display ----------------------------------------------------------- #
    def table(self, design: Mapping[str, float]) -> str:
        rows = [("PARAM", "VALUE", "RANGE")]
        for p in self.params:
            v = float(design[p.name])
            rows.append(
                (p.name, fmt_eng(v, p.units),
                 f"{fmt_eng(p.lo, p.units)} .. {fmt_eng(p.hi, p.units)}")
            )
        widths = [max(len(r[i]) for r in rows) for i in range(3)]
        lines = []
        for i, r in enumerate(rows):
            lines.append("  ".join(c.ljust(widths[j]) for j, c in enumerate(r)).rstrip())
            if i == 0:
                lines.append("  ".join("-" * w for w in widths))
        return "\n".join(lines)

    def to_dict(self, design: Mapping[str, float]) -> dict[str, Any]:
        return {p.name: {"value": float(design[p.name]), "units": p.units,
                         "pretty": fmt_eng(float(design[p.name]), p.units)}
                for p in self.params}


# --------------------------------------------------------------------------- #
# The CTLE + 1-tap DFE design space
# --------------------------------------------------------------------------- #
def ctle_design_space(vdd: float = 1.2) -> DesignSpace:
    """Ten knobs: eight for the CTLE core, one bias, one DFE tap.

    Deliberately *not* parameterised: the load capacitance (set by the next
    stage, a spec input not a design choice) and the mirror ratio (fixed at 8
    to keep the reference branch's power negligible).
    """
    return DesignSpace([
        Param("w1", 2.0e-6, 120e-6, 20e-6, "log", "m",
              "Input differential-pair width"),
        Param("l1", 0.15e-6, 0.60e-6, 0.15e-6, "log", "m",
              "Input differential-pair length"),
        Param("rs", 30.0, 4000.0, 400.0, "log", "ohm",
              "Source degeneration resistance (between the two sources)"),
        Param("cs", 10e-15, 3.0e-12, 200e-15, "log", "F",
              "Source degeneration capacitance (sets the zero)"),
        Param("rd", 80.0, 3000.0, 400.0, "log", "ohm",
              "Load resistance per side"),
        Param("itail", 0.2e-3, 10.0e-3, 2.0e-3, "log", "A",
              "Total tail current"),
        Param("wt", 4.0e-6, 200e-6, 40e-6, "log", "m",
              "Tail current-source width"),
        Param("lt", 0.30e-6, 2.0e-6, 0.5e-6, "log", "m",
              "Tail current-source length"),
        Param("vcm_in", 0.40, min(1.0, vdd - 0.2), 0.70, "lin", "V",
              "Input common-mode level"),
        Param("dfe_w1", 0.0, 0.60, 0.15, "lin", "",
              "1-tap DFE weight, normalised to the main cursor"),
    ])
