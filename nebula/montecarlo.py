"""Mismatch Monte Carlo: yield, not just corner pass/fail.

The corner set answers "does this design work when the whole wafer is slow?".
It does not answer "does this *instance* work when its own two input devices
are not identical?".  Those are different questions, and for a differential
receive path the second one is usually the binding constraint: random
threshold mismatch in the input pair appears as a DC input-referred offset,
that offset is amplified by the DC gain, and what comes out the other side is
eaten directly from the vertical eye.

Why this is cheap
-----------------
Offset is a *small-signal DC perturbation* of an otherwise linear front end.
The circuit does not need re-solving for every draw -- the nominal operating
point already contains everything the offset calculation needs (gm, Vov, the
degeneration factor, the DC gain).  So a draw costs a few microseconds of
arithmetic rather than a full simulation, and 200 draws are effectively free
on top of the PVT sweep that already happened.

This is the same division of labour the rest of the repository uses: an
analytic model shapes the design space, and SPICE signs it off.  The exact
route -- per-device ``delvto`` in the netlist, re-simulated -- is available
through the ngspice backend and is what :func:`run_monte_carlo` should be
checked against before the yield number is quoted anywhere that matters.

The Pelgrom convention
----------------------
``A_VT`` is quoted in the literature for the *difference between two adjacent
matched devices*::

    sigma(dVth_pair) = A_VT / sqrt(W * L)

so the standard deviation of a *single* device about the pair mean is smaller
by sqrt(2).  Getting this backwards is the classic factor-of-1.41 error in
mismatch work, and it is worth being explicit about which one is meant:
:meth:`MismatchModel.sigma_vth_device` returns the per-device number, and the
pair difference falls out of drawing two of them independently.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import TYPE_CHECKING

import numpy as np

from .device import MosModel
from .metrics import Metrics
from .params import Design

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .pdk import PDK
    from .specs import SpecSheet

__all__ = [
    "MismatchModel",
    "MismatchDraw",
    "MonteCarloResult",
    "sample_draws",
    "apply_draw",
    "run_monte_carlo",
    "wilson_interval",
]


# --------------------------------------------------------------------------- #
# Process mismatch description
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MismatchModel:
    """Pelgrom coefficients for a 130 nm CMOS process.

    Defaults are typical-of-node values, chosen the same way the rest of
    :mod:`nebula.pdk` chooses its constants -- representative, not copied from
    any vendor's characterisation data.  Override them per PDK once you have
    the real numbers; ``A_VT`` in particular varies by a factor of two across
    130 nm processes and flavours.
    """

    a_vt: float = 3.5e-3 * 1e-6
    """Threshold mismatch, V*m.  3.5 mV*um -- pair difference, see module docstring."""

    a_beta: float = 0.010 * 1e-6
    """Current-factor mismatch, m.  1.0 %*um -- pair difference, relative."""

    sigma_r_pair: float = 0.004
    """Load resistor pair mismatch, relative.  0.4% for a sensibly laid out
    precision poly pair with dummies."""

    # ------------------------------------------------------------------ #
    def sigma_vth_device(self, w: float, l: float) -> float:
        """Per-device threshold sigma, V."""
        area = max(w * l, 1e-18)
        return self.a_vt / math.sqrt(2.0 * area)

    def sigma_beta_device(self, w: float, l: float) -> float:
        """Per-device relative current-factor sigma."""
        area = max(w * l, 1e-18)
        return self.a_beta / math.sqrt(2.0 * area)

    def sigma_r_device(self) -> float:
        """Per-resistor relative sigma."""
        return self.sigma_r_pair / math.sqrt(2.0)


@dataclass(frozen=True)
class MismatchDraw:
    """One sampled instance.  All entries are *pair differences*."""

    dvth_in: float = 0.0      #: input pair threshold difference, V
    dbeta_in: float = 0.0     #: input pair relative current-factor difference
    dvth_tail: float = 0.0    #: tail pair threshold difference, V
    dr_load: float = 0.0      #: load resistor relative difference

    @property
    def is_nominal(self) -> bool:
        return (self.dvth_in == 0.0 and self.dbeta_in == 0.0
                and self.dvth_tail == 0.0 and self.dr_load == 0.0)


# --------------------------------------------------------------------------- #
# Sampling
# --------------------------------------------------------------------------- #
def _lhs_standard_normal(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Latin-hypercube sample of ``n`` points in ``d`` standard normals.

    Plain Monte Carlo leaves clumps and gaps; for a yield estimate near 1.0
    the tails are exactly what matters and exactly what plain sampling is
    worst at covering.  Stratifying each marginal and permuting independently
    costs nothing and measurably tightens the estimate at n = 200.
    """
    nd = NormalDist()
    out = np.empty((n, d), dtype=float)
    strata = np.arange(n, dtype=float)
    for j in range(d):
        u = (strata + rng.random(n)) / n
        u = u[rng.permutation(n)]
        out[:, j] = [nd.inv_cdf(min(max(p, 1e-12), 1.0 - 1e-12)) for p in u]
    return out


def sample_draws(n: int, model: MismatchModel, design: Design,
                 seed: int = 0, lhs: bool = True) -> list[MismatchDraw]:
    """``n`` mismatch instances for ``design``.

    Sigmas are geometry dependent, so this needs the design, not just the
    model -- which is the whole point: the optimiser can buy yield by making
    the input pair bigger, and it should be able to see that trade.
    """
    rng = np.random.default_rng(seed)
    z = (_lhs_standard_normal(n, 4, rng) if lhs
         else rng.standard_normal((n, 4)))

    w1, l1 = float(design["w1"]), float(design["l1"])
    wt, lt = float(design["wt"]), float(design["lt"])

    # Pair differences: two independent devices, so sigma_pair = sqrt(2)*sigma_device.
    s_vth_in = model.sigma_vth_device(w1, l1) * math.sqrt(2.0)
    s_beta_in = model.sigma_beta_device(w1, l1) * math.sqrt(2.0)
    s_vth_tail = model.sigma_vth_device(wt, lt) * math.sqrt(2.0)
    s_r = model.sigma_r_pair

    return [
        MismatchDraw(
            dvth_in=float(z[i, 0] * s_vth_in),
            dbeta_in=float(z[i, 1] * s_beta_in),
            dvth_tail=float(z[i, 2] * s_vth_tail),
            dr_load=float(z[i, 3] * s_r),
        )
        for i in range(n)
    ]


# --------------------------------------------------------------------------- #
# Offset model
# --------------------------------------------------------------------------- #
@dataclass
class OffsetContext:
    """Bias-point quantities the offset calculation needs, gathered once."""

    vov_in: float        #: input pair overdrive, V
    gm_in: float         #: input device transconductance, S
    gm_id_tail: float    #: tail device gm/ID, 1/V
    degen: float         #: 1 + gm*Rs/2, the degeneration factor
    a_dc: float          #: DC differential gain, linear


def offset_context(design: Design, metrics: Metrics, pdk: PDK,
                   temp_c: float = 27.0) -> OffsetContext:
    """Extract the bias point the offset model needs from a nominal result."""
    i_half = float(metrics.extra.get("i_half", float(design["itail"]) / 2.0))
    mos = MosModel(pdk, temp_c=temp_c)

    op_in = mos.op(float(design["w1"]), float(design["l1"]), i_half)
    op_tail = mos.op(float(design["wt"]), float(design["lt"]), i_half)

    degen = 1.0 + op_in.gm * float(design["rs"]) / 2.0
    a_dc = 10.0 ** (float(metrics.dc_gain_db) / 20.0)
    return OffsetContext(
        vov_in=max(op_in.vov, 1e-3),
        gm_in=op_in.gm,
        gm_id_tail=op_tail.gm_id,
        degen=degen,
        a_dc=a_dc,
    )


def input_referred_offset(draw: MismatchDraw, oc: OffsetContext) -> float:
    """Input-referred DC offset of the degenerated pair, V.

    Three contributions, and the middle one has a sign that surprises people::

        Vos = dVth_in  +  (Vov/2) * (1 + gm*Rs/2) * [ dR/R + dbeta/beta + dI/I ]

    * ``dVth_in`` sits at the gate already, so degeneration does nothing to it.
    * Load-resistor and current-factor mismatch produce a *current* error.
      Referred back to the input it is divided by the effective Gm, and
      degeneration **lowers** Gm by ``1 + gm*Rs/2``.  So source degeneration
      makes these terms *worse*, not better -- and a CTLE tuned for high
      peaking runs a lot of degeneration.  Worth knowing before you blame the
      layout.
    * Tail threshold mismatch becomes a relative current imbalance through the
      tail device's own gm/ID.
    """
    di_rel = draw.dvth_tail * oc.gm_id_tail
    current_terms = draw.dr_load + draw.dbeta_in + di_rel
    return draw.dvth_in + 0.5 * oc.vov_in * oc.degen * current_terms


def apply_draw(base: Metrics, draw: MismatchDraw, oc: OffsetContext) -> Metrics:
    """Degrade a nominal/worst-case result by one mismatch instance.

    Only the vertical eye is touched.  The offset is a DC term: it does not
    move the peaking, the bandwidth or the noise, and being an *even*-order
    asymmetry it does not change HD3 to first order either.  What it does is
    displace the eye relative to the decision threshold, and a symmetric eye
    height measured about a fixed threshold loses twice the displacement.
    """
    m = Metrics(**{k: getattr(base, k) for k in base.as_dict()})
    m.valid = base.valid
    m.corner = base.corner
    m.extra = dict(base.extra)

    vos_in = input_referred_offset(draw, oc)
    vos_out = abs(vos_in) * oc.a_dc

    m.eye_v = float(base.eye_v) - 2.0 * vos_out
    m.extra["vos_in"] = vos_in
    m.extra["vos_out"] = vos_out

    if m.eye_v <= 0.0:
        m.eye_v = 0.0
        m.valid = False
        m.fail_reason = "eye closed by offset"
    return m


# --------------------------------------------------------------------------- #
# Yield
# --------------------------------------------------------------------------- #
def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    The normal approximation ``p +- z*sqrt(p(1-p)/n)`` is wrong exactly where
    this is used: near p = 1 it produces intervals that extend above 1.0, and
    at k = n it collapses to zero width, which would claim 100% yield from 200
    samples.  Wilson does neither.
    """
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class MonteCarloResult:
    n: int = 0
    n_pass: int = 0
    failures: Counter = field(default_factory=Counter)
    sigma_vos_in: float = 0.0
    mean_vos_in: float = 0.0
    worst_eye_v: float = float("nan")
    nominal_eye_v: float = float("nan")
    lhs: bool = True

    @property
    def yield_hat(self) -> float:
        return self.n_pass / self.n if self.n else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.n_pass, self.n)

    @property
    def eye_v_loss(self) -> float:
        """Vertical eye given up to mismatch at the worst draw, V."""
        return float(self.nominal_eye_v) - float(self.worst_eye_v)

    def summary(self) -> str:
        lo, hi = self.interval
        top = self.failures.most_common(3)
        drivers = ", ".join(f"{k} ({v})" for k, v in top) if top else "none"
        return (
            f"yield {100.0 * self.yield_hat:.1f}%  "
            f"[{100.0 * lo:.1f}, {100.0 * hi:.1f}] 95% CI, n={self.n}\n"
            f"  input-referred offset  sigma {1e3 * self.sigma_vos_in:.2f} mV\n"
            f"  eye_v {1e3 * self.nominal_eye_v:.0f} mV nominal "
            f"-> {1e3 * self.worst_eye_v:.0f} mV worst draw "
            f"({1e3 * self.eye_v_loss:.0f} mV to mismatch)\n"
            f"  failing specs: {drivers}"
        )

    def as_dict(self) -> dict[str, object]:
        lo, hi = self.interval
        return {
            "n": self.n,
            "n_pass": self.n_pass,
            "yield": self.yield_hat,
            "yield_ci95": [lo, hi],
            "sigma_vos_in": self.sigma_vos_in,
            "mean_vos_in": self.mean_vos_in,
            "nominal_eye_v": self.nominal_eye_v,
            "worst_eye_v": self.worst_eye_v,
            "failures": dict(self.failures),
            "sampling": "lhs" if self.lhs else "mc",
        }


def run_monte_carlo(design: Design, base: Metrics, sheet: SpecSheet, pdk: PDK,
                    n: int = 200, model: MismatchModel | None = None,
                    seed: int = 0, lhs: bool = True,
                    temp_c: float = 27.0) -> MonteCarloResult:
    """Mismatch yield of ``design`` around an already-evaluated ``base``.

    ``base`` should be the **worst-case-over-corners** result, not the nominal
    one.  Mismatch and process skew are independent, so the honest question is
    "what fraction of instances still pass at the corner that was already
    hardest?" -- running mismatch only at TT flatters the design and is the
    most common way a yield number gets quoted too high.
    """
    model = model or MismatchModel()
    res = MonteCarloResult(n=0, lhs=lhs, nominal_eye_v=float(base.eye_v))

    if not base.valid:
        # Nothing to sample around; the design fails before mismatch is a
        # question.  Report zero yield rather than a misleading estimate.
        res.n = int(n)
        res.failures["invalid at nominal"] = int(n)
        res.worst_eye_v = float(base.eye_v)
        return res

    oc = offset_context(design, base, pdk, temp_c=temp_c)
    draws = sample_draws(n, model, design, seed=seed, lhs=lhs)

    offsets: list[float] = []
    worst_eye = float("inf")
    n_pass = 0

    for draw in draws:
        m = apply_draw(base, draw, oc)
        offsets.append(float(m.extra["vos_in"]))
        worst_eye = min(worst_eye, float(m.eye_v))

        margins = sheet.margins(m.as_dict())
        failed = [k for k, v in margins.items() if v < 0.0]
        if m.valid and not failed:
            n_pass += 1
        else:
            if not m.valid:
                res.failures[m.fail_reason or "invalid"] += 1
            for k in failed:
                res.failures[k] += 1

    arr = np.asarray(offsets, dtype=float)
    res.n = int(n)
    res.n_pass = int(n_pass)
    res.sigma_vos_in = float(arr.std(ddof=1)) if n > 1 else 0.0
    res.mean_vos_in = float(arr.mean())
    res.worst_eye_v = float(worst_eye)
    return res
