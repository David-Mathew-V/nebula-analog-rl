"""Analytic first-cut designer -- the expert prior.

Inverts the CTLE equations to place the zero, the poles and the boost where
the spec sheet asks, using the same ``gm/ID`` reasoning a designer would.  It
serves three purposes:

1. **Warm start.**  Seeding a fraction of RL episodes here cuts the time to
   first success dramatically: the agent starts inside the feasible basin and
   spends its samples on the trade-offs rather than on rediscovering that a
   differential pair needs its tail source in saturation.
2. **Baseline.**  Any claim that RL helps has to be measured against a
   competent hand design, not against random search.
3. **Sanity check.**  If the analytic design and the learned design disagree
   wildly on a first-order quantity, one of them is wrong.

Design flow
-----------
::

    power budget      -> ITAIL
    gm/ID target      -> W1 (bisection, EKV is monotone in W)
    boost target      -> RS = 2(B-1)/gm
    headroom + BW     -> RD
    peak frequency    -> CS (bisection on the actual response peak)
    tail VDSAT target -> WT, LT, VCM
    pulse response    -> DFE tap

Every step is closed form or a monotone bisection, so the whole thing costs
well under a millisecond.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from .device import MosModel
from .params import Design, DesignSpace
from .pdk import Corner
from .sim.base import EvalContext
from .sim.surrogate import SurrogateBackend
from .specs import SpecSheet


def _bisect_log(fn: Callable[[float], float], lo: float, hi: float,
                target: float, iters: int = 40, increasing: bool = True) -> float:
    """Find x in [lo, hi] with fn(x) ~= target, assuming monotonicity."""
    a, b = math.log(lo), math.log(hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        v = fn(math.exp(mid))
        if (v < target) == increasing:
            a = mid
        else:
            b = mid
    return math.exp(0.5 * (a + b))


def _target_window(sheet: SpecSheet, name: str, default: float) -> float:
    try:
        s = sheet[name]
    except KeyError:
        return default
    if s.setpoint is not None:
        return s.setpoint
    if s.lo == float("-inf"):
        return s.hi
    if s.hi == float("inf"):
        return s.lo
    return math.sqrt(s.lo * s.hi) if (s.lo > 0 and s.hi > 0) else 0.5 * (s.lo + s.hi)


def analytic_design(sheet: SpecSheet, ctx: EvalContext,
                    gm_id_target: float = 12.0,
                    bw_factor: float = 1.6,
                    l1: float | None = None,
                    corner: Corner | None = None) -> Design:
    """A competent starting design derived from the spec sheet.

    Current is *derived*, not budgeted.  Spending a fixed fraction of the power
    budget is the obvious approach and it is wrong: it drives ITAIL to several
    milliamps, which forces a very wide input pair to hit the gm/ID target,
    which loads the output with its own drain capacitance and collapses the
    bandwidth.  Instead the bandwidth requirement fixes RD, the gain
    requirement then fixes gm, and gm/ID fixes the current -- which lands about
    4x below the budget and leaves headroom for everything else.

    Note the identity that makes the headroom check trivial:

        V_drop = I_half * RD = (gm / gm_ID) * RD = A_hf / gm_ID

    so the DC drop across the load depends only on the target HF gain and the
    inversion level, not on the absolute current.
    """
    space: DesignSpace = ctx.space  # type: ignore[assignment]
    c = corner or Corner(vdd=ctx.operating.vdd)
    pdk = ctx.pdk.at_corner(c)
    model = MosModel(pdk, c.temp)
    op = ctx.operating

    l1 = space["l1"].clip(l1 if l1 is not None else space["l1"].lo)
    lt = space["lt"].clip(0.4e-6)

    # ---- 1. targets ----------------------------------------------------- #
    # Aim the HF gain at the channel's insertion loss, so the combined
    # response sits near unity at Nyquist.
    loss_db = ctx.channel.insertion_loss_at(op.nyquist)
    a_hf = min(max(10.0 ** (loss_db / 20.0), 1.5), 6.0)

    # Headroom sets a floor on gm/ID: V_drop = A_hf / gm_ID.
    v_drop_max = max(0.40 * c.vdd, 0.15)
    gm_id = max(gm_id_target, a_hf / v_drop_max)

    f_p2_target = bw_factor * op.nyquist
    cl = op.cload + ctx.dfe_summer_cap + 40e-15  # first guess for device caps

    # ---- 2. bandwidth -> RD -> gm -> current -> W1 (converges in ~4 passes)
    w1 = space["w1"].default
    i_half = 1e-3
    rd = 400.0
    op1 = model.op(w1, l1, i_half, vds=0.5)
    for _ in range(6):
        rout_target = 1.0 / (2 * math.pi * f_p2_target * cl)
        ro = 1.0 / max(op1.gds, 1e-12)
        # rout = rd || ro, so solve rd from the required rout.
        rd = (1.0 / max(1.0 / rout_target - 1.0 / ro, 1e-6)
              if rout_target < ro else rout_target * 4.0)
        rd = space["rd"].clip(rd)
        rout = rd * ro / (rd + ro)

        gm_target = a_hf / rout
        i_half = max(gm_target / gm_id, space["itail"].lo / 2)

        def gm_of_w(w: float, _i=i_half) -> float:
            return model.op(w, l1, _i, vds=0.5).gm

        w1 = space["w1"].clip(
            _bisect_log(gm_of_w, space["w1"].lo, space["w1"].hi, gm_target,
                        increasing=True))
        op1 = model.op(w1, l1, i_half, vds=0.5)
        cl = op.cload + ctx.dfe_summer_cap + op1.cdb + op1.cgd

    itail = space["itail"].clip(2.0 * i_half)
    i_half = 0.5 * itail
    op1 = model.op(w1, l1, i_half, vds=max(c.vdd - i_half * rd - 0.25, 0.1))
    gm = op1.gm
    ro = 1.0 / max(op1.gds, 1e-12)
    rout = rd * ro / (rd + ro)

    # ---- 3. tail device: target VDSAT ~ 0.15 V --------------------------- #
    def vdsat_of_w(w: float) -> float:
        return model.op(w, lt, i_half, vds=0.3).vdsat

    wt = space["wt"].clip(
        _bisect_log(vdsat_of_w, space["wt"].lo, space["wt"].hi, 0.15,
                    increasing=False))
    op_t = model.op(wt, lt, i_half, vds=0.3)

    # Two passes on VCM: the source node sits above ground, so the body effect
    # raises VGS, which lowers VS again.  One correction closes the loop.
    vcm = space["vcm_in"].clip(op1.vgs + op_t.vdsat + 0.10)
    for _ in range(2):
        vs = vcm - model.op(w1, l1, i_half, vds=0.5, vsb=max(vcm - op1.vgs, 0)).vgs
        deficit = (op_t.vdsat + 0.10) - vs
        if deficit <= 0:
            break
        vcm = space["vcm_in"].clip(vcm + deficit)

    # ---- 4. degeneration: boost from RS, zero placement from CS ---------- #
    peak_db = _target_window(sheet, "peaking_db", 7.5)
    boost = 10.0 ** (peak_db / 20.0)
    rs = space["rs"].clip(2.0 * (boost - 1.0) / max(gm, 1e-6))

    # The magnitude peak of a one-zero/two-pole response sits near
    # sqrt(f_p1 * f_p2); invert that for f_p1, then CS = boost/(2*pi*RS*f_p1).
    f_target = _target_window(sheet, "fpeak", 1.8e9)
    f_p2 = 1.0 / (2 * math.pi * rout * cl)
    f_p1 = min(f_target**2 / max(f_p2, 1e6), 0.8 * f_p2)
    cs = space["cs"].clip(boost / (2 * math.pi * rs * max(f_p1, 1e6)))

    base: Design = {"w1": w1, "l1": l1, "rs": rs, "cs": cs, "rd": rd,
                    "itail": itail, "wt": wt, "lt": lt, "vcm_in": vcm,
                    "dfe_w1": 0.0}

    # ---- 5. verify the placement on the real response -------------------- #
    # A grid scan, not a bisection: peak frequency is only monotone in CS while
    # a peak exists at all, and it collapses to "no peak" once f_p1 climbs past
    # f_p2.  A bisection walks straight off that cliff into a rail.
    base = _place_peak(base, sheet, ctx, c, f_target)

    # ---- 6. DFE tap that cancels the first post-cursor -------------------- #
    sur = SurrogateBackend(ctx)
    ss = sur.small_signal(base, c)
    h = sur.response(ss, ctx.freqs)
    base["dfe_w1"] = space["dfe_w1"].clip(
        ctx.analyzer.optimal_dfe_weight(h, w_max=space["dfe_w1"].hi))

    return space.clip(base)


def _place_peak(design: Design, sheet: SpecSheet, ctx: EvalContext,
                corner: Corner, f_target: float, n_grid: int = 33) -> Design:
    """Scan CS (and, if needed, RS) so the measured peak lands in the window."""
    space: DesignSpace = ctx.space  # type: ignore[assignment]
    sur = SurrogateBackend(ctx)
    try:
        pspec = sheet["peaking_db"]
    except KeyError:
        pspec = None
    try:
        fspec = sheet["fpeak"]
    except KeyError:
        fspec = None
    peak_lo = pspec.lo if pspec is not None else 3.0
    peak_hi = pspec.hi if pspec is not None else 12.0

    def measure(d: Design) -> tuple[float, float]:
        m = sur.evaluate(d, corner)
        if not m.valid:
            return 0.0, 0.0
        return m.peaking_db, m.fpeak

    best, best_cost = dict(design), float("inf")
    rs_grid = [design["rs"] * k for k in (0.5, 0.75, 1.0, 1.5, 2.25, 3.5)]
    cs_lo, cs_hi = space["cs"].lo, space["cs"].hi

    for rs in rs_grid:
        rs = space["rs"].clip(rs)
        for i in range(n_grid):
            cs = cs_lo * (cs_hi / cs_lo) ** (i / (n_grid - 1))
            d = dict(design, rs=rs, cs=cs)
            peak, fpk = measure(d)
            if peak <= 0.0:
                continue
            # Cost: relative distance to the setpoint when one exists (it
            # does for the tracked specs), otherwise distance to the window.
            # Both terms are relative so dB and frequency trade off sensibly.
            if pspec is not None and pspec.setpoint is not None:
                p_err = pspec.setpoint_error(peak)
                p_done = pspec.setpoint_met(peak)
            else:
                p_err = max(peak_lo - peak, peak - peak_hi, 0.0) / 6.0
                p_done = p_err <= 0.0
            if fspec is not None and fspec.setpoint is not None and fpk > 0:
                f_err = fspec.setpoint_error(fpk)
                f_done = fspec.setpoint_met(fpk)
            else:
                f_err = abs(math.log(max(fpk, 1e6) / f_target))
                f_done = f_err < 0.01
            cost = p_err + f_err
            if cost < best_cost:
                best_cost, best = cost, d
            if p_done and f_done:
                return d
    return best


# --------------------------------------------------------------------------- #
def coordinate_refine(design: Design, score: Callable[[Design], float],
                      space: DesignSpace, rounds: int = 6,
                      steps: tuple[float, ...] = (0.25, 0.12, 0.06, 0.03),
                      ) -> tuple[Design, float]:
    """Greedy coordinate search in unit space.

    Used to polish the analytic design into a strong non-learning baseline, and
    to post-process whatever the agent produces.  ``score`` should return a
    value to *maximise* (the reward function's potential works well).
    """
    best = space.clip(design)
    best_score = score(best)
    u = space.to_unit(best)

    for r in range(rounds):
        step = steps[min(r, len(steps) - 1)]
        improved = False
        for i in range(len(space)):
            for direction in (+1.0, -1.0):
                trial_u = list(u)
                trial_u[i] = max(-1.0, min(1.0, trial_u[i] + direction * step))
                if trial_u[i] == u[i]:
                    continue
                trial = space.from_unit(trial_u)
                s = score(trial)
                if s > best_score + 1e-12:
                    best, best_score, u = trial, s, trial_u
                    improved = True
        if not improved and r >= 1:
            break
    return best, best_score
