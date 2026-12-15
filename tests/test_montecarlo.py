"""Mismatch Monte Carlo: physics, statistics and the geometry trade."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nebula.metrics import Metrics
from nebula.montecarlo import (
    MismatchDraw,
    MismatchModel,
    OffsetContext,
    apply_draw,
    input_referred_offset,
    run_monte_carlo,
    sample_draws,
    wilson_interval,
)
from nebula.params import ctle_design_space
from nebula.pdk import get_pdk
from nebula.specs import pcie_gen2_ctle


# --------------------------------------------------------------------------- #
# Pelgrom scaling
# --------------------------------------------------------------------------- #
def test_sigma_falls_as_one_over_sqrt_area():
    m = MismatchModel()
    s1 = m.sigma_vth_device(10e-6, 0.2e-6)
    s4 = m.sigma_vth_device(40e-6, 0.2e-6)
    assert s4 == pytest.approx(s1 / 2.0, rel=1e-9)


def test_pair_sigma_is_sqrt2_times_device_sigma():
    """The convention trap: A_VT is quoted for the pair difference."""
    m = MismatchModel(a_vt=3.5e-3 * 1e-6)
    w, l = 20e-6, 0.3e-6
    pair_from_coeff = m.a_vt / math.sqrt(w * l)
    pair_from_devices = m.sigma_vth_device(w, l) * math.sqrt(2.0)
    assert pair_from_devices == pytest.approx(pair_from_coeff, rel=1e-12)


def test_bigger_input_pair_draws_smaller_offsets():
    """The trade the optimiser is supposed to be able to see."""
    space = ctle_design_space(1.2)
    small = space.default()
    big = dict(small, w1=small["w1"] * 4.0)

    s = np.std([d.dvth_in for d in sample_draws(400, MismatchModel(), small, seed=1)])
    b = np.std([d.dvth_in for d in sample_draws(400, MismatchModel(), big, seed=1)])
    assert b < s * 0.6  # expect ~0.5x for 4x area


# --------------------------------------------------------------------------- #
# Offset model
# --------------------------------------------------------------------------- #
def _oc(degen: float = 1.0, vov: float = 0.2, a_dc: float = 4.0) -> OffsetContext:
    return OffsetContext(vov_in=vov, gm_in=5e-3, gm_id_tail=10.0,
                         degen=degen, a_dc=a_dc)


def test_threshold_mismatch_passes_straight_through():
    """dVth sits at the gate; degeneration cannot attenuate it."""
    d = MismatchDraw(dvth_in=5e-3)
    assert input_referred_offset(d, _oc(degen=1.0)) == pytest.approx(5e-3)
    assert input_referred_offset(d, _oc(degen=6.0)) == pytest.approx(5e-3)


def test_degeneration_amplifies_current_mismatch():
    """Referred to input, R and beta mismatch are divided by a *lower* Gm."""
    d = MismatchDraw(dr_load=0.01)
    plain = input_referred_offset(d, _oc(degen=1.0))
    degen = input_referred_offset(d, _oc(degen=5.0))
    assert degen == pytest.approx(5.0 * plain, rel=1e-12)
    assert degen > plain


def test_zero_draw_is_zero_offset():
    assert input_referred_offset(MismatchDraw(), _oc()) == 0.0


def test_offset_eats_twice_its_output_value_from_the_eye():
    base = Metrics(eye_v=0.200, eye_h=0.8, dc_gain_db=20.0 * math.log10(4.0))
    oc = _oc(a_dc=4.0)
    out = apply_draw(base, MismatchDraw(dvth_in=10e-3), oc)
    assert out.extra["vos_out"] == pytest.approx(0.040)
    assert out.eye_v == pytest.approx(0.200 - 0.080)


def test_large_offset_closes_the_eye_and_invalidates():
    base = Metrics(eye_v=0.050, dc_gain_db=20.0)
    out = apply_draw(base, MismatchDraw(dvth_in=50e-3), _oc(a_dc=10.0))
    assert out.eye_v == 0.0
    assert not out.valid


def test_apply_draw_leaves_other_metrics_alone():
    base = Metrics(eye_v=0.2, peaking_db=6.0, bw_3db=4e9,
                   hd3_db=-35.0, power=5e-3, dc_gain_db=6.0)
    out = apply_draw(base, MismatchDraw(dvth_in=2e-3), _oc())
    for k in ("peaking_db", "bw_3db", "hd3_db", "power"):
        assert getattr(out, k) == getattr(base, k)


# --------------------------------------------------------------------------- #
# Wilson interval
# --------------------------------------------------------------------------- #
def test_wilson_never_leaves_the_unit_interval():
    for k, n in [(0, 10), (10, 10), (199, 200), (200, 200), (1, 3)]:
        lo, hi = wilson_interval(k, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_wilson_keeps_width_at_a_clean_sweep():
    """The reason not to use the normal approximation."""
    lo, hi = wilson_interval(200, 200)
    assert hi == pytest.approx(1.0)
    assert lo < 0.99  # 200/200 is not proof of >99% yield


def test_wilson_tightens_with_n():
    w_small = np.subtract(*reversed(wilson_interval(45, 50)))
    w_large = np.subtract(*reversed(wilson_interval(450, 500)))
    assert w_large < w_small


# --------------------------------------------------------------------------- #
# Sampling quality
# --------------------------------------------------------------------------- #
def test_lhs_marginals_are_standard_normal():
    space = ctle_design_space(1.2)
    design = space.default()
    model = MismatchModel()
    draws = sample_draws(2000, model, design, seed=3, lhs=True)
    z = np.array([d.dvth_in for d in draws])
    z = z / z.std(ddof=1)
    assert abs(z.mean()) < 0.05
    assert abs(np.percentile(z, 97.5) - 1.96) < 0.25


def test_lhs_is_not_worse_than_plain_mc_on_the_mean():
    space = ctle_design_space(1.2)
    design = space.default()
    model = MismatchModel()
    a = np.mean([d.dvth_in for d in sample_draws(200, model, design, seed=7, lhs=True)])
    b = np.mean([d.dvth_in for d in sample_draws(200, model, design, seed=7, lhs=False)])
    assert abs(a) <= abs(b) * 1.5 + 1e-9


def test_sampling_is_reproducible():
    space = ctle_design_space(1.2)
    design = space.default()
    m = MismatchModel()
    a = sample_draws(20, m, design, seed=11)
    b = sample_draws(20, m, design, seed=11)
    assert a == b


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
def test_run_monte_carlo_on_a_healthy_design():
    space = ctle_design_space(1.2)
    design = space.default()
    sheet = pcie_gen2_ctle()
    pdk = get_pdk("generic130")

    base = Metrics(dc_gain_db=6.0, peaking_db=6.0, fpeak=2.0e9, bw_3db=5e9,
                   hd3_db=-38.0, noise_rms=0.8e-3, power=5e-3, area=6e-9,
                   eye_h=0.85, eye_v=0.50, valid=True,
                   extra={"i_half": design["itail"] / 2.0})

    res = run_monte_carlo(design, base, sheet, pdk, n=200, seed=0)
    assert res.n == 200
    assert 0.0 <= res.yield_hat <= 1.0
    lo, hi = res.interval
    assert lo <= res.yield_hat <= hi
    assert res.sigma_vos_in > 0.0
    assert res.worst_eye_v <= base.eye_v
    assert "yield" in res.summary()
    assert set(res.as_dict()) >= {"yield", "yield_ci95", "sigma_vos_in"}


def test_invalid_base_reports_zero_yield_not_a_guess():
    space = ctle_design_space(1.2)
    sheet = pcie_gen2_ctle()
    pdk = get_pdk("generic130")
    base = Metrics.invalid("bias collapse")
    res = run_monte_carlo(space.default(), base, sheet, pdk, n=50)
    assert res.n == 50
    assert res.n_pass == 0
    assert res.yield_hat == 0.0


def test_yield_improves_when_the_input_pair_grows():
    """The headline claim: area buys yield, and the framework can see it."""
    space = ctle_design_space(1.2)
    sheet = pcie_gen2_ctle()
    pdk = get_pdk("generic130")
    small = space.default()
    big = space.clip(dict(small, w1=small["w1"] * 8.0))

    def yield_of(design):
        base = Metrics(dc_gain_db=12.0, peaking_db=6.0, fpeak=2e9, bw_3db=5e9,
                       hd3_db=-38.0, noise_rms=0.8e-3, power=5e-3, area=6e-9,
                       eye_h=0.85, eye_v=0.135, valid=True,
                       extra={"i_half": design["itail"] / 2.0})
        return run_monte_carlo(design, base, sheet, pdk, n=300, seed=5).yield_hat

    assert yield_of(big) >= yield_of(small)


# --------------------------------------------------------------------------- #
# Yield inside the search objective
# --------------------------------------------------------------------------- #
def _edge_case():
    """A design that passes every corner on a thin eye margin."""
    import json
    from dataclasses import replace

    from nebula.sim.base import EvalContext
    from nebula.specs import SpecSheet

    base = pcie_gen2_ctle()
    sheet = SpecSheet([replace(s, lo=0.390) if s.name == "eye_v" else s for s in base],
                      base.operating, name="edge")
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    design = dict(json.load(open("out/demo/design.json")), w1=40e-6)
    poor = MismatchModel(a_vt=12e-3 * 1e-6, a_beta=0.03 * 1e-6, sigma_r_pair=0.02)
    return sheet, ctx, design, poor


def test_yield_term_is_off_by_default():
    from nebula.optimize import Objective

    sheet, ctx, design, _ = _edge_case()
    obj = Objective(sheet, ctx, "surrogate", stage="full")
    try:
        obj(design)
        assert obj.last_yield is None
        assert obj.yield_term(design, obj.evaluator.evaluate(design)) == 0.0
    finally:
        obj.close()


def test_poor_yield_costs_a_design_its_passing_score():
    """Passing 21 corners is not the same as working on 99% of die."""
    from nebula.optimize import Objective

    sheet, ctx, design, poor = _edge_case()
    off = Objective(sheet, ctx, "surrogate", stage="full")
    on = Objective(sheet, ctx, "surrogate", stage="full",
                   mc_draws=200, yield_target=0.99, mismatch=poor)
    try:
        s_off, s_on = off(design), on(design)
        assert s_off > 10.0            # passes every corner
        assert on.last_yield < 0.99    # ...but not every die
        assert s_on < s_off
        assert s_on < 10.0             # demoted below the passing band
    finally:
        off.close()
        on.close()


def test_beating_the_yield_target_earns_nothing():
    """Clipped at zero, exactly like the margin reward: no buying yield you
    do not need with area you cannot spare."""
    import json

    from nebula.optimize import Objective
    from nebula.sim.base import EvalContext
    from nebula.specs import pcie_gen2_ctle as _sheet

    sheet = _sheet()
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    design = json.load(open("out/demo/design.json"))
    off = Objective(sheet, ctx, "surrogate", stage="full")
    on = Objective(sheet, ctx, "surrogate", stage="full",
                   mc_draws=100, yield_target=0.90)
    try:
        s_off, s_on = off(design), on(design)
        assert on.last_yield >= 0.90
        assert s_on == pytest.approx(s_off)
    finally:
        off.close()
        on.close()


def test_yield_is_not_computed_for_designs_that_already_fail():
    """Deterministic failure is not a yield question -- and draws are not free."""
    from nebula.optimize import Objective
    from nebula.sim.base import EvalContext

    sheet = pcie_gen2_ctle()
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    obj = Objective(sheet, ctx, "surrogate", stage="full",
                    mc_draws=200, yield_target=0.99)
    try:
        obj(ctx.space.default())          # nowhere near passing
        assert obj.last_yield is None
    finally:
        obj.close()
