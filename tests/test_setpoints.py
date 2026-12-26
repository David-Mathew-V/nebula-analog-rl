"""Setpoint sampling/tracking for ``peaking_db`` and ``fpeak``."""

import numpy as np
import pytest

from nebula.env import EnvConfig, EqualizerDesignEnv
from nebula.metrics import Metrics
from nebula.pdk import get_pdk
from nebula.reward import RewardConfig, RewardFunction
from nebula.sim.base import EvalContext
from nebula.sim.evaluator import EvalResult
from nebula.specs import Spec, SpecKind, SpecSheet, pcie_gen2_ctle


def test_setpoint_band_and_relative_error():
    s = Spec("peaking_db", SpecKind.RANGE, lo=3.0, hi=12.0,
             setpoint=7.5, rel_tol=0.01)
    assert s.target == 7.5
    lo, hi = s.setpoint_band()
    assert (lo, hi) == pytest.approx((7.425, 7.575))
    assert s.setpoint_error(7.5) == pytest.approx(0.0)
    assert s.setpoint_error(7.575) == pytest.approx(0.01)
    assert s.setpoint_met(7.5)
    assert not s.setpoint_met(7.6)
    assert s.setpoint_margin(7.5) == pytest.approx(1.0)
    assert s.setpoint_margin(7.575) == pytest.approx(0.0, abs=1e-12)


def test_setpoint_round_trips_through_json(tmp_path):
    sheet = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 6.25, "fpeak": 1.8e9}, rel_tol=0.02)
    p = tmp_path / "specs.json"
    sheet.save(p)
    back = SpecSheet.load(p)
    assert back["peaking_db"].setpoint == pytest.approx(6.25)
    assert back["fpeak"].setpoint == pytest.approx(1.8e9)
    assert back["peaking_db"].rel_tol == pytest.approx(0.02)


def test_sample_setpoints_stays_inside_the_tolerance_band():
    sheet = pcie_gen2_ctle()
    for seed in range(20):
        sampled = sheet.sample_setpoints(np.random.default_rng(seed))
        for name in ("peaking_db", "fpeak"):
            s = sampled[name]
            assert s.setpoint is not None
            lo, hi = s.setpoint_band()
            assert s.lo <= lo < hi <= s.hi


def test_sample_setpoints_spread_narrows_around_centre():
    sheet = pcie_gen2_ctle()
    fixed = sheet.sample_setpoints(np.random.default_rng(0), spread=0.0)
    tol = 0.05
    p_lo, p_hi = 3.0 * (1 + tol), 12.0 * (1 - tol)
    assert fixed["peaking_db"].setpoint == pytest.approx(0.5 * (p_lo + p_hi))
    f_lo, f_hi = 1.25e9 * (1 + tol), 2.5e9 * (1 - tol)
    assert fixed["fpeak"].setpoint == pytest.approx(np.sqrt(f_lo * f_hi))

    narrow = sheet.sample_setpoints(np.random.default_rng(1), spread=0.2)
    p_mid = 0.5 * (p_lo + p_hi)
    p_half = 0.5 * (p_hi - p_lo) * 0.2
    assert p_mid - p_half <= narrow["peaking_db"].setpoint <= p_mid + p_half
    f_mid = 0.5 * (np.log(f_lo) + np.log(f_hi))
    f_half = 0.5 * (np.log(f_hi) - np.log(f_lo)) * 0.2
    log_f = np.log(narrow["fpeak"].setpoint)
    assert f_mid - f_half <= log_f <= f_mid + f_half


def test_setpoint_observation_reports_error_and_margin():
    sheet = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 7.5, "fpeak": 1.875e9}, rel_tol=0.05)
    obs = sheet.setpoint_observation(
        {"peaking_db": 7.5, "fpeak": 1.875e9 * 1.05})
    assert obs == pytest.approx([0.0, 1.0, 1.0, 0.0])
    far = sheet.setpoint_observation(
        {"peaking_db": 7.5 * 1.5, "fpeak": 1.875e9 * 2.0})
    assert far[0] == pytest.approx(4.0)  # clipped relative error
    assert far[1] < 0.0 and far[3] < 0.0
    # Range-only sheets keep a fixed-width neutral block.
    assert pcie_gen2_ctle().setpoint_observation() == [0.0, 0.0, 0.0, 0.0]


def test_setpoints_met_uses_nominal_metrics_and_tier():
    sheet = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 7.5, "fpeak": 1.875e9}, rel_tol=0.05)
    good = {"peaking_db": 7.6, "fpeak": 1.88e9}
    ideal = {"peaking_db": 7.51, "fpeak": 1.876e9}
    bad = {"peaking_db": 8.5, "fpeak": 1.88e9}
    assert sheet.setpoints_met(good)
    assert sheet.setpoints_met(ideal)
    assert sheet.tracking_tier(ideal) == "IDEAL"
    assert sheet.tracking_tier(good) == "ACCEPTED"
    assert not sheet.setpoints_met(bad)
    assert sheet.tracking_tier(bad) == "NOT MET"


def test_reward_penalises_off_setpoint_tracking():
    sheet = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 7.5, "fpeak": 1.875e9}, rel_tol=0.05)
    rf = RewardFunction(sheet, RewardConfig())
    margins = {n: 0.1 for n in sheet.names}
    on_target = rf.potential(margins, {"peaking_db": 0.0, "fpeak": 0.0})
    off_target = rf.potential(margins, {"peaking_db": 0.04, "fpeak": 0.04})
    far = rf.potential(margins, {"peaking_db": 0.20, "fpeak": 0.20})
    assert on_target > off_target > far


def test_env_resamples_setpoints_each_episode():
    sheet = pcie_gen2_ctle()
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    env = EqualizerDesignEnv(sheet=sheet, ctx=ctx, backend="surrogate",
                             config=EnvConfig(max_steps=2), seed=0)
    try:
        seen = set()
        for seed in range(6):
            env.reset(seed=seed)
            sp = tuple(round(s.setpoint, 6) for s in env.sheet
                       if s.setpoint is not None)
            assert len(sp) == 2
            seen.add(sp)
        assert len(seen) > 1
        _, info = env.reset(seed=11)
        assert set(info["setpoints"]) == {"peaking_db", "fpeak"}
        assert "tracking" in info and info["setpoint_tier"] in (
            "IDEAL", "ACCEPTED", "NOT MET")
    finally:
        env.close()


def test_pinned_setpoints_survive_resets():
    """Inference signs off against the sheet's target; it must not resample."""
    base = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 6.0, "fpeak": 2.0e9}, rel_tol=0.05)
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=base.operating)
    env = EqualizerDesignEnv(sheet=base, ctx=ctx, backend="surrogate",
                             config=EnvConfig(max_steps=2), seed=0)
    try:
        for seed in range(4):
            env.reset(seed=seed)
            assert env.sheet["peaking_db"].setpoint == pytest.approx(6.0)
            assert env.sheet["fpeak"].setpoint == pytest.approx(2.0e9)
    finally:
        env.close()


def test_all_met_false_when_only_setpoint_fails():
    """Range can be met while the nominal setpoint is not."""
    sheet = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 11.5, "fpeak": 1.25e9}, rel_tol=0.01)
    metrics = {"peaking_db": 7.0, "fpeak": 1.8e9, "hd3_db": -40.0,
               "noise_rms": 0.8e-3, "power": 9e-3, "area": 1e-8,
               "eye_h": 0.55, "eye_v": 0.15}
    assert sheet.all_met(metrics)          # range only
    assert not sheet.setpoints_met(metrics)  # tracking fails
    res = EvalResult(worst=Metrics(**metrics), margins=sheet.margins(metrics),
                     all_met=sheet.all_met(metrics)
                     and sheet.setpoints_met(metrics),
                     tracking=sheet.setpoint_errors(metrics),
                     setpoints_ok=sheet.setpoints_met(metrics))
    assert not res.all_met
