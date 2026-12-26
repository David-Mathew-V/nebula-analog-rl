import numpy as np
import pytest

from nebula.env import SETPOINT_OBS_DIM, EnvConfig, EqualizerDesignEnv
from nebula.metrics import Metrics
from nebula.pdk import get_pdk
from nebula.reward import RewardConfig, RewardFunction
from nebula.sim.base import EvalContext
from nebula.sim.evaluator import EvalResult
from nebula.specs import pcie_gen2_ctle


@pytest.fixture
def env():
    sheet = pcie_gen2_ctle()
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    e = EqualizerDesignEnv(sheet=sheet, ctx=ctx, backend="surrogate",
                           config=EnvConfig(max_steps=8, warm_start_prob=0.5),
                           seed=0)
    yield e
    e.close()


def test_spaces(env):
    assert env.obs_dim == (len(env.space) + 10 + len(env.sheet)
                           + SETPOINT_OBS_DIM + len(env.sheet) + 3 + 3)
    assert env.obs_dim == 46
    assert env.action_space.shape == (len(env.space),)
    assert env.observation_space.shape == (env.obs_dim,)
    obs, info = env.reset(seed=1)
    assert obs.shape == (env.obs_dim,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert "design" in info and "metrics" in info


def test_step_contract(env):
    env.reset(seed=2)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert obs.shape == (env.obs_dim,)
    assert np.all(np.isfinite(obs))
    assert isinstance(reward, float) and np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert "margins" in info


def test_episode_truncates_at_max_steps(env):
    env.reset(seed=3)
    for _ in range(env.cfg.max_steps):
        _, _, terminated, truncated, _ = env.step(np.zeros(len(env.space)))
        if terminated:
            return
    assert truncated


def test_reset_is_reproducible():
    """Two identical environments must agree given the same reset seed.

    Reproducibility is across instances, not across resets of one instance:
    the start-state distribution deliberately depends on the incumbent best
    design, which only exists after the first episode.
    """
    def build():
        sheet = pcie_gen2_ctle()
        ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
        return EqualizerDesignEnv(sheet=sheet, ctx=ctx, backend="surrogate",
                                  config=EnvConfig(max_steps=8), seed=0)

    a, b = build(), build()
    o1, _ = a.reset(seed=11)
    o2, _ = b.reset(seed=11)
    assert np.allclose(o1, o2)
    assert all(a.design[k] == pytest.approx(v) for k, v in b.design.items())
    a.close()
    b.close()


def test_zero_action_leaves_the_design_unchanged(env):
    env.reset(seed=5)
    before = dict(env.design)
    env.step(np.zeros(len(env.space)))
    for k, v in before.items():
        assert env.design[k] == pytest.approx(v, rel=1e-9)


def test_actions_are_clipped_not_rejected(env):
    env.reset(seed=6)
    env.step(np.full(len(env.space), 50.0))
    for p in env.space:
        assert p.lo - 1e-12 <= env.design[p.name] <= p.hi * (1 + 1e-12)


def test_best_design_is_tracked_across_episodes(env):
    for s in range(4):
        env.reset(seed=s)
        for _ in range(env.cfg.max_steps):
            _, _, term, trunc, _ = env.step(env.action_space.sample())
            if term or trunc:
                break
    if env.best_design is not None:
        assert set(env.best_design) == set(env.space.names)
        assert env.best_score > -np.inf


def test_stats_report_simulation_accounting(env):
    env.reset(seed=7)
    for _ in range(4):
        env.step(np.zeros(len(env.space)))
    s = env.stats()
    assert s["design_evals"] >= 5
    assert s["corner_sims"] >= 1
    assert s["corner_stage"] == "nominal"
    assert s["corner_stage_index"] == 0
    # identical designs must hit the cache rather than re-simulate
    assert s["cache_hits"] >= 3


# --------------------------------------------------------------------------- #
def _result(margins, valid=True, all_met=False, power=10e-3):
    m = Metrics(power=power) if valid else Metrics.invalid("collapsed")
    if not valid:
        m.extra["severity"] = 2.0
    return EvalResult(worst=m, margins=margins, all_met=all_met)


def test_reward_is_bounded_below_for_failures():
    sheet = pcie_gen2_ctle()
    rf = RewardFunction(sheet, RewardConfig())
    r, info = rf(_result({n: -5.0 for n in sheet.names}))
    assert r >= rf.cfg.invalid_penalty * 3
    assert info["shaped"] >= -1.0 - 1e-9


def test_reward_rises_as_margins_improve():
    sheet = pcie_gen2_ctle()
    rf = RewardFunction(sheet, RewardConfig())
    bad, _ = rf(_result({n: -0.8 for n in sheet.names}))
    ok, _ = rf(_result({n: -0.1 for n in sheet.names}))
    assert ok > bad


def test_success_dominates_any_failure():
    sheet = pcie_gen2_ctle()
    rf = RewardFunction(sheet, RewardConfig())
    fail, _ = rf(_result({n: -0.001 for n in sheet.names}))
    win, _ = rf(_result({n: 0.001 for n in sheet.names}, all_met=True))
    assert win > fail + 5.0


def test_invalid_penalty_scales_with_severity():
    sheet = pcie_gen2_ctle()
    rf = RewardFunction(sheet, RewardConfig())
    r, info = rf(_result({}, valid=False))
    assert info["invalid"] is True
    assert r < rf.cfg.invalid_penalty


def test_extra_margin_saturates():
    """Over-designing must not pay indefinitely."""
    sheet = pcie_gen2_ctle()
    rf = RewardFunction(sheet, RewardConfig())
    a, _ = rf(_result({n: 0.2 for n in sheet.names}, all_met=True))
    b, _ = rf(_result({n: 5.0 for n in sheet.names}, all_met=True))
    assert b == pytest.approx(a, abs=1e-9)


def test_operating_jitter_moves_the_evaluation_context_too():
    """Telling the agent the data rate changed while scoring against the old
    channel would be training on a contradiction."""
    from nebula.env import EnvConfig, EqualizerDesignEnv

    env = EqualizerDesignEnv(config=EnvConfig(randomize_specs=True), seed=0)
    seen = set()
    for s in range(6):
        env.reset(seed=s)
        op = env.sheet.operating
        assert env.ctx.operating.data_rate == op.data_rate
        assert env.ctx.channel.length_in == pytest.approx(op.channel_length_in)
        seen.add(round(op.data_rate, 3))
    assert len(seen) > 1                       # it really is varying
    env.close()


def test_observation_carries_the_operating_point():
    """Without this the task is partially observed: a policy cannot tell a
    5 Gb/s sheet from an 8 Gb/s one."""
    from nebula.env import EnvConfig, EqualizerDesignEnv

    env = EqualizerDesignEnv(config=EnvConfig(randomize_specs=True), seed=0)
    obs = {}
    for s in range(8):
        o, _ = env.reset(seed=s)
        obs[round(env.sheet.operating.data_rate, 3)] = o[-4:-1].copy()
    env.close()
    assert len(obs) > 1
    vals = list(obs.values())
    assert any(not np.allclose(vals[0], v) for v in vals[1:])


def test_observation_exposes_setpoint_error_and_margin():
    from nebula.env import EnvConfig, EqualizerDesignEnv

    sheet = pcie_gen2_ctle()
    env = EqualizerDesignEnv(
        sheet=sheet, backend="surrogate",
        config=EnvConfig(max_steps=2, sample_setpoints=True,
                         setpoint_tol=0.05),
        seed=0)
    try:
        obs, _ = env.reset(seed=17)
        nominal = env.result.nominal_metrics.as_dict()
        start = (env.obs_dim - 3 - 3 - len(env.sheet) - SETPOINT_OBS_DIM)
        block = obs[start:start + SETPOINT_OBS_DIM]
        expected = env.sheet.setpoint_observation(nominal)
        assert block == pytest.approx(expected, abs=1e-6)
        for i, name in enumerate(("peaking_db", "fpeak")):
            s = env.sheet[name]
            assert block[2 * i] == pytest.approx(
                min(s.setpoint_error(nominal[name]) / s.tol, 4.0), abs=1e-6)
            assert block[2 * i + 1] == pytest.approx(
                max(-2.0, min(2.0, s.setpoint_margin(nominal[name]))), abs=1e-6)
    finally:
        env.close()


def test_curriculum_narrows_jitter_and_setpoints_then_widens():
    from nebula.env import EnvConfig, EqualizerDesignEnv

    base = pcie_gen2_ctle()
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=base.operating)
    env = EqualizerDesignEnv(
        sheet=base, ctx=ctx, backend="surrogate",
        config=EnvConfig(randomize_specs=True, curriculum=True,
                         curriculum_start_scale=0.25, max_steps=2),
        seed=0)
    try:
        assert env.stats()["curriculum_scale"] == pytest.approx(0.25)
        env.set_curriculum_scale(0.0)
        env.reset(seed=3)
        assert env.sheet.operating.data_rate == pytest.approx(
            base.operating.data_rate)
        assert env.sheet.operating.channel_length_in == pytest.approx(
            base.operating.channel_length_in)
        assert env.sheet["power"].hi == pytest.approx(base["power"].hi)
        centre = base.sample_setpoints(np.random.default_rng(0),
                                       tol=env.cfg.setpoint_tol, spread=0.0)
        assert env.sheet["peaking_db"].setpoint == pytest.approx(
            centre["peaking_db"].setpoint)
        assert env.sheet["fpeak"].setpoint == pytest.approx(
            centre["fpeak"].setpoint)

        env.set_curriculum_scale(1.0)
        rates = set()
        for seed in range(8):
            env.reset(seed=seed)
            rates.add(round(env.sheet.operating.data_rate, 6))
        assert len(rates) > 1
        assert env.stats()["curriculum_scale"] == pytest.approx(1.0)
    finally:
        env.close()


def test_episode_failure_logging_classifies_range_and_setpoint():
    from nebula.env import EnvConfig, EqualizerDesignEnv
    from nebula.sim.evaluator import EvalResult

    sheet = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 7.5, "fpeak": 1.875e9}, rel_tol=0.05)
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    env = EqualizerDesignEnv(
        sheet=sheet, ctx=ctx, backend="surrogate",
        config=EnvConfig(max_steps=1, randomize_specs=False,
                         sample_setpoints=False, escalate=False),
        seed=0)
    try:
        good = {"peaking_db": 7.5, "fpeak": 1.875e9, "hd3_db": -40.0,
                "noise_rms": 0.8e-3, "power": 9e-3, "area": 1e-8,
                "eye_h": 0.55, "eye_v": 0.15}
        off_target = dict(good, peaking_db=9.0)
        env.result = EvalResult(
            worst=Metrics(**off_target), nominal=Metrics(**off_target),
            margins=sheet.margins(off_target),
            tracking=sheet.setpoint_errors(off_target),
            setpoints_ok=False, all_met=False)
        reasons = env._record_episode_failure()
        assert "setpoint_peaking_db" in reasons
        assert "range_peaking_db" not in reasons
        assert env.stats()["episode_failure_setpoint_only"] == 1.0

        bad_power = dict(good, power=30e-3)
        env.result = EvalResult(
            worst=Metrics(**bad_power), nominal=Metrics(**bad_power),
            margins=sheet.margins(bad_power),
            tracking=sheet.setpoint_errors(bad_power),
            setpoints_ok=True, all_met=False)
        reasons = env._record_episode_failure()
        assert "range_power" in reasons
        assert env.stats()["episode_failure_range_power"] == 1.0
        assert env.stats()["episode_failure_total"] == 2.0
    finally:
        env.close()


def test_escalation_follows_successful_episodes(monkeypatch):
    from nebula.env import EnvConfig, EqualizerDesignEnv
    from nebula.sim.evaluator import EvalResult

    sheet = pcie_gen2_ctle()
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    env = EqualizerDesignEnv(
        sheet=sheet, ctx=ctx, backend="surrogate",
        config=EnvConfig(max_steps=1, randomize_specs=False,
                         sample_setpoints=False, successes_to_escalate=1),
        seed=0)
    try:
        m = Metrics(peaking_db=7.5, fpeak=1.875e9, hd3_db=-40.0,
                    noise_rms=0.8e-3, power=9e-3, area=1e-8,
                    eye_h=0.55, eye_v=0.15, valid=True)
        def perfect(design, *args, **kwargs):
            return EvalResult(worst=m, nominal=m,
                              margins={n: 0.5 for n in sheet.names},
                              all_met=True, setpoints_ok=True)
        monkeypatch.setattr(env.evaluator, "evaluate", perfect)
        env.reset(seed=0)
        assert env.evaluator.stage == "nominal"
        _, _, terminated, _, info = env.step(env.action_space.sample() * 0)
        assert terminated
        assert info["escalated_to"] == "fast"
        assert env.evaluator.stage == "fast"
    finally:
        env.close()


def test_randomised_operating_points_keep_the_hybrid_backend():
    from nebula.env import EnvConfig, EqualizerDesignEnv

    env = EqualizerDesignEnv(
        config=EnvConfig(randomize_specs=True, max_steps=2),
        backend="hybrid", seed=0, backend_kwargs={"spice_every": 100})
    env.reset(seed=0)
    be = env.evaluator.raw_backend
    be.calibration.add["peaking_db"] = -1.25
    rate0 = env.sheet.operating.data_rate
    env.reset(seed=1)
    assert env.sheet.operating.data_rate != rate0
    assert env.evaluator.raw_backend is be
    assert be.ctx is env.ctx
    assert be.surrogate.ctx is env.ctx
    assert be.sheet is env.sheet
    assert be.calibration.add["peaking_db"] == -1.25
    env.close()


def test_hybrid_env_wires_anchor_controls():
    from nebula.env import EnvConfig, EqualizerDesignEnv

    env = EqualizerDesignEnv(
        config=EnvConfig(max_steps=2, spice_every=777, anchor_margin=-0.4),
        backend="hybrid", seed=0)
    try:
        be = env.evaluator.raw_backend
        assert be.spice_every == 777
        assert be.anchor_margin == pytest.approx(-0.4)
        env.reset(seed=0)
        assert be.sheet is env.sheet
    finally:
        env.close()
