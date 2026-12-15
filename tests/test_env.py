import numpy as np
import pytest

from nebula.env import EnvConfig, EqualizerDesignEnv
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
