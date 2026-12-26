"""Staged training, replay-buffer carry-over and early-stopping rules."""

import csv
import json

import pytest

from nebula.cli import build_parser
from nebula.env import EnvConfig
from nebula.train import (
    StopTracker,
    TrainConfig,
    curriculum_scale_at,
    train,
)


def _cfg(outdir, **kwargs):
    env = EnvConfig(max_steps=2, warm_start_prob=0.0, best_start_prob=0.0,
                    randomize_specs=False, sample_setpoints=False)
    data = dict(
        algo="sac", total_timesteps=20, n_envs=2, seed=0,
        backend="surrogate", pdk="generic130", buffer_size=100,
        batch_size=8, learning_starts=1_000, net_arch=[8, 8],
        seed_episodes=0, outdir=str(outdir), save_every=0, log_every=5,
        stop_success_rate=0, stop_plateau_steps=0, env=env,
    )
    data.update(kwargs)
    return TrainConfig(**data)


def test_resume_carries_model_replay_buffer_and_previous_best(tmp_path):
    out0 = tmp_path / "stage0"
    model0, _ = train(_cfg(out0))
    assert int(model0.num_timesteps) == 20
    assert model0.replay_buffer.size() * 2 == 20
    buffer0 = out0 / "replay_buffer.pkl"
    assert buffer0.is_file()
    assert (out0 / "best_design.json").is_file()

    summary0 = json.loads((out0 / "training_summary.json").read_text())
    assert summary0["stop_reason"] == "max_timesteps"
    assert summary0["start_timesteps"] == 0
    assert summary0["end_timesteps"] == 20
    assert summary0["episode_failures"]["total"] > 0
    rows = list(csv.DictReader((out0 / "logs" / "progress.csv").open()))
    assert any(row.get("design/steps") for row in rows)
    assert "design/episode_failure_total" in rows[0]

    out1 = tmp_path / "stage1"
    # Resuming from a directory resolves model.zip and its replay_buffer.pkl.
    model1, _ = train(_cfg(out1, total_timesteps=10, resume=str(out0)))
    assert int(model1.num_timesteps) == 30
    assert model1.replay_buffer.size() * 2 == 30
    assert (out1 / "replay_buffer.pkl").is_file()
    assert (out1 / "best_design.json").is_file()

    summary1 = json.loads((out1 / "training_summary.json").read_text())
    assert summary1["start_timesteps"] == 20
    assert summary1["end_timesteps"] == 30
    assert summary1["executed_stage_steps"] == 10
    assert summary1["replay_buffer_loaded"] == str(buffer0)
    assert summary1["replay_buffer_saved"] == str(out1 / "replay_buffer.pkl")

    bad = _cfg(tmp_path / "bad", total_timesteps=2, n_envs=4,
               resume=str(out0 / "model.zip"))
    with pytest.raises(ValueError, match="n_envs"):
        train(bad)


def test_default_target_success_rate_is_99_percent():
    assert TrainConfig().stop_success_rate == pytest.approx(0.99)
    args = build_parser().parse_args(["train"])
    assert args.stop_success_rate == pytest.approx(0.99)
    assert args.stop_plateau_steps == 50_000
    assert args.resume is None
    assert args.curriculum is False
    assert args.curriculum_start_scale == pytest.approx(0.35)
    assert args.curriculum_warmup_steps == 100_000


def test_curriculum_scale_schedule():
    assert curriculum_scale_at(0.35, 0, 100) == pytest.approx(0.35)
    assert curriculum_scale_at(0.35, 50, 100) == pytest.approx(0.675)
    assert curriculum_scale_at(0.35, 100, 100) == pytest.approx(1.0)
    assert curriculum_scale_at(0.35, 500, 100) == pytest.approx(1.0)
    assert curriculum_scale_at(0.35, 0, 0) == pytest.approx(1.0)


def test_training_logs_curriculum_scale(tmp_path):
    env = EnvConfig(max_steps=2, warm_start_prob=0.0, best_start_prob=0.0,
                    randomize_specs=True, sample_setpoints=True,
                    curriculum=True, curriculum_start_scale=0.2)
    cfg = _cfg(tmp_path / "cur", total_timesteps=40, stop_success_rate=0,
               stop_plateau_steps=0, curriculum_warmup_steps=20, env=env)
    _, out = train(cfg)
    cfg_saved = json.loads((out / "config.json").read_text())
    assert cfg_saved["env"]["curriculum"] is True
    assert cfg_saved["curriculum_warmup_steps"] == 20
    rows = list(csv.DictReader((out / "logs" / "progress.csv").open()))
    scales = [float(r["design/curriculum_scale"])
              for r in rows if r.get("design/curriculum_scale")]
    assert scales and min(scales) < 0.6 and max(scales) == pytest.approx(1.0)


def test_stop_tracker_target_success_rate():
    tracker = StopTracker(target_success_rate=0.99, window=100,
                          plateau_steps=0)
    tracker.start(0)
    # 99 successes and one failure over the full window is exactly 99%.
    for i in range(99):
        tracker.record_episode(i != 0, i + 1)
    assert tracker.check(99) is None
    tracker.record_episode(True, 100)
    decision = tracker.check(100)
    assert decision is not None
    assert decision.reason == "target_success_rate"
    assert decision.details["rolling_success_rate"] == pytest.approx(0.99)

    below = StopTracker(target_success_rate=0.99, window=100,
                        plateau_steps=0)
    below.start(0)
    for i in range(100):
        below.record_episode(i >= 2, i + 1)  # 98 / 100
    assert below.check(100) is None

    # Percent input is accepted and normalised.
    assert StopTracker(target_success_rate=99).target_success_rate == \
        pytest.approx(0.99)


def test_stop_tracker_min_steps_and_window():
    tracker = StopTracker(target_success_rate=0.9, window=10, min_episodes=10,
                          min_steps=100, plateau_steps=0)
    tracker.start(0)
    for i in range(10):
        tracker.record_episode(True, i + 1)
    assert tracker.check(50) is None
    decision = tracker.check(100)
    assert decision is not None
    assert decision.reason == "target_success_rate"
    assert decision.details["stage_timesteps"] == 100

    # With window=5, the rolling rate only looks at the last 5 episodes.
    rolling = StopTracker(target_success_rate=0.8, window=5, min_episodes=5,
                          plateau_steps=0)
    rolling.start(0)
    for i in range(10):
        rolling.record_episode(i >= 6, i + 1)  # last five: one failure
    decision = rolling.check(10)
    assert decision is not None
    assert decision.details["window"] == 5
    assert decision.details["rolling_success_rate"] == pytest.approx(0.8)


def test_stop_tracker_plateau_and_improvement_reset():
    tracker = StopTracker(target_success_rate=0, window=10, min_episodes=10,
                          plateau_steps=100, plateau_min_delta=0.01)
    tracker.start(0)
    for i in range(10):
        tracker.record_episode(i < 5, i + 1)  # rate 0.5, best at t=10
    assert tracker.check(10) is None
    assert tracker.check(109) is None
    decision = tracker.check(110)
    assert decision is not None
    assert decision.reason == "plateau"
    assert decision.details["steps_since_improvement"] == 100

    improved = StopTracker(target_success_rate=0, window=10, min_episodes=10,
                           plateau_steps=100, plateau_min_delta=0.01)
    improved.start(0)
    for i in range(10):
        improved.record_episode(i >= 5, i + 1)  # 5 / 10 = 0.5
    assert improved.check(109) is None
    improved.record_episode(True, 50)  # 6 / 10 = 0.6 resets the timer
    assert improved.check(109) is None
    assert improved.check(149) is None
    decision = improved.check(150)
    assert decision is not None
    assert decision.reason == "plateau"


def test_plateau_can_be_disabled():
    tracker = StopTracker(target_success_rate=0, window=10, min_episodes=10,
                          plateau_steps=0)
    tracker.start(0)
    for i in range(10):
        tracker.record_episode(False, i + 1)
    assert tracker.check(1_000_000) is None
