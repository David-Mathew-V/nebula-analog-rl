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
    for i in range(2):
        assert f"design/corner_stage_{i}" in rows[0]
    assert "design/corner_stage_max" in rows[0]
    assert "design/corner_stage_min" in rows[0]
    assert "design/corner_stage_index" not in rows[0]
    assert summary0["corner_stages"] == ["nominal", "nominal"]
    assert summary0["corner_stage_indices"] == [0, 0]
    assert summary0["corner_stage_history"]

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
    assert args.spice_every == 1000
    assert args.anchor_margin == pytest.approx(-0.15)
    explicit = build_parser().parse_args(
        ["train", "--spice-every", "2000", "--anchor-margin", "-0.4"])
    assert explicit.spice_every == 2000
    assert explicit.anchor_margin == pytest.approx(-0.4)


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
    summary = json.loads((out / "training_summary.json").read_text())
    assert summary["scope_changes"] >= 1
    assert any(e["reason"] == "curriculum_complete"
               for e in summary["scope_change_events"])
    assert summary["stop"]["scope_changes"] == summary["scope_changes"]
    assert summary["scope_transition"] is None
    assert summary["corner_stages"] == ["nominal", "nominal"]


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


def test_stop_tracker_scope_reset_clears_window_and_requires_fresh_window():
    tracker = StopTracker(target_success_rate=0.9, window=10, min_episodes=10,
                          plateau_steps=0)
    tracker.start(0)
    for i in range(10):
        tracker.record_episode(True, i + 1)
    assert tracker.check(10).reason == "target_success_rate"

    tracker.note_scope_change(
        10, "corner_escalation",
        {"workers": [{"worker": 0, "old": "nominal", "new": "fast"}]})
    assert tracker.check(10) is None
    assert tracker.rolling_success_rate is None
    assert tracker.best_success_rate is None
    assert tracker.completed_episodes == 10
    assert tracker.episodes_since_scope_change == 0
    assert tracker.scope_changes == 1
    event = tracker.scope_change_events[-1]
    assert event["timestep"] == 10
    assert event["reason"] == "corner_escalation"
    assert event["detail"]["workers"][0]["new"] == "fast"

    for i in range(9):
        tracker.record_episode(True, 11 + i)
    assert tracker.check(20) is None  # only 9 fresh episodes at new scope
    tracker.record_episode(True, 21)
    decision = tracker.check(21)
    assert decision is not None
    assert decision.reason == "target_success_rate"
    assert decision.details["scope_changes"] == 1
    assert decision.details["completed_episodes"] == 20
    assert decision.details["episodes_since_scope_change"] == 10
    assert decision.details["scope_change_events"][-1]["reason"] == \
        "corner_escalation"


def test_stop_tracker_plateau_timer_restarts_after_scope_reset():
    tracker = StopTracker(target_success_rate=0, window=10, min_episodes=10,
                          plateau_steps=100, plateau_min_delta=0.01)
    tracker.start(0)
    for i in range(10):
        tracker.record_episode(True, i + 1)
    assert tracker.check(110).reason == "plateau"

    tracker.note_scope_change(110, "corner_escalation", {})
    assert tracker.check(210) is None  # old baseline and window are gone
    for i in range(10):
        tracker.record_episode(False, 111 + i)
    assert tracker.best_success_rate == 0.0
    assert tracker.check(219) is None
    decision = tracker.check(220)
    assert decision is not None
    assert decision.reason == "plateau"
    assert decision.details["steps_since_improvement"] == 100
    assert decision.details["episodes_since_scope_change"] == 10


def test_stop_tracker_curriculum_transition_suppresses_stopping():
    tracker = StopTracker(target_success_rate=0.99, window=10, min_episodes=10,
                          plateau_steps=100)
    tracker.start(0)
    tracker.set_scope_transition(
        True, timestep=0, reason="curriculum_warmup",
        detail={"warmup_steps": 100})
    assert tracker.in_scope_transition
    assert tracker.scope_transition["reason"] == "curriculum_warmup"
    for i in range(10):
        tracker.record_episode(True, i + 1)
    assert tracker.check(10) is None
    assert tracker.check(500) is None

    tracker.set_scope_transition(
        False, 100, detail={"scope": "curriculum", "scale": 1.0})
    assert not tracker.in_scope_transition
    assert tracker.scope_transition is None
    assert tracker.scope_changes == 1
    assert tracker.scope_change_events[-1]["reason"] == "curriculum_complete"
    assert tracker.scope_change_events[-1]["timestep"] == 100
    assert tracker.check(100) is None
    for i in range(10):
        tracker.record_episode(True, 101 + i)
    decision = tracker.check(110)
    assert decision is not None
    assert decision.reason == "target_success_rate"
    assert decision.details["scope_changes"] == 1
    # Leaving transition when it was never active is a no-op.
    tracker.start(0)
    tracker.set_scope_transition(False, 10)
    assert tracker.scope_changes == 0


def test_stop_callback_resets_on_corner_escalation(tmp_path):
    from types import SimpleNamespace

    from nebula.train import _make_callbacks

    out = tmp_path / "esc"
    cfg = _cfg(out, n_envs=2, stop_success_rate=0.5, stop_window=2,
               stop_min_episodes=2, stop_plateau_steps=0)
    _, _, stop_cb = _make_callbacks(cfg, out)
    stop_cb.model = SimpleNamespace(num_timesteps=0)
    stop_cb._on_training_start()

    # Two old-scope successes in the same step; one worker escalates. The
    # episode is counted before the reset, but the old-scope window is cleared
    # so target stopping cannot fire on the easier stage.
    stop_cb.num_timesteps = 10
    stop_cb.locals = {
        "dones": [True, True],
        "infos": [
            {"is_success": True, "stage": "fast"},
            {"is_success": True, "stage": "nominal"},
        ],
    }
    assert stop_cb._on_step() is True
    tracker = stop_cb.tracker
    assert tracker.completed_episodes == 2
    assert tracker.episodes_since_scope_change == 0
    assert tracker.scope_changes == 1
    assert tracker.rolling_success_rate is None
    assert tracker.scope_change_events[0]["reason"] == "corner_escalation"
    assert tracker.scope_change_events[0]["detail"]["workers"] == [
        {"worker": 0, "old": "nominal", "new": "fast"}]

    # Both workers escalating in one step counts as one scope change.
    stop_cb.num_timesteps = 14
    stop_cb.locals = {
        "dones": [False, False],
        "infos": [
            {"is_success": False, "stage": "mc"},
            {"is_success": False, "stage": "fast"},
        ],
    }
    assert stop_cb._on_step() is True
    assert tracker.scope_changes == 2
    assert len(tracker.scope_change_events[-1]["detail"]["workers"]) == 2


def test_stop_callback_curriculum_transition_conditions(tmp_path):
    from types import SimpleNamespace

    from nebula.train import _make_callbacks

    out = tmp_path / "cur-stop"
    env = EnvConfig(max_steps=2, warm_start_prob=0.0, best_start_prob=0.0,
                    randomize_specs=True, sample_setpoints=True,
                    curriculum=True, curriculum_start_scale=0.2)
    cfg = _cfg(out, n_envs=2, stop_success_rate=0.5, stop_window=2,
               stop_min_episodes=2, stop_plateau_steps=0,
               curriculum_warmup_steps=10, env=env)
    _, _, stop_cb = _make_callbacks(cfg, out)
    stop_cb.model = SimpleNamespace(num_timesteps=0)
    stop_cb._on_training_start()
    assert stop_cb.tracker.in_scope_transition

    stop_cb.num_timesteps = 5
    stop_cb.locals = {
        "dones": [True, True],
        "infos": [
            {"is_success": True, "stage": "nominal"},
            {"is_success": True, "stage": "nominal"},
        ],
    }
    assert stop_cb._on_step() is True  # target clamped while widening
    assert stop_cb.tracker.scope_changes == 0

    stop_cb.num_timesteps = 10
    stop_cb.locals = {
        "dones": [False, False],
        "infos": [
            {"is_success": False, "stage": "nominal"},
            {"is_success": False, "stage": "nominal"},
        ],
    }
    assert stop_cb._on_step() is True
    assert not stop_cb.tracker.in_scope_transition
    assert stop_cb.tracker.scope_changes == 1
    assert stop_cb.tracker.scope_change_events[-1]["reason"] == \
        "curriculum_complete"
    assert stop_cb._on_step() is True
    assert stop_cb.tracker.scope_changes == 1  # completion resets once

    # Reaching full difficulty from the start is not a widening transition.
    for start_scale, warmup in ((1.0, 10), (0.2, 0)):
        env_done = EnvConfig(max_steps=2, warm_start_prob=0.0,
                             best_start_prob=0.0, randomize_specs=True,
                             sample_setpoints=True, curriculum=True,
                             curriculum_start_scale=start_scale)
        cfg_done = _cfg(tmp_path / f"done-{start_scale}-{warmup}", n_envs=2,
                        stop_success_rate=0.5, stop_window=2,
                        stop_min_episodes=2, stop_plateau_steps=0,
                        curriculum_warmup_steps=warmup, env=env_done)
        _, _, done_cb = _make_callbacks(cfg_done, tmp_path / "done")
        done_cb.model = SimpleNamespace(num_timesteps=0)
        done_cb._on_training_start()
        assert not done_cb.tracker.in_scope_transition
        done_cb.num_timesteps = 1
        done_cb.locals = {
            "dones": [True, True],
            "infos": [
                {"is_success": True, "stage": "nominal"},
                {"is_success": True, "stage": "nominal"},
            ],
        }
        assert done_cb._on_step() is False
        assert done_cb.decision.reason == "target_success_rate"
        assert done_cb.tracker.scope_changes == 0


def test_training_interrupt_saves_artifacts_and_reraises(tmp_path, monkeypatch):
    import signal

    from stable_baselines3 import SAC

    out = tmp_path / "interrupted"
    handler_before = signal.getsignal(signal.SIGTERM)

    def interrupt(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(SAC, "learn", interrupt)
    with pytest.raises(KeyboardInterrupt):
        train(_cfg(out))
    assert signal.getsignal(signal.SIGTERM) == handler_before
    assert (out / "model.zip").is_file()
    assert (out / "replay_buffer.pkl").is_file()
    summary = json.loads((out / "training_summary.json").read_text())
    assert summary["stop_reason"] == "interrupted"
    assert summary["stop"]["reason"] == "interrupted"
    assert summary["stop"]["timestep"] == summary["end_timesteps"] == 0
    assert summary["stop"]["stage_timesteps"] == 0
    assert summary["scope_transition"] is None
    assert summary["corner_stages"] == ["nominal", "nominal"]
    assert summary["corner_stage_history"] == []
