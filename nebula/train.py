"""Training entry point (Stable-Baselines3).

Algorithm choice
----------------
SAC.  The action space is continuous and the expensive part is the environment,
so sample efficiency dominates wall-clock: SAC's off-policy replay reuses every
simulation many times, while PPO throws each rollout away after a few epochs.
Automatic entropy tuning also matters here -- the right amount of exploration
changes a lot between "still finding a valid bias point" and "polishing the
last 0.5 dB of peaking", and hand-scheduling that is thankless.

PPO is available (``--algo ppo``) as a comparison, and because it parallelises
across environments more gracefully if you have many cores and a fast backend.

Network
-------
``net_arch=[256, 256]`` with ReLU for both actor and critics.  Note that SAC's
policy already squashes its output through tanh -- adding another tanh layer
would flatten the gradient and is a common mistake when porting a hand-written
implementation.

Observation normalisation
-------------------------
Deliberately no ``VecNormalize``.  The observation is normalised by
construction: sizing lives in unit space, metrics are divided by their spec
scales, margins are already dimensionless.  Running statistics on top of that
adds a moving target during the first few thousand steps, and makes replay
seeding from a scripted expert inconsistent with the live policy.
"""

from __future__ import annotations

import json
import math
import signal
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .analytic import analytic_design
from .env import EnvConfig, EqualizerDesignEnv
from .pdk import ESCALATION
from .sim.base import EvalContext
from .specs import SpecSheet, pcie_gen2_ctle


@dataclass
class TrainConfig:
    algo: str = "sac"
    total_timesteps: int = 200_000
    n_envs: int = 4
    seed: int = 0
    backend: str = "surrogate"
    pdk: str = "generic130"
    learning_rate: float = 3e-4
    buffer_size: int = 400_000
    batch_size: int = 256
    gamma: float = 0.98
    tau: float = 0.005
    learning_starts: int = 2_000
    train_freq: int = 1
    gradient_steps: int = 1
    net_arch: list[int] = field(default_factory=lambda: [256, 256])
    seed_episodes: int = 60  #: scripted expert episodes pushed into replay
    outdir: str = "runs/sac"
    save_every: int = 25_000
    log_every: int = 5_000
    #: Continue from an existing model (.zip or a run directory).  With this
    #: set, ``total_timesteps`` means *additional* steps, not total steps.
    resume: str | None = None
    #: Explicit replay buffer .pkl.  By default the buffer next to the resumed
    #: model (``replay_buffer.pkl``) is loaded automatically.
    replay_buffer: str | None = None
    load_replay_buffer: bool = True
    save_replay_buffer: bool = True
    #: Early stopping.  ``stop_success_rate`` is a fraction in (0, 1]; values
    #: in (1, 100] are accepted as percentages.  0 or None disables it.
    stop_success_rate: float | None = 0.99
    stop_window: int = 100
    stop_min_episodes: int | None = None  #: None means ``stop_window``
    stop_min_steps: int = 0
    stop_plateau_steps: int = 50_000  #: 0 disables plateau stopping
    stop_plateau_min_delta: float = 0.01
    #: Steps over which the curriculum (when ``env.curriculum`` is on) widens
    #: jitter and setpoint spread from ``env.curriculum_start_scale`` to 1.0.
    curriculum_warmup_steps: int = 100_000
    env: EnvConfig = field(default_factory=EnvConfig)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["env"] = asdict(self.env)
        return d


def curriculum_scale_at(start_scale: float, elapsed: int, warmup_steps: int) -> float:
    """Linear curriculum scale: start_scale -> 1.0 over ``warmup_steps``."""
    start = max(0.0, min(1.0, float(start_scale)))
    warmup = max(0, int(warmup_steps))
    if warmup <= 0:
        return 1.0
    frac = max(0.0, min(1.0, int(elapsed) / warmup))
    return start + (1.0 - start) * frac


@dataclass(frozen=True)
class StopDecision:
    reason: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, **self.details}


class StopTracker:
    """Rolling success-rate monitor behind target and plateau stopping.

    Kept independent of Stable-Baselines3 so the stopping rules can be tested
    directly.  Episodes are counted from this training invocation only (a
    resumed stage starts with a fresh window).  A scope increase -- corner
    escalation or the curriculum reaching full difficulty -- clears the
    rolling window and restarts the plateau baseline; a fresh ``min_episodes``
    window is required at the new scope before target or plateau stopping can
    fire again.
    """

    def __init__(self, *, target_success_rate: float | None = 0.99,
                 window: int = 100, min_episodes: int | None = None,
                 min_steps: int = 0, plateau_steps: int = 50_000,
                 plateau_min_delta: float = 0.01):
        self.window = max(1, int(window))
        self.min_episodes = (self.window if min_episodes is None
                             else max(1, int(min_episodes)))
        self.min_steps = max(0, int(min_steps))
        self.plateau_steps = max(0, int(plateau_steps))
        self.plateau_min_delta = max(0.0, float(plateau_min_delta))
        if target_success_rate is None:
            self.target_success_rate = None
        else:
            rate = float(target_success_rate)
            if not math.isfinite(rate):
                raise ValueError("stop_success_rate must be finite")
            if rate > 1.0:
                rate /= 100.0
            if rate <= 0.0:
                self.target_success_rate = None
            elif rate > 1.0:
                raise ValueError(
                    "stop_success_rate must be a fraction in (0, 1] or a "
                    f"percentage in (0, 100], got {target_success_rate!r}")
            else:
                self.target_success_rate = rate
        self._window: deque[float] = deque(maxlen=self.window)
        self._start_timestep: int | None = None
        self.completed_episodes = 0
        self._episodes_since_scope = 0
        self.best_success_rate: float | None = None
        self._last_improvement_step: int | None = None
        self.scope_changes = 0
        self.scope_change_events: list[dict[str, Any]] = []
        self._scope_transition: dict[str, Any] | None = None

    def start(self, timestep: int) -> None:
        self._start_timestep = int(timestep)
        self._window.clear()
        self.completed_episodes = 0
        self._episodes_since_scope = 0
        self.best_success_rate = None
        self._last_improvement_step = None
        self.scope_changes = 0
        self.scope_change_events = []
        self._scope_transition = None

    @property
    def rolling_success_rate(self) -> float | None:
        if not self._window:
            return None
        return float(sum(self._window) / len(self._window))

    @property
    def episodes_since_scope_change(self) -> int:
        return self._episodes_since_scope

    @property
    def in_scope_transition(self) -> bool:
        return self._scope_transition is not None

    @property
    def scope_transition(self) -> dict[str, Any] | None:
        if self._scope_transition is None:
            return None
        return {
            "reason": self._scope_transition["reason"],
            "detail": dict(self._scope_transition.get("detail") or {}),
        }

    def set_scope_transition(self, active: bool, timestep: int = 0, *,
                             reason: str = "curriculum_warmup",
                             detail: Any = None) -> None:
        """Suppress stopping while scope is actively widening.

        Entering transition is idempotent.  Leaving it after having been
        active performs one scope reset (reason ``curriculum_complete``).
        """
        if active:
            if self._scope_transition is None:
                self._scope_transition = {
                    "reason": str(reason),
                    "detail": dict(detail) if isinstance(detail, dict)
                    else ({} if detail is None else {"detail": detail}),
                }
            return
        was_active = self._scope_transition is not None
        self._scope_transition = None
        if was_active:
            self.note_scope_change(timestep, "curriculum_complete", detail)

    def note_scope_change(self, timestep: int, reason: str,
                          detail: Any = None) -> None:
        """Record a difficulty/scope increase and restart the stop windows."""
        self._window.clear()
        self.best_success_rate = None
        self._last_improvement_step = None
        self._episodes_since_scope = 0
        self.scope_changes += 1
        self.scope_change_events.append({
            "timestep": int(timestep),
            "reason": str(reason),
            "detail": detail if detail is not None else {},
        })

    def record_episode(self, success: bool, timestep: int) -> None:
        self._window.append(1.0 if success else 0.0)
        self.completed_episodes += 1
        self._episodes_since_scope += 1
        if self._episodes_since_scope < self.min_episodes:
            return
        rate = self.rolling_success_rate
        assert rate is not None
        if (self.best_success_rate is None
                or rate >= self.best_success_rate + self.plateau_min_delta - 1e-12):
            self.best_success_rate = rate
            self._last_improvement_step = int(timestep)

    def details(self, timestep: int,
                start_timestep: int | None = None) -> dict[str, Any]:
        """Snapshot of the stopping state, shared by stop reasons/summary."""
        if self._start_timestep is None:
            self._start_timestep = 0
        timestep = int(timestep)
        base = (self._start_timestep if start_timestep is None
                else int(start_timestep))
        return {
            "timestep": timestep,
            "stage_timesteps": timestep - base,
            "rolling_success_rate": self.rolling_success_rate,
            "best_rolling_success_rate": self.best_success_rate,
            "completed_episodes": self.completed_episodes,
            "episodes_since_scope_change": self._episodes_since_scope,
            "window": len(self._window),
            "target_success_rate": self.target_success_rate,
            "plateau_steps": self.plateau_steps,
            "steps_since_improvement": (
                None if self._last_improvement_step is None
                else timestep - self._last_improvement_step),
            "scope_changes": self.scope_changes,
            "scope_change_events": [dict(e) for e in self.scope_change_events],
            "scope_transition": self.scope_transition,
        }

    def check(self, timestep: int) -> StopDecision | None:
        if self._start_timestep is None:
            self._start_timestep = 0
        if self._scope_transition is not None:
            return None
        timestep = int(timestep)
        stage_steps = timestep - self._start_timestep
        rate = self.rolling_success_rate
        if (rate is None
                or self._episodes_since_scope < self.min_episodes
                or stage_steps < self.min_steps):
            return None
        details = self.details(timestep, start_timestep=self._start_timestep)
        if (self.target_success_rate is not None
                and rate >= self.target_success_rate):
            return StopDecision("target_success_rate", details)
        if (self.plateau_steps > 0
                and self._last_improvement_step is not None
                and timestep - self._last_improvement_step >= self.plateau_steps):
            return StopDecision("plateau", details)
        return None


def _resolve_resume_paths(resume: str | Path) -> tuple[Path, Path]:
    p = Path(resume).expanduser()
    if p.is_dir():
        model_path = p / "model.zip"
    elif p.suffix == ".zip":
        model_path = p
    elif (p.parent / f"{p.name}.zip").is_file():
        model_path = p.parent / f"{p.name}.zip"
    else:
        model_path = p
    if not model_path.is_file():
        raise FileNotFoundError(f"resume model not found: {model_path}")
    return model_path, model_path.parent / "replay_buffer.pkl"


def _previous_best(model_path: Path) -> dict[str, Any] | None:
    candidates = [model_path.parent / "best_design.json"]
    if model_path.parent.name == "checkpoints":
        candidates.append(model_path.parent.parent / "best_design.json")
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("design"):
            return data
    return None


def _load_replay_buffer(model, path: Path, cfg: TrainConfig) -> None:
    model.load_replay_buffer(str(path))
    rb = getattr(model, "replay_buffer", None)
    if rb is None:
        raise ValueError(f"replay buffer at {path} could not be loaded")
    saved_envs = int(getattr(rb, "n_envs", 0))
    if saved_envs != cfg.n_envs:
        raise ValueError(
            f"replay buffer at {path} was saved with n_envs={saved_envs}, "
            f"but this run uses n_envs={cfg.n_envs}; replay buffers are "
            "shaped by n_envs and must be resumed with the same value")
    if tuple(rb.obs_shape) != tuple(model.observation_space.shape):
        raise ValueError(
            f"replay buffer observation shape {tuple(rb.obs_shape)} does not "
            f"match the model's {tuple(model.observation_space.shape)}")
    if int(rb.action_dim) != int(model.action_space.shape[0]):
        raise ValueError(
            f"replay buffer action dimension {rb.action_dim} does not match "
            f"the model's {model.action_space.shape[0]}")
    expected_capacity = max(cfg.buffer_size // cfg.n_envs, 1)
    if int(rb.buffer_size) != expected_capacity:
        raise ValueError(
            f"replay buffer capacity {rb.buffer_size} does not match "
            f"buffer_size={cfg.buffer_size} with n_envs={cfg.n_envs} "
            f"(expected {expected_capacity}); resume with the same buffer size")


# --------------------------------------------------------------------------- #
def build_env(sheet: SpecSheet, ctx: EvalContext, cfg: TrainConfig,
              seed: int = 0) -> EqualizerDesignEnv:
    return EqualizerDesignEnv(sheet=sheet, ctx=ctx, backend=cfg.backend,
                              config=cfg.env, seed=seed)


def make_vec_env(sheet: SpecSheet, ctx: EvalContext, cfg: TrainConfig):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def factory(rank: int):
        def _init():
            return Monitor(build_env(sheet, ctx, cfg, seed=cfg.seed + rank))
        return _init

    fns = [factory(i) for i in range(cfg.n_envs)]
    # The surrogate backend is pure numpy and microsecond-fast: process
    # boundaries would cost more than they save.  SPICE backends release the
    # GIL in a subprocess anyway, but separate processes keep their own
    # simulator working directories, so use SubprocVecEnv there.
    if cfg.n_envs == 1 or cfg.backend == "surrogate":
        return DummyVecEnv(fns)
    return SubprocVecEnv(fns, start_method="spawn")


# --------------------------------------------------------------------------- #
def seed_replay_buffer(model, sheet: SpecSheet, ctx: EvalContext,
                       cfg: TrainConfig, n_episodes: int = 60) -> int:
    """Push scripted expert transitions into the replay buffer.

    The 'expert' walks in unit space from a random start toward the analytic
    design, with noise.  It is not a good policy -- it ignores the specs
    entirely -- but it demonstrates the *geometry* of the problem: which
    direction in sizing space leads to a valid bias point.  That is enough to
    get SAC past the cold-start phase where almost every random design is
    invalid and the critic sees nothing but the invalid penalty.

    Transitions are collected from ``cfg.n_envs`` independent environments
    stepped in lockstep, because SB3's replay buffer is shaped
    ``(capacity, n_envs, dim)`` and expects each ``add`` to carry one
    transition per environment.  Duplicating a single env's transition across
    the leading axis would fit the shape but fill the buffer with correlated
    copies.
    """
    n_env = max(1, cfg.n_envs)
    envs = [build_env(sheet, ctx, cfg, seed=cfg.seed + 1000 + i) for i in range(n_env)]
    space = envs[0].space
    target_u = np.asarray(space.to_unit(analytic_design(sheet, ctx)))
    rng = np.random.default_rng(cfg.seed + 7)
    added = 0

    def expert_action(env) -> np.ndarray:
        cur = np.asarray(space.to_unit(env.design))
        direction = target_u - cur
        norm = float(np.abs(direction).max())
        if norm > 1e-6:
            direction = direction / max(norm, env.cfg.action_rate)
        return np.clip(direction + rng.normal(0, 0.35, size=cur.shape), -1.0, 1.0)

    obs = np.stack([e.reset()[0] for e in envs]).astype(np.float32)
    for _ in range(n_episodes):
        for _ in range(envs[0].cfg.max_steps):
            actions = np.stack([expert_action(e) for e in envs]).astype(np.float32)
            results = [e.step(a) for e, a in zip(envs, actions, strict=True)]

            next_obs = np.stack([r[0] for r in results]).astype(np.float32)
            rewards = np.asarray([r[1] for r in results], dtype=np.float32)
            dones = np.asarray([r[2] for r in results], dtype=bool)
            infos = []
            for r in results:
                info = dict(r[4])
                info["TimeLimit.truncated"] = bool(r[3]) and not bool(r[2])
                infos.append(info)

            model.replay_buffer.add(obs, next_obs, actions, rewards, dones, infos)
            added += n_env

            obs = next_obs
            for i, r in enumerate(results):
                if r[2] or r[3]:  # auto-reset, as a VecEnv would
                    obs[i] = envs[i].reset()[0]
            if all(r[2] or r[3] for r in results):
                break

    for e in envs:
        e.close()
    return added


# --------------------------------------------------------------------------- #
def _make_callbacks(cfg: TrainConfig, outdir: Path,
                    initial_best: dict[str, Any] | None = None):
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

    class DesignLogger(BaseCallback):
        """Streams environment-level statistics into the SB3 logger."""

        def __init__(self, log_every: int, outdir: Path,
                     initial_best: dict[str, Any] | None = None):
            super().__init__()
            self.log_every = max(0, int(log_every))
            self.outdir = outdir
            self.best_score = -np.inf
            self.best_design: dict | None = None
            self.best_metrics: dict | None = None
            self.best_timestep = 0
            self.stage_history: list[dict[str, Any]] = []
            # Last successful per-worker ``stats()`` snapshot, used for the
            # summary if training is interrupted mid-step (when querying the
            # workers again could desync the vec-env pipe).
            self.last_env_stats: list[dict[str, Any]] = []
            if initial_best:
                self.best_score = float(initial_best.get("score", -np.inf))
                self.best_design = initial_best.get("design")
                self.best_metrics = initial_best.get("metrics")
                self.best_timestep = int(initial_best.get("timestep", 0))
            self._next_log: int | None = None
            self.t0 = time.time()

        def _write_best(self) -> None:
            if not self.best_design:
                return
            (self.outdir / "best_design.json").write_text(
                json.dumps({"design": self.best_design,
                            "metrics": self.best_metrics,
                            "score": self.best_score,
                            "timestep": int(self.best_timestep)}, indent=2),
                encoding="utf-8")

        def flush(self) -> None:
            self._write_best()

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                mm = info.get("min_margin")
                if mm is None:
                    continue
                score = (10.0 if info.get("is_success") else 0.0) + mm
                if score > self.best_score:
                    self.best_score = score
                    self.best_design = info.get("design")
                    self.best_metrics = info.get("metrics")
                    self.best_timestep = int(self.num_timesteps)

            if self.log_every > 0:
                if self._next_log is None:
                    self._next_log = (
                        (self.num_timesteps // self.log_every) + 1
                    ) * self.log_every
                if self.num_timesteps >= self._next_log:
                    envs = self.training_env
                    stats: dict[str, Any] = {}
                    try:
                        all_stats = envs.env_method("stats")
                    except Exception:
                        all_stats = []
                    if all_stats:
                        self.last_env_stats = [
                            dict(s) for s in all_stats if isinstance(s, dict)]
                        stats = dict(all_stats[0])
                        stats.pop("corner_stage", None)
                        stats.pop("corner_stage_index", None)
                        # Each worker has its own hybrid calibration and corner
                        # stage: sum anchor counters across workers, average
                        # calibration metrics, and log every worker's stage.
                        for k in list(stats):
                            if k.startswith("hybrid_"):
                                stats[k] = sum(
                                    float(s.get(k, 0.0)) for s in all_stats)
                            elif k.startswith("calibration_"):
                                vals = [float(s[k]) for s in all_stats
                                        if isinstance(s.get(k), (int, float))
                                        and math.isfinite(float(s[k]))]
                                if vals:
                                    stats[k] = sum(vals) / len(vals)
                        failure_keys = {
                            k for s in all_stats for k in s
                            if k.startswith("episode_failure_")}
                        for k in failure_keys:
                            stats[k] = sum(
                                float(s.get(k, 0.0)) for s in all_stats)
                        stage_indices = [
                            int(s.get("corner_stage_index", 0))
                            for s in all_stats
                        ]
                        stage_names = [
                            str(s.get("corner_stage")
                                or (ESCALATION[idx]
                                    if 0 <= idx < len(ESCALATION) else ""))
                            for s, idx in zip(all_stats, stage_indices,
                                              strict=False)
                        ]
                        for i, idx in enumerate(stage_indices):
                            stats[f"corner_stage_{i}"] = float(idx)
                        if stage_indices:
                            stats["corner_stage_max"] = float(max(stage_indices))
                            stats["corner_stage_min"] = float(min(stage_indices))
                        self.stage_history.append({
                            "timestep": int(self.num_timesteps),
                            "indices": stage_indices,
                            "stages": stage_names,
                        })
                    for k, v in stats.items():
                        if isinstance(v, (int, float)):
                            self.logger.record(f"design/{k}", v)
                    self.logger.record("design/best_score", self.best_score)
                    self.logger.record("design/wall_clock_s",
                                       time.time() - self.t0)
                    self._write_best()
                    while self._next_log <= self.num_timesteps:
                        self._next_log += self.log_every
            return True

    class CurriculumCallback(BaseCallback):
        """Widen jitter/setpoint spread from the start scale to full."""

        def __init__(self):
            super().__init__()
            self._start = 0
            self._last_scale: float | None = None
            self._start_scale = float(np.clip(
                cfg.env.curriculum_start_scale, 0.0, 1.0))

        def _apply(self, *, force: bool = False) -> None:
            elapsed = max(0, int(self.num_timesteps) - self._start)
            scale = curriculum_scale_at(
                self._start_scale, elapsed, cfg.curriculum_warmup_steps)
            if (force or self._last_scale is None
                    or abs(scale - self._last_scale) >= 0.02
                    or (scale >= 1.0 and self._last_scale < 1.0)):
                self.training_env.env_method("set_curriculum_scale", scale)
                self._last_scale = scale

        def _on_training_start(self) -> None:
            self._start = int(self.model.num_timesteps)
            self._last_scale = None
            self._apply(force=True)

        def _on_step(self) -> bool:
            self._apply()
            return True

    class StopOnCriteria(BaseCallback):
        """Stop training on target success rate or a rolling-rate plateau."""

        def __init__(self):
            super().__init__()
            self.tracker = StopTracker(
                target_success_rate=cfg.stop_success_rate,
                window=cfg.stop_window,
                min_episodes=cfg.stop_min_episodes,
                min_steps=cfg.stop_min_steps,
                plateau_steps=cfg.stop_plateau_steps,
                plateau_min_delta=cfg.stop_plateau_min_delta,
            )
            self.decision: StopDecision | None = None
            self._initial_stage = (
                ESCALATION.index(cfg.env.corner_stage)
                if cfg.env.corner_stage in ESCALATION else 0)
            self._stages = [self._initial_stage] * max(1, int(cfg.n_envs))
            self._curriculum_start = 0
            self._curriculum_start_scale = float(np.clip(
                cfg.env.curriculum_start_scale, 0.0, 1.0))
            self._curriculum_transition = bool(
                cfg.env.curriculum and cfg.curriculum_warmup_steps > 0
                and self._curriculum_start_scale < 1.0)
            self._curriculum_completed = False

        @property
        def worker_stage_indices(self) -> list[int]:
            return list(self._stages)

        @property
        def worker_stages(self) -> list[str]:
            return [
                ESCALATION[idx] if 0 <= idx < len(ESCALATION) else "nominal"
                for idx in self._stages
            ]

        def _on_training_start(self) -> None:
            self._curriculum_start = int(self.model.num_timesteps)
            self.tracker.start(self._curriculum_start)
            self._stages = [self._initial_stage] * max(1, int(cfg.n_envs))
            self._curriculum_completed = False
            if self._curriculum_transition:
                self.tracker.set_scope_transition(
                    True, timestep=self._curriculum_start,
                    reason="curriculum_warmup",
                    detail={
                        "scope": "curriculum",
                        "start_scale": self._curriculum_start_scale,
                        "warmup_steps": int(cfg.curriculum_warmup_steps),
                    })

        def _on_step(self) -> bool:
            dones = self.locals.get("dones")
            infos = self.locals.get("infos", [])
            timestep = int(self.num_timesteps)
            # Record ended episodes before any scope reset: the episode that
            # triggered an escalation belonged to the old, easier scope.
            if dones is not None:
                for done, info in zip(dones, infos, strict=False):
                    if done:
                        self.tracker.record_episode(
                            bool(info.get("is_success", False)), timestep)
            changes: list[dict[str, Any]] = []
            for i, info in enumerate(infos):
                stage = info.get("stage")
                if stage is None:
                    continue
                if i >= len(self._stages):
                    self._stages.extend(
                        [self._initial_stage] * (i + 1 - len(self._stages)))
                try:
                    idx = ESCALATION.index(stage)
                except ValueError:
                    continue
                prev = self._stages[i]
                if idx > prev:
                    changes.append(
                        {"worker": i, "old": ESCALATION[prev], "new": stage})
                    self._stages[i] = idx
                elif idx < prev:
                    self._stages[i] = idx
            if changes:
                self.tracker.note_scope_change(
                    timestep, "corner_escalation", {"workers": changes})
            if (self._curriculum_transition
                    and not self._curriculum_completed):
                elapsed = max(0, timestep - self._curriculum_start)
                scale = curriculum_scale_at(
                    self._curriculum_start_scale, elapsed,
                    cfg.curriculum_warmup_steps)
                if scale >= 1.0:
                    self._curriculum_completed = True
                    self.tracker.set_scope_transition(
                        False, timestep,
                        detail={
                            "scope": "curriculum",
                            "scale": 1.0,
                            "start_timestep": self._curriculum_start,
                        })
            decision = self.tracker.check(timestep)
            if decision is not None:
                self.decision = decision
                print(f"[nebula] early stop ({decision.reason}) at timestep "
                      f"{decision.details['timestep']}: rolling success rate "
                      f"{decision.details['rolling_success_rate']:.3f}")
                return False
            return True

    design_logger = DesignLogger(cfg.log_every, outdir, initial_best)
    stop_cb = StopOnCriteria()
    cbs = []
    if cfg.env.curriculum:
        cbs.append(CurriculumCallback())
    cbs.append(design_logger)
    if cfg.save_every > 0:
        cbs.append(CheckpointCallback(save_freq=max(cfg.save_every // cfg.n_envs, 1),
                                      save_path=str(outdir / "checkpoints"),
                                      name_prefix=cfg.algo))
    cbs.append(stop_cb)
    return cbs, design_logger, stop_cb


# --------------------------------------------------------------------------- #
@contextmanager
def _sigterm_as_interrupt():
    """Translate SIGTERM into KeyboardInterrupt so the save path runs.

    Only installed in the main thread; the previous handler is restored even
    if training raises for another reason.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)

    def _raise_interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def train(cfg: TrainConfig | None = None, sheet: SpecSheet | None = None,
          ctx: EvalContext | None = None):
    """Train an agent and return ``(model, outdir)``."""
    cfg = cfg or TrainConfig()
    sheet = sheet or pcie_gen2_ctle()
    if ctx is None:
        from .pdk import get_pdk

        ctx = EvalContext(pdk=get_pdk(cfg.pdk), operating=sheet.operating)

    try:
        import torch.nn as nn
        from stable_baselines3 import PPO, SAC
        from stable_baselines3.common.logger import configure
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "training needs stable-baselines3 and torch:\n"
            "    pip install stable-baselines3[extra] torch"
        ) from exc

    algo = cfg.algo.lower()
    if algo not in ("sac", "ppo"):
        raise ValueError(f"unknown algo {cfg.algo!r}; use 'sac' or 'ppo'")
    if cfg.replay_buffer and not cfg.resume:
        raise ValueError("replay_buffer requires resume")
    if algo != "sac" and cfg.replay_buffer:
        raise ValueError("replay buffers are only supported for SAC")

    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2),
                                        encoding="utf-8")
    (outdir / "specs.json").write_text(json.dumps(sheet.to_dict(), indent=2),
                                       encoding="utf-8")

    venv = make_vec_env(sheet, ctx, cfg)
    policy_kwargs = dict(net_arch=list(cfg.net_arch), activation_fn=nn.ReLU)
    resume_model_path: Path | None = None
    loaded_buffer_path: Path | None = None
    previous_best: dict[str, Any] | None = None
    model = None
    try:
        if cfg.resume:
            resume_model_path, auto_buffer = _resolve_resume_paths(cfg.resume)
            previous_best = _previous_best(resume_model_path)
            Algo = SAC if algo == "sac" else PPO
            model = Algo.load(str(resume_model_path), env=venv, device="auto")
            print(f"[nebula] resumed from {resume_model_path} at "
                  f"{int(model.num_timesteps)} timesteps")
            if algo == "sac":
                if cfg.load_replay_buffer:
                    if cfg.replay_buffer:
                        buffer_path = Path(cfg.replay_buffer).expanduser()
                        if not buffer_path.is_file():
                            raise FileNotFoundError(
                                f"replay buffer not found: {buffer_path}")
                    elif auto_buffer.is_file():
                        buffer_path = auto_buffer
                    else:
                        buffer_path = None
                    if buffer_path is None:
                        print(f"[nebula] warning: no replay buffer found for "
                              f"{resume_model_path} -- resuming with an empty one")
                    else:
                        _load_replay_buffer(model, buffer_path, cfg)
                        loaded_buffer_path = buffer_path
                        n_transitions = (model.replay_buffer.size()
                                         * cfg.n_envs)
                        print(f"[nebula] loaded replay buffer from {buffer_path} "
                              f"({n_transitions} transitions)")
                else:
                    print("[nebula] replay buffer loading disabled")
        elif algo == "sac":
            model = SAC(
                "MlpPolicy", venv, learning_rate=cfg.learning_rate,
                buffer_size=cfg.buffer_size, batch_size=cfg.batch_size,
                gamma=cfg.gamma, tau=cfg.tau, learning_starts=cfg.learning_starts,
                train_freq=cfg.train_freq, gradient_steps=cfg.gradient_steps,
                ent_coef="auto", policy_kwargs=policy_kwargs, seed=cfg.seed,
                verbose=1, device="auto",
            )
            if cfg.seed_episodes > 0:
                n = seed_replay_buffer(model, sheet, ctx, cfg, cfg.seed_episodes)
                print(f"[nebula] seeded replay buffer with {n} expert transitions")
        else:
            model = PPO(
                "MlpPolicy", venv, learning_rate=cfg.learning_rate,
                gamma=cfg.gamma, n_steps=512, batch_size=cfg.batch_size,
                n_epochs=10, gae_lambda=0.95, clip_range=0.2, ent_coef=0.002,
                policy_kwargs=policy_kwargs, seed=cfg.seed, verbose=1,
                device="auto",
            )

        # tensorboard is an optional dependency; asking the logger for a format it
        # cannot build aborts the run before a single step.
        formats = ["stdout", "csv"]
        try:
            import tensorboard  # noqa: F401

            formats.append("tensorboard")
        except ImportError:
            print("[nebula] tensorboard not installed -- logging to stdout and CSV only")
        model.set_logger(configure(str(outdir / "logs"), formats))
        callbacks, design_logger, stop_cb = _make_callbacks(
            cfg, outdir, previous_best)
        start_timesteps = int(model.num_timesteps)
        interrupted = False
        with _sigterm_as_interrupt():
            try:
                model.learn(total_timesteps=cfg.total_timesteps,
                            callback=callbacks, progress_bar=False,
                            reset_num_timesteps=cfg.resume is None)
            except KeyboardInterrupt:
                interrupted = True
        end_timesteps = int(model.num_timesteps)
        design_logger.flush()

        if interrupted:
            stop_info = {
                "reason": "interrupted",
                **stop_cb.tracker.details(
                    end_timesteps, start_timestep=start_timesteps),
            }
        elif stop_cb.decision is not None:
            stop_info = stop_cb.decision.to_dict()
        else:
            stop_info = {
                "reason": "max_timesteps",
                **stop_cb.tracker.details(
                    end_timesteps, start_timestep=start_timesteps),
            }
        model.save(str(outdir / "model"))
        replay_saved: Path | None = None
        if (cfg.save_replay_buffer and algo == "sac"
                and getattr(model, "replay_buffer", None) is not None):
            replay_saved = outdir / "replay_buffer.pkl"
            model.save_replay_buffer(str(replay_saved))
            n_transitions = model.replay_buffer.size() * cfg.n_envs
            print(f"[nebula] saved replay buffer to {replay_saved} "
                  f"({n_transitions} transitions)")
        failure_totals: dict[str, int] = {}
        final_stages: list[str] = []
        final_stage_indices: list[int] = []
        if interrupted:
            # A KeyboardInterrupt during SubprocVecEnv.step_wait can leave the
            # worker pipes mid-exchange; querying env_method() here would read
            # a stale step payload.  Use the last complete snapshot and the
            # stages already tracked from per-step infos instead.
            all_stats = list(design_logger.last_env_stats)
        else:
            try:
                all_stats = venv.env_method("stats")
            except Exception:
                all_stats = []
        for env_stats in all_stats:
            if not isinstance(env_stats, dict):
                continue
            if "corner_stage" in env_stats:
                final_stages.append(str(env_stats["corner_stage"]))
                final_stage_indices.append(
                    int(env_stats.get("corner_stage_index", 0)))
            for k, v in env_stats.items():
                if (k.startswith("episode_failure_")
                        and isinstance(v, (int, float))):
                    key = k.removeprefix("episode_failure_")
                    failure_totals[key] = (
                        failure_totals.get(key, 0) + int(v))
        if interrupted or not final_stages:
            final_stages = stop_cb.worker_stages
            final_stage_indices = stop_cb.worker_stage_indices
        summary = {
            "resumed_from": (str(resume_model_path) if resume_model_path
                             else None),
            "replay_buffer_loaded": (str(loaded_buffer_path)
                                     if loaded_buffer_path else None),
            "replay_buffer_saved": str(replay_saved) if replay_saved else None,
            "start_timesteps": start_timesteps,
            "end_timesteps": end_timesteps,
            "requested_stage_steps": cfg.total_timesteps,
            "executed_stage_steps": end_timesteps - start_timesteps,
            "stop_reason": stop_info.get("reason"),
            "stop": stop_info,
            "rolling_success_rate": stop_cb.tracker.rolling_success_rate,
            "best_rolling_success_rate": stop_cb.tracker.best_success_rate,
            "completed_episodes": stop_cb.tracker.completed_episodes,
            "episodes_since_scope_change":
                stop_cb.tracker.episodes_since_scope_change,
            "scope_changes": stop_cb.tracker.scope_changes,
            "scope_change_events": [
                dict(e) for e in stop_cb.tracker.scope_change_events
            ],
            "scope_transition": stop_cb.tracker.scope_transition,
            "corner_stages": final_stages,
            "corner_stage_indices": final_stage_indices,
            "corner_stage_history": design_logger.stage_history,
            "episode_failures": failure_totals,
        }
        (outdir / "training_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        if interrupted:
            print(f"[nebula] interrupted at timestep {end_timesteps}; "
                  f"saved artifacts -> {outdir}")
        else:
            print(f"[nebula] training complete -> {outdir} "
                  f"(stop reason: {stop_info.get('reason')})")
    finally:
        venv.close()
    if interrupted:
        raise KeyboardInterrupt
    return model, outdir


# --------------------------------------------------------------------------- #
def run_policy(model_path: str | Path, sheet: SpecSheet, ctx: EvalContext,
               backend: str = "surrogate", n_starts: int = 32,
               max_steps: int = 40, algo: str = "sac", seed: int = 0,
               rollout_stage: str = "fast",
               env_config: EnvConfig | None = None) -> dict[str, Any]:
    """Roll the trained policy from several random starts, keep the best design.

    Multiple starts matter: the policy is a local search operator, so the
    quality of the result depends on where it begins.  32 restarts of 40 steps
    is ~1300 surrogate evaluations -- under a second.

    Candidates are *ranked* over the screening corner set (``rollout_stage``)
    even when the policy was trained at nominal.  Training at nominal is a cost
    decision; selecting at nominal is a mistake, because the design that wins
    on the nominal corner is routinely the one that clips at low VDD and high
    temperature.  Ranking over the screening set costs 4x per evaluation and
    changes which design you ship.
    """
    from stable_baselines3 import PPO, SAC

    Algo = SAC if algo.lower() == "sac" else PPO
    model = Algo.load(str(model_path), device="auto")

    cfg = env_config or EnvConfig(max_steps=max_steps, corner_stage=rollout_stage,
                                  escalate=False)
    env = EqualizerDesignEnv(sheet=sheet, ctx=ctx, backend=backend,
                             config=cfg, seed=seed)
    t0 = time.time()
    for i in range(n_starts):
        obs, _ = env.reset(seed=seed + i)
        for _ in range(cfg.max_steps):
            action, _ = model.predict(obs, deterministic=(i % 2 == 0))
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

    out = {
        "design": env.best_design,
        "metrics": env.best_result.worst.as_dict() if env.best_result else {},
        "margins": env.best_result.margins if env.best_result else {},
        "all_met": bool(env.best_result.all_met) if env.best_result else False,
        "score": env.best_score,
        "wall_clock_s": time.time() - t0,
        "stats": env.stats(),
    }
    env.close()
    return out
