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
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .analytic import analytic_design
from .env import EnvConfig, EqualizerDesignEnv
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
    env: EnvConfig = field(default_factory=EnvConfig)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["env"] = asdict(self.env)
        return d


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
def _make_callbacks(cfg: TrainConfig, outdir: Path):
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

    class DesignLogger(BaseCallback):
        """Streams environment-level statistics into the SB3 logger."""

        def __init__(self, log_every: int):
            super().__init__()
            self.log_every = log_every
            self.best_score = -np.inf
            self.best_design: dict | None = None
            self.best_metrics: dict | None = None
            self.t0 = time.time()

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

            if self.num_timesteps % self.log_every == 0:
                envs = self.training_env
                stats: dict[str, Any] = {}
                try:
                    stats = envs.env_method("stats")[0]
                except Exception:
                    pass
                for k, v in stats.items():
                    if isinstance(v, (int, float)):
                        self.logger.record(f"design/{k}", v)
                self.logger.record("design/best_score", self.best_score)
                self.logger.record("design/wall_clock_s", time.time() - self.t0)
                if self.best_design:
                    (outdir / "best_design.json").write_text(
                        json.dumps({"design": self.best_design,
                                    "metrics": self.best_metrics,
                                    "score": self.best_score,
                                    "timestep": int(self.num_timesteps)}, indent=2),
                        encoding="utf-8")
            return True

    cbs = [DesignLogger(cfg.log_every)]
    if cfg.save_every > 0:
        cbs.append(CheckpointCallback(save_freq=max(cfg.save_every // cfg.n_envs, 1),
                                      save_path=str(outdir / "checkpoints"),
                                      name_prefix=cfg.algo))
    return cbs


# --------------------------------------------------------------------------- #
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

    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2),
                                        encoding="utf-8")
    (outdir / "specs.json").write_text(json.dumps(sheet.to_dict(), indent=2),
                                       encoding="utf-8")

    venv = make_vec_env(sheet, ctx, cfg)
    policy_kwargs = dict(net_arch=list(cfg.net_arch), activation_fn=nn.ReLU)

    if cfg.algo.lower() == "sac":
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
    elif cfg.algo.lower() == "ppo":
        model = PPO(
            "MlpPolicy", venv, learning_rate=cfg.learning_rate,
            gamma=cfg.gamma, n_steps=512, batch_size=cfg.batch_size,
            n_epochs=10, gae_lambda=0.95, clip_range=0.2, ent_coef=0.002,
            policy_kwargs=policy_kwargs, seed=cfg.seed, verbose=1, device="auto",
        )
    else:
        raise ValueError(f"unknown algo {cfg.algo!r}; use 'sac' or 'ppo'")

    # tensorboard is an optional dependency; asking the logger for a format it
    # cannot build aborts the run before a single step.
    formats = ["stdout", "csv"]
    try:
        import tensorboard  # noqa: F401

        formats.append("tensorboard")
    except ImportError:
        print("[nebula] tensorboard not installed -- logging to stdout and CSV only")
    model.set_logger(configure(str(outdir / "logs"), formats))
    model.learn(total_timesteps=cfg.total_timesteps,
                callback=_make_callbacks(cfg, outdir), progress_bar=False)
    model.save(str(outdir / "model"))
    venv.close()
    print(f"[nebula] training complete -> {outdir}")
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
