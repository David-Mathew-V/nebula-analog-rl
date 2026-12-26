"""The Gymnasium environment.

State (observation)
-------------------
=========================  =====  =============================================
block                      size   contents
=========================  =====  =============================================
sizing                     10     current design in unit space, ``[-1, 1]``
measurements               10     normalised metrics from the last evaluation
spec margins               8      normalised, signed, clipped to ``[-2, 2]``
setpoint tracking          4      (error, margin) for ``peaking_db`` / ``fpeak``
spec targets (goal)        8      normalised per-spec targets
operating context          3      Nyquist, channel loss, channel length
progress                   3      best margin so far, step fraction, valid flag
=========================  =====  =============================================

The 8-spec target block is separate from the range margins because only
``peaking_db`` and ``fpeak`` carry setpoints.  The tracking block exposes
their nominal-corner relative error and signed margin directly, so the policy
does not have to infer a 1-5% target from the much wider range margins.  The
goal block uses the same per-metric normalisation as the measurement block:
the policy can compare its current metrics against the requested targets
directly, and every input is O(1).

The spec-target block is what makes the policy *goal conditioned*: it can be
trained on randomised spec sheets and then asked for a design against a sheet
it has never seen, which is the "framework that takes target specs as input"
deliverable.  Without it the policy memorises one operating point.

Action
------
``Box(-1, 1, (10,))``.  In the default ``delta`` mode the action is a step in
unit space, so the agent learns a *search operator* rather than a lookup.  SAC
already squashes its policy output through tanh, so the action is in range by
construction.

Termination
-----------
Episodes end the moment every spec passes at the current corner stage.  With
the per-step penalty in the reward this is what pushes the agent toward the
"lowest design time" objective.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .analytic import analytic_design
from .gymcompat import Box, Env
from .metrics import Metrics
from .params import Design, DesignSpace
from .reward import RewardConfig, RewardFunction
from .sim.base import EvalContext, make_backend
from .sim.cache import ResultCache
from .sim.evaluator import DesignEvaluator, EvalResult
from .specs import TRACKED_SPECS, SpecSheet, pcie_gen2_ctle

#: Fixed observation block widths.
SETPOINT_OBS_DIM = 2 * len(TRACKED_SPECS)


@dataclass
class EnvConfig:
    max_steps: int = 40
    action_mode: str = "delta"  #: "delta" or "absolute"
    action_rate: float = 0.15
    warm_start_prob: float = 0.35  #: fraction of episodes seeded analytically
    best_start_prob: float = 0.15  #: fraction seeded from the best design so far
    randomize_specs: bool = False
    #: Draw a fresh target for ``peaking_db``/``fpeak`` on every episode.  On
    #: by default: the whole point of the change is that the policy learns to
    #: hit an *arbitrary* target inside the range, not the range midpoint.
    sample_setpoints: bool = True
    setpoint_tol: float = 0.05
    #: Hybrid backend: attempt a SPICE anchor every N valid surrogate evals.
    spice_every: int = 1000
    #: Hybrid backend: anchor only when the corrected surrogate's worst
    #: normalised range margin is at least this value.  Values <= -1
    #: effectively disable the quality gate.
    anchor_margin: float = -0.15
    corner_stage: str = "nominal"
    escalate: bool = True
    successes_to_escalate: int = 8
    #: When on, jitter and setpoint spread start at ``curriculum_start_scale``
    #: and are widened toward their configured ranges by the training loop.
    #: Kept off by default so direct EnvConfig users see the full ranges.
    curriculum: bool = False
    curriculum_start_scale: float = 0.35
    reward: RewardConfig = field(default_factory=RewardConfig)
    #: Ranges used when ``randomize_specs`` is on, as multipliers of the sheet.
    spec_jitter: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "power": (0.7, 1.4),
        "noise_rms": (0.8, 1.3),
        "eye_v": (0.8, 1.3),
    })
    #: Ranges for the *use case*, not the spec bounds.  Jittering only the
    #: three above leaves every sheet the same design problem -- measured, the
    #: refiner returned an identical +0.123 on all of them.  Data rate and
    #: channel length are what actually move the problem, and the policy can
    #: see them through ``SpecSheet.context_vector``.
    operating_jitter: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        "data_rate": (0.8, 1.8),
        "channel_length_in": (0.65, 1.55),
    })


class EqualizerDesignEnv(Env):
    """Size a CTLE + 1-tap DFE to a spec sheet."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, sheet: SpecSheet | None = None,
                 ctx: EvalContext | None = None,
                 backend: str = "surrogate",
                 config: EnvConfig | None = None,
                 cache: ResultCache | None = None,
                 seed: int | None = None,
                 backend_kwargs: dict[str, Any] | None = None):
        self.base_sheet = sheet or pcie_gen2_ctle()
        self.sheet = self.base_sheet
        self.ctx = ctx or EvalContext(operating=self.base_sheet.operating)
        self.cfg = config or EnvConfig()
        self.space: DesignSpace = self.ctx.space  # type: ignore[assignment]

        self._backend_name = backend
        self._backend_kwargs = dict(backend_kwargs or {})
        if self._backend_name.lower() == "hybrid":
            self._backend_kwargs.setdefault("spice_every", self.cfg.spice_every)
            self._backend_kwargs.setdefault("anchor_margin", self.cfg.anchor_margin)
        self._backend = make_backend(backend, self.ctx, **self._backend_kwargs)
        self.evaluator = DesignEvaluator(
            self._backend, self.sheet, self.ctx,
            stage=self.cfg.corner_stage,
            cache=cache if cache is not None else ResultCache(),
            successes_to_escalate=self.cfg.successes_to_escalate,
        )
        self.reward_fn = RewardFunction(self.sheet, self.cfg.reward)

        n_p = len(self.space)
        n_s = len(self.sheet)
        self.obs_dim = (n_p + 10 + n_s + SETPOINT_OBS_DIM + n_s + 3 + 3)
        self.action_space = Box(-1.0, 1.0, (n_p,), dtype=np.float32)
        self.observation_space = Box(-np.inf, np.inf, (self.obs_dim,), dtype=np.float32)

        self.rng = np.random.default_rng(seed)
        if hasattr(self.action_space, "seed"):
            self.action_space.seed(seed)

        # episode state
        self.design: Design = self.space.default()
        self.result: EvalResult | None = None
        self.t = 0
        self._phi = -1.0
        self._best_margin = -1.0

        # cross-episode state
        self.best_design: Design | None = None
        self.best_score: float = -np.inf
        self.best_result: EvalResult | None = None
        self.episode_count = 0
        self.total_steps = 0
        self.success_count = 0
        self.episode_failures: Counter[str] = Counter()
        self.curriculum_scale = (
            float(np.clip(self.cfg.curriculum_start_scale, 0.0, 1.0))
            if self.cfg.curriculum else 1.0)
        self._warm_cache: Design | None = None
        self._warm_cache_key: tuple | None = None

    # ------------------------------------------------------------------ #
    # curriculum
    # ------------------------------------------------------------------ #
    def _difficulty_scale(self) -> float:
        return float(self.curriculum_scale) if self.cfg.curriculum else 1.0

    def set_curriculum_scale(self, scale: float) -> None:
        """Set jitter/setpoint spread in [0, 1]; called by the trainer."""
        self.curriculum_scale = float(np.clip(scale, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # spec randomisation
    # ------------------------------------------------------------------ #
    def _sample_sheet(self) -> SpecSheet:
        sheet = self.base_sheet
        scale = self._difficulty_scale()
        if self.cfg.randomize_specs:
            overrides: dict[str, float] = {}
            for name, (lo, hi) in self.cfg.spec_jitter.items():
                try:
                    s = self.base_sheet[name]
                except KeyError:
                    continue
                base = s.hi if s.hi != float("inf") else s.lo
                jlo = 1.0 + scale * (lo - 1.0)
                jhi = 1.0 + scale * (hi - 1.0)
                overrides[name] = float(base * self.rng.uniform(jlo, jhi))
            sheet = self.base_sheet.rescaled(**overrides)
            if self.cfg.operating_jitter:
                from dataclasses import replace as _replace
                op_kw = {}
                for k, (lo, hi) in self.cfg.operating_jitter.items():
                    jlo = 1.0 + scale * (lo - 1.0)
                    jhi = 1.0 + scale * (hi - 1.0)
                    op_kw[k] = (getattr(self.base_sheet.operating, k)
                                * self.rng.uniform(jlo, jhi))
                sheet = SpecSheet(list(sheet),
                                  _replace(self.base_sheet.operating, **op_kw),
                                  sheet.name)
        # A sheet that already carries setpoints (CLI ``--target-*`` or a spec
        # file) pins the target across episodes -- inference must optimise the
        # target it will be signed off against, not a fresh draw.  Training on
        # the default sheet has no setpoints and gets a new draw per episode.
        pinned = any(s.setpoint is not None for s in sheet)
        if self.cfg.sample_setpoints and not pinned:
            sheet = sheet.sample_setpoints(self.rng, tol=self.cfg.setpoint_tol,
                                           spread=scale)
        return sheet

    # ------------------------------------------------------------------ #
    # observation
    # ------------------------------------------------------------------ #
    def _obs(self) -> np.ndarray:
        m: Metrics = self.result.worst if self.result else Metrics.invalid("unevaluated")
        margins = self.result.margins if self.result else {}
        nominal = (self.result.nominal_metrics.as_dict()
                   if self.result else None)
        parts: list[float] = []
        parts.extend(self.space.to_unit(self.design))
        parts.extend(m.obs_vector())
        parts.extend(float(np.clip(margins.get(s.name, -1.0), -2.0, 2.0))
                     for s in self.sheet)
        parts.extend(self.sheet.setpoint_observation(nominal))
        parts.extend(self.sheet.goal_vector())
        parts.extend(self.sheet.context_vector(self.ctx.channel))
        parts.append(float(np.clip(self._best_margin, -2.0, 2.0)))
        parts.append(self.t / max(self.cfg.max_steps, 1))
        parts.append(1.0 if m.valid else 0.0)
        return np.asarray(parts, dtype=np.float32)

    # ------------------------------------------------------------------ #
    # start-state distribution
    # ------------------------------------------------------------------ #
    def _initial_design(self) -> Design:
        u = self.rng.random()
        if u < self.cfg.best_start_prob and self.best_design is not None:
            # Localised restart around the incumbent: refines good designs
            # without collapsing exploration onto a single point.
            return self.space.sample(self.rng, around=self.best_design, spread=0.15)
        if u < self.cfg.best_start_prob + self.cfg.warm_start_prob:
            # The analytic first cut depends on the episode setpoint, so the
            # cache is keyed on it; reusing one mid-point design across
            # episodes would seed every episode at the wrong target.
            key = (
                tuple(sorted((s.name, s.setpoint) for s in self.sheet
                             if s.setpoint is not None)),
                tuple((s.name, s.lo, s.hi) for s in self.sheet),
                tuple(sorted(
                    (k, float(v))
                    for k, v in self.sheet.operating.to_dict().items())),
            )
            if self._warm_cache is None or self._warm_cache_key != key:
                self._warm_cache = analytic_design(self.sheet, self.ctx)
                self._warm_cache_key = key
            return self.space.sample(self.rng, around=self._warm_cache, spread=0.20)
        return self.space.sample(self.rng)

    def _retarget(self, sheet: SpecSheet) -> None:
        """Point the evaluator at a new sheet, updating the context in place
        if the *operating point* moved.

        ``EvalContext`` derives the channel response, FFT grids and pulse
        spectrum from the operating point once, in ``__post_init__``.  Jitter
        the data rate without updating it and the agent is told the rate
        changed while every design is still scored against the old channel --
        training on a contradiction.  The backend itself is kept alive so
        hybrid calibration, anchor counters and the cache survive across
        episodes.
        """
        self.evaluator.set_sheet(sheet)
        op = sheet.operating
        if op == self.ctx.operating:
            return
        from dataclasses import replace as _replace
        self.ctx = _replace(self.ctx, operating=op, _analyzer=None, space=self.space,
                            channel=type(self.ctx.channel)(
                                length_in=op.channel_length_in))
        self.evaluator.update_context(self.ctx)

    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.sheet = self._sample_sheet()
        self._retarget(self.sheet)
        self.reward_fn = RewardFunction(self.sheet, self.cfg.reward)

        if options and "design" in options:
            self.design = self.space.clip(options["design"])
        else:
            self.design = self._initial_design()

        self.t = 0
        self.result = self.evaluator.evaluate(self.design, escalate=False)
        self._phi = self.reward_fn.potential(self.result.margins,
                                             self.result.tracking)
        self._best_margin = self.result.min_margin
        self.episode_count += 1
        self._track_best()
        return self._obs(), self._info()

    # ------------------------------------------------------------------ #
    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        self.design = self.space.apply_action(
            self.design, action, mode=self.cfg.action_mode, rate=self.cfg.action_rate)

        self.result = self.evaluator.evaluate(self.design, escalate=self.cfg.escalate)
        self.t += 1
        self.total_steps += 1

        reward, rinfo = self.reward_fn(self.result, self._phi)
        self._phi = rinfo.get("phi", self._phi)
        self._best_margin = max(self._best_margin, self.result.min_margin)
        self._track_best()

        terminated = bool(self.result.all_met)
        truncated = bool(self.t >= self.cfg.max_steps)
        if terminated:
            self.success_count += 1

        escalated_to: str | None = None
        failure_reasons: list[str] = []
        if terminated or truncated:
            if self.cfg.escalate and self.evaluator.record_episode(terminated):
                escalated_to = self.evaluator.stage
            if not terminated:
                failure_reasons = self._record_episode_failure()

        info = self._info()
        info.update(rinfo)
        info["is_success"] = terminated
        info["episode_failure_reasons"] = failure_reasons
        info["escalated_to"] = escalated_to
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ #
    def _record_episode_failure(self) -> list[str]:
        """Classify a failed episode's final evaluation for logging.

        Counts invalid designs separately; otherwise each failing range spec
        and each missed setpoint is counted independently (an episode can
        fail both).  ``setpoint_only`` records the cases where the range was
        met but the tracking requirement was not.
        """
        self.episode_failures["total"] += 1
        res = self.result
        if res is None:
            self.episode_failures["other"] += 1
            return ["other"]
        if not res.valid:
            self.episode_failures["invalid"] += 1
            return ["invalid"]
        reasons: list[str] = []
        range_failed = [s.name for s in self.sheet
                        if res.margins.get(s.name, -1.0) < 0.0]
        nominal = res.nominal_metrics.as_dict()
        setpoint_failed = [s.name for s in self.sheet
                           if s.setpoint is not None
                           and not s.setpoint_met(nominal.get(s.name, float("nan")))]
        for name in range_failed:
            key = f"range_{name}"
            self.episode_failures[key] += 1
            reasons.append(key)
        for name in setpoint_failed:
            key = f"setpoint_{name}"
            self.episode_failures[key] += 1
            reasons.append(key)
        if setpoint_failed and not range_failed:
            self.episode_failures["setpoint_only"] += 1
        if not reasons:
            self.episode_failures["other"] += 1
            reasons.append("other")
        return reasons

    # ------------------------------------------------------------------ #
    def _track_best(self) -> None:
        if self.result is None or not self.result.valid:
            return
        # Rank by (all specs met, then worst margin and setpoint error): a
        # passing design always beats a failing one, and among passing designs
        # more margin / a tighter setpoint wins.
        score = (10.0 if self.result.all_met else 0.0) + self.result.quality
        if score > self.best_score:
            self.best_score = score
            self.best_design = dict(self.design)
            self.best_result = self.result

    def _info(self) -> dict[str, Any]:
        m = self.result.worst if self.result else Metrics.invalid("unevaluated")
        return {
            "design": dict(self.design),
            "metrics": m.as_dict(),
            "margins": dict(self.result.margins) if self.result else {},
            "valid": m.valid,
            "fail_reason": m.fail_reason,
            "stage": self.evaluator.stage,
            "min_margin": self.result.min_margin if self.result else -1.0,
            "failures": self.result.failures if self.result else [],
            "setpoints": {s.name: s.setpoint for s in self.sheet
                          if s.setpoint is not None},
            "tracking": dict(self.result.tracking) if self.result else {},
            "setpoint_ok": self.result.setpoints_ok if self.result else False,
            "setpoint_tier": (self.result.setpoint_tier
                              if self.result else None),
            "nominal_metrics": (self.result.nominal_metrics.as_dict()
                                if self.result else {}),
        }

    # ------------------------------------------------------------------ #
    def render(self):  # pragma: no cover - display only
        if self.result is None:
            return "environment not reset"
        lines = [f"step {self.t}/{self.cfg.max_steps}  stage={self.evaluator.stage}",
                 self.space.table(self.design), "",
                 self.sheet.table(self.result.worst.as_dict())]
        if not self.result.valid:
            lines.append(f"INVALID: {self.result.worst.fail_reason}")
        return "\n".join(lines)

    def close(self):
        self.evaluator.close()

    # ------------------------------------------------------------------ #
    def score_fn(self) -> Callable[[Design], float]:
        """Scalar objective for the non-RL optimisers (higher is better)."""
        def score(design: Design) -> float:
            res = self.evaluator.evaluate(design, escalate=False)
            if not res.valid:
                return -5.0 - float(res.worst.extra.get("severity", 1.0))
            if res.all_met:
                return 10.0 + self.reward_fn.slack(res.margins)
            return self.reward_fn.potential(res.margins, res.tracking)
        return score

    def stats(self) -> dict[str, Any]:
        s = self.evaluator.stats()
        s.update({"episodes": self.episode_count, "steps": self.total_steps,
                  "successes": self.success_count,
                  "success_rate": self.success_count / max(self.episode_count, 1),
                  "curriculum_scale": self._difficulty_scale(),
                  "corner_stage": self.evaluator.stage,
                  "corner_stage_index": self.evaluator.stage_index})
        s.update({f"episode_failure_{k}": float(v)
                  for k, v in self.episode_failures.items()})
        backend = getattr(self.evaluator, "raw_backend", self.evaluator.backend)
        backend_stats = getattr(backend, "stats", None)
        if callable(backend_stats):
            s.update(backend_stats())
        return s


def make_env(sheet: SpecSheet | None = None, backend: str = "surrogate",
             ctx: EvalContext | None = None, seed: int | None = None,
             **cfg_kwargs: Any) -> EqualizerDesignEnv:
    """Convenience constructor used by the CLI and by the SB3 vec-env factory."""
    cfg = EnvConfig(**{k: v for k, v in cfg_kwargs.items()
                       if k in EnvConfig.__dataclass_fields__})
    return EqualizerDesignEnv(sheet=sheet, ctx=ctx, backend=backend,
                              config=cfg, seed=seed)
