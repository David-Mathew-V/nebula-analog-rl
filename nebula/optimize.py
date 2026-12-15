"""Non-RL baselines.

An RL framework for circuit sizing is only worth its complexity if it beats the
alternatives, so the alternatives ship in the box:

``analytic``   closed-form design from :mod:`nebula.analytic`, no search at all
``refined``    analytic design + greedy coordinate descent
``random``     uniform random search in unit space
``de``         differential evolution (self-contained, no scipy required)

All four optimise the same scalar objective the agent sees, count evaluations
the same way, and report through the same :class:`OptResult`, so the comparison
in ``nebula compare`` is apples to apples.

What to expect: on the nominal corner the analytic design usually lands close,
coordinate refinement closes most of the gap, and DE with a few thousand
evaluations is a strong opponent.  The RL policy's advantage is not a better
single answer -- it is that inference is ~40 simulations for a *new* spec
sheet, where every optimiser here has to start its search over from scratch.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .analytic import analytic_design, coordinate_refine
from .montecarlo import MismatchModel, run_monte_carlo
from .params import Design, DesignSpace
from .reward import RewardConfig, RewardFunction
from .sim.base import EvalContext, make_backend
from .sim.cache import ResultCache
from .sim.evaluator import DesignEvaluator
from .specs import SpecSheet


@dataclass
class OptResult:
    method: str
    design: Design
    score: float
    metrics: dict[str, float] = field(default_factory=dict)
    margins: dict[str, float] = field(default_factory=dict)
    all_met: bool = False
    n_evals: int = 0
    #: corner simulations actually bought.  Not ``n_evals * len(corners)``:
    #: the nominal short-circuit skips the rest of the set for any design that
    #: already failed nominal, which is most of what any search proposes.
    n_corner_sims: int = 0
    wall_clock_s: float = 0.0
    yield_hat: float | None = None  #: mismatch yield, None when not evaluated
    #: Setpoint tracking (relative errors at nominal) and the resulting tier.
    setpoints: dict[str, float] = field(default_factory=dict)
    tracking: dict[str, float] = field(default_factory=dict)
    setpoint_tier: str | None = None

    def tracking_str(self) -> str:
        if not self.tracking:
            return ""
        return ", ".join(f"{k}={100 * v:.2f}%" for k, v in self.tracking.items())

    def summary(self) -> str:
        status = "PASS" if self.all_met else "fail"
        y = "" if self.yield_hat is None else f" yield={100 * self.yield_hat:5.1f}%"
        t = self.tracking_str()
        t = f" [{t}]" if t else ""
        return (f"{self.method:<10} {status:<5} score={self.score:+.3f}{y}{t} "
                f"evals={self.n_evals:>6} sims={self.n_corner_sims:>7} "
                f"time={self.wall_clock_s:6.2f}s")


class Objective:
    """Shared scalar objective: higher is better."""

    def __init__(self, sheet: SpecSheet, ctx: EvalContext,
                 backend: str = "surrogate", stage: str = "nominal",
                 reward_cfg: RewardConfig | None = None,
                 mc_draws: int = 0, yield_target: float = 0.99,
                 yield_weight: float = 2.0, yield_norm: float = 0.05,
                 mismatch: MismatchModel | None = None, mc_seed: int = 0,
                 mode: str = "combined"):
        self.sheet = sheet
        #: ``combined``: every spec matters, tracking shapes the objective.
        #: ``target_first``: only the tracked specs matter (feasibility probe).
        #: ``specs_first``: the *other* specs are hard, tracking is a tiebreak.
        self.mode = mode
        self.ctx = ctx
        self.space: DesignSpace = ctx.space  # type: ignore[assignment]
        self.backend = make_backend(backend, ctx)
        self.evaluator = DesignEvaluator(self.backend, sheet, ctx, stage=stage,
                                         cache=ResultCache())
        self.reward = RewardFunction(sheet, reward_cfg or RewardConfig())
        self.n_evals = 0
        self.best_score = -np.inf
        self.best_design: Design | None = None
        self.best_result = None

        #: Mismatch draws per *passing* candidate.  0 disables the yield term
        #: entirely, which is the default so that existing behaviour is
        #: unchanged unless yield is asked for.
        self.mc_draws = int(mc_draws)
        self.yield_target = float(yield_target)
        self.yield_weight = float(yield_weight)
        self.yield_norm = max(float(yield_norm), 1e-6)
        self.mismatch = mismatch or MismatchModel()
        self.mc_seed = int(mc_seed)
        self.last_yield: float | None = None
        self.best_yield: float | None = None

    def __call__(self, design: Design) -> float:
        self.n_evals += 1
        # No short-circuiting here, deliberately.  The nominal early exit is
        # exact for the pass/fail *verdict* -- a design failing nominal cannot
        # pass worst case -- but this objective uses the margins as a
        # *continuous score*, and a short-circuited result reports nominal
        # margins, not worst-case ones.  Leaving it on makes failing nominal
        # profitable: the design is measured at one easy corner instead of
        # five hard ones and outranks honestly-evaluated neighbours, so the
        # search is pulled toward designs that are invalid at PVT.
        res = self.evaluator.evaluate(design, escalate=False, short_circuit=False)
        score = self._score(res, design)
        if score > self.best_score:
            self.best_score = score
            self.best_design = dict(design)
            self.best_result = res
            self.best_yield = self.last_yield
        return score

    # ------------------------------------------------------------------ #
    def _score(self, res, design: Design) -> float:
        if not res.valid:
            return -5.0 - float(res.worst.extra.get("severity", 1.0))

        tracked = {k for k, v in res.tracking.items()}
        others = [s.name for s in self.sheet if s.name not in tracked]

        if self.mode == "target_first" and tracked:
            # Feasibility probe: chase only the setpoints; everything else is
            # reported, not optimised.  Invalid bias is already penalised.
            worst = max(res.tracking.values()) if res.tracking else 0.0
            return -worst

        if self.mode == "specs_first" and tracked:
            # The other specs are hard constraints; tracking only chooses among
            # candidates that already satisfy them.
            other_margins = {k: res.margins.get(k, -1.0) for k in others}
            other_ok = all(m >= 0.0 for m in other_margins.values())
            if other_ok:
                worst = max(res.tracking.values()) if res.tracking else 0.0
                return 10.0 - worst
            phi = 0.0
            wsum = sum(s.weight for s in self.sheet if s.name in others) or 1.0
            cfg = self.reward.cfg
            for s in self.sheet:
                if s.name not in others:
                    continue
                m = other_margins.get(s.name, -1.0)
                phi += s.weight * max(-cfg.margin_clip, min(0.0, m))
            return phi / wsum

        if res.all_met:
            score = 10.0 + self.reward.slack(res.margins)
            return score + self.yield_term(design, res)
        return self.reward.potential(res.margins, res.tracking)

    # ------------------------------------------------------------------ #
    def yield_term(self, design: Design, res) -> float:
        """Penalty for mismatch yield below target; 0 when the target is met.

        Only ever called on a design that already passes every spec at every
        corner.  Deterministic failure is not a yield question -- a design that
        does not work at TT does not have a yield, it has a bug -- and paying
        for draws on candidates that are failing anyway is the same waste the
        corner-escalation ladder exists to avoid.

        Clipped at zero for the same reason the margin reward is: beating the
        yield target must earn nothing, or the search will buy yield it does
        not need with area it cannot spare, and stop pushing on whichever spec
        is actually worst.
        """
        self.last_yield = None
        if self.mc_draws <= 0:
            return 0.0
        mc = run_monte_carlo(design, res.worst, self.sheet, self.ctx.pdk,
                             n=self.mc_draws, model=self.mismatch,
                             seed=self.mc_seed, temp_c=self.ctx.operating.temp)
        self.last_yield = mc.yield_hat
        shortfall = min(0.0, (mc.yield_hat - self.yield_target) / self.yield_norm)
        return self.yield_weight * shortfall

    def from_unit(self, u) -> Design:
        return self.space.from_unit(np.clip(np.asarray(u), -1.0, 1.0))

    def result(self, method: str, t0: float) -> OptResult:
        res = self.best_result
        return OptResult(
            method=method,
            design=self.best_design or self.space.default(),
            score=float(self.best_score),
            metrics=res.worst.as_dict() if res else {},
            margins=dict(res.margins) if res else {},
            all_met=bool(res.all_met) if res else False,
            n_evals=self.n_evals,
            n_corner_sims=int(self.evaluator.stats()["corner_sims"]),
            wall_clock_s=time.time() - t0,
            yield_hat=self.best_yield,
            setpoints={s.name: s.setpoint for s in self.sheet
                       if s.setpoint is not None},
            tracking=dict(res.tracking) if res else {},
            setpoint_tier=getattr(res, "setpoint_tier", None) if res else None,
        )

    def close(self) -> None:
        self.evaluator.close()


# --------------------------------------------------------------------------- #
def analytic_baseline(sheet: SpecSheet, ctx: EvalContext,
                      backend: str = "surrogate", refine: bool = False,
                      rounds: int = 8, stage: str = "nominal") -> OptResult:
    obj = Objective(sheet, ctx, backend, stage=stage)
    t0 = time.time()
    d = analytic_design(sheet, ctx)
    obj(d)
    name = "analytic"
    if refine:
        coordinate_refine(d, obj, obj.space, rounds=rounds)
        name = "refined"
    out = obj.result(name, t0)
    obj.close()
    return out


def random_search(sheet: SpecSheet, ctx: EvalContext, n_evals: int = 3000,
                  backend: str = "surrogate", seed: int = 0,
                  stage: str = "nominal") -> OptResult:
    obj = Objective(sheet, ctx, backend, stage=stage)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for _ in range(n_evals):
        obj(obj.from_unit(rng.uniform(-1.0, 1.0, size=len(obj.space))))
    out = obj.result("random", t0)
    obj.close()
    return out


def differential_evolution(sheet: SpecSheet, ctx: EvalContext,
                           pop_size: int = 40, generations: int = 80,
                           f: float = 0.7, cr: float = 0.9,
                           backend: str = "surrogate", seed: int = 0,
                           seed_analytic: bool = True,
                           stage: str = "nominal") -> OptResult:
    """Self-contained DE/rand/1/bin on the unit hypercube.

    Written out rather than pulled from scipy so the baseline has the same
    dependency footprint as the rest of the package and so the evaluation
    count is exactly comparable with the RL rollouts.
    """
    obj = Objective(sheet, ctx, backend, stage=stage)
    rng = np.random.default_rng(seed)
    dim = len(obj.space)
    t0 = time.time()

    pop = rng.uniform(-1.0, 1.0, size=(pop_size, dim))
    if seed_analytic:
        pop[0] = obj.space.to_unit(analytic_design(sheet, ctx))
    fit = np.array([obj(obj.from_unit(x)) for x in pop])

    for _ in range(generations):
        for i in range(pop_size):
            idxs = [j for j in range(pop_size) if j != i]
            a, b, c = pop[rng.choice(idxs, 3, replace=False)]
            mutant = np.clip(a + f * (b - c), -1.0, 1.0)
            cross = rng.random(dim) < cr
            if not cross.any():
                cross[rng.integers(dim)] = True
            trial = np.where(cross, mutant, pop[i])
            score = obj(obj.from_unit(trial))
            if score > fit[i]:
                pop[i], fit[i] = trial, score
    out = obj.result("de", t0)
    obj.close()
    return out


# --------------------------------------------------------------------------- #
def compare(sheet: SpecSheet, ctx: EvalContext, backend: str = "surrogate",
            budget: int = 3000, seed: int = 0, stage: str = "nominal",
            policy_fn: Callable[[], OptResult] | None = None) -> list[OptResult]:
    """Run every baseline under a comparable evaluation budget."""
    results = [
        analytic_baseline(sheet, ctx, backend, refine=False, stage=stage),
        analytic_baseline(sheet, ctx, backend, refine=True, stage=stage),
        random_search(sheet, ctx, n_evals=budget, backend=backend, seed=seed,
                      stage=stage),
        differential_evolution(sheet, ctx, pop_size=40,
                               generations=max(budget // 40 - 1, 5),
                               backend=backend, seed=seed, stage=stage),
    ]
    if policy_fn is not None:
        try:
            results.append(policy_fn())
        except Exception as exc:  # pragma: no cover - optional path
            print(f"[nebula] policy baseline skipped: {exc}")
    return results


def comparison_table(results: list[OptResult]) -> str:
    head = f"{'method':<10} {'status':<6} {'score':>8} {'evals':>8} {'time/s':>8}"
    lines = [head, "-" * len(head)]
    for r in results:
        lines.append(f"{r.method:<10} {'PASS' if r.all_met else 'fail':<6} "
                     f"{r.score:>+8.3f} {r.n_evals:>8} {r.wall_clock_s:>8.2f}")
    return "\n".join(lines)
