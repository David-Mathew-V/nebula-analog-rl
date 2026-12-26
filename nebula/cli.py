"""Command line interface.

    python -m nebula demo                     end-to-end run, no RL deps needed
    python -m nebula specs                    show the default spec sheet
    python -m nebula bench                    evaluation throughput
    python -m nebula design --de              search a design (no RL)
    python -m nebula train                    train the SAC agent
    python -m nebula infer --model M          run a trained policy
    python -m nebula compare                  baselines vs each other
    python -m nebula signoff --design D       full PVT + report
    python -m nebula calibrate                surrogate vs ngspice residuals
    python -m nebula ask "..."                natural-language spec -> design
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .analytic import analytic_design, coordinate_refine
from .params import Design
from .pdk import get_pdk
from .sim.base import EvalContext
from .specs import SETPOINT_TOL, SpecSheet, pcie_gen2_ctle


# --------------------------------------------------------------------------- #
def _load_sheet(args) -> SpecSheet:
    if getattr(args, "spec_file", None):
        return SpecSheet.load(args.spec_file)
    return pcie_gen2_ctle()


def _apply_setpoints(args, sheet: SpecSheet) -> SpecSheet:
    """Attach the per-run targets for ``peaking_db``/``fpeak``.

    Explicit ``--target-*`` flags win; otherwise a reproducible draw from the
    allowed range is made with ``--seed``.  ``--no-setpoints`` restores the
    legacy "anywhere in the range" behaviour.
    """
    if getattr(args, "no_setpoints", False):
        return sheet
    tol = float(getattr(args, "setpoint_tol", SETPOINT_TOL))
    explicit: dict[str, float] = {}
    p = getattr(args, "target_peaking_db", None)
    f = getattr(args, "target_fpeak_hz", None)
    if p is not None:
        explicit["peaking_db"] = float(p)
    if f is not None:
        explicit["fpeak"] = float(f)
    if explicit:
        return sheet.with_setpoints(explicit, rel_tol=tol)
    if any(s.setpoint is not None for s in sheet):
        return sheet  # a spec file pinned the targets
    return sheet.sample_setpoints(np.random.default_rng(getattr(args, "seed", 0)),
                                  tol=tol)


def _announce_setpoints(sheet: SpecSheet) -> None:
    specs = [s for s in sheet if s.setpoint is not None]
    if not specs:
        return
    print("setpoints: " + ", ".join(
        f"{s.name}={s.setpoint:.6g} (±{s.tol * 100:g}%)" for s in specs))


def _primary_from_signoff(sheet: SpecSheet, res):
    from .sim.evaluator import EvalResult
    nm = res.nominal_metrics.as_dict()
    return EvalResult(
        worst=res.worst, per_corner=res.per_corner, margins=res.margins,
        all_met=res.all_met, nominal=res.nominal,
        tracking=dict(res.tracking), setpoints_ok=res.setpoints_met,
        setpoint_margin=sheet.setpoint_min_margin(nm),
        setpoint_tier=res.setpoint_tier,
    )


def _maybe_fallback(args, sheet: SpecSheet, ctx: EvalContext, design: Design,
                    res, outdir: Path):
    """Run the feasibility analysis when a sign-off failed.

    Returns the (possibly promoted) sign-off result.  When one of the
    alternates satisfies every requirement the primary run simply found a
    local minimum, so it is re-signed off into the main output directory and
    returned instead of the failing result.
    """
    if res.all_met or getattr(args, "no_fallback", False):
        return res
    from .feasibility import assess, write_artifacts

    print("\n[fallback] primary failed -- assessing feasibility")
    primary = _primary_from_signoff(sheet, res)
    rep = assess(
        design, sheet, ctx, primary, backend=args.backend,
        stage=getattr(args, "fallback_stage", "full"),
        refine_stage=getattr(args, "refine_stage", "fast"),
        restarts=int(getattr(args, "fallback_restarts", 3)),
        evals=int(getattr(args, "fallback_evals", 150)),
        seed=getattr(args, "seed", 0),
    )
    print(rep.summary())
    write_artifacts(rep, sheet, ctx, outdir, args.backend,
                    getattr(args, "fallback_stage", "full"))
    print(f"  feasibility: {outdir / 'feasibility.json'}")

    if rep.promoted_design is not None:
        from .signoff import run_signoff
        print("[fallback] promoting the alternate that satisfies every "
              "requirement and re-signing off")
        new = run_signoff(rep.promoted_design, sheet, ctx,
                          backend=args.backend, stage=args.stage,
                          outdir=outdir)
        print("\n--- promoted alternate (re-verified) ---")
        _print_result(sheet, ctx, new.design, new.nominal_metrics.as_dict())
        print()
        print(new.corner_table())
        return new
    return res


def _make_ctx(args, sheet: SpecSheet) -> EvalContext:
    from .channel import Channel
    from .pdk import generic130

    pdk = get_pdk(args.pdk)
    if not pdk.has_spice_models and pdk.name != "generic130":
        backend = getattr(args, "backend", "")
        if backend not in ("surrogate", "hybrid"):
            raise SystemExit(
                f"error: PDK {pdk.name!r} has no model library at "
                f"{pdk.model_lib!r}; use --backend surrogate, or install it "
                f"and set PDK_ROOT_{pdk.name.upper()}."
            )
        print(
            f"warning: PDK {pdk.name!r} has no model library at "
            f"{pdk.model_lib!r}; falling back to 'generic130' "
            "(surrogate constants).",
            file=sys.stderr,
        )
        pdk = generic130()

    ctx = EvalContext(pdk=pdk, operating=sheet.operating,
                      channel=Channel(length_in=sheet.operating.channel_length_in))
    return ctx


def _load_design(path: str | Path) -> Design:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "design" in data and isinstance(data["design"], dict):
        data = data["design"]
    return {k: float(v) for k, v in data.items()}


def _print_result(sheet: SpecSheet, ctx: EvalContext, design: Design,
                  metrics: dict[str, float]) -> None:
    print()
    print(ctx.space.table(design))  # type: ignore[union-attr]
    print()
    print(sheet.table(metrics))


# --------------------------------------------------------------------------- #
def cmd_specs(args) -> int:
    sheet = _load_sheet(args)
    print(f"spec sheet: {sheet.name}")
    print(sheet.table())
    op = sheet.operating
    print(f"\ndata rate      {op.data_rate / 1e9:g} Gb/s NRZ  (UI = {op.ui * 1e12:.0f} ps)")
    print(f"Nyquist        {op.nyquist / 1e9:g} GHz")
    print(f"supply         {op.vdd:g} V")
    print(f"Tx swing       {op.tx_swing_vppd * 1e3:g} mVppd")
    print(f"channel        {op.channel_length_in:g} inch FR4")
    if args.out:
        sheet.save(args.out)
        print(f"\nwritten to {args.out}")
    return 0


def cmd_bench(args) -> int:
    """Throughput of the evaluation stack -- the number that sets training cost."""
    sheet = _load_sheet(args)
    ctx = _make_ctx(args, sheet)
    from .sim.base import make_backend
    from .sim.cache import ResultCache
    from .sim.evaluator import DesignEvaluator

    backend = make_backend(args.backend, ctx)
    ev = DesignEvaluator(backend, sheet, ctx, stage=args.stage, cache=ResultCache())
    rng = np.random.default_rng(0)
    space = ctx.space

    designs = [space.sample(rng) for _ in range(args.n)]
    t0 = time.perf_counter()
    n_valid = 0
    for d in designs:
        r = ev.evaluate(d, escalate=False)
        n_valid += int(r.valid)
    dt = time.perf_counter() - t0

    print(f"backend        {args.backend}")
    print(f"corner set     {args.stage} ({len(ev.corners())} corners)")
    print(f"designs        {args.n}")
    print(f"wall clock     {dt:.3f} s")
    print(f"throughput     {args.n / max(dt, 1e-9):,.0f} designs/s "
          f"({dt / args.n * 1e3:.3f} ms each)")
    print(f"valid designs  {n_valid}/{args.n}")
    for k, v in ev.stats().items():
        print(f"  {k:<24} {v}")
    ev.close()
    return 0


def cmd_demo(args) -> int:
    """Analytic design -> coordinate refinement -> full PVT sign-off -> report."""
    sheet = _apply_setpoints(args, _load_sheet(args))
    ctx = _make_ctx(args, sheet)
    outdir = Path(args.out or "out/demo")
    _announce_setpoints(sheet)

    from .optimize import Objective
    from .signoff import run_signoff

    print("[1/3] analytic first cut")
    t0 = time.time()
    # Refine against the screening corners, not just nominal: a design tuned at
    # nominal alone reliably fails full PVT on linearity, because the headroom
    # that sets HD3 collapses at low VDD and high temperature.
    obj = Objective(sheet, ctx, args.backend, stage=args.refine_stage,
                    mc_draws=getattr(args, "mc_draws", 0),
                    yield_target=getattr(args, "yield_target", 0.99),
                    mc_seed=args.seed)
    d0 = analytic_design(sheet, ctx)
    s0 = obj(d0)
    print(f"      score {s0:+.3f}  ({obj.n_evals} evaluations, "
          f"refining over the '{args.refine_stage}' corner set)")

    print("[2/3] coordinate refinement")
    d1, s1 = coordinate_refine(d0, obj, ctx.space, rounds=args.rounds)
    print(f"      score {s1:+.3f}  ({obj.n_evals} evaluations, "
          f"{time.time() - t0:.2f} s total)")
    best = obj.best_design or d1
    obj.close()

    print(f"[3/3] sign-off over the '{args.stage}' corner set")
    res = run_signoff(best, sheet, ctx, backend=args.backend, stage=args.stage,
                      outdir=outdir)
    _print_result(sheet, ctx, best, res.nominal_metrics.as_dict())
    print()
    print(res.corner_table())
    print()
    for n in res.notes:
        print(f"note: {n}")
    res = _maybe_fallback(args, sheet, ctx, best, res, outdir)
    print(f"\n{'PASS' if res.all_met else 'FAIL'} -- artifacts in {outdir}")
    print(f"  report:    {outdir / 'report.html'}")
    print(f"  schematic: {outdir / 'schematic.svg'}")
    return 0 if res.all_met else 1


def cmd_design(args) -> int:
    sheet = _apply_setpoints(args, _load_sheet(args))
    ctx = _make_ctx(args, sheet)
    from .optimize import analytic_baseline, differential_evolution
    _announce_setpoints(sheet)

    if args.de:
        r = differential_evolution(sheet, ctx, pop_size=args.pop,
                                   generations=args.generations,
                                   backend=args.backend, seed=args.seed,
                                   stage=args.stage)
    else:
        r = analytic_baseline(sheet, ctx, args.backend, refine=True,
                              rounds=args.rounds, stage=args.stage)
    print(r.summary())
    _print_result(sheet, ctx, r.design, r.metrics)
    out = Path(args.out or "out/design")
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.json").write_text(json.dumps(r.design, indent=2), encoding="utf-8")
    print(f"\nwritten to {out / 'design.json'}")
    if not r.all_met and not getattr(args, "no_fallback", False):
        from .signoff import run_signoff
        sres = run_signoff(r.design, sheet, ctx, backend=args.backend,
                           stage=args.stage, outdir=out)
        sres = _maybe_fallback(args, sheet, ctx, r.design, sres, out)
        return 0 if sres.all_met else 1
    return 0 if r.all_met else 1


def cmd_compare(args) -> int:
    sheet = _load_sheet(args)
    ctx = _make_ctx(args, sheet)
    from .optimize import compare, comparison_table

    policy_fn = None
    if args.model:
        from .optimize import OptResult
        from .train import run_policy

        def policy_fn():  # type: ignore[misc]
            out = run_policy(args.model, sheet, ctx, backend=args.backend,
                             n_starts=args.starts, algo=args.algo,
                             rollout_stage=args.stage)
            return OptResult(method="rl", design=out["design"] or {},
                             score=out["score"], metrics=out["metrics"],
                             margins=out["margins"], all_met=out["all_met"],
                             n_evals=int(out["stats"].get("design_evals", 0)),
                             wall_clock_s=out["wall_clock_s"])

    print(f"corner set: {args.stage}   budget: {args.budget} evaluations\n")
    results = compare(sheet, ctx, backend=args.backend, budget=args.budget,
                      seed=args.seed, stage=args.stage, policy_fn=policy_fn)
    print(comparison_table(results))
    best = max(results, key=lambda r: r.score)
    print(f"\nbest: {best.method}")
    _print_result(sheet, ctx, best.design, best.metrics)
    return 0


def cmd_train(args) -> int:
    sheet = _load_sheet(args)
    ctx = _make_ctx(args, sheet)
    from .env import EnvConfig
    from .train import TrainConfig, train

    cfg = TrainConfig(
        algo=args.algo, total_timesteps=args.steps, n_envs=args.n_envs,
        seed=args.seed, backend=args.backend, pdk=args.pdk, outdir=args.out,
        resume=args.resume, replay_buffer=args.replay_buffer,
        load_replay_buffer=not args.no_replay_buffer,
        save_replay_buffer=not args.no_save_replay_buffer,
        stop_success_rate=args.stop_success_rate,
        stop_window=args.stop_window,
        stop_min_episodes=args.stop_min_episodes,
        stop_min_steps=args.stop_min_steps,
        stop_plateau_steps=args.stop_plateau_steps,
        stop_plateau_min_delta=args.stop_plateau_min_delta,
        curriculum_warmup_steps=args.curriculum_warmup_steps,
        env=EnvConfig(max_steps=args.max_steps, corner_stage=args.stage,
                      randomize_specs=args.randomize_specs,
                      sample_setpoints=not args.no_setpoints,
                      setpoint_tol=args.setpoint_tol,
                      curriculum=args.curriculum,
                      curriculum_start_scale=args.curriculum_start_scale,
                      spice_every=args.spice_every,
                      anchor_margin=args.anchor_margin),
    )
    train(cfg, sheet, ctx)
    return 0


def cmd_infer(args) -> int:
    sheet = _apply_setpoints(args, _load_sheet(args))
    ctx = _make_ctx(args, sheet)
    from .signoff import run_signoff
    from .train import run_policy
    _announce_setpoints(sheet)

    out = run_policy(args.model, sheet, ctx, backend=args.backend,
                     n_starts=args.starts, max_steps=args.max_steps,
                     algo=args.algo, seed=args.seed,
                     rollout_stage=args.rollout_stage)
    if not out["design"]:
        print("policy produced no valid design")
        return 1
    print(f"policy rollout: {out['stats']['design_evals']} evaluations over the "
          f"'{args.rollout_stage}' corner set in {out['wall_clock_s']:.2f} s")
    outdir = Path(args.out or "out/policy")
    res = run_signoff(out["design"], sheet, ctx, backend=args.backend,
                      stage=args.stage, outdir=outdir)
    _print_result(sheet, ctx, out["design"], res.nominal_metrics.as_dict())
    res = _maybe_fallback(args, sheet, ctx, out["design"], res, outdir)
    print(f"\n{'PASS' if res.all_met else 'FAIL'} -- artifacts in {outdir}")
    return 0 if res.all_met else 1


def cmd_signoff(args) -> int:
    sheet = _apply_setpoints(args, _load_sheet(args))
    ctx = _make_ctx(args, sheet)
    from .signoff import run_signoff
    _announce_setpoints(sheet)

    design = _load_design(args.design)
    outdir = Path(args.out or "out/signoff")
    res = run_signoff(design, sheet, ctx, backend=args.backend, stage=args.stage,
                      outdir=outdir)
    _print_result(sheet, ctx, design, res.nominal_metrics.as_dict())
    print()
    print(res.corner_table())
    for n in res.notes:
        print(f"note: {n}")
    res = _maybe_fallback(args, sheet, ctx, design, res, outdir)
    print(f"\n{'PASS' if res.all_met else 'FAIL'} -- artifacts in {outdir}")
    return 0 if res.all_met else 1


def cmd_calibrate(args) -> int:
    """Measure the surrogate's residual error against ngspice on a DOE."""
    sheet = _load_sheet(args)
    ctx = _make_ctx(args, sheet)
    from .pdk import Corner
    from .sim.calibrate import Calibration
    from .sim.ngspice import NgspiceBackend
    from .sim.surrogate import SurrogateBackend

    sur = SurrogateBackend(ctx)
    try:
        spice = NgspiceBackend(ctx)
    except Exception as exc:
        print(f"cannot calibrate: {exc}")
        return 1

    rng = np.random.default_rng(args.seed)
    base = analytic_design(sheet, ctx)
    corner = Corner(vdd=ctx.operating.vdd)
    cal = Calibration()
    n_ok = 0
    for i in range(args.n):
        d = ctx.space.sample(rng, around=base, spread=0.35) if i else base
        a = sur.evaluate(d, corner)
        b = spice.evaluate(d, corner)
        if a.valid and b.valid:
            cal.update(a, b, ema=args.ema)
            n_ok += 1
        print(f"  {i + 1}/{args.n}  surrogate={'ok' if a.valid else 'invalid'}  "
              f"spice={'ok' if b.valid else 'invalid'}")
    print()
    print(cal.report())
    out = Path(args.out or "out/calibration.json")
    cal.save(out)
    print(f"\n{n_ok}/{args.n} usable pairs -- written to {out}")
    spice.close()
    return 0


def cmd_ask(args) -> int:
    """Natural language in, designed circuit and report out."""
    from .llm import explain_design, parse_spec_request
    from .optimize import Objective
    from .signoff import run_signoff

    base = _load_sheet(args)
    sheet, source = parse_spec_request(args.request, base, use_llm=not args.no_llm)
    sheet = _apply_setpoints(args, sheet)
    print(f"parsed request via {source}:")
    print(sheet.table())
    _announce_setpoints(sheet)

    ctx = _make_ctx(args, sheet)
    obj = Objective(sheet, ctx, args.backend, stage=args.refine_stage,
                    mc_draws=getattr(args, "mc_draws", 0),
                    yield_target=getattr(args, "yield_target", 0.99),
                    mc_seed=args.seed)
    d0 = analytic_design(sheet, ctx)
    obj(d0)
    d1, _ = coordinate_refine(d0, obj, ctx.space, rounds=args.rounds)
    best = obj.best_design or d1
    obj.close()

    outdir = Path(args.out or "out/ask")
    res = run_signoff(best, sheet, ctx, backend=args.backend, stage=args.stage,
                      outdir=outdir)
    _print_result(sheet, ctx, best, res.nominal_metrics.as_dict())
    prose, psource = explain_design(res, use_llm=not args.no_llm)
    print(f"\n--- review ({psource}) ---\n{prose}")
    res = _maybe_fallback(args, sheet, ctx, best, res, outdir)
    print(f"\n{'PASS' if res.all_met else 'FAIL'} -- artifacts in {outdir}")
    return 0 if res.all_met else 1


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nebula", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, backend_default="surrogate", stage_default="full"):
        sp.add_argument("--pdk", default="ihp130",
                        help="ihp130 (default) | sky130 | generic130")
        sp.add_argument("--backend", default=backend_default,
                        help="surrogate | ngspice | hybrid")
        sp.add_argument("--spec-file", default=None, help="spec sheet JSON/YAML")
        sp.add_argument("--stage", default=stage_default,
                        help="nominal | fast | mc | full")
        sp.add_argument("--out", default=None)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--mc-draws", type=int, default=0,
                        help="mismatch draws per passing candidate; 0 disables "
                             "the yield term in the search objective")
        sp.add_argument("--yield-target", type=float, default=0.99,
                        help="mismatch yield the search designs for (default 0.99)")
        sp.add_argument("--target-peaking-db", type=float, default=None,
                        help="explicit peaking_db setpoint (default: sample)")
        sp.add_argument("--target-fpeak-hz", type=float, default=None,
                        help="explicit fpeak setpoint in Hz (default: sample)")
        sp.add_argument("--setpoint-tol", type=float, default=SETPOINT_TOL,
                        help="relative setpoint tolerance (default 0.05 = 5%%)")
        sp.add_argument("--no-setpoints", action="store_true",
                        help="disable setpoint tracking (legacy range-only specs)")
        sp.add_argument("--no-fallback", action="store_true",
                        help="skip the feasibility/alternates analysis on failure")
        sp.add_argument("--fallback-evals", type=int, default=150,
                        help="evaluations per fallback search (default 150)")
        sp.add_argument("--fallback-restarts", type=int, default=3,
                        help="independent primary restarts before giving up")
        sp.add_argument("--fallback-stage", default="full",
                        help="corner set used to verify the alternates")
        return sp

    s = common(sub.add_parser("specs", help="print the spec sheet"))
    s.set_defaults(func=cmd_specs)

    s = common(sub.add_parser("bench", help="evaluation throughput"),
               stage_default="nominal")
    s.add_argument("-n", type=int, default=2000)
    s.set_defaults(func=cmd_bench)

    s = common(sub.add_parser("demo", help="end-to-end run without RL deps"))
    s.add_argument("--rounds", type=int, default=8)
    s.add_argument("--refine-stage", default="fast",
                   help="corner set used while searching (sign-off uses --stage)")
    s.set_defaults(func=cmd_demo)

    s = common(sub.add_parser("design", help="search a design (no RL)"),
               stage_default="nominal")
    s.add_argument("--de", action="store_true", help="use differential evolution")
    s.add_argument("--pop", type=int, default=40)
    s.add_argument("--generations", type=int, default=60)
    s.add_argument("--rounds", type=int, default=8)
    s.set_defaults(func=cmd_design)

    s = common(sub.add_parser("compare", help="baseline comparison"),
               stage_default="nominal")
    s.add_argument("--budget", type=int, default=3000)
    s.add_argument("--model", default=None, help="trained policy to include")
    s.add_argument("--algo", default="sac")
    s.add_argument("--starts", type=int, default=32)
    s.set_defaults(func=cmd_compare)

    s = common(sub.add_parser("train", help="train the RL agent"),
               stage_default="nominal")
    s.add_argument("--algo", default="sac", choices=["sac", "ppo"])
    s.add_argument("--steps", type=int, default=200_000,
                   help="training steps; with --resume, additional steps")
    s.add_argument("--n-envs", type=int, default=4)
    s.add_argument("--max-steps", type=int, default=40)
    s.add_argument("--randomize-specs", action="store_true",
                   help="train a goal-conditioned policy over a family of sheets")
    s.add_argument("--curriculum", action="store_true",
                   help="start with narrow spec/operating jitter and setpoint "
                        "spread, widening to full ranges over the warmup")
    s.add_argument("--curriculum-warmup-steps", type=int, default=100_000,
                   help="global steps over which the curriculum widens to "
                        "full ranges (default 100000; 0 jumps to full)")
    s.add_argument("--curriculum-start-scale", type=float, default=0.35,
                   help="initial fraction of the jitter/setpoint spread "
                        "(default 0.35; 1.0 is full)")
    s.add_argument("--resume", default=None,
                   help="model.zip or run directory to continue from")
    s.add_argument("--replay-buffer", default=None,
                   help="replay buffer .pkl to load (default: replay_buffer.pkl "
                        "beside the resumed model)")
    s.add_argument("--no-replay-buffer", action="store_true",
                   help="do not load a saved replay buffer when resuming")
    s.add_argument("--no-save-replay-buffer", action="store_true",
                   help="do not save replay_buffer.pkl next to the model")
    s.add_argument("--spice-every", type=int, default=1000,
                   help="hybrid backend: attempt a SPICE anchor every N valid "
                        "surrogate evaluations after the quality gate "
                        "(default 1000; 0 disables anchoring)")
    s.add_argument("--anchor-margin", type=float, default=-0.15,
                   help="hybrid backend: only anchor when the corrected "
                        "surrogate's worst normalised range margin is at least "
                        "this value (default -0.15; <= -1 disables the gate)")
    s.add_argument("--stop-success-rate", type=float, default=0.99,
                   help="stop at this rolling success rate (fraction or "
                        "percentage; default 0.99 = 99%%; 0 disables)")
    s.add_argument("--stop-window", type=int, default=100,
                   help="episodes in the rolling success-rate window "
                        "(default 100)")
    s.add_argument("--stop-min-episodes", type=int, default=None,
                   help="minimum completed episodes before stopping "
                        "(default: stop-window)")
    s.add_argument("--stop-min-steps", type=int, default=0,
                   help="minimum steps in this invocation before stopping")
    s.add_argument("--stop-plateau-steps", "--stop-patience",
                   dest="stop_plateau_steps", type=int, default=50_000,
                   help="stop if rolling success fails to improve by at least "
                        "--stop-plateau-min-delta for this many steps; "
                        "0 disables (default 50000)")
    s.add_argument("--stop-plateau-min-delta", type=float, default=0.01,
                   help="improvement in rolling success rate that resets the "
                        "plateau timer (default 0.01)")
    s.set_defaults(func=cmd_train, out="runs/sac")

    s = common(sub.add_parser("infer", help="run a trained policy"))
    s.add_argument("--model", required=True)
    s.add_argument("--algo", default="sac")
    s.add_argument("--starts", type=int, default=32)
    s.add_argument("--max-steps", type=int, default=40)
    s.add_argument("--rollout-stage", default="fast",
                   help="corner set used to rank candidates during the rollout")
    s.set_defaults(func=cmd_infer)

    s = common(sub.add_parser("signoff", help="full PVT verification + report"))
    s.add_argument("--design", required=True)
    s.set_defaults(func=cmd_signoff)

    s = common(sub.add_parser("calibrate", help="surrogate vs ngspice residuals"),
               stage_default="nominal")
    s.add_argument("-n", type=int, default=20)
    s.add_argument("--ema", type=float, default=0.3)
    s.set_defaults(func=cmd_calibrate)

    s = common(sub.add_parser("ask", help="natural-language spec -> design"))
    s.add_argument("request")
    s.add_argument("--rounds", type=int, default=8)
    s.add_argument("--refine-stage", default="fast",
                   help="corner set used while searching (sign-off uses --stage)")
    s.add_argument("--no-llm", action="store_true",
                   help="force the offline rule-based parser and narrator")
    s.set_defaults(func=cmd_ask)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    except Exception as exc:  # pragma: no cover
        print(f"error: {exc}", file=sys.stderr)
        if "--traceback" in (argv or sys.argv):
            raise
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
