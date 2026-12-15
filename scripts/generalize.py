"""Does the trained policy earn its place against the non-learning baseline?

    python scripts/generalize.py --model runs/sac_wide/model.zip
    python scripts/generalize.py --model runs/x/model.zip --sheets 40 --wide

On the one spec sheet the project was built around, `analytic + coordinate
refine` beats the policy outright -- fewer simulations, better margin.  If RL
is to be worth anything here it has to be on sheets the analytic start does
*not* suit, because that closed form is a square-law approximation aimed at one
operating point.

So this generates a family of spec sheets, runs both routes on each, and
reports how often each one lands a design that passes full PVT.

Two sheet families, because they test different things:

* ``--jitter`` varies only power / noise / eye, the three the training
  curriculum randomises.  This is *in distribution* -- the policy should win
  here or the training did nothing.
* ``--wide`` also varies data rate and channel length, which training never
  touched.  This is out of distribution and is the honest test of whether the
  policy learned a search operator or memorised an operating point.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

from nebula.analytic import analytic_design, coordinate_refine
from nebula.optimize import Objective
from nebula.pdk import get_pdk
from nebula.sim.base import EvalContext, make_backend
from nebula.sim.evaluator import DesignEvaluator
from nebula.specs import pcie_gen2_ctle


def make_sheets(n: int, wide: bool, seed: int):
    """Spec sheets the policy has never been trained on."""
    rng = random.Random(seed)
    base = pcie_gen2_ctle()
    out = []
    for _ in range(n):
        ov = {
            "power": base["power"].hi * rng.uniform(0.7, 1.4),
            "noise_rms": base["noise_rms"].hi * rng.uniform(0.8, 1.3),
            "eye_v": base["eye_v"].lo * rng.uniform(0.8, 1.3),
        }
        sheet = base.rescaled(**ov)
        if wide:
            op = replace(sheet.operating,
                         data_rate=base.operating.data_rate * rng.uniform(0.8, 1.8),
                         channel_length_in=rng.uniform(6.0, 14.0))
            sheet = type(sheet)(list(sheet), op, sheet.name)
        out.append(sheet)
    return out


def refine_route(sheet, ctx):
    obj = Objective(sheet, ctx, "surrogate", stage="fast")
    t0 = time.perf_counter()
    d0 = analytic_design(sheet, ctx)
    obj(d0)
    d1, _ = coordinate_refine(d0, obj, ctx.space)
    best = obj.best_design or d1
    n, sims = obj.n_evals, int(obj.evaluator.stats()["corner_sims"])
    obj.close()
    return best, n, sims, time.perf_counter() - t0


def policy_route(model, sheet, ctx):
    from nebula.train import run_policy
    t0 = time.perf_counter()
    out = run_policy(model, sheet, ctx, backend="surrogate")
    s = out["stats"]
    return (out["design"], int(s["design_evals"]), int(s["corner_sims"]),
            time.perf_counter() - t0)


def signoff(design, sheet, ctx):
    if not design:
        return False, -9.9
    ev = DesignEvaluator(make_backend("surrogate", ctx), sheet, ctx, stage="full")
    r = ev.signoff(design, stage="full")
    ev.close()
    return r.all_met, r.min_margin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sheets", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wide", action="store_true",
                    help="also vary data rate and channel length (out of distribution)")
    ap.add_argument("--json", type=str, default=None)
    args = ap.parse_args()

    pdk = get_pdk("generic130")
    sheets = make_sheets(args.sheets, args.wide, args.seed)
    band = "OUT of distribution (data rate + channel varied)" if args.wide \
        else "IN distribution (power/noise/eye only)"
    print(f"\n{len(sheets)} unseen spec sheets -- {band}\n")
    print(f"{'#':>3}  {'refine':>22}   {'policy':>22}")
    print(f"{'':>3}  {'pass':>6}{'margin':>9}{'evals':>7}   "
          f"{'pass':>6}{'margin':>9}{'evals':>7}")
    print("-" * 60)

    rows = []
    for i, sheet in enumerate(sheets):
        ctx = EvalContext(pdk=pdk, operating=sheet.operating)
        rd, rn, rs, rt = refine_route(sheet, ctx)
        r_ok, r_m = signoff(rd, sheet, ctx)
        pd, pn, ps, pt = policy_route(args.model, sheet, ctx)
        p_ok, p_m = signoff(pd, sheet, ctx)
        rows.append(dict(i=i, refine_pass=r_ok, refine_margin=r_m, refine_evals=rn,
                         refine_sims=rs, policy_pass=p_ok, policy_margin=p_m,
                         policy_evals=pn, policy_sims=ps,
                         data_rate=sheet.operating.data_rate,
                         channel_in=sheet.operating.channel_length_in))
        print(f"{i:>3}  {'PASS' if r_ok else 'fail':>6}{r_m:>9.3f}{rn:>7}   "
              f"{'PASS' if p_ok else 'fail':>6}{p_m:>9.3f}{pn:>7}", flush=True)

    n = len(rows)
    rp = sum(r["refine_pass"] for r in rows)
    pp = sum(r["policy_pass"] for r in rows)
    both = [r for r in rows if r["refine_pass"] and r["policy_pass"]]
    print("-" * 60)
    print(f"passes full PVT      refine {rp:>3}/{n}      policy {pp:>3}/{n}")
    if both:
        rm = sum(r["refine_margin"] for r in both) / len(both)
        pm = sum(r["policy_margin"] for r in both) / len(both)
        print(f"mean margin (both)   refine {rm:>+7.3f}   policy {pm:>+7.3f}")
        pw = sum(1 for r in both if r["policy_margin"] > r["refine_margin"])
        print(f"policy better margin on {pw}/{len(both)} of the sheets both solved")
    only_p = [r for r in rows if r["policy_pass"] and not r["refine_pass"]]
    only_r = [r for r in rows if r["refine_pass"] and not r["policy_pass"]]
    print(f"policy solved, refine did not : {len(only_p)}")
    print(f"refine solved, policy did not : {len(only_r)}")
    print(f"mean evals           refine "
          f"{sum(r['refine_evals'] for r in rows)/n:>7.0f}   policy "
          f"{sum(r['policy_evals'] for r in rows)/n:>7.0f}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
