"""Measured cost of every route to a passing design, in one script.

Everything the README's cost ladder claims is produced here, so the table can
be reproduced rather than taken on trust:

    python scripts/sweep_cost.py                      # surrogate only, ~2 min
    python scripts/sweep_cost.py --json out/cost.json

**The grid numbers use the nominal short-circuit, and that is not a shortcut.**
The nominal corner is a member of every corner set, and ``Metrics.worst_case``
takes the worst value per spec across corners, so worst case can never be
better than nominal.  A design that fails at nominal therefore cannot pass
worst case, and the remaining 20 corners cannot change the verdict.  Pass
counts and margins are identical with and without it -- see
``test_short_circuit_is_verdict_exact`` -- so all it removes is simulation a
grid search never needed to buy.

SPICE projections use throughput measured on this machine with ngspice-41 and
the IHP SG13G2 PSP 103.6 models; see SPICE_PER_CORNER.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from nebula.analytic import analytic_design
from nebula.optimize import Objective, coordinate_refine
from nebula.pdk import get_pdk
from nebula.sim.base import EvalContext, make_backend
from nebula.sim.evaluator import DesignEvaluator
from nebula.specs import pcie_gen2_ctle

# Measured on this machine (28 cores), ngspice-41 + IHP SG13G2 PSP 103.6.
# One corner simulation -- op point, AC sweep, noise and transient in a single
# deck -- with the cores kept busy.  Measured two ways, repeated on an idle
# machine: 143-185 ms spreading 28 designs over 28 workers, 159-200 ms
# spreading one design's 21 corners over 14.  Run-to-run spread is about 25%,
# so this takes the slow end rather than the best number seen.  At the 4
# workers used in an earlier revision it is 246-274 ms, which left more than
# half the machine idle.  Everything below is corner sims times this number.
SPICE_PER_CORNER = 0.18

FIVE = ["w1", "rs", "cs", "rd", "itail"]


def pretty(sec: float) -> str:
    if sec < 90:
        return f"{sec:.1f} s"
    if sec < 5400:
        return f"{sec / 60:.1f} min"
    if sec < 86400:
        return f"{sec / 3600:.1f} h"
    if sec < 86400 * 400:
        return f"{sec / 86400:.1f} days"
    return f"{sec / 86400 / 365.25:.2f} years"


def spice_cost(corner_sims: float) -> float:
    """Wall clock a real-SPICE run of this search would take."""
    return corner_sims * SPICE_PER_CORNER


class Runner:
    def __init__(self) -> None:
        self.sheet = pcie_gen2_ctle()
        self.pdk = get_pdk("generic130")
        self.ctx = EvalContext(pdk=self.pdk, operating=self.sheet.operating)
        self.space = self.ctx.space

    def evaluator(self, stage: str = "full") -> DesignEvaluator:
        return DesignEvaluator(make_backend("surrogate", self.ctx),
                               self.sheet, self.ctx, stage=stage)

    # -- exhaustive grid ------------------------------------------------- #
    def grid(self, knobs, pts, short_circuit=True):
        axes = [[self.space[n].from_unit(i / (pts - 1)) for i in range(pts)]
                for n in knobs]
        base = self.space.default()
        ev = self.evaluator()
        n = npass = 0
        best = None
        t0 = time.perf_counter()
        for combo in itertools.product(*axes):
            d = self.space.clip(dict(base, **dict(zip(knobs, combo, strict=True))))
            r = ev.evaluate(d, short_circuit=short_circuit, escalate=False)
            n += 1
            if r.all_met:
                npass += 1
                best = r.min_margin if best is None else max(best, r.min_margin)
        dt = time.perf_counter() - t0
        sims = int(ev.stats()["corner_sims"])
        survivors = round((sims - n) / 20.0) if short_circuit else n
        ev.close()
        return dict(designs=n, surrogate=dt, corner_sims=sims,
                    survivors=survivors, npass=npass, best=best)

    # -- local sweep around the analytic first cut ----------------------- #
    def local_box(self, frac, knobs=None, pts=5):
        """What a designer would actually do: grid a box around the closed form."""
        knobs = knobs or FIVE
        a = analytic_design(self.sheet, self.ctx)
        axes = [[self.space[n].clip(a[n] * (1 + frac * (2 * i / (pts - 1) - 1)))
                 for i in range(pts)] for n in knobs]
        ev = self.evaluator()
        n = npass = 0
        best = None
        t0 = time.perf_counter()
        for combo in itertools.product(*axes):
            d = self.space.clip(dict(a, **dict(zip(knobs, combo, strict=True))))
            r = ev.evaluate(d, short_circuit=True, escalate=False)
            n += 1
            if r.all_met:
                npass += 1
                best = r.min_margin if best is None else max(best, r.min_margin)
        dt = time.perf_counter() - t0
        sims = int(ev.stats()["corner_sims"])
        ev.close()
        return dict(designs=n, surrogate=dt, corner_sims=sims, survivors=n,
                    npass=npass, best=best)

    # -- analytic + coordinate refinement -------------------------------- #
    def refine(self):
        obj = Objective(self.sheet, self.ctx, "surrogate", stage="fast")
        t0 = time.perf_counter()
        # obj.evaluator counts every corner simulation the search actually buys
        d0 = analytic_design(self.sheet, self.ctx)
        obj(d0)
        d1, _ = coordinate_refine(d0, obj, self.space)
        dt = time.perf_counter() - t0
        best_design = obj.best_design or d1
        n = obj.n_evals
        sims = int(obj.evaluator.stats()["corner_sims"])
        obj.close()
        ev = self.evaluator()
        res = ev.signoff(best_design, stage="full")
        ev.close()
        return dict(designs=n, surrogate=dt, corner_sims=sims, survivors=n,
                    npass=1 if res.all_met else 0, best=res.min_margin,
                    design=best_design)

    # -- differential evolution ------------------------------------------ #
    def de(self, pop=50, generations=59):
        from nebula.optimize import differential_evolution
        t0 = time.perf_counter()
        r = differential_evolution(self.sheet, self.ctx, pop_size=pop,
                                   generations=generations, backend="surrogate",
                                   seed=0, stage="fast")
        dt = time.perf_counter() - t0
        ev = self.evaluator()
        res = ev.signoff(r.design, stage="full")
        ev.close()
        return dict(designs=r.n_evals, surrogate=dt, corner_sims=r.n_corner_sims,
                    survivors=r.n_evals, npass=1 if res.all_met else 0,
                    best=res.min_margin)


    # -- trained policy --------------------------------------------------- #
    def policy(self, model):
        """Needs stable-baselines3 and a trained model; skipped when absent."""
        from nebula.train import run_policy
        t0 = time.perf_counter()
        out = run_policy(model, self.sheet, self.ctx, backend="surrogate")
        dt = time.perf_counter() - t0
        if not out["design"]:
            return None
        ev = self.evaluator()
        res = ev.signoff(out["design"], stage="full")
        ev.close()
        s = out["stats"]
        return dict(designs=int(s["design_evals"]), surrogate=dt,
                    corner_sims=int(s["corner_sims"]), survivors=int(s["design_evals"]),
                    npass=1 if res.all_met else 0, best=res.min_margin)


ROW = "{label:<34}{designs:>9}{surr:>11}{sims:>13}{npass:>6}{best:>9}{spice:>11}"


def show(label, r):
    print(ROW.format(
        label=label,
        designs=f"{r['designs']:,}",
        surr=pretty(r["surrogate"]),
        sims=f"{r['corner_sims']:,}",
        npass=str(r["npass"]),
        best=f"{r['best']:+.3f}" if r["best"] is not None else "--",
        spice=pretty(spice_cost(r["corner_sims"]))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-de", action="store_true")
    ap.add_argument("--json", type=str, default=None)
    ap.add_argument("--model", type=str, default=None,
                    help="trained policy .zip to include as a row")
    ap.add_argument("--big", action="store_true",
                    help="also run the 9,765,625-design grid (~17 min)")
    args = ap.parse_args()

    run = Runner()
    out = {}
    print()
    print(f"SPICE: {SPICE_PER_CORNER * 1000:.0f} ms per corner simulation, "
          "measured with the cores kept busy")
    print()
    print(ROW.format(label="route", designs="designs", surr="surrogate",
                     sims="corner sims", npass="pass", best="best", spice="SPICE"))
    print("-" * 94)

    g = run.grid(run.space.names, 3)
    out["grid_10k_3pt"] = g
    print(ROW.format(
        label="exhaustive 10 knobs 3 pts, naive", designs=f"{g['designs']:,}",
        surr="--", sims=f"{g['designs'] * 21:,}", npass=str(g["npass"]),
        best=f"{g['best']:+.3f}" if g["best"] is not None else "--",
        spice=pretty(spice_cost(g["designs"] * 21))))
    show("   ...with nominal short-circuit", g)

    if args.big:
        big = run.grid(run.space.names, 5)
        out["grid_10k_5pt"] = big
        print(ROW.format(
            label="exhaustive 10 knobs 5 pts, naive", designs=f"{big['designs']:,}",
            surr="--", sims=f"{big['designs'] * 21:,}", npass=str(big["npass"]),
            best=f"{big['best']:+.3f}" if big["best"] is not None else "--",
            spice=pretty(spice_cost(big["designs"] * 21))))
        show("   ...with nominal short-circuit", big)

    for pts in (3, 5, 7, 9):
        r = run.grid(FIVE, pts)
        out[f"grid_5k_{pts}pt"] = r
        show(f"exhaustive 5 knobs, {pts} pts", r)

    b = run.local_box(0.40)
    out["local_40"] = b
    show("local sweep ±40%, 5 knobs, 5 pts", b)

    if not args.no_de:
        d = run.de()
        out["de"] = d
        show("differential evolution", d)

    if args.model:
        try:
            pol = run.policy(args.model)
        except Exception as exc:                       # noqa: BLE001
            print(f"   (policy skipped: {exc})")
            pol = None
        if pol:
            out["policy"] = pol
            show("trained policy, inference", pol)

    r = run.refine()
    r.pop("design")
    out["refine"] = r
    show("analytic + coordinate refine", r)

    grids = [v["best"] for k, v in out.items()
             if k.startswith("grid") and v["best"] is not None]
    print()
    if grids:
        print(f"best grid margin, any budget tested : {max(grids):+.3f}")
    print(f"refinement margin in {r['designs']} designs      : {r['best']:+.3f}")

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
