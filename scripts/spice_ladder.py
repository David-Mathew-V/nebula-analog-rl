"""The cost ladder with corner counts measured in SPICE, not on the surrogate.

    python scripts/spice_ladder.py                  # grids + refine + policy
    python scripts/spice_ladder.py --de             # ...and DE (~45 min)
    python scripts/spice_ladder.py --samples 2500   # tighter grid estimates

`sweep_cost.py` counts corner simulations on the surrogate and multiplies by
SPICE's measured per-corner time.  That is a hybrid, and validating it showed
the hybrid is optimistic: on `ihp130`, ngspice lets 4.3x more designs through
the nominal corner than the `generic130` surrogate does, and every one of those
survivors then buys 20 more corners.

Two kinds of row need two different treatments.

**Grids** are a fixed population, so a random sample of grid points measures the
nominal survival rate directly and the corner count rescales exactly:

    corner sims = N + N * p_survive * 20

Sampling error is reported as a Wilson interval on `p_survive`, propagated to
the time.  Exhaustively simulating 9.7 million grid points is not on the table;
sampling it is.

**Searches** (DE, coordinate refinement, a trained policy) are trajectories, not
populations.  Their path through the space depends on what the simulator says,
so there is nothing to rescale -- they are simply re-run against ngspice and
`OptResult.n_corner_sims` reports what they actually bought.

Everything here runs on `ihp130`, the only PDK in this repo with real models.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nebula.analytic import analytic_design
from nebula.optimize import Objective, coordinate_refine
from nebula.pdk import corner_set, get_pdk
from nebula.sim.base import EvalContext, make_backend
from nebula.sim.evaluator import DesignEvaluator
from nebula.specs import pcie_gen2_ctle

SPICE_PER_CORNER = 0.18          # s, measured; see sweep_cost.py
FIVE = ["w1", "rs", "cs", "rd", "itail"]
N_FULL_CORNERS = 21


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def pretty(sec: float) -> str:
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.1f} min"
    if sec < 86400:
        return f"{sec / 3600:.1f} h"
    if sec < 86400 * 400:
        return f"{sec / 86400:.1f} days"
    return f"{sec / 86400 / 365.25:.2f} years"


class Ladder:
    def __init__(self, workers: int = 14):
        self.sheet = pcie_gen2_ctle()
        self.pdk = get_pdk("ihp130")
        self.ctx = EvalContext(pdk=self.pdk, operating=self.sheet.operating)
        self.space = self.ctx.space
        self.workers = workers
        self.nom = corner_set("nominal", vdd_nom=self.sheet.operating.vdd,
                              vdd_tol=self.pdk.vdd_tol)[0]

    # -- grid populations -------------------------------------------------- #
    def grid_points(self, knobs, pts, n, seed):
        """Random distinct points of the knobs x pts grid, others at default."""
        rng = random.Random(seed)
        base = self.space.default()
        total = pts ** len(knobs)
        n = min(n, total)
        seen, out = set(), []
        while len(out) < n:
            idx = tuple(rng.randrange(pts) for _ in knobs)
            if idx in seen:
                continue
            seen.add(idx)
            out.append(self.space.clip(dict(base, **{
                nm: self.space[nm].from_unit(i / (pts - 1))
                for nm, i in zip(knobs, idx, strict=True)})))
        return out

    def local_box_points(self, n, seed, frac=0.40, pts=5):
        rng = random.Random(seed)
        a = analytic_design(self.sheet, self.ctx)
        seen, out = set(), []
        while len(out) < min(n, pts ** len(FIVE)):
            idx = tuple(rng.randrange(pts) for _ in FIVE)
            if idx in seen:
                continue
            seen.add(idx)
            out.append(self.space.clip(dict(a, **{
                nm: self.space[nm].clip(a[nm] * (1 + frac * (2 * i / (pts - 1) - 1)))
                for nm, i in zip(FIVE, idx, strict=True)})))
        return out

    def survival(self, designs):
        """Fraction of `designs` meeting every spec at the nominal corner."""
        W = self.workers
        backends = [make_backend("ngspice", self.ctx, max_workers=1)
                    for _ in range(W)]

        def job(i_d):
            i, d = i_d
            try:
                m = backends[i % W].evaluate(d, self.nom)
            except Exception:                                  # noqa: BLE001
                return False
            if not m.valid:
                return False
            return all(v >= 0.0 for v in self.sheet.margins(m.as_dict()).values())

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=W) as ex:
            ok = sum(ex.map(job, enumerate(designs)))
        dt = time.perf_counter() - t0
        for b in backends:
            b.close()
        return ok, len(designs), dt

    def grid_row(self, label, designs_total, points, seed=0):
        k, n, dt = self.survival(points)
        p = k / n
        lo, hi = wilson(k, n)
        sims = designs_total * (1 + p * (N_FULL_CORNERS - 1))
        s_lo = designs_total * (1 + lo * (N_FULL_CORNERS - 1))
        s_hi = designs_total * (1 + hi * (N_FULL_CORNERS - 1))
        return dict(label=label, designs=designs_total, sampled=n, survived=k,
                    p=p, p_lo=lo, p_hi=hi, corner_sims=sims,
                    sims_lo=s_lo, sims_hi=s_hi,
                    spice=sims * SPICE_PER_CORNER,
                    spice_lo=s_lo * SPICE_PER_CORNER,
                    spice_hi=s_hi * SPICE_PER_CORNER,
                    naive=designs_total * N_FULL_CORNERS * SPICE_PER_CORNER,
                    sample_seconds=dt)

    # -- searches, run for real ------------------------------------------- #
    def signoff_margin(self, design):
        ev = DesignEvaluator(make_backend("ngspice", self.ctx,
                                          max_workers=self.workers),
                             self.sheet, self.ctx, stage="full")
        res = ev.signoff(design, stage="full")
        ev.close()
        return res.min_margin, res.all_met

    def refine_row(self):
        obj = Objective(self.sheet, self.ctx, "ngspice", stage="fast")
        t0 = time.perf_counter()
        d0 = analytic_design(self.sheet, self.ctx)
        obj(d0)
        d1, _ = coordinate_refine(d0, obj, self.space)
        best = obj.best_design or d1
        n, sims = obj.n_evals, int(obj.evaluator.stats()["corner_sims"])
        obj.close()
        wall = time.perf_counter() - t0
        margin, ok = self.signoff_margin(best)
        return dict(label="analytic + coordinate refine", designs=n,
                    corner_sims=sims, spice=wall, measured_wall=True,
                    margin=margin, all_met=ok)

    def de_row(self, pop=50, generations=59):
        from nebula.optimize import differential_evolution
        t0 = time.perf_counter()
        r = differential_evolution(self.sheet, self.ctx, pop_size=pop,
                                   generations=generations, backend="ngspice",
                                   seed=0, stage="fast")
        wall = time.perf_counter() - t0
        margin, ok = self.signoff_margin(r.design)
        return dict(label="differential evolution", designs=r.n_evals,
                    corner_sims=r.n_corner_sims, spice=wall, measured_wall=True,
                    margin=margin, all_met=ok)

    def policy_row(self, model):
        from nebula.train import run_policy
        t0 = time.perf_counter()
        out = run_policy(model, self.sheet, self.ctx, backend="ngspice")
        wall = time.perf_counter() - t0
        if not out["design"]:
            return None
        margin, ok = self.signoff_margin(out["design"])
        s = out["stats"]
        return dict(label="trained policy, inference",
                    designs=int(s["design_evals"]),
                    corner_sims=int(s["corner_sims"]), spice=wall,
                    measured_wall=True, margin=margin, all_met=ok)


HDR = "{label:<36}{designs:>11}{sims:>14}{spice:>12}{note:>26}"


def show(r):
    note = ""
    if r.get("measured_wall"):
        note = f"measured; margin {r['margin']:+.3f}"
    elif "p" in r:
        note = f"{r['survived']}/{r['sampled']} survive nominal"
    print(HDR.format(label=r["label"],
                     designs=f"{r['designs']:,}",
                     sims=f"{r['corner_sims']:,.0f}",
                     spice=pretty(r["spice"]),
                     note=note))
    if "p_lo" in r:
        ci = f"[{pretty(r['spice_lo'])} .. {pretty(r['spice_hi'])}]"
        print(f"{'':<36}{'':>11}{'95% CI':>14}{ci:>12}"
              f"{f'p = {100*r[chr(112)]:.1f}%':>26}".replace(
                  f"p = {100*r['p']:.1f}%", f"p = {100*r['p']:.1f}% survive nominal"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--de", action="store_true", help="also re-run DE (~45 min)")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--json", type=str, default=None)
    ap.add_argument("--grids-only", action="store_true")
    args = ap.parse_args()

    lad = Ladder(args.workers)
    out = []
    print()
    print(HDR.format(label="route", designs="designs", sims="corner sims",
                     spice="real SPICE", note=""))
    print("-" * 99)

    grids = [
        ("exhaustive grid, 10 knobs, 5 pts", 9765625, lad.space.names, 5),
        ("exhaustive grid, 10 knobs, 3 pts", 59049, lad.space.names, 3),
        ("exhaustive grid, 5 knobs, 9 pts", 59049, FIVE, 9),
        ("exhaustive grid, 5 knobs, 7 pts", 16807, FIVE, 7),
    ]
    for i, (label, total, knobs, pts) in enumerate(grids):
        pts_list = lad.grid_points(knobs, pts, args.samples, seed=i)
        r = lad.grid_row(label, total, pts_list)
        out.append(r)
        show(r)

    r = lad.grid_row("local sweep ±40% on 5 knobs, 5 pts", 3125,
                     lad.local_box_points(args.samples, seed=99))
    out.append(r)
    show(r)

    if not args.grids_only:
        if args.de:
            d = lad.de_row()
            out.append(d)
            show(d)
        if args.model:
            p = lad.policy_row(args.model)
            if p:
                out.append(p)
                show(p)
        f = lad.refine_row()
        out.append(f)
        show(f)

    print()
    print("Grid rows: corner sims = N + N*p*20, p measured in ngspice on a random")
    print("sample of that grid; time = corner sims x 180 ms. Search rows: re-run")
    print("against ngspice, wall clock and corner count both measured.")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
