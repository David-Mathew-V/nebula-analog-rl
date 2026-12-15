"""End-to-end walkthrough in one file.

    python scripts/quickstart.py

Needs numpy only.  Prints each stage so you can see what the framework does
before deciding which parts you care about.
"""

from __future__ import annotations

import time
from pathlib import Path

from nebula.analytic import analytic_design, coordinate_refine
from nebula.optimize import Objective, compare, comparison_table
from nebula.pdk import Corner, get_pdk
from nebula.signoff import run_signoff
from nebula.sim.base import EvalContext
from nebula.sim.surrogate import SurrogateBackend
from nebula.specs import pcie_gen2_ctle

OUT = Path("out/quickstart")


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def main() -> int:
    sheet = pcie_gen2_ctle()
    ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    corner = Corner(vdd=ctx.operating.vdd)

    rule("1. the problem")
    print(sheet.table())
    print(f"\nchannel loss at Nyquist ({ctx.operating.nyquist/1e9:g} GHz): "
          f"{ctx.channel.insertion_loss_at(ctx.operating.nyquist):.1f} dB")
    ref = ctx.analyzer.reference_eye()
    print(f"unequalised eye: {ref.eye_v*1e3:.0f} mV x {ref.eye_h:.2f} UI "
          f"-- this is what the CTLE has to fix")

    rule("2. evaluation cost")
    sur = SurrogateBackend(ctx)
    d0 = analytic_design(sheet, ctx)
    t0 = time.perf_counter()
    n = 2000
    for _ in range(n):
        sur.evaluate(d0, corner)
    dt = time.perf_counter() - t0
    print(f"surrogate: {n/dt:,.0f} evaluations/s ({dt/n*1e6:.0f} us each)")
    print("a PRBS-transient SPICE evaluation of the same design is ~10 s,")
    print("which is why the eye comes from peak distortion analysis instead")

    rule("3. analytic first cut")
    # Search over the screening corners, not just nominal: a design tuned at
    # nominal alone reliably fails full PVT on linearity, because the headroom
    # that sets HD3 collapses at low VDD and high temperature.
    obj = Objective(sheet, ctx, "surrogate", stage="fast")
    print(f"score {obj(d0):+.3f}")
    print(ctx.space.table(d0))
    print()
    print(sheet.table(obj.best_result.worst.as_dict()))

    rule("4. refinement")
    d1, s1 = coordinate_refine(d0, obj, ctx.space, rounds=8)
    print(f"score {s1:+.3f} after {obj.n_evals} evaluations")
    best = obj.best_design or d1
    print(sheet.table(obj.best_result.worst.as_dict()))
    obj.close()

    rule("5. how the baselines compare")
    print(comparison_table(compare(sheet, ctx, budget=1500, stage="fast")))

    rule("6. sign-off over the full PVT set")
    res = run_signoff(best, sheet, ctx, backend="surrogate", stage="full", outdir=OUT)
    print(res.corner_table())
    print()
    print(sheet.table(res.worst.as_dict()))
    for note in res.notes:
        print(f"\nnote: {note}")
    print(f"\nresult: {'PASS' if res.all_met else 'FAIL'}")
    print(f"artifacts: {OUT.resolve()}")
    print(f"  open {OUT / 'report.html'}")

    rule("7. next steps")
    print("  python -m nebula train --steps 200000 --randomize-specs")
    print("  python -m nebula infer --model runs/sac/model.zip")
    print("  python -m nebula signoff --design out/quickstart/design.json \\")
    print("         --backend ngspice --pdk sky130   (needs ngspice + PDK_ROOT)")
    return 0 if res.all_met else 1


if __name__ == "__main__":
    raise SystemExit(main())
