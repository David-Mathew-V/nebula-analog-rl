"""One-take showcase run: spec sheet in, signed-off schematic out.

Written to be *recorded*.  Every stage prints a banner, pauses long enough to
be read on video, and reports its own wall clock; the run ends with a timing
table you can paste straight into a report.

    python scripts/showcase.py                 # full run, ~3 minutes
    python scripts/showcase.py --pause 3       # slower, easier to read
    python scripts/showcase.py --no-train      # skip RL, ~40 seconds
    python scripts/showcase.py --steps 30000   # longer training

Recording on Windows:

* **Xbox Game Bar** -- Win+G, "Record", captures the focused window to MP4.
  Built in, no install, good enough for a submission.
* **ScreenToGif** -- free, purpose-built for terminals, exports GIF or MP4 and
  lets you trim frames afterwards.  The better choice if you want a GIF in a
  README.
* **OBS Studio** -- if you want a webcam inset or a voiceover.

Before you hit record: maximise the terminal, raise the font size to ~16 pt,
and use a dark theme.  A 120x35 terminal reads well at 1080p.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BAR = "=" * 78


def banner(n: int, total: int, title: str, why: str, pause: float) -> None:
    print(f"\n{BAR}\n[{n}/{total}]  {title}\n{'-' * 78}\n  {why}\n{BAR}\n", flush=True)
    time.sleep(pause)


def run(cmd: list[str], pause: float, tail: int | None = None) -> float:
    print(f"$ {' '.join(cmd)}\n", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=tail is not None, text=True)
    dt = time.perf_counter() - t0
    if tail is not None:
        lines = (proc.stdout or "").splitlines()
        print("\n".join(lines[-tail:]), flush=True)
    print(f"\n  ... {dt:.1f} s\n", flush=True)
    time.sleep(pause)
    return dt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pause", type=float, default=2.0,
                    help="seconds to hold each banner (default 2)")
    ap.add_argument("--steps", type=int, default=12000, help="SAC training steps")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--no-train", action="store_true", help="skip the RL stage")
    args = ap.parse_args()

    py = [sys.executable, "-m", "nebula"]
    p = args.pause
    times: dict[str, float] = {}
    total = 6 if args.no_train else 8

    print(f"\n{BAR}\n  NEBULA -- RL-driven analog equaliser design\n"
          f"  PCIe Gen2 5 Gb/s CTLE + 1-tap DFE, 130 nm\n{BAR}", flush=True)
    time.sleep(p)

    # ------------------------------------------------------------------ #
    banner(1, total, "The spec sheet",
           "Eight specs and an operating point. This is the only input.", p)
    times["spec sheet"] = run(py + ["specs"], p)

    banner(2, total, "Evaluation throughput",
           "How fast one design can be scored -- this is what makes RL affordable.", p)
    times["benchmark"] = run(py + ["bench", "-n", "3000", "--stage", "fast"], p, tail=12)

    banner(3, total, "Analytic first cut, then refinement",
           "Closed-form design, refined over the screening corners, signed off at full PVT.", p)
    times["demo (design + 21-corner signoff)"] = run(py + ["demo"], p, tail=14)

    banner(4, total, "Mismatch yield",
           "Corners ask if a slow wafer works. Yield asks if THIS die works.", p)
    times["monte carlo (500 draws)"] = run(
        [sys.executable, "-c", MC_SNIPPET], p)

    banner(5, total, "A different spec sheet, no code changes",
           "8 Gb/s over 12 inches on an 8 mW budget -- same framework, new targets.", p)
    times["custom spec sheet"] = run(
        py + ["demo", "--spec-file", "configs/custom_8g.json", "--out", "out/custom8g"],
        p, tail=8)

    banner(6, total, "Natural language in",
           "The bonus deliverable: a sentence becomes a validated spec sheet.", p)
    times["natural language"] = run(
        py + ["ask", "5 Gb/s CTLE under 10 mW, at least 150 mV of eye", "--no-llm"],
        p, tail=14)

    if not args.no_train:
        banner(7, total, "Reinforcement learning",
               f"SAC, {args.steps} steps, goal-conditioned on the target spec vector.", p)
        times[f"SAC training ({args.steps} steps)"] = run(
            py + ["train", "--steps", str(args.steps), "--n-envs", str(args.n_envs),
                  "--randomize-specs", "--out", "runs/showcase"], p, tail=16)

        banner(8, total, "The trained policy designs",
               "Restarts ranked over the screening corners, then full PVT sign-off.", p)
        times["policy inference"] = run(
            py + ["infer", "--model", "runs/showcase/model.zip"], p, tail=14)

    # ------------------------------------------------------------------ #
    print(f"\n{BAR}\n  TIMING SUMMARY\n{BAR}")
    width = max(len(k) for k in times)
    for k, v in times.items():
        print(f"  {k:<{width}}   {v:8.1f} s")
    print(f"  {'-' * (width + 13)}")
    print(f"  {'TOTAL':<{width}}   {sum(times.values()):8.1f} s")
    print(f"""
  For comparison, an exhaustive sweep of the same 10-knob space at
  10 points per knob is 1.0e10 designs. At a realistic 1.5 s per SPICE
  corner and 21 corners that is about 1.0e4 YEARS.

  Artifacts: out/demo/report.html, out/demo/schematic.svg,
             out/custom8g/, out/ask/, runs/showcase/
{BAR}""", flush=True)
    return 0


MC_SNIPPET = """
import json
from nebula.specs import pcie_gen2_ctle
from nebula.pdk import get_pdk
from nebula.sim.base import EvalContext, make_backend
from nebula.sim.evaluator import DesignEvaluator
from nebula.montecarlo import run_monte_carlo

sheet = pcie_gen2_ctle(); pdk = get_pdk('generic130')
ctx = EvalContext(pdk=pdk, operating=sheet.operating)
ev = DesignEvaluator(make_backend('surrogate', ctx), sheet, ctx, stage='full')
d = json.load(open('out/demo/design.json'))
res = ev.signoff(d, stage='full')
print('  21-corner verdict :', 'PASS' if res.all_met else 'FAIL',
      f'(worst margin {res.min_margin:+.3f})')
mc = run_monte_carlo(d, res.worst, sheet, pdk, n=500, seed=0)
print()
print('  ' + mc.summary().replace(chr(10), chr(10) + '  '))
"""


if __name__ == "__main__":
    raise SystemExit(main())
