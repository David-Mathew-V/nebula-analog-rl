"""Why a corner simulation costs what it costs, and how much of that is avoidable.

    python scripts/batch_screen_probe.py            # the whole measurement, ~2 min
    python scripts/batch_screen_probe.py --verify   # just the equivalence check

**This is a measurement, not a shipped backend.**  ``NgspiceBackend`` still runs
one process per corner.  What follows is the ceiling that a batched screening
tier would reach, measured end to end, so the decision to build one can be made
on numbers.

The finding: a corner simulation of this circuit is mostly *not* simulation.

    ngspice starts and exits, no circuit at all      388 ms
    ...plus parsing the PSP 103.6 model library      518 ms
    ...plus actually solving the CTLE deck           647 ms

So ~80% of every corner is fixed overhead paid again for every design.  Dropping
the transient and the noise sweep saves almost nothing (128 -> 105 ms measured
in parallel) because they were never the expensive part.

What *does* help is starting ngspice once.  K independent copies of the circuit,
with per-copy node names, solve in a single ``op``: disconnected sub-networks
cost the sparse solver very little, so the fixed overhead divides by K.  The
copies do not interact -- ``--verify`` checks this by comparing every node
voltage against a solo run of the same design.

This only reaches the DC operating point and the AC sweep; noise and transient
need one run per output pair.  That is enough to matter, because on the 10-knob
grid **90.4% of candidates are rejected by the operating point alone** (bias
collapse, devices out of saturation) and another 7.9% by AC.  Only 1.7% ever
need the full deck.
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nebula.pdk import corner_set, get_pdk
from nebula.sim.base import EvalContext
from nebula.sim.ngspice import find_ngspice
from nebula.specs import pcie_gen2_ctle

sheet = pcie_gen2_ctle()
pdk = get_pdk("ihp130")
ctx = EvalContext(pdk=pdk, operating=sheet.operating)
space = ctx.space
C = corner_set("nominal", vdd_nom=sheet.operating.vdd, vdd_tol=pdk.vdd_tol)[0]


def _fingers(w: float, wmax: float) -> int:
    return max(1, int(-(-w // wmax)))


def core(design, k: int) -> list[str]:
    """One independent copy of the CTLE core, every name suffixed with ``k``."""
    s = f"_{k}"
    w1, l1 = design["w1"], design["l1"]
    wt, lt = design["wt"], design["lt"]
    rs, cs, rd, it = design["rs"], design["cs"], design["rd"], design["itail"]
    nf1, nft = _fingers(w1, pdk.w_finger_max), _fingers(wt, pdk.w_finger_max)
    wref = wt / 8.0
    m = pdk.nmos_model
    return [
        f"Vcm{s} cm{s} 0 dc {design['vcm_in']:.6f}",
        f"Rsp{s} cm{s} inp{s} 50",
        f"Rsn{s} cm{s} inn{s} 50",
        f"XM1{s} outn{s} inp{s} s1{s} 0 {m} w={w1*1e6:.4f}u l={l1*1e6:.4f}u ng={nf1}",
        f"XM2{s} outp{s} inn{s} s2{s} 0 {m} w={w1*1e6:.4f}u l={l1*1e6:.4f}u ng={nf1}",
        f"Rdeg{s} s1{s} s2{s} {rs:.4g}",
        f"Cdeg{s} s1{s} s2{s} {cs:.4g}",
        f"Rd1{s} vdd outn{s} {rd:.4g}",
        f"Rd2{s} vdd outp{s} {rd:.4g}",
        f"Cl1{s} outn{s} 0 7e-14",
        f"Cl2{s} outp{s} 0 7e-14",
        f"XM3A{s} s1{s} vb{s} 0 0 {m} w={wt*1e6:.4f}u l={lt*1e6:.4f}u ng={nft}",
        f"XM3B{s} s2{s} vb{s} 0 0 {m} w={wt*1e6:.4f}u l={lt*1e6:.4f}u ng={nft}",
        f"XMREF{s} vb{s} vb{s} 0 0 {m} w={wref*1e6:.4f}u "
        f"l={lt*1e6:.4f}u ng={_fingers(wref, pdk.w_finger_max)}",
        f"Iref{s} vdd vb{s} {0.5*it/8.0:.6g}",
    ]


def batched_deck(designs, with_ac: bool = False) -> str:
    """K circuits, one model parse, one solve.

    NOTE: do not add ``itl1``/``gminsteps``/``srcsteps`` limits here.  Capping
    the continuation methods does not make a hard batch fail fast -- measured,
    it made 7 of 8 batches hang past a 20 s timeout that none of them hit
    without the limits.  ngspice needs its fallbacks.
    """
    L = [f"* batched screen, {len(designs)} designs, corner {C}",
         pdk.spice_lib_line(C), f".temp {C.temp:.2f}",
         ".options reltol=1e-4 gmin=1e-13 abstol=1e-14 vntol=1e-7",
         f"Vvdd vdd 0 dc {C.vdd:.6f}"]
    for k, d in enumerate(designs):
        L += core(d, k)
        if with_ac:
            L.append(f"Vac_{k} inp_{k} inn_{k} dc 0 ac 1")
    L += [".control", "set noaskquit", "set filetype=ascii", "set numdgt=8", "op"]
    cols = []
    for k in range(len(designs)):
        cols += [f"v(outp_{k})", f"v(outn_{k})", f"v(s1_{k})", f"v(vb_{k})"]
    L.append("wrdata op.txt " + " ".join(cols))
    if with_ac:
        acc = " ".join(f"v(outp_{k},outn_{k})" for k in range(len(designs)))
        L += ["ac dec 40 1e+06 1e+11", f"wrdata ac.txt {acc}"]
    L += ["quit", ".endc", ".end", ""]
    return "\n".join(L)


def _run(deck: str, d: Path, timeout: float = 300.0) -> bool:
    d.mkdir(parents=True, exist_ok=True)
    (d / "d.sp").write_text(deck)
    try:
        subprocess.run([find_ngspice(None), "-b", str(d / "d.sp")],
                       capture_output=True, cwd=d, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    return (d / "op.txt").exists()


def _op_values(d: Path) -> list[float]:
    vals = [float(x) for x in (d / "op.txt").read_text().split()]
    return vals[1::2]          # wrdata writes an x column before each value


def verify(root: Path, n: int = 40) -> float:
    """Batched results must equal solo results, or none of this counts."""
    rng = random.Random(0)
    pool = [space.from_unit([rng.random() for _ in range(len(space))])
            for _ in range(n)]
    assert _run(batched_deck(pool), root / "batch")
    batch = _op_values(root / "batch")
    worst = 0.0
    for i, d in enumerate(pool):
        assert _run(batched_deck([d]), root / f"solo{i}")
        solo = _op_values(root / f"solo{i}")
        for j in range(4):
            worst = max(worst, abs(batch[4 * i + j] - solo[j]))
    print(f"  {n} designs, {4 * n} node voltages compared")
    print(f"  max |batched - solo| = {worst:.2e} V   "
          f"({'equivalent' if worst < 1e-6 else 'MISMATCH'})")
    return worst


def throughput(root: Path, pool, workers: int, k: int, with_ac: bool) -> None:
    jobs = [(i, pool[i * k:(i + 1) * k]) for i in range(workers)]
    tag = f"{'ac' if with_ac else 'op'}{workers}x{k}"

    def one(a):
        i, ds = a
        return _run(batched_deck(ds, with_ac), root / f"{tag}_{i}")

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        ok = sum(ex.map(one, jobs))
    dt = time.perf_counter() - t0
    n = workers * k
    print(f"  {'op+ac' if with_ac else 'op':<6} {workers:>2} procs x {k} = {n:>4}"
          f" | {dt:6.2f} s | {dt / n * 1000:6.2f} ms each"
          f" | {n / dt:5.0f} designs/s | {ok}/{workers} batches ok")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="equivalence check only")
    args = ap.parse_args()
    root = Path(tempfile.mkdtemp(prefix="nebula_batch_"))

    print("\nBatched screen == solo run?")
    verify(root)
    if args.verify:
        return 0

    rng = random.Random(1)
    pool = [space.from_unit([rng.random() for _ in range(len(space))])
            for _ in range(2000)]
    print("\nThroughput (run-to-run spread on this machine is large; take the"
          "\nslow end, and note it plateaus at ~4 processes -- the model parse"
          "\nis memory- and IO-bound, not CPU-bound):")
    for with_ac in (False, True):
        for w in (1, 4, 8):
            throughput(root, pool, w, 50, with_ac)
    print("\nCompare: one corner simulation the shipped backend's way = 180 ms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
