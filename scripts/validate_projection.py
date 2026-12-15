"""Does the surrogate's rejection split survive contact with SPICE?

The 40-minute projection rests on a ratio measured only on the surrogate: of the
designs that fail at the nominal corner, 90.4% are invalid at the DC operating
point, 7.9% more fail an AC spec, and only 1.7% need noise or transient.  If
SPICE rejects a different mix -- in particular if more designs survive the DC
screen -- the middle tier grows and so does the projection.

This samples the ACTUAL grid the claim is about (10 knobs, 3 points, 59,049
designs), evaluates the same designs both ways at the nominal corner, and
compares.  It also reports how often ngspice's noise/HD3 measurement came back
non-finite and was patched from the surrogate, because those designs are not
independent evidence about the slowest category.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from nebula.pdk import corner_set, get_pdk
from nebula.sim.base import EvalContext, make_backend
from nebula.specs import pcie_gen2_ctle

DC = {"power", "area"}
AC = {"dc_gain_db", "peaking_db", "fpeak", "bw_3db"}
SLOW = {"hd3_db", "noise_rms", "eye_v", "eye_h"}

LABELS = ["invalid at DC (bias/headroom)", "fails a DC spec", "fails an AC spec",
          "fails only noise/transient", "passes nominal"]


def classify(sheet, m) -> str:
    if not m.valid:
        return LABELS[0]
    margins = sheet.margins(m.as_dict())
    bad = {k for k, v in margins.items() if v < 0.0}
    if not bad:
        return LABELS[4]
    if bad & DC:
        return LABELS[1]
    if bad & AC:
        return LABELS[2]
    if bad & SLOW:
        return LABELS[3]
    return "other"


def grid_sample(space, n: int, seed: int):
    """Uniform sample WITHOUT materialising all 59,049 points."""
    rng = random.Random(seed)
    names = space.names
    out = []
    seen = set()
    while len(out) < n:
        idx = tuple(rng.randrange(3) for _ in names)
        if idx in seen:
            continue
        seen.add(idx)
        out.append(space.clip({nm: space[nm].from_unit(i / 2.0)
                               for nm, i in zip(names, idx, strict=True)}))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--escalation", action="store_true",
                    help="also measure nominal -> 5-corner -> full PVT survival")
    args = ap.parse_args()

    sheet = pcie_gen2_ctle()
    sur_ctx = EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)
    ng_ctx = EvalContext(pdk=get_pdk("ihp130"), operating=sheet.operating)
    designs = grid_sample(sur_ctx.space, args.n, args.seed)

    nom_s = corner_set("nominal", vdd_nom=sheet.operating.vdd,
                       vdd_tol=sur_ctx.pdk.vdd_tol)[0]
    nom_n = corner_set("nominal", vdd_nom=sheet.operating.vdd,
                       vdd_tol=ng_ctx.pdk.vdd_tol)[0]

    # ---- surrogate ------------------------------------------------------ #
    sb = make_backend("surrogate", sur_ctx)
    t0 = time.perf_counter()
    sur = [classify(sheet, sb.evaluate(d, nom_s)) for d in designs]
    t_sur = time.perf_counter() - t0
    sb.close()

    # ---- ngspice -------------------------------------------------------- #
    W = args.workers
    backends = [make_backend("ngspice", ng_ctx, max_workers=1) for _ in range(W)]
    patched = Counter()

    def job(i_d):
        i, d = i_d
        try:
            m = backends[i % W].evaluate(d, nom_n)
        except Exception as exc:                      # noqa: BLE001
            return f"ngspice error: {type(exc).__name__}", False
        fb = ("surrogate fallback" in str(m.extra.get("noise_source", ""))
              or "surrogate fallback" in str(m.extra.get("hd3_source", "")))
        return classify(sheet, m), fb

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=W) as ex:
        rows = list(ex.map(job, enumerate(designs)))
    t_ng = time.perf_counter() - t0
    for b in backends:
        b.close()
    ng = [r[0] for r in rows]
    for lab, fb in rows:
        if fb:
            patched[lab] += 1

    # ---- report --------------------------------------------------------- #
    n = len(designs)
    cs, cn = Counter(sur), Counter(ng)
    print(f"\nsampled {n:,} of the 59,049 grid points  "
          f"(surrogate {t_sur:.1f} s, ngspice {t_ng:.1f} s = "
          f"{t_ng / n * 1000:.0f} ms/design at {W} workers)\n")
    print(f"{'category':<32}{'surrogate':>12}{'ngspice':>12}")
    print("-" * 56)
    for lab in LABELS + ["other"]:
        a, b = cs.get(lab, 0), cn.get(lab, 0)
        if a or b:
            print(f"{lab:<32}{a:>7,} {100*a/n:4.1f}%{b:>7,} {100*b/n:4.1f}%")
    for lab in sorted(set(cn) - set(LABELS) - {"other"}):
        print(f"{lab:<32}{'':>12}{cn[lab]:>7,} {100*cn[lab]/n:4.1f}%")

    def screenable(c):
        return c.get(LABELS[0], 0) + c.get(LABELS[1], 0) + c.get(LABELS[2], 0)

    print()
    print(f"{'rejectable by a DC+AC screen':<32}"
          f"{screenable(cs):>7,} {100*screenable(cs)/n:4.1f}%"
          f"{screenable(cn):>7,} {100*screenable(cn)/n:4.1f}%")
    need_full = n - screenable(cn) - cn.get(LABELS[4], 0)
    print(f"{'need the full nominal deck':<32}{'':>12}"
          f"{need_full:>7,} {100*need_full/n:4.1f}%")
    if args.escalation:
        escalation(args)

    agree = sum(1 for a, b in zip(sur, ng, strict=True) if a == b)
    print(f"\nper-design agreement between the two models: "
          f"{agree:,}/{n:,} = {100*agree/n:.1f}%")
    if patched:
        print("\nngspice noise/HD3 patched from the surrogate (not independent "
              "evidence):")
        for lab, c in patched.most_common():
            print(f"  {lab:<32}{c:>7,}")
    return 0





def escalation(args) -> int:
    sheet = pcie_gen2_ctle()
    ctx = EvalContext(pdk=get_pdk("ihp130"), operating=sheet.operating)
    designs = grid_sample(ctx.space, args.n, args.seed)
    vdd, tol = sheet.operating.vdd, ctx.pdk.vdd_tol
    nom = corner_set("nominal", vdd_nom=vdd, vdd_tol=tol)
    fast = corner_set("fast", vdd_nom=vdd, vdd_tol=tol)
    full = corner_set("full", vdd_nom=vdd, vdd_tol=tol)

    W = args.workers
    backends = [make_backend("ngspice", ctx, max_workers=1) for _ in range(W)]
    sims = 0

    def met(i, d, corners):
        """True if the design meets every spec at every corner in `corners`."""
        nonlocal sims
        be = backends[i % W]
        for c in corners:
            sims += 1
            try:
                m = be.evaluate(d, c)
            except Exception:                              # noqa: BLE001
                return False
            if not m.valid:
                return False
            if any(v < 0.0 for v in sheet.margins(m.as_dict()).values()):
                return False
        return True

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=W) as ex:
        surv_nom = [d for d, ok in
                    zip(designs, ex.map(lambda a: met(a[0], a[1], nom),
                                        enumerate(designs)), strict=True) if ok]
    t_nom = time.perf_counter() - t0
    print(f"nominal          : {len(surv_nom):>5,} / {len(designs):,} survive "
          f"({100*len(surv_nom)/len(designs):.1f}%)   [{t_nom:.0f} s]")

    rest = [c for c in fast if c not in nom]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=W) as ex:
        surv_fast = [d for d, ok in
                     zip(surv_nom, ex.map(lambda a: met(a[0], a[1], rest),
                                          enumerate(surv_nom)), strict=True) if ok]
    t_fast = time.perf_counter() - t0
    print(f"5-corner screen  : {len(surv_fast):>5,} / {len(surv_nom):,} survive "
          f"({100*len(surv_fast)/max(len(surv_nom),1):.1f}%)   [{t_fast:.0f} s]")

    rest2 = [c for c in full if c not in fast]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=W) as ex:
        surv_full = [d for d, ok in
                     zip(surv_fast, ex.map(lambda a: met(a[0], a[1], rest2),
                                           enumerate(surv_fast)), strict=True) if ok]
    t_full = time.perf_counter() - t0
    print(f"full 21-corner   : {len(surv_full):>5,} / {len(surv_fast):,} survive "
          f"({100*len(surv_full)/max(len(surv_fast),1):.1f}%)   [{t_full:.0f} s]")

    for b in backends:
        b.close()
    n = len(designs)
    scale = 59049 / n
    print(f"\ncorner sims on the sample: {sims:,}   wall {t_nom+t_fast+t_full:.0f} s")
    print(f"\nscaled to the full 59,049-design grid (x{scale:.1f}):")
    print(f"  survive nominal        {len(surv_nom)*scale:>9,.0f}")
    print(f"  survive 5-corner       {len(surv_fast)*scale:>9,.0f}")
    print(f"  pass full PVT          {len(surv_full)*scale:>9,.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
