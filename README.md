# Nebula — RL-driven analog equaliser design

Automated schematic-level design of a **CTLE + 1-tap DFE** receive equaliser for
**PCIe Gen2 (5.0 Gb/s NRZ)** in a **130 nm** PDK, using reinforcement learning
in the loop with a SPICE simulator.

You give it a spec sheet. It gives you a sized schematic, the resulting specs
across PVT, and the netlist that proves it.

`peaking_db` and `fpeak` can also be pinned to a **setpoint** — a specific
boost and peak frequency the run must hit, not merely a value somewhere in the
allowed range. If the requested pair turns out not to be reachable, the run
says why and returns two constrained alternates instead of a bare failure.

```bash
pip install -e .
python -m nebula demo            # end-to-end, no RL dependencies needed
python -m nebula demo --target-peaking-db 6.2 --target-fpeak-hz 1.9e9
```

## Verified state

Everything below was run on this repository (Python 3.12, NumPy 2.5, CPU only):

| | result |
|---|---|
| `pytest` | **137 collected, 135 pass**; the two older yield tests read `out/demo/design.json`, which currently holds an IHP/ngspice design and needs regenerating for `generic130` |
| `ruff check nebula tests scripts` | clean |
| `python -m nebula demo` | **[new]** all 8 specs met at worst case over all 21 PVT corners **and** the sampled setpoints met at 3.4% / 3.9% (tier `ACCEPTED`), 0.3 s of search |
| `python -m nebula demo --backend ngspice --pdk ihp130` | **[new]** the primary search missed the sampled boost; the feasibility fallback promoted a design at **3.82% / 3.62%** setpoint error with all 8 specs PASS at all 21 corners in real SPICE |
| `python -m nebula ask "..." --no-llm` | **[new]** offline parser binds every clause; design passes all 21 corners on the parsed sheet |
| `python -m nebula bench -n 3000 --stage fast` | 6,238 designs/s; short-circuit skipped 78.9% of corner sims |
| **[new]** mismatch yield, 500 draws | demo design **100%**, 95% CI [99.2, 100.0] |
| **[new]** `signoff --backend ngspice --pdk ihp130 --stage full` | **all 8 specs PASS at all 21 corners in real SPICE**, 3.2 s |
| **[new]** per-design cost, real SPICE, full PVT | **3.66 s** (21 corners, 14-way parallel, ngspice-41 + PSP 103.6); 5.50 s at 4-way |
| `python -m nebula train --steps 200000 --n-envs 8 --randomize-specs` | **[new]** **1,046 s wall clock** (17 min 26 s), 191 fps, 28-core CPU, no GPU; **99% episode success, 4.03 steps to a passing design** — on a curriculum that now varies data rate and channel too |
| `python -m nebula train --steps 30000 --n-envs 8 --randomize-specs` | **[new]** 66.6 s, 573 fps; 6% success, 37 steps per episode |
| `python -m nebula infer` | **[new]** **1.1 s** of rollout (199 evaluations); design passes all 21 corners, worst margin +0.149 in real SPICE |
| `python -m nebula demo --spec-file configs/custom_8g.json` | **[new]** 8 Gb/s, 12 in channel, 8 mW budget -- passes all 21 corners |
| **[new]** full design run against ngspice, end to end | **analytic + refine: 99 designs, 495 corner sims, 2.4 min, worst margin +0.158**; policy +0.149 in 16.8 min; DE +0.168 in 1.6 h |
| **[new]** generalisation, 20 unseen spec sheets | **policy 17/20 pass at +0.115 mean margin; analytic+refine 17/20 at +0.082**, and refine ships 6 designs under 0.05 margin where the policy ships none |
| SB3 `check_env` | passes |

The demo design lands at 1.27 mA, 3.41 mW, 5.30 dB of peaking at 1.95 GHz, HD3
−47.1 dBc worst case, eye 430 mV × 0.82 UI, 4.25 kµm², and **[new]** 100% mismatch
yield over 500 draws with 1.20 mV of input-referred offset sigma.

**[new] Setpoint tracking changes what "pass" means.** The demo now samples a
target before it searches: `peaking_db = 8.405 dB`, `fpeak = 1.540 GHz` for
`--seed 0`. The surrogate run lands at 8.121 dB / 1.600 GHz — 3.4% / 3.9%,
inside the 5% hard band, so **PASS** at tier `ACCEPTED` (the 1% ideal tier is
not reached). The ngspice run of the same target is the more useful check: the
primary search stalled at 4.17 dB, the fallback searched again and promoted a
design at 3.82% / 3.62%, and that design then passed all eight specs at all 21
corners in real SPICE.

The RL policy converges on a *different* operating point. **[new]** Re-measured
from the saved artifact (`out/policy/design.json`): 20.8 µm input pair, 329 Ω
degeneration, 4.86 dB of boost at 1.93 GHz, 1.21 mA, 3.16 mW, 3.20 kµm² — a
quarter less area than the demo design, and it also passes all 21 corners.
Its offset sigma is 2.18 mV against the demo design's 1.20 mV, which is the
narrower input pair showing up exactly where Pelgrom says it should; yield is
still 100%, so the trade was worth making.

An earlier edit of this file described that run as "344 nm channel, 1.29 kΩ
degeneration, 11 dB of boost, 1.4 mA, half the area". The artifact on disk does
not match those numbers and the training run that produced them has not been
reproduced here, so the measured figures above replace them.

**[new] The ngspice path is now exercised.** ngspice-41 and the IHP SG13G2 open
PDK are installed, the PSP 103.6 compact models are loaded through OSDI, and the
demo design — sized entirely by the surrogate, against a *different* PDK — passes
all eight specs at all 21 corners in real SPICE. See
[SPICE sign-off](#spice-sign-off).

Still not verified: the LLM front end's online path. No `ANTHROPIC_API_KEY` was
set, so the Claude-backed spec parser is written but unexercised. The offline
rule-based parser and narrator are covered by tests.

---

## **[new]** Design time

The problem statement asks for "significantly lower time than sweeping all MOS,
R, C, L parameter space, with zero human intervention". Measured on this
machine, with 10 knobs and 21 PVT corners:

**[new] The ladder below is measured in ngspice on `ihp130`**, not projected
from the surrogate. Reproduce it with `python scripts/spice_ladder.py --de
--model runs/sac_wide/model.zip`. Two earlier revisions of this table did not
survive checking and are described at the end of this section.

The unit of cost is **one corner simulation** — operating point, AC sweep, noise
and transient in a single deck. Measured here at **180 ms** with the cores kept
busy: 143–185 ms spreading 28 designs over 28 workers, 159–200 ms spreading one
design's 21 corners over 14. Run-to-run spread is about 25%, so the figure used
is the slow end. At the 4 workers used in an earlier revision it is 246–274 ms.

| route | designs | corner sims | real SPICE | best margin |
|---|---|---|---|---|
| exhaustive grid, 10 knobs, 5 pts — *naive* | 9,765,625 | 205,078,125 | **1.17 years** | ≥ +0.134 |
| **…the same grid, short-circuited** | 9,765,625 | **20,703,125** | **43.1 days** | ≥ +0.134 |
| exhaustive grid, 10 knobs, 3 pts — *naive* | 59,049 | 1,240,029 | **2.6 days** | ≥ +0.122 |
| **…the same grid, short-circuited** | 59,049 | **118,098** | **5.9 h** | ≥ +0.122 |
| exhaustive grid, 5 knobs, 9 pts | 59,049 | 120,460 | 6.0 h | ≥ +0.150 |
| exhaustive grid, 5 knobs, 7 pts | 16,807 | 34,062 | 1.7 h | ≥ +0.152 |
| local sweep ±40% on 5 knobs, 5 pts | 3,125 | 3,333 | 10.0 min | *none passed* |
| differential evolution | 3,000 | 15,000 | 1.6 h | **+0.168** |
| trained policy, inference | 705 | 1,373 | 16.8 min | +0.149 |
| **analytic + coordinate refine** | **99** | **495** | **2.4 min** | **+0.158** |

**Read the two kinds of row differently.** Grids are a fixed population, so a
random sample of 1,200–1,500 points measures the nominal survival rate directly
and the corner count rescales exactly as `N + N*p*20`; 95% Wilson intervals on
the four grid times are [38.8, 48.3] days, [5.3, 6.6] h, [5.4, 6.8] h and
[1.5, 1.9] h. Their margins are the best found **in the sample**, so they are
lower bounds — the true grid best is at least that and probably better, and
establishing it exactly is precisely the cost the row is quoting. Searches are
trajectories, not populations: DE, the refiner and the policy were re-run
against ngspice end to end, so their designs, margins and wall clocks are
measured outright.

What the SPICE numbers say that the surrogate's did not:

* **DE wins on margin** at +0.168, and pays 1.6 hours and 30× the corner
  simulations for it. Refinement reaches **+0.158 in 2.4 minutes**.
* **The ±40% local box finds nothing.** Of 1,200 sampled points, 5 survived the
  nominal corner and none passed full PVT — against 142 passing designs on the
  surrogate. The analytic first cut lands in a worse place in `ihp130` than in
  `generic130`, which is exactly the kind of thing a surrogate cannot be trusted
  to tell you.
* **Grid costs are 1.6–1.8× higher than the surrogate implied**, because SPICE
  lets ~5% of grid points through the nominal corner against the surrogate's
  ~1%, and every survivor then buys 20 more corners.

### **[new]** What the RL actually buys

On the ladder above the non-learning route wins: `analytic + coordinate refine`
reaches +0.158 in 495 corner simulations, against the policy's +0.149 in 1,373.
That is worth stating plainly, because it is the obvious question to ask of an
ML submission and the answer is not "the policy wins everywhere".

It wins where it should. The analytic first cut is a square-law approximation
aimed at **one** operating point; the further a spec sheet sits from that point,
the worse a starting design it gives, and refinement is greedy so it inherits
the problem. `scripts/generalize.py` tests exactly that: 20 spec sheets with the
data rate and channel length varied (4–9 Gb/s over 6–14 inches), none of which
either route has seen.

| over 20 unseen sheets | analytic + refine | trained policy |
|---|---|---|
| passes full PVT | 17/20 | **17/20** |
| mean worst-case margin | +0.082 | **+0.115** |
| designs shipped under 0.05 margin | **6/17** | **0/17** |
| mean design evaluations | **107** | 384 |

Equal success rate — but the margins are not equal, and that is the point. On
the hardest sheets refinement gets there on nothing at all:

| sheet | analytic + refine | trained policy |
|---|---|---|
| 7.3 Gb/s, 14.0 in | **+0.000** | +0.058 |
| 7.5 Gb/s, 10.4 in | **+0.001** | +0.124 |
| 8.1 Gb/s, 11.3 in | **+0.001** | +0.109 |
| 8.5 Gb/s, 10.7 in | **+0.002** | +0.084 |
| 7.8 Gb/s, 10.9 in | +0.033 | +0.124 |

A design sitting at +0.000 passes the corner set and would not survive a model
update, a PDK revision or a layout parasitic. The policy does not ship those.

#### It did not work until three things were fixed

The first trained policy was **worse** out of distribution than the baseline:
14/20 against 17/20, at 670 evaluations against 107. The cause was not the
learning algorithm.

1. **The observation could not see the operating point.** `goal_vector` carried
   the eight spec bounds and nothing else, so a 5 Gb/s sheet and an 8 Gb/s sheet
   looked identical to the policy. Randomising the data rate would have made the
   task partially observed and the agent could only have learned an average.
   `SpecSheet.context_vector` now adds Nyquist, the channel's loss at Nyquist,
   and the trace length.
2. **The curriculum never varied the use case.** Training jittered `power`,
   `noise_rms` and `eye_v` only — which leaves every sheet the *same design
   problem*. Measured: the refiner returned an identical +0.123 on all twelve
   in-distribution sheets. `EnvConfig.operating_jitter` now varies data rate and
   channel length, the two things that actually move the problem.
3. **The evaluation context has to move with the sheet.** `EvalContext` derives
   the channel response, FFT grids and pulse spectrum from the operating point
   once, in `__post_init__`. Jittering the data rate without updating it would
   have told the agent the rate changed while still scoring every design against
   the old channel — training on a contradiction. `_retarget` now updates the
   context and backend in place, and the result cache keys include the operating
   point so results from one use case are never reused for another. Keeping the
   backend alive also preserves hybrid calibration and anchor counters across
   operating-point changes.

Retrained on that curriculum: **99% episode success at 4.03 steps**, against the
previous 66% on a materially easier one. Both regressions are pinned by
`test_operating_jitter_moves_the_evaluation_context_too` and
`test_observation_carries_the_operating_point`.

The observation grew from 39 numbers to 42 at that point, so policies trained
before this change no longer load — `runs/sac_200k` is superseded by
`runs/sac_wide`. The later setpoint-tracking block (below) grew it again to 46;
models and replay buffers from the 42-number layout cannot be resumed with the
new observation.

### The surrogate ladder, and why it is still here

`scripts/sweep_cost.py` produces the same routes scored on the surrogate. That
table is what the *search* actually runs on — 6.19 ms per design against
3.7 s — so it is the honest account of why RL is affordable at all. It is not a
prediction of SPICE cost, and the gap between the two is measured above.

### **[new]** Where the days went

Each *naive* row and the **short-circuited** row beneath it are the same search
over the same designs, returning the same verdicts. Only the bookkeeping
differs, and it is worth about **10×** of real simulator time — 2.6 days becomes
5.9 hours, and 1.17 years becomes 43 days.

The nominal corner is a member of *every* corner set, and `Metrics.worst_case`
takes the worst value per spec across corners — so worst case can never be
better than nominal. A design that fails at nominal therefore **cannot** pass
worst case, and the remaining 20 corners cannot change its verdict. Measured in
ngspice on the 10-knob grid, **95.0% of candidates die at the first corner**, so
the grid buys 118,098 corner simulations instead of 1,240,029. (The surrogate
puts that figure at 94.2% and 71,629 — the same mechanism, a more optimistic
survival rate.)

This is an exact early exit, not an approximation, and
`test_short_circuit_is_verdict_exact` pins it: every verdict is identical with
and without it. One boundary the test also pins — the margin reported for a
design that *failed* at nominal is then the nominal margin, not the worst of 21.
That is harmless when ranking a grid, because only passing designs carry a
margin and a passing design never exits early; it is **not** harmless as a
continuous optimiser score, which is a bug this repo has already had once
(`test_objective_does_not_score_on_short_circuited_margins`).

So the honest exhaustive-grid number is **5.9 hours, not 2.6 days**. The
refiner reaches +0.158 in **495 corner simulations**; that grid spends
**118,098** to reach at least +0.122, and DE spends 15,000 to beat both at
+0.168.

### **[new]** How much further the grid rows could go

Measured with `scripts/batch_screen_probe.py`. **A ceiling, not a shipped
result**: `NgspiceBackend` runs one process per corner and the ladder above is
what the code does. It is recorded because the headroom is large — and because
the first version of this section claimed **40 minutes** and validating that
claim disproved it. Both the wrong number and the reason are kept.

A corner simulation of this circuit is mostly not simulation:

| | serial wall clock |
|---|---|
| ngspice starts and exits, no circuit at all | 388 ms |
| …plus parsing the PSP 103.6 model library | 518 ms |
| …plus actually solving the CTLE deck | 647 ms |

About **80% of every corner is fixed overhead**, paid again per design. Removing
work from the deck does not help — dropping the transient *and* the noise sweep
took 128 ms to 105 ms, because they were never the expensive part. What helps is
starting ngspice once: K circuit copies with per-copy node names solve in a
single `op`, so the overhead divides by K. Batched and solo node voltages agree
to **1 nV** over 160 comparisons, so the copies genuinely do not interact.

| screen | per design |
|---|---|
| one process per corner (what ships today) | 180 ms |
| batched, DC only | 14–74 ms |
| batched, DC + AC | 22–29 ms |

Throughput plateaus at about four processes — the model parse is memory- and
IO-bound, not CPU-bound — and run-to-run spread is wide, so 30 ms is the honest
figure. Applied to the 59,049-design grid, with the survival rates measured in
ngspice:

| scheme | corner sims | real SPICE |
|---|---|---|
| A. the ladder row above (short-circuit only) | 118,098 | **5.9 h** |
| B. + corner escalation (nominal → 5 → 21) | 96,327 | 4.8 h |
| C. B + batched DC+AC screen | 40,112 + 59,049 screens | **2.5 h** |

So batching is worth about **2.4×**, not the 5.4× claimed before it was checked.

#### The claim that did not survive

The 40-minute figure multiplied the batch measurements by a rejection split
taken **from the surrogate**. Re-measured on 2,500 real grid points in ngspice
(`scripts/validate_projection.py`, 674 s of simulation):

| of 59,049 grid points | surrogate | ngspice |
|---|---|---|
| rejectable by a DC+AC screen | 98.4% | **95.2%** |
| survive the nominal corner | 629 | **2,716** |
| survive the 5-corner screen | 10 | **1,464** |
| pass full PVT | 10 | **1,464** |

The load-bearing assumption held: a DC+AC screen really does throw out ~95% of
candidates. What did not hold is everything downstream. SPICE lets **4.3× more
designs through the nominal corner** and **146× more through full PVT**, so the
expensive tiers stop being a rounding error and start dominating. The
composition changed too: a DC-only screen rejects 90.2% on the surrogate but
only **40.2%** in SPICE, so AC is not optional in the batch.

That same measurement is why the ladder above is now built from SPICE survival
rates rather than surrogate ones.

Two practical caveats for anyone building the batched tier. A batch shares a
convergence context, so one pathological design can drag its whole batch —
production code needs a timeout and split-and-retry. And do **not** try to make
bad batches fail fast with `itl1`/`gminsteps`/`srcsteps` limits: measured, that
hung 7 of 8 batches past a 20 s timeout that none of them hit without the
limits. ngspice needs its fallbacks.

**[new]** Training is the one-off: **392 s for 200k steps**, after which each new
spec sheet costs **6.5 s**. What those steps buy is visible in the episode
statistics — at 30k steps the agent succeeds in 6% of episodes and takes 37
moves; at 200k it succeeds in **66%** and takes **4.1 moves**. It has stopped
searching and started *designing*.

| route | power | area | eye_v | worst margin | yield |
|---|---|---|---|---|---|
| analytic + refine | 3.41 mW | 4.25 kµm² | 430 mV | +0.123 | 100% |
| SAC 30k steps | 1.87 mW | 2.87 kµm² | 105 mV | +0.026 | 100% |
| SAC 200k steps | 3.95 mW | 4.23 kµm² | 567 mV | +0.122 | 100% |

The under-trained policy finds the *cheapest* design and the well-trained one
finds the *safest*, which is the reward behaving exactly as specified: once
every spec passes, surplus reward goes to margin before it goes to power. The
30k design passes on a 26-millimargin and 105 mV of eye; the 200k design gives
up 2 mW to sit 567 mV clear. A designer asked to pick would pick the second.

### **[new]** What an unrestricted sweep actually does

**These are surrogate numbers** — the point here is the *shape* of what a grid
finds at each budget, which needs every point evaluated. For what any of it
costs in a real simulator, see the SPICE ladder above.

Sweeping each knob across its **full declared range** (log-spaced, no anchor
point), scored at full PVT. Passing means all 8 specs met at all 21 corners:

| sweep | designs | corner sims | passing | best margin |
|---|---|---|---|---|
| 5 knobs, 3 pts | 243 | 323 | 0 | — |
| 5 knobs, 5 pts | 3,125 | 3,965 | 0 | — |
| 5 knobs, 7 pts | 16,807 | 20,167 | 3 | +0.079 |
| 5 knobs, 9 pts | 59,049 | 70,069 | 9 | +0.092 |
| **all 10 knobs, 3 pts** | 59,049 | 71,629 | 10 | +0.026 |
| **analytic + coordinate refine** | **100** | **500** | 1 | **+0.123** |

And the honest version of the headline, measured rather than asserted: **a grid
does eventually win on margin.** Taken all the way to five points on all ten
knobs it finds 1,426 passing designs and a best margin of +0.130, beating both
the refiner (+0.123) and DE (+0.130, tied):

| sweep | designs | corner sims | passing | best margin |
|---|---|---|---|---|
| all 10 knobs, 5 pts | 9,765,625 | 11,319,205 | 1,426 | **+0.130** |
| **analytic + coordinate refine** | **100** | **500** | 1 | +0.123 |

So the claim is not that sweeping fails. It is the exchange rate: brute force
buys the last **+0.007 of margin for 22,600× the simulation**. Below that
budget the grid is simply behind — at 59,049 designs it manages +0.092, and the
unrestricted 10-knob grid at three points is the worst of the lot at +0.026,
because three points cannot resolve a decade-wide log axis.

In SPICE the same shape holds but the refiner does better, not worse: it reaches
**+0.158** where a 1,200-point sample of the 9.7-million grid tops out at
+0.134. Only DE beats it, at +0.168 for 30× the simulation.

Note the five-knob rows hold the other five at their defaults, which is itself
design knowledge. Only the ten-knob row is unrestricted.

**An earlier revision of this table reported 1/10/109/398 passing designs and a
best margin of +0.133.** Those numbers do not reproduce: re-run from
`scripts/sweep_cost.py` the same sweeps give 0/0/3/9 and +0.092. The script that
produced the original figures was not kept, so the discrepancy cannot be traced;
the reproducible measurement replaces it. The conclusion moved in the
framework's favour, which is a reason to be more suspicious of it, not less —
hence the script now ships.

### Why a local sweep around the analytic cut is not the alternative

The obvious objection to an exhaustive grid is that no designer would run one.
You derive RS and CS from the target zero at `1/(2*pi*RS*CS)`, gm from the
boost `1 + gm*RS/2`, size the pair for that gm, and sweep locally to cover
model error and PVT. So the fair comparison is a **local sweep around the
analytic first cut** — which has a problem: the closed-form start
(`analytic.py`, also the RL warm start) gets the topology and the direction
right and the magnitudes wrong.

| knob | analytic | refined | move |
|---|---|---|---|
| `rs` | 119.8 Ω | 220.8 Ω | **+84%** |
| `rd` | 416.3 Ω | 212.9 Ω | **−49%** |
| `w1` | 41.7 µm | 61.6 µm | **+48%** |
| `itail` | 2.08 mA | 1.27 mA | **−39%** |
| `cs` | 2.10 pF | 2.10 pF | 0% |

Four of five knobs move by 39% or more, because the square-law starting point
over-estimates gm: it under-sizes both the degeneration and the input pair, and
over-sizes the load to compensate. Only `cs` is where the closed form put it,
which makes sense — it is the one knob fixed by an equation the square-law
error does not enter, the zero at `1/(2*pi*RS*CS)`. A box narrow enough to be
cheap therefore has to be centred somewhere the answer is not.

Open it to ±40% and *on the surrogate* the grid does find the answer — the same
worst margin, +0.128, from 3,125 designs against the refiner's 100. **In SPICE
it finds nothing at all**: of 1,200 sampled points in that box, 5 survived the
nominal corner and none passed full PVT. The closed-form cut lands in a worse
place in `ihp130` than in `generic130`, so a box drawn around it is worse still
— which is the argument for refining outward from the cut rather than gridding
around it, only more so.

Training is a one-off cost. Once the policy exists a new spec sheet costs
**7.1 s**, and because the observation carries the target spec vector the same
policy re-targets without retraining.

---

## **[new]** What changed since the first release

Seven things, in order of how much they matter.

**`peaking_db` and `fpeak` became tracked setpoints (`specs.py`).** The sheet
used to say "anywhere in 3–12 dB"; it now says "8.405 dB ± 5%". The target is
sampled per run (uniform in dB for peaking, log-uniform for `fpeak`, clamped to
the interior so the band fits), or pinned with `--target-*`. Error is relative
to the target, `|v − sp| / |sp|`, with a 1% ideal tier and a 5% hard cap. PASS
requires the wide range at *all* PVT corners **and** the nominal corner inside
the band; tracking is deliberately a nominal-only requirement, because the
corner spread is the process, not the tuning error. The reward gained a bounded
tracking term, the analytic placement now aims at the setpoint rather than the
middle of the window, and the RL environment draws a fresh target every
episode so one policy sees the whole range.

**A failed run now answers "is this target reachable?" (`feasibility.py`).**
`demo`, `design`, `infer`, `ask` and `signoff` automatically re-run a small
restart search and then two constrained searches: *target-first* chases only
the setpoints and reports the other specs it breaks; *spec-first* satisfies
the other six at full PVT and gets as close as it can. Both are verified on the
full corner set by default, and if one turns out to satisfy everything it is
promoted and re-signed off. The verdict is one of `FEASIBLE`, `FEASIBLE (late)`, `CONFLICT`,
`TARGET_UNREACHABLE`, `OTHER_SPECS_UNREACHABLE` or `NOTHING_VALID`.
`feasibility.json` records the evidence, `alt_target/` and `alt_specs/` hold the
two designs and their reports, and `--no-fallback` disables the analysis.

**A mismatch-yield model (`montecarlo.py`).** Corners ask whether the design
survives a slow wafer; yield asks whether *this die* survives its own two
input devices not being identical. Pelgrom sigmas, Latin-hypercube draws, a
first-order input-referred offset model and a Wilson confidence interval. It
costs microseconds per draw, because offset is a DC perturbation of a linear
front end and the operating point is already solved. See
[Mismatch and yield](#mismatch-and-yield).

**The screening corner set gained `SS / Vlo / 0 °C`.** Vth has a negative
tempco, so the *coldest* corner carries the *highest* threshold — about 100 mV
more at 0 °C than at 125 °C, on top of the SS skew — and that is where the tail
device runs out of Vds. Screening only at SS/125 °C shipped designs that were
invalid at 2 of the 21 full-PVT corners on
`tail source out of saturation (-2 mV)`.

**The search objective no longer scores short-circuited results.** The nominal
early exit is exact for the pass/fail *verdict*, and it is still on everywhere
that only needs a verdict. But `Objective` uses the margins as a *continuous
score*, and a short-circuited result reports **nominal** margins, not
worst-case ones. Leaving it on made failing nominal profitable — the design was
measured at one easy corner instead of five hard ones and outranked
honestly-evaluated neighbours:

```
w1=25um  score= -0.0002  short=True   ncorners=1     <- wins
w1=26um  score= -0.1393  short=False  ncorners=5
w1=28um  score= -0.1378  short=False  ncorners=5
```

Fixing it is most of why the demo design is now 3.41 mW rather than 4.5 mW.

**`Metrics.worst_case` now carries `severity` through.** It built a fresh
`Metrics.invalid(...)` and dropped the key, so every invalid design scored the
same constant in `Objective` and the "gradient out of the invalid region" this
repository is built around was, in that path, a flat plateau.

**The offline spec parser binds by unit, not by adjacency.** Each spec declares
its SI unit; a number can only bind to a spec measured in that unit, and a
number whose unit is unambiguous binds with no keyword at all. Before this,
`nebula ask "5 Gb/s CTLE under 10 mW, at least 150 mV of eye"` — the example in
this README — silently ignored both numbers and designed to the default sheet.

---

## The problem

| Spec | Target |
|---|---|
| Nyquist (PCIe Gen2, 5.0 Gb/s) | 2.5 GHz |
| HF peaking boost | 3–12 dB, tunable 1.25–2.5 GHz |
| Boost / peak-frequency setpoint | per run, `±1%` ideal and `±5%` hard cap |
| Topology | 1-stage CTLE, source degeneration (variable RS, CS) + 1-tap DFE |
| Signalling | NRZ |
| Linearity | HD3 < −30 dBc at 100 MHz differential input |
| Input-referred noise | < 1.5 mVrms, 10 MHz – 5 GHz |
| Power | < 15 mW |
| Area | < 0.05 mm² |
| Eye opening | > 0.4 UI (H) and > 100 mV (V) |
| Corners | TT/SS/FF/SF/FS × VDD ±5% × 0–125 °C |

---

## Why it is fast

A naive RL loop on this problem is arithmetically hopeless: 200k training steps
× 21 PVT corners × (op + ac + noise + PRBS transient) is on the order of a
**CPU-decade**. Five things bring it down to minutes.

**1. Eyes from peak distortion analysis, not PRBS transients.**
The obvious way to measure an eye is a 10k-UI PRBS transient — seconds to
minutes of SPICE per design. For a linear channel the worst-case data pattern
is known in closed form, so the *pulse response* alone gives the worst-case eye
contour. One AC sweep plus one inverse FFT: ~0.3 ms instead of ~10 s. This is
also what SerDes link budgets actually use, so it is not a shortcut.

**2. A physically-grounded surrogate for the inner loop.**
An EKV/ACM charge-based device model plus the exact CTLE small-signal transfer
function evaluates a full design in **~200 µs**. The agent trains against that;
SPICE anchors it periodically and signs it off. The surrogate is invertible
(inversion coefficient in closed form), so there is no inner Newton loop.

**3. Exact short-circuit on the nominal corner.**
The nominal corner belongs to every corner set, so a design failing at nominal
*cannot* pass worst case. We stop there. This removes 60–80% of corner
simulations during training and the pass/fail verdict is bit-identical.

**4. Corner escalation.**
Training starts at 1 corner and widens to 4 → 5 → 21 only once the agent can
reliably pass the current set. Paying for 21 corners while the agent still
cannot bias the pair is pure waste.

The **[new]** 5-corner screening set includes **FF / V_low / 125 °C**, not just
the two textbook speed corners. That combination — fastest devices, lowest supply,
hottest — is where *headroom* is worst: low V_th pushes the source node up
while high temperature pushes V_DSAT up, and the input pair runs out of
saturation margin. Measured on this design, the saturation margin falls from
383 mV at nominal to 105 mV there, and HD3 goes from −33 dBc to clipping.
Screen without that corner and designs sail through nominal, then fail full
PVT on linearity — which is exactly what happened before it was added.

**[new]** It also includes **SS / V_low / 0 °C**, which guards the *other*
stacked device. Vth rises as temperature falls, so the coldest slow corner has
the highest threshold and the least room for the tail source. `FF/Vlo/125 °C`
protects the input pair; nothing protected the tail, and designs left the
screen sitting two millivolts inside saturation and fell out of it in the cold.

**5. Content-addressed result cache.**
A delta-action policy revisits nearby designs constantly, and PVT escalation
re-evaluates *the same design* at more corners. Keys are exact (6 significant
digits in log space), so the cache never confuses two designs.

```bash
python -m nebula bench -n 5000        # measure it on your machine
```

---

## Architecture

```
specs.py      SpecSheet: what "done" means; ranges, setpoints, signed margins
params.py     DesignSpace: 10 knobs, log-scaled, action -> geometry mapping
device.py     EKV/ACM MOS model (weak->strong inversion, velocity saturation)
channel.py    FR4 / Touchstone channel, minimum-phase reconstruction
pda.py        Peak distortion analysis: worst-case eye from the pulse response
netlist.py    ngspice deck: one stimulus serves op/ac/noise/tran
layout.py     Area estimation from geometry, sheet R and cap density
montecarlo.py Mismatch: Pelgrom sigmas, offset model, yield + Wilson CI   [new]
feasibility.py Reachability: restarts, target-first/spec-first alternates [new]
gymcompat.py  gymnasium shim, so nothing below the RL layer needs it
plotting.py   dependency-free SVG plots for the report

sim/
  surrogate.py  closed-form evaluator      ~0.2 ms/corner
  ngspice.py    SPICE evaluator            ~0.5-3 s/corner
  hybrid.py     surrogate + periodic SPICE anchoring
  calibrate.py  per-metric residual correction
  cache.py      LRU + persistent memoisation
  evaluator.py  corner orchestration, short-circuit, escalation

env.py        Gymnasium environment (goal-conditioned)
reward.py     shaping: clipped margins, severity-scaled invalid penalty, time cost
analytic.py   closed-form designer -- warm start, baseline and sanity check
train.py      SAC / PPO via Stable-Baselines3
optimize.py   analytic / refined / random / differential-evolution baselines
signoff.py    full-PVT verification + artifact generation
schematic.py  annotated SVG schematic
report.py     self-contained HTML report
llm.py        natural language -> spec sheet, and design narration
cli.py        the command line
```

Nothing above `sim/` knows whether a number came from a closed-form model or
from SPICE. That is what makes the surrogate→SPICE curriculum possible.

---

## The circuit

```
          VDD                         VDD
           |                           |
          [RD]                        [RD]
           |                           |
  OUTN o---+-----------.   .-----------+---o OUTP
                       |   |
  INP  o---||[ M1 ]----'   '----[ M2 ]||---o INN
                 |                 |
                 +---[RS]||[CS]----+
                 |                 |
              [ M3A ]           [ M3B ]
                 |                 |
                GND               GND
```

```
Zdeg(s) = (RS/2)/(1 + s·RS·CS)      Gm(s) = gm/(1 + gm·Zdeg(s))
Zout(s) = ROUT/(1 + s·ROUT·CL)      H(s)  = −Gm(s)·Zout(s)/(1 + s·RSRC·CIN)

zero  1/(RS·CS)      pole1  (1 + gm·RS/2)/(RS·CS)
pole2 1/(ROUT·CL)    boost  1 + gm·RS/2
```

Two tail sources rather than one, so RS carries no DC current and the boost can
be tuned without moving the bias point — the reason this topology is in
essentially every SerDes front end.

The DFE is charged, not faked: its summer current is `V_tap/ROUT`, plus fixed
clock/latch power and area. Its *effect* comes from the tap subtraction in the
PDA, which is exact for a 1-tap DFE and avoids the long clocked transient the
whole design exists to avoid.

---

## The RL formulation

**Action** — `Box(-1, 1, (10,))`. In the default `delta` mode the action is a
step in unit space, so the policy learns a *search operator* rather than a
lookup, and transfers across spec sheets. SAC already squashes its output
through tanh; do not add another tanh layer.

| # | knob | range | scale |
|---|---|---|---|
| 1 | `w1` input pair width | 2–120 µm | log |
| 2 | `l1` input pair length | 0.13–0.6 µm | log |
| 3 | `rs` degeneration R | 30 Ω – 4 kΩ | log |
| 4 | `cs` degeneration C | 10 fF – 3 pF | log |
| 5 | `rd` load R | 80 Ω – 3 kΩ | log |
| 6 | `itail` tail current | 0.2–10 mA | log |
| 7 | `wt` tail width | 4–200 µm | log |
| 8 | `lt` tail length | 0.3–2 µm | log |
| 9 | `vcm_in` input common mode | 0.4–1.0 V | linear |
| 10 | `dfe_w1` DFE tap weight | 0–0.6 | linear |

Log scaling is the single most important modelling choice here. On a linear
axis, 90% of the policy's output range lands in the top decade and it cannot
make proportional moves in the bottom one.

**State** — 46 numbers: sizing in unit space (10), normalised measurements
(10), signed range margins (8), **setpoint tracking** (4: relative error and
signed margin for `peaking_db` / `fpeak` at the nominal corner), **target spec
vector** (8, normalised with the same per-metric scale as the measurements),
operating context (3: Nyquist, channel loss, channel length) and progress (3).

The target block makes the policy *goal conditioned*. Train with
`--randomize-specs` and one policy designs against sheets it has never seen —
that is the "framework that takes target specs as input" deliverable. Without
it the policy memorises a single operating point. When setpoint sampling is on,
the tracked specs carry the **episode's** setpoint in that block, so the policy
sees which point in the range it is being asked to hit, not just the range.
A target pinned by `--target-*` (or a spec file) stays fixed across resets, so
inference optimises the same point it is signed off against. The separate
tracking block exposes the normalized setpoint error (0 at target, 1 at the
5% tolerance edge) and margin directly, so the policy does not have to infer
tight tracking from the much wider range margins.

Training can optionally use a difficulty curriculum (`--curriculum`, with
`--curriculum-start-scale 0.35` and `--curriculum-warmup-steps 100000`): spec
bounds, operating jitter and setpoint spread start narrow and widen linearly
to their full configured ranges over the warmup. `design/curriculum_scale` is
logged in `progress.csv`. Every episode also updates cumulative
`design/episode_failure_*` counters (invalid, failed range spec, missed
setpoint, and `setpoint_only`) and the totals are written to
`training_summary.json` under `episode_failures`.

Corner escalation is episode-level: each ended episode records success/failure,
and `--randomize-specs` training advances `nominal → fast → mc → full` after
consecutive successful episodes (8 by default) instead of trying to count
successes per evaluation. Success terminates an episode immediately, which is
why the earlier per-evaluation counter could effectively never fire.

Per-worker corner stages are logged explicitly so escalation never has to be
inferred from corner-simulation ratios: `progress.csv` carries
`design/corner_stage_0` … `design/corner_stage_{n_envs-1}` (numeric:
`0=nominal, 1=fast, 2=mc, 3=full`), plus `design/corner_stage_min` and
`design/corner_stage_max`. `training_summary.json` records final per-worker
stages in `corner_stages` / `corner_stage_indices` and the logged snapshots in
`corner_stage_history`.

**Reward** — four properties, each load-bearing:

- *Bounded and normalised.* Weighted mean of per-spec margins clipped to
  `[-1, 0]`. Clipping at zero means exceeding a spec earns nothing, so the
  agent must fix the **worst** spec — the way a designer prioritises. It cannot
  buy reward by driving power to zero while the eye stays shut.
- *Setpoint tracking.* A bounded term, zero at the target and growing outside
  the band, so "inside the range" and "at the requested point" are not scored
  the same. It is clipped like the margin term: overshooting the target earns
  nothing. Success is only declared when the wide range and the setpoint band
  both hold.
- *A gradient out of the invalid region.* Bias-point collapse is penalised in
  proportion to *how badly* it collapsed. A flat penalty creates a plateau the
  agent cannot escape — the most common failure mode of naive analog RL rewards.
- *Time pressure.* Per-step penalty plus termination on success, so the return
  is maximised by reaching a passing design in as few simulations as possible.
  This is the "lowest design time" requirement made visible to the optimiser.
- *Margin before figure of merit.* Once every spec passes, extra reward comes
  first from margin (which buys PVT robustness) and only then from power.
  Reversed, you get designs that pass nominal and fail SS/125 °C.

**Algorithm** — SAC. The environment is the expensive part, so sample
efficiency dominates wall clock: SAC's replay reuses every simulation many
times, PPO discards each rollout. Automatic entropy tuning matters too — the
right exploration level differs a lot between "still finding a valid bias
point" and "polishing the last 0.5 dB". `net_arch=[256, 256]`, ReLU, for both
actor and the twin critics. There is deliberately **no `VecNormalize`**: the
observation is normalised by construction.

**Warm start** — a fraction of episodes begin near the analytic design, and the
replay buffer is pre-seeded with scripted expert transitions. The expert
ignores the specs entirely; it only demonstrates the *geometry* of a valid bias
point, which is enough to get SAC past the cold-start phase where nearly every
random design is invalid.

**Train cheap, select carefully** — training runs at the nominal corner and
escalates; but `nebula infer` *ranks* its restarts over the screening corner
set (`--rollout-stage`, default `fast`). Training at nominal is a cost
decision. Selecting at nominal is a mistake: the winner on the nominal corner
is routinely the design that clips at low V_DD and high temperature.

---

## Usage

```bash
python -m nebula specs                    # the spec sheet
python -m nebula demo                     # analytic -> refine -> PVT -> report
python -m nebula bench -n 5000            # evaluation throughput
python -m nebula design --de              # differential evolution, no RL
python -m nebula compare                  # every baseline, same budget

python -m nebula train --steps 200000 --n-envs 8 --randomize-specs
python -m nebula infer --model runs/sac_wide/model.zip

python -m nebula signoff --design out/demo/design.json \
       --backend ngspice --pdk sky130 --stage full

python -m nebula ask "5 Gb/s CTLE under 10 mW, at least 150 mV of eye"

python -m nebula demo --mc-draws 200 --yield-target 0.99   # [new] design for yield
```

**[new]** `--mc-draws` and `--yield-target` are available on every search
command. `--mc-draws 0` (the default) disables the yield term entirely.

### Setpoint tracking (`peaking_db`, `fpeak`)

Those two specs are no longer "anything inside the range". Every run samples a
target from the range, or takes an explicit one:

```bash
python -m nebula demo --seed 3                      # sampled setpoint
python -m nebula demo --target-peaking-db 6.2 --target-fpeak-hz 1.9e9
python -m nebula demo --no-setpoints                # legacy range-only specs
```

The draw is `peaking_db` uniform in dB over 3–12 and `fpeak` log-uniform over
1.25–2.5 GHz, then clamped to the interior so the whole tolerance band fits
inside the declared range. It is reproducible from `--seed`; a target in a
spec file is used as-is. Training resamples per episode, so one policy sees
targets across the range; a pinned target is held fixed across resets so
inference is signed off against the point it optimised.

The error is relative to the target, `e = |v − sp| / |sp|`, measured at the
**nominal** corner. The wide range still has to hold at every PVT corner.

| tier | rule |
|---|---|
| `IDEAL` | `e ≤ 1%` |
| `ACCEPTED` | `1% < e ≤ 5%` |
| `NOT MET` | `e > 5%` |

The 5% cap is the `--setpoint-tol` default; PASS means *range at all corners*
**and** *nominal inside the cap*. Tracking is nominal-only on purpose: a corner
is process spread, not tuning error, so forcing the band at every corner would
make the two requirements fight. The report and `signoff.json` show the
setpoint, nominal value, relative error, tier and the per-corner range verdict.

Typical row:

```text
peaking_db  3 .. 12 dB   8.40493 ±5% (7.98469..8.82518)   8.121 dB   +0.647   3.38%  PASS
```

### When the target does not work out

A failed `demo`, `design`, `infer`, `ask` or `signoff` automatically runs a
feasibility check instead of stopping at the first bad table:

1. Up to `--fallback-restarts` independent primary restarts, each with a stall
   guard. A restart gives up after its evaluation budget, or when 20 evaluations
   buy no more than 0.2 percentage points of setpoint error.
2. **Alternate A, target-first** (`alt_target/`): chase only the setpoints and
   report which of the other six specs break.
3. **Alternate B, spec-first** (`alt_specs/`): satisfy the other six specs at
   **full PVT**, then get as close to the setpoints as the remaining freedom
   allows.
4. Both alternates are re-evaluated on the `--fallback-stage` corner set (full
   PVT by default), so the reported failures are trustworthy. If one satisfies
   everything, it is promoted and re-signed off automatically.

```bash
python -m nebula demo --no-fallback                 # skip the analysis
python -m nebula demo --fallback-evals 150 \
                      --fallback-restarts 3 \
                      --fallback-stage full
```

Verdicts:

| verdict | meaning |
|---|---|
| `FEASIBLE` | the primary design met everything |
| `FEASIBLE (late)` | the primary missed, but an alternate met everything and was promoted |
| `CONFLICT` | the setpoints and the other six specs are individually reachable, but not together |
| `TARGET_UNREACHABLE` | no design met both the setpoint band and the range, even ignoring the other specs |
| `OTHER_SPECS_UNREACHABLE` | the setpoints are reachable, but not with the other six at full PVT |
| `NOTHING_VALID` | neither half was found |

`feasibility.json` records the verdict, both alternates, their full-PVT status
and the search evidence. "Unreachable" is scoped to this topology, design space,
PDK and search budget — it is **not** a claim of physical impossibility, and the
summary says so.

Every run that touches `signoff` writes `report.html`, `schematic.svg`,
`design.json`, `signoff.json`, `spec_table.txt` and per-corner netlists.

### Running against a real PDK

```bash
# SkyWater SKY130
export PDK_ROOT=/path/to/pdk            # $PDK_ROOT/sky130A/libs.tech/ngspice/...
python -m nebula signoff --design d.json --pdk sky130 --backend ngspice

# IHP SG13G2
export PDK_ROOT=/path/to/IHP-Open-PDK
python -m nebula signoff --design d.json --pdk ihp130 --backend ngspice
```

ngspice is found on `PATH` or via the `NGSPICE` environment variable. Without a
PDK, `generic130` provides self-contained typical-of-node constants so nothing
in the repository depends on foundry IP.

### Hybrid training

```bash
python -m nebula train --backend hybrid --steps 300000
python -m nebula calibrate -n 30        # measure surrogate residuals first
```

`hybrid` runs the surrogate in the inner loop and periodically re-anchors
against SPICE, updating a per-metric residual correction (additive for dB and
UI, multiplicative otherwise). Every `--spice-every` valid surrogate
evaluations (default `1000`; `0` disables anchoring) the current design is a
candidate, but SPICE is only spent when the corrected surrogate's worst
normalised range margin is at least `--anchor-margin` (default `-0.15`; set
`--anchor-margin -1` to effectively disable the quality gate). This keeps the
slow ngspice call — ~1.2 s per corner, and a synchronous worker stall for the
whole vector step — off far-from-passing designs where calibration would teach
nothing. `progress.csv` logs `design/hybrid_anchor_checks`,
`design/hybrid_anchor_skips` and `design/hybrid_anchors` summed across workers,
plus mean `design/calibration_*` values. Calibration and anchor counters
persist across episodes — including when `--randomize-specs` changes the
operating point or the spec sheet — because the backend is retargeted in place
rather than rebuilt. With multiple worker processes each worker keeps its own
calibration. It is deliberately **not** a learned neural surrogate: a
per-metric scalar is auditable, needs a handful of SPICE points, and cannot
invent a design that does not exist.

On a small CPU, cap BLAS threads in the environment workers to avoid
oversubscribing the cores, e.g.
`OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m nebula train ...`.

### Resuming, replay buffers, and early stopping

`--resume PATH` continues from a saved `model.zip` (or a run directory
containing it). `--steps` then means **additional** steps for that stage, not a
total. Each invocation writes to its own `--out` directory: use a fresh one per
stage so the previous stage's logs and checkpoint are not overwritten.

SAC's replay buffer is saved next to the model as `replay_buffer.pkl` and is
loaded automatically when resuming. Use `--replay-buffer PATH` to point at a
different file, `--no-replay-buffer` to start empty, and
`--no-save-replay-buffer` to skip the sidecar. A loaded buffer must match the
run's `--n-envs` and buffer size. The scripted expert seeding is skipped on
resume. The previous stage's `best_design.json` is carried forward as the
starting incumbent and only replaced by a better design. Hybrid calibration is
in-process state and is re-learned during the new stage.

Training also stops early on the current stage's episode outcomes:

- **Target success rate** (default `--stop-success-rate 0.99`, i.e. 99%):
  stops when the rolling success rate over the last `--stop-window 100`
  episodes reaches the target, after at least `--stop-min-episodes` completed
  episodes (default: the window size) and `--stop-min-steps` steps in this
  invocation.
- **Plateau** (default `--stop-plateau-steps 50000`): stops when the rolling
  success rate has not improved by at least `--stop-plateau-min-delta 0.01`
  for that many steps. Set `--stop-plateau-steps 0` to disable it. The alias
  `--stop-patience` is accepted.

Stopping is **scope aware**. When any worker escalates to a harder corner set
(`nominal → fast → mc → full`), or when the curriculum finishes widening and
reaches full difficulty, the rolling window and plateau baseline are cleared
and a fresh `--stop-min-episodes` window is required at the new scope before
target or plateau stopping can fire. While the curriculum is still widening,
target and plateau stopping are suppressed entirely, so a high success rate on
a narrow curriculum cannot end the run prematurely; one reset is recorded when
it reaches `scale = 1.0`. Corner escalations in the same step count once.
`training_summary.json` (and the `stop` block) records `scope_changes`,
`scope_change_events` (timestep, reason, old/new stage or curriculum details),
`episodes_since_scope_change` and `scope_transition`.

Rates are fractions in `(0, 1]`; percentages in `(1, 100]` are also accepted.
Target stopping is disabled with `--stop-success-rate 0` (or `None` in
`TrainConfig`). The stop reason, rolling rate, per-stage timestep counts and
aggregate `episode_failures` diagnostics are written to `training_summary.json`.

`Ctrl-C` (SIGINT) and `SIGTERM` exit safely during training: the normal save
path still runs, flushing `best_design.json` and writing `model.zip`,
`replay_buffer.pkl` and `training_summary.json` (with
`stop_reason: "interrupted"`), then the interrupt is re-raised so the CLI exits
with code 130 and prints `interrupted`.

Observation and goal-encoding changes alter the model input dimension. Models
and replay-buffer transitions saved under an older observation layout cannot
be loaded by the new code: start a fresh run (its replay buffer is built
automatically and seeded with scripted expert transitions) rather than trying
to resume the old checkpoint.

```bash
# stage 0: 50k fresh, with gradual widening from the easy curriculum
python -m nebula train --backend hybrid --pdk ihp130 --randomize-specs \
  --curriculum --curriculum-start-scale 0.35 --curriculum-warmup-steps 50000 \
  --steps 50000 --n-envs 6 --out runs/exp_stage0

# stage 1: +20k, continuing policy and replay buffer
python -m nebula train --backend hybrid --pdk ihp130 --randomize-specs \
  --resume runs/exp_stage0/model.zip --steps 20000 --n-envs 6 \
  --stop-success-rate 0.99 --stop-window 100 --stop-plateau-steps 20000 \
  --out runs/exp_stage1
```

---

## **[new]** SPICE sign-off

The deliverable asks for a framework that *"seamlessly integrates with a spice
simulator"*. It does, and here is the run.

```bash
export PDK_ROOT=/path/to/IHP-Open-PDK
export NGSPICE=/path/to/ngspice_con.exe
python -m nebula signoff --design out/demo/design.json        --backend ngspice --pdk ihp130 --stage full
```

| Spec | Target | Worst of 21 corners, ngspice | |
|---|---|---|---|
| peaking | 3 – 12 dB | 3.845 dB | PASS |
| peak frequency | 1.25 – 2.5 GHz | 1.911 GHz | PASS |
| HD3 | < −30 dBc | −47.86 dBc | PASS |
| input noise | < 1.5 mVrms | 0.1905 mVrms | PASS |
| power | < 15 mW | 3.208 mW | PASS |
| area | < 0.05 mm² | 0.00517 mm² | PASS |
| eye H | > 0.4 UI | 0.8442 UI | PASS |
| eye V | > 100 mV | 325.7 mV | PASS |

The design was sized **entirely by the surrogate**, against `generic130`, and
then verified against IHP SG13G2's PSP 103.6 models without re-tuning. That is
the surrogate→SPICE curriculum working end to end rather than in principle.

### Setpoint sign-off in real SPICE

The table above is a range-only sign-off. A setpoint run is stricter at the
nominal corner, and was exercised end to end:

```bash
python -m nebula demo --backend ngspice --pdk ihp130 --rounds 4 \
       --fallback-evals 40 --fallback-restarts 1 --out out/demo_ngspice
```

The primary search settled at 4.17 dB against a sampled 8.405 dB (50% error),
so the feasibility pass ran. It found a target-first design at **3.82% /
3.62%** error, verified it on the full 21-corner set, promoted it and re-signed
off. Final result: `all_met: true`, `setpoint_tier: ACCEPTED`, worst-of-21
peaking 9.603 dB and `fpeak` 1.420 GHz — both inside the 3–12 dB / 1.25–2.5 GHz
range — with nominal peaking / `fpeak` at 8.084 dB / 1.484 GHz.

Note that the worst-case boost can sit outside the setpoint band while the run
still passes: the band is a **nominal** tracking requirement, the range is the
**all-corner** requirement. The AC sweep uses `dec 200` here (~1.15% spacing)
so a few-percent setpoint error is resolved rather than aliased by the grid;
the surrogate measures the peak on a 4,000-point log grid for the same reason.

### Getting the models to load

IHP's MOS models are PSP 103.6, which ngspice reads through **OSDI** — compiled
Verilog-A. The PDK ships a `.spiceinit` that loads
`libs.tech/ngspice/osdi/psp103.osdi` but **not the compiled module itself**;
without it ngspice reports `Unknown model type psp103va` and the netlist does
not elaborate. Build the modules with OpenVAF, or drop prebuilt ones in and
point a `.spiceinit` at them:

```
osdi '<PDK_ROOT>/ihp-sg13g2/libs.tech/ngspice/osdi/psp103.osdi'
osdi '<PDK_ROOT>/ihp-sg13g2/libs.tech/ngspice/osdi/psp103_nqs.osdi'
```

### Two bugs only a simulator could find

Both were in code that had never been run, and both failed *quietly*.

**`linearize v(outp,outn)`** — `linearize` resamples *stored vectors*;
`v(outp,outn)` is a differential expression computed on demand, so ngspice
answered `no such vector` and wrote no transient file at all. HD3 and the eye
then fell back to the analytic model without the numbers looking wrong. Bare
`linearize` resamples the whole plot onto the even grid the FFT needs.

**Noise integrated without squaring** — ngspice reports `onoise_spectrum` as an
*amplitude* density in V/√Hz, not a power density in V²/Hz, so it must be
squared before integrating. Integrating it directly is dimensionally wrong and
reported **2.814 Vrms** of input-referred noise from a 1.2 V supply. The correct
figure is 152 µVrms, which the physics confirms: 3.2 nV/√Hz is the thermal noise
of two 213 Ω loads plus the input pair.

---

## **[new]** Mismatch and yield

Passing 21 corners and working on 99% of die are different claims. Corners are
*systematic* — they move every device on the die the same way. Mismatch is
*random and per-device*: M1 and M2 are drawn identical and are not, so their
thresholds differ by a few millivolts, and that difference is indistinguishable
from a DC voltage at the input. The amplifier faithfully amplifies it and the
eye moves off centre.

```
ΔVth ≈ 2 mV  →  × DC gain  →  DC shift at the output  →  vertical margin lost
```

| | |
|---|---|
| Model | Pelgrom, `σ(ΔP) = A_P / √(W·L)`; `A_VT = 3.5 mV·µm`, `A_β = 1.0 %·µm` |
| Sampling | Latin hypercube over four pair differences (input Vth, input β, tail Vth, load R) |
| Offset | `Vos = ΔVth + (Vov/2)·(1 + gm·Rs/2)·[ΔR/R + Δβ/β + ΔI/I]` |
| Yield | fraction of draws meeting every spec, with a **Wilson** 95% interval |
| Cost | microseconds per draw — nothing is re-simulated |

Two details worth stating because both are easy to get backwards.

**`A_VT` is quoted for the pair difference**, so a single device's sigma about
the pair mean is smaller by √2. `MismatchModel.sigma_vth_device` returns the
per-device number and the pair falls out of drawing two independently.

**Source degeneration makes the current-mismatch terms worse, not better.**
ΔVth sits at the gate and degeneration cannot touch it, but load-resistor and
β mismatch produce a *current* error that is referred to input through the
effective Gm — and degeneration lowers Gm by `1 + gm·Rs/2`. A CTLE tuned for
high peaking runs a lot of degeneration. Worth knowing before blaming layout.

Mismatch is always evaluated around the **worst-case-over-corners** result, not
the nominal one. Process skew and mismatch are independent, so the honest
question is what fraction of instances still pass at the corner that was
already hardest; running mismatch at TT alone is the usual way a yield number
gets quoted too high.

### Yield in the search objective

`--mc-draws N` adds a yield term to the search. It runs **only on candidates
that already pass every spec at every corner** — deterministic failure is not a
yield question — and is **clipped at zero** like the margin reward, so beating
the target earns nothing and the agent cannot buy yield it does not need with
area it cannot spare. A design that passes all 21 corners on a thin eye margin
drops from `+10.78` to `-4.82` once 40% of its die are shown not to work.

On the shipped spec sheet the term changes nothing, and that is a real result
rather than a missing feature: the existing reward already spends its
post-pass budget on margin, and margin is what buys mismatch robustness. Even
at a threefold worse `A_VT` the demo design does not move. It becomes
load-bearing when something forces the design to the edge — a tight area or
power spec pinning devices at minimum size, or an eye target near the
achievable limit. It is **off by default**.

---

## Measurement definitions

| Metric | How it is obtained |
|---|---|
| peaking, fpeak, BW | `.ac` sweep (`dec 200`, ~1.15% spacing); peaking vs DC gain, BW is −3 dB below the *peak*. The surrogate uses a 4,000-point log grid for the peak |
| **setpoint error** `[new]` | `abs(value − setpoint) / abs(setpoint)` at the nominal corner; `IDEAL ≤ 1%`, `ACCEPTED ≤ 5%` |
| eye H / V | peak distortion analysis of the pulse response, 1-tap DFE subtracted |
| noise | output noise integrated over 10 MHz–5 GHz, referred to input by the gain at Nyquist |
| HD3 | coherent FFT of a 24-period 100 MHz transient, no window (coherent sampling has no leakage) |
| power | supply-source current + DFE summer (`V_tap/ROUT`) + fixed latch power |
| area | device geometry with finger folding, sheet R, cap density, ×2.5 layout overhead |
| **yield** `[new]` | fraction of Latin-hypercube mismatch draws meeting every spec at the worst corner; Wilson 95% interval |

Input-referred noise is integrated *at the output and then referred*, not
referred point-by-point. Referring point-by-point diverges above the CTLE
bandwidth, where the gain rolls off but the load noise does not, and produces a
number no designer would recognise. Both backends do it the same way, so they
are directly comparable.

---

## What is a model and what is measured

The surrogate is a **design-space shaper**: it reproduces the trade-off surface
(gm/ID vs bandwidth vs noise vs headroom vs distortion) well enough for the
agent to learn a policy at 4 orders of magnitude less cost. It is not a
sign-off tool.

- `--backend surrogate` — every number is analytic. The report says so in the
  banner.
- `--backend ngspice` — every electrical number is SPICE; area stays analytic
  (it is a layout quantity). If a `.noise` or `.tran` measurement cannot be
  parsed the analytic value is substituted and labelled in `signoff.json`
  rather than reported as NaN.
- `--backend hybrid` — surrogate in the loop, SPICE for sign-off; if ngspice is
  missing it degrades loudly, never silently.

The LLM never touches numbers after parsing: it proposes a spec sheet, the
sheet is validated against the declared schema (unknown names, non-finite
bounds and inverted ranges are rejected), and every reported result comes from
simulation. The offline rule-based parser and narrator work with no API key.

---

## Testing

```bash
pytest                    # needs numpy + pytest only
ruff check nebula tests
```

The suite checks the physics, not just the plumbing: weak-inversion `gm/ID`
converges to `1/(nφt)`, velocity saturation caps `gm` below `W·Cox·vsat`, the
DC gain matches `gm·ROUT/(1+gm·RS/2)` exactly, the zero sits at `1/(2π·RS·CS)`,
peaking rises monotonically with RS, minimum-phase reconstruction keeps the
pulse response causal, a lossless channel gives a full eye and a lossy one
closes it, and short-circuiting really does skip corner simulations.

The new tests cover the parts that are easy to get subtly wrong: the relative
setpoint error and tier boundaries, sampling staying inside the band, JSON
round-tripping, reward shaping, per-episode resampling vs pinned inference
targets, the evaluator's `all_met = range ∧ nominal setpoint` rule, and the
feasibility verdict/alternate path (including that an alternate is verified on
the full corner set before it can be promoted).

---

## Known limitations

- **[new]** A setpoint hit on the surrogate is not yet a setpoint hit in SPICE.
  The ±1–5% band is measured against the backend that produced the number, and
  `calibrate.py` documents residual additive/multiplicative bias between them.
  The ngspice path is authoritative; re-sign-off with `--backend ngspice`
  before treating a few-percent surrogate error as silicon reality.
- **[new]** `TARGET_UNREACHABLE` and `OTHER_SPECS_UNREACHABLE` mean "not found
  with this topology, design space, PDK and search budget". They are evidence
  from a finite search, not a proof that no circuit can do it.
- **[new]** The shipped SAC policies predate setpoint tracking. They load and
  run, but they were trained to enter the range, not to hit an arbitrary target
  inside it. Retrain with `--randomize-specs` (which now also randomises the
  tracked targets) before expecting the ±1–5% behaviour from `infer`.
- The surrogate has one output pole; BSIM has several, so it is optimistic on
  bandwidth. Calibration removes the bias, not the scatter.
- HD3 combines square-law compression and headroom compression. It captures
  the trends that matter for sizing, but for absolute HD3 you want SPICE.
- **[new]** Mismatch *is* modelled now, but as a first-order **offset** term
  only: it degrades the eye and nothing else. That is the dominant effect for a
  differential front end, and it is deliberately not the exact route — per-device
  `delvto` in the netlist, re-simulated — which is what you want before quoting
  a yield number anywhere that matters. Random telegraph noise, gate-length
  mismatch and layout-dependent effects are absent entirely.
- **[new]** Pelgrom coefficients are typical-of-node values chosen the same way
  the rest of `pdk.py` chooses its constants. `A_VT` varies by about a factor of
  two across 130 nm processes, so replace them with characterised numbers before
  the absolute yield means anything. The *trends* — area buying matching,
  degeneration amplifying current mismatch — do not depend on the constant.
- The DFE is behavioural. A transistor-level summer and latch would change
  power and loading; the framework charges an estimate for both.
- The channel is a first-order FR4 model by default. Load a measured `.s4p`
  with `Channel.from_touchstone` for real numbers.
