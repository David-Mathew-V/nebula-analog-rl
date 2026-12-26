"""Cache, netlist, optimisers, natural-language front end and reporting."""

import json

import numpy as np
import pytest

from nebula.analytic import analytic_design, coordinate_refine
from nebula.llm import parse_spec_request_offline
from nebula.netlist import DeckOptions, build_deck
from nebula.optimize import Objective, analytic_baseline, differential_evolution
from nebula.pdk import Corner, corner_set, get_pdk
from nebula.sim.base import EvalContext
from nebula.sim.cache import CachedBackend, ResultCache, design_key
from nebula.sim.calibrate import Calibration
from nebula.sim.surrogate import SurrogateBackend
from nebula.specs import pcie_gen2_ctle


@pytest.fixture
def ctx():
    sheet = pcie_gen2_ctle()
    return EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #
def test_design_key_is_stable_and_discriminating(ctx):
    d = ctx.space.default()
    c = Corner()
    assert design_key(d, c) == design_key(dict(d), c)
    assert design_key(d, c) != design_key(dict(d, rs=d["rs"] * 1.01), c)
    assert design_key(d, c) != design_key(d, Corner("ss"))


def test_cache_evicts_least_recently_used():
    cache = ResultCache(maxsize=3)
    from nebula.metrics import Metrics

    for i in range(5):
        cache.put(f"k{i}", Metrics(power=i))
    assert len(cache) == 3
    assert cache.get("k0") is None
    assert cache.get("k4") is not None


def test_cached_backend_avoids_repeat_simulation(ctx):
    be = CachedBackend(SurrogateBackend(ctx), ResultCache())
    d = analytic_design(pcie_gen2_ctle(), ctx)
    c = Corner(vdd=ctx.operating.vdd)
    a = be.evaluate(d, c)
    b = be.evaluate(d, c)
    assert a is b
    assert be.cache.hits == 1


def test_cache_persists(tmp_path, ctx):
    p = tmp_path / "cache.pkl"
    cache = ResultCache(path=p)
    be = CachedBackend(SurrogateBackend(ctx), cache)
    be.evaluate(ctx.space.default(), Corner())
    cache.save()
    assert len(ResultCache(path=p)) == 1


# --------------------------------------------------------------------------- #
# netlist
# --------------------------------------------------------------------------- #
def test_deck_contains_the_expected_topology(ctx):
    d = analytic_design(pcie_gen2_ctle(), ctx)
    deck = build_deck(d, Corner(vdd=1.2), get_pdk("sky130"))
    for card in ("Vvdd", "Vin sp sn", "Rdeg s1 s2", "Cdeg s1 s2",
                 "Rd1 vdd outn", "Rd2 vdd outp", "Iref vdd vb"):
        assert card in deck, card
    assert deck.count("sky130_fd_pr__nfet_01v8") == 5  # M1 M2 M3A M3B MREF
    assert ".control" in deck and ".endc" in deck and ".end" in deck
    assert "ac dec" in deck and "noise v(outp,outn)" in deck and "tran " in deck


def test_deck_tracks_the_corner(ctx):
    d = ctx.space.default()
    hot = build_deck(d, Corner("ss", 1.14, 125.0), get_pdk("generic130"))
    cold = build_deck(d, Corner("ff", 1.26, 0.0), get_pdk("generic130"))
    assert ".temp 125.00" in hot
    assert "dc 1.140000" in hot
    assert ".temp 0.00" in cold
    assert "dc 1.260000" in cold


def test_deck_analyses_can_be_disabled(ctx):
    deck = build_deck(ctx.space.default(), Corner(), get_pdk("generic130"),
                      opts=DeckOptions(include_tran=False, include_noise=False))
    assert "tran " not in deck
    assert "noise " not in deck
    assert "ac dec" in deck


def test_ihp_uses_lowercase_geometry_parameters(ctx):
    deck = build_deck(ctx.space.default(), Corner(), get_pdk("ihp130"))
    assert "sg13_lv_nmos" in deck
    assert " w=" in deck and " l=" in deck and " ng=" in deck


# --------------------------------------------------------------------------- #
# corner sets
# --------------------------------------------------------------------------- #
def test_corner_sets_grow_and_always_start_at_nominal():
    sets = [corner_set(n) for n in ("nominal", "fast", "mc", "full")]
    for s in sets:
        assert s[0] == Corner("tt", 1.2, 27.0)
    assert [len(s) for s in sets] == sorted(len(s) for s in sets)
    assert len(sets[-1]) == 21
    full = sets[-1]
    assert any(c.temp == 125.0 and c.process == "ss" for c in full)
    assert any(c.vdd == pytest.approx(1.2 * 1.05) for c in full)
    # The screening set must contain the worst-headroom corner (fast devices,
    # low supply, hot), or it lets designs through that fail full PVT on
    # linearity.
    fast = corner_set("fast")
    assert any(c.process == "ff" and c.temp == 125.0 and c.vdd < 1.2 for c in fast)
    assert any(c.process == "ss" and c.temp == 125.0 for c in fast)
    # ...and the *cold* slow corner, where Vth is highest and the tail device
    # runs out of Vds.  Screening only at SS/125 C shipped designs that were
    # invalid at 2 of the 21 full-PVT corners on "tail source out of saturation".
    assert any(c.process == "ss" and c.temp == 0.0 and c.vdd < 1.2 for c in fast)


def test_severity_survives_worst_case_aggregation():
    """Without this the invalid penalty is a flat plateau the search stalls on."""
    from nebula.metrics import Metrics
    ok = Metrics(eye_v=0.3, valid=True)
    bad_small = Metrics.invalid("tail out of saturation")
    bad_small.extra["severity"] = 0.01
    bad_big = Metrics.invalid("tail out of saturation")
    bad_big.extra["severity"] = 0.90
    worst = Metrics.worst_case([ok, bad_small, bad_big])
    assert not worst.valid
    assert worst.extra["severity"] == pytest.approx(0.90)  # the worst one


def test_objective_does_not_score_on_short_circuited_margins(ctx):
    """The early exit is exact for the verdict, not for a continuous score.

    A design that fails nominal is measured at one easy corner; one that passes
    nominal is measured at all of them.  If the objective scores the first on
    its nominal margins it outranks the second, and the search is pulled toward
    designs that are invalid at PVT.
    """
    from nebula.optimize import Objective
    from nebula.specs import pcie_gen2_ctle

    sheet = pcie_gen2_ctle()
    obj = Objective(sheet, ctx, "surrogate", stage="fast")
    try:
        d = ctx.space.default()
        obj(d)
        res = obj.evaluator.evaluate(d, escalate=False, short_circuit=False)
        assert not res.short_circuited
        assert len(res.per_corner) == len(corner_set("fast"))
    finally:
        obj.close()


# --------------------------------------------------------------------------- #
# optimisers
# --------------------------------------------------------------------------- #
def test_coordinate_refinement_never_makes_things_worse(ctx):
    sheet = pcie_gen2_ctle()
    obj = Objective(sheet, ctx, "surrogate")
    d0 = analytic_design(sheet, ctx)
    s0 = obj(d0)
    _, s1 = coordinate_refine(d0, obj, ctx.space, rounds=3)
    assert s1 >= s0
    obj.close()


def test_differential_evolution_beats_its_seed(ctx):
    sheet = pcie_gen2_ctle()
    seed_score = analytic_baseline(sheet, ctx, "surrogate").score
    r = differential_evolution(sheet, ctx, pop_size=16, generations=8, seed=1)
    assert r.score >= seed_score
    assert r.n_evals > 0
    for p in ctx.space:
        assert p.lo <= r.design[p.name] <= p.hi


def test_short_circuit_saves_corner_simulations(ctx):
    """A design that fails at nominal must not pay for the other corners."""
    from nebula.sim.evaluator import DesignEvaluator

    ev = DesignEvaluator(SurrogateBackend(ctx), pcie_gen2_ctle(), ctx,
                         stage="full", cache=ResultCache())
    rng = np.random.default_rng(0)
    for _ in range(40):
        ev.evaluate(ctx.space.sample(rng), escalate=False)
    assert ev.n_corner_sims_skipped > 0
    assert ev.stats()["short_circuit_saving"] > 0.3
    ev.close()


def test_short_circuit_is_verdict_exact(ctx):
    """The exactness claim the grid cost ladder rests on.

    The nominal corner belongs to every corner set and ``Metrics.worst_case``
    takes the worst value per spec, so worst case can never beat nominal: a
    design failing at nominal cannot pass worst case.  Skipping the remaining
    20 corners therefore cannot change any verdict, which is what lets an
    exhaustive grid buy 17x fewer corner simulations for the same answer.

    What it *does* change is the margin reported for a design that failed at
    nominal -- that number is then the nominal margin, not the worst of 21.
    Harmless for a grid, which only ranks designs that passed, but not
    harmless for a continuous score: see
    ``test_objective_does_not_score_on_short_circuited_margins``.
    """
    from nebula.sim.evaluator import DesignEvaluator

    sheet = pcie_gen2_ctle()
    rng = np.random.default_rng(7)
    designs = [ctx.space.sample(rng) for _ in range(120)]

    def run(short_circuit):
        ev = DesignEvaluator(SurrogateBackend(ctx), sheet, ctx, stage="full")
        rows = [ev.evaluate(d, escalate=False, short_circuit=short_circuit)
                for d in designs]
        out = [(r.all_met, round(r.min_margin, 12), r.short_circuited)
               for r in rows]
        sims = ev.n_corner_sims
        ev.close()
        return out, sims

    fast, n_fast = run(True)
    slow, n_slow = run(False)

    assert [v for v, _, _ in fast] == [v for v, _, _ in slow]

    passing = [i for i, (v, _, _) in enumerate(slow) if v]
    assert passing, "need at least one passing design for this to mean anything"
    for i in passing:
        assert not fast[i][2]                    # a passing design never exits early
        assert fast[i][1] == slow[i][1]          # ...so its margin is the full one

    assert n_fast < n_slow / 2                   # and it really did skip the work


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def test_calibration_moves_the_surrogate_toward_the_reference(tmp_path):
    from nebula.metrics import Metrics

    sur = Metrics(power=10e-3, peaking_db=6.0, eye_v=0.10)
    ref = Metrics(power=12e-3, peaking_db=7.0, eye_v=0.12)
    cal = Calibration()
    for _ in range(20):
        cal.update(sur, ref, ema=0.4)
    fixed = cal.apply(Metrics(power=10e-3, peaking_db=6.0, eye_v=0.10))
    assert fixed.power == pytest.approx(12e-3, rel=0.05)
    assert fixed.peaking_db == pytest.approx(7.0, abs=0.1)
    p = tmp_path / "cal.json"
    cal.save(p)
    assert Calibration.load(p).n_updates == 20


def test_calibration_ignores_absurd_ratios():
    from nebula.metrics import Metrics

    cal = Calibration()
    cal.update(Metrics(power=10e-3), Metrics(power=10.0), ema=0.5)
    assert cal.mul.get("power", 1.0) == 1.0


def test_hybrid_calibration_uses_raw_surrogate_prediction(ctx):
    """Anchors must compare SPICE against the uncalibrated surrogate."""
    from nebula.metrics import Metrics
    from nebula.sim.hybrid import HybridBackend

    class RawSurrogate:
        def evaluate(self, design, corner, *, calibrate=True):
            assert calibrate is False
            return Metrics(peaking_db=10.0, fpeak=1.0e9)

    class FixedSpice:
        def evaluate(self, design, corner):
            return Metrics(peaking_db=8.0, fpeak=0.9e9)

        def close(self):
            return None

    hb = HybridBackend(ctx, spice_every=1, ema=0.5)
    hb.surrogate = RawSurrogate()
    hb.spice = FixedSpice()
    design = ctx.space.default()
    for _ in range(80):
        m = hb.evaluate(design, Corner())
    assert hb.calibration.add["peaking_db"] == pytest.approx(-2.0, abs=0.05)
    assert hb.calibration.mul["fpeak"] == pytest.approx(0.9, abs=0.01)
    assert hb.stats()["hybrid_anchors"] == 80
    assert m.peaking_db == pytest.approx(8.0, abs=0.05)


def test_hybrid_anchor_schedule_counts_valid_evaluations(ctx):
    from nebula.metrics import Metrics
    from nebula.sim.hybrid import HybridBackend

    class FlakySurrogate:
        calls = 0

        def evaluate(self, design, corner, *, calibrate=True):
            self.calls += 1
            if self.calls == 2:
                return Metrics.invalid("bad bias point")
            return Metrics(peaking_db=10.0)

    class FixedSpice:
        def evaluate(self, design, corner):
            return Metrics(peaking_db=8.0)

        def close(self):
            return None

    hb = HybridBackend(ctx, spice_every=2, ema=0.5)
    hb.surrogate = FlakySurrogate()
    hb.spice = FixedSpice()
    design = ctx.space.default()
    for _ in range(3):
        hb.evaluate(design, Corner())
    # Valid #1, invalid #2, valid #3 -> one anchor after two valid evals.
    assert hb.n_anchors == 1


def test_hybrid_anchor_margin_gates_spice_calls(ctx):
    from nebula.metrics import Metrics
    from nebula.sim.hybrid import HybridBackend

    sheet = pcie_gen2_ctle()
    passing = dict(peaking_db=7.5, fpeak=1.875e9, hd3_db=-40.0,
                   noise_rms=0.8e-3, power=9e-3, area=1e-8,
                   eye_h=0.55, eye_v=0.15, valid=True)

    class Surrogate:
        def __init__(self):
            self.values = dict(passing)

        def evaluate(self, design, corner, *, calibrate=True):
            assert calibrate is False
            return Metrics(**self.values)

    class CountingSpice:
        def __init__(self):
            self.calls = 0

        def evaluate(self, design, corner):
            self.calls += 1
            return Metrics(**passing)

        def close(self):
            return None

    surrogate = Surrogate()
    spice = CountingSpice()
    hb = HybridBackend(ctx, spice_every=1, ema=0.5, anchor_margin=-0.15)
    hb.surrogate = surrogate
    hb.spice = spice
    hb.update_sheet(sheet)
    design = ctx.space.default()

    # Far outside power spec (~ -0.97 margin): candidate checks happen but
    # SPICE is not spent.
    surrogate.values = dict(passing, power=1.0)
    for _ in range(5):
        hb.evaluate(design, Corner())
    assert spice.calls == 0
    assert hb.n_anchors == 0
    assert hb.stats()["hybrid_anchor_checks"] == 5.0
    assert hb.stats()["hybrid_anchor_skips"] == 5.0

    # Just outside the 15 mW limit within the -0.15 margin: anchors.
    surrogate.values = dict(passing, power=15.5e-3)
    for _ in range(2):
        hb.evaluate(design, Corner())
    assert spice.calls == 2
    assert hb.n_anchors == 2
    assert hb.stats()["hybrid_anchors"] == 2.0
    assert hb.stats()["hybrid_anchor_skips"] == 5.0

    # Back to a bad design: gated out again.
    surrogate.values = dict(passing, power=1.0)
    hb.evaluate(design, Corner())
    assert spice.calls == 2
    assert hb.stats()["hybrid_anchor_checks"] == 8.0
    assert hb.stats()["hybrid_anchor_skips"] == 6.0


def test_hybrid_update_context_keeps_calibration_and_counts(ctx):
    from dataclasses import replace

    from nebula.metrics import Metrics
    from nebula.sim.hybrid import HybridBackend

    class FakeSurrogate:
        def __init__(self):
            self.ctx = None

        def evaluate(self, design, corner, *, calibrate=True):
            return Metrics(peaking_db=10.0)

        def update_context(self, new_ctx):
            self.ctx = new_ctx

    class FakeSpice:
        def __init__(self):
            self.ctx = None

        def evaluate(self, design, corner):
            return Metrics(peaking_db=8.0)

        def update_context(self, new_ctx):
            self.ctx = new_ctx

        def close(self):
            return None

    hb = HybridBackend(ctx, spice_every=2, ema=0.5)
    hb.surrogate = FakeSurrogate()
    hb.spice = FakeSpice()
    design = ctx.space.default()
    for _ in range(3):
        hb.evaluate(design, Corner())
    cal = hb.calibration
    add_before = cal.add["peaking_db"]
    anchors_before = hb.n_anchors
    new_ctx = replace(ctx, operating=replace(ctx.operating, data_rate=8e9),
                      _analyzer=None)
    hb.update_context(new_ctx)
    assert hb.ctx is new_ctx
    assert hb.surrogate.ctx is new_ctx
    assert hb.spice.ctx is new_ctx
    assert hb.calibration is cal
    assert cal.add["peaking_db"] == add_before
    assert hb.n_anchors == anchors_before


def test_cache_is_operating_point_aware(ctx):
    from dataclasses import replace

    cache = ResultCache()
    be = CachedBackend(SurrogateBackend(ctx), cache)
    design = analytic_design(pcie_gen2_ctle(), ctx)
    corner = Corner(vdd=ctx.operating.vdd)
    first = be.evaluate(design, corner)
    new_ctx = replace(ctx, operating=replace(ctx.operating, data_rate=8e9),
                      _analyzer=None)
    be.update_context(new_ctx)
    second = be.evaluate(design, corner)
    assert second is not first
    assert cache.misses == 2
    assert cache.hits == 0


# --------------------------------------------------------------------------- #
# natural language
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,name,check", [
    ("keep power under 10 mW", "power", lambda s: s.hi == pytest.approx(10e-3)),
    ("noise below 1.2 mVrms", "noise_rms", lambda s: s.hi == pytest.approx(1.2e-3)),
    ("at least 150 mV of eye height", "eye_v", lambda s: s.lo == pytest.approx(0.15)),
    ("area no more than 0.02 mm^2", "area", lambda s: s.hi == pytest.approx(2e-8)),
])
def test_offline_parser_extracts_constraints(text, name, check):
    sheet = parse_spec_request_offline(text)
    assert check(sheet[name])


def test_offline_parser_reads_the_data_rate():
    sheet = parse_spec_request_offline("design a 8 Gbps equaliser")
    assert sheet.operating.data_rate == pytest.approx(8e9)


def test_two_constraints_in_one_sentence_do_not_swap_direction():
    """The classic failure: 'at least' from a later clause hijacking 'under'."""
    sheet = parse_spec_request_offline(
        "keep power under 8 mW and give me at least 200 mV of eye height")
    assert sheet["power"].kind.value == "max"
    assert sheet["power"].hi == pytest.approx(8e-3)
    assert sheet["eye_v"].kind.value == "min"
    assert sheet["eye_v"].lo == pytest.approx(0.2)


def test_offline_parser_leaves_unmentioned_specs_alone():
    base = pcie_gen2_ctle()
    sheet = parse_spec_request_offline("keep power under 9 mW", base)
    assert sheet["eye_v"].lo == base["eye_v"].lo
    assert sheet["hd3_db"].hi == base["hd3_db"].hi


def test_range_spec_recentres_rather_than_collapsing():
    base = pcie_gen2_ctle()
    sheet = parse_spec_request_offline("put the peak at 2 GHz", base)
    s = sheet["fpeak"]
    assert s.lo < 2e9 < s.hi
    assert (s.hi - s.lo) == pytest.approx(base["fpeak"].hi - base["fpeak"].lo, rel=0.1)


# --------------------------------------------------------------------------- #
# end-to-end artifacts
# --------------------------------------------------------------------------- #
def test_signoff_produces_every_artifact(tmp_path, ctx):
    from nebula.signoff import run_signoff

    sheet = pcie_gen2_ctle()
    design = analytic_design(sheet, ctx)
    res = run_signoff(design, sheet, ctx, backend="surrogate", stage="fast",
                      outdir=tmp_path)

    for name in ("design.json", "signoff.json", "specs.json", "schematic.svg",
                 "report.html", "spec_table.txt"):
        assert (tmp_path / name).exists(), name
    assert list(tmp_path.glob("netlist_*.sp"))

    svg = (tmp_path / "schematic.svg").read_text(encoding="utf-8")
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "<!doctype html>" in html.lower()
    assert "surrogate" in html  # provenance must be stated

    data = json.loads((tmp_path / "signoff.json").read_text(encoding="utf-8"))
    assert len(data["per_corner"]) == len(res.per_corner) == len(corner_set("fast"))
    assert set(data["margins"]) == set(sheet.names)
