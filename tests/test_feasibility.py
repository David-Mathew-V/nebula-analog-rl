"""Feasibility verdict and the two alternate designs."""

from nebula.analytic import analytic_design
from nebula.feasibility import (
    CONFLICT,
    FEASIBLE,
    NOTHING_VALID,
    OTHER_SPECS_UNREACHABLE,
    TARGET_UNREACHABLE,
    assess,
)
from nebula.pdk import get_pdk
from nebula.sim.base import EvalContext
from nebula.sim.evaluator import DesignEvaluator
from nebula.sim.surrogate import SurrogateBackend
from nebula.specs import pcie_gen2_ctle

_VERDICTS = {CONFLICT, TARGET_UNREACHABLE, OTHER_SPECS_UNREACHABLE, NOTHING_VALID}


def _ctx(sheet):
    return EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)


def test_feasible_primary_short_circuits():
    sheet = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 7.0, "fpeak": 1.8e9}, rel_tol=0.05)
    ctx = _ctx(sheet)
    d = analytic_design(sheet, ctx)
    ev = DesignEvaluator(SurrogateBackend(ctx), sheet, ctx, stage="nominal")
    primary = ev.evaluate(d, escalate=False)
    primary.all_met = True
    try:
        rep = assess(d, sheet, ctx, primary, backend="surrogate",
                     stage="nominal", restarts=1, evals=5)
        assert rep.verdict == FEASIBLE
        assert rep.alt_target is None and rep.alt_specs is None
    finally:
        ev.close()


def test_impossible_target_returns_alternates():
    # Nobody can hold 20 dB / 5 GHz with this topology, so the target-first
    # search must come up short and the verdict must say why.
    sheet = pcie_gen2_ctle().with_setpoints(
        {"peaking_db": 20.0, "fpeak": 5e9}, rel_tol=0.05)
    ctx = _ctx(sheet)
    d = analytic_design(sheet, ctx)
    ev = DesignEvaluator(SurrogateBackend(ctx), sheet, ctx, stage="nominal")
    primary = ev.evaluate(d, escalate=False)
    try:
        rep = assess(d, sheet, ctx, primary, backend="surrogate",
                     stage="nominal", refine_stage="nominal",
                     restarts=1, evals=20, rounds=1, seed=2)
    finally:
        ev.close()

    assert rep.verdict in _VERDICTS
    assert rep.alt_target is not None
    assert rep.alt_specs is not None
    assert rep.evidence["restarts_run"] >= 1
    payload = rep.to_dict()
    assert payload["verdict"] == rep.verdict
    assert payload["alt_target"]["design"]
    assert payload["alt_specs"]["design"]
    assert "unreachable" in " ".join(rep.notes).lower()
