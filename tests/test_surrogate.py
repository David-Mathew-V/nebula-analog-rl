import math

import numpy as np
import pytest

from nebula.analytic import analytic_design
from nebula.layout import area_breakdown
from nebula.pdk import Corner, get_pdk
from nebula.sim.base import EvalContext, summarize_response
from nebula.sim.surrogate import SurrogateBackend
from nebula.specs import pcie_gen2_ctle


@pytest.fixture
def ctx():
    sheet = pcie_gen2_ctle()
    return EvalContext(pdk=get_pdk("generic130"), operating=sheet.operating)


@pytest.fixture
def sur(ctx):
    return SurrogateBackend(ctx)


@pytest.fixture
def base(ctx):
    return analytic_design(pcie_gen2_ctle(), ctx)


def test_analytic_design_is_inside_the_space_and_biases_up(ctx, sur, base):
    for p in ctx.space:
        assert p.lo <= base[p.name] <= p.hi
    ss = sur.small_signal(base, Corner(vdd=ctx.operating.vdd))
    assert ss.valid, ss.reason
    assert ss.sat_margin > 0
    assert ss.tail_margin > 0


def test_dc_gain_matches_the_closed_form(ctx, sur, base):
    """|H(0)| must equal gm*ROUT/(1 + gm*RS/2) exactly -- no fitting involved."""
    c = Corner(vdd=ctx.operating.vdd)
    ss = sur.small_signal(base, c)
    h = sur.response(ss, ctx.freqs)
    predicted = ss.gm * ss.rout / (1.0 + ss.gm * ss.rs / 2.0)
    assert abs(h[0]) == pytest.approx(predicted, rel=1e-9)


def test_low_frequency_boost_is_exactly_one_plus_gm_rs_over_two(ctx, sur, base):
    c = Corner(vdd=ctx.operating.vdd)
    for rs in (100.0, 400.0, 1200.0):
        ss = sur.small_signal(dict(base, rs=rs), c)
        assert ss.boost_lf == pytest.approx(1.0 + ss.gm * ss.rs / 2.0, rel=1e-12)


def test_boost_grows_with_degeneration(ctx, sur, base):
    """Measured peaking rises with RS -- as long as the boost's own pole stays
    below the output pole, which is where a CTLE is designed to sit."""
    c = Corner(vdd=ctx.operating.vdd)
    peaks = []
    for rs in (100.0, 400.0, 1200.0):
        m = sur.evaluate(dict(base, rs=rs), c)
        ss = sur.small_signal(dict(base, rs=rs), c)
        assert m.valid
        assert ss.f_pole1 < ss.f_pole2, "test point outside the peaked regime"
        peaks.append(m.peaking_db)
    assert all(b > a for a, b in zip(peaks, peaks[1:], strict=False)), peaks


def test_zero_frequency_follows_one_over_rs_cs(ctx, sur, base):
    c = Corner(vdd=ctx.operating.vdd)
    ss = sur.small_signal(base, c)
    assert ss.f_zero == pytest.approx(1.0 / (2 * math.pi * ss.rs * ss.cs), rel=1e-9)
    assert ss.f_pole1 == pytest.approx(ss.f_zero * ss.boost_lf, rel=1e-9)


def test_peak_frequency_falls_as_cs_grows(ctx, sur, base):
    """CS scales the zero as 1/CS, so the peak walks down in frequency.

    Sampled around the design's own CS: below the peaked regime the response
    has no maximum at all and 'peak frequency' is undefined, which is a real
    property of the topology rather than something to test around.
    """
    c = Corner(vdd=ctx.operating.vdd)
    fps = []
    for k in (0.5, 1.0, 2.0):
        m = sur.evaluate(dict(base, cs=ctx.space["cs"].clip(base["cs"] * k)), c)
        assert m.valid and m.fpeak > 0, f"no peak at cs x{k}"
        fps.append(m.fpeak)
    assert all(b < a for a, b in zip(fps, fps[1:], strict=False)), fps


def test_metrics_are_finite_and_signed_correctly(ctx, sur, base):
    m = sur.evaluate(base, Corner(vdd=ctx.operating.vdd))
    assert m.valid, m.fail_reason
    for k, v in m.as_dict().items():
        assert math.isfinite(v), k
    assert m.power > 0
    assert m.area > 0
    assert m.noise_rms > 0
    assert m.hd3_db < 0  # distortion is below the fundamental
    assert 0.0 <= m.eye_h <= 1.0


def test_power_tracks_tail_current(ctx, sur, base):
    c = Corner(vdd=ctx.operating.vdd)
    lo = sur.evaluate(dict(base, itail=1e-3), c)
    hi = sur.evaluate(dict(base, itail=4e-3), c)
    assert hi.power > lo.power


def test_noise_falls_as_gm_rises(ctx, sur, base):
    """More transconductance means less input-referred noise, all else equal."""
    c = Corner(vdd=ctx.operating.vdd)
    narrow = sur.evaluate(dict(base, w1=base["w1"] * 0.4), c)
    wide = sur.evaluate(dict(base, w1=min(base["w1"] * 2.5, ctx.space["w1"].hi)), c)
    if narrow.valid and wide.valid:
        assert wide.noise_rms < narrow.noise_rms


def test_invalid_bias_is_flagged_with_a_reason_and_severity(ctx, sur, base):
    c = Corner(vdd=ctx.operating.vdd)
    # An enormous load resistor pulls the output common mode to ground.
    m = sur.evaluate(dict(base, rd=ctx.space["rd"].hi, itail=ctx.space["itail"].hi), c)
    assert not m.valid
    assert m.fail_reason
    assert m.extra.get("severity", 0) > 0


def test_slow_corner_is_not_better_than_typical(ctx, sur, base):
    tt = sur.evaluate(base, Corner("tt", ctx.operating.vdd, 27.0))
    ss = sur.evaluate(base, Corner("ss", ctx.operating.vdd * 0.95, 125.0))
    if tt.valid and ss.valid:
        assert ss.bw_3db <= tt.bw_3db * 1.05


def test_area_breakdown_sums(ctx, base):
    parts = area_breakdown(base, ctx.pdk, Corner())
    named = {k: v for k, v in parts.items() if k not in ("total", "raw_total")}
    assert sum(named.values()) == pytest.approx(parts["raw_total"], rel=1e-9)
    assert parts["total"] == pytest.approx(parts["raw_total"] * ctx.pdk.area_overhead)


def test_summarize_response_on_a_synthetic_boost():
    f = np.linspace(0, 4e10, 20001)
    s = 2j * np.pi * f
    h = (1 + s / (2 * np.pi * 1e9)) / (
        (1 + s / (2 * np.pi * 4e9)) * (1 + s / (2 * np.pi * 20e9)))
    out = summarize_response(f, h)
    assert out["dc_gain_db"] == pytest.approx(0.0, abs=0.01)
    assert out["peaking_db"] == pytest.approx(20 * math.log10(4.0), abs=2.0)
    assert 2e9 < out["fpeak"] < 2e10
