"""Offline spec parsing: a number binds to a spec by its *unit*, not by luck."""

from __future__ import annotations

import pytest

from nebula.llm import parse_spec_request_offline as parse
from nebula.specs import pcie_gen2_ctle


@pytest.fixture
def base():
    return pcie_gen2_ctle()


# --------------------------------------------------------------------------- #
# Binding without a keyword
# --------------------------------------------------------------------------- #
def test_wattage_binds_to_power_with_no_keyword(base):
    """'5 Gb/s CTLE under 10 mW' never says 'power'. Every reader still knows."""
    s = parse("5 Gb/s CTLE under 10 mW", base)
    assert s["power"].hi == pytest.approx(0.010)


def test_bare_volts_bind_to_eye_height(base):
    s = parse("at least 150 mV of eye", base)
    assert s["eye_v"].lo == pytest.approx(0.150)


def test_all_three_clauses_survive_one_sentence(base):
    """The original failure: only the last clause used to bind."""
    s = parse("5 Gb/s CTLE under 10 mW, at least 150 mV of eye, boost around 8 dB",
              base)
    assert s["power"].hi == pytest.approx(0.010)
    assert s["eye_v"].lo == pytest.approx(0.150)
    assert (s["peaking_db"].lo, s["peaking_db"].hi) == pytest.approx((3.5, 12.5))


def test_spec_named_explicitly_is_honoured(base):
    s = parse("power below 10 mW and eye_v at least 150 mV", base)
    assert s["power"].hi == pytest.approx(0.010)
    assert s["eye_v"].lo == pytest.approx(0.150)


# --------------------------------------------------------------------------- #
# Units disambiguate what a keyword cannot
# --------------------------------------------------------------------------- #
def test_ui_goes_to_eye_h_and_volts_to_eye_v(base):
    """'eye' matches both specs; only the unit tells them apart."""
    s = parse("eye width at least 0.5 UI, no more than 8 mW", base)
    assert s["eye_h"].lo == pytest.approx(0.5)
    assert s["eye_v"].lo == pytest.approx(base["eye_v"].lo)  # untouched
    assert s["power"].hi == pytest.approx(0.008)


def test_vrms_goes_to_noise_not_to_the_eye(base):
    s = parse("noise below 1.2 mVrms", base)
    assert s["noise_rms"].hi == pytest.approx(1.2e-3)
    assert s["eye_v"].lo == pytest.approx(base["eye_v"].lo)


def test_area_units_are_not_read_as_milli_metres(base):
    s = parse("area under 0.02 mm^2", base)
    assert s["area"].hi == pytest.approx(2e-8)


def test_db_still_needs_a_keyword_because_it_is_ambiguous(base):
    """dB could be peaking or HD3, so a bare dB must not bind blindly."""
    s = parse("something about 8 dB", base)
    assert (s["peaking_db"].lo, s["peaking_db"].hi) == pytest.approx((3.0, 12.0))
    assert s["hd3_db"].hi == pytest.approx(base["hd3_db"].hi)


def test_data_rate_is_not_mistaken_for_a_spec(base):
    s = parse("8 Gb/s link", base)
    assert s.operating.data_rate == pytest.approx(8e9)
    for name in ("power", "area", "noise_rms", "eye_v", "eye_h"):
        assert s[name].lo == pytest.approx(base[name].lo)
        assert s[name].hi == pytest.approx(base[name].hi)


# --------------------------------------------------------------------------- #
# Comparator direction
# --------------------------------------------------------------------------- #
def test_negated_comparators_are_not_read_backwards(base):
    s = parse("no more than 9 mW", base)
    assert s["power"].hi == pytest.approx(0.009)


def test_range_spec_recentres_instead_of_collapsing(base):
    width = base["fpeak"].hi - base["fpeak"].lo
    s = parse("peak at 2 GHz", base)
    assert s["fpeak"].hi - s["fpeak"].lo == pytest.approx(width)
    assert 0.5 * (s["fpeak"].lo + s["fpeak"].hi) == pytest.approx(2e9)
