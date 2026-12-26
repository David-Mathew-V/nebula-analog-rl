import math

import pytest

from nebula.specs import Spec, SpecKind, SpecSheet, pcie_gen2_ctle


def test_max_spec_margin_sign():
    s = Spec("power", SpecKind.MAX, hi=15e-3, units="W")
    assert s.margin(10e-3) > 0
    assert s.margin(15e-3) == pytest.approx(0.0, abs=1e-12)
    assert s.margin(20e-3) < 0


def test_min_spec_margin_sign():
    s = Spec("eye_v", SpecKind.MIN, lo=0.1, units="V")
    assert s.margin(0.15) > 0
    assert s.margin(0.05) < 0


def test_range_spec_is_positive_only_inside_window():
    s = Spec("peaking_db", SpecKind.RANGE, lo=3.0, hi=12.0, norm=6.0)
    assert s.margin(7.5) > 0
    assert s.margin(2.0) < 0
    assert s.margin(15.0) < 0
    # closest edge dominates
    assert s.margin(3.5) < s.margin(7.5)


def test_negative_db_spec_uses_absolute_normalisation():
    s = Spec("hd3_db", SpecKind.MAX, hi=-30.0, norm=10.0)
    assert s.margin(-40.0) == pytest.approx(1.0)
    assert s.margin(-20.0) == pytest.approx(-1.0)


def test_nan_is_a_failure_not_an_exception():
    s = Spec("power", SpecKind.MAX, hi=1.0)
    assert s.margin(float("nan")) < 0


def test_sheet_round_trip(tmp_path):
    sheet = pcie_gen2_ctle()
    p = tmp_path / "sheet.json"
    sheet.save(p)
    back = SpecSheet.load(p)
    assert back.names == sheet.names
    assert back.operating.data_rate == sheet.operating.data_rate
    assert back["power"].hi == sheet["power"].hi


def test_sheet_all_met_and_failures():
    sheet = pcie_gen2_ctle()
    good = {"peaking_db": 7.0, "fpeak": 1.8e9, "hd3_db": -40.0,
            "noise_rms": 0.8e-3, "power": 9e-3, "area": 1e-8,
            "eye_h": 0.55, "eye_v": 0.15}
    assert sheet.all_met(good)
    bad = dict(good, power=30e-3)
    assert not sheet.all_met(bad)
    assert sheet.failures(bad) == ["power"]


def test_rescaled_only_touches_named_specs():
    sheet = pcie_gen2_ctle()
    tight = sheet.rescaled(power=8e-3)
    assert tight["power"].hi == 8e-3
    assert tight["eye_v"].lo == sheet["eye_v"].lo


def test_goal_vector_is_finite_and_stable():
    sheet = pcie_gen2_ctle()
    g = sheet.goal_vector()
    assert len(g) == len(sheet)
    assert all(math.isfinite(v) for v in g)


def test_goal_vector_uses_per_spec_observation_normalisation():
    from nebula.metrics import normalise_metric

    sheet = pcie_gen2_ctle()
    g = sheet.goal_vector()
    expected = [normalise_metric(s.name, s.target) for s in sheet]
    assert g == pytest.approx(expected)
    assert max(abs(v) for v in g) <= 1.0

    pinned = sheet.with_setpoints({"peaking_db": 10.0, "fpeak": 2.2e9},
                                  rel_tol=0.05)
    assert pinned.goal_vector() == pytest.approx(
        [normalise_metric(s.name, s.target) for s in pinned])
    assert pinned.goal_vector() != pytest.approx(g)
