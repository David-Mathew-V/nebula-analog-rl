import math

import pytest

from nebula.device import MosModel, thermal_voltage
from nebula.pdk import Corner, get_pdk


@pytest.fixture
def model():
    return MosModel(get_pdk("generic130"), 27.0)


def test_weak_inversion_gm_id_approaches_the_theoretical_limit(model):
    """gm/ID -> 1/(n*phit) as the inversion coefficient goes to zero."""
    op = model.op(w=50e-6, l=1e-6, id_=1e-9)
    limit = 1.0 / (model.n * model.phit)
    assert op.ic < 0.05
    assert op.gm_id == pytest.approx(limit, rel=0.05)


def test_strong_inversion_gm_id_falls_with_current(model):
    ops = [model.op(20e-6, 0.13e-6, i) for i in (50e-6, 500e-6, 5e-3)]
    gm_ids = [o.gm_id for o in ops]
    assert gm_ids[0] > gm_ids[1] > gm_ids[2]
    assert ops[0].ic < ops[1].ic < ops[2].ic


def test_gm_is_monotone_in_width(model):
    gms = [model.op(w, 0.13e-6, 1e-3).gm for w in (5e-6, 20e-6, 80e-6)]
    assert gms[0] < gms[1] < gms[2]


def test_velocity_saturation_caps_gm(model):
    """gm must stay below W*Cox*vsat no matter how much current we push."""
    w = 10e-6
    cap = w * model.cox * model.pdk.vsat
    op = model.op(w, 0.13e-6, 20e-3)
    assert op.gm < cap


def test_temperature_lowers_mobility_and_threshold():
    pdk = get_pdk("generic130")
    cold, hot = MosModel(pdk, 0.0), MosModel(pdk, 125.0)
    assert hot.mu < cold.mu
    assert hot.vth < cold.vth
    assert hot.phit > cold.phit


def test_slow_corner_raises_threshold_and_lowers_mobility():
    pdk = get_pdk("generic130")
    ss = MosModel(pdk.at_corner(Corner("ss")), 27.0)
    tt = MosModel(pdk.at_corner(Corner("tt")), 27.0)
    assert ss.vth > tt.vth
    assert ss.mu < tt.mu
    assert ss.op(20e-6, 0.13e-6, 1e-3).gm < tt.op(20e-6, 0.13e-6, 1e-3).gm


def test_area_scales_with_geometry(model):
    a1 = model.device_area(10e-6, 0.13e-6)
    a2 = model.device_area(20e-6, 0.13e-6)
    assert a2 > a1
    assert model.resistor_area(1000.0) > model.resistor_area(100.0)
    assert model.capacitor_area(1e-12) > model.capacitor_area(1e-13)


def test_thermal_voltage_at_room_temperature():
    assert thermal_voltage(27.0) == pytest.approx(0.02585, rel=0.01)


def test_ft_is_physically_plausible(model):
    """A 130 nm device at moderate inversion should land in the tens of GHz."""
    op = model.op(20e-6, 0.13e-6, 1e-3)
    assert 5e9 < op.ft < 400e9
    assert math.isfinite(op.gain) and op.gain > 1.0
