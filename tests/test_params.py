import numpy as np
import pytest

from nebula.params import ctle_design_space, fmt_eng


@pytest.fixture
def space():
    return ctle_design_space()


def test_unit_round_trip(space):
    d = space.default()
    back = space.from_unit(space.to_unit(d))
    for p in space:
        assert back[p.name] == pytest.approx(d[p.name], rel=1e-9)


def test_unit_bounds_map_to_parameter_bounds(space):
    lo = space.from_unit([-1.0] * len(space))
    hi = space.from_unit([1.0] * len(space))
    for p in space:
        assert lo[p.name] == pytest.approx(p.lo, rel=1e-9)
        assert hi[p.name] == pytest.approx(p.hi, rel=1e-9)


def test_log_scaling_is_geometric(space):
    p = space["rs"]
    mid = p.from_unit(0.0)
    assert mid == pytest.approx((p.lo * p.hi) ** 0.5, rel=1e-9)


def test_delta_action_stays_in_bounds(space):
    rng = np.random.default_rng(0)
    d = space.default()
    for _ in range(200):
        d = space.apply_action(d, rng.uniform(-1, 1, len(space)),
                               mode="delta", rate=0.3)
        for p in space:
            assert p.lo - 1e-12 <= d[p.name] <= p.hi * (1 + 1e-12)


def test_delta_step_size_is_a_fraction_of_the_span(space):
    d = space.default()
    moved = space.apply_action(d, [1.0] * len(space), mode="delta", rate=0.5)
    u0 = np.array(space.to_unit(d))
    u1 = np.array(space.to_unit(moved))
    step = u1 - u0
    assert np.all(step <= 0.5 + 1e-9)
    assert np.any(step > 0.4)


def test_absolute_mode_ignores_the_current_design(space):
    a = [0.3] * len(space)
    d1 = space.apply_action(space.default(), a, mode="absolute")
    d2 = space.apply_action(space.sample(np.random.default_rng(1)), a, mode="absolute")
    for p in space:
        assert d1[p.name] == pytest.approx(d2[p.name], rel=1e-12)


def test_sample_around_stays_local(space):
    rng = np.random.default_rng(3)
    centre = space.default()
    near = space.sample(rng, around=centre, spread=0.05)
    u_c = np.array(space.to_unit(centre))
    u_n = np.array(space.to_unit(near))
    assert np.max(np.abs(u_n - u_c)) <= 0.05 + 1e-9


def test_clip_respects_bounds(space):
    wild = {p.name: p.hi * 100 for p in space}
    clipped = space.clip(wild)
    for p in space:
        assert clipped[p.name] == pytest.approx(p.hi)


@pytest.mark.parametrize("value,unit,expected", [
    (1.23e-6, "m", "1.23 um"),
    (4.7e-12, "F", "4.7 pF"),
    (2.5e9, "Hz", "2.5 GHz"),
    (0.0, "V", "0 V"),
    (330.0, "ohm", "330 ohm"),
])
def test_eng_formatting(value, unit, expected):
    assert fmt_eng(value, unit) == expected
