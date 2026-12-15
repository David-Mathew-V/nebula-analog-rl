import numpy as np
import pytest

from nebula.channel import Channel, minimum_phase_from_magnitude
from nebula.pda import EyeAnalyzer, interp_response


@pytest.fixture
def ui():
    return 1.0 / 5.0e9


def test_minimum_phase_reconstruction_preserves_magnitude():
    f = np.fft.rfftfreq(1024, d=1e-12)
    mag = 1.0 / (1.0 + (f / 5e9) ** 2)
    h = minimum_phase_from_magnitude(mag)
    assert np.allclose(np.abs(h), mag, rtol=1e-6, atol=1e-9)


def test_minimum_phase_pulse_response_is_causal(ui):
    """A zero-phase response would put energy before the launch edge."""
    an = EyeAnalyzer(ui, Channel(length_in=12.0), n_ui=64, samples_per_ui=16,
                     pulse_start_ui=10)
    y = an.pulse_response()
    launch = 10 * an.m
    pre = np.abs(y[: launch - an.m]).max()
    post = np.abs(y).max()
    assert pre < 0.05 * post


def test_lossless_channel_gives_a_nearly_full_eye(ui):
    an = EyeAnalyzer(ui, Channel(length_in=0.0, dc_loss_db=0.0),
                     tx_swing_vppd=0.8, n_ui=64, samples_per_ui=32)
    eye = an.eye()
    assert eye.eye_v == pytest.approx(0.8, rel=0.10)
    assert eye.eye_h > 0.85


def test_lossy_channel_closes_the_eye(ui):
    an = EyeAnalyzer(ui, Channel(length_in=14.0), n_ui=128, samples_per_ui=32)
    eye = an.eye()
    assert eye.eye_v < 0.20
    assert eye.eye_h < 0.6


def test_ctle_boost_reopens_the_eye(ui):
    """A one-zero/two-pole boost must beat the unequalised channel."""
    an = EyeAnalyzer(ui, Channel(length_in=10.0), n_ui=128, samples_per_ui=32)
    f = an.freqs
    s = 2j * np.pi * f
    # zero at 0.7 GHz, poles at 3.5 GHz and 9 GHz -> ~14 dB of boost
    h = (1 + s / (2 * np.pi * 0.7e9)) / (
        (1 + s / (2 * np.pi * 3.5e9)) * (1 + s / (2 * np.pi * 9e9)))
    before = an.eye()
    after = an.eye(h)
    assert after.eye_v > before.eye_v
    assert after.eye_h > before.eye_h


def test_dfe_removes_the_first_post_cursor(ui):
    an = EyeAnalyzer(ui, Channel(length_in=12.0), n_ui=128, samples_per_ui=32)
    w = an.optimal_dfe_weight(None, w_max=0.6)
    assert 0.0 <= w <= 0.6
    no_dfe = an.eye(None, 0.0)
    with_dfe = an.eye(None, w)
    assert abs(with_dfe.post_cursor1_res) <= abs(no_dfe.post_cursor1) + 1e-12
    assert with_dfe.eye_v >= no_dfe.eye_v


def test_eye_contour_shape(ui):
    an = EyeAnalyzer(ui, Channel(length_in=8.0), n_ui=128, samples_per_ui=32)
    eye = an.eye(None, 0.2)
    assert len(eye.contour_ui) == 32
    assert eye.eye_v == pytest.approx(max(eye.contour_v.max(), 0.0), abs=1e-9)
    assert -0.5 <= eye.best_phase_ui < 0.5


def test_interp_response_matches_at_sample_points():
    f_src = np.logspace(6, 10, 60)
    h_src = 1.0 / (1.0 + 1j * f_src / 3e9)
    f_tgt = np.array([1e7, 1e8, 1e9, 3e9])
    h = interp_response(f_tgt, f_src, h_src)
    ref = 1.0 / (1.0 + 1j * f_tgt / 3e9)
    assert np.allclose(np.abs(h), np.abs(ref), rtol=0.05)


def test_interp_response_extrapolates_above_the_sweep():
    f_src = np.logspace(6, 9, 40)
    h_src = 1.0 / (1.0 + 1j * f_src / 1e8)
    h = interp_response(np.array([1e10]), f_src, h_src)
    # one pole: a decade past the last point should be ~20 dB lower
    assert abs(h[0]) < abs(1.0 / (1.0 + 1j * 1e9 / 1e8)) / 5.0
