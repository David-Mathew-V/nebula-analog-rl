"""Statistical eye measurement by Peak Distortion Analysis (PDA).

Why PDA instead of a PRBS transient
-----------------------------------
The obvious way to measure an eye is to drive a long PRBS through the circuit
in a transient simulation and overlay the UIs.  For a 5 Gb/s link you need
~10k UI to see a meaningful worst case, which is a 2 us transient with sub-ps
steps: seconds to minutes of SPICE per evaluation, and it is the single
biggest cost in a naive RL loop.

PDA gets the *worst-case* eye from the **pulse response** alone.  For a linear
channel the worst data pattern is known analytically: every interfering cursor
takes the sign that closes the eye.  One AC sweep gives the pulse response,
and the eye contour follows in a few hundred microseconds of numpy.  This is
also what SerDes designers actually use for link budgeting, so it is not a
shortcut -- it is the industry-standard metric.

Cost per evaluation drops from ~10 s to ~0.3 ms, and the channel response and
pulse spectrum are precomputed once per operating point, so the only per-design
work is one complex multiply and one inverse FFT.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channel import Channel


@dataclass
class EyeResult:
    eye_h: float  #: horizontal opening, UI
    eye_v: float  #: vertical opening, V (differential, peak-to-peak)
    main_cursor: float  #: c0, V
    pre_cursor: float  #: c-1, V
    post_cursor1: float  #: c+1 before the DFE, V
    post_cursor1_res: float  #: c+1 after the DFE, V
    residual_isi: float  #: sum of |cursors| at the best phase, V
    dfe_tap_v: float  #: DFE feedback amplitude, V
    best_phase_ui: float  #: sampling phase of the widest opening, UI from peak
    contour_ui: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    contour_v: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    pulse_t: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    pulse_v: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]


class EyeAnalyzer:
    """Pre-computes everything that does not depend on the equaliser.

    Construct once per operating point (data rate, channel, launch amplitude)
    and call :meth:`eye` for each candidate design.
    """

    def __init__(
        self,
        ui: float,
        channel: Channel,
        tx_swing_vppd: float = 0.8,
        n_ui: int = 128,
        samples_per_ui: int = 32,
        pulse_start_ui: int = 10,
        n_pre: int = 6,
        n_post: int = 40,
    ):
        self.ui = float(ui)
        self.m = int(samples_per_ui)
        self.n = int(n_ui) * self.m
        self.dt = self.ui / self.m
        self.amp = 0.5 * float(tx_swing_vppd)  # NRZ levels are +/- amp
        self.n_pre = int(n_pre)
        self.n_post = int(n_post)

        self.f = np.fft.rfftfreq(self.n, d=self.dt)

        # A single-UI rectangular launch pulse, placed far enough into the
        # record that pre-cursors cannot wrap around the FFT boundary.
        x = np.zeros(self.n)
        s0 = pulse_start_ui * self.m
        x[s0:s0 + self.m] = self.amp
        self._x_spec = np.fft.rfft(x)

        self.h_ch = channel.response(self.f)
        # Everything the equaliser does not change, folded into one array.
        self._pre_spec = self._x_spec * self.h_ch

        self.t = np.arange(self.n) * self.dt

    # ------------------------------------------------------------------ #
    @property
    def freqs(self) -> np.ndarray:
        """Frequency grid on which the equaliser response must be supplied."""
        return self.f

    def pulse_response(self, h_eq: np.ndarray | None = None) -> np.ndarray:
        spec = self._pre_spec if h_eq is None else self._pre_spec * h_eq
        return np.fft.irfft(spec, n=self.n)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _peak_index(y: np.ndarray) -> int:
        """Index of the pulse peak, robust to a flat top.

        ``argmax`` returns the *first* sample of a plateau, which biases the
        sampling-phase sweep by half a UI when the response is nearly square
        (a short, low-loss channel).  Taking the centroid of the samples within
        0.1% of the maximum fixes that and is identical on a rounded peak.
        """
        mag = np.abs(y)
        peak = float(mag.max())
        if peak <= 0:
            return 0
        near = np.flatnonzero(mag >= 0.999 * peak)
        # Guard against a second, far-away lobe dragging the centroid away.
        first = int(near[0])
        near = near[near - first < len(y) // 4]
        return int(round(float(near.mean())))

    def eye(self, h_eq: np.ndarray | None = None, dfe_w1: float = 0.0,
            noise_rms: float = 0.0, q_ber: float = 0.0,
            keep_waveform: bool = False) -> EyeResult:
        """Worst-case eye after the equaliser and a 1-tap DFE.

        ``noise_rms`` / ``q_ber`` optionally derate the opening by ``2*Q*sigma``
        (Q = 7.03 for BER 1e-12).  Left at zero by default because the problem
        statement scores noise as its own spec.
        """
        y = self.pulse_response(h_eq)

        # The CTLE is a common-source stage and inverts; work with the
        # magnitude-aligned pulse so cursor bookkeeping stays sign-free.
        p = self._peak_index(y)
        y = y * np.sign(y[p] if y[p] != 0 else 1.0)

        m = self.m
        phases = np.arange(-m // 2, m // 2)  # sampling phase sweep, one UI
        ks = np.arange(-self.n_pre, self.n_post + 1)
        idx = p + phases[:, None] + ks[None, :] * m
        idx = np.clip(idx, 0, self.n - 1)
        c = y[idx]  # (phases, cursors)

        k0 = self.n_pre  # column of the main cursor
        k1 = k0 + 1  # first post-cursor

        # The DFE feedback amplitude is a fixed voltage in silicon: it is set
        # from the main cursor at the nominal sampling instant, not retuned per
        # sampling phase.
        c0_nom = float(y[p])
        tap_v = float(np.clip(dfe_w1, 0.0, 1.0)) * c0_nom

        resid = np.abs(c)
        resid[:, k1] = np.abs(c[:, k1] - tap_v)
        isi = resid.sum(axis=1) - np.abs(c[:, k0])

        derate = 2.0 * q_ber * noise_rms if (q_ber > 0 and noise_rms > 0) else 0.0
        v_open = 2.0 * (c[:, k0] - isi) - derate

        best = int(np.argmax(v_open))
        eye_v = float(max(v_open[best], 0.0))

        # Horizontal opening: the *contiguous* run of open phases containing
        # the best one.  Counting all open phases would over-report when the
        # contour has a second lobe from a reflection.
        #
        # The two edges are interpolated to the actual zero crossing rather
        # than counted in whole samples: at 32 samples/UI the quantum is
        # 0.031 UI, which is enough to flatten the spec into a staircase and
        # give the agent a plateau to sit on.
        open_mask = v_open > 0.0
        if not open_mask[best]:
            eye_h = 0.0
        else:
            lo = best
            while lo - 1 >= 0 and open_mask[lo - 1]:
                lo -= 1
            hi = best
            while hi + 1 < len(open_mask) and open_mask[hi + 1]:
                hi += 1
            left = float(lo)
            if lo - 1 >= 0:
                span = v_open[lo] - v_open[lo - 1]
                left = lo - (v_open[lo] / span if span > 0 else 0.5)
            right = float(hi)
            if hi + 1 < len(v_open):
                span = v_open[hi] - v_open[hi + 1]
                right = hi + (v_open[hi] / span if span > 0 else 0.5)
            eye_h = min((right - left) / float(m), 1.0)

        res = EyeResult(
            eye_h=float(eye_h),
            eye_v=eye_v,
            main_cursor=c0_nom,
            pre_cursor=float(c[m // 2, k0 - 1]),
            post_cursor1=float(c[m // 2, k1]),
            post_cursor1_res=float(c[m // 2, k1] - tap_v),
            residual_isi=float(isi[best]),
            dfe_tap_v=tap_v,
            best_phase_ui=float(phases[best]) / m,
            contour_ui=phases / float(m),
            contour_v=v_open,
        )
        if keep_waveform:
            res.pulse_t = self.t - self.t[p]
            res.pulse_v = y
        return res

    # ------------------------------------------------------------------ #
    def reference_eye(self) -> EyeResult:
        """Eye with the channel only -- the 'before equalisation' baseline."""
        return self.eye(None, 0.0)

    def optimal_dfe_weight(self, h_eq: np.ndarray | None = None,
                           w_max: float = 0.6) -> float:
        """The tap weight that exactly cancels the first post-cursor.

        Used by the analytic warm start and as a reference in the report; the
        agent is free to choose something else (a smaller tap trades ISI
        cancellation against DFE error propagation and summer power).
        """
        y = self.pulse_response(h_eq)
        p = self._peak_index(y)
        y = y * np.sign(y[p] if y[p] != 0 else 1.0)
        c0, c1 = float(y[p]), float(y[min(p + self.m, self.n - 1)])
        if c0 <= 0:
            return 0.0
        return float(np.clip(c1 / c0, 0.0, w_max))


def interp_response(f_target: np.ndarray, f_src: np.ndarray,
                    h_src: np.ndarray) -> np.ndarray:
    """Resample a simulated AC response onto the FFT grid.

    Magnitude is interpolated in dB against log-frequency and phase against
    log-frequency after unwrapping -- interpolating the complex value directly
    would ripple badly across a decade-spaced SPICE sweep.  Below the first
    simulated point the response is held at its DC value; above the last point
    it continues along the final magnitude slope with the phase held, which
    keeps the pulse response causal-looking rather than ringing.
    """
    f_target = np.asarray(f_target, dtype=float)
    f_src = np.asarray(f_src, dtype=float)
    h_src = np.asarray(h_src)

    order = np.argsort(f_src)
    f_src, h_src = f_src[order], h_src[order]
    keep = f_src > 0
    f_src, h_src = f_src[keep], h_src[keep]
    if len(f_src) < 2:
        return np.full_like(f_target, h_src[0] if len(h_src) else 1.0, dtype=complex)

    lf_src = np.log10(f_src)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h_src), 1e-18))
    ph = np.unwrap(np.angle(h_src))

    lf = np.log10(np.maximum(f_target, f_src[0] * 1e-3))
    mag_i = np.interp(lf, lf_src, mag_db)
    ph_i = np.interp(lf, lf_src, ph)

    hi = f_target > f_src[-1]
    if hi.any():
        slope = (mag_db[-1] - mag_db[-2]) / max(lf_src[-1] - lf_src[-2], 1e-9)
        mag_i[hi] = mag_db[-1] + slope * (lf[hi] - lf_src[-1])
        ph_i[hi] = ph[-1]

    lo = f_target < f_src[0]
    mag_i[lo] = mag_db[0]
    ph_i[lo] = 0.0

    return 10.0 ** (mag_i / 20.0) * np.exp(1j * ph_i)
