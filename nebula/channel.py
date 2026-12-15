"""Backplane / package channel model.

The channel is what makes the CTLE necessary, so the eye metrics are only as
meaningful as this model.  Two sources are supported:

* an analytic FR4 loss model -- ``loss_dB(f) = (a_skin*sqrt(f) + a_diel*f)*len``
  which is the standard first-order description of a stripline (skin effect
  gives the sqrt(f) term, dielectric loss the linear one);
* a measured/simulated response loaded from a Touchstone ``.s4p`` (differential
  insertion loss) or a two-column CSV.

Either way we build a **minimum-phase** frequency response.  Using magnitude
only with zero phase would give a symmetric, non-causal pulse response and
therefore symmetric ISI -- which would flatter the equaliser enormously, since
a real channel's ISI is dominated by the long post-cursor tail.  The phase is
recovered from the magnitude by the cepstral (Hilbert) method.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def minimum_phase_from_magnitude(mag: np.ndarray) -> np.ndarray:
    """Build a causal, minimum-phase spectrum from a magnitude response.

    ``mag`` is the one-sided magnitude on a uniform grid ``0 .. fs/2`` with
    ``len(mag) == n//2 + 1``.  Returns the one-sided complex spectrum.
    """
    n_half = len(mag)
    n = 2 * (n_half - 1)
    log_mag = np.log(np.maximum(mag, 1e-12))

    # Mirror to a full, even spectrum and take the real cepstrum.
    full = np.concatenate([log_mag, log_mag[-2:0:-1]])
    cep = np.fft.ifft(full).real

    # Fold the anti-causal half onto the causal half.
    fold = np.zeros_like(cep)
    fold[0] = cep[0]
    fold[1:n // 2] = 2.0 * cep[1:n // 2]
    fold[n // 2] = cep[n // 2]

    spec = np.exp(np.fft.fft(fold))
    return spec[:n_half]


@dataclass
class Channel:
    """Analytic FR4 channel."""

    length_in: float = 9.0  #: trace length, inches
    a_skin: float = 0.35  #: dB / (inch * sqrt(GHz))
    a_diel: float = 0.30  #: dB / (inch * GHz)
    dc_loss_db: float = 0.3  #: connector / via / return loss floor
    name: str = "fr4"

    # ------------------------------------------------------------------ #
    def loss_db(self, f: np.ndarray) -> np.ndarray:
        f_ghz = np.asarray(f, dtype=float) / 1e9
        return self.dc_loss_db + self.length_in * (
            self.a_skin * np.sqrt(np.maximum(f_ghz, 0.0)) + self.a_diel * f_ghz
        )

    def magnitude(self, f: np.ndarray) -> np.ndarray:
        return 10.0 ** (-self.loss_db(f) / 20.0)

    def response(self, f: np.ndarray) -> np.ndarray:
        """Complex, minimum-phase channel response on a uniform grid."""
        return minimum_phase_from_magnitude(self.magnitude(f))

    def insertion_loss_at(self, f: float) -> float:
        """Insertion loss in dB at one frequency (positive = loss)."""
        return float(self.loss_db(np.array([f]))[0])

    # ------------------------------------------------------------------ #
    @staticmethod
    def from_csv(path: str | Path, name: str = "measured") -> TabulatedChannel:
        """Two columns: frequency [Hz], insertion loss [dB, positive]."""
        data = np.loadtxt(str(path), delimiter=",", comments=("#", "!"))
        return TabulatedChannel(data[:, 0], data[:, 1], name=name)

    @staticmethod
    def from_touchstone(path: str | Path, name: str = "s4p") -> TabulatedChannel:
        """Differential insertion loss SDD21 from a 4-port Touchstone file.

        Assumes the common 1-2 / 3-4 port ordering (P1,N1,P2,N2) and a file in
        dB/angle or magnitude/angle format.
        """
        freqs: list[float] = []
        sdd21_db: list[float] = []
        unit_mult = 1e9
        fmt = "ma"
        rows: list[list[float]] = []
        for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.split("!")[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                toks = line[1:].split()
                if toks:
                    unit_mult = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}.get(
                        toks[0].lower(), 1e9)
                if len(toks) > 3:
                    fmt = toks[3].lower()
                continue
            rows.append([float(t) for t in line.split()])

        # Touchstone wraps one frequency point across several physical lines.
        flat: list[float] = []
        for r in rows:
            flat.extend(r)
        stride = 1 + 2 * 16
        n_pts = len(flat) // stride
        def sij(block: list[float], a: int, b: int) -> complex:
            k = 2 * (4 * (a - 1) + (b - 1))
            mag, ang = block[k], block[k + 1]
            mag_lin = 10.0 ** (mag / 20.0) if fmt == "db" else mag
            return mag_lin * np.exp(1j * np.deg2rad(ang))

        for i in range(n_pts):
            blk = flat[i * stride:(i + 1) * stride]
            f = blk[0] * unit_mult
            s = blk[1:]
            # SDD21 = 0.5 * (S31 - S41 - S32 + S42) for P1=1,N1=2,P2=3,N2=4
            sdd = 0.5 * (sij(s, 3, 1) - sij(s, 4, 1) - sij(s, 3, 2) + sij(s, 4, 2))
            freqs.append(f)
            sdd21_db.append(-20.0 * np.log10(max(abs(sdd), 1e-12)))
        return TabulatedChannel(np.array(freqs), np.array(sdd21_db), name=name)


@dataclass
class TabulatedChannel(Channel):
    """Channel defined by a measured insertion-loss table."""

    f_tab: np.ndarray = None  # type: ignore[assignment]
    loss_tab: np.ndarray = None  # type: ignore[assignment]

    def __init__(self, f_tab: np.ndarray, loss_tab: np.ndarray, name: str = "measured"):
        super().__init__(name=name)
        order = np.argsort(f_tab)
        self.f_tab = np.asarray(f_tab, dtype=float)[order]
        self.loss_tab = np.asarray(loss_tab, dtype=float)[order]

    def loss_db(self, f: np.ndarray) -> np.ndarray:
        f = np.asarray(f, dtype=float)
        out = np.interp(f, self.f_tab, self.loss_tab,
                        left=float(self.loss_tab[0]), right=float(self.loss_tab[-1]))
        # Extrapolate above the measured band along the last local slope,
        # otherwise the eye is optimistic at high frequency.
        if f.max() > self.f_tab[-1] and len(self.f_tab) > 2:
            slope = ((self.loss_tab[-1] - self.loss_tab[-2])
                     / max(self.f_tab[-1] - self.f_tab[-2], 1.0))
            hi = f > self.f_tab[-1]
            out[hi] = self.loss_tab[-1] + slope * (f[hi] - self.f_tab[-1])
        return out


def default_channel(length_in: float = 9.0) -> Channel:
    """~11.7 dB of insertion loss at the 2.5 GHz Nyquist of PCIe Gen2."""
    return Channel(length_in=length_in)
