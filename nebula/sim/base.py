"""Backend interface and the shared evaluation context."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..channel import Channel, default_channel
from ..metrics import Metrics
from ..params import Design, DesignSpace
from ..pda import EyeAnalyzer
from ..pdk import PDK, Corner, get_pdk
from ..specs import Operating


@dataclass
class EvalContext:
    """Everything a backend needs that does not change per design.

    Constructed once and shared by every backend and every environment
    instance, because the expensive parts (channel minimum-phase response,
    FFT grids, pulse spectrum) only depend on the operating point.
    """

    pdk: PDK = field(default_factory=get_pdk)
    operating: Operating = field(default_factory=Operating)
    space: DesignSpace | None = None
    channel: Channel = field(default_factory=default_channel)
    samples_per_ui: int = 32
    n_ui: int = 128
    mirror_ratio: float = 8.0  #: tail mirror ratio; reference branch is 1/N
    dfe_latch_power: float = 1.2e-3  #: fixed clock + latch power of the 1-tap DFE, W
    dfe_area: float = 400e-12  #: fixed DFE summer + latch area, m^2 (400 um^2)
    dfe_summer_cap: float = 20e-15  #: DFE summer input cap loading each output, F
    r_source_diff: float = 50.0  #: half-circuit source resistance of a 100 ohm link
    _analyzer: EyeAnalyzer | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.space is None:
            from ..params import ctle_design_space

            self.space = ctle_design_space(self.pdk.vdd_nom)
        if self.channel is not None and hasattr(self.channel, "length_in"):
            # Keep the channel and the spec sheet consistent.
            self.channel.length_in = self.operating.channel_length_in

    @property
    def analyzer(self) -> EyeAnalyzer:
        if self._analyzer is None:
            self._analyzer = EyeAnalyzer(
                ui=self.operating.ui,
                channel=self.channel,
                tx_swing_vppd=self.operating.tx_swing_vppd,
                n_ui=self.n_ui,
                samples_per_ui=self.samples_per_ui,
            )
        return self._analyzer

    @property
    def freqs(self) -> np.ndarray:
        return self.analyzer.freqs


class SimBackend(ABC):
    """Maps (design, corner) -> Metrics."""

    name: str = "base"

    def __init__(self, ctx: EvalContext):
        self.ctx = ctx

    @abstractmethod
    def evaluate(self, design: Design, corner: Corner) -> Metrics:
        """Evaluate one design at one PVT corner."""

    def evaluate_many(self, design: Design, corners: list[Corner]) -> list[Metrics]:
        """Default serial implementation; backends may parallelise."""
        return [self.evaluate(design, c) for c in corners]

    def update_context(self, ctx: EvalContext) -> None:
        """Point the backend at a new use case without discarding its state.

        Backends that precompute operating-point-derived data (or own
        long-lived calibration state) override this instead of being rebuilt.
        """
        self.ctx = ctx

    def cache_tag(self) -> str:
        """Extra state that must invalidate cached results when it changes."""
        return ""

    def close(self) -> None:  # pragma: no cover - resource cleanup hook
        return None

    def __enter__(self) -> SimBackend:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Shared response post-processing
# --------------------------------------------------------------------------- #
def _parabolic_vertex(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """Vertex of the parabola through three (x, y) points, or None.

    Used to find the response peak between samples.  Without it the reported
    peak frequency is quantised to the analysis grid (39 MHz on the default FFT
    grid), which turns a smooth spec into a staircase and gives the agent a
    reward plateau to get stuck on.
    """
    x0, x1, x2 = (float(v) for v in x)
    y0, y1, y2 = (float(v) for v in y)
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if abs(denom) < 1e-30:
        return None
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    c = (x1 * x2 * (x1 - x2) * y0 + x2 * x0 * (x2 - x0) * y1
         + x0 * x1 * (x0 - x1) * y2) / denom
    if a >= 0:  # not a maximum
        return None
    xv = -b / (2.0 * a)
    if not (min(x0, x2) <= xv <= max(x0, x2)):
        return None
    return xv, a * xv * xv + b * xv + c


def summarize_response(f: np.ndarray, h: np.ndarray,
                       f_min: float = 1e7, f_max: float = 2e10) -> dict[str, float]:
    """DC gain, peaking, peak frequency and -3 dB bandwidth of |H(f)|.

    Peaking is measured against the DC gain, the peak is located to sub-grid
    resolution by a parabolic fit in log-frequency, and the bandwidth is the
    high-side frequency where the response drops 3 dB below its own peak (the
    correct definition for a peaked response -- referencing DC would report a
    meaningless number once the boost exceeds 3 dB).
    """
    mag = np.abs(h)
    ok = np.isfinite(mag) & (f >= 0)
    if not ok.any():
        return {"dc_gain_db": float("nan"), "peaking_db": float("nan"),
                "fpeak": float("nan"), "bw_3db": float("nan")}

    dc = float(mag[np.argmin(np.where(f > 0, f, np.inf))]) if (f > 0).any() else float(mag[0])
    if f[0] == 0.0:
        dc = float(mag[0])
    dc = max(dc, 1e-12)

    band = (f >= f_min) & (f <= f_max)
    if not band.any():
        band = ok
    i_pk = int(np.argmax(np.where(band, mag, -np.inf)))
    m_pk = float(mag[i_pk])
    f_pk = float(f[i_pk])

    # Refine the peak between grid points (log-magnitude vs log-frequency).
    if 0 < i_pk < len(f) - 1 and f[i_pk - 1] > 0:
        vertex = _parabolic_vertex(
            np.log10(f[i_pk - 1:i_pk + 2]),
            20.0 * np.log10(np.maximum(mag[i_pk - 1:i_pk + 2], 1e-18)),
        )
        if vertex is not None:
            f_pk = 10.0 ** vertex[0]
            m_pk = max(m_pk, 10.0 ** (vertex[1] / 20.0))

    if m_pk <= dc * (1.0 + 1e-6):
        peaking_db, fpeak = 0.0, 0.0
    else:
        peaking_db = 20.0 * math.log10(m_pk / dc)
        fpeak = f_pk

    thresh = m_pk / math.sqrt(2.0)
    hi = np.where((f > f[i_pk]) & (mag < thresh))[0]
    if len(hi):
        j = int(hi[0])
        # Linear interpolation in log-f for a smooth, differentiable bandwidth.
        f0, f1 = f[j - 1], f[j]
        m0, m1 = mag[j - 1], mag[j]
        t = (m0 - thresh) / max(m0 - m1, 1e-18)
        bw = float(f0 * (f1 / max(f0, 1e-9)) ** min(max(t, 0.0), 1.0))
    else:
        bw = float(f[-1])

    return {"dc_gain_db": 20.0 * math.log10(dc), "peaking_db": peaking_db,
            "fpeak": fpeak, "bw_3db": bw}


def make_backend(kind: str, ctx: EvalContext, **kwargs: Any) -> SimBackend:
    """Factory. ``kind`` in {"surrogate", "ngspice", "hybrid"}."""
    kind = kind.lower()
    if kind == "surrogate":
        from .surrogate import SurrogateBackend

        return SurrogateBackend(ctx, **kwargs)
    if kind in ("ngspice", "spice"):
        from .ngspice import NgspiceBackend

        return NgspiceBackend(ctx, **kwargs)
    if kind == "hybrid":
        from .hybrid import HybridBackend

        return HybridBackend(ctx, **kwargs)
    raise ValueError(f"unknown backend {kind!r}")
