"""Closed-form evaluator for the source-degenerated CTLE + 1-tap DFE.

Topology
--------
::

              VDD                         VDD
               |                           |
              [RD]                        [RD]
               |                           |
      OUTN o---+-----------.   .-----------+---o OUTP
                           |   |
      INP  o---||[ M1 ]----'   '----[ M2 ]||---o INN
                     |                 |
                     +---[RS]||[CS]----+          <- degeneration
                     |                 |
                  [ M3a ]           [ M3b ]       <- two tail sources,
                     |                 |             so RS carries no DC
                    GND               GND

Transfer function (differential half circuit)

    Zdeg(s) = (RS/2) / (1 + s RS CS)
    Gm(s)   = gm / (1 + gm Zdeg(s))
    Zout(s) = ROUT / (1 + s ROUT CL)          ROUT = RD || ro
    H(s)    = -Gm(s) Zout(s) / (1 + s RSRC CIN)

which gives the classic one-zero/two-pole CTLE shape

    zero   1 / (RS CS)
    pole1  (1 + gm RS / 2) / (RS CS)
    pole2  1 / (ROUT CL)
    boost  1 + gm RS / 2

The two tail sources (rather than one) are what let RS sit between the source
nodes carrying no DC current, so the boost can be tuned without moving the
bias point -- the reason this topology is used in essentially every SerDes
front end.

Accuracy
--------
This model is a *design-space shaper*, not a sign-off tool.  It reproduces the
trade-off surface (gm/ID vs bandwidth vs noise vs headroom vs distortion)
faithfully enough for the agent to learn a policy at ~0.3 ms per corner, which
is roughly 4 orders of magnitude cheaper than SPICE.  Absolute numbers -- and
every number in the final report -- come from :mod:`nebula.sim.ngspice`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..device import K_B, MosModel, OpPoint
from ..layout import estimate_area
from ..metrics import Metrics
from ..params import Design
from ..pdk import Corner
from .base import EvalContext, SimBackend, summarize_response
from .calibrate import Calibration

#: Frequency grid used for the noise integral.  Log-spaced because the flicker
#: corner sits three decades below the thermal-dominated band and a linear FFT
#: grid would resolve neither end well.
_N_NOISE_PTS = 256

#: ``np.trapz`` was renamed in NumPy 2.0; support both.
_trapz = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class SmallSignal:
    """Every intermediate quantity of the analytic evaluation.

    Exposed (rather than kept local) because the schematic annotation, the
    analytic warm-start designer and the HTML report all want to show the
    designer *why* a sizing works.
    """

    op1: OpPoint
    op_tail: OpPoint
    gm: float
    ro: float
    rd: float
    rs: float
    cs: float
    rout: float
    cl: float
    cin: float
    av_dc: float
    boost_lf: float  #: 1 + gm RS / 2
    f_zero: float
    f_pole1: float
    f_pole2: float
    vs_dc: float
    vout_dc: float
    vds1: float
    sat_margin: float  #: VDS1 - VDSAT1, the headroom that limits swing
    tail_margin: float  #: VS - VDSAT_tail
    valid: bool = True
    reason: str = ""
    severity: float = 0.0
    extra: dict = field(default_factory=dict)


class SurrogateBackend(SimBackend):
    name = "surrogate"

    def __init__(self, ctx: EvalContext, calibration: Calibration | None = None):
        super().__init__(ctx)
        # Residual corrections learned against SPICE; identity by default.
        self.calibration = calibration if calibration is not None else Calibration()
        self._set_context(ctx)

    def _set_context(self, ctx: EvalContext) -> None:
        self.ctx = ctx
        lo, hi = ctx.operating.noise_f_lo, ctx.operating.noise_f_hi
        self._f_noise = np.logspace(math.log10(lo), math.log10(hi), _N_NOISE_PTS)

    def update_context(self, ctx: EvalContext) -> None:
        self._set_context(ctx)

    def cache_tag(self) -> str:
        return f"cal{self.calibration.n_updates}"

    # ------------------------------------------------------------------ #
    # Bias solve
    # ------------------------------------------------------------------ #
    def small_signal(self, design: Design, corner: Corner) -> SmallSignal:
        ctx = self.ctx
        pdk = ctx.pdk.at_corner(corner)
        model = MosModel(pdk, corner.temp)

        w1, l1 = design["w1"], design["l1"]
        wt, lt = design["wt"], design["lt"]
        itail = design["itail"]
        vcm = design["vcm_in"]
        rd = model.resistor_value(design["rd"])
        rs = model.resistor_value(design["rs"])
        cs = design["cs"] * (pdk.c_density / ctx.pdk.c_density)  # process cap skew
        vdd = corner.vdd

        i_half = 0.5 * itail

        # Input pair: VDS is not known until VOUT is, so do one cheap pass with
        # a nominal VDS and then correct -- the operating point is only weakly
        # VDS dependent in saturation.
        vout_dc = vdd - i_half * rd
        op1 = model.op(w1, l1, i_half, vds=max(vout_dc - 0.25, 0.05))
        vs_dc = vcm - op1.vgs
        op1 = model.op(w1, l1, i_half, vds=max(vout_dc - vs_dc, 0.05),
                       vsb=max(vs_dc, 0.0))
        vs_dc = vcm - op1.vgs

        op_t = model.op(wt, lt, i_half, vds=max(vs_dc, 0.05))

        vds1 = vout_dc - vs_dc
        sat_margin = vds1 - op1.vdsat
        tail_margin = vs_dc - op_t.vdsat

        gm = op1.gm
        ro = 1.0 / max(op1.gds, 1e-12)
        rout = rd * ro / (rd + ro)

        cl = ctx.operating.cload + ctx.dfe_summer_cap + op1.cdb + op1.cgd
        av_dc = gm * rout / (1.0 + gm * rs / 2.0)
        cin = op1.cgs + op1.cgd * (1.0 + av_dc) + ctx.operating.csource

        boost = 1.0 + gm * rs / 2.0
        tau_z = rs * cs
        f_zero = 1.0 / (2 * math.pi * tau_z) if tau_z > 0 else float("inf")
        f_p1 = boost / (2 * math.pi * tau_z) if tau_z > 0 else float("inf")
        f_p2 = 1.0 / (2 * math.pi * rout * cl)

        # ---- validity ------------------------------------------------- #
        reasons: list[str] = []
        severity = 0.0
        if vout_dc <= 0.15:
            reasons.append(f"output CM collapsed ({vout_dc:.3f} V)")
            severity += (0.15 - vout_dc) / 0.15
        if sat_margin < 0.0:
            reasons.append(f"M1/M2 out of saturation (VDS-VDSAT = {sat_margin*1e3:.0f} mV)")
            severity += min(-sat_margin / max(op1.vdsat, 0.05), 5.0)
        if tail_margin < 0.0:
            reasons.append(f"tail source out of saturation ({tail_margin*1e3:.0f} mV)")
            severity += min(-tail_margin / max(op_t.vdsat, 0.05), 5.0)
        if vs_dc <= 0.0:
            reasons.append("input CM below VGS: no tail headroom")
            severity += min(-vs_dc / 0.3 + 0.1, 5.0)
        if op1.vgs > vdd:
            reasons.append("VGS exceeds supply")
            severity += (op1.vgs - vdd) / 0.3

        return SmallSignal(
            op1=op1, op_tail=op_t, gm=gm, ro=ro, rd=rd, rs=rs, cs=cs,
            rout=rout, cl=cl, cin=cin, av_dc=av_dc, boost_lf=boost,
            f_zero=f_zero, f_pole1=f_p1, f_pole2=f_p2,
            vs_dc=vs_dc, vout_dc=vout_dc, vds1=vds1,
            sat_margin=sat_margin, tail_margin=tail_margin,
            valid=not reasons, reason="; ".join(reasons), severity=severity,
            extra={"vdd": vdd, "i_half": i_half, "temp": corner.temp},
        )

    # ------------------------------------------------------------------ #
    # Frequency response
    # ------------------------------------------------------------------ #
    def response(self, ss: SmallSignal, f: np.ndarray) -> np.ndarray:
        """Complex voltage transfer function from the input pin to the output."""
        s = 2j * math.pi * np.asarray(f, dtype=float)
        zdeg = (ss.rs / 2.0) / (1.0 + s * ss.rs * ss.cs)
        gm_eff = ss.gm / (1.0 + ss.gm * zdeg)
        zout = ss.rout / (1.0 + s * ss.rout * ss.cl)
        h_in = 1.0 / (1.0 + s * self.ctx.r_source_diff * ss.cin)
        return -gm_eff * zout * h_in

    def _stage_terms(self, ss: SmallSignal, f: np.ndarray):
        s = 2j * math.pi * np.asarray(f, dtype=float)
        zdeg = (ss.rs / 2.0) / (1.0 + s * ss.rs * ss.cs)
        gm_eff = ss.gm / (1.0 + ss.gm * zdeg)
        zout = ss.rout / (1.0 + s * ss.rout * ss.cl)
        zs_diff = ss.rs / (1.0 + s * ss.rs * ss.cs)
        h_in = 1.0 / (1.0 + s * self.ctx.r_source_diff * ss.cin)
        return gm_eff, zout, zs_diff, h_in

    # ------------------------------------------------------------------ #
    # Individual measurements
    # ------------------------------------------------------------------ #
    def _noise(self, ss: SmallSignal, corner: Corner, gain_ref: float) -> float:
        """Input-referred RMS noise over the spec band.

        Integrates the *output* noise and divides by the gain at Nyquist.
        Referring point-by-point instead would diverge above the CTLE
        bandwidth, where the gain rolls off but the load noise does not, and
        would report a number no designer would recognise.  This matches how
        the ngspice backend post-processes ``.noise`` output, so the two
        backends are directly comparable.
        """
        pdk = self.ctx.pdk.at_corner(corner)
        model = MosModel(pdk, corner.temp)
        f = self._f_noise
        gm_eff, zout, zs_diff, _ = self._stage_terms(ss, f)

        kt4 = 4.0 * K_B * (corner.temp + 273.15)

        # Series input-referred sources (both halves, uncorrelated).
        sv_dev = 2.0 * kt4 * pdk.gamma_noise / max(ss.gm, 1e-9)
        sv_flicker = 2.0 * pdk.kf_flicker / (
            model.cox * ss.op1.w * ss.op1.l * np.maximum(f, 1.0))
        sv_deg = kt4 * np.real(zs_diff)

        s_series = sv_dev + sv_flicker + sv_deg
        s_out = np.abs(gm_eff * zout) ** 2 * s_series
        # Load resistors: current noise into the output impedance, two sides.
        s_out = s_out + 2.0 * (kt4 / max(ss.rd, 1e-3)) * np.abs(zout) ** 2

        n_out = math.sqrt(max(float(_trapz(s_out, f)), 0.0))
        return n_out / max(gain_ref, 1e-6)

    def _hd3(self, ss: SmallSignal, gain_test: float) -> float:
        """Third-harmonic distortion in dBc at the linearity test tone.

        Two mechanisms, combined in RSS:

        a) square-law compression of the differential pair, linearised by the
           series feedback of RS -- improves as ``(1 + gm RS/2)^3``;
        b) headroom compression: as the output swing approaches
           ``VDS - VDSAT`` the input devices dip out of saturation on peaks
           and distortion rises much faster than quadratically.

        (b) is what usually dominates in a real CTLE and it is the term that
        stops the agent from simply cranking RD for gain.
        """
        op = self.ctx.operating
        vin_pk = op.hd3_test_amp
        # Generalised overdrive: 2*ID/gm equals VOV in strong inversion and
        # 2*n*phit in weak inversion, so it is valid across all inversion levels.
        vov_eff = 2.0 * ss.op1.id / max(ss.gm, 1e-9)

        f_t = op.hd3_test_freq
        zdeg_t = (ss.rs / 2.0) / (1.0 + 2j * math.pi * f_t * ss.rs * ss.cs)
        deg = abs(1.0 + ss.gm * zdeg_t)

        hd3_a = (1.0 / 32.0) * (vin_pk / max(vov_eff, 1e-3)) ** 2 / max(deg, 1e-3) ** 3

        vout_pk = gain_test * vin_pk
        x = max(vout_pk / max(ss.sat_margin, 1e-3), 0.0)
        if x < 0.9:
            hd3_b = 0.05 * x * x / (1.0 - x)
        else:
            # Past 0.9 the 1/(1-x) form runs to infinity and then has to be
            # clamped, which flattens every clipping design onto the same
            # number -- a plateau the optimiser cannot descend.  Continue with
            # a matched power law instead: same value and still monotone, so
            # "badly clipping" stays distinguishable from "just clipping".
            hd3_b = 0.405 * (x / 0.9) ** 6

        hd3 = math.sqrt(hd3_a**2 + hd3_b**2)
        return 20.0 * math.log10(max(hd3, 1e-9))

    def _area(self, design: Design, corner: Corner) -> float:
        return estimate_area(design, self.ctx.pdk, corner,
                             self.ctx.mirror_ratio, self.ctx.dfe_area)

    # ------------------------------------------------------------------ #
    def evaluate(self, design: Design, corner: Corner, *,
                 calibrate: bool = True) -> Metrics:
        t0 = time.perf_counter()
        ss = self.small_signal(design, corner)
        if not ss.valid:
            m = Metrics.invalid(ss.reason, corner.key)
            m.extra["severity"] = ss.severity
            m.sim_time = time.perf_counter() - t0
            m.n_sims = 1
            return m

        ctx = self.ctx
        f_grid = ctx.freqs
        h = self.response(ss, f_grid)

        # The pulse FFT grid is only ~39 MHz near 1.8 GHz (~2.2% spacing), too
        # coarse to certify a 1% setpoint.  Measure the peak on a fine grid;
        # the eye still uses the FFT grid above.
        f_sum = np.geomspace(1e7, 2e10, 4000)
        h_sum = self.response(ss, f_sum)
        summary = summarize_response(f_sum, h_sum)
        gain_nyq = float(np.interp(ctx.operating.nyquist, f_grid, np.abs(h)))
        gain_test = float(np.interp(ctx.operating.hd3_test_freq, f_grid, np.abs(h)))

        eye = ctx.analyzer.eye(h, design["dfe_w1"])

        # DFE summer current: the tap voltage must be produced across the
        # output impedance, so I_dac = V_tap / ROUT (differential steering).
        i_dfe = abs(eye.dfe_tap_v) / max(ss.rout, 1.0)
        # Mirror reference branch carries (itail/2)/N, so the total is
        # itail * (1 + 1/(2N)).
        i_total = design["itail"] * (1.0 + 0.5 / ctx.mirror_ratio) + i_dfe
        power = corner.vdd * i_total + ctx.dfe_latch_power

        m = Metrics(
            dc_gain_db=summary["dc_gain_db"],
            peaking_db=summary["peaking_db"],
            fpeak=summary["fpeak"],
            bw_3db=summary["bw_3db"],
            hd3_db=self._hd3(ss, gain_test),
            noise_rms=self._noise(ss, corner, gain_nyq),
            power=power,
            area=self._area(design, corner),
            eye_h=eye.eye_h,
            eye_v=eye.eye_v,
            corner=corner.key,
            n_sims=1,
        )
        if calibrate:
            self.calibration.apply(m)

        m.extra.update({
            "gm": ss.gm, "gm_id": ss.op1.gm_id, "ic": ss.op1.ic,
            "boost_lf_db": 20 * math.log10(max(ss.boost_lf, 1e-6)),
            "f_zero": ss.f_zero, "f_pole1": ss.f_pole1, "f_pole2": ss.f_pole2,
            "vout_dc": ss.vout_dc, "vs_dc": ss.vs_dc,
            "sat_margin": ss.sat_margin, "tail_margin": ss.tail_margin,
            "ft": ss.op1.ft, "cin": ss.cin, "cl": ss.cl,
            "dfe_tap_v": eye.dfe_tap_v, "main_cursor": eye.main_cursor,
            "post_cursor1": eye.post_cursor1,
            "post_cursor1_res": eye.post_cursor1_res,
            "residual_isi": eye.residual_isi,
            "gain_nyquist_db": 20 * math.log10(max(gain_nyq, 1e-9)),
        })
        m.sim_time = time.perf_counter() - t0
        return m
