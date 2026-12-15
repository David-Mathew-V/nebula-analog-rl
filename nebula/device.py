"""Compact MOS model used by the analytic (surrogate) evaluator.

The model is EKV/ACM charge-based, extended with a velocity-saturation limit on
transconductance.  It was chosen over the textbook square law for three
reasons that matter for RL:

1.  It is continuous and smooth from weak through strong inversion, so the
    reward surface has no kinks where the optimiser can get stuck.
2.  It is *invertible*: given a drain current we get the inversion coefficient
    in closed form, so no inner Newton loop is needed anywhere in the hot path.
    A full design evaluation is a few hundred floating-point operations.
3.  ``gm/ID`` -- the quantity an analog designer actually reasons about -- is a
    first-class output, which makes the analytic warm-start designer in
    :mod:`nebula.analytic` straightforward.

Accuracy expectation: this is a *design-space-shaping* model.  It reproduces
the trends and the trade-off surface (gm/ID vs speed vs noise vs headroom) to
within a small factor of a BSIM simulation, which is enough for the agent to
learn a good policy cheaply.  Absolute sign-off numbers come from SPICE --
see :mod:`nebula.sim.ngspice` and the residual calibration in
:mod:`nebula.sim.calibrate`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .pdk import PDK

Q = 1.602176634e-19
K_B = 1.380649e-23
T0 = 300.0


@dataclass
class OpPoint:
    """Small-signal operating point of one transistor."""

    w: float
    l: float
    id: float
    ic: float  #: inversion coefficient i_f (<0.1 weak, ~1 moderate, >10 strong)
    gm: float
    gds: float
    vgs: float
    vov: float  #: VGS - VTH
    vdsat: float
    cgs: float
    cgd: float
    cdb: float
    vth: float

    @property
    def gm_id(self) -> float:
        return self.gm / max(self.id, 1e-15)

    @property
    def ft(self) -> float:
        return self.gm / (2.0 * math.pi * max(self.cgs + self.cgd, 1e-18))

    @property
    def gain(self) -> float:
        """Intrinsic gain gm/gds."""
        return self.gm / max(self.gds, 1e-15)


class MosModel:
    """Temperature- and corner-aware NMOS model."""

    def __init__(self, pdk: PDK, temp_c: float = 27.0):
        self.pdk = pdk
        self.temp_c = temp_c
        self.tk = temp_c + 273.15
        self.phit = K_B * self.tk / Q
        self.mu = pdk.mu0 * (self.tk / T0) ** pdk.mu_temp_exp
        self.vth = pdk.vth0 + pdk.vth_tc * (self.tk - T0)
        self.cox = pdk.cox
        self.n = pdk.n_slope

    # ------------------------------------------------------------------ #
    def specific_current(self, w: float, l: float) -> float:
        """IS = 2 n mu Cox phit^2 (W/L)  -- the moderate-inversion current."""
        return 2.0 * self.n * self.mu * self.cox * self.phit**2 * (w / l)

    def op(self, w: float, l: float, id_: float, vds: float = 0.6,
           vsb: float = 0.0) -> OpPoint:
        """Solve the operating point for a *given drain current*.

        Current-driven rather than voltage-driven because every branch in the
        CTLE is set by a current source, and because ``i_f = ID / IS`` inverts
        the model with no iteration.
        """
        w = max(w, 1e-9)
        l = max(l, 1e-9)
        id_ = max(id_, 1e-12)

        # Body effect: a first-order shift is enough here (all signal devices
        # in the CTLE sit on a degenerated source, so vsb is small).
        vth = self.vth + 0.25 * (math.sqrt(max(vsb, 0.0) + 0.7) - math.sqrt(0.7))

        is_ = self.specific_current(w, l)
        ic = id_ / is_
        s = math.sqrt(1.0 + ic)

        # Source transconductance, ACM: gms = (2 IS / phit)(sqrt(1+if) - 1)
        gms = (2.0 * is_ / self.phit) * (s - 1.0)
        gm_long = gms / self.n

        # Velocity saturation: gm can never exceed W * Cox * vsat.  A harmonic
        # blend keeps the transition smooth and monotone in W, L and ID.
        gm_vsat = w * self.cox * self.pdk.vsat
        gm = 1.0 / (1.0 / max(gm_long, 1e-15) + 1.0 / max(gm_vsat, 1e-15))

        # Terminal voltages (ACM V-I relation, saturation).
        # ln(s-1) diverges in deep weak inversion; clamp the argument.
        vp = self.phit * (s - 2.0 + math.log(max(s - 1.0, 1e-9)))
        vgs = vth + self.n * vp
        vdsat = self.phit * (s + 3.0)

        # Output conductance from a length-scaled Early voltage.
        va = (l / 1e-6) / max(self.pdk.lambda_l, 1e-6)
        gds = id_ / max(va, 0.05)

        # Capacitances: the intrinsic term fades out in weak inversion.
        inv_frac = ic / (1.0 + ic)
        cgs = (2.0 / 3.0) * inv_frac * self.cox * w * l + self.pdk.cgdo * w
        cgd = self.pdk.cgdo * w
        cdb = self.pdk.cj_drain * w

        return OpPoint(
            w=w, l=l, id=id_, ic=ic, gm=gm, gds=gds, vgs=vgs,
            vov=vgs - vth, vdsat=vdsat, cgs=cgs, cgd=cgd, cdb=cdb, vth=vth,
        )

    # ------------------------------------------------------------------ #
    # Noise
    # ------------------------------------------------------------------ #
    def id_thermal_psd(self, op: OpPoint) -> float:
        """Channel thermal noise, A^2/Hz."""
        return 4.0 * K_B * self.tk * self.pdk.gamma_noise * op.gm

    def vg_flicker_psd(self, op: OpPoint, f: float) -> float:
        """Input-referred flicker noise, V^2/Hz."""
        f = max(f, 1.0)
        return self.pdk.kf_flicker / (self.cox * op.w * op.l * f)

    def r_thermal_psd(self, r: float) -> float:
        """Resistor thermal noise, V^2/Hz."""
        return 4.0 * K_B * self.tk * max(r, 1e-3)

    # ------------------------------------------------------------------ #
    # Layout area
    # ------------------------------------------------------------------ #
    def device_area(self, w: float, l: float) -> float:
        """Active area including drain/source diffusions, m^2.

        Wide devices are folded into fingers of at most ``w_finger_max`` so
        that gate resistance stays sane; folding is what makes the diffusion
        overhead scale with W rather than with W^2.
        """
        n_fing = max(1, math.ceil(w / self.pdk.w_finger_max))
        w_f = w / n_fing
        # Per finger: gate (w_f * l) + two half-shared diffusions.
        per = w_f * (l + self.pdk.ldiff)
        return n_fing * per

    def resistor_area(self, r: float) -> float:
        squares = max(r, 1e-3) / self.pdk.r_sheet
        wr = self.pdk.r_width_min
        return squares * wr * wr

    def capacitor_area(self, c: float) -> float:
        return max(c, 0.0) / self.pdk.c_density

    def resistor_value(self, r_nominal: float) -> float:
        """Apply the resistor temperature coefficient."""
        return r_nominal * (1.0 + self.pdk.r_tc * (self.tk - T0))


def thermal_voltage(temp_c: float) -> float:
    return K_B * (temp_c + 273.15) / Q
