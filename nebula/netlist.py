"""SPICE deck generation for the CTLE + 1-tap DFE test bench.

One deck serves every analysis, which matters for throughput: the operating
point is solved once and reused by ``ac``, ``noise`` and ``tran``.

Input drive
-----------
A single *floating* differential source ``Vin`` sits between the two source
nodes, with the common mode set through two 1 G-ohm bias resistors.  This one
trick makes all four analyses work from the same stimulus:

* ``ac``    -- ``v(outp,outn)`` with ``AC 1`` is directly the differential gain;
* ``noise`` -- ngspice needs a single independent source as the noise input
  reference, which a two-source (+0.5/-0.5) drive cannot provide;
* ``tran``  -- the ``SIN(...)`` spec on the same source gives the HD3 tone.

The bias resistors contribute no *differential* noise: ``Vin`` is ideal, so it
absorbs their noise currents and holds ``v(sp)-v(sn)`` fixed.  They only move
the common mode, which the pair rejects.

The DFE is not instantiated at transistor level.  The problem statement asks
for a 1-tap DFE, and its effect on the eye is fully captured by the tap
subtraction in :mod:`nebula.pda`; its cost is charged as summer current
(``V_tap / ROUT``), a fixed clock/latch power and a fixed area.  Instantiating
the latch would force a long transient with a clock, which is exactly the cost
the PDA approach exists to avoid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .params import Design
from .pdk import PDK, Corner

R_BIAS = 1e9  #: gate bias resistor: DC-exact (gates draw no current), AC-open


@dataclass
class DeckOptions:
    ac_start: float = 1e6
    ac_stop: float = 1e11
    #: 200/decade keeps the parabolic peak fit well inside the 1% setpoint
    #: tolerance; at 40/decade the grid spacing alone is ~5.9%.
    ac_points_per_decade: int = 200
    noise_points_per_decade: int = 15
    tran_periods: int = 24  #: periods of the HD3 tone to simulate
    tran_settle_periods: int = 8  #: periods discarded before the FFT window
    tran_pts_per_period: int = 256
    include_tran: bool = True
    include_noise: bool = True
    reltol: float = 1e-4
    numdgt: int = 8


def _fingers(w: float, w_max: float) -> int:
    return max(1, int(math.ceil(w / w_max)))


def mos_card(pdk: PDK, name: str, d: str, g: str, s: str, b: str,
             w: float, l: float, nf: int = 1) -> str:
    """One transistor instance, subcircuit or primitive depending on the PDK."""
    geom = (f"{pdk.w_param}={w * 1e6:.4f}u {pdk.l_param}={l * 1e6:.4f}u "
            f"{pdk.nf_param}={nf}")
    if pdk.mos_subckt:
        return f"X{name} {d} {g} {s} {b} {pdk.nmos_model} {geom}"
    return f"M{name} {d} {g} {s} {b} {pdk.nmos_model} {geom}"


def build_deck(design: Design, corner: Corner, pdk: PDK, *,
               vcm_source: float | None = None,
               cload: float = 50e-15,
               dfe_summer_cap: float = 20e-15,
               r_source: float = 50.0,
               mirror_ratio: float = 8.0,
               hd3_freq: float = 100e6,
               hd3_amp: float = 0.10,
               noise_lo: float = 10e6,
               noise_hi: float = 5e9,
               opts: DeckOptions | None = None) -> str:
    """Return a complete, self-contained ngspice deck as a string."""
    o = opts or DeckOptions()

    w1, l1 = design["w1"], design["l1"]
    wt, lt = design["wt"], design["lt"]
    rs, cs, rd = design["rs"], design["cs"], design["rd"]
    itail = design["itail"]
    vcm = vcm_source if vcm_source is not None else design["vcm_in"]

    nf1 = _fingers(w1, pdk.w_finger_max)
    nft = _fingers(wt, pdk.w_finger_max)
    w_ref = wt / mirror_ratio
    nfr = _fingers(w_ref, pdk.w_finger_max)
    i_ref = 0.5 * itail / mirror_ratio

    cl_tot = cload + dfe_summer_cap
    period = 1.0 / hd3_freq
    tstep = period / o.tran_pts_per_period
    tstop = period * o.tran_periods
    tstart = period * o.tran_settle_periods

    L: list[str] = []
    add = L.append

    add(f"* Nebula CTLE + 1-tap DFE test bench -- corner {corner}")
    add(pdk.spice_lib_line(corner))
    add(f".temp {corner.temp:.2f}")
    add(f".options reltol={o.reltol:g} gmin=1e-13 abstol=1e-14 vntol=1e-7")
    add("")

    add("* ---- supplies and bias ----")
    add(f"Vvdd vdd 0 dc {corner.vdd:.6f}")
    add(f"Vcm  cm  0 dc {vcm:.6f}")
    add(f"Rbp cm sp {R_BIAS:g}")
    add(f"Rbn cm sn {R_BIAS:g}")
    add(f"Vin sp sn dc 0 ac 1 sin(0 {hd3_amp:.6g} {hd3_freq:.6g})")
    add(f"Rsp sp inp {r_source:.4f}")
    add(f"Rsn sn inn {r_source:.4f}")
    add("")

    add("* ---- CTLE core ----")
    add(mos_card(pdk, "M1", "outn", "inp", "s1", "0", w1, l1, nf1))
    add(mos_card(pdk, "M2", "outp", "inn", "s2", "0", w1, l1, nf1))
    add(f"Rdeg s1 s2 {rs:.6g}")
    add(f"Cdeg s1 s2 {cs:.6g}")
    add(f"Rd1 vdd outn {rd:.6g}")
    add(f"Rd2 vdd outp {rd:.6g}")
    add(f"Cl1 outn 0 {cl_tot:.6g}")
    add(f"Cl2 outp 0 {cl_tot:.6g}")
    add("")

    add("* ---- tail current sources and mirror ----")
    add(mos_card(pdk, "M3A", "s1", "vb", "0", "0", wt, lt, nft))
    add(mos_card(pdk, "M3B", "s2", "vb", "0", "0", wt, lt, nft))
    add(mos_card(pdk, "MREF", "vb", "vb", "0", "0", w_ref, lt, nfr))
    add(f"Iref vdd vb {i_ref:.6g}")
    add("")

    add(".control")
    add("set noaskquit")
    add("set filetype=ascii")
    add(f"set numdgt={o.numdgt}")
    if pdk.name == "ihp130":
        osdi_dir = Path(pdk.model_lib).resolve().parents[1] / "osdi"
        # ngspice does not strip quotes on ``pre_osdi``; a quoted path is passed
        # to dlopen verbatim and fails.  These paths never contain spaces.
        add(f"pre_osdi {osdi_dir / 'psp103.osdi'}")
        add(f"pre_osdi {osdi_dir / 'psp103_nqs.osdi'}")
    add("op")
    for node in ("outp", "outn", "s1", "s2", "vb", "inp"):
        add(f"print v({node})")
    add("print i(vvdd)")
    add("print i(vcm)")
    add(f"ac dec {o.ac_points_per_decade} {o.ac_start:g} {o.ac_stop:g}")
    add("wrdata ac.txt v(outp,outn)")
    if o.include_noise:
        add(f"noise v(outp,outn) Vin dec {o.noise_points_per_decade} "
            f"{noise_lo:g} {noise_hi:g} 1")
        add("setplot noise1")
        add("wrdata noise.txt onoise_spectrum")
    if o.include_tran:
        add(f"tran {tstep:.6g} {tstop:.6g} {tstart:.6g}")
        # linearize takes *stored vectors*, not expressions.  "linearize
        # v(outp,outn)" fails with "no such vector" because the differential
        # form is computed on demand, never stored.  Bare linearize resamples
        # the whole plot onto the even grid the FFT needs, and v(outp,outn)
        # then evaluates correctly against it.
        add("linearize")
        add("wrdata tran.txt v(outp,outn)")
    add("quit")
    add(".endc")
    add(".end")
    add("")
    return "\n".join(L)


def tran_window(hd3_freq: float, opts: DeckOptions | None = None) -> tuple[float, int, int]:
    """(tstep, samples per period, number of whole periods in the record).

    The FFT in :mod:`nebula.sim.ngspice` needs coherent sampling: an integer
    number of tone periods and an integer number of samples per period, so the
    fundamental and third harmonic land exactly on FFT bins and no window
    function (and no spectral leakage into the HD3 bin) is required.
    """
    o = opts or DeckOptions()
    period = 1.0 / hd3_freq
    return (period / o.tran_pts_per_period, o.tran_pts_per_period,
            o.tran_periods - o.tran_settle_periods)
