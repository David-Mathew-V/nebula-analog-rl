"""PDK abstraction: process constants, PVT corners, layout rules.

Two 130 nm technologies are described out of the box, matching the tools list
in the problem statement:

* ``sky130``  -- SkyWater SKY130 open PDK (``sky130_fd_pr__nfet_01v8``)
* ``ihp130``  -- IHP SG13G2 open BiCMOS PDK (``sg13_lv_nmos``)
* ``generic130`` -- a self-contained analytic technology used when no SPICE
  model library is installed.  Its constants are typical-of-node values, not a
  copy of any vendor data, so the repository stays free of foundry IP.

The numbers below drive the *surrogate* evaluator.  When a real model library
is available the SPICE backend uses the vendor models and these constants are
used only for area estimation and for sanity limits.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

# --------------------------------------------------------------------------- #
# Process corners
# --------------------------------------------------------------------------- #
#: Multiplicative / additive perturbations applied to the analytic device model.
#: (vth_shift [V], mobility factor, cap factor, resistor factor)
_PROCESS_TABLE: dict[str, tuple[float, float, float, float]] = {
    #  name    dVth     mu     Cox     Rsheet
    "tt": (0.000, 1.000, 1.000, 1.000),
    "ss": (+0.060, 0.870, 0.950, 1.150),
    "ff": (-0.060, 1.130, 1.050, 0.850),
    "sf": (+0.060, 0.930, 0.975, 1.075),  # slow N / fast P
    "fs": (-0.060, 1.070, 1.025, 0.925),  # fast N / slow P
}


@dataclass(frozen=True)
class Corner:
    """One point in the PVT space."""

    process: str = "tt"
    vdd: float = 1.2
    temp: float = 27.0

    @property
    def key(self) -> str:
        return f"{self.process}_{self.vdd:.3f}v_{self.temp:.0f}c"

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"{self.process.upper()} {self.vdd:.2f}V {self.temp:.0f}C"


def corner_set(name: str, vdd_nom: float = 1.2, vdd_tol: float = 0.05,
               t_lo: float = 0.0, t_hi: float = 125.0) -> list[Corner]:
    """Named corner sets, ordered cheapest first.

    ``nominal``  1 corner   -- TT / nominal V / 27 C
    ``fast``     5 corners  -- the screening set (see below)
    ``mc``       5 corners  -- all five process corners at nominal V/T
    ``full``    21 corners  -- 5 processes x {Vlo,Vhi} x {Tlo,Thi} + nominal

    The screening set carries two headroom corners, not one, because the two
    stacked devices run out of room in opposite directions.

    ``FF / Vlo / Thi`` is where the *input pair* is worst: low Vth raises the
    source node while high temperature raises VDSAT, so M1/M2 leave saturation
    and distortion blows up there long before it does at SS.

    ``SS / Vlo / Tlo`` is where the *tail* is worst, and it is the one that is
    easy to leave out.  Vth has a negative temperature coefficient, so the
    coldest corner carries the *highest* threshold -- about 100 mV more at 0 C
    than at 125 C, on top of the SS skew.  A design screened only at SS/125 C
    can sit a couple of millivolts inside saturation there and fall out of it
    in the cold.  That is not hypothetical: before this corner was added,
    ``nebula ask`` shipped a design that passed the screen and was invalid at
    2 of the 21 full-PVT corners with "tail source out of saturation (-2 mV)".
    """
    vlo, vhi = vdd_nom * (1 - vdd_tol), vdd_nom * (1 + vdd_tol)
    nominal = Corner("tt", vdd_nom, 27.0)
    if name == "nominal":
        return [nominal]
    if name == "fast":
        return [nominal,
                Corner("ss", vlo, t_hi),   # worst speed
                Corner("ss", vlo, t_lo),   # worst tail headroom (highest Vth)
                Corner("ff", vlo, t_hi),   # worst input-pair headroom / linearity
                Corner("ff", vhi, t_lo)]   # worst power, fastest edges
    if name == "mc":
        return [nominal] + [Corner(p, vdd_nom, 27.0) for p in ("ss", "ff", "sf", "fs")]
    if name == "full":
        out = [nominal]
        for p in ("tt", "ss", "ff", "sf", "fs"):
            for v in (vlo, vhi):
                for t in (t_lo, t_hi):
                    out.append(Corner(p, v, t))
        return out
    raise ValueError(f"unknown corner set {name!r}")


#: Escalation ladder used by the training curriculum: the agent only pays for
#: the expensive corner sets once it can pass the cheap ones.
ESCALATION: tuple[str, ...] = ("nominal", "fast", "mc", "full")


# --------------------------------------------------------------------------- #
# Technology description
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PDK:
    name: str = "generic130"

    # -- supply ---------------------------------------------------------- #
    vdd_nom: float = 1.2
    vdd_tol: float = 0.05

    # -- NMOS analytic model (EKV/ACM, see device.py) --------------------- #
    tox: float = 2.8e-9  #: gate oxide thickness, m
    mu0: float = 0.030  #: low-field inversion mobility, m^2/(V s) @300 K
    mu_temp_exp: float = -1.5  #: mu(T) = mu0 (T/T0)^exp
    vth0: float = 0.35  #: threshold at 300 K, V
    vth_tc: float = -8.0e-4  #: dVth/dT, V/K
    n_slope: float = 1.30  #: subthreshold slope factor
    vsat: float = 8.0e4  #: saturation velocity, m/s
    lambda_l: float = 0.09  #: channel-length modulation: 1/VA = lambda_l / L[um]
    gamma_noise: float = 0.85  #: channel thermal-noise excess factor
    kf_flicker: float = 3.0e-24  #: Svg = KF / (Cox W L f), V^2 F
    cgdo: float = 3.0e-10  #: gate-drain overlap cap, F/m of width (0.3 fF/um)
    cj_drain: float = 1.0e-9  #: drain junction cap, F/m of width (1 fF/um)
    ldiff: float = 0.30e-6  #: drain diffusion length used for area, m

    # -- geometry limits ------------------------------------------------- #
    l_min: float = 0.13e-6
    l_max: float = 2.0e-6
    w_min: float = 0.42e-6
    w_max: float = 200e-6
    w_finger_max: float = 5.0e-6  #: widths above this are folded into fingers

    # -- passives -------------------------------------------------------- #
    r_sheet: float = 320.0  #: precision poly resistor, ohm/square
    r_width_min: float = 0.50e-6
    c_density: float = 2.0e-15 / 1e-12  #: MIM cap, F/m^2  (2 fF/um^2)
    r_tc: float = 1.2e-3  #: resistor temperature coefficient, 1/K

    # -- layout overhead -------------------------------------------------- #
    area_overhead: float = 2.5  #: routing / spacing / guard-ring multiplier

    # -- SPICE hookup ----------------------------------------------------- #
    model_lib: str = ""  #: path to the .lib / .spice model file
    nmos_model: str = "nch"
    pmos_model: str = "pch"
    #: True when the model is a subcircuit (``X`` card) rather than a raw
    #: ``.model`` (``M`` card).  Both open 130 nm PDKs ship subcircuits.
    mos_subckt: bool = True
    w_param: str = "W"
    l_param: str = "L"
    nf_param: str = "nf"
    corner_section: dict[str, str] = field(
        default_factory=lambda: {"tt": "tt", "ss": "ss", "ff": "ff", "sf": "sf", "fs": "fs"}
    )

    # ------------------------------------------------------------------ #
    @property
    def cox(self) -> float:
        """Gate oxide capacitance per unit area, F/m^2."""
        return 3.9 * 8.854e-12 / self.tox

    def at_corner(self, corner: Corner) -> PDK:
        """Return a copy with the process skew of ``corner`` folded in.

        Temperature is *not* folded in here -- it is applied inside the device
        model, which needs T explicitly for the thermal voltage and for
        mobility and threshold drift.
        """
        dvth, fmu, fcox, frs = _PROCESS_TABLE[corner.process]
        return replace(
            self,
            vth0=self.vth0 + dvth,
            mu0=self.mu0 * fmu,
            tox=self.tox / fcox,
            r_sheet=self.r_sheet * frs,
            c_density=self.c_density * fcox,
        )

    def spice_lib_line(self, corner: Corner) -> str:
        """``.lib`` include line for a process corner, or a comment if absent."""
        if not self.model_lib:
            return "* no vendor model library configured"
        section = self.corner_section.get(corner.process, corner.process)
        return f'.lib "{self.model_lib}" {section}'

    @property
    def has_spice_models(self) -> bool:
        return bool(self.model_lib) and os.path.exists(self.model_lib)


# --------------------------------------------------------------------------- #
# Built-in technologies
# --------------------------------------------------------------------------- #
#: Per-technology PDK roots.  IHP is installed on this machine; sky130 is left
#: empty until it is built/installed (then point it at the dir that contains
#: ``sky130A``, e.g. ``.../open_pdks/sky130``).
_DEFAULT_ROOTS: dict[str, str] = {
    "ihp130": "/home/david-mathew/projects/Astera_Labs/IHP-Open-PDK",
    "sky130": "",
}
#: Highest-precedence environment overrides first; the legacy shared ``PDK_ROOT``
#: is still honoured as a fallback.
_ENV_VARS: dict[str, tuple[str, ...]] = {
    "ihp130": ("PDK_ROOT_IHP130", "PDK_ROOT"),
    "sky130": ("PDK_ROOT_SKY130", "PDK_ROOT"),
}


def _pdk_root(name: str) -> str:
    """Resolve a technology's install root: env override, then default."""
    for var in _ENV_VARS.get(name, ("PDK_ROOT",)):
        value = os.environ.get(var)
        if value:
            return value
    return _DEFAULT_ROOTS.get(name, "")


def generic130() -> PDK:
    """Self-contained 130 nm CMOS description; no vendor files required."""
    return PDK(name="generic130")


def sky130() -> PDK:
    """SkyWater SKY130A, 1.8 V core devices.

    The install root is taken from ``PDK_ROOT_SKY130`` (or ``PDK_ROOT``),
    falling back to :data:`_DEFAULT_ROOTS`.  The library file is
    ``$ROOT/sky130A/libs.tech/ngspice/sky130.lib.spice``.
    """
    root = _pdk_root("sky130")
    lib = (os.path.join(root, "sky130A", "libs.tech", "ngspice", "sky130.lib.spice")
           if root else "")
    return PDK(
        name="sky130",
        vdd_nom=1.8,
        tox=4.15e-9,
        mu0=0.045,
        vth0=0.45,
        l_min=0.15e-6,
        w_min=0.42e-6,
        r_sheet=319.8,  # sky130_fd_pr__res_high_po
        c_density=2.0e-15 / 1e-12,  # sky130_fd_pr__cap_mim_m3_1
        model_lib=lib,
        nmos_model="sky130_fd_pr__nfet_01v8",
        pmos_model="sky130_fd_pr__pfet_01v8",
        corner_section={"tt": "tt", "ss": "ss", "ff": "ff", "sf": "sf", "fs": "fs"},
    )


def ihp130() -> PDK:
    """IHP SG13G2 open-source 130 nm BiCMOS, 1.2 V low-voltage MOS.

    The install root is taken from ``PDK_ROOT_IHP130`` (or ``PDK_ROOT``),
    falling back to :data:`_DEFAULT_ROOTS`.  The ngspice library is
    ``$ROOT/ihp-sg13g2/libs.tech/ngspice/models/cornerMOSlv.lib``.
    """
    root = _pdk_root("ihp130")
    lib = (
        os.path.join(root, "ihp-sg13g2", "libs.tech", "ngspice", "models", "cornerMOSlv.lib")
        if root
        else ""
    )
    return PDK(
        name="ihp130",
        vdd_nom=1.2,
        tox=2.8e-9,
        mu0=0.032,
        vth0=0.34,
        l_min=0.13e-6,
        w_min=0.15e-6,
        r_sheet=260.0,  # rppd poly resistor
        c_density=1.5e-15 / 1e-12,
        model_lib=lib,
        nmos_model="sg13_lv_nmos",
        pmos_model="sg13_lv_pmos",
        mos_subckt=True,
        w_param="w",
        l_param="l",
        nf_param="ng",
        corner_section={
            "tt": "mos_tt", "ss": "mos_ss", "ff": "mos_ff", "sf": "mos_sf", "fs": "mos_fs"
        },
    )


_REGISTRY = {"generic130": generic130, "sky130": sky130, "ihp130": ihp130}


def get_pdk(name: str = "ihp130") -> PDK:
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise ValueError(f"unknown pdk {name!r}; choose from {sorted(_REGISTRY)}") from None


def available_pdks() -> Sequence[str]:
    return tuple(sorted(_REGISTRY))
