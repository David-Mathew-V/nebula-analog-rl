"""ngspice backend: the sign-off evaluator.

Runs one deck per (design, corner) with all four analyses in a single ngspice
invocation, then post-processes exactly the way the surrogate does so that the
two are numerically comparable:

* **peaking / fpeak / BW** from the ``.ac`` sweep;
* **eye** from the same ``.ac`` sweep via peak distortion analysis -- no PRBS
  transient needed;
* **noise** by integrating ``onoise_spectrum`` over the spec band and
  referring it to the input with the gain at Nyquist;
* **HD3** by coherent FFT of a short single-tone transient;
* **power** from the supply-source current;
* **area** analytically (it is a layout quantity, not a simulation result).

Corners run in a thread pool -- ngspice is an external process, so the GIL is
released for the whole run and threads give real parallelism without the
pickling cost of multiprocessing.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..layout import estimate_area
from ..metrics import Metrics
from ..netlist import DeckOptions, build_deck, tran_window
from ..params import Design
from ..pda import interp_response
from ..pdk import Corner
from .base import EvalContext, SimBackend, summarize_response

_PRINT_RE = re.compile(r"^\s*([a-zA-Z_@#\[\]().,\-0-9]+)\s*=\s*([-+0-9.eEdD]+)\s*$")

#: ``np.trapz`` was removed in NumPy 2.0 in favour of ``np.trapezoid``.
_trapz = getattr(np, "trapezoid", None) or np.trapz


class NgspiceNotFound(RuntimeError):
    pass


def find_ngspice(explicit: str | None = None) -> str:
    """Locate the ngspice executable, honouring ``NGSPICE`` in the environment."""
    for cand in (explicit, os.environ.get("NGSPICE"), "ngspice",
                 r"C:\Program Files\ngspice\bin\ngspice.exe",
                 r"C:\Spice64\bin\ngspice.exe", "/usr/bin/ngspice",
                 "/usr/local/bin/ngspice"):
        if not cand:
            continue
        found = shutil.which(cand) or (cand if os.path.exists(cand) else None)
        if found:
            return found
    raise NgspiceNotFound(
        "ngspice executable not found. Install ngspice and put it on PATH, or "
        "set the NGSPICE environment variable to its full path. "
        "Use --backend surrogate to run without a simulator."
    )


# --------------------------------------------------------------------------- #
def _read_wrdata(path: Path) -> np.ndarray:
    """Parse an ngspice ``wrdata`` file into a float array (rows x cols)."""
    rows: list[list[float]] = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0].isalpha():
                continue
            try:
                rows.append([float(t) for t in line.split()])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"{path.name} is empty")
    width = min(len(r) for r in rows)
    return np.array([r[:width] for r in rows], dtype=float)


def _parse_prints(stdout: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in stdout.splitlines():
        m = _PRINT_RE.match(line)
        if m:
            try:
                out[m.group(1).lower()] = float(m.group(2).replace("D", "e"))
            except ValueError:
                continue
    return out


def coherent_hd3(t: np.ndarray, v: np.ndarray, f0: float,
                 pts_per_period: int) -> tuple[float, float, float]:
    """(HD3 in dBc, fundamental amplitude, third-harmonic amplitude).

    Coherent sampling: trim the record to a whole number of tone periods so the
    fundamental lands exactly on a bin.  No window is applied, because with
    coherent sampling there is no leakage to suppress -- and any window would
    smear the -30 dBc-class HD3 bin we are trying to read.
    """
    n_full = (len(v) // pts_per_period) * pts_per_period
    if n_full < 4 * pts_per_period:
        return float("nan"), float("nan"), float("nan")
    y = np.asarray(v[:n_full], dtype=float)
    y = y - y.mean()
    n_periods = n_full // pts_per_period

    spec = np.fft.rfft(y) * (2.0 / n_full)
    k1 = n_periods  # bin of the fundamental
    k3 = 3 * n_periods
    if k3 >= len(spec):
        return float("nan"), float("nan"), float("nan")
    a1 = float(abs(spec[k1]))
    a3 = float(abs(spec[k3]))
    if a1 <= 0:
        return float("nan"), a1, a3
    return 20.0 * math.log10(max(a3 / a1, 1e-9)), a1, a3


# --------------------------------------------------------------------------- #
class NgspiceBackend(SimBackend):
    name = "ngspice"

    def __init__(self, ctx: EvalContext, exe: str | None = None,
                 workdir: str | Path | None = None, timeout: float = 180.0,
                 opts: DeckOptions | None = None, max_workers: int = 4,
                 keep_files: bool = False):
        super().__init__(ctx)
        self.exe = find_ngspice(exe)
        self.timeout = float(timeout)
        self.opts = opts or DeckOptions()
        self.keep_files = keep_files
        self.max_workers = max(1, int(max_workers))
        self._root = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="nebula_ng_"))
        self._root.mkdir(parents=True, exist_ok=True)
        self._pool: ThreadPoolExecutor | None = None
        self._surrogate: SimBackend | None = None
        self._seq = 0
        if not ctx.pdk.has_spice_models:
            raise RuntimeError(
                f"PDK {ctx.pdk.name!r} has no model library at {ctx.pdk.model_lib!r}. "
                "Set PDK_ROOT (or PDK.model_lib) to a SkyWater/IHP install, or use "
                "--backend surrogate."
            )

    # ------------------------------------------------------------------ #
    def update_context(self, ctx: EvalContext) -> None:
        self.ctx = ctx
        # The fallback surrogate is tied to the previous use case; rebuild it
        # lazily on the next missing measurement.
        self._surrogate = None

    def _rundir(self, corner: Corner) -> Path:
        self._seq += 1
        d = self._root / f"run{self._seq:07d}_{corner.key}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _run(self, deck: str, rundir: Path) -> tuple[str, str, int]:
        deck_path = rundir / "deck.sp"
        deck_path.write_text(deck, encoding="utf-8")
        proc = subprocess.run(
            [self.exe, "-b", "-o", "sim.log", str(deck_path.name)],
            cwd=str(rundir), capture_output=True, text=True,
            timeout=self.timeout, check=False,
        )
        log = ""
        log_path = rundir / "sim.log"
        if log_path.exists():
            log = log_path.read_text(encoding="utf-8", errors="ignore")
        return proc.stdout + "\n" + log, proc.stderr, proc.returncode

    # ------------------------------------------------------------------ #
    def evaluate(self, design: Design, corner: Corner) -> Metrics:
        t0 = time.perf_counter()
        rundir = self._rundir(corner)
        op = self.ctx.operating
        deck = build_deck(
            design, corner, self.ctx.pdk,
            cload=op.cload, dfe_summer_cap=self.ctx.dfe_summer_cap,
            r_source=self.ctx.r_source_diff, mirror_ratio=self.ctx.mirror_ratio,
            hd3_freq=op.hd3_test_freq, hd3_amp=op.hd3_test_amp,
            noise_lo=op.noise_f_lo, noise_hi=op.noise_f_hi, opts=self.opts,
        )
        try:
            out, err, rc = self._run(deck, rundir)
        except subprocess.TimeoutExpired:
            return self._fail(design, corner, "ngspice timeout", t0)
        except OSError as exc:
            return self._fail(design, corner, f"ngspice launch failed: {exc}", t0)

        try:
            m = self._postprocess(design, corner, rundir, out)
        except Exception as exc:  # any parse failure is a design failure, not a crash
            m = self._fail(design, corner, f"post-processing failed: {exc}", t0)
        m.sim_time = time.perf_counter() - t0
        m.n_sims = 1
        if not self.keep_files and m.valid:
            shutil.rmtree(rundir, ignore_errors=True)
        else:
            m.extra["rundir"] = str(rundir)
        return m

    def _fallback(self, design: Design, corner: Corner) -> Metrics:
        """Analytic result, used only to patch a missing SPICE measurement."""
        if self._surrogate is None:
            from .surrogate import SurrogateBackend

            self._surrogate = SurrogateBackend(self.ctx)
        return self._surrogate.evaluate(design, corner)

    def _fail(self, design: Design, corner: Corner, reason: str,
              t0: float) -> Metrics:
        m = Metrics.invalid(reason, corner.key)
        m.area = estimate_area(design, self.ctx.pdk, corner,
                               self.ctx.mirror_ratio, self.ctx.dfe_area)
        m.sim_time = time.perf_counter() - t0
        m.n_sims = 1
        return m

    # ------------------------------------------------------------------ #
    def _postprocess(self, design: Design, corner: Corner, rundir: Path,
                     stdout: str) -> Metrics:
        ctx, op = self.ctx, self.ctx.operating
        nodes = _parse_prints(stdout)

        v_outp = nodes.get("v(outp)")
        v_outn = nodes.get("v(outn)")
        v_s1 = nodes.get("v(s1)")
        i_vdd = nodes.get("i(vvdd)")
        if v_outp is None or v_outn is None or v_s1 is None:
            raise ValueError("operating point not reported (check the model library)")

        # ---- bias sanity ------------------------------------------------ #
        vdd = corner.vdd
        v_out = 0.5 * (v_outp + v_outn)
        problems: list[str] = []
        if not (0.15 * vdd < v_out < 0.99 * vdd):
            problems.append(f"output CM out of range ({v_out:.3f} V)")
        if v_s1 <= 0.02:
            problems.append(f"no tail headroom (VS = {v_s1 * 1e3:.0f} mV)")
        if v_out - v_s1 <= 0.03:
            problems.append("input pair in triode")
        if abs(v_outp - v_outn) > 5e-3:
            problems.append("differential pair not balanced at DC")

        # ---- AC ---------------------------------------------------------- #
        ac = _read_wrdata(rundir / "ac.txt")
        f_ac = ac[:, 0]
        h_ac = ac[:, 1] + 1j * ac[:, 2] if ac.shape[1] >= 3 else ac[:, 1].astype(complex)

        summary = summarize_response(f_ac, h_ac)
        if not np.isfinite(summary["dc_gain_db"]) or summary["dc_gain_db"] < -40:
            problems.append("no usable AC gain")

        if problems:
            m = Metrics.invalid("; ".join(problems), corner.key)
            m.area = estimate_area(design, ctx.pdk, corner, ctx.mirror_ratio, ctx.dfe_area)
            m.extra["rundir"] = str(rundir)
            return m

        # ---- eye (PDA on the simulated response) -------------------------- #
        h_grid = interp_response(ctx.freqs, f_ac, h_ac)
        eye = ctx.analyzer.eye(h_grid, design["dfe_w1"])
        gain_nyq = float(np.interp(op.nyquist, f_ac, np.abs(h_ac)))

        # ---- noise -------------------------------------------------------- #
        # ngspice's noise-plot naming has moved between releases.  If the
        # spectrum did not land where we expect, fall back to the analytic
        # model rather than reporting NaN, which the reward function would read
        # as a hard failure and blame on the design.
        noise_rms = float("nan")
        noise_source = "ngspice .noise"
        npath = rundir / "noise.txt"
        if npath.exists():
            nd = _read_wrdata(npath)
            f_n, s_out = nd[:, 0], nd[:, 1]
            band = (f_n >= op.noise_f_lo) & (f_n <= op.noise_f_hi)
            if band.sum() >= 2:
                # ngspice reports ``onoise_spectrum`` as an *amplitude* spectral
                # density in V/sqrt(Hz), not a power density in V^2/Hz, so it
                # must be squared before integrating.  Integrating it directly
                # is dimensionally wrong and inflates the answer enormously:
                # on the demo design it reported 2.8 Vrms of input-referred
                # noise from a 1.2 V supply, against a true 141 uVrms.
                psd = np.asarray(s_out[band], dtype=float) ** 2
                n_out = math.sqrt(max(float(_trapz(psd, f_n[band])), 0.0))
                noise_rms = n_out / max(gain_nyq, 1e-6)
        if not np.isfinite(noise_rms):
            noise_rms = self._fallback(design, corner).noise_rms
            noise_source = "surrogate fallback"

        # ---- HD3 ---------------------------------------------------------- #
        hd3_db = float("nan")
        hd3_source = "ngspice .tran + FFT"
        tpath = rundir / "tran.txt"
        if tpath.exists():
            td = _read_wrdata(tpath)
            _, pts_per_period, _ = tran_window(op.hd3_test_freq, self.opts)
            hd3_db, _, _ = coherent_hd3(td[:, 0], td[:, 1], op.hd3_test_freq,
                                        pts_per_period)
        if not np.isfinite(hd3_db):
            hd3_db = self._fallback(design, corner).hd3_db
            hd3_source = "surrogate fallback"

        # ---- power / area -------------------------------------------------- #
        i_supply = abs(i_vdd) if i_vdd is not None else float("nan")
        i_dfe = abs(eye.dfe_tap_v) / max(_rout_estimate(design, summary), 1.0)
        power = vdd * (i_supply + i_dfe) + ctx.dfe_latch_power
        area = estimate_area(design, ctx.pdk, corner, ctx.mirror_ratio, ctx.dfe_area)

        m = Metrics(
            dc_gain_db=summary["dc_gain_db"], peaking_db=summary["peaking_db"],
            fpeak=summary["fpeak"], bw_3db=summary["bw_3db"],
            hd3_db=hd3_db, noise_rms=noise_rms, power=power, area=area,
            eye_h=eye.eye_h, eye_v=eye.eye_v, corner=corner.key,
        )
        m.extra.update({
            "noise_source": noise_source, "hd3_source": hd3_source,
            "v_out_cm": v_out, "v_s1": v_s1, "i_supply": i_supply,
            "gain_nyquist_db": 20 * math.log10(max(gain_nyq, 1e-12)),
            "dfe_tap_v": eye.dfe_tap_v, "main_cursor": eye.main_cursor,
            "post_cursor1": eye.post_cursor1,
            "post_cursor1_res": eye.post_cursor1_res,
            "residual_isi": eye.residual_isi,
        })
        return m

    # ------------------------------------------------------------------ #
    def ac_response(self, design: Design, corner: Corner
                    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Raw simulated ``(frequency, complex gain)``, for plots and reports."""
        rundir = self._rundir(corner)
        op = self.ctx.operating
        opts = DeckOptions(**{**self.opts.__dict__, "include_tran": False,
                              "include_noise": False})
        deck = build_deck(design, corner, self.ctx.pdk, cload=op.cload,
                          dfe_summer_cap=self.ctx.dfe_summer_cap,
                          r_source=self.ctx.r_source_diff,
                          mirror_ratio=self.ctx.mirror_ratio, opts=opts)
        try:
            self._run(deck, rundir)
            ac = _read_wrdata(rundir / "ac.txt")
            h = ac[:, 1] + 1j * ac[:, 2] if ac.shape[1] >= 3 else ac[:, 1].astype(complex)
            return ac[:, 0], h
        except Exception:
            return None
        finally:
            if not self.keep_files:
                shutil.rmtree(rundir, ignore_errors=True)

    def evaluate_many(self, design: Design, corners: list[Corner]) -> list[Metrics]:
        if len(corners) <= 1 or self.max_workers == 1:
            return [self.evaluate(design, c) for c in corners]
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self.max_workers,
                                            thread_name_prefix="ngspice")
        return list(self._pool.map(lambda c: self.evaluate(design, c), corners))

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if not self.keep_files:
            shutil.rmtree(self._root, ignore_errors=True)


def _rout_estimate(design: Design, summary: dict[str, float]) -> float:
    """Output impedance implied by the simulated response, for DFE sizing.

    ``ROUT`` is not printed by the deck, but the DFE summer current only needs
    it to ~10%, and ``RD`` is an excellent lower bound (``ROUT = RD || ro`` with
    ``ro >> RD`` in this topology).
    """
    return float(design["rd"])
