"""Natural-language front end (the 'bonus' deliverable).

Two jobs:

``parse_spec_request``
    "design me a 5 Gb/s CTLE under 10 mW with at least 150 mV of eye" ->
    :class:`~nebula.specs.SpecSheet`.

``explain_design``
    Turn a sign-off result into prose a reviewer can read: what limits the
    design, which corner is worst, what to try next.

Both work **offline**.  If ``ANTHROPIC_API_KEY`` is set the request goes to
Claude for robust parsing and better prose; otherwise a rule-based parser and a
template narrator take over.  The offline path is not a stub -- it handles the
phrasing that actually shows up in spec requests, and it is what keeps the
framework runnable in an air-gapped design environment.

Safety property worth stating: the LLM never touches the *numbers* after
parsing.  It proposes a spec sheet, the sheet is validated against the
declared spec schema, and every result in the report comes from simulation.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import replace
from typing import Any

from .signoff import SignoffResult
from .specs import Spec, SpecKind, SpecSheet, pcie_gen2_ctle

DEFAULT_MODEL = "claude-sonnet-5"

# --------------------------------------------------------------------------- #
# Offline parsing
# --------------------------------------------------------------------------- #
_UNITS: dict[str, float] = {
    "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3,
    "": 1.0, "k": 1e3, "meg": 1e6, "M": 1e6, "G": 1e9, "T": 1e12,
}

_LOWER_IS_BETTER = ("power", "area", "noise_rms", "hd3_db")

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "power": ("power", "consumption", "current budget"),
    "area": ("area", "footprint", "silicon"),
    "noise_rms": ("noise",),
    "hd3_db": ("hd3", "distortion", "linearity", "harmonic"),
    "eye_h": ("eye width", "horizontal eye", "eye opening horizontal", "timing margin"),
    "eye_v": ("eye height", "vertical eye", "eye amplitude", "eye opening", "eye"),
    "peaking_db": ("peaking", "boost", "equalisation", "equalization"),
    "fpeak": ("peak frequency", "peaking frequency", "zero frequency", "peak at"),
}

#: The SI unit tag (as returned by :func:`_to_si`) each spec is measured in.
#: This is what lets a number bind to a spec *without* a keyword: a wattage in
#: a CTLE request can only be the power budget, so "under 10 mW" needs no help
#: from the word "power" -- which is the phrasing people actually use.
_SPEC_UNITS: dict[str, str] = {
    "power": "w",
    "area": "m2",
    "noise_rms": "vrms",
    "hd3_db": "dB",
    "eye_h": "UI",
    "eye_v": "v",
    "peaking_db": "dB",
    "fpeak": "hz",
}

#: unit -> the specs it could possibly mean.  Only ``dB`` is ambiguous
#: (peaking vs HD3), so only ``dB`` still requires a keyword.
_UNIT_TO_SPECS: dict[str, tuple[str, ...]] = {}
for _n, _u in _SPEC_UNITS.items():
    _UNIT_TO_SPECS[_u] = _UNIT_TO_SPECS.get(_u, ()) + (_n,)

_LESS = ("<", "<=", "under", "below", "less than", "at most",
         "within", "budget of", "max", "maximum", "better than")
_MORE = (">", ">=", "over", "above", "more than", "at least", "min", "minimum",
         "exceed", "greater than")

#: Negated comparators must be collapsed before the plain ones are searched --
#: "no more than" contains "more than", and a naive scan reads it backwards.
_NEGATIONS = (
    ("no more than", " at most "), ("not more than", " at most "),
    ("no greater than", " at most "), ("no larger than", " at most "),
    ("no less than", " at least "), ("not less than", " at least "),
    ("no smaller than", " at least "), ("no lower than", " at least "),
    ("not exceeding", " at most "), ("without exceeding", " at most "),
)

_NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
#: Area units get their own branch, tried first.  Sharing the branch with the
#: prefixed units makes "0.02 mm^2" parse as milli- + "m^2" -- a factor of a
#: thousand, silently.
_UNIT_RE = re.compile(
    _NUM + r"\s*(?:"
    r"(?P<area>mm\^?2|um\^?2|m\^?2)"
    r"|(?P<prefix>f|p|n|u|µ|m|k|meg|M|G|T)?\s*"
    r"(?P<unit>w|watt|watts|vrms|vpp|v|dbc|db|hz|ui|gbps|gb/s|b/s|s)"
    r")\b",
    re.IGNORECASE,
)


def _to_si(value: float, prefix: str | None, unit: str) -> tuple[float, str]:
    unit = unit.lower().replace("^", "")
    mult = _UNITS.get(prefix or "", 1.0) if prefix else 1.0
    if prefix == "M":
        mult = 1e6
    if unit in ("um2",):
        return value * 1e-12, "m2"
    if unit in ("mm2",):
        return value * 1e-6, "m2"
    if unit in ("m2",):
        return value * mult, "m2"
    if unit in ("gbps", "gb/s", "b/s"):
        scale = 1e9 if unit != "b/s" else mult
        return value * scale, "bps"
    if unit in ("w", "watt", "watts"):
        return value * mult, "w"
    if unit in ("db", "dbc"):
        return value, "dB"
    if unit == "ui":
        return value, "UI"
    return value * mult, unit


def _find_measurements(text: str) -> list[tuple[int, float, str]]:
    out = []
    for m in _UNIT_RE.finditer(text):
        value = float(m.group(1))
        if m.group("area"):
            val, si_unit = _to_si(value, None, m.group("area"))
        else:
            val, si_unit = _to_si(value, m.group("prefix"), m.group("unit"))
        out.append((m.start(), val, si_unit))
    return out


def _direction(context: str) -> str:
    ctx = context.lower()
    for phrase, replacement in _NEGATIONS:
        ctx = ctx.replace(phrase, replacement)
    last_less = max((ctx.rfind(t) for t in _LESS), default=-1)
    last_more = max((ctx.rfind(t) for t in _MORE), default=-1)
    if last_less > last_more:
        return "less"
    if last_more > last_less:
        return "more"
    return "auto"


def _direction_between(text: str, kw_pos: int, m_pos: int,
                       lookback: int = 32) -> str:
    """Comparator that binds a keyword to its number.

    Scanning a fixed window around the keyword is wrong: in "keep power under
    8 mW and give me at least 200 mV of eye", the "at least" belonging to the
    *eye* spec sits inside the power spec's window and, being later in the
    string, wins the scan. The comparator that actually applies is the one in
    the span *between* the keyword and its number -- or, when the number comes
    first ("at least 200 mV of eye height"), just before that number.
    """
    lo, hi = (kw_pos, m_pos) if kw_pos <= m_pos else (m_pos, kw_pos)
    direction = _direction(text[lo:hi])
    if direction != "auto":
        return direction
    return _direction(text[max(0, lo - lookback):lo])


def parse_spec_request_offline(text: str, base: SpecSheet | None = None) -> SpecSheet:
    """Rule-based natural-language -> spec sheet."""
    sheet = base or pcie_gen2_ctle()
    low = text.lower()
    measurements = _find_measurements(text)
    overrides: dict[str, tuple[float, str]] = {}

    consumed: set[int] = set()

    # Pass 1 -- a keyword names the spec, and the number must carry a unit that
    # spec is actually measured in.  Without the unit filter, "eye" matches the
    # "150 mV" in one request and the "0.5 UI" in the next and cannot tell them
    # apart; with it, volts can only be eye_v and UI can only be eye_h.
    for name, words in _KEYWORDS.items():
        pos = min((low.find(w) for w in words if low.find(w) >= 0), default=-1)
        if pos < 0:
            continue
        want = _SPEC_UNITS.get(name)
        near = [(abs(p - pos), p, v, u) for p, v, u in measurements
                if abs(p - pos) < 90 and (want is None or u == want)]
        if not near:
            continue
        near.sort()
        _, m_pos, value, unit = near[0]
        direction = _direction_between(text, pos, m_pos)
        if direction == "auto":
            direction = "less" if name in _LOWER_IS_BETTER else "more"
        overrides[name] = (value, direction)
        consumed.add(m_pos)

    # Pass 2 -- a leftover number whose unit can only belong to one spec binds
    # to it even with no keyword in sight.  "5 Gb/s CTLE under 10 mW" never
    # says "power", and every reader still knows what the 10 mW is.
    for m_pos, value, unit in measurements:
        if m_pos in consumed:
            continue
        candidates = _UNIT_TO_SPECS.get(unit, ())
        if len(candidates) != 1:
            continue  # ambiguous (dB) or not a spec unit (bps, s)
        name = candidates[0]
        if name in overrides:
            continue
        direction = _direction_between(text, m_pos, m_pos)
        if direction == "auto":
            direction = "less" if name in _LOWER_IS_BETTER else "more"
        overrides[name] = (value, direction)
        consumed.add(m_pos)

    specs: list[Spec] = []
    for s in sheet:
        if s.name not in overrides:
            specs.append(s)
            continue
        value, direction = overrides[s.name]
        if s.kind is SpecKind.RANGE:
            # A single number for a range spec re-centres the window, keeping
            # its width -- "peak at 2 GHz" should not collapse the tuning band.
            half = 0.5 * (s.hi - s.lo)
            specs.append(replace(s, lo=max(value - half, 0.0), hi=value + half))
        elif direction == "less":
            specs.append(replace(s, kind=SpecKind.MAX, hi=value, lo=float("-inf")))
        else:
            specs.append(replace(s, kind=SpecKind.MIN, lo=value, hi=float("inf")))

    operating = sheet.operating
    rate = re.search(r"(\d+(?:\.\d+)?)\s*(?:gbps|gb/s|gigabit)", low)
    if rate:
        operating = replace(operating, data_rate=float(rate.group(1)) * 1e9)
    length = re.search(r"(\d+(?:\.\d+)?)\s*(?:inch|in\b|\")", low)
    if length:
        operating = replace(operating, channel_length_in=float(length.group(1)))
    swing = re.search(r"(\d+(?:\.\d+)?)\s*mvpp", low)
    if swing:
        operating = replace(operating, tx_swing_vppd=float(swing.group(1)) * 1e-3)

    return SpecSheet(specs, operating, name=sheet.name + "_custom")


# --------------------------------------------------------------------------- #
# LLM-backed parsing
# --------------------------------------------------------------------------- #
_PARSE_PROMPT = """You convert an analog design request into a JSON spec sheet.

Return ONLY a JSON object with this shape (omit any field the request does not
mention -- do not invent constraints):

{{
  "operating": {{"data_rate": <bits/s>, "tx_swing_vppd": <V>,
                 "channel_length_in": <inches>}},
  "specs": {{
     "<spec name>": {{"kind": "max"|"min"|"range", "lo": <SI>, "hi": <SI>}}
  }}
}}

Valid spec names and their SI units:
  peaking_db  dB       fpeak       Hz
  hd3_db      dBc      noise_rms   Vrms
  power       W        area        m^2
  eye_h       UI       eye_v       V

All values in base SI units (15 mW -> 0.015, 2.5 GHz -> 2.5e9,
0.05 mm^2 -> 5e-8). HD3 is negative (e.g. -30). For "range" give both lo and hi.

Current sheet, for reference:
{current}

Request:
{request}
"""


def _anthropic_json(prompt: str, model: str = DEFAULT_MODEL,
                    max_tokens: int = 1500) -> dict[str, Any] | None:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
    except ImportError:
        return None
    try:
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=model, max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        return json.loads(text[start:end + 1])
    except Exception:
        return None


def parse_spec_request(text: str, base: SpecSheet | None = None,
                       model: str = DEFAULT_MODEL, use_llm: bool = True
                       ) -> tuple[SpecSheet, str]:
    """Return ``(sheet, source)`` where source is ``"llm"`` or ``"rules"``."""
    sheet = base or pcie_gen2_ctle()
    if use_llm:
        data = _anthropic_json(_PARSE_PROMPT.format(
            current=json.dumps(sheet.to_dict(), indent=2), request=text), model)
        if data:
            try:
                return _apply_llm_sheet(sheet, data), "llm"
            except Exception:
                pass
    return parse_spec_request_offline(text, sheet), "rules"


def _apply_llm_sheet(base: SpecSheet, data: dict[str, Any]) -> SpecSheet:
    """Validate and apply an LLM-proposed sheet onto the base sheet.

    Unknown spec names, non-finite values and inverted ranges are rejected
    rather than trusted: a hallucinated bound would silently redefine what
    "passing" means.
    """
    valid = set(base.names)
    specs: list[Spec] = []
    proposed = data.get("specs", {}) or {}
    for s in base:
        p = proposed.get(s.name)
        if not isinstance(p, dict) or s.name not in valid:
            specs.append(s)
            continue
        kind = SpecKind(str(p.get("kind", s.kind.value)).lower())
        lo = float(p.get("lo", s.lo))
        hi = float(p.get("hi", s.hi))
        if kind is SpecKind.RANGE and not (math.isfinite(lo) and math.isfinite(hi)
                                           and hi > lo):
            specs.append(s)
            continue
        if kind is SpecKind.MAX and not math.isfinite(hi):
            specs.append(s)
            continue
        if kind is SpecKind.MIN and not math.isfinite(lo):
            specs.append(s)
            continue
        specs.append(replace(s, kind=kind, lo=lo, hi=hi))

    op = base.operating
    for field, lo, hi in (("data_rate", 1e8, 1e11),
                          ("tx_swing_vppd", 0.05, 2.0),
                          ("channel_length_in", 0.0, 60.0)):
        v = (data.get("operating") or {}).get(field)
        if isinstance(v, (int, float)) and lo <= float(v) <= hi:
            op = replace(op, **{field: float(v)})
    return SpecSheet(specs, op, name=base.name + "_custom")


# --------------------------------------------------------------------------- #
# Narration
# --------------------------------------------------------------------------- #
def _template_explanation(result: SignoffResult) -> str:
    lines: list[str] = []
    status = "meets every spec" if result.all_met else "does not meet every spec"
    lines.append(f"The design {status} over {len(result.per_corner)} PVT corners "
                 f"(evaluator: {result.backend}).")

    ranked = sorted(result.margins.items(), key=lambda kv: kv[1])
    tight = [(k, v) for k, v in ranked if v < 0.10]
    if tight:
        lines.append("Tightest constraints: " + ", ".join(
            f"{k} ({v:+.3f})" for k, v in tight[:3]) + ".")
    fails = [k for k, v in result.margins.items() if v < 0]
    if fails:
        lines.append("Failing: " + ", ".join(fails) + ".")

    a = result.annotations
    if "gm_id" in a:
        lines.append(
            f"The input pair runs at gm/ID = {a['gm_id']:.1f} S/A "
            f"(inversion coefficient {a.get('ic', float('nan')):.1f}), giving "
            f"gm = {a.get('gm', float('nan')) * 1e3:.2f} mS. Degeneration sets a "
            f"low-frequency boost of {a.get('boost_lf_db', float('nan')):.1f} dB "
            f"with the zero at {a.get('f_zero', float('nan')) / 1e9:.2f} GHz.")
    if "sat_margin" in a:
        sm = a["sat_margin"] * 1e3
        lines.append(
            f"M1/M2 sit {sm:.0f} mV above VDSAT; this is what caps the output "
            f"swing and therefore HD3." if sm < 200 else
            f"M1/M2 have {sm:.0f} mV of saturation margin, so headroom is not the "
            f"binding constraint.")
    if "post_cursor1" in a and "post_cursor1_res" in a:
        lines.append(
            f"The DFE reduces the first post-cursor from "
            f"{a['post_cursor1'] * 1e3:.1f} mV to "
            f"{a['post_cursor1_res'] * 1e3:.1f} mV.")

    if not result.all_met:
        hints = {
            "peaking_db": "adjust RS (boost = 1 + gm*RS/2)",
            "fpeak": "adjust CS -- the zero sits at 1/(2*pi*RS*CS)",
            "eye_v": "raise RD or gm for gain, or increase the DFE tap",
            "eye_h": "move the peak closer to Nyquist or increase the boost",
            "noise_rms": "raise gm (lower gm/ID cost) or lower RS",
            "hd3_db": "increase headroom (lower RD*ITAIL) or increase degeneration",
            "power": "lower ITAIL and recover gain with RD",
            "area": "shrink CS -- it dominates the passive area",
        }
        for k in fails:
            if k in hints:
                lines.append(f"To fix {k}: {hints[k]}.")
    return " ".join(lines)


_EXPLAIN_PROMPT = """You are an analog IC designer reviewing an automated
design result. Write 150-220 words of plain technical prose for a design
review: what the design does, which constraint binds, which corner is worst,
and the single most useful next move. No bullet lists, no marketing tone, no
restating numbers the reader can see in the table. If the design fails, say so
directly.

Sign-off data (JSON):
{payload}
"""


def explain_design(result: SignoffResult, model: str = DEFAULT_MODEL,
                   use_llm: bool = True) -> tuple[str, str]:
    """Return ``(prose, source)`` with source ``"llm"`` or ``"template"``."""
    if use_llm and os.environ.get("ANTHROPIC_API_KEY"):
        payload = json.dumps(result.to_dict(), default=str)[:12000]
        try:
            import anthropic

            client = anthropic.Anthropic()
            msg = client.messages.create(
                model=model, max_tokens=800,
                messages=[{"role": "user",
                           "content": _EXPLAIN_PROMPT.format(payload=payload)}],
            )
            text = "".join(b.text for b in msg.content
                           if getattr(b, "type", "") == "text").strip()
            if text:
                return text, "llm"
        except Exception:
            pass
    return _template_explanation(result), "template"
