"""First-order silicon area estimation.

Area is a layout quantity, not a simulation result, so it is computed the same
way regardless of which backend produced the electrical metrics.  The estimate
is deliberately conservative: device widths are folded into fingers, diffusion
overhead is charged per finger, passives are charged at their sheet/density
values and the whole thing is multiplied by a routing/guard-ring overhead
factor from the PDK.
"""

from __future__ import annotations

from .device import MosModel
from .params import Design
from .pdk import PDK, Corner


def area_breakdown(design: Design, pdk: PDK, corner: Corner | None = None,
                   mirror_ratio: float = 8.0,
                   dfe_area: float = 400e-12) -> dict[str, float]:
    """Per-component area in m^2, plus ``total`` (overhead already applied)."""
    c = corner or Corner()
    model = MosModel(pdk.at_corner(c), c.temp)

    parts = {
        "input_pair": 2.0 * model.device_area(design["w1"], design["l1"]),
        "tail_sources": 2.0 * model.device_area(design["wt"], design["lt"]),
        "mirror_ref": model.device_area(design["wt"] / mirror_ratio, design["lt"]),
        "load_resistors": 2.0 * model.resistor_area(design["rd"]),
        "degen_resistor": model.resistor_area(design["rs"]),
        "degen_capacitor": model.capacitor_area(design["cs"]),
        "dfe": dfe_area,
    }
    parts["raw_total"] = sum(parts.values())
    parts["total"] = parts["raw_total"] * pdk.area_overhead
    return parts


def estimate_area(design: Design, pdk: PDK, corner: Corner | None = None,
                  mirror_ratio: float = 8.0, dfe_area: float = 400e-12) -> float:
    return area_breakdown(design, pdk, corner, mirror_ratio, dfe_area)["total"]
