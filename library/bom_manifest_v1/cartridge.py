"""Deterministic bill-of-materials data_table cartridge."""

from __future__ import annotations


def build(ctx, params):
    floors = int(params["floors"])
    width = float(params["width_m"])
    depth = max(width * 0.75, 4.0)
    bays = max(2, int(width // 2.4))
    rng = ctx.rng()

    return {
        "step_id": ctx.step_id,
        "district_name": params["district_name"],
        "lot_code": f"LOT-{rng.randint(1000, 9999)}",
        "footprint_m2": round(width * depth, 2),
        "gross_floor_area_m2": round(width * depth * floors, 2),
        "window_units": bays * floors * 2,
        "facade_panels": bays * floors * 4,
        "materials": [
            {"id": "masonry_block", "qty_m2": round((width + depth) * 2 * floors * 3.2, 2)},
            {"id": "glazing_unit", "qty_pcs": bays * floors * 2},
            {"id": "roof_membrane", "qty_m2": round(width * depth, 2)},
        ],
    }
