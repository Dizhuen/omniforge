"""AI context builder: Stage 1 (routing <= 600 tokens) and Stage 2 (codegen 8k-12k tokens)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .contracts import CartridgeContract, UNIVERSAL_SOCKETS

STAGE1_MAX_TOKENS = 600
STAGE2_MAX_TOKENS = 12000

COMPAT_53_SNIPPETS = """\
# Blender 5.3.1 verified API snippets (compat_53.py)
# - Add objects strictly into ctx.collection (owned_collection = 'forge::step::<step_id>')
# - Tag object role: ctx.set_forge_role(obj, 'render_primary' | 'collision_proxy' | 'helper')
# - Deterministic randomness: rng = ctx.rng(seed)
# - Render engines on headless CPU-VM: 'BLENDER_WORKBENCH' or 'CYCLES' (device='CPU')
# - Compositor in 5.3.1: scene.compositing_node_group (CompositorNodeTree),
#   CompositorNodeOutputFile uses .directory and .file_name (muted during render_inspect).
# - Orphan cleanup: bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=False, do_recursive=True)
"""


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (~3.5 chars/token for mixed code/Russian/English)."""
    if not text:
        return 0
    return math.ceil(len(text) / 3.5)


def build_stage1_routing_context(
    library_index_path: str | Path,
    *,
    max_tokens: int = STAGE1_MAX_TOKENS,
) -> str:
    """Build compact Stage 1 routing index (<= 600 tokens) from library/index.json."""
    p = Path(library_index_path)
    entries = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(entries, dict) and "cartridges" in entries:
        entries = entries["cartridges"]

    lines = [
        "# OmniForge Stage 1 Cartridge Index",
        f"Sockets: {', '.join(sorted(UNIVERSAL_SOCKETS))}",
    ]
    for item in entries:
        cid = item["id"]
        desc = str(item.get("summary", item.get("description", ""))).strip().replace("\n", " ")
        if len(desc) > 90:
            desc = desc[:87] + "..."
        ins = ",".join(item.get("inputs", []))
        out = item.get("output_socket", "collection")
        candidate = f"- {cid} | in:[{ins}] -> {out} | {desc}"
        projected = "\n".join(lines + [candidate])
        if estimate_tokens(projected) > max_tokens:
            break
        lines.append(candidate)

    return "\n".join(lines)


def build_stage2_codegen_context(
    contract: CartridgeContract,
    *,
    scene_context: dict[str, Any] | None = None,
    repair_traceback: str | None = None,
    vlm_feedback: str | None = None,
    extra_snippets: str | None = None,
    max_tokens: int = STAGE2_MAX_TOKENS,
) -> str:
    """Build Stage 2 code generation / repair prompt context (target <= 12 000 tokens)."""
    sections: list[str] = [
        "# OmniForge Stage 2 Cartridge Codegen Context",
        "## Tier 0 Contract",
        json.dumps(contract.to_dict(), indent=2, ensure_ascii=False),
        "## Blender 5.3.1 API Rules",
        COMPAT_53_SNIPPETS.strip(),
    ]

    if extra_snippets:
        sections.extend(["## Additional Verified Snippets", extra_snippets.strip()])

    if scene_context:
        sections.extend([
            "## Current Scene Context",
            json.dumps(scene_context, indent=2, ensure_ascii=False),
        ])

    if repair_traceback:
        sections.extend([
            "## Repair: Last Execution Traceback",
            repair_traceback.strip()[-4000:],
        ])

    if vlm_feedback:
        sections.extend([
            "## Repair: VLM Visual Critique",
            vlm_feedback.strip()[-2000:],
        ])

    text = "\n\n".join(sections)
    if estimate_tokens(text) > max_tokens:
        max_chars = int(max_tokens * 3.5)
        text = text[:max_chars]
    return text
