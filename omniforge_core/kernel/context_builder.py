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
    active_stage: str | None = None,
    playbook: Any | None = None,
    max_tokens: int = STAGE2_MAX_TOKENS,
) -> str:
    """Build Stage 2 code generation / repair prompt context (target <= max_tokens).

    Never slices through the Tier 0 Contract JSON block. When the prompt exceeds
    `max_tokens`, optional sections are progressively truncated or dropped in reverse
    priority order while keeping the contract JSON syntactically valid.
    """
    contract_json = json.dumps(contract.to_dict(), indent=2, ensure_ascii=False)
    core_sections = [
        "# OmniForge Stage 2 Cartridge Codegen Context",
        f"## Tier 0 Contract\n{contract_json}",
    ]
    api_section = f"## Blender 5.3.1 API Rules\n{COMPAT_53_SNIPPETS.strip()}"

    # Optional sections ordered from highest retention priority to lowest
    optional_items: list[tuple[str, str]] = []
    if playbook is not None or active_stage is not None:
        stage_info: dict[str, Any] = {}
        if playbook is not None:
            stage_info["playbook_id"] = playbook.id
            stage_info["playbook_name"] = playbook.name
        if active_stage is not None:
            stage_info["active_stage"] = active_stage
            if playbook is not None and active_stage in playbook.stages:
                stage_info["stage_policy"] = playbook.policy_for(active_stage).to_prompt_dict()
        optional_items.append(
            ("## Active Stage-Gate & Playbook Constraints", json.dumps(stage_info, indent=2, ensure_ascii=False))
        )
    if repair_traceback:
        optional_items.append(("## Repair: Last Execution Traceback", repair_traceback.strip()[-4000:]))
    if vlm_feedback:
        optional_items.append(("## Repair: VLM Visual Critique", vlm_feedback.strip()[-2000:]))
    if scene_context:
        optional_items.append(
            ("## Current Scene Context", json.dumps(scene_context, indent=2, ensure_ascii=False))
        )
    if extra_snippets:
        optional_items.append(("## Additional Verified Snippets", extra_snippets.strip()))

    def _assemble(include_api: bool, opt_list: list[tuple[str, str]]) -> str:
        parts = list(core_sections)
        if include_api:
            parts.append(api_section)
        for heading, body in opt_list:
            parts.append(f"{heading}\n{body}")
        return "\n\n".join(parts)

    candidate = _assemble(True, optional_items)
    if estimate_tokens(candidate) <= max_tokens:
        return candidate

    # Trim/drop lowest-priority optional sections first, never touching core contract JSON
    trimmed = list(optional_items)
    while trimmed and estimate_tokens(_assemble(True, trimmed)) > max_tokens:
        heading, body = trimmed[-1]
        base_without_last = _assemble(True, trimmed[:-1])
        remaining_tokens = max_tokens - estimate_tokens(base_without_last) - estimate_tokens(heading) - 10
        if remaining_tokens > 30:
            max_body_chars = int(remaining_tokens * 3.5) - 20
            if max_body_chars > 40:
                trimmed[-1] = (heading, body[:max_body_chars].rstrip() + "\n...[truncated]")
                if estimate_tokens(_assemble(True, trimmed)) <= max_tokens:
                    return _assemble(True, trimmed)
        trimmed.pop()

    candidate = _assemble(True, trimmed)
    if estimate_tokens(candidate) <= max_tokens:
        return candidate

    # Last resort: drop API snippets but keep valid Tier 0 Contract JSON intact
    return _assemble(False, [])
