"""Unit tests for Tier 0 cartridge contract, Stage 1/2 context builder, and job_manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omniforge_core.kernel.context_builder import (
    STAGE1_MAX_TOKENS,
    build_stage1_routing_context,
    build_stage2_codegen_context,
    estimate_tokens,
)
from omniforge_core.kernel.contracts import (
    ContractError,
    StepContext,
    load_cartridge_contract,
    parse_cartridge_contract,
)
from omniforge_core.sandbox.job_manifest import classify_job, write_job_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_tier0_contract_defaults():
    contract = load_cartridge_contract(REPO_ROOT / "library" / "modular_building_v1")
    assert contract.id == "modular_building_v1"
    assert contract.output_socket == "collection"
    assert contract.compute_class == "interactive_fast"
    assert contract.execution_mode == "parallel_dag"
    assert contract.owned_collection == "forge::step::modular_building_v1"

    resolved = contract.resolve_inputs({"floors": 6})
    assert resolved == {"floors": 6, "width_m": 10.0}

    with pytest.raises(ContractError):
        contract.resolve_inputs({"floors": 99})
    with pytest.raises(ContractError):
        contract.resolve_inputs({"unknown_param": 1})


def test_invalid_socket_rejected():
    with pytest.raises(ContractError):
        parse_cartridge_contract(
            {
                "id": "bad_socket",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "shader_node_v2",
            }
        )


def test_deterministic_rng(tmp_path: Path):
    c1 = StepContext("step_a", "forge::step::step_a", tmp_path, seed=42)
    c2 = StepContext("step_a", "forge::step::step_a", tmp_path, seed=42)
    c3 = StepContext("step_a", "forge::step::step_a", tmp_path, seed=43)

    seq1 = [c1.rng().random() for _ in range(5)]
    seq2 = [c2.rng().random() for _ in range(5)]
    seq3 = [c3.rng().random() for _ in range(5)]
    assert seq1 == seq2
    assert seq1 != seq3


def test_stage1_and_stage2_context_budgets():
    stage1 = build_stage1_routing_context(REPO_ROOT / "library" / "index.json")
    assert "modular_building_v1" in stage1
    assert estimate_tokens(stage1) <= STAGE1_MAX_TOKENS

    contract = load_cartridge_contract(REPO_ROOT / "library" / "modular_building_v1")
    stage2 = build_stage2_codegen_context(
        contract,
        scene_context={"collections": ["forge::step::base"], "bounds_m": [20, 20, 10]},
        repair_traceback="ValueError: zero-size bounds",
        vlm_feedback="Roof cornice clips into top windows.",
    )
    assert "modular_building_v1" in stage2
    assert "ValueError: zero-size bounds" in stage2
    assert "Roof cornice clips" in stage2
    assert estimate_tokens(stage2) <= 12000


def test_job_manifest_routing(tmp_path: Path):
    fast_c = load_cartridge_contract(REPO_ROOT / "library" / "modular_building_v1")
    stateful_c = parse_cartridge_contract(
        {
            "id": "cloth_sim_v1",
            "entrypoint": "cartridge.py:build",
            "inputs": {},
            "output_socket": "collection",
            "execution_mode": "sequential_stateful",
        }
    )

    e1 = classify_job("s1", fast_c, estimated_scene_mib=40.0)
    e2 = classify_job("s2", fast_c, estimated_scene_mib=450.0)
    e3 = classify_job("s3", stateful_c, estimated_scene_mib=80.0)

    assert e1.target_host == "local_vm"
    assert e2.target_host == "gpu_host"
    assert e3.execution_mode == "sequential_stateful"
    assert e3.target_host == "local_vm"

    mpath = write_job_manifest(tmp_path / ".forge", [e1, e2, e3])
    data = json.loads(mpath.read_text(encoding="utf-8"))
    assert data["vm_policy"]["max_concurrent_heavy_workers"] == 1
    assert data["summary"]["gpu_offload_count"] == 1
    assert data["summary"]["sequential_stateful"] == 1
