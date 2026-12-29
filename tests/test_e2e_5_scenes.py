"""Phase 1 DoD End-to-End test: 5 distinct scenes via ForgeRunner + ephemeral workers + QA + render_inspect."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy

from omniforge_core.kernel.runner import ForgeRunner, StepSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = REPO_ROOT / "library"


def test_e2e_five_scenes_and_dag_assembly(tmp_path: Path):
    """Verify Phase 1 DoD: 5 distinct scenes from prop to modular building without OOM."""
    forge_dir = tmp_path / ".forge"
    bpy.ops.wm.read_factory_settings(use_empty=True)

    runner = ForgeRunner(
        forge_dir=forge_dir,
        python_executable=sys.executable,
        timeout_sec=90.0,
        max_rss_mib=2048.0,
    )

    steps = [
        # Scene 1: Manifold prop (mesh socket + printable_cad)
        StepSpec(
            step_id="scene1_wooden_crate",
            cartridge_dir=LIB_DIR / "wooden_crate_v1",
            params={"size_m": 1.1, "slat_count": 4},
            seed=101,
            render_inspect_mode="hero_shot",
            render_engine="BLENDER_WORKBENCH",
        ),
        # Scene 2: Street lamp assembly (collection socket + collision_proxy)
        StepSpec(
            step_id="scene2_street_lamp",
            cartridge_dir=LIB_DIR / "street_lamp_v1",
            params={"height_m": 4.2, "arm_length_m": 0.9},
            depends_on=("scene1_wooden_crate",),
            seed=102,
            render_inspect_mode="hero_shot",
            render_engine="BLENDER_WORKBENCH",
        ),
        # Scene 3: Modular building (collection socket, Tier 0 spec)
        StepSpec(
            step_id="scene3_modular_building",
            cartridge_dir=LIB_DIR / "modular_building_v1",
            params={"floors": 5, "width_m": 12.0},
            depends_on=("scene2_street_lamp",),
            seed=103,
            render_inspect_mode="hero_shot",
            render_engine="CYCLES",
        ),
        # Scene 4: Bill-of-materials table (data_table socket)
        StepSpec(
            step_id="scene4_bom_manifest",
            cartridge_dir=LIB_DIR / "bom_manifest_v1",
            params={"floors": 5, "width_m": 12.0, "district_name": "north_quarter"},
            depends_on=("scene3_modular_building",),
            seed=104,
            required_table_keys=("district_name", "gross_floor_area_m2", "materials"),
        ),
        # Scene 5: Procedural signpost GLB export bundle (export_bundle socket + SHA-256)
        StepSpec(
            step_id="scene5_glb_signpost",
            cartridge_dir=LIB_DIR / "glb_export_v1",
            params={"height_m": 2.8, "sign_count": 3},
            depends_on=("scene4_bom_manifest",),
            seed=105,
            render_inspect_mode="top_down",
            render_engine="BLENDER_WORKBENCH",
        ),
    ]

    reports = runner.run_dag(steps, bpy_mod=bpy, create_pre_snapshot=True)
    assert len(reports) == 5

    for rep in reports:
        assert rep.ok, f"Step {rep.step_id} failed: {rep.error}"
        assert rep.qa_result is not None and rep.qa_result.passed is True
        assert rep.needs_user_intervention is False

    # Verify all 3D step collections are cleanly merged into the main scene
    for sid in (
        "scene1_wooden_crate",
        "scene2_street_lamp",
        "scene3_modular_building",
        "scene5_glb_signpost",
    ):
        assert f"forge::step::{sid}" in bpy.data.collections

    # Verify render_inspect produced PNGs
    for idx in (0, 1, 2, 4):
        assert reports[idx].inspect_result is not None
        assert len(reports[idx].inspect_result.image_paths) >= 1
        assert reports[idx].inspect_result.image_paths[0].stat().st_size > 0

    # Verify job_manifest.json was generated
    manifest_path = forge_dir / "job_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["summary"]["total"] == 5

    # Verify GLB export bundle & SHA-256 manifest
    glb_dir = forge_dir / "exports" / "scene5_glb_signpost"
    assert (glb_dir / "scene5_glb_signpost.glb").is_file()
    assert (glb_dir / "sha256_manifest.json").is_file()


def test_circuit_breaker_stops_after_3_attempts(tmp_path: Path):
    bad_dir = tmp_path / "failing_cartridge"
    bad_dir.mkdir()
    (bad_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "always_fails",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "data_table",
            }
        ),
        encoding="utf-8",
    )
    (bad_dir / "cartridge.py").write_text(
        "def build(ctx, params):\n    raise RuntimeError('intentional failure')\n",
        encoding="utf-8",
    )

    runner = ForgeRunner(forge_dir=tmp_path / ".forge", python_executable=sys.executable)
    reports = runner.run_dag([StepSpec(step_id="fail_step", cartridge_dir=bad_dir)])
    assert len(reports) == 1
    assert reports[0].ok is False
    assert reports[0].attempts == 3
    assert reports[0].needs_user_intervention is True
    assert "intentional failure" in reports[0].error
