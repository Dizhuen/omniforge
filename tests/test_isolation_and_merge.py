"""Tests for append-only collection isolation, atomic snapshots/rollback, worker timeout, and wheel_sandbox."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy

from omniforge_core.kernel.merge import merge_step_output
from omniforge_core.kernel.snapshot import SnapshotManager
from omniforge_core.sandbox.wheel_sandbox import run_in_wheel_sandbox
from omniforge_core.sandbox.worker import run_cartridge_in_subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_append_only_isolation_preserves_foreign_objects(tmp_path: Path):
    forge_dir = tmp_path / ".forge"

    # Main scene contains a foreign user object that must never be mutated
    bpy.ops.wm.read_factory_settings(use_empty=True)
    foreign_mesh = bpy.data.meshes.new("foreign_mesh")
    foreign_obj = bpy.data.objects.new("USER_SACRED_OBJECT", foreign_mesh)
    foreign_obj.location = (7.5, -3.25, 1.0)
    bpy.context.scene.collection.objects.link(foreign_obj)

    wres = run_cartridge_in_subprocess(
        step_id="crate_iso",
        cartridge_dir=REPO_ROOT / "library" / "wooden_crate_v1",
        params={"size_m": 1.2, "slat_count": 3},
        forge_dir=forge_dir,
        python_executable=sys.executable,
    )
    assert wres.ok, wres.traceback_text
    assert wres.step_blend_path is not None and wres.step_blend_path.is_file()

    mres = merge_step_output(
        step_id="crate_iso",
        step_blend_path=wres.step_blend_path,
        owned_collection_name=wres.owned_collection,
        bpy_mod=bpy,
    )
    assert mres.object_count == 1
    assert mres.replaced_previous is False

    # Foreign object remained untouched
    sacred = bpy.data.objects.get("USER_SACRED_OBJECT")
    assert sacred is not None
    assert tuple(round(c, 2) for c in sacred.location) == (7.5, -3.25, 1.0)

    # Re-merging the same step replaces cleanly without duplicating collections
    mres2 = merge_step_output(
        step_id="crate_iso",
        step_blend_path=wres.step_blend_path,
        owned_collection_name=wres.owned_collection,
        bpy_mod=bpy,
    )
    assert mres2.replaced_previous is True
    assert bpy.data.objects.get("USER_SACRED_OBJECT") is not None


def test_atomic_snapshot_and_rollback(tmp_path: Path):
    forge_dir = tmp_path / ".forge"
    mgr = SnapshotManager(forge_dir)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    m = bpy.data.meshes.new("before_mesh")
    o = bpy.data.objects.new("ORIGINAL_OBJ", m)
    bpy.context.scene.collection.objects.link(o)

    snap = mgr.create_snapshot(label="before_mutation", bpy_mod=bpy)
    assert snap.path.is_file()
    assert snap.size_bytes > 0

    # Mutate scene destructively
    bpy.data.objects.remove(o, do_unlink=True)
    m2 = bpy.data.meshes.new("bad_mesh")
    o2 = bpy.data.objects.new("CORRUPTED_OBJ", m2)
    bpy.context.scene.collection.objects.link(o2)
    assert "ORIGINAL_OBJ" not in bpy.data.objects
    assert "CORRUPTED_OBJ" in bpy.data.objects

    # Rollback restores ORIGINAL_OBJ and removes CORRUPTED_OBJ
    restored = mgr.rollback(snap.snapshot_id, bpy_mod=bpy)
    assert restored.snapshot_id == snap.snapshot_id
    assert "ORIGINAL_OBJ" in bpy.data.objects
    assert "CORRUPTED_OBJ" not in bpy.data.objects


def test_worker_timeout_watchdog(tmp_path: Path):
    bad_dir = tmp_path / "slow_cartridge"
    bad_dir.mkdir()
    (bad_dir / "cartridge.json").write_text(
        json.dumps(
            {
                "id": "slow_step",
                "entrypoint": "cartridge.py:build",
                "inputs": {},
                "output_socket": "data_table",
            }
        ),
        encoding="utf-8",
    )
    (bad_dir / "cartridge.py").write_text(
        "import time\ndef build(ctx, params):\n    time.sleep(10)\n    return {'ok': True}\n",
        encoding="utf-8",
    )

    res = run_cartridge_in_subprocess(
        step_id="slow_1",
        cartridge_dir=bad_dir,
        params={},
        forge_dir=tmp_path / ".forge",
        python_executable=sys.executable,
        timeout_sec=0.4,
    )
    assert res.ok is False
    assert "TIMEOUT_EXCEEDED" in res.killed_reason


def test_wheel_sandbox_env_isolation(tmp_path: Path):
    script = tmp_path / "probe_wheel.py"
    script.write_text(
        "import json, os, sys\n"
        "data = json.loads(sys.stdin.read())\n"
        "print(json.dumps({\n"
        "  'omp': os.environ.get('OMP_NUM_THREADS'),\n"
        "  'openblas': os.environ.get('OPENBLAS_NUM_THREADS'),\n"
        "  'tmpdir': os.environ.get('TMPDIR'),\n"
        "  'echo': data.get('ping')\n"
        "}))\n",
        encoding="utf-8",
    )
    forge_dir = tmp_path / ".forge"
    res = run_in_wheel_sandbox(
        script,
        forge_dir=forge_dir,
        input_payload={"ping": "pong"},
        venv_python=sys.executable,
    )
    assert res.ok is True
    assert res.payload is not None
    assert res.payload["omp"] == "1"
    assert res.payload["openblas"] == "1"
    assert str(forge_dir / "tmp") == res.payload["tmpdir"]
    assert res.payload["echo"] == "pong"
