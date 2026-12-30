"""Live bpy==5.3.1 tests for Phase 3A Block 1 (material dedup) and Block 2 (raycast/internal QA)."""

from __future__ import annotations

from pathlib import Path

import bpy
import bmesh

from omniforge_core.compat.compat_53 import save_atomic_compressed_blend
from omniforge_core.kernel.asset_library import (
    kitbash_collection_from_library,
    mark_collection_as_asset,
)
from omniforge_core.kernel.materials import deduplicate_materials
from omniforge_core.kernel.playbooks import load_playbook
from omniforge_core.kernel.stage_gate import export_assembled_scene_glb
from omniforge_core.qa.checks import SpatialQAConfig, check_mesh_or_collection


def _make_principled_material(name: str, base_color: tuple[float, float, float, float], roughness: float = 0.45):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _make_box(
    name: str,
    collection,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.5),
    size: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mat=None,
):
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co.x = v.co.x * size[0] + center[0]
            v.co.y = v.co.y * size[1] + center[1]
            v.co.z = v.co.z * size[2] + center[2]
        bm.to_mesh(mesh)
    finally:
        bm.free()
    if mat is not None:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj["forge_role"] = "render_primary"
    collection.objects.link(obj)
    return obj


def test_material_dedup_across_3_collections_and_glb_roundtrip(tmp_path: Path):
    """3 collections sharing 2 identical materials + 1 same-base-name distinct-color material."""
    lib_blend = tmp_path / "shared_mats_lib.blend"

    # Build library .blend with 3 collections sharing Mat_WroughtIron & Mat_Stone,
    # plus a distinct-color Mat_Stone.001 (red) on Asset_C.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat_iron = _make_principled_material("Mat_WroughtIron", (0.08, 0.08, 0.09, 1.0), roughness=0.35)
    mat_stone = _make_principled_material("Mat_Stone", (0.62, 0.58, 0.52, 1.0), roughness=0.78)
    mat_stone_red = _make_principled_material("Mat_Stone.001", (0.78, 0.12, 0.10, 1.0), roughness=0.78)

    for col_name, x_off, extra_mat in (
        ("Asset_Lamp", 0.0, None),
        ("Asset_Bench", 2.0, None),
        ("Asset_Bollard", 4.0, mat_stone_red),
    ):
        col = bpy.data.collections.new(col_name)
        bpy.context.scene.collection.children.link(col)
        _make_box(f"{col_name}_iron", col, center=(x_off, 0.0, 0.5), size=(0.4, 0.4, 1.0), mat=mat_iron)
        _make_box(f"{col_name}_stone", col, center=(x_off, 0.6, 0.25), size=(0.4, 0.4, 0.5), mat=mat_stone)
        if extra_mat is not None:
            _make_box(f"{col_name}_accent", col, center=(x_off, -0.6, 0.25), size=(0.4, 0.4, 0.5), mat=extra_mat)
        mark_collection_as_asset(col)

    save_atomic_compressed_blend(lib_blend, bpy_mod=bpy)

    # Fresh target scene: import all 3 collections sequentially via kitbash_collection_from_library
    bpy.ops.wm.read_factory_settings(use_empty=True)
    target_col = bpy.data.collections.new("District_Props")
    bpy.context.scene.collection.children.link(target_col)

    kitbash_collection_from_library(lib_blend, "Asset_Lamp", target_col, location=(0.0, 0.0, 0.0), bpy_mod=bpy)
    kitbash_collection_from_library(lib_blend, "Asset_Bench", target_col, location=(3.0, 0.0, 0.0), bpy_mod=bpy)
    kitbash_collection_from_library(lib_blend, "Asset_Bollard", target_col, location=(6.0, 0.0, 0.0), bpy_mod=bpy)

    iron_mats = [m for m in bpy.data.materials if m.name.startswith("Mat_WroughtIron")]
    stone_mats = [m for m in bpy.data.materials if m.name.startswith("Mat_Stone")]

    assert [m.name for m in iron_mats] == ["Mat_WroughtIron"], f"Unexpected iron duplicates: {[m.name for m in iron_mats]}"
    # Mat_Stone (beige) + Mat_Stone.001 (red, distinct color) — zero duplicates of identical beige stone!
    assert len(stone_mats) == 2, f"Expected 2 distinct Mat_Stone variants, got {[m.name for m in stone_mats]}"

    stone_colors = {}
    for m in stone_mats:
        bsdf = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        stone_colors[m.name] = tuple(round(float(c), 2) for c in bsdf.inputs["Base Color"].default_value[:3])
    assert (0.62, 0.58, 0.52) in stone_colors.values()
    assert (0.78, 0.12, 0.10) in stone_colors.values()

    # Export to .glb and re-import into a clean scene
    glb_path = tmp_path / "district_props.glb"
    export_assembled_scene_glb(glb_path, bpy_mod=bpy)
    assert glb_path.is_file() and glb_path.stat().st_size > 0

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    deduplicate_materials(bpy_mod=bpy)

    reimp_iron = [m.name for m in bpy.data.materials if m.name.startswith("Mat_WroughtIron")]
    reimp_stone = [m.name for m in bpy.data.materials if m.name.startswith("Mat_Stone")]
    assert reimp_iron == ["Mat_WroughtIron"], f"GLB roundtrip created iron duplicates: {reimp_iron}"
    assert len(reimp_stone) == 2, f"GLB roundtrip lost or duplicated stone variants: {reimp_stone}"


def test_raycast_grounding_on_support_surface():
    """Sidewalk forge_support=True at z=0.15m: z=0.15m PASS, z=0.186m (+3.6cm) FAIL(floating)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.data.collections.new("Sidewalk_Scene")
    bpy.context.scene.collection.children.link(col)

    # Road ground plane at z=0.0
    road = _make_box("Road", col, center=(0.0, 0.0, -0.05), size=(12.0, 12.0, 0.1))
    road["forge_ground"] = True

    # Raised sidewalk slab with top at z=0.15m
    sidewalk = _make_box("Sidewalk", col, center=(0.0, 0.0, 0.075), size=(4.0, 4.0, 0.15))
    sidewalk["forge_support"] = True

    # Signpost resting cleanly on the sidewalk at min_z = 0.15m
    sign = _make_box("Signpost", col, center=(0.0, 0.0, 0.65), size=(0.2, 0.2, 1.0))

    # Wall-mounted lamp floating at z=2.2m must be exempt from grounding
    wall_lamp = _make_box("WallLamp", col, center=(1.0, 0.0, 2.2), size=(0.2, 0.2, 0.3))
    wall_lamp["forge_wall_mounted"] = True

    # Object outside sidewalk resting on road at z=0.0m
    road_cone = _make_box("RoadCone", col, center=(4.0, 0.0, 0.25), size=(0.3, 0.3, 0.5))
    assert road_cone is not None

    bpy.context.view_layer.update()
    cfg = SpatialQAConfig(check_grounding=True, ground_z=0.0, ground_tolerance=0.02, max_penetration=0.05)

    res_pass = check_mesh_or_collection(col, socket="collection", spatial_qa=cfg)
    assert res_pass.passed, f"Expected PASS when signpost sits on z=0.15m sidewalk: {res_pass.errors}"

    # Lift signpost by +3.6cm to min_z = 0.186m (above 0.15 + 0.02 = 0.17m)
    sign.location.z = 0.036
    bpy.context.view_layer.update()

    res_fail = check_mesh_or_collection(col, socket="collection", spatial_qa=cfg)
    assert not res_fail.passed, "Expected FAIL when signpost floats 3.6cm above z=0.15m sidewalk"
    floating_defects = [d for d in res_fail.metrics["defects"] if d["code"] == "floating"]
    assert len(floating_defects) == 1
    assert floating_defects[0]["object"] == "Signpost"
    assert abs(floating_defects[0]["support_z"] - 0.15) < 1e-4


def test_recursive_internal_overlap_in_collection_instance():
    """Asset_Table Collection Instance: 3cm internal clipping -> FAIL, separated or joint -> PASS."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Create asset collection Asset_Table (not linked directly to scene, instanced via EMPTY)
    asset_col = bpy.data.collections.new("Asset_Table")
    tabletop = _make_box("TableTop", asset_col, center=(0.0, 0.0, 0.72), size=(1.4, 0.8, 0.06))
    tabletop["forge_support"] = True

    # Two props on the table overlapping by 3cm in X (x in [-0.20, 0.03] and [0.00, 0.25])
    vase = _make_box("Vase", asset_col, center=(-0.085, 0.0, 0.85), size=(0.23, 0.20, 0.20))
    tray = _make_box("Tray", asset_col, center=(0.125, 0.0, 0.80), size=(0.25, 0.20, 0.10))

    scene_col = bpy.data.collections.new("LivingRoom")
    bpy.context.scene.collection.children.link(scene_col)

    inst = bpy.data.objects.new("Table_Inst_01", None)
    inst.instance_type = "COLLECTION"
    inst.instance_collection = asset_col
    inst.location = (1.5, -0.5, 0.0)
    inst["forge_role"] = "render_primary"
    scene_col.objects.link(inst)
    bpy.context.view_layer.update()

    cfg = SpatialQAConfig(check_overlap=True, check_internal_overlap=True, overlap_epsilon=0.015)

    # 1. Overlapping by 3cm -> FAIL with internal_clipping
    res_clip = check_mesh_or_collection(scene_col, socket="collection", spatial_qa=cfg)
    assert not res_clip.passed, "Expected internal_clipping failure for 3cm overlap inside Asset_Table"
    internal_defects = [d for d in res_clip.metrics["defects"] if d["code"] == "internal_clipping"]
    assert len(internal_defects) == 1
    assert set(internal_defects[0]["objects"]) == {"Vase", "Tray"}
    assert internal_defects[0]["overlap_m"][0] >= 0.029

    # 2. Separate tray away -> PASS
    tray.location.x = 0.20
    bpy.context.view_layer.update()
    res_sep = check_mesh_or_collection(scene_col, socket="collection", spatial_qa=cfg)
    assert res_sep.passed, f"Expected PASS after separating props: {res_sep.errors}"

    # 3. Move back to overlapping, mark Vase as forge_structural_joint=True -> PASS
    tray.location.x = 0.0
    vase["forge_structural_joint"] = True
    bpy.context.view_layer.update()
    res_joint = check_mesh_or_collection(scene_col, socket="collection", spatial_qa=cfg)
    assert res_joint.passed, f"Expected PASS when marked forge_structural_joint=True: {res_joint.errors}"


def test_environment_modular_playbook_tightened_thresholds():
    """Verify environment_modular.json enforces overlap_epsilon=0.015 and ground_tolerance=0.05."""
    pb = load_playbook(Path("playbooks/environment_modular.json"))
    for stage in ("BLOCKOUT", "ASSEMBLY_DETAILING", "LOOKDEV_LIGHTING"):
        sqa = pb.policy_for(stage).spatial_qa
        assert sqa is not None
        assert sqa.overlap_epsilon == 0.015
        assert sqa.ground_tolerance == 0.05
