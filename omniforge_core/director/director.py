"""Phase 4B hierarchical SceneDirector orchestrator: Blueprint -> Greybox -> BOM Factory -> Assembly -> Final Lookdev."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..assets.normalizer import normalize_and_pack_asset_blend
from ..compat.compat_53 import purge_orphans, save_atomic_compressed_blend
from ..kernel.asset_library import kitbash_collection_from_library
from ..kernel.materials import deduplicate_materials
from ..kernel.contracts import load_cartridge_contract
from ..kernel.playbooks import STAGE_ORDER, build_default_playbook, load_all_playbooks
from ..kernel.runner import ForgeRunner, StepSpec
from ..kernel.stage_gate import StageGateMachine, export_assembled_scene_glb
from ..qa.checks import SpatialQAConfig, check_mesh_or_collection
from ..qa.contact_sheet import build_ab_comparison_sheet, build_contact_sheet
from ..qa.render_inspect import FinalRenderProfile, apply_final_render_profile, render_inspect
from ..qa.vlm_critic import FileBackedVLMCritic, VLMCriticFn
from .blueprint import (
    BOMAssetSpec,
    CameraSpec,
    PlacementSpec,
    SceneBlueprint,
    index_bom_tree,
    iter_bom_post_order,
    load_blueprint,
    save_blueprint,
    validate_blueprint,
)

MACRO_PHASES = ("BLUEPRINT", "GREYBOX", "BOM_FACTORY", "ASSEMBLY", "FINAL_LOOKDEV")

_TIER_COLORS: dict[str, tuple[float, float, float, float]] = {
    "hero": (0.90, 0.48, 0.14, 1.0),
    "midground": (0.24, 0.56, 0.88, 1.0),
    "background": (0.55, 0.58, 0.62, 1.0),
}


class DirectorGateError(RuntimeError):
    """Raised when a SceneDirector macro-phase precondition or BOM gate is violated."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(dict(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def _look_at(cam_obj, target_xyz: tuple[float, float, float]) -> None:
    from mathutils import Vector  # type: ignore

    direction = Vector(target_xyz) - cam_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def _create_ground_plane(bpy_mod, bounds_xy: tuple[float, float], name: str = "DirectorGround"):
    import bmesh  # type: ignore

    w, d = float(bounds_xy[0]), float(bounds_xy[1])
    mesh = bpy_mod.data.meshes.new(f"{name}Mesh")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
    for v in bm.verts:
        v.co.x *= w
        v.co.y *= d
        v.co.z = 0.0
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy_mod.data.objects.new(name, mesh)
    obj["forge_ground"] = True
    obj["forge_role"] = "render_primary"
    obj.color = (0.34, 0.36, 0.33, 1.0)
    mat = bpy_mod.data.materials.new(name="DirectorGroundMat")
    mat.diffuse_color = (0.34, 0.36, 0.33, 1.0)
    nt = mat.node_tree
    if nt is not None:
        bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.34, 0.36, 0.33, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.88
    obj.data.materials.append(mat)
    bpy_mod.context.scene.collection.objects.link(obj)
    return obj


def _create_cameras_from_specs(bpy_mod, cameras: Sequence[CameraSpec], target_collection=None) -> list[Any]:
    created = []
    dest_col = target_collection if target_collection is not None else bpy_mod.context.scene.collection
    for spec in cameras:
        cam_data = bpy_mod.data.cameras.new(spec.name)
        cam_data.lens = float(spec.lens_mm)
        cam_data.clip_end = 2000.0
        cam_obj = bpy_mod.data.objects.new(spec.name, cam_data)
        cam_obj.location = tuple(float(c) for c in spec.location)
        _look_at(cam_obj, tuple(float(c) for c in spec.target))
        cam_obj["is_hero_camera"] = bool(spec.is_hero)
        dest_col.objects.link(cam_obj)
        created.append(cam_obj)
    return created


def _ensure_fallback_sun(bpy_mod) -> None:
    scene = bpy_mod.context.scene
    has_light = any(obj.type == "LIGHT" and not bool(getattr(obj, "hide_render", False)) for obj in scene.objects)
    if has_light:
        return
    light_data = bpy_mod.data.lights.new("DirectorSunKey", type="SUN")
    light_data.energy = 3.2
    light_obj = bpy_mod.data.objects.new("DirectorSunKey", light_data)
    light_obj.rotation_euler = (math.radians(50.0), math.radians(15.0), math.radians(38.0))
    scene.collection.objects.link(light_obj)


def _render_cameras(
    bpy_mod,
    cameras: Sequence[Any],
    out_dir: Path,
    *,
    engine: str = "BLENDER_WORKBENCH",
    resolution: tuple[int, int] = (384, 384),
    samples: int = 16,
    prefix: str = "cam",
    preserve_scene_settings: bool = False,
) -> list[Path]:
    scene = bpy_mod.context.scene
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_cam = scene.camera
    prev_engine = scene.render.engine
    prev_res = (scene.render.resolution_x, scene.render.resolution_y)
    prev_filepath = scene.render.filepath
    rendered: list[Path] = []
    try:
        if not preserve_scene_settings:
            scene.render.engine = engine
            scene.render.resolution_x = int(resolution[0])
            scene.render.resolution_y = int(resolution[1])
            scene.render.resolution_percentage = 100
            if engine == "CYCLES" and hasattr(scene, "cycles"):
                scene.cycles.device = "CPU"
                scene.cycles.samples = int(samples)
        for cam_obj in cameras:
            scene.camera = cam_obj
            safe_name = "".join(c if c.isalnum() or c == "_" else "_" for c in cam_obj.name)
            img_path = out_dir / f"{prefix}_{safe_name}.png"
            scene.render.filepath = str(img_path)
            bpy_mod.ops.render.render(write_still=True)
            rendered.append(img_path)
    finally:
        scene.camera = prev_cam
        if not preserve_scene_settings:
            scene.render.engine = prev_engine
            scene.render.resolution_x, scene.render.resolution_y = prev_res
        scene.render.filepath = prev_filepath
    return rendered


def _inject_object_info_variation(bpy_mod) -> int:
    """Non-destructively splice ShaderNodeObjectInfo -> HueSaturation into Principled BSDF Base Color."""
    modified = 0
    for mat in list(bpy_mod.data.materials):
        if mat.name == "DirectorGroundMat":
            continue
        if bool(mat.get("omniforge_variation_injected", False)):
            continue
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is None:
            continue
        base_inp = bsdf.inputs.get("Base Color")
        if base_inp is None:
            continue

        obj_info = nt.nodes.new("ShaderNodeObjectInfo")
        obj_info.name = "__omniforge_var_obj_info"

        hue_map = nt.nodes.new("ShaderNodeMapRange")
        hue_map.name = "__omniforge_var_hue_map"
        hue_map.inputs["From Min"].default_value = 0.0
        hue_map.inputs["From Max"].default_value = 1.0
        hue_map.inputs["To Min"].default_value = 0.485
        hue_map.inputs["To Max"].default_value = 0.515
        nt.links.new(obj_info.outputs["Random"], hue_map.inputs["Value"])

        val_map = nt.nodes.new("ShaderNodeMapRange")
        val_map.name = "__omniforge_var_val_map"
        val_map.inputs["From Min"].default_value = 0.0
        val_map.inputs["From Max"].default_value = 1.0
        val_map.inputs["To Min"].default_value = 0.93
        val_map.inputs["To Max"].default_value = 1.07
        nt.links.new(obj_info.outputs["Random"], val_map.inputs["Value"])

        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.name = "__omniforge_var_hsv"
        hsv.inputs["Saturation"].default_value = 1.0
        nt.links.new(hue_map.outputs["Result"], hsv.inputs["Hue"])
        nt.links.new(val_map.outputs["Result"], hsv.inputs["Value"])

        if base_inp.is_linked:
            orig_sock = base_inp.links[0].from_socket
            nt.links.remove(base_inp.links[0])
            nt.links.new(orig_sock, hsv.inputs["Color"])
        else:
            hsv.inputs["Color"].default_value = tuple(base_inp.default_value)

        nt.links.new(hsv.outputs["Color"], base_inp)
        mat["omniforge_variation_injected"] = True
        modified += 1
    return modified


def _count_duplicate_material_suffixes(bpy_mod) -> list[str]:
    import re

    pat = re.compile(r"\.\d{3}$")
    return [m.name for m in bpy_mod.data.materials if pat.search(m.name)]


def compose_child_bom_instances(
    parent_collection,
    child_registry_entries: Mapping[str, Mapping[str, Any]],
    child_placements: Sequence[PlacementSpec],
    *,
    bpy_mod=None,
) -> list[Any]:
    """Instantiate verified child BOM .blend collections in local coordinates inside parent_collection."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    created: list[Any] = []
    for p in child_placements:
        entry = child_registry_entries.get(p.archetype_id)
        if not entry or entry.get("status") != "PASSED":
            raise DirectorGateError(
                f"Cannot compose child placement {p.instance_id!r}: child archetype {p.archetype_id!r} is not PASSED."
            )
        objs = kitbash_collection_from_library(
            library_blend=entry["blend_path"],
            asset_collection_name=entry["collection_name"],
            target_collection=parent_collection,
            location=p.location,
            rotation_z_rad=math.radians(float(p.rotation_z_deg)),
            scale=1.0,
            instance_name=p.instance_id,
            realize=False,
            bpy_mod=bpy_mod,
        )
        for inst_obj in objs:
            inst_obj.scale = (float(p.scale[0]), float(p.scale[1]), float(p.scale[2]))
            inst_obj["bom_archetype_id"] = p.archetype_id
            if p.ground_support:
                inst_obj["forge_support"] = True
            created.append(inst_obj)

    deduplicate_materials(bpy_mod=bpy_mod)
    return created


def _count_evaluated_polygons(bpy_mod) -> int:
    """Count total evaluated polygons across all renderable scene meshes including collection instances."""
    if getattr(bpy_mod.context, "view_layer", None) is not None:
        bpy_mod.context.view_layer.update()
    depsgraph = bpy_mod.context.evaluated_depsgraph_get()
    total_polys = 0
    for inst in depsgraph.object_instances:
        eval_obj = getattr(inst, "object", None)
        if eval_obj is None or eval_obj.type != "MESH":
            continue
        if eval_obj.get("forge_role", "render_primary") in ("collision_proxy", "helper"):
            continue
        mesh = eval_obj.to_mesh()
        if mesh is not None:
            try:
                total_polys += len(mesh.polygons)
            finally:
                eval_obj.to_mesh_clear()
    return int(total_polys)


class SceneDirector:
    """Hierarchical macro-orchestrator managing Blueprint -> Greybox -> BOM Factory -> Assembly -> Final Lookdev."""

    def __init__(
        self,
        workspace_dir: str | Path,
        repo_root: str | Path | None = None,
        *,
        resume: bool = True,
    ):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
        self.director_dir = self.workspace_dir / "director"
        self.director_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.director_dir / "director_state.json"
        self.blueprint_path = self.director_dir / "scene_blueprint.json"
        self.bom_registry_path = self.director_dir / "bom_registry.json"
        self.vlm_history_ledger_path = self.director_dir / ".vlm_verdict_history.jsonl"

        self.phase_statuses: dict[str, str] = {p: "PENDING" for p in MACRO_PHASES}
        self.phase_notes: dict[str, str] = {}
        self.bom_registry: dict[str, dict[str, Any]] = {}
        self.blueprint: SceneBlueprint | None = None

        if resume and self.state_path.is_file():
            self._load_state()
        else:
            self._persist_state()
            self._persist_bom_registry()

    def _load_state(self) -> None:
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        saved = raw.get("phase_statuses", {})
        if isinstance(saved, dict):
            for p in MACRO_PHASES:
                if p in saved:
                    self.phase_statuses[p] = str(saved[p])
        notes = raw.get("phase_notes", {})
        if isinstance(notes, dict):
            self.phase_notes = {str(k): str(v) for k, v in notes.items()}
        if self.blueprint_path.is_file():
            self.blueprint = load_blueprint(self.blueprint_path)
        if self.bom_registry_path.is_file():
            self.bom_registry = json.loads(self.bom_registry_path.read_text(encoding="utf-8"))

    def _persist_state(self) -> Path:
        return _atomic_write_json(
            self.state_path,
            {
                "schema_version": "1.0",
                "workspace_dir": str(self.workspace_dir),
                "phase_order": list(MACRO_PHASES),
                "phase_statuses": dict(self.phase_statuses),
                "phase_notes": dict(self.phase_notes),
                "updated_at": time.time(),
            },
        )

    def _persist_bom_registry(self) -> Path:
        return _atomic_write_json(self.bom_registry_path, self.bom_registry)

    def _require_phase_passed(self, phase: str, target_action: str) -> None:
        status = self.phase_statuses.get(phase, "PENDING")
        if status != "PASSED":
            raise DirectorGateError(
                f"Cannot execute {target_action!r}: prerequisite phase {phase!r} is {status!r} (must be 'PASSED')."
            )

    def _ensure_blueprint_loaded(self) -> SceneBlueprint:
        if self.blueprint is None:
            if not self.blueprint_path.is_file():
                raise DirectorGateError("SceneBlueprint has not been registered yet.")
            self.blueprint = load_blueprint(self.blueprint_path)
        return self.blueprint

    def make_file_vlm_critic(
        self,
        verdict_path_or_dir: str | Path | None = None,
        *,
        require_image_sha256: bool = True,
    ) -> FileBackedVLMCritic:
        target = Path(verdict_path_or_dir).resolve() if verdict_path_or_dir is not None else (self.director_dir / "vlm_verdicts")
        return FileBackedVLMCritic(
            target,
            require_image_sha256=require_image_sha256,
            history_ledger_path=self.vlm_history_ledger_path,
        )

    def get_bom_build_order(self) -> list[str]:
        """Return deterministic bottom-up (post-order) archetype_id build order across the BOM tree."""
        bp = self._ensure_blueprint_loaded()
        return [spec.archetype_id for spec in iter_bom_post_order(bp.bom)]

    def status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "workspace_dir": str(self.workspace_dir),
            "phase_statuses": dict(self.phase_statuses),
            "bom_registry_count": len(self.bom_registry),
            "bom_passed": sorted(k for k, v in self.bom_registry.items() if v.get("status") == "PASSED"),
            "blueprint_path": str(self.blueprint_path) if self.blueprint_path.is_file() else None,
            "greybox_blend": str(self.director_dir / "greybox.blend")
            if (self.director_dir / "greybox.blend").is_file()
            else None,
            "assembled_blend": str(self.director_dir / "assembled.blend")
            if (self.director_dir / "assembled.blend").is_file()
            else None,
            "final_blend": str(self.director_dir / "exports" / "final.blend")
            if (self.director_dir / "exports" / "final.blend").is_file()
            else None,
            "final_glb": str(self.director_dir / "exports" / "final.glb")
            if (self.director_dir / "exports" / "final.glb").is_file()
            else None,
        }

    # --- Phase 1: BLUEPRINT ---
    def register_blueprint(self, blueprint: SceneBlueprint) -> dict[str, Any]:
        validate_blueprint(blueprint)

        ref_hashes = dict(blueprint.style_bible.reference_sha256)
        for img_str in blueprint.style_bible.concept_images:
            img_path = Path(img_str)
            if not img_path.is_absolute():
                img_path = (self.workspace_dir / img_str).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"StyleBible concept image not found: {img_str!r} (resolved: {img_path})"
                )
            ref_hashes[str(img_str)] = _sha256_file(img_path)

        updated_sb = replace(blueprint.style_bible, reference_sha256=ref_hashes)
        updated_bp = replace(blueprint, style_bible=updated_sb)
        save_blueprint(updated_bp, self.blueprint_path)
        self.blueprint = updated_bp
        self.phase_statuses["BLUEPRINT"] = "PASSED"
        self.phase_notes["BLUEPRINT"] = (
            f"project={updated_bp.project_id}, bom={len(updated_bp.bom)}, placements={len(updated_bp.placements)}"
        )
        # Cascade invalidation: reset all downstream phases and clear stale BOM/export state
        for downstream_phase in ("GREYBOX", "BOM_FACTORY", "ASSEMBLY", "FINAL_LOOKDEV"):
            self.phase_statuses[downstream_phase] = "PENDING"
            self.phase_notes.pop(downstream_phase, None)
        self.bom_registry = {}
        self._persist_bom_registry()
        for stale_artifact in (
            self.director_dir / "greybox.blend",
            self.director_dir / "assembled.blend",
            self.director_dir / "exports" / "final.blend",
            self.director_dir / "exports" / "final.glb",
            self.director_dir / "exports" / "sha256_manifest.json",
        ):
            stale_artifact.unlink(missing_ok=True)
        self._persist_state()
        return {
            "ok": True,
            "phase": "BLUEPRINT",
            "status": "PASSED",
            "blueprint_path": str(self.blueprint_path),
            "reference_sha256": ref_hashes,
        }

    # --- Phase 2: GREYBOX ---
    def build_greybox(
        self,
        *,
        vlm_critic: VLMCriticFn | None = None,
        render_engine: str = "BLENDER_WORKBENCH",
        resolution: tuple[int, int] = (384, 384),
        samples: int = 16,
        bpy_mod=None,
    ) -> dict[str, Any]:
        self._require_phase_passed("BLUEPRINT", "build_greybox")
        bp = self._ensure_blueprint_loaded()
        if vlm_critic is None:
            raise DirectorGateError("build_greybox requires a vlm_critic callable for GREYBOX approval.")

        if bpy_mod is None:
            import bpy as bpy_mod  # type: ignore
        import bmesh  # type: ignore

        bpy_mod.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy_mod.context.scene
        _create_ground_plane(bpy_mod, bp.bounds_xy, name="GreyboxGround")

        greybox_col = bpy_mod.data.collections.new("director::greybox")
        scene.collection.children.link(greybox_col)

        bom_by_id: dict[str, BOMAssetSpec] = index_bom_tree(bp.bom)
        tier_mats: dict[str, Any] = {}
        for tier_name, color in _TIER_COLORS.items():
            mat = bpy_mod.data.materials.new(name=f"GreyboxTier_{tier_name}")
            mat.diffuse_color = color
            nt = mat.node_tree
            if nt is not None:
                bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
                if bsdf is not None:
                    bsdf.inputs["Base Color"].default_value = color
                    bsdf.inputs["Roughness"].default_value = 0.72
            tier_mats[tier_name] = mat

        for p in bp.placements:
            spec = bom_by_id[p.archetype_id]
            w, d, h = (
                float(spec.target_size_xyz[0]),
                float(spec.target_size_xyz[1]),
                float(spec.target_size_xyz[2]),
            )
            mesh = bpy_mod.data.meshes.new(f"Greybox_{p.instance_id}_Mesh")
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                v.co.x *= w
                v.co.y *= d
                v.co.z = (v.co.z + 0.5) * h  # bottom strictly at local z=0
            bm.to_mesh(mesh)
            bm.free()

            obj = bpy_mod.data.objects.new(f"GB_{p.instance_id}_{p.archetype_id}", mesh)
            obj.location = (float(p.location[0]), float(p.location[1]), float(p.location[2]))
            obj.rotation_euler = (0.0, 0.0, math.radians(float(p.rotation_z_deg)))
            obj.scale = (float(p.scale[0]), float(p.scale[1]), float(p.scale[2]))
            obj.color = _TIER_COLORS[spec.tier]
            obj["forge_role"] = "render_primary"
            obj["bom_archetype_id"] = spec.archetype_id
            obj["bom_tier"] = spec.tier
            obj.data.materials.append(tier_mats[spec.tier])
            greybox_col.objects.link(obj)

        cameras = _create_cameras_from_specs(bpy_mod, bp.cameras)
        _ensure_fallback_sun(bpy_mod)
        if getattr(bpy_mod.context, "view_layer", None) is not None:
            bpy_mod.context.view_layer.update()

        render_dir = self.director_dir / "renders" / "greybox"
        render_dir.mkdir(parents=True, exist_ok=True)
        top_res = render_inspect(
            render_dir,
            mode="top_down",
            engine=render_engine,
            resolution=resolution,
            samples=samples,
            bpy_mod=bpy_mod,
        )
        hero_cams = [c for c in cameras if bool(c.get("is_hero_camera", True))] or cameras
        hero_imgs = _render_cameras(
            bpy_mod,
            hero_cams,
            render_dir,
            engine=render_engine,
            resolution=resolution,
            samples=samples,
            prefix="greybox",
        )
        all_imgs = list(top_res.image_paths) + hero_imgs
        sheet_path = build_contact_sheet(
            all_imgs,
            render_dir / "greybox_sheet.png",
            cols=min(2, len(all_imgs)),
            bpy_mod=bpy_mod,
        )

        verdict = vlm_critic("greybox_gate", [sheet_path], f"Greybox layout check for {bp.project_id}: {bp.description}")
        greybox_blend = save_atomic_compressed_blend(self.director_dir / "greybox.blend", bpy_mod=bpy_mod)

        if bool(verdict.passed):
            self.phase_statuses["GREYBOX"] = "PASSED"
            self.phase_notes["GREYBOX"] = verdict.summary
        else:
            self.phase_statuses["GREYBOX"] = "FAILED"
            self.phase_notes["GREYBOX"] = f"Rejected: {verdict.summary}"
        self._persist_state()

        return {
            "ok": bool(verdict.passed),
            "phase": "GREYBOX",
            "status": self.phase_statuses["GREYBOX"],
            "greybox_blend": str(greybox_blend),
            "sheet_path": str(sheet_path),
            "image_paths": [str(p) for p in all_imgs],
            "verdict_passed": bool(verdict.passed),
            "verdict_summary": verdict.summary,
        }

    # --- Phase 3: BOM_FACTORY ---
    def build_bom_asset(
        self,
        archetype_id: str,
        stage_steps_by_stage: Mapping[str, Sequence[StepSpec]],
        *,
        run_clay_inspect: bool = True,
        auto_compose_children: bool = True,
        check_child_overlap: bool = True,
        vlm_critic: VLMCriticFn | None = None,
        render_engine: str = "BLENDER_WORKBENCH",
        resolution: tuple[int, int] = (256, 256),
        samples: int = 16,
        size_tolerance_ratio: float = 0.35,
        strict_size_check: bool = True,
        python_executable: str | None = None,
        bpy_mod=None,
    ) -> dict[str, Any]:
        self._require_phase_passed("GREYBOX", f"build_bom_asset({archetype_id})")
        bp = self._ensure_blueprint_loaded()

        bom_map = index_bom_tree(bp.bom)
        if archetype_id not in bom_map:
            raise KeyError(f"Unknown archetype_id {archetype_id!r}; known={sorted(bom_map)}")
        bom_item = bom_map[archetype_id]

        # Hard bottom-up Sub-BOM gate: every direct and transitive child must be PASSED with verified SHA-256
        descendants = iter_bom_post_order(bom_item.children)
        child_assets: dict[str, str] = {}
        child_registry_entries: dict[str, dict[str, Any]] = {}
        for child_spec in descendants:
            cid = child_spec.archetype_id
            entry = self.bom_registry.get(cid)
            if not entry or entry.get("status") != "PASSED":
                raise DirectorGateError(
                    f"Cannot build parent BOM archetype {archetype_id!r}: child archetype {cid!r} is not PASSED in bom_registry.json."
                )
            bpath = Path(entry["blend_path"])
            if not bpath.is_file():
                raise DirectorGateError(
                    f"Cannot build parent BOM archetype {archetype_id!r}: child .blend missing for {cid!r}: {bpath}"
                )
            actual_sha = _sha256_file(bpath)
            if actual_sha != entry.get("sha256"):
                raise DirectorGateError(
                    f"Cannot build parent BOM archetype {archetype_id!r}: SHA-256 mismatch for child {cid!r} "
                    f"(expected {entry.get('sha256')}, got {actual_sha})."
                )
            child_assets[cid] = str(bpath)
            child_registry_entries[cid] = entry

        if bpy_mod is None:
            import bpy as bpy_mod  # type: ignore

        sub_ws = self.director_dir / "assets" / archetype_id
        sub_forge = sub_ws / ".forge"
        sub_forge.mkdir(parents=True, exist_ok=True)

        bpy_mod.ops.wm.read_factory_settings(use_empty=True)
        playbooks_map = load_all_playbooks(self.repo_root / "playbooks")
        playbook = playbooks_map.get(bom_item.playbook_id) or build_default_playbook()
        runner = ForgeRunner(
            forge_dir=sub_forge,
            python_executable=python_executable or sys.executable,
            max_attempts=2,
        )
        machine = StageGateMachine(sub_forge, playbook=playbook)

        serialized_child_placements = [p.to_dict() for p in bom_item.child_placements]
        stage_summaries: list[dict[str, Any]] = []
        for stage_name in STAGE_ORDER:
            raw_steps = list(stage_steps_by_stage.get(stage_name, ()))
            if not raw_steps:
                continue
            steps: list[StepSpec] = []
            for st in raw_steps:
                if child_assets or serialized_child_placements:
                    contract = load_cartridge_contract(st.cartridge_dir)
                    merged_params = dict(st.params)
                    if "child_assets" in contract.inputs and "child_assets" not in merged_params:
                        merged_params["child_assets"] = dict(child_assets)
                    if "child_placements" in contract.inputs and "child_placements" not in merged_params:
                        merged_params["child_placements"] = list(serialized_child_placements)
                    steps.append(replace(st, params=merged_params))
                else:
                    steps.append(st)
            rec = machine.run_stage(
                stage_name,
                steps,
                runner=runner,
                bpy_mod=bpy_mod,
                render_engine=render_engine,
                render_resolution=resolution,
                render_samples=samples,
                vlm_critic=vlm_critic if stage_name in ("PROPORTION_SILHOUETTE", "LOOKDEV_LIGHTING") else None,
            )
            reason_str = "; ".join(rec.gate_errors) if rec.gate_errors else ""
            stage_summaries.append(
                {
                    "stage": stage_name,
                    "passed": bool(rec.ok),
                    "reason": reason_str,
                }
            )
            if not rec.ok:
                self.bom_registry[archetype_id] = {
                    "archetype_id": archetype_id,
                    "status": "FAILED",
                    "reason": f"Stage {stage_name} failed: {reason_str}",
                    "sub_workspace": str(sub_ws),
                }
                self._persist_bom_registry()
                return {
                    "ok": False,
                    "archetype_id": archetype_id,
                    "status": "FAILED",
                    "failed_stage": stage_name,
                    "reason": reason_str,
                    "stages": stage_summaries,
                }

        # Auto-compose verified child BOM instances into parent scene if child_placements are declared
        composed_child_instances: list[str] = []
        if auto_compose_children and bom_item.child_placements:
            sub_col = bpy_mod.data.collections.new(f"director::sub_bom::{archetype_id}")
            bpy_mod.context.scene.collection.children.link(sub_col)
            composed_objs = compose_child_bom_instances(
                sub_col,
                child_registry_entries,
                bom_item.child_placements,
                bpy_mod=bpy_mod,
            )
            composed_child_instances = [o.name for o in composed_objs]
            if getattr(bpy_mod.context, "view_layer", None) is not None:
                bpy_mod.context.view_layer.update()

            if check_child_overlap and composed_child_instances:
                child_sqa = SpatialQAConfig(
                    check_overlap=True,
                    check_internal_overlap=True,
                    check_grounding=False,
                    check_materials=False,
                    overlap_epsilon=0.015,
                )
                child_qa = check_mesh_or_collection(
                    bpy_mod.context.scene.collection,
                    socket="collection",
                    spatial_qa=child_sqa,
                )
                if not child_qa.passed:
                    reason = (
                        f"Child Sub-BOM spatial QA failed for {archetype_id}: "
                        + "; ".join(child_qa.errors)
                    )
                    self.bom_registry[archetype_id] = {
                        "archetype_id": archetype_id,
                        "status": "FAILED",
                        "reason": reason,
                        "errors": list(child_qa.errors),
                        "sub_workspace": str(sub_ws),
                    }
                    self._persist_bom_registry()
                    return {
                        "ok": False,
                        "archetype_id": archetype_id,
                        "status": "FAILED",
                        "reason": reason,
                        "errors": list(child_qa.errors),
                        "composed_child_instances": composed_child_instances,
                    }

        # Evaluated polygon count gate (includes collection instances via depsgraph)
        poly_count = _count_evaluated_polygons(bpy_mod)
        if bom_item.min_poly_count > 0 and poly_count < bom_item.min_poly_count:
            reason = (
                f"Poly count gate failed for {archetype_id}: evaluated polygons={poly_count} "
                f"< min_poly_count={bom_item.min_poly_count}"
            )
            self.bom_registry[archetype_id] = {
                "archetype_id": archetype_id,
                "status": "FAILED",
                "reason": reason,
                "poly_count": poly_count,
                "min_poly_count": bom_item.min_poly_count,
                "sub_workspace": str(sub_ws),
            }
            self._persist_bom_registry()
            return {
                "ok": False,
                "archetype_id": archetype_id,
                "status": "FAILED",
                "reason": reason,
                "poly_count": poly_count,
                "min_poly_count": bom_item.min_poly_count,
            }

        # Optional Macro Crops inspection (mandatory when require_macro_inspect=True)
        macro_images: list[str] = []
        macro_sheet_path: str | None = None
        macro_sheet_file: Path | None = None
        if bom_item.require_macro_inspect:
            macro_res = render_inspect(
                sub_ws / "renders" / "macro",
                mode="macro_crops",
                engine=render_engine,
                resolution=resolution,
                samples=samples,
                save_contact_sheet=True,
                bpy_mod=bpy_mod,
            )
            macro_images = [str(p) for p in macro_res.image_paths]
            if macro_res.contact_sheet_path is not None:
                macro_sheet_file = macro_res.contact_sheet_path
                macro_sheet_path = str(macro_res.contact_sheet_path)

        # Optional Clay 4-view inspection (+ Reference|Clay A/B sheet when reference_image exists)
        clay_images: list[str] = []
        ab_sheet_path: str | None = None
        critic_checked = False
        if run_clay_inspect:
            clay_res = render_inspect(
                sub_ws / "renders" / "clay",
                mode="clay_4view",
                engine=render_engine,
                resolution=resolution,
                samples=samples,
                save_contact_sheet=True,
                bpy_mod=bpy_mod,
            )
            clay_images = [str(p) for p in clay_res.image_paths]
            if bom_item.reference_image:
                ref_p = Path(bom_item.reference_image)
                if not ref_p.is_absolute():
                    ref_p = (self.workspace_dir / bom_item.reference_image).resolve()
                if ref_p.is_file() and clay_res.contact_sheet_path is not None:
                    ab_out = build_ab_comparison_sheet(
                        ref_p,
                        clay_res.contact_sheet_path,
                        sub_ws / "renders" / "clay" / f"{archetype_id}_ref_vs_clay.png",
                    )
                    ab_sheet_path = str(ab_out)
                    if vlm_critic is not None:
                        critic_checked = True
                        critic_imgs = [ab_out]
                        if macro_sheet_file is not None:
                            critic_imgs.append(macro_sheet_file)
                        verdict = vlm_critic(
                            f"bom_clay_{archetype_id}",
                            critic_imgs,
                            f"Compare reference image vs clay/macro render for BOM archetype {archetype_id}",
                        )
                        if not verdict.passed:
                            self.bom_registry[archetype_id] = {
                                "archetype_id": archetype_id,
                                "status": "FAILED",
                                "reason": f"Clay VLM critic failed: {verdict.summary}",
                                "sub_workspace": str(sub_ws),
                                "ab_sheet_path": ab_sheet_path,
                                "macro_sheet_path": macro_sheet_path,
                            }
                            self._persist_bom_registry()
                            return {
                                "ok": False,
                                "archetype_id": archetype_id,
                                "status": "FAILED",
                                "reason": verdict.summary,
                                "ab_sheet_path": ab_sheet_path,
                                "macro_sheet_path": macro_sheet_path,
                            }

        if bom_item.require_macro_inspect and not critic_checked and vlm_critic is not None:
            macro_critic_imgs = [macro_sheet_file] if macro_sheet_file is not None else [Path(p) for p in macro_images]
            if macro_critic_imgs:
                verdict = vlm_critic(
                    f"bom_macro_{archetype_id}",
                    macro_critic_imgs,
                    f"Inspect macro detail crops for BOM archetype {archetype_id}",
                )
                if not verdict.passed:
                    self.bom_registry[archetype_id] = {
                        "archetype_id": archetype_id,
                        "status": "FAILED",
                        "reason": f"Macro VLM critic failed: {verdict.summary}",
                        "sub_workspace": str(sub_ws),
                        "macro_sheet_path": macro_sheet_path,
                    }
                    self._persist_bom_registry()
                    return {
                        "ok": False,
                        "archetype_id": archetype_id,
                        "status": "FAILED",
                        "reason": verdict.summary,
                        "macro_sheet_path": macro_sheet_path,
                    }

        # Save raw built asset, then normalize & pack cleanly into asset::<archetype_id>
        raw_blend = save_atomic_compressed_blend(sub_ws / "raw_asset.blend", bpy_mod=bpy_mod)
        norm_blend_path = sub_ws / f"{archetype_id}_normalized.blend"
        norm_info = normalize_and_pack_asset_blend(
            raw_blend,
            norm_blend_path,
            asset_name=archetype_id,
            target_height_m=None,
            description=bom_item.notes or bom_item.name,
            tags=("omniforge", "bom", bom_item.tier),
            bpy_mod=bpy_mod,
        )

        bmin = norm_info["bounds_min"]
        bmax = norm_info["bounds_max"]
        actual_xyz = (
            float(bmax[0]) - float(bmin[0]),
            float(bmax[1]) - float(bmin[1]),
            float(bmax[2]) - float(bmin[2]),
        )
        target_xyz = bom_item.target_size_xyz
        size_warnings: list[str] = []
        for axis_name, actual, target in zip(("W", "D", "H"), actual_xyz, target_xyz):
            rel_err = abs(actual - target) / max(target, 1e-6)
            if rel_err > float(size_tolerance_ratio):
                size_warnings.append(
                    f"{axis_name}: actual={actual:.3f}m vs target={target:.3f}m (err={rel_err * 100:.1f}%)"
                )

        if strict_size_check and size_warnings:
            self.bom_registry[archetype_id] = {
                "archetype_id": archetype_id,
                "status": "FAILED",
                "reason": "Size mismatch: " + "; ".join(size_warnings),
                "size_warnings": size_warnings,
            }
            self._persist_bom_registry()
            return {
                "ok": False,
                "archetype_id": archetype_id,
                "status": "FAILED",
                "reason": "Size mismatch: " + "; ".join(size_warnings),
                "size_warnings": size_warnings,
            }

        blend_sha = _sha256_file(Path(norm_info["blend_path"]))
        entry = {
            "archetype_id": archetype_id,
            "name": bom_item.name,
            "tier": bom_item.tier,
            "status": "PASSED",
            "blend_path": norm_info["blend_path"],
            "collection_name": norm_info["collection_name"],
            "sha256": blend_sha,
            "bounds_min": bmin,
            "bounds_max": bmax,
            "actual_size_xyz": [round(v, 5) for v in actual_xyz],
            "target_size_xyz": [float(v) for v in target_xyz],
            "size_warnings": size_warnings,
            "image_count": norm_info["image_count"],
            "poly_count": poly_count,
            "min_poly_count": bom_item.min_poly_count,
            "clay_images": clay_images,
            "macro_images": macro_images,
            "macro_sheet_path": macro_sheet_path,
            "ab_sheet_path": ab_sheet_path,
            "composed_child_instances": composed_child_instances,
            "sub_workspace": str(sub_ws),
            "stages": stage_summaries,
        }
        self.bom_registry[archetype_id] = entry
        self._persist_bom_registry()

        needed_archetypes = set(self.get_bom_build_order())
        if needed_archetypes and all(
            self.bom_registry.get(aid, {}).get("status") == "PASSED" for aid in needed_archetypes
        ):
            self.phase_statuses["BOM_FACTORY"] = "PASSED"
        else:
            self.phase_statuses["BOM_FACTORY"] = "IN_PROGRESS"
        self._persist_state()

        return {"ok": True, **entry}

    # --- Phase 4: ASSEMBLY ---
    def assemble_from_bom(
        self,
        *,
        inject_variation: bool = True,
        spatial_qa: SpatialQAConfig | None = None,
        bpy_mod=None,
    ) -> dict[str, Any]:
        self._require_phase_passed("GREYBOX", "assemble_from_bom")
        bp = self._ensure_blueprint_loaded()

        needed_archetypes = sorted({p.archetype_id for p in bp.placements})
        for aid in needed_archetypes:
            entry = self.bom_registry.get(aid)
            if not entry or entry.get("status") != "PASSED":
                raise DirectorGateError(
                    f"Cannot assemble scene: BOM archetype {aid!r} is not PASSED in bom_registry.json."
                )
            bpath = Path(entry["blend_path"])
            if not bpath.is_file():
                raise DirectorGateError(
                    f"Cannot assemble scene: BOM asset .blend missing for {aid!r}: {bpath}"
                )
            actual_sha = _sha256_file(bpath)
            if actual_sha != entry.get("sha256"):
                raise DirectorGateError(
                    f"Cannot assemble scene: SHA-256 mismatch for BOM archetype {aid!r} "
                    f"(expected {entry.get('sha256')}, got {actual_sha})."
                )

        if bpy_mod is None:
            import bpy as bpy_mod  # type: ignore

        bpy_mod.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy_mod.context.scene
        _create_ground_plane(bpy_mod, bp.bounds_xy, name="AssemblyGround")

        inst_col = bpy_mod.data.collections.new("director::instances")
        scene.collection.children.link(inst_col)

        created_instances: list[str] = []
        for p in bp.placements:
            entry = self.bom_registry[p.archetype_id]
            objs = kitbash_collection_from_library(
                library_blend=entry["blend_path"],
                asset_collection_name=entry["collection_name"],
                target_collection=inst_col,
                location=p.location,
                rotation_z_rad=math.radians(float(p.rotation_z_deg)),
                scale=1.0,
                instance_name=p.instance_id,
                realize=False,
                bpy_mod=bpy_mod,
            )
            for inst_obj in objs:
                inst_obj.scale = (float(p.scale[0]), float(p.scale[1]), float(p.scale[2]))
                inst_obj["bom_archetype_id"] = p.archetype_id
                if p.ground_support:
                    inst_obj["forge_support"] = True
                created_instances.append(inst_obj.name)

        _create_cameras_from_specs(bpy_mod, bp.cameras)
        _ensure_fallback_sun(bpy_mod)

        dedup_stats = deduplicate_materials(bpy_mod=bpy_mod)
        dup_suffixes = _count_duplicate_material_suffixes(bpy_mod)

        variation_count = 0
        if inject_variation:
            variation_count = _inject_object_info_variation(bpy_mod)

        if getattr(bpy_mod.context, "view_layer", None) is not None:
            bpy_mod.context.view_layer.update()

        sqa = spatial_qa or SpatialQAConfig(
            check_overlap=True,
            check_internal_overlap=True,
            check_grounding=True,
            ground_z=0.0,
            ground_tolerance=0.15,
            max_penetration=0.25,
            check_materials=True,
        )
        qa_res = check_mesh_or_collection(inst_col, socket="collection", spatial_qa=sqa)
        if not qa_res.passed:
            self.phase_statuses["ASSEMBLY"] = "FAILED"
            self.phase_notes["ASSEMBLY"] = "; ".join(qa_res.errors)
            self._persist_state()
            return {
                "ok": False,
                "phase": "ASSEMBLY",
                "status": "FAILED",
                "errors": list(qa_res.errors),
                "warnings": list(qa_res.warnings),
            }

        assembled_blend = save_atomic_compressed_blend(self.director_dir / "assembled.blend", bpy_mod=bpy_mod)
        self.phase_statuses["ASSEMBLY"] = "PASSED"
        self.phase_notes["ASSEMBLY"] = f"instances={len(created_instances)}, variation_mats={variation_count}"
        self._persist_state()

        return {
            "ok": True,
            "phase": "ASSEMBLY",
            "status": "PASSED",
            "assembled_blend": str(assembled_blend),
            "instances": created_instances,
            "material_dedup": dedup_stats,
            "duplicate_material_suffixes": dup_suffixes,
            "variation_materials_modified": variation_count,
            "qa_warnings": list(qa_res.warnings),
        }

    # --- Phase 5: FINAL_LOOKDEV ---
    def finalize_director_scene(
        self,
        *,
        lookdev_steps: Sequence[StepSpec] | None = None,
        vlm_critic: VLMCriticFn | None = None,
        final_render_profile: FinalRenderProfile | None = None,
        final_spatial_qa: SpatialQAConfig | None = None,
        bake_procedural_pbr: bool = False,
        render_engine: str = "BLENDER_WORKBENCH",
        resolution: tuple[int, int] = (384, 384),
        samples: int = 16,
        bpy_mod=None,
    ) -> dict[str, Any]:
        self._require_phase_passed("ASSEMBLY", "finalize_director_scene")
        bp = self._ensure_blueprint_loaded()

        for img_str, expected_sha in bp.style_bible.reference_sha256.items():
            ref_path = Path(img_str)
            if not ref_path.is_absolute():
                ref_path = (self.workspace_dir / img_str).resolve()
            if not ref_path.is_file():
                raise DirectorGateError(
                    f"Style Bible reference image missing: {img_str!r} (resolved: {ref_path})"
                )
            actual_sha = _sha256_file(ref_path)
            if actual_sha != str(expected_sha).strip().lower():
                raise DirectorGateError(
                    f"Style Bible reference SHA-256 mismatch for {img_str!r}: "
                    f"expected {expected_sha!r}, got {actual_sha!r}."
                )

        assembled_blend = self.director_dir / "assembled.blend"
        if not assembled_blend.is_file():
            raise DirectorGateError(f"assembled.blend not found: {assembled_blend}")

        if bpy_mod is None:
            import bpy as bpy_mod  # type: ignore

        bpy_mod.ops.wm.open_mainfile(filepath=str(assembled_blend))
        _ensure_fallback_sun(bpy_mod)

        if lookdev_steps:
            ld_forge = self.director_dir / ".forge_lookdev"
            ld_forge.mkdir(parents=True, exist_ok=True)
            runner = ForgeRunner(forge_dir=ld_forge, python_executable=sys.executable, max_attempts=2)
            reports = runner.run_dag(
                list(lookdev_steps),
                bpy_mod=bpy_mod,
                stage_name="final_lookdev",
                emit_approval_gate=False,
            )
            for rep in reports:
                if not rep.ok:
                    self.phase_statuses["FINAL_LOOKDEV"] = "FAILED"
                    self.phase_notes["FINAL_LOOKDEV"] = f"Lookdev step {rep.step_id} failed: {rep.error}"
                    self._persist_state()
                    return {
                        "ok": False,
                        "phase": "FINAL_LOOKDEV",
                        "status": "FAILED",
                        "reason": rep.error,
                    }

        # Deduplicate materials after lookdev_steps (prevents .001 duplicates in final.blend & final.glb)
        dedup_stats = deduplicate_materials(bpy_mod=bpy_mod)
        dup_suffixes = _count_duplicate_material_suffixes(bpy_mod)

        if getattr(bpy_mod.context, "view_layer", None) is not None:
            bpy_mod.context.view_layer.update()

        scene = bpy_mod.context.scene
        sqa = final_spatial_qa or SpatialQAConfig(
            check_overlap=True,
            check_internal_overlap=True,
            check_grounding=True,
            check_materials=True,
            overlap_epsilon=0.015,
            ground_tolerance=0.05,
        )
        qa_res = check_mesh_or_collection(scene.collection, socket="collection", spatial_qa=sqa)
        qa_report_path = _atomic_write_json(
            self.director_dir / "final_qa_report.json",
            {
                "schema_version": "1.0",
                "passed": bool(qa_res.passed),
                "errors": list(qa_res.errors),
                "warnings": list(qa_res.warnings),
                "defects": list(qa_res.metrics.get("defects", [])),
                "metrics": {
                    "object_count": qa_res.metrics.get("object_count", 0),
                    "mesh_count": qa_res.metrics.get("mesh_count", 0),
                    "instance_count": qa_res.metrics.get("instance_count", 0),
                    "total_verts": qa_res.metrics.get("total_verts", 0),
                    "total_polys": qa_res.metrics.get("total_polys", 0),
                },
                "material_dedup": dedup_stats,
                "duplicate_material_suffixes": dup_suffixes,
                "updated_at": time.time(),
            },
        )
        if not qa_res.passed:
            self.phase_statuses["FINAL_LOOKDEV"] = "FAILED"
            self.phase_notes["FINAL_LOOKDEV"] = "; ".join(qa_res.errors)
            self._persist_state()
            return {
                "ok": False,
                "phase": "FINAL_LOOKDEV",
                "status": "FAILED",
                "errors": list(qa_res.errors),
                "warnings": list(qa_res.warnings),
                "final_qa_report": str(qa_report_path),
                "material_dedup": dedup_stats,
                "duplicate_material_suffixes": dup_suffixes,
            }

        hero_cams = [
            obj for obj in scene.objects if obj.type == "CAMERA" and bool(obj.get("is_hero_camera", True))
        ] or [obj for obj in scene.objects if obj.type == "CAMERA"]

        device_info = None
        if final_render_profile is not None:
            device_info = apply_final_render_profile(scene, final_render_profile, bpy_mod=bpy_mod)
            effective_resolution = (int(scene.render.resolution_x), int(scene.render.resolution_y))
        else:
            effective_resolution = (int(resolution[0]), int(resolution[1]))

        render_dir = self.director_dir / "renders" / "final"
        hero_imgs = _render_cameras(
            bpy_mod,
            hero_cams,
            render_dir,
            engine=render_engine,
            resolution=(effective_resolution[0], effective_resolution[1]),
            samples=samples,
            prefix="final",
            preserve_scene_settings=(final_render_profile is not None),
        )

        ab_sheet_path: Path | None = None
        if bp.style_bible.concept_images and hero_imgs:
            ref_path = Path(bp.style_bible.concept_images[0])
            if not ref_path.is_absolute():
                ref_path = (self.workspace_dir / bp.style_bible.concept_images[0]).resolve()
            if ref_path.is_file():
                ab_sheet_path = build_ab_comparison_sheet(
                    ref_path,
                    hero_imgs[0],
                    render_dir / "style_bible_vs_final.png",
                )

        critic_imgs = [ab_sheet_path] if ab_sheet_path is not None else hero_imgs
        verdict_summary = ""
        if vlm_critic is not None and critic_imgs:
            verdict = vlm_critic(
                "final_lookdev",
                critic_imgs,
                f"Final Lookdev vs Style Bible check for {bp.project_id}: {bp.style_bible.lighting_mood}",
            )
            verdict_summary = verdict.summary
            if not verdict.passed:
                self.phase_statuses["FINAL_LOOKDEV"] = "FAILED"
                self.phase_notes["FINAL_LOOKDEV"] = f"Rejected: {verdict.summary}"
                self._persist_state()
                return {
                    "ok": False,
                    "phase": "FINAL_LOOKDEV",
                    "status": "FAILED",
                    "reason": verdict.summary,
                    "ab_sheet_path": str(ab_sheet_path) if ab_sheet_path else None,
                    "image_paths": [str(p) for p in hero_imgs],
                }

        exports_dir = self.director_dir / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        final_blend = save_atomic_compressed_blend(exports_dir / "final.blend", bpy_mod=bpy_mod)
        final_glb = export_assembled_scene_glb(
            exports_dir / "final.glb",
            bake_procedural_pbr=bake_procedural_pbr,
            bpy_mod=bpy_mod,
        )

        manifest_files = {
            "final.blend": _sha256_file(final_blend),
            "final.glb": _sha256_file(final_glb),
        }
        for p in hero_imgs:
            manifest_files[p.name] = _sha256_file(p)
        if ab_sheet_path is not None:
            manifest_files[ab_sheet_path.name] = _sha256_file(ab_sheet_path)

        manifest_path = _atomic_write_json(
            exports_dir / "sha256_manifest.json",
            {
                "schema_version": "1.0",
                "project_id": bp.project_id,
                "files": manifest_files,
                "updated_at": time.time(),
            },
        )

        self.phase_statuses["FINAL_LOOKDEV"] = "PASSED"
        self.phase_notes["FINAL_LOOKDEV"] = verdict_summary or "finalized"
        self._persist_state()

        return {
            "ok": True,
            "phase": "FINAL_LOOKDEV",
            "status": "PASSED",
            "final_blend": str(final_blend),
            "final_glb": str(final_glb),
            "manifest_path": str(manifest_path),
            "ab_sheet_path": str(ab_sheet_path) if ab_sheet_path else None,
            "image_paths": [str(p) for p in hero_imgs],
            "device_info": device_info,
            "verdict_summary": verdict_summary,
            "final_qa_report": str(qa_report_path),
            "material_dedup": dedup_stats,
            "duplicate_material_suffixes": dup_suffixes,
            "render_resolution": [effective_resolution[0], effective_resolution[1]],
        }
