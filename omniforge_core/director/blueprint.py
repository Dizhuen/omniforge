"""Hierarchical SceneBlueprint schema with fail-closed validation and JSON serialization."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

VALID_ASSET_TIERS = frozenset({"hero", "midground", "background"})
MAX_BOM_DEPTH = 4


def _check_positive_tuple(values: tuple[float, ...], name: str, expected_len: int) -> None:
    if len(values) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(values)}")
    for idx, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"{name}[{idx}] must be finite and > 0, got {v!r}")


def _check_finite_tuple(values: tuple[float, ...], name: str, expected_len: int) -> None:
    if len(values) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(values)}")
    for idx, v in enumerate(values):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{name}[{idx}] must be finite, got {v!r}")


@dataclass(frozen=True)
class StyleBible:
    concept_images: tuple[str, ...] = ()
    palette_notes: str = ""
    lighting_mood: str = ""
    reference_sha256: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept_images": list(self.concept_images),
            "palette_notes": self.palette_notes,
            "lighting_mood": self.lighting_mood,
            "reference_sha256": dict(self.reference_sha256),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StyleBible:
        if not isinstance(data, dict):
            raise ValueError("style_bible must be a dict")
        ref_hashes_raw = data.get("reference_sha256", {})
        if not isinstance(ref_hashes_raw, dict):
            raise ValueError("style_bible.reference_sha256 must be a dict")
        return cls(
            concept_images=tuple(str(p) for p in data.get("concept_images", ())),
            palette_notes=str(data.get("palette_notes", "")),
            lighting_mood=str(data.get("lighting_mood", "")),
            reference_sha256={str(k): str(v) for k, v in ref_hashes_raw.items()},
        )


@dataclass(frozen=True)
class CameraSpec:
    name: str
    location: tuple[float, float, float]
    target: tuple[float, float, float]
    lens_mm: float = 35.0
    is_hero: bool = True

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("CameraSpec.name must be non-empty")
        _check_finite_tuple(self.location, f"CameraSpec({self.name}).location", 3)
        _check_finite_tuple(self.target, f"CameraSpec({self.name}).target", 3)
        if not math.isfinite(float(self.lens_mm)) or float(self.lens_mm) <= 0.0:
            raise ValueError(f"CameraSpec({self.name}).lens_mm must be finite and > 0, got {self.lens_mm!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "location": [float(c) for c in self.location],
            "target": [float(c) for c in self.target],
            "lens_mm": float(self.lens_mm),
            "is_hero": bool(self.is_hero),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraSpec:
        if not isinstance(data, dict):
            raise ValueError("CameraSpec entry must be a dict")
        loc = tuple(float(c) for c in data["location"])
        tgt = tuple(float(c) for c in data["target"])
        return cls(
            name=str(data["name"]),
            location=loc,  # type: ignore[arg-type]
            target=tgt,  # type: ignore[arg-type]
            lens_mm=float(data.get("lens_mm", 35.0)),
            is_hero=bool(data.get("is_hero", True)),
        )


@dataclass(frozen=True)
class PlacementSpec:
    instance_id: str
    archetype_id: str
    location: tuple[float, float, float]
    rotation_z_deg: float = 0.0
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ground_support: bool = False

    def __post_init__(self) -> None:
        if not str(self.instance_id).strip():
            raise ValueError("PlacementSpec.instance_id must be non-empty")
        if not str(self.archetype_id).strip():
            raise ValueError(f"PlacementSpec({self.instance_id}).archetype_id must be non-empty")
        _check_finite_tuple(self.location, f"PlacementSpec({self.instance_id}).location", 3)
        if not math.isfinite(float(self.rotation_z_deg)):
            raise ValueError(
                f"PlacementSpec({self.instance_id}).rotation_z_deg must be finite, got {self.rotation_z_deg!r}"
            )
        _check_positive_tuple(self.scale, f"PlacementSpec({self.instance_id}).scale", 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "archetype_id": self.archetype_id,
            "location": [float(c) for c in self.location],
            "rotation_z_deg": float(self.rotation_z_deg),
            "scale": [float(c) for c in self.scale],
            "ground_support": bool(self.ground_support),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlacementSpec:
        if not isinstance(data, dict):
            raise ValueError("PlacementSpec entry must be a dict")
        loc = tuple(float(c) for c in data["location"])
        sc = tuple(float(c) for c in data.get("scale", (1.0, 1.0, 1.0)))
        return cls(
            instance_id=str(data["instance_id"]),
            archetype_id=str(data["archetype_id"]),
            location=loc,  # type: ignore[arg-type]
            rotation_z_deg=float(data.get("rotation_z_deg", 0.0)),
            scale=sc,  # type: ignore[arg-type]
            ground_support=bool(data.get("ground_support", False)),
        )


@dataclass(frozen=True)
class BOMAssetSpec:
    archetype_id: str
    name: str
    tier: str
    target_size_xyz: tuple[float, float, float]
    playbook_id: str = "hero_prop"
    reference_image: str | None = None
    notes: str = ""
    children: tuple[BOMAssetSpec, ...] = ()
    child_placements: tuple[PlacementSpec, ...] = ()
    min_poly_count: int = 0
    require_macro_inspect: bool = False

    def __post_init__(self) -> None:
        if not str(self.archetype_id).strip():
            raise ValueError("BOMAssetSpec.archetype_id must be non-empty")
        if not str(self.name).strip():
            raise ValueError(f"BOMAssetSpec({self.archetype_id}).name must be non-empty")
        if self.tier not in VALID_ASSET_TIERS:
            raise ValueError(
                f"BOMAssetSpec({self.archetype_id}).tier must be one of {sorted(VALID_ASSET_TIERS)}, "
                f"got {self.tier!r}"
            )
        _check_positive_tuple(self.target_size_xyz, f"BOMAssetSpec({self.archetype_id}).target_size_xyz", 3)
        if isinstance(self.min_poly_count, bool) or not isinstance(self.min_poly_count, int) or self.min_poly_count < 0:
            raise ValueError(
                f"BOMAssetSpec({self.archetype_id}).min_poly_count must be an int >= 0, got {self.min_poly_count!r}"
            )
        if not isinstance(self.children, tuple):
            object.__setattr__(self, "children", tuple(self.children))
        if not isinstance(self.child_placements, tuple):
            object.__setattr__(self, "child_placements", tuple(self.child_placements))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "archetype_id": self.archetype_id,
            "name": self.name,
            "tier": self.tier,
            "target_size_xyz": [float(c) for c in self.target_size_xyz],
            "playbook_id": self.playbook_id,
            "reference_image": self.reference_image,
            "notes": self.notes,
            "min_poly_count": int(self.min_poly_count),
            "require_macro_inspect": bool(self.require_macro_inspect),
            "children": [c.to_dict() for c in self.children],
            "child_placements": [p.to_dict() for p in self.child_placements],
        }
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BOMAssetSpec:
        if not isinstance(data, dict):
            raise ValueError("BOMAssetSpec entry must be a dict")
        sz = tuple(float(c) for c in data["target_size_xyz"])
        ref = data.get("reference_image")
        children_raw = data.get("children", ())
        if not isinstance(children_raw, (list, tuple)):
            raise ValueError(f"BOMAssetSpec({data.get('archetype_id')}).children must be a list")
        cp_raw = data.get("child_placements", ())
        if not isinstance(cp_raw, (list, tuple)):
            raise ValueError(f"BOMAssetSpec({data.get('archetype_id')}).child_placements must be a list")
        min_poly_raw = data.get("min_poly_count", 0)
        if isinstance(min_poly_raw, bool) or not isinstance(min_poly_raw, int):
            raise ValueError(f"BOMAssetSpec({data.get('archetype_id')}).min_poly_count must be an int")
        return cls(
            archetype_id=str(data["archetype_id"]),
            name=str(data["name"]),
            tier=str(data["tier"]),
            target_size_xyz=sz,  # type: ignore[arg-type]
            playbook_id=str(data.get("playbook_id", "hero_prop")),
            reference_image=str(ref) if ref is not None else None,
            notes=str(data.get("notes", "")),
            children=tuple(cls.from_dict(c) for c in children_raw),
            child_placements=tuple(PlacementSpec.from_dict(p) for p in cp_raw),
            min_poly_count=int(min_poly_raw),
            require_macro_inspect=bool(data.get("require_macro_inspect", False)),
        )


def iter_bom_post_order(bom: Sequence[BOMAssetSpec]) -> list[BOMAssetSpec]:
    """Return a deterministic post-order (children before parents, deduplicated) list of BOMAssetSpec."""
    ordered: list[BOMAssetSpec] = []
    seen: set[str] = set()
    active_obj_ids: set[int] = set()

    def _visit(node: BOMAssetSpec) -> None:
        oid = id(node)
        if oid in active_obj_ids:
            raise ValueError(f"Cycle detected in BOM tree at archetype_id {node.archetype_id!r}")
        active_obj_ids.add(oid)
        try:
            for child in node.children:
                _visit(child)
            if node.archetype_id not in seen:
                seen.add(node.archetype_id)
                ordered.append(node)
        finally:
            active_obj_ids.remove(oid)

    for root in bom:
        _visit(root)
    return ordered


def index_bom_tree(bom: Sequence[BOMAssetSpec]) -> dict[str, BOMAssetSpec]:
    """Return a flat mapping of archetype_id -> BOMAssetSpec across all levels of the BOM tree."""
    return {spec.archetype_id: spec for spec in iter_bom_post_order(bom)}


@dataclass(frozen=True)
class SceneBlueprint:
    project_id: str
    description: str
    bounds_xy: tuple[float, float]
    style_bible: StyleBible
    cameras: tuple[CameraSpec, ...]
    bom: tuple[BOMAssetSpec, ...]
    placements: tuple[PlacementSpec, ...]

    def __post_init__(self) -> None:
        validate_blueprint(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.1",
            "project_id": self.project_id,
            "description": self.description,
            "bounds_xy": [float(c) for c in self.bounds_xy],
            "style_bible": self.style_bible.to_dict(),
            "cameras": [c.to_dict() for c in self.cameras],
            "bom": [b.to_dict() for b in self.bom],
            "placements": [p.to_dict() for p in self.placements],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SceneBlueprint:
        if not isinstance(data, dict):
            raise ValueError("SceneBlueprint JSON must be an object")
        bxy = tuple(float(c) for c in data["bounds_xy"])
        return cls(
            project_id=str(data["project_id"]),
            description=str(data.get("description", "")),
            bounds_xy=bxy,  # type: ignore[arg-type]
            style_bible=StyleBible.from_dict(data.get("style_bible", {})),
            cameras=tuple(CameraSpec.from_dict(c) for c in data.get("cameras", ())),
            bom=tuple(BOMAssetSpec.from_dict(b) for b in data.get("bom", ())),
            placements=tuple(PlacementSpec.from_dict(p) for p in data.get("placements", ())),
        )


def validate_blueprint(blueprint: SceneBlueprint, *, max_depth: int = MAX_BOM_DEPTH) -> None:
    """Fail-closed validation of SceneBlueprint invariants including recursive Sub-BOM trees."""
    if not str(blueprint.project_id).strip():
        raise ValueError("SceneBlueprint.project_id must be non-empty")
    _check_positive_tuple(blueprint.bounds_xy, "SceneBlueprint.bounds_xy", 2)

    if not blueprint.cameras:
        raise ValueError("SceneBlueprint.cameras must contain at least one camera")
    cam_names: set[str] = set()
    for cam in blueprint.cameras:
        if cam.name in cam_names:
            raise ValueError(f"Duplicate camera name in SceneBlueprint: {cam.name!r}")
        cam_names.add(cam.name)

    if not blueprint.bom:
        raise ValueError("SceneBlueprint.bom must contain at least one BOMAssetSpec")

    bom_ids: set[str] = set()
    active_obj_ids: set[int] = set()
    active_archetypes: set[str] = set()

    def _validate_bom_node(node: BOMAssetSpec, depth: int) -> None:
        oid = id(node)
        if oid in active_obj_ids or node.archetype_id in active_archetypes:
            raise ValueError(f"Cycle detected in BOM tree at archetype_id {node.archetype_id!r}")
        if depth > max_depth:
            raise ValueError(
                f"BOM tree depth {depth} exceeds max_depth={max_depth} at archetype_id {node.archetype_id!r}"
            )
        if node.archetype_id in bom_ids:
            raise ValueError(f"Duplicate archetype_id in BOM: {node.archetype_id!r}")
        bom_ids.add(node.archetype_id)

        active_obj_ids.add(oid)
        active_archetypes.add(node.archetype_id)
        try:
            direct_child_ids: set[str] = set()
            for child in node.children:
                if not isinstance(child, BOMAssetSpec):
                    raise ValueError(
                        f"BOMAssetSpec({node.archetype_id}).children entries must be BOMAssetSpec, "
                        f"got {type(child).__name__}"
                    )
                direct_child_ids.add(child.archetype_id)
                _validate_bom_node(child, depth + 1)

            child_inst_ids: set[str] = set()
            for cp in node.child_placements:
                if not isinstance(cp, PlacementSpec):
                    raise ValueError(
                        f"BOMAssetSpec({node.archetype_id}).child_placements entries must be PlacementSpec, "
                        f"got {type(cp).__name__}"
                    )
                if cp.instance_id in child_inst_ids:
                    raise ValueError(
                        f"Duplicate instance_id {cp.instance_id!r} in child_placements of {node.archetype_id!r}"
                    )
                child_inst_ids.add(cp.instance_id)
                if cp.archetype_id not in direct_child_ids:
                    raise ValueError(
                        f"Child placement {cp.instance_id!r} in {node.archetype_id!r} references unknown "
                        f"child archetype_id {cp.archetype_id!r}; declared children: {sorted(direct_child_ids)}"
                    )
        finally:
            active_obj_ids.remove(oid)
            active_archetypes.remove(node.archetype_id)

    for item in blueprint.bom:
        _validate_bom_node(item, depth=1)

    if not blueprint.placements:
        raise ValueError("SceneBlueprint.placements must contain at least one PlacementSpec")
    instance_ids: set[str] = set()
    for p in blueprint.placements:
        if p.instance_id in instance_ids:
            raise ValueError(f"Duplicate instance_id in placements: {p.instance_id!r}")
        instance_ids.add(p.instance_id)
        if p.archetype_id not in bom_ids:
            raise ValueError(
                f"Placement {p.instance_id!r} references unknown archetype_id {p.archetype_id!r}; "
                f"known BOM archetypes: {sorted(bom_ids)}"
            )


def save_blueprint(blueprint: SceneBlueprint, path: str | Path) -> Path:
    """Atomically write SceneBlueprint as JSON."""
    validate_blueprint(blueprint)
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp"
    tmp.write_text(json.dumps(blueprint.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)
    return target


def load_blueprint(path: str | Path) -> SceneBlueprint:
    """Load and validate a SceneBlueprint JSON file."""
    src = Path(path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"SceneBlueprint file not found: {src}")
    raw = json.loads(src.read_text(encoding="utf-8"))
    return SceneBlueprint.from_dict(raw)
