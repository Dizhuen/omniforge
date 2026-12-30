"""OmniForge Phase 4B/4C SceneDirector package."""

from __future__ import annotations

from .blueprint import (
    MAX_BOM_DEPTH,
    VALID_ASSET_TIERS,
    BOMAssetSpec,
    CameraSpec,
    PlacementSpec,
    SceneBlueprint,
    StyleBible,
    index_bom_tree,
    iter_bom_post_order,
    load_blueprint,
    save_blueprint,
    validate_blueprint,
)
from .director import (
    MACRO_PHASES,
    DirectorGateError,
    SceneDirector,
    compose_child_bom_instances,
)

__all__ = [
    "BOMAssetSpec",
    "CameraSpec",
    "DirectorGateError",
    "MACRO_PHASES",
    "MAX_BOM_DEPTH",
    "PlacementSpec",
    "SceneBlueprint",
    "SceneDirector",
    "StyleBible",
    "VALID_ASSET_TIERS",
    "compose_child_bom_instances",
    "index_bom_tree",
    "iter_bom_post_order",
    "load_blueprint",
    "save_blueprint",
    "validate_blueprint",
]
