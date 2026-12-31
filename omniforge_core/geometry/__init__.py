"""OmniForge universal geometry package (volumetric SDF CSG, physics simulation, 3D growth, surface scatter)."""

from __future__ import annotations

from .growth import (
    SpaceColonizationResult,
    generate_space_colonization,
    growth_to_blender_curve,
    sample_points_in_volume,
    sample_points_on_surface,
)
from .reconstruct import (
    DEFAULT_MAX_RELIEF_CELLS,
    OrthoSilhouetteView,
    compute_2d_mask_sdf,
    project_relief_onto_mesh,
    reconstruct_heightfield_relief,
    reconstruct_visual_hull,
)
from .scatter import (
    SurfaceFieldFilter,
    scatter_instances_on_surface,
)
from .sdf_engine import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_VOXELS,
    SDFMemoryGuardError,
    SDFValidationError,
    compute_grid_shape,
    estimate_sdf_bounds,
    evaluate_sdf_grid,
    evaluate_sdf_points,
    extract_surface_nets_mesh,
    probe_blender_53_volume_nodes,
    remesh_objects_via_voxel_union,
    sdf_to_blender_mesh,
    validate_sdf_graph,
)
from .simulation import (
    RigidBodySimResult,
    SoftBodySimResult,
    simulate_rigid_body_and_freeze,
    simulate_soft_body_and_freeze,
)

__all__ = [
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_MAX_RELIEF_CELLS",
    "DEFAULT_MAX_VOXELS",
    "OrthoSilhouetteView",
    "RigidBodySimResult",
    "SDFMemoryGuardError",
    "SDFValidationError",
    "SoftBodySimResult",
    "SpaceColonizationResult",
    "SurfaceFieldFilter",
    "compute_2d_mask_sdf",
    "compute_grid_shape",
    "estimate_sdf_bounds",
    "evaluate_sdf_grid",
    "evaluate_sdf_points",
    "extract_surface_nets_mesh",
    "generate_space_colonization",
    "growth_to_blender_curve",
    "probe_blender_53_volume_nodes",
    "project_relief_onto_mesh",
    "reconstruct_heightfield_relief",
    "reconstruct_visual_hull",
    "remesh_objects_via_voxel_union",
    "sample_points_in_volume",
    "sample_points_on_surface",
    "scatter_instances_on_surface",
    "sdf_to_blender_mesh",
    "simulate_rigid_body_and_freeze",
    "simulate_soft_body_and_freeze",
    "validate_sdf_graph",
]
