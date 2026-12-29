"""Blender 5.3.1 Geometry Nodes helpers for modular procedural instancing."""

from __future__ import annotations


def create_grid_instance_modifier(
    host_obj,
    instance_collection,
    *,
    name: str = "OmniForge_GridScatter",
    size_x: float = 20.0,
    size_y: float = 20.0,
    vertices_x: int = 3,
    vertices_y: int = 3,
    realize_instances: bool = True,
    bpy_mod=None,
):
    """Attach a Blender 5.3.1 Geometry Nodes modifier that instances a collection on a grid."""
    if bpy_mod is None:
        import bpy as bpy_mod  # type: ignore

    ng = bpy_mod.data.node_groups.new(name=name, type="GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = ng.nodes
    links = ng.links

    n_out = nodes.new("NodeGroupOutput")
    n_out.location = (600, 0)

    n_grid = nodes.new("GeometryNodeMeshGrid")
    n_grid.location = (-200, 120)
    n_grid.inputs["Size X"].default_value = float(size_x)
    n_grid.inputs["Size Y"].default_value = float(size_y)
    n_grid.inputs["Vertices X"].default_value = max(2, int(vertices_x))
    n_grid.inputs["Vertices Y"].default_value = max(2, int(vertices_y))

    n_col = nodes.new("GeometryNodeCollectionInfo")
    n_col.location = (-200, -140)
    n_col.inputs["Collection"].default_value = instance_collection
    n_col.inputs["Separate Children"].default_value = False
    n_col.inputs["Reset Children"].default_value = True

    n_inst = nodes.new("GeometryNodeInstanceOnPoints")
    n_inst.location = (120, 0)

    links.new(n_grid.outputs["Mesh"], n_inst.inputs["Points"])
    links.new(n_col.outputs["Instances"], n_inst.inputs["Instance"])

    if realize_instances:
        n_real = nodes.new("GeometryNodeRealizeInstances")
        n_real.location = (360, 0)
        links.new(n_inst.outputs["Instances"], n_real.inputs["Geometry"])
        links.new(n_real.outputs["Geometry"], n_out.inputs["Geometry"])
    else:
        links.new(n_inst.outputs["Instances"], n_out.inputs["Geometry"])

    mod = host_obj.modifiers.new(name=name, type="NODES")
    mod.node_group = ng
    return mod, ng
