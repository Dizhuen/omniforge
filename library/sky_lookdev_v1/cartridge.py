"""LookDev lighting cartridge: physical Nishita sky World, key sun light, and exposure calibration."""

from __future__ import annotations

import math

import bpy


def build(ctx, params):
    sun_elev_deg = float(params["sun_elevation_deg"])
    sun_rot_deg = float(params["sun_rotation_deg"])
    sky_strength = float(params["sky_strength"])
    key_sun_energy = float(params["key_sun_energy"])
    exposure = float(params["exposure"])

    # 1. Physical sky World (ShaderNodeTexSky -> Background -> World Output)
    world_name = f"{ctx.step_id}_sky_world"
    world = bpy.data.worlds.new(world_name)
    bpy.context.scene.world = world
    nt = world.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    bg_node = nt.nodes.new("ShaderNodeBackground")
    bg_node.inputs["Strength"].default_value = sky_strength

    sky_node = nt.nodes.new("ShaderNodeTexSky")
    if hasattr(sky_node, "sun_elevation"):
        sky_node.sun_elevation = math.radians(sun_elev_deg)
    if hasattr(sky_node, "sun_rotation"):
        sky_node.sun_rotation = math.radians(sun_rot_deg)

    nt.links.new(sky_node.outputs["Color"], bg_node.inputs["Color"])
    nt.links.new(bg_node.outputs["Background"], out_node.inputs["Surface"])

    # 2. Color-management exposure calibration
    if hasattr(bpy.context.scene, "view_settings"):
        bpy.context.scene.view_settings.exposure = exposure

    # 3. Key sun light inside the owned collection
    sun_data = bpy.data.lights.new(f"{ctx.step_id}_key_sun", type="SUN")
    sun_data.energy = key_sun_energy
    sun_data.color = (1.0, 0.96, 0.90)
    sun_obj = bpy.data.objects.new(f"{ctx.step_id}_key_sun", sun_data)
    sun_obj.rotation_euler = (
        math.radians(90.0 - sun_elev_deg),
        math.radians(8.0),
        math.radians(sun_rot_deg),
    )
    ctx.collection.objects.link(sun_obj)
    ctx.set_forge_role(sun_obj, "render_primary")

    # Tag collection so merge_step_output transfers the World and exposure into the main scene
    ctx.collection["forge_world_name"] = world.name
    ctx.collection["forge_exposure"] = exposure

    return ctx.collection
