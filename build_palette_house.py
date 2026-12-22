"""Build a high-detail stylized Artist's Palette Cottage 3D model in Blender 5.3+."""

import math
import os
import random
import numpy as np
import bpy
import bmesh
from mathutils import Vector, Euler


OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(OUTPUT_DIR, "palette_house.blend")
GLB_PATH = os.path.join(OUTPUT_DIR, "palette_house.glb")
RENDER_DIR = os.path.join(OUTPUT_DIR, "renders")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_or_create_collection(name, parent=None):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        if parent is None:
            bpy.context.scene.collection.children.link(col)
        else:
            parent.children.link(col)
    return col


def link_obj(obj, collection):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    collection.objects.link(obj)


def set_bevel(obj, bevel_width=0.008, segments=2, smooth=True):
    if obj.type != "MESH":
        return
    for p in obj.data.polygons:
        p.use_smooth = smooth
    if bevel_width > 0:
        bev = obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = bevel_width
        bev.segments = segments
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(30)
        bev.harden_normals = False


def make_packed_image(name, arr_rgba):
    h, w, _ = arr_rgba.shape
    img = bpy.data.images.new(name, width=w, height=h)
    img.pixels.foreach_set(arr_rgba.ravel())
    img.pack()
    return img


def make_textured_pbr_material(
    name,
    img,
    roughness=0.72,
    metallic=0.0,
    specular=0.35,
    coat=0.0,
    bump_strength=0.0,
    bump_scale=12.0,
    ao_darken=0.18,
):
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = specular
    bsdf.inputs["Coat Weight"].default_value = coat

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img

    if ao_darken > 0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = 0.25
        nt.links.new(tex.outputs["Color"], ao.inputs["Color"])

        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = ao_darken
        nt.links.new(tex.outputs["Color"], mix_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
        nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if bump_strength > 0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = bump_scale
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.65
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.008
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_simple_material(
    name, color, roughness=0.55, metallic=0.0, coat=0.0, bump_strength=0.0, ao_darken=0.15
):
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Coat Weight"].default_value = coat

    if ao_darken > 0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = 0.18
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = ao_darken
        mix_ao.inputs["A"].default_value = (*color, 1.0)
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
        nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)

    if bump_strength > 0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 18.0
        noise.inputs["Detail"].default_value = 5.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.006
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def generate_textures():
    """Generate crisp, high-resolution packed textures for walls, oak wood, carved pillar, sand, and art."""
    rng = np.random.default_rng(11)

    # 1. Cottage 3-band wavy clay wall texture (1024x512)
    w, h = 1024, 512
    yy, xx = np.mgrid[0:h, 0:w]
    u = xx / float(w)
    v = yy / float(h)
    theta = u * 2.0 * math.pi

    wave1 = 0.036 * np.sin(theta * 3.0 + 0.4) + 0.016 * np.cos(theta * 5.0 - 0.8)
    wave2 = 0.040 * np.sin(theta * 3.0 + 1.1) + 0.015 * np.sin(theta * 4.0 + 2.0)

    b1 = 0.25 + wave1
    b2 = 0.49 + wave2

    clay = 0.028 * (np.sin(u * 42.0 + v * 14.0) * np.cos(v * 28.0 - u * 16.0))
    clay += 0.014 * (rng.random((h, w)) - 0.5)
    wall = np.zeros((h, w, 4), dtype=np.float32)
    wall[:, :, 3] = 1.0

    t_yellow = np.clip((v - (b1 - 0.014)) / 0.028, 0.0, 1.0)
    t_purple = np.clip((v - (b2 - 0.014)) / 0.028, 0.0, 1.0)

    pink = np.array([0.86, 0.27, 0.45], dtype=np.float32)
    yellow = np.array([0.96, 0.77, 0.22], dtype=np.float32)
    purple = np.array([0.41, 0.18, 0.63], dtype=np.float32)

    for c in range(3):
        col_py = pink[c] * (1.0 - t_yellow) + yellow[c] * t_yellow
        col_all = col_py * (1.0 - t_purple) + purple[c] * t_purple
        wall[:, :, c] = np.clip(col_all + clay, 0.0, 1.0)

    # 2. High-res light oak wood grain for palette roof (1024x1024)
    pw, ph = 1024, 1024
    py, px = np.mgrid[0:ph, 0:pw]
    pu = px / float(pw)
    pv = py / float(ph)
    grain = (
        0.045 * np.sin(pv * 68.0 + 2.4 * np.sin(pu * 8.0 + pv * 4.5))
        + 0.026 * np.sin(pv * 165.0 + pu * 22.0)
        + 0.015 * np.sin(pu * 14.0 + pv * 18.0)
        + 0.014 * (rng.random((ph, pw)) - 0.5)
    )
    # Subtle wood plank seam hints
    plank_seam = ((pv * 7.0) % 1.0) < 0.008
    wood_pal = np.zeros((ph, pw, 4), dtype=np.float32)
    wood_pal[:, :, 0] = np.clip(0.75 + grain - 0.06 * plank_seam, 0.0, 1.0)
    wood_pal[:, :, 1] = np.clip(0.57 + grain * 0.85 - 0.05 * plank_seam, 0.0, 1.0)
    wood_pal[:, :, 2] = np.clip(0.34 + grain * 0.65 - 0.04 * plank_seam, 0.0, 1.0)
    wood_pal[:, :, 3] = 1.0

    # 3. Medium carved brown wood for pillar (512x512)
    mw, mh = 512, 512
    my, mx = np.mgrid[0:mh, 0:mw]
    mu = mx / float(mw)
    mv = my / float(mh)
    p_grain = 0.06 * np.sin(mu * 62.0 + 2.0 * np.sin(mv * 7.0)) + 0.022 * (rng.random((mh, mw)) - 0.5)
    wood_pil = np.zeros((mh, mw, 4), dtype=np.float32)
    wood_pil[:, :, 0] = np.clip(0.55 + p_grain, 0.0, 1.0)
    wood_pil[:, :, 1] = np.clip(0.33 + p_grain * 0.7, 0.0, 1.0)
    wood_pil[:, :, 2] = np.clip(0.16 + p_grain * 0.45, 0.0, 1.0)
    wood_pil[:, :, 3] = 1.0

    # 4. Wind-rippled golden sand island texture (512x512)
    sand = np.zeros((mh, mw, 4), dtype=np.float32)
    s_noise = (
        0.026 * np.sin(mu * 34.0 + 1.5 * np.sin(mv * 12.0))
        + 0.022 * (rng.random((mh, mw)) - 0.5)
    )
    sand[:, :, 0] = np.clip(0.86 + s_noise, 0.0, 1.0)
    sand[:, :, 1] = np.clip(0.74 + s_noise * 0.9, 0.0, 1.0)
    sand[:, :, 2] = np.clip(0.49 + s_noise * 0.7, 0.0, 1.0)
    sand[:, :, 3] = 1.0

    # 5. Central blue-violet swirled paint pool (vivid cobalt blue + royal violet swirl matching reference)
    swirl = np.zeros((mh, mw, 4), dtype=np.float32)
    mix_f = 0.5 + 0.5 * np.sin(mu * 6.5 + mv * 4.5 + 1.6 * np.cos(mu * 9.0 - mv * 7.5))
    c_cyan_blue = np.array([0.08, 0.45, 0.92], dtype=np.float32)
    c_deep_blue = np.array([0.16, 0.24, 0.78], dtype=np.float32)
    c_violet = np.array([0.48, 0.16, 0.76], dtype=np.float32)
    t1 = np.clip(mix_f * 1.4, 0.0, 1.0)
    t2 = np.clip((mu * 0.7 + mv * 0.5) * 1.2 - 0.1, 0.0, 1.0)
    for c in range(3):
        base_b = c_cyan_blue[c] * (1.0 - t1) + c_deep_blue[c] * t1
        swirl[:, :, c] = base_b * (1.0 - t2 * 0.7) + c_violet[c] * (t2 * 0.7)
    swirl[:, :, 3] = 1.0

    # 6. Rich landscape canvas for pillar painting (512x512)
    cy, cx = np.mgrid[0:mh, 0:mw]
    cu = cx / float(mw)
    cv = cy / float(mh)
    land = np.zeros((mh, mw, 4), dtype=np.float32)
    land[:, :, 0] = 0.50 + 0.16 * (1.0 - cv)
    land[:, :, 1] = 0.76 + 0.12 * (1.0 - cv)
    land[:, :, 2] = 0.94
    land[:, :, 3] = 1.0
    mtn_back = cv < (0.56 + 0.14 * np.sin(cu * 3.8 + 0.8))
    land[mtn_back, :3] = [0.22, 0.48, 0.70]
    mtn_front = cv < (0.40 + 0.16 * np.sin(cu * 4.8 - 0.3))
    land[mtn_front, :3] = [0.12, 0.30, 0.54]
    cloud1 = ((cu - 0.52) ** 2 / 0.08 + (cv - 0.72) ** 2 / 0.022) < 1.0
    cloud2 = ((cu - 0.36) ** 2 / 0.045 + (cv - 0.68) ** 2 / 0.015) < 1.0
    land[cloud1 | cloud2, :3] = [0.96, 0.98, 1.0]

    # 7. Painterly abstract canvas for ground sketchbook (512x512)
    abst = np.zeros((mh, mw, 4), dtype=np.float32)
    abst[:, :, 0] = 0.30 + 0.1 * np.sin(cu * 12.0)
    abst[:, :, 1] = 0.62 + 0.1 * np.cos(cv * 10.0)
    abst[:, :, 2] = 0.82
    abst[:, :, 3] = 1.0
    abst[(cu < 0.46) & (cv < 0.56), :3] = [0.88, 0.34, 0.52]
    abst[(cu > 0.50) & (cv < 0.46), :3] = [0.95, 0.78, 0.24]
    abst[(cu > 0.42) & (cv > 0.58), :3] = [0.36, 0.76, 0.58]
    abst[((cu - 0.48) ** 2 + (cv - 0.52) ** 2) < 0.025, :3] = [0.95, 0.96, 0.98]

    return {
        "wall": make_packed_image("Tex_Cottage_Wall", wall),
        "wood_pal": make_packed_image("Tex_Wood_Palette", wood_pal),
        "wood_pil": make_packed_image("Tex_Wood_Pillar", wood_pil),
        "sand": make_packed_image("Tex_Sand", sand),
        "swirl": make_packed_image("Tex_Paint_Swirl", swirl),
        "landscape": make_packed_image("Tex_Painting_Landscape", land),
        "abstract": make_packed_image("Tex_Painting_Abstract", abst),
    }


def create_materials():
    tex = generate_textures()
    return {
        "sand": make_textured_pbr_material("Mat_Sand", tex["sand"], roughness=0.92, specular=0.12, bump_strength=0.06, bump_scale=24.0),
        "pebble": make_simple_material("Mat_Sand_Pebble", (0.74, 0.62, 0.42), roughness=0.82, bump_strength=0.08),
        "wall": make_textured_pbr_material("Mat_Cottage_Wall", tex["wall"], roughness=0.80, specular=0.20, bump_strength=0.07, bump_scale=18.0),
        "wood_pal": make_textured_pbr_material("Mat_Wood_Palette", tex["wood_pal"], roughness=0.64, specular=0.28, bump_strength=0.05, bump_scale=14.0),
        "wood_pal_recess": make_simple_material("Mat_Wood_Recess", (0.52, 0.36, 0.19), roughness=0.74, bump_strength=0.05, ao_darken=0.35),
        "wood_pil": make_textured_pbr_material("Mat_Wood_Pillar", tex["wood_pil"], roughness=0.72, specular=0.26, bump_strength=0.08, bump_scale=16.0),
        "door_frame": make_simple_material("Mat_Door_Frame_Blue", (0.26, 0.38, 0.56), roughness=0.56, bump_strength=0.03),
        "door_wood": make_simple_material("Mat_Door_Orange", (0.83, 0.42, 0.15), roughness=0.60, bump_strength=0.05),
        "door_groove": make_simple_material("Mat_Door_Groove", (0.48, 0.22, 0.08), roughness=0.75),
        "door_step": make_simple_material("Mat_Door_Step", (0.52, 0.54, 0.58), roughness=0.78, bump_strength=0.06),
        "window_rim": make_simple_material("Mat_Window_Silver", (0.64, 0.69, 0.74), roughness=0.32, metallic=0.70),
        "window_glass": make_simple_material("Mat_Window_Glass", (0.50, 0.78, 0.95), roughness=0.08, coat=0.85, ao_darken=0.0),
        "paint_swirl": make_textured_pbr_material("Mat_Paint_BluePurple", tex["swirl"], roughness=0.24, specular=0.35, coat=0.35, ao_darken=0.10),
        "paint_yellow": make_simple_material("Mat_Paint_Yellow", (0.96, 0.76, 0.04), roughness=0.24, coat=0.30, ao_darken=0.08),
        "paint_mint": make_simple_material("Mat_Paint_Mint", (0.26, 0.76, 0.54), roughness=0.24, coat=0.30, ao_darken=0.08),
        "paint_orange": make_simple_material("Mat_Paint_OrangeRed", (0.86, 0.20, 0.06), roughness=0.24, coat=0.30, ao_darken=0.08),
        "painting_land": make_textured_pbr_material("Mat_Painting_Landscape", tex["landscape"], roughness=0.68, bump_strength=0.03, ao_darken=0.05),
        "painting_abst": make_textured_pbr_material("Mat_Painting_Abstract", tex["abstract"], roughness=0.68, bump_strength=0.03, ao_darken=0.05),
        "canvas_frame": make_simple_material("Mat_Canvas_Frame", (0.88, 0.85, 0.79), roughness=0.72),
        "wood_frame_dark": make_simple_material("Mat_Wood_Frame", (0.58, 0.44, 0.28), roughness=0.68),
        "bird_blue": make_simple_material("Mat_Bird_Blue", (0.34, 0.52, 0.74), roughness=0.45),
        "bird_navy": make_simple_material("Mat_Bird_Navy", (0.20, 0.34, 0.54), roughness=0.48),
        "bird_belly": make_simple_material("Mat_Bird_Belly", (0.76, 0.84, 0.92), roughness=0.50),
        "hoop_gold": make_simple_material("Mat_Hoop_Gold", (0.80, 0.64, 0.32), roughness=0.28, metallic=0.82),
        "cord": make_simple_material("Mat_Cord_Dark", (0.18, 0.18, 0.20), roughness=0.75),
        "bead_red": make_simple_material("Mat_Bead_Red", (0.80, 0.17, 0.15), roughness=0.36, coat=0.25),
        "bead_yellow": make_simple_material("Mat_Bead_Yellow", (0.94, 0.74, 0.14), roughness=0.36, coat=0.25),
        "bead_blue": make_simple_material("Mat_Bead_Blue", (0.16, 0.34, 0.66), roughness=0.36, coat=0.25),
    }


def apply_planar_uv(mesh, scale=0.4):
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            v = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            uv_layer.data[loop_idx].uv = (v.x * scale + 0.5, v.y * scale + 0.5)


def build_sand_island(col, mats):
    """Build detailed organic flat-bottomed sandy island mound with pebbles and subtle dune ripples."""
    bm = bmesh.new()
    rings = 16
    segs = 56

    def radius_at(ang):
        return (
            1.40
            + 0.12 * math.cos(2.0 * ang)
            + 0.07 * math.sin(3.0 * ang + 0.5)
            + 0.04 * math.cos(5.0 * ang - 0.3)
        )

    top_center = bm.verts.new((0.08, -0.04, 0.14))
    top_rings = []
    for r_i in range(1, rings + 1):
        f = r_i / float(rings)
        ring_v = []
        for s_i in range(segs):
            ang = (s_i / float(segs)) * 2.0 * math.pi
            rad = radius_at(ang) * f
            x = 0.08 + rad * math.cos(ang) * 1.12
            y = -0.04 + rad * math.sin(ang) * 0.76
            z = 0.14 * ((1.0 - f ** 1.65) ** 0.85) + 0.024 * (1.0 - f)
            z += 0.010 * math.sin(ang * 3.0) * f * (1.0 - f)
            z += 0.005 * math.sin(f * 14.0 + ang * 2.0) * (1.0 - f)
            ring_v.append(bm.verts.new((x, y, max(0.015, z))))
        top_rings.append(ring_v)

    bot_center = bm.verts.new((0.08, -0.04, 0.0))
    bot_rim = [
        bm.verts.new((v_top.co.x * 0.96, v_top.co.y * 0.96, 0.0)) for v_top in top_rings[-1]
    ]

    for s_i in range(segs):
        sn = (s_i + 1) % segs
        bm.faces.new([top_center, top_rings[0][s_i], top_rings[0][sn]])
        bm.faces.new([bot_center, bot_rim[sn], bot_rim[s_i]])
        bm.faces.new([top_rings[-1][s_i], bot_rim[s_i], bot_rim[sn], top_rings[-1][sn]])

    for r_i in range(rings - 1):
        for s_i in range(segs):
            sn = (s_i + 1) % segs
            bm.faces.new([
                top_rings[r_i][s_i],
                top_rings[r_i + 1][s_i],
                top_rings[r_i + 1][sn],
                top_rings[r_i][sn],
            ])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Sand_Island")
    bm.to_mesh(mesh)
    bm.free()

    apply_planar_uv(mesh, scale=0.28)
    obj = bpy.data.objects.new("Sand_Island", mesh)
    obj.data.materials.append(mats["sand"])
    link_obj(obj, col)
    set_bevel(obj, bevel_width=0.0, smooth=True)

    # Small scattered sand pebbles around cottage & pillar base
    pebble_locs = [
        (-0.98, -0.45, 0.075, (0.045, 0.032, 0.022)),
        (-0.88, -0.52, 0.078, (0.028, 0.022, 0.016)),
        (0.82, -0.54, 0.082, (0.038, 0.028, 0.018)),
        (1.32, -0.18, 0.072, (0.042, 0.030, 0.020)),
        (1.38, -0.25, 0.068, (0.026, 0.020, 0.014)),
    ]
    for idx, (px, py, pz, sc) in enumerate(pebble_locs):
        bp = bmesh.new()
        bmesh.ops.create_icosphere(bp, subdivisions=2, radius=1.0)
        mp = bpy.data.meshes.new(f"Sand_Pebble_{idx}")
        bp.to_mesh(mp)
        bp.free()
        po = bpy.data.objects.new(f"Sand_Pebble_{idx}", mp)
        po.location = Vector((px, py, pz))
        po.scale = Vector(sc)
        po.rotation_euler = Euler((0.2 * idx, 0.3 * idx, 0.8 * idx), "XYZ")
        po.data.materials.append(mats["pebble"])
        link_obj(po, col)
        set_bevel(po, bevel_width=0.0, smooth=True)

    return obj


def build_cottage_body(col, mats):
    """Build 3-band sculpted dome, stepped blue arch door with planked panels, riveted porthole, and doorstep."""
    cx, cy, base_z = -0.18, 0.05, 0.06
    bm = bmesh.new()
    segs = 64
    profile = [
        (0.84, 0.0),
        (0.86, 0.14),
        (0.85, 0.34),
        (0.82, 0.56),
        (0.76, 0.78),
        (0.64, 0.96),
        (0.46, 1.10),
        (0.24, 1.18),
    ]
    rings_v = []
    for r, z in profile:
        rv = []
        for s in range(segs):
            ang = (s / float(segs)) * 2.0 * math.pi
            # Very subtle organic hand-sculpted wobble
            wobble = 1.0 + 0.012 * math.sin(ang * 4.0 + z * 3.0) + 0.008 * math.cos(ang * 7.0)
            rv.append(bm.verts.new((r * wobble * math.cos(ang), r * wobble * math.sin(ang), z)))
        rings_v.append(rv)

    top_cap = bm.verts.new((0.0, 0.0, 1.21))
    bot_cap = bm.verts.new((0.0, 0.0, 0.0))

    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new([bot_cap, rings_v[0][sn], rings_v[0][s]])
        bm.faces.new([top_cap, rings_v[-1][s], rings_v[-1][sn]])

    for ri in range(len(profile) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new([rings_v[ri][s], rings_v[ri][sn], rings_v[ri + 1][sn], rings_v[ri + 1][s]])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Cottage_Dome")
    bm.to_mesh(mesh)
    bm.free()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        us = []
        for loop_idx in poly.loop_indices:
            co = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            u = (math.atan2(co.y, co.x) / (2.0 * math.pi)) % 1.0
            us.append(u)
        if max(us) - min(us) > 0.5:
            us = [u + 1.0 if u < 0.5 else u for u in us]
        for k, loop_idx in enumerate(poly.loop_indices):
            co = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            v = min(1.0, max(0.0, co.z / 1.21))
            uv_layer.data[loop_idx].uv = (us[k], v)

    cottage = bpy.data.objects.new("Cottage_Dome", mesh)
    cottage.location = Vector((cx, cy, base_z))
    cottage.data.materials.append(mats["wall"])
    link_obj(cottage, col)
    set_bevel(cottage, bevel_width=0.0, smooth=True)

    # Detailed Arched Door Assembly on front-right face
    door_ang = math.radians(-58)
    door_r = 0.80
    dx = cx + door_r * math.cos(door_ang)
    dy = cy + door_r * math.sin(door_ang)
    door_pivot = bpy.data.objects.new("Door_Assembly", None)
    door_pivot.location = Vector((dx, dy, 0.09))
    out_dir = Vector((math.cos(door_ang), math.sin(door_ang), 0.0))
    door_pivot.rotation_euler = out_dir.to_track_quat("-Y", "Z").to_euler()
    link_obj(door_pivot, col)

    def make_arch_mesh(name, width, straight_h, arch_r, depth):
        bm_a = bmesh.new()
        hw = width * 0.5
        pts_2d = [(-hw, 0.0), (hw, 0.0)]
        arc_steps = 20
        for i in range(arc_steps + 1):
            a = (i / float(arc_steps)) * math.pi
            pts_2d.append((math.cos(a) * arch_r, straight_h + math.sin(a) * arch_r))
        front_v = [bm_a.verts.new((px, -depth * 0.5, pz)) for (px, pz) in pts_2d]
        back_v = [bm_a.verts.new((px, depth * 0.5, pz)) for (px, pz) in pts_2d]
        bm_a.faces.new(front_v)
        bm_a.faces.new(list(reversed(back_v)))
        n = len(pts_2d)
        for i in range(n):
            inext = (i + 1) % n
            bm_a.faces.new([front_v[i], back_v[i], back_v[inext], front_v[inext]])
        bmesh.ops.recalc_face_normals(bm_a, faces=bm_a.faces)
        m = bpy.data.meshes.new(name)
        bm_a.to_mesh(m)
        bm_a.free()
        return m

    # Outer blue arch frame + stepped inner trim
    frame_obj = bpy.data.objects.new("Door_Frame_Outer", make_arch_mesh("Door_Frame_Outer", 0.45, 0.36, 0.225, 0.14))
    frame_obj.data.materials.append(mats["door_frame"])
    link_obj(frame_obj, col)
    frame_obj.parent = door_pivot
    set_bevel(frame_obj, bevel_width=0.012, segments=2, smooth=False)

    inner_frame = bpy.data.objects.new("Door_Frame_Inner", make_arch_mesh("Door_Frame_Inner", 0.38, 0.35, 0.19, 0.155))
    inner_frame.data.materials.append(mats["door_frame"])
    link_obj(inner_frame, col)
    inner_frame.parent = door_pivot
    set_bevel(inner_frame, bevel_width=0.008, segments=2, smooth=False)

    # Inner orange wooden door slab + 3 vertical recessed plank groove strips
    panel_obj = bpy.data.objects.new("Door_Panel", make_arch_mesh("Door_Panel", 0.33, 0.34, 0.165, 0.14))
    panel_obj.location = Vector((0.0, -0.025, 0.01))
    panel_obj.data.materials.append(mats["door_wood"])
    link_obj(panel_obj, col)
    panel_obj.parent = door_pivot
    set_bevel(panel_obj, bevel_width=0.006, segments=2, smooth=False)

    for idx, gx in enumerate((-0.08, 0.0, 0.08)):
        bg = bmesh.new()
        bmesh.ops.create_cube(bg, size=1.0)
        bmesh.ops.scale(bg, vec=(0.007, 0.012, 0.44), verts=bg.verts)
        mg = bpy.data.meshes.new(f"Door_PlankGroove_{idx}")
        bg.to_mesh(mg)
        bg.free()
        go = bpy.data.objects.new(f"Door_PlankGroove_{idx}", mg)
        go.location = Vector((gx, -0.092, 0.24))
        go.data.materials.append(mats["door_groove"])
        link_obj(go, col)
        go.parent = door_pivot

    # Threshold doorstep
    bs = bmesh.new()
    bmesh.ops.create_cube(bs, size=1.0)
    bmesh.ops.scale(bs, vec=(0.48, 0.14, 0.045), verts=bs.verts)
    ms = bpy.data.meshes.new("Door_Threshold")
    bs.to_mesh(ms)
    bs.free()
    so = bpy.data.objects.new("Door_Threshold", ms)
    so.location = Vector((0.0, -0.095, 0.01))
    so.data.materials.append(mats["door_step"])
    link_obj(so, col)
    so.parent = door_pivot
    set_bevel(so, bevel_width=0.008, segments=2, smooth=False)

    # Detailed Porthole Window: beveled ring + 6 rivets + recessed glass lens
    bm_rim = bmesh.new()
    bmesh.ops.create_cone(bm_rim, cap_ends=True, segments=28, radius1=0.096, radius2=0.092, depth=0.042)
    rim_m = bpy.data.meshes.new("Door_Window_Rim")
    bm_rim.to_mesh(rim_m)
    bm_rim.free()
    rim_obj = bpy.data.objects.new("Door_Window_Rim", rim_m)
    rim_obj.location = Vector((0.0, -0.085, 0.39))
    rim_obj.rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
    rim_obj.data.materials.append(mats["window_rim"])
    link_obj(rim_obj, col)
    rim_obj.parent = door_pivot
    set_bevel(rim_obj, bevel_width=0.006, smooth=True)

    for r_idx in range(6):
        ra = (r_idx / 6.0) * 2.0 * math.pi
        br = bmesh.new()
        bmesh.ops.create_uvsphere(br, u_segments=8, v_segments=6, radius=0.007)
        mr = bpy.data.meshes.new(f"Door_Window_Rivet_{r_idx}")
        br.to_mesh(mr)
        br.free()
        ro = bpy.data.objects.new(f"Door_Window_Rivet_{r_idx}", mr)
        ro.location = Vector((0.083 * math.cos(ra), -0.106, 0.39 + 0.083 * math.sin(ra)))
        ro.data.materials.append(mats["window_rim"])
        link_obj(ro, col)
        ro.parent = door_pivot

    bm_gl = bmesh.new()
    bmesh.ops.create_uvsphere(bm_gl, u_segments=24, v_segments=14, radius=0.070)
    gl_m = bpy.data.meshes.new("Door_Window_Glass")
    bm_gl.to_mesh(gl_m)
    bm_gl.free()
    gl_obj = bpy.data.objects.new("Door_Window_Glass", gl_m)
    gl_obj.location = Vector((0.0, -0.095, 0.39))
    gl_obj.scale = Vector((1.0, 0.25, 1.0))
    gl_obj.data.materials.append(mats["window_glass"])
    link_obj(gl_obj, col)
    gl_obj.parent = door_pivot
    set_bevel(gl_obj, bevel_width=0.0, smooth=True)

    # Doorknob + backplate
    bm_kb = bmesh.new()
    bmesh.ops.create_uvsphere(bm_kb, u_segments=12, v_segments=8, radius=0.020)
    kb_m = bpy.data.meshes.new("Door_Knob")
    bm_kb.to_mesh(kb_m)
    bm_kb.free()
    kb_obj = bpy.data.objects.new("Door_Knob", kb_m)
    kb_obj.location = Vector((0.115, -0.102, 0.23))
    kb_obj.data.materials.append(mats["window_rim"])
    link_obj(kb_obj, col)
    kb_obj.parent = door_pivot
    set_bevel(kb_obj, bevel_width=0.0, smooth=True)


def eval_catmull_rom_closed(pts, samples_per_seg=8):
    n = len(pts)
    out = []
    for i in range(n):
        p0 = Vector(pts[(i - 1) % n])
        p1 = Vector(pts[i])
        p2 = Vector(pts[(i + 1) % n])
        p3 = Vector(pts[(i + 2) % n])
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2 = t * t
            t3 = t2 * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append((pos.x, pos.y))
    return out


def make_extruded_blob(name, ctrl_pts, thickness, collection, material, uv_scale=0.35, bevel=0.012, smooth=True):
    pts_2d = eval_catmull_rom_closed(ctrl_pts, samples_per_seg=6)
    bm = bmesh.new()
    top_v = [bm.verts.new((px, py, thickness * 0.5)) for (px, py) in pts_2d]
    bot_v = [bm.verts.new((px, py, -thickness * 0.5)) for (px, py) in pts_2d]
    bm.faces.new(top_v)
    bm.faces.new(list(reversed(bot_v)))
    n = len(pts_2d)
    for i in range(n):
        inext = (i + 1) % n
        bm.faces.new([top_v[i], bot_v[i], bot_v[inext], top_v[inext]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    apply_planar_uv(mesh, scale=uv_scale)
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(material)
    link_obj(obj, collection)
    set_bevel(obj, bevel_width=bevel, segments=3, smooth=smooth)
    return obj


def build_palette_roof(col, mats):
    """Build broad tilted wooden palette roof with REAL carved recessed paint wells and glossy liquid paint inside."""
    roof_pivot = bpy.data.objects.new("Palette_Roof_Assembly", None)
    roof_pivot.location = Vector((0.04, 0.08, 1.44))
    # Broad tilt matching reference: +21 deg X shows top paint wells to front view, -14 deg Y raises +X onto pillar
    roof_pivot.rotation_euler = Euler((math.radians(21), math.radians(-14), math.radians(2)), "XYZ")
    link_obj(roof_pivot, col)

    # Broader, rounder kidney-shaped artist palette contour with deep thumb notch at front-right
    palette_ctrl = [
        (-1.46, -0.18),
        (-1.32, -0.80),
        (-0.62, -1.04),
        (0.16, -0.96),
        (0.46, -0.72),
        (0.62, -0.44),   # Deep thumb cutout bay above pillar/door gap
        (0.88, -0.62),
        (1.06, -0.88),
        (1.48, -0.66),
        (1.60, 0.06),
        (1.30, 0.76),
        (0.54, 1.06),
        (-0.38, 1.02),
        (-1.18, 0.62),
    ]

    # 4 organic paint well shapes matching reference layout (including 3-lobed central blue-purple splash)
    wells = [
        {
            "name": "Paint_Well_CenterBluePurple",
            "mat": mats["paint_swirl"],
            "pts": [
                (-0.64, 0.02),
                (-0.46, -0.26),
                (-0.14, -0.22),
                (0.06, -0.34),
                (0.28, -0.14),
                (0.20, 0.22),
                (-0.08, 0.34),
                (-0.36, 0.20),
                (-0.56, 0.28),
            ],
        },
        {
            "name": "Paint_Well_Yellow",
            "mat": mats["paint_yellow"],
            "pts": [(-1.12, -0.24), (-1.04, -0.62), (-0.56, -0.68), (-0.48, -0.38), (-0.82, -0.20)],
        },
        {
            "name": "Paint_Well_Mint",
            "mat": mats["paint_mint"],
            "pts": [(-0.44, -0.46), (-0.38, -0.76), (0.04, -0.74), (0.10, -0.48), (-0.16, -0.38)],
        },
        {
            "name": "Paint_Well_OrangeRed",
            "mat": mats["paint_orange"],
            "pts": [(0.28, 0.14), (0.36, -0.14), (0.72, -0.06), (0.76, 0.22), (0.46, 0.30)],
        },
    ]

    # Step 1: Build a single 2D Curve containing the outer contour + 4 hole loops -> gives exact top face with real holes!
    curve_data = bpy.data.curves.new("Palette_TopWithHoles_Curve", type="CURVE")
    curve_data.dimensions = "2D"
    curve_data.fill_mode = "BOTH"

    def add_poly_spline(pts_2d):
        sp = curve_data.splines.new("POLY")
        sp.points.add(len(pts_2d) - 1)
        for idx, (px, py) in enumerate(pts_2d):
            sp.points[idx].co = (px, py, 0.0, 1.0)
        sp.use_cyclic_u = True

    outer_pts = eval_catmull_rom_closed(palette_ctrl, samples_per_seg=6)
    add_poly_spline(outer_pts)

    well_loops_2d = []
    for w in wells:
        w_pts = eval_catmull_rom_closed(w["pts"], samples_per_seg=6)
        well_loops_2d.append(w_pts)
        add_poly_spline(w_pts)

    temp_obj = bpy.data.objects.new("Palette_Wood_Slab", curve_data)
    link_obj(temp_obj, col)
    bpy.ops.object.select_all(action="DESELECT")
    temp_obj.select_set(True)
    bpy.context.view_layer.objects.active = temp_obj
    bpy.ops.object.convert(target="MESH")
    pal_obj = bpy.context.active_object

    # Step 2: Extrude outer boundary down to -0.12 (slab thickness) and inner well holes down to -0.042 (carved basin walls!)
    bm = bmesh.new()
    bm.from_mesh(pal_obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    # Move top surface to +0.06
    for v in bm.verts:
        v.co.z = 0.06

    # Classify boundary edges into outer rim vs inner well holes by proximity to outer_pts center
    boundary_edges = [e for e in bm.edges if e.is_boundary]
    outer_set = {(round(px, 3), round(py, 3)) for (px, py) in outer_pts}

    outer_edges = []
    hole_edges = []
    for e in boundary_edges:
        mid = (e.verts[0].co + e.verts[1].co) * 0.5
        # Check if vertices match outer boundary
        is_outer = min((mid.x - px) ** 2 + (mid.y - py) ** 2 for (px, py) in outer_pts) < 0.008
        if is_outer:
            outer_edges.append(e)
        else:
            hole_edges.append(e)

    # Extrude outer perimeter downward to -0.065 and cap flat bottom
    if outer_edges:
        ret = bmesh.ops.extrude_edge_only(bm, edges=outer_edges)
        ext_verts = [ele for ele in ret["geom"] if isinstance(ele, bmesh.types.BMVert)]
        for v in ext_verts:
            v.co.z = -0.065
        # Cap bottom face from bottom boundary edges
        bot_edges = [ele for ele in ret["geom"] if isinstance(ele, bmesh.types.BMEdge) and ele.verts[0] in ext_verts and ele.verts[1] in ext_verts]
        if bot_edges:
            bmesh.ops.edgeloop_fill(bm, edges=bot_edges)

    # Extrude inner well rims downward by -0.045 m (to Z = +0.015) and cap carved well bottoms
    if hole_edges:
        ret_h = bmesh.ops.extrude_edge_only(bm, edges=hole_edges)
        h_verts = [ele for ele in ret_h["geom"] if isinstance(ele, bmesh.types.BMVert)]
        for v in h_verts:
            v.co.z = 0.015
        # Separate bottom edges per connected well loop and fill each well floor
        h_edges = [ele for ele in ret_h["geom"] if isinstance(ele, bmesh.types.BMEdge) and ele.verts[0] in h_verts and ele.verts[1] in h_verts]
        visited = set()
        for e in h_edges:
            if e in visited:
                continue
            comp_edges = []
            stack = [e]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp_edges.append(cur)
                for v in cur.verts:
                    for le in v.link_edges:
                        if le in h_edges and le not in visited:
                            stack.append(le)
            if comp_edges:
                bmesh.ops.edgeloop_fill(bm, edges=comp_edges)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(pal_obj.data)
    bm.free()

    # Assign wood_pal to top/bottom/outer, and darker wood_pal_recess to inner carved well walls & floors!
    pal_obj.data.materials.clear()
    pal_obj.data.materials.append(mats["wood_pal"])
    pal_obj.data.materials.append(mats["wood_pal_recess"])
    for poly in pal_obj.data.polygons:
        c = poly.center
        # Inner carved well walls/floors sit strictly inside Z < 0.059 and inside outer perimeter (Z > -0.05)
        if (-0.05 < c.z < 0.058 and abs(poly.normal.z) < 0.99) or (0.010 < c.z < 0.025 and poly.normal.z > 0.9):
            # Distinguish outer side wall vs inner well wall
            min_d_outer = min((c.x - px) ** 2 + (c.y - py) ** 2 for (px, py) in outer_pts)
            if min_d_outer > 0.03:
                poly.material_index = 1

    apply_planar_uv(pal_obj.data, scale=0.32)
    pal_obj.parent = roof_pivot
    set_bevel(pal_obj, bevel_width=0.014, segments=2, smooth=True)
    es = pal_obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
    es.split_angle = math.radians(32)

    # Step 3: Place glossy liquid paint puddles inside each carved recess (at Z = +0.022..+0.036, well below top rim +0.06!)
    for w, w_pts in zip(wells, well_loops_2d):
        cx_w = sum(p[0] for p in w_pts) / len(w_pts)
        cy_w = sum(p[1] for p in w_pts) / len(w_pts)
        bm_p = bmesh.new()
        center_v = bm_p.verts.new((cx_w, cy_w, 0.035))
        mid_v = [bm_p.verts.new((cx_w + (px - cx_w) * 0.65, cy_w + (py - cy_w) * 0.65, 0.032)) for (px, py) in w_pts]
        edge_v = [bm_p.verts.new((cx_w + (px - cx_w) * 0.99, cy_w + (py - cy_w) * 0.99, 0.024)) for (px, py) in w_pts]
        base_v = [bm_p.verts.new((cx_w + (px - cx_w) * 0.99, cy_w + (py - cy_w) * 0.99, 0.014)) for (px, py) in w_pts]
        np_len = len(w_pts)
        for i in range(np_len):
            inext = (i + 1) % np_len
            bm_p.faces.new([center_v, mid_v[i], mid_v[inext]])
            bm_p.faces.new([mid_v[i], edge_v[i], edge_v[inext], mid_v[inext]])
            bm_p.faces.new([edge_v[i], base_v[i], base_v[inext], edge_v[inext]])
        bmesh.ops.recalc_face_normals(bm_p, faces=bm_p.faces)
        mp = bpy.data.meshes.new(w["name"])
        bm_p.to_mesh(mp)
        bm_p.free()
        apply_planar_uv(mp, scale=0.85)
        paint_obj = bpy.data.objects.new(w["name"], mp)
        paint_obj.data.materials.append(w["mat"])
        link_obj(paint_obj, col)
        paint_obj.parent = roof_pivot
        set_bevel(paint_obj, bevel_width=0.0, smooth=True)

    return roof_pivot


def build_pillar_and_decor(col, mats):
    """Build multi-faceted hand-carved pillar, framed hanging landscape painting, ground canvas + brush, and detailed bird mobile."""
    px, py = 1.06, 0.08
    bm = bmesh.new()
    segs = 10
    # 8 vertical profile rings with subtle S-bend & hand-carved trunk flare
    levels = [
        (0.23, 0.06, 0.00, 0.00),
        (0.20, 0.22, 0.01, -0.01),
        (0.165, 0.48, 0.015, -0.01),
        (0.142, 0.78, 0.005, 0.00),
        (0.150, 1.08, -0.01, 0.01),
        (0.172, 1.38, -0.005, 0.01),
        (0.210, 1.64, 0.00, 0.00),
    ]
    rng = random.Random(23)
    r_verts = []
    for r, z, ox, oy in levels:
        rv = []
        for s in range(segs):
            ang = (s / float(segs)) * 2.0 * math.pi
            jr = r * (1.0 + rng.uniform(-0.075, 0.075))
            rv.append(bm.verts.new((ox + jr * math.cos(ang), oy + jr * math.sin(ang), z)))
        r_verts.append(rv)

    bot_c = bm.verts.new((0, 0, 0.06))
    top_c = bm.verts.new((0, 0, 1.66))
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new([bot_c, r_verts[0][sn], r_verts[0][s]])
        bm.faces.new([top_c, r_verts[-1][s], r_verts[-1][sn]])
    for li in range(len(levels) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new([r_verts[li][s], r_verts[li][sn], r_verts[li + 1][sn], r_verts[li + 1][s]])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    pil_mesh = bpy.data.meshes.new("Pillar_Wood")
    bm.to_mesh(pil_mesh)
    bm.free()

    uv_layer = pil_mesh.uv_layers.new(name="UVMap")
    for poly in pil_mesh.polygons:
        for loop_idx in poly.loop_indices:
            co = pil_mesh.vertices[pil_mesh.loops[loop_idx].vertex_index].co
            u = (math.atan2(co.y, co.x) / (2.0 * math.pi)) % 1.0
            uv_layer.data[loop_idx].uv = (u, co.z * 0.65)

    pil_obj = bpy.data.objects.new("Pillar_Wood", pil_mesh)
    pil_obj.location = Vector((px, py, 0.0))
    pil_obj.data.materials.append(mats["wood_pil"])
    link_obj(pil_obj, col)
    set_bevel(pil_obj, bevel_width=0.008, segments=2, smooth=False)

    def add_box(name, loc, size, mat, rot=(0, 0, 0), bevel=0.004, smooth=False, planar_uv=False, parent=None):
        b = bmesh.new()
        bmesh.ops.create_cube(b, size=1.0)
        bmesh.ops.scale(b, vec=size, verts=b.verts)
        m = bpy.data.meshes.new(name)
        b.to_mesh(m)
        b.free()
        if planar_uv:
            uv_l = m.uv_layers.new(name="UVMap")
            for p in m.polygons:
                for l_idx in p.loop_indices:
                    v = m.vertices[m.loops[l_idx].vertex_index].co
                    uv_l.data[l_idx].uv = ((v.x / size[0]) + 0.5, (v.z / size[2]) + 0.5)
        o = bpy.data.objects.new(name, m)
        o.location = Vector(loc)
        o.rotation_euler = Euler(rot, "XYZ")
        o.data.materials.append(mat)
        link_obj(o, col)
        set_bevel(o, bevel_width=bevel, segments=2, smooth=smooth)
        if parent is not None:
            o.parent = parent
        return o

    def add_cyl(name, loc, r1, r2, depth, mat, segs=16, rot=(0, 0, 0), bevel=0.002, smooth=True, parent=None):
        bc = bmesh.new()
        bmesh.ops.create_cone(bc, cap_ends=True, segments=segs, radius1=r1, radius2=r2, depth=depth)
        mc = bpy.data.meshes.new(name)
        bc.to_mesh(mc)
        bc.free()
        oc = bpy.data.objects.new(name, mc)
        oc.location = Vector(loc)
        oc.rotation_euler = Euler(rot, "XYZ")
        oc.data.materials.append(mat)
        link_obj(oc, col)
        set_bevel(oc, bevel_width=bevel, segments=2, smooth=smooth)
        if parent is not None:
            oc.parent = parent
        return oc

    # 2. Framed Hanging Landscape Painting on pillar (real 4-bar frame + recessed art + peg + V-wire)
    paint_pivot = bpy.data.objects.new("Pillar_Painting_Assembly", None)
    paint_pivot.location = Vector((px - 0.02, py - 0.185, 0.88))
    paint_pivot.rotation_euler = Euler((0, 0, math.radians(-8)), "XYZ")
    link_obj(paint_pivot, col)

    fw, fh = 0.28, 0.34
    add_box("Pillar_Painting_Back", (0, 0.008, 0), (fw, 0.014, fh), mats["canvas_frame"], bevel=0.002, parent=paint_pivot)
    add_box("Pillar_Painting_Art", (0, -0.002, 0), (fw - 0.04, 0.010, fh - 0.04), mats["painting_land"], bevel=0.001, planar_uv=True, parent=paint_pivot)
    add_box("Pillar_Painting_FrameT", (0, -0.006, fh * 0.5 - 0.012), (fw, 0.022, 0.024), mats["canvas_frame"], bevel=0.002, parent=paint_pivot)
    add_box("Pillar_Painting_FrameB", (0, -0.006, -fh * 0.5 + 0.012), (fw, 0.022, 0.024), mats["canvas_frame"], bevel=0.002, parent=paint_pivot)
    add_box("Pillar_Painting_FrameL", (-fw * 0.5 + 0.012, -0.006, 0), (0.024, 0.022, fh - 0.04), mats["canvas_frame"], bevel=0.002, parent=paint_pivot)
    add_box("Pillar_Painting_FrameR", (fw * 0.5 - 0.012, -0.006, 0), (0.024, 0.022, fh - 0.04), mats["canvas_frame"], bevel=0.002, parent=paint_pivot)
    # V-hanging wire & wooden nail peg
    add_cyl("Pillar_Painting_Peg", (0, 0.018, 0.255), 0.010, 0.008, 0.055, mats["wood_frame_dark"], segs=10, rot=(math.radians(90), 0, 0), parent=paint_pivot)
    add_cyl("Pillar_Painting_WireL", (-0.045, 0.002, 0.21), 0.003, 0.003, 0.125, mats["cord"], segs=8, rot=(0, math.radians(-42), 0), bevel=0.0, parent=paint_pivot)
    add_cyl("Pillar_Painting_WireR", (0.045, 0.002, 0.21), 0.003, 0.003, 0.125, mats["cord"], segs=8, rot=(0, math.radians(42), 0), bevel=0.0, parent=paint_pivot)

    # 3. Leaning Canvas Stack on Sand + Wooden Paintbrush beside it
    canvas_frame = add_box("Ground_Canvas_Frame", (0.66, -0.72, 0.23), (0.26, 0.032, 0.32), mats["canvas_frame"], rot=(math.radians(-12), math.radians(4), math.radians(24)), bevel=0.004)
    add_box("Ground_Canvas_Art", (0.0, -0.015, 0.0), (0.22, 0.012, 0.28), mats["painting_abst"], bevel=0.001, planar_uv=True, parent=canvas_frame)
    add_box("Ground_Canvas_BackBook", (0.70, -0.68, 0.21), (0.24, 0.022, 0.30), mats["wood_frame_dark"], rot=(math.radians(-16), math.radians(6), math.radians(28)), bevel=0.003)

    # 4. Intricate Golden Mandala/Dreamcatcher Hoop (inner) + Detailed Blue Bird Wind Chime (outer)
    hx, hy = 1.40, -0.24
    add_cyl("Chime_Hoop_Cord", (hx, hy, 1.47), 0.004, 0.004, 0.32, mats["cord"], segs=8, bevel=0.0)
    hoop_c = bpy.data.curves.new("Chime_Hoop_Curve", type="CURVE")
    hoop_c.dimensions = "3D"
    hoop_c.bevel_depth = 0.007
    sp = hoop_c.splines.new("NURBS")
    n_pts = 18
    sp.points.add(n_pts - 1)
    hr = 0.085
    hz = 1.28
    for i in range(n_pts):
        a = (i / float(n_pts)) * 2.0 * math.pi
        sp.points[i].co = (hx + hr * math.cos(a), hy, hz + hr * math.sin(a), 1.0)
    sp.use_cyclic_u = True
    hoop_obj = bpy.data.objects.new("Chime_Hoop_Ring", hoop_c)
    hoop_obj.data.materials.append(mats["hoop_gold"])
    link_obj(hoop_obj, col)

    # Intricate inner spokes + center bead inside the golden hoop
    for k in range(4):
        ang = k * math.pi / 4.0
        add_cyl(
            f"Chime_Hoop_Spoke_{k}",
            (hx, hy, hz),
            0.0022,
            0.0022,
            hr * 1.95,
            mats["hoop_gold"],
            segs=6,
            rot=(0, ang, 0),
            bevel=0.0,
        )
    add_cyl("Chime_Hoop_CenterBead", (hx, hy, hz), 0.015, 0.015, 0.014, mats["hoop_gold"], segs=12, rot=(math.radians(90), 0, 0), bevel=0.003)

    # Outer Blue Bird Mobile
    bx, by = 1.52, -0.46
    add_cyl("Mobile_Top_Cord", (bx, by, 1.33), 0.004, 0.004, 0.50, mats["cord"], segs=8, bevel=0.0)

    bird_pivot = bpy.data.objects.new("Mobile_Bird_Assembly", None)
    bird_pivot.location = Vector((bx, by, 1.07))
    bird_pivot.rotation_euler = Euler((0, math.radians(-8), math.radians(-12)), "XYZ")
    link_obj(bird_pivot, col)

    bm_b = bmesh.new()
    bmesh.ops.create_uvsphere(bm_b, u_segments=20, v_segments=14, radius=0.068)
    m_b = bpy.data.meshes.new("Mobile_Bird_Body")
    bm_b.to_mesh(m_b)
    bm_b.free()
    bird_body = bpy.data.objects.new("Mobile_Bird_Body", m_b)
    bird_body.scale = Vector((1.35, 0.85, 0.92))
    bird_body.data.materials.append(mats["bird_blue"])
    link_obj(bird_body, col)
    bird_body.parent = bird_pivot
    set_bevel(bird_body, bevel_width=0.0, smooth=True)

    # Bird head tuft, beak, layered wings, fanned tail, eyes
    add_box("Mobile_Bird_Tail", (0.11, 0.0, 0.025), (0.095, 0.024, 0.048), mats["bird_navy"], rot=(0, math.radians(-24), 0), bevel=0.006, smooth=True, parent=bird_pivot)
    add_box("Mobile_Bird_Crest", (-0.02, 0.0, 0.068), (0.045, 0.016, 0.026), mats["bird_navy"], rot=(0, math.radians(22), 0), bevel=0.005, smooth=True, parent=bird_pivot)
    add_cyl("Mobile_Bird_Beak", (-0.102, 0.0, 0.012), 0.018, 0.002, 0.055, mats["bead_yellow"], segs=10, rot=(0, math.radians(-95), 0), bevel=0.001, parent=bird_pivot)
    for side in (-1, 1):
        add_box(f"Mobile_Bird_Wing_{side}", (0.01, side * 0.056, 0.0), (0.080, 0.016, 0.046), mats["bird_belly"], rot=(0, math.radians(10), 0), bevel=0.006, smooth=True, parent=bird_pivot)
        add_cyl(f"Mobile_Bird_Eye_{side}", (-0.058, side * 0.044, 0.028), 0.009, 0.009, 0.008, mats["cord"], segs=10, rot=(math.radians(90), 0, 0), bevel=0.002, parent=bird_pivot)

    # Lower mobile cord + 3 geometric beads + tiny gold spacers
    add_cyl("Mobile_Bottom_Cord", (bx, by, 0.78), 0.004, 0.004, 0.56, mats["cord"], segs=8, bevel=0.0)
    add_box("Mobile_Bead_Red", (bx, by, 0.88), (0.072, 0.072, 0.072), mats["bead_red"], rot=(math.radians(45), math.radians(35), math.radians(15)), bevel=0.006)
    add_cyl("Mobile_Bead_Yellow", (bx, by, 0.72), 0.054, 0.054, 0.068, mats["bead_yellow"], segs=6, rot=(math.radians(18), math.radians(12), 0), bevel=0.005, smooth=False)
    add_box("Mobile_Bead_Blue", (bx, by, 0.56), (0.064, 0.064, 0.082), mats["bead_blue"], rot=(math.radians(38), math.radians(40), math.radians(20)), bevel=0.006)
    for idx, bz in enumerate((0.96, 0.80, 0.64)):
        add_cyl(f"Mobile_Spacer_{idx}", (bx, by, bz), 0.011, 0.011, 0.014, mats["hoop_gold"], segs=10, bevel=0.002)


def setup_lighting_and_cameras(col):
    """Set up studio lighting, AgX color management, and 5 turnaround cameras."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.eevee.taa_render_samples = 64

    world = bpy.data.worlds.new("StudioWorld_White")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.94, 0.94, 0.95, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    sun_d = bpy.data.lights.new("KeySun", type="SUN")
    sun_d.energy = 3.2
    sun_d.angle = math.radians(14)
    sun_d.color = (1.0, 0.97, 0.92)
    sun_o = bpy.data.objects.new("KeySun", sun_d)
    sun_o.rotation_euler = Euler((math.radians(44), math.radians(-22), math.radians(-38)), "XYZ")
    link_obj(sun_o, col)

    fill_d = bpy.data.lights.new("FillArea", type="AREA")
    fill_d.energy = 110.0
    fill_d.size = 4.5
    fill_d.color = (0.90, 0.94, 1.0)
    fill_o = bpy.data.objects.new("FillArea", fill_d)
    fill_o.location = Vector((-3.5, -3.5, 3.0))
    fill_o.rotation_euler = Euler((math.radians(58), 0, math.radians(-45)), "XYZ")
    link_obj(fill_o, col)

    rim_d = bpy.data.lights.new("RimArea", type="AREA")
    rim_d.energy = 120.0
    rim_d.size = 3.5
    rim_o = bpy.data.objects.new("RimArea", rim_d)
    rim_o.location = Vector((2.5, 3.8, 3.0))
    rim_o.rotation_euler = Euler((math.radians(-60), 0, math.radians(-145)), "XYZ")
    link_obj(rim_o, col)

    target = Vector((0.08, -0.05, 0.82))

    def add_cam(name, loc, ortho=False, ortho_scale=3.8, lens=48.0, target_override=None):
        cd = bpy.data.cameras.new(name)
        if ortho:
            cd.type = "ORTHO"
            cd.ortho_scale = ortho_scale
        else:
            cd.lens = lens
        cam = bpy.data.objects.new(name, cd)
        cam.location = Vector(loc)
        aim = target_override if target_override is not None else target
        cam.rotation_euler = (aim - cam.location).to_track_quat("-Z", "Y").to_euler()
        link_obj(cam, col)
        return cam

    cams = {
        "cam_3quarter": add_cam("Cam_3Quarter", (2.4, -4.4, 2.05), ortho=False, lens=46.0),
        "cam_front": add_cam("Cam_Front", (0.08, -5.5, 0.96), ortho=True, ortho_scale=4.2, target_override=Vector((0.08, 0.0, 0.96))),
        "cam_side": add_cam("Cam_Side", (-5.5, 0.0, 0.96), ortho=True, ortho_scale=3.8, target_override=Vector((0.0, 0.0, 0.96))),
        "cam_back": add_cam("Cam_Back", (0.08, 5.5, 0.96), ortho=True, ortho_scale=4.2, target_override=Vector((0.08, 0.0, 0.96))),
        "cam_bottom": add_cam("Cam_Bottom", (0.08, -1.6, -4.8), ortho=True, ortho_scale=4.0, target_override=Vector((0.08, 0.0, 0.4))),
    }
    scene.camera = cams["cam_3quarter"]
    return cams


def main():
    clear_scene()
    os.makedirs(RENDER_DIR, exist_ok=True)

    mats = create_materials()

    col_sand = get_or_create_collection("01_Base_SandIsland")
    col_cottage = get_or_create_collection("02_Cottage_Body")
    col_roof = get_or_create_collection("03_Palette_Roof")
    col_decor = get_or_create_collection("04_Pillar_And_Decor")
    col_studio = get_or_create_collection("05_Studio_Lights_Cameras")

    build_sand_island(col_sand, mats)
    build_cottage_body(col_cottage, mats)
    build_palette_roof(col_roof, mats)
    build_pillar_and_decor(col_decor, mats)
    cams = setup_lighting_and_cameras(col_studio)

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    print(f"Saved blend: {BLEND_PATH}")

    bpy.ops.object.select_all(action="DESELECT")
    for c in (col_sand, col_cottage, col_roof, col_decor):
        for o in c.objects:
            o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=GLB_PATH, use_selection=True, export_format="GLB")
    print(f"Exported GLB: {GLB_PATH}")

    scene = bpy.context.scene
    for key, cam in cams.items():
        scene.camera = cam
        out_png = os.path.join(RENDER_DIR, f"{key}.png")
        scene.render.filepath = out_png
        bpy.ops.render.render(write_still=True)
        print(f"Rendered: {out_png}")

    scene.camera = cams["cam_3quarter"]
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)


if __name__ == "__main__":
    main()
