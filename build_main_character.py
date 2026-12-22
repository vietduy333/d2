"""
DAU Fishing — Main Character ("Cậu Bé Áo Polo Đỏ") — Lightweight Idle_Breathing Edition
Automated Blender 5.3+ Build, Minimal Rig, Floor-Locked Idle_Breathing Loop, Render & Export Script.

Run in background mode:
    blender --background --python build_main_character.py

Outputs (strictly inside this script's folder — zero overwrites to parent folder):
    1. build_main_character.py
    2. main_character.blend
    3. main_character.glb        (< 1.5MB, export_yup=True, export_apply=False, Idle_Breathing NLA)
    4. preview_main_character.png (1024x1024, white bg, Standard, 50mm auto-framed ~75%, Front + 3/4)

Coordinate System:
    Blender Space : Right-Handed, +Z Up, -Y Forward, +X Character Left, 1 Unit = 1 Meter
    glTF Export   : export_yup=True -> Right-Handed, +Y Up, +Z Forward, +X Character Left
"""

import os
import math
import json
import struct
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion

# =============================================================================
# 1. GLOBAL CONSTANTS & SINGLE SOURCE OF TRUTH COLOR PALETTE (sRGB HEX)
# =============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

OUT_BLEND = os.path.join(SCRIPT_DIR, "main_character.blend")
OUT_GLB = os.path.join(SCRIPT_DIR, "main_character.glb")
OUT_PREVIEW = os.path.join(SCRIPT_DIR, "preview_main_character.png")

PALETTE_HEX = {
    "polo_red":   "#CC4A43",  # Cell 0: (204,  74,  67)
    "skin":       "#F5CBB2",  # Cell 1: (245, 203, 178)
    "pants":      "#2B2D2F",  # Cell 2: ( 43,  45,  47)
    "boot_upper": "#4E3F36",  # Cell 3: ( 78,  63,  54)
    "boot_sole":  "#332923",  # Cell 4: ( 51,  41,  35)
    "blush":      "#E6A197",  # Cell 5: (230, 161, 151)
    "features":   "#1E1E1E",  # Cell 6: ( 30,  30,  30)
}

PALETTE_CELL_INDEX = {
    "polo_red":   0,
    "skin":       1,
    "pants":      2,
    "boot_upper": 3,
    "boot_sole":  4,
    "blush":      5,
    "features":   6,
}

# Target chibi big-head heavy proportions (meters)
TOTAL_HEIGHT = 1.080
ARM_HALF_SPAN = 0.465       # Compact chubby chibi arms (Rest T-Pose wingspan = 0.930 m)
BOOT_INNER_X = 0.032        # Balanced sturdy chibi leg gap (~0.064 m)
BOOT_CENTER_X = 0.098
SHOULDER_Z = 0.580

FPS = 30
IDLE_FRAMES = 60            # 60-frame seamless loop (frames 1..61)


def hex_to_srgb_rgb(hex_str):
    h = hex_str.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def srgb_channel_to_linear(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str, alpha=1.0):
    r, g, b = hex_to_srgb_rgb(hex_str)
    return (
        srgb_channel_to_linear(r),
        srgb_channel_to_linear(g),
        srgb_channel_to_linear(b),
        alpha,
    )


def palette_cell_uv_bounds(cell_idx):
    """Return safe inner UV bounds with >=16px padding on each 128x256 cell of 512x512 palette."""
    col = cell_idx % 4
    row = 1 - (cell_idx // 4)
    u0 = col / 4.0 + (16.0 / 512.0)
    u1 = (col + 1) / 4.0 - (16.0 / 512.0)
    v0 = row / 2.0 + (16.0 / 512.0)
    v1 = (row + 1) / 2.0 - (16.0 / 512.0)
    return u0, v0, u1, v1


# =============================================================================
# 2. SCENE RESET & COLOR MANAGEMENT (STRICT STANDARD — NO AGX / FILMIC)
# =============================================================================

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.fps = FPS
    scene.render.fps_base = 1.0

    # Mandatory Standard View Transform so rendered sRGB matches exact HEX swatches
    scene.view_settings.view_transform = 'Standard'
    try:
        scene.view_settings.look = 'None'
    except Exception:
        pass
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.display_settings.display_device = 'sRGB'
    scene.sequencer_colorspace_settings.name = 'sRGB'
    return scene


# =============================================================================
# 3. PACKED TEXTURES (PALETTE + FACE ATLAS) & 2 MATTE VINYL MATERIALS
# =============================================================================

def pack_numpy_rgba_as_image(name, arr_srgb_rgba, keep_path=None):
    """
    Create a Blender sRGB PNG Image from an (H, W, 4) float32 sRGB array in [0, 1],
    pack it directly into the .blend file, and remove any temporary staging file if keep_path is None.
    """
    h, w, _ = arr_srgb_rgba.shape
    tmp_path = keep_path if keep_path else os.path.join(SCRIPT_DIR, f"_tmp_{name}")
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = 'sRGB'
    flipped = np.flipud(arr_srgb_rgba).astype(np.float32)
    img.pixels.foreach_set(flipped.ravel())
    img.filepath_raw = tmp_path
    img.file_format = 'PNG'
    img.save()
    img.reload()
    img.pack()
    if keep_path is None and os.path.exists(tmp_path):
        os.remove(tmp_path)
    return img


def generate_palette_texture():
    """Generate 512x512 4x2 solid color swatch palette (exact sRGB HEX) and pack into .blend."""
    w, h = 512, 512
    arr = np.ones((h, w, 4), dtype=np.float32)
    for key, idx in PALETTE_CELL_INDEX.items():
        col = idx % 4
        row = idx // 4
        x0, x1 = col * 128, (col + 1) * 128
        y0, y1 = row * 256, (row + 1) * 256
        r, g, b = hex_to_srgb_rgb(PALETTE_HEX[key])
        arr[y0:y1, x0:x1, 0] = r
        arr[y0:y1, x0:x1, 1] = g
        arr[y0:y1, x0:x1, 2] = b
        arr[y0:y1, x0:x1, 3] = 1.0
    return pack_numpy_rgba_as_image("palette_main_chr.png", arr, keep_path=None)


def _sdf_capsule(px, py, ax, ay, bx, by, r):
    pax = px - ax
    pay = py - ay
    bax = bx - ax
    bay = by - ay
    denom = bax * bax + bay * bay + 1e-12
    h = np.clip((pax * bax + pay * bay) / denom, 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    return np.sqrt(dx * dx + dy * dy) - r


def _sdf_ellipse(px, py, cx, cy, rx, ry):
    nx = (px - cx) / rx
    ny = (py - cy) / ry
    k0 = np.sqrt(nx * nx + ny * ny + 1e-12)
    return (k0 - 1.0) * min(rx, ry)


def _sdf_arc(px, py, cx, cy, radius, ang_start, ang_end, thickness):
    d = np.full_like(px, 1e6)
    steps = 16
    angles = np.linspace(ang_start, ang_end, steps + 1)
    for i in range(steps):
        ax = cx + radius * math.cos(angles[i])
        ay = cy + radius * math.sin(angles[i])
        bx = cx + radius * math.cos(angles[i + 1])
        by = cy + radius * math.sin(angles[i + 1])
        d = np.minimum(d, _sdf_capsule(px, py, ax, ay, bx, by, thickness))
    return d


def _alpha_from_sdf(sdf, aa=0.012):
    return np.clip(0.5 - sdf / aa, 0.0, 1.0)


def _paint_tile(atlas, tile_idx, rgb_srgb, alpha_mask):
    col = tile_idx % 4
    row = tile_idx // 4
    x0, x1 = col * 256, (col + 1) * 256
    y0, y1 = row * 256, (row + 1) * 256
    tile = atlas[y0:y1, x0:x1]
    a = np.clip(alpha_mask, 0.0, 1.0)
    out_a = a + tile[:, :, 3] * (1.0 - a)
    safe_a = np.maximum(out_a, 1e-6)
    for c in range(3):
        tile[:, :, c] = (rgb_srgb[c] * a + tile[:, :, c] * tile[:, :, 3] * (1.0 - a)) / safe_a
    tile[:, :, 3] = out_a


def generate_face_atlas_texture():
    """
    Generate 1024x512 RGBA transparent facial atlas (4x2 tiles of 256x256) packed into .blend:
      Tile 0: grumpy_default (matching anh1.jpg & anh2.jpg)
      Tile 1: blink | Tile 2: happy_smile | Tile 3: pull_effort | Tile 4: surprised | Tile 5: lose_sad
      Tile 6: cheek_blush (soft radial #E6A197 for Face_Blush_Decal)
    """
    w, h = 1024, 512
    atlas = np.zeros((h, w, 4), dtype=np.float32)

    feat_rgb = hex_to_srgb_rgb(PALETTE_HEX["features"])
    blush_rgb = hex_to_srgb_rgb(PALETTE_HEX["blush"])

    xs = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
    ys = np.linspace(1.0, -1.0, 256, dtype=np.float32)
    px, py = np.meshgrid(xs, ys)

    # Tile 0: grumpy_default
    d_eye_l = _sdf_ellipse(px, py, -0.43, 0.04, 0.096, 0.148)
    d_eye_r = _sdf_ellipse(px, py, +0.43, 0.04, 0.096, 0.148)
    d_brow_l = _sdf_capsule(px, py, -0.62, 0.42, -0.25, 0.23, 0.058)
    d_brow_r = _sdf_capsule(px, py, +0.62, 0.42, +0.25, 0.23, 0.058)
    d_mouth_0 = _sdf_arc(px, py, 0.0, -0.84, 0.48, math.radians(62), math.radians(118), 0.048)
    d0 = np.minimum.reduce([d_eye_l, d_eye_r, d_brow_l, d_brow_r, d_mouth_0])
    _paint_tile(atlas, 0, feat_rgb, _alpha_from_sdf(d0))

    # Tile 1: blink
    d_blink_l = _sdf_arc(px, py, -0.40, 0.14, 0.17, math.radians(225), math.radians(315), 0.040)
    d_blink_r = _sdf_arc(px, py, +0.40, 0.14, 0.17, math.radians(225), math.radians(315), 0.040)
    d1 = np.minimum.reduce([d_blink_l, d_blink_r, d_brow_l, d_brow_r, d_mouth_0])
    _paint_tile(atlas, 1, feat_rgb, _alpha_from_sdf(d1))

    # Tile 2: happy_smile
    d_h_eye_l = _sdf_arc(px, py, -0.40, -0.02, 0.15, math.radians(40), math.radians(140), 0.042)
    d_h_eye_r = _sdf_arc(px, py, +0.40, -0.02, 0.15, math.radians(40), math.radians(140), 0.042)
    d_h_brow_l = _sdf_arc(px, py, -0.40, 0.20, 0.18, math.radians(55), math.radians(125), 0.038)
    d_h_brow_r = _sdf_arc(px, py, +0.40, 0.20, 0.18, math.radians(55), math.radians(125), 0.038)
    d_smile = _sdf_arc(px, py, 0.0, -0.08, 0.38, math.radians(235), math.radians(305), 0.042)
    d2 = np.minimum.reduce([d_h_eye_l, d_h_eye_r, d_h_brow_l, d_h_brow_r, d_smile])
    _paint_tile(atlas, 2, feat_rgb, _alpha_from_sdf(d2))

    # Tile 3: pull_effort
    d_pe_l1 = _sdf_capsule(px, py, -0.48, 0.16, -0.26, 0.06, 0.040)
    d_pe_l2 = _sdf_capsule(px, py, -0.48, -0.04, -0.26, 0.06, 0.040)
    d_pe_r1 = _sdf_capsule(px, py, +0.48, 0.16, +0.26, 0.06, 0.040)
    d_pe_r2 = _sdf_capsule(px, py, +0.48, -0.04, +0.26, 0.06, 0.040)
    d_pe_m = _sdf_capsule(px, py, -0.20, -0.36, +0.20, -0.36, 0.044)
    d3 = np.minimum.reduce([d_pe_l1, d_pe_l2, d_pe_r1, d_pe_r2, d_brow_l, d_brow_r, d_pe_m])
    _paint_tile(atlas, 3, feat_rgb, _alpha_from_sdf(d3))

    # Tile 4: surprised
    d_s_eye_l = _sdf_ellipse(px, py, -0.40, 0.06, 0.10, 0.145)
    d_s_eye_r = _sdf_ellipse(px, py, +0.40, 0.06, 0.10, 0.145)
    d_s_mouth = _sdf_ellipse(px, py, 0.0, -0.38, 0.11, 0.13)
    d4 = np.minimum.reduce([d_s_eye_l, d_s_eye_r, d_h_brow_l, d_h_brow_r, d_s_mouth])
    _paint_tile(atlas, 4, feat_rgb, _alpha_from_sdf(d4))

    # Tile 5: lose_sad
    d_l_brow_l = _sdf_capsule(px, py, -0.58, 0.22, -0.24, 0.36, 0.044)
    d_l_brow_r = _sdf_capsule(px, py, +0.58, 0.22, +0.24, 0.36, 0.044)
    d_l_mouth = _sdf_arc(px, py, 0.0, -0.70, 0.38, math.radians(55), math.radians(125), 0.042)
    d5 = np.minimum.reduce([d_eye_l, d_eye_r, d_l_brow_l, d_l_brow_r, d_l_mouth])
    _paint_tile(atlas, 5, feat_rgb, _alpha_from_sdf(d5))

    # Tile 6: cheek_blush (soft radial feathered circle #E6A197)
    r_blush = np.sqrt(px * px + py * py)
    blush_alpha = np.clip((0.92 - r_blush) / 0.36, 0.0, 1.0)
    blush_alpha = blush_alpha * blush_alpha * (3.0 - 2.0 * blush_alpha) * 0.96
    _paint_tile(atlas, 6, blush_rgb, blush_alpha)

    return pack_numpy_rgba_as_image("face_atlas_main_chr.png", atlas, keep_path=None)


def create_materials(palette_img, face_atlas_img):
    """Create exactly 2 Matte Vinyl materials (Roughness=0.90, Metallic=0.00, Specular=0.15, Backface Culling ON)."""
    # 1. M_MainCharacter_Matte
    mat_body = bpy.data.materials.new("M_MainCharacter_Matte")
    if mat_body.node_tree is None:
        mat_body.use_nodes = True
    mat_body.use_backface_culling = True
    nt = mat_body.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = palette_img
    tex.interpolation = 'Closest'
    tex.extension = 'EXTEND'

    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Metallic"].default_value = 0.00
    bsdf.inputs["Specular IOR Level"].default_value = 0.15

    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # 2. M_MainCharacter_FaceDecal
    mat_face = bpy.data.materials.new("M_MainCharacter_FaceDecal")
    if mat_face.node_tree is None:
        mat_face.use_nodes = True
    mat_face.use_backface_culling = True
    if hasattr(mat_face, "surface_render_method"):
        mat_face.surface_render_method = 'BLENDED'
    nt2 = mat_face.node_tree
    nt2.nodes.clear()

    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    bsdf2 = nt2.nodes.new("ShaderNodeBsdfPrincipled")
    tex2 = nt2.nodes.new("ShaderNodeTexImage")
    tex2.image = face_atlas_img
    tex2.interpolation = 'Linear'
    tex2.extension = 'CLIP'

    bsdf2.inputs["Roughness"].default_value = 0.90
    bsdf2.inputs["Metallic"].default_value = 0.00
    bsdf2.inputs["Specular IOR Level"].default_value = 0.15

    nt2.links.new(tex2.outputs["Color"], bsdf2.inputs["Base Color"])
    nt2.links.new(tex2.outputs["Alpha"], bsdf2.inputs["Alpha"])
    nt2.links.new(bsdf2.outputs["BSDF"], out2.inputs["Surface"])

    return mat_body, mat_face


# =============================================================================
# 4. BMESH UTILITIES (100% ALL-QUAD WATERTIGHT MANIFOLD)
# =============================================================================

def extrude_clean(bm, seed_faces):
    """Watertight face-region extrusion that deletes old interior caps, wire edges, and loose verts."""
    res = bmesh.ops.extrude_face_region(bm, geom=seed_faces)
    new_faces = [g for g in res["geom"] if isinstance(g, bmesh.types.BMFace)]
    bmesh.ops.delete(bm, geom=seed_faces, context='FACES_ONLY')
    wire_edges = [e for e in bm.edges if len(e.link_faces) == 0]
    if wire_edges:
        bmesh.ops.delete(bm, geom=wire_edges, context='EDGES')
    loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')
    return new_faces


def assign_uv_palette_cell(bm, faces, cell_key):
    uv_layer = bm.loops.layers.uv.verify()
    u0, v0, u1, v1 = palette_cell_uv_bounds(PALETTE_CELL_INDEX[cell_key])
    uc = 0.5 * (u0 + u1)
    vc = 0.5 * (v0 + v1)
    du, dv = 0.02, 0.02
    for f in faces:
        n = len(f.loops)
        for i, loop in enumerate(f.loops):
            ang = 2.0 * math.pi * i / n
            loop[uv_layer].uv = (uc + du * math.cos(ang), vc + dv * math.sin(ang))


def finalize_mesh_object(name, bm, material, smooth=True, recalc_normals=True):
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.0001)
    wire_edges = [e for e in bm.edges if len(e.link_faces) == 0]
    if wire_edges:
        bmesh.ops.delete(bm, geom=wire_edges, context='EDGES')
    loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')
    if recalc_normals:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def square_to_disc(u, v):
    x = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v))
    y = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
    return x, y


def build_grid_cap_loft(slices, grid_n=4, flip_caps=False):
    """Build a 100% ALL-QUAD watertight closed manifold mesh from parametric slices."""
    bm = bmesh.new()
    n = grid_n

    perim_uv = []
    for i in range(n):
        perim_uv.append((-1.0 + 2.0 * i / n, -1.0))
    for i in range(n):
        perim_uv.append((1.0, -1.0 + 2.0 * i / n))
    for i in range(n):
        perim_uv.append((1.0 - 2.0 * i / n, 1.0))
    for i in range(n):
        perim_uv.append((-1.0, 1.0 - 2.0 * i / n))
    ring_len = len(perim_uv)

    def make_cap_grid(slice_fn):
        grid = [[None] * (n + 1) for _ in range(n + 1)]
        for iy in range(n + 1):
            v = -1.0 + 2.0 * iy / n
            for ix in range(n + 1):
                u = -1.0 + 2.0 * ix / n
                grid[iy][ix] = bm.verts.new(slice_fn(u, v))
        return grid

    def grid_perimeter(grid):
        ring = []
        for i in range(n):
            ring.append(grid[0][i])
        for i in range(n):
            ring.append(grid[i][n])
        for i in range(n):
            ring.append(grid[n][n - i])
        for i in range(n):
            ring.append(grid[n - i][0])
        return ring

    bot_grid = make_cap_grid(slices[0])
    for iy in range(n):
        for ix in range(n):
            vs = [bot_grid[iy][ix], bot_grid[iy + 1][ix], bot_grid[iy + 1][ix + 1], bot_grid[iy][ix + 1]]
            if flip_caps:
                vs.reverse()
            bm.faces.new(vs)
    rings = [grid_perimeter(bot_grid)]

    for s_idx in range(1, len(slices) - 1):
        fn = slices[s_idx]
        rings.append([bm.verts.new(fn(u, v)) for (u, v) in perim_uv])

    top_grid = make_cap_grid(slices[-1])
    for iy in range(n):
        for ix in range(n):
            vs = [top_grid[iy][ix], top_grid[iy][ix + 1], top_grid[iy + 1][ix + 1], top_grid[iy + 1][ix]]
            if flip_caps:
                vs.reverse()
            bm.faces.new(vs)
    rings.append(grid_perimeter(top_grid))

    for r_idx in range(len(rings) - 1):
        r0, r1 = rings[r_idx], rings[r_idx + 1]
        for k in range(ring_len):
            k2 = (k + 1) % ring_len
            vs = [r0[k], r0[k2], r1[k2], r1[k]]
            if flip_caps:
                vs.reverse()
            bm.faces.new(vs)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


# =============================================================================
# 5. CHARACTER PART BUILDERS (REFINED CHIBI SILHOUETTE MATCHING REF/)
# =============================================================================

def build_head_and_ears(mat_body):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=7, use_grid_fill=True)

    head_center_z = 0.878   # Wide plump head nestled directly atop polo collar (crown = 1.080m)
    rx = 0.218
    ry = 0.204
    rz = 0.202

    for v in bm.verts:
        p = v.co.normalized()
        cheek_bell = math.exp(-((p.z + 0.32) / 0.40) ** 2)
        side_scale = 1.0 + 0.085 * cheek_bell
        jaw_full = 1.0 + 0.075 * max(0.0, -p.z - 0.30) * (1.0 - max(0.0, -p.z - 0.80))
        x = p.x * rx * side_scale * jaw_full
        y = p.y * ry * (1.0 + 0.050 * cheek_bell) * jaw_full
        z_curve = p.z * rz
        if p.z < -0.58:
            z_curve = -0.58 * rz + (p.z + 0.58) * rz * 0.86
        v.co = Vector((x, y, head_center_z + z_curve))

    # Concealed short watertight inner neck plug tucked inside polo collar
    bm.faces.ensure_lookup_table()
    neck_faces = [
        f for f in bm.faces
        if f.calc_center_median().z < 0.712 and abs(f.calc_center_median().x) < 0.068 and abs(f.calc_center_median().y) < 0.068
    ]
    if neck_faces:
        ext_f1 = extrude_clean(bm, neck_faces)
        for v in {v for f in ext_f1 for v in f.verts}:
            v.co.x *= 0.78
            v.co.y *= 0.78
            v.co.z = 0.674
        ext_f2 = extrude_clean(bm, ext_f1)
        for v in {v for f in ext_f2 for v in f.verts}:
            v.co.x *= 0.88
            v.co.y *= 0.88
            v.co.z = 0.648

    max_z = max(v.co.z for v in bm.verts)
    dz = TOTAL_HEIGHT - max_z
    for v in bm.verts:
        if v.co.z > 0.684:
            v.co.z += dz

    assign_uv_palette_cell(bm, bm.faces[:], "skin")
    head_obj = finalize_mesh_object("Head_Geo", bm, mat_body, smooth=True)

    # Thick semicircular rounded ears embedded >= 0.025m inside Head_Geo
    ears = []
    for side_name, sign in (("Ear_L", +1.0), ("Ear_R", -1.0)):
        ebm = bmesh.new()
        bmesh.ops.create_cube(ebm, size=2.0)
        bmesh.ops.subdivide_edges(ebm, edges=ebm.edges[:], cuts=3, use_grid_fill=True)
        for v in ebm.verts:
            p = v.co.normalized()
            v.co = Vector((
                sign * (0.222 + p.x * 0.036),
                0.012 + p.y * 0.029,
                0.854 + p.z * 0.041,
            ))
        assign_uv_palette_cell(ebm, ebm.faces[:], "skin")
        ears.append(finalize_mesh_object(side_name, ebm, mat_body, smooth=True))

    return head_obj, ears[0], ears[1]


def build_face_decals(head_obj, mat_face):
    """Curved quad decal patches conforming to Head_Geo with exact +0.003m normal offset and Cast Shadow OFF."""
    deps = bpy.context.evaluated_depsgraph_get()
    head_eval = head_obj.evaluated_get(deps)
    offset = 0.003

    def project_patch(bm, uv_layer, nx, nz, x_range, z_range, u_bounds, v_bounds):
        x0, x1 = x_range
        z0, z1 = z_range
        u0, u1 = u_bounds
        v0, v1 = v_bounds

        grid = [[None] * (nx + 1) for _ in range(nz + 1)]
        for iz in range(nz + 1):
            z_val = z0 + (z1 - z0) * (iz / nz)
            for ix in range(nx + 1):
                x_val = x0 + (x1 - x0) * (ix / nx)
                hit, loc, norm, _ = head_eval.ray_cast(Vector((x_val, -0.50, z_val)), Vector((0.0, 1.0, 0.0)))
                if not hit:
                    _, loc, norm, _ = head_eval.closest_point_on_mesh(Vector((x_val, -0.22, z_val)))
                grid[iz][ix] = bm.verts.new(loc + norm.normalized() * offset)

        for iz in range(nz):
            for ix in range(nx):
                f = bm.faces.new([grid[iz][ix], grid[iz][ix + 1], grid[iz + 1][ix + 1], grid[iz + 1][ix]])
                uvs = [
                    (u0 + (u1 - u0) * (ix / nx),       v0 + (v1 - v0) * (iz / nz)),
                    (u0 + (u1 - u0) * ((ix + 1) / nx), v0 + (v1 - v0) * (iz / nz)),
                    (u0 + (u1 - u0) * ((ix + 1) / nx), v0 + (v1 - v0) * ((iz + 1) / nz)),
                    (u0 + (u1 - u0) * (ix / nx),       v0 + (v1 - v0) * ((iz + 1) / nz)),
                ]
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv

    def orient_outward_front(bm):
        bm.normal_update()
        for f in bm.faces:
            if f.normal.y > 0.0:
                f.normal_flip()
        bm.normal_update()

    # Face_Features_Decal -> Tile 0 (#1E1E1E)
    bm_feat = bmesh.new()
    uv_feat = bm_feat.loops.layers.uv.verify()
    project_patch(bm_feat, uv_feat, 8, 6, (-0.122, 0.122), (0.762, 0.936), (0.002, 0.248), (0.502, 0.998))
    orient_outward_front(bm_feat)
    feat_obj = finalize_mesh_object("Face_Features_Decal", bm_feat, mat_face, smooth=True, recalc_normals=False)
    feat_obj.visible_shadow = False

    # Face_Blush_Decal -> Tile 6 (#E6A197 soft radial cheeks)
    bm_blush = bmesh.new()
    uv_blush = bm_blush.loops.layers.uv.verify()
    project_patch(bm_blush, uv_blush, 6, 6, (0.092, 0.172), (0.746, 0.826), (0.502, 0.748), (0.002, 0.498))
    project_patch(bm_blush, uv_blush, 6, 6, (-0.172, -0.092), (0.746, 0.826), (0.502, 0.748), (0.002, 0.498))
    orient_outward_front(bm_blush)
    for v in feat_obj.data.vertices:
        v.co.y -= 0.0003
    blush_obj = finalize_mesh_object("Face_Blush_Decal", bm_blush, mat_face, smooth=True, recalc_normals=False)
    blush_obj.visible_shadow = False

    return blush_obj, feat_obj


def build_torso_polo(mat_body):
    torso_profile = [
        (0.288, 0.184, 0.160, 0.152, -0.008),
        (0.280, 0.214, 0.186, 0.172, -0.010),  # Inward-tucked beveled hem
        (0.287, 0.224, 0.194, 0.179, -0.011),
        (0.296, 0.228, 0.198, 0.182, -0.012),
        (0.304, 0.229, 0.200, 0.183, -0.012),
        (0.352, 0.240, 0.210, 0.186, -0.013),
        (0.412, 0.244, 0.214, 0.188, -0.013),  # Evenly rounded mid-belly
        (0.472, 0.238, 0.206, 0.185, -0.011),
        (0.520, 0.226, 0.190, 0.178, -0.008),
        (0.558, 0.218, 0.180, 0.172, -0.006),
        (0.596, 0.210, 0.170, 0.166, -0.004),
        (0.636, 0.196, 0.156, 0.154, -0.002),
        (0.668, 0.158, 0.134, 0.132,  0.000),
        (0.680, 0.106, 0.100, 0.100,  0.000),
    ]

    def make_torso_slice(z, rx, ry_f, ry_b, yc):
        def fn(u, v):
            dx, dy = square_to_disc(u, v)
            ry = ry_f if dy < 0.0 else ry_b
            return Vector((dx * rx, yc + dy * ry, z))
        return fn

    bm = build_grid_cap_loft([make_torso_slice(*row) for row in torso_profile], grid_n=4)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    # Integrated chubby short sleeves with 3 shoulder edge loops & beveled cuffs
    for sign in (+1.0, -1.0):
        sleeve_seed = [
            f for f in bm.faces
            if sign * f.calc_center_median().x > 0.175 and abs(f.calc_center_median().y) < 0.110 and 0.525 < f.calc_center_median().z < 0.625
        ]
        cur_faces = sleeve_seed
        bmesh.ops.inset_region(bm, faces=cur_faces, thickness=0.008, depth=0.004, use_boundary=True, use_even_offset=True)

        def shape_sleeve_ring(faces_list, target_x, rad_y, rad_z, z_center=SHOULDER_Z, y_center=-0.004):
            verts = {v for f in faces_list for v in f.verts}
            b_verts = set()
            for f in faces_list:
                for e in f.edges:
                    if sum(1 for lf in e.link_faces if lf in faces_list) == 1:
                        b_verts.add(e.verts[0])
                        b_verts.add(e.verts[1])
            for v in verts:
                dy = v.co.y - y_center
                dz = v.co.z - z_center
                ang = math.atan2(dz, dy)
                if v in b_verts:
                    v.co = Vector((target_x, y_center + math.cos(ang) * rad_y, z_center + math.sin(ang) * rad_z))
                else:
                    scale = min(1.0, math.hypot(dy, dz) / max(0.055, rad_y)) * 0.45
                    v.co = Vector((target_x, y_center + math.cos(ang) * rad_y * scale, z_center + math.sin(ang) * rad_z * scale))

        sleeve_steps = [
            (0.224, 0.072, 0.072),
            (0.246, 0.068, 0.068),
            (0.272, 0.065, 0.065),
            (0.292, 0.064, 0.064),
            (0.298, 0.066, 0.066),
            (0.301, 0.063, 0.063),
            (0.299, 0.056, 0.056),
            (0.268, 0.052, 0.052),
        ]
        for x_abs, ry_s, rz_s in sleeve_steps:
            cur_faces = extrude_clean(bm, cur_faces)
            shape_sleeve_ring(cur_faces, sign * x_abs, ry_s, rz_s)

    # Folded polo collar hugging base of head with crisp front V-notch
    col_segs = 28
    prof_pts = [
        (0.000,  0.000),
        (0.000,  0.018),
        (0.006,  0.023),
        (0.015,  0.021),
        (0.028,  0.006),
        (0.036, -0.012),
        (0.030, -0.017),
        (0.012, -0.008),
    ]
    n_prof = len(prof_pts)
    col_rings = []
    for i in range(col_segs):
        ang = 2.0 * math.pi * i / col_segs
        a_sym = ang if ang <= math.pi else ang - 2.0 * math.pi
        sin_a, cos_a = math.sin(ang), math.cos(ang)
        front_factor = max(0.0, cos_a)
        v_dip = math.exp(-(a_sym / 0.21) ** 2)
        lapel_wing = math.exp(-((abs(a_sym) - 0.50) / 0.30) ** 2)

        base_rx = 0.106 + 0.008 * lapel_wing
        base_ry = 0.102 + 0.008 * front_factor
        base_z = 0.674 - 0.036 * v_dip - 0.010 * lapel_wing
        dir_x, dir_y = sin_a, -cos_a

        ring = []
        for idx_p, (r_out, z_off) in enumerate(prof_pts):
            flap_scale = 1.0 + 0.72 * lapel_wing - 0.72 * v_dip
            z_drop = -0.020 * lapel_wing if idx_p in (4, 5, 6) else 0.0
            z_scale = 1.0 - 0.42 * v_dip
            r_eff = r_out * flap_scale
            ring.append(bm.verts.new(Vector((
                dir_x * (base_rx + r_eff),
                dir_y * (base_ry + r_eff),
                min(0.692, base_z + z_off * z_scale + z_drop),
            ))))
        col_rings.append(ring)

    for i in range(col_segs):
        r0, r1 = col_rings[i], col_rings[(i + 1) % col_segs]
        for j in range(n_prof):
            j2 = (j + 1) % n_prof
            bm.faces.new([r0[j], r1[j], r1[j2], r0[j2]])

    # Compact beveled chest placket + 2 small round red buttons
    def chest_front_y(z):
        if z >= 0.636:
            t = (z - 0.636) / (0.668 - 0.636)
            return -(0.158 * (1 - t) + 0.134 * t)
        elif z >= 0.596:
            t = (z - 0.596) / (0.636 - 0.596)
            return -(0.174 * (1 - t) + 0.158 * t)
        elif z >= 0.558:
            t = (z - 0.558) / (0.596 - 0.558)
            return -(0.186 * (1 - t) + 0.174 * t)
        else:
            t = (z - 0.520) / (0.558 - 0.520)
            return -(0.198 * (1 - t) + 0.186 * t)

    placket_bm = bmesh.new()
    bmesh.ops.create_cube(placket_bm, size=1.0)
    bmesh.ops.subdivide_edges(placket_bm, edges=[e for e in placket_bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > 0.5], cuts=4)
    bmesh.ops.bevel(placket_bm, geom=placket_bm.edges[:], offset=0.14, segments=2, affect='EDGES', clamp_overlap=True)
    z_bot, z_top = 0.564, 0.648
    for v in placket_bm.verts:
        zz = z_bot + (z_top - z_bot) * (v.co.z + 0.5)
        xx = v.co.x * 0.030
        y_surf = chest_front_y(zz) + 0.002 * (xx / 0.015) ** 2
        v.co = Vector((xx, y_surf + (v.co.y + 0.06) * 0.010, zz))
    tmp_mesh = bpy.data.meshes.new("_tmp_placket")
    placket_bm.to_mesh(tmp_mesh)
    placket_bm.free()
    bm.from_mesh(tmp_mesh)
    bpy.data.meshes.remove(tmp_mesh)

    for bz in (0.618, 0.586):
        btn_bm = bmesh.new()
        bmesh.ops.create_cube(btn_bm, size=2.0)
        bmesh.ops.subdivide_edges(btn_bm, edges=btn_bm.edges[:], cuts=2, use_grid_fill=True)
        y_surf = chest_front_y(bz) - 0.0048
        tilt_x = math.atan((chest_front_y(bz + 0.01) - chest_front_y(bz - 0.01)) / 0.02)
        rot_m = Matrix.Rotation(tilt_x, 3, 'X')
        for v in btn_bm.verts:
            p = v.co.normalized()
            v.co = rot_m @ Vector((p.x * 0.0066, p.y * 0.0034, p.z * 0.0066)) + Vector((0.0, y_surf, bz))
        tmp_btn = bpy.data.meshes.new("_tmp_btn")
        btn_bm.to_mesh(tmp_btn)
        btn_bm.free()
        bm.from_mesh(tmp_btn)
        bpy.data.meshes.remove(tmp_btn)

    assign_uv_palette_cell(bm, bm.faces[:], "polo_red")
    return finalize_mesh_object("Torso_Polo_Geo", bm, mat_body, smooth=True)


def build_arm_with_5_fingers(side_name, sign, mat_body):
    bm = bmesh.new()
    ny, nz = 4, 2

    def map_arm_pt(ly, lz, rad_y, rad_z, flat_palm=0.0):
        dy = ly * math.sqrt(max(0.0, 1.0 - 0.45 * lz * lz * (1.0 - 0.5 * flat_palm)))
        dz = lz * math.sqrt(max(0.0, 1.0 - 0.45 * ly * ly * (1.0 - 0.5 * flat_palm)))
        return dy * rad_y, dz * rad_z

    arm_rings_spec = [
        (0.245, 0.052, 0.052, 0.0, -0.004, 0.000),
        (0.268, 0.052, 0.052, 0.0, -0.004, 0.000),
        (0.290, 0.050, 0.050, 0.0, -0.004, 0.000),
        (0.312, 0.048, 0.048, 0.0, -0.004, 0.000),
        (0.332, 0.046, 0.046, 0.0, -0.004, 0.000),
        (0.352, 0.044, 0.044, 0.0, -0.004, 0.000),
        (0.372, 0.042, 0.039, 0.2, -0.004, 0.000),
        (0.386, 0.042, 0.035, 0.4, -0.004, 0.000),
        (0.398, 0.046, 0.031, 0.7, -0.004, 0.000),
        (0.414, 0.051, 0.028, 0.9, -0.005, -0.001),
        (0.431, 0.051, 0.025, 1.0, -0.005, -0.002),
    ]

    perim_coords = []
    for iy in range(ny):
        perim_coords.append((-1.0 + 2.0 * iy / ny, -1.0))
    for iz in range(nz):
        perim_coords.append((1.0, -1.0 + 2.0 * iz / nz))
    for iy in range(ny, 0, -1):
        perim_coords.append((-1.0 + 2.0 * iy / ny, 1.0))
    for iz in range(nz, 0, -1):
        perim_coords.append((-1.0, -1.0 + 2.0 * iz / nz))
    ring_len = len(perim_coords)

    def make_cap(spec):
        x_abs, ry, rz, fp, y0, z0 = spec
        grid = [[None] * (ny + 1) for _ in range(nz + 1)]
        for iz in range(nz + 1):
            lz = -1.0 + 2.0 * iz / nz
            for iy in range(ny + 1):
                ly = -1.0 + 2.0 * iy / ny
                dy, dz = map_arm_pt(ly, lz, ry, rz, fp)
                grid[iz][iy] = bm.verts.new(Vector((sign * x_abs, y0 + dy, SHOULDER_Z + z0 + dz)))
        return grid

    def extract_perim(grid):
        r = []
        for iy in range(ny):
            r.append(grid[0][iy])
        for iz in range(nz):
            r.append(grid[iz][ny])
        for iy in range(ny, 0, -1):
            r.append(grid[nz][iy])
        for iz in range(nz, 0, -1):
            r.append(grid[iz][0])
        return r

    cap0 = make_cap(arm_rings_spec[0])
    for iz in range(nz):
        for iy in range(ny):
            vs = [cap0[iz][iy], cap0[iz + 1][iy], cap0[iz + 1][iy + 1], cap0[iz][iy + 1]]
            if sign < 0:
                vs.reverse()
            bm.faces.new(vs)
    rings = [extract_perim(cap0)]

    for spec in arm_rings_spec[1:-1]:
        x_abs, ry, rz, fp, y0, z0 = spec
        r = []
        for (ly, lz) in perim_coords:
            dy, dz = map_arm_pt(ly, lz, ry, rz, fp)
            r.append(bm.verts.new(Vector((sign * x_abs, y0 + dy, SHOULDER_Z + z0 + dz))))
        rings.append(r)

    cap_tip = make_cap(arm_rings_spec[-1])
    finger_face_pairs = [[], [], [], []]
    for iy in range(ny):
        for iz in range(nz):
            vs = [cap_tip[iz][iy], cap_tip[iz][iy + 1], cap_tip[iz + 1][iy + 1], cap_tip[iz + 1][iy]]
            if sign < 0:
                vs.reverse()
            finger_face_pairs[iy].append(bm.faces.new(vs))
    rings.append(extract_perim(cap_tip))

    thumb_faces = []
    for r_idx in range(len(rings) - 1):
        r0, r1 = rings[r_idx], rings[r_idx + 1]
        for k in range(ring_len):
            k2 = (k + 1) % ring_len
            vs = [r0[k], r0[k2], r1[k2], r1[k]]
            if sign < 0:
                vs.reverse()
            f = bm.faces.new(vs)
            if r_idx == 8 and k in (10, 11):
                thumb_faces.append(f)

    def extrude_chibi_finger(seed_faces, direction_vec, length, rad_base):
        d = direction_vec.normalized()
        up = Vector((0.0, 0.0, 1.0)) if abs(d.z) < 0.9 else Vector((0.0, 1.0, 0.0))
        side_v = d.cross(up).normalized()
        up_v = side_v.cross(d).normalized()

        bmesh.ops.inset_region(bm, faces=seed_faces, thickness=0.0022, depth=0.001, use_boundary=True, use_even_offset=True)
        seed_verts = list({v for f in seed_faces for v in f.verts})
        base_center = sum((v.co for v in seed_verts), Vector()) / len(seed_verts)

        cur_f = seed_faces
        for frac, r_scale, z_droop in ((0.30, 1.02, 0.0), (0.62, 0.98, -0.0008), (0.86, 0.86, -0.0015), (1.00, 0.60, -0.0020)):
            cur_f = extrude_clean(bm, cur_f)
            all_v = list({v for f in cur_f for v in f.verts})
            b_v = set()
            for f in cur_f:
                for e in f.edges:
                    if sum(1 for lf in e.link_faces if lf in cur_f) == 1:
                        b_v.add(e.verts[0])
                        b_v.add(e.verts[1])
            c_target = base_center + d * (length * frac) + Vector((0.0, 0.0, z_droop))
            for v in all_v:
                rel = v.co - base_center
                ang = math.atan2(rel.dot(up_v), rel.dot(side_v))
                if v in b_v:
                    v.co = c_target + side_v * (math.cos(ang) * rad_base * r_scale) + up_v * (math.sin(ang) * rad_base * 0.98 * r_scale)
                else:
                    v.co = c_target + d * (0.0055 if frac >= 0.99 else 0.0)

    for pair, (fdir, flen, frad) in zip(finger_face_pairs, [
        (Vector((sign * 0.98, -0.22, -0.02)), 0.031, 0.0114),
        (Vector((sign * 1.00, -0.04, -0.02)), 0.034, 0.0118),
        (Vector((sign * 0.99, +0.12, -0.02)), 0.031, 0.0112),
        (Vector((sign * 0.94, +0.30, -0.04)), 0.026, 0.0102),
    ]):
        extrude_chibi_finger(pair, fdir, flen, frad)

    extrude_chibi_finger(thumb_faces, Vector((sign * 0.56, -0.82, -0.12)), 0.028, 0.0124)

    max_x = max(sign * v.co.x for v in bm.verts)
    if abs(max_x - ARM_HALF_SPAN) > 1e-5:
        scale_tip = (ARM_HALF_SPAN - 0.431) / max(1e-5, (max_x - 0.431))
        for v in bm.verts:
            ax = sign * v.co.x
            if ax > 0.431:
                v.co.x = sign * (0.431 + (ax - 0.431) * scale_tip)

    assign_uv_palette_cell(bm, bm.faces[:], "skin")
    return finalize_mesh_object(side_name, bm, mat_body, smooth=True)


def build_pants(mat_body):
    bm = bmesh.new()
    nx, ny = 6, 4

    hip_rings_z = [
        (0.198, 0.184, 0.150, -0.006),
        (0.224, 0.190, 0.156, -0.008),
        (0.252, 0.194, 0.160, -0.009),
        (0.286, 0.194, 0.160, -0.010),
        (0.334, 0.188, 0.154, -0.010),
    ]

    perim_ij = (
        [(ix, 0) for ix in range(nx)]
        + [(nx, iy) for iy in range(ny)]
        + [(ix, ny) for ix in range(nx, 0, -1)]
        + [(0, iy) for iy in range(ny, 0, -1)]
    )
    p_len = len(perim_ij)

    def hip_xy(ix, iy, rx, ry, yc):
        dx, dy = square_to_disc(-1.0 + 2.0 * ix / nx, -1.0 + 2.0 * iy / ny)
        return dx * rx, yc + dy * ry

    z0, rx0, ry0, yc0 = hip_rings_z[0]
    bot_grid = [[None] * (nx + 1) for _ in range(ny + 1)]
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            x, y = hip_xy(ix, iy, rx0, ry0, yc0)
            z_mod = z0 + (0.010 if ix == 3 else 0.004 if ix in (2, 4) else 0.0)
            bot_grid[iy][ix] = bm.verts.new(Vector((x, y, z_mod)))

    right_leg_faces, left_leg_faces = [], []
    for iy in range(ny):
        for ix in range(nx):
            f = bm.faces.new([bot_grid[iy][ix], bot_grid[iy + 1][ix], bot_grid[iy + 1][ix + 1], bot_grid[iy][ix + 1]])
            if ix in (0, 1):
                right_leg_faces.append(f)
            elif ix in (4, 5):
                left_leg_faces.append(f)

    rings = [[bot_grid[iy][ix] for (ix, iy) in perim_ij]]

    for (z_val, rx, ry, yc) in hip_rings_z[1:-1]:
        r = []
        for (ix, iy) in perim_ij:
            x, y = hip_xy(ix, iy, rx, ry, yc)
            pocket_bump = 0.004 if (iy == ny and ix in (1, 2, 4, 5) and 0.220 < z_val < 0.265) else 0.0
            r.append(bm.verts.new(Vector((x, y + pocket_bump, z_val))))
        rings.append(r)

    zt, rxt, ryt, yct = hip_rings_z[-1]
    top_grid = [[bm.verts.new(Vector((*hip_xy(ix, iy, rxt, ryt, yct), zt))) for ix in range(nx + 1)] for iy in range(ny + 1)]
    for iy in range(ny):
        for ix in range(nx):
            bm.faces.new([top_grid[iy][ix], top_grid[iy][ix + 1], top_grid[iy + 1][ix + 1], top_grid[iy + 1][ix]])
    rings.append([top_grid[iy][ix] for (ix, iy) in perim_ij])

    for r_idx in range(len(rings) - 1):
        r0, r1 = rings[r_idx], rings[r_idx + 1]
        for k in range(p_len):
            k2 = (k + 1) % p_len
            bm.faces.new([r0[k], r0[k2], r1[k2], r1[k]])

    leg_steps = [
        (0.186, 0.072, 0.074, -0.004),
        (0.174, 0.068, 0.070, -0.003),
        (0.162, 0.064, 0.066, -0.003),
        (0.152, 0.060, 0.062, -0.002),
        (0.144, 0.055, 0.057, -0.002),
        (0.130, 0.050, 0.052, -0.002),  # Plugs 0.015m inside Boot_Cuff (Z=0.146)
    ]

    for sign, seed_faces in ((+1.0, left_leg_faces), (-1.0, right_leg_faces)):
        cx = sign * BOOT_CENTER_X
        cur_f = seed_faces
        for (z_val, rad_x, rad_y, yc) in leg_steps:
            cur_f = extrude_clean(bm, cur_f)
            all_v = list({v for f in cur_f for v in f.verts})
            b_v = set()
            for f in cur_f:
                for e in f.edges:
                    if sum(1 for lf in e.link_faces if lf in cur_f) == 1:
                        b_v.add(e.verts[0])
                        b_v.add(e.verts[1])
            for v in all_v:
                dx, dy = v.co.x - cx, v.co.y - yc
                ang = math.atan2(dy, dx)
                if v in b_v:
                    v.co = Vector((cx + math.cos(ang) * rad_x, yc + math.sin(ang) * rad_y, z_val))
                else:
                    sc = min(1.0, math.hypot(dx, dy) / max(0.04, rad_x)) * 0.45
                    v.co = Vector((cx + math.cos(ang) * rad_x * sc, yc + math.sin(ang) * rad_y * sc, z_val))

    assign_uv_palette_cell(bm, bm.faces[:], "pants")
    return finalize_mesh_object("Pants_Geo", bm, mat_body, smooth=True)


def build_boot(side_name, sign, mat_body):
    cx = sign * BOOT_CENTER_X
    boot_slices = [
        (0.000, 0.060, 0.104, 0.070, -0.016),  # Strictly flat sole bottom at Z = 0.000
        (0.004, 0.064, 0.110, 0.074, -0.017),
        (0.010, 0.065, 0.112, 0.075, -0.017),
        (0.014, 0.063, 0.108, 0.072, -0.017),
        (0.020, 0.065, 0.112, 0.075, -0.017),
        (0.026, 0.063, 0.109, 0.073, -0.017),
        (0.038, 0.064, 0.112, 0.071, -0.017),
        (0.056, 0.064, 0.109, 0.068, -0.015),  # Bulbous rounded toe box
        (0.074, 0.060, 0.094, 0.065, -0.010),
        (0.088, 0.057, 0.070, 0.061, -0.004),
        (0.104, 0.056, 0.060, 0.060, -0.002),
        (0.109, 0.065, 0.069, 0.068, -0.002),  # Pronounced thick Boot_Cuff
        (0.120, 0.068, 0.072, 0.071, -0.002),
        (0.136, 0.068, 0.072, 0.071, -0.002),
        (0.144, 0.064, 0.068, 0.067, -0.002),
        (0.146, 0.059, 0.062, 0.061, -0.002),
        (0.142, 0.055, 0.057, 0.056, -0.002),
        (0.120, 0.053, 0.055, 0.054, -0.002),  # Recessed watertight inner cap
    ]

    def make_boot_slice(z, rx, ry_f, ry_b, yc):
        def fn(u, v):
            dx, dy = square_to_disc(u, v)
            ry = ry_f if dy < 0.0 else ry_b
            toe_full = 1.0 + 0.05 * max(0.0, -dy) if z < 0.075 else 1.0
            x_world = cx + dx * rx * toe_full
            x_world = max(BOOT_INNER_X, x_world) if sign > 0 else min(-BOOT_INNER_X, x_world)
            return Vector((x_world, yc + dy * ry, z))
        return fn

    bm = build_grid_cap_loft([make_boot_slice(*row) for row in boot_slices], grid_n=4)
    for v in bm.verts:
        if v.co.z < 0.001:
            v.co.z = 0.0

    sole_faces = [f for f in bm.faces if f.calc_center_median().z < 0.0265]
    upper_faces = [f for f in bm.faces if f.calc_center_median().z >= 0.0265]
    assign_uv_palette_cell(bm, sole_faces, "boot_sole")
    assign_uv_palette_cell(bm, upper_faces, "boot_upper")

    return finalize_mesh_object(side_name, bm, mat_body, smooth=True)


# =============================================================================
# 6. MINIMAL LIGHTWEIGHT ARMATURE (8 BONES) & FLOOR-LOCK SKIN WEIGHTING
# =============================================================================

def build_minimal_armature():
    """
    Lightweight 8-bone Armature strictly scoped for smooth Idle_Breathing with zero boot drift:
      Root (fixed at Y=0) -> Hips -> Spine -> Head
      Spine -> Shoulder_L -> Arm_L
      Spine -> Shoulder_R -> Arm_R
    """
    arm_data = bpy.data.armatures.new("Armature_MainCharacter")
    arm_obj = bpy.data.objects.new("Armature_MainCharacter", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')

    eb = arm_data.edit_bones

    def add_bone(name, head, tail, parent_name=None, align_vec=None, connect=False):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        b.use_deform = True
        if parent_name:
            b.parent = eb[parent_name]
            b.use_connect = connect
        if align_vec is not None:
            b.align_roll(Vector(align_vec))
        return b

    # Spine & Head chain (local +Y = World +Z Up, local +Z = World -Y Forward)
    add_bone("Root",  (0.0, 0.0, 0.000), (0.0, 0.0, 0.140), None,    (0, -1, 0))
    add_bone("Hips",  (0.0, 0.0, 0.265), (0.0, 0.0, 0.355), "Root",  (0, -1, 0))
    add_bone("Spine", (0.0, 0.0, 0.355), (0.0, 0.0, 0.680), "Hips",  (0, -1, 0), connect=False)
    add_bone("Head",  (0.0, 0.0, 0.680), (0.0, 0.0, 1.060), "Spine", (0, -1, 0), connect=True)

    # Relaxed Arm chains (local +Y = +-X, local +Z = World +Z Up)
    for suf, sign in (("_L", +1.0), ("_R", -1.0)):
        add_bone(f"Shoulder{suf}", (sign * 0.080, -0.004, SHOULDER_Z), (sign * 0.205, -0.004, SHOULDER_Z), "Spine", (0, 0, 1))
        add_bone(f"Arm{suf}",      (sign * 0.205, -0.004, SHOULDER_Z), (sign * 0.460, -0.004, SHOULDER_Z), f"Shoulder{suf}", (0, 0, 1), connect=True)

    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return arm_obj


def _smoothstep(edge0, edge1, x):
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def bind_and_clean_weights(arm_obj, meshes):
    """
    Bind all character meshes to Armature_MainCharacter and enforce clean deterministic weights:
      - Boot_L, Boot_R, and lower Pants_Geo locked 100% to static Root (guarantees minY == 0.00000!)
      - Collar, placket, and buttons locked strictly to Spine (zero collar twist when arms relax!)
      - Head, ears, and face decals locked 100% to Head (zero decal drift!)
      - Smooth Spine -> Shoulder -> Arm transition (zero armpit tearing!)
    """
    bpy.ops.object.select_all(action='DESELECT')
    for m in meshes:
        m.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')

    def reset_groups(obj, bone_names):
        obj.vertex_groups.clear()
        return {bn: obj.vertex_groups.new(name=bn) for bn in bone_names}

    def set_vert_weights(vgs, idx, weight_dict):
        items = [(k, max(0.0, float(w))) for k, w in weight_dict.items() if w > 1e-5]
        items.sort(key=lambda kv: kv[1], reverse=True)
        items = items[:4]
        total = sum(w for _, w in items)
        if total <= 1e-8:
            return
        for k, w in items:
            vgs[k].add([idx], w / total, 'REPLACE')

    for obj in meshes:
        name = obj.name
        verts = obj.data.vertices

        # Boots & lower legs strictly locked to static Root (Y = 0.000 mathematically guaranteed!)
        if name in ("Boot_L", "Boot_R"):
            vgs = reset_groups(obj, ["Root"])
            vgs["Root"].add(list(range(len(verts))), 1.0, 'REPLACE')

        elif name == "Pants_Geo":
            vgs = reset_groups(obj, ["Root", "Hips"])
            for v in verts:
                # Below Z=0.255 strictly Root (planted legs); smooth blend into Hips only inside hidden waist!
                w_hips = _smoothstep(0.255, 0.320, v.co.z) * 0.45
                set_vert_weights(vgs, v.index, {"Root": 1.0 - w_hips, "Hips": w_hips})

        # Rigid Head + Ears + Decals
        elif name in ("Head_Geo", "Ear_L", "Ear_R", "Face_Blush_Decal", "Face_Features_Decal"):
            vgs = reset_groups(obj, ["Head"])
            vgs["Head"].add(list(range(len(verts))), 1.0, 'REPLACE')

        # Torso Polo Shirt
        elif name == "Torso_Polo_Geo":
            vgs = reset_groups(obj, ["Hips", "Spine", "Shoulder_L", "Arm_L", "Shoulder_R", "Arm_R"])
            for v in verts:
                x, y, z = v.co.x, v.co.y, v.co.z
                ax = abs(x)
                suf = "_L" if x >= 0.0 else "_R"

                w_hips = 1.0 - _smoothstep(0.290, 0.405, z)
                w_spine = 1.0 - w_hips

                # Lock collar, placket, and buttons strictly to Spine (zero arm pull!)
                in_collar_or_placket = (z > 0.630 and ax < 0.168) or (ax < 0.055 and y < -0.09)
                w_sh, w_arm = 0.0, 0.0
                if not in_collar_or_placket:
                    r_arm = math.hypot(y + 0.004, z - SHOULDER_Z)
                    arm_zone = 1.0 - _smoothstep(0.072, 0.112, r_arm)
                    t_out = _smoothstep(0.180, 0.242, ax) * arm_zone
                    t_arm = _smoothstep(0.224, 0.278, ax) * arm_zone
                    w_arm = t_arm * 0.92
                    w_sh = max(0.0, t_out - w_arm) * 0.85

                torso_rem = max(0.0, 1.0 - w_sh - w_arm)
                set_vert_weights(vgs, v.index, {
                    "Hips":           w_hips * torso_rem,
                    "Spine":          w_spine * torso_rem,
                    f"Shoulder{suf}": w_sh,
                    f"Arm{suf}":      w_arm,
                })

        # Arms & 5-finger hands
        elif name in ("Arm_L", "Arm_R"):
            suf = "_L" if name.endswith("_L") else "_R"
            vgs = reset_groups(obj, [f"Shoulder{suf}", f"Arm{suf}"])
            for v in verts:
                ax = abs(v.co.x)
                w_arm = _smoothstep(0.242, 0.278, ax)
                set_vert_weights(vgs, v.index, {
                    f"Shoulder{suf}": 1.0 - w_arm,
                    f"Arm{suf}":      w_arm,
                })


# =============================================================================
# 7. ANIMATION: `Idle_Breathing` (30 FPS, 60-FRAME SEAMLESS INFINITE LOOP)
# =============================================================================

def clear_pose(arm_obj):
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.scale = (1.0, 1.0, 1.0)


def q_euler(rx_deg=0.0, ry_deg=0.0, rz_deg=0.0):
    return Euler((math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)), 'XYZ').to_quaternion()


def create_idle_breathing_animation(arm_obj):
    """
    Create single seamless 60-frame looping NLA Action `Idle_Breathing` (30 FPS, frames 1..61):
      - Root strictly fixed at (0,0,0) -> Boot soles stay locked at Y = 0.00000!
      - Upper body (Hips + Spine) rises/falls smoothly by 0.020 m with gentle chest swell (1.00 -> 1.028 -> 1.00)
      - Head nods/tilts softly (~1.6 deg) phase-lagged behind Spine (volume preserved via inverse scale)
      - Both arms relaxed comfortably at sides and gently swaying with the breathing rhythm
    """
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    anim_data = arm_obj.animation_data

    clear_pose(arm_obj)
    act = bpy.data.actions.new(name="Idle_Breathing")
    anim_data.action = act

    steps = 12  # Sample cleanly every 5 frames across 60-frame cycle (frame 61 == frame 1)
    for i in range(steps + 1):
        frame = 1 + round(IDLE_FRAMES * i / steps)
        ph = 2.0 * math.pi * (i / steps)  # 0..2pi seamless loop

        # Breath waveform in [0, 1]: 0 at frame 1 (exhale bottom), 1 at frame 31 (inhale peak), 0 at frame 61
        breath = 0.5 * (1.0 - math.cos(ph))
        # Phase-lagged secondary wave (~60 deg lag for natural head & arm follow-through)
        lag_sin = math.sin(ph - math.radians(60.0))
        lag_breath = 0.5 * (1.0 - math.cos(ph - math.radians(55.0)))

        clear_pose(arm_obj)

        # 1. Root strictly static at origin (boots mathematically fixed on Y = 0.000!)
        pb_root = arm_obj.pose.bones["Root"]
        pb_root.location = Vector((0.0, 0.0, 0.0))
        pb_root.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb_root.scale = Vector((1.0, 1.0, 1.0))

        # 2. Hips subtle vertical lift (+0.004 m along bone local +Y = World +Z)
        pb_hips = arm_obj.pose.bones["Hips"]
        pb_hips.location = Vector((0.0, 0.004 * breath, 0.0))
        pb_hips.rotation_quaternion = q_euler(rx_deg=-0.6 * breath)

        # 3. Spine breathing rise (+0.016 m -> total upper body bob = 0.020 m) + gentle chest volume swell
        sx = 1.0 + 0.026 * breath
        sy = 1.0 + 0.012 * breath
        sz = 1.0 + 0.026 * breath
        pb_spine = arm_obj.pose.bones["Spine"]
        pb_spine.location = Vector((0.0, 0.016 * breath, 0.0))
        pb_spine.rotation_quaternion = q_euler(rx_deg=-1.2 * breath)
        pb_spine.scale = Vector((sx, sy, sz))

        # 4. Head: phase-lagged subtle nod (~1.6°) & micro tilt (~0.9°); compensate parent Spine scale so head stays rigid!
        pb_head = arm_obj.pose.bones["Head"]
        pb_head.rotation_quaternion = q_euler(
            rx_deg=1.6 * lag_breath - 0.6,
            ry_deg=0.7 * lag_sin,
            rz_deg=0.9 * math.sin(ph - math.radians(40.0)),
        )
        pb_head.scale = Vector((1.0 / sx, 1.0 / sy, 1.0 / sz))

        # 5. Relaxed Arms lowered naturally from Rest T-Pose (~54° down, clear of round belly) + gentle breathing sway
        # Compensate Spine scale on Shoulder_L/R (note Shoulder local axes: +Y = World +-X, +Z = World +Z, +X = World -+Y)
        inv_sh_scale = Vector((1.0 / sz, 1.0 / sx, 1.0 / sy))
        for suf, sign in (("_L", +1.0), ("_R", -1.0)):
            pb_sh = arm_obj.pose.bones[f"Shoulder{suf}"]
            pb_ar = arm_obj.pose.bones[f"Arm{suf}"]
            # Shoulder relaxes down 14° and rises gently +1.8° on inhale
            pb_sh.rotation_quaternion = q_euler(rx_deg=-14.0 + 1.8 * breath, rz_deg=-sign * (3.0 + 1.0 * breath))
            pb_sh.scale = inv_sh_scale
            # Arm hangs comfortably at ~54° total down (clear armpit & hands beside hips) swaying +-2.2° with breath
            pb_ar.rotation_quaternion = q_euler(
                rx_deg=-40.0 + 2.2 * lag_breath,
                rz_deg=-sign * (5.5 + 1.6 * lag_breath),
            )

        # Keyframe Location, Rotation, and Scale on all bones
        for pb in arm_obj.pose.bones:
            pb.keyframe_insert(data_path="location", frame=frame)
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            pb.keyframe_insert(data_path="scale", frame=frame)

    # Smooth Bezier interpolation via Blender 5.3 Slotted Actions channelbag API
    slot = anim_data.action_slot
    if hasattr(act, "layers") and len(act.layers) > 0:
        cb = act.layers[0].strips[0].channelbag(slot)
        if cb is not None:
            for fc in cb.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = 'BEZIER'
                    kp.handle_left_type = 'AUTO_CLAMPED'
                    kp.handle_right_type = 'AUTO_CLAMPED'

    act.use_fake_user = True
    track = anim_data.nla_tracks.new()
    track.name = "Idle_Breathing"
    nla_strip = track.strips.new("Idle_Breathing", 1, act)
    nla_strip.frame_start = 1
    nla_strip.frame_end = IDLE_FRAMES + 1
    if hasattr(nla_strip, "action_slot") and slot is not None:
        nla_strip.action_slot = slot
    track.mute = False

    # Detach active action so NLA strip drives playback cleanly
    anim_data.action = None
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = IDLE_FRAMES + 1
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    return act


# =============================================================================
# 8. AUTO-FRAMED 50mm STUDIO PREVIEW (1024x1024, WHITE BG, STANDARD, ~75% FILL)
# =============================================================================

def setup_studio(scene):
    world = bpy.data.worlds.new("StudioWhiteWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0

    bg_amb = nt.nodes.new("ShaderNodeBackground")
    bg_amb.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_amb.inputs["Strength"].default_value = 0.34

    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_amb.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    studio_objs = []

    def add_area_light(name, loc, target, energy, size):
        ld = bpy.data.lights.new(name=name, type='AREA')
        ld.energy = energy
        ld.size = size
        ld.color = (1.0, 1.0, 1.0)
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(target) - Vector(loc)).normalized().to_track_quat('-Z', 'Y').to_euler()
        studio_objs.append(lo)

    add_area_light("Studio_Key",  (1.6, -2.5, 2.2), (0.0, 0.0, 0.54), energy=48.0, size=2.6)
    add_area_light("Studio_Fill", (-1.8, -2.1, 1.4), (0.0, 0.0, 0.54), energy=26.0, size=3.0)
    add_area_light("Studio_Rim",  (0.0,  2.2, 1.8), (0.0, 0.0, 0.54), energy=20.0, size=2.4)

    cam_data = bpy.data.cameras.new("Studio_Camera")
    cam_data.lens = 50.0  # Exact 50mm lens per spec
    cam_data.sensor_fit = 'VERTICAL'
    cam_data.sensor_height = 36.0
    cam_obj = bpy.data.objects.new("Studio_Camera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    studio_objs.append(cam_obj)
    return cam_obj, studio_objs


def compute_evaluated_bbox(meshes):
    deps = bpy.context.evaluated_depsgraph_get()
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        for v in me.vertices:
            w = ev.matrix_world @ v.co
            for i in range(3):
                mn[i] = min(mn[i], w[i])
                mx[i] = max(mx[i], w[i])
        ev.to_mesh_clear()
    return mn, mx


def render_panel(scene, cam_obj, loc, target, width=512, height=1024):
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.film_transparent = False
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32

    cam_obj.location = Vector(loc)
    cam_obj.rotation_euler = (Vector(target) - Vector(loc)).normalized().to_track_quat('-Z', 'Y').to_euler()
    tmp_path = os.path.join(SCRIPT_DIR, "_tmp_panel.png")
    scene.render.filepath = tmp_path
    bpy.ops.render.render(write_still=True)

    img = bpy.data.images.load(tmp_path, check_existing=False)
    arr = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    return np.flipud(arr.reshape((height, width, 4)))


def render_auto_framed_preview(scene, arm_obj, meshes):
    """
    Render 1024x1024 white-background studio preview in relaxed Idle_Breathing standing pose (Frame 1):
      - Left  (512x1024): Front view
      - Right (512x1024): 3/4 view
      - Auto-computes 50mm camera distance so character fills ~75% of frame height with neat white margins!
    """
    cam_obj, studio_objs = setup_studio(scene)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    mn, mx = compute_evaluated_bbox(meshes)
    char_h = mx.z - mn.z
    char_w = mx.x - mn.x
    center_z = 0.5 * (mn.z + mx.z)

    # 50mm lens, sensor_height=36mm -> tan(FOV_v/2) = 0.36; for 512x1024 panel, tan(FOV_h/2) = 0.18
    tan_v = 18.0 / 50.0
    tan_h = tan_v * (512.0 / 1024.0)
    dist_v = (char_h / 0.74) / (2.0 * tan_v)   # ~74-75% vertical frame height fill!
    dist_h = (char_w / 0.86) / (2.0 * tan_h)   # Ensures >=7% horizontal margin on both sides
    dist = max(dist_v, dist_h)

    target = Vector((0.0, 0.0, center_z))
    # Left panel: Front view
    p_front = render_panel(scene, cam_obj, loc=(0.0, -dist, center_z + 0.02), target=target, width=512, height=1024)
    # Right panel: 3/4 view (35 deg yaw, gentle elevation)
    yaw = math.radians(35.0)
    p_3q = render_panel(
        scene, cam_obj,
        loc=(dist * math.sin(yaw), -dist * math.cos(yaw), center_z + 0.14),
        target=target,
        width=512, height=1024,
    )

    comp = np.concatenate([p_front, p_3q], axis=1)
    comp[:, 511:513, :3] = 0.90  # Subtle crisp vertical divider
    img = bpy.data.images.new("_tmp_comp", width=1024, height=1024, alpha=True, float_buffer=False)
    img.colorspace_settings.name = 'sRGB'
    img.pixels.foreach_set(np.flipud(comp).astype(np.float32).ravel())
    img.filepath_raw = OUT_PREVIEW
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)

    # Remove all studio lights & cameras cleanly so neither .blend nor .glb contains them
    for obj in studio_objs:
        bpy.data.objects.remove(obj, do_unlink=True)


# =============================================================================
# 9. AUTOMATED AUDIT, MULTI-FRAME FLOOR-LOCK CHECK & CLEAN EXPORT
# =============================================================================

def run_acceptance_audit(arm_obj, meshes):
    solid_names = {"Head_Geo", "Ear_L", "Ear_R", "Torso_Polo_Geo", "Arm_L", "Arm_R", "Pants_Geo", "Boot_L", "Boot_R"}
    mesh_stats = []
    total_tris, total_verts, total_ngons = 0, 0, 0
    topo_warnings = []

    for obj in meshes:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        verts = len(bm.verts)
        tris = sum(len(f.verts) - 2 for f in bm.faces)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        open_e = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        non_m = sum(1 for e in bm.edges if not e.is_manifold)

        total_verts += verts
        total_tris += tris
        total_ngons += ngons

        is_solid = obj.name in solid_names
        if ngons > 0:
            topo_warnings.append(f"{obj.name}: {ngons} N-gons")
        if is_solid and (open_e > 0 or non_m > 0):
            topo_warnings.append(f"{obj.name}: open={open_e}, non_manifold={non_m}")

        mesh_stats.append({
            "name": obj.name,
            "verts": verts,
            "tris": tris,
            "ngons": ngons,
            "open_edges": open_e,
            "watertight": (open_e == 0 and non_m == 0) if is_solid else "DecalSheet",
        })
        bm.free()

    # Multi-frame Idle_Breathing floor-lock & no-clipping verification (frames 1, 16, 31, 46, 61)
    anim_warnings = []
    scene = bpy.context.scene
    torso_obj = bpy.data.objects["Torso_Polo_Geo"]
    pants_obj = bpy.data.objects["Pants_Geo"]
    boot_objs = [bpy.data.objects["Boot_L"], bpy.data.objects["Boot_R"]]

    max_head_z = -1e9
    min_head_z = 1e9
    worst_floor_err = 0.0

    for fr in (1, 16, 31, 46, 61):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        mn_b, _ = compute_evaluated_bbox(boot_objs)
        worst_floor_err = max(worst_floor_err, abs(mn_b.z))
        if abs(mn_b.z) > 1e-4:
            anim_warnings.append(f"Frame {fr}: Boot minY drifted to {mn_b.z:.5f}m")

        _, mx_all = compute_evaluated_bbox(meshes)
        max_head_z = max(max_head_z, mx_all.z)
        min_head_z = min(min_head_z, mx_all.z)

        # Verify zero pants-through-polo front clipping during chest swell
        deps = bpy.context.evaluated_depsgraph_get()
        p_ev = pants_obj.evaluated_get(deps)
        t_ev = torso_obj.evaluated_get(deps)
        p_me, t_me = p_ev.to_mesh(), t_ev.to_mesh()
        p_fy = min((v.co.y for v in p_me.vertices if 0.290 < v.co.z < 0.335), default=0.0)
        t_fy = min((v.co.y for v in t_me.vertices if 0.290 < v.co.z < 0.335), default=0.0)
        if p_fy < t_fy - 0.002:
            anim_warnings.append(f"Frame {fr}: Pants clipped polo front ({p_fy:.4f} vs {t_fy:.4f})")
        p_ev.to_mesh_clear()
        t_ev.to_mesh_clear()

    scene.frame_set(1)
    bpy.context.view_layer.update()

    return {
        "mesh_stats": mesh_stats,
        "total_verts": total_verts,
        "total_tris": total_tris,
        "total_ngons": total_ngons,
        "topo_warnings": topo_warnings,
        "anim_warnings": anim_warnings,
        "breath_amplitude_m": round(max_head_z - min_head_z, 5),
        "worst_floor_err_m": round(worst_floor_err, 6),
    }


def export_blend_and_glb(arm_obj, meshes):
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)

    bpy.ops.object.select_all(action='DESELECT')
    arm_obj.select_set(True)
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_apply=False,            # Preserve Armature & Idle_Breathing skinning!
        export_animations=True,
        export_nla_strips=True,
        export_animation_mode='NLA_TRACKS',
        export_skins=True,
        export_def_bones=False,
        export_rest_position_armature=False,
        export_lights=False,
        export_cameras=False,
        export_materials='EXPORT',
        export_image_format='AUTO',
        export_optimize_animation_size=True,
    )


def inspect_glb_binary(glb_path):
    size_bytes = os.path.getsize(glb_path)
    with open(glb_path, "rb") as f:
        struct.unpack("<4sII", f.read(12))
        chunk_len, _ = struct.unpack("<I4s", f.read(8))
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    anim_names = [a.get("name", "<unnamed>") for a in gltf.get("animations", [])]
    mat_names = [m.get("name", "<unnamed>") for m in gltf.get("materials", [])]
    min_y, max_y = 1e9, -1e9
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_idx = prim["attributes"].get("POSITION")
            if pos_idx is not None:
                acc = gltf["accessors"][pos_idx]
                if "min" in acc and "max" in acc:
                    min_y = min(min_y, acc["min"][1])
                    max_y = max(max_y, acc["max"][1])
    total_prims = sum(len(m.get("primitives", [])) for m in gltf.get("meshes", []))
    return {
        "size_kb": round(size_bytes / 1024.0, 2),
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "materials": mat_names,
        "animations": anim_names,
        "has_cameras": "cameras" in gltf and len(gltf["cameras"]) > 0,
        "has_lights": "extensions" in gltf and "KHR_lights_punctual" in gltf.get("extensions", {}),
        "mesh_count": len(gltf.get("meshes", [])),
        "primitive_count": total_prims,
        "gltf_minY": round(min_y, 5),
        "gltf_maxY": round(max_y, 5),
        "gltf_height": round(max_y - min_y, 5),
    }


# =============================================================================
# 10. MAIN EXECUTION ENTRYPOINT
# =============================================================================

def main():
    scene = reset_scene()

    palette_img = generate_palette_texture()
    face_atlas_img = generate_face_atlas_texture()
    mat_body, mat_face = create_materials(palette_img, face_atlas_img)

    head_obj, ear_l, ear_r = build_head_and_ears(mat_body)
    blush_obj, feat_obj = build_face_decals(head_obj, mat_face)
    torso_obj = build_torso_polo(mat_body)
    arm_l = build_arm_with_5_fingers("Arm_L", +1.0, mat_body)
    arm_r = build_arm_with_5_fingers("Arm_R", -1.0, mat_body)
    pants_obj = build_pants(mat_body)
    boot_l = build_boot("Boot_L", +1.0, mat_body)
    boot_r = build_boot("Boot_R", -1.0, mat_body)

    meshes = [
        head_obj, ear_l, ear_r,
        blush_obj, feat_obj,
        torso_obj,
        arm_l, arm_r,
        pants_obj,
        boot_l, boot_r,
    ]

    # Apply Scale & Rotation = (1,1,1) cleanly
    bpy.ops.object.select_all(action='DESELECT')
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    # Minimal 8-bone Armature + Floor-Lock Weights + Idle_Breathing NLA Action
    arm_obj = build_minimal_armature()
    bind_and_clean_weights(arm_obj, meshes)
    create_idle_breathing_animation(arm_obj)

    # Auto-framed 50mm Studio Preview (removes lights & cameras cleanly afterward)
    render_auto_framed_preview(scene, arm_obj, meshes)

    # Automated Audit + Clean Export (.blend & .glb)
    audit = run_acceptance_audit(arm_obj, meshes)
    export_blend_and_glb(arm_obj, meshes)
    glb_info = inspect_glb_binary(OUT_GLB)

    print("\n" + "=" * 76)
    print("DAU FISHING MAIN CHARACTER (IDLE_BREATHING) — ACCEPTANCE REPORT")
    print("=" * 76)
    print(f"{'Mesh Name':<24} {'Verts':>8} {'Tris':>8} {'N-gons':>8} {'OpenE':>8} {'Watertight':>12}")
    print("-" * 76)
    for ms in audit["mesh_stats"]:
        print(f"{ms['name']:<24} {ms['verts']:>8} {ms['tris']:>8} {ms['ngons']:>8} {ms['open_edges']:>8} {str(ms['watertight']):>12}")
    print("-" * 76)
    print(f"{'TOTAL':<24} {audit['total_verts']:>8} {audit['total_tris']:>8} {audit['total_ngons']:>8}")
    print("=" * 76)
    print(f"Output Folder           : {SCRIPT_DIR}")
    print(f"Materials ({len(glb_info['materials'])})           : {glb_info['materials']}")
    print(f"GLB Meshes / Primitives : {glb_info['mesh_count']} meshes / {glb_info['primitive_count']} primitives (2 shared materials)")
    print(f"GLB File Size           : {glb_info['size_kb']} KB ({glb_info['size_mb']} MB) [Limit < 1.5 MB]")
    print(f"GLB Y-Up Dimensions     : minY={glb_info['gltf_minY']:.5f} m | maxY={glb_info['gltf_maxY']:.5f} m | Height={glb_info['gltf_height']:.5f} m")
    print(f"GLB Cameras / Lights    : cameras={glb_info['has_cameras']} | lights={glb_info['has_lights']}")
    print(f"Armature Bones ({len(arm_obj.data.bones)})      : {[b.name for b in arm_obj.data.bones]}")
    print(f"Animations in GLB ({len(glb_info['animations'])})  : {glb_info['animations']}")
    print(f"Idle_Breathing Metrics  : vertical_bob={audit['breath_amplitude_m']:.4f} m | max_floor_drift={audit['worst_floor_err_m']:.6f} m")
    print(f"Topology Warnings       : {audit['topo_warnings'] if audit['topo_warnings'] else 'NONE (Clean)'}")
    print(f"Animation Audit Warnings: {audit['anim_warnings'] if audit['anim_warnings'] else 'NONE (Clean)'}")
    print("=" * 76 + "\n")


if __name__ == "__main__":
    main()
