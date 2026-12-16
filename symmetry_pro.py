bl_info = {
    "name": "Topo & UV Symmetry Pro (Full Sync Ultimate)",
    "author": "AI Collaborator",
    "version": (8, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Tool Header (Kế bên nút Symmetry mặc định)",
    "description": "Chọn 1 bên giữ nguyên Gizmo + Highlight tím 3D & UV + Đồng bộ toàn bộ thao tác Modeling & UV",
    "category": "Mesh",
}

import bpy
import bmesh
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.kdtree import KDTree
from mathutils.geometry import closest_point_on_tri, barycentric_transform, tessellate_polygon
from bpy.app.handlers import persistent

# ------------------------------------------------------------------------
# Biến trạng thái nội bộ & Dữ liệu vẽ GPU Overlay màu tím (3D + UV Editor)
# ------------------------------------------------------------------------
STATE = {
    "obj_name": "",
    "last_axes": (),
    "tot": (0, 0, 0),
    "sel_v": set(),
    "sel_e": set(),
    "sel_f": set(),
    "active_side": {"X": "POS", "Y": "POS", "Z": "POS"},
    "snap": None,
    "is_processing": False,
}

OVERLAY_DATA = {
    "points": [],
    "lines": [],
    "tris": [],
    "uv_points": [],
    "uv_lines": [],
}

AXES = ("X", "Y", "Z")
TIMER_KEY = "_topo_uv_sym_v8_timer"
DRAW_3D_KEY = "_topo_uv_sym_v8_draw3d"
DRAW_UV_KEY = "_topo_uv_sym_v8_drawuv"


# ------------------------------------------------------------------------
# Hàm tiện ích cơ bản
# ------------------------------------------------------------------------
def mirror_vec(co, axis_idx):
    v = co.copy()
    v[axis_idx] = -v[axis_idx]
    return v


def round_vec_key(co, digits=4):
    return (round(co.x, digits), round(co.y, digits), round(co.z, digits))


def ensure_bm_indices(bm):
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()


def get_native_active_axes(me):
    axes = []
    if getattr(me, "use_mirror_x", False):
        axes.append("X")
    if getattr(me, "use_mirror_y", False):
        axes.append("Y")
    if getattr(me, "use_mirror_z", False):
        axes.append("Z")
    return tuple(axes)


def safe_update_edit_mesh(me, destructive=True):
    try:
        bmesh.update_edit_mesh(me, loop_triangles=destructive, destructive=destructive)
    except TypeError:
        bmesh.update_edit_mesh(me)


def tag_redraw_all_views():
    wm = bpy.context.window_manager
    if not wm:
        return
    for win in wm.windows:
        scr = win.screen
        if not scr:
            continue
        for area in scr.areas:
            if area.type in ("VIEW_3D", "IMAGE_EDITOR"):
                area.tag_redraw()


def get_edge_float_layers(bm):
    crease_layer = bm.edges.layers.float.get("crease_edge")
    if crease_layer is None and hasattr(bm.edges.layers, "crease"):
        crease_layer = bm.edges.layers.crease.active

    bevel_layer = bm.edges.layers.float.get("bevel_weight_edge")
    if bevel_layer is None and hasattr(bm.edges.layers, "bevel_weight"):
        bevel_layer = bm.edges.layers.bevel_weight.active

    return crease_layer, bevel_layer


def get_vert_float_layers(bm):
    v_crease = bm.verts.layers.float.get("crease_vert")
    if v_crease is None and hasattr(bm.verts.layers, "crease"):
        v_crease = bm.verts.layers.crease.active

    v_bevel = bm.verts.layers.float.get("bevel_weight_vert")
    if v_bevel is None and hasattr(bm.verts.layers, "bevel_weight"):
        v_bevel = bm.verts.layers.bevel_weight.active

    return v_crease, v_bevel


def point_to_segment_info(p, a, b):
    ab = b - a
    ab_len_sq = ab.length_squared
    if ab_len_sq <= 1e-12:
        return (p - a).length_squared, 0.0
    t = (p - a).dot(ab) / ab_len_sq
    t_clamped = max(0.0, min(1.0, t))
    proj = a + t_clamped * ab
    return (p - proj).length_squared, t


def is_well_conditioned_tri(v0, v1, v2, min_sin_sq=0.01):
    e1 = v1 - v0
    e2 = v2 - v0
    l1_sq = e1.length_squared
    l2_sq = e2.length_squared
    if l1_sq <= 1e-10 or l2_sq <= 1e-10:
        return False
    cross_sq = e1.cross(e2).length_squared
    return (cross_sq / (l1_sq * l2_sq)) > min_sin_sq


def deselect_mirror_side_elements(bm, axis_idx, src_side, dist):
    for v in bm.verts:
        if src_side == "POS" and v.co[axis_idx] < -dist:
            v.select = False
        elif src_side == "NEG" and v.co[axis_idx] > dist:
            v.select = False
    for e in bm.edges:
        if src_side == "POS" and any(v.co[axis_idx] < -dist for v in e.verts):
            e.select = False
        elif src_side == "NEG" and any(v.co[axis_idx] > dist for v in e.verts):
            e.select = False
    for f in bm.faces:
        c_val = f.calc_center_median()[axis_idx]
        if src_side == "POS" and c_val < -dist:
            f.select = False
        elif src_side == "NEG" and c_val > dist:
            f.select = False
    bm.select_flush_mode()


# ------------------------------------------------------------------------
# GPU Shader vẽ vùng Mirror màu tím trong 3D Viewport & UV Editor
# ------------------------------------------------------------------------
def get_uniform_shader():
    try:
        return gpu.shader.from_builtin("UNIFORM_COLOR")
    except Exception:
        return gpu.shader.from_builtin("3D_UNIFORM_COLOR")


def clear_overlay_data():
    if (
        OVERLAY_DATA["points"]
        or OVERLAY_DATA["lines"]
        or OVERLAY_DATA["tris"]
        or OVERLAY_DATA["uv_points"]
        or OVERLAY_DATA["uv_lines"]
    ):
        OVERLAY_DATA["points"].clear()
        OVERLAY_DATA["lines"].clear()
        OVERLAY_DATA["tris"].clear()
        OVERLAY_DATA["uv_points"].clear()
        OVERLAY_DATA["uv_lines"].clear()
        tag_redraw_all_views()


def update_purple_mirror_overlay(obj, bm, active_axes, snap):
    OVERLAY_DATA["points"].clear()
    OVERLAY_DATA["lines"].clear()
    OVERLAY_DATA["tris"].clear()
    OVERLAY_DATA["uv_points"].clear()
    OVERLAY_DATA["uv_lines"].clear()

    if not snap or not active_axes:
        return

    ensure_bm_indices(bm)
    mw = obj.matrix_world
    cur_mode = bm.select_mode
    uv_layer = bm.loops.layers.uv.active

    sel_v = {v.index for v in bm.verts if v.select and not v.hide}
    sel_e = {e.index for e in bm.edges if e.select and not e.hide}
    sel_f = {f.index for f in bm.faces if f.select and not f.hide}

    if not sel_v and not sel_e and not sel_f:
        return

    mirror_v = set(sel_v)
    mirror_e = set(sel_e)
    mirror_f = set(sel_f)

    for axis in active_axes:
        if axis not in snap["axis_maps"]:
            continue
        vert_map, edge_map, face_map, _ = snap["axis_maps"][axis]
        for vi in list(mirror_v):
            mvi = vert_map.get(vi)
            if mvi is not None:
                mirror_v.add(mvi)
        for ei in list(mirror_e):
            mei = edge_map.get(ei)
            if mei is not None:
                mirror_e.add(mei)
        for fi in list(mirror_f):
            mfi = face_map.get(fi)
            if mfi is not None:
                mirror_f.add(mfi)

    only_mirror_v = mirror_v - sel_v
    only_mirror_e = mirror_e - sel_e
    only_mirror_f = mirror_f - sel_f

    axis0_idx = AXES.index(active_axes[0])
    vmap0 = snap["axis_maps"][active_axes[0]][0]
    base_co = snap["vert_co"]

    # 1. Dữ liệu vẽ trên 3D Viewport
    if "FACE" in cur_mode or only_mirror_f:
        for fi in only_mirror_f:
            if 0 <= fi < len(bm.faces) and not bm.faces[fi].hide:
                f = bm.faces[fi]
                world_pts = [mw @ v.co for v in f.verts]
                if len(world_pts) == 3:
                    OVERLAY_DATA["tris"].extend(world_pts)
                elif len(world_pts) > 3:
                    for tri in tessellate_polygon([world_pts]):
                        OVERLAY_DATA["tris"].append(world_pts[tri[0]])
                        OVERLAY_DATA["tris"].append(world_pts[tri[1]])
                        OVERLAY_DATA["tris"].append(world_pts[tri[2]])

                for e in f.edges:
                    OVERLAY_DATA["lines"].append(mw @ e.verts[0].co)
                    OVERLAY_DATA["lines"].append(mw @ e.verts[1].co)

    if "EDGE" in cur_mode:
        for ei in only_mirror_e:
            if 0 <= ei < len(bm.edges) and not bm.edges[ei].hide:
                e = bm.edges[ei]
                OVERLAY_DATA["lines"].append(mw @ e.verts[0].co)
                OVERLAY_DATA["lines"].append(mw @ e.verts[1].co)

    if "VERT" in cur_mode:
        for vi in only_mirror_v:
            if 0 <= vi < len(bm.verts) and not bm.verts[vi].hide:
                src_vi = vmap0.get(vi, vi)
                if src_vi in sel_v and 0 <= src_vi < len(bm.verts):
                    b_src = base_co.get(src_vi, bm.verts[src_vi].co)
                    b_dst = base_co.get(vi, bm.verts[vi].co)
                    delta = bm.verts[src_vi].co - b_src
                    live_co = b_dst + mirror_vec(delta, axis0_idx)
                    OVERLAY_DATA["points"].append(mw @ live_co)
                else:
                    OVERLAY_DATA["points"].append(mw @ bm.verts[vi].co)

        for ei in only_mirror_e:
            if 0 <= ei < len(bm.edges) and not bm.edges[ei].hide:
                e = bm.edges[ei]
                OVERLAY_DATA["lines"].append(mw @ e.verts[0].co)
                OVERLAY_DATA["lines"].append(mw @ e.verts[1].co)

    # 2. Dữ liệu vẽ trên UV Editor
    if uv_layer:
        uv_pts_set = set()
        for f in bm.faces:
            if f.hide:
                continue
            for l in f.loops:
                if l.vert.index in only_mirror_v:
                    uv = l[uv_layer].uv
                    uv_pts_set.add((round(uv.x, 5), round(uv.y, 5)))
                if l.edge.index in only_mirror_e or f.index in only_mirror_f:
                    uv_a = l[uv_layer].uv
                    uv_b = l.link_loop_next[uv_layer].uv
                    OVERLAY_DATA["uv_lines"].append((uv_a.x, uv_a.y))
                    OVERLAY_DATA["uv_lines"].append((uv_b.x, uv_b.y))

        OVERLAY_DATA["uv_points"].extend(list(uv_pts_set))


def draw_purple_mirror_3d_callback():
    context = bpy.context
    if context.mode != "EDIT_MESH":
        return

    settings = getattr(context.scene, "topo_uv_sym_v8", None)
    if not settings or not settings.enabled or not settings.show_purple_mirror:
        return

    pts = OVERLAY_DATA["points"]
    lines = OVERLAY_DATA["lines"]
    tris = OVERLAY_DATA["tris"]

    if not pts and not lines and not tris:
        return

    shader = get_uniform_shader()
    alpha = settings.overlay_alpha

    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)

    try:
        shader.bind()

        if tris:
            batch_tris = batch_for_shader(shader, "TRIS", {"pos": tris})
            shader.uniform_float("color", (0.75, 0.20, 1.0, alpha))
            batch_tris.draw(shader)

        if lines:
            gpu.state.line_width_set(3.0)
            batch_lines = batch_for_shader(shader, "LINES", {"pos": lines})
            shader.uniform_float("color", (0.85, 0.30, 1.0, min(1.0, alpha + 0.55)))
            batch_lines.draw(shader)

        if pts:
            gpu.state.point_size_set(9.0)
            batch_pts = batch_for_shader(shader, "POINTS", {"pos": pts})
            shader.uniform_float("color", (0.92, 0.38, 1.0, 1.0))
            batch_pts.draw(shader)
    except Exception:
        pass
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.line_width_set(1.0)
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


def draw_purple_mirror_uv_callback():
    context = bpy.context
    if context.mode != "EDIT_MESH":
        return

    space = context.space_data
    if not space or space.type != "IMAGE_EDITOR" or getattr(space, "mode", "") != "UV":
        return

    settings = getattr(context.scene, "topo_uv_sym_v8", None)
    if not settings or not settings.enabled or not settings.show_purple_mirror:
        return

    uv_pts = OVERLAY_DATA["uv_points"]
    uv_lines = OVERLAY_DATA["uv_lines"]
    if not uv_pts and not uv_lines:
        return

    region = context.region
    if not region or not hasattr(region, "view2d"):
        return

    v2d = region.view2d
    pixel_pts = [v2d.view_to_region(u, v, clip=False) for u, v in uv_pts]
    pixel_lines = [v2d.view_to_region(u, v, clip=False) for u, v in uv_lines]

    shader = get_uniform_shader()
    gpu.state.blend_set("ALPHA")

    try:
        shader.bind()
        if pixel_lines:
            gpu.state.line_width_set(2.5)
            batch_lines = batch_for_shader(shader, "LINES", {"pos": pixel_lines})
            shader.uniform_float("color", (0.85, 0.30, 1.0, 0.85))
            batch_lines.draw(shader)

        if pixel_pts:
            gpu.state.point_size_set(8.0)
            batch_pts = batch_for_shader(shader, "POINTS", {"pos": pixel_pts})
            shader.uniform_float("color", (0.95, 0.40, 1.0, 1.0))
            batch_pts.draw(shader)
    except Exception:
        pass
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


# ------------------------------------------------------------------------
# Bản đồ đối xứng Topology 1-1 & Ma trận UV
# ------------------------------------------------------------------------
def fit_2d_similarity_transform(uvs_a, uvs_b):
    n = len(uvs_a)
    if n == 0 or len(uvs_b) != n:
        return Vector((0.0, 0.0)), Vector((0.0, 0.0)), ((-1.0, 0.0), (0.0, 1.0))

    c_a = sum(uvs_a, Vector((0.0, 0.0))) / n
    c_b = sum(uvs_b, Vector((0.0, 0.0))) / n

    denom = 0.0
    s1 = s2 = r1 = r2 = 0.0
    for ua, ub in zip(uvs_a, uvs_b):
        ax, ay = ua.x - c_a.x, ua.y - c_a.y
        bx, by = ub.x - c_b.x, ub.y - c_b.y
        denom += ax * ax + ay * ay
        s1 += ax * bx + ay * by
        s2 += ax * by - ay * bx
        r1 += -ax * bx + ay * by
        r2 += -ax * by - ay * bx

    if denom <= 1e-12:
        return c_a, c_b, ((-1.0, 0.0), (0.0, 1.0))

    if (r1 * r1 + r2 * r2) >= (s1 * s1 + s2 * s2):
        a = r1 / denom
        b = r2 / denom
        mat = ((-a, -b), (-b, a))
    else:
        a = s1 / denom
        b = s2 / denom
        mat = ((a, -b), (b, a))

    return c_a, c_b, mat


def apply_2d_mat(mat, vec):
    return Vector((
        mat[0][0] * vec.x + mat[0][1] * vec.y,
        mat[1][0] * vec.x + mat[1][1] * vec.y,
    ))


def build_axis_symmetry_map(bm, axis_idx, dist):
    ensure_bm_indices(bm)
    n_verts = len(bm.verts)
    if n_verts == 0:
        return {}, {}, {}, {}

    kd = KDTree(n_verts)
    for v in bm.verts:
        kd.insert(v.co, v.index)
    kd.balance()

    vert_map = {}
    spatial_tol = max(dist * 25.0, 0.02)

    for v in bm.verts:
        if v.index in vert_map:
            continue
        if abs(v.co[axis_idx]) <= dist:
            vert_map[v.index] = v.index
        else:
            m_co = mirror_vec(v.co, axis_idx)
            candidates = kd.find_range(m_co, spatial_tol)
            if not candidates:
                continue

            best_idx = None
            best_score = 1e30
            for co_c, idx_c, d_c in candidates:
                if idx_c in vert_map or idx_c == v.index:
                    continue
                mv = bm.verts[idx_c]
                if v.co[axis_idx] * mv.co[axis_idx] >= 0.0:
                    continue
                m_back = mirror_vec(mv.co, axis_idx)
                _, idx_back, d_back = kd.find(m_back)
                topo_diff = abs(len(v.link_edges) - len(mv.link_edges)) + abs(len(v.link_faces) - len(mv.link_faces))
                if idx_back == v.index or d_back <= dist * 2.0:
                    score = d_c + topo_diff * 0.05
                    if score < best_score:
                        best_score = score
                        best_idx = idx_c

            if best_idx is not None:
                vert_map[v.index] = best_idx
                vert_map[best_idx] = v.index

    queue = list(vert_map.keys())
    visited = set(queue)
    while queue:
        v_idx = queue.pop(0)
        mv_idx = vert_map.get(v_idx)
        if mv_idx is None or v_idx >= n_verts or mv_idx >= n_verts:
            continue
        v = bm.verts[v_idx]
        mv = bm.verts[mv_idx]

        unmatched_v = [
            e.other_vert(v) for e in v.link_edges
            if e.other_vert(v).index not in vert_map
        ]
        if not unmatched_v:
            continue

        cand_mv = [
            e.other_vert(mv) for e in mv.link_edges
            if e.other_vert(mv).index not in vert_map
        ]
        if not cand_mv:
            continue

        for uv in unmatched_v:
            if uv.index in vert_map:
                continue
            uv_side = uv.co[axis_idx]
            target_dir = mirror_vec(uv.co - v.co, axis_idx).normalized()
            best_c = None
            best_dot = 0.65

            for c in cand_mv:
                if c.index in vert_map or c.index == uv.index:
                    continue
                if uv_side * c.co[axis_idx] >= 0.0:
                    continue
                if len(uv.link_edges) != len(c.link_edges):
                    continue
                if len(uv.link_faces) != len(c.link_faces):
                    continue

                c_dir = (c.co - mv.co).normalized()
                d = target_dir.dot(c_dir)
                if d > best_dot:
                    best_dot = d
                    best_c = c

            if best_c is not None:
                vert_map[uv.index] = best_c.index
                vert_map[best_c.index] = uv.index
                if uv.index not in visited:
                    visited.add(uv.index)
                    queue.append(uv.index)
                if best_c.index not in visited:
                    visited.add(best_c.index)
                    queue.append(best_c.index)

    edge_lookup = {}
    for e in bm.edges:
        v0, v1 = e.verts[0].index, e.verts[1].index
        edge_lookup[(min(v0, v1), max(v0, v1))] = e.index

    edge_map = {}
    for e in bm.edges:
        mv0 = vert_map.get(e.verts[0].index)
        mv1 = vert_map.get(e.verts[1].index)
        if mv0 is not None and mv1 is not None:
            me_idx = edge_lookup.get((min(mv0, mv1), max(mv0, mv1)))
            if me_idx is not None:
                edge_map[e.index] = me_idx

    face_lookup = {}
    for f in bm.faces:
        key = frozenset(v.index for v in f.verts)
        face_lookup[key] = f.index

    face_map = {}
    face_uv_xform = {}
    uv_layer = bm.loops.layers.uv.active

    for f in bm.faces:
        m_verts = [vert_map.get(v.index) for v in f.verts]
        if all(mv is not None for mv in m_verts):
            mf_idx = face_lookup.get(frozenset(m_verts))
            if mf_idx is not None:
                face_map[f.index] = mf_idx

    for f in bm.faces:
        if f.index in face_map:
            continue
        valid_m_verts = {vert_map[v.index] for v in f.verts if v.index in vert_map and vert_map[v.index] != v.index}
        if len(valid_m_verts) < 2:
            continue
        all_mapped_verts = {vert_map[v.index] for v in f.verts if v.index in vert_map}
        if len(all_mapped_verts) < 3:
            continue

        best_mf = None
        best_overlap = 0
        for cand_f in bm.faces:
            if cand_f.index == f.index or cand_f.index in face_map:
                continue
            cand_vset = {v.index for v in cand_f.verts}
            overlap = len(all_mapped_verts & cand_vset)
            if overlap >= 3 and overlap == len(all_mapped_verts) and overlap > best_overlap:
                best_overlap = overlap
                best_mf = cand_f

        if best_mf is not None:
            face_map[f.index] = best_mf.index
            face_map[best_mf.index] = f.index

    if uv_layer:
        for f_idx, mf_idx in face_map.items():
            f = bm.faces[f_idx]
            mf = bm.faces[mf_idx]
            mf_loop_by_v = {l.vert.index: l for l in mf.loops}
            uvs_a = []
            uvs_b = []
            for l in f.loops:
                mv_idx = vert_map.get(l.vert.index)
                ml = mf_loop_by_v.get(mv_idx)
                if ml is not None:
                    uvs_a.append(l[uv_layer].uv.copy())
                    uvs_b.append(ml[uv_layer].uv.copy())
            if uvs_a:
                face_uv_xform[f.index] = fit_2d_similarity_transform(uvs_a, uvs_b)

    return vert_map, edge_map, face_map, face_uv_xform


def capture_mesh_snapshot(bm, dist):
    ensure_bm_indices(bm)

    uv_layer = bm.loops.layers.uv.active
    crease_layer, bevel_layer = get_edge_float_layers(bm)
    v_crease_layer, v_bevel_layer = get_vert_float_layers(bm)

    vert_co = {}
    vert_flags = {}
    for v in bm.verts:
        vert_co[v.index] = v.co.copy()
        vc = v[v_crease_layer] if v_crease_layer is not None else 0.0
        vb = v[v_bevel_layer] if v_bevel_layer is not None else 0.0
        vert_flags[v.index] = (round(vc, 4), round(vb, 4), v.hide)

    edge_verts = {}
    edge_by_vpair = {}
    edge_flags = {}
    for e in bm.edges:
        v0, v1 = e.verts[0].index, e.verts[1].index
        pair = (min(v0, v1), max(v0, v1))
        edge_verts[e.index] = pair
        edge_by_vpair[pair] = e.index
        cr = e[crease_layer] if crease_layer is not None else 0.0
        bv = e[bevel_layer] if bevel_layer is not None else 0.0
        edge_flags[e.index] = (e.seam, e.smooth, round(cr, 4), round(bv, 4), e.hide)

    face_verts = {}
    face_by_vset = {}
    face_geom_key = {}
    face_by_geom_key = {}
    face_centers = {}
    face_flags = {}
    face_normals = {}
    for f in bm.faces:
        v_tuple = tuple(v.index for v in f.verts)
        v_set = frozenset(v_tuple)
        g_key = frozenset(round_vec_key(v.co) for v in f.verts)
        face_verts[f.index] = v_tuple
        face_by_vset[v_set] = f.index
        face_geom_key[f.index] = g_key
        face_by_geom_key[g_key] = f.index
        face_centers[f.index] = f.calc_center_median()
        face_flags[f.index] = (f.smooth, f.material_index, f.hide)
        face_normals[f.index] = f.normal.copy()

    uv_coords = {}
    uv_pins = {}
    if uv_layer:
        for f in bm.faces:
            for l in f.loops:
                key = (f.index, l.vert.index)
                uv_coords[key] = l[uv_layer].uv.copy()
                uv_pins[key] = l[uv_layer].pin_uv

    axis_maps = {}
    for idx, axis in enumerate(AXES):
        axis_maps[axis] = build_axis_symmetry_map(bm, idx, dist)

    tris = []
    tris_by_face = {}
    if uv_layer:
        loop_tris = bm.calc_loop_triangles()
        for lt in loop_tris:
            l0, l1, l2 = lt[0], lt[1], lt[2]
            f_idx = l0.face.index
            tri_item = (
                l0.vert.co.copy(),
                l1.vert.co.copy(),
                l2.vert.co.copy(),
                l0.face.normal.copy(),
                l0.face.calc_center_median(),
                l0[uv_layer].uv.copy(),
                l1[uv_layer].uv.copy(),
                l2[uv_layer].uv.copy(),
                f_idx,
            )
            tris.append(tri_item)
            tris_by_face.setdefault(f_idx, []).append(tri_item)

    return {
        "vert_co": vert_co,
        "vert_flags": vert_flags,
        "edge_verts": edge_verts,
        "edge_by_vpair": edge_by_vpair,
        "edge_flags": edge_flags,
        "face_verts": face_verts,
        "face_by_vset": face_by_vset,
        "face_geom_key": face_geom_key,
        "face_by_geom_key": face_by_geom_key,
        "face_centers": face_centers,
        "face_flags": face_flags,
        "face_normals": face_normals,
        "uv_coords": uv_coords,
        "uv_pins": uv_pins,
        "axis_maps": axis_maps,
        "tris": tris,
        "tris_by_face": tris_by_face,
    }


def update_selection_and_active_side(bm, dist):
    ensure_bm_indices(bm)
    sel_verts = [v for v in bm.verts if v.select and not v.hide]
    if sel_verts:
        inv_n = 1.0 / len(sel_verts)
        for idx, axis in enumerate(AXES):
            avg = sum(v.co[idx] for v in sel_verts) * inv_n
            if avg > dist:
                STATE["active_side"][axis] = "POS"
            elif avg < -dist:
                STATE["active_side"][axis] = "NEG"

    cur_v = {v.index for v in sel_verts}
    cur_e = {e.index for e in bm.edges if e.select and not e.hide}
    cur_f = {f.index for f in bm.faces if f.select and not f.hide}

    changed = (cur_v != STATE["sel_v"] or cur_e != STATE["sel_e"] or cur_f != STATE["sel_f"])
    STATE["sel_v"] = cur_v
    STATE["sel_e"] = cur_e
    STATE["sel_f"] = cur_f
    return changed


def record_mesh_baseline(bm, dist):
    ensure_bm_indices(bm)
    STATE["tot"] = (len(bm.verts), len(bm.edges), len(bm.faces))
    STATE["snap"] = capture_mesh_snapshot(bm, dist)
    update_selection_and_active_side(bm, dist)


# ------------------------------------------------------------------------
# Kiểm tra thay đổi Topology, Hình học 3D, Thuộc tính & UV
# ------------------------------------------------------------------------
def has_topo_connectivity_changed(bm, snap):
    """Phát hiện cả những thay đổi kết nối không làm đổi tổng số lượng (như Rotate Edge CW/CCW)."""
    if not snap:
        return False
    if (len(bm.verts), len(bm.edges), len(bm.faces)) != STATE["tot"]:
        return True

    ensure_bm_indices(bm)
    edge_by_vpair = snap["edge_by_vpair"]
    for e in bm.edges:
        v0, v1 = e.verts[0].index, e.verts[1].index
        if (min(v0, v1), max(v0, v1)) not in edge_by_vpair:
            return True

    face_by_vset = snap["face_by_vset"]
    for f in bm.faces:
        if frozenset(v.index for v in f.verts) not in face_by_vset:
            return True

    return False


def is_face_winding_reversed(v_tuple_cur, v_tuple_snap):
    if len(v_tuple_cur) != len(v_tuple_snap) or len(v_tuple_cur) < 3:
        return False
    first_v = v_tuple_cur[0]
    if first_v not in v_tuple_snap:
        return False
    idx = v_tuple_snap.index(first_v)
    n = len(v_tuple_snap)
    # Kiểm tra chiều ngược kim đồng hồ
    rev_match = all(v_tuple_cur[k] == v_tuple_snap[(idx - k) % n] for k in range(n))
    return rev_match


def has_3d_geom_or_attr_changed(bm, snap):
    if not snap:
        return False

    ensure_bm_indices(bm)
    base_co = snap["vert_co"]
    base_vflags = snap["vert_flags"]
    v_crease_layer, v_bevel_layer = get_vert_float_layers(bm)

    for v in bm.verts:
        b_co = base_co.get(v.index)
        if b_co is None or (v.co - b_co).length_squared > 1e-10:
            return True
        b_vf = base_vflags.get(v.index)
        if b_vf is not None:
            vc = v[v_crease_layer] if v_crease_layer is not None else 0.0
            vb = v[v_bevel_layer] if v_bevel_layer is not None else 0.0
            if (round(vc, 4), round(vb, 4), v.hide) != b_vf:
                return True

    base_eflags = snap["edge_flags"]
    crease_layer, bevel_layer = get_edge_float_layers(bm)
    for e in bm.edges:
        b_fl = base_eflags.get(e.index)
        if b_fl is None:
            return True
        cr = e[crease_layer] if crease_layer is not None else 0.0
        bv = e[bevel_layer] if bevel_layer is not None else 0.0
        if (e.seam, e.smooth, round(cr, 4), round(bv, 4), e.hide) != b_fl:
            return True

    base_fflags = snap["face_flags"]
    base_fverts = snap["face_verts"]
    for f in bm.faces:
        b_ff = base_fflags.get(f.index)
        if b_ff is None or (f.smooth, f.material_index, f.hide) != b_ff:
            return True
        b_fv = base_fverts.get(f.index)
        if b_fv is not None and is_face_winding_reversed(tuple(v.index for v in f.verts), b_fv):
            return True

    return False


def has_uv_changed(bm, snap):
    if not snap:
        return False
    uv_layer = bm.loops.layers.uv.active
    if not uv_layer:
        return False
    ensure_bm_indices(bm)
    base_uvs = snap["uv_coords"]
    base_pins = snap["uv_pins"]
    for f in bm.faces:
        for l in f.loops:
            key = (f.index, l.vert.index)
            b_uv = base_uvs.get(key)
            if b_uv is not None and (l[uv_layer].uv - b_uv).length_squared > 1e-10:
                return True
            b_pin = base_pins.get(key)
            if b_pin is not None and l[uv_layer].pin_uv != b_pin:
                return True
    return False


def compute_uv_from_3d_move(ml, new_p, snap):
    f_idx = ml.face.index
    v0_idx = ml.vert.index
    prev_idx = ml.link_loop_prev.vert.index
    next_idx = ml.link_loop_next.vert.index

    base_co = snap["vert_co"]
    base_uvs = snap["uv_coords"]

    v0 = base_co.get(v0_idx)
    uv0 = base_uvs.get((f_idx, v0_idx))
    if v0 is None or uv0 is None:
        return None

    delta_3d = new_p - v0
    delta_len_sq = delta_3d.length_squared
    if delta_len_sq <= 1e-12:
        return uv0.copy()

    best_edge_uv = None
    best_cos_sq = 0.94

    for nb_idx in (prev_idx, next_idx):
        v_nb = base_co.get(nb_idx)
        uv_nb = base_uvs.get((f_idx, nb_idx))
        if v_nb is None or uv_nb is None:
            continue
        edge_vec = v_nb - v0
        edge_len_sq = edge_vec.length_squared
        if edge_len_sq <= 1e-10:
            continue
        dot_val = delta_3d.dot(edge_vec)
        cos_sq = (dot_val * dot_val) / (delta_len_sq * edge_len_sq)
        if cos_sq > best_cos_sq:
            best_cos_sq = cos_sq
            t = dot_val / edge_len_sq
            best_edge_uv = uv0 + t * (uv_nb - uv0)

    if best_edge_uv is not None:
        return best_edge_uv

    v_prev = base_co.get(prev_idx)
    v_next = base_co.get(next_idx)
    uv_prev = base_uvs.get((f_idx, prev_idx))
    uv_next = base_uvs.get((f_idx, next_idx))

    if (
        v_prev is not None
        and v_next is not None
        and uv_prev is not None
        and uv_next is not None
        and is_well_conditioned_tri(v0, v_prev, v_next)
    ):
        tri_n = (v_prev - v0).cross(v_next - v0).normalized()
        p_proj = new_p - (new_p - v0).dot(tri_n) * tri_n
        uv_3d = barycentric_transform(
            p_proj,
            v0, v_prev, v_next,
            Vector((uv0.x, uv0.y, 0.0)),
            Vector((uv_prev.x, uv_prev.y, 0.0)),
            Vector((uv_next.x, uv_next.y, 0.0)),
        )
        return Vector((uv_3d.x, uv_3d.y))

    f_tris = snap["tris_by_face"].get(f_idx, [])
    best_tri = None
    best_area_sq = 1e-10
    for tri in f_tris:
        tv0, tv1, tv2, tn, tfc, tuv0, tuv1, tuv2, _ = tri
        if not is_well_conditioned_tri(tv0, tv1, tv2):
            continue
        area_sq = ((tv1 - tv0).cross(tv2 - tv0)).length_squared
        if area_sq > best_area_sq:
            best_area_sq = area_sq
            best_tri = tri

    if best_tri is not None:
        tv0, tv1, tv2, tn, tfc, tuv0, tuv1, tuv2, _ = best_tri
        tri_n = (tv1 - tv0).cross(tv2 - tv0).normalized()
        delta_proj = delta_3d - delta_3d.dot(tri_n) * tri_n
        uv_displaced = barycentric_transform(
            tv0 + delta_proj,
            tv0, tv1, tv2,
            Vector((tuv0.x, tuv0.y, 0.0)),
            Vector((tuv1.x, tuv1.y, 0.0)),
            Vector((tuv2.x, tuv2.y, 0.0)),
        )
        delta_uv = Vector((uv_displaced.x - tuv0.x, uv_displaced.y - tuv0.y))
        return uv0 + delta_uv

    return uv0.copy()


def interpolate_uv_from_tris(p, fc, fn, candidate_tris):
    if not candidate_tris:
        return None
    q = p.lerp(fc, 0.04)
    best_tri = None
    best_d_sq = 1e30
    for tri in candidate_tris:
        v0, v1, v2, tn, tfc, uv0, uv1, uv2, tf_idx = tri
        if fn.dot(tn) < 0.15 or not is_well_conditioned_tri(v0, v1, v2, 1e-4):
            continue
        cp = closest_point_on_tri(q, v0, v1, v2)
        d_sq = (q - cp).length_squared
        if d_sq < best_d_sq:
            best_d_sq = d_sq
            best_tri = tri

    if best_tri is None:
        return None

    v0, v1, v2, tn, tfc, uv0, uv1, uv2, tf_idx = best_tri
    cp_p = closest_point_on_tri(p, v0, v1, v2)
    uv_3d = barycentric_transform(
        cp_p,
        v0, v1, v2,
        Vector((uv0.x, uv0.y, 0.0)),
        Vector((uv1.x, uv1.y, 0.0)),
        Vector((uv2.x, uv2.y, 0.0)),
    )
    return Vector((uv_3d.x, uv_3d.y))


# ------------------------------------------------------------------------
# 1. Đồng bộ Kéo / Xoay / Scale / Trượt Đỉnh (G, R, S, GG) & Toàn bộ Thuộc tính
# ------------------------------------------------------------------------
def apply_3d_transform_and_attributes_symmetry(bm, axis, dist, snap):
    if not snap or axis not in snap["axis_maps"]:
        return

    ensure_bm_indices(bm)
    axis_idx = AXES.index(axis)
    side = STATE["active_side"].get(axis, "POS")
    vert_map, edge_map, face_map, face_uv_xform = snap["axis_maps"][axis]
    base_co = snap["vert_co"]
    base_vflags = snap["vert_flags"]
    base_eflags = snap["edge_flags"]
    base_fflags = snap["face_flags"]
    base_fverts = snap["face_verts"]
    base_uvs = snap["uv_coords"]
    uv_layer = bm.loops.layers.uv.active
    sym_pos_tol_sq = max(dist * 10.0, 1e-3) ** 2

    v_crease_layer, v_bevel_layer = get_vert_float_layers(bm)
    crease_layer, bevel_layer = get_edge_float_layers(bm)

    slid_mirror_verts = set()
    for v in bm.verts:
        # 1a. Đồng bộ tọa độ 3D của Vertex
        b_co = base_co.get(v.index)
        if b_co is not None:
            delta = v.co - b_co
            if delta.length_squared > 1e-10:
                mv_idx = vert_map.get(v.index)
                if mv_idx is not None and mv_idx < len(bm.verts):
                    if mv_idx == v.index:
                        if abs(b_co[axis_idx]) <= dist:
                            v.co[axis_idx] = 0.0
                    else:
                        mv = bm.verts[mv_idx]
                        b_mco = base_co.get(mv_idx, mv.co)
                        mv_moved = (mv.co - b_mco).length_squared > 1e-10
                        was_exact_sym = (b_mco - mirror_vec(b_co, axis_idx)).length_squared <= sym_pos_tol_sq

                        if not mv_moved:
                            mv.co = mirror_vec(v.co, axis_idx) if was_exact_sym else (b_mco + mirror_vec(delta, axis_idx))
                            slid_mirror_verts.add((v.index, mv_idx))
                        else:
                            is_src = (b_co[axis_idx] > dist) if side == "POS" else (b_co[axis_idx] < -dist)
                            if is_src:
                                mv.co = mirror_vec(v.co, axis_idx) if was_exact_sym else (b_mco + mirror_vec(delta, axis_idx))
                                slid_mirror_verts.add((v.index, mv_idx))

        # 1b. Đồng bộ Vertex Crease, Vertex Bevel Weight & Vertex Hide
        b_vf = base_vflags.get(v.index)
        if b_vf is not None:
            vc = v[v_crease_layer] if v_crease_layer is not None else 0.0
            vb = v[v_bevel_layer] if v_bevel_layer is not None else 0.0
            cur_vf = (round(vc, 4), round(vb, 4), v.hide)
            if cur_vf != b_vf:
                mv_idx = vert_map.get(v.index)
                if mv_idx is not None and mv_idx != v.index and mv_idx < len(bm.verts):
                    mv = bm.verts[mv_idx]
                    if v_crease_layer is not None:
                        mv[v_crease_layer] = vc
                    if v_bevel_layer is not None:
                        mv[v_bevel_layer] = vb
                    mv.hide_set(v.hide)

    # 2. Đồng bộ UV khi trượt đỉnh (GG) hoặc kéo đỉnh có Correct Face Attributes
    if uv_layer and slid_mirror_verts:
        for src_v_idx, dst_v_idx in slid_mirror_verts:
            src_v = bm.verts[src_v_idx]
            dst_v = bm.verts[dst_v_idx]

            src_loops_by_face = {}
            src_uv_changed = False
            for l in src_v.link_loops:
                src_loops_by_face[l.face.index] = l
                b_uv = base_uvs.get((l.face.index, src_v_idx))
                if b_uv is not None and (l[uv_layer].uv - b_uv).length_squared > 1e-10:
                    src_uv_changed = True

            if not src_uv_changed:
                continue

            for ml in dst_v.link_loops:
                mf = ml.face
                sf_idx = face_map.get(mf.index)
                sl = src_loops_by_face.get(sf_idx) if sf_idx is not None else None

                if sl is not None and sf_idx in face_uv_xform:
                    b_src_uv = base_uvs.get((sf_idx, src_v_idx))
                    b_dst_uv = base_uvs.get((mf.index, dst_v_idx))
                    if b_src_uv is not None and b_dst_uv is not None:
                        delta_src_uv = sl[uv_layer].uv - b_src_uv
                        if (b_src_uv - b_dst_uv).length_squared <= 1e-8:
                            ml[uv_layer].uv = sl[uv_layer].uv.copy()
                        else:
                            _, _, mat = face_uv_xform[sf_idx]
                            ml[uv_layer].uv = b_dst_uv + apply_2d_mat(mat, delta_src_uv)
                        continue

                new_uv = compute_uv_from_3d_move(ml, dst_v.co, snap)
                if new_uv is not None:
                    ml[uv_layer].uv = new_uv

    # 3. Đồng bộ Edge Seam, Sharp/Smooth, Crease, Bevel Weight & Edge Hide
    for e in bm.edges:
        b_fl = base_eflags.get(e.index)
        if b_fl is None:
            continue
        cr = e[crease_layer] if crease_layer is not None else 0.0
        bv = e[bevel_layer] if bevel_layer is not None else 0.0
        cur_fl = (e.seam, e.smooth, round(cr, 4), round(bv, 4), e.hide)
        if cur_fl != b_fl:
            me_idx = edge_map.get(e.index)
            if me_idx is not None and me_idx != e.index and me_idx < len(bm.edges):
                me = bm.edges[me_idx]
                me.seam = e.seam
                me.smooth = e.smooth
                if crease_layer is not None:
                    me[crease_layer] = cr
                if bevel_layer is not None:
                    me[bevel_layer] = bv
                me.hide_set(e.hide)

    # 4. Đồng bộ Face Smooth/Flat, Material Index, Hide & Flip Normals (Alt+N -> Flip)
    flipped_pairs = set()
    for f in bm.faces:
        b_ff = base_fflags.get(f.index)
        mf_idx = face_map.get(f.index)
        if mf_idx is None or mf_idx == f.index or mf_idx >= len(bm.faces):
            continue
        mf = bm.faces[mf_idx]

        if b_ff is not None and (f.smooth, f.material_index, f.hide) != b_ff:
            mf.smooth = f.smooth
            mf.material_index = f.material_index
            mf.hide_set(f.hide)

        b_fv = base_fverts.get(f.index)
        pair_key = (min(f.index, mf_idx), max(f.index, mf_idx))
        if b_fv is not None and pair_key not in flipped_pairs:
            if is_face_winding_reversed(tuple(v.index for v in f.verts), b_fv):
                # Kiểm tra xem mặt đối diện đã được đảo chiều chưa; nếu chưa thì đảo chiều và giữ nguyên UV
                b_mfv = base_fverts.get(mf_idx)
                if b_mfv is not None and not is_face_winding_reversed(tuple(v.index for v in mf.verts), b_mfv):
                    if uv_layer:
                        saved_uvs = {l.vert: (l[uv_layer].uv.copy(), l[uv_layer].pin_uv) for l in mf.loops}
                        mf.normal_flip()
                        for l in mf.loops:
                            if l.vert in saved_uvs:
                                l[uv_layer].uv, l[uv_layer].pin_uv = saved_uvs[l.vert]
                    else:
                        mf.normal_flip()
                flipped_pairs.add(pair_key)


# ------------------------------------------------------------------------
# 2. Khớp Đỉnh Thông Minh (Ưu tiên đỉnh gốc đứng yên cho E -> Right Click, Y Split, Shift+D)
#    & Đồng bộ MERGE (M)
# ------------------------------------------------------------------------
def match_current_verts_to_snap(bm, snap, tol=1e-4):
    ensure_bm_indices(bm)
    base_co = snap["vert_co"]
    if not base_co:
        return {}, {}

    kd = KDTree(len(base_co))
    for s_idx, co in base_co.items():
        kd.insert(co, s_idx)
    kd.balance()

    cur_to_snap = {}
    snap_to_cur = {}
    # Ưu tiên khớp các đỉnh KHÔNG được chọn (đỉnh gốc đứng yên) trước các đỉnh mới sinh ra đang được chọn
    sorted_verts = sorted(bm.verts, key=lambda v: (1 if v.select else 0, v.index))
    for v in sorted_verts:
        matches = kd.find_range(v.co, tol)
        for _, s_idx, _ in matches:
            if s_idx not in snap_to_cur:
                cur_to_snap[v.index] = s_idx
                snap_to_cur[s_idx] = v
                break

    return cur_to_snap, snap_to_cur


def apply_merge_symmetry(context, bm, axis, dist, snap):
    if not snap or axis not in snap["axis_maps"]:
        return False

    ensure_bm_indices(bm)
    n_s_verts = len(snap["vert_co"])
    if len(bm.verts) >= n_s_verts:
        return False

    cur_to_snap_v, snap_to_cur_v = match_current_verts_to_snap(bm, snap)
    missing_s_verts = set(snap["vert_co"].keys()) - set(snap_to_cur_v.keys())
    if not missing_s_verts:
        return False

    new_verts = [v for v in bm.verts if v.index not in cur_to_snap_v]

    wm = context.window_manager
    last_op_name = wm.operators[-1].bl_idname if (wm and wm.operators) else ""
    is_merge_op = last_op_name in ("MESH_OT_merge", "MESH_OT_remove_doubles")

    if not new_verts and not is_merge_op:
        return False

    axis_idx = AXES.index(axis)
    vert_map, _, _, _ = snap["axis_maps"][axis]
    uv_layer = bm.loops.layers.uv.active

    snap_adj = {}
    for sv0, sv1 in snap["edge_verts"].values():
        snap_adj.setdefault(sv0, []).append(sv1)
        snap_adj.setdefault(sv1, []).append(sv0)

    target_to_sv_group = {}
    for sv_idx in missing_s_verts:
        v_target = None
        for nb_sv in snap_adj.get(sv_idx, ()):
            if nb_sv in snap_to_cur_v:
                cur_nb = snap_to_cur_v[nb_sv]
                for e in cur_nb.link_edges:
                    cand = e.other_vert(cur_nb)
                    if cand.index not in cur_to_snap_v or cur_to_snap_v[cand.index] in STATE["sel_v"]:
                        v_target = cand
                        break
            if v_target is not None:
                break

        if v_target is None:
            if len(new_verts) == 1:
                v_target = new_verts[0]
            elif len(new_verts) > 1:
                s_co = snap["vert_co"][sv_idx]
                v_target = min(new_verts, key=lambda nv: (nv.co - s_co).length_squared)
            else:
                for sel_sv in STATE["sel_v"]:
                    if sel_sv in snap_to_cur_v:
                        v_target = snap_to_cur_v[sel_sv]
                        break

        if v_target is not None:
            target_to_sv_group.setdefault(v_target, set()).add(sv_idx)

    if not target_to_sv_group:
        return False

    did_merge = False
    for v_target, sv_group in target_to_sv_group.items():
        if not v_target.is_valid:
            continue
        anchor_mv = None
        if v_target.index in cur_to_snap_v:
            target_sv = cur_to_snap_v[v_target.index]
            sv_group.add(target_sv)
            mv_anchor_idx = vert_map.get(target_sv)
            if mv_anchor_idx is not None and mv_anchor_idx in snap_to_cur_v:
                anchor_mv = snap_to_cur_v[mv_anchor_idx]

        m_verts = []
        for sv_idx in sv_group:
            mv_idx = vert_map.get(sv_idx)
            if mv_idx is not None and mv_idx != sv_idx and mv_idx in snap_to_cur_v:
                mv = snap_to_cur_v[mv_idx]
                if mv.is_valid and mv not in m_verts:
                    m_verts.append(mv)

        if len(m_verts) < 2:
            continue

        m_co = mirror_vec(v_target.co, axis_idx)

        if uv_layer:
            m_verts_set = set(m_verts)
            affected_faces = {l.face for mv in m_verts for l in mv.link_loops}
            for mf in affected_faces:
                loops_in_mf = [l for l in mf.loops if l.vert in m_verts_set]
                if not loops_in_mf:
                    continue
                if anchor_mv is not None:
                    anchor_loops = [l for l in loops_in_mf if l.vert == anchor_mv]
                    target_uv = anchor_loops[0][uv_layer].uv.copy() if anchor_loops else (
                        sum((l[uv_layer].uv for l in loops_in_mf), Vector((0.0, 0.0))) / len(loops_in_mf)
                    )
                else:
                    target_uv = sum((l[uv_layer].uv for l in loops_in_mf), Vector((0.0, 0.0))) / len(loops_in_mf)

                for l in loops_in_mf:
                    l[uv_layer].uv = target_uv

        try:
            bmesh.ops.pointmerge(bm, verts=m_verts, merge_co=m_co)
            did_merge = True
        except Exception:
            pass

    if did_merge:
        src_side = STATE["active_side"].get(axis, "POS")
        deselect_mirror_side_elements(bm, axis_idx, src_side, dist)
        ensure_bm_indices(bm)

    return did_merge


# ------------------------------------------------------------------------
# 3. Đồng bộ Xóa (Delete) & Hàn/Gộp (Dissolve / Tris to Quads Alt+J)
# ------------------------------------------------------------------------
def apply_delete_or_dissolve_symmetry(bm, axis, snap):
    if not snap or axis not in snap["axis_maps"]:
        return False

    ensure_bm_indices(bm)
    n_s_verts = len(snap["vert_co"])
    n_s_edges = len(snap["edge_verts"])
    n_s_faces = len(snap["face_verts"])

    if len(bm.verts) > n_s_verts or len(bm.edges) > n_s_edges or len(bm.faces) > n_s_faces:
        return False
    # Bắt buộc phải có ít nhất 1 phần tử bị giảm số lượng (Tránh nhận nhầm Rotate Edge CW/CCW)
    if not (len(bm.verts) < n_s_verts or len(bm.edges) < n_s_edges or len(bm.faces) < n_s_faces):
        return False

    cur_to_snap_v, snap_to_cur_v = match_current_verts_to_snap(bm, snap)
    if len(cur_to_snap_v) != len(bm.verts):
        return False

    vert_map, edge_map, face_map, _ = snap["axis_maps"][axis]

    surviving_s_faces = {}
    has_merged_faces = False
    for f in bm.faces:
        vset = frozenset(cur_to_snap_v[v.index] for v in f.verts)
        sf_idx = snap["face_by_vset"].get(vset)
        if sf_idx is not None:
            surviving_s_faces[sf_idx] = f
        else:
            has_merged_faces = True

    surviving_s_edges = {}
    new_merged_edges = []
    for e in bm.edges:
        sv0 = cur_to_snap_v[e.verts[0].index]
        sv1 = cur_to_snap_v[e.verts[1].index]
        pair = (min(sv0, sv1), max(sv0, sv1))
        se_idx = snap["edge_by_vpair"].get(pair)
        if se_idx is not None:
            surviving_s_edges[se_idx] = e
        else:
            new_merged_edges.append(pair)

    missing_s_faces = set(snap["face_verts"].keys()) - set(surviving_s_faces.keys())
    missing_s_edges = set(snap["edge_verts"].keys()) - set(surviving_s_edges.keys())
    missing_s_verts = set(snap["vert_co"].keys()) - set(snap_to_cur_v.keys())

    if not missing_s_faces and not missing_s_edges and not missing_s_verts:
        return False

    if has_merged_faces or new_merged_edges:
        edges_replaced_by_vert_dissolve = set()
        for sv_idx in missing_s_verts:
            for se_idx in missing_s_edges:
                pair = snap["edge_verts"][se_idx]
                if sv_idx in pair:
                    other_v = pair[0] if pair[1] == sv_idx else pair[1]
                    if any(other_v in m_pair for m_pair in new_merged_edges):
                        edges_replaced_by_vert_dissolve.add(se_idx)

        true_dissolved_s_edges = missing_s_edges - edges_replaced_by_vert_dissolve
        mirror_edges_to_dissolve = []
        for se_idx in true_dissolved_s_edges:
            me_idx = edge_map.get(se_idx)
            if me_idx is not None and me_idx != se_idx and me_idx in surviving_s_edges:
                me = surviving_s_edges[me_idx]
                if me.is_valid:
                    mirror_edges_to_dissolve.append(me)

        if mirror_edges_to_dissolve:
            bmesh.ops.dissolve_edges(
                bm,
                edges=list(set(mirror_edges_to_dissolve)),
                use_verts=False,
                use_face_split=False,
            )

        if missing_s_verts:
            _, snap_to_cur_v = match_current_verts_to_snap(bm, snap)
            rem_mirror_verts = []
            for sv_idx in missing_s_verts:
                mv_idx = vert_map.get(sv_idx)
                if mv_idx is not None and mv_idx != sv_idx and mv_idx in snap_to_cur_v:
                    mv = snap_to_cur_v[mv_idx]
                    if mv.is_valid:
                        rem_mirror_verts.append(mv)
            if rem_mirror_verts:
                bmesh.ops.dissolve_verts(bm, verts=list(set(rem_mirror_verts)))

        ensure_bm_indices(bm)
        return True

    for sf_idx in missing_s_faces:
        mf_idx = face_map.get(sf_idx)
        if mf_idx is not None and mf_idx != sf_idx and mf_idx in surviving_s_faces:
            mf = surviving_s_faces[mf_idx]
            if mf.is_valid:
                bm.faces.remove(mf)

    for se_idx in missing_s_edges:
        me_idx = edge_map.get(se_idx)
        if me_idx is not None and me_idx != se_idx and me_idx in surviving_s_edges:
            me = surviving_s_edges[me_idx]
            if me.is_valid:
                bm.edges.remove(me)

    for sv_idx in missing_s_verts:
        mv_idx = vert_map.get(sv_idx)
        if mv_idx is not None and mv_idx != sv_idx and mv_idx in snap_to_cur_v:
            mv = snap_to_cur_v[mv_idx]
            if mv.is_valid:
                bm.verts.remove(mv)

    ensure_bm_indices(bm)
    return True


# ------------------------------------------------------------------------
# 4. Đồng bộ trực tiếp BEVEL (Ctrl+B), INSET (I), POKE (Alt+P), TRIANGULATE (Ctrl+T)
# ------------------------------------------------------------------------
def apply_direct_bevel_symmetry(context, bm, axis, dist, snap):
    wm = context.window_manager
    if not wm or not wm.operators:
        return False

    last_op = wm.operators[-1]
    if getattr(last_op, "bl_idname", "") != "MESH_OT_bevel":
        return False

    if not snap or axis not in snap["axis_maps"]:
        return False

    ensure_bm_indices(bm)
    axis_idx = AXES.index(axis)
    vert_map, edge_map, _, _ = snap["axis_maps"][axis]
    cur_to_snap_v, snap_to_cur_v = match_current_verts_to_snap(bm, snap)

    surviving_s_edges = {}
    for e in bm.edges:
        sv0 = cur_to_snap_v.get(e.verts[0].index)
        sv1 = cur_to_snap_v.get(e.verts[1].index)
        if sv0 is not None and sv1 is not None:
            pair = (min(sv0, sv1), max(sv0, sv1))
            se_idx = snap["edge_by_vpair"].get(pair)
            if se_idx is not None:
                surviving_s_edges[se_idx] = e

    pre_sel_e = STATE["sel_e"]
    pre_sel_v = STATE["sel_v"]

    mirror_edges = []
    for se_idx in pre_sel_e:
        me_idx = edge_map.get(se_idx)
        if me_idx is not None and me_idx not in pre_sel_e and me_idx in surviving_s_edges:
            me = surviving_s_edges[me_idx]
            if me.is_valid:
                mirror_edges.append(me)

    mirror_verts = []
    for sv_idx in pre_sel_v:
        mv_idx = vert_map.get(sv_idx)
        if mv_idx is not None and mv_idx not in pre_sel_v and mv_idx in snap_to_cur_v:
            mv = snap_to_cur_v[mv_idx]
            if mv.is_valid:
                mirror_verts.append(mv)

    props = last_op.properties
    affect = getattr(props, "affect", "EDGES")

    if affect == "VERTICES":
        geom_to_bevel = list(set(mirror_verts))
    else:
        geom_to_bevel = list(set(mirror_edges)) + list(set(mirror_verts))

    if not geom_to_bevel:
        return False

    bevel_kwargs = {
        "geom": geom_to_bevel,
        "offset": getattr(props, "offset", 0.1),
        "offset_type": getattr(props, "offset_type", "OFFSET"),
        "segments": getattr(props, "segments", 1),
        "profile": getattr(props, "profile", 0.5),
        "affect": affect,
        "clamp_overlap": getattr(props, "clamp_overlap", False),
        "loop_slide": getattr(props, "loop_slide", True),
        "mark_seam": getattr(props, "mark_seam", False),
        "mark_sharp": getattr(props, "mark_sharp", False),
        "harden_normals": getattr(props, "harden_normals", False),
        "material": getattr(props, "material", -1),
    }

    for opt_prop in ("miter_outer", "miter_inner", "spread", "face_strength_mode", "profile_type", "vmesh_method"):
        if hasattr(props, opt_prop):
            bevel_kwargs[opt_prop] = getattr(props, opt_prop)

    try:
        bmesh.ops.bevel(bm, **bevel_kwargs)
        src_side = STATE["active_side"].get(axis, "POS")
        deselect_mirror_side_elements(bm, axis_idx, src_side, dist)
        ensure_bm_indices(bm)
        return True
    except TypeError:
        try:
            bmesh.ops.bevel(
                bm,
                geom=geom_to_bevel,
                offset=getattr(props, "offset", 0.1),
                offset_type=getattr(props, "offset_type", "OFFSET"),
                segments=getattr(props, "segments", 1),
                profile=getattr(props, "profile", 0.5),
                affect=affect,
            )
            src_side = STATE["active_side"].get(axis, "POS")
            deselect_mirror_side_elements(bm, axis_idx, src_side, dist)
            ensure_bm_indices(bm)
            return True
        except Exception:
            return False


def apply_direct_face_ops_symmetry(context, bm, axis, dist, snap):
    """Đồng bộ trực tiếp các lệnh thao tác trên Mặt: Inset (I), Poke (Alt+P), Triangulate (Ctrl+T)."""
    wm = context.window_manager
    if not wm or not wm.operators:
        return False

    last_op = wm.operators[-1]
    op_name = getattr(last_op, "bl_idname", "")
    if op_name not in ("MESH_OT_inset", "MESH_OT_poke", "MESH_OT_quads_convert_to_tris"):
        return False

    if not snap or axis not in snap["axis_maps"]:
        return False

    ensure_bm_indices(bm)
    axis_idx = AXES.index(axis)
    _, _, face_map, _ = snap["axis_maps"][axis]
    cur_to_snap_v, _ = match_current_verts_to_snap(bm, snap)

    surviving_s_faces = {}
    for f in bm.faces:
        if all(v.index in cur_to_snap_v for v in f.verts):
            vset = frozenset(cur_to_snap_v[v.index] for v in f.verts)
            sf_idx = snap["face_by_vset"].get(vset)
            if sf_idx is not None:
                surviving_s_faces[sf_idx] = f

    pre_sel_f = STATE["sel_f"]
    mirror_faces = []
    for sf_idx in pre_sel_f:
        mf_idx = face_map.get(sf_idx)
        if mf_idx is not None and mf_idx != sf_idx and mf_idx not in pre_sel_f and mf_idx in surviving_s_faces:
            mf = surviving_s_faces[mf_idx]
            if mf.is_valid:
                mirror_faces.append(mf)

    if not mirror_faces:
        return False

    props = last_op.properties
    try:
        if op_name == "MESH_OT_inset":
            thickness = getattr(props, "thickness", 0.0)
            depth = getattr(props, "depth", 0.0)
            use_boundary = getattr(props, "use_boundary", True)
            use_even_offset = getattr(props, "use_even_offset", True)
            use_relative_offset = getattr(props, "use_relative_offset", False)
            use_edge_rail = getattr(props, "use_edge_rail", False)
            use_outset = getattr(props, "use_outset", False)
            use_individual = getattr(props, "use_individual", False)
            use_interpolate = getattr(props, "use_interpolate", True)

            if use_individual:
                bmesh.ops.inset_individual(
                    bm,
                    faces=list(set(mirror_faces)),
                    thickness=thickness,
                    depth=depth,
                    use_even_offset=use_even_offset,
                    use_relative_offset=use_relative_offset,
                    use_interpolate=use_interpolate,
                )
            else:
                bmesh.ops.inset_region(
                    bm,
                    faces=list(set(mirror_faces)),
                    use_boundary=use_boundary,
                    use_even_offset=use_even_offset,
                    use_relative_offset=use_relative_offset,
                    use_edge_rail=use_edge_rail,
                    thickness=thickness,
                    depth=depth,
                    use_outset=use_outset,
                    use_interpolate=use_interpolate,
                )

        elif op_name == "MESH_OT_poke":
            bmesh.ops.poke(
                bm,
                faces=list(set(mirror_faces)),
                offset=getattr(props, "offset", 0.0),
                center_mode=getattr(props, "center_mode", "MEAN_WEIGHTED"),
                use_relative_offset=getattr(props, "use_relative_offset", False),
            )

        elif op_name == "MESH_OT_quads_convert_to_tris":
            bmesh.ops.triangulate(
                bm,
                faces=list(set(mirror_faces)),
                quad_method=getattr(props, "quad_method", "BEAUTY"),
                ngon_method=getattr(props, "ngon_method", "BEAUTY"),
            )

        src_side = STATE["active_side"].get(axis, "POS")
        deselect_mirror_side_elements(bm, axis_idx, src_side, dist)
        ensure_bm_indices(bm)
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------
# 5. Đồng bộ Cắt Cạnh / Thêm Điểm / Knife (K) / Connect (J) / Loop Cut / Subdivide
# ------------------------------------------------------------------------
def apply_edge_and_face_cut_symmetry(context, bm, axis, dist, snap):
    if not snap or axis not in snap["axis_maps"]:
        return False

    wm = context.window_manager
    last_op_name = wm.operators[-1].bl_idname if (wm and wm.operators) else ""
    if last_op_name.startswith((
        "MESH_OT_extrude",
        "VIEW3D_OT_edit_mesh_extrude",
        "MESH_OT_inset",
        "MESH_OT_duplicate",
        "MESH_OT_split",
        "MESH_OT_rip",
        "MESH_OT_bridge_edge_loops",
        "MESH_OT_fill",
        "MESH_OT_edge_face_add",
        "MESH_OT_edge_rotate",
    )):
        return False

    ensure_bm_indices(bm)
    axis_idx = AXES.index(axis)
    vert_map, edge_map, _, _ = snap["axis_maps"][axis]
    uv_layer = bm.loops.layers.uv.active
    all_tris = snap["tris"]

    cur_to_snap_v, snap_to_cur_v = match_current_verts_to_snap(bm, snap)
    new_verts = [v for v in bm.verts if v.index not in cur_to_snap_v]

    surviving_s_edges = {}
    for e in bm.edges:
        sv0 = cur_to_snap_v.get(e.verts[0].index)
        sv1 = cur_to_snap_v.get(e.verts[1].index)
        if sv0 is not None and sv1 is not None:
            pair = (min(sv0, sv1), max(sv0, sv1))
            se_idx = snap["edge_by_vpair"].get(pair)
            if se_idx is not None:
                surviving_s_edges[se_idx] = e

    missing_s_edges = set(snap["edge_verts"].keys()) - set(surviving_s_edges.keys())
    if new_verts and not missing_s_edges:
        return False

    seg_tol_sq = max(dist * dist * 25.0, 1e-5)

    splits_by_s_edge = {}
    for nv in new_verts:
        best_se = None
        best_d_sq = seg_tol_sq
        for se_idx in missing_s_edges:
            sv0, sv1 = snap["edge_verts"][se_idx]
            p0 = snap["vert_co"][sv0]
            p1 = snap["vert_co"][sv1]
            d_sq, t = point_to_segment_info(nv.co, p0, p1)
            if 0.001 < t < 0.999 and d_sq <= best_d_sq:
                best_d_sq = d_sq
                best_se = se_idx

        if best_se is None:
            return False
        splits_by_s_edge.setdefault(best_se, []).append(nv)

    cur_vert_mirror = {}
    for v_idx, sv_idx in cur_to_snap_v.items():
        mv_snap_idx = vert_map.get(sv_idx)
        if mv_snap_idx is not None and mv_snap_idx in snap_to_cur_v:
            cur_vert_mirror[bm.verts[v_idx]] = snap_to_cur_v[mv_snap_idx]

    created_mirror_verts = []
    did_any_action = False

    for se_idx, nv_list in splits_by_s_edge.items():
        me_idx = edge_map.get(se_idx)
        if me_idx is None or me_idx == se_idx or me_idx not in surviving_s_edges:
            continue
        me = surviving_s_edges[me_idx]
        if not me.is_valid:
            continue

        start_v = me.verts[0]
        end_v = me.verts[1]
        total_vec = end_v.co - start_v.co
        total_len_sq = total_vec.length_squared
        if total_len_sq <= 1e-12:
            continue

        ordered_splits = []
        for nv in nv_list:
            m_co = mirror_vec(nv.co, axis_idx)
            t = (m_co - start_v.co).dot(total_vec) / total_len_sq
            ordered_splits.append((t, nv, m_co))
        ordered_splits.sort(key=lambda item: item[0])

        cur_start = start_v
        for _, nv, m_co in ordered_splits:
            cur_edge = bm.edges.get((cur_start, end_v))
            if cur_edge is None:
                break
            seg = end_v.co - cur_start.co
            seg_len_sq = seg.length_squared
            fac = max(0.001, min(0.999, (m_co - cur_start.co).dot(seg) / seg_len_sq)) if seg_len_sq > 1e-12 else 0.5
            try:
                _, new_mv = bmesh.utils.edge_split(cur_edge, cur_start, fac)
                new_mv.co = m_co
                cur_vert_mirror[nv] = new_mv
                created_mirror_verts.append(new_mv)
                cur_start = new_mv
                did_any_action = True
            except Exception:
                break

    for e in list(bm.edges):
        if not e.is_valid:
            continue
        va, vb = e.verts[0], e.verts[1]
        mva = cur_vert_mirror.get(va)
        mvb = cur_vert_mirror.get(vb)
        if mva is None or mvb is None or mva == mvb:
            continue
        if not mva.is_valid or not mvb.is_valid:
            continue
        if bm.edges.get((mva, mvb)) is not None:
            continue
        if set(mva.link_faces) & set(mvb.link_faces):
            try:
                bmesh.ops.connect_vert_pair(bm, verts=[mva, mvb])
                did_any_action = True
            except Exception:
                pass

    if uv_layer and created_mirror_verts:
        for mv in created_mirror_verts:
            if not mv.is_valid:
                continue
            for ml in mv.link_loops:
                mf = ml.face
                new_uv = interpolate_uv_from_tris(
                    mv.co, mf.calc_center_median(), mf.normal, all_tris
                )
                if new_uv is not None:
                    ml[uv_layer].uv = new_uv

    if did_any_action:
        src_side = STATE["active_side"].get(axis, "POS")
        deselect_mirror_side_elements(bm, axis_idx, src_side, dist)
        ensure_bm_indices(bm)

    return did_any_action


# ------------------------------------------------------------------------
# 6. Bộ đồng bộ Tổng Quát: EXTRUDE, FILL (F), GRID FILL, BRIDGE,
#    ROTATE EDGE, SPLIT (Y), RIP (V), DUPLICATE (Shift+D)
# ------------------------------------------------------------------------
def detect_changed_side_from_diff(bm, axis, axis_idx, dist, snap, cur_to_snap_v):
    pos_score = 0
    neg_score = 0

    for v in bm.verts:
        if v.index not in cur_to_snap_v:
            if v.co[axis_idx] > dist:
                pos_score += 2
            elif v.co[axis_idx] < -dist:
                neg_score += 2

    if pos_score > neg_score:
        return "POS"
    if neg_score > pos_score:
        return "NEG"
    return STATE["active_side"].get(axis, "POS")


def find_parent_source_face_xform(sf, cur_to_snap_v, replaced_s_faces, snap):
    sf_snap_verts = {cur_to_snap_v[v.index] for v in sf.verts if v.index in cur_to_snap_v}
    if sf_snap_verts and replaced_s_faces:
        best_sf_idx = None
        best_shared = 0
        for cand_sf_idx in replaced_s_faces:
            cand_vset = set(snap["face_verts"].get(cand_sf_idx, ()))
            shared = len(sf_snap_verts & cand_vset)
            if shared > best_shared:
                best_shared = shared
                best_sf_idx = cand_sf_idx
        if best_sf_idx is not None:
            return best_sf_idx

    # Nếu là mặt mới nối từ các đỉnh cũ (như Fill F, Bridge Edge Loops), tìm mặt gốc chứa các đỉnh đó
    if sf_snap_verts:
        best_sf_idx = None
        best_shared = 0
        for cand_sf_idx, cand_vtup in snap["face_verts"].items():
            shared = len(sf_snap_verts & set(cand_vtup))
            if shared > best_shared:
                best_shared = shared
                best_sf_idx = cand_sf_idx
        if best_sf_idx is not None:
            return best_sf_idx

    sfc = sf.calc_center_median()
    search_pool = replaced_s_faces if replaced_s_faces else snap["face_centers"].keys()
    best_sf_idx = None
    best_d_sq = 1e30
    for cand_sf_idx in search_pool:
        cand_c = snap["face_centers"].get(cand_sf_idx)
        if cand_c is not None:
            d_sq = (sfc - cand_c).length_squared
            if d_sq < best_d_sq:
                best_d_sq = d_sq
                best_sf_idx = cand_sf_idx

    return best_sf_idx


def apply_extrude_and_patch_symmetry(bm, axis, dist, snap):
    if not snap or axis not in snap["axis_maps"]:
        return False

    ensure_bm_indices(bm)
    axis_idx = AXES.index(axis)
    cur_to_snap_v, snap_to_cur_v = match_current_verts_to_snap(bm, snap)
    side = detect_changed_side_from_diff(bm, axis, axis_idx, dist, snap, cur_to_snap_v)
    STATE["active_side"][axis] = side

    vert_map, edge_map, face_map, face_uv_xform = snap["axis_maps"][axis]
    base_uvs = snap["uv_coords"]
    uv_layer = bm.loops.layers.uv.active
    crease_layer, bevel_layer = get_edge_float_layers(bm)

    unchanged_s_faces = {}
    new_faces = []
    for f in bm.faces:
        if all(v.index in cur_to_snap_v for v in f.verts):
            vset = frozenset(cur_to_snap_v[v.index] for v in f.verts)
            sf_idx = snap["face_by_vset"].get(vset)
            if sf_idx is not None and sf_idx not in unchanged_s_faces:
                unchanged_s_faces[sf_idx] = f
                continue
        new_faces.append(f)

    new_wire_edges = [
        e for e in bm.edges
        if len(e.link_faces) == 0
        and not (
            e.verts[0].index in cur_to_snap_v
            and e.verts[1].index in cur_to_snap_v
            and (min(cur_to_snap_v[e.verts[0].index], cur_to_snap_v[e.verts[1].index]),
                 max(cur_to_snap_v[e.verts[0].index], cur_to_snap_v[e.verts[1].index])) in snap["edge_by_vpair"]
        )
    ]

    if not new_faces and not new_wire_edges:
        return False

    replaced_s_faces = set(snap["face_verts"].keys()) - set(unchanged_s_faces.keys())
    dst_target_sf = {
        face_map[sf_idx] for sf_idx in replaced_s_faces
        if face_map.get(sf_idx) is not None
        and face_map.get(sf_idx) != sf_idx
        and face_map.get(sf_idx) in unchanged_s_faces
    }

    if replaced_s_faces and not dst_target_sf:
        return False

    src_new_faces = []
    for f in new_faces:
        has_pos = any(v.co[axis_idx] > dist for v in f.verts)
        has_neg = any(v.co[axis_idx] < -dist for v in f.verts)
        if has_pos and has_neg:
            continue
        c_val = f.calc_center_median()[axis_idx]
        if (side == "POS" and c_val >= -dist) or (side == "NEG" and c_val <= dist):
            src_new_faces.append(f)

    if dst_target_sf:
        dst_faces_bm = [unchanged_s_faces[mf_idx] for mf_idx in dst_target_sf]

        surviving_s_edges_set = set()
        for e in bm.edges:
            if e.verts[0].index in cur_to_snap_v and e.verts[1].index in cur_to_snap_v:
                pair = (min(cur_to_snap_v[e.verts[0].index], cur_to_snap_v[e.verts[1].index]),
                        max(cur_to_snap_v[e.verts[0].index], cur_to_snap_v[e.verts[1].index]))
                se_idx = snap["edge_by_vpair"].get(pair)
                if se_idx is not None:
                    surviving_s_edges_set.add(se_idx)

        missing_s_edges = set(snap["edge_verts"].keys()) - surviving_s_edges_set
        missing_s_verts = set(snap["vert_co"].keys()) - set(snap_to_cur_v.keys())

        mirror_edges_to_remove = {
            edge_map[se_idx] for se_idx in missing_s_edges
            if edge_map.get(se_idx) is not None
        }
        mirror_verts_to_remove = {
            vert_map[sv_idx] for sv_idx in missing_s_verts
            if vert_map.get(sv_idx) is not None
        }

        edges_cand = [e for f in dst_faces_bm for e in f.edges]
        verts_cand = [v for f in dst_faces_bm for v in f.verts]

        for f in dst_faces_bm:
            if f.is_valid:
                bm.faces.remove(f)

        for e in set(edges_cand):
            if not e.is_valid or len(e.link_faces) > 0:
                continue
            if e.verts[0].index in cur_to_snap_v and e.verts[1].index in cur_to_snap_v:
                pair = (min(cur_to_snap_v[e.verts[0].index], cur_to_snap_v[e.verts[1].index]),
                        max(cur_to_snap_v[e.verts[0].index], cur_to_snap_v[e.verts[1].index]))
                se_idx = snap["edge_by_vpair"].get(pair)
                if se_idx in mirror_edges_to_remove:
                    bm.edges.remove(e)

        for v in set(verts_cand):
            if not v.is_valid or len(v.link_faces) > 0 or len(v.link_edges) > 0:
                continue
            if v.index in cur_to_snap_v and cur_to_snap_v[v.index] in mirror_verts_to_remove:
                bm.verts.remove(v)

    src_to_dst_vert = {}
    patch_verts = {v for f in src_new_faces for v in f.verts} | {v for e in new_wire_edges for v in e.verts}

    for sv in patch_verts:
        if sv.index in cur_to_snap_v:
            s_idx = cur_to_snap_v[sv.index]
            mv_s_idx = vert_map.get(s_idx)
            if mv_s_idx is not None and mv_s_idx in snap_to_cur_v and snap_to_cur_v[mv_s_idx].is_valid:
                src_to_dst_vert[sv] = snap_to_cur_v[mv_s_idx]
                continue

        if abs(sv.co[axis_idx]) <= dist:
            src_to_dst_vert[sv] = sv
            continue

        m_co = mirror_vec(sv.co, axis_idx)
        new_mv = bm.verts.new(m_co)
        new_mv.select = False
        src_to_dst_vert[sv] = new_mv

    for se in new_wire_edges:
        dv0 = src_to_dst_vert.get(se.verts[0])
        dv1 = src_to_dst_vert.get(se.verts[1])
        if dv0 and dv1 and dv0 != dv1 and bm.edges.get((dv0, dv1)) is None:
            try:
                me = bm.edges.new((dv0, dv1))
                me.select = False
            except ValueError:
                pass

    for sf in src_new_faces:
        m_verts = [src_to_dst_vert[v] for v in reversed(sf.verts)]
        if len(set(m_verts)) < 3:
            continue
        if all(mv == sv for mv, sv in zip(m_verts, reversed(sf.verts))):
            continue
        try:
            mf = bm.faces.new(m_verts)
        except ValueError:
            continue

        mf.material_index = sf.material_index
        mf.smooth = sf.smooth
        mf.select = False

        for se in sf.edges:
            dv0 = src_to_dst_vert.get(se.verts[0])
            dv1 = src_to_dst_vert.get(se.verts[1])
            if dv0 and dv1 and dv0 != dv1:
                me = bm.edges.get((dv0, dv1))
                if me is not None:
                    me.seam = se.seam
                    me.smooth = se.smooth
                    me.select = False
                    if crease_layer is not None:
                        me[crease_layer] = se[crease_layer]
                    if bevel_layer is not None:
                        me[bevel_layer] = se[bevel_layer]

        if uv_layer:
            parent_sf_idx = find_parent_source_face_xform(sf, cur_to_snap_v, replaced_s_faces, snap)
            parent_mf_idx = face_map.get(parent_sf_idx) if parent_sf_idx is not None else None
            xform = face_uv_xform.get(parent_sf_idx) if parent_sf_idx is not None else None

            sf_loop_by_dst_v = {
                src_to_dst_vert[l.vert]: (l.vert, l[uv_layer].uv.copy(), l[uv_layer].pin_uv)
                for l in sf.loops
            }

            for ml in mf.loops:
                item = sf_loop_by_dst_v.get(ml.vert)
                if item is None:
                    continue
                sv, src_uv, src_pin = item
                ml[uv_layer].pin_uv = src_pin

                if (
                    sv.index in cur_to_snap_v
                    and parent_sf_idx is not None
                    and parent_mf_idx is not None
                ):
                    sv_s_idx = cur_to_snap_v[sv.index]
                    mv_s_idx = vert_map.get(sv_s_idx)
                    b_src_uv = base_uvs.get((parent_sf_idx, sv_s_idx))
                    b_dst_uv = base_uvs.get((parent_mf_idx, mv_s_idx))
                    if b_src_uv is not None and b_dst_uv is not None:
                        if (src_uv - b_src_uv).length_squared <= 1e-10:
                            ml[uv_layer].uv = b_dst_uv.copy()
                            continue

                if xform is not None:
                    c_a, c_b, mat = xform
                    ml[uv_layer].uv = c_b + apply_2d_mat(mat, src_uv - c_a)
                else:
                    ml[uv_layer].uv = Vector((1.0 - src_uv.x, src_uv.y))

    deselect_mirror_side_elements(bm, axis_idx, side, dist)
    ensure_bm_indices(bm)
    return True


# ------------------------------------------------------------------------
# 7. Đối xứng Chỉnh sửa UV & Pin UV (P / Alt+P) trong UV Editor
# ------------------------------------------------------------------------
def apply_uv_transform_symmetry(bm, axis, dist, snap):
    uv_layer = bm.loops.layers.uv.active
    if not uv_layer or not snap or axis not in snap["axis_maps"]:
        return

    ensure_bm_indices(bm)
    axis_idx = AXES.index(axis)
    vert_map, _, face_map, face_uv_xform = snap["axis_maps"][axis]
    base_uvs = snap["uv_coords"]
    base_pins = snap["uv_pins"]
    base_co = snap["vert_co"]

    pos_changed = neg_changed = False
    for f in bm.faces:
        f_center_val = f.calc_center_median()[axis_idx]
        for l in f.loops:
            key = (f.index, l.vert.index)
            b_uv = base_uvs.get(key)
            b_pin = base_pins.get(key)
            uv_diff = (b_uv is not None and (l[uv_layer].uv - b_uv).length_squared > 1e-10)
            pin_diff = (b_pin is not None and l[uv_layer].pin_uv != b_pin)
            if uv_diff or pin_diff:
                b_co = base_co.get(l.vert.index, l.vert.co)
                side_val = b_co[axis_idx] if abs(b_co[axis_idx]) > dist else f_center_val
                if side_val > dist:
                    pos_changed = True
                elif side_val < -dist:
                    neg_changed = True

    if pos_changed and not neg_changed:
        side = "POS"
    elif neg_changed and not pos_changed:
        side = "NEG"
    else:
        side = STATE["active_side"].get(axis, "POS")

    for f in bm.faces:
        mf_idx = face_map.get(f.index)
        xform = face_uv_xform.get(f.index)
        if mf_idx is None or mf_idx >= len(bm.faces):
            continue

        mf = bm.faces[mf_idx]
        mf_loop_by_v = {l.vert.index: l for l in mf.loops}

        f_center_val = f.calc_center_median()[axis_idx]
        for l in f.loops:
            v_idx = l.vert.index
            b_co = base_co.get(v_idx, l.vert.co)
            side_val = b_co[axis_idx] if abs(b_co[axis_idx]) > dist else f_center_val
            is_src = (side_val > dist) if side == "POS" else (side_val < -dist)
            if not is_src:
                continue

            key = (f.index, v_idx)
            mv_idx = vert_map.get(v_idx)
            ml = mf_loop_by_v.get(mv_idx)
            if ml is None:
                continue

            b_pin = base_pins.get(key)
            if b_pin is not None and l[uv_layer].pin_uv != b_pin:
                ml[uv_layer].pin_uv = l[uv_layer].pin_uv

            b_uv = base_uvs.get(key)
            if b_uv is not None and xform is not None:
                cur_uv = l[uv_layer].uv
                if (cur_uv - b_uv).length_squared > 1e-10:
                    b_muv = base_uvs.get((mf.index, mv_idx))
                    if b_muv is not None:
                        _, _, mat = xform
                        delta_uv = cur_uv - b_uv
                        ml[uv_layer].uv = b_muv + apply_2d_mat(mat, delta_uv)


# ------------------------------------------------------------------------
# Vòng lặp theo dõi thao tác (Timer 30 FPS) & Undo/Redo
# ------------------------------------------------------------------------
def is_interactive_modal_running(context):
    wm = context.window_manager
    if not wm:
        return False
    for win in wm.windows:
        modal_ops = getattr(win, "modal_operators", None)
        if modal_ops:
            for op in modal_ops:
                idname = getattr(op, "bl_idname", "")
                if idname.startswith((
                    "TRANSFORM_OT_",
                    "MESH_OT_",
                    "VIEW3D_OT_edit_mesh",
                    "VIEW3D_OT_select_box",
                    "VIEW3D_OT_select_circle",
                    "VIEW3D_OT_select_lasso",
                    "UV_OT_",
                )):
                    return True
    return False


def topo_symmetry_timer():
    try:
        context = bpy.context
        if STATE["is_processing"]:
            return 0.03

        obj = getattr(context, "edit_object", None)
        if not obj or obj.type != "MESH" or obj.mode != "EDIT":
            STATE["obj_name"] = ""
            clear_overlay_data()
            return 0.08

        settings = getattr(context.scene, "topo_uv_sym_v8", None)
        if not settings or not settings.enabled:
            clear_overlay_data()
            return 0.08

        me = obj.data
        active_axes = get_native_active_axes(me)
        if not active_axes:
            STATE["last_axes"] = ()
            clear_overlay_data()
            return 0.08

        bm = bmesh.from_edit_mesh(me)
        dist = settings.merge_dist

        if is_interactive_modal_running(context):
            if STATE["snap"] is not None and (len(bm.verts), len(bm.edges), len(bm.faces)) == STATE["tot"]:
                update_purple_mirror_overlay(obj, bm, active_axes, STATE["snap"])
                tag_redraw_all_views()
            return 0.03

        if STATE["obj_name"] != obj.name or STATE["last_axes"] != active_axes or STATE["snap"] is None:
            STATE["obj_name"] = obj.name
            STATE["last_axes"] = active_axes
            STATE["is_processing"] = True
            try:
                record_mesh_baseline(bm, dist)
                update_purple_mirror_overlay(obj, bm, active_axes, STATE["snap"])
                tag_redraw_all_views()
            finally:
                STATE["is_processing"] = False
            return 0.03

        snap = STATE["snap"]
        topo_changed = has_topo_connectivity_changed(bm, snap)
        geom_or_attr_changed = topo_changed or has_3d_geom_or_attr_changed(bm, snap)
        uv_changed = (not geom_or_attr_changed) and settings.preserve_uv and has_uv_changed(bm, snap)

        if not geom_or_attr_changed and not uv_changed:
            if update_selection_and_active_side(bm, dist):
                update_purple_mirror_overlay(obj, bm, active_axes, snap)
                tag_redraw_all_views()
            return 0.03

        STATE["is_processing"] = True
        try:
            if geom_or_attr_changed:
                for axis in active_axes:
                    if not topo_changed:
                        apply_3d_transform_and_attributes_symmetry(bm, axis, dist, snap)
                    else:
                        handled = apply_merge_symmetry(context, bm, axis, dist, snap)
                        if not handled:
                            handled = apply_delete_or_dissolve_symmetry(bm, axis, snap)
                        if not handled:
                            handled = apply_direct_bevel_symmetry(context, bm, axis, dist, snap)
                        if not handled:
                            handled = apply_direct_face_ops_symmetry(context, bm, axis, dist, snap)
                        if not handled:
                            handled = apply_edge_and_face_cut_symmetry(context, bm, axis, dist, snap)
                        if not handled:
                            apply_extrude_and_patch_symmetry(bm, axis, dist, snap)

                bm.normal_update()
                record_mesh_baseline(bm, dist)
                update_purple_mirror_overlay(obj, bm, active_axes, STATE["snap"])
                safe_update_edit_mesh(me, destructive=True)
                tag_redraw_all_views()

            elif uv_changed:
                for axis in active_axes:
                    apply_uv_transform_symmetry(bm, axis, dist, snap)
                record_mesh_baseline(bm, dist)
                update_purple_mirror_overlay(obj, bm, active_axes, STATE["snap"])
                safe_update_edit_mesh(me, destructive=False)
                tag_redraw_all_views()

        finally:
            STATE["is_processing"] = False

    except Exception:
        STATE["is_processing"] = False

    return 0.03


@persistent
def on_undo_redo_post(scene, *_):
    context = bpy.context
    obj = getattr(context, "edit_object", None)
    if not obj or obj.type != "MESH" or obj.mode != "EDIT":
        return

    settings = getattr(context.scene, "topo_uv_sym_v8", None)
    if not settings or not settings.enabled:
        return

    me = obj.data
    STATE["is_processing"] = True
    try:
        bm = bmesh.from_edit_mesh(me)
        record_mesh_baseline(bm, settings.merge_dist)
        active_axes = get_native_active_axes(me)
        update_purple_mirror_overlay(obj, bm, active_axes, STATE["snap"])
        tag_redraw_all_views()
    except Exception:
        pass
    finally:
        STATE["is_processing"] = False


# ------------------------------------------------------------------------
# Nút Ép đối xứng thủ công cho vùng chọn & Giao diện Popover
# ------------------------------------------------------------------------
class MESH_OT_topo_sym_snap_selected(bpy.types.Operator):
    bl_idname = "mesh.topo_sym_snap_selected"
    bl_label = "Ép đối xứng đỉnh đang chọn"
    bl_description = "Ép các đỉnh màu tím bên kia nhảy về đúng tọa độ đối xứng tuyệt đối của các đỉnh đang chọn"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = getattr(context, "edit_object", None)
        if not obj or obj.type != "MESH":
            return {"CANCELLED"}

        me = obj.data
        settings = context.scene.topo_uv_sym_v8
        active_axes = get_native_active_axes(me)
        if not active_axes:
            me.use_mirror_x = True
            active_axes = ("X",)

        bm = bmesh.from_edit_mesh(me)
        ensure_bm_indices(bm)
        snap = STATE["snap"] or capture_mesh_snapshot(bm, settings.merge_dist)

        for axis in active_axes:
            axis_idx = AXES.index(axis)
            vert_map = snap["axis_maps"][axis][0]
            for v in bm.verts:
                if v.select:
                    mv_idx = vert_map.get(v.index)
                    if mv_idx is not None and mv_idx != v.index and mv_idx < len(bm.verts):
                        bm.verts[mv_idx].co = mirror_vec(v.co, axis_idx)

        bm.normal_update()
        record_mesh_baseline(bm, settings.merge_dist)
        update_purple_mirror_overlay(obj, bm, active_axes, STATE["snap"])
        safe_update_edit_mesh(me, destructive=False)
        tag_redraw_all_views()
        return {"FINISHED"}


def on_toggle_enabled(settings, context):
    obj = getattr(context, "edit_object", None)
    if not obj or obj.type != "MESH" or obj.mode != "EDIT":
        clear_overlay_data()
        return

    me = obj.data
    if settings.enabled:
        if not (me.use_mirror_x or me.use_mirror_y or me.use_mirror_z):
            me.use_mirror_x = True

        active_axes = get_native_active_axes(me)
        STATE["last_axes"] = active_axes
        STATE["is_processing"] = True
        try:
            bm = bmesh.from_edit_mesh(me)
            record_mesh_baseline(bm, settings.merge_dist)
            update_purple_mirror_overlay(obj, bm, active_axes, STATE["snap"])
            tag_redraw_all_views()
        finally:
            STATE["is_processing"] = False
    else:
        clear_overlay_data()


class TOPOSYM_PG_settings_v8(bpy.types.PropertyGroup):
    enabled: bpy.props.BoolProperty(
        name="Topo & UV Symmetry",
        description="Chọn 1 bên giữ nguyên Gizmo + Highlight tím 3D & UV + Đồng bộ toàn bộ thao tác Modeling & UV",
        default=False,
        update=on_toggle_enabled,
    )
    show_purple_mirror: bpy.props.BoolProperty(
        name="Highlight tím (3D & UV)",
        description="Tô màu tím lên các Đỉnh/Cạnh/Mặt đối xứng trên cả 3D Viewport và UV Editor",
        default=True,
        update=lambda s, c: tag_redraw_all_views(),
    )
    overlay_alpha: bpy.props.FloatProperty(
        name="Độ đậm màu tím",
        description="Độ đậm của lớp phủ màu tím bên phía đối xứng",
        default=0.35,
        min=0.05,
        max=0.9,
        subtype="FACTOR",
        update=lambda s, c: tag_redraw_all_views(),
    )
    preserve_uv: bpy.props.BoolProperty(
        name="Đồng bộ & Bảo toàn UV",
        description="Tự động đồng bộ UV và Pin UV đối ứng trên mọi thao tác 3D và UV Editor",
        default=True,
    )
    merge_dist: bpy.props.FloatProperty(
        name="Merge Distance",
        description="Khoảng cách nhận diện các điểm đối xứng và điểm nằm trên trục tâm",
        default=0.0005,
        min=0.00001,
        max=0.1,
        step=0.01,
        precision=4,
    )


class VIEW3D_PT_topo_symmetry_popover_v8(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_label = "Topo & UV Symmetry v8.0"
    bl_ui_units_x = 14

    def draw(self, context):
        layout = self.layout
        settings = context.scene.topo_uv_sym_v8
        col = layout.column(align=True)
        col.prop(settings, "show_purple_mirror")
        if settings.show_purple_mirror:
            col.prop(settings, "overlay_alpha")
        col.separator()
        col.prop(settings, "preserve_uv")
        col.prop(settings, "merge_dist", text="Sai số tâm")
        col.separator()
        col.operator("mesh.topo_sym_snap_selected", icon="MOD_MIRROR")


def draw_compact_button(layout, context):
    settings = getattr(context.scene, "topo_uv_sym_v8", None)
    if not settings:
        return
    row = layout.row(align=True)
    row.prop(
        settings,
        "enabled",
        text="",
        icon="CHECKBOX_HLT" if settings.enabled else "CHECKBOX_DEHLT",
        toggle=True,
    )
    row.popover(panel="VIEW3D_PT_topo_symmetry_popover_v8", text="")


def draw_in_tool_header(self, context):
    if context.mode == "EDIT_MESH":
        draw_compact_button(self.layout, context)


def draw_in_main_header(self, context):
    if context.mode == "EDIT_MESH" and not context.space_data.show_region_tool_header:
        draw_compact_button(self.layout, context)


# ------------------------------------------------------------------------
# Dọn dẹp Timer / Draw Handler cũ & Đăng ký Add-on
# ------------------------------------------------------------------------
CLASSES = (
    MESH_OT_topo_sym_snap_selected,
    TOPOSYM_PG_settings_v8,
    VIEW3D_PT_topo_symmetry_popover_v8,
)


def cleanup_legacy_timers_and_handlers():
    for prop_name in (
        "topo_sym_settings",
        "topo_uv_sym_v3",
        "topo_uv_sym_v4",
        "topo_uv_sym_v5",
        "topo_uv_sym_v6",
        "topo_uv_sym_v7",
        "topo_uv_sym_v8",
    ):
        if hasattr(bpy.types.Scene, prop_name):
            try:
                delattr(bpy.types.Scene, prop_name)
            except Exception:
                pass

    for t_key in (
        "_topo_uv_sym_v3_timer",
        "_topo_uv_sym_v4_timer",
        "_topo_uv_sym_v5_timer",
        "_topo_uv_sym_v6_timer",
        "_topo_uv_sym_v7_timer",
        TIMER_KEY,
    ):
        old_timer = bpy.app.driver_namespace.get(t_key)
        if old_timer is not None and bpy.app.timers.is_registered(old_timer):
            try:
                bpy.app.timers.unregister(old_timer)
            except Exception:
                pass

    for d_key in (
        "_topo_uv_sym_v5_draw",
        "_topo_uv_sym_v6_draw",
        "_topo_uv_sym_v7_draw",
        DRAW_3D_KEY,
    ):
        old_draw = bpy.app.driver_namespace.get(d_key)
        if old_draw is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(old_draw, "WINDOW")
            except Exception:
                pass
            bpy.app.driver_namespace.pop(d_key, None)

    old_uv_draw = bpy.app.driver_namespace.get(DRAW_UV_KEY)
    if old_uv_draw is not None:
        try:
            bpy.types.SpaceImageEditor.draw_handler_remove(old_uv_draw, "WINDOW")
        except Exception:
            pass
        bpy.app.driver_namespace.pop(DRAW_UV_KEY, None)

    for h_list in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        for fn in list(h_list):
            if getattr(fn, "__name__", "") == "on_undo_redo_post":
                h_list.remove(fn)


def register():
    cleanup_legacy_timers_and_handlers()

    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.topo_uv_sym_v8 = bpy.props.PointerProperty(type=TOPOSYM_PG_settings_v8)
    bpy.types.VIEW3D_HT_tool_header.append(draw_in_tool_header)
    bpy.types.VIEW3D_HT_header.append(draw_in_main_header)

    bpy.app.handlers.undo_post.append(on_undo_redo_post)
    bpy.app.handlers.redo_post.append(on_undo_redo_post)

    draw_3d = bpy.types.SpaceView3D.draw_handler_add(
        draw_purple_mirror_3d_callback, (), "WINDOW", "POST_VIEW"
    )
    bpy.app.driver_namespace[DRAW_3D_KEY] = draw_3d

    draw_uv = bpy.types.SpaceImageEditor.draw_handler_add(
        draw_purple_mirror_uv_callback, (), "WINDOW", "POST_PIXEL"
    )
    bpy.app.driver_namespace[DRAW_UV_KEY] = draw_uv

    bpy.app.driver_namespace[TIMER_KEY] = topo_symmetry_timer
    bpy.app.timers.register(topo_symmetry_timer, persistent=True)


def unregister():
    cleanup_legacy_timers_and_handlers()
    clear_overlay_data()

    try:
        bpy.types.VIEW3D_HT_tool_header.remove(draw_in_tool_header)
        bpy.types.VIEW3D_HT_header.remove(draw_in_main_header)
    except Exception:
        pass

    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


if __name__ == "__main__":
    register()