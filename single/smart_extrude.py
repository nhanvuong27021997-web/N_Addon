bl_info = {
    "name": "3ds Max Smart Extrude + Auto Straight UV + Planar Gizmo",
    "author": "Custom Blender Addon",
    "version": (1, 4, 2),
    "blender": (3, 0, 0),
    "location": "View3D > Gizmo / Alt+E / Ctrl+Shift+E | Sidebar (N) > Smart Extrude",
    "description": "Smart Extrude tự động Boolean nối lưới / đục lỗ, hỗ trợ Plane, giữ Material, kèm Gizmo Trục Xiên & Auto Straight UV",
    "category": "Mesh",
}

import bpy
import bmesh
from collections import deque
from bpy.app.handlers import persistent
from mathutils import Vector, Matrix
from bpy_extras.view3d_utils import location_3d_to_region_2d
from bpy.props import FloatProperty, EnumProperty, BoolProperty


# =====================================================================
# BỘ NHỚ TẠM AN TOÀN CHO LIVE GIZMO SESSION (KHÔNG GIỮ CON TRỎ BMESH)
# =====================================================================

_LAST_SESSION = {
    "obj_name": None,
    "backup_mesh_name": None,
    "sel_face_indices": [],
    "cap_signature": None,
    "distance": 0.0,
    "slant_x": 0.0,
    "slant_y": 0.0,
}


def clear_last_session():
    mesh_name = _LAST_SESSION.get("backup_mesh_name")
    if mesh_name:
        me_old = bpy.data.meshes.get(mesh_name)
        if me_old is not None:
            try:
                bpy.data.meshes.remove(me_old)
            except Exception:
                pass
    _LAST_SESSION["obj_name"] = None
    _LAST_SESSION["backup_mesh_name"] = None
    _LAST_SESSION["sel_face_indices"] = []
    _LAST_SESSION["cap_signature"] = None
    _LAST_SESSION["distance"] = 0.0
    _LAST_SESSION["slant_x"] = 0.0
    _LAST_SESSION["slant_y"] = 0.0


def compute_selection_signature(bm):
    """Tạo chữ ký hình học của các Face đang chọn để nhận diện vùng chọn."""
    sel_faces = [f for f in bm.faces if f.is_valid and f.select and not f.hide]
    if not sel_faces:
        return None
    center = sum((f.calc_center_median() for f in sel_faces), Vector((0.0, 0.0, 0.0))) / len(sel_faces)
    return (
        len(sel_faces),
        round(center.x, 3),
        round(center.y, 3),
        round(center.z, 3),
    )


def ensure_bmesh_layers(bm):
    """
    Luôn khởi tạo UV Layer và Tag Layer TRƯỚC KHI lấy bất kỳ tham chiếu BMFace/BMVert nào
    để tránh lỗi ReferenceError trên Blender 5.x.
    """
    uv_layer = bm.loops.layers.uv.verify()
    tag_layer = bm.faces.layers.int.get("max_smart_ext_tag")
    if tag_layer is None:
        tag_layer = bm.faces.layers.int.new("max_smart_ext_tag")
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return uv_layer, tag_layer


# =====================================================================
# CÁC HÀM XỬ LÝ HÌNH HỌC & TRẢI UV THẲNG HÀNG (AUTO STRAIGHT UV)
# =====================================================================

def compute_mesh_texel_scale(bm, uv_layer):
    """Tính tỉ lệ UV / 3D hiện có của lưới để dải UV mới khớp Texel Density."""
    sum_uv = 0.0
    sum_3d = 0.0
    for f in bm.faces:
        if not f.is_valid or f.hide:
            continue
        loops = f.loops
        n = len(loops)
        for i in range(n):
            l1 = loops[i]
            l2 = loops[(i + 1) % n]
            d3d = (l2.vert.co - l1.vert.co).length
            if d3d > 1e-6:
                duv = (l2[uv_layer].uv - l1[uv_layer].uv).length
                if duv > 1e-6:
                    sum_uv += duv
                    sum_3d += d3d

    if sum_3d > 1e-5 and sum_uv > 1e-5:
        return sum_uv / sum_3d
    return 0.25


def get_selected_face_islands(bm):
    """Tách các Face đang chọn thành các cụm (Islands) liên thông."""
    sel_faces = [f for f in bm.faces if f.is_valid and f.select and not f.hide]
    sel_set = set(sel_faces)
    visited = set()
    islands = []

    for f in sel_faces:
        if f in visited or not f.is_valid:
            continue
        island = []
        queue = deque([f])
        visited.add(f)
        while queue:
            curr = queue.popleft()
            if not curr.is_valid:
                continue
            island.append(curr)
            for e in curr.edges:
                for nbr in e.link_faces:
                    if nbr in sel_set and nbr not in visited and nbr.is_valid:
                        visited.add(nbr)
                        queue.append(nbr)
        if island:
            islands.append(island)

    return islands


def extract_ordered_boundary_loops(island_faces):
    """
    Tìm các cạnh viền (Boundary Loops) của cụm Face đang chọn và sắp xếp nối đuôi nhau
    để tính chiều dài chu vi liên tục cho dải UV (UV Strip).
    """
    valid_faces = [f for f in island_faces if f.is_valid]
    island_set = set(valid_faces)
    boundary_directed = []

    for f in valid_faces:
        loops = f.loops
        m = len(loops)
        for i in range(m):
            l_curr = loops[i]
            l_next = loops[(i + 1) % m]
            e = l_curr.edge
            adj_in_island = [lf for lf in e.link_faces if lf in island_set]
            if len(adj_in_island) == 1:
                boundary_directed.append((l_curr.vert, l_next.vert, e, f))

    unused = set(range(len(boundary_directed)))
    start_map = {}
    for idx, (va, vb, _, _) in enumerate(boundary_directed):
        start_map.setdefault(va.index, []).append(idx)

    ordered_chains = []
    while unused:
        first_idx = next(iter(unused))
        unused.remove(first_idx)
        chain = [boundary_directed[first_idx]]
        curr_vb = chain[-1][1]

        while True:
            candidates = [i for i in start_map.get(curr_vb.index, []) if i in unused]
            if not candidates:
                break
            nxt_idx = candidates[0]
            unused.remove(nxt_idx)
            chain.append(boundary_directed[nxt_idx])
            curr_vb = chain[-1][1]

        ordered_chains.append(chain)

    return ordered_chains


def compute_island_local_frame(island_faces):
    """
    Tính tâm 3D và hệ trục tọa độ địa phương (t1=X, t2=Y, n_ext=Z) bám theo cạnh dài nhất
    của cụm Face để các trục của Gizmo luôn thẳng hàng với cạnh lưới.
    """
    valid_faces = [f for f in island_faces if f.is_valid]
    if not valid_faces:
        return Vector((0, 0, 0)), Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))

    center = sum((f.calc_center_median() for f in valid_faces), Vector((0.0, 0.0, 0.0))) / len(valid_faces)
    n_ext = Vector((0.0, 0.0, 0.0))
    for f in valid_faces:
        n_ext += f.normal * f.calc_area()
    if n_ext.length < 1e-7:
        n_ext = valid_faces[0].normal.copy()
    n_ext.normalize()

    island_set = set(valid_faces)
    best_edge_vec = None
    best_len = -1.0

    for f in valid_faces:
        for e in f.edges:
            if len([lf for lf in e.link_faces if lf in island_set]) == 1:
                v_dir = e.verts[1].co - e.verts[0].co
                proj = v_dir - n_ext * v_dir.dot(n_ext)
                if proj.length > best_len:
                    best_len = proj.length
                    best_edge_vec = proj

    if best_edge_vec is not None and best_len > 1e-6:
        t1 = best_edge_vec.normalized()
    else:
        ref = Vector((1.0, 0.0, 0.0)) if abs(n_ext.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        t1 = (ref - n_ext * ref.dot(n_ext)).normalized()

    t2 = n_ext.cross(t1).normalized()
    return center, t1, t2, n_ext


def is_island_on_flat_or_open_surface(bm, island_faces):
    """Kiểm tra xem cụm Face đang chọn có nằm trên tấm Plane phẳng / lưới hở hay không."""
    valid_faces = [f for f in island_faces if f.is_valid]
    if not valid_faces:
        return False

    island_set = set(valid_faces)
    n_ext = Vector((0.0, 0.0, 0.0))
    for f in valid_faces:
        n_ext += f.normal * f.calc_area()
    if n_ext.length < 1e-7:
        n_ext = valid_faces[0].normal.copy()
    n_ext.normalize()

    for f in valid_faces:
        for e in f.edges:
            for lf in e.link_faces:
                if lf not in island_set and lf.is_valid and not lf.hide:
                    if abs(lf.normal.dot(n_ext)) < 0.985:
                        return False

    center = sum((f.calc_center_median() for f in valid_faces), Vector((0, 0, 0))) / len(valid_faces)
    for f in bm.faces:
        if not f.is_valid or f in island_set or f.hide:
            continue
        dist_along_n = (f.calc_center_median() - center).dot(n_ext)
        if abs(dist_along_n) > 1e-3:
            return False

    return True


def project_loop_uv_on_wall(co, wall, uv_axis, uv_scale):
    """Tính tọa độ UV phẳng tuyệt đối cho 1 đỉnh 3D nằm trên mặt tường Extrude."""
    rel = co - wall['va']
    along_edge = max(0.0, min(wall['len'], rel.dot(wall['tangent'])))
    perp_vec = rel - wall['tangent'] * rel.dot(wall['tangent'])
    along_ext = perp_vec.length

    dist_s = (wall['s_start'] + along_edge) * uv_scale
    dist_h = along_ext * uv_scale

    u0, v0 = wall['u_origin'], wall['v_origin']
    if uv_axis == 'U':
        return Vector((u0 + dist_s, v0 + dist_h))
    else:
        return Vector((u0 + dist_h, v0 + dist_s))


def get_valid_boolean_solver(preferred='EXACT'):
    """Lấy tên Solver hợp lệ tùy theo phiên bản Blender (3.x / 4.x / 5.x)."""
    try:
        items = list(bpy.ops.mesh.intersect_boolean.get_rna_type().properties['solver'].enum_items.keys())
        if preferred in items:
            return preferred
        if preferred == 'FAST' and 'FLOAT' in items:
            return 'FLOAT'
        if 'EXACT' in items:
            return 'EXACT'
        if 'FAST' in items:
            return 'FAST'
        if 'FLOAT' in items:
            return 'FLOAT'
        return items[0]
    except Exception:
        return 'EXACT'


def execute_direct_plane_extrude(
    bm, islands, distance, slant_x, slant_y,
    uv_layer, uv_scale, uv_axis, auto_uv, unfold_cap, mark_seams
):
    """
    Xử lý Extrude trực tiếp cho tấm Plane (hỗ trợ cả đẩy thẳng Z lẫn đẩy xiên X/Y),
    giữ nguyên 100% Material, Normal và trải Auto Straight UV.
    """
    cap_faces = []
    faces_to_delete = []

    for island_faces in islands:
        valid_faces = [f for f in island_faces if f.is_valid]
        if not valid_faces:
            continue

        center, t1, t2, n_ext = compute_island_local_frame(valid_faces)
        offset_vec = n_ext * distance + t1 * slant_x + t2 * slant_y

        u_vals = [l[uv_layer].uv.x for f in valid_faces for l in f.loops]
        v_vals = [l[uv_layer].uv.y for f in valid_faces for l in f.loops]
        u_origin = (max(u_vals) if u_vals else 0.0) + 0.03
        v_origin = min(v_vals) if v_vals else 0.0
        cap_u_center = sum(u_vals) / len(u_vals) if u_vals else 0.5
        cap_v_center = sum(v_vals) / len(v_vals) if v_vals else 0.5
        new_center = center + offset_vec

        chains = extract_ordered_boundary_loops(valid_faces)
        island_set = set(valid_faces)
        island_verts = list({v for f in valid_faces for v in f.verts if v.is_valid})

        has_outer_faces = any(
            any(lf not in island_set for lf in v.link_faces if lf.is_valid)
            for v in island_verts
        )

        # Lưu bản ghi dữ liệu Face trước khi thêm đỉnh/mặt mới
        face_records = []
        for f in valid_faces:
            face_records.append({
                'face': f,
                'verts': [l.vert for l in f.loops],
                'uvs': [l[uv_layer].uv.copy() for l in f.loops],
                'mat_idx': f.material_index,
                'smooth': f.smooth,
            })

        chain_records = []
        for chain in chains:
            c_rec = []
            for va, vb, e_orig, f_orig in chain:
                c_rec.append((
                    va, vb, va.co.copy(), vb.co.copy(),
                    e_orig, f_orig.material_index, f_orig.smooth
                ))
            chain_records.append(c_rec)

        if not has_outer_faces and abs(distance) > 1e-5:
            top_verts = {v: bm.verts.new(v.co + offset_vec) for v in island_verts}
            for rec in face_records:
                v_top_list = [top_verts[v] for v in rec['verts']]
                if distance >= 0.0:
                    f_top = bm.faces.new(v_top_list)
                    rec['face'].normal_flip()
                    top_uvs = rec['uvs']
                else:
                    f_top = bm.faces.new(v_top_list[::-1])
                    top_uvs = rec['uvs'][::-1]

                f_top.material_index = rec['mat_idx']
                f_top.smooth = rec['smooth']
                cap_faces.append(f_top)

                for l_top, uv_orig in zip(f_top.loops, top_uvs):
                    if auto_uv and unfold_cap:
                        rel_3d = l_top.vert.co - new_center
                        l_top[uv_layer].uv = Vector((
                            cap_u_center + rel_3d.dot(t1) * uv_scale,
                            cap_v_center + rel_3d.dot(t2) * uv_scale
                        ))
                    else:
                        l_top[uv_layer].uv = uv_orig

            for c_rec in chain_records:
                s_accum = 0.0
                for idx_in_chain, (va, vb, va_co, vb_co, e_orig, mat_idx, is_smooth) in enumerate(c_rec):
                    edge_vec = vb_co - va_co
                    edge_len = edge_vec.length
                    if edge_len < 1e-7:
                        continue
                    tangent = edge_vec / edge_len
                    va_t, vb_t = top_verts[va], top_verts[vb]
                    quad_verts = (va, vb, vb_t, va_t) if distance >= 0.0 else (vb, va, va_t, vb_t)
                    try:
                        f_side = bm.faces.new(quad_verts)
                    except ValueError:
                        continue
                    f_side.material_index = mat_idx
                    f_side.smooth = is_smooth

                    w_desc = {
                        'va': va_co,
                        'tangent': tangent,
                        'len': edge_len,
                        's_start': s_accum,
                        'n_ext': n_ext,
                        'u_origin': u_origin,
                        'v_origin': v_origin,
                    }
                    if auto_uv:
                        for l in f_side.loops:
                            l[uv_layer].uv = project_loop_uv_on_wall(l.vert.co, w_desc, uv_axis, uv_scale)
                    if mark_seams and auto_uv:
                        for e_s in f_side.edges:
                            if e_s == e_orig or (idx_in_chain == 0 and va in e_s.verts and va_t in e_s.verts):
                                e_s.seam = True
                    s_accum += edge_len
                u_origin += (s_accum * uv_scale) + 0.03
        else:
            moved_verts = {v: bm.verts.new(v.co + offset_vec) for v in island_verts}

            for rec in face_records:
                new_v_list = [moved_verts[v] for v in rec['verts']]
                try:
                    f_cap = bm.faces.new(new_v_list)
                except ValueError:
                    continue
                f_cap.material_index = rec['mat_idx']
                f_cap.smooth = rec['smooth']
                for l_new, uv_orig in zip(f_cap.loops, rec['uvs']):
                    if auto_uv and unfold_cap:
                        rel_3d = l_new.vert.co - new_center
                        l_new[uv_layer].uv = Vector((
                            cap_u_center + rel_3d.dot(t1) * uv_scale,
                            cap_v_center + rel_3d.dot(t2) * uv_scale
                        ))
                    else:
                        l_new[uv_layer].uv = uv_orig
                cap_faces.append(f_cap)
                faces_to_delete.append(rec['face'])

            for c_rec in chain_records:
                s_accum = 0.0
                for idx_in_chain, (va, vb, va_co, vb_co, e_orig, mat_idx, is_smooth) in enumerate(c_rec):
                    edge_vec = vb_co - va_co
                    edge_len = edge_vec.length
                    if edge_len < 1e-7:
                        continue
                    tangent = edge_vec / edge_len
                    va_m, vb_m = moved_verts[va], moved_verts[vb]

                    quad_verts = (va, vb, vb_m, va_m)
                    try:
                        f_side = bm.faces.new(quad_verts)
                    except ValueError:
                        continue

                    f_side.material_index = mat_idx
                    f_side.smooth = is_smooth

                    w_desc = {
                        'va': va_co,
                        'tangent': tangent,
                        'len': edge_len,
                        's_start': s_accum,
                        'n_ext': n_ext,
                        'u_origin': u_origin,
                        'v_origin': v_origin,
                    }
                    if auto_uv:
                        for l in f_side.loops:
                            l[uv_layer].uv = project_loop_uv_on_wall(l.vert.co, w_desc, uv_axis, uv_scale)

                    if mark_seams and auto_uv:
                        for e_s in f_side.edges:
                            if (va in e_s.verts and vb in e_s.verts) or (va_m in e_s.verts and vb_m in e_s.verts):
                                e_s.seam = True
                            elif idx_in_chain == 0 and va in e_s.verts and va_m in e_s.verts:
                                e_s.seam = True

                    s_accum += edge_len
                u_origin += (s_accum * uv_scale) + 0.03

    valid_del = [f for f in faces_to_delete if f.is_valid]
    if valid_del:
        bmesh.ops.delete(bm, geom=valid_del, context='FACES')

    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    for v in bm.verts:
        v.select = False
    for e in bm.edges:
        e.select = False
    for f in bm.faces:
        f.select = False

    for f in cap_faces:
        if f.is_valid:
            f.select = True
            for e in f.edges:
                e.select = True
            for v in f.verts:
                v.select = True

    bm.normal_update()
    bm.select_flush_mode()
    return True


def execute_smart_extrude_bmesh(
    context, obj, bm,
    distance=0.0,
    slant_x=0.0,
    slant_y=0.0,
    mode='AUTO',
    solver='EXACT',
    uv_axis='U',
    auto_uv=True,
    unfold_cap=True,
    mark_seams=True,
    merge_threshold=0.0005
):
    """
    Thực thi Smart Extrude trên BMesh:
    Hỗ trợ đẩy thẳng theo Pháp tuyến (Z) và đẩy xiên theo trục X, Y hoặc mặt phẳng xiên XZ, YZ.
    """
    bm = bmesh.from_edit_mesh(obj.data)
    uv_layer, tag_layer = ensure_bmesh_layers(bm)

    islands = get_selected_face_islands(bm)
    if not islands:
        return False

    has_depth = abs(distance) >= 1e-5
    has_slant = abs(slant_x) >= 1e-5 or abs(slant_y) >= 1e-5

    if not (has_depth or has_slant):
        return True

    uv_scale = compute_mesh_texel_scale(bm, uv_layer)

    # Nếu thao tác trên tấm Plane phẳng HOẶC chỉ trượt xiên khi chưa có độ sâu Z
    is_flat_plane = all(is_island_on_flat_or_open_surface(bm, isl) for isl in islands)
    if (mode in {'AUTO', 'UNION', 'CUT'} and is_flat_plane) or not has_depth:
        execute_direct_plane_extrude(
            bm, islands, distance, slant_x, slant_y,
            uv_layer, uv_scale, uv_axis, auto_uv, unfold_cap, mark_seams
        )
        bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
        return True

    if mode == 'MANIFOLD':
        op_mode = 'MANIFOLD'
    elif mode == 'CUT':
        op_mode = 'CUT'
    elif mode == 'UNION':
        op_mode = 'UNION'
    else:
        op_mode = 'CUT' if distance < 0.0 else 'UNION'

    # -----------------------------------------------------------------
    # NHÁNH 1: EXTRUDE MANIFOLD + AUTO STRAIGHT UV
    # -----------------------------------------------------------------
    if op_mode == 'MANIFOLD':
        wall_descriptors = []
        ext_vec_world = Vector((0.0, 0.0, 0.0))

        for island_faces in islands:
            valid_faces = [f for f in island_faces if f.is_valid]
            if not valid_faces:
                continue
            _, t1, t2, n_ext = compute_island_local_frame(valid_faces)
            ext_vec = n_ext * distance + t1 * slant_x + t2 * slant_y
            ext_vec_world = ext_vec

            u_max = max((l[uv_layer].uv.x for f in valid_faces for l in f.loops), default=0.0)
            v_min = min((l[uv_layer].uv.y for f in valid_faces for l in f.loops), default=0.0)
            u_origin = u_max + 0.03
            v_origin = v_min

            chains = extract_ordered_boundary_loops(valid_faces)
            for chain in chains:
                s_accum = 0.0
                for va, vb, _, f_orig in chain:
                    edge_vec = vb.co - va.co
                    edge_len = edge_vec.length
                    if edge_len < 1e-7:
                        continue
                    tangent = edge_vec / edge_len
                    wall_norm = tangent.cross(ext_vec.normalized()).normalized()
                    wall_descriptors.append({
                        'va': va.co.copy(),
                        'vb': vb.co.copy(),
                        'tangent': tangent,
                        'len': edge_len,
                        's_start': s_accum,
                        'n_ext': n_ext,
                        'wall_norm': wall_norm,
                        'u_origin': u_origin,
                        'v_origin': v_origin,
                        'max_depth': ext_vec.length + 0.02,
                        'mat_idx': f_orig.material_index,
                    })
                    s_accum += edge_len
                u_origin += (s_accum * uv_scale) + 0.03

        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
        try:
            bpy.ops.mesh.extrude_manifold(
                MESH_OT_extrude_region={"use_normal_flip": False, "mirror": False},
                TRANSFORM_OT_translate={"value": ext_vec_world}
            )
        except Exception:
            pass

        bm = bmesh.from_edit_mesh(obj.data)
        uv_layer, _ = ensure_bmesh_layers(bm)

        if wall_descriptors:
            for f in bm.faces:
                if not f.is_valid or f.select:
                    continue
                f_center = f.calc_center_median()
                best_wall = None
                best_dist = 1e-3
                for w in wall_descriptors:
                    if abs(f.normal.dot(w['wall_norm'])) < 0.7:
                        continue
                    rel = f_center - w['va']
                    plane_d = abs(rel.dot(w['wall_norm']))
                    if plane_d < best_dist:
                        along_t = rel.dot(w['tangent'])
                        if -1e-3 <= along_t <= w['len'] + 1e-3 and rel.length <= w['max_depth'] + w['len']:
                            best_dist = plane_d
                            best_wall = w

                if best_wall is not None:
                    f.material_index = best_wall['mat_idx']
                    if auto_uv:
                        for l in f.loops:
                            l[uv_layer].uv = project_loop_uv_on_wall(
                                l.vert.co, best_wall, uv_axis, uv_scale
                            )

        bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
        return True

    # -----------------------------------------------------------------
    # NHÁNH 2: 3DS MAX SMART BOOLEAN (HỖ TRỢ ĐẨY THẲNG & ĐẨY XIÊN)
    # -----------------------------------------------------------------
    bm = bmesh.from_edit_mesh(obj.data)
    uv_layer, tag_layer = ensure_bmesh_layers(bm)

    for f in bm.faces:
        if f.is_valid:
            f[tag_layer] = 0

    # Lấy lại danh sách islands ngay sau khi đã khởi tạo xong tag_layer
    islands = get_selected_face_islands(bm)
    if not islands:
        return False

    eps = max(1e-4, merge_threshold)
    wall_map = {}
    cap_map = {}
    wall_id_counter = 1
    prism_faces_all = []
    boundary_snap_coords = []

    # Bước 1: Đọc toàn bộ thông tin hình học & Material từ các Island trước khi thêm đỉnh/mặt mới
    island_build_data = []
    for isl_idx, island_faces in enumerate(islands):
        valid_faces = [f for f in island_faces if f.is_valid]
        if not valid_faces:
            continue

        for f in valid_faces:
            f[tag_layer] = -999

        cap_center_3d, cap_t1, cap_t2, n_ext = compute_island_local_frame(valid_faces)
        ext_vec = n_ext * distance + cap_t1 * slant_x + cap_t2 * slant_y
        ext_dir = ext_vec.normalized() if ext_vec.length > 1e-6 else n_ext

        u_vals = [l[uv_layer].uv.x for f in valid_faces for l in f.loops]
        v_vals = [l[uv_layer].uv.y for f in valid_faces for l in f.loops]
        u_origin = (max(u_vals) if u_vals else 0.0) + 0.03
        v_origin = min(v_vals) if v_vals else 0.0

        cap_u_center = sum(u_vals) / len(u_vals) if u_vals else 0.5
        cap_v_center = sum(v_vals) / len(v_vals) if v_vals else 0.5

        if op_mode == 'CUT':
            dir_sign = -1.0 if distance < 0.0 else 1.0
            offset_bot = -ext_dir * eps
            offset_top = ext_vec + ext_dir * eps
        else:
            dir_sign = 1.0 if distance >= 0.0 else -1.0
            offset_bot = -ext_dir * eps
            offset_top = ext_vec

        cap_tag = -(isl_idx + 2)
        cap_map[cap_tag] = {
            'center_3d': cap_center_3d + offset_top,
            'u_center': cap_u_center,
            'v_center': cap_v_center,
            't1': cap_t1,
            't2': cap_t2,
            'mat_idx': valid_faces[0].material_index,
            'smooth': valid_faces[0].smooth,
        }

        vert_coords = {v.index: v.co.copy() for f in valid_faces for v in f.verts if v.is_valid}

        face_records = []
        for f in valid_faces:
            face_records.append({
                'v_indices': [l.vert.index for l in f.loops],
                'uvs': [l[uv_layer].uv.copy() for l in f.loops],
                'mat_idx': f.material_index,
                'smooth': f.smooth,
            })

        chains = extract_ordered_boundary_loops(valid_faces)
        chain_records = []
        for chain in chains:
            c_rec = []
            for va, vb, _, f_orig in chain:
                c_rec.append((
                    va.index, vb.index,
                    va.co.copy(), vb.co.copy(),
                    f_orig.material_index, f_orig.smooth
                ))
            chain_records.append(c_rec)

        island_build_data.append({
            'cap_tag': cap_tag,
            'dir_sign': dir_sign,
            'offset_bot': offset_bot,
            'offset_top': offset_top,
            'n_ext': n_ext,
            'ext_dir': ext_dir,
            'u_origin': u_origin,
            'v_origin': v_origin,
            'vert_coords': vert_coords,
            'face_records': face_records,
            'chain_records': chain_records,
        })

    # Bước 2: Dựng các khối Prism từ dữ liệu Python thuần đã trích xuất
    for data in island_build_data:
        cap_tag = data['cap_tag']
        dir_sign = data['dir_sign']
        offset_bot = data['offset_bot']
        offset_top = data['offset_top']
        n_ext = data['n_ext']
        ext_dir = data['ext_dir']
        u_origin = data['u_origin']
        v_origin = data['v_origin']

        bot_verts = {}
        top_verts = {}
        for v_idx, v_co in data['vert_coords'].items():
            bot_verts[v_idx] = bm.verts.new(v_co + offset_bot)
            top_verts[v_idx] = bm.verts.new(v_co + offset_top)

        for rec in data['face_records']:
            v_bot_list = [bot_verts[idx] for idx in rec['v_indices']]
            v_top_list = [top_verts[idx] for idx in rec['v_indices']]

            if dir_sign > 0.0:
                f_bot = bm.faces.new(v_bot_list[::-1])
                f_top = bm.faces.new(v_top_list)
                top_uvs = rec['uvs']
            else:
                f_bot = bm.faces.new(v_bot_list)
                f_top = bm.faces.new(v_top_list[::-1])
                top_uvs = rec['uvs'][::-1]

            f_bot.material_index = rec['mat_idx']
            f_bot.smooth = rec['smooth']
            f_top.material_index = rec['mat_idx']
            f_top.smooth = rec['smooth']

            f_bot[tag_layer] = -1
            f_top[tag_layer] = cap_tag
            prism_faces_all.append(f_bot)
            prism_faces_all.append(f_top)

            for l_top, uv_val in zip(f_top.loops, top_uvs):
                l_top[uv_layer].uv = uv_val

        for c_rec in data['chain_records']:
            s_accum = 0.0
            for idx_in_chain, (va_idx, vb_idx, va_co, vb_co, mat_idx, is_smooth) in enumerate(c_rec):
                boundary_snap_coords.append(va_co)
                edge_vec = vb_co - va_co
                edge_len = edge_vec.length
                if edge_len < 1e-7:
                    continue
                tangent = edge_vec / edge_len
                wall_norm = tangent.cross(ext_dir).normalized()

                va_b, vb_b = bot_verts[va_idx], bot_verts[vb_idx]
                va_t, vb_t = top_verts[va_idx], top_verts[vb_idx]

                if dir_sign > 0.0:
                    quad_verts = (va_b, vb_b, vb_t, va_t)
                else:
                    quad_verts = (vb_b, va_b, va_t, vb_t)

                try:
                    f_side = bm.faces.new(quad_verts)
                except ValueError:
                    continue

                f_side.material_index = mat_idx
                f_side.smooth = is_smooth

                w_id = wall_id_counter
                wall_id_counter += 1
                f_side[tag_layer] = w_id
                prism_faces_all.append(f_side)

                w_desc = {
                    'va': va_co,
                    'vb': vb_co,
                    'tangent': tangent,
                    'len': edge_len,
                    's_start': s_accum,
                    'n_ext': n_ext,
                    'wall_norm': wall_norm,
                    'u_origin': u_origin,
                    'v_origin': v_origin,
                    'is_first': (idx_in_chain == 0),
                    'mat_idx': mat_idx,
                    'smooth': is_smooth,
                }
                wall_map[w_id] = w_desc

                if auto_uv:
                    for l in f_side.loops:
                        l[uv_layer].uv = project_loop_uv_on_wall(
                            l.vert.co, w_desc, uv_axis, uv_scale
                        )

                s_accum += edge_len
            u_origin += (s_accum * uv_scale) + 0.03

    valid_prism = [f for f in prism_faces_all if f.is_valid]
    if valid_prism:
        bmesh.ops.recalc_face_normals(bm, faces=valid_prism)

    for v in bm.verts:
        v.select = False
    for e in bm.edges:
        e.select = False
    for f in bm.faces:
        f.select = False

    for f in valid_prism:
        f.select = True
        for e in f.edges:
            e.select = True
        for v in f.verts:
            v.select = True

    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)

    bool_op = 'DIFFERENCE' if op_mode == 'CUT' else 'UNION'
    valid_solver = get_valid_boolean_solver(solver)

    try:
        bpy.ops.mesh.intersect_boolean(
            operation=bool_op,
            use_swap=False,
            use_self=False,
            threshold=merge_threshold,
            solver=valid_solver
        )
    except TypeError:
        bpy.ops.mesh.intersect_boolean(
            operation=bool_op,
            use_swap=False,
            solver=valid_solver
        )

    bm = bmesh.from_edit_mesh(obj.data)
    uv_layer, tag_layer = ensure_bmesh_layers(bm)

    if tag_layer is not None:
        leftover_internal = [
            f for f in bm.faces
            if f.is_valid and (f[tag_layer] == -1 or (op_mode == 'UNION' and f[tag_layer] == -999))
        ]
        if leftover_internal:
            bmesh.ops.delete(bm, geom=leftover_internal, context='FACES')

    if op_mode == 'UNION' and boundary_snap_coords:
        snap_radius = eps * 2.6
        snap_radius_sq = snap_radius * snap_radius
        near_verts = []
        for v in bm.verts:
            if not v.is_valid:
                continue
            for orig_co in boundary_snap_coords:
                if (v.co - orig_co).length_squared <= snap_radius_sq:
                    v.co = orig_co.copy()
                    near_verts.append(v)
                    break
        if near_verts:
            bmesh.ops.remove_doubles(bm, verts=near_verts, dist=eps * 2.2)

    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    new_wall_faces = []
    cap_faces = []

    if tag_layer is not None:
        for f in bm.faces:
            if not f.is_valid:
                continue
            t_val = f[tag_layer]
            if t_val > 0 and t_val in wall_map:
                new_wall_faces.append(f)
                w_desc = wall_map[t_val]
                f.material_index = w_desc['mat_idx']
                f.smooth = w_desc['smooth']
                if auto_uv:
                    for l in f.loops:
                        l[uv_layer].uv = project_loop_uv_on_wall(
                            l.vert.co, w_desc, uv_axis, uv_scale
                        )
            elif t_val < -1 and t_val != -999:
                cap_faces.append(f)
                if t_val in cap_map:
                    c_desc = cap_map[t_val]
                    f.material_index = c_desc['mat_idx']
                    f.smooth = c_desc['smooth']
                    if auto_uv and unfold_cap:
                        for l in f.loops:
                            rel_3d = l.vert.co - c_desc['center_3d']
                            l[uv_layer].uv = Vector((
                                c_desc['u_center'] + rel_3d.dot(c_desc['t1']) * uv_scale,
                                c_desc['v_center'] + rel_3d.dot(c_desc['t2']) * uv_scale
                            ))

        if mark_seams and auto_uv and new_wall_faces:
            wall_set = set(new_wall_faces)
            for f in new_wall_faces:
                if not f.is_valid:
                    continue
                w_desc = wall_map.get(f[tag_layer])
                for e in f.edges:
                    linked_walls = [lf for lf in e.link_faces if lf in wall_set]
                    if len(linked_walls) == 1:
                        e.seam = True
                    elif len(linked_walls) == 2 and w_desc and w_desc['is_first']:
                        v1, v2 = e.verts[0].co, e.verts[1].co
                        if (v1 - w_desc['va']).length < 1e-3 or (v2 - w_desc['va']).length < 1e-3:
                            edge_dir = v2 - v1
                            if edge_dir.length > 1e-6 and abs(edge_dir.normalized().dot(w_desc['n_ext'])) > 0.7:
                                e.seam = True

        for v in bm.verts:
            if v.is_valid:
                v.select = False
        for e in bm.edges:
            if e.is_valid:
                e.select = False
        for f in bm.faces:
            if not f.is_valid:
                continue
            is_sel = (f in cap_faces) or (not cap_faces and f in new_wall_faces)
            f.select = is_sel
            if is_sel:
                for e in f.edges:
                    e.select = True
                for v in f.verts:
                    v.select = True
            f[tag_layer] = 0

    bm.normal_update()
    bm.select_flush_mode()
    bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
    return True


# =====================================================================
# MODAL & REDO OPERATOR (ĐẨY THẲNG Z + Ô VUÔNG TRỤC XIÊN XZ/YZ/XY)
# =====================================================================

# ---- Vùng 3D cho operator modal bấm từ Sidebar (N_Addons, 2026-12) ----
# Bấm nút trong Sidebar thì context.region là vùng UI (region_data = None): chiếu điểm / đọc chuột
# phải dùng vùng WINDOW của cùng area, chuột tính theo toạ độ cửa sổ.
def _view3d_region(context, event=None, prefer=None):
    """-> (region WINDOW, RegionView3D) của 3D View đang dùng; (None, None) nếu không có."""
    reg = context.region
    if reg is not None and reg.type == 'WINDOW' and context.region_data is not None:
        return reg, context.region_data
    area = context.area
    cands = [r for r in (area.regions if area else ()) if r.type == 'WINDOW' and r.data is not None]
    if not cands:
        return None, None
    if prefer is not None:
        for r in cands:
            if r == prefer:
                return r, r.data
    if event is not None:
        for r in cands:
            if r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height:
                return r, r.data
    return cands[-1], cands[-1].data


def _mouse_in_view(context, region, event):
    """Chuột nằm trong vùng 3D và KHÔNG đè lên Sidebar / Toolbar / Header (kể cả khi các vùng này nằm chồng lên viewport)."""
    mx, my = event.mouse_x, event.mouse_y
    if region is None or not (region.x <= mx < region.x + region.width and region.y <= my < region.y + region.height):
        return False
    for r in (context.area.regions if context.area else ()):
        if r.type == 'WINDOW' or r.width <= 1 or r.height <= 1:
            continue
        if r.x <= mx < r.x + r.width and r.y <= my < r.y + r.height:
            return False
    return True


def _mouse_region_co(region, event):
    return (event.mouse_x - region.x, event.mouse_y - region.y)


class MESH_OT_max_smart_extrude(bpy.types.Operator):
    """Smart Extrude kiểu 3ds Max: Hỗ trợ đẩy thẳng, kéo ô vuông trục xiên và trải phẳng UV"""
    bl_idname = "mesh.max_smart_extrude"
    bl_label = "3ds Max Smart Extrude (Planar Slant)"
    bl_options = {'REGISTER', 'UNDO'}

    gizmo_action: EnumProperty(
        name="Gizmo Action",
        items=[
            ('EXTRUDE_Z', "Extrude Normal (Trục Z)", "Đẩy thẳng lên/xuống theo Pháp tuyến"),
            ('PLANE_XZ', "Trục Xiên Mặt Phẳng XZ (Ô vuông Cam)", "Vừa đẩy cao/sâu (Z) vừa đi xiên theo trục X"),
            ('PLANE_YZ', "Trục Xiên Mặt Phẳng YZ (Ô vuông Xanh)", "Vừa đẩy cao/sâu (Z) vừa đi xiên theo trục Y"),
            ('PLANE_XY', "Trục Xiên Mặt Phẳng XY (Ô vuông Tím)", "Kéo xiên đồng thời trên mặt phẳng XY"),
            ('SLANT_X', "Trục X (Hồng)", "Kéo xiên theo trục X"),
            ('SLANT_Y', "Trục Y (Xanh Ngọc)", "Kéo xiên theo trục Y"),
            ('EXTRUDE_FREE', "Vòng Tròn Tâm (Tự Do)", "Kéo xiên tự do mọi hướng theo chuột"),
        ],
        default='EXTRUDE_Z',
        options={'SKIP_SAVE'}
    )

    distance: FloatProperty(
        name="Extrude Depth (Z)",
        description="Khoảng cách Extrude theo Pháp tuyến (Âm = Đẩy vào, Dương = Kéo ra)",
        default=0.0, step=1, precision=4, unit='LENGTH'
    )
    slant_x: FloatProperty(
        name="Độ Xiên X (Slant X)",
        description="Độ lệch xiên theo trục ngang X",
        default=0.0, step=1, precision=4, unit='LENGTH'
    )
    slant_y: FloatProperty(
        name="Độ Xiên Y (Slant Y)",
        description="Độ lệch xiên theo trục dọc Y",
        default=0.0, step=1, precision=4, unit='LENGTH'
    )

    mode: EnumProperty(
        name="Mode",
        items=[
            ('AUTO', "Auto (Chuẩn 3ds Max)", "Kéo ra (>0) tự nối khối, Đẩy vào (<0) tự cắt/đục lỗ hoặc tạo hốc trên Plane"),
            ('CUT', "Luôn Đục Lỗ / Cắt (Cut)", "Luôn dùng Boolean Difference"),
            ('UNION', "Luôn Nối Khối (Union)", "Luôn dùng Boolean Union"),
            ('MANIFOLD', "Extrude Manifold", "Dùng bộ giải Extrude Manifold")
        ],
        default='AUTO'
    )
    solver: EnumProperty(
        name="Boolean Solver",
        items=[
            ('EXACT', "Exact (Chính xác - Khuyên dùng)", "Xử lý tốt các mặt đồng phẳng và đục lỗ xuyên thấu"),
            ('FAST', "Fast / Float (Nhanh)", "Tốc độ cao trên lưới nhiều đa giác")
        ],
        default='EXACT'
    )
    auto_uv: BoolProperty(name="Auto Straight UV", default=True)
    uv_axis: EnumProperty(
        name="UV Strip Direction",
        items=[
            ('U', "Horizontal Strip (Nằm ngang U)", "Dải mặt hông chạy ngang theo trục U"),
            ('V', "Vertical Strip (Thẳng đứng V)", "Dải mặt hông chạy dọc theo trục V")
        ],
        default='U'
    )
    unfold_cap: BoolProperty(name="Unfold Cap Face", default=True)
    mark_seams: BoolProperty(name="Auto Mark UV Seams", default=True)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def update_header(self, context):
        msg = (
            f"[Smart Extrude | {self._active_submode}]  "
            f"Độ sâu Z: {self.distance:.3f}  |  Xiên X: {self.slant_x:.3f}  |  Xiên Y: {self.slant_y:.3f}   ||   "
            f"Phím: [Z] Thẳng | [G] Xiên tự do | [X/Y] Xiên trục | [0] Reset Xiên | [B] Mode: {self.mode} | [U] UV"
        )
        context.area.header_text_set(msg)

    def restore_backup(self, obj):
        bm = bmesh.from_edit_mesh(obj.data)
        bm.clear()
        bm.from_mesh(self._backup_mesh)
        ensure_bmesh_layers(bm)

        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            f.select = False

        for f_idx in self._selected_face_indices:
            if 0 <= f_idx < len(bm.faces):
                f = bm.faces[f_idx]
                f.select = True
                for e in f.edges:
                    e.select = True
                for v in f.verts:
                    v.select = True

        bm.normal_update()
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)

    def cleanup_modal(self, context):
        if getattr(self, "_backup_mesh", None) is not None:
            try:
                bpy.data.meshes.remove(self._backup_mesh)
            except Exception:
                pass
            self._backup_mesh = None
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def invoke(self, context, event):
        region, rv3d = _view3d_region(context, event)
        if region is None:
            self.report({'WARNING'}, "Cần chạy trong cửa sổ 3D Viewport.")
            return {'CANCELLED'}
        obj = context.edit_object
        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        ensure_bmesh_layers(bm)

        sel_faces = [f for f in bm.faces if f.is_valid and f.select and not f.hide]
        if not sel_faces:
            self.report({'WARNING'}, "Hãy chọn ít nhất 1 Face trước khi dùng Smart Extrude!")
            return {'CANCELLED'}

        props = getattr(context.scene, "max_smart_extrude_props", None)
        if props:
            self.mode = props.mode
            self.solver = props.solver
            self.auto_uv = props.auto_uv
            self.uv_axis = props.uv_axis
            self.unfold_cap = props.unfold_cap
            self.mark_seams = props.mark_seams

        cur_sig = compute_selection_signature(bm)
        session_mesh = bpy.data.meshes.get(_LAST_SESSION["backup_mesh_name"]) if _LAST_SESSION["backup_mesh_name"] else None

        can_continue_session = (
            props is not None
            and props.live_gizmo_session
            and self.gizmo_action in {'SLANT_X', 'SLANT_Y', 'PLANE_XY'}
            and _LAST_SESSION["obj_name"] == obj.name
            and session_mesh is not None
            and _LAST_SESSION["cap_signature"] == cur_sig
            and abs(_LAST_SESSION["distance"]) > 1e-5
        )

        if can_continue_session and not event.alt:
            self._used_session_bm = True
            self._selected_face_indices = list(_LAST_SESSION["sel_face_indices"])
            self._backup_mesh = session_mesh.copy()

            self.distance = _LAST_SESSION["distance"]
            self.slant_x = _LAST_SESSION["slant_x"]
            self.slant_y = _LAST_SESSION["slant_y"]

            self.restore_backup(obj)
            bm = bmesh.from_edit_mesh(me)
            ensure_bmesh_layers(bm)
            sel_faces = [f for f in bm.faces if f.is_valid and f.select and not f.hide]
        else:
            self._used_session_bm = False
            self._selected_face_indices = [f.index for f in sel_faces]
            obj.update_from_editmode()
            self._backup_mesh = me.copy()

            clear_last_session()
            session_copy = me.copy()
            session_copy.name = "_smart_extrude_session_backup"
            _LAST_SESSION["obj_name"] = obj.name
            _LAST_SESSION["backup_mesh_name"] = session_copy.name
            _LAST_SESSION["sel_face_indices"] = list(self._selected_face_indices)

            self.distance = 0.0
            self.slant_x = 0.0
            self.slant_y = 0.0

        local_center, local_t1, local_t2, local_normal = compute_island_local_frame(sel_faces)
        mw = obj.matrix_world
        mw_3x3 = mw.to_3x3()

        world_center = mw @ local_center
        world_normal = (mw_3x3 @ local_normal).normalized()
        world_t1 = (mw_3x3 @ local_t1).normalized()
        world_t2 = (mw_3x3 @ local_t2).normalized()

        # region / rv3d: vùng 3D thật (bấm từ Sidebar thì context.region là vùng UI -> hướng kéo sai)
        p_c = location_3d_to_region_2d(region, rv3d, world_center)
        p_z = location_3d_to_region_2d(region, rv3d, world_center + world_normal)
        p_x = location_3d_to_region_2d(region, rv3d, world_center + world_t1)
        p_y = location_3d_to_region_2d(region, rv3d, world_center + world_t2)

        def calc_dir_and_scale(p_end, fallback_dir):
            if p_c and p_end and (p_end - p_c).length > 1.0:
                diff = p_end - p_c
                return diff.normalized(), 1.0 / max(20.0, diff.length)
            return fallback_dir, 0.005

        self._screen_dir_z, self._upp_z = calc_dir_and_scale(p_z, Vector((0.0, 1.0)))
        self._screen_dir_x, self._upp_x = calc_dir_and_scale(p_x, Vector((1.0, 0.0)))
        self._screen_dir_y, self._upp_y = calc_dir_and_scale(p_y, Vector((0.0, 1.0)))

        if self._used_session_bm:
            execute_smart_extrude_bmesh(
                context, obj, bm,
                distance=self.distance, slant_x=self.slant_x, slant_y=self.slant_y,
                mode=self.mode, solver=self.solver, uv_axis=self.uv_axis,
                auto_uv=self.auto_uv, unfold_cap=self.unfold_cap, mark_seams=self.mark_seams
            )

        self._init_mouse = Vector((event.mouse_x, event.mouse_y))     # toạ độ cửa sổ (chỉ dùng độ lệch)
        self._last_mouse = self._init_mouse.copy()
        self._active_submode = self.gizmo_action
        self._has_dragged = False

        context.window_manager.modal_handler_add(self)
        self.update_header(context)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        obj = context.edit_object
        if obj is None or context.mode != 'EDIT_MESH':
            self.cleanup_modal(context)
            return {'CANCELLED'}

        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            self.restore_backup(obj)
            if self._used_session_bm:
                bm = bmesh.from_edit_mesh(obj.data)
                execute_smart_extrude_bmesh(
                    context, obj, bm,
                    distance=_LAST_SESSION["distance"],
                    slant_x=_LAST_SESSION["slant_x"],
                    slant_y=_LAST_SESSION["slant_y"],
                    mode=self.mode, solver=self.solver, uv_axis=self.uv_axis,
                    auto_uv=self.auto_uv, unfold_cap=self.unfold_cap, mark_seams=self.mark_seams
                )
            self.cleanup_modal(context)
            return {'CANCELLED'}

        if (event.type in {'RET', 'NUMPAD_ENTER', 'SPACE'} and event.value == 'PRESS') or \
           (event.type == 'LEFTMOUSE' and event.value == 'PRESS') or \
           (event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self._has_dragged):
            self.restore_backup(obj)
            self.cleanup_modal(context)
            return self.execute(context)

        need_update = False

        if event.value == 'PRESS':
            if event.type in {'E', 'Z'}:
                self._active_submode = 'EXTRUDE_Z'
                need_update = True
            elif event.type == 'G':
                self._active_submode = 'EXTRUDE_FREE'
                need_update = True
            elif event.type == 'X':
                self._active_submode = 'PLANE_XZ' if event.shift else 'SLANT_X'
                need_update = True
            elif event.type == 'Y':
                self._active_submode = 'PLANE_YZ' if event.shift else 'SLANT_Y'
                need_update = True
            elif event.type == 'ZERO':
                self.slant_x = 0.0
                self.slant_y = 0.0
                need_update = True
            elif event.type == 'B':
                modes = ['AUTO', 'CUT', 'UNION', 'MANIFOLD']
                self.mode = modes[(modes.index(self.mode) + 1) % len(modes)]
                need_update = True
            elif event.type == 'S':
                self.solver = 'FAST' if self.solver == 'EXACT' else 'EXACT'
                need_update = True
            elif event.type == 'U':
                if not self.auto_uv:
                    self.auto_uv = True
                    self.uv_axis = 'U'
                elif self.uv_axis == 'U':
                    self.uv_axis = 'V'
                else:
                    self.auto_uv = False
                need_update = True

        if event.type == 'MOUSEMOVE':
            cur_mouse = Vector((event.mouse_x, event.mouse_y))
            if (cur_mouse - self._init_mouse).length > 3.0:
                self._has_dragged = True

            d_mouse = cur_mouse - self._last_mouse
            self._last_mouse = cur_mouse
            speed = 0.15 if event.shift else 1.0

            sub = self._active_submode
            if sub == 'EXTRUDE_Z':
                dz = d_mouse.dot(self._screen_dir_z) * self._upp_z * speed
                self.distance += dz
                if event.ctrl:
                    step = 0.05 if event.shift else 0.1
                    self.distance = round(self.distance / step) * step

            elif sub == 'PLANE_XZ':
                dz = d_mouse.dot(self._screen_dir_z) * self._upp_z * speed
                dx = d_mouse.dot(self._screen_dir_x) * self._upp_x * speed
                self.distance += dz
                self.slant_x += dx
                if event.ctrl:
                    step = 0.05 if event.shift else 0.1
                    self.distance = round(self.distance / step) * step
                    self.slant_x = round(self.slant_x / step) * step

            elif sub == 'PLANE_YZ':
                dz = d_mouse.dot(self._screen_dir_z) * self._upp_z * speed
                dy = d_mouse.dot(self._screen_dir_y) * self._upp_y * speed
                self.distance += dz
                self.slant_y += dy
                if event.ctrl:
                    step = 0.05 if event.shift else 0.1
                    self.distance = round(self.distance / step) * step
                    self.slant_y = round(self.slant_y / step) * step

            elif sub == 'PLANE_XY':
                dx = d_mouse.dot(self._screen_dir_x) * self._upp_x * speed
                dy = d_mouse.dot(self._screen_dir_y) * self._upp_y * speed
                self.slant_x += dx
                self.slant_y += dy

            elif sub == 'SLANT_X':
                dx = d_mouse.dot(self._screen_dir_x) * self._upp_x * speed
                self.slant_x += dx
                if event.alt or not self._used_session_bm:
                    self.distance += dx
                if event.ctrl:
                    step = 0.05 if event.shift else 0.1
                    self.slant_x = round(self.slant_x / step) * step

            elif sub == 'SLANT_Y':
                dy = d_mouse.dot(self._screen_dir_y) * self._upp_y * speed
                self.slant_y += dy
                if event.alt or not self._used_session_bm:
                    self.distance += dy
                if event.ctrl:
                    step = 0.05 if event.shift else 0.1
                    self.slant_y = round(self.slant_y / step) * step

            elif sub == 'EXTRUDE_FREE':
                dz = d_mouse.dot(self._screen_dir_z) * self._upp_z * speed
                dx = d_mouse.dot(self._screen_dir_x) * self._upp_x * speed
                dy = d_mouse.dot(self._screen_dir_y) * self._upp_y * speed
                self.distance += dz
                self.slant_x += dx
                self.slant_y += dy

            need_update = True

        if need_update:
            self.restore_backup(obj)
            bm = bmesh.from_edit_mesh(obj.data)
            execute_smart_extrude_bmesh(
                context, obj, bm,
                distance=self.distance,
                slant_x=self.slant_x,
                slant_y=self.slant_y,
                mode=self.mode,
                solver=self.solver,
                uv_axis=self.uv_axis,
                auto_uv=self.auto_uv,
                unfold_cap=self.unfold_cap,
                mark_seams=self.mark_seams
            )
            self.update_header(context)
            context.area.tag_redraw()

        return {'RUNNING_MODAL'}

    def execute(self, context):
        obj = context.edit_object
        if obj is None:
            return {'CANCELLED'}

        bm = bmesh.from_edit_mesh(obj.data)
        session_mesh = bpy.data.meshes.get(_LAST_SESSION["backup_mesh_name"]) if _LAST_SESSION["backup_mesh_name"] else None

        if getattr(self, "_used_session_bm", False) and session_mesh is not None:
            bm.clear()
            bm.from_mesh(session_mesh)
            ensure_bmesh_layers(bm)
            for f_idx in _LAST_SESSION["sel_face_indices"]:
                if 0 <= f_idx < len(bm.faces):
                    bm.faces[f_idx].select = True

        ok = execute_smart_extrude_bmesh(
            context, obj, bm,
            distance=self.distance,
            slant_x=self.slant_x,
            slant_y=self.slant_y,
            mode=self.mode,
            solver=self.solver,
            uv_axis=self.uv_axis,
            auto_uv=self.auto_uv,
            unfold_cap=self.unfold_cap,
            mark_seams=self.mark_seams
        )

        if ok:
            bm = bmesh.from_edit_mesh(obj.data)
            _LAST_SESSION["cap_signature"] = compute_selection_signature(bm)
            _LAST_SESSION["distance"] = self.distance
            _LAST_SESSION["slant_x"] = self.slant_x
            _LAST_SESSION["slant_y"] = self.slant_y

        return {'FINISHED'} if ok else {'CANCELLED'}


class MESH_OT_max_smart_extrude_commit_step(bpy.types.Operator):
    """Chốt bước Extrude hiện tại để bắt đầu bước Extrude mới trên mặt đang chọn"""
    bl_idname = "mesh.max_smart_extrude_commit_step"
    bl_label = "Chốt Bước Extrude (New Step)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        clear_last_session()
        self.report({'INFO'}, "Đã chốt khối! Bạn có thể bắt đầu bước Extrude mới.")
        return {'FINISHED'}


# =====================================================================
# GIZMO CÓ Ô VUÔNG TRỤC XIÊN (PLANAR HANDLE) NHƯ HÌNH MẪU & MÀU RIÊNG
# =====================================================================

class VIEW3D_GT_smart_extrude_plane(bpy.types.Gizmo):
    """Ô vuông nhỏ nằm chéo giữa 2 trục để kéo Extrude Xiên (Planar Handle)"""
    bl_idname = "VIEW3D_GT_smart_extrude_plane"

    def setup(self):
        if not hasattr(self, "custom_shape"):
            cx, cy = 0.36, 0.36
            s = 0.068
            verts = (
                (cx - s, cy - s, 0.0), (cx + s, cy - s, 0.0), (cx + s, cy + s, 0.0),
                (cx - s, cy - s, 0.0), (cx + s, cy + s, 0.0), (cx - s, cy + s, 0.0),
                (cx - s, cy - s, 0.0), (cx + s, cy + s, 0.0), (cx + s, cy - s, 0.0),
                (cx - s, cy - s, 0.0), (cx - s, cy + s, 0.0), (cx + s, cy + s, 0.0),
            )
            self.custom_shape = self.new_custom_shape('TRIS', verts)

    def draw(self, context):
        self.draw_custom_shape(self.custom_shape)

    def draw_select(self, context, select_id):
        self.draw_custom_shape(self.custom_shape, select_id=select_id)


class VIEW3D_GGT_max_smart_extrude(bpy.types.GizmoGroup):
    bl_idname = "VIEW3D_GGT_max_smart_extrude"
    bl_label = "Smart Extrude Planar Gizmo"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'3D', 'PERSISTENT'}

    @classmethod
    def poll(cls, context):
        if context.mode != 'EDIT_MESH' or context.edit_object is None:
            return False
        props = getattr(context.scene, "max_smart_extrude_props", None)
        if not props or not props.show_gizmo:
            return False
        return True

    def setup(self, context):
        # 1. Mũi tên Đứng Z (Vàng Gold): Extrude thẳng theo Pháp tuyến
        gz_z = self.gizmos.new("GIZMO_GT_arrow_3d")
        gz_z.draw_style = 'NORMAL'
        gz_z.length = 0.85
        gz_z.scale_basis = 1.05
        gz_z.color = (1.0, 0.76, 0.05)
        gz_z.alpha = 0.95
        gz_z.color_highlight = (1.0, 0.95, 0.45)
        gz_z.alpha_highlight = 1.0
        gz_z.use_draw_modal = True
        op_z = gz_z.target_set_operator("mesh.max_smart_extrude")
        op_z.gizmo_action = 'EXTRUDE_Z'
        self.gz_extrude_z = gz_z

        # 2. Mũi tên Ngang X (Hồng Tím Magenta) & Y (Xanh Ngọc Cyan-Teal)
        gz_sx = self.gizmos.new("GIZMO_GT_arrow_3d")
        gz_sx.draw_style = 'NORMAL'
        gz_sx.length = 0.78
        gz_sx.scale_basis = 1.0
        gz_sx.color = (0.98, 0.22, 0.65)
        gz_sx.alpha = 0.92
        gz_sx.color_highlight = (1.0, 0.6, 0.85)
        gz_sx.alpha_highlight = 1.0
        gz_sx.use_draw_modal = True
        op_sx = gz_sx.target_set_operator("mesh.max_smart_extrude")
        op_sx.gizmo_action = 'SLANT_X'
        self.gz_slant_x = gz_sx

        gz_sy = self.gizmos.new("GIZMO_GT_arrow_3d")
        gz_sy.draw_style = 'NORMAL'
        gz_sy.length = 0.78
        gz_sy.scale_basis = 1.0
        gz_sy.color = (0.05, 0.92, 0.85)
        gz_sy.alpha = 0.92
        gz_sy.color_highlight = (0.55, 1.0, 0.95)
        gz_sy.alpha_highlight = 1.0
        gz_sy.use_draw_modal = True
        op_sy = gz_sy.target_set_operator("mesh.max_smart_extrude")
        op_sy.gizmo_action = 'SLANT_Y'
        self.gz_slant_y = gz_sy

        # 3. Các Ô Vuông Trục Xiên (Planar Handles - nằm chéo giữa 2 trục)
        gz_pxz = self.gizmos.new("VIEW3D_GT_smart_extrude_plane")
        gz_pxz.scale_basis = 1.0
        gz_pxz.color = (1.0, 0.45, 0.28)
        gz_pxz.alpha = 0.78
        gz_pxz.color_highlight = (1.0, 0.78, 0.55)
        gz_pxz.alpha_highlight = 1.0
        gz_pxz.use_draw_modal = True
        op_pxz = gz_pxz.target_set_operator("mesh.max_smart_extrude")
        op_pxz.gizmo_action = 'PLANE_XZ'
        self.gz_plane_xz = gz_pxz

        gz_pyz = self.gizmos.new("VIEW3D_GT_smart_extrude_plane")
        gz_pyz.scale_basis = 1.0
        gz_pyz.color = (0.20, 0.95, 0.55)
        gz_pyz.alpha = 0.78
        gz_pyz.color_highlight = (0.65, 1.0, 0.80)
        gz_pyz.alpha_highlight = 1.0
        gz_pyz.use_draw_modal = True
        op_pyz = gz_pyz.target_set_operator("mesh.max_smart_extrude")
        op_pyz.gizmo_action = 'PLANE_YZ'
        self.gz_plane_yz = gz_pyz

        gz_pxy = self.gizmos.new("VIEW3D_GT_smart_extrude_plane")
        gz_pxy.scale_basis = 1.0
        gz_pxy.color = (0.68, 0.38, 1.0)
        gz_pxy.alpha = 0.70
        gz_pxy.color_highlight = (0.85, 0.70, 1.0)
        gz_pxy.alpha_highlight = 1.0
        gz_pxy.use_draw_modal = True
        op_pxy = gz_pxy.target_set_operator("mesh.max_smart_extrude")
        op_pxy.gizmo_action = 'PLANE_XY'
        self.gz_plane_xy = gz_pxy

        # 4. Vòng Tròn Tâm ở gốc (Vàng Kem): Extrude Xiên Tự Do theo hướng chuột
        gz_free = self.gizmos.new("GIZMO_GT_move_3d")
        gz_free.draw_style = 'RING_2D'
        gz_free.scale_basis = 0.17
        gz_free.color = (1.0, 0.92, 0.65)
        gz_free.alpha = 0.92
        gz_free.color_highlight = (1.0, 1.0, 0.88)
        gz_free.alpha_highlight = 1.0
        gz_free.use_draw_modal = True
        op_free = gz_free.target_set_operator("mesh.max_smart_extrude")
        op_free.gizmo_action = 'EXTRUDE_FREE'
        self.gz_extrude_free = gz_free

        self._all_gizmos = [
            gz_z, gz_sx, gz_sy,
            gz_pxz, gz_pyz, gz_pxy,
            gz_free
        ]

    def set_all_hidden(self, hide_state):
        for gz in getattr(self, "_all_gizmos", []):
            gz.hide = hide_state

    def refresh(self, context):
        obj = context.edit_object
        if obj is None or obj.type != 'MESH' or obj.data.is_editmode is False:
            self.set_all_hidden(True)
            return

        try:
            bm = bmesh.from_edit_mesh(obj.data)
        except Exception:
            self.set_all_hidden(True)
            return

        sel_faces = [f for f in bm.faces if f.is_valid and f.select and not f.hide]
        if not sel_faces:
            self.set_all_hidden(True)
            return

        self.set_all_hidden(False)

        local_center, local_t1, local_t2, local_normal = compute_island_local_frame(sel_faces)
        mw = obj.matrix_world
        mw_3x3 = mw.to_3x3()

        world_center = mw @ local_center
        n_w = (mw_3x3 @ local_normal).normalized()
        t1_w = (mw_3x3 @ local_t1).normalized()
        t2_w = n_w.cross(t1_w).normalized()
        t1_w = t2_w.cross(n_w).normalized()

        one_scale = Vector((1.0, 1.0, 1.0))

        rot_z = Matrix((t1_w, t2_w, n_w)).transposed().to_quaternion()
        mat_z = Matrix.LocRotScale(world_center, rot_z, one_scale)

        rot_pos_x = Matrix((n_w, t2_w, t1_w)).transposed().to_quaternion()
        rot_pos_y = Matrix((t1_w, -n_w, t2_w)).transposed().to_quaternion()

        rot_plane_xz = Matrix((t1_w, n_w, -t2_w)).transposed().to_quaternion()
        rot_plane_yz = Matrix((t2_w, n_w, t1_w)).transposed().to_quaternion()

        self.gz_extrude_z.matrix_basis = mat_z
        self.gz_extrude_free.matrix_basis = mat_z
        self.gz_plane_xy.matrix_basis = mat_z

        self.gz_slant_x.matrix_basis = Matrix.LocRotScale(world_center, rot_pos_x, one_scale)
        self.gz_slant_y.matrix_basis = Matrix.LocRotScale(world_center, rot_pos_y, one_scale)

        self.gz_plane_xz.matrix_basis = Matrix.LocRotScale(world_center, rot_plane_xz, one_scale)
        self.gz_plane_yz.matrix_basis = Matrix.LocRotScale(world_center, rot_plane_yz, one_scale)

    def draw_prepare(self, context):
        self.refresh(context)


# =====================================================================
# GIAO DIỆN SIDEBAR (N) & HANDLER TỰ TẮT GIZMO KHI MỞ FILE MỚI
# =====================================================================

class MaxSmartExtrudeProperties(bpy.types.PropertyGroup):
    show_gizmo: BoolProperty(
        name="Bật Gizmo 3D (Extrude + Ô Vuông Trục Xiên)",
        description="Bật/tắt Gizmo trên Viewport (Mặc định TẮT khi mở file mới)",
        default=False
    )
    live_gizmo_session: BoolProperty(
        name="Chỉnh tiếp Trục X/Y sau khi đẩy Z",
        description="Cho phép kéo mũi tên X/Y để bẻ xiên ngay trên khối vừa Extrude",
        default=True
    )
    mode: EnumProperty(
        name="Mode",
        items=[
            ('AUTO', "Auto (Chuẩn 3ds Max)", "Kéo ra (>0) tự nối khối, Đẩy vào (<0) tự cắt/đục lỗ hoặc tạo hốc trên Plane"),
            ('CUT', "Luôn Đục Lỗ / Cắt", "Luôn dùng Boolean Difference"),
            ('UNION', "Luôn Nối Khối", "Luôn dùng Boolean Union"),
            ('MANIFOLD', "Extrude Manifold", "Dùng bộ giải Extrude Manifold")
        ],
        default='AUTO'
    )
    solver: EnumProperty(
        name="Solver",
        items=[
            ('EXACT', "Exact (Chuẩn xác)", "Đục lỗ xuyên thấu và xử lý mặt đồng phẳng chuẩn nhất"),
            ('FAST', "Fast / Float (Nhanh)", "Tốc độ cao trên lưới nặng")
        ],
        default='EXACT'
    )
    auto_uv: BoolProperty(
        name="Tự động Unfold UV thẳng hàng",
        default=True
    )
    uv_axis: EnumProperty(
        name="Hướng dải UV",
        items=[
            ('U', "Trải ngang (Along U)", "Dải mặt hông chạy ngang theo trục U"),
            ('V', "Trải dọc (Along V)", "Dải mặt hông chạy dọc theo trục V")
        ],
        default='U'
    )
    unfold_cap: BoolProperty(
        name="Chuẩn hóa UV mặt nắp",
        default=True
    )
    mark_seams: BoolProperty(
        name="Tự đánh dấu UV Seam",
        default=True
    )


class VIEW3D_PT_max_smart_extrude(bpy.types.Panel):
    bl_label = "Smart Extrude (3ds Max)"
    bl_idname = "VIEW3D_PT_max_smart_extrude"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Smart Extrude'

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        layout = self.layout
        props = context.scene.max_smart_extrude_props

        col = layout.column(align=True)
        col.scale_y = 1.4
        col.operator(
            "mesh.max_smart_extrude",
            text="Smart Extrude (Ctrl+Shift+E)",
            icon='MOD_BOOLEAN'
        )

        layout.separator()

        box_gz = layout.box()
        box_gz.label(text="Điều khiển Gizmo 3D:", icon='GIZMO')
        box_gz.prop(props, "show_gizmo", toggle=True)
        if props.show_gizmo:
            box_gz.prop(props, "live_gizmo_session")
            box_gz.operator(
                "mesh.max_smart_extrude_commit_step",
                text="Chốt Khối / Bước Extrude Mới",
                icon='CHECKMARK'
            )

        box = layout.box()
        box.label(text="Thiết lập Boolean:", icon='MESH_CUBE')
        box.prop(props, "mode", text="Chế độ")
        box.prop(props, "solver", text="Bộ giải")

        box_uv = layout.box()
        box_uv.label(text="Thiết lập Auto Straight UV:", icon='UV')
        box_uv.prop(props, "auto_uv")
        if props.auto_uv:
            box_uv.prop(props, "uv_axis", text="Hướng")
            box_uv.prop(props, "unfold_cap")
            box_uv.prop(props, "mark_seams")


def draw_extrude_menu_item(self, context):
    self.layout.operator(
        "mesh.max_smart_extrude",
        text="Max Smart Extrude (Boolean + Straight UV)",
        icon='MOD_BOOLEAN'
    )
    self.layout.separator()


@persistent
def reset_gizmo_on_file_load(dummy):
    """Đảm bảo Gizmo luôn TẮT mặc định mỗi khi mở file mới hoặc mở file .blend bất kỳ."""
    clear_last_session()
    for scn in bpy.data.scenes:
        props = getattr(scn, "max_smart_extrude_props", None)
        if props is not None:
            props.show_gizmo = False


addon_keymaps = []

classes = (
    MaxSmartExtrudeProperties,
    MESH_OT_max_smart_extrude,
    MESH_OT_max_smart_extrude_commit_step,
    VIEW3D_GT_smart_extrude_plane,
    VIEW3D_GGT_max_smart_extrude,
    VIEW3D_PT_max_smart_extrude,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.max_smart_extrude_props = bpy.props.PointerProperty(type=MaxSmartExtrudeProperties)
    bpy.types.VIEW3D_MT_edit_mesh_extrude.prepend(draw_extrude_menu_item)

    if reset_gizmo_on_file_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(reset_gizmo_on_file_load)

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name='Mesh', space_type='EMPTY')
        kmi = km.keymap_items.new("mesh.max_smart_extrude", 'E', 'PRESS', ctrl=True, shift=True)
        addon_keymaps.append((km, kmi))


def unregister():
    clear_last_session()
    if reset_gizmo_on_file_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(reset_gizmo_on_file_load)

    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()

    bpy.types.VIEW3D_MT_edit_mesh_extrude.remove(draw_extrude_menu_item)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.max_smart_extrude_props


if __name__ == "__main__":
    register()