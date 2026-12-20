bl_info = {
    "name": "Building FFD LOD Splitter",
    "author": "AI Assistant",
    "version": (2, 3, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > Building Splitter",
    "description": "Cắt Building nhiều LODs theo mặt phẳng 4 điểm (hỗ trợ cắt xiên/nghiêng), giữ 100% Instance (Alt+D) & GN/Legacy Array",
    "category": "Object",
}

import re
import bpy
import bmesh
from mathutils import Vector, Matrix

CAGE_NAME = "FFD_Building_Cutter_Cage"
PART_SUFFIX_RE = re.compile(r"_P\d{2,}$")

SHADING_MODIFIER_TYPES = {
    'WEIGHTED_NORMAL',
    'NORMAL_EDIT',
    'TRIANGULATE',
    'EDGE_SPLIT',
    'DATA_TRANSFER',
    'UV_PROJECT',
    'UV_WARP',
}


# =====================================================================
# BỘ HÀM TRUY CẬP THÔNG SỐ GEOMETRY NODES (TƯƠNG THÍCH BLENDER 5.2+ & CŨ)
# =====================================================================

def gn_get_input_prop_obj(mod, cid):
    if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
        inputs = mod.properties.inputs
        if hasattr(inputs, cid):
            return getattr(inputs, cid)
        try:
            if cid in inputs:
                return inputs[cid]
        except Exception:
            pass
    return None


def gn_mod_has_input(mod, cid):
    prop_obj = gn_get_input_prop_obj(mod, cid)
    if prop_obj is not None and hasattr(prop_obj, "value"):
        return True
    try:
        _ = mod[cid]
        return True
    except Exception:
        return False


def gn_mod_get_input(mod, cid, default=None):
    prop_obj = gn_get_input_prop_obj(mod, cid)
    if prop_obj is not None and hasattr(prop_obj, "value"):
        return prop_obj.value
    try:
        return mod[cid]
    except Exception:
        return default


def gn_mod_set_input(mod, cid, val):
    prop_obj = gn_get_input_prop_obj(mod, cid)
    if prop_obj is not None and hasattr(prop_obj, "value"):
        try:
            prop_obj.value = val
            return True
        except Exception:
            return False
    try:
        mod[cid] = val
        return True
    except Exception:
        return False


def is_array_modifier(mod):
    if not mod or not mod.show_viewport:
        return False
    if mod.type == 'ARRAY':
        return True
    if mod.type == 'NODES':
        if "array" in mod.name.lower():
            return True
        if mod.node_group and "array" in mod.node_group.name.lower():
            return True
    return False


def is_shading_modifier(mod):
    if is_array_modifier(mod):
        return False
    if mod.type in SHADING_MODIFIER_TYPES:
        return True
    if mod.type == 'NODES':
        name_low = mod.name.lower()
        if "smooth" in name_low or "normal" in name_low:
            return True
        if mod.node_group and ("smooth" in mod.node_group.name.lower() or "normal" in mod.node_group.name.lower()):
            return True
    return False


def get_gn_input_sockets(mod):
    sockets = []
    if mod.type != 'NODES' or not mod.node_group:
        return sockets
    ng = mod.node_group
    if hasattr(ng, "interface"):
        for item in ng.interface.items_tree:
            if getattr(item, "item_type", "") == 'SOCKET' and getattr(item, "in_out", "") == 'INPUT':
                sockets.append((item.identifier, item.name.strip().lower(), getattr(item, "socket_type", ""), item))
    elif hasattr(ng, "inputs"):
        for inp in ng.inputs:
            sockets.append((inp.identifier, inp.name.strip().lower(), getattr(inp, "type", ""), inp))
    return sockets


def get_gn_array_count_and_sockets(mod):
    sockets = get_gn_input_sockets(mod)
    count_ids = []
    trans_id = None
    offset_id = None
    realize_id = None

    for cid, name_low, stype, item in sockets:
        if not gn_mod_has_input(mod, cid):
            continue
        if name_low == "count" or ("count" in name_low and "int" in stype.lower()):
            count_ids.append(cid)
        elif name_low == "translation" and trans_id is None:
            trans_id = cid
        elif name_low == "offset" and offset_id is None:
            offset_id = cid
        elif "realize" in name_low and realize_id is None:
            realize_id = cid

    total_count = 1
    for cid in count_ids:
        try:
            if hasattr(mod, "is_input_used") and not mod.is_input_used(cid):
                continue
            val = int(gn_mod_get_input(mod, cid, 1))
            if val > 1:
                total_count = val
                break
        except Exception:
            pass

    if total_count == 1:
        for cid in count_ids:
            try:
                val = int(gn_mod_get_input(mod, cid, 1))
                if val > 1:
                    total_count = val
                    break
            except Exception:
                pass

    return total_count, count_ids, trans_id, offset_id, realize_id


# =====================================================================
# THUẬT TOÁN NHẬN DIỆN MẶT PHẲNG CẮT 4 ĐIỂM (HỖ TRỢ CẮT XIÊN / NGHIÊNG)
# =====================================================================

def extract_cut_planes_from_cage(cage_obj, axis_idx):
    """
    Trích xuất các mặt phẳng cắt (World Space) từ các vòng 4 điểm (Quad Rings) của khung FFD.
    Bất kể người dùng kéo xiên hay xoay nghiêng vòng 4 điểm, thuật toán vẫn gom đúng 4 điểm
    thuộc cùng 1 lát cắt nhờ cấu trúc cạnh nối vuông góc với trục cắt.
    Trả về: (num_parts, internal_planes_world)
      - internal_planes_world: list các tuple (plane_point_world, plane_normal_world)
        với plane_normal_world luôn hướng theo chiều dương của trục cắt (từ Part_i sang Part_i+1).
    """
    bm = bmesh.new()
    bm.from_mesh(cage_obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    cage_mat = cage_obj.matrix_world
    local_axis = Vector((0.0, 0.0, 0.0))
    local_axis[axis_idx] = 1.0
    world_axis = (cage_mat.to_3x3() @ local_axis).normalized()

    # Phân biệt cạnh nằm trên vòng cắt (ring edge) và cạnh chạy dọc nối các vòng (rail edge)
    adj = {v.index: [] for v in bm.verts}
    for v in bm.verts:
        if not v.link_edges:
            continue
        # Sắp xếp các cạnh nối với đỉnh v theo độ song song với trục cắt
        edge_scores = []
        for e in v.link_edges:
            other = e.other_vert(v)
            vec = other.co - v.co
            length = vec.length
            if length > 1e-6:
                align = abs(vec[axis_idx]) / length
            else:
                align = 0.0
            edge_scores.append((align, other.index))

        edge_scores.sort(key=lambda x: x[0])
        # 2 cạnh có độ dốc theo trục cắt nhỏ nhất chính là 2 cạnh tạo nên vòng 4 điểm (Quad Ring)
        for _, nb_idx in edge_scores[:2]:
            adj[v.index].append(nb_idx)

    # Tìm các thành phần liên thông (mỗi thành phần là 1 vòng 4 điểm đại diện cho 1 tấm Plane cắt)
    visited = set()
    rings_verts = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp = []
        stack = [v.index]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            comp.append(bm.verts[curr])
            for nb in adj[curr]:
                if nb not in visited:
                    stack.append(nb)
        if comp:
            rings_verts.append(comp)

    # Tính Tâm mặt phẳng (Center) và Pháp tuyến (Normal) cho từng vòng 4 điểm trong World Space
    ring_planes = []
    for comp in rings_verts:
        # Sắp xếp các đỉnh trong vòng theo góc quanh tâm để tính pháp tuyến Newell chuẩn xác
        w_pts = [cage_mat @ v.co for v in comp]
        center_w = sum(w_pts, Vector((0.0, 0.0, 0.0))) / len(w_pts)
        sort_key = sum(v.co[axis_idx] for v in comp) / len(comp)

        if len(w_pts) >= 3:
            # Tìm hệ tọa độ cục bộ trên vòng để sắp xếp đỉnh theo chiều kim đồng hồ
            u_axis = (w_pts[0] - center_w)
            if u_axis.length < 1e-6 and len(w_pts) > 1:
                u_axis = (w_pts[1] - center_w)
            u_axis.normalize()
            v_axis = world_axis.cross(u_axis).normalized()
            if v_axis.length < 1e-6:
                v_axis = Vector((0, 0, 1)).cross(u_axis).normalized()

            import math
            w_pts.sort(key=lambda p: math.atan2((p - center_w).dot(v_axis), (p - center_w).dot(u_axis)))

            # Phương pháp Newell tìm mặt phẳng khớp nhất qua 4 điểm (hoặc N điểm)
            normal_w = Vector((0.0, 0.0, 0.0))
            n_pts = len(w_pts)
            for i in range(n_pts):
                p_curr = w_pts[i]
                p_next = w_pts[(i + 1) % n_pts]
                normal_w.x += (p_curr.y - p_next.y) * (p_curr.z + p_next.z)
                normal_w.y += (p_curr.z - p_next.z) * (p_curr.x + p_next.x)
                normal_w.z += (p_curr.x - p_next.x) * (p_curr.y + p_next.y)

            if normal_w.length > 1e-6:
                normal_w.normalize()
            else:
                normal_w = world_axis.copy()
        else:
            normal_w = world_axis.copy()

        # Đảm bảo pháp tuyến luôn hướng theo chiều dương của trục cắt
        if normal_w.dot(world_axis) < 0:
            normal_w = -normal_w

        ring_planes.append((sort_key, center_w, normal_w))

    bm.free()

    # Sắp xếp các vòng mặt phẳng dọc theo trục cắt từ đầu này sang đầu kia
    ring_planes.sort(key=lambda x: x[0])

    if len(ring_planes) < 2:
        return 1, []

    num_parts = len(ring_planes) - 1
    # Các vòng ở giữa (bỏ 2 nắp hộp ngoài cùng) chính là các tấm Plane cắt do người dùng điều chỉnh
    internal_planes_world = [(center_w, normal_w) for _, center_w, normal_w in ring_planes[1:-1]]
    return num_parts, internal_planes_world


def find_segment_index_for_world_point(w_pt, internal_planes_world):
    """
    Xác định xem một điểm trong World Space nằm ở khúc (Part) nào
    dựa trên các mặt phẳng cắt nghiêng 4 điểm.
    """
    for p_idx, (plane_co, plane_no) in enumerate(internal_planes_world):
        # Nếu điểm nằm phía trước mặt phẳng cắt thứ p_idx (signed distance <= 0)
        if (w_pt - plane_co).dot(plane_no) <= 0.0:
            return p_idx
    return len(internal_planes_world)


# =====================================================================
# CÁC HÀM TOÁN HỌC & XỬ LÝ COLLECTION / MESH / INSTANCE / ARRAY
# =====================================================================

def get_lod_collections(root_col):
    if not root_col:
        return []
    child_cols = [
        c for c in root_col.children
        if "_Part_" not in c.name and not c.name.endswith("_Backup")
    ]
    has_direct_meshes = any(
        obj.type == 'MESH' and obj.name != CAGE_NAME
        for obj in root_col.objects
    )
    if child_cols:
        if has_direct_meshes:
            return [root_col] + child_cols
        return child_cols
    return [root_col]


def collect_meshes_from_collections(collections):
    meshes = set()
    for col in collections:
        for obj in col.all_objects:
            if obj.type == 'MESH' and obj.name != CAGE_NAME and not obj.name.endswith("_Backup"):
                meshes.add(obj)
    return list(meshes)


def get_eval_world_min_max(obj, depsgraph):
    obj_eval = obj.evaluated_get(depsgraph)
    w_pts = [obj_eval.matrix_world @ Vector(c) for c in obj_eval.bound_box]
    min_co = Vector((min(p.x for p in w_pts), min(p.y for p in w_pts), min(p.z for p in w_pts)))
    max_co = Vector((max(p.x for p in w_pts), max(p.y for p in w_pts), max(p.z for p in w_pts)))
    return min_co, max_co


def get_world_bbox_of_objects(objects, depsgraph):
    min_co = Vector((float('inf'), float('inf'), float('inf')))
    max_co = Vector((float('-inf'), float('-inf'), float('-inf')))
    found = False

    for obj in objects:
        o_min, o_max = get_eval_world_min_max(obj, depsgraph)
        min_co.x = min(min_co.x, o_min.x)
        min_co.y = min(min_co.y, o_min.y)
        min_co.z = min(min_co.z, o_min.z)
        max_co.x = max(max_co.x, o_max.x)
        max_co.y = max(max_co.y, o_max.y)
        max_co.z = max(max_co.z, o_max.z)
        found = True

    if not found:
        return Vector((-5, -5, 0)), Vector((5, 5, 10))
    return min_co, max_co


def get_mesh_local_dims_and_bounds(mesh):
    if not mesh or not mesh.vertices:
        return Vector((0, 0, 0)), Vector((0, 0, 0)), Vector((0, 0, 0))
    xs = [v.co.x for v in mesh.vertices]
    ys = [v.co.y for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    min_v = Vector((min(xs), min(ys), min(zs)))
    max_v = Vector((max(xs), max(ys), max(zs)))
    return (max_v - min_v), min_v, max_v


def measure_array_world_stepping(obj, mod, depsgraph):
    """
    Đo chính xác:
      - w_center_0: Tâm World Space của phần tử đầu tiên (Index 0)
      - w_step: Vector bước nhảy trong World Space giữa 2 phần tử liên tiếp
      - total_count: Tổng số lượng phần tử của Array
    """
    if mod.type == 'ARRAY':
        dims, min_v, max_v = get_mesh_local_dims_and_bounds(obj.data)
        offset = Vector((0.0, 0.0, 0.0))
        if mod.use_relative_offset:
            offset.x += dims.x * mod.relative_offset_displace[0]
            offset.y += dims.y * mod.relative_offset_displace[1]
            offset.z += dims.z * mod.relative_offset_displace[2]
        if mod.use_constant_offset:
            offset += Vector(mod.constant_offset_displace)

        if mod.fit_type == 'FIXED_COUNT':
            total_count = max(1, mod.count)
        elif mod.fit_type == 'FIT_LENGTH':
            step_len = offset.length
            total_count = max(1, int(mod.fit_length / step_len) + 1) if step_len > 1e-6 else 1
        else:
            total_count = max(1, mod.count)

        depsgraph.update()
        w_min_N, w_max_N = get_eval_world_min_max(obj, depsgraph)

        mod.show_viewport = False
        depsgraph.update()
        w_min_1, w_max_1 = get_eval_world_min_max(obj, depsgraph)
        mod.show_viewport = True
        depsgraph.update()

        w_center_0 = (w_min_1 + w_max_1) * 0.5
        if total_count > 1:
            total_delta_w = (w_min_N - w_min_1) + (w_max_N - w_max_1)
            w_step = total_delta_w / (total_count - 1)
        else:
            w_step = Vector((0.0, 0.0, 0.0))

        return w_center_0, w_step, total_count, {'type': 'ARRAY'}

    else:
        total_count, count_ids, trans_id, offset_id, realize_id = get_gn_array_count_and_sockets(mod)

        saved_realize = None
        if realize_id is not None:
            val_r = gn_mod_get_input(mod, realize_id, None)
            if val_r is not None:
                saved_realize = bool(val_r)
                if not saved_realize:
                    gn_mod_set_input(mod, realize_id, True)

        mod.show_viewport = True
        obj.update_tag(refresh={'OBJECT', 'DATA'})
        depsgraph.update()
        w_min_N, w_max_N = get_eval_world_min_max(obj, depsgraph)

        mod.show_viewport = False
        obj.update_tag(refresh={'OBJECT', 'DATA'})
        depsgraph.update()
        w_min_1, w_max_1 = get_eval_world_min_max(obj, depsgraph)

        if saved_realize is not None and realize_id is not None:
            gn_mod_set_input(mod, realize_id, saved_realize)
        mod.show_viewport = True
        obj.update_tag(refresh={'OBJECT', 'DATA'})
        depsgraph.update()

        w_center_0 = (w_min_1 + w_max_1) * 0.5
        if total_count > 1:
            total_delta_w = (w_min_N - w_min_1) + (w_max_N - w_max_1)
            w_step = total_delta_w / (total_count - 1)
        else:
            w_step = Vector((0.0, 0.0, 0.0))

        if total_count > 1 and w_step.length < 1e-6 and trans_id is not None:
            t_val = gn_mod_get_input(mod, trans_id, None)
            if t_val is not None:
                try:
                    t_vec = Vector(t_val)
                    w_step = obj.matrix_world.to_3x3() @ t_vec
                except Exception:
                    pass

        return w_center_0, w_step, total_count, {
            'type': 'NODES',
            'count_ids': count_ids,
            'trans_id': trans_id,
        }


def split_array_object_keep_modifier(obj, part_cols, internal_planes_world, cage_inv, axis_idx, depsgraph):
    """
    Tách Object có Array Modifier (cả GN Array Blender 5.2+ lẫn Legacy Array) chạy qua mặt phẳng cắt
    thành các Object Instance (dùng chung Mesh Data) giữ nguyên Array Modifier,
    chỉ thay đổi số lượng (Count) và dịch vị trí bắt đầu khớp 100% như ban đầu.
    """
    array_mods = [m for m in obj.modifiers if is_array_modifier(m)]
    if not array_mods:
        return False

    orig_world_mat = obj.matrix_world.copy()
    cage_rot_inv = cage_inv.to_3x3()

    best_mod = None
    best_delta = -1.0
    best_info = None

    for mod in array_mods:
        w_center_0, w_step, total_count, meta = measure_array_world_stepping(obj, mod, depsgraph)
        delta_along_cut = abs((cage_rot_inv @ w_step)[axis_idx])
        if delta_along_cut > best_delta:
            best_delta = delta_along_cut
            best_mod = mod
            best_info = (w_center_0, w_step, total_count, meta)

    if not best_info:
        return False

    w_center_0, w_step, total_count, meta = best_info

    # Kiểm tra từng phần tử Array (0 .. total_count - 1) so với các mặt phẳng cắt 4 điểm
    runs = []  # [p_idx, start_i, run_count]
    for i in range(total_count):
        w_center_i = w_center_0 + (w_step * i)
        p_idx = find_segment_index_for_world_point(w_center_i, internal_planes_world)

        if runs and runs[-1][0] == p_idx:
            runs[-1][2] += 1
        else:
            runs.append([p_idx, i, 1])

    for p_idx, start_i, run_count in runs:
        new_arr_obj = obj.copy()
        new_arr_obj.data = obj.data  # Bảo toàn 100% Instance (Alt+D)
        new_arr_obj.name = f"{obj.name}_P{p_idx + 1:02d}"
        part_cols[p_idx].objects.link(new_arr_obj)

        new_arr_obj.parent = None
        new_mat = orig_world_mat.copy()
        new_mat.translation = orig_world_mat.translation + (w_step * start_i)
        new_arr_obj.matrix_world = new_mat

        sub_mod = new_arr_obj.modifiers.get(best_mod.name)
        if sub_mod:
            if meta['type'] == 'ARRAY':
                sub_mod.fit_type = 'FIXED_COUNT'
                sub_mod.count = int(run_count)
                if start_i > 0 and sub_mod.start_cap:
                    sub_mod.start_cap = None
                if (start_i + run_count) < total_count and sub_mod.end_cap:
                    sub_mod.end_cap = None
            elif meta['type'] == 'NODES':
                for cid in meta['count_ids']:
                    gn_mod_set_input(sub_mod, cid, int(run_count))
                sub_mod.show_viewport = sub_mod.show_viewport

        new_arr_obj.update_tag(refresh={'OBJECT', 'DATA'})

    return True


def bake_constructive_modifiers_to_new_mesh(obj, depsgraph):
    saved_vis = {}
    for m in obj.modifiers:
        if is_shading_modifier(m):
            saved_vis[m.name] = m.show_viewport
            m.show_viewport = False

    depsgraph.update()
    obj_eval = obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(obj_eval)

    for m in obj.modifiers:
        if m.name in saved_vis:
            m.show_viewport = saved_vis[m.name]
    depsgraph.update()
    return new_mesh


def remove_constructive_modifiers(obj):
    for m in list(obj.modifiers):
        if not is_shading_modifier(m):
            obj.modifiers.remove(m)


def slice_mesh_data_no_fill(mesh_data, obj_world_mat, cut_planes_world):
    """
    Cắt Mesh theo danh sách các mặt phẳng nghiêng (World Space) bằng bmesh.ops.bisect_plane.
    Tuyệt đối KHÔNG Fill Hole.
    """
    bm = bmesh.new()
    bm.from_mesh(mesh_data)

    inv_mat = obj_world_mat.inverted()
    normal_mat = obj_world_mat.to_3x3().transposed()

    for w_co, w_no in cut_planes_world:
        local_co = inv_mat @ w_co
        local_no = (normal_mat @ w_no).normalized()

        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        if not geom:
            break

        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-5,
            plane_co=local_co,
            plane_no=local_no,
            use_snap_center=False,
            clear_outer=False,
            clear_inner=True,
        )

    has_faces = len(bm.faces) > 0
    if has_faces:
        bm.to_mesh(mesh_data)
        mesh_data.update()
    bm.free()
    return has_faces


# =====================================================================
# OPERATOR 1: TẠO KHUNG CẮT FFD CAGE
# =====================================================================

class BLD_OT_CreateFFDCage(bpy.types.Operator):
    bl_idname = "building_splitter.create_ffd_cage"
    bl_label = "1. Tạo / Cập Nhật Khung Cắt (FFD Cage)"
    bl_description = "Tạo khung lưới bao quanh Building với các vòng 4 điểm đại diện cho mặt phẳng Plane cắt"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        props = context.scene.bld_splitter_props
        root_col = props.target_collection
        if not root_col:
            self.report({'ERROR'}, "Vui lòng chọn Collection chứa Building / LODs trước!")
            return {'CANCELLED'}

        meshes = collect_meshes_from_collections([root_col])
        if not meshes:
            self.report({'ERROR'}, "Không tìm thấy Mesh nào trong Collection đã chọn!")
            return {'CANCELLED'}

        depsgraph = context.evaluated_depsgraph_get()
        min_co, max_co = get_world_bbox_of_objects(meshes, depsgraph)

        axis_idx = {'X': 0, 'Y': 1, 'Z': 2}[props.cut_axis]
        segments = max(2, props.segments)

        pad = (max_co - min_co) * 0.05
        for i in range(3):
            if i != axis_idx:
                min_co[i] -= max(0.2, pad[i])
                max_co[i] += max(0.2, pad[i])

        old_cage = bpy.data.objects.get(CAGE_NAME)
        if old_cage:
            old_data = old_cage.data
            bpy.data.objects.remove(old_cage, do_unlink=True)
            if old_data and old_data.users == 0:
                bpy.data.meshes.remove(old_data)

        bm = bmesh.new()
        steps = [min_co[axis_idx] + (max_co[axis_idx] - min_co[axis_idx]) * (i / segments) for i in range(segments + 1)]

        rings = []
        for val in steps:
            if axis_idx == 0:
                pts = [
                    Vector((val, min_co.y, min_co.z)),
                    Vector((val, max_co.y, min_co.z)),
                    Vector((val, max_co.y, max_co.z)),
                    Vector((val, min_co.y, max_co.z)),
                ]
            elif axis_idx == 1:
                pts = [
                    Vector((min_co.x, val, min_co.z)),
                    Vector((max_co.x, val, min_co.z)),
                    Vector((max_co.x, val, max_co.z)),
                    Vector((min_co.x, val, max_co.z)),
                ]
            else:
                pts = [
                    Vector((min_co.x, min_co.y, val)),
                    Vector((max_co.x, min_co.y, val)),
                    Vector((max_co.x, max_co.y, val)),
                    Vector((min_co.x, max_co.y, val)),
                ]
            v_ring = [bm.verts.new(p) for p in pts]
            for j in range(4):
                bm.edges.new((v_ring[j], v_ring[(j + 1) % 4]))
            rings.append(v_ring)

        for i in range(len(rings) - 1):
            r1 = rings[i]
            r2 = rings[i + 1]
            for j in range(4):
                bm.faces.new((r1[j], r1[(j + 1) % 4], r2[(j + 1) % 4], r2[j]))

        cage_mesh = bpy.data.meshes.new(CAGE_NAME)
        bm.to_mesh(cage_mesh)
        bm.free()

        cage_obj = bpy.data.objects.new(CAGE_NAME, cage_mesh)
        context.scene.collection.objects.link(cage_obj)

        cage_obj.display_type = 'WIRE'
        cage_obj.show_in_front = True
        cage_obj.show_wire = True
        if hasattr(cage_obj, "show_all_edges"):
            cage_obj.show_all_edges = True

        bpy.ops.object.select_all(action='DESELECT')
        cage_obj.select_set(True)
        context.view_layer.objects.active = cage_obj

        self.report({'INFO'}, f"Đã tạo FFD Cage ({segments} khúc)! Bạn có thể kéo nghiêng/xoay vòng 4 điểm để cắt xiên tùy ý.")
        return {'FINISHED'}


# =====================================================================
# OPERATOR 2: THỰC THI CẮT BUILDING & SẮP XẾP COLLECTION LODS
# =====================================================================

class BLD_OT_ExecuteSplit(bpy.types.Operator):
    bl_idname = "building_splitter.execute_split"
    bl_label = "2. Cắt Building & Chia Collection LODs"
    bl_description = "Cắt toàn bộ LODs theo mặt phẳng 4 điểm trên FFD Cage (hỗ trợ cắt xiên), giữ 100% Instance & Array"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        props = context.scene.bld_splitter_props
        root_col = props.target_collection
        cage_obj = bpy.data.objects.get(CAGE_NAME)

        if not root_col:
            self.report({'ERROR'}, "Vui lòng chọn Collection gốc!")
            return {'CANCELLED'}
        if not cage_obj or cage_obj.type != 'MESH':
            self.report({'ERROR'}, "Chưa có Khung Cắt FFD! Hãy bấm nút '1. Tạo Khung Cắt' trước.")
            return {'CANCELLED'}

        axis_idx = {'X': 0, 'Y': 1, 'Z': 2}[props.cut_axis]
        cage_inv = cage_obj.matrix_world.inverted()

        # Trích xuất các tấm Plane cắt thực tế từ các vòng 4 điểm (Quad Rings) của FFD Cage
        num_parts, internal_planes_world = extract_cut_planes_from_cage(cage_obj, axis_idx)
        if num_parts < 2:
            self.report({'ERROR'}, "Khung cắt cần ít nhất 2 vòng segment để chia khúc!")
            return {'CANCELLED'}

        lod_cols = get_lod_collections(root_col)
        depsgraph = context.evaluated_depsgraph_get()

        mesh_usage_count = {}
        for col in lod_cols:
            for obj in col.all_objects:
                if obj.type == 'MESH' and obj.name != CAGE_NAME and obj.data:
                    mesh_usage_count[obj.data] = mesh_usage_count.get(obj.data, 0) + 1

        instance_cut_cache = {}
        baked_mesh_cache = {}
        EPS = 1e-4

        for lod_col in lod_cols:
            orig_objects = [
                obj for obj in list(lod_col.objects)
                if obj.type == 'MESH' and obj.name != CAGE_NAME
            ]

            for child_c in lod_col.children:
                if "_Part_" in child_c.name:
                    for obj in list(child_c.objects):
                        if obj.type == 'MESH' and obj.name != CAGE_NAME and not PART_SUFFIX_RE.search(obj.name):
                            if obj not in orig_objects:
                                orig_objects.append(obj)
                            child_c.objects.unlink(obj)
                            if obj.name not in lod_col.objects:
                                lod_col.objects.link(obj)

            if not orig_objects:
                continue

            part_cols = []
            for p_idx in range(num_parts):
                p_name = f"{lod_col.name}_Part_{p_idx + 1:02d}"
                p_col = bpy.data.collections.get(p_name)
                if not p_col:
                    p_col = bpy.data.collections.new(p_name)
                if p_col.name not in lod_col.children:
                    lod_col.children.link(p_col)
                part_cols.append(p_col)

            for obj in orig_objects:
                orig_world_mat = obj.matrix_world.copy()
                has_array = any(is_array_modifier(m) for m in obj.modifiers)

                # 1. XỬ LÝ OBJECT CÓ ARRAY MODIFIER
                if props.split_arrays_by_count and has_array:
                    handled = split_array_object_keep_modifier(
                        obj, part_cols, internal_planes_world, cage_inv, axis_idx, depsgraph
                    )
                    if handled:
                        continue

                obj_eval = obj.evaluated_get(depsgraph)
                eval_corners_world = [obj_eval.matrix_world @ Vector(c) for c in obj_eval.bound_box]
                w_center = sum(eval_corners_world, Vector((0.0, 0.0, 0.0))) / len(eval_corners_world)

                is_alt_d_instance = (mesh_usage_count.get(obj.data, 0) > 1) or (obj.data.users > 1)

                # 2. XỬ LÝ OBJECT INSTANCE (ALT+D): Phân vào khúc theo mặt phẳng 4 điểm và bảo toàn 100% Instance
                if props.keep_instances_intact and is_alt_d_instance:
                    p_idx = find_segment_index_for_world_point(w_center, internal_planes_world)
                    inst_obj = obj.copy()
                    inst_obj.data = obj.data
                    inst_obj.name = f"{obj.name}_P{p_idx + 1:02d}"
                    part_cols[p_idx].objects.link(inst_obj)
                    inst_obj.parent = None
                    inst_obj.matrix_world = orig_world_mat
                    continue

                # 3. XỬ LÝ OBJECT THƯỜNG: Kiểm tra giao cắt với các tấm Plane 4 điểm (hỗ trợ cả Plane nghiêng)
                has_constructive_mods = any(
                    not is_shading_modifier(m) and m.show_viewport
                    for m in obj.modifiers
                )

                for p_idx in range(num_parts):
                    # Mỗi khúc p_idx bị giới hạn bởi tối đa 2 tấm Plane:
                    # - Plane trái (p_idx - 1): giữ phần có pháp tuyến +plane_no
                    # - Plane phải (p_idx): giữ phần có pháp tuyến -plane_no
                    active_planes = []
                    if p_idx > 0:
                        pl_co, pl_no = internal_planes_world[p_idx - 1]
                        active_planes.append((pl_co, pl_no))
                    if p_idx < num_parts - 1:
                        pr_co, pr_no = internal_planes_world[p_idx]
                        active_planes.append((pr_co, -pr_no))

                    outside_this_part = False
                    active_cut_planes_world = []

                    for w_co, w_no in active_planes:
                        # Tính khoảng cách có dấu (Signed Distance) của 8 góc Bounding Box tới tấm Plane cắt
                        dists = [(c - w_co).dot(w_no) for c in eval_corners_world]
                        if max(dists) <= EPS:
                            # Toàn bộ Object nằm ở phía bị cắt bỏ của Plane này -> Không thuộc khúc p_idx
                            outside_this_part = True
                            break
                        if min(dists) < -EPS:
                            # Object vắt ngang qua tấm Plane này -> Cần cắt bằng Bisect theo đúng mặt phẳng nghiêng
                            active_cut_planes_world.append((w_co, w_no))

                    if outside_this_part:
                        continue

                    # Nếu nằm hoàn toàn bên trong khúc p_idx (không chạm tấm Plane cắt nào)
                    if not active_cut_planes_world:
                        clean_obj = obj.copy()
                        clean_obj.data = obj.data
                        clean_obj.name = f"{obj.name}_P{p_idx + 1:02d}"
                        part_cols[p_idx].objects.link(clean_obj)
                        clean_obj.parent = None
                        clean_obj.matrix_world = orig_world_mat
                        continue

                    # Nếu vắt ngang qua tấm Plane cắt -> Cắt bằng Bisect theo đúng pháp tuyến nghiêng (Không Fill Hole)
                    if has_constructive_mods:
                        if obj.name not in baked_mesh_cache:
                            baked_mesh_cache[obj.name] = bake_constructive_modifiers_to_new_mesh(obj, depsgraph)
                        source_mesh = baked_mesh_cache[obj.name]
                    else:
                        source_mesh = obj.data

                    inv_m = orig_world_mat.inverted()
                    norm_m = orig_world_mat.to_3x3().transposed()
                    plane_sig = []
                    for w_co, w_no in active_cut_planes_world:
                        l_co = inv_m @ w_co
                        l_no = (norm_m @ w_no).normalized()
                        dist_origin = l_co.dot(l_no)
                        plane_sig.append((round(l_no.x, 3), round(l_no.y, 3), round(l_no.z, 3), round(dist_origin, 3)))

                    cache_key = (source_mesh.name, tuple(plane_sig))

                    if cache_key in instance_cut_cache:
                        cached_mesh = instance_cut_cache[cache_key]
                        if cached_mesh is not None:
                            cut_piece = obj.copy()
                            if has_constructive_mods:
                                remove_constructive_modifiers(cut_piece)
                            cut_piece.data = cached_mesh
                            cut_piece.name = f"{obj.name}_P{p_idx + 1:02d}"
                            part_cols[p_idx].objects.link(cut_piece)
                            cut_piece.parent = None
                            cut_piece.matrix_world = orig_world_mat
                    else:
                        new_mesh = source_mesh.copy()
                        valid = slice_mesh_data_no_fill(new_mesh, orig_world_mat, active_cut_planes_world)
                        if valid:
                            instance_cut_cache[cache_key] = new_mesh
                            cut_piece = obj.copy()
                            if has_constructive_mods:
                                remove_constructive_modifiers(cut_piece)
                            cut_piece.data = new_mesh
                            cut_piece.name = f"{obj.name}_P{p_idx + 1:02d}"
                            part_cols[p_idx].objects.link(cut_piece)
                            cut_piece.parent = None
                            cut_piece.matrix_world = orig_world_mat
                        else:
                            instance_cut_cache[cache_key] = None
                            bpy.data.meshes.remove(new_mesh)

            if props.keep_backup:
                backup_name = f"{lod_col.name}_Backup"
                backup_col = bpy.data.collections.get(backup_name)
                if not backup_col:
                    backup_col = bpy.data.collections.new(backup_name)
                    lod_col.children.link(backup_col)
                backup_col.hide_viewport = True
                backup_col.hide_render = True
                for obj in orig_objects:
                    if obj.name not in backup_col.objects:
                        backup_col.objects.link(obj)
                    if obj.name in lod_col.objects:
                        lod_col.objects.unlink(obj)
            else:
                for obj in orig_objects:
                    if obj.name in lod_col.objects:
                        lod_col.objects.unlink(obj)
                    if obj.users == 0:
                        bpy.data.objects.remove(obj, do_unlink=True)

        for tmp_mesh in baked_mesh_cache.values():
            if tmp_mesh and tmp_mesh.users == 0:
                bpy.data.meshes.remove(tmp_mesh)

        context.view_layer.update()
        cage_obj.hide_viewport = True
        self.report({'INFO'}, f"Đã cắt chuẩn {num_parts} khúc theo mặt phẳng 4 điểm (Hỗ trợ cắt xiên, giữ 100% Instance & Array)!")
        return {'FINISHED'}


# =====================================================================
# PROPERTIES & GIAO DIỆN N-PANEL
# =====================================================================

class BLD_SplitterProperties(bpy.types.PropertyGroup):
    target_collection: bpy.props.PointerProperty(
        name="Collection Gốc",
        type=bpy.types.Collection,
        description="Chọn Collection tổng chứa các Collection LOD0, LOD1, LOD2 (hoặc chọn 1 Collection LOD)"
    )
    cut_axis: bpy.props.EnumProperty(
        name="Trục Cắt",
        items=[
            ('X', "Trục X", "Cắt dọc theo trục X"),
            ('Y', "Trục Y", "Cắt dọc theo trục Y"),
            ('Z', "Trục Z", "Cắt dọc theo trục Z (chiều cao)"),
        ],
        default='X'
    )
    segments: bpy.props.IntProperty(
        name="Số Khúc (Segments)",
        default=3,
        min=2,
        max=50,
        description="Số khúc muốn chia ban đầu trên khung FFD (có thể dùng Ctrl+R trong Edit Mode để thêm bớt tùy ý)"
    )
    split_arrays_by_count: bpy.props.BoolProperty(
        name="Tách Array theo Count (Giữ Array & Instance)",
        default=True,
        description="Tự động tách cả Array mới (Blender 5.2+) & Array cũ chạy qua vệt cắt thành các Instance chỉ khác số lượng (Count)"
    )
    keep_instances_intact: bpy.props.BoolProperty(
        name="Giữ nguyên Instance (Alt+D) qua các khúc",
        default=True,
        description="Các object clone bằng Alt+D giữ nguyên 100% Instance giữa các khúc; nếu chạm vạch cắt sẽ tự tính xem thuộc khúc nào"
    )
    keep_backup: bpy.props.BoolProperty(
        name="Giữ bản Backup (Ẩn đi)",
        default=True,
        description="Cất các object gốc chưa cắt vào một Collection _Backup ẩn bên trong mỗi LOD"
    )


class BLD_PT_MainPanel(bpy.types.Panel):
    bl_label = "Building FFD LOD Splitter v2.3"
    bl_idname = "BLD_PT_main_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Building Splitter"

    def draw(self, context):
        layout = self.layout
        props = context.scene.bld_splitter_props

        box1 = layout.box()
        box1.label(text="Bước 1: Thiết lập & Tạo Khung FFD", icon='MOD_LATTICE')
        box1.prop(props, "target_collection")
        row = box1.row(align=True)
        row.prop(props, "cut_axis", expand=True)
        box1.prop(props, "segments")
        box1.operator("building_splitter.create_ffd_cage", icon='MESH_CUBE')

        tip_box = box1.box()
        col = tip_box.column(align=True)
        col.scale_y = 0.85
        col.label(text="Mẹo chỉnh mặt phẳng cắt (4 điểm):", icon='INFO')
        col.label(text="• Chọn khung FFD -> Bấm Tab (Edit Mode)")
        col.label(text="• Kéo xiên 2 điểm hoặc xoay (R) cả vòng 4 điểm")
        col.label(text="• Bấm Ctrl+R để thêm mặt phẳng cắt mới")

        layout.separator()

        box2 = layout.box()
        box2.label(text="Bước 2: Tùy chọn & Thực thi Cắt", icon='MOD_BOOLEAN')
        box2.prop(props, "split_arrays_by_count")
        box2.prop(props, "keep_instances_intact")
        box2.prop(props, "keep_backup")

        row_exec = box2.row()
        row_exec.scale_y = 1.5
        row_exec.operator("building_splitter.execute_split", icon='PLAY')


classes = (
    BLD_SplitterProperties,
    BLD_OT_CreateFFDCage,
    BLD_OT_ExecuteSplit,
    BLD_PT_MainPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.bld_splitter_props = bpy.props.PointerProperty(type=BLD_SplitterProperties)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.bld_splitter_props


if __name__ == "__main__":
    register()