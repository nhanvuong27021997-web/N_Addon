bl_info = {
    "name": "UV Solidify Pro",
    "author": "Gemini",
    "version": (3, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > UV Solidify",
    "description": "Tạo độ dày trực quan như Solidify Modifier kèm 2 chế độ UV: Rim Tách rời & Rim Stitch (Trim)",
    "category": "Mesh",
}

import bpy
import bmesh
import math
from mathutils import Vector
from bpy.props import (
    FloatProperty,
    BoolProperty,
    EnumProperty,
    PointerProperty,
)

BACKUP_KEY = "_uv_solidify_backup_mesh"
TEMP_MESH_NAME = "__uv_solidify_temp_mesh__"


# =====================================================================
# THUẬT TOÁN XỬ LÝ HÌNH HỌC & UV
# =====================================================================

def get_ordered_boundary_chains(bm, target_faces, uv_layer):
    """Tìm và sắp xếp chuỗi cạnh biên bao quanh mặt gốc."""
    face_set = set(target_faces)
    boundary_loops = []

    for f in target_faces:
        for l in f.loops:
            shared_faces = [lf for lf in l.edge.link_faces if lf in face_set]
            if len(shared_faces) == 1:
                boundary_loops.append(l)

    if not boundary_loops:
        return []

    vert_to_loops = {}
    for l in boundary_loops:
        vert_to_loops.setdefault(l.vert, []).append(l)

    visited = set()
    chains = []

    for l in boundary_loops:
        if l in visited:
            continue

        chain = []
        curr = l
        while curr is not None and curr not in visited:
            visited.add(curr)
            v_start = curr.vert
            v_end = curr.link_loop_next.vert
            uv_start = curr[uv_layer].uv.copy()
            uv_end = curr.link_loop_next[uv_layer].uv.copy()
            length = curr.edge.calc_length()

            face_uv_center = Vector((0.0, 0.0))
            for fl in curr.face.loops:
                face_uv_center += fl[uv_layer].uv
            face_uv_center /= len(curr.face.loops)

            chain.append({
                "loop": curr,
                "v_start": v_start,
                "v_end": v_end,
                "uv_start": uv_start,
                "uv_end": uv_end,
                "face_uv_center": face_uv_center,
                "dir_3d": (v_end.co - v_start.co).normalized() if length > 1e-8 else Vector((1, 0, 0)),
                "length": max(length, 1e-6),
                "is_cap": False,
                "side_id": 0,
            })

            next_candidates = [
                nl for nl in vert_to_loops.get(v_end, []) if nl not in visited
            ]
            curr = next_candidates[0] if next_candidates else None

        if chain:
            chains.append(chain)

    return chains


def classify_sides_and_end_caps(chain):
    """Phân loại 2 cạnh dài (Side Rim) và 2 đầu nhỏ (End Caps)."""
    n = len(chain)
    if n < 3:
        return 1.0, 1.0

    if n == 4:
        len_02 = chain[0]["length"] + chain[2]["length"]
        len_13 = chain[1]["length"] + chain[3]["length"]
        if len_02 <= len_13:
            chain[0]["is_cap"] = True
            chain[2]["is_cap"] = True
            return len_02 * 0.5, len_13 * 0.5
        else:
            chain[1]["is_cap"] = True
            chain[3]["is_cap"] = True
            return len_13 * 0.5, len_02 * 0.5

    corner_scores = []
    for i in range(n):
        d_prev = chain[(i - 1) % n]["dir_3d"]
        d_curr = chain[i]["dir_3d"]
        angle = d_prev.angle(d_curr, 0.0)
        corner_scores.append((angle, i))

    corner_scores.sort(key=lambda x: x[0], reverse=True)
    top_4_corners = sorted([idx for angle, idx in corner_scores[:4] if angle > math.radians(25)])

    if len(top_4_corners) == 4:
        sides = []
        for s_idx in range(4):
            start_i = top_4_corners[s_idx]
            end_i = top_4_corners[(s_idx + 1) % 4]
            seg_list = []
            curr_i = start_i
            while curr_i != end_i:
                seg_list.append(chain[curr_i])
                curr_i = (curr_i + 1) % n
            sides.append(seg_list)

        len_02 = sum(s["length"] for s in sides[0]) + sum(s["length"] for s in sides[2])
        len_13 = sum(s["length"] for s in sides[1]) + sum(s["length"] for s in sides[3])

        cap_indices = (0, 2) if len_02 <= len_13 else (1, 3)
        for s_idx, seg_list in enumerate(sides):
            for seg in seg_list:
                seg["is_cap"] = (s_idx in cap_indices)

        width_3d = (len_02 if len_02 <= len_13 else len_13) * 0.5
        length_3d = (len_13 if len_02 <= len_13 else len_02) * 0.5
        return width_3d, length_3d
    else:
        sorted_by_len = sorted(range(n), key=lambda i: chain[i]["length"])
        for i in sorted_by_len[:2]:
            chain[i]["is_cap"] = True
        cap_w = sum(chain[i]["length"] for i in sorted_by_len[:2]) * 0.5
        side_l = sum(chain[i]["length"] for i in sorted_by_len[2:]) * 0.5
        return cap_w, max(side_l, cap_w)


def calc_signed_uv_area(faces, uv_layer):
    """Kiểm tra chiều UV thuận (CCW > 0) hay bị lật (CW < 0)."""
    total_area = 0.0
    for f in faces:
        uvs = [l[uv_layer].uv for l in f.loops]
        m = len(uvs)
        for i in range(m):
            p1 = uvs[i]
            p2 = uvs[(i + 1) % m]
            total_area += (p1.x * p2.y - p2.x * p1.y) * 0.5
    return total_area


def get_base_uv_frame(faces, chains, uv_layer):
    """Lấy hệ trục 2D (u_axis, v_axis) theo đúng góc xoay của UV Mặt gốc."""
    u_axis = Vector((1.0, 0.0))
    best_len_3d = -1.0

    for chain in chains:
        for seg in chain:
            if not seg["is_cap"] and seg["length"] > best_len_3d:
                uv_vec = seg["uv_end"] - seg["uv_start"]
                if uv_vec.length_squared > 1e-10:
                    best_len_3d = seg["length"]
                    u_axis = uv_vec.normalized()

    if u_axis.x < -1e-5 or (abs(u_axis.x) <= 1e-5 and u_axis.y < 0.0):
        u_axis = -u_axis

    v_axis = Vector((-u_axis.y, u_axis.x))

    loops = [l for f in faces for l in f.loops]
    if not loops:
        return u_axis, v_axis, 0.0, 1.0, 0.0, 1.0

    u_vals = [l[uv_layer].uv.dot(u_axis) for l in loops]
    v_vals = [l[uv_layer].uv.dot(v_axis) for l in loops]

    return u_axis, v_axis, min(u_vals), max(u_vals), min(v_vals), max(v_vals)


def unfold_segment_from_base_uv(seg, rim_loops, uv_layer, w_rim_uv):
    """Mở và hàn dính (stitch) cạnh UV ra ngoài Mặt gốc."""
    l_top_1, l_bot_1, l_bot_2, l_top_2 = rim_loops
    uv_a = seg["uv_start"]
    uv_b = seg["uv_end"]
    edge_uv = uv_b - uv_a

    if edge_uv.length_squared > 1e-10:
        out_dir = Vector((edge_uv.y, -edge_uv.x)).normalized()
        mid_uv = (uv_a + uv_b) * 0.5
        to_center = seg["face_uv_center"] - mid_uv
        if out_dir.dot(to_center) > 0.0:
            out_dir = -out_dir
    else:
        out_dir = Vector((0.0, -1.0))

    q_bot_1 = uv_a + out_dir * w_rim_uv
    q_bot_2 = uv_b + out_dir * w_rim_uv

    l_top_1[uv_layer].uv = uv_a.copy()
    l_top_2[uv_layer].uv = uv_b.copy()
    l_bot_2[uv_layer].uv = q_bot_2
    l_bot_1[uv_layer].uv = q_bot_1


def set_oriented_quad_uv(rim_loops, uv_layer, u_axis, v_axis, u1, u2, v_min, v_max):
    """Gán UV cho mặt tứ giác xoay cùng hướng với UV gốc và không bao giờ bị Flip."""
    l_top_1, l_bot_1, l_bot_2, l_top_2 = rim_loops
    if u2 >= u1:
        v_top, v_bot = v_max, v_min
    else:
        v_top, v_bot = v_min, v_max

    l_top_1[uv_layer].uv = u_axis * u1 + v_axis * v_top
    l_bot_1[uv_layer].uv = u_axis * u1 + v_axis * v_bot
    l_bot_2[uv_layer].uv = u_axis * u2 + v_axis * v_bot
    l_top_2[uv_layer].uv = u_axis * u2 + v_axis * v_top


def build_solidify_bmesh(bm, props):
    """Thực thi tạo độ dày và trải UV trực tiếp trên BMesh."""
    top_faces = [f for f in bm.faces if f.select]
    if not top_faces:
        top_faces = list(bm.faces)
    if not top_faces:
        return

    bm.normal_update()
    uv_layer = bm.loops.layers.uv.verify()

    # 1. Tìm chuỗi biên và phân loại Cạnh dài (Rim) vs 2 Đầu nhỏ (Cap)
    chains = get_ordered_boundary_chains(bm, top_faces, uv_layer)
    widths_3d, lengths_3d = [], []
    for chain in chains:
        w_3d, l_3d = classify_sides_and_end_caps(chain)
        widths_3d.append(w_3d)
        lengths_3d.append(l_3d)

    avg_width_3d = (sum(widths_3d) / len(widths_3d)) if widths_3d else 1.0
    avg_length_3d = (sum(lengths_3d) / len(lengths_3d)) if lengths_3d else 1.0

    # Tính độ dày 3D thực tế
    sign = -1.0 if props.thickness < 0.0 else 1.0
    actual_thickness = (avg_width_3d * sign) if props.match_base_width else props.thickness

    # 2. Lấy khung toạ độ UV của Mặt gốc (Giữ nguyên 100% UV gốc)
    u_axis, v_axis, u_min, u_max, v_min, v_max = get_base_uv_frame(top_faces, chains, uv_layer)
    w_base_uv = max(v_max - v_min, 1e-6)
    l_base_uv = max(u_max - u_min, 1e-6)
    v_center_uv = 0.5 * (v_min + v_max)

    # Độ rộng UV của phần độ dày
    if props.equal_uv_width or props.match_base_width:
        w_rim_uv = w_base_uv
    else:
        w_rim_uv = w_base_uv * (abs(actual_thickness) / max(avg_width_3d, 1e-6))

    # Khoảng cách tách rời khi ở chế độ 1 (SEPARATE - Trải phẳng riêng)
    gap_uv = w_base_uv * 0.25

    # 3. Đẩy đỉnh tạo độ dày (Solidify)
    top_verts = list({v for f in top_faces for v in f.verts})
    vert_normals = {}
    for v in top_verts:
        n = v.normal.copy()
        if props.even_thickness:
            n *= v.calc_shell_factor()
        vert_normals[v] = n

    top_shift = actual_thickness * (props.offset + 1.0) * 0.5
    bot_shift = actual_thickness * (props.offset - 1.0) * 0.5

    # Nếu top_shift < bot_shift (khi kéo độ dày sang số âm), đảo chiều để pháp tuyến không bị lộn ngược
    flip_winding = (top_shift < bot_shift)

    bot_vert_map = {}
    for v in top_verts:
        new_co = v.co + vert_normals[v] * bot_shift
        bot_v = bm.verts.new(new_co)
        bot_vert_map[v] = bot_v
        v.co = v.co + vert_normals[v] * top_shift

    bm.verts.index_update()

    # 4. Tạo Mặt đáy đối diện (Không bao giờ bị Flip UV)
    bottom_faces = []
    if props.use_bottom:
        for f in top_faces:
            rev_loops = list(reversed(f.loops))
            bot_verts = [bot_vert_map[l.vert] for l in rev_loops]
            bot_f = bm.faces.new(bot_verts)

            for orig_l, bot_l in zip(rev_loops, bot_f.loops):
                orig_uv = orig_l[uv_layer].uv
                u_val = orig_uv.dot(u_axis)
                v_val = orig_uv.dot(v_axis)

                if props.uv_mode == 'STITCH':
                    # Hàn dính vào mép dưới của Cạnh bên 2 (dải thứ 4)
                    v_bot = (v_min - w_rim_uv) - (v_val - v_min)
                    bot_l[uv_layer].uv = u_axis * u_val + v_axis * v_bot

                elif props.sep_layout == 'FLAT':
                    # Trải phẳng tách rời bên dưới Mặt gốc (nối giữa Cạnh bên 1 và Cạnh bên 2)
                    v_top_strip = v_min - gap_uv - w_rim_uv
                    v_bot = v_top_strip - (v_val - v_min)
                    bot_l[uv_layer].uv = u_axis * u_val + v_axis * v_bot

                else:  # 'STACK' (Xếp chồng cùng hướng UV gốc)
                    v_reflected = (v_min + v_max) - v_val
                    bot_l[uv_layer].uv = u_axis * u_val + v_axis * v_reflected

            bottom_faces.append(bot_f)

    # 5. Tạo các mặt Độ dày (Side Rim) và 2 đầu Cap
    side_rim_faces = []
    end_cap_faces = []
    lower_side_bot_uv_map = {}

    for chain in chains:
        cap_idx = 0
        for seg in chain:
            if seg["is_cap"] and not props.use_caps:
                continue

            v_top_1 = seg["v_start"]
            v_top_2 = seg["v_end"]
            v_bot_1 = bot_vert_map[v_top_1]
            v_bot_2 = bot_vert_map[v_top_2]

            rim_f = bm.faces.new((v_top_1, v_bot_1, v_bot_2, v_top_2))
            rim_loops = rim_f.loops
            l_top_1, l_bot_1, l_bot_2, l_top_2 = rim_loops

            if seg["is_cap"]:
                end_cap_faces.append(rim_f)
            else:
                side_rim_faces.append(rim_f)

            u1 = seg["uv_start"].dot(u_axis)
            u2 = seg["uv_end"].dot(u_axis)
            v_mid = 0.5 * (seg["uv_start"] + seg["uv_end"]).dot(v_axis)

            # --- XỬ LÝ 2 ĐẦU NHỎ (CAP) ---
            if seg["is_cap"]:
                cap_w = w_base_uv if (props.equal_uv_width or props.match_base_width) else l_base_uv * (abs(actual_thickness) / max(avg_length_3d, 1e-6))

                if props.uv_mode == 'STITCH' and props.stitch_caps:
                    unfold_segment_from_base_uv(seg, rim_loops, uv_layer, cap_w)
                elif props.uv_mode == 'SEPARATE' and props.sep_layout == 'FLAT':
                    # Trải phẳng 2 đầu Cap nằm gọn bên phải dải độ dày
                    c_u0 = u_max + gap_uv + cap_idx * (cap_w + gap_uv * 0.5)
                    c_u1 = c_u0 + cap_w
                    c_v0 = v_min - gap_uv - w_rim_uv
                    c_v1 = v_min - gap_uv
                    set_oriented_quad_uv(rim_loops, uv_layer, u_axis, v_axis, c_u0, c_u1, c_v0, c_v1)
                    cap_idx += 1
                else:
                    # Xếp chồng gọn gàng cùng hướng
                    set_oriented_quad_uv(rim_loops, uv_layer, u_axis, v_axis, u_min, u_min + cap_w, v_min, v_min + w_rim_uv)
                continue

            # --- KIỂU 2: UV RIM STITCH VÀO MẶT GỐC (DÙNG CHO TRIM VUÔNG) ---
            if props.uv_mode == 'STITCH':
                out_v = v_axis * w_rim_uv if v_mid >= v_center_uv else -v_axis * w_rim_uv

                l_top_1[uv_layer].uv = seg["uv_start"].copy()
                l_top_2[uv_layer].uv = seg["uv_end"].copy()
                l_bot_1[uv_layer].uv = seg["uv_start"] + out_v
                l_bot_2[uv_layer].uv = seg["uv_end"] + out_v

                if calc_signed_uv_area([rim_f], uv_layer) < 0.0:
                    l_bot_1[uv_layer].uv = seg["uv_start"] - out_v
                    l_bot_2[uv_layer].uv = seg["uv_end"] - out_v

                if v_mid < v_center_uv:
                    lower_side_bot_uv_map[v_bot_1] = l_bot_1[uv_layer].uv.copy()
                    lower_side_bot_uv_map[v_bot_2] = l_bot_2[uv_layer].uv.copy()

            # --- KIỂU 1: UV RIM TÁCH RỜI (TRẢI PHẲNG HOẶC XẾP CHỒNG) ---
            else:
                if props.sep_layout == 'FLAT':
                    # Trải phẳng toàn bộ phần độ dày thành dải riêng bên dưới Mặt gốc
                    s1_top = v_min - gap_uv
                    s1_bot = s1_top - w_rim_uv
                    if v_mid >= v_center_uv:
                        # Cạnh bên 1
                        set_oriented_quad_uv(rim_loops, uv_layer, u_axis, v_axis, u1, u2, s1_bot, s1_top)
                    else:
                        # Cạnh bên 2 (nằm dưới Mặt đáy nếu có Mặt đáy, hoặc sát dưới Cạnh 1)
                        offset_bot = w_base_uv if props.use_bottom else 0.0
                        s2_top = s1_bot - offset_bot
                        s2_bot = s2_top - w_rim_uv
                        set_oriented_quad_uv(rim_loops, uv_layer, u_axis, v_axis, u1, u2, s2_bot, s2_top)
                else:
                    # Xếp chồng khít cùng hướng với UV gốc
                    set_oriented_quad_uv(rim_loops, uv_layer, u_axis, v_axis, u1, u2, v_min, v_min + w_rim_uv)

    # Hàn khít tuyệt đối các đỉnh UV giữa Cạnh bên 2 và Mặt đáy khi ở chế độ STITCH
    if props.use_bottom and props.uv_mode == 'STITCH' and lower_side_bot_uv_map:
        for bot_f in bottom_faces:
            for l in bot_f.loops:
                if l.vert in lower_side_bot_uv_map:
                    l[uv_layer].uv = lower_side_bot_uv_map[l.vert].copy()

    # Nếu kéo độ dày âm làm ngược pháp tuyến 3D, đảo chiều 3D mà giữ nguyên toạ độ UV trên đỉnh
    all_solid_faces = top_faces + bottom_faces + side_rim_faces + end_cap_faces
    if flip_winding:
        for f in all_solid_faces:
            uv_backup = {l.vert: l[uv_layer].uv.copy() for l in f.loops}
            f.normal_flip()
            for l in f.loops:
                l[uv_layer].uv = uv_backup[l.vert]

    # Chọn toàn bộ mặt vừa tạo để thấy ngay toàn bộ UV trong UV Editor
    for f in bm.faces:
        f.select = False
    for f in all_solid_faces:
        f.select = True

    bm.normal_update()


# =====================================================================
# HỆ THỐNG CẬP NHẬT TRỰC TIẾP (LIVE PREVIEW NHƯ MODIFIER)
# =====================================================================

def save_backup_mesh(obj):
    """Lưu lưới gốc của tấm Plane trước khi tạo độ dày để kéo thanh trượt realtime."""
    old_bak_name = obj.get(BACKUP_KEY, "")
    if old_bak_name and old_bak_name in bpy.data.meshes:
        bpy.data.meshes.remove(bpy.data.meshes[old_bak_name])

    bak_me = bpy.data.meshes.new(f"__uv_sol_bak_{obj.name}__")
    if obj.mode == 'EDIT':
        bm = bmesh.from_edit_mesh(obj.data)
        # Nếu chưa chọn mặt nào thì mặc định chọn hết
        if not any(f.select for f in bm.faces):
            for f in bm.faces:
                f.select = True
        bm.to_mesh(bak_me)
    else:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        for f in bm.faces:
            f.select = True
        bm.to_mesh(bak_me)
        bm.free()

    obj[BACKUP_KEY] = bak_me.name
    return bak_me


def apply_live_update(obj):
    """Cập nhật lại khối 3D và UV ngay lập tức khi kéo thanh trượt."""
    if not obj or obj.type != 'MESH':
        return

    props = obj.uv_sol_props
    bak_name = obj.get(BACKUP_KEY, "")
    bak_me = bpy.data.meshes.get(bak_name) if bak_name else None

    if not bak_me:
        # Tự động tạo bản lưu gốc ngay khi người dùng bắt đầu kéo thanh trượt
        bak_me = save_backup_mesh(obj)
        props["is_live"] = True

    work_bm = bmesh.new()
    work_bm.from_mesh(bak_me)

    build_solidify_bmesh(work_bm, props)

    if obj.mode == 'EDIT':
        tmp_me = bpy.data.meshes.get(TEMP_MESH_NAME)
        if not tmp_me:
            tmp_me = bpy.data.meshes.new(TEMP_MESH_NAME)
        work_bm.to_mesh(tmp_me)

        edit_bm = bmesh.from_edit_mesh(obj.data)
        edit_bm.clear()
        edit_bm.from_mesh(tmp_me)
        edit_bm.normal_update()
        bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
    else:
        work_bm.to_mesh(obj.data)
        obj.data.update()

    work_bm.free()


def on_prop_update(self, context):
    obj = context.active_object
    if obj and obj.type == 'MESH':
        apply_live_update(obj)


# =====================================================================
# OPERATORS & GIAO DIỆN GỌN NHẸ
# =====================================================================

class MESH_OT_uv_solidify_start(bpy.types.Operator):
    """Tạo độ dày cho tấm Plane và bật chế độ kéo thanh trượt trực tiếp"""
    bl_idname = "mesh.uv_solidify_start"
    bl_label = "Tạo Độ Dày (Live)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != 'MESH':
            self.report({'WARNING'}, "Hãy chọn một đối tượng Mesh!")
            return {'CANCELLED'}

        save_backup_mesh(obj)
        obj.uv_sol_props["is_live"] = True
        apply_live_update(obj)
        return {'FINISHED'}


class MESH_OT_uv_solidify_apply(bpy.types.Operator):
    """Hoàn tất và giữ lại độ dày hiện tại (giống Apply Modifier)"""
    bl_idname = "mesh.uv_solidify_apply"
    bl_label = "Áp dụng (Apply)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != 'MESH':
            return {'CANCELLED'}

        bak_name = obj.get(BACKUP_KEY, "")
        if bak_name and bak_name in bpy.data.meshes:
            bpy.data.meshes.remove(bpy.data.meshes[bak_name])
        if BACKUP_KEY in obj:
            del obj[BACKUP_KEY]

        obj.uv_sol_props["is_live"] = False
        return {'FINISHED'}


class MESH_OT_uv_solidify_reset(bpy.types.Operator):
    """Huỷ bỏ độ dày, khôi phục lại tấm Plane gốc ban đầu"""
    bl_idname = "mesh.uv_solidify_reset"
    bl_label = "Huỷ (Reset)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != 'MESH':
            return {'CANCELLED'}

        bak_name = obj.get(BACKUP_KEY, "")
        bak_me = bpy.data.meshes.get(bak_name) if bak_name else None

        if bak_me:
            if obj.mode == 'EDIT':
                edit_bm = bmesh.from_edit_mesh(obj.data)
                edit_bm.clear()
                edit_bm.from_mesh(bak_me)
                edit_bm.normal_update()
                bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=True)
            else:
                bm = bmesh.new()
                bm.from_mesh(bak_me)
                bm.to_mesh(obj.data)
                bm.free()
                obj.data.update()

            bpy.data.meshes.remove(bak_me)

        if BACKUP_KEY in obj:
            del obj[BACKUP_KEY]

        obj.uv_sol_props["is_live"] = False
        return {'FINISHED'}


class UV_SOLIDIFY_ObjectProps(bpy.types.PropertyGroup):
    is_live: BoolProperty(name="Đang chỉnh Live", default=False)

    uv_mode: EnumProperty(
        name="Kiểu UV",
        items=[
            ('SEPARATE', "1. Rim Tách rời", "Giữ nguyên UV gốc, phần độ dày tách rời và trải phẳng"),
            ('STITCH', "2. Rim Stitch (Trim)", "Giữ nguyên UV gốc, stitch độ dày dính liền vào mặt gốc"),
        ],
        default='STITCH',
        update=on_prop_update,
    )

    thickness: FloatProperty(
        name="Độ dày",
        description="Kéo để chỉnh độ dày trực tiếp trên màn hình 3D",
        default=0.2,
        min=-50.0,
        max=50.0,
        soft_min=-2.0,
        soft_max=2.0,
        step=1,
        precision=3,
        update=on_prop_update,
    )

    offset: FloatProperty(
        name="Độ lệch",
        description="-1: Đẩy xuống dưới | 0: Căn giữa | 1: Đẩy lên trên",
        default=-1.0,
        min=-1.0,
        max=1.0,
        subtype='FACTOR',
        update=on_prop_update,
    )

    match_base_width: BoolProperty(
        name="Độ dày = Rộng mặt gốc",
        description="Tự động cho độ dày khối bằng đúng bề rộng tấm Plane (tạo Trim vuông)",
        default=False,
        update=on_prop_update,
    )

    even_thickness: BoolProperty(
        name="Đều góc",
        description="Giữ độ dày đồng đều tại các góc",
        default=True,
        update=on_prop_update,
    )

    use_caps: BoolProperty(
        name="Đóng 2 đầu Cap",
        description="Đóng nắp 2 mặt đầu nhỏ của tấm Plane",
        default=True,
        update=on_prop_update,
    )

    use_bottom: BoolProperty(
        name="Mặt đáy",
        description="Tạo mặt đáy đối diện với mặt gốc",
        default=True,
        update=on_prop_update,
    )

    equal_uv_width: BoolProperty(
        name="UV độ dày = Mặt gốc",
        description="Cho độ rộng UV của các mặt độ dày bằng với độ rộng UV mặt gốc",
        default=True,
        update=on_prop_update,
    )

    sep_layout: EnumProperty(
        name="Bố cục tách",
        items=[
            ('FLAT', "Trải phẳng riêng", "Trải phẳng độ dày thành dải nằm tách biệt bên dưới UV gốc"),
            ('STACK', "Xếp chồng", "Trải phẳng và xếp chồng lên nhau cùng hướng với UV gốc"),
        ],
        default='FLAT',
        update=on_prop_update,
    )

    stitch_caps: BoolProperty(
        name="Stitch luôn 2 đầu Cap",
        description="Hàn dính cả 2 mặt đầu nhỏ vào 2 đầu của UV mặt gốc",
        default=False,
        update=on_prop_update,
    )


class VIEW3D_PT_uv_solidify_pro(bpy.types.Panel):
    bl_label = "UV Solidify"
    bl_idname = "VIEW3D_PT_uv_solidify_pro"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "UV Solidify"

    def draw(self, context):
        layout = self.layout
        obj = context.active_object

        if not obj or obj.type != 'MESH':
            layout.label(text="Hãy chọn một đối tượng Mesh", icon='INFO')
            return

        props = obj.uv_sol_props
        is_live = props.is_live and (obj.get(BACKUP_KEY, "") in bpy.data.meshes)

        # Nút Bắt đầu hoặc Áp dụng / Huỷ
        if not is_live:
            col_btn = layout.column()
            col_btn.scale_y = 1.3
            col_btn.operator("mesh.uv_solidify_start", text="Tạo Độ Dày (Bật Kéo Live)", icon='MOD_SOLIDIFY')
        else:
            row_act = layout.row(align=True)
            row_act.scale_y = 1.25
            row_act.operator("mesh.uv_solidify_apply", text="Áp dụng (Apply)", icon='CHECKMARK')
            row_act.operator("mesh.uv_solidify_reset", text="Huỷ", icon='LOOP_BACK')

        # 1. Chọn nhanh 2 kiểu UV
        box = layout.box()
        box.label(text="Kiểu UV (Giữ nguyên UV gốc):", icon='UV')
        row_mode = box.row(align=True)
        row_mode.prop(props, "uv_mode", expand=True)

        if props.uv_mode == 'SEPARATE':
            row_sep = box.row(align=True)
            row_sep.prop(props, "sep_layout", expand=True)
        else:
            if props.use_caps:
                box.prop(props, "stitch_caps")

        box.prop(props, "equal_uv_width")

        # 2. Thanh kéo Độ dày trực quan giống Solidify Modifier
        box = layout.box()
        box.label(text="Thông số Độ dày (Kéo trực tiếp):", icon='MOD_SOLIDIFY')

        col = box.column(align=True)
        row_t = col.row(align=True)
        row_t.enabled = not props.match_base_width
        row_t.prop(props, "thickness", slider=True)
        col.prop(props, "offset", slider=True)

        row_opt1 = box.row(align=True)
        row_opt1.prop(props, "match_base_width", toggle=True)
        row_opt1.prop(props, "even_thickness", toggle=True)

        row_opt2 = box.row(align=True)
        row_opt2.prop(props, "use_caps", toggle=True)
        row_opt2.prop(props, "use_bottom", toggle=True)


classes = (
    UV_SOLIDIFY_ObjectProps,
    MESH_OT_uv_solidify_start,
    MESH_OT_uv_solidify_apply,
    MESH_OT_uv_solidify_reset,
    VIEW3D_PT_uv_solidify_pro,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Object.uv_sol_props = PointerProperty(type=UV_SOLIDIFY_ObjectProps)


def unregister():
    if TEMP_MESH_NAME in bpy.data.meshes:
        bpy.data.meshes.remove(bpy.data.meshes[TEMP_MESH_NAME])
    del bpy.types.Object.uv_sol_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()