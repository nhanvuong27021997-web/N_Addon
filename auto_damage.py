bl_info = {
    "name": "Stylized Rock Edge Damage + Auto UV",
    "author": "Custom Blender Addon",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > Stylized Damage",
    "description": "Tạo vết mẻ đá Stylized trên cạnh Sharp kèm điều chỉnh Mật độ, Kích thước, Độ chi tiết và Tự động trải UV",
    "category": "Mesh",
}

import bpy
import bmesh
import math
import random
from collections import deque
from mathutils import Vector, Matrix
from bpy.props import (
    FloatProperty,
    IntProperty,
    BoolProperty,
    EnumProperty,
)


# =====================================================================
# CÁC HÀM TIỆN ÍCH & TÍNH TOÁN HÌNH HỌC
# =====================================================================

def get_valid_boolean_solver(preferred='EXACT'):
    """Lấy tên Boolean Solver hợp lệ cho mọi phiên bản Blender (3.x / 4.0 / 4.5+)."""
    try:
        items = list(
            bpy.ops.mesh.intersect_boolean.get_rna_type()
            .properties['solver'].enum_items.keys()
        )
        if preferred in items:
            return preferred
        if preferred == 'FAST' and 'FLOAT' in items:
            return 'FLOAT'
        if 'EXACT' in items:
            return 'EXACT'
        if 'FLOAT' in items:
            return 'FLOAT'
        if 'FAST' in items:
            return 'FAST'
        return items[0]
    except Exception:
        return 'EXACT'


def compute_mesh_texel_scale(bm, uv_layer):
    """Tính tỉ lệ UV / 3D hiện có của mô hình để UV vết mẻ khớp Texel Density."""
    sum_uv = 0.0
    sum_3d = 0.0
    for f in bm.faces:
        if f.hide:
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


def is_edge_convex(e):
    """Kiểm tra xem cạnh có phải là cạnh lồi (Convex Edge) hay không."""
    if len(e.link_faces) != 2:
        return False
    f1, f2 = e.link_faces[0], e.link_faces[1]
    c1 = f1.calc_center_median()
    c2 = f2.calc_center_median()
    diff_c = c2 - c1
    diff_n = f1.normal - f2.normal
    return diff_n.dot(diff_c) < -1e-6


def collect_target_edges(bm, target_mode, angle_threshold_deg, only_convex):
    """Lọc danh sách các cạnh sẽ được tạo vết mẻ."""
    angle_rad = math.radians(angle_threshold_deg)
    target_edges = []

    for e in bm.edges:
        if e.hide or len(e.link_faces) != 2:
            continue

        if target_mode == 'SELECTED' and not e.select:
            continue
        elif target_mode == 'MARKED_SHARP' and e.smooth:
            continue
        elif target_mode == 'AUTO_ANGLE':
            f1, f2 = e.link_faces[0], e.link_faces[1]
            if f1.normal.length == 0 or f2.normal.length == 0:
                continue
            if f1.normal.angle(f2.normal) < angle_rad:
                continue

        if only_convex and not is_edge_convex(e):
            continue

        target_edges.append(e)

    return target_edges


def create_stylized_rock_cutter(
    bm, center, tangent, binormal, edge_normal,
    radius_len, radius_wid, radius_dep,
    detail_level, rng, tag_layer, chip_id
):
    """
    Tạo một khối đa diện vát phẳng (Stylized Rock Cutter) trực tiếp trong BMesh.
    - detail_level (1 -> 4) quyết định số lượng mặt cắt vát (facets).
    """
    # Cấu hình lưới mặt cắt theo mức độ chi tiết (Stylized low/mid facets)
    detail_configs = {
        1: (4, 1),   # Rất tối giản, vát 2-3 mặt phẳng sắc nét
        2: (6, 2),   # Chuẩn Stylized Rock thông dụng
        3: (8, 3),   # Nhiều diện vát nhỏ hơn
        4: (10, 4),  # Chi tiết cao, gồ ghề
    }
    n_sides, n_rings = detail_configs.get(detail_level, (6, 2))

    # Xoay nhẹ ngẫu nhiên hệ trục để vết mẻ không bị đối xứng cứng nhắc
    yaw = rng.uniform(-0.32, 0.32)
    pitch = rng.uniform(-0.22, 0.22)
    roll = rng.uniform(-0.35, 0.35)

    rot_local = Matrix.Rotation(yaw, 3, edge_normal) @ Matrix.Rotation(pitch, 3, binormal) @ Matrix.Rotation(roll, 3, tangent)
    ax_t = (rot_local @ tangent).normalized()
    ax_b = (rot_local @ binormal).normalized()
    ax_n = (rot_local @ edge_normal).normalized()

    # Đẩy tâm khối cắt nhô nhẹ ra ngoài cạnh để phần đáy ăn vào cạnh đúng độ sâu radius_dep
    cutter_origin = center + edge_normal * (radius_dep * 0.32)

    def local_to_world(x, y, z):
        return cutter_origin + (ax_t * x) + (ax_b * y) + (ax_n * z)

    # Tạo 2 đỉnh đầu mút dọc theo chiều cạnh (Tapered Crystal Tips)
    tip_neg = bm.verts.new(local_to_world(
        -radius_len * rng.uniform(0.9, 1.15),
        rng.uniform(-0.15, 0.15) * radius_wid,
        rng.uniform(-0.15, 0.15) * radius_dep
    ))
    tip_pos = bm.verts.new(local_to_world(
        radius_len * rng.uniform(0.9, 1.15),
        rng.uniform(-0.15, 0.15) * radius_wid,
        rng.uniform(-0.15, 0.15) * radius_dep
    ))

    rings_verts = []
    for r_idx in range(n_rings):
        # t chạy từ -1 đến +1 dọc theo chiều dài vết mẻ
        frac = (r_idx + 1) / (n_rings + 1)
        t_pos = (frac * 2.0 - 1.0) * radius_len

        # Bán kính phình to ở giữa và thu nhỏ về 2 đầu như vết búa đục
        profile = math.sin(frac * math.pi) ** 0.75
        ring = []
        angle_offset = (r_idx % 2) * (math.pi / n_sides)

        for s_idx in range(n_sides):
            theta = (2.0 * math.pi * s_idx / n_sides) + angle_offset + rng.uniform(-0.18, 0.18)
            rad_scale = profile * rng.uniform(0.78, 1.22)

            lx = t_pos + rng.uniform(-0.12, 0.12) * (radius_len / max(1, n_rings))
            ly = math.cos(theta) * radius_wid * rad_scale
            lz = math.sin(theta) * radius_dep * rad_scale

            # Làm phẳng nhẹ các mặt cắt hướng vào trong đá (lz < 0) để tạo diện vát Stylized đẹp mắt
            if lz < 0.0:
                lz *= rng.uniform(0.85, 1.15)

            v = bm.verts.new(local_to_world(lx, ly, lz))
            ring.append(v)
        rings_verts.append(ring)

    created_faces = []

    # Nối nắp đầu âm (tip_neg -> ring 0)
    first_ring = rings_verts[0]
    for s_idx in range(n_sides):
        v1 = first_ring[s_idx]
        v2 = first_ring[(s_idx + 1) % n_sides]
        try:
            f = bm.faces.new((tip_neg, v2, v1))
            f[tag_layer] = chip_id
            created_faces.append(f)
        except ValueError:
            pass

    # Nối các vòng giữa thành các mặt vát phẳng
    for r_idx in range(n_rings - 1):
        r_curr = rings_verts[r_idx]
        r_next = rings_verts[r_idx + 1]
        for s_idx in range(n_sides):
            s_next = (s_idx + 1) % n_sides
            v_a = r_curr[s_idx]
            v_b = r_curr[s_next]
            v_c = r_next[s_next]
            v_d = r_next[s_idx]
            try:
                # Chia thành mặt phẳng tam giác/tứ giác tùy theo độ lệch để giữ mặt cắt phẳng
                if detail_level >= 3 and (s_idx + r_idx) % 2 == 0:
                    f1 = bm.faces.new((v_a, v_b, v_c))
                    f2 = bm.faces.new((v_a, v_c, v_d))
                    f1[tag_layer] = chip_id
                    f2[tag_layer] = chip_id
                    created_faces.extend((f1, f2))
                else:
                    f = bm.faces.new((v_a, v_b, v_c, v_d))
                    f[tag_layer] = chip_id
                    created_faces.append(f)
            except ValueError:
                pass

    # Nối nắp đầu dương (ring cuối -> tip_pos)
    last_ring = rings_verts[-1]
    for s_idx in range(n_sides):
        v1 = last_ring[s_idx]
        v2 = last_ring[(s_idx + 1) % n_sides]
        try:
            f = bm.faces.new((tip_pos, v1, v2))
            f[tag_layer] = chip_id
            created_faces.append(f)
        except ValueError:
            pass

    bmesh.ops.recalc_face_normals(bm, faces=created_faces)
    return created_faces


# =====================================================================
# HỆ THỐNG TỰ ĐỘNG TRẢI UV CHO CÁC VẾT DAMAGE
# =====================================================================

def unwrap_damage_faces_auto(bm, uv_layer, damage_faces, chip_meta, uv_mode, uv_scale):
    """
    Trải phẳng UV cho toàn bộ các mặt vết mẻ mới sinh ra:
    - Đánh dấu UV Seam bao quanh từng hốc vết mẻ.
    - Trải phẳng không biến dạng theo hướng mặt cắt của từng vết mẻ với đúng tỉ lệ Texel Density.
    - Xếp gọn thành dải không chồng chéo hoặc giữ gần cạnh gốc.
    """
    if not damage_faces:
        return

    dmg_set = set(damage_faces)

    # 1. Đánh dấu UV Seam ở tất cả các cạnh biên giữa vết mẻ và mặt gốc
    for f in damage_faces:
        for e in f.edges:
            linked_dmg = [lf for lf in e.link_faces if lf in dmg_set]
            if len(linked_dmg) == 1:
                e.seam = True

    # 2. Tách các mặt damage thành từng cụm hốc mẻ liên thông (Islands)
    visited = set()
    islands = []
    for f in damage_faces:
        if f in visited:
            continue
        comp = []
        queue = deque([f])
        visited.add(f)
        while queue:
            curr = queue.popleft()
            comp.append(curr)
            for e in curr.edges:
                for nbr in e.link_faces:
                    if nbr in dmg_set and nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)
        islands.append(comp)

    # 3. Nếu người dùng chọn chế độ Native LSCM Unwrap + Pack
    if uv_mode == 'LSCM_PACK':
        # Lưu trạng thái pin gốc và khóa tạm toàn bộ mặt cũ để chỉ Unwrap các vết mẻ
        orig_pins = {l: l[uv_layer].pin_uv for f in bm.faces for l in f.loops}
        orig_sel = {f: f.select for f in bm.faces}

        for f in bm.faces:
            is_dmg = f in dmg_set
            f.select = is_dmg
            for l in f.loops:
                l[uv_layer].pin_uv = not is_dmg

        try:
            bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.004)
        except Exception:
            pass

        for l, p_state in orig_pins.items():
            l[uv_layer].pin_uv = p_state
        for f, s_state in orig_sel.items():
            f.select = s_state

    # 4. Chiếu phẳng từng hốc mẻ (Planar Pocket Projection) đúng Texel Density 1:1
    cursor_u = 0.02
    cursor_v = 1.04  # Đặt trên dải riêng phía trên khung UV [0, 1] để không đè lên UV cũ
    row_max_h = 0.0
    margin = 0.012

    for comp in islands:
        # Tính pháp tuyến trung bình của hốc mẻ
        avg_norm = Vector((0.0, 0.0, 0.0))
        center_3d = Vector((0.0, 0.0, 0.0))
        total_area = 0.0

        for f in comp:
            area = max(1e-6, f.calc_area())
            avg_norm += f.normal * area
            center_3d += f.calc_center_median() * area
            total_area += area

        center_3d /= total_area
        if avg_norm.length < 1e-6:
            avg_norm = comp[0].normal.copy()
        avg_norm.normalize()

        # Lấy vector tiếp tuyến của cạnh gốc nếu có để dải UV nằm ngang đẹp mắt
        c_id = comp[0].index
        ref_tangent = Vector((0.0, 0.0, 1.0)) if abs(avg_norm.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        ref_uv = Vector((0.5, 0.5))

        for f in comp:
            meta = chip_meta.get(f)
            if meta is not None:
                ref_tangent = meta['tangent']
                ref_uv = meta['ref_uv']
                break

        u_axis = (ref_tangent - avg_norm * ref_tangent.dot(avg_norm))
        if u_axis.length < 1e-6:
            fallback = Vector((0.0, 0.0, 1.0)) if abs(avg_norm.z) < 0.9 else Vector((1.0, 0.0, 0.0))
            u_axis = fallback.cross(avg_norm)
        u_axis.normalize()
        v_axis = avg_norm.cross(u_axis).normalized()

        if uv_mode != 'LSCM_PACK':
            # Tính tọa độ UV cục bộ theo đúng tỉ lệ Texel Density
            min_u, max_u = 1e30, -1e30
            min_v, max_v = 1e30, -1e30
            local_uvs = []

            for f in comp:
                for l in f.loops:
                    rel = l.vert.co - center_3d
                    lu = rel.dot(u_axis) * uv_scale
                    lv = rel.dot(v_axis) * uv_scale
                    local_uvs.append((l, lu, lv))
                    if lu < min_u:
                        min_u = lu
                    if lu > max_u:
                        max_u = lu
                    if lv < min_v:
                        min_v = lv
                    if lv > max_v:
                        max_v = lv

            w = max(1e-5, max_u - min_u)
            h = max(1e-5, max_v - min_v)

            if uv_mode == 'NEAR_EDGE':
                # Đặt ngay tại vị trí UV của cạnh gốc
                mid_u = (min_u + max_u) * 0.5
                mid_v = (min_v + max_v) * 0.5
                for l, lu, lv in local_uvs:
                    l[uv_layer].uv.x = ref_uv.x + (lu - mid_u)
                    l[uv_layer].uv.y = ref_uv.y + (lv - mid_v)
            else:
                # Xếp gọn thành các hàng thẳng tắp không chồng chéo (STRIP_ROW)
                if cursor_u + w > 0.98 and cursor_u > 0.03:
                    cursor_u = 0.02
                    cursor_v += row_max_h + margin
                    row_max_h = 0.0

                for l, lu, lv in local_uvs:
                    l[uv_layer].uv.x = cursor_u + (lu - min_u)
                    l[uv_layer].uv.y = cursor_v + (lv - min_v)

                cursor_u += w + margin
                if h > row_max_h:
                    row_max_h = h


# =====================================================================
# OPERATOR CHÍNH: TẠO STYLIZED EDGE DAMAGE
# =====================================================================

class MESH_OT_generate_stylized_damage(bpy.types.Operator):
    """Tạo các vết mẻ đá Stylized trên cạnh Sharp và tự động trải phẳng UV"""
    bl_idname = "mesh.generate_stylized_edge_damage"
    bl_label = "Generate Stylized Edge Damage"
    bl_options = {'REGISTER', 'UNDO'}

    target_mode: EnumProperty(
        name="Target Edges",
        description="Chọn nguồn cạnh để tạo vết mẻ",
        items=[
            ('AUTO_ANGLE', "Auto Sharp Angle (Tự dò góc)", "Tự động tạo vết mẻ trên các cạnh lồi có góc lớn hơn ngưỡng"),
            ('MARKED_SHARP', "Marked Sharp (Cạnh Sharp)", "Chỉ tạo trên các cạnh đã đánh dấu Mark Sharp"),
            ('SELECTED', "Selected Edges (Cạnh đang chọn)", "Chỉ tạo trên các cạnh bạn đang chọn")
        ],
        default='AUTO_ANGLE'
    )
    angle_threshold: FloatProperty(
        name="Sharp Angle",
        description="Ngưỡng góc tối thiểu để coi là cạnh sắc (Độ)",
        default=35.0,
        min=5.0,
        max=175.0
    )
    only_convex: BoolProperty(
        name="Only Convex Edges (Chỉ cạnh lồi)",
        description="Chỉ tạo vết mẻ trên các cạnh lồi ra ngoài, bỏ qua khe lõm",
        default=True
    )
    density: FloatProperty(
        name="Mật độ (Density)",
        description="Mật độ xuất hiện vết mẻ dọc theo cạnh",
        default=0.45,
        min=0.05,
        max=1.0,
        subtype='FACTOR'
    )
    corner_probability: FloatProperty(
        name="Tỷ lệ mẻ góc (Corners)",
        description="Xác suất tạo vết vát mẻ tại các đỉnh góc nhọn (nơi >= 3 cạnh gặp nhau)",
        default=0.55,
        min=0.0,
        max=1.0,
        subtype='FACTOR'
    )
    chip_size: FloatProperty(
        name="Độ lớn (Chip Size)",
        description="Kích thước trung bình của vết mẻ (tính theo % kích thước vật thể)",
        default=0.045,
        min=0.002,
        max=0.35,
        step=1,
        precision=3
    )
    size_variation: FloatProperty(
        name="Biến thiên lớn/nhỏ",
        description="Độ chênh lệch ngẫu nhiên giữa vết mẻ to và vết mẻ nhỏ",
        default=0.55,
        min=0.0,
        max=0.95,
        subtype='FACTOR'
    )
    elongation: FloatProperty(
        name="Độ kéo dài (Elongation)",
        description="Độ vát dài của vết mẻ dọc theo chiều cạnh",
        default=2.2,
        min=0.6,
        max=6.0
    )
    detail_level: IntProperty(
        name="Độ chi tiết (Detail Level)",
        description="Mức độ chi tiết của vết mẻ (1 = Vát phẳng tối giản, 2 = Chuẩn Stylized, 3-4 = Nhiều diện vát gồ ghề)",
        default=2,
        min=1,
        max=4
    )
    seed: IntProperty(
        name="Random Seed (Kiểu ngẫu nhiên)",
        description="Đổi số này để thay đổi vị trí và hình dáng ngẫu nhiên của các vết mẻ",
        default=101,
        min=0,
        max=999999
    )
    solver: EnumProperty(
        name="Boolean Solver",
        items=[
            ('EXACT', "Exact (Chuẩn xác)", "Xử lý giao cắt mặt phẳng chuẩn nhất"),
            ('FAST', "Fast / Float (Nhanh)", "Tốc độ nhanh hơn trên lưới nhiều đa giác")
        ],
        default='EXACT'
    )
    auto_uv: BoolProperty(
        name="Tự động tạo UV & Seam",
        description="Tự động cắt UV Seam và trải phẳng UV cho các mặt vết mẻ",
        default=True
    )
    uv_mode: EnumProperty(
        name="Kiểu xếp UV",
        items=[
            ('STRIP_ROW', "Xếp thành hàng riêng (Không đè UV cũ)", "Trải phẳng từng vết mẻ theo đúng Texel Density và xếp thành hàng ngay ngắn phía trên khung UV"),
            ('NEAR_EDGE', "Đặt tại vị trí cạnh gốc", "Đặt UV vết mẻ nằm ngay tại vùng UV của cạnh gốc"),
            ('LSCM_PACK', "Unwrap LSCM (Góc tự nhiên)", "Dùng bộ giải Angle-Based Unwrap của Blender cho các mặt vết mẻ")
        ],
        default='STRIP_ROW'
    )
    mark_sharp_rim: BoolProperty(
        name="Đánh dấu Sharp viền mẻ",
        description="Đánh dấu Sharp Edge và Flat Shade cho các diện vát của vết mẻ để bắt sáng Stylized sắc nét",
        default=True
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def invoke(self, context, event):
        props = getattr(context.scene, "stylized_damage_props", None)
        if props:
            self.target_mode = props.target_mode
            self.angle_threshold = props.angle_threshold
            self.only_convex = props.only_convex
            self.density = props.density
            self.corner_probability = props.corner_probability
            self.chip_size = props.chip_size
            self.size_variation = props.size_variation
            self.elongation = props.elongation
            self.detail_level = props.detail_level
            self.seed = props.seed
            self.solver = props.solver
            self.auto_uv = props.auto_uv
            self.uv_mode = props.uv_mode
            self.mark_sharp_rim = props.mark_sharp_rim
        return self.execute(context)

    def execute(self, context):
        obj = context.active_object
        if obj is None or obj.type != 'MESH':
            return {'CANCELLED'}

        was_object_mode = (context.mode == 'OBJECT')
        if was_object_mode:
            bpy.ops.object.mode_set(mode='EDIT')

        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        if not bm.faces:
            if was_object_mode:
                bpy.ops.object.mode_set(mode='OBJECT')
            return {'CANCELLED'}

        uv_layer = bm.loops.layers.uv.verify()
        uv_scale = compute_mesh_texel_scale(bm, uv_layer)

        # Tính kích thước tổng thể của Object để quy đổi chip_size tự nhiên
        coords = [v.co for v in bm.verts]
        min_v = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
        max_v = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
        bbox_diag = max(0.1, (max_v - min_v).length)
        base_radius = bbox_diag * self.chip_size * 0.5

        # Tìm danh sách cạnh mục tiêu
        target_edges = collect_target_edges(
            bm, self.target_mode, self.angle_threshold, self.only_convex
        )
        if not target_edges:
            # Nếu người dùng để SELECTED nhưng chưa chọn cạnh nào và đang ở Object Mode -> tự chuyển sang AUTO_ANGLE
            if was_object_mode and self.target_mode == 'SELECTED':
                target_edges = collect_target_edges(bm, 'AUTO_ANGLE', self.angle_threshold, self.only_convex)

        if not target_edges:
            self.report({'WARNING'}, "Không tìm thấy cạnh Sharp thỏa điều kiện! Hãy giảm góc Sharp Angle hoặc chọn cạnh.")
            if was_object_mode:
                bpy.ops.object.mode_set(mode='OBJECT')
            return {'CANCELLED'}

        # Tạo layer đánh dấu mặt gốc (0) và mặt của khối cắt (>= 1)
        tag_layer = bm.faces.layers.int.get("stylized_dmg_tag")
        if tag_layer is None:
            tag_layer = bm.faces.layers.int.new("stylized_dmg_tag")

        for f in bm.faces:
            f[tag_layer] = 0

        rng = random.Random(self.seed)
        spawn_specs = []  # list of dict chứa thông tin từng vết mẻ sẽ tạo
        placed_centers = []
        min_spacing = base_radius * (1.85 - 1.15 * self.density)

        # 1. Tạo điểm đặt vết mẻ tại các Đỉnh Góc Nhọn (Corner Chips)
        if self.corner_probability > 0.01:
            target_edge_set = set(target_edges)
            vert_sharp_count = {}
            for e in target_edges:
                for v in e.verts:
                    vert_sharp_count.setdefault(v, []).append(e)

            for v, e_list in vert_sharp_count.items():
                if len(e_list) >= 3 and rng.random() <= (self.corner_probability * self.density * 1.4):
                    if any((v.co - pc).length < min_spacing * 0.8 for pc in placed_centers):
                        continue

                    # Tính pháp tuyến trung bình tại đỉnh góc
                    adj_faces = [f for f in v.link_faces if not f.hide]
                    if not adj_faces:
                        continue
                    v_norm = sum((f.normal for f in adj_faces), Vector((0, 0, 0)))
                    if v_norm.length < 1e-6:
                        continue
                    v_norm.normalize()

                    # Chọn 1 hướng cạnh làm tiếp tuyến
                    e_ref = e_list[rng.randrange(len(e_list))]
                    t_vec = (e_ref.verts[1].co - e_ref.verts[0].co).normalized()
                    t_vec = (t_vec - v_norm * t_vec.dot(v_norm))
                    if t_vec.length < 1e-6:
                        t_vec = Vector((1, 0, 0)) if abs(v_norm.x) < 0.9 else Vector((0, 1, 0))
                    t_vec.normalize()
                    b_vec = t_vec.cross(v_norm).normalized()

                    ref_uv = adj_faces[0].loops[0][uv_layer].uv.copy()
                    for l in v.link_loops:
                        ref_uv = l[uv_layer].uv.copy()
                        break

                    scale_mult = 1.0 + rng.uniform(-self.size_variation, self.size_variation)
                    r_base = max(0.0005, base_radius * scale_mult)

                    spawn_specs.append({
                        'center': v.co.copy(),
                        'tangent': t_vec,
                        'binormal': b_vec,
                        'normal': v_norm,
                        'r_len': r_base * rng.uniform(0.85, 1.35),
                        'r_wid': r_base * rng.uniform(0.85, 1.35),
                        'r_dep': r_base * rng.uniform(0.75, 1.15),
                        'ref_uv': ref_uv
                    })
                    placed_centers.append(v.co.copy())

        # 2. Tạo điểm đặt vết mẻ dọc theo các Cạnh Sắc (Edge Notches & Scrapes)
        for e in target_edges:
            v1, v2 = e.verts[0], e.verts[1]
            edge_vec = v2.co - v1.co
            edge_len = edge_vec.length
            if edge_len < base_radius * 0.45:
                continue

            tangent = edge_vec / edge_len
            f1, f2 = e.link_faces[0], e.link_faces[1]
            edge_normal = (f1.normal + f2.normal)
            if edge_normal.length < 1e-6:
                edge_normal = f1.normal.copy()
            edge_normal.normalize()
            binormal = tangent.cross(edge_normal).normalized()

            # Lấy UV tại 2 đầu cạnh để nội suy vị trí UV gốc
            uv1 = Vector((0.5, 0.5))
            uv2 = Vector((0.5, 0.5))
            for l in e.link_loops:
                if l.vert == v1:
                    uv1 = l[uv_layer].uv.copy()
                    uv2 = l.link_loop_next[uv_layer].uv.copy()
                else:
                    uv2 = l[uv_layer].uv.copy()
                    uv1 = l.link_loop_next[uv_layer].uv.copy()
                break

            # Số lượng vị trí lấy mẫu dọc theo cạnh
            step_len = max(base_radius * 0.9, edge_len / 25.0)
            num_slots = max(1, int(edge_len / step_len))

            for s_idx in range(num_slots):
                if rng.random() > (self.density * 0.85):
                    continue

                t_param = (s_idx + rng.uniform(0.15, 0.85)) / num_slots
                t_param = max(0.08, min(0.92, t_param))
                pt = v1.co.lerp(v2.co, t_param)

                if any((pt - pc).length < min_spacing for pc in placed_centers):
                    continue

                scale_mult = 1.0 + rng.uniform(-self.size_variation, self.size_variation)
                r_base = max(0.0005, base_radius * scale_mult)
                elong = self.elongation * rng.uniform(0.7, 1.35)

                # Không để chiều dài vết mẻ vượt quá 42% chiều dài cạnh để tránh hỏng góc
                r_len = min(edge_len * 0.42, r_base * elong)
                r_wid = r_base * rng.uniform(0.75, 1.25)
                r_dep = r_base * rng.uniform(0.55, 1.05)

                spawn_specs.append({
                    'center': pt,
                    'tangent': tangent,
                    'binormal': binormal,
                    'normal': edge_normal,
                    'r_len': r_len,
                    'r_wid': r_wid,
                    'r_dep': r_dep,
                    'ref_uv': uv1.lerp(uv2, t_param)
                })
                placed_centers.append(pt)

        # Nếu mật độ thấp làm chưa sinh ra vết mẻ nào, tạo ít nhất 1 vết trên cạnh dài nhất
        if not spawn_specs and target_edges:
            longest_e = max(target_edges, key=lambda ed: ed.calc_length())
            v1, v2 = longest_e.verts[0], longest_e.verts[1]
            tangent = (v2.co - v1.co).normalized()
            f1, f2 = longest_e.link_faces[0], longest_e.link_faces[1]
            edge_normal = (f1.normal + f2.normal).normalized()
            binormal = tangent.cross(edge_normal).normalized()
            spawn_specs.append({
                'center': (v1.co + v2.co) * 0.5,
                'tangent': tangent,
                'binormal': binormal,
                'normal': edge_normal,
                'r_len': base_radius * self.elongation,
                'r_wid': base_radius,
                'r_dep': base_radius * 0.8,
                'ref_uv': Vector((0.5, 0.5))
            })

        # 3. Sinh hình học các khối cắt Stylized Rock Cutters
        all_cutter_faces = []
        chip_id_meta = {}

        for idx, spec in enumerate(spawn_specs, start=1):
            c_faces = create_stylized_rock_cutter(
                bm=bm,
                center=spec['center'],
                tangent=spec['tangent'],
                binormal=spec['binormal'],
                edge_normal=spec['normal'],
                radius_len=spec['r_len'],
                radius_wid=spec['r_wid'],
                radius_dep=spec['r_dep'],
                detail_level=self.detail_level,
                rng=rng,
                tag_layer=tag_layer,
                chip_id=idx
            )
            all_cutter_faces.extend(c_faces)
            chip_id_meta[idx] = {
                'tangent': spec['tangent'],
                'ref_uv': spec['ref_uv']
            }

        # 4. Chọn duy nhất các khối cắt và chạy lệnh Boolean Difference
        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            f.select = False

        for f in all_cutter_faces:
            if f.is_valid:
                f.select = True
                for e in f.edges:
                    e.select = True
                for v in f.verts:
                    v.select = True

        bm.select_flush_mode()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)

        valid_solver = get_valid_boolean_solver(self.solver)
        try:
            bpy.ops.mesh.intersect_boolean(
                operation='DIFFERENCE',
                use_swap=False,
                use_self=False,
                threshold=0.0001,
                solver=valid_solver
            )
        except TypeError:
            bpy.ops.mesh.intersect_boolean(
                operation='DIFFERENCE',
                use_swap=False,
                solver=valid_solver
            )

        # 5. Thu thập các mặt vết mẻ mới sinh ra để làm sạch, đánh dấu Sharp và trải UV
        bm = bmesh.from_edit_mesh(me)
        uv_layer = bm.loops.layers.uv.verify()
        tag_layer = bm.faces.layers.int.get("stylized_dmg_tag")

        damage_faces = []
        face_meta_map = {}

        if tag_layer is not None:
            for f in bm.faces:
                c_id = f[tag_layer]
                if c_id > 0:
                    damage_faces.append(f)
                    if c_id in chip_id_meta:
                        face_meta_map[f] = chip_id_meta[c_id]

            # Hàn nhẹ các đỉnh siêu sát nhau quanh viền vết mẻ để lưới sạch sẽ
            if damage_faces:
                dmg_verts = list({v for f in damage_faces for v in f.verts})
                bmesh.ops.remove_doubles(bm, verts=dmg_verts, dist=base_radius * 0.015)

                # Cập nhật lại danh sách mặt sau khi hàn đỉnh
                damage_faces = [f for f in bm.faces if f.is_valid and f[tag_layer] > 0]
                face_meta_map = {
                    f: chip_id_meta.get(f[tag_layer], {'tangent': Vector((1, 0, 0)), 'ref_uv': Vector((0.5, 0.5))})
                    for f in damage_faces
                }

            # Đánh dấu Flat Shade & Sharp Edge cho viền vết mẻ nếu bật
            if self.mark_sharp_rim and damage_faces:
                dmg_set = set(damage_faces)
                for f in damage_faces:
                    f.smooth = False
                    for e in f.edges:
                        linked_dmg = [lf for lf in e.link_faces if lf in dmg_set]
                        if len(linked_dmg) == 1:
                            e.smooth = False
                        elif len(e.link_faces) == 2:
                            if e.link_faces[0].normal.angle(e.link_faces[1].normal) > math.radians(22.0):
                                e.smooth = False

            # Tự động trải UV và đánh dấu Seam cho toàn bộ vết mẻ
            if self.auto_uv and damage_faces:
                unwrap_damage_faces_auto(
                    bm, uv_layer, damage_faces, face_meta_map, self.uv_mode, uv_scale
                )

            # Chọn sẵn toàn bộ các mặt vết mẻ vừa tạo (để người dùng dễ gán Material hoặc xem UV)
            for v in bm.verts:
                v.select = False
            for e in bm.edges:
                e.select = False
            for f in bm.faces:
                is_dmg = (f in damage_faces)
                f.select = is_dmg
                if is_dmg:
                    for e in f.edges:
                        e.select = True
                    for v in f.verts:
                        v.select = True
                f[tag_layer] = 0

        bm.normal_update()
        bm.select_flush_mode()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)

        if was_object_mode:
            bpy.ops.object.mode_set(mode='OBJECT')

        return {'FINISHED'}


class MESH_OT_reroll_damage_seed(bpy.types.Operator):
    """Đổi kiểu vết mẻ ngẫu nhiên khác (Random Seed +1)"""
    bl_idname = "mesh.reroll_stylized_damage_seed"
    bl_label = "Đổi kiểu ngẫu nhiên (Random Seed)"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        props = context.scene.stylized_damage_props
        props.seed = random.randint(1, 99999)
        bpy.ops.mesh.generate_stylized_edge_damage('INVOKE_DEFAULT')
        return {'FINISHED'}


class MESH_OT_select_sharp_convex_edges(bpy.types.Operator):
    """Chọn nhanh và đánh dấu Sharp các cạnh sắc lồi trên vật thể để xem trước vị trí sẽ tạo Damage"""
    bl_idname = "mesh.select_sharp_convex_preview"
    bl_label = "Chọn & Đánh dấu cạnh Sharp theo góc"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        if context.mode != 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='EDIT')

        context.tool_settings.mesh_select_mode = (False, True, False)
        props = context.scene.stylized_damage_props
        bm = bmesh.from_edit_mesh(obj.data)

        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            f.select = False

        edges = collect_target_edges(bm, 'AUTO_ANGLE', props.angle_threshold, props.only_convex)
        for e in edges:
            e.select = True
            e.smooth = False
            for v in e.verts:
                v.select = True

        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)
        self.report({'INFO'}, f"Đã chọn {len(edges)} cạnh sắc!")
        return {'FINISHED'}


# =====================================================================
# PROPERTIES & GIAO DIỆN SIDEBAR (PHÍM N)
# =====================================================================

class StylizedDamageProperties(bpy.types.PropertyGroup):
    target_mode: EnumProperty(
        name="Cạnh mục tiêu",
        items=[
            ('AUTO_ANGLE', "Tự dò theo góc (Auto Angle)", "Tự động tạo vết mẻ trên các cạnh sắc theo ngưỡng góc"),
            ('MARKED_SHARP', "Cạnh đã Mark Sharp", "Chỉ tạo trên các cạnh đã đánh dấu Sharp màu xanh lơ"),
            ('SELECTED', "Cạnh đang chọn (Selected)", "Chỉ tạo trên các cạnh đang được chọn trong Edit Mode")
        ],
        default='AUTO_ANGLE'
    )
    angle_threshold: FloatProperty(
        name="Góc cạnh sắc (°)",
        default=35.0,
        min=5.0,
        max=175.0
    )
    only_convex: BoolProperty(
        name="Chỉ tạo trên cạnh lồi (Convex)",
        default=True
    )
    density: FloatProperty(
        name="Mật độ (Density)",
        default=0.45,
        min=0.05,
        max=1.0,
        subtype='FACTOR'
    )
    corner_probability: FloatProperty(
        name="Mật độ mẻ góc (Corners)",
        default=0.55,
        min=0.0,
        max=1.0,
        subtype='FACTOR'
    )
    chip_size: FloatProperty(
        name="Độ lớn (Chip Size)",
        default=0.045,
        min=0.002,
        max=0.35,
        step=1,
        precision=3
    )
    size_variation: FloatProperty(
        name="Độ lệch To / Nhỏ",
        default=0.55,
        min=0.0,
        max=0.95,
        subtype='FACTOR'
    )
    elongation: FloatProperty(
        name="Độ vát dài dọc cạnh",
        default=2.2,
        min=0.6,
        max=6.0
    )
    detail_level: IntProperty(
        name="Độ chi tiết (Detail 1-4)",
        default=2,
        min=1,
        max=4
    )
    seed: IntProperty(
        name="Random Seed",
        default=101,
        min=0,
        max=999999
    )
    solver: EnumProperty(
        name="Bộ giải Boolean",
        items=[
            ('EXACT', "Exact (Chuẩn xác)", "Đẹp và chính xác nhất"),
            ('FAST', "Fast / Float (Nhanh)", "Nhanh hơn trên lưới nặng")
        ],
        default='EXACT'
    )
    auto_uv: BoolProperty(
        name="Tự động tạo UV & Seam cho vết mẻ",
        default=True
    )
    uv_mode: EnumProperty(
        name="Kiểu xếp UV",
        items=[
            ('STRIP_ROW', "Xếp thành hàng riêng (Khuyên dùng)", "Xếp gọn các đảo UV vết mẻ thành hàng phía trên khung UV để không đè lên UV cũ"),
            ('NEAR_EDGE', "Đặt tại UV cạnh gốc", "Đặt UV vết mẻ nằm ngay tại vùng UV của cạnh gốc"),
            ('LSCM_PACK', "Unwrap LSCM tự nhiên", "Dùng bộ giải Unwrap của Blender cho các vết mẻ")
        ],
        default='STRIP_ROW'
    )
    mark_sharp_rim: BoolProperty(
        name="Đánh dấu Sharp & Flat Shade vết mẻ",
        default=True
    )


class VIEW3D_PT_stylized_edge_damage(bpy.types.Panel):
    bl_label = "Stylized Rock Damage"
    bl_idname = "VIEW3D_PT_stylized_edge_damage"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Stylized Damage'

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def draw(self, context):
        layout = self.layout
        props = context.scene.stylized_damage_props

        # Nút bấm chính
        col_main = layout.column(align=True)
        col_main.scale_y = 1.45
        col_main.operator(
            "mesh.generate_stylized_edge_damage",
            text="Tạo Stylized Damage + UV",
            icon='MOD_DYNAMICPAINT'
        )
        row_sub = layout.row(align=True)
        row_sub.operator(
            "mesh.reroll_stylized_damage_seed",
            text="Đổi kiểu ngẫu nhiên (Seed)",
            icon='FILE_REFRESH'
        )

        layout.separator()

        # 1. Chọn cạnh mục tiêu
        box_edge = layout.box()
        box_edge.label(text="1. Chọn Cạnh Sharp:", icon='EDGESEL')
        box_edge.prop(props, "target_mode", text="Nguồn")
        if props.target_mode == 'AUTO_ANGLE':
            box_edge.prop(props, "angle_threshold", slider=True)
        box_edge.prop(props, "only_convex")
        box_edge.operator(
            "mesh.select_sharp_convex_preview",
            text="Xem trước / Chọn cạnh Sharp",
            icon='RESTRICT_SELECT_OFF'
        )

        # 2. Điều chỉnh Mật độ, Kích thước & Độ chi tiết
        box_shape = layout.box()
        box_shape.label(text="2. Mật độ, Kích thước & Chi tiết:", icon='SCULPTMODE_HLT')
        box_shape.prop(props, "detail_level", slider=True)
        box_shape.prop(props, "density", slider=True)
        box_shape.prop(props, "corner_probability", slider=True)

        box_shape.separator()
        box_shape.prop(props, "chip_size", slider=True)
        box_shape.prop(props, "size_variation", slider=True)
        box_shape.prop(props, "elongation", slider=True)
        box_shape.prop(props, "seed")

        # 3. Thiết lập UV & Shading
        box_uv = layout.box()
        box_uv.label(text="3. Tự động UV & Shading:", icon='UV')
        box_uv.prop(props, "auto_uv")
        if props.auto_uv:
            box_uv.prop(props, "uv_mode", text="Kiểu UV")
        box_uv.prop(props, "mark_sharp_rim")
        box_uv.prop(props, "solver", text="Boolean")


classes = (
    StylizedDamageProperties,
    MESH_OT_generate_stylized_damage,
    MESH_OT_reroll_damage_seed,
    MESH_OT_select_sharp_convex_edges,
    VIEW3D_PT_stylized_edge_damage,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.stylized_damage_props = bpy.props.PointerProperty(type=StylizedDamageProperties)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.stylized_damage_props


if __name__ == "__main__":
    register()