bl_info = {
    "name": "Procedural Cloth Wrinkle Generator",
    "author": "Custom Blender Addon",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > Cloth Wrinkle",
    "description": "Tạo và điều chỉnh vết nhăn vải trực tiếp trên bề mặt Plane (Độ nhăn, Hướng nhăn, Độ sắc, Độ uốn lượn)",
    "category": "Mesh",
}

import bpy
import bmesh
import math
from mathutils import Vector, noise
from bpy.props import (
    FloatProperty,
    IntProperty,
    BoolProperty,
    EnumProperty,
)


# =====================================================================
# HÀM TOÁN HỌC TÍNH TOÁN NẾP NHĂN VẢI (CLOTH FOLD SOLVER)
# =====================================================================

def shape_cloth_wave(phase, sharpness):
    """
    Biến đổi hàm sóng thông thường thành hình dáng nếp gấp vải:
    - sharpness = 0: Sóng vải mềm mại.
    - sharpness > 0: Đỉnh nếp vải nhô cao và hẹp lại như nếp gấp quần áo/rèm cửa.
    """
    s = math.sin(phase)
    c = math.cos(phase)
    # Chuẩn hóa về [0, 1]
    u = 0.5 * (s + 1.0)
    # Nén đỉnh sóng theo hàm mũ nhưng vẫn giữ đạo hàm mượt
    power = 1.0 + sharpness * 2.8
    height = (u ** power) * 2.0 - 1.0
    # Đạo hàm gần đúng dùng để kéo co rút ngang (Lateral Pinch)
    deriv = c * (u ** max(0.0, power - 1.0))
    return height, deriv


def evaluate_wrinkle_displacement(
    local_pos, bbox_min, bbox_size, center_2d,
     tangent_u, tangent_v, normal,
    props
):
    """Tính toán vector dịch chuyển 3D (Độ cao + Độ co rút ngang) cho 1 đỉnh trên mặt Plane."""
    rel = local_pos - center_2d
    x = rel.dot(tangent_u)
    y = rel.dot(tangent_v)

    max_dim = max(1e-4, max(bbox_size.x, bbox_size.y))
    nx = x / (max_dim * 0.5)
    ny = y / (max_dim * 0.5)

    # 1. Tính hệ số giữ phẳng mép viền (Border Falloff)
    falloff_weight = 1.0
    if props.border_falloff > 1e-4:
        half_w = max(1e-4, bbox_size.x * 0.5)
        half_h = max(1e-4, bbox_size.y * 0.5)
        dist_x = max(0.0, 1.0 - abs(x) / half_w)
        dist_y = max(0.0, 1.0 - abs(y) / half_h)
        edge_factor = min(dist_x, dist_y)
        limit = max(0.02, props.border_falloff)
        if edge_factor < limit:
            t = edge_factor / limit
            falloff_weight = t * t * (3.0 - 2.0 * t)

    # 2. Xoay hệ tọa độ theo góc Hướng nhăn (direction_angle)
    ang_rad = math.radians(props.direction_angle)
    cos_a = math.cos(ang_rad)
    sin_a = math.sin(ang_rad)

    # rx: chạy vuông góc với các đường nhăn; ry: chạy dọc theo chiều dài đường nhăn
    rx = nx * cos_a + ny * sin_a
    ry = -nx * sin_a + ny * cos_a

    # Hướng vector ngang của nếp gấp trong không gian 3D (để kéo co rút vải)
    fold_grad_dir = (tangent_u * cos_a + tangent_v * sin_a).normalized()

    seed_offset = Vector((props.seed * 13.7, props.seed * 29.3, props.seed * 7.1))
    freq = props.frequency * math.pi

    # 3. Nhiễu uốn lượn tự nhiên (Organic Turbulence)
    turb_scale = max(0.2, props.turbulence_scale)
    p_noise = Vector((rx * turb_scale, ry * turb_scale * 0.65, 0.0)) + seed_offset
    warp_1 = noise.noise(p_noise)
    warp_2 = noise.noise(p_noise * 2.1 + Vector((4.2, -3.1, 1.7)))
    warp = (warp_1 * 0.7 + warp_2 * 0.3) * props.turbulence

    # Biến thiên biên độ tự nhiên để các nếp nhăn có chỗ cao chỗ thấp, tự tắt dần
    amp_mod = 0.65 + 0.55 * noise.noise(Vector((rx * 0.8, ry * 0.5, 2.3)) + seed_offset)
    amp_mod = max(0.1, amp_mod)

    total_h = 0.0
    pinch_shift = Vector((0.0, 0.0, 0.0))

    # 4. Tính toán theo từng kiểu nếp nhăn (Pattern Mode)
    mode = props.pattern_mode

    if mode == 'PARALLEL':
        # Nếp nhăn chạy theo hướng đã chọn
        phase_main = (rx + warp * 0.45) * freq
        h1, d1 = shape_cloth_wave(phase_main, props.sharpness)

        # Sóng giao thoa nghiêng nhẹ tạo chỗ chập/tách nếp vải (Y-junctions)
        phase_sub = (rx * 1.65 + ry * 0.45 + warp * 0.7) * freq + 1.3
        h2, d2 = shape_cloth_wave(phase_sub, props.sharpness * 0.7)

        total_h = (h1 * 0.75 + h2 * 0.25) * amp_mod
        pinch_shift = -fold_grad_dir * (d1 * 0.75 + d2 * 0.25)

    elif mode == 'PINCH_CENTER':
        # Nếp nhăn co rút tỏa ra từ điểm kéo (như đệm ghế, nút thắt, chỗ nắm vải)
        r = math.hypot(nx, ny)
        theta = math.atan2(ny, nx) + ang_rad
        radial_decay = math.exp(-r * 1.15) * min(1.0, r * 4.5)

        angular_freq = max(2.0, round(props.frequency * 2.0))
        phase_rad = theta * angular_freq + warp * 2.2 + r * 2.0
        h1, d1 = shape_cloth_wave(phase_rad, props.sharpness)

        total_h = h1 * radial_decay * amp_mod
        # Hướng kéo vuông góc với tia bán kính
        tang_dir = (-tangent_u * math.sin(theta) + tangent_v * math.cos(theta)).normalized()
        pinch_shift = -tang_dir * (d1 * radial_decay)

    elif mode == 'DRAPE':
        # Nếp vải võng chữ U (như rèm treo, khăn phủ, áo choàng)
        sag = (1.0 - min(1.0, rx * rx)) * 0.65
        phase_drape = (rx + warp * 0.35 * (0.4 + 0.6 * abs(ry))) * freq
        h1, d1 = shape_cloth_wave(phase_drape, props.sharpness)

        # Biên độ nếp gấp mạnh hơn ở phần bụng võng
        drape_env = 0.35 + 0.65 * (1.0 - 0.5 * ry)
        total_h = (h1 * drape_env - sag * 0.45) * amp_mod
        pinch_shift = -fold_grad_dir * (d1 * drape_env)

    else:  # 'CRUMPLED' - Nhăn đa hướng tự nhiên (Ga giường, gối, vải vò nhẹ)
        p_crumple = Vector((rx * props.frequency * 0.75, ry * props.frequency * 0.75, 0.0)) + seed_offset
        n_a = noise.noise(p_crumple + Vector((warp, warp, 0.0)))
        n_b = noise.noise(p_crumple * 1.9 + Vector((-warp * 0.8, warp * 1.1, 3.4)))
        # Tạo gờ sắc (Ridged multifractal) cho nếp vải vò
        ridge_a = 1.0 - abs(n_a) * 2.0
        ridge_b = 1.0 - abs(n_b) * 2.0
        if props.sharpness > 0.0:
            ridge_a = math.copysign(abs(ridge_a) ** (1.0 / (1.0 + props.sharpness * 0.8)), ridge_a)
        total_h = (ridge_a * 0.7 + ridge_b * 0.3) * amp_mod

        # Xấp xỉ hướng co rút ngang
        eps = 0.02
        na_dx = 1.0 - abs(noise.noise(p_crumple + Vector((eps, 0.0, 0.0)))) * 2.0
        na_dy = 1.0 - abs(noise.noise(p_crumple + Vector((0.0, eps, 0.0)))) * 2.0
        grad_x = (na_dx - ridge_a) / eps
        grad_y = (na_dy - ridge_a) / eps
        pinch_shift = -(tangent_u * grad_x + tangent_v * grad_y) * 0.12

    # 5. Cộng thêm lớp Nếp nhăn phụ nhỏ li ti (Secondary Micro Wrinkles)
    if props.micro_wrinkles > 1e-4:
        micro_ang = ang_rad + math.radians(32.0)
        mx = nx * math.cos(micro_ang) + ny * math.sin(micro_ang)
        my = -nx * math.sin(micro_ang) + ny * math.cos(micro_ang)
        m_warp = noise.noise(Vector((mx * 3.5, my * 3.5, 5.1)) + seed_offset) * 0.4
        m_phase = (mx + m_warp) * (freq * 2.8)
        mh, _ = shape_cloth_wave(m_phase, props.sharpness * 0.8)
        total_h += mh * props.micro_wrinkles * 0.25 * amp_mod

    # 6. Tổng hợp vector dịch chuyển cuối cùng
    height_scale = max_dim * 0.08 * props.strength * falloff_weight
    pinch_scale = max_dim * 0.025 * props.strength * props.pinch * falloff_weight

    disp = (normal * (total_h * height_scale)) + (pinch_shift * pinch_scale)
    return disp


# =====================================================================
# CƠ CHẾ LƯU TRỮ LƯỚI GỐC & CẬP NHẬT TRỰC TIẾP (LIVE UPDATE)
# =====================================================================

BASE_CO_LAYER = "cloth_wrinkle_base_co"
BASE_NO_LAYER = "cloth_wrinkle_base_no"
BASE_MASK_LAYER = "cloth_wrinkle_mask"


def ensure_and_capture_base(bm, force_recapture=False):
    """Lưu tọa độ gốc của mặt phẳng vào BMesh Layer để kéo thanh trượt không bị cộng dồn."""
    co_layer = bm.verts.layers.float_vector.get(BASE_CO_LAYER)
    no_layer = bm.verts.layers.float_vector.get(BASE_NO_LAYER)
    mask_layer = bm.verts.layers.float.get(BASE_MASK_LAYER)

    need_init = force_recapture or (co_layer is None) or (no_layer is None) or (mask_layer is None)

    if co_layer is None:
        co_layer = bm.verts.layers.float_vector.new(BASE_CO_LAYER)
    if no_layer is None:
        no_layer = bm.verts.layers.float_vector.new(BASE_NO_LAYER)
    if mask_layer is None:
        mask_layer = bm.verts.layers.float.new(BASE_MASK_LAYER)

    if need_init:
        bm.normal_update()
        any_sel = any(v.select for v in bm.verts if not v.hide)
        for v in bm.verts:
            v[co_layer] = v.co.copy()
            v[no_layer] = v.normal.copy() if v.normal.length > 1e-6 else Vector((0.0, 0.0, 1.0))
            v[mask_layer] = 1.0 if (not any_sel or v.select) else 0.0

    return co_layer, no_layer, mask_layer


def apply_wrinkles_to_active_object(context, force_recapture=False):
    """Hàm cập nhật trực tiếp hình dáng nếp nhăn trên Object đang chọn."""
    obj = context.active_object
    if obj is None or obj.type != 'MESH':
        return False

    props = context.scene.cloth_wrinkle_props
    me = obj.data
    is_edit = (context.mode == 'EDIT_MESH')

    if is_edit:
        bm = bmesh.from_edit_mesh(me)
    else:
        bm = bmesh.new()
        bm.from_mesh(me)

    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    if not bm.verts:
        if not is_edit:
            bm.free()
        return False

    co_layer, no_layer, mask_layer = ensure_and_capture_base(bm, force_recapture=force_recapture)

    # Lấy danh sách các đỉnh tham gia tạo nhăn
    active_verts = [v for v in bm.verts if not v.hide and v[mask_layer] > 0.5]
    if not active_verts:
        active_verts = [v for v in bm.verts if not v.hide]

    if not active_verts:
        if not is_edit:
            bm.free()
        return False

    # Tính hệ trục mặt phẳng trung bình (Tangent U, Tangent V, Normal) từ tọa độ gốc
    avg_normal = Vector((0.0, 0.0, 0.0))
    center = Vector((0.0, 0.0, 0.0))
    for v in active_verts:
        avg_normal += v[no_layer]
        center += v[co_layer]

    center /= len(active_verts)
    if avg_normal.length < 1e-6:
        avg_normal = Vector((0.0, 0.0, 1.0))
    else:
        avg_normal.normalize()

    # Dựng trục X, Y cục bộ trên bề mặt tấm Plane
    if abs(avg_normal.z) > 0.9:
        tangent_u = Vector((1.0, 0.0, 0.0))
    else:
        tangent_u = Vector((0.0, 0.0, 1.0)).cross(avg_normal).normalized()
    tangent_v = avg_normal.cross(tangent_u).normalized()

    # Tính kích thước hộp bao 2D trên mặt phẳng
    u_coords = [(v[co_layer] - center).dot(tangent_u) for v in active_verts]
    v_coords = [(v[co_layer] - center).dot(tangent_v) for v in active_verts]
    min_u, max_u = min(u_coords), max(u_coords)
    min_v, max_v = min(v_coords), max(v_coords)

    bbox_min = Vector((min_u, min_v, 0.0))
    bbox_size = Vector((max(1e-4, max_u - min_u), max(1e-4, max_v - min_v), 0.0))

    # Tính toán và gán tọa độ mới cho từng đỉnh
    for v in active_verts:
        base_co = v[co_layer]
        base_no = v[no_layer]
        w_mask = v[mask_layer]

        disp = evaluate_wrinkle_displacement(
            local_pos=base_co,
            bbox_min=bbox_min,
            bbox_size=bbox_size,
            center_2d=center,
            tangent_u=tangent_u,
            tangent_v=tangent_v,
            normal=base_no,
            props=props
        )
        v.co = base_co + (disp * w_mask)

    # Làm mịn nhẹ (Laplacian Relax) nếu người dùng bật Smooth Iterations
    if props.smooth_iterations > 0:
        for _ in range(props.smooth_iterations):
            new_positions = {}
            for v in active_verts:
                nbrs = [e.other_vert(v) for e in v.link_edges]
                if nbrs:
                    avg_nbr = sum((nb.co for nb in nbrs), Vector((0.0, 0.0, 0.0))) / len(nbrs)
                    new_positions[v] = v.co.lerp(avg_nbr, 0.35)
            for v, p_co in new_positions.items():
                v.co = p_co

    # Bật Shade Smooth cho các mặt để nhìn rõ bóng đổ nếp nhăn vải
    if props.auto_smooth_shade:
        for f in bm.faces:
            if not f.hide:
                f.smooth = True

    bm.normal_update()

    if is_edit:
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=False)
    else:
        bm.to_mesh(me)
        bm.free()
        me.update()

    return True


def on_wrinkle_prop_update(self, context):
    """Callback tự động chạy mỗi khi người dùng kéo thanh trượt trong Panel."""
    if getattr(self, "live_update", True):
        apply_wrinkles_to_active_object(context, force_recapture=False)


# =====================================================================
# CÁC OPERATORS ĐIỀU KHIỂN
# =====================================================================

class MESH_OT_generate_cloth_wrinkles(bpy.types.Operator):
    """Tạo hoặc cập nhật vết nhăn vải trên tấm Plane đang chọn"""
    bl_idname = "mesh.generate_cloth_wrinkles"
    bl_label = "Tạo Nếp Nhăn Vải"
    bl_options = {'REGISTER', 'UNDO'}

    recapture_base: BoolProperty(
        name="Cập nhật vùng chọn mới",
        default=False
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def execute(self, context):
        ok = apply_wrinkles_to_active_object(context, force_recapture=self.recapture_base)
        if not ok:
            self.report({'WARNING'}, "Không tìm thấy lưới hợp lệ để tạo nếp nhăn!")
            return {'CANCELLED'}
        return {'FINISHED'}


class MESH_OT_bake_wrinkle_layer(bpy.types.Operator):
    """Khóa (Bake) lớp nhăn hiện tại làm nền để bạn có thể đổi hướng và tạo thêm lớp nhăn thứ 2 đè lên"""
    bl_idname = "mesh.bake_cloth_wrinkle_layer"
    bl_label = "Khóa lớp nhăn này (Thêm lớp mới)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def execute(self, context):
        obj = context.active_object
        me = obj.data
        is_edit = (context.mode == 'EDIT_MESH')

        if is_edit:
            bm = bmesh.from_edit_mesh(me)
        else:
            bm = bmesh.new()
            bm.from_mesh(me)

        ensure_and_capture_base(bm, force_recapture=True)

        if is_edit:
            bmesh.update_edit_mesh(me)
        else:
            bm.to_mesh(me)
            bm.free()
            me.update()

        # Đặt độ sâu về 0 tạm thời để người dùng kéo lớp mới
        props = context.scene.cloth_wrinkle_props
        orig_live = props.live_update
        props.live_update = False
        props.seed += 17
        props.live_update = orig_live

        self.report({'INFO'}, "Đã khóa lớp nhăn hiện tại! Bạn có thể đổi góc và kéo thêm lớp nhăn mới.")
        return {'FINISHED'}


class MESH_OT_reset_cloth_wrinkles(bpy.types.Operator):
    """Khôi phục tấm Plane về lại mặt phẳng gốc ban đầu"""
    bl_idname = "mesh.reset_cloth_wrinkles"
    bl_label = "Reset về mặt phẳng gốc"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def execute(self, context):
        obj = context.active_object
        me = obj.data
        is_edit = (context.mode == 'EDIT_MESH')

        if is_edit:
            bm = bmesh.from_edit_mesh(me)
        else:
            bm = bmesh.new()
            bm.from_mesh(me)

        co_layer = bm.verts.layers.float_vector.get(BASE_CO_LAYER)
        if co_layer is not None:
            for v in bm.verts:
                v.co = v[co_layer].copy()
            bm.normal_update()

        if is_edit:
            bmesh.update_edit_mesh(me, loop_triangles=True, destructive=False)
        else:
            bm.to_mesh(me)
            bm.free()
            me.update()

        self.report({'INFO'}, "Đã khôi phục về mặt phẳng gốc!")
        return {'FINISHED'}


class MESH_OT_subdivide_for_wrinkles(bpy.types.Operator):
    """Chia nhỏ lưới (Subdivide) cho tấm Plane để nếp nhăn vải mượt hơn"""
    bl_idname = "mesh.subdivide_for_wrinkles"
    bl_label = "Chia thêm lưới (Subdivide x2)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def execute(self, context):
        was_obj = (context.mode == 'OBJECT')
        if was_obj:
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')

        bpy.ops.mesh.subdivide(number_cuts=1, smoothness=0.0)

        # Cập nhật lại tọa độ gốc sau khi tăng lưới
        obj = context.active_object
        bm = bmesh.from_edit_mesh(obj.data)
        ensure_and_capture_base(bm, force_recapture=True)
        bmesh.update_edit_mesh(obj.data)

        if was_obj:
            bpy.ops.object.mode_set(mode='OBJECT')

        apply_wrinkles_to_active_object(context, force_recapture=False)
        return {'FINISHED'}


# =====================================================================
# PROPERTIES & GIAO DIỆN SIDEBAR (PHÍM N)
# =====================================================================

class ClothWrinkleProperties(bpy.types.PropertyGroup):
    live_update: BoolProperty(
        name="Cập nhật trực tiếp (Live)",
        description="Tự động cập nhật vết nhăn ngay khi kéo thanh trượt",
        default=True
    )
    pattern_mode: EnumProperty(
        name="Kiểu nhăn",
        description="Chọn kiểu hình dáng nếp nhăn vải",
        items=[
            ('PARALLEL', "Nếp gấp theo hướng (Quần áo / Rèm)", "Các đường nếp gấp chạy theo góc hướng nhăn đã chọn"),
            ('PINCH_CENTER', "Co rút từ tâm (Đệm ghế / Điểm kéo)", "Các nếp nhăn co cụm và tỏa ra từ giữa tấm Plane"),
            ('DRAPE', "Vải võng treo (Áo choàng / Khăn)", "Các nếp gấp võng hình chữ U tự nhiên"),
            ('CRUMPLED', "Nhăn đa hướng (Ga giường / Gối)", "Các vết nhăn vải vò tự nhiên theo nhiều hướng")
        ],
        default='PARALLEL',
        update=on_wrinkle_prop_update
    )
    strength: FloatProperty(
        name="Độ nhăn (Strength)",
        description="Độ sâu và độ phồng của các vết nhăn vải",
        default=0.65,
        min=-3.0,
        max=3.0,
        step=2,
        precision=3,
        update=on_wrinkle_prop_update
    )
    direction_angle: FloatProperty(
        name="Hướng nhăn (0° - 360°)",
        description="Góc xoay hướng chạy của các đường nếp nhăn trên mặt Plane",
        default=35.0,
        min=0.0,
        max=360.0,
        step=50,
        precision=1,
        update=on_wrinkle_prop_update
    )
    frequency: FloatProperty(
        name="Mật độ nếp gấp",
        description="Số lượng đường nếp nhăn chính trên bề mặt",
        default=4.0,
        min=0.5,
        max=25.0,
        step=10,
        precision=2,
        update=on_wrinkle_prop_update
    )
    sharpness: FloatProperty(
        name="Độ sắc sống vải (Crease)",
        description="Làm gờ sống vải nhọn và sắc nét hơn",
        default=0.75,
        min=0.0,
        max=3.0,
        step=5,
        precision=2,
        update=on_wrinkle_prop_update
    )
    pinch: FloatProperty(
        name="Độ co thớ vải (Pinch)",
        description="Kéo các đường lưới chụm ngang vào đỉnh nếp gấp giống vải thật",
        default=0.6,
        min=0.0,
        max=2.0,
        step=5,
        precision=2,
        update=on_wrinkle_prop_update
    )
    turbulence: FloatProperty(
        name="Độ uốn lượn tự nhiên",
        description="Mức độ uốn cong và tách nhánh ngẫu nhiên của đường nhăn",
        default=0.55,
        min=0.0,
        max=2.5,
        step=5,
        precision=2,
        update=on_wrinkle_prop_update
    )
    turbulence_scale: FloatProperty(
        name="Độ mịn uốn lượn",
        description="Tần số uốn lượn của đường gân vải",
        default=1.4,
        min=0.2,
        max=6.0,
        step=10,
        precision=2,
        update=on_wrinkle_prop_update
    )
    micro_wrinkles: FloatProperty(
        name="Nếp nhăn phụ nhỏ",
        description="Cộng thêm các vết nhăn nhỏ li ti đan chéo trên bề mặt vải",
        default=0.3,
        min=0.0,
        max=1.5,
        step=5,
        precision=2,
        update=on_wrinkle_prop_update
    )
    border_falloff: FloatProperty(
        name="Giữ phẳng mép viền",
        description="Giữ cho 4 cạnh ngoài cùng của tấm Plane nằm phẳng (0 = nhăn cả viền)",
        default=0.15,
        min=0.0,
        max=0.95,
        subtype='FACTOR',
        update=on_wrinkle_prop_update
    )
    smooth_iterations: IntProperty(
        name="Độ mượt lưới (Smooth)",
        description="Làm mềm lưới để các nếp gấp căng mịn không bị gãy",
        default=1,
        min=0,
        max=10,
        update=on_wrinkle_prop_update
    )
    seed: IntProperty(
        name="Random Seed (Kiểu ngẫu nhiên)",
        description="Đổi số này để tạo hình dáng uốn lượn khác",
        default=12,
        min=0,
        max=99999,
        update=on_wrinkle_prop_update
    )
    auto_smooth_shade: BoolProperty(
        name="Tự động Shade Smooth",
        default=True,
        update=on_wrinkle_prop_update
    )


class VIEW3D_PT_cloth_wrinkle_generator(bpy.types.Panel):
    bl_label = "Cloth Wrinkle (Tạo Nhăn Vải)"
    bl_idname = "VIEW3D_PT_cloth_wrinkle_generator"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Cloth Wrinkle'

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def draw(self, context):
        layout = self.layout
        props = context.scene.cloth_wrinkle_props

        # Nút Tạo chính & Bật/Tắt Live
        col_top = layout.column(align=True)
        col_top.scale_y = 1.4
        op_gen = col_top.operator(
            "mesh.generate_cloth_wrinkles",
            text="Tạo / Áp dụng Nhăn Vải",
            icon='MOD_CLOTH'
        )
        op_gen.recapture_base = False

        row_live = layout.row(align=True)
        row_live.prop(props, "live_update", toggle=True, icon='PLAY')
        row_live.prop(props, "auto_smooth_shade", toggle=True, text="Shade Smooth")

        layout.separator()

        # 1. Hướng nhăn & Độ nhăn
        box_main = layout.box()
        box_main.label(text="1. Độ nhăn & Hướng nhăn:", icon='FORCE_WIND')
        box_main.prop(props, "pattern_mode", text="Kiểu")
        box_main.prop(props, "strength", slider=True)
        box_main.prop(props, "direction_angle", slider=True)
        box_main.prop(props, "frequency", slider=True)

        # 2. Hình dáng thớ vải & Độ tự nhiên
        box_detail = layout.box()
        box_detail.label(text="2. Độ sắc & Uốn lượn tự nhiên:", icon='SURFACE_NCURVE')
        box_detail.prop(props, "sharpness", slider=True)
        box_detail.prop(props, "pinch", slider=True)
        box_detail.prop(props, "turbulence", slider=True)
        box_detail.prop(props, "turbulence_scale", slider=True)
        box_detail.prop(props, "micro_wrinkles", slider=True)
        box_detail.prop(props, "seed")

        # 3. Viền mép & Làm mượt
        box_border = layout.box()
        box_border.label(text="3. Mép viền & Độ mịn lưới:", icon='MESH_GRID')
        box_border.prop(props, "border_falloff", slider=True)
        box_border.prop(props, "smooth_iterations", slider=True)

        # 4. Công cụ hỗ trợ (Chia lưới, Xếp lớp, Reset)
        box_ops = layout.box()
        box_ops.label(text="Công cụ quản lý lớp nhăn:", icon='TOOL_SETTINGS')
        col_ops = box_ops.column(align=True)
        col_ops.operator("mesh.subdivide_for_wrinkles", icon='MOD_SUBSURF')
        col_ops.operator("mesh.bake_cloth_wrinkle_layer", icon='ADD')
        op_res = col_ops.operator("mesh.generate_cloth_wrinkles", text="Nhận lại vùng chọn mới", icon='FILE_REFRESH')
        op_res.recapture_base = True
        col_ops.operator("mesh.reset_cloth_wrinkles", icon='LOOP_BACK')


classes = (
    ClothWrinkleProperties,
    MESH_OT_generate_cloth_wrinkles,
    MESH_OT_bake_wrinkle_layer,
    MESH_OT_reset_cloth_wrinkles,
    MESH_OT_subdivide_for_wrinkles,
    VIEW3D_PT_cloth_wrinkle_generator,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cloth_wrinkle_props = bpy.props.PointerProperty(type=ClothWrinkleProperties)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.cloth_wrinkle_props


if __name__ == "__main__":
    register()