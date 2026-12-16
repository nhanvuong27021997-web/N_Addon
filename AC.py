bl_info = {
    "name": "AC Outdoor Unit Generator (Tạo Cục Nóng Máy Lạnh)",
    "author": "Gemini AI Collaborator",
    "version": (1, 2, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Add > Mesh > AC Outdoor Unit | N-Panel > AC Gen",
    "description": "Tạo nhanh cục nóng máy lạnh dân dụng, thương mại và VRV xí nghiệp nhiều quạt (tương thích Blender 5.2)",
    "category": "Add Mesh",
}

import bpy
import bmesh
import math
from mathutils import Vector, Matrix, Euler


# =====================================================================
# QUẢN LÝ VẬT LIỆU (MATERIALS)
# =====================================================================
def get_or_create_mat(name, base_color, metallic=0.0, roughness=0.4):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = base_color
            bsdf.inputs["Metallic"].default_value = metallic
            bsdf.inputs["Roughness"].default_value = roughness
    mat.diffuse_color = base_color
    return mat


def setup_ac_materials(obj, body_color_preset="WHITE"):
    if body_color_preset == "WHITE":
        body_col = (0.88, 0.87, 0.84, 1.0)
    elif body_color_preset == "GREY":
        body_col = (0.62, 0.65, 0.68, 1.0)
    else:
        body_col = (0.25, 0.27, 0.29, 1.0)

    mats = [
        get_or_create_mat(f"AC_Body_{body_color_preset}", body_col, metallic=0.15, roughness=0.35), # 0: Vỏ máy
        get_or_create_mat("AC_Dark_Interior", (0.04, 0.04, 0.045, 1.0), metallic=0.4, roughness=0.6), # 1: Hốc tối & Dàn coil
        get_or_create_mat("AC_Fan_Blade", (0.12, 0.13, 0.15, 1.0), metallic=0.15, roughness=0.25),   # 2: Cánh quạt
        get_or_create_mat("AC_Grill_Detail", (0.75, 0.76, 0.77, 1.0), metallic=0.2, roughness=0.4),  # 3: Lồng quạt / Chi tiết
        get_or_create_mat("AC_Steel_Bracket", (0.50, 0.53, 0.56, 1.0), metallic=0.75, roughness=0.35),# 4: Giá đỡ / Khung thép
        get_or_create_mat("AC_Pipe_Insulation", (0.92, 0.92, 0.90, 1.0), metallic=0.0, roughness=0.7),# 5: Ống bảo ôn
        get_or_create_mat("AC_Brass_Valve", (0.78, 0.58, 0.22, 1.0), metallic=0.9, roughness=0.25),   # 6: Đầu van đồng
    ]
    obj.data.materials.clear()
    for m in mats:
        obj.data.materials.append(m)


# =====================================================================
# HÀM DỰNG HÌNH CƠ SỞ (BMESH HELPERS)
# =====================================================================
def add_box(bm, center, size, mat_idx=0, smooth=False, rot_euler=None):
    """Tạo khối hộp chữ nhật tại tâm center với kích thước size=(sx, sy, sz)"""
    sx, sy, sz = max(1e-4, size[0]) * 0.5, max(1e-4, size[1]) * 0.5, max(1e-4, size[2]) * 0.5
    coords = [
        Vector((-sx, -sy, -sz)), Vector(( sx, -sy, -sz)),
        Vector(( sx,  sy, -sz)), Vector((-sx,  sy, -sz)),
        Vector((-sx, -sy,  sz)), Vector(( sx, -sy,  sz)),
        Vector(( sx,  sy,  sz)), Vector((-sx,  sy,  sz)),
    ]
    rot_mat = rot_euler.to_matrix() if rot_euler else Matrix.Identity(3)
    verts = [bm.verts.new(center + (rot_mat @ co)) for co in coords]

    face_indices = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (1, 2, 6, 5), (3, 0, 4, 7)
    ]
    faces = []
    for idx in face_indices:
        f = bm.faces.new([verts[i] for i in idx])
        f.material_index = mat_idx
        f.smooth = smooth
        faces.append(f)
    return faces


def add_cylinder_part(bm, center, radius, depth, segs=24, axis='Y', mat_idx=0, cap_ends=True, smooth=True):
    """Tạo hình trụ dọc theo trục X, Y hoặc Z"""
    half_d = depth * 0.5
    ring_a = []
    ring_b = []

    for i in range(segs):
        ang = (2.0 * math.pi * i) / segs
        ca, sa = math.cos(ang) * radius, math.sin(ang) * radius
        if axis == 'Y':
            p1 = center + Vector((ca, -half_d, sa))
            p2 = center + Vector((ca,  half_d, sa))
        elif axis == 'Z':
            p1 = center + Vector((ca, sa, -half_d))
            p2 = center + Vector((ca, sa,  half_d))
        else:  # 'X'
            p1 = center + Vector((-half_d, ca, sa))
            p2 = center + Vector(( half_d, ca, sa))
        ring_a.append(bm.verts.new(p1))
        ring_b.append(bm.verts.new(p2))

    faces = []
    for i in range(segs):
        ni = (i + 1) % segs
        if axis == 'Y':
            f = bm.faces.new([ring_a[i], ring_b[i], ring_b[ni], ring_a[ni]])
        else:
            f = bm.faces.new([ring_a[i], ring_a[ni], ring_b[ni], ring_b[i]])
        f.material_index = mat_idx
        f.smooth = smooth
        faces.append(f)

    if cap_ends:
        fa = bm.faces.new(ring_a if axis == 'Y' else list(reversed(ring_a)))
        fb = bm.faces.new(list(reversed(ring_b)) if axis == 'Y' else ring_b)
        fa.material_index = mat_idx
        fb.material_index = mat_idx
        fa.smooth = False
        fb.smooth = False
        faces.extend([fa, fb])
    return faces


def add_ring(bm, center, r_outer, r_inner, depth, segs=32, axis='Y', mat_idx=3, smooth=True):
    """Tạo vòng tròn rỗng có độ dày"""
    hd = depth * 0.5
    v_out_f, v_out_b, v_in_f, v_in_b = [], [], [], []

    for i in range(segs):
        ang = (2.0 * math.pi * i) / segs
        co, so = math.cos(ang), math.sin(ang)
        if axis == 'Y':
            v_out_f.append(bm.verts.new(center + Vector((co * r_outer, -hd, so * r_outer))))
            v_out_b.append(bm.verts.new(center + Vector((co * r_outer,  hd, so * r_outer))))
            v_in_f.append(bm.verts.new(center + Vector((co * r_inner, -hd, so * r_inner))))
            v_in_b.append(bm.verts.new(center + Vector((co * r_inner,  hd, so * r_inner))))
        elif axis == 'Z':
            v_out_f.append(bm.verts.new(center + Vector((co * r_outer, so * r_outer,  hd))))
            v_out_b.append(bm.verts.new(center + Vector((co * r_outer, so * r_outer, -hd))))
            v_in_f.append(bm.verts.new(center + Vector((co * r_inner, so * r_inner,  hd))))
            v_in_b.append(bm.verts.new(center + Vector((co * r_inner, so * r_inner, -hd))))

    for i in range(segs):
        ni = (i + 1) % segs
        f1 = bm.faces.new([v_out_f[i], v_out_f[ni], v_in_f[ni], v_in_f[i]])
        f2 = bm.faces.new([v_in_b[i], v_in_b[ni], v_out_b[ni], v_out_b[i]])
        f3 = bm.faces.new([v_out_b[i], v_out_b[ni], v_out_f[ni], v_out_f[i]])
        f4 = bm.faces.new([v_in_f[i], v_in_f[ni], v_in_b[ni], v_in_b[i]])
        for f in (f1, f2, f3, f4):
            f.material_index = mat_idx
            f.smooth = smooth


# =====================================================================
# DỰNG HỐC QUẠT KHỚP CHÍNH XÁC 4 GÓC VUÔNG, CÁNH QUẠT 3D & LỒNG QUẠT
# =====================================================================
def add_recessed_fan_shroud(bm, center, rect_w, rect_h, radius, recess_depth, lip_protrude=0.015, axis='Y', segs_per_side=10):
    """
    Tạo tấm mặt nạ hình chữ nhật khớp CHÍNH XÁC 4 góc vuông chuyển tiếp mượt vào hốc tròn lõm sâu.
    """
    hw, hh = rect_w * 0.5, rect_h * 0.5
    max_r = min(hw, hh) * 0.86
    radius = min(radius, max_r)
    r_lip = min(radius * 1.07, min(hw, hh) * 0.93)

    segs = segs_per_side * 4
    rect_verts = []
    lip_base_verts = []
    lip_top_verts = []
    cavity_front_verts = []
    cavity_back_verts = []

    for side in range(4):
        for k in range(segs_per_side):
            t = k / segs_per_side
            if side == 0:
                rx, ry = hw * (1.0 - 2.0 * t), hh
            elif side == 1:
                rx, ry = -hw, hh * (1.0 - 2.0 * t)
            elif side == 2:
                rx, ry = -hw * (1.0 - 2.0 * t), -hh
            else:
                rx, ry = hw, -hh * (1.0 - 2.0 * t)

            idx = side * segs_per_side + k
            ang = (math.pi * 0.25) + (2.0 * math.pi * idx) / segs
            ca, sa = math.cos(ang), math.sin(ang)

            if axis == 'Y':
                rect_verts.append(bm.verts.new(center + Vector((rx, 0.0, ry))))
                lip_base_verts.append(bm.verts.new(center + Vector((ca * r_lip, 0.0, sa * r_lip))))
                lip_top_verts.append(bm.verts.new(center + Vector((ca * r_lip, -lip_protrude, sa * r_lip))))
                cavity_front_verts.append(bm.verts.new(center + Vector((ca * radius, -lip_protrude, sa * radius))))
                cavity_back_verts.append(bm.verts.new(center + Vector((ca * radius, recess_depth, sa * radius))))
            elif axis == 'Z':
                rect_verts.append(bm.verts.new(center + Vector((rx, ry, 0.0))))
                lip_base_verts.append(bm.verts.new(center + Vector((ca * r_lip, sa * r_lip, 0.0))))
                lip_top_verts.append(bm.verts.new(center + Vector((ca * r_lip, sa * r_lip, lip_protrude))))
                cavity_front_verts.append(bm.verts.new(center + Vector((ca * radius, sa * radius, lip_protrude))))
                cavity_back_verts.append(bm.verts.new(center + Vector((ca * radius, sa * radius, -recess_depth))))

    for i in range(segs):
        ni = (i + 1) % segs
        f_panel = bm.faces.new([rect_verts[i], rect_verts[ni], lip_base_verts[ni], lip_base_verts[i]])
        f_panel.material_index = 0
        f_panel.smooth = False

        f_lip_out = bm.faces.new([lip_base_verts[i], lip_base_verts[ni], lip_top_verts[ni], lip_top_verts[i]])
        f_lip_rim = bm.faces.new([lip_top_verts[i], lip_top_verts[ni], cavity_front_verts[ni], cavity_front_verts[i]])
        f_lip_out.material_index = 0
        f_lip_rim.material_index = 0
        f_lip_out.smooth = True
        f_lip_rim.smooth = True

        f_cav = bm.faces.new([cavity_front_verts[i], cavity_front_verts[ni], cavity_back_verts[ni], cavity_back_verts[i]])
        f_cav.material_index = 1
        f_cav.smooth = True

    f_back = bm.faces.new(cavity_back_verts)
    f_back.material_index = 1
    f_back.smooth = False


def add_detailed_fan_blades(bm, center, radius, blade_count=3, blade_pitch_deg=28.0, axis='Y'):
    """Tạo cánh quạt máy lạnh 3D uốn cong khí động học + trục Hub ở tâm"""
    r_hub = radius * 0.22
    r_tip = radius * 0.93
    hub_depth = radius * 0.28

    add_cylinder_part(bm, center, r_hub, hub_depth, segs=24, axis=axis, mat_idx=2, cap_ends=True, smooth=True)
    cap_offset = Vector((0, -hub_depth * 0.55, 0)) if axis == 'Y' else Vector((0, 0, hub_depth * 0.55))
    add_cylinder_part(bm, center + cap_offset, r_hub * 0.62, hub_depth * 0.28, segs=20, axis=axis, mat_idx=3, cap_ends=True, smooth=True)

    u_steps = 8
    v_steps = 6
    thickness = max(0.004, radius * 0.016)

    for b_idx in range(blade_count):
        base_ang = (2.0 * math.pi * b_idx) / blade_count
        top_grid = []
        bot_grid = []

        for iu in range(u_steps + 1):
            u = iu / u_steps
            r = r_hub * 0.90 + u * (r_tip - r_hub * 0.90)

            chord_angle_span = (1.68 / blade_count) * (0.48 + 0.68 * math.sin(u * math.pi * 0.78))
            sweep_ang = 0.28 * (u ** 1.5)
            local_pitch = math.radians(blade_pitch_deg) * (1.22 - 0.42 * u)

            row_top = []
            row_bot = []
            for iv in range(v_steps + 1):
                v = (iv / v_steps) - 0.5
                camber = 0.012 * radius * (1.0 - 4.0 * (v ** 2))

                theta = base_ang + sweep_ang + v * chord_angle_span
                axial_shift = (v * r * math.sin(local_pitch)) + camber

                if axis == 'Y':
                    px = math.cos(theta) * r
                    pz = math.sin(theta) * r
                    py = axial_shift
                    n_vec = Vector((-math.sin(theta) * math.sin(local_pitch), -math.cos(local_pitch), math.cos(theta) * math.sin(local_pitch))).normalized()
                else:  # 'Z'
                    px = math.cos(theta) * r
                    py = math.sin(theta) * r
                    pz = axial_shift
                    n_vec = Vector((-math.sin(theta) * math.sin(local_pitch), math.cos(theta) * math.sin(local_pitch), math.cos(local_pitch))).normalized()

                pt_top = center + Vector((px, py, pz)) + n_vec * (thickness * 0.5)
                pt_bot = center + Vector((px, py, pz)) - n_vec * (thickness * 0.5)
                row_top.append(bm.verts.new(pt_top))
                row_bot.append(bm.verts.new(pt_bot))

            top_grid.append(row_top)
            bot_grid.append(row_bot)

        for iu in range(u_steps):
            for iv in range(v_steps):
                f_t = bm.faces.new([top_grid[iu][iv], top_grid[iu + 1][iv], top_grid[iu + 1][iv + 1], top_grid[iu][iv + 1]])
                f_b = bm.faces.new([bot_grid[iu][iv], bot_grid[iu][iv + 1], bot_grid[iu + 1][iv + 1], bot_grid[iu + 1][iv]])
                f_t.material_index = 2
                f_b.material_index = 2
                f_t.smooth = True
                f_b.smooth = True

        for iu in range(u_steps):
            f_le = bm.faces.new([top_grid[iu][0], bot_grid[iu][0], bot_grid[iu + 1][0], top_grid[iu + 1][0]])
            f_te = bm.faces.new([top_grid[iu][-1], top_grid[iu + 1][-1], bot_grid[iu + 1][-1], bot_grid[iu][-1]])
            f_le.material_index = 2
            f_te.material_index = 2
        for iv in range(v_steps):
            f_tip = bm.faces.new([top_grid[-1][iv], bot_grid[-1][iv], bot_grid[-1][iv + 1], top_grid[-1][iv + 1]])
            f_tip.material_index = 2


def add_fan_grill(bm, center, radius, grill_style='RADIAL_SWIRL', axis='Y'):
    """Tạo lồng bảo vệ quạt"""
    if grill_style == 'RADIAL_SWIRL':
        r_cap = radius * 0.18
        add_cylinder_part(bm, center, r_cap, 0.008, segs=24, axis=axis, mat_idx=3, cap_ends=True, smooth=False)

        num_rings = 10
        for ir in range(1, num_rings + 1):
            r_curr = r_cap + (radius - r_cap) * (ir / num_rings)
            ring_thick = 0.0045 if ir < num_rings else 0.010
            add_ring(bm, center, r_curr, r_curr - ring_thick, 0.008, segs=36, axis=axis, mat_idx=3, smooth=True)

        num_spokes = 20
        spoke_segs = 6
        spoke_w = 0.0035
        for isp in range(num_spokes):
            base_a = (2.0 * math.pi * isp) / num_spokes
            for iseg in range(spoke_segs):
                t0 = iseg / spoke_segs
                t1 = (iseg + 1) / spoke_segs
                r0 = r_cap + (radius - r_cap) * t0
                r1 = r_cap + (radius - r_cap) * t1
                a0 = base_a + 0.18 * t0
                a1 = base_a + 0.18 * t1
                mid_r = (r0 + r1) * 0.5
                mid_a = (a0 + a1) * 0.5
                seg_len = math.hypot(r1 * math.cos(a1) - r0 * math.cos(a0), r1 * math.sin(a1) - r0 * math.sin(a0))
                tangent_a = math.atan2(r1 * math.sin(a1) - r0 * math.sin(a0), r1 * math.cos(a1) - r0 * math.cos(a0))

                if axis == 'Y':
                    pos = center + Vector((math.cos(mid_a) * mid_r, 0.0, math.sin(mid_a) * mid_r))
                    add_box(bm, pos, (seg_len, 0.007, spoke_w), mat_idx=3, rot_euler=Euler((0.0, -tangent_a, 0.0), 'XYZ'))
                else:
                    pos = center + Vector((math.cos(mid_a) * mid_r, math.sin(mid_a) * mid_r, 0.0))
                    add_box(bm, pos, (seg_len, spoke_w, 0.007), mat_idx=3, rot_euler=Euler((0.0, 0.0, tangent_a), 'XYZ'))

    elif grill_style == 'VERTICAL_SLATS':
        add_ring(bm, center, radius * 1.03, radius * 0.97, 0.015, segs=36, axis=axis, mat_idx=0, smooth=True)
        num_slats = 25
        for i in range(num_slats):
            x_off = -radius * 0.92 + (2.0 * radius * 0.92) * (i / (num_slats - 1))
            half_h = math.sqrt(max(0.0, (radius * 0.96) ** 2 - x_off ** 2))
            if half_h > 0.02:
                if axis == 'Y':
                    add_box(bm, center + Vector((x_off, 0.0, 0.0)), (0.004, 0.010, half_h * 2.0), mat_idx=3)
                else:
                    add_box(bm, center + Vector((x_off, 0.0, 0.0)), (0.004, half_h * 2.0, 0.010), mat_idx=3)
        for z_off in (-radius * 0.45, 0.0, radius * 0.45):
            half_w = math.sqrt(max(0.0, (radius * 0.95) ** 2 - z_off ** 2))
            if axis == 'Y':
                add_box(bm, center + Vector((0.0, 0.004, z_off)), (half_w * 2.0, 0.005, 0.006), mat_idx=3)
            else:
                add_box(bm, center + Vector((0.0, z_off, -0.004)), (half_w * 2.0, 0.006, 0.005), mat_idx=3)

    elif grill_style == 'INDUSTRIAL_CAGE':
        cage_h = radius * 0.20
        top_center = center + (Vector((0, -cage_h, 0)) if axis == 'Y' else Vector((0, 0, cage_h)))

        for h_ratio in (0.45, 1.0):
            c_pos = center + (Vector((0, -cage_h * h_ratio, 0)) if axis == 'Y' else Vector((0, 0, cage_h * h_ratio)))
            add_ring(bm, c_pos, radius * 1.01, radius * 0.98, 0.007, segs=36, axis=axis, mat_idx=3, smooth=True)

        num_rings = 7
        for ir in range(1, num_rings):
            r_curr = radius * (ir / num_rings)
            add_ring(bm, top_center, r_curr, r_curr - 0.0045, 0.006, segs=36, axis=axis, mat_idx=3, smooth=True)

        num_struts = 12
        for i in range(num_struts):
            ang = (2.0 * math.pi * i) / num_struts
            ca, sa = math.cos(ang), math.sin(ang)
            if axis == 'Z':
                s_pos = center + Vector((ca * radius * 0.99, sa * radius * 0.99, cage_h * 0.5))
                add_box(bm, s_pos, (0.006, 0.006, cage_h), mat_idx=3)
                if i < num_struts // 2:
                    add_box(bm, top_center, (radius * 2.0, 0.005, 0.006), mat_idx=3, rot_euler=Euler((0, 0, ang), 'XYZ'))
            else:
                s_pos = center + Vector((ca * radius * 0.99, -cage_h * 0.5, sa * radius * 0.99))
                add_box(bm, s_pos, (0.006, cage_h, 0.006), mat_idx=3)
                if i < num_struts // 2:
                    add_box(bm, top_center, (radius * 2.0, 0.006, 0.005), mat_idx=3, rot_euler=Euler((0, ang, 0), 'XYZ'))


# =====================================================================
# CÁC BỘ PHẬN PHỤ TRỢ: LÁ TẢN NHIỆT, GIÁ ĐỠ, KHUNG SẮT, ỐNG ĐỒNG
# =====================================================================
def add_louver_panel(bm, center, width, height, slats_count=14, normal_axis='X', side_sign=-1):
    """Tạo mảng khe gió (louvers) + tấm nền dàn tản nhiệt tối màu bên trong"""
    if width <= 0.04 or height <= 0.04:
        return
    if normal_axis == 'X':
        add_box(bm, center + Vector((-side_sign * 0.006, 0.0, 0.0)), (0.008, width * 0.96, height * 0.96), mat_idx=1)
        step_z = height / (slats_count + 1)
        for i in range(slats_count):
            z_pos = center.z - height * 0.5 + step_z * (i + 1)
            slat_c = Vector((center.x + side_sign * 0.003, center.y, z_pos))
            add_box(bm, slat_c, (0.010, width * 0.94, step_z * 0.65), mat_idx=0, rot_euler=Euler((0.0, side_sign * 0.35, 0.0), 'XYZ'))
        cols = max(1, int(width / 0.16))
        for c in range(1, cols):
            y_pos = center.y - width * 0.5 + (width * c / cols)
            add_box(bm, Vector((center.x + side_sign * 0.005, y_pos, center.z)), (0.008, 0.007, height * 0.96), mat_idx=0)

    elif normal_axis == 'Y':
        add_box(bm, center + Vector((0.0, -side_sign * 0.006, 0.0)), (width * 0.96, 0.008, height * 0.96), mat_idx=1)
        step_z = height / (slats_count + 1)
        for i in range(slats_count):
            z_pos = center.z - height * 0.5 + step_z * (i + 1)
            slat_c = Vector((center.x, center.y + side_sign * 0.003, z_pos))
            add_box(bm, slat_c, (width * 0.94, 0.010, step_z * 0.65), mat_idx=0, rot_euler=Euler((-side_sign * 0.35, 0.0, 0.0), 'XYZ'))
        cols = max(1, int(width / 0.18))
        for c in range(1, cols):
            x_pos = center.x - width * 0.5 + (width * c / cols)
            add_box(bm, Vector((x_pos, center.y + side_sign * 0.005, center.z)), (0.007, 0.008, height * 0.96), mat_idx=0)


def add_mounting_system(bm, mount_type, W, D, H, origin_offset=Vector((0, 0, 0))):
    """Tạo hệ giá đỡ / khung chân đế tự động thêm trụ đỡ khi máy dài"""
    num_supports_x = max(2, int(round(W / 1.15)) + 1)
    support_xs = [-W * 0.44 + (W * 0.88) * (i / (num_supports_x - 1)) for i in range(num_supports_x)]

    if mount_type == 'WALL_BRACKET':
        wall_y = D * 0.5 + 0.06
        front_arm_y = -D * 0.46
        arm_len = wall_y - front_arm_y
        arm_cy = (wall_y + front_arm_y) * 0.5
        wall_h = max(0.32, min(0.55, H * 0.60))

        for bx in support_xs:
            base_p = origin_offset + Vector((bx, 0.0, 0.0))
            add_box(bm, base_p + Vector((0.0, arm_cy, -0.022)), (0.048, arm_len, 0.008), mat_idx=4)
            add_box(bm, base_p + Vector((-0.020, arm_cy, -0.034)), (0.007, arm_len, 0.024), mat_idx=4)
            add_box(bm, base_p + Vector(( 0.020, arm_cy, -0.034)), (0.007, arm_len, 0.024), mat_idx=4)

            add_box(bm, base_p + Vector((0.0, wall_y, -wall_h * 0.45)), (0.050, 0.009, wall_h), mat_idx=4)
            add_box(bm, base_p + Vector((-0.021, wall_y - 0.010, -wall_h * 0.45)), (0.007, 0.022, wall_h), mat_idx=4)
            add_box(bm, base_p + Vector(( 0.021, wall_y - 0.010, -wall_h * 0.45)), (0.007, 0.022, wall_h), mat_idx=4)

            p_bot = Vector((0.0, wall_y - 0.01, -wall_h * 0.82))
            p_top = Vector((0.0, wall_y - arm_len * 0.62, -0.032))
            vec = p_top - p_bot
            strut_len = vec.length
            strut_mid = (p_bot + p_top) * 0.5
            pitch_x = math.atan2(vec.z, vec.y)
            add_box(bm, base_p + strut_mid, (0.030, strut_len, 0.010), mat_idx=4, rot_euler=Euler((pitch_x, 0.0, 0.0), 'XYZ'))

            for fy in (-D * 0.34, D * 0.34):
                add_box(bm, base_p + Vector((0.0, fy, -0.009)), (0.056, 0.056, 0.018), mat_idx=1)
                add_cylinder_part(bm, base_p + Vector((0.0, fy, 0.005)), 0.008, 0.018, segs=8, axis='Z', mat_idx=4)

    elif mount_type == 'FLOOR_STAND':
        stand_h = 0.18
        for sx in support_xs:
            add_box(bm, origin_offset + Vector((sx, 0.0, -0.025)), (0.05, D * 0.96, 0.05), mat_idx=4)
            for sy in (-D * 0.40, D * 0.40):
                add_box(bm, origin_offset + Vector((sx, sy, -stand_h * 0.5)), (0.045, 0.045, stand_h), mat_idx=4)
                add_box(bm, origin_offset + Vector((sx, sy, -stand_h + 0.006)), (0.085, 0.085, 0.012), mat_idx=4)
        for sy in (-D * 0.40, D * 0.40):
            add_box(bm, origin_offset + Vector((0.0, sy, -0.035)), (W * 0.90, 0.035, 0.035), mat_idx=4)

    elif mount_type == 'INDUSTRIAL_RAIL':
        rail_h = 0.12
        pedestal_h = 0.16
        rail_len = W + 0.16
        for ry in (-D * 0.38, D * 0.38):
            rc = origin_offset + Vector((0.0, ry, -rail_h * 0.5))
            add_box(bm, rc + Vector((0.0, 0.0,  rail_h * 0.42)), (rail_len, 0.075, 0.014), mat_idx=4)
            add_box(bm, rc + Vector((0.0, 0.0, -rail_h * 0.42)), (rail_len, 0.075, 0.014), mat_idx=4)
            add_box(bm, rc, (rail_len, 0.014, rail_h * 0.84), mat_idx=4)

        for rx in support_xs:
            add_box(bm, origin_offset + Vector((rx, 0.0, -0.02)), (0.06, D * 0.92, 0.04), mat_idx=4)
            for ry in (-D * 0.38, D * 0.38):
                leg_c = origin_offset + Vector((rx, ry, -rail_h - pedestal_h * 0.5))
                add_cylinder_part(bm, leg_c, 0.022, pedestal_h, segs=12, axis='Z', mat_idx=4)
                pad_c = origin_offset + Vector((rx, ry, -rail_h - pedestal_h + 0.015))
                add_box(bm, pad_c, (0.22, 0.22, 0.03), mat_idx=1)
                add_box(bm, pad_c + Vector((0, 0, 0.02)), (0.14, 0.14, 0.015), mat_idx=4)


def add_side_pipes_and_valves(bm, W, D, H, origin_offset=Vector((0, 0, 0))):
    """Tạo hộp che van + cụm van đồng + ống bảo ôn chạy dọc bên hông phải và uốn vào tường"""
    side_x = W * 0.5
    cover_h = min(0.28, H * 0.42)
    cover_z = H * 0.35
    add_box(bm, origin_offset + Vector((side_x + 0.020, -D * 0.05, cover_z)), (0.040, min(0.14, D * 0.32), cover_h), mat_idx=0)

    add_box(bm, origin_offset + Vector((side_x + 0.012, -D * 0.05, H * 0.78)), (0.024, min(0.12, D * 0.26), 0.060), mat_idx=0)
    add_box(bm, origin_offset + Vector((side_x + 0.018, -D * 0.05, H * 0.76)), (0.016, min(0.09, D * 0.20), 0.032), mat_idx=1)

    p_start_z = max(0.08, cover_z - cover_h * 0.62)
    for vz in (p_start_z + 0.035, p_start_z):
        add_cylinder_part(bm, origin_offset + Vector((side_x + 0.022, -D * 0.06, vz)), 0.011, 0.040, segs=12, axis='X', mat_idx=6)

    pipe_x = side_x + 0.052
    pipe_y = D * 0.12
    p_top_z = H + 0.18
    pipe_len = p_top_z - p_start_z

    add_cylinder_part(bm, origin_offset + Vector((pipe_x, pipe_y, p_start_z + pipe_len * 0.5)),
                      0.026, pipe_len, segs=16, axis='Z', mat_idx=5)
    num_wraps = max(2, int(pipe_len / 0.065))
    for iw in range(num_wraps):
        wz = p_start_z + 0.04 + iw * 0.065
        if wz < p_top_z - 0.02:
            add_ring(bm, origin_offset + Vector((pipe_x, pipe_y, wz)), 0.028, 0.024, 0.012, segs=16, axis='Z', mat_idx=5)

    add_box(bm, origin_offset + Vector((side_x + 0.035, (pipe_y - D * 0.06) * 0.5, p_start_z + 0.015)),
            (0.045, abs(pipe_y + D * 0.06) + 0.04, 0.055), mat_idx=5)
    back_ext = (D * 0.5 + 0.08) - pipe_y
    if back_ext > 0.02:
        add_cylinder_part(bm, origin_offset + Vector((pipe_x, pipe_y + back_ext * 0.5, p_top_z)),
                          0.026, back_ext, segs=16, axis='Y', mat_idx=5)


# =====================================================================
# HÀM TỔNG HỢP DỰNG TỪNG LOẠI CỤC NÓNG
# =====================================================================
def build_single_ac_unit(bm, props, offset=Vector((0, 0, 0))):
    style = props.unit_style
    W = props.width
    D = props.depth
    H = props.height
    blade_count = props.blade_count
    blade_pitch = props.blade_pitch
    grill_style = props.grill_style

    # -----------------------------------------------------------------
    # KIỂU 1 & 2: DÂN DỤNG 1 QUẠT & CÔNG NGHIỆP NHIỀU QUẠT NGANG
    # -----------------------------------------------------------------
    if style in {'RESIDENTIAL_1FAN', 'COMMERCIAL_2FAN'}:
        num_fans = 1 if style == 'RESIDENTIAL_1FAN' else props.front_fan_count
        fan_zone_ratio = 0.64 if style == 'RESIDENTIAL_1FAN' else 0.60
        fan_zone_w = W * fan_zone_ratio
        right_zone_w = W - fan_zone_w

        lid_h = 0.028
        base_h = 0.025
        add_box(bm, offset + Vector((0.0, 0.0, H - lid_h * 0.5)), (W + 0.012, D + 0.012, lid_h), mat_idx=0)
        add_box(bm, offset + Vector((0.0, 0.0, base_h * 0.5)), (W, D, base_h), mat_idx=4)

        body_h = max(0.10, H - lid_h - base_h)
        body_z0 = base_h
        front_y = -D * 0.5
        recess_d = min(D * 0.35, 0.10)

        right_cx = -W * 0.5 + fan_zone_w + right_zone_w * 0.5
        add_box(bm, offset + Vector((right_cx, 0.0, body_z0 + body_h * 0.5)), (right_zone_w, D, body_h), mat_idx=0)

        fan_cx = -W * 0.5 + fan_zone_w * 0.5
        back_depth = D - recess_d
        back_cy = front_y + recess_d + back_depth * 0.5
        add_box(bm, offset + Vector((fan_cx, back_cy, body_z0 + body_h * 0.5)), (fan_zone_w, back_depth, body_h), mat_idx=0)

        left_wall_t = max(0.018, fan_zone_w * 0.05)
        add_box(bm, offset + Vector((-W * 0.5 + left_wall_t * 0.5, front_y + recess_d * 0.5, body_z0 + body_h * 0.5)),
                (left_wall_t, recess_d, body_h), mat_idx=0)

        if style == 'RESIDENTIAL_1FAN':
            for ir in range(5):
                rz = body_z0 + body_h * (0.18 + ir * 0.13)
                add_box(bm, offset + Vector((right_cx - right_zone_w * 0.08, front_y - 0.003, rz)),
                        (right_zone_w * 0.72, 0.006, 0.012), mat_idx=0)
            add_box(bm, offset + Vector((right_cx, front_y - 0.004, body_z0 + body_h * 0.88)),
                    (right_zone_w * 0.55, 0.008, 0.030), mat_idx=3)
        else:
            add_box(bm, offset + Vector((right_cx, front_y - 0.006, body_z0 + body_h * 0.74)),
                    (right_zone_w * 0.86, 0.012, body_h * 0.44), mat_idx=0)
            add_box(bm, offset + Vector((right_cx, front_y - 0.010, body_z0 + body_h * 0.30)),
                    (right_zone_w * 0.86, 0.020, body_h * 0.38), mat_idx=0)
            add_box(bm, offset + Vector((right_cx - right_zone_w * 0.30, front_y - 0.012, body_z0 + body_h * 0.30)),
                    (0.022, 0.015, 0.09), mat_idx=1)

        slot_h = body_h / num_fans
        max_safe_r = min((fan_zone_w - left_wall_t * 2.2) * 0.46, slot_h * 0.43)

        for ifan in range(num_fans):
            slot_cz = body_z0 + slot_h * (ifan + 0.5)
            shroud_pos = offset + Vector((fan_cx, front_y, slot_cz))

            add_recessed_fan_shroud(bm, shroud_pos, fan_zone_w, slot_h, max_safe_r, recess_d, lip_protrude=0.014, axis='Y')
            add_detailed_fan_blades(bm, shroud_pos + Vector((0.0, recess_d * 0.38, 0.0)), max_safe_r * 0.93,
                                    blade_count=blade_count, blade_pitch_deg=blade_pitch, axis='Y')
            add_fan_grill(bm, shroud_pos + Vector((0.0, -0.018, 0.0)), max_safe_r * 1.02, grill_style=grill_style, axis='Y')

        slats_n = max(6, int(body_h / 0.042))
        add_louver_panel(bm, offset + Vector((-W * 0.5, 0.0, body_z0 + body_h * 0.5)),
                         D * 0.82, body_h * 0.88, slats_count=slats_n, normal_axis='X', side_sign=-1)
        add_louver_panel(bm, offset + Vector((-W * 0.12, D * 0.5, body_z0 + body_h * 0.5)),
                         W * 0.68, body_h * 0.88, slats_count=slats_n, normal_axis='Y', side_sign=1)

        if props.add_pipes:
            add_side_pipes_and_valves(bm, W, D, H, origin_offset=offset)

    # -----------------------------------------------------------------
    # KIỂU 3: CỤC NÓNG XÍ NGHIỆP / VRV THỔI ĐỈNH (HỖ TRỢ MA TRẬN NHIỀU QUẠT X * Y)
    # -----------------------------------------------------------------
    elif style == 'INDUSTRIAL_VRV_TOP':
        top_fans_x = props.top_fan_count
        top_fans_y = props.top_fan_rows
        lower_h = H * 0.35
        top_deck_h = min(0.11, H * 0.07)
        upper_h = max(0.20, H - lower_h - top_deck_h)
        recess_d = min(0.12, upper_h * 0.25)

        # 1. Thân dưới (Chia khoang panel tự động theo số module quạt ngang)
        add_box(bm, offset + Vector((0.0, 0.0, lower_h * 0.5)), (W, D, lower_h), mat_idx=0)
        num_modules = max(1, int(round(W / 0.95)))
        mod_w = W / num_modules
        for im in range(num_modules):
            mcx = -W * 0.5 + mod_w * (im + 0.5)
            # Khe nâng Forklift dưới đáy mỗi module
            for sx in (mcx - mod_w * 0.28, mcx + mod_w * 0.28):
                add_box(bm, offset + Vector((sx, -D * 0.5 + 0.01, 0.035)), (min(0.14, mod_w * 0.22), 0.04, 0.045), mat_idx=1)
            # Tấm panel dập nổi phía trước mỗi khoang
            add_box(bm, offset + Vector((mcx, -D * 0.5 - 0.005, lower_h * 0.52)), (mod_w * 0.90, 0.010, lower_h * 0.82), mat_idx=0)
            add_box(bm, offset + Vector((mcx + mod_w * 0.24, -D * 0.5 - 0.012, lower_h * 0.35)), (min(0.12, mod_w * 0.20), 0.015, 0.16), mat_idx=1)

        if props.add_pipes:
            add_box(bm, offset + Vector((W * 0.5 - 0.16, -D * 0.5 - 0.045, 0.06)), (0.11, 0.08, 0.08), mat_idx=5)
            add_cylinder_part(bm, offset + Vector((W * 0.5 - 0.18, -D * 0.5 - 0.088, 0.06)), 0.014, 0.02, segs=12, axis='Y', mat_idx=6)

        # 2. Thân giữa: 4 cột góc + Đố đứng trung gian (khi nhiều quạt) + Lõi dàn coil
        upper_cz = lower_h + upper_h * 0.5
        core_top_z = H - recess_d - 0.02
        core_h = max(0.10, core_top_z - lower_h)
        add_box(bm, offset + Vector((0.0, 0.0, lower_h + core_h * 0.5)), (W * 0.90, D * 0.90, core_h), mat_idx=1)

        pillar_w = min(0.11, W * 0.09)
        pillar_d = min(0.11, D * 0.09)
        for px in (-W * 0.5 + pillar_w * 0.5, W * 0.5 - pillar_w * 0.5):
            for py in (-D * 0.5 + pillar_d * 0.5, D * 0.5 - pillar_d * 0.5):
                add_box(bm, offset + Vector((px, py, upper_cz)), (pillar_w, pillar_d, upper_h), mat_idx=0)

        # Đố đứng chia khoang và lưới tản nhiệt mặt Trước / Sau
        slats_vrv = max(8, int(upper_h / 0.042))
        bay_count_x = max(1, top_fans_x if top_fans_x <= 4 else int(round(top_fans_x / 2)))
        inner_span_x = W - pillar_w * 2.0
        bay_w = inner_span_x / bay_count_x
        mullion_w = 0.045

        for ib in range(bay_count_x):
            bcx = -W * 0.5 + pillar_w + bay_w * (ib + 0.5)
            louver_w = bay_w - (mullion_w if bay_count_x > 1 else 0.0)
            add_louver_panel(bm, offset + Vector((bcx, -D * 0.48, upper_cz)), louver_w, upper_h * 0.94, slats_count=slats_vrv, normal_axis='Y', side_sign=-1)
            add_louver_panel(bm, offset + Vector((bcx,  D * 0.48, upper_cz)), louver_w, upper_h * 0.94, slats_count=slats_vrv, normal_axis='Y', side_sign=1)
            if ib > 0:
                div_x = -W * 0.5 + pillar_w + bay_w * ib
                for py in (-D * 0.5 + pillar_d * 0.4, D * 0.5 - pillar_d * 0.4):
                    add_box(bm, offset + Vector((div_x, py, upper_cz)), (mullion_w, pillar_d * 0.8, upper_h), mat_idx=0)

        # Lưới tản nhiệt 2 bên hông Trái / Phải
        add_louver_panel(bm, offset + Vector((-W * 0.48, 0.0, upper_cz)), D - pillar_d * 2.0, upper_h * 0.94, slats_count=slats_vrv, normal_axis='X', side_sign=-1)
        add_louver_panel(bm, offset + Vector(( W * 0.48, 0.0, upper_cz)), D - pillar_d * 2.0, upper_h * 0.94, slats_count=slats_vrv, normal_axis='X', side_sign=1)

        # 3. Cổ máy trên đỉnh (4 vách viền xung quanh)
        deck_cz = H - top_deck_h * 0.5
        wall_t = 0.025
        add_box(bm, offset + Vector((0.0, -D * 0.5 + wall_t * 0.5, deck_cz)), (W, wall_t, top_deck_h), mat_idx=0)
        add_box(bm, offset + Vector((0.0,  D * 0.5 - wall_t * 0.5, deck_cz)), (W, wall_t, top_deck_h), mat_idx=0)
        add_box(bm, offset + Vector((-W * 0.5 + wall_t * 0.5, 0.0, deck_cz)), (wall_t, D - wall_t * 2, top_deck_h), mat_idx=0)
        add_box(bm, offset + Vector(( W * 0.5 - wall_t * 0.5, 0.0, deck_cz)), (wall_t, D - wall_t * 2, top_deck_h), mat_idx=0)

        # 4. Mặt đỉnh: Ma trận quạt (top_fans_x * top_fans_y)
        slot_w = W / top_fans_x
        slot_d = D / top_fans_y
        lip_h = 0.048
        fan_r = min(slot_w, slot_d) * 0.41

        for ix in range(top_fans_x):
            fcx = -W * 0.5 + slot_w * (ix + 0.5)
            for iy in range(top_fans_y):
                fcy = -D * 0.5 + slot_d * (iy + 0.5)
                top_pos = offset + Vector((fcx, fcy, H))

                add_recessed_fan_shroud(bm, top_pos, slot_w, slot_d, fan_r, recess_depth=recess_d, lip_protrude=lip_h, axis='Z')
                add_detailed_fan_blades(bm, top_pos + Vector((0.0, 0.0, 0.005)), fan_r * 0.93,
                                        blade_count=blade_count, blade_pitch_deg=blade_pitch, axis='Z')
                add_fan_grill(bm, top_pos + Vector((0.0, 0.0, lip_h + 0.004)), fan_r * 1.02, grill_style=grill_style, axis='Z')

    # Hệ thống giá đỡ / khung chân đế
    if props.mount_type != 'NONE':
        add_mounting_system(bm, props.mount_type, W, D, H, origin_offset=offset)


# =====================================================================
# OPERATOR CHÍNH & CẬP NHẬT KÍCH THƯỚC TỰ ĐỘNG THEO SỐ QUẠT
# =====================================================================
def update_vrv_dimensions(self, context):
    """Tự động tính lại chiều rộng W và chiều sâu D khi tăng/giảm số quạt đỉnh"""
    if self.unit_style == 'INDUSTRIAL_VRV_TOP' and self.auto_scale_vrv:
        if self.top_fan_count == 1:
            self.width = 0.98
        else:
            self.width = round(0.68 * self.top_fan_count, 2)

        if self.top_fan_rows == 1:
            self.depth = 0.78
        else:
            self.depth = round(0.72 * self.top_fan_rows, 2)
    elif self.unit_style == 'COMMERCIAL_2FAN' and self.auto_scale_vrv:
        self.height = round(0.68 * self.front_fan_count, 2)


def update_style_preset(self, context):
    """Tự động điều chỉnh kích thước & kiểu lồng quạt chuẩn khi đổi loại máy"""
    if self.unit_style == 'RESIDENTIAL_1FAN':
        self.width = 0.84
        self.depth = 0.34
        self.height = 0.58
        self.blade_count = 3
        self.grill_style = 'RADIAL_SWIRL'
        self.mount_type = 'WALL_BRACKET'
        self.body_color = 'WHITE'
    elif self.unit_style == 'COMMERCIAL_2FAN':
        self.width = 0.96
        self.depth = 0.42
        self.height = round(0.68 * self.front_fan_count, 2)
        self.blade_count = 3
        self.grill_style = 'RADIAL_SWIRL'
        self.mount_type = 'FLOOR_STAND'
        self.body_color = 'GREY'
    elif self.unit_style == 'INDUSTRIAL_VRV_TOP':
        self.height = 1.68
        self.blade_count = 4
        self.grill_style = 'INDUSTRIAL_CAGE'
        self.mount_type = 'INDUSTRIAL_RAIL'
        self.body_color = 'WHITE'
        update_vrv_dimensions(self, context)


class MESH_OT_add_ac_outdoor_unit(bpy.types.Operator):
    bl_idname = "mesh.add_ac_outdoor_unit"
    bl_label = "Tạo Cục Nóng Máy Lạnh (AC Unit)"
    bl_options = {'REGISTER', 'UNDO', 'PRESET'}

    unit_style: bpy.props.EnumProperty(
        name="Kiểu Máy",
        items=[
            ('RESIDENTIAL_1FAN', "Dân dụng - 1 Quạt (Treo tường)", "Cục nóng máy lạnh dân dụng 1 quạt lệch trái, giá đỡ chữ L"),
            ('COMMERCIAL_2FAN', "Công nghiệp - Quạt Ngang", "Cục nóng công suất lớn nhiều quạt tầng đặt sàn"),
            ('INDUSTRIAL_VRV_TOP', "Xí nghiệp / VRV - Thổi Đỉnh", "Hệ thống cục nóng VRV/VRF/Chiller xí nghiệp quạt hướng lên đỉnh"),
        ],
        default='RESIDENTIAL_1FAN',
        update=update_style_preset
    )

    front_fan_count: bpy.props.IntProperty(
        name="Số quạt tầng (Mặt trước)", default=2, min=1, max=6,
        description="Số lượng quạt xếp chồng theo chiều cao cho dòng máy công nghiệp thổi ngang",
        update=update_vrv_dimensions
    )

    top_fan_count: bpy.props.IntProperty(
        name="Số quạt đỉnh ngang (X)", default=2, min=1, max=12,
        description="Số lượng quạt trải dọc theo chiều ngang (X) trên đỉnh máy xí nghiệp (từ 1 đến 12 quạt)",
        update=update_vrv_dimensions
    )

    top_fan_rows: bpy.props.IntProperty(
        name="Số hàng quạt đỉnh (Y)", default=1, min=1, max=4,
        description="Số hàng quạt theo chiều sâu (Y) trên đỉnh máy xí nghiệp (1 hàng cho VRV, 2-4 hàng cho Chiller lớn)",
        update=update_vrv_dimensions
    )

    auto_scale_vrv: bpy.props.BoolProperty(
        name="Tự giãn kích thước theo số quạt", default=True,
        description="Tự động mở rộng Chiều rộng (W) và Chiều sâu (D) khi tăng số lượng quạt để quạt không bị bóp nhỏ",
        update=update_vrv_dimensions
    )

    width: bpy.props.FloatProperty(name="Chiều rộng (W)", default=0.84, min=0.45, max=12.0, unit='LENGTH')
    depth: bpy.props.FloatProperty(name="Chiều sâu (D)", default=0.34, min=0.24, max=5.0, unit='LENGTH')
    height: bpy.props.FloatProperty(name="Chiều cao (H)", default=0.58, min=0.38, max=5.0, unit='LENGTH')

    blade_count: bpy.props.IntProperty(name="Số cánh quạt", default=3, min=3, max=7)
    blade_pitch: bpy.props.FloatProperty(name="Độ nghiêng cánh (°)", default=28.0, min=10.0, max=50.0)

    grill_style: bpy.props.EnumProperty(
        name="Kiểu Lồng Quạt",
        items=[
            ('RADIAL_SWIRL', "Lưới tròn nan xoắn (Panasonic/Daikin)", "Vòng đồng tâm kết hợp nan xoắn"),
            ('VERTICAL_SLATS', "Lưới sọc dọc (Truyền thống)", "Các thanh chắn dọc song song"),
            ('INDUSTRIAL_CAGE', "Lồng nổi xí nghiệp (VRV Cage)", "Lồng bảo vệ nhô cao chuyên dụng cho xí nghiệp"),
        ],
        default='RADIAL_SWIRL'
    )

    mount_type: bpy.props.EnumProperty(
        name="Giá Đỡ / Chân Đế",
        items=[
            ('WALL_BRACKET', "Giá đỡ chữ L treo tường", "Thanh giá đỡ chữ L kèm đệm cao su giảm chấn"),
            ('FLOOR_STAND', "Khung chân đế kê sàn", "Khung chân sắt kê sàn"),
            ('INDUSTRIAL_RAIL', "Giàn khung thép chữ I (Xí nghiệp)", "Hệ khung dầm chữ I và chân đế chịu lực trên mái xí nghiệp"),
            ('NONE', "Không dùng giá đỡ", "Chỉ tạo thân cục nóng"),
        ],
        default='WALL_BRACKET'
    )

    body_color: bpy.props.EnumProperty(
        name="Màu Vỏ Máy",
        items=[
            ('WHITE', "Trắng ngà (Tiêu chuẩn)", ""),
            ('GREY', "Xám bạc công nghiệp", ""),
            ('DARK', "Xám đen", ""),
        ],
        default='WHITE'
    )

    add_pipes: bpy.props.BoolProperty(name="Tạo ống đồng & hộp van", default=True)
    array_count: bpy.props.IntProperty(name="Số lượng xếp dãy", default=1, min=1, max=20, description="Tạo nhanh cả dàn cục nóng nối tiếp nhau")
    array_spacing: bpy.props.FloatProperty(name="Khoảng cách dãy", default=0.18, min=0.02, max=2.0, unit='LENGTH')

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        box = layout.box()
        box.label(text="Kiểu Dáng & Kích Thước:", icon='MOD_BUILD')
        box.prop(self, "unit_style")
        if self.unit_style == 'INDUSTRIAL_VRV_TOP':
            box.prop(self, "top_fan_count")
            box.prop(self, "top_fan_rows")
            box.prop(self, "auto_scale_vrv")
        elif self.unit_style == 'COMMERCIAL_2FAN':
            box.prop(self, "front_fan_count")
            box.prop(self, "auto_scale_vrv")

        box.prop(self, "width")
        box.prop(self, "depth")
        box.prop(self, "height")
        box.prop(self, "body_color")

        box2 = layout.box()
        box2.label(text="Chi Tiết Cánh Quạt & Lồng Quạt:", icon='FORCE_VORTEX')
        box2.prop(self, "blade_count")
        box2.prop(self, "blade_pitch")
        box2.prop(self, "grill_style")

        box3 = layout.box()
        box3.label(text="Giá Đỡ, Ống Đồng & Xếp Dãy:", icon='MOD_ARRAY')
        box3.prop(self, "mount_type")
        box3.prop(self, "add_pipes")
        box3.prop(self, "array_count")
        if self.array_count > 1:
            box3.prop(self, "array_spacing")

    def execute(self, context):
        mesh = bpy.data.meshes.new("AC_Outdoor_Unit")
        obj = bpy.data.objects.new("AC_Outdoor_Unit", mesh)
        context.collection.objects.link(obj)

        obj.location = context.scene.cursor.location.copy()
        setup_ac_materials(obj, self.body_color)

        bm = bmesh.new()
        step_x = self.width + self.array_spacing

        for i in range(self.array_count):
            unit_offset = Vector((i * step_x, 0.0, 0.0))
            build_single_ac_unit(bm, self, offset=unit_offset)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()

        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        context.view_layer.objects.active = obj

        return {'FINISHED'}


# =====================================================================
# GIAO DIỆN N-PANEL (SIDEBAR) - TƯƠNG THÍCH BLENDER 5.2
# =====================================================================
class VIEW3D_PT_ac_generator_panel(bpy.types.Panel):
    bl_label = "Tạo Cục Nóng Máy Lạnh"
    bl_idname = "VIEW3D_PT_ac_generator_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "AC Gen"

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.scale_y = 1.35

        op1 = col.operator("mesh.add_ac_outdoor_unit", text="1. Cục Nóng Dân Dụng (1 Quạt)", icon='HOME')
        op1.unit_style = 'RESIDENTIAL_1FAN'
        op1.width, op1.depth, op1.height = 0.84, 0.34, 0.58
        op1.grill_style = 'RADIAL_SWIRL'
        op1.mount_type = 'WALL_BRACKET'
        op1.body_color = 'WHITE'
        op1.array_count = 1

        col.separator()
        op2 = col.operator("mesh.add_ac_outdoor_unit", text="2. Cục Nóng Công Nghiệp (2 Quạt)", icon='MOD_ARRAY')
        op2.unit_style = 'COMMERCIAL_2FAN'
        op2.front_fan_count = 2
        op2.width, op2.depth, op2.height = 0.96, 0.42, 1.36
        op2.grill_style = 'RADIAL_SWIRL'
        op2.mount_type = 'FLOOR_STAND'
        op2.body_color = 'GREY'
        op2.array_count = 1

        col.separator()
        op3 = col.operator("mesh.add_ac_outdoor_unit", text="3. Cục Nóng VRV Xí Nghiệp (Đơn/Đôi)", icon='CUBE')
        op3.unit_style = 'INDUSTRIAL_VRV_TOP'
        op3.top_fan_count = 2
        op3.top_fan_rows = 1
        op3.width, op3.depth, op3.height = 1.36, 0.78, 1.68
        op3.grill_style = 'INDUSTRIAL_CAGE'
        op3.mount_type = 'INDUSTRIAL_RAIL'
        op3.body_color = 'WHITE'
        op3.array_count = 1

        col.separator()
        op4 = col.operator("mesh.add_ac_outdoor_unit", text="4. Cụm Chiller Xí Nghiệp Lớn (2x4 Quạt)", icon='SCENE_DATA')
        op4.unit_style = 'INDUSTRIAL_VRV_TOP'
        op4.top_fan_count = 4
        op4.top_fan_rows = 2
        op4.width, op4.depth, op4.height = 2.72, 1.44, 1.85
        op4.grill_style = 'INDUSTRIAL_CAGE'
        op4.mount_type = 'INDUSTRIAL_RAIL'
        op4.body_color = 'GREY'
        op4.array_count = 1

        layout.separator()
        box = layout.box()
        box.label(text="Mẹo: Nhấn F9 để tăng Số quạt đỉnh", icon='INFO')
        box.label(text="(1-12 quạt ngang x 1-4 hàng sâu)")


def menu_func(self, context):
    self.layout.operator(MESH_OT_add_ac_outdoor_unit.bl_idname, icon='FORCE_VORTEX')


classes = (
    MESH_OT_add_ac_outdoor_unit,
    VIEW3D_PT_ac_generator_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_mesh_add.append(menu_func)


def unregister():
    bpy.types.VIEW3D_MT_mesh_add.remove(menu_func)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()