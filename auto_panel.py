bl_info = {
    "name": "Quick Panel, Sockets & PCB Generator (For Normal & ID Bake)",
    "author": "AI Assistant",
    "version": (1, 3, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > BakeGen",
    "description": "Tạo nhanh bảng ổ cắm, tủ điện, bo mạch PCB kèm Auto Mark Sharp & Auto ID Color để Bake Normal/ID",
    "category": "Mesh",
}

import bpy
import bmesh
import random
import math
from mathutils import Vector


# =====================================================================
# BẢNG MÀU ID CHUẨN (TƯƠNG PHẢN CAO ĐỂ BAKE ID MAP TRONG PAINTER/TOOLBAG)
# =====================================================================

ID_PALETTE = {
    'BASE_METAL':    ("ID_01_Base_Metal",    (0.35, 0.42, 0.50, 1.0)),  # Xám xanh: Vỏ tủ kim loại
    'PCB_BOARD':     ("ID_02_PCB_Board",     (0.04, 0.48, 0.18, 1.0)),  # Xanh lá: Đế bo mạch PCB
    'PLASTIC_DARK':  ("ID_03_Plastic_Dark",  (0.16, 0.12, 0.32, 1.0)),  # Tím than: Nhựa đen (Aptomat, IC, Núm vặn)
    'PLASTIC_WHITE': ("ID_04_Plastic_White", (0.10, 0.85, 0.92, 1.0)),  # Xanh Cyan: Nhựa trắng (Ổ cắm JST, Rơ-le)
    'CHROME_METAL':  ("ID_05_Chrome_Metal",  (0.92, 0.92, 0.95, 1.0)),  # Trắng bạc: Ốc vít, Tản nhiệt, Vỏ RCA, Thanh ray
    'COPPER_GOLD':   ("ID_06_Copper_Gold",   (0.96, 0.56, 0.08, 1.0)),  # Vàng đồng: Chân kim, Busbar, Mạch đồng
    'RED_ACCENT':    ("ID_07_Red_Accent",    (0.95, 0.10, 0.15, 1.0)),  # Đỏ tươi: Lõi RCA Đỏ, Cần gạt tổng, Đèn LED
    'YELLOW_LABEL':  ("ID_08_Yellow_Label",  (0.98, 0.86, 0.05, 1.0)),  # Vàng tươi: Nhãn bọc đầu dây, Tụ hóa
    'WIRE_A':        ("ID_09_Wire_Magenta",  (0.90, 0.15, 0.75, 1.0)),  # Hồng tím: Dây điện nhóm 1
    'WIRE_B':        ("ID_10_Wire_Lime",     (0.35, 0.95, 0.15, 1.0)),  # Xanh chuối: Dây điện nhóm 2
    'WIRE_C':        ("ID_11_Wire_Blue",     (0.12, 0.35, 0.96, 1.0)),  # Xanh dương: Dây điện nhóm 3
    'HOLE_DARK':     ("ID_12_Hole_Cavity",   (0.03, 0.03, 0.03, 1.0)),  # Đen sâu: Lòng lỗ cắm âm
}


class BakeStyleContext:
    """Quản lý gán Material ID, Vertex Color ID và Mark Sharp cạnh cứng"""
    def __init__(self, obj, bm, use_id_materials=True, use_vertex_color=True, auto_sharp=True):
        self.obj = obj
        self.bm = bm
        self.use_id_materials = use_id_materials
        self.use_vertex_color = use_vertex_color
        self.auto_sharp = auto_sharp
        self.mat_slot_map = {}
        self.vcol_layer = None

        if self.use_vertex_color:
            layer_name = "Bake_ID_Color"
            self.vcol_layer = bm.loops.layers.color.get(layer_name)
            if self.vcol_layer is None:
                self.vcol_layer = bm.loops.layers.color.new(layer_name)

        if self.use_id_materials:
            self._ensure_materials()

    def _ensure_materials(self):
        me = self.obj.data
        existing = {m.name: idx for idx, m in enumerate(me.materials) if m is not None}

        for key, (mat_name, rgba) in ID_PALETTE.items():
            if mat_name in existing:
                self.mat_slot_map[key] = existing[mat_name]
                mat = me.materials[existing[mat_name]]
            else:
                mat = bpy.data.materials.get(mat_name)
                if mat is None:
                    mat = bpy.data.materials.new(name=mat_name)
                me.materials.append(mat)
                slot_idx = len(me.materials) - 1
                existing[mat_name] = slot_idx
                self.mat_slot_map[key] = slot_idx

            # Gán màu hiển thị trực tiếp trong Viewport & Base Color trong Shader
            mat.diffuse_color = rgba
            mat.roughness = 0.4
            if mat.use_nodes and mat.node_tree:
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf and "Base Color" in bsdf.inputs:
                    bsdf.inputs["Base Color"].default_value = rgba

    def style_faces(self, faces, id_key, is_smooth=False):
        """Gán màu ID (Material + Vertex Color) và chế độ Smooth cho danh sách Face"""
        if not faces:
            return
        _, rgba = ID_PALETTE.get(id_key, ID_PALETTE['PLASTIC_DARK'])
        mat_idx = self.mat_slot_map.get(id_key, 0)

        for f in faces:
            if not f.is_valid:
                continue
            f.smooth = is_smooth
            if self.use_id_materials:
                f.material_index = mat_idx
            if self.vcol_layer is not None:
                for loop in f.loops:
                    loop[self.vcol_layer] = rgba

    def mark_edges_sharp(self, edges, sharp=True):
        """Đánh dấu Mark Sharp (edge.smooth = False) cho danh sách cạnh"""
        if not self.auto_sharp:
            return
        smooth_val = not sharp
        for e in edges:
            if e.is_valid:
                e.smooth = smooth_val


# =====================================================================
# HỆ TỌA ĐỘ CỤC BỘ TRÊN FACE & HÀM VẼ HÌNH HỌC CƠ BẢN (TỐI ƯU BAKE)
# =====================================================================

class FaceFrame:
    """Lưu trữ hệ trục tọa độ 2D/3D bám theo từng Face"""
    def __init__(self, face):
        self.normal = face.normal.normalized()
        up_ref = Vector((0.0, 0.0, 1.0))
        if abs(self.normal.dot(up_ref)) > 0.92:
            longest_edge = max(face.edges, key=lambda e: e.calc_length())
            self.x_axis = (longest_edge.verts[1].co - longest_edge.verts[0].co).normalized()
            self.y_axis = self.normal.cross(self.x_axis).normalized()
        else:
            self.x_axis = up_ref.cross(self.normal).normalized()
            self.y_axis = self.normal.cross(self.x_axis).normalized()

        c = face.calc_center_median()
        us, vs = [], []
        for v in face.verts:
            d = v.co - c
            us.append(d.dot(self.x_axis))
            vs.append(d.dot(self.y_axis))

        min_u, max_u = min(us), max(us)
        min_v, max_v = min(vs), max(vs)

        self.width = max_u - min_u
        self.height = max_v - min_v
        self.center = c + ((min_u + max_u) * 0.5) * self.x_axis + ((min_v + max_v) * 0.5) * self.y_axis

    def to_world(self, u, v, w):
        return self.center + (u * self.x_axis) + (v * self.y_axis) + (w * self.normal)


def add_tapered_box(bm, frame, sctx, cx, cy, z_base, w, h, depth, slope=0.15, id_key='PLASTIC_DARK', cap_bottom=False):
    """Tạo khối hộp vát cạnh, tự động Mark Sharp toàn bộ 12 cạnh cứng và gán ID Color"""
    if w <= 1e-5 or h <= 1e-5 or abs(depth) <= 1e-5:
        return []

    hw, hh = w * 0.5, h * 0.5
    inset_w = min(hw * 0.82, abs(depth) * slope + hw * 0.06)
    inset_h = min(hh * 0.82, abs(depth) * slope + hh * 0.06)
    tw, th = hw - inset_w, hh - inset_h

    b_coords = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    t_coords = [(-tw, -th), (tw, -th), (tw, th), (-tw, th)]

    b_verts = [bm.verts.new(frame.to_world(cx + u, cy + v, z_base)) for u, v in b_coords]
    t_verts = [bm.verts.new(frame.to_world(cx + u, cy + v, z_base + depth)) for u, v in t_coords]

    faces = []
    for i in range(4):
        ni = (i + 1) % 4
        if depth >= 0:
            f = bm.faces.new((b_verts[i], b_verts[ni], t_verts[ni], t_verts[i]))
        else:
            f = bm.faces.new((b_verts[ni], b_verts[i], t_verts[i], t_verts[ni]))
        faces.append(f)

    top_f = bm.faces.new(t_verts if depth >= 0 else list(reversed(t_verts)))
    faces.append(top_f)

    if cap_bottom:
        bot_f = bm.faces.new(list(reversed(b_verts)))
        faces.append(bot_f)

    # Gán ID Color & Mark Sharp toàn bộ cạnh của khối hộp
    sctx.style_faces(faces, id_key, is_smooth=False)
    box_edges = {e for f in faces for e in f.edges}
    sctx.mark_edges_sharp(box_edges, sharp=True)

    return faces


def add_recessed_socket_box(bm, frame, sctx, cx, cy, z_base, w, h, wall_t, rim_h, hole_depth, slope=0.15,
                            rim_id='PLASTIC_WHITE', hole_id='HOLE_DARK'):
    """Tạo ổ cắm chữ nhật có thành viền nổi (màu vỏ) và lòng lỗ khoét sâu (màu tối), tự động Mark Sharp"""
    hw, hh = max(1e-4, w * 0.5), max(1e-4, h * 0.5)
    ew = min(hw * 0.25, rim_h * slope)
    eh = min(hh * 0.25, rim_h * slope)
    ow, oh = hw - ew, hh - eh
    iw, ih = max(ow * 0.35, ow - wall_t), max(oh * 0.35, oh - wall_t)
    bw, bh = max(iw * 0.4, iw - hole_depth * slope), max(ih * 0.4, ih - hole_depth * slope)

    v_base = [bm.verts.new(frame.to_world(cx + u, cy + v, z_base))
              for u, v in [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]]
    v_rim_out = [bm.verts.new(frame.to_world(cx + u, cy + v, z_base + rim_h))
                 for u, v in [(-ow, -oh), (ow, -oh), (ow, oh), (-ow, oh)]]
    v_rim_in = [bm.verts.new(frame.to_world(cx + u, cy + v, z_base + rim_h))
                for u, v in [(-iw, -ih), (iw, -ih), (iw, ih), (-iw, ih)]]
    v_bot = [bm.verts.new(frame.to_world(cx + u, cy + v, z_base - hole_depth))
             for u, v in [(-bw, -bh), (bw, -bh), (bw, bh), (-bw, bh)]]

    rim_faces, hole_faces = [], []
    for i in range(4):
        ni = (i + 1) % 4
        rim_faces.append(bm.faces.new((v_base[i], v_base[ni], v_rim_out[ni], v_rim_out[i])))
        rim_faces.append(bm.faces.new((v_rim_out[i], v_rim_out[ni], v_rim_in[ni], v_rim_in[i])))
        hole_faces.append(bm.faces.new((v_rim_in[i], v_rim_in[ni], v_bot[ni], v_bot[i])))

    hole_faces.append(bm.faces.new(v_bot))

    sctx.style_faces(rim_faces, rim_id, is_smooth=False)
    sctx.style_faces(hole_faces, hole_id, is_smooth=False)

    all_edges = {e for f in (rim_faces + hole_faces) for e in f.edges}
    sctx.mark_edges_sharp(all_edges, sharp=True)

    return (iw * 2.0, ih * 2.0, z_base - hole_depth)


def add_lathe_profile(bm, frame, sctx, cx, cy, z_base, profile, segs=16, default_id='CHROME_METAL', cap_id=None):
    """
    Hàm tiện tròn xoay (Lathe):
    - Cho phép gán mã màu ID riêng cho từng bậc (r, z, seg_id).
    - Tự động Smooth mặt trụ tròn nhưng Mark Sharp tại tất cả các đường vành tròn chuyển bậc!
    """
    rings = []
    for item in profile:
        r, z = item[0], item[1]
        r_safe = max(1e-5, r)
        ring = []
        for s in range(segs):
            ang = (2.0 * math.pi * s) / segs
            u = cx + math.cos(ang) * r_safe
            v = cy + math.sin(ang) * r_safe
            ring.append(bm.verts.new(frame.to_world(u, v, z_base + z)))
        rings.append(ring)

    # Đánh dấu các cạnh dọc (longitudinal) là Smooth, còn các cạnh vòng tròn (ring) tại điểm gãy là Sharp
    for i in range(len(rings) - 1):
        r1, r2 = rings[i], rings[i + 1]
        z1, z2 = profile[i][1], profile[i + 1][1]
        seg_id = profile[i][2] if len(profile[i]) > 2 else default_id
        is_flat_step = abs(z1 - z2) < 1e-5

        band_faces = []
        ring_edges_1, ring_edges_2, side_edges = [], [], []

        for s in range(segs):
            ns = (s + 1) % segs
            f = bm.faces.new((r1[s], r1[ns], r2[ns], r2[s]))
            band_faces.append(f)

            e_bot = bm.edges.get((r1[s], r1[ns]))
            e_top = bm.edges.get((r2[s], r2[ns]))
            e_side = bm.edges.get((r1[s], r2[s]))
            if e_bot:
                ring_edges_1.append(e_bot)
            if e_top:
                ring_edges_2.append(e_top)
            if e_side:
                side_edges.append(e_side)

        # Mặt bậc ngang để Flat, mặt ống trụ để Smooth
        sctx.style_faces(band_faces, seg_id, is_smooth=(not is_flat_step))
        sctx.mark_edges_sharp(side_edges, sharp=False)      # Cạnh dọc ống trụ luôn mượt
        sctx.mark_edges_sharp(ring_edges_1, sharp=True)     # Vành tròn chuyển bậc luôn Sharp
        sctx.mark_edges_sharp(ring_edges_2, sharp=True)

    # Nắp đáy/đỉnh ở vòng cuối cùng
    f_cap = bm.faces.new(rings[-1])
    final_cap_id = cap_id if cap_id else (profile[-1][2] if len(profile[-1]) > 2 else default_id)
    sctx.style_faces([f_cap], final_cap_id, is_smooth=False)
    sctx.mark_edges_sharp(f_cap.edges, sharp=True)


def add_frame_border(bm, frame, sctx, cx, cy, z_base, w, h, thickness, depth, slope=0.15, id_key='BASE_METAL'):
    t = min(thickness, w * 0.25, h * 0.25)
    add_tapered_box(bm, frame, sctx, cx, cy + (h - t) * 0.5, z_base, w, t, depth, slope, id_key=id_key)
    add_tapered_box(bm, frame, sctx, cx, cy - (h - t) * 0.5, z_base, w, t, depth, slope, id_key=id_key)
    inner_h = h - 2.0 * t
    if inner_h > 0:
        add_tapered_box(bm, frame, sctx, cx - (w - t) * 0.5, cy, z_base, t, inner_h, depth, slope, id_key=id_key)
        add_tapered_box(bm, frame, sctx, cx + (w - t) * 0.5, cy, z_base, t, inner_h, depth, slope, id_key=id_key)


def add_cylinder(bm, frame, sctx, cx, cy, z_base, radius, depth, segs=12, slope=0.15,
                 hollow=False, id_key='CHROME_METAL', cap_id=None):
    if radius <= 1e-5 or abs(depth) <= 1e-5:
        return
    r_top = max(radius * 0.2, radius - abs(depth) * slope - radius * 0.08)
    if hollow:
        r_in = r_top * 0.55
        r_bot = r_in * 0.72
        profile = [
            (radius, 0.0, id_key),
            (r_top, depth, id_key),
            (r_in, depth, 'HOLE_DARK'),
            (r_bot, -abs(depth) * 0.35, 'HOLE_DARK')
        ]
        add_lathe_profile(bm, frame, sctx, cx, cy, z_base, profile, segs=segs, default_id=id_key, cap_id='HOLE_DARK')
    else:
        profile = [(radius, 0.0, id_key), (r_top, depth, id_key)]
        add_lathe_profile(bm, frame, sctx, cx, cy, z_base, profile, segs=segs, default_id=id_key, cap_id=cap_id)


def eval_bezier(p0, p1, p2, p3, t):
    u = 1.0 - t
    return (u**3)*p0 + 3*(u**2)*t*p1 + 3*u*(t**2)*p2 + (t**3)*p3


def add_bezier_wire(bm, frame, sctx, p0, p1, p2, p3, radius, steps=10, ring_segs=8,
                    sleeve_ratio=0.0, wire_id='WIRE_A', sleeve_id='YELLOW_LABEL'):
    """
    Tạo dây điện uốn cong:
    - Tự động tách màu ID riêng cho phần ống bọc nhãn vàng (sleeve_id) và phần thân dây (wire_id).
    - Tự động Mark Sharp tại 2 đầu mút dây và vòng ranh giới giữa nhãn vàng với dây điện!
    """
    if radius <= 1e-5:
        return
    pts = [eval_bezier(p0, p1, p2, p3, i / steps) for i in range(steps + 1)]
    rings = []
    is_sleeve_ring = []

    for idx, pt in enumerate(pts):
        diff = (pts[idx + 1] - pt) if idx < steps else (pt - pts[idx - 1])
        tangent = diff.normalized() if diff.length > 1e-6 else Vector((1, 0, 0))
        up = Vector((0, 0, 1)) if abs(tangent.z) < 0.9 else Vector((1, 0, 0))
        binorm = tangent.cross(up).normalized()
        norm = binorm.cross(tangent).normalized()

        in_sleeve = (sleeve_ratio > 0 and (idx / steps) <= sleeve_ratio)
        is_sleeve_ring.append(in_sleeve)
        r = radius * 1.35 if in_sleeve else radius

        ring = []
        for s in range(ring_segs):
            ang = (2.0 * math.pi * s) / ring_segs
            offset = (math.cos(ang) * binorm + math.sin(ang) * norm) * r
            local_p = pt + offset
            ring.append(bm.verts.new(frame.to_world(local_p.x, local_p.y, local_p.z)))
        rings.append(ring)

    for i in range(steps):
        r1, r2 = rings[i], rings[i + 1]
        seg_in_sleeve = is_sleeve_ring[i] and is_sleeve_ring[i + 1]
        seg_Transition = (is_sleeve_ring[i] != is_sleeve_ring[i + 1])
        seg_faces = []
        long_edges = []
        ring_edges_between = []

        for s in range(ring_segs):
            ns = (s + 1) % ring_segs
            f = bm.faces.new((r1[s], r1[ns], r2[ns], r2[s]))
            seg_faces.append(f)

            e_long = bm.edges.get((r1[s], r2[s]))
            if e_long:
                long_edges.append(e_long)
            e_ring = bm.edges.get((r1[s], r1[ns]))
            if e_ring:
                ring_edges_between.append(e_ring)

        chosen_id = sleeve_id if seg_in_sleeve else wire_id
        sctx.style_faces(seg_faces, chosen_id, is_smooth=True)
        sctx.mark_edges_sharp(long_edges, sharp=False)
        # Chỉ Mark Sharp tại đúng vòng khấc chuyển từ ống nhãn vàng sang thân dây
        sctx.mark_edges_sharp(ring_edges_between, sharp=(i == 0 or seg_Transition))

    # Bịt 2 đầu dây và Mark Sharp vòng nắp
    cap0 = bm.faces.new(list(reversed(rings[0])))
    cap1 = bm.faces.new(rings[-1])
    sctx.style_faces([cap0], sleeve_id if is_sleeve_ring[0] else wire_id, is_smooth=False)
    sctx.style_faces([cap1], wire_id, is_smooth=False)
    sctx.mark_edges_sharp(cap0.edges, sharp=True)
    sctx.mark_edges_sharp(cap1.edges, sharp=True)


# =====================================================================
# THƯ VIỆN LINH KIỆN CHI TIẾT (CÓ PHÂN TÁCH ID COLOR TỪNG BỘ PHẬN)
# =====================================================================

def add_phillips_screw(bm, frame, sctx, cx, cy, z_base, radius, height, slope=0.18, id_key='CHROME_METAL'):
    if radius <= 1e-5:
        return
    add_cylinder(bm, frame, sctx, cx, cy, z_base, radius, height, segs=12, slope=slope * 1.2, id_key=id_key)
    slot_len = radius * 1.25
    slot_w = radius * 0.28
    slot_d = -height * 0.55
    add_tapered_box(bm, frame, sctx, cx, cy, z_base + height, slot_len, slot_w, slot_d, slope * 0.5, id_key='HOLE_DARK')
    add_tapered_box(bm, frame, sctx, cx, cy, z_base + height, slot_w, slot_len, slot_d, slope * 0.5, id_key='HOLE_DARK')


def add_barrier_terminal(bm, frame, sctx, cx, cy, z_base, w, h, depth, poles=3, slope=0.15, is_horz=True):
    """Cầu đấu ốc vặn: Đế nhựa đen (PLASTIC_DARK) + Bản cực đồng (COPPER_GOLD) + Ốc vít bạc (CHROME_METAL)"""
    poles = max(2, poles)
    base_h = depth * 0.28
    add_tapered_box(bm, frame, sctx, cx, cy, z_base, w, h, base_h, slope, id_key='PLASTIC_DARK')

    if is_horz:
        back_t = h * 0.18
        add_tapered_box(bm, frame, sctx, cx, cy + (h - back_t) * 0.5, z_base + base_h, w, back_t, depth * 0.72, slope, id_key='PLASTIC_DARK')
        wall_t = min(w * 0.08, (w / poles) * 0.22)
        bay_step = (w - wall_t) / poles
        start_x = cx - w * 0.5 + wall_t * 0.5
        for i in range(poles + 1):
            wx = start_x + i * bay_step
            add_tapered_box(bm, frame, sctx, wx, cy, z_base + base_h, wall_t, h * 0.96, depth * 0.75, slope, id_key='PLASTIC_DARK')
        for i in range(poles):
            bx = start_x + (i + 0.5) * bay_step
            by = cy - back_t * 0.25
            bay_w, bay_h = (bay_step - wall_t) * 0.85, (h - back_t) * 0.78
            add_tapered_box(bm, frame, sctx, bx, by, z_base + base_h, bay_w, bay_h, depth * 0.18, slope, id_key='COPPER_GOLD')
            sr = min(bay_w, bay_h) * 0.38
            add_phillips_screw(bm, frame, sctx, bx, by, z_base + base_h + depth * 0.18, sr, depth * 0.38, slope, id_key='CHROME_METAL')
    else:
        back_t = w * 0.18
        add_tapered_box(bm, frame, sctx, cx - (w - back_t) * 0.5, cy, z_base + base_h, back_t, h, depth * 0.72, slope, id_key='PLASTIC_DARK')
        wall_t = min(h * 0.08, (h / poles) * 0.22)
        bay_step = (h - wall_t) / poles
        start_y = cy - h * 0.5 + wall_t * 0.5
        for i in range(poles + 1):
            wy = start_y + i * bay_step
            add_tapered_box(bm, frame, sctx, cx, wy, z_base + base_h, w * 0.96, wall_t, depth * 0.75, slope, id_key='PLASTIC_DARK')
        for i in range(poles):
            bx = cx + back_t * 0.25
            by = start_y + (i + 0.5) * bay_step
            bay_w, bay_h = (w - back_t) * 0.78, (bay_step - wall_t) * 0.85
            add_tapered_box(bm, frame, sctx, bx, by, z_base + base_h, bay_w, bay_h, depth * 0.18, slope, id_key='COPPER_GOLD')
            sr = min(bay_w, bay_h) * 0.38
            add_phillips_screw(bm, frame, sctx, bx, by, z_base + base_h + depth * 0.18, sr, depth * 0.38, slope, id_key='CHROME_METAL')


def add_jst_pin_header(bm, frame, sctx, cx, cy, z_base, w, h, depth, pins=4, slope=0.15):
    """Ổ cắm JST: Khung nhựa trắng (PLASTIC_WHITE) + Lòng lỗ đen (HOLE_DARK) + Chân kim đồng (COPPER_GOLD)"""
    pins = max(2, pins)
    is_horz = w >= h
    wall_t = min(w, h) * 0.16
    rim_h = depth * 0.35
    hole_d = depth * 0.45
    inner_w, inner_h, bot_z = add_recessed_socket_box(
        bm, frame, sctx, cx, cy, z_base, w, h, wall_t, rim_h, hole_d, slope,
        rim_id='PLASTIC_WHITE', hole_id='HOLE_DARK'
    )

    pin_h = hole_d + rim_h * 0.75
    if is_horz:
        notch_w = w * 0.15
        add_tapered_box(bm, frame, sctx, cx - w * 0.22, cy + h * 0.38, z_base + rim_h, notch_w, wall_t * 0.7, depth * 0.12, slope, id_key='PLASTIC_WHITE')
        add_tapered_box(bm, frame, sctx, cx + w * 0.22, cy + h * 0.38, z_base + rim_h, notch_w, wall_t * 0.7, depth * 0.12, slope, id_key='PLASTIC_WHITE')
        pin_size = min(inner_w / (pins * 1.8), inner_h * 0.38)
        span = inner_w * 0.76
        for p in range(pins):
            t = (p / (pins - 1) - 0.5) if pins > 1 else 0.0
            add_tapered_box(bm, frame, sctx, cx + t * span, cy, bot_z, pin_size, pin_size, pin_h, slope * 0.6, id_key='COPPER_GOLD')
    else:
        pin_size = min(inner_h / (pins * 1.8), inner_w * 0.38)
        span = inner_h * 0.76
        for p in range(pins):
            t = (p / (pins - 1) - 0.5) if pins > 1 else 0.0
            add_tapered_box(bm, frame, sctx, cx, cy + t * span, bot_z, pin_size, pin_size, pin_h, slope * 0.6, id_key='COPPER_GOLD')


def add_rca_jack(bm, frame, sctx, cx, cy, z_base, radius, depth, slope=0.15, core_id='RED_ACCENT'):
    """Giắc bông sen RCA: Đế nhựa đen + Vỏ kim loại Chrome + Vòng lõi Đỏ/Trắng + Lòng lỗ đen"""
    if radius <= 1e-5:
        return
    r = radius
    d = depth * 1.15
    profile = [
        (r * 1.00, 0.0, 'PLASTIC_DARK'),
        (r * 0.90, d * 0.18, 'PLASTIC_DARK'),
        (r * 0.76, d * 0.18, 'CHROME_METAL'),
        (r * 0.68, d * 0.78, 'CHROME_METAL'),
        (r * 0.56, d * 0.78, core_id),
        (r * 0.50, d * 1.00, core_id),
        (r * 0.32, d * 1.00, 'HOLE_DARK'),
        (r * 0.18, -d * 0.45, 'HOLE_DARK'),
    ]
    add_lathe_profile(bm, frame, sctx, cx, cy, z_base, profile, segs=18, default_id='CHROME_METAL', cap_id='HOLE_DARK')
    add_tapered_box(bm, frame, sctx, cx, cy + r * 0.70, z_base + d * 0.35, r * 0.25, r * 0.22, d * 0.35, slope, id_key='CHROME_METAL')


def add_audio_35mm_hole(bm, frame, sctx, cx, cy, z_base, radius, depth, rim_id='CHROME_METAL'):
    """Lỗ cắm giắc 3.5mm hoặc lỗ đèn LED: Viền kim loại/đỏ + Lòng lỗ đen"""
    if radius <= 1e-5:
        return
    r = radius
    d = depth
    profile = [
        (r * 1.00, 0.0, rim_id),
        (r * 0.88, d * 0.22, rim_id),
        (r * 0.65, d * 0.22, 'HOLE_DARK'),
        (r * 0.42, -d * 0.65, 'HOLE_DARK'),
    ]
    add_lathe_profile(bm, frame, sctx, cx, cy, z_base, profile, segs=14, default_id=rim_id, cap_id='HOLE_DARK')


def add_rotary_knob(bm, frame, sctx, cx, cy, z_base, radius, depth, slope=0.15, indicator_dir=0):
    """Núm vặn Volume: Hốc âm tối + Thân núm nhựa đen + Vạch chỉ hướng trắng"""
    if radius <= 1e-5:
        return
    r = radius
    d = depth
    profile = [
        (r * 1.05, 0.0, 'HOLE_DARK'),
        (r * 0.92, -d * 0.22, 'HOLE_DARK'),
        (r * 0.74, -d * 0.22, 'PLASTIC_DARK'),
        (r * 0.72, 0.0, 'PLASTIC_DARK'),
        (r * 0.62, d * 0.78, 'PLASTIC_DARK'),
    ]
    add_lathe_profile(bm, frame, sctx, cx, cy, z_base, profile, segs=16, default_id='PLASTIC_DARK', cap_id='PLASTIC_DARK')
    if indicator_dir % 2 == 0:
        add_tapered_box(bm, frame, sctx, cx, cy, z_base + d * 0.78, r * 0.95, r * 0.22, -d * 0.28, slope * 0.6, id_key='PLASTIC_WHITE')
    else:
        add_tapered_box(bm, frame, sctx, cx, cy, z_base + d * 0.78, r * 0.22, r * 0.95, -d * 0.28, slope * 0.6, id_key='PLASTIC_WHITE')


def add_slide_switch(bm, frame, sctx, cx, cy, z_base, w, h, depth, slope=0.15, pos_shift=-0.22):
    """Công tắc gạt: Hốc âm (HOLE_DARK) + Cần gạt đen (PLASTIC_DARK) + Đỉnh gạt đỏ/trắng"""
    is_horz = w >= h
    add_tapered_box(bm, frame, sctx, cx, cy, z_base, w, h, -depth * 0.35, slope, id_key='HOLE_DARK')
    if is_horz:
        knob_w, knob_h = w * 0.42, h * 0.76
        kx, ky = cx + w * pos_shift, cy
        add_tapered_box(bm, frame, sctx, kx, ky, z_base - depth * 0.35, knob_w, knob_h, depth * 0.95, slope, id_key='PLASTIC_DARK')
        add_tapered_box(bm, frame, sctx, kx, ky, z_base + depth * 0.60, knob_w * 0.35, knob_h * 0.85, depth * 0.15, slope, id_key='RED_ACCENT')
    else:
        knob_w, knob_h = w * 0.76, h * 0.42
        kx, ky = cx, cy + h * pos_shift
        add_tapered_box(bm, frame, sctx, kx, ky, z_base - depth * 0.35, knob_w, knob_h, depth * 0.95, slope, id_key='PLASTIC_DARK')
        add_tapered_box(bm, frame, sctx, kx, ky, z_base + depth * 0.60, knob_w * 0.85, knob_h * 0.35, depth * 0.15, slope, id_key='RED_ACCENT')


def add_knockout_stamp(bm, frame, sctx, cx, cy, z_base, radius, depth, slope=0.15):
    if radius <= 1e-5:
        return
    r = radius
    d = depth * 0.18
    profile = [
        (r * 1.00, 0.0, 'BASE_METAL'),
        (r * 0.92, -d, 'HOLE_DARK'),
        (r * 0.82, -d, 'BASE_METAL'),
        (r * 0.78, 0.0, 'BASE_METAL'),
        (r * 0.58, 0.0, 'BASE_METAL'),
        (r * 0.54, -d * 0.8, 'HOLE_DARK'),
        (r * 0.46, -d * 0.8, 'BASE_METAL'),
        (r * 0.42, 0.0, 'BASE_METAL'),
    ]
    add_lathe_profile(bm, frame, sctx, cx, cy, z_base, profile, segs=16, default_id='BASE_METAL', cap_id='BASE_METAL')


# =====================================================================
# 4 BỘ THIẾT KẾ TỰ ĐỘNG (KÈM GÁN ID COLOR & AUTO MARK SHARP)
# =====================================================================

def generate_io_socket_panel(bm, frame, sctx, props, rng):
    W = frame.width * (1.0 - props.margin)
    H = frame.height * (1.0 - props.margin)
    D = min(W, H) * 0.095 * props.depth_scale
    slope = props.slope
    comp = props.complexity
    var = props.variation

    hole_r = min(W, H) * 0.026
    use_screws_corner = rng.random() < (0.4 * var)
    for sx in (-1, 1):
        for sy in (-1, 1):
            if use_screws_corner:
                add_phillips_screw(bm, frame, sctx, sx * W * 0.45, sy * H * 0.44, 0.0, hole_r * 1.1, D * 0.32, slope, id_key='CHROME_METAL')
            else:
                add_audio_35mm_hole(bm, frame, sctx, sx * W * 0.45, sy * H * 0.44, 0.0, hole_r, D * 0.5, rim_id='BASE_METAL')

    if props.add_border:
        bt = min(W, H) * 0.025
        add_frame_border(bm, frame, sctx, 0, 0, 0, W, H, bt, D * 0.35, slope, id_key='BASE_METAL')
        W -= bt * 2.4
        H -= bt * 2.4

    inner_w, inner_h = W * 0.88, H * 0.84

    if comp < 0.25:
        num_rows = 1 if inner_w > inner_h * 1.1 else 2
    elif comp < 0.65:
        num_rows = 2
    elif comp < 0.88:
        num_rows = 3
    else:
        num_rows = 4

    row_weights = [rng.uniform(1.0 - 0.35 * var, 1.0 + 0.35 * var) for _ in range(num_rows)]
    total_rw = sum(row_weights)
    row_heights = [(rw / total_rw) * inner_h for rw in row_weights]

    module_types = ['BARRIER', 'JST_BANK', 'RCA_GROUP', 'KNOB_GROUP', 'SWITCH_BANK', 'JACK35_BANK']

    curr_y = inner_h * 0.5
    for r_idx in range(num_rows):
        rh = row_heights[r_idx]
        cy = curr_y - rh * 0.5
        curr_y -= rh

        min_cols = max(1, int(1 + comp * 3.0))
        max_cols = max(2, int(2 + comp * 4.5))
        num_cols = rng.randint(min_cols, max_cols)

        col_weights = [rng.uniform(0.7, 1.5) for _ in range(num_cols)]
        total_cw = sum(col_weights)
        col_widths = [(cw / total_cw) * inner_w for cw in col_weights]

        curr_x = -inner_w * 0.5
        for c_idx in range(num_cols):
            cw = col_widths[c_idx]
            cx = curr_x + cw * 0.5
            curr_x += cw

            pad_w, pad_h = cw * 0.86, rh * 0.82
            aspect = pad_w / max(1e-5, pad_h)

            if aspect > 1.6 and rng.random() > 0.3:
                m_type = rng.choice(['BARRIER', 'JST_BANK', 'SWITCH_BANK'])
            elif aspect < 0.75 and rng.random() > 0.3:
                m_type = rng.choice(['KNOB_GROUP', 'RCA_GROUP', 'JACK35_BANK'])
            else:
                m_type = rng.choice(module_types)

            if m_type == 'BARRIER':
                is_horz = pad_w >= pad_h
                long_s, short_s = (pad_w, pad_h) if is_horz else (pad_h, pad_w)
                poles = max(2, min(8, int(long_s / max(1e-4, short_s * 0.55))))
                poles = max(2, int(poles * (0.6 + 0.6 * comp)))
                bh = min(pad_h, pad_w / poles * 1.35) if is_horz else pad_h
                bw = pad_w if is_horz else min(pad_w, pad_h / poles * 1.35)
                add_barrier_terminal(bm, frame, sctx, cx, cy, 0.0, bw, bh, D * 1.05, poles=poles, slope=slope, is_horz=is_horz)

            elif m_type == 'JST_BANK':
                sub_count = 1 if comp < 0.35 else (2 if comp < 0.75 else rng.randint(2, 3))
                pins = rng.randint(3, max(4, int(3 + comp * 5)))
                if pad_w >= pad_h * 1.3:
                    sw = pad_w / sub_count
                    for s in range(sub_count):
                        sx = cx - pad_w * 0.5 + (s + 0.5) * sw
                        jw = sw * 0.88
                        jh = min(pad_h * 0.75, jw * 0.58)
                        add_jst_pin_header(bm, frame, sctx, sx, cy, 0.0, jw, jh, D * 0.65, pins=pins, slope=slope)
                else:
                    sh = pad_h / sub_count
                    for s in range(sub_count):
                        sy = cy - pad_h * 0.5 + (s + 0.5) * sh
                        jw = pad_w * 0.88
                        jh = min(sh * 0.78, jw * 0.55)
                        add_jst_pin_header(bm, frame, sctx, cx, sy, 0.0, jw, jh, D * 0.65, pins=pins, slope=slope)
                if rng.random() < 0.65:
                    sr = min(pad_w, pad_h) * 0.14
                    add_phillips_screw(bm, frame, sctx, cx, cy + pad_h * 0.42, 0.0, sr, D * 0.32, slope)

            elif m_type == 'RCA_GROUP':
                # Phân biệt lõi nhựa Đỏ (Kênh R - RED_ACCENT) và Trắng (Kênh L - PLASTIC_WHITE)
                if comp > 0.65 and 0.75 < aspect < 1.45 and rng.random() > 0.35:
                    rca_r = min(pad_w, pad_h) * 0.20
                    for idx_x, rx in enumerate((-0.27, 0.27)):
                        c_id = 'PLASTIC_WHITE' if idx_x == 0 else 'RED_ACCENT'
                        for ry in (-0.27, 0.27):
                            add_rca_jack(bm, frame, sctx, cx + rx * pad_w, cy + ry * pad_h, 0.0, rca_r, D * 1.1, slope, core_id=c_id)
                    add_phillips_screw(bm, frame, sctx, cx, cy, 0.0, rca_r * 0.52, D * 0.35, slope)
                else:
                    is_horz = pad_w >= pad_h
                    rca_r = min(pad_w * (0.22 if is_horz else 0.36), pad_h * (0.36 if is_horz else 0.22))
                    if is_horz:
                        add_rca_jack(bm, frame, sctx, cx - pad_w * 0.24, cy - pad_h * 0.06, 0.0, rca_r, D * 1.1, slope, core_id='RED_ACCENT')
                        add_rca_jack(bm, frame, sctx, cx + pad_w * 0.24, cy - pad_h * 0.06, 0.0, rca_r, D * 1.1, slope, core_id='PLASTIC_WHITE')
                        add_phillips_screw(bm, frame, sctx, cx, cy + pad_h * 0.30, 0.0, rca_r * 0.48, D * 0.35, slope)
                    else:
                        add_rca_jack(bm, frame, sctx, cx, cy + pad_h * 0.24, 0.0, rca_r, D * 1.1, slope, core_id='RED_ACCENT')
                        add_rca_jack(bm, frame, sctx, cx, cy - pad_h * 0.24, 0.0, rca_r, D * 1.1, slope, core_id='PLASTIC_WHITE')

            elif m_type == 'KNOB_GROUP':
                num_knobs = 2 if (comp > 0.6 and pad_w > pad_h * 1.5) else 1
                kw = pad_w / num_knobs
                for k in range(num_knobs):
                    kx = cx - pad_w * 0.5 + (k + 0.5) * kw
                    kr = min(kw, pad_h) * 0.34
                    add_rotary_knob(bm, frame, sctx, kx, cy, 0.0, kr, D * 0.68, slope, indicator_dir=rng.randint(0, 3))
                    if rng.random() < 0.7:
                        add_phillips_screw(bm, frame, sctx, kx + kw * 0.36, cy - pad_h * 0.28, 0.0, kr * 0.38, D * 0.32, slope)

            elif m_type == 'SWITCH_BANK':
                sw_count = 1 if comp < 0.5 else rng.randint(1, 2)
                for s in range(sw_count):
                    sy = cy + (s - (sw_count - 1) * 0.5) * (pad_h * 0.48)
                    sw_w = min(pad_w * 0.75, pad_h * 1.1)
                    sw_h = min(pad_h * 0.38, sw_w * 0.48)
                    shift = rng.choice([-0.22, 0.0, 0.22])
                    add_slide_switch(bm, frame, sctx, cx + pad_w * 0.08, sy, 0.0, sw_w, sw_h, D * 0.65, slope, pos_shift=shift)
                    led_r = min(pad_w, pad_h) * 0.09
                    add_audio_35mm_hole(bm, frame, sctx, cx - pad_w * 0.36, sy, 0.0, led_r, D * 0.45, rim_id='RED_ACCENT')

            else:
                j_count = max(1, min(4, int(1 + comp * 2.5)))
                step_x = pad_w / j_count
                jr = min(step_x, pad_h) * 0.30
                for j in range(j_count):
                    jx = cx - pad_w * 0.5 + (j + 0.5) * step_x
                    add_audio_35mm_hole(bm, frame, sctx, jx, cy, 0.0, jr, D * 0.65, rim_id='CHROME_METAL')


def generate_breaker_box(bm, frame, sctx, props, rng):
    W = frame.width * (1.0 - props.margin)
    H = frame.height * (1.0 - props.margin)
    D = min(W, H) * 0.08 * props.depth_scale
    slope = props.slope
    comp = props.complexity
    var = props.variation

    if props.add_border:
        border_t = min(W, H) * 0.045
        add_frame_border(bm, frame, sctx, 0, 0, 0, W, H, border_t, D * 1.1, slope, id_key='BASE_METAL')
        W -= border_t * 2.2
        H -= border_t * 2.2

    ko_count = rng.randint(2, 4)
    ko_r = min(W, H) * 0.055
    for k in range(ko_count):
        kx = (k / (ko_count - 1) - 0.5) * (W * 0.72) if ko_count > 1 else 0.0
        add_knockout_stamp(bm, frame, sctx, kx, -H * 0.43, 0.0, ko_r * rng.uniform(0.75, 1.15), D, slope)
        if rng.random() < 0.5 * var:
            add_knockout_stamp(bm, frame, sctx, kx, H * 0.44, 0.0, ko_r * 0.85, D, slope)

    if rng.random() < 0.45 * var:
        tube_x = -W * 0.41
        tube_y = H * rng.uniform(-0.08, 0.12)
        add_tapered_box(bm, frame, sctx, tube_x, tube_y, 0.0, W * 0.11, H * 0.42, D * 0.85, slope * 1.2, id_key='PLASTIC_WHITE')

    panel_w = W * rng.uniform(0.46, 0.56)
    panel_h = H * rng.uniform(0.72, 0.82)
    panel_y = H * rng.uniform(-0.05, 0.03) * var
    base_z = D * 0.25
    add_tapered_box(bm, frame, sctx, 0, panel_y, 0, panel_w, panel_h, base_z, slope, id_key='PLASTIC_DARK')

    top_style = rng.choice(['MAIN_BREAKER', 'MAIN_LUGS', 'BOTTOM_MAIN']) if var > 0.2 else 'MAIN_BREAKER'
    top_y = panel_y + panel_h * 0.38
    main_h = panel_h * 0.15

    if top_style == 'MAIN_BREAKER':
        add_tapered_box(bm, frame, sctx, 0, top_y, base_z, panel_w * 0.58, main_h, D * 0.65, slope, id_key='PLASTIC_DARK')
        add_tapered_box(bm, frame, sctx, 0, top_y, base_z + D * 0.65, panel_w * 0.20, main_h * 0.38, D * 0.32, slope, id_key='RED_ACCENT')
    elif top_style == 'MAIN_LUGS':
        for lx in (-panel_w * 0.28, 0.0, panel_w * 0.28):
            add_tapered_box(bm, frame, sctx, lx, top_y, base_z, panel_w * 0.16, main_h * 0.75, D * 0.45, slope, id_key='CHROME_METAL')
            add_cylinder(bm, frame, sctx, lx, top_y, base_z + D * 0.45, panel_w * 0.055, D * 0.2, 10, slope, hollow=True, id_key='CHROME_METAL')

    rows = max(3, int(3 + (comp ** 1.15) * 17))
    rows_area_h = panel_h * 0.72
    row_h = rows_area_h / rows
    start_y = panel_y + panel_h * 0.24 - row_h * 0.5

    bus_w = panel_w * 0.075
    bus_x_offset = panel_w * 0.55
    for side in (-1, 1):
        add_tapered_box(bm, frame, sctx, side * bus_x_offset, panel_y - panel_h * 0.04, 0, bus_w, rows_area_h * 0.92, base_z * 1.3, slope, id_key='COPPER_GOLD')

    wire_r = min(W * 0.012, row_h * 0.26) * props.wire_radius
    gutter_x = W * 0.42
    wire_ids = ['WIRE_A', 'WIRE_B', 'WIRE_C']

    for side in (-1, 1):
        r = 0
        while r < rows:
            roll = rng.random()
            if roll < 0.14 * var:
                cy = start_y - r * row_h
                add_tapered_box(bm, frame, sctx, side * panel_w * 0.15, cy, base_z, panel_w * 0.25, row_h * 0.7, D * 0.15, slope, id_key='COPPER_GOLD')
                r += 1
                continue

            span = 2 if (r + 1 < rows and roll < 0.42 * var) else 1
            cy = start_y - (r + (span - 1) * 0.5) * row_h
            bw = panel_w * 0.44
            bh = row_h * (span - 0.12)
            bx = side * (bw * 0.52)
            b_depth = D * rng.uniform(0.50, 0.62)

            add_tapered_box(bm, frame, sctx, bx, cy, base_z, bw, bh, b_depth, slope, id_key='PLASTIC_DARK')

            state_shift = rng.choice([-0.04, 0.03]) * var
            sw_x = side * (bw * (0.16 + state_shift))
            sw_id = 'RED_ACCENT' if span == 2 else 'PLASTIC_WHITE'
            add_tapered_box(bm, frame, sctx, sw_x, cy, base_z + b_depth, bw * 0.22, bh * 0.62, D * 0.32, slope, id_key=sw_id)

            for sub_r in range(span):
                sub_cy = start_y - (r + sub_r) * row_h
                add_phillips_screw(bm, frame, sctx, side * (bw * 0.82), sub_cy, base_z + b_depth * 0.6, row_h * 0.20, D * 0.18, slope, id_key='CHROME_METAL')
                add_phillips_screw(bm, frame, sctx, side * bus_x_offset, sub_cy, base_z * 1.3, bus_w * 0.35, D * 0.15, slope, id_key='CHROME_METAL')

                if rng.random() <= props.wire_density:
                    p0 = Vector((side * (panel_w * 0.48), sub_cy, base_z + b_depth * 0.4))
                    gx = side * (gutter_x - rng.uniform(0, W * 0.06))
                    p1 = Vector((side * (panel_w * 0.72), sub_cy + rng.uniform(-row_h * 0.12, row_h * 0.12), base_z + b_depth * 0.5))
                    go_up = (r < rows * 0.5) if rng.random() > 0.3 * var else (rng.random() > 0.5)
                    target_y = (H * 0.48) if go_up else (-H * 0.48)
                    p2 = Vector((gx, sub_cy, base_z + wire_r * 1.5))
                    p3 = Vector((gx, target_y, base_z + wire_r * 1.5))
                    sleeve = rng.uniform(0.25, 0.45) if rng.random() > 0.25 * var else 0.0
                    w_id = rng.choice(wire_ids)
                    add_bezier_wire(bm, frame, sctx, p0, p1, p2, p3, wire_r, steps=9, ring_segs=8, sleeve_ratio=sleeve, wire_id=w_id)

            r += span

    if props.wire_density > 0.1:
        tie_count = max(2, int(2 + comp * 3))
        for side in (-1, 1):
            for t_idx in range(tie_count):
                ty = ((t_idx + 0.5) / tie_count - 0.5) * H * 0.75
                add_tapered_box(bm, frame, sctx, side * gutter_x, ty, 0, W * 0.08, row_h * 0.32, base_z + wire_r * 3.2, slope, id_key='PLASTIC_WHITE')


def generate_din_rail_panel(bm, frame, sctx, props, rng):
    W = frame.width * (1.0 - props.margin)
    H = frame.height * (1.0 - props.margin)
    D = min(W, H) * 0.08 * props.depth_scale
    slope = props.slope
    comp = props.complexity
    var = props.variation

    if props.add_border:
        bt = min(W, H) * 0.04
        add_frame_border(bm, frame, sctx, 0, 0, 0, W, H, bt, D * 1.1, slope, id_key='BASE_METAL')
        W -= bt * 2.2
        H -= bt * 2.2

    tiers = max(1, int(1.5 + comp * 3.5))
    tier_h = H / tiers
    wire_r = min(W, H) * 0.0075 * props.wire_radius
    wire_ids = ['WIRE_A', 'WIRE_B', 'WIRE_C']

    duct_w = W * 0.065
    add_tapered_box(bm, frame, sctx, -W * 0.45, 0, 0, duct_w, H * 0.94, D * 0.55, slope, id_key='BASE_METAL')
    add_tapered_box(bm, frame, sctx, W * 0.45, 0, 0, duct_w, H * 0.94, D * 0.55, slope, id_key='BASE_METAL')

    inner_w = W * 0.80
    unit_w = inner_w / max(6.0, 6.0 + comp * 18.0)

    for t in range(tiers):
        cy = H * 0.5 - (t + 0.5) * tier_h
        duct_y = cy - tier_h * 0.36
        duct_h = tier_h * 0.17
        add_tapered_box(bm, frame, sctx, 0, duct_y, 0, inner_w * 1.04, duct_h, D * 0.55, slope, id_key='BASE_METAL')

        rail_y = cy + tier_h * 0.08
        rail_z = D * 0.18
        add_tapered_box(bm, frame, sctx, 0, rail_y, 0, inner_w, tier_h * 0.14, rail_z, slope, id_key='CHROME_METAL')

        mod_h = tier_h * 0.50
        curr_x = -inner_w * 0.5

        while curr_x < inner_w * 0.5 - unit_w * 0.8:
            rem_w = inner_w * 0.5 - curr_x
            group_type = rng.choice(['MCB_BANK', 'RELAY_BANK', 'CONTACTOR', 'TERMINAL_STRIP', 'GAP'])

            if group_type == 'GAP' and var > 0.15:
                curr_x += min(rem_w, unit_w * rng.uniform(1.0, 2.5))
                continue

            elif group_type == 'CONTACTOR' and rem_w >= unit_w * 2.5:
                cw = min(rem_w, unit_w * rng.uniform(2.6, 3.8))
                mx = curr_x + cw * 0.5
                ch = mod_h * 1.15
                cd = D * 0.95
                add_tapered_box(bm, frame, sctx, mx, rail_y, rail_z, cw * 0.92, ch, cd, slope, id_key='PLASTIC_WHITE')
                add_tapered_box(bm, frame, sctx, mx, rail_y, rail_z + cd, cw * 0.55, ch * 0.45, D * 0.28, slope, id_key='PLASTIC_DARK')
                add_tapered_box(bm, frame, sctx, mx, rail_y, rail_z + cd * 1.28, cw * 0.22, ch * 0.18, -D * 0.15, slope, id_key='RED_ACCENT')
                for p in (-1, 0, 1):
                    px = mx + p * cw * 0.26
                    add_phillips_screw(bm, frame, sctx, px, rail_y + ch * 0.38, rail_z + cd * 0.65, cw * 0.09, D * 0.18, slope)
                    add_phillips_screw(bm, frame, sctx, px, rail_y - ch * 0.38, rail_z + cd * 0.65, cw * 0.09, D * 0.18, slope)
                    if rng.random() <= props.wire_density:
                        p0 = Vector((px, rail_y - ch * 0.44, rail_z + cd * 0.5))
                        p1 = Vector((px, rail_y - ch * 0.65, D * 0.8))
                        p2 = Vector((px, duct_y + duct_h * 0.6, D * 0.7))
                        p3 = Vector((px, duct_y + duct_h * 0.2, D * 0.3))
                        add_bezier_wire(bm, frame, sctx, p0, p1, p2, p3, wire_r * 1.35, steps=6, ring_segs=6, sleeve_ratio=0.35, wire_id=rng.choice(wire_ids))
                curr_x += cw

            elif group_type == 'TERMINAL_STRIP':
                count = rng.randint(4, max(5, int(4 + comp * 8)))
                slice_w = unit_w * 0.58
                for _ in range(count):
                    if curr_x + slice_w > inner_w * 0.5:
                        break
                    mx = curr_x + slice_w * 0.5
                    add_tapered_box(bm, frame, sctx, mx, rail_y, rail_z, slice_w * 0.84, mod_h * 0.88, D * 0.58, slope, id_key='PLASTIC_WHITE')
                    add_tapered_box(bm, frame, sctx, mx, rail_y, rail_z + D * 0.58, slice_w * 0.75, mod_h * 0.30, D * 0.18, slope, id_key='RED_ACCENT')
                    if rng.random() <= props.wire_density:
                        p0 = Vector((mx, rail_y - mod_h * 0.38, D * 0.45))
                        p1 = Vector((mx, rail_y - mod_h * 0.62, D * 0.68))
                        p2 = Vector((mx, duct_y + duct_h * 0.55, D * 0.60))
                        p3 = Vector((mx, duct_y + duct_h * 0.2, D * 0.28))
                        add_bezier_wire(bm, frame, sctx, p0, p1, p2, p3, wire_r * 0.85, steps=5, ring_segs=6, sleeve_ratio=0.4, wire_id=rng.choice(wire_ids))
                    curr_x += slice_w

            elif group_type == 'MCB_BANK':
                poles = rng.randint(2, 4)
                pole_w = unit_w * 1.05
                actual_poles = 0
                start_group_x = curr_x
                for _ in range(poles):
                    if curr_x + pole_w > inner_w * 0.5:
                        break
                    mx = curr_x + pole_w * 0.5
                    add_tapered_box(bm, frame, sctx, mx, rail_y, rail_z, pole_w * 0.90, mod_h, D * 0.72, slope, id_key='PLASTIC_WHITE')
                    add_phillips_screw(bm, frame, sctx, mx, rail_y + mod_h * 0.36, rail_z + D * 0.45, pole_w * 0.22, D * 0.15, slope)
                    add_phillips_screw(bm, frame, sctx, mx, rail_y - mod_h * 0.36, rail_z + D * 0.45, pole_w * 0.22, D * 0.15, slope)
                    if rng.random() <= props.wire_density:
                        p0 = Vector((mx, rail_y - mod_h * 0.42, D * 0.5))
                        p1 = Vector((mx, rail_y - mod_h * 0.65, D * 0.75))
                        p2 = Vector((mx, duct_y + duct_h * 0.6, D * 0.65))
                        p3 = Vector((mx, duct_y + duct_h * 0.2, D * 0.3))
                        add_bezier_wire(bm, frame, sctx, p0, p1, p2, p3, wire_r, steps=6, ring_segs=6, sleeve_ratio=0.35, wire_id=rng.choice(wire_ids))
                    curr_x += pole_w
                    actual_poles += 1
                if actual_poles > 0:
                    g_cx = start_group_x + (actual_poles * pole_w) * 0.5
                    add_tapered_box(bm, frame, sctx, g_cx, rail_y, rail_z + D * 0.72, actual_poles * pole_w * 0.85, mod_h * 0.22, D * 0.25, slope, id_key='PLASTIC_DARK')

            else:
                count = rng.randint(2, max(3, int(2 + comp * 5)))
                rw = unit_w * 1.15
                for _ in range(count):
                    if curr_x + rw > inner_w * 0.5:
                        break
                    mx = curr_x + rw * 0.5
                    add_tapered_box(bm, frame, sctx, mx, rail_y, rail_z, rw * 0.88, mod_h * 0.96, D * 0.48, slope, id_key='PLASTIC_DARK')
                    add_tapered_box(bm, frame, sctx, mx, rail_y + mod_h * 0.04, rail_z + D * 0.48, rw * 0.68, mod_h * 0.46, D * 0.42, slope, id_key='PLASTIC_WHITE')
                    add_phillips_screw(bm, frame, sctx, mx - rw * 0.2, rail_y - mod_h * 0.36, rail_z + D * 0.48, rw * 0.16, D * 0.14, slope)
                    add_phillips_screw(bm, frame, sctx, mx + rw * 0.2, rail_y - mod_h * 0.36, rail_z + D * 0.48, rw * 0.16, D * 0.14, slope)
                    if rng.random() <= props.wire_density:
                        for ox in (-rw * 0.22, rw * 0.22):
                            p0 = Vector((mx + ox, rail_y - mod_h * 0.42, D * 0.5))
                            p1 = Vector((mx + ox, rail_y - mod_h * 0.65, D * 0.75))
                            p2 = Vector((mx + ox + rng.uniform(-rw * 0.2, rw * 0.2), duct_y + duct_h * 0.6, D * 0.65))
                            p3 = Vector((mx + ox, duct_y + duct_h * 0.25, D * 0.3))
                            add_bezier_wire(bm, frame, sctx, p0, p1, p2, p3, wire_r, steps=6, ring_segs=6, sleeve_ratio=0.35, wire_id=rng.choice(wire_ids))
                    curr_x += rw


def subdivide_rects(rect, depth, min_size, var, rng):
    x, y, w, h = rect
    if depth <= 0 or (w < min_size * 1.8 and h < min_size * 1.8):
        return [rect]
    split_horz = (h > w * 1.25) if abs(w - h) > min_size * 0.3 else (rng.random() > 0.5)
    spread = 0.15 + 0.22 * var
    ratio = rng.uniform(0.5 - spread, 0.5 + spread)

    if split_horz and h >= min_size * 1.8:
        h1, h2 = h * ratio, h * (1.0 - ratio)
        return (subdivide_rects((x, y - h * 0.5 + h1 * 0.5, w, h1), depth - 1, min_size, var, rng) +
                subdivide_rects((x, y + h * 0.5 - h2 * 0.5, w, h2), depth - 1, min_size, var, rng))
    elif w >= min_size * 1.8:
        w1, w2 = w * ratio, w * (1.0 - ratio)
        return (subdivide_rects((x - w * 0.5 + w1 * 0.5, y, w1, h), depth - 1, min_size, var, rng) +
                subdivide_rects((x + w * 0.5 - w2 * 0.5, y, w2, h), depth - 1, min_size, var, rng))
    return [rect]


def generate_pcb_board(bm, frame, sctx, props, rng):
    W = frame.width * (1.0 - props.margin)
    H = frame.height * (1.0 - props.margin)
    D = min(W, H) * 0.075 * props.depth_scale
    slope = props.slope
    comp = props.complexity
    var = props.variation

    board_z = D * 0.18
    add_tapered_box(bm, frame, sctx, 0, 0, 0, W, H, board_z, slope, id_key='PCB_BOARD')
    corner_r = min(W, H) * 0.026
    for sx in (-1, 1):
        for sy in (-1, 1):
            add_audio_35mm_hole(bm, frame, sctx, sx * (W * 0.45), sy * (H * 0.45), board_z, corner_r, D * 0.25, rim_id='COPPER_GOLD')

    sub_depth = max(1, int(1 + comp * 5.5))
    min_cell = min(W, H) * (0.28 - 0.20 * comp)
    cells = subdivide_rects((0, 0, W * 0.88, H * 0.88), sub_depth, min_cell, var, rng)

    centers = []
    for (cx, cy, cw, ch) in cells:
        centers.append((cx, cy))
        pad_w, pad_h = cw * 0.84, ch * 0.84
        aspect = max(pad_w, pad_h) / max(1e-5, min(pad_w, pad_h))
        is_horz = pad_w >= pad_h

        if aspect > 1.65:
            comp_type = rng.choice(['SLOTS', 'BARRIER_TERM', 'JST_HEADER', 'VRM_BANK'])
            if comp_type == 'SLOTS':
                num_slots = rng.randint(1, max(2, int(1 + comp * 4)))
                if is_horz:
                    sh = pad_h / num_slots
                    for s in range(num_slots):
                        sy = cy - pad_h * 0.5 + (s + 0.5) * sh
                        add_recessed_socket_box(bm, frame, sctx, cx, sy, board_z, pad_w, sh * 0.72, sh * 0.16, D * 0.45, D * 0.3, slope, rim_id='PLASTIC_DARK')
                else:
                    sw = pad_w / num_slots
                    for s in range(num_slots):
                        sx = cx - pad_w * 0.5 + (s + 0.5) * sw
                        add_recessed_socket_box(bm, frame, sctx, sx, cy, board_z, sw * 0.72, pad_h, sw * 0.16, D * 0.45, D * 0.3, slope, rim_id='PLASTIC_DARK')

            elif comp_type == 'VRM_BANK':
                count = max(3, int(max(pad_w, pad_h) / max(1e-4, min(pad_w, pad_h) * 0.65)))
                for i in range(count):
                    t = (i + 0.5) / count - 0.5
                    if is_horz:
                        vx = cx + t * pad_w * 0.9
                        s_box = min(pad_w / count * 0.8, pad_h * 0.48)
                        add_tapered_box(bm, frame, sctx, vx, cy + pad_h * 0.2, board_z, s_box, s_box, D * 0.52, slope, id_key='PLASTIC_DARK')
                        add_cylinder(bm, frame, sctx, vx, cy - pad_h * 0.24, board_z, s_box * 0.42, D * 0.62, 12, slope, id_key='CHROME_METAL', cap_id='RED_ACCENT')
                    else:
                        vy = cy + t * pad_h * 0.9
                        s_box = min(pad_h / count * 0.8, pad_w * 0.48)
                        add_tapered_box(bm, frame, sctx, cx - pad_w * 0.2, vy, board_z, s_box, s_box, D * 0.52, slope, id_key='PLASTIC_DARK')
                        add_cylinder(bm, frame, sctx, cx + pad_w * 0.24, vy, board_z, s_box * 0.42, D * 0.62, 12, slope, id_key='CHROME_METAL', cap_id='RED_ACCENT')

            elif comp_type == 'BARRIER_TERM':
                poles = max(2, min(7, int(max(pad_w, pad_h) / max(1e-4, min(pad_w, pad_h) * 0.85))))
                add_barrier_terminal(bm, frame, sctx, cx, cy, board_z, pad_w, pad_h, D * 0.85, poles=poles, slope=slope, is_horz=is_horz)

            else:
                pins = rng.randint(3, 6)
                add_jst_pin_header(bm, frame, sctx, cx, cy, board_z, pad_w, pad_h, D * 0.65, pins=pins, slope=slope)

        else:
            comp_type = rng.choice(['IC_CHIP', 'HEATSINK', 'CAPACITORS', 'RCA_JACKS', 'CMOS_BATTERY', 'SMD_CLUSTER'])
            if comp_type == 'IC_CHIP':
                chip_w, chip_h = pad_w * 0.66, pad_h * 0.66
                chip_d = D * 0.42
                add_tapered_box(bm, frame, sctx, cx, cy, board_z, chip_w, chip_h, chip_d, slope, id_key='PLASTIC_DARK')
                add_tapered_box(bm, frame, sctx, cx, cy, board_z + chip_d, chip_w * 0.52, chip_h * 0.52, D * 0.15, slope, id_key='CHROME_METAL')
                pins = max(4, int(4 + comp * 6))
                for p in range(pins):
                    t = (p + 0.5) / pins - 0.5
                    py = cy + t * chip_h * 0.84
                    for side in (-1, 1):
                        add_tapered_box(bm, frame, sctx, cx + side * chip_w * 0.58, py, board_z, chip_w * 0.18, (chip_h / pins) * 0.48, chip_d * 0.55, slope, id_key='CHROME_METAL')
                    px = cx + t * chip_w * 0.84
                    for side in (-1, 1):
                        add_tapered_box(bm, frame, sctx, px, cy + side * chip_h * 0.58, board_z, (chip_w / pins) * 0.48, chip_h * 0.18, chip_d * 0.55, slope, id_key='CHROME_METAL')

            elif comp_type == 'HEATSINK':
                add_tapered_box(bm, frame, sctx, cx, cy, board_z, pad_w, pad_h, D * 0.25, slope, id_key='CHROME_METAL')
                fins = max(4, int(5 + comp * 6))
                if rng.random() > 0.5:
                    fin_w = pad_w / fins
                    for f in range(fins):
                        fx = cx - pad_w * 0.5 + (f + 0.5) * fin_w
                        add_tapered_box(bm, frame, sctx, fx, cy, board_z + D * 0.25, fin_w * 0.55, pad_h * 0.95, D * 0.7, slope, id_key='CHROME_METAL')
                else:
                    fin_h = pad_h / fins
                    for f in range(fins):
                        fy = cy - pad_h * 0.5 + (f + 0.5) * fin_h
                        add_tapered_box(bm, frame, sctx, cx, fy, board_z + D * 0.25, pad_w * 0.95, fin_h * 0.55, D * 0.7, slope, id_key='CHROME_METAL')

            elif comp_type == 'CMOS_BATTERY':
                bat_r = min(pad_w, pad_h) * 0.42
                add_cylinder(bm, frame, sctx, cx, cy, board_z, bat_r, D * 0.42, 16, slope, hollow=True, id_key='PLASTIC_DARK')
                add_cylinder(bm, frame, sctx, cx, cy, board_z + D * 0.12, bat_r * 0.76, D * 0.32, 16, slope, id_key='CHROME_METAL')

            elif comp_type == 'RCA_JACKS':
                r_jack = min(pad_w, pad_h) * 0.21
                for idx_r, r in enumerate((-0.26, 0.26)):
                    c_id = 'RED_ACCENT' if idx_r == 0 else 'PLASTIC_WHITE'
                    for c in (-0.26, 0.26):
                        add_rca_jack(bm, frame, sctx, cx + c * pad_w, cy + r * pad_h, board_z, r_jack, D * 0.9, slope, core_id=c_id)

            elif comp_type == 'SMD_CLUSTER':
                cols = max(3, int(3 + comp * 4))
                rows = max(3, int(3 + comp * 4))
                cw_s, ch_s = pad_w / cols, pad_h / rows
                for r in range(rows):
                    for c in range(cols):
                        if rng.random() < 0.2:
                            continue
                        sx = cx - pad_w * 0.5 + (c + 0.5) * cw_s
                        sy = cy - pad_h * 0.5 + (r + 0.5) * ch_s
                        sw, sh = cw_s * 0.65, ch_s * 0.42
                        add_tapered_box(bm, frame, sctx, sx, sy, board_z, sw, sh, D * 0.16, slope, id_key='PLASTIC_DARK')
                        add_tapered_box(bm, frame, sctx, sx - sw * 0.35, sy, board_z + D * 0.16, sw * 0.25, sh * 0.9, D * 0.06, slope, id_key='CHROME_METAL')
                        add_tapered_box(bm, frame, sctx, sx + sw * 0.35, sy, board_z + D * 0.16, sw * 0.25, sh * 0.9, D * 0.06, slope, id_key='CHROME_METAL')

            else:
                cols = max(2, int(2 + comp * 2))
                rows = max(2, int(2 + comp * 2))
                cap_r = min(pad_w / cols, pad_h / rows) * 0.35
                for r in range(rows):
                    for c in range(cols):
                        px = cx - pad_w * 0.5 + (c + 0.5) * (pad_w / cols)
                        py = cy - pad_h * 0.5 + (r + 0.5) * (pad_h / rows)
                        add_cylinder(bm, frame, sctx, px, py, board_z, cap_r, D * rng.uniform(0.55, 0.85), 12, slope, id_key='YELLOW_LABEL', cap_id='CHROME_METAL')

    trace_w = min(W, H) * 0.007
    wire_r = min(W, H) * 0.009 * props.wire_radius
    wire_ids = ['WIRE_A', 'WIRE_B', 'WIRE_C']

    for i in range(len(centers) - 1):
        x1, y1 = centers[i]
        x2, y2 = centers[i + 1]
        add_tapered_box(bm, frame, sctx, (x1 + x2) * 0.5, y1, board_z, abs(x2 - x1) + trace_w, trace_w, D * 0.08, slope, id_key='COPPER_GOLD')
        add_tapered_box(bm, frame, sctx, x2, (y1 + y2) * 0.5, board_z, trace_w, abs(y2 - y1) + trace_w, D * 0.08, slope, id_key='COPPER_GOLD')
        if rng.random() <= props.wire_density * 0.45:
            p0 = Vector((x1, y1, board_z + D * 0.3))
            p1 = Vector((x1, y1, board_z + D * 1.25))
            p2 = Vector((x2, y2, board_z + D * 1.25))
            p3 = Vector((x2, y2, board_z + D * 0.3))
            add_bezier_wire(bm, frame, sctx, p0, p1, p2, p3, wire_r, steps=8, ring_segs=8, wire_id=rng.choice(wire_ids))


# =====================================================================
# BLENDER OPERATOR & GIAO DIỆN N-PANEL
# =====================================================================

class MESH_OT_generate_bake_panel(bpy.types.Operator):
    bl_idname = "mesh.generate_bake_panel"
    bl_label = "Tạo Ổ Cắm / Bo Mạch (Auto Sharp & ID)"
    bl_description = "Tự động thiết kế bảng lỗ cắm, tủ điện, bo mạch kèm Mark Sharp và gán 12 mã màu ID"
    bl_options = {'REGISTER', 'UNDO'}

    style: bpy.props.EnumProperty(
        name="Kiểu dáng",
        items=[
            ('IO_PANEL', "Bảng Lỗ Cắm & Núm Vặn (Amply)", "Cầu đấu ốc vặn, ổ cắm trắng nhiều chân, giắc RCA, lỗ 3.5mm, núm Volume"),
            ('BREAKER', "Tủ Điện Cầu Dao", "Cầu dao đơn/đôi, domino vít, lỗ dập chờ và bó dây uốn dọc 2 mép"),
            ('DIN_RAIL', "Tủ Rơ-le Nhiều Tầng", "Trộn Aptomat, Rơ-le kiếng, Contactor và Domino mảnh trên thanh ray"),
            ('PCB', "Bo Mạch Điện Tử / PCB", "Chip IC, khe cắm, tản nhiệt, VRM, pin CMOS, linh kiện dán SMD"),
        ],
        default='IO_PANEL'
    )
    seed: bpy.props.IntProperty(name="Seed ngẫu nhiên", default=42, min=0, max=999999)
    complexity: bpy.props.FloatProperty(name="Mật độ linh kiện", default=0.55, min=0.05, max=1.0, subtype='FACTOR')
    variation: bpy.props.FloatProperty(name="Độ biến thiên (Random)", default=0.75, min=0.0, max=1.0, subtype='FACTOR')
    wire_density: bpy.props.FloatProperty(name="Mật độ dây điện", default=0.75, min=0.0, max=1.0, subtype='FACTOR')
    wire_radius: bpy.props.FloatProperty(name="Độ to dây điện", default=1.0, min=0.3, max=2.5)
    depth_scale: bpy.props.FloatProperty(name="Độ cao/sâu khối (Z)", default=1.0, min=0.2, max=3.0)
    slope: bpy.props.FloatProperty(name="Độ vát Bake (Slope)", default=0.18, min=0.02, max=0.5, subtype='FACTOR')
    margin: bpy.props.FloatProperty(name="Chừa lề Face", default=0.04, min=0.0, max=0.4, subtype='FACTOR')
    add_border: bpy.props.BoolProperty(name="Tạo gờ viền khung", default=False)

    # Tùy chọn Mark Sharp & ID Color
    auto_sharp: bpy.props.BoolProperty(
        name="Tự động Mark Sharp cạnh cứng",
        description="Mark Sharp các khối hộp, gờ giắc cắm, rãnh ốc và giữ Smooth cho thân trụ tròn/dây điện",
        default=True
    )
    use_id_materials: bpy.props.BoolProperty(
        name="Gán 12 Material ID Color",
        description="Tự động tạo và gán 12 Material màu tương phản cao cho từng bộ phận linh kiện",
        default=True
    )
    use_vertex_color: bpy.props.BoolProperty(
        name="Ghi Vertex Color (Bake_ID_Color)",
        description="Ghi đồng thời màu ID vào lớp Vertex Color 'Bake_ID_Color' để dùng trong Substance Painter / Toolbag",
        default=True
    )

    @classmethod
    def poll(cls, context):
        return (context.active_object is not None and
                context.active_object.type == 'MESH' and
                context.mode == 'EDIT_MESH')

    def execute(self, context):
        obj = context.edit_object
        me = obj.data

        # Hỗ trợ Auto Smooth cho Blender 3.x (Blender 4.1+ tự động nhận cạnh Mark Sharp)
        if hasattr(me, "use_auto_smooth"):
            me.use_auto_smooth = True
            me.auto_smooth_angle = math.radians(60.0)

        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()

        selected_faces = [f for f in bm.faces if f.select]
        if not selected_faces:
            self.report({'WARNING'}, "Hãy chọn ít nhất 1 Face trong Edit Mode!")
            return {'CANCELLED'}

        frames = [FaceFrame(f) for f in selected_faces]
        sctx = BakeStyleContext(
            obj, bm,
            use_id_materials=self.use_id_materials,
            use_vertex_color=self.use_vertex_color,
            auto_sharp=self.auto_sharp
        )

        # Gán màu nền cho chính Face gốc đang được chọn (để mặt đáy không bị trùng màu với linh kiện)
        base_face_id = 'PCB_BOARD' if self.style == 'PCB' else 'BASE_METAL'
        sctx.style_faces(selected_faces, base_face_id, is_smooth=False)

        for f in selected_faces:
            f.select = False

        existing_faces = set(bm.faces)

        for idx, frame in enumerate(frames):
            mixed_seed = (self.seed * 73856093) ^ (idx * 19349663)
            rng = random.Random(mixed_seed)

            if self.style == 'IO_PANEL':
                generate_io_socket_panel(bm, frame, sctx, self, rng)
            elif self.style == 'BREAKER':
                generate_breaker_box(bm, frame, sctx, self, rng)
            elif self.style == 'DIN_RAIL':
                generate_din_rail_panel(bm, frame, sctx, self, rng)
            elif self.style == 'PCB':
                generate_pcb_board(bm, frame, sctx, self, rng)

        new_faces = [f for f in bm.faces if f not in existing_faces]
        for f in new_faces:
            f.select = True

        bmesh.update_edit_mesh(me, loop_triangles=True)
        return {'FINISHED'}


class VIEW3D_PT_bake_panel_generator(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'BakeGen'
    bl_label = 'Panel & Socket Bake Gen'

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)

        if context.mode != 'EDIT_MESH':
            col.label(text="Vào Edit Mode & Chọn Face!", icon='INFO')
            col.operator("object.mode_set", text="Chuyển sang Edit Mode", icon='EDITMODE_HLT').mode = 'EDIT'
            return

        col.label(text="1. Chọn Face cần tạo", icon='FACESEL')
        col.operator("mesh.generate_bake_panel", text="Tạo Ổ Cắm / Bo Mạch", icon='SHADERFX')

        layout.separator()
        box = layout.box()
        box.label(text="2. Hiển thị màu ID trên Viewport:", icon='COLOR')
        if context.space_data and context.space_data.type == 'VIEW_3D':
            shading = context.space_data.shading
            row = box.row(align=True)
            row.prop_enum(shading, "color_type", 'MATERIAL', text="Material ID")
            row.prop_enum(shading, "color_type", 'VERTEX', text="Vertex ID")

        layout.separator()
        box2 = layout.box()
        box2.label(text="3. Tách High-Poly để Bake:", icon='MOD_NORMALEDIT')
        box2.operator("mesh.separate", text="Tách phần vừa tạo ra Object riêng", icon='UNLINKED').type = 'SELECTED'


classes = (
    MESH_OT_generate_bake_panel,
    VIEW3D_PT_bake_panel_generator,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()