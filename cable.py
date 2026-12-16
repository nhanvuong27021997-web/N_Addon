bl_info = {
    "name": "Fast Cable Bundle & RopeTools Generator",
    "author": "AI Assistant",
    "version": (3, 3, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > Cable Bundle",
    "description": "Tạo Bó dây, Nối dây thụng giữa 2 Face, Dây thừng, Dây xích, Ống ruột gà Inox/PVC kèm Low-Poly",
    "category": "Mesh",
}

import bpy
import bmesh
import math
import random
from bpy.app.handlers import persistent
from mathutils import Vector, Matrix, Quaternion
from mathutils.geometry import interpolate_bezier

_IS_UPDATING_BUNDLE = False
_IS_APPLYING_PRESET = False


# =====================================================================
# HÀM TOÁN HỌC & ĐỌC ĐƯỜNG CONG / MẶT FACE TRỰC TIẾP
# =====================================================================

def smoothstep(edge0, edge1, x):
    if edge1 <= edge0:
        return 1.0 if x >= edge0 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def evaluate_curve_direct(curve_obj, target_space_inv_mat=None):
    """Đọc tọa độ các chuỗi điểm trực tiếp từ dữ liệu Spline (hoạt động ngay cả trong Edit Mode)."""
    if not curve_obj or curve_obj.type != 'CURVE':
        return []

    xform = (target_space_inv_mat @ curve_obj.matrix_world) if target_space_inv_mat else Matrix.Identity(4)
    polylines = []

    for spline in curve_obj.data.splines:
        pts = []
        if spline.type == 'BEZIER':
            bps = spline.bezier_points
            if len(bps) < 2:
                continue
            res = max(4, spline.resolution_u)
            for i in range(len(bps) - 1):
                seg = interpolate_bezier(
                    bps[i].co,
                    bps[i].handle_right,
                    bps[i + 1].handle_left,
                    bps[i + 1].co,
                    res
                )
                if i == 0:
                    pts.extend(seg)
                else:
                    pts.extend(seg[1:])
            if spline.use_cyclic_u:
                seg = interpolate_bezier(
                    bps[-1].co, bps[-1].handle_right,
                    bps[0].handle_left, bps[0].co, res
                )
                pts.extend(seg[1:])
        else:
            s_pts = spline.points
            if len(s_pts) < 2:
                continue
            pts = [Vector((p.co.x, p.co.y, p.co.z)) for p in s_pts]
            if spline.use_cyclic_u:
                pts.append(pts[0].copy())

        if len(pts) >= 2:
            polylines.append([xform @ p for p in pts])

    return polylines


def extract_face_polygons_from_curve(curve_obj, target_space_inv_mat=None):
    """Đọc 2 mặt Polygon (Spline 0 và Spline 1) lưu trong Curve dẫn hướng của chế độ Nối 2 Face."""
    if not curve_obj or curve_obj.type != 'CURVE' or len(curve_obj.data.splines) < 2:
        return None, None

    xform = (target_space_inv_mat @ curve_obj.matrix_world) if target_space_inv_mat else Matrix.Identity(4)
    polys = []
    for s_idx in range(2):
        sp = curve_obj.data.splines[s_idx]
        if sp.type == 'BEZIER':
            verts = [xform @ bp.co.copy() for bp in sp.bezier_points]
        else:
            verts = [xform @ Vector((p.co.x, p.co.y, p.co.z)) for p in sp.points]
        if len(verts) < 3:
            return None, None
        polys.append(verts)
    return polys[0], polys[1]


def compute_polygon_frame(verts):
    """Tính Tâm (Center), Pháp tuyến (Normal) và 2 trục tiếp tuyến (Axis U, Axis V), Bán kính của 1 Face."""
    n = len(verts)
    center = sum(verts, Vector((0.0, 0.0, 0.0))) / n

    normal = Vector((0.0, 0.0, 0.0))
    for i in range(n):
        p0 = verts[i] - center
        p1 = verts[(i + 1) % n] - center
        normal += p0.cross(p1)
    if normal.length < 1e-6:
        normal = Vector((0.0, 0.0, 1.0))
    else:
        normal.normalize()

    if n >= 4:
        u_vec = ((verts[1] - verts[0]) + (verts[2] - verts[3])) * 0.5
        v_vec = ((verts[3] - verts[0]) + (verts[2] - verts[1])) * 0.5
        axis_u = u_vec.normalized() if u_vec.length > 1e-6 else Vector((1, 0, 0))
        axis_v = normal.cross(axis_u).normalized()
        half_u = max(1e-4, u_vec.length * 0.5)
        half_v = max(1e-4, v_vec.length * 0.5)
    else:
        edge0 = verts[1] - verts[0]
        axis_u = edge0.normalized() if edge0.length > 1e-6 else Vector((1, 0, 0))
        axis_v = normal.cross(axis_u).normalized()
        max_u = max(abs((v - center).dot(axis_u)) for v in verts)
        max_v = max(abs((v - center).dot(axis_v)) for v in verts)
        half_u = max(1e-4, max_u)
        half_v = max(1e-4, max_v)

    return center, normal, axis_u, axis_v, half_u, half_v


def sample_point_on_polygon(verts, center, axis_u, axis_v, half_u, half_v, u_norm, v_norm):
    """Lấy tọa độ điểm 3D trên bề mặt Face từ tọa độ chuẩn hóa (u_norm, v_norm) trong khoảng [-1, 1]."""
    if len(verts) == 4:
        # Nội suy song tuyến tính (Bilinear) chính xác tuyệt đối trên mặt Quad
        u01 = max(0.0, min(1.0, (u_norm + 1.0) * 0.5))
        v01 = max(0.0, min(1.0, (v_norm + 1.0) * 0.5))
        p0 = verts[0].lerp(verts[1], u01)
        p1 = verts[3].lerp(verts[2], u01)
        return p0.lerp(p1, v01)
    else:
        return center + axis_u * (u_norm * half_u) + axis_v * (v_norm * half_v)


def generate_uv_samples_on_face(count, spread, dist_mode, rng):
    """Tạo danh sách các cặp tọa độ (u, v) trong khoảng [-spread, +spread] trên mặt Face."""
    if count <= 1 or spread <= 1e-4:
        return [(0.0, 0.0) for _ in range(count)]

    samples = []
    if dist_mode == 'GRID_JITTER':
        cols = max(1, int(math.ceil(math.sqrt(count))))
        rows = max(1, int(math.ceil(count / cols)))
        cell_u = 2.0 / cols
        cell_v = 2.0 / rows
        candidates = []
        for r in range(rows):
            for c in range(cols):
                base_u = -1.0 + (c + 0.5) * cell_u
                base_v = -1.0 + (r + 0.5) * cell_v
                ju = rng.uniform(-0.38, 0.38) * cell_u
                jv = rng.uniform(-0.38, 0.38) * cell_v
                candidates.append(((base_u + ju) * spread, (base_v + jv) * spread))
        rng.shuffle(candidates)
        samples = candidates[:count]

    elif dist_mode == 'RANDOM':
        for _ in range(count):
            samples.append((rng.uniform(-spread, spread), rng.uniform(-spread, spread)))

    elif dist_mode == 'LINE':
        for i in range(count):
            u = (-1.0 + (2.0 * i) / (count - 1)) * spread if count > 1 else 0.0
            v = rng.uniform(-0.12, 0.12) * spread
            samples.append((u, v))

    else:  # 'CIRCLE'
        raw_2d, max_r = generate_bundle_offsets(count, 1.0, 'ROUND')
        norm_scale = spread / max(1e-4, max_r - 0.5)
        for ox, oy in raw_2d:
            samples.append((max(-1.0, min(1.0, ox * norm_scale)), max(-1.0, min(1.0, oy * norm_scale))))

    return samples


def resample_polyline(pts, num_samples):
    """Lấy mẫu lại đường gấp khúc theo khoảng cách đều nhau."""
    if len(pts) < 2:
        return pts, 0.0

    cum_dist = [0.0]
    for i in range(1, len(pts)):
        cum_dist.append(cum_dist[-1] + (pts[i] - pts[i - 1]).length)

    total_len = cum_dist[-1]
    if total_len < 1e-6:
        return [pts[0].copy() for _ in range(num_samples)], 0.0

    resampled = []
    seg_idx = 0
    for i in range(num_samples):
        target_d = (i / (num_samples - 1)) * total_len
        while seg_idx < len(cum_dist) - 2 and cum_dist[seg_idx + 1] < target_d:
            seg_idx += 1
        d0, d1 = cum_dist[seg_idx], cum_dist[seg_idx + 1]
        t = (target_d - d0) / (d1 - d0) if (d1 - d0) > 1e-8 else 0.0
        resampled.append(pts[seg_idx].lerp(pts[seg_idx + 1], t))

    return resampled, total_len


def trim_polyline_ends(pts, trim_start, trim_end):
    """Cắt bớt 2 đầu dây để nhường chỗ gắn Connector / Đầu bọc da đúng tại điểm mút của Curve."""
    if len(pts) < 2 or (trim_start <= 0.0 and trim_end <= 0.0):
        return pts

    cum_dist = [0.0]
    for i in range(1, len(pts)):
        cum_dist.append(cum_dist[-1] + (pts[i] - pts[i - 1]).length)
    total_len = cum_dist[-1]
    if total_len < 1e-5:
        return pts

    max_trim = total_len * 0.42
    d_start = min(trim_start, max_trim)
    d_end = total_len - min(trim_end, max_trim)
    if d_start >= d_end:
        return pts

    num_pts = len(pts)
    new_pts = []
    seg_idx = 0
    for i in range(num_pts):
        target_d = d_start + (i / (num_pts - 1)) * (d_end - d_start)
        while seg_idx < len(cum_dist) - 2 and cum_dist[seg_idx + 1] < target_d:
            seg_idx += 1
        d0, d1 = cum_dist[seg_idx], cum_dist[seg_idx + 1]
        t = (target_d - d0) / (d1 - d0) if (d1 - d0) > 1e-8 else 0.0
        new_pts.append(pts[seg_idx].lerp(pts[seg_idx + 1], t))

    return new_pts


def compute_parallel_transport_frames(pts):
    """Tính hệ trục (Tangent, Normal, Binormal) mượt dọc theo đường cong."""
    n = len(pts)
    tangents = []
    for i in range(n):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        if t.length < 1e-6:
            t = Vector((0, 0, 1))
        tangents.append(t)

    up = Vector((0, 0, 1))
    if abs(tangents[0].dot(up)) > 0.98:
        up = Vector((0, 1, 0))
    n0 = tangents[0].cross(up).normalized()
    normals = [n0]
    binormals = [tangents[0].cross(n0).normalized()]

    for i in range(1, n):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        axis = t_prev.cross(t_curr)
        if axis.length < 1e-6:
            n_curr = normals[-1].copy()
        else:
            axis.normalize()
            angle = math.acos(max(-1.0, min(1.0, t_prev.dot(t_curr))))
            rot = Quaternion(axis, angle)
            n_curr = (rot @ normals[-1]).normalized()

        n_curr = (n_curr - t_curr * n_curr.dot(t_curr)).normalized()
        b_curr = t_curr.cross(n_curr).normalized()
        normals.append(n_curr)
        binormals.append(b_curr)

    return tangents, normals, binormals


def generate_bundle_offsets(count, spacing_radius, profile_mode='ROUND'):
    """Xếp tọa độ 2D của các sợi dây theo dạng Bó tròn, Dây thừng hoặc Cáp bẹt."""
    if count <= 1:
        return [(0.0, 0.0)], spacing_radius

    if profile_mode == 'FLAT_RIBBON':
        offsets = []
        step = spacing_radius * 2.0
        half_span = (count - 1) * step * 0.5
        for i in range(count):
            offsets.append((-half_span + i * step, 0.0))
        return offsets, half_span + spacing_radius

    if profile_mode == 'ROPE_RING' and count <= 5:
        offsets = []
        r = spacing_radius / max(0.3, math.sin(math.pi / count))
        for k in range(count):
            ang = (2.0 * math.pi * k) / count
            offsets.append((r * math.cos(ang), r * math.sin(ang)))
        return offsets, r + spacing_radius

    offsets = [(0.0, 0.0)]
    placed = 1
    ring = 1
    max_dist = spacing_radius

    while placed < count:
        capacity = 6 * ring
        num_in_ring = min(capacity, count - placed)
        r = ring * 2.0 * spacing_radius
        max_dist = r + spacing_radius
        for k in range(num_in_ring):
            angle = (2.0 * math.pi * k) / num_in_ring + (ring * 0.25)
            offsets.append((r * math.cos(angle), r * math.sin(angle)))
        placed += num_in_ring
        ring += 1

    return offsets, max_dist


def get_tie_positions(props):
    tie_positions = []
    if props.use_ties and props.tie_count > 0:
        margin = min(0.45, props.tie_margin)
        if props.tie_count == 1:
            tie_positions.append(0.5)
        else:
            for k in range(props.tie_count):
                u = margin + (k / (props.tie_count - 1)) * (1.0 - 2.0 * margin)
                tie_positions.append(u)
    return tie_positions


def compute_tie_pinch_weight(u, tie_positions, total_len, tie_width, falloff_factor):
    if not tie_positions:
        return 0.0
    half_strap_u = (tie_width * 0.65) / max(total_len, 0.001)
    sigma = max(0.015, falloff_factor * 0.12)
    w_max = 0.0
    for tp in tie_positions:
        dist = abs(u - tp)
        if dist <= half_strap_u:
            w = 1.0
        else:
            d = dist - half_strap_u
            w = math.exp(-(d * d) / (2.0 * sigma * sigma))
        if w > w_max:
            w_max = w
    return w_max


def smooth_1d_array(values, passes=2):
    res = list(values)
    n = len(res)
    if n < 3 or passes <= 0:
        return res
    for _ in range(passes):
        nxt = list(res)
        for i in range(1, n - 1):
            nxt[i] = res[i - 1] * 0.25 + res[i] * 0.5 + res[i + 1] * 0.25
        res = nxt
    return res


# =====================================================================
# QUẢN LÝ BẢNG VẬT LIỆU
# =====================================================================

def get_or_create_material(name, color, roughness=0.5, metallic=0.0):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = color
            bsdf.inputs["Roughness"].default_value = roughness
            if "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = metallic
        mat.diffuse_color = color
    return mat


def ensure_bundle_materials(mesh_data):
    mats = [
        get_or_create_material("CB_00_Cable_Black", (0.04, 0.04, 0.04, 1.0), roughness=0.60),
        get_or_create_material("CB_01_Cable_Blue", (0.03, 0.20, 0.72, 1.0), roughness=0.55),
        get_or_create_material("CB_02_Conn_RubberBlack", (0.02, 0.02, 0.02, 1.0), roughness=0.45),
        get_or_create_material("CB_03_Conn_CollarBlue", (0.02, 0.25, 0.85, 1.0), roughness=0.35),
        get_or_create_material("CB_04_Tie_Strap", (0.015, 0.015, 0.015, 1.0), roughness=0.30),
        get_or_create_material("CB_05_Metal_ChromeSilver", (0.80, 0.82, 0.85, 1.0), roughness=0.20, metallic=0.95),
        get_or_create_material("CB_06_Metal_Gold", (0.85, 0.62, 0.18, 1.0), roughness=0.20, metallic=0.92),
        get_or_create_material("CB_07_Metal_DarkGroove", (0.10, 0.11, 0.13, 1.0), roughness=0.45, metallic=0.80),
        get_or_create_material("CB_08_Cable_Red", (0.72, 0.04, 0.04, 1.0), roughness=0.50),
        get_or_create_material("CB_09_Cable_Orange", (0.88, 0.24, 0.02, 1.0), roughness=0.42),
        get_or_create_material("CB_10_Cable_Yellow", (0.85, 0.68, 0.02, 1.0), roughness=0.48),
        get_or_create_material("CB_11_Cable_Green", (0.04, 0.58, 0.14, 1.0), roughness=0.50),
        get_or_create_material("CB_12_Rope_NaturalHemp", (0.58, 0.43, 0.26, 1.0), roughness=0.92),
        get_or_create_material("CB_13_Rope_LeatherSleeve", (0.76, 0.61, 0.44, 1.0), roughness=0.72),
        get_or_create_material("CB_14_PVC_WhiteIvory", (0.92, 0.91, 0.86, 1.0), roughness=0.38, metallic=0.0),
    ]
    mesh_data.materials.clear()
    for m in mats:
        mesh_data.materials.append(m)


def ensure_low_poly_material(mesh_data):
    mat = get_or_create_material("CB_LowPoly_Cage", (0.15, 0.75, 0.45, 0.45), roughness=0.5)
    mesh_data.materials.clear()
    mesh_data.materials.append(mat)


def pick_strand_material_id(color_mode, c_idx):
    if color_mode == 'BLACK':
        return 0
    elif color_mode == 'BLUE':
        return 1
    elif color_mode == 'ORANGE':
        return 9
    elif color_mode == 'ROPE_HEMP':
        return 12
    elif color_mode == 'STEEL':
        return 5
    elif color_mode == 'PVC_WHITE':
        return 14
    elif color_mode == 'RAINBOW':
        palette = [8, 1, 10, 11, 0, 9]
        return palette[c_idx % len(palette)]
    else:
        return 1 if (c_idx % 4 == 0) else 0


# =====================================================================
# DỰNG HÌNH HỌC CHI TIẾT: ỐNG, KHỚP RING TRÊN DÂY, RUỘT GÀ, THỪNG, XÍCH
# =====================================================================

def add_tube_along_frames(verts, faces, mat_indices, centers, tangents, normals, binormals, radii, sides, mat_ids, cap_start=True, cap_end=True):
    ring_count = len(centers)
    if ring_count < 2:
        return

    base_v_idx = len(verts)
    for i in range(ring_count):
        c = centers[i]
        n = normals[i]
        b = binormals[i]
        r = radii[i]
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            v_pos = c + (n * math.cos(ang) + b * math.sin(ang)) * r
            verts.append(v_pos)

    for i in range(ring_count - 1):
        m_id = mat_ids[i] if isinstance(mat_ids, list) else mat_ids
        r0 = base_v_idx + i * sides
        r1 = base_v_idx + (i + 1) * sides
        for s in range(sides):
            s_next = (s + 1) % sides
            faces.append((r0 + s, r0 + s_next, r1 + s_next, r1 + s))
            mat_indices.append(m_id)

    if cap_start:
        faces.append(tuple(base_v_idx + s for s in reversed(range(sides))))
        mat_indices.append(mat_ids[0] if isinstance(mat_ids, list) else mat_ids)
    if cap_end:
        last_r = base_v_idx + (ring_count - 1) * sides
        faces.append(tuple(last_r + s for s in range(sides)))
        mat_indices.append(mat_ids[-1] if isinstance(mat_ids, list) else mat_ids)


def add_inline_ring_on_strand(verts, faces, mat_indices, center, tangent, normal, binormal, wire_r, ring_len, ring_scale, sides):
    """Tạo khớp nối / vòng đai kim loại nhỏ kẹp trên từng sợi dây treo (giống ảnh 2)."""
    half_l = ring_len * 0.5
    r_inner = wire_r * 1.02
    r_outer = wire_r * ring_scale
    profile = [
        (-half_l, r_inner, 2),
        (-half_l * 0.72, r_outer, 7),
        (-half_l * 0.20, r_outer * 1.05, 5),
        (half_l * 0.20, r_outer * 1.05, 5),
        (half_l * 0.72, r_outer, 7),
        (half_l, r_inner, 2),
    ]
    centers = [center + tangent * p[0] for p in profile]
    tangents = [tangent for _ in profile]
    normals = [normal for _ in profile]
    binormals = [binormal for _ in profile]
    radii = [p[1] for p in profile]
    mat_ids = [p[2] for p in profile[:-1]]

    add_tube_along_frames(
        verts, faces, mat_indices,
        centers, tangents, normals, binormals,
        radii, max(6, sides), mat_ids, cap_start=True, cap_end=True
    )


def add_detailed_corrugated_conduit(verts, faces, mat_indices, raw_pts, props, base_mat_id, cap_start=True, cap_end=True, radius_override=None):
    """Dựng Ống Ruột Gà (Corrugated Conduit) không có đường Seam bậc thang."""
    if len(raw_pts) < 2:
        return

    spine_pts, total_len = resample_polyline(raw_pts, max(64, props.curve_segments))
    if total_len < 1e-5:
        return
    spine_t, spine_n, spine_b = compute_parallel_transport_frames(spine_pts)
    n_spine = len(spine_pts)

    def eval_spine_at_u(u_val):
        u_clamped = max(0.0, min(1.0, u_val))
        f_idx = u_clamped * (n_spine - 1)
        i0 = int(f_idx)
        i1 = min(n_spine - 1, i0 + 1)
        frac = f_idx - i0
        c = spine_pts[i0].lerp(spine_pts[i1], frac)
        t_v = spine_t[i0].lerp(spine_t[i1], frac).normalized()
        n_v = spine_n[i0].lerp(spine_n[i1], frac).normalized()
        b_v = t_v.cross(n_v).normalized()
        return c, t_v, n_v, b_v

    rings = max(4, props.corrugated_rings)
    r_outer = radius_override if radius_override else props.cable_radius
    r_inner = max(0.0005, r_outer * (1.0 - props.corrugated_depth * 0.45))
    sides = max(8, props.cable_sides)

    g_ratio = max(0.10, min(0.65, 1.0 - props.corrugated_crest_ratio))
    b_w = min(0.08, (1.0 - g_ratio) * 0.18)

    groove_mat = 7 if (props.corrugated_style == 'METAL_HELIX' and base_mat_id == 5) else base_mat_id

    if props.corrugated_style == 'METAL_HELIX':
        r_bevel = r_inner + (r_outer - r_inner) * 0.82
        r_crown_end = r_outer * (1.0 - props.corrugated_band_tilt * 0.04)
        cycle_profile = [
            (0.00, r_inner, groove_mat),
            (g_ratio * 0.72, r_inner, groove_mat),
            (g_ratio, r_bevel, base_mat_id),
            (g_ratio + b_w, r_outer, base_mat_id),
            (1.0 - b_w, r_crown_end, base_mat_id),
            (1.0 - b_w * 0.15, r_bevel, groove_mat),
        ]
    else:
        c_span = 1.0 - g_ratio
        r_mid = r_inner + (r_outer - r_inner) * 0.55
        r_shoulder = r_inner + (r_outer - r_inner) * 0.90
        cycle_profile = [
            (0.00, r_inner, base_mat_id),
            (g_ratio * 0.55, r_inner, base_mat_id),
            (g_ratio, r_mid, base_mat_id),
            (g_ratio + c_span * 0.22, r_shoulder, base_mat_id),
            (g_ratio + c_span * 0.50, r_outer, base_mat_id),
            (g_ratio + c_span * 0.78, r_shoulder, base_mat_id),
            (1.0 - g_ratio * 0.15, r_mid, base_mat_id),
        ]

    steps_per_ring = len(cycle_profile)
    pitch_u = 1.0 / rings
    is_helical = props.corrugated_helical

    slice_defs = []
    for r_idx in range(rings):
        for local_t, rad_val, m_id in cycle_profile:
            u_base = (r_idx + local_t) * pitch_u
            slice_defs.append((u_base, rad_val, m_id))
    slice_defs.append((1.0, cycle_profile[0][1], base_mat_id))

    total_slices = len(slice_defs)
    outer_base_v = len(verts)

    if not is_helical:
        for u_base, rad_val, _ in slice_defs:
            c, _, n_v, b_v = eval_spine_at_u(u_base)
            for s in range(sides):
                ang = (2.0 * math.pi * s) / sides
                v_pos = c + (n_v * math.cos(ang) + b_v * math.sin(ang)) * rad_val
                verts.append(v_pos)

        for i in range(total_slices - 1):
            m_id = slice_defs[i][2]
            r0 = outer_base_v + i * sides
            r1 = outer_base_v + (i + 1) * sides
            for s in range(sides):
                s_next = (s + 1) % sides
                faces.append((r0 + s, r0 + s_next, r1 + s_next, r1 + s))
                mat_indices.append(m_id)
    else:
        for i, (u_base, rad_val, _) in enumerate(slice_defs):
            edge_fade = smoothstep(0.0, 2.0 * pitch_u, u_base) * smoothstep(0.0, 2.0 * pitch_u, 1.0 - u_base)
            for s in range(sides):
                ang_frac = s / sides
                ang = 2.0 * math.pi * ang_frac
                u_actual = max(0.0, min(1.0, u_base + ang_frac * pitch_u * edge_fade))
                c, _, n_v, b_v = eval_spine_at_u(u_actual)
                v_pos = c + (n_v * math.cos(ang) + b_v * math.sin(ang)) * rad_val
                verts.append(v_pos)

        for i in range(total_slices - 1):
            m_id = slice_defs[i][2]
            u_base = slice_defs[i][0]
            edge_fade = smoothstep(0.0, 2.0 * pitch_u, u_base) * smoothstep(0.0, 2.0 * pitch_u, 1.0 - u_base)
            r0 = outer_base_v + i * sides
            r1 = outer_base_v + (i + 1) * sides

            for s in range(sides - 1):
                faces.append((r0 + s, r0 + s + 1, r1 + s + 1, r1 + s))
                mat_indices.append(m_id)

            if edge_fade > 0.5 and (i + 1 + steps_per_ring) < total_slices:
                w0 = outer_base_v + (i + steps_per_ring) * sides
                w1 = outer_base_v + (i + 1 + steps_per_ring) * sides
                faces.append((r0 + sides - 1, w0, w1, r1 + sides - 1))
                mat_indices.append(m_id)
            else:
                faces.append((r0 + sides - 1, r0, r1, r1 + sides - 1))
                mat_indices.append(m_id)

    wall_t = max(0.0003, r_outer * props.corrugated_wall_thickness)
    mouth_depth_slices = min(total_slices - 1, steps_per_ring * 3)

    if cap_start:
        if props.corrugated_hollow_ends and mouth_depth_slices >= 2:
            inner_start_v = len(verts)
            for i in range(mouth_depth_slices):
                u_base, rad_val, _ = slice_defs[i]
                r_in_wall = max(0.0002, rad_val - wall_t)
                c, _, n_v, b_v = eval_spine_at_u(u_base)
                for s in range(sides):
                    ang = (2.0 * math.pi * s) / sides
                    v_pos = c + (n_v * math.cos(ang) + b_v * math.sin(ang)) * r_in_wall
                    verts.append(v_pos)

            for s in range(sides):
                s_next = (s + 1) % sides
                faces.append((outer_base_v + s_next, outer_base_v + s, inner_start_v + s, inner_start_v + s_next))
                mat_indices.append(base_mat_id)

            for i in range(mouth_depth_slices - 1):
                r0 = inner_start_v + i * sides
                r1 = inner_start_v + (i + 1) * sides
                for s in range(sides):
                    s_next = (s + 1) % sides
                    faces.append((r0 + s_next, r0 + s, r1 + s, r1 + s_next))
                    mat_indices.append(base_mat_id)

            deep_r = inner_start_v + (mouth_depth_slices - 1) * sides
            faces.append(tuple(deep_r + s for s in reversed(range(sides))))
            mat_indices.append(7)
        else:
            faces.append(tuple(outer_base_v + s for s in reversed(range(sides))))
            mat_indices.append(base_mat_id)

    if cap_end:
        last_outer_ring = outer_base_v + (total_slices - 1) * sides
        if props.corrugated_hollow_ends and mouth_depth_slices >= 2:
            inner_end_v = len(verts)
            start_slice_idx = total_slices - mouth_depth_slices
            for i in range(start_slice_idx, total_slices):
                u_base, rad_val, _ = slice_defs[i]
                r_in_wall = max(0.0002, rad_val - wall_t)
                c, _, n_v, b_v = eval_spine_at_u(u_base)
                for s in range(sides):
                    ang = (2.0 * math.pi * s) / sides
                    v_pos = c + (n_v * math.cos(ang) + b_v * math.sin(ang)) * r_in_wall
                    verts.append(v_pos)

            last_inner_ring = inner_end_v + (mouth_depth_slices - 1) * sides
            for s in range(sides):
                s_next = (s + 1) % sides
                faces.append((last_outer_ring + s, last_outer_ring + s_next, last_inner_ring + s_next, last_inner_ring + s))
                mat_indices.append(base_mat_id)

            for i in range(mouth_depth_slices - 1):
                r0 = inner_end_v + i * sides
                r1 = inner_end_v + (i + 1) * sides
                for s in range(sides):
                    s_next = (s + 1) % sides
                    faces.append((r0 + s_next, r0 + s, r1 + s, r1 + s_next))
                    mat_indices.append(base_mat_id)

            faces.append(tuple(inner_end_v + s for s in range(sides)))
            mat_indices.append(7)
        else:
            faces.append(tuple(last_outer_ring + s for s in range(sides)))
            mat_indices.append(base_mat_id)


def add_detailed_braided_rope(verts, faces, mat_indices, wire_pts, tangents, normals, binormals, props, mat_id, cap_start=True, cap_end=True, radius_override=None):
    """Tạo Dây Thừng Bện (Hawser-Laid Twisted Rope) có gân thớ sợi nhỏ trên từng tao dây."""
    n_pts = len(wire_pts)
    if n_pts < 2:
        return

    base_r = radius_override if radius_override else props.cable_radius
    ply_count = max(2, props.rope_ply_count)
    twists = props.rope_twists
    ply_r = base_r * 0.56
    offset_r = ply_r * props.rope_ply_squeeze
    sides = max(8, props.cable_sides)
    grooves = props.rope_fiber_grooves
    groove_depth = props.rope_fiber_depth

    for p_idx in range(ply_count):
        base_phase = (2.0 * math.pi * p_idx) / ply_count
        base_v_idx = len(verts)

        for i in range(n_pts):
            u = i / (n_pts - 1)
            theta = base_phase + u * twists * 2.0 * math.pi
            cos_th = math.cos(theta)
            sin_th = math.sin(theta)

            out_dir = (normals[i] * cos_th + binormals[i] * sin_th).normalized()
            side_dir = (-normals[i] * sin_th + binormals[i] * cos_th).normalized()
            ply_center = wire_pts[i] + out_dir * offset_r

            end_taper = 1.0
            if not cap_start and u < 0.04:
                end_taper = 0.82 + 0.18 * (u / 0.04)
            if not cap_end and u > 0.96:
                end_taper = 0.82 + 0.18 * ((1.0 - u) / 0.04)

            for s in range(sides):
                alpha = (2.0 * math.pi * s) / sides
                cos_a = math.cos(alpha)
                sin_a = math.sin(alpha)

                radial_shape = 1.0 + (0.10 * cos_a if cos_a > 0 else 0.18 * cos_a)

                if grooves > 0 and groove_depth > 0.0:
                    outer_mask = max(0.15, 0.55 + 0.45 * cos_a)
                    fiber_wave = math.sin(grooves * alpha - u * twists * 5.0 * math.pi)
                    ridge = 1.0 + groove_depth * outer_mask * fiber_wave
                else:
                    ridge = 1.0

                r_final = ply_r * radial_shape * ridge * end_taper
                v_pos = ply_center + (out_dir * cos_a + side_dir * sin_a) * r_final
                verts.append(v_pos)

        for i in range(n_pts - 1):
            r0 = base_v_idx + i * sides
            r1 = base_v_idx + (i + 1) * sides
            for s in range(sides):
                s_next = (s + 1) % sides
                faces.append((r0 + s, r0 + s_next, r1 + s_next, r1 + s))
                mat_indices.append(mat_id)

        if cap_start:
            faces.append(tuple(base_v_idx + s for s in reversed(range(sides))))
            mat_indices.append(mat_id)
        if cap_end:
            last_r = base_v_idx + (n_pts - 1) * sides
            faces.append(tuple(last_r + s for s in range(sides)))
            mat_indices.append(mat_id)


def add_rope_leather_sleeve(verts, faces, mat_indices, pos, direction, normal, binormal, rope_r, sleeve_len, sides):
    """Tạo Đầu Bọc Da / Vải Khâu ở đầu mút dây thừng."""
    r_sleeve = rope_r * 1.12
    mat_sleeve = 13

    profile = [
        (0.00, r_sleeve * 0.86, r_sleeve * 0.86, 0.00),
        (0.03, r_sleeve * 1.03, r_sleeve * 1.03, 0.00),
        (0.07, r_sleeve * 0.99, r_sleeve * 0.99, 0.00),
        (0.11, r_sleeve * 1.02, r_sleeve * 1.01, 0.01),
        (0.35, r_sleeve * 0.98, r_sleeve * 0.95, 0.02),
        (0.65, r_sleeve * 0.95, r_sleeve * 0.90, 0.03),
        (0.85, r_sleeve * 0.92, r_sleeve * 0.84, 0.04),
        (0.93, r_sleeve * 0.84, r_sleeve * 0.72, 0.05),
        (0.98, r_sleeve * 0.55, r_sleeve * 0.45, 0.05),
        (1.00, r_sleeve * 0.15, r_sleeve * 0.12, 0.05),
    ]

    ring_count = len(profile)
    base_v = len(verts)
    for u_p, rx, ry, bend in profile:
        c = pos + direction * (u_p * sleeve_len) + normal * (bend * rope_r)
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            v_pos = c + normal * (rx * math.cos(ang)) + binormal * (ry * math.sin(ang))
            verts.append(v_pos)

    for i in range(ring_count - 1):
        r0 = base_v + i * sides
        r1 = base_v + (i + 1) * sides
        for s in range(sides):
            s_next = (s + 1) % sides
            faces.append((r0 + s, r0 + s_next, r1 + s_next, r1 + s))
            mat_indices.append(mat_sleeve)

    faces.append(tuple(base_v + s for s in reversed(range(sides))))
    mat_indices.append(mat_sleeve)
    last_r = base_v + (ring_count - 1) * sides
    faces.append(tuple(last_r + s for s in range(sides)))
    mat_indices.append(mat_sleeve)


def add_stadium_chain_links_along_curve(verts, faces, mat_indices, pts, props, mat_id):
    """Tạo Dây Xích Kim Loại chuẩn dáng Stadium/Oval cạnh thẳng."""
    if len(pts) < 2:
        return

    r_wire = max(0.0005, props.chain_wire_radius)
    outer_W = max(props.chain_link_width, r_wire * 2.55)
    outer_L = max(props.chain_link_length, outer_W * 1.25, r_wire * 4.4)

    r_arc = max(r_wire * 0.25, (outer_W * 0.5) - r_wire)
    half_straight = max(0.0, (outer_L * 0.5) - r_arc - r_wire)

    inner_hole_len = 2.0 * (half_straight + r_arc - r_wire)
    pitch = max(r_wire * 2.05, inner_hole_len * props.chain_overlap)

    cum_dist = [0.0]
    for i in range(1, len(pts)):
        cum_dist.append(cum_dist[-1] + (pts[i] - pts[i - 1]).length)
    total_len = cum_dist[-1]
    if total_len < pitch * 0.4:
        return

    num_links = max(1, int((total_len - r_wire * 2.0) / pitch) + 1)
    tangents, normals, binormals = compute_parallel_transport_frames(pts)

    arc_segs = max(6, props.chain_arc_segments)
    tube_sides = max(6, props.chain_tube_sides)
    use_seam = props.chain_weld_seam

    link_spine_template = []

    for k in range(arc_segs + 1):
        ang = (math.pi * k) / arc_segs
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)
        z_co = half_straight + r_arc * sin_a
        x_co = r_arc * cos_a
        link_spine_template.append((z_co, x_co, cos_a, sin_a, 1.0))

    if half_straight > 1e-5:
        if use_seam:
            seam_w = min(half_straight * 0.35, r_wire * 0.18)
            straight_z_steps = [
                (half_straight * 0.5, 1.0),
                (seam_w, 1.0),
                (0.0, 0.94),
                (-seam_w, 1.0),
                (-half_straight * 0.5, 1.0),
            ]
        else:
            straight_z_steps = [(0.0, 1.0)]

        for z_val, r_sc in straight_z_steps:
            link_spine_template.append((z_val, -r_arc, -1.0, 0.0, r_sc))

    for k in range(arc_segs + 1):
        ang = math.pi + (math.pi * k) / arc_segs
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)
        z_co = -half_straight + r_arc * sin_a
        x_co = r_arc * cos_a
        link_spine_template.append((z_co, x_co, cos_a, sin_a, 1.0))

    if half_straight > 1e-5:
        if use_seam:
            seam_w = min(half_straight * 0.35, r_wire * 0.18)
            straight_z_steps_right = [
                (-half_straight * 0.5, 1.0),
                (-seam_w, 1.0),
                (0.0, 0.94),
                (seam_w, 1.0),
                (half_straight * 0.5, 1.0),
            ]
        else:
            straight_z_steps_right = [(0.0, 1.0)]

        for z_val, r_sc in straight_z_steps_right:
            link_spine_template.append((z_val, r_arc, 1.0, 0.0, r_sc))

    ring_segs = len(link_spine_template)
    seg_idx = 0

    for link_idx in range(num_links):
        target_d = min(total_len, r_wire + (link_idx + 0.5) * pitch)
        if target_d > total_len:
            break

        while seg_idx < len(cum_dist) - 2 and cum_dist[seg_idx + 1] < target_d:
            seg_idx += 1
        d0, d1 = cum_dist[seg_idx], cum_dist[seg_idx + 1]
        t = (target_d - d0) / (d1 - d0) if (d1 - d0) > 1e-8 else 0.0

        c_pos = pts[seg_idx].lerp(pts[seg_idx + 1], t)
        t_vec = tangents[seg_idx].lerp(tangents[seg_idx + 1], t).normalized()
        n_vec = normals[seg_idx].lerp(normals[seg_idx + 1], t).normalized()
        b_vec = t_vec.cross(n_vec).normalized()

        rot_deg = (link_idx % 2) * 90.0 + link_idx * props.chain_twist_per_link
        rot_rad = math.radians(rot_deg)
        cos_r = math.cos(rot_rad)
        sin_r = math.sin(rot_rad)

        n_use = (n_vec * cos_r + b_vec * sin_r).normalized()
        b_use = (-n_vec * sin_r + b_vec * cos_r).normalized()

        base_v = len(verts)
        for z_co, x_co, nx, nz, r_sc in link_spine_template:
            ring_center = c_pos + t_vec * z_co + n_use * x_co
            radial_out = (n_use * nx + t_vec * nz).normalized()
            cur_r = r_wire * r_sc

            for s_i in range(tube_sides):
                phi = (2.0 * math.pi * s_i) / tube_sides
                v_pt = ring_center + (radial_out * math.cos(phi) + b_use * math.sin(phi)) * cur_r
                verts.append(v_pt)

        for r_i in range(ring_segs):
            r_next = (r_i + 1) % ring_segs
            row0 = base_v + r_i * tube_sides
            row1 = base_v + r_next * tube_sides
            for s_i in range(tube_sides):
                s_next = (s_i + 1) % tube_sides
                faces.append((row0 + s_i, row0 + s_next, row1 + s_next, row1 + s_i))
                mat_indices.append(mat_id)


def add_drag_chain_carrier(verts, faces, mat_indices, centers, tangents, normals, binormals, total_len, inner_r, pitch, link_len, thickness):
    """Tạo vỏ Xích Nhựa / Kim Loại Luồn Cáp CNC (Drag Chain) bọc ngoài bó dây."""
    if len(centers) < 2 or total_len < 1e-4:
        return

    num_pts = len(centers)
    step = max(0.015, pitch)
    count = max(2, int(total_len / step))
    half_l = min(step * 0.42, link_len * 0.5)
    rx = inner_r + thickness
    ry = inner_r * 0.88 + thickness

    for k in range(1, count):
        u = k / count
        f_idx = u * (num_pts - 1)
        i0 = int(f_idx)
        i1 = min(num_pts - 1, i0 + 1)
        frac = f_idx - i0

        c = centers[i0].lerp(centers[i1], frac)
        t_v = tangents[i0].lerp(tangents[i1], frac).normalized()
        n_v = normals[i0].lerp(normals[i1], frac).normalized()
        b_v = t_v.cross(n_v).normalized()

        bevel = min(rx, ry) * 0.25
        profile_2d = [
            (rx, ry - bevel), (rx - bevel, ry),
            (-rx + bevel, ry), (-rx, ry - bevel),
            (-rx, -ry + bevel), (-rx + bevel, -ry),
            (rx - bevel, -ry), (rx, -ry + bevel),
        ]
        sides = len(profile_2d)
        inner_scale = max(0.65, (inner_r / max(rx, 0.001)))

        base_v = len(verts)
        ring_configs = [
            (-half_l, inner_scale),
            (half_l, inner_scale),
            (half_l, 1.0),
            (-half_l, 1.0),
        ]
        for dz, sc in ring_configs:
            rc = c + t_v * dz
            for px, py in profile_2d:
                verts.append(rc + n_v * (px * sc) + b_v * (py * sc))

        link_mat = 5 if (k % 2 == 0) else 2
        for r_idx in range(4):
            r_next = (r_idx + 1) % 4
            row0 = base_v + r_idx * sides
            row1 = base_v + r_next * sides
            for s in range(sides):
                s_next = (s + 1) % sides
                faces.append((row0 + s, row0 + s_next, row1 + s_next, row1 + s))
                mat_indices.append(link_mat)


def add_procedural_connector_by_type(verts, faces, mat_indices, conn_style, pos, direction, normal, binormal, cable_r, conn_scale, conn_len, sides, is_blue_cable):
    """Tạo 1 trong 6 loại đầu giắc cắm / bọc đầu dây thừng."""
    if conn_style == 'ROPE_SLEEVE':
        add_rope_leather_sleeve(verts, faces, mat_indices, pos, direction, normal, binormal, cable_r, conn_len, max(12, sides))
        return

    r_max = cable_r * conn_scale
    collar_mat = 3 if is_blue_cable else 2

    if conn_style == 'SPEAKON':
        profile = [
            (0.00, cable_r * 1.15, 2),
            (0.26, r_max * 0.72, 2),
            (0.30, r_max * 0.88, 2),
            (0.56, r_max * 0.96, 2),
            (0.58, r_max * 1.08, collar_mat),
            (0.75, r_max * 1.08, collar_mat),
            (0.77, r_max * 0.82, 2),
            (0.85, r_max * 0.82, 2),
            (0.86, r_max * 0.66, 7),
            (1.00, r_max * 0.64, 5),
        ]
    elif conn_style == 'XLR':
        profile = [
            (0.00, cable_r * 1.12, 2),
            (0.12, r_max * 0.58, 2),
            (0.15, r_max * 0.52, 2),
            (0.26, r_max * 0.68, 2),
            (0.28, r_max * 0.82, 7),
            (0.80, r_max * 0.82, 7),
            (0.81, r_max * 0.88, 5),
            (0.90, r_max * 0.88, 5),
            (0.91, r_max * 0.76, 2),
            (1.00, r_max * 0.76, 2),
        ]
    elif conn_style == 'TRS_JACK':
        ring_mat = 3 if is_blue_cable else 8
        profile = [
            (0.00, cable_r * 1.10, 2),
            (0.16, r_max * 0.52, 2),
            (0.18, r_max * 0.76, 7),
            (0.44, r_max * 0.76, 7),
            (0.45, r_max * 0.79, ring_mat),
            (0.52, r_max * 0.79, ring_mat),
            (0.54, r_max * 0.45, 6),
            (0.56, cable_r * 0.72, 6),
            (0.82, cable_r * 0.72, 6),
            (0.83, cable_r * 0.70, 2),
            (0.87, cable_r * 0.70, 2),
            (0.92, cable_r * 0.82, 6),
            (1.00, cable_r * 0.25, 6),
        ]
    elif conn_style == 'BNC_RCA':
        band_mat = 3 if is_blue_cable else 8
        profile = [
            (0.00, cable_r * 1.15, 2),
            (0.22, r_max * 0.65, 2),
            (0.24, r_max * 0.72, band_mat),
            (0.38, r_max * 0.72, band_mat),
            (0.40, r_max * 0.98, 5),
            (0.66, r_max * 0.98, 5),
            (0.68, r_max * 0.62, 6),
            (0.85, r_max * 0.58, 6),
            (0.86, cable_r * 0.35, 6),
            (1.00, cable_r * 0.30, 6),
        ]
    else:  # 'AVIATION'
        profile = [
            (0.00, cable_r * 1.15, 2),
            (0.20, r_max * 0.62, 2),
            (0.22, r_max * 0.74, 5),
            (0.42, r_max * 0.74, 5),
            (0.44, r_max * 0.60, 7),
            (0.52, r_max * 0.60, 7),
            (0.54, r_max * 1.15, 5),
            (0.76, r_max * 1.15, 5),
            (0.78, r_max * 0.75, 7),
            (1.00, r_max * 0.72, 5),
        ]

    centers = [pos + direction * (p[0] * conn_len) for p in profile]
    tangents = [direction for _ in profile]
    normals = [normal for _ in profile]
    binormals = [binormal for _ in profile]
    radii = [p[1] for p in profile]
    mat_ids = [p[2] for p in profile[:-1]]

    add_tube_along_frames(
        verts, faces, mat_indices,
        centers, tangents, normals, binormals,
        radii, sides, mat_ids, cap_start=True, cap_end=True
    )


def add_cable_tie(verts, faces, mat_indices, center, tangent, normal, binormal, inner_r, width, thickness, sides, add_buckle=True, tie_mat_id=4):
    """Tạo vòng chun buộc / dây rút hoặc đai bọc quanh bó dây."""
    half_w = width * 0.5
    outer_r = inner_r + thickness
    base_v = len(verts)

    ring_offsets = [
        (-half_w, inner_r),
        (half_w, inner_r),
        (half_w, outer_r),
        (-half_w, outer_r),
    ]

    for dz, r in ring_offsets:
        c = center + tangent * dz
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            p = c + (normal * math.cos(ang) + binormal * math.sin(ang)) * r
            verts.append(p)

    for r_idx in range(4):
        r_next = (r_idx + 1) % 4
        row0 = base_v + r_idx * sides
        row1 = base_v + r_next * sides
        for s in range(sides):
            s_next = (s + 1) % sides
            faces.append((row0 + s, row0 + s_next, row1 + s_next, row1 + s))
            mat_indices.append(tie_mat_id)

    if add_buckle:
        b_base = len(verts)
        b_center = center + normal * (outer_r + thickness * 0.55)
        hx = thickness * 1.15
        hy = width * 0.55
        hz = width * 0.68

        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pt = b_center + normal * (sx * hx) + binormal * (sy * hy) + tangent * (sz * hz)
                    verts.append(pt)

        box_faces = [
            (0, 1, 3, 2), (4, 6, 7, 5),
            (0, 4, 5, 1), (2, 3, 7, 6),
            (0, 2, 6, 4), (1, 5, 7, 3)
        ]
        for bf in box_faces:
            faces.append(tuple(b_base + idx for idx in bf))
            mat_indices.append(tie_mat_id)


# =====================================================================
# DỰNG LƯỚI LOW-POLY BAO TRÙM (CYLINDER HOẶC PLANE ÔM SÁT HIGH-POLY)
# =====================================================================

def build_low_poly_wrapper(context, bundle_obj, resampled_strands, avg_total_len, tie_positions):
    """Tạo hoặc cập nhật đối tượng Low-Poly (Cylinder hoặc Plane) ôm sát High-Poly kèm UVMap."""
    props = bundle_obj.cable_bundle_props
    low_obj = props.target_low_poly

    if not props.use_low_poly:
        if low_obj:
            low_obj.hide_set(True)
        return

    if low_obj is None:
        low_mesh = bpy.data.meshes.new(f"{bundle_obj.name}_LowMesh")
        low_obj = bpy.data.objects.new(f"{bundle_obj.name}_Low", low_mesh)
        context.collection.objects.link(low_obj)
        props.target_low_poly = low_obj

    low_obj.hide_set(False)
    low_obj.cable_bundle_props.is_low_poly = True
    low_obj.cable_bundle_props.parent_bundle = bundle_obj
    low_obj.matrix_world = bundle_obj.matrix_world.copy()

    if props.low_xray_display:
        low_obj.display_type = 'WIRE'
        low_obj.show_in_front = True
    else:
        low_obj.display_type = 'TEXTURED'
        low_obj.show_in_front = False

    conn_len = props.connector_length
    trim_s = (conn_len * 0.85) if (props.use_start_connector and props.align_connector_to_tip and not props.low_cover_connectors) else 0.0
    trim_e = (conn_len * 0.85) if (props.use_end_connector and props.align_connector_to_tip and not props.low_cover_connectors) else 0.0

    low_segs = max(4, props.low_segments)
    strand_low_pts = []
    for _, high_pts, _ in resampled_strands:
        used_pts = trim_polyline_ends(high_pts, trim_s, trim_e) if (trim_s > 0.0 or trim_e > 0.0) else high_pts
        s_low, _ = resample_polyline(used_pts, low_segs)
        strand_low_pts.append(s_low)

    num_strands = len(strand_low_pts)
    if num_strands == 0:
        return

    centers = []
    for i in range(low_segs):
        c = Vector((0.0, 0.0, 0.0))
        for s_pts in strand_low_pts:
            c += s_pts[i]
        centers.append(c / num_strands)

    tangents, normals, binormals = compute_parallel_transport_frames(centers)

    base_item_r = props.cable_radius * (1.0 + props.cable_radius_variation * 0.5)
    if props.strand_geo_mode == 'CHAIN':
        outer_W = max(props.chain_link_width, props.chain_wire_radius * 2.55)
        base_item_r = outer_W * 0.52
    elif props.strand_geo_mode == 'ROPE_BRAID':
        ply_r = props.cable_radius * 0.56
        base_item_r = ply_r * (props.rope_ply_squeeze + 1.12)
    elif props.strand_geo_mode == 'COILED_SPRING':
        base_item_r = props.cable_radius * (1.0 + props.spring_radius_Ratio)
    elif props.strand_geo_mode == 'CORRUGATED':
        base_item_r = props.cable_radius * 1.03

    if props.use_drag_chain:
        base_item_r += props.tie_thickness * 2.2

    conn_u_zone = (conn_len * 1.05) / max(avg_total_len, 0.001)
    half_tie_u = (props.tie_width * 0.65) / max(avg_total_len, 0.001)

    extra_item_radii = []
    for i in range(low_segs):
        u = i / (low_segs - 1)
        r_item = base_item_r

        if props.low_cover_connectors and props.strand_geo_mode != 'CHAIN':
            in_start_conn = props.use_start_connector and (u <= conn_u_zone)
            in_end_conn = props.use_end_connector and (u >= (1.0 - conn_u_zone))
            if in_start_conn or in_end_conn:
                if props.connector_mode == 'SINGLE_PROCEDURAL' and props.single_connector_style == 'ROPE_SLEEVE':
                    r_item = max(r_item, base_item_r * 1.12)
                else:
                    r_item = max(r_item, props.cable_radius * props.connector_scale * 1.05)

        if props.use_ties and tie_positions:
            for tp in tie_positions:
                if abs(u - tp) <= half_tie_u:
                    r_item += props.tie_thickness
                    break

        extra_item_radii.append(r_item)

    if props.low_profile_smooth > 0:
        extra_item_radii = smooth_1d_array(extra_item_radii, passes=props.low_profile_smooth)

    slice_2d_coords = []
    max_circle_radii = []
    for i in range(low_segs):
        c = centers[i]
        n = normals[i]
        b = binormals[i]
        r_item = extra_item_radii[i]
        pts_2d = []
        max_r = r_item
        for s_pts in strand_low_pts:
            rel = s_pts[i] - c
            dx = rel.dot(n)
            dy = rel.dot(b)
            pts_2d.append((dx, dy))
            dist = math.hypot(dx, dy) + r_item
            if dist > max_r:
                max_r = dist
        slice_2d_coords.append(pts_2d)
        max_circle_radii.append(max_r)

    if props.low_profile_smooth > 0:
        max_circle_radii = smooth_1d_array(max_circle_radii, passes=props.low_profile_smooth)

    verts = []
    faces = []
    face_uvs = []

    if props.low_poly_mode == 'CYLINDER':
        sides = max(3, props.low_sides)
        tightness = props.low_tightness

        angle_radii_grid = []
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            ux = math.cos(ang)
            uy = math.sin(ang)
            r_col = []
            for i in range(low_segs):
                r_item = extra_item_radii[i]
                r_circ = max_circle_radii[i]
                r_dir = r_item
                for dx, dy in slice_2d_coords[i]:
                    proj = dx * ux + dy * uy + r_item
                    if proj > r_dir:
                        r_dir = proj
                r_blend = r_circ * (1.0 - tightness) + r_dir * tightness
                r_col.append(max(0.0005, r_blend + props.low_offset))

            if props.low_profile_smooth > 0:
                r_col = smooth_1d_array(r_col, passes=props.low_profile_smooth)
            angle_radii_grid.append(r_col)

        for i in range(low_segs):
            c = centers[i]
            n = normals[i]
            b = binormals[i]
            for s in range(sides):
                ang = (2.0 * math.pi * s) / sides
                r_val = angle_radii_grid[s][i]
                v_pos = c + (n * math.cos(ang) + b * math.sin(ang)) * r_val
                verts.append(v_pos)

        for i in range(low_segs - 1):
            v0 = i / (low_segs - 1)
            v1 = (i + 1) / (low_segs - 1)
            r0 = i * sides
            r1 = (i + 1) * sides
            for s in range(sides):
                s_next = (s + 1) % sides
                u0 = s / sides
                u1 = (s + 1) / sides
                faces.append((r0 + s, r0 + s_next, r1 + s_next, r1 + s))
                face_uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

        if props.low_cap_ends:
            faces.append(tuple(s for s in reversed(range(sides))))
            cap_uv_start = [
                (0.5 + 0.45 * math.cos((2.0 * math.pi * s) / sides),
                 0.5 + 0.45 * math.sin((2.0 * math.pi * s) / sides))
                for s in reversed(range(sides))
            ]
            face_uvs.append(cap_uv_start)

            last_r = (low_segs - 1) * sides
            faces.append(tuple(last_r + s for s in range(sides)))
            cap_uv_end = [
                (0.5 + 0.45 * math.cos((2.0 * math.pi * s) / sides),
                 0.5 + 0.45 * math.sin((2.0 * math.pi * s) / sides))
                for s in range(sides)
            ]
            face_uvs.append(cap_uv_end)

    else:
        cuts = max(1, props.low_plane_cuts)
        cols = cuts + 1
        rot_rad = math.radians(props.low_plane_angle)
        cos_a = math.cos(rot_rad)
        sin_a = math.sin(rot_rad)

        w_min_arr = []
        w_max_arr = []
        h_top_arr = []

        for i in range(low_segs):
            r_item = extra_item_radii[i]
            min_w = -r_item
            max_w = r_item
            max_h = r_item
            for dx, dy in slice_2d_coords[i]:
                proj_w = dx * cos_a + dy * sin_a
                proj_h = -dx * sin_a + dy * cos_a
                if proj_w - r_item < min_w:
                    min_w = proj_w - r_item
                if proj_w + r_item > max_w:
                    max_w = proj_w + r_item
                if abs(proj_h) + r_item > max_h:
                    max_h = abs(proj_h) + r_item

            w_min_arr.append(min_w - props.low_offset)
            w_max_arr.append(max_w + props.low_offset)
            h_top_arr.append(max_h + props.low_offset)

        if props.low_profile_smooth > 0:
            w_min_arr = smooth_1d_array(w_min_arr, passes=props.low_profile_smooth)
            w_max_arr = smooth_1d_array(w_max_arr, passes=props.low_profile_smooth)
            h_top_arr = smooth_1d_array(h_top_arr, passes=props.low_profile_smooth)

        arc = props.low_plane_arc
        for i in range(low_segs):
            c = centers[i]
            n = normals[i]
            b = binormals[i]
            w_axis = (n * cos_a + b * sin_a).normalized()
            h_axis = (-n * sin_a + b * cos_a).normalized()

            w_min = w_min_arr[i]
            w_max = w_max_arr[i]
            h_top = h_top_arr[i]

            for col_idx in range(cols):
                frac = col_idx / cuts
                x_norm = frac * 2.0 - 1.0
                w_pos = w_min + frac * (w_max - w_min)

                arch_factor = math.cos(x_norm * math.pi * 0.48) if cuts > 1 else 1.0
                h_pos = (h_top * arch_factor * arc) + (props.low_offset if abs(arc) < 1e-4 else 0.0)

                v_pos = c + w_axis * w_pos + h_axis * h_pos
                verts.append(v_pos)

        for i in range(low_segs - 1):
            v0 = i / (low_segs - 1)
            v1 = (i + 1) / (low_segs - 1)
            r0 = i * cols
            r1 = (i + 1) * cols
            for col_idx in range(cuts):
                u0 = col_idx / cuts
                u1 = (col_idx + 1) / cuts
                faces.append((r0 + col_idx, r0 + col_idx + 1, r1 + col_idx + 1, r1 + col_idx))
                face_uvs.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

    low_mesh = low_obj.data
    low_mesh.clear_geometry()
    ensure_low_poly_material(low_mesh)

    if verts and faces:
        low_mesh.from_pydata(verts, [], faces)
        if props.smooth_shading:
            low_mesh.polygons.foreach_set("use_smooth", [True] * len(faces))

        uv_layer = low_mesh.uv_layers.get("UVMap")
        if uv_layer is None:
            uv_layer = low_mesh.uv_layers.new(name="UVMap")

        loop_idx = 0
        for f_uv in face_uvs:
            for uv_coord in f_uv:
                uv_layer.data[loop_idx].uv = uv_coord
                loop_idx += 1

        low_mesh.update()


# =====================================================================
# TÍNH TOÁN ĐƯỜNG ĐI DÂY NỐI 2 FACE (GRAVITY SAG) & STRAND CURVES
# =====================================================================

def get_or_create_strand_collection(context, bundle_obj):
    props = bundle_obj.cable_bundle_props
    coll = props.strand_collection
    if coll is None:
        coll_name = f"{bundle_obj.name}_Strands"
        coll = bpy.data.collections.get(coll_name)
        if coll is None:
            coll = bpy.data.collections.new(coll_name)
            context.scene.collection.children.link(coll)
        props.strand_collection = coll
    elif coll.name not in context.scene.collection.children:
        try:
            context.scene.collection.children.link(coll)
        except Exception:
            pass
    return coll


def compute_face_bridge_strand_paths(context, bundle_obj, num_samples_override=None):
    """
    Tính toán các sợi dây nối giữa 2 Face và thụng xuống theo trọng lực (Giống ảnh 1 & 2):
    - Rải điểm xuất phát trên bề mặt Face A và Face B.
    - Nối song song hoặc đan chéo ngẫu nhiên.
    - Áp dụng đường cong Catenary/Parabolic Sag theo hướng trọng lực (-Z) với độ lệch tầng (sag variation).
    """
    props = bundle_obj.cable_bundle_props
    curve_obj = props.source_curve
    if not curve_obj or curve_obj.type != 'CURVE':
        return []

    inv_mat = curve_obj.matrix_world.inverted()
    poly_a, poly_b = extract_face_polygons_from_curve(curve_obj, inv_mat)
    if not poly_a or not poly_b:
        return []

    c_a, n_a, u_a, v_a, hu_a, hv_a = compute_polygon_frame(poly_a)
    c_b, n_b, u_b, v_b, hu_b, hv_b = compute_polygon_frame(poly_b)

    # Vector hướng trọng lực (-Z Thế giới) chuyển về hệ tọa độ Local của Curve
    world_down_local = (inv_mat.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    span_vec = c_b - c_a
    span_dir = span_vec.normalized() if span_vec.length > 1e-5 else Vector((1.0, 0.0, 0.0))

    # Tự động hướng pháp tuyến của 2 mặt Face về phía dây rủ xuống (để dây không bị vòng ngược lên lưng Face)
    pref_dir_a = (span_dir * 0.35 + world_down_local * 0.65).normalized()
    pref_dir_b = (-span_dir * 0.35 + world_down_local * 0.65).normalized()
    if n_a.dot(pref_dir_a) < 0.0:
        n_a = -n_a
    if n_b.dot(pref_dir_b) < 0.0:
        n_b = -n_b

    if props.face_flip_normals:
        n_a = -n_a
        n_b = -n_b

    count = max(1, props.cable_count)
    rng_dist = random.Random(props.random_seed + 555)
    uv_list_a = generate_uv_samples_on_face(count, props.face_spread, props.face_distribution_mode, rng_dist)

    if props.face_pairing_mode == 'PARALLEL':
        uv_list_b = list(uv_list_a)
    elif props.face_pairing_mode == 'CONVERGE':
        uv_list_b = [(u * 0.35, v * 0.35) for u, v in uv_list_a]
    else:  # 'CROSSED_RANDOM' (Đan chéo tự nhiên như hình 2)
        uv_list_b = generate_uv_samples_on_face(count, props.face_spread, props.face_distribution_mode, rng_dist)
        rng_dist.shuffle(uv_list_b)

    num_ctrl = num_samples_override if num_samples_override else max(7, props.strand_ctrl_points)
    all_strand_ctrl_pts = []

    for c_idx in range(count):
        ua_val, va_val = uv_list_a[c_idx]
        ub_val, vb_val = uv_list_b[c_idx]

        p_start = sample_point_on_polygon(poly_a, c_a, u_a, v_a, hu_a, hv_a, ua_val, va_val)
        p_end = sample_point_on_polygon(poly_b, c_b, u_b, v_b, hu_b, hv_b, ub_val, vb_val)

        chord = p_end - p_start
        chord_len = max(0.01, chord.length)

        rng_s = random.Random(props.random_seed + c_idx * 167 + 31)

        # Độ thụng riêng của từng sợi dây (tạo tầng dây căng / dây võng sâu như ảnh 2)
        var_factor = 1.0 + rng_s.uniform(-props.face_sag_variation, props.face_sag_variation)
        # Thêm phân tầng tự nhiên để có những sợi võng sâu hẳn xuống
        tier_boost = (c_idx / max(1, count - 1)) * props.face_sag_variation * 0.45 if count > 2 else 0.0
        sag_depth = chord_len * max(0.0, props.face_sag_amount * var_factor + tier_boost * props.face_sag_amount)

        # Vector tiếp tuyến phóng ra từ 2 mặt Face
        launch_len = chord_len * props.face_normal_launch
        t_start = n_a * launch_len
        t_end = -n_b * launch_len

        # Trục ngang vuông góc với dây và trọng lực để tạo độ đưa ngang (Sway)
        side_axis = chord.cross(world_down_local)
        if side_axis.length < 1e-5:
            side_axis = u_a
        else:
            side_axis.normalize()

        sway_amp = chord_len * props.face_sway_variation * rng_s.uniform(-0.5, 0.5)
        phase_x = rng_s.uniform(0.0, math.pi * 2.0)
        phase_y = rng_s.uniform(0.0, math.pi * 2.0)
        freq = rng_s.uniform(1.5, 3.5)

        bias_exp = 2.0 ** (-props.face_sag_bias * 1.6)
        ctrl_pts = []

        for i in range(num_ctrl):
            u = i / (num_ctrl - 1)

            # Nội suy Cubic Hermite cho đường phóng từ 2 mặt Face
            u2 = u * u
            u3 = u2 * u
            h00 = 2.0 * u3 - 3.0 * u2 + 1.0
            h10 = u3 - 2.0 * u2 + u
            h01 = -2.0 * u3 + 3.0 * u2
            h11 = u3 - u2
            base_pt = h00 * p_start + h10 * t_start + h01 * p_end + h11 * t_end

            # Đường cong thụng trọng lực Catenary / Parabolic có hỗ trợ lệch tâm (Bias)
            u_biased = u ** bias_exp
            parabola = 4.0 * u_biased * (1.0 - u_biased)
            catenary_profile = (parabola ** 0.88) * (math.sin(u * math.pi) ** 0.22)
            droop_vec = world_down_local * (sag_depth * catenary_profile)

            # Độ đưa ngang và nhiễu lượn sóng nhẹ giữa các sợi dây
            env = math.sin(u * math.pi)
            sway_vec = side_axis * (sway_amp * env)
            wave_r = props.randomness * props.cable_radius * env
            nx = math.sin(u * freq * math.pi + phase_x) * wave_r
            ny = math.cos(u * freq * math.pi + phase_y) * wave_r * 0.5

            pt = base_pt + droop_vec + sway_vec + side_axis * nx + world_down_local * ny
            ctrl_pts.append(pt)

        all_strand_ctrl_pts.append((c_idx, ctrl_pts))

    return all_strand_ctrl_pts


def compute_strand_paths_from_master(context, bundle_obj, num_samples_override=None):
    """Tính toán đường đi cơ sở của từng sợi dây (Hỗ trợ cả chế độ Nối 2 Face và chế độ Đường Curve)."""
    props = bundle_obj.cable_bundle_props
    if props.is_face_bridge:
        return compute_face_bridge_strand_paths(context, bundle_obj, num_samples_override)

    curve_obj = props.source_curve
    if not curve_obj or curve_obj.type != 'CURVE':
        return []

    inv_mat = curve_obj.matrix_world.inverted()
    polylines = evaluate_curve_direct(curve_obj, inv_mat)
    if not polylines:
        return []

    world_down_local = (inv_mat.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    spacing_r = props.cable_radius * (1.0 + props.bundle_spacing)
    offsets_2d, _ = generate_bundle_offsets(props.cable_count, spacing_r, props.bundle_profile_mode)
    tie_positions = get_tie_positions(props)

    all_strand_ctrl_pts = []
    num_ctrl = num_samples_override if num_samples_override else max(4, props.strand_ctrl_points)

    for poly_idx, raw_pts in enumerate(polylines):
        pts, total_len = resample_polyline(raw_pts, num_ctrl)
        if len(pts) < 2 or total_len < 1e-5:
            continue

        tangents, normals, binormals = compute_parallel_transport_frames(pts)

        for c_idx, (ox, oy) in enumerate(offsets_2d):
            rng = random.Random(props.random_seed + c_idx * 97 + poly_idx * 1009)
            phase_x = rng.uniform(0, math.pi * 2.0)
            phase_y = rng.uniform(0, math.pi * 2.0)
            freq = rng.uniform(2.0, 4.5)
            sag_var = 1.0 + rng.uniform(-props.face_sag_variation, props.face_sag_variation)

            ctrl_pts = []
            for i in range(num_ctrl):
                u = i / (num_ctrl - 1)
                twist_ang = u * props.twist * math.pi * 2.0
                rx = ox * math.cos(twist_ang) - oy * math.sin(twist_ang)
                ry = ox * math.sin(twist_ang) + oy * math.cos(twist_ang)

                pinch_w = compute_tie_pinch_weight(u, tie_positions, total_len, props.tie_width, props.tie_falloff)
                pinch_scale = 1.0 - props.tie_pinch * 0.55 * pinch_w

                spread_scale = 1.0
                spread_zone = max(0.02, props.end_spread_length)
                if props.use_start_connector and u < spread_zone:
                    s_factor = smoothstep(0.0, 1.0, (spread_zone - u) / spread_zone)
                    spread_scale += props.end_spread * s_factor
                if props.use_end_connector and u > (1.0 - spread_zone):
                    s_factor = smoothstep(0.0, 1.0, (u - (1.0 - spread_zone)) / spread_zone)
                    spread_scale += props.end_spread * s_factor

                end_constraint = math.sin(u * math.pi)
                noise_damp = (1.0 - pinch_w * 0.92)
                noise_amp = props.randomness * props.cable_radius * end_constraint * noise_damp * pinch_scale
                nx = math.sin(u * freq * math.pi + phase_x) * noise_amp
                ny = math.cos(u * freq * math.pi + phase_y) * noise_amp

                total_scale = pinch_scale * spread_scale
                final_x = rx * total_scale + nx
                final_y = ry * total_scale + ny

                # Hỗ trợ kéo thụng trọng lực ngay cả trên đường Curve thường nếu người dùng tăng face_sag_amount
                extra_sag = Vector((0.0, 0.0, 0.0))
                if props.face_sag_amount > 0.0:
                    sag_d = total_len * props.face_sag_amount * sag_var * (4.0 * u * (1.0 - u)) * (1.0 - pinch_w * 0.8)
                    extra_sag = world_down_local * sag_d

                pt = pts[i] + normals[i] * final_x + binormals[i] * final_y + extra_sag
                ctrl_pts.append(pt)

            all_strand_ctrl_pts.append((c_idx, ctrl_pts))

    return all_strand_ctrl_pts


def sync_strand_curve_objects(context, bundle_obj, force_reset=False):
    """Tạo hoặc cập nhật các đối tượng Curve riêng lẻ cho từng sợi dây."""
    props = bundle_obj.cable_bundle_props
    curve_obj = props.source_curve
    if not curve_obj:
        return

    all_strand_ctrl_pts = compute_strand_paths_from_master(context, bundle_obj)
    if not all_strand_ctrl_pts:
        return

    coll = get_or_create_strand_collection(context, bundle_obj)

    existing_curves = [
        o for o in coll.objects
        if o.type == 'CURVE' and o.cable_bundle_props.parent_bundle == bundle_obj
    ]
    existing_curves.sort(key=lambda o: o.cable_bundle_props.strand_index)

    if props.lock_strand_curves and not force_reset and len(existing_curves) == len(all_strand_ctrl_pts):
        return

    while len(existing_curves) > len(all_strand_ctrl_pts):
        old_obj = existing_curves.pop()
        old_data = old_obj.data
        bpy.data.objects.remove(old_obj, do_unlink=True)
        if old_data.users == 0:
            bpy.data.curves.remove(old_data)

    for idx, (c_idx, ctrl_pts) in enumerate(all_strand_ctrl_pts):
        strand_name = f"{bundle_obj.name}_Strand_{idx + 1:02d}"
        if idx < len(existing_curves):
            s_obj = existing_curves[idx]
            s_data = s_obj.data
        else:
            s_data = bpy.data.curves.new(strand_name, type='CURVE')
            s_data.dimensions = '3D'
            s_data.resolution_u = 12
            s_obj = bpy.data.objects.new(strand_name, s_data)
            coll.objects.link(s_obj)
            s_obj.parent = curve_obj
            s_obj.matrix_parent_inverse = curve_obj.matrix_world.inverted()

        s_obj.cable_bundle_props.parent_bundle = bundle_obj
        s_obj.cable_bundle_props.strand_index = c_idx
        s_obj.show_in_front = props.show_strand_wires
        s_obj.matrix_world = curve_obj.matrix_world.copy()

        s_data.splines.clear()
        spline = s_data.splines.new('BEZIER')
        spline.resolution_u = 12
        spline.bezier_points.add(len(ctrl_pts) - 1)
        for p_i, pt in enumerate(ctrl_pts):
            bp = spline.bezier_points[p_i]
            bp.co = pt
            bp.handle_left_type = 'AUTO'
            bp.handle_right_type = 'AUTO'


def get_bundle_strand_curves(bundle_obj):
    props = bundle_obj.cable_bundle_props
    coll = props.strand_collection
    if not coll:
        return []
    curves = [
        o for o in coll.objects
        if o.type == 'CURVE' and o.cable_bundle_props.parent_bundle == bundle_obj
    ]
    curves.sort(key=lambda o: o.cable_bundle_props.strand_index)
    return curves


# =====================================================================
# DỰNG MESH TỔNG HỢP (HIGH-POLY + INLINE RINGS + LOW-POLY)
# =====================================================================

def pick_random_procedural_style(props, rng):
    pool = []
    if props.rand_use_speakon:
        pool.append('SPEAKON')
    if props.rand_use_xlr:
        pool.append('XLR')
    if props.rand_use_trs:
        pool.append('TRS_JACK')
    if props.rand_use_bnc:
        pool.append('BNC_RCA')
    if props.rand_use_aviation:
        pool.append('AVIATION')
    if not pool:
        pool.append('SPEAKON')
    return rng.choice(pool)


def rebuild_mesh_from_strands(context, bundle_obj):
    """Đọc các Strand Curves, siết đai buộc, dựng các kiểu dây, gắn Khớp Ring và Low-Poly."""
    global _IS_UPDATING_BUNDLE
    if _IS_UPDATING_BUNDLE:
        return
    _IS_UPDATING_BUNDLE = True

    try:
        props = bundle_obj.cable_bundle_props
        curve_obj = props.source_curve
        if not curve_obj or curve_obj.type != 'CURVE':
            return

        bundle_obj.matrix_world = curve_obj.matrix_world.copy()
        inv_bundle_mat = bundle_obj.matrix_world.inverted()

        verts = []
        faces = []
        mat_indices = []
        custom_conn_instances = []

        min_segs = 180 if props.strand_geo_mode in {'ROPE_BRAID', 'COILED_SPRING', 'HYBRID_MIX'} else 48
        num_pts = max(min_segs, props.curve_segments)

        # 1. Lấy đường đi của các sợi dây
        raw_strand_polylines = []
        if props.use_individual_curves:
            strand_objs = get_bundle_strand_curves(bundle_obj)
            if not strand_objs:
                sync_strand_curve_objects(context, bundle_obj, force_reset=True)
                strand_objs = get_bundle_strand_curves(bundle_obj)

            for s_obj in strand_objs:
                s_obj.show_in_front = props.show_strand_wires
                polys = evaluate_curve_direct(s_obj, inv_bundle_mat)
                if polys:
                    raw_strand_polylines.append((s_obj.cable_bundle_props.strand_index, polys[0]))
        else:
            raw_strand_polylines = compute_strand_paths_from_master(context, bundle_obj, num_samples_override=num_pts)

        if not raw_strand_polylines:
            return

        # 2. Lấy mẫu đồng bộ tất cả các sợi dây
        resampled_strands = []
        avg_total_len = 0.0
        for c_idx, raw_pts in raw_strand_polylines:
            pts, t_len = resample_polyline(raw_pts, num_pts)
            if len(pts) == num_pts and t_len > 1e-5:
                resampled_strands.append((c_idx, pts, t_len))
                avg_total_len += t_len

        if not resampled_strands:
            return
        avg_total_len /= len(resampled_strands)
        num_strands = len(resampled_strands)

        # 3. Tính đường tâm chuẩn (Master Spine): Nếu là chế độ Nối 2 Face thì lấy đường tâm trung bình của chùm dây võng
        master_polys = evaluate_curve_direct(curve_obj, inv_bundle_mat)
        if not props.is_face_bridge and master_polys:
            master_pts, master_len = resample_polyline(master_polys[0], num_pts)
            master_t, master_n, master_b = compute_parallel_transport_frames(master_pts)
        else:
            master_pts = []
            for i in range(num_pts):
                c_pt = Vector((0.0, 0.0, 0.0))
                for _, s_pts, _ in resampled_strands:
                    c_pt += s_pts[i]
                master_pts.append(c_pt / num_strands)
            master_pts, master_len = resample_polyline(master_pts, num_pts)
            master_t, master_n, master_b = compute_parallel_transport_frames(master_pts)

        compact_offsets, _ = generate_bundle_offsets(
            props.cable_count, props.cable_radius * 0.96, props.bundle_profile_mode
        )
        tie_positions = get_tie_positions(props)

        # 4. Áp dụng hiệu ứng siết chặt tại vị trí đai buộc
        if props.use_ties and tie_positions and props.strand_geo_mode not in {'CHAIN', 'ROPE_BRAID'}:
            for i in range(num_pts):
                u = i / (num_pts - 1)
                pinch_w = compute_tie_pinch_weight(u, tie_positions, master_len, props.tie_width, props.tie_falloff)
                if pinch_w <= 1e-4:
                    continue

                centroid = Vector((0.0, 0.0, 0.0))
                for _, s_pts, _ in resampled_strands:
                    centroid += s_pts[i]
                centroid /= num_strands

                twist_ang = u * props.twist * math.pi * 2.0
                cos_t = math.cos(twist_ang)
                sin_t = math.sin(twist_ang)

                squeeze_scale = 1.0 - (props.tie_pinch * 0.45 * pinch_w)
                pack_blend = pinch_w * max(0.65, props.tie_pinch)

                for s_idx, (c_idx, s_pts, _) in enumerate(resampled_strands):
                    rel_vec = s_pts[i] - centroid
                    if c_idx < len(compact_offsets):
                        ox, oy = compact_offsets[c_idx]
                    else:
                        ox, oy = (0.0, 0.0)
                    rx = ox * cos_t - oy * sin_t
                    ry = ox * sin_t + oy * cos_t
                    compact_vec = (master_n[i] * rx + master_b[i] * ry) * squeeze_scale

                    new_rel = rel_vec.lerp(compact_vec, pack_blend) * (1.0 - props.tie_pinch * 0.25 * pinch_w)
                    s_pts[i] = centroid + new_rel

        # 5. Tạo các vòng Chun Buộc / Khớp Nối ôm khít quanh bó dây
        if props.use_ties and tie_positions and props.strand_geo_mode != 'CHAIN':
            half_strap_u = (props.tie_width * 0.55) / max(master_len, 0.001)
            tie_mat = 5 if props.bundle_preset == 'SEGMENTED_PIPE' else (13 if props.strand_geo_mode == 'ROPE_BRAID' else 4)

            for tp in tie_positions:
                f_idx = tp * (num_pts - 1)
                i0 = int(f_idx)
                i1 = min(num_pts - 1, i0 + 1)
                frac = f_idx - i0

                tie_center = Vector((0.0, 0.0, 0.0))
                for _, s_pts, _ in resampled_strands:
                    p_tp = s_pts[i0].lerp(s_pts[i1], frac)
                    tie_center += p_tp
                tie_center /= num_strands

                t_vec = master_t[i0].lerp(master_t[i1], frac).normalized()
                n_vec = master_n[i0].lerp(master_n[i1], frac).normalized()
                n_vec = (n_vec - t_vec * n_vec.dot(t_vec)).normalized()
                b_vec = t_vec.cross(n_vec).normalized()

                idx_min = max(0, int((tp - half_strap_u) * (num_pts - 1)))
                idx_max = min(num_pts - 1, int(math.ceil((tp + half_strap_u) * (num_pts - 1))))

                max_radial_dist = 0.0
                for _, s_pts, _ in resampled_strands:
                    p_center = s_pts[i0].lerp(s_pts[i1], frac) - tie_center
                    r_center = (p_center - t_vec * p_center.dot(t_vec)).length
                    if r_center > max_radial_dist:
                        max_radial_dist = r_center

                    for check_i in range(idx_min, idx_max + 1):
                        d_vec = s_pts[check_i] - tie_center
                        r_perp = (d_vec - t_vec * d_vec.dot(t_vec)).length
                        if r_perp > max_radial_dist:
                            max_radial_dist = r_perp

                if props.strand_geo_mode == 'ROPE_BRAID':
                    extra_r = props.cable_radius * 0.56 * (props.rope_ply_squeeze + 1.05)
                else:
                    extra_r = props.cable_radius * (1.0 + props.cable_radius_variation * 0.35)

                tie_inner_r = max_radial_dist + extra_r * 0.96

                add_cable_tie(
                    verts, faces, mat_indices,
                    tie_center, t_vec, n_vec, b_vec,
                    tie_inner_r, props.tie_width, props.tie_thickness,
                    props.tie_sides, props.add_tie_buckle, tie_mat_id=tie_mat
                )

        # 5b. Nếu bật vỏ Xích Nhựa CNC (Drag Chain Carrier)
        if props.use_drag_chain:
            max_bundle_r = props.cable_radius * 1.5
            for i in range(0, num_pts, 4):
                c = master_pts[i]
                for _, s_pts, _ in resampled_strands:
                    d = (s_pts[i] - c).length + props.cable_radius
                    if d > max_bundle_r:
                        max_bundle_r = d
            add_drag_chain_carrier(
                verts, faces, mat_indices,
                master_pts, master_t, master_n, master_b,
                master_len, max_bundle_r,
                props.drag_chain_pitch, props.drag_chain_pitch * 0.82, props.tie_thickness * 1.6
            )

        # 6. Dựng hình học cho từng sợi dây + Khớp Ring trên từng sợi + Connectors
        coll_mesh_objs = []
        if props.connector_mode == 'RANDOM_COLLECTION' and props.custom_connector_collection:
            coll_mesh_objs = [
                o for o in props.custom_connector_collection.objects
                if o.type == 'MESH' and o != bundle_obj
            ]

        for idx, (c_idx, pts, total_len) in enumerate(resampled_strands):
            rng_start = random.Random(props.connector_seed + idx * 131 + 7)
            rng_end = random.Random(props.connector_seed + idx * 313 + 19)
            rng_rad = random.Random(props.random_seed + idx * 251 + 73)

            # Tính bán kính riêng cho từng sợi dây nếu bật Độ lệch to/nhỏ (cable_radius_variation)
            r_mult = 1.0 + rng_rad.uniform(-props.cable_radius_variation, props.cable_radius_variation)
            strand_r = max(0.0005, props.cable_radius * max(0.25, r_mult))

            len_var_s = 1.0 + rng_start.uniform(-props.connector_len_variation, props.connector_len_variation)
            len_var_e = 1.0 + rng_end.uniform(-props.connector_len_variation, props.connector_len_variation)
            conn_len_s = props.connector_length * max(0.3, len_var_s)
            conn_len_e = props.connector_length * max(0.3, len_var_e)

            strand_style = props.strand_geo_mode
            if strand_style == 'HYBRID_MIX':
                if c_idx % 5 == 1:
                    strand_style = 'CORRUGATED'
                elif c_idx % 5 == 3:
                    strand_style = 'COILED_SPRING'
                else:
                    strand_style = 'SMOOTH_TUBE'

            cable_mat_id = pick_strand_material_id(props.color_mix_mode, c_idx)
            if props.strand_geo_mode == 'HYBRID_MIX':
                if strand_style == 'CORRUGATED':
                    cable_mat_id = 5 if (c_idx % 2 == 0) else 14
                elif strand_style == 'COILED_SPRING':
                    cable_mat_id = 9

            is_blue = (cable_mat_id in {1, 3})

            # --- TRƯỜNG HỢP A: DÂY XÍCH KIM LOẠI CHUẨN OVAL ---
            if strand_style == 'CHAIN':
                chain_mat = 7 if props.color_mix_mode == 'BLACK' else (6 if props.color_mix_mode == 'ORANGE' else 5)
                add_stadium_chain_links_along_curve(verts, faces, mat_indices, pts, props, chain_mat)
                continue

            orig_tangents, orig_normals, orig_binormals = compute_parallel_transport_frames(pts)
            tip_start_pos = pts[0].copy()
            tip_start_dir = -orig_tangents[0]
            tip_start_n = orig_normals[0]
            tip_start_b = orig_binormals[0]

            tip_end_pos = pts[-1].copy()
            tip_end_dir = orig_tangents[-1]
            tip_end_n = orig_normals[-1]
            tip_end_b = orig_binormals[-1]

            trim_s = conn_len_s * 0.85 if (props.use_start_connector and props.align_connector_to_tip) else 0.0
            trim_e = conn_len_e * 0.85 if (props.use_end_connector and props.align_connector_to_tip) else 0.0
            wire_pts = trim_polyline_ends(pts, trim_s, trim_e)
            s_tangents, s_normals, s_binormals = compute_parallel_transport_frames(wire_pts)

            # --- TRƯỜNG HỢP B: ỐNG RUỘT GÀ INOX / NHỰA PVC ---
            if strand_style == 'CORRUGATED':
                add_detailed_corrugated_conduit(
                    verts, faces, mat_indices,
                    wire_pts, props, cable_mat_id,
                    cap_start=not props.use_start_connector,
                    cap_end=not props.use_end_connector,
                    radius_override=strand_r
                )
                eff_rope_r = strand_r

            # --- TRƯỜNG HỢP C: DÂY THỪNG BỆN ĐA TAO ---
            elif strand_style == 'ROPE_BRAID':
                add_detailed_braided_rope(
                    verts, faces, mat_indices,
                    wire_pts, s_tangents, s_normals, s_binormals,
                    props, cable_mat_id,
                    cap_start=not props.use_start_connector,
                    cap_end=not props.use_end_connector,
                    radius_override=strand_r
                )
                eff_rope_r = strand_r * 0.56 * (props.rope_ply_squeeze + 1.0)

            # --- TRƯỜNG HỢP D: DÂY ỐNG TRỤ TRƠN / DÂY LÒ XO ---
            else:
                n_wire = len(wire_pts)
                radii = [strand_r] * n_wire
                mat_list = cable_mat_id

                if strand_style == 'COILED_SPRING':
                    coil_pts = []
                    helix_r = strand_r * props.spring_radius_Ratio
                    turns = props.spring_turns
                    for w_i in range(n_wire):
                        u_w = w_i / (n_wire - 1)
                        env = smoothstep(0.02, 0.12, u_w) * smoothstep(0.02, 0.12, 1.0 - u_w)
                        ang = u_w * turns * 2.0 * math.pi
                        offset_vec = (s_normals[w_i] * math.cos(ang) + s_binormals[w_i] * math.sin(ang)) * (helix_r * env)
                        coil_pts.append(wire_pts[w_i] + offset_vec)
                    wire_pts = coil_pts
                    s_tangents, s_normals, s_binormals = compute_parallel_transport_frames(wire_pts)
                    radii = [strand_r * 0.65] * n_wire

                add_tube_along_frames(
                    verts, faces, mat_indices,
                    wire_pts, s_tangents, s_normals, s_binormals,
                    radii, props.cable_sides, mat_list,
                    cap_start=not props.use_start_connector,
                    cap_end=not props.use_end_connector
                )
                eff_rope_r = strand_r

            # --- GẮN KHỚP NỐI / VÒNG ĐAI TRÊN TỪNG SỢI DÂY (INLINE RINGS NHƯ ẢNH 2) ---
            if props.use_inline_rings and props.inline_ring_count > 0 and strand_style == 'SMOOTH_TUBE':
                n_w = len(wire_pts)
                for r_k in range(props.inline_ring_count):
                    base_u = (r_k + 1) / (props.inline_ring_count + 1)
                    jitter = rng_rad.uniform(-0.35, 0.35) * (1.0 / (props.inline_ring_count + 1)) * props.inline_ring_jitter
                    u_ring = max(0.08, min(0.92, base_u + jitter))
                    f_i = u_ring * (n_w - 1)
                    i0 = int(f_i)
                    i1 = min(n_w - 1, i0 + 1)
                    frac = f_i - i0
                    r_pos = wire_pts[i0].lerp(wire_pts[i1], frac)
                    r_t = s_tangents[i0].lerp(s_tangents[i1], frac).normalized()
                    r_n = s_normals[i0].lerp(s_normals[i1], frac).normalized()
                    r_b = r_t.cross(r_n).normalized()
                    add_inline_ring_on_strand(
                        verts, faces, mat_indices,
                        r_pos, r_t, r_n, r_b,
                        strand_r, props.inline_ring_length, props.inline_ring_scale,
                        props.cable_sides
                    )

            # Gắn Connector / Đầu Bọc ở Đầu dây (Start)
            if props.use_start_connector:
                c_pos = wire_pts[0] if props.align_connector_to_tip else tip_start_pos
                c_dir = -s_tangents[0] if props.align_connector_to_tip else tip_start_dir
                c_n = s_normals[0] if props.align_connector_to_tip else tip_start_n
                c_b = s_binormals[0] if props.align_connector_to_tip else tip_start_b

                if props.connector_mode in {'RANDOM_PROCEDURAL', 'SINGLE_PROCEDURAL'}:
                    style = (
                        pick_random_procedural_style(props, rng_start)
                        if props.connector_mode == 'RANDOM_PROCEDURAL'
                        else props.single_connector_style
                    )
                    add_procedural_connector_by_type(
                        verts, faces, mat_indices, style,
                        c_pos, c_dir, c_n, c_b,
                        eff_rope_r, props.connector_scale, conn_len_s,
                        props.connector_sides, is_blue
                    )
                elif props.connector_mode == 'RANDOM_COLLECTION' and coll_mesh_objs:
                    chosen_obj = rng_start.choice(coll_mesh_objs)
                    custom_conn_instances.append((chosen_obj, c_pos, c_dir, c_n, props.connector_scale))
                elif props.connector_mode == 'SINGLE_CUSTOM' and props.custom_connector_obj:
                    custom_conn_instances.append((props.custom_connector_obj, c_pos, c_dir, c_n, props.connector_scale))

            # Gắn Connector / Đầu Bọc ở Cuối dây (End)
            if props.use_end_connector:
                c_pos = wire_pts[-1] if props.align_connector_to_tip else tip_end_pos
                c_dir = s_tangents[-1] if props.align_connector_to_tip else tip_end_dir
                c_n = s_normals[-1] if props.align_connector_to_tip else tip_end_n
                c_b = s_binormals[-1] if props.align_connector_to_tip else tip_end_b

                if props.connector_mode in {'RANDOM_PROCEDURAL', 'SINGLE_PROCEDURAL'}:
                    style = (
                        pick_random_procedural_style(props, rng_end)
                        if props.connector_mode == 'RANDOM_PROCEDURAL'
                        else props.single_connector_style
                    )
                    add_procedural_connector_by_type(
                        verts, faces, mat_indices, style,
                        c_pos, c_dir, c_n, c_b,
                        eff_rope_r, props.connector_scale, conn_len_e,
                        props.connector_sides, is_blue
                    )
                elif props.connector_mode == 'RANDOM_COLLECTION' and coll_mesh_objs:
                    chosen_obj = rng_end.choice(coll_mesh_objs)
                    custom_conn_instances.append((chosen_obj, c_pos, c_dir, c_n, props.connector_scale))
                elif props.connector_mode == 'SINGLE_CUSTOM' and props.custom_connector_obj:
                    custom_conn_instances.append((props.custom_connector_obj, c_pos, c_dir, c_n, props.connector_scale))

        # 7. Sao chép Geometry nếu dùng Custom Connector Objects
        for src_obj, pos, direction, up_vec, scale_val in custom_conn_instances:
            if src_obj and src_obj.type == 'MESH' and src_obj != bundle_obj:
                src_mesh = src_obj.data
                src_verts = [v.co.copy() for v in src_mesh.vertices]
                src_polys = [tuple(p.vertices) for p in src_mesh.polygons]
                rot_quat = direction.to_track_quat('Z', 'Y')
                mat = Matrix.Translation(pos) @ rot_quat.to_matrix().to_4x4() @ Matrix.Scale(scale_val * 0.25, 4)
                v_offset = len(verts)
                for sv in src_verts:
                    verts.append(mat @ sv)
                for sp in src_polys:
                    faces.append(tuple(v_offset + idx for idx in sp))
                    mat_indices.append(2)

        # Cập nhật vào Mesh của Bundle (High-Poly)
        mesh_data = bundle_obj.data
        mesh_data.clear_geometry()
        ensure_bundle_materials(mesh_data)

        if verts and faces:
            mesh_data.from_pydata(verts, [], faces)
            mesh_data.polygons.foreach_set("material_index", mat_indices)
            if props.smooth_shading:
                mesh_data.polygons.foreach_set("use_smooth", [True] * len(faces))
            mesh_data.update()

        # 8. Xây dựng / Cập nhật phiên bản Low-Poly ôm sát High-Poly
        build_low_poly_wrapper(context, bundle_obj, resampled_strands, avg_total_len, tie_positions)

    finally:
        _IS_UPDATING_BUNDLE = False


# =====================================================================
# BỘ ÁP DỤNG PRESET TỰ ĐỘNG (13 PRESETS)
# =====================================================================

def apply_cable_preset(props, context):
    global _IS_APPLYING_PRESET
    if _IS_APPLYING_PRESET:
        return
    _IS_APPLYING_PRESET = True

    try:
        p = props.bundle_preset
        props.use_drag_chain = False
        props.bundle_profile_mode = 'ROUND'
        props.strand_geo_mode = 'SMOOTH_TUBE'
        props.use_inline_rings = False
        props.cable_radius_variation = 0.0

        if p == 'BUNDLE_STD':
            props.cable_count = 16
            props.cable_radius = 0.015
            props.cable_sides = 8
            props.bundle_spacing = 0.12
            props.twist = 1.0
            props.randomness = 0.35
            props.color_mix_mode = 'MIX'
            props.use_ties = True
            props.tie_count = 4
            props.tie_pinch = 0.65
            props.use_end_connector = True
            props.connector_mode = 'RANDOM_PROCEDURAL'

        elif p == 'BUNDLE_RAINBOW':
            props.cable_count = 14
            props.cable_radius = 0.014
            props.cable_sides = 8
            props.bundle_spacing = 0.10
            props.twist = 0.8
            props.randomness = 0.40
            props.color_mix_mode = 'RAINBOW'
            props.use_ties = True
            props.tie_count = 5
            props.tie_pinch = 0.70
            props.use_end_connector = True
            props.connector_mode = 'RANDOM_PROCEDURAL'

        elif p == 'ROPE_HEMP':
            props.strand_geo_mode = 'ROPE_BRAID'
            props.cable_count = 1
            props.cable_radius = 0.032
            props.cable_sides = 16
            props.curve_segments = 220
            props.rope_ply_count = 3
            props.rope_twists = 28.0
            props.rope_ply_squeeze = 0.82
            props.rope_fiber_grooves = 7
            props.rope_fiber_depth = 0.07
            props.twist = 0.0
            props.randomness = 0.0
            props.color_mix_mode = 'ROPE_HEMP'
            props.use_ties = False
            props.use_start_connector = False
            props.use_end_connector = True
            props.connector_mode = 'SINGLE_PROCEDURAL'
            props.single_connector_style = 'ROPE_SLEEVE'
            props.connector_length = 0.18
            props.connector_len_variation = 0.0

        elif p == 'STEEL_CABLE':
            props.strand_geo_mode = 'ROPE_BRAID'
            props.cable_count = 1
            props.cable_radius = 0.025
            props.cable_sides = 14
            props.curve_segments = 200
            props.rope_ply_count = 6
            props.rope_twists = 20.0
            props.rope_ply_squeeze = 1.15
            props.rope_fiber_grooves = 5
            props.rope_fiber_depth = 0.05
            props.color_mix_mode = 'STEEL'
            props.use_ties = True
            props.tie_count = 3
            props.tie_pinch = 0.15
            props.use_end_connector = True
            props.connector_mode = 'SINGLE_PROCEDURAL'
            props.single_connector_style = 'AVIATION'

        elif p == 'CHAIN_METAL':
            props.strand_geo_mode = 'CHAIN'
            props.cable_count = 1
            props.chain_wire_radius = 0.0085
            props.chain_link_length = 0.062
            props.chain_link_width = 0.035
            props.chain_overlap = 0.92
            props.chain_tube_sides = 16
            props.chain_arc_segments = 12
            props.chain_weld_seam = True
            props.twist = 0.0
            props.randomness = 0.0
            props.color_mix_mode = 'STEEL'
            props.use_ties = False
            props.use_start_connector = False
            props.use_end_connector = False

        elif p == 'CORRUGATED_METAL':
            props.strand_geo_mode = 'CORRUGATED'
            props.corrugated_style = 'METAL_HELIX'
            props.cable_count = 1
            props.cable_radius = 0.042
            props.cable_sides = 24
            props.corrugated_rings = 85
            props.corrugated_depth = 0.32
            props.corrugated_crest_ratio = 0.72
            props.corrugated_helical = False
            props.corrugated_band_tilt = 0.35
            props.corrugated_hollow_ends = True
            props.corrugated_wall_thickness = 0.12
            props.twist = 0.0
            props.randomness = 0.0
            props.color_mix_mode = 'STEEL'
            props.use_ties = False
            props.use_start_connector = False
            props.use_end_connector = False

        elif p == 'CORRUGATED_PVC':
            props.strand_geo_mode = 'CORRUGATED'
            props.corrugated_style = 'PVC_RIBBED'
            props.cable_count = 2
            props.cable_radius = 0.035
            props.cable_sides = 24
            props.bundle_spacing = 0.15
            props.corrugated_rings = 75
            props.corrugated_depth = 0.36
            props.corrugated_crest_ratio = 0.65
            props.corrugated_helical = False
            props.corrugated_hollow_ends = True
            props.corrugated_wall_thickness = 0.10
            props.twist = 0.0
            props.randomness = 0.0
            props.color_mix_mode = 'PVC_WHITE'
            props.use_ties = False
            props.use_start_connector = False
            props.use_end_connector = False

        elif p == 'COILED_SPRING':
            props.strand_geo_mode = 'COILED_SPRING'
            props.cable_count = 1
            props.cable_radius = 0.022
            props.cable_sides = 12
            props.curve_segments = 220
            props.spring_turns = 28
            props.spring_radius_Ratio = 2.2
            props.twist = 0.0
            props.randomness = 0.0
            props.color_mix_mode = 'ORANGE'
            props.use_ties = False
            props.use_start_connector = True
            props.use_end_connector = True
            props.end_spread = 0.0

        elif p == 'DRAG_CHAIN':
            props.cable_count = 8
            props.cable_radius = 0.013
            props.cable_sides = 8
            props.bundle_spacing = 0.05
            props.twist = 0.2
            props.randomness = 0.15
            props.color_mix_mode = 'RAINBOW'
            props.use_ties = False
            props.use_drag_chain = True
            props.drag_chain_pitch = 0.065
            props.tie_thickness = 0.010
            props.use_end_connector = True

        elif p == 'FLAT_RIBBON':
            props.bundle_profile_mode = 'FLAT_RIBBON'
            props.cable_count = 10
            props.cable_radius = 0.010
            props.cable_sides = 8
            props.bundle_spacing = 0.02
            props.twist = 0.0
            props.randomness = 0.04
            props.color_mix_mode = 'RAINBOW'
            props.use_ties = False
            props.use_end_connector = True
            props.end_spread = 0.35
            props.low_poly_mode = 'PLANE'

        elif p == 'SEGMENTED_PIPE':
            props.cable_count = 1
            props.cable_radius = 0.042
            props.cable_sides = 16
            props.twist = 0.0
            props.randomness = 0.0
            props.color_mix_mode = 'BLACK'
            props.use_ties = True
            props.tie_count = 7
            props.tie_width = 0.045
            props.tie_thickness = 0.010
            props.tie_pinch = 0.0
            props.add_tie_buckle = True
            props.use_start_connector = True
            props.use_end_connector = True
            props.connector_scale = 1.4

        elif p == 'HYBRID_SCI_FI':
            props.strand_geo_mode = 'HYBRID_MIX'
            props.cable_count = 10
            props.cable_radius = 0.016
            props.cable_sides = 12
            props.curve_segments = 180
            props.bundle_spacing = 0.35
            props.twist = 0.6
            props.randomness = 0.35
            props.color_mix_mode = 'RAINBOW'
            props.use_ties = True
            props.tie_count = 4
            props.tie_pinch = 0.60
            props.use_end_connector = True

        elif p == 'HANGING_SCI_FI':
            # 13. Mạng Dây Treo Võng Công Nghiệp / Sci-Fi (Giống hệt Hình mẫu 2 Face)
            props.cable_count = 18
            props.cable_radius = 0.014
            props.cable_radius_variation = 0.45
            props.cable_sides = 8
            props.face_sag_amount = 0.38
            props.face_sag_variation = 0.60
            props.face_spread = 0.85
            props.face_pairing_mode = 'CROSSED_RANDOM'
            props.face_normal_launch = 0.18
            props.face_sway_variation = 0.14
            props.randomness = 0.25
            props.color_mix_mode = 'BLACK'
            props.use_ties = False
            props.use_inline_rings = True
            props.inline_ring_count = 3
            props.inline_ring_scale = 1.65
            props.use_start_connector = True
            props.use_end_connector = True
            props.connector_scale = 1.8

    finally:
        _IS_APPLYING_PRESET = False

    bundle_obj = get_active_bundle_object(context)
    if bundle_obj:
        if bundle_obj.cable_bundle_props.use_individual_curves:
            sync_strand_curve_objects(context, bundle_obj, force_reset=True)
        rebuild_mesh_from_strands(context, bundle_obj)


# =====================================================================
# HANDLER CẬP NHẬT TRỰC TIẾP KHI KÉO CURVE TRONG EDIT MODE
# =====================================================================

@persistent
def cable_bundle_depsgraph_handler(scene, depsgraph):
    global _IS_UPDATING_BUNDLE
    if _IS_UPDATING_BUNDLE:
        return

    context = bpy.context
    active_obj = getattr(context, "active_object", None)
    if not active_obj or active_obj.type != 'CURVE':
        return

    updated_curves = False
    for update in depsgraph.updates:
        if update.id.original == active_obj or update.id.original == active_obj.data:
            if update.is_updated_geometry or update.is_updated_transform:
                updated_curves = True
                break
    if not updated_curves:
        return

    c_props = active_obj.cable_bundle_props
    if c_props.parent_bundle:
        bundle_obj = c_props.parent_bundle
        if bundle_obj.cable_bundle_props.live_curve_edit:
            rebuild_mesh_from_strands(context, bundle_obj)

    elif c_props.target_bundle:
        bundle_obj = c_props.target_bundle
        b_props = bundle_obj.cable_bundle_props
        if b_props.live_curve_edit:
            if b_props.use_individual_curves and not b_props.lock_strand_curves:
                sync_strand_curve_objects(context, bundle_obj, force_reset=True)
            rebuild_mesh_from_strands(context, bundle_obj)


# =====================================================================
# PROPERTY GROUP (THÔNG SỐ ĐIỀU CHỈNH)
# =====================================================================

def get_active_bundle_object(context):
    obj = context.active_object
    if not obj:
        return None
    if obj.type == 'MESH':
        if obj.cable_bundle_props.is_bundle:
            return obj
        if obj.cable_bundle_props.is_low_poly and obj.cable_bundle_props.parent_bundle:
            return obj.cable_bundle_props.parent_bundle
    if obj.type == 'CURVE':
        if obj.cable_bundle_props.target_bundle:
            return obj.cable_bundle_props.target_bundle
        if obj.cable_bundle_props.parent_bundle:
            return obj.cable_bundle_props.parent_bundle
    return None


def on_layout_prop_update(self, context):
    if _IS_APPLYING_PRESET:
        return
    bundle_obj = get_active_bundle_object(context)
    if bundle_obj:
        if bundle_obj.cable_bundle_props.use_individual_curves:
            sync_strand_curve_objects(context, bundle_obj, force_reset=False)
        rebuild_mesh_from_strands(context, bundle_obj)


def on_mesh_prop_update(self, context):
    if _IS_APPLYING_PRESET:
        return
    bundle_obj = get_active_bundle_object(context)
    if bundle_obj:
        rebuild_mesh_from_strands(context, bundle_obj)


class CableBundleProperties(bpy.types.PropertyGroup):
    is_bundle: bpy.props.BoolProperty(default=False)
    is_low_poly: bpy.props.BoolProperty(default=False)
    is_face_bridge: bpy.props.BoolProperty(default=False)
    source_curve: bpy.props.PointerProperty(type=bpy.types.Object, name="Đường Curve Gốc")
    target_bundle: bpy.props.PointerProperty(type=bpy.types.Object, name="Bó Dây Đích")
    target_low_poly: bpy.props.PointerProperty(type=bpy.types.Object, name="Lưới Low-Poly")
    parent_bundle: bpy.props.PointerProperty(type=bpy.types.Object, name="Bó Dây Cha")
    strand_collection: bpy.props.PointerProperty(type=bpy.types.Collection, name="Collection Các Sợi")
    strand_index: bpy.props.IntProperty(default=0)

    # 0. BỘ PRESET KIỂU DÂY (13 PRESETS)
    bundle_preset: bpy.props.EnumProperty(
        name="Preset Kiểu Dây",
        items=[
            ('BUNDLE_STD', "1. Bó Dây Điện Công Nghiệp (Đen/Xanh)", ""),
            ('BUNDLE_RAINBOW', "2. Bó Cáp Nhiều Màu (Rainbow Harness)", ""),
            ('ROPE_HEMP', "3. Dây Thừng Bện + Đầu Bọc Da", ""),
            ('STEEL_CABLE', "4. Cáp Thép Xoắn (Steel Wire Rope)", ""),
            ('CHAIN_METAL', "5. Dây Xích Kim Loại Chuẩn Oval", ""),
            ('CORRUGATED_METAL', "6. Ống Ruột Gà Inox / Lõi Thép Xoắn", ""),
            ('CORRUGATED_PVC', "7. Ống Ruột Gà Nhựa PVC Trắng", ""),
            ('COILED_SPRING', "8. Dây Lò Xo Xoắn (Coiled Spring)", ""),
            ('DRAG_CHAIN', "9. Xích Nhựa Luồn Cáp CNC (Drag Chain)", ""),
            ('FLAT_RIBBON', "10. Cáp Bẹt Nhiều Màu (Flat Ribbon)", ""),
            ('SEGMENTED_PIPE', "11. Ống Dẫn Khớp Nối (Segmented Pipe)", ""),
            ('HYBRID_SCI_FI', "12. Bó Cáp Hỗn Hợp (Hybrid Mix)", ""),
            ('HANGING_SCI_FI', "13. Mạng Dây Treo Thụng Giữa 2 Face (Giống hình mới)", ""),
        ],
        default='BUNDLE_STD',
        update=apply_cable_preset
    )

    strand_geo_mode: bpy.props.EnumProperty(
        name="Hình học sợi",
        items=[
            ('SMOOTH_TUBE', "Ống Trụ Trơn (Cylinder)", ""),
            ('CORRUGATED', "Ống Ruột Gà Chi Tiết (Inox / PVC)", ""),
            ('ROPE_BRAID', "Dây Thừng Bện Chi Tiết (Braided Rope)", ""),
            ('CHAIN', "Dây Xích Oval Cạnh Thẳng (Metal Chain)", ""),
            ('COILED_SPRING', "Dây Lò Xo (Helix Spring)", ""),
            ('HYBRID_MIX', "Trộn Đa Kiểu (Ống + Ruột Gà + Lò Xo)", ""),
        ],
        default='SMOOTH_TUBE',
        update=on_mesh_prop_update
    )

    bundle_profile_mode: bpy.props.EnumProperty(
        name="Cách xếp bó dây",
        items=[
            ('ROUND', "Bó Tròn Đồng Tâm", ""),
            ('ROPE_RING', "Bện Vòng Dây Thừng", ""),
            ('FLAT_RIBBON', "Xếp Phẳng Ngang (Cáp Bẹt)", ""),
        ],
        default='ROUND',
        update=on_layout_prop_update
    )

    # --- THÔNG SỐ NỐI 2 FACE & ĐỘ THỤNG TRỌNG LỰC (GRAVITY SAG) ---
    face_sag_amount: bpy.props.FloatProperty(
        name="Độ thụng trọng lực (Sag)", default=0.38, min=0.0, max=3.0, step=0.05, precision=3,
        description="Độ trũng / võng xuống dưới theo trọng lực của các sợi dây",
        update=on_layout_prop_update
    )
    face_sag_variation: bpy.props.FloatProperty(
        name="Độ lệch tầng thụng", default=0.55, min=0.0, max=1.5,
        description="Tạo các sợi dây căng / chùng sâu khác nhau như mạng dây thực tế",
        update=on_layout_prop_update
    )
    face_sag_bias: bpy.props.FloatProperty(
        name="Lệch tâm điểm trũng", default=0.0, min=-0.75, max=0.75,
        description="Dịch chuyển vị trí trũng nhất của dây về phía Face 1 hoặc Face 2",
        update=on_layout_prop_update
    )
    face_spread: bpy.props.FloatProperty(
        name="Độ phủ trên mặt Face", default=0.82, min=0.0, max=1.0,
        description="0 = Tất cả dây chụm ở tâm Face, 1 = Rải rộng toàn bộ diện tích mặt Face",
        update=on_layout_prop_update
    )
    face_distribution_mode: bpy.props.EnumProperty(
        name="Kiểu rải trên Face",
        items=[
            ('GRID_JITTER', "Lưới Ngẫu Nhiên Đều (Grid Jitter)", ""),
            ('RANDOM', "Ngẫu Nhiên Tự Do (Random)", ""),
            ('LINE', "Xếp Hàng Ngang (Line Row)", ""),
            ('CIRCLE', "Vòng Tròn Đồng Tâm (Circle)", ""),
        ],
        default='GRID_JITTER',
        update=on_layout_prop_update
    )
    face_pairing_mode: bpy.props.EnumProperty(
        name="Kiểu nối 2 Face",
        items=[
            ('CROSSED_RANDOM', "Đan Chéo Ngẫu Nhiên (Như hình mẫu)", "Các sợi dây đan chéo tự nhiên từ Face A sang Face B"),
            ('PARALLEL', "Song Song Theo Thứ Tự", "Điểm tương ứng nối song song gọn gàng"),
            ('CONVERGE', "Gom Tụ Về Đầu Kia", "Xòe rộng ở Face A và gom hẹp ở Face B"),
        ],
        default='CROSSED_RANDOM',
        update=on_layout_prop_update
    )
    face_normal_launch: bpy.props.FloatProperty(
        name="Độ văng theo Pháp tuyến Face", default=0.18, min=-1.5, max=1.5,
        description="Độ vươn vuông góc ra khỏi bề mặt Face trước khi rủ xuống theo trọng lực",
        update=on_layout_prop_update
    )
    face_flip_normals: bpy.props.BoolProperty(
        name="Đảo chiều Pháp tuyến 2 Face", default=False,
        description="Đổi hướng phóng dây ra mặt trước hoặc mặt sau của 2 Face",
        update=on_layout_prop_update
    )
    face_sway_variation: bpy.props.FloatProperty(
        name="Độ đưa ngang (Sway)", default=0.12, min=0.0, max=1.0,
        description="Độ lệch sang 2 bên để các sợi dây không nằm phẳng cứng nhắc",
        update=on_layout_prop_update
    )

    # Khớp nối / Vòng đai nhỏ trên từng sợi dây lẻ (Inline Rings - như ảnh 2)
    use_inline_rings: bpy.props.BoolProperty(
        name="Gắn Khớp / Vòng Đai Trên Từng Sợi", default=False,
        description="Tạo các vòng đai / khớp nối kim loại nhỏ kẹp dọc trên từng sợi dây riêng lẻ như ảnh mẫu",
        update=on_mesh_prop_update
    )
    inline_ring_count: bpy.props.IntProperty(
        name="Số khớp trên mỗi sợi", default=3, min=1, max=16,
        update=on_mesh_prop_update
    )
    inline_ring_length: bpy.props.FloatProperty(
        name="Chiều dài khớp", default=0.045, min=0.005, max=0.5, precision=3,
        update=on_mesh_prop_update
    )
    inline_ring_scale: bpy.props.FloatProperty(
        name="Độ to khớp (Tỉ lệ)", default=1.65, min=1.1, max=4.0,
        update=on_mesh_prop_update
    )
    inline_ring_jitter: bpy.props.FloatProperty(
        name="Độ lệch vị trí khớp", default=0.75, min=0.0, max=1.0,
        update=on_mesh_prop_update
    )

    # --- THÔNG SỐ CHUYÊN BIỆT CHO ỐNG RUỘT GÀ INOX & NHỰA PVC ---
    corrugated_style: bpy.props.EnumProperty(
        name="Kiểu Ống Ruột Gà",
        items=[
            ('METAL_HELIX', "Đai Inox / Lõi Thép Khóa Vuông", ""),
            ('PVC_RIBBED', "Sóng Nhựa PVC Đỉnh Bo Tròn", ""),
        ],
        default='METAL_HELIX',
        update=on_mesh_prop_update
    )
    corrugated_rings: bpy.props.IntProperty(
        name="Số ngấn sóng (Rings)", default=80, min=10, max=350,
        update=on_mesh_prop_update
    )
    corrugated_depth: bpy.props.FloatProperty(
        name="Độ sâu rãnh sóng", default=0.32, min=0.05, max=0.85,
        update=on_mesh_prop_update
    )
    corrugated_crest_ratio: bpy.props.FloatProperty(
        name="Độ rộng bản đai / đỉnh sóng", default=0.72, min=0.35, max=0.88,
        update=on_mesh_prop_update
    )
    corrugated_helical: bpy.props.BoolProperty(
        name="Xoắn ốc liên tục (Helical)", default=False,
        update=on_mesh_prop_update
    )
    corrugated_band_tilt: bpy.props.FloatProperty(
        name="Độ nghiêng mí đai thép", default=0.35, min=0.0, max=1.0,
        update=on_mesh_prop_update
    )
    corrugated_hollow_ends: bpy.props.BoolProperty(
        name="Miệng ống rỗng có độ dày", default=True,
        update=on_mesh_prop_update
    )
    corrugated_wall_thickness: bpy.props.FloatProperty(
        name="Độ dày thành ống", default=0.12, min=0.02, max=0.45,
        update=on_mesh_prop_update
    )

    # --- THÔNG SỐ CHUYÊN BIỆT CHO DÂY THỪNG BỆN ---
    rope_ply_count: bpy.props.IntProperty(
        name="Số tao dây thừng", default=3, min=2, max=8, update=on_mesh_prop_update
    )
    rope_twists: bpy.props.FloatProperty(
        name="Số vòng bện dây thừng", default=28.0, min=-120.0, max=120.0, update=on_mesh_prop_update
    )
    rope_ply_squeeze: bpy.props.FloatProperty(
        name="Độ ép khít các tao", default=0.82, min=0.35, max=1.40, update=on_mesh_prop_update
    )
    rope_fiber_grooves: bpy.props.IntProperty(
        name="Số gân thớ sợi nhỏ", default=7, min=0, max=20, update=on_mesh_prop_update
    )
    rope_fiber_depth: bpy.props.FloatProperty(
        name="Độ nổi thớ sợi", default=0.07, min=0.0, max=0.30, update=on_mesh_prop_update
    )

    # --- THÔNG SỐ CHUYÊN BIỆT CHO DÂY XÍCH OVAL CẠNH THẲNG ---
    chain_wire_radius: bpy.props.FloatProperty(
        name="Độ dày mắt xích (Bán kính)", default=0.0085, min=0.0005, max=0.5, step=0.05, precision=4,
        update=on_mesh_prop_update
    )
    chain_link_length: bpy.props.FloatProperty(
        name="Chiều dài mắt xích", default=0.062, min=0.004, max=2.0, step=0.1, precision=3,
        update=on_mesh_prop_update
    )
    chain_link_width: bpy.props.FloatProperty(
        name="Độ rộng mắt xích", default=0.035, min=0.003, max=2.0, step=0.1, precision=3,
        update=on_mesh_prop_update
    )
    chain_overlap: bpy.props.FloatProperty(
        name="Độ khít nối mắt xích", default=0.92, min=0.40, max=1.30,
        update=on_mesh_prop_update
    )
    chain_tube_sides: bpy.props.IntProperty(
        name="Số cạnh thanh mắt xích", default=16, min=6, max=32,
        update=on_mesh_prop_update
    )
    chain_arc_segments: bpy.props.IntProperty(
        name="Độ mịn đầu cong mắt xích", default=12, min=4, max=32,
        update=on_mesh_prop_update
    )
    chain_weld_seam: bpy.props.BoolProperty(
        name="Khấc mối hàn giữa mắt xích", default=True,
        update=on_mesh_prop_update
    )
    chain_twist_per_link: bpy.props.FloatProperty(
        name="Độ lệch góc mỗi mắt xích", default=0.0, min=-45.0, max=45.0,
        update=on_mesh_prop_update
    )

    # Thông số cho Lò xo / Xích CNC
    spring_turns: bpy.props.IntProperty(
        name="Số vòng Lò xo", default=26, min=4, max=120, update=on_mesh_prop_update
    )
    spring_radius_Ratio: bpy.props.FloatProperty(
        name="Độ rộng vòng Lò xo", default=2.2, min=0.5, max=6.0, update=on_mesh_prop_update
    )
    use_drag_chain: bpy.props.BoolProperty(
        name="Bọc vỏ Xích Nhựa CNC (Drag Chain)", default=False, update=on_mesh_prop_update
    )
    drag_chain_pitch: bpy.props.FloatProperty(
        name="Khoảng cách đốt Xích CNC", default=0.065, min=0.015, max=0.5, precision=3, update=on_mesh_prop_update
    )

    # 1. Thông số Cáp Điện / Ống / Thừng High-Poly
    cable_count: bpy.props.IntProperty(
        name="Số lượng dây / ống", default=16, min=1, max=80, update=on_layout_prop_update
    )
    cable_sides: bpy.props.IntProperty(
        name="Số cạnh tròn (Sides)", default=8, min=3, max=64, update=on_mesh_prop_update
    )
    cable_radius: bpy.props.FloatProperty(
        name="Bán kính dây / ống", default=0.015, min=0.001, max=1.0, step=0.1, precision=3,
        update=on_mesh_prop_update
    )
    cable_radius_variation: bpy.props.FloatProperty(
        name="Độ lệch to/nhỏ giữa các sợi", default=0.0, min=0.0, max=0.75,
        description="Tạo sự đa dạng sợi dây to, sợi dây nhỏ đan xen như hình mẫu",
        update=on_mesh_prop_update
    )
    curve_segments: bpy.props.IntProperty(
        name="Độ mịn đường dẫn", default=80, min=16, max=400,
        update=on_mesh_prop_update
    )
    bundle_spacing: bpy.props.FloatProperty(
        name="Độ hở giữa các dây", default=0.12, min=-0.35, max=2.0,
        update=on_layout_prop_update
    )
    twist: bpy.props.FloatProperty(
        name="Độ xoắn cả bó", default=1.0, min=-25.0, max=25.0,
        update=on_layout_prop_update
    )
    randomness: bpy.props.FloatProperty(
        name="Độ lộn xộn", default=0.35, min=0.0, max=3.0,
        update=on_layout_prop_update
    )
    random_seed: bpy.props.IntProperty(
        name="Seed dáng dây", default=42, min=0, max=9999,
        update=on_layout_prop_update
    )
    color_mix_mode: bpy.props.EnumProperty(
        name="Bảng màu vật liệu",
        items=[
            ('MIX', "Đen + Xanh Dương", ""),
            ('RAINBOW', "Nhiều Màu (Đỏ/Xanh/Vàng/Lục/Đen)", ""),
            ('STEEL', "Inox / Chrome Bạc Sáng Bóng", ""),
            ('PVC_WHITE', "Nhựa PVC Trắng Ngà", ""),
            ('ROPE_HEMP', "Nâu Dây Thừng Gai Tự Nhiên", ""),
            ('ORANGE', "Cam Công Nghiệp / Vàng Đồng", ""),
            ('BLACK', "Toàn Bộ Đen / Sắt Đen", ""),
            ('BLUE', "Toàn Bộ Xanh Dương", ""),
        ],
        default='MIX', update=on_mesh_prop_update
    )
    smooth_shading: bpy.props.BoolProperty(
        name="Smooth Shading", default=True, update=on_mesh_prop_update
    )

    # 2. Curve Riêng Từng Sợi
    use_individual_curves: bpy.props.BoolProperty(
        name="Tạo Curve riêng cho từng sợi", default=True, update=on_layout_prop_update
    )
    strand_ctrl_points: bpy.props.IntProperty(
        name="Số điểm điều khiển/sợi", default=11, min=4, max=32, update=on_layout_prop_update
    )
    lock_strand_curves: bpy.props.BoolProperty(
        name="Khóa dáng các sợi đã chỉnh", default=False
    )
    live_curve_edit: bpy.props.BoolProperty(
        name="Live Update khi kéo Curve", default=True
    )
    show_strand_wires: bpy.props.BoolProperty(
        name="Hiện nổi đường Curve con", default=True, update=on_mesh_prop_update
    )

    # 3. Chun Buộc / Dây Rút
    use_ties: bpy.props.BoolProperty(
        name="Bật Chun Buộc / Đai Khớp", default=True, update=on_mesh_prop_update
    )
    tie_count: bpy.props.IntProperty(
        name="Số lượng nút buộc", default=4, min=1, max=30, update=on_mesh_prop_update
    )
    tie_pinch: bpy.props.FloatProperty(
        name="Độ siết bó dây", default=0.65, min=0.0, max=1.0, update=on_mesh_prop_update
    )
    tie_falloff: bpy.props.FloatProperty(
        name="Độ lan vết siết", default=0.35, min=0.05, max=1.5, update=on_mesh_prop_update
    )
    tie_margin: bpy.props.FloatProperty(
        name="Cách 2 đầu", default=0.18, min=0.02, max=0.45, update=on_mesh_prop_update
    )
    tie_width: bpy.props.FloatProperty(
        name="Độ rộng đai buộc", default=0.025, min=0.002, max=0.5, precision=3, update=on_mesh_prop_update
    )
    tie_thickness: bpy.props.FloatProperty(
        name="Độ dày đai buộc", default=0.006, min=0.001, max=0.2, precision=3, update=on_mesh_prop_update
    )
    tie_sides: bpy.props.IntProperty(
        name="Số cạnh vòng buộc", default=24, min=6, max=64, update=on_mesh_prop_update
    )
    add_tie_buckle: bpy.props.BoolProperty(
        name="Thêm đầu khóa dây rút", default=True, update=on_mesh_prop_update
    )

    # 4. Đầu Giắc Cắm / Đầu Bọc Da Dây Thừng
    use_start_connector: bpy.props.BoolProperty(
        name="Bọc / Giắc ở Đầu dây", default=False, update=on_layout_prop_update
    )
    use_end_connector: bpy.props.BoolProperty(
        name="Bọc / Giắc ở Cuối dây", default=True, update=on_layout_prop_update
    )
    connector_mode: bpy.props.EnumProperty(
        name="Chế độ Đầu dây",
        items=[
            ('RANDOM_PROCEDURAL', "Random Nhiều Loại Giắc (Tự động)", ""),
            ('SINGLE_PROCEDURAL', "1 Kiểu Cố Định (Bọc Da Thừng / Giắc)", ""),
            ('RANDOM_COLLECTION', "Random Từ Collection (Model riêng)", ""),
            ('SINGLE_CUSTOM', "1 Object Tùy Chỉnh", ""),
        ],
        default='RANDOM_PROCEDURAL', update=on_mesh_prop_update
    )
    single_connector_style: bpy.props.EnumProperty(
        name="Kiểu Đầu Dây",
        items=[
            ('ROPE_SLEEVE', "Bọc Da / Vải Đầu Dây Thừng", ""),
            ('SPEAKON', "Speakon / Powercon (Vòng Xanh/Đen)", ""),
            ('XLR', "XLR Canon (Âm thanh)", ""),
            ('TRS_JACK', "Jack 6.35mm TRS (Giắc 6 ly)", ""),
            ('BNC_RCA', "BNC / RCA (Đồng trục / Bông sen)", ""),
            ('AVIATION', "Aviation GX16 (Ren vặn công nghiệp)", ""),
        ],
        default='SPEAKON', update=on_mesh_prop_update
    )
    rand_use_speakon: bpy.props.BoolProperty(name="Speakon", default=True, update=on_mesh_prop_update)
    rand_use_xlr: bpy.props.BoolProperty(name="XLR Canon", default=True, update=on_mesh_prop_update)
    rand_use_trs: bpy.props.BoolProperty(name="Jack 6.35mm", default=True, update=on_mesh_prop_update)
    rand_use_bnc: bpy.props.BoolProperty(name="BNC / RCA", default=True, update=on_mesh_prop_update)
    rand_use_aviation: bpy.props.BoolProperty(name="Aviation GX", default=True, update=on_mesh_prop_update)

    connector_seed: bpy.props.IntProperty(
        name="Seed Random Giắc", default=108, min=0, max=9999, update=on_mesh_prop_update
    )
    connector_len_variation: bpy.props.FloatProperty(
        name="Độ lệch kích thước Giắc", default=0.15, min=0.0, max=0.5, update=on_mesh_prop_update
    )
    custom_connector_obj: bpy.props.PointerProperty(
        type=bpy.types.Object, name="Object Giắc", update=on_mesh_prop_update
    )
    custom_connector_collection: bpy.props.PointerProperty(
        type=bpy.types.Collection, name="Collection Giắc", update=on_mesh_prop_update
    )
    connector_length: bpy.props.FloatProperty(
        name="Chiều dài Đầu bọc / Giắc", default=0.14, min=0.01, max=2.0, precision=3, update=on_mesh_prop_update
    )
    connector_scale: bpy.props.FloatProperty(
        name="Độ to Giắc (Tỉ lệ)", default=2.2, min=1.0, max=6.0, update=on_mesh_prop_update
    )
    connector_sides: bpy.props.IntProperty(
        name="Số cạnh Đầu bọc / Giắc", default=14, min=4, max=32, update=on_mesh_prop_update
    )
    align_connector_to_tip: bpy.props.BoolProperty(
        name="Đỉnh trùng mút Curve", default=True, update=on_mesh_prop_update
    )
    end_spread: bpy.props.FloatProperty(
        name="Độ xòe đầu dây", default=1.8, min=0.0, max=6.0, update=on_layout_prop_update
    )
    end_spread_length: bpy.props.FloatProperty(
        name="Khoảng chiều dài xòe", default=0.18, min=0.02, max=0.45, update=on_layout_prop_update
    )

    # 5. Phiên bản Low-Poly Bao Trùm
    use_low_poly: bpy.props.BoolProperty(
        name="Tạo Lưới Low-Poly Bao Trùm", default=False, update=on_mesh_prop_update
    )
    low_poly_mode: bpy.props.EnumProperty(
        name="Kiểu Lưới Low",
        items=[
            ('CYLINDER', "Ống Cylinder Ôm Sát", ""),
            ('PLANE', "Tấm Plane Ôm Sát", ""),
        ],
        default='CYLINDER', update=on_mesh_prop_update
    )
    low_sides: bpy.props.IntProperty(
        name="Số cạnh Cylinder Low", default=12, min=3, max=64, update=on_mesh_prop_update
    )
    low_plane_cuts: bpy.props.IntProperty(
        name="Số lưới ngang Plane", default=2, min=1, max=32, update=on_mesh_prop_update
    )
    low_segments: bpy.props.IntProperty(
        name="Độ mịn dọc Low", default=48, min=4, max=256, update=on_mesh_prop_update
    )
    low_offset: bpy.props.FloatProperty(
        name="Độ phủ / Offset", default=0.002, min=-0.2, max=0.5, step=0.05, precision=4, update=on_mesh_prop_update
    )
    low_tightness: bpy.props.FloatProperty(
        name="Độ ôm sát biên dạng", default=0.85, min=0.0, max=1.0, update=on_mesh_prop_update
    )
    low_profile_smooth: bpy.props.IntProperty(
        name="Độ mượt biên dạng", default=2, min=0, max=10, update=on_mesh_prop_update
    )
    low_cover_connectors: bpy.props.BoolProperty(
        name="Bao trùm cả Đầu Giắc / Bọc Da", default=True, update=on_mesh_prop_update
    )
    low_cap_ends: bpy.props.BoolProperty(
        name="Đóng nắp 2 đầu (Cap)", default=True, update=on_mesh_prop_update
    )
    low_plane_angle: bpy.props.FloatProperty(
        name="Góc xoay mặt Plane", default=0.0, min=-180.0, max=180.0, update=on_mesh_prop_update
    )
    low_plane_arc: bpy.props.FloatProperty(
        name="Độ ôm cong Plane", default=0.35, min=-1.0, max=1.0, update=on_mesh_prop_update
    )
    low_xray_display: bpy.props.BoolProperty(
        name="Hiển thị dạng Wire (Dễ căn chỉnh)", default=True, update=on_mesh_prop_update
    )


# =====================================================================
# OPERATORS (TẠO TỪ CURVE/EDGE & TẠO DÂY NỐI THỤNG GIỮA 2 FACE)
# =====================================================================

def extract_two_face_polygons_from_selection(context):
    """
    Trích xuất 2 mặt Polygon (trong tọa độ World) từ:
    - Trường hợp 1: 2 Face (hoặc 2 cụm Face) đang được chọn trong Edit Mode.
    - Trường hợp 2: 2 Mesh Object đang được chọn trong Object Mode (hoặc 1 Mesh có đúng 2 Face).
    """
    active_obj = context.active_object
    if not active_obj:
        return None, None

    if context.mode == 'EDIT_MESH' and active_obj.type == 'MESH':
        bpy.ops.object.mode_set(mode='OBJECT')

    # Kiểm tra nếu người dùng chọn 2 Mesh Objects riêng biệt trong Object Mode
    sel_meshes = [o for o in context.selected_objects if o.type == 'MESH' and not o.cable_bundle_props.is_bundle]
    if len(sel_meshes) >= 2:
        obj_a, obj_b = sel_meshes[0], sel_meshes[1]
        if len(obj_a.data.polygons) > 0 and len(obj_b.data.polygons) > 0:
            poly_a = [obj_a.matrix_world @ obj_a.data.vertices[v_i].co.copy() for v_i in obj_a.data.polygons[0].vertices]
            poly_b = [obj_b.matrix_world @ obj_b.data.vertices[v_i].co.copy() for v_i in obj_b.data.polygons[0].vertices]
            return poly_a, poly_b

    if active_obj.type != 'MESH':
        return None, None

    mw = active_obj.matrix_world
    mesh = active_obj.data
    sel_polys = [p for p in mesh.polygons if p.select]

    # Nếu không chọn mặt nào mà Mesh có đúng 2 mặt (ví dụ 2 tấm Plane đã Join)
    if len(sel_polys) < 2 and len(mesh.polygons) == 2:
        sel_polys = [mesh.polygons[0], mesh.polygons[1]]

    if len(sel_polys) < 2:
        return None, None

    # Nếu chọn đúng 2 Face
    if len(sel_polys) == 2:
        verts_a = [mw @ mesh.vertices[idx].co.copy() for idx in sel_polys[0].vertices]
        verts_b = [mw @ mesh.vertices[idx].co.copy() for idx in sel_polys[1].vertices]
        return verts_a, verts_b

    # Nếu chọn nhiều hơn 2 Face -> Chia thành 2 cụm theo khoảng cách tâm
    centers = [mw @ p.center.copy() for p in sel_polys]
    # Tìm 2 mặt xa nhau nhất làm 2 hạt giống
    max_d = -1.0
    seed_a, seed_b = 0, 1
    for i in range(len(sel_polys)):
        for j in range(i + 1, len(sel_polys)):
            d = (centers[i] - centers[j]).length
            if d > max_d:
                max_d = d
                seed_a, seed_b = i, j

    verts_a = [mw @ mesh.vertices[idx].co.copy() for idx in sel_polys[seed_a].vertices]
    verts_b = [mw @ mesh.vertices[idx].co.copy() for idx in sel_polys[seed_b].vertices]
    return verts_a, verts_b


class MESH_OT_create_face_bridge_cables(bpy.types.Operator):
    bl_idname = "mesh.create_face_bridge_cables"
    bl_label = "Nối Dây Giữa 2 Face (Thụng Trọng Lực)"
    bl_description = "Tạo chùm dây nối giữa 2 mặt Face đang chọn và tự động rủ xuống theo trọng lực như ảnh mẫu"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        verts_a, verts_b = extract_two_face_polygons_from_selection(context)
        if not verts_a or not verts_b:
            self.report({'WARNING'}, "Hãy vào Edit Mode chọn 2 mặt Face (hoặc chọn 2 tấm Plane) rồi bấm nút này!")
            return {'CANCELLED'}

        # Tạo Curve dẫn hướng lưu 2 mặt Polygon (Spline 0 = Face A, Spline 1 = Face B)
        center_a = sum(verts_a, Vector((0.0, 0.0, 0.0))) / len(verts_a)
        center_b = sum(verts_b, Vector((0.0, 0.0, 0.0))) / len(verts_b)
        mid_origin = (center_a + center_b) * 0.5

        curve_data = bpy.data.curves.new("FaceBridge_Guide", type='CURVE')
        curve_data.dimensions = '3D'

        for poly_verts in (verts_a, verts_b):
            sp = curve_data.splines.new('POLY')
            sp.use_cyclic_u = True
            sp.points.add(len(poly_verts) - 1)
            for idx, v_world in enumerate(poly_verts):
                local_v = v_world - mid_origin
                sp.points[idx].co = (local_v.x, local_v.y, local_v.z, 1.0)

        curve_obj = bpy.data.objects.new("Cable_FaceBridge_Guide", curve_data)
        curve_obj.location = mid_origin
        context.collection.objects.link(curve_obj)

        bundle_mesh = bpy.data.meshes.new("FaceBridge_BundleMesh")
        bundle_obj = bpy.data.objects.new("FaceBridge_Cables", bundle_mesh)
        context.collection.objects.link(bundle_obj)

        props = bundle_obj.cable_bundle_props
        props.is_bundle = True
        props.is_face_bridge = True
        props.source_curve = curve_obj
        curve_obj.cable_bundle_props.target_bundle = bundle_obj
        curve_obj.cable_bundle_props.is_face_bridge = True

        # Áp dụng cấu hình mặc định chuẩn giống ảnh mẫu 2 Face treo võng
        context.view_layer.objects.active = bundle_obj
        props.bundle_preset = 'HANGING_SCI_FI'

        sync_strand_curve_objects(context, bundle_obj, force_reset=True)
        rebuild_mesh_from_strands(context, bundle_obj)

        bpy.ops.object.select_all(action='DESELECT')
        bundle_obj.select_set(True)
        context.view_layer.objects.active = bundle_obj

        self.report({'INFO'}, "Đã tạo chùm dây nối 2 Face thụng trọng lực thành công!")
        return {'FINISHED'}


class MESH_OT_create_cable_bundle(bpy.types.Operator):
    bl_idname = "mesh.create_cable_bundle"
    bl_label = "Tạo Bó Dây / Ống Ruột Gà / Xích"
    bl_description = "Tạo bó dây điện, ống ruột gà, dây thừng hoặc dây xích từ đường Curve hoặc cạnh Edge đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        active_obj = context.active_object
        if not active_obj:
            self.report({'WARNING'}, "Hãy chọn một đường Curve, cạnh Edge hoặc 2 mặt Face!")
            return {'CANCELLED'}

        existing_bundle = get_active_bundle_object(context)
        if existing_bundle:
            sync_strand_curve_objects(context, existing_bundle, force_reset=False)
            rebuild_mesh_from_strands(context, existing_bundle)
            return {'FINISHED'}

        # Nếu người dùng đang ở chế độ chọn Face (Edit Mode) và chọn >= 2 Face tách rời -> Tự động chuyển sang tạo dây nối 2 Face!
        if context.mode == 'EDIT_MESH' and active_obj.type == 'MESH':
            if context.tool_settings.mesh_select_mode[2]:
                bpy.ops.object.mode_set(mode='OBJECT')
                sel_faces = [p for p in active_obj.data.polygons if p.select]
                if len(sel_faces) >= 2:
                    return bpy.ops.mesh.create_face_bridge_cables()
                bpy.ops.object.mode_set(mode='EDIT')

        curve_obj = None
        if active_obj.type == 'MESH':
            if context.mode == 'EDIT_MESH':
                bpy.ops.object.mode_set(mode='OBJECT')
                selected_edges = [e for e in active_obj.data.edges if e.select]
                if not selected_edges:
                    self.report({'WARNING'}, "Hãy chọn ít nhất 1 cạnh (Edge) hoặc 2 mặt (Face) trong Edit Mode!")
                    return {'CANCELLED'}

                bm = bmesh.new()
                bm.from_mesh(active_obj.data)
                bmesh.ops.delete(bm, geom=list(bm.faces), context='FACES_ONLY')
                bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.select], context='EDGES')
                bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_edges], context='VERTS')

                temp_mesh = bpy.data.meshes.new("CablePath_Temp")
                bm.to_mesh(temp_mesh)
                bm.free()

                temp_obj = bpy.data.objects.new("Cable_Guide_Curve", temp_mesh)
                temp_obj.matrix_world = active_obj.matrix_world.copy()
                context.collection.objects.link(temp_obj)

                bpy.ops.object.select_all(action='DESELECT')
                temp_obj.select_set(True)
                context.view_layer.objects.active = temp_obj
                bpy.ops.object.convert(target='CURVE')
                curve_obj = context.active_object
            else:
                bpy.ops.object.mode_set(mode='OBJECT')
                temp_mesh = active_obj.data.copy()
                bm = bmesh.new()
                bm.from_mesh(temp_mesh)
                bmesh.ops.delete(bm, geom=list(bm.faces), context='FACES_ONLY')
                if len(bm.edges) == 0:
                    bm.free()
                    bpy.data.meshes.remove(temp_mesh)
                    self.report({'WARNING'}, "Mesh không có cạnh nào để chuyển thành dây!")
                    return {'CANCELLED'}
                bm.to_mesh(temp_mesh)
                bm.free()

                temp_obj = bpy.data.objects.new("Cable_Guide_Curve", temp_mesh)
                temp_obj.matrix_world = active_obj.matrix_world.copy()
                context.collection.objects.link(temp_obj)

                bpy.ops.object.select_all(action='DESELECT')
                temp_obj.select_set(True)
                context.view_layer.objects.active = temp_obj
                bpy.ops.object.convert(target='CURVE')
                curve_obj = context.active_object

        elif active_obj.type == 'CURVE':
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            curve_obj = active_obj
        else:
            self.report({'WARNING'}, "Chỉ hỗ trợ đối tượng Curve hoặc Mesh!")
            return {'CANCELLED'}

        bundle_mesh = bpy.data.meshes.new(f"{curve_obj.name}_BundleMesh")
        bundle_obj = bpy.data.objects.new(f"{curve_obj.name}_Bundle", bundle_mesh)
        context.collection.objects.link(bundle_obj)

        bundle_obj.cable_bundle_props.is_bundle = True
        bundle_obj.cable_bundle_props.source_curve = curve_obj
        curve_obj.cable_bundle_props.target_bundle = bundle_obj

        sync_strand_curve_objects(context, bundle_obj, force_reset=True)
        rebuild_mesh_from_strands(context, bundle_obj)

        bpy.ops.object.select_all(action='DESELECT')
        bundle_obj.select_set(True)
        context.view_layer.objects.active = bundle_obj

        self.report({'INFO'}, "Đã tạo dây thành công!")
        return {'FINISHED'}


class MESH_OT_select_low_or_high(bpy.types.Operator):
    bl_idname = "mesh.select_cable_low_or_high"
    bl_label = "Chọn High / Low"
    bl_options = {'REGISTER', 'UNDO'}

    select_target: bpy.props.EnumProperty(
        items=[('HIGH', "High", ""), ('LOW', "Low", "")],
        default='LOW'
    )

    def execute(self, context):
        bundle_obj = get_active_bundle_object(context)
        if not bundle_obj:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        props = bundle_obj.cable_bundle_props
        if self.select_target == 'LOW':
            if not props.use_low_poly:
                props.use_low_poly = True
            target = props.target_low_poly
        else:
            target = bundle_obj

        if target:
            target.hide_set(False)
            bpy.ops.object.select_all(action='DESELECT')
            target.select_set(True)
            context.view_layer.objects.active = target
        return {'FINISHED'}


class MESH_OT_reset_strand_curves(bpy.types.Operator):
    bl_idname = "mesh.reset_cable_strand_curves"
    bl_label = "Reset Các Sợi Theo Gốc"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        bundle_obj = get_active_bundle_object(context)
        if not bundle_obj:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        sync_strand_curve_objects(context, bundle_obj, force_reset=True)
        rebuild_mesh_from_strands(context, bundle_obj)
        return {'FINISHED'}


class MESH_OT_select_strand_curves(bpy.types.Operator):
    bl_idname = "mesh.select_cable_strand_curves"
    bl_label = "Chọn Sợi Dây Để Uốn (Edit Strands)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        bundle_obj = get_active_bundle_object(context)
        if not bundle_obj:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bundle_obj.cable_bundle_props.use_individual_curves = True
        strand_objs = get_bundle_strand_curves(bundle_obj)
        if not strand_objs:
            sync_strand_curve_objects(context, bundle_obj, force_reset=True)
            strand_objs = get_bundle_strand_curves(bundle_obj)

        if strand_objs:
            bpy.ops.object.select_all(action='DESELECT')
            for s_obj in strand_objs:
                s_obj.hide_set(False)
                s_obj.show_in_front = True
                s_obj.select_set(True)
            context.view_layer.objects.active = strand_objs[0]
            bpy.ops.object.mode_set(mode='EDIT')
        return {'FINISHED'}


class MESH_OT_edit_source_curve(bpy.types.Operator):
    bl_idname = "mesh.edit_cable_source_curve"
    bl_label = "Uốn Đường Dẫn / Khung 2 Face"

    def execute(self, context):
        bundle_obj = get_active_bundle_object(context)
        if bundle_obj and bundle_obj.cable_bundle_props.source_curve:
            curve_obj = bundle_obj.cable_bundle_props.source_curve
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            bpy.ops.object.select_all(action='DESELECT')
            curve_obj.hide_set(False)
            curve_obj.select_set(True)
            context.view_layer.objects.active = curve_obj
            bpy.ops.object.mode_set(mode='EDIT')
        return {'FINISHED'}


class MESH_OT_refresh_cable_bundle(bpy.types.Operator):
    bl_idname = "mesh.refresh_cable_bundle"
    bl_label = "Cập Nhật Mesh"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        bundle_obj = get_active_bundle_object(context)
        if not bundle_obj:
            return {'CANCELLED'}
        rebuild_mesh_from_strands(context, bundle_obj)
        return {'FINISHED'}


# =====================================================================
# GIAO DIỆN N-PANEL (VIEW3D > SIDEBAR > CABLE BUNDLE)
# =====================================================================

class VIEW3D_PT_cable_bundle_panel(bpy.types.Panel):
    bl_label = "Fast Cable & RopeTools v3.3"
    bl_idname = "VIEW3D_PT_cable_bundle_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Cable Bundle'

    def draw(self, context):
        layout = self.layout
        bundle_obj = get_active_bundle_object(context)

        # 2 Nút khởi tạo chính ở đầu Panel
        col = layout.column(align=True)
        col.scale_y = 1.35
        col.operator("mesh.create_cable_bundle", icon='CURVE_BEZCURVE', text="Tạo Dây Từ Curve / Edge")
        col.separator(factor=0.5)
        col.operator("mesh.create_face_bridge_cables", icon='MOD_PHYSICS', text="Nối Dây Giữa 2 Face (Thụng Trọng Lực)")

        if not bundle_obj:
            box = layout.box()
            box.label(text="Hướng dẫn nhanh:", icon='INFO')
            box.label(text="• Cách 1: Chọn Curve / Edge -> Bấm nút 1")
            box.label(text="• Cách 2: Chọn 2 Face -> Bấm nút 2")
            return

        props = bundle_obj.cable_bundle_props

        # --- PHẦN 0: BỘ PRESET KIỂU DÂY ---
        box = layout.box()
        box.label(text="0. Preset Loại Dây (RopeTools)", icon='PRESET')
        col = box.column(align=True)
        col.prop(props, "bundle_preset", text="")
        col.separator()
        col.prop(props, "strand_geo_mode", text="Kiểu Sợi")

        # --- KHUNG CHỈNH ĐỘ THỤNG TRỌNG LỰC & NỐI 2 FACE (MỚI) ---
        sag_box = layout.box()
        sag_title = "Nối 2 Face & Thụng Trọng Lực (Sag)" if props.is_face_bridge else "Độ Thụng Trọng Lực & Khớp Sợi"
        sag_box.label(text=sag_title, icon='FORCE_WIND')
        s_col = sag_box.column(align=True)
        s_col.prop(props, "face_sag_amount", slider=True)
        s_col.prop(props, "face_sag_variation", slider=True)

        if props.is_face_bridge:
            s_col.prop(props, "face_sag_bias", slider=True)
            s_col.separator()
            s_col.prop(props, "face_spread", slider=True)
            s_col.prop(props, "face_distribution_mode", text="Rải Điểm")
            s_col.prop(props, "face_pairing_mode", text="Kiểu Nối")
            s_col.separator()
            s_col.prop(props, "face_normal_launch", slider=True)
            s_col.prop(props, "face_sway_variation", slider=True)
            s_col.prop(props, "face_flip_normals")

        s_col.separator()
        s_col.prop(props, "use_inline_rings")
        if props.use_inline_rings:
            r_sub = s_col.box()
            r_sub.prop(props, "inline_ring_count")
            r_sub.prop(props, "inline_ring_length")
            r_sub.prop(props, "inline_ring_scale")
            r_sub.prop(props, "inline_ring_jitter", slider=True)

        # Khung chỉnh chuyên sâu cho ỐNG RUỘT GÀ INOX / PVC
        if props.strand_geo_mode in {'CORRUGATED', 'HYBRID_MIX'}:
            sub = layout.box()
            sub.label(text="Chi Tiết Ống Ruột Gà:", icon='MOD_WAVE')
            sub.prop(props, "corrugated_style", text="")
            sub.prop(props, "corrugated_rings")
            sub.prop(props, "corrugated_depth", slider=True)
            sub.prop(props, "corrugated_crest_ratio", slider=True)
            sub.prop(props, "corrugated_helical")
            if props.corrugated_style == 'METAL_HELIX':
                sub.prop(props, "corrugated_band_tilt", slider=True)
            sub.separator()
            sub.prop(props, "corrugated_hollow_ends")
            if props.corrugated_hollow_ends:
                sub.prop(props, "corrugated_wall_thickness", slider=True)

        # Khung chỉnh chuyên sâu cho DÂY THỪNG BỆN
        elif props.strand_geo_mode == 'ROPE_BRAID':
            sub = layout.box()
            sub.label(text="Chi Tiết Dây Thừng Bện:", icon='MOD_SCREW')
            sub.prop(props, "rope_ply_count")
            sub.prop(props, "rope_twists")
            sub.prop(props, "rope_ply_squeeze", slider=True)
            sub.separator()
            sub.prop(props, "rope_fiber_grooves")
            sub.prop(props, "rope_fiber_depth", slider=True)

        # Khung chỉnh chuyên sâu cho DÂY XÍCH OVAL
        elif props.strand_geo_mode == 'CHAIN':
            sub = layout.box()
            sub.label(text="Chi Tiết Mắt Xích Oval:", icon='LINKED')
            sub.prop(props, "chain_wire_radius")
            sub.prop(props, "chain_link_length")
            sub.prop(props, "chain_link_width")
            sub.prop(props, "chain_overlap", slider=True)
            sub.separator()
            sub.prop(props, "chain_tube_sides")
            sub.prop(props, "chain_arc_segments")
            sub.prop(props, "chain_weld_seam")
            sub.prop(props, "chain_twist_per_link")

        if props.strand_geo_mode in {'COILED_SPRING', 'HYBRID_MIX'}:
            sub = layout.box()
            sub.label(text="Thông số Dây Lò Xo:", icon='FORCE_VORTEX')
            sub.prop(props, "spring_turns")
            sub.prop(props, "spring_radius_Ratio")

        # --- PHẦN 1: LƯỚI LOW-POLY BAO TRÙM ---
        box = layout.box()
        row = box.row(align=True)
        row.prop(props, "use_low_poly", text="1. Lưới Low-Poly Bao Trùm (Low)", icon='MESH_CYLINDER')
        if props.use_low_poly:
            col = box.column(align=True)
            col.prop(props, "low_poly_mode", text="")

            if props.low_poly_mode == 'CYLINDER':
                col.prop(props, "low_sides")
                col.prop(props, "low_segments")
                col.prop(props, "low_tightness", slider=True)
                col.prop(props, "low_cap_ends")
            else:
                col.prop(props, "low_plane_cuts")
                col.prop(props, "low_segments")
                col.prop(props, "low_plane_arc", slider=True)
                col.prop(props, "low_plane_angle", slider=True)

            col.separator()
            col.prop(props, "low_offset")
            col.prop(props, "low_profile_smooth")
            col.prop(props, "low_cover_connectors")
            col.prop(props, "low_xray_display")

            row_sel = col.row(align=True)
            op_h = row_sel.operator("mesh.select_cable_low_or_high", text="Chọn High", icon='OUTLINER_OB_MESH')
            op_h.select_target = 'HIGH'
            op_l = row_sel.operator("mesh.select_cable_low_or_high", text="Chọn Low", icon='MOD_WIREFRAME')
            op_l.select_target = 'LOW'

        # --- PHẦN 2: CHỈNH CURVE RIÊNG TỪNG SỢI ---
        box = layout.box()
        box.label(text="2. Curve Điều Khiển Từng Sợi", icon='CURVE_PATH')
        col = box.column(align=True)
        col.prop(props, "use_individual_curves")
        if props.use_individual_curves:
            row = col.row(align=True)
            row.scale_y = 1.25
            row.operator("mesh.select_cable_strand_curves", icon='PARTICLE_POINT', text="Uốn Từng Sợi Dây")
            edit_lbl = "Chỉnh 2 Mặt Face" if props.is_face_bridge else "Uốn Cả Bó"
            row.operator("mesh.edit_cable_source_curve", icon='CURVE_BEZCURVE', text=edit_lbl)

            col.separator()
            col.prop(props, "live_curve_edit")
            col.prop(props, "lock_strand_curves")
            col.prop(props, "show_strand_wires")
            col.prop(props, "strand_ctrl_points")

            row2 = col.row(align=True)
            row2.operator("mesh.refresh_cable_bundle", icon='FILE_REFRESH', text="Cập Nhật Mesh")
            row2.operator("mesh.reset_cable_strand_curves", icon='LOOP_BACK', text="Reset Các Sợi")

        # --- PHẦN 3: THÔNG SỐ CHUNG HIGH-POLY ---
        box = layout.box()
        box.label(text="3. Thông Số Sợi Dây & Vật Liệu", icon='IPO_SINE')
        col = box.column(align=True)
        col.prop(props, "cable_count")
        col.prop(props, "cable_sides")
        col.prop(props, "cable_radius")
        col.prop(props, "cable_radius_variation", slider=True)
        col.prop(props, "curve_segments")
        col.separator()
        if not props.is_face_bridge:
            col.prop(props, "bundle_profile_mode", text="Xếp Bó")
            col.prop(props, "bundle_spacing")
            col.prop(props, "twist")
        col.prop(props, "randomness")
        col.prop(props, "random_seed")
        col.separator()
        col.prop(props, "color_mix_mode")
        col.prop(props, "smooth_shading")
        col.prop(props, "use_drag_chain")
        if props.use_drag_chain:
            col.prop(props, "drag_chain_pitch")

        # --- PHẦN 4: CHUN BUỘC / DÂY RÚT / KHỚP NỐI ---
        box = layout.box()
        row = box.row()
        row.prop(props, "use_ties", text="4. Chun Buộc Gom Bó", icon='MOD_SCREW')
        if props.use_ties:
            col = box.column(align=True)
            col.prop(props, "tie_count")
            col.prop(props, "tie_pinch", slider=True)
            col.prop(props, "tie_falloff", slider=True)
            col.prop(props, "tie_margin", slider=True)
            col.separator()
            col.prop(props, "tie_width")
            col.prop(props, "tie_thickness")
            col.prop(props, "tie_sides")
            col.prop(props, "add_tie_buckle")

        # --- PHẦN 5: ĐẦU GIẮC CẮM / BỌC DA ĐẦU DÂY THỪNG ---
        box = layout.box()
        box.label(text="5. Đầu Giắc / Bọc Đầu Dây", icon='PLUGIN')
        row = box.row(align=True)
        row.prop(props, "use_start_connector", text="Đầu Dây (Face 1)", toggle=True)
        row.prop(props, "use_end_connector", text="Cuối Dây (Face 2)", toggle=True)

        if props.use_start_connector or props.use_end_connector:
            col = box.column(align=True)
            col.prop(props, "connector_mode", text="")

            if props.connector_mode == 'RANDOM_PROCEDURAL':
                sub = col.box()
                sub.label(text="Các loại Giắc đưa vào Random:")
                g = sub.grid_flow(columns=2, align=True)
                g.prop(props, "rand_use_speakon")
                g.prop(props, "rand_use_xlr")
                g.prop(props, "rand_use_trs")
                g.prop(props, "rand_use_bnc")
                g.prop(props, "rand_use_aviation")
                col.prop(props, "connector_seed")
                col.prop(props, "connector_len_variation", slider=True)
                col.prop(props, "connector_sides")

            elif props.connector_mode == 'SINGLE_PROCEDURAL':
                col.prop(props, "single_connector_style", text="")
                col.prop(props, "connector_sides")

            elif props.connector_mode == 'RANDOM_COLLECTION':
                col.prop(props, "custom_connector_collection")
                col.prop(props, "connector_seed")

            elif props.connector_mode == 'SINGLE_CUSTOM':
                col.prop(props, "custom_connector_obj")

            col.separator()
            col.prop(props, "connector_length")
            col.prop(props, "connector_scale")
            col.prop(props, "align_connector_to_tip")
            if not props.is_face_bridge:
                col.separator()
                col.label(text="Độ xòe 2 đầu dây:")
                col.prop(props, "end_spread")
                col.prop(props, "end_spread_length", slider=True)


# =====================================================================
# ĐĂNG KÝ ADD-ON
# =====================================================================

classes = (
    CableBundleProperties,
    MESH_OT_create_face_bridge_cables,
    MESH_OT_create_cable_bundle,
    MESH_OT_select_low_or_high,
    MESH_OT_reset_strand_curves,
    MESH_OT_select_strand_curves,
    MESH_OT_edit_source_curve,
    MESH_OT_refresh_cable_bundle,
    VIEW3D_PT_cable_bundle_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Object.cable_bundle_props = bpy.props.PointerProperty(type=CableBundleProperties)
    if cable_bundle_depsgraph_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(cable_bundle_depsgraph_handler)


def unregister():
    if cable_bundle_depsgraph_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(cable_bundle_depsgraph_handler)
    del bpy.types.Object.cable_bundle_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()