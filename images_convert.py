bl_info = {
    "name": "Image to Path/Mesh Pro (Micro-Detail v4.0)",
    "author": "AI Assistant",
    "version": (4, 0),
    "blender": (4, 3, 0),
    "location": "View3D > Sidebar (N) > Image Tracer",
    "description": "Chuyển ảnh trắng đen thành Bezier siêu mượt, giữ chuẩn chi tiết nhỏ & chữ viết tay",
    "category": "Object",
}

import bpy
import os
import numpy as np
from bpy_extras.io_utils import ImportHelper
from bpy.props import (
    StringProperty,
    EnumProperty,
    IntProperty,
    FloatProperty,
    BoolProperty,
    PointerProperty,
)
from bpy.types import Operator, Panel, PropertyGroup


# ==========================================================
# 1. XỬ LÝ ẢNH & DÒ BIÊN SUB-PIXEL (MARCHING SQUARES)
# ==========================================================
def fast_gaussian_blur_2d(img, sigma=0.35):
    """Làm mịn cực nhẹ khử hạt nén JPEG nhưng không làm mất khe hẹp 1-2px"""
    if sigma <= 0.05:
        return img
    radius = int(np.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= np.sum(k)

    pad_h = np.pad(img, ((0, 0), (radius, radius)), mode='edge')
    out_h = np.zeros_like(img, dtype=np.float32)
    for i, weight in enumerate(k):
        out_h += weight * pad_h[:, i:i + img.shape[1]]

    pad_v = np.pad(out_h, ((radius, radius), (0, 0)), mode='edge')
    out_v = np.zeros_like(img, dtype=np.float32)
    for i, weight in enumerate(k):
        out_v += weight * pad_v[i:i + img.shape[0], :]

    return out_v


def symmetrize_field_x(field, level=0.5):
    """Căn giữa tâm họa tiết và lấy đối xứng Trái/Phải"""
    H, W = field.shape
    mask = field > level
    if not np.any(mask):
        return 0.5 * (field + field[:, ::-1])
    xs = np.nonzero(mask)[1]
    cx = 0.5 * (float(xs.min()) + float(xs.max()))
    target_cx = 0.5 * (W - 1)
    shift = int(round(target_cx - cx))
    if shift != 0:
        shifted = np.zeros_like(field)
        if shift > 0:
            shifted[:, shift:] = field[:, :W - shift]
        else:
            shifted[:, :W + shift] = field[:, -shift:]
        field = shifted
    return 0.5 * (field + field[:, ::-1])


def marching_squares_subpixel(field, level=0.5, min_perimeter=8):
    """Trích xuất đường bao khép kín với độ chính xác Sub-pixel"""
    grid = np.pad(field, ((1, 1), (1, 1)), mode='constant', constant_values=0.0)
    H, W = grid.shape

    v0 = grid[:-1, :-1]
    v1 = grid[:-1, 1:]
    v2 = grid[1:, 1:]
    v3 = grid[1:, :-1]

    b0 = (v0 > level).astype(np.uint8)
    b1 = (v1 > level).astype(np.uint8)
    b2 = (v2 > level).astype(np.uint8)
    b3 = (v3 > level).astype(np.uint8)
    case = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)

    ys, xs = np.nonzero((case > 0) & (case < 15))
    if len(xs) == 0:
        return []

    offset_v = (H + 1) * (W + 1)

    def h_edge_id(x, y):
        return int(y) * (W + 1) + int(x)

    def v_edge_id(x, y):
        return offset_v + int(y) * (W + 1) + int(x)

    edge_coords = {}
    next_edge = {}

    # Giải quyết điểm yên ngựa (case 5 & 10) dựa theo giá trị tâm ô để không làm đứt nét mảnh
    ms_table = {
        1:  [(3, 0)],
        2:  [(0, 1)],
        3:  [(3, 1)],
        4:  [(1, 2)],
        6:  [(0, 2)],
        7:  [(3, 2)],
        8:  [(2, 3)],
        9:  [(2, 0)],
        11: [(2, 1)],
        12: [(1, 3)],
        13: [(1, 0)],
        14: [(0, 3)],
    }

    for y, x in zip(ys, xs):
        c = int(case[y, x])
        val0 = float(v0[y, x])
        val1 = float(v1[y, x])
        val2 = float(v2[y, x])
        val3 = float(v3[y, x])

        def get_edge_info(e):
            if e == 0:
                eid = h_edge_id(x, y)
                if eid not in edge_coords:
                    denom = val1 - val0
                    t = (level - val0) / denom if abs(denom) > 1e-8 else 0.5
                    edge_coords[eid] = (x + np.clip(t, 0.0, 1.0) - 1.0, float(y) - 1.0)
                return eid
            elif e == 1:
                eid = v_edge_id(x + 1, y)
                if eid not in edge_coords:
                    denom = val2 - val1
                    t = (level - val1) / denom if abs(denom) > 1e-8 else 0.5
                    edge_coords[eid] = (float(x + 1) - 1.0, y + np.clip(t, 0.0, 1.0) - 1.0)
                return eid
            elif e == 2:
                eid = h_edge_id(x, y + 1)
                if eid not in edge_coords:
                    denom = val2 - val3
                    t = (level - val3) / denom if abs(denom) > 1e-8 else 0.5
                    edge_coords[eid] = (x + np.clip(t, 0.0, 1.0) - 1.0, float(y + 1) - 1.0)
                return eid
            else:
                eid = v_edge_id(x, y)
                if eid not in edge_coords:
                    denom = val3 - val0
                    t = (level - val0) / denom if abs(denom) > 1e-8 else 0.5
                    edge_coords[eid] = (float(x) - 1.0, y + np.clip(t, 0.0, 1.0) - 1.0)
                return eid

        if c == 5:
            center_val = 0.25 * (val0 + val1 + val2 + val3)
            pairs = [(3, 0), (1, 2)] if center_val > level else [(3, 2), (1, 0)]
        elif c == 10:
            center_val = 0.25 * (val0 + val1 + val2 + val3)
            pairs = [(0, 1), (2, 3)] if center_val > level else [(0, 3), (2, 1)]
        else:
            pairs = ms_table[c]

        for e_start, e_end in pairs:
            u = get_edge_info(e_start)
            v = get_edge_info(e_end)
            next_edge[u] = v

    visited = set()
    contours = []
    for start_e in list(next_edge.keys()):
        if start_e in visited:
            continue
        loop = []
        curr = start_e
        while curr is not None and curr not in visited:
            visited.add(curr)
            loop.append(edge_coords[curr])
            curr = next_edge.get(curr, None)
        if len(loop) >= min_perimeter:
            contours.append(np.array(loop, dtype=np.float64))

    return contours


# ==========================================================
# 2. NHẬN DIỆN GÓC ĐA TỈ LỆ & LÀM MƯỢT TAUBIN KHÔNG CO RÚT
# ==========================================================
def resample_closed_contour(pts, step=0.5):
    """Lấy mẫu siêu mịn (0.5 pixel) để giữ trọn các khe nhỏ 1-2 pixel"""
    pts_closed = np.vstack([pts, pts[0]])
    diffs = np.diff(pts_closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = np.sum(seg_lens)
    if total_len < step * 6:
        return pts, total_len
    num_pts = max(12, int(round(total_len / step)))
    cum_len = np.concatenate(([0.0], np.cumsum(seg_lens)))
    target_s = np.linspace(0.0, total_len, num_pts, endpoint=False)
    x_new = np.interp(target_s, cum_len, pts_closed[:, 0])
    y_new = np.interp(target_s, cum_len, pts_closed[:, 1])
    return np.column_stack((x_new, y_new)), total_len


def smooth_closed_loop_taubin(pts, iterations=4, lam=0.45, mu=-0.47, max_dev=0.65):
    """Làm mượt Taubin không co rút cho đường khép kín, có khóa biên max_dev"""
    if len(pts) <= 4 or iterations <= 0:
        return pts.copy()
    orig = pts.copy()
    out = pts.copy()
    for _ in range(iterations):
        lap = 0.5 * (np.roll(out, 1, axis=0) + np.roll(out, -1, axis=0)) - out
        out = out + lam * lap
        lap2 = 0.5 * (np.roll(out, 1, axis=0) + np.roll(out, -1, axis=0)) - out
        out = out + mu * lap2
        if max_dev > 0.0:
            diff = out - orig
            dist = np.hypot(diff[:, 0], diff[:, 1])
            mask = dist > max_dev
            if np.any(mask):
                out[mask] = orig[mask] + diff[mask] * (max_dev / dist[mask, None])
    return out


def smooth_open_segment_taubin(seg, iterations=6, lam=0.45, mu=-0.47, max_dev=0.65):
    """
    Làm mượt Taubin (không làm xẹp cung tròn) với 2 đầu mút ghim cứng tại góc nhọn.
    Đảm bảo các chi tiết nhỏ (như bầu trái tim trên chữ i) giữ nguyên 100% độ phồng.
    """
    m = len(seg)
    if m <= 4 or iterations <= 0:
        return seg.copy()
    orig = seg.copy()
    out = seg.copy()
    for _ in range(iterations):
        lap = 0.5 * (out[:-2] + out[2:]) - out[1:-1]
        out[1:-1] += lam * lap
        lap2 = 0.5 * (out[:-2] + out[2:]) - out[1:-1]
        out[1:-1] += mu * lap2
        if max_dev > 0.0:
            diff = out[1:-1] - orig[1:-1]
            dist = np.hypot(diff[:, 0], diff[:, 1])
            mask = dist > max_dev
            if np.any(mask):
                out[1:-1][mask] = orig[1:-1][mask] + diff[mask] * (max_dev / dist[mask, None])
    out[0] = orig[0]
    out[-1] = orig[-1]
    return out


def _turn_angle_at_window(pts, w):
    v_in = pts - np.roll(pts, w, axis=0)
    v_out = np.roll(pts, -w, axis=0) - pts
    lin = np.hypot(v_in[:, 0], v_in[:, 1]) + 1e-12
    lout = np.hypot(v_out[:, 0], v_out[:, 1]) + 1e-12
    dots = np.clip(np.sum((v_in / lin[:, None]) * (v_out / lout[:, None]), axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def detect_true_corners_multiscale(pts, angle_deg_thresh=42.0):
    """
    Nhận diện góc nhọn thông minh ở bước lấy mẫu 0.5px:
    - Bắt được cả các khe nhọn siêu nhỏ (1.5px như khe trái tim trên chữ i, khe chữ k).
    - Loại bỏ hoàn toàn hiện tượng nhận nhầm đầu bút bo tròn (round stroke caps) thành góc nhọn
      bằng cách đo Độ Nhô Góc (Corner Prominence).
    """
    n = len(pts)
    if n < 16:
        return []

    # Với step = 0.5px: w=3 là 1.5px (chi tiết nhỏ), w=5 là 2.5px (chi tiết vừa/lớn)
    a2 = _turn_angle_at_window(pts, 2)  # 1.0 px
    a3 = _turn_angle_at_window(pts, 3)  # 1.5 px
    a5 = _turn_angle_at_window(pts, 5)  # 2.5 px

    # Độ nhô góc (Prominence): Góc thật có độ cong tập trung tại đỉnh,
    # còn đầu bút bo tròn có độ cong trải đều nên prominence rất thấp (< 18 độ).
    prom3 = a3 - 0.5 * (np.roll(a3, 4) + np.roll(a3, -4))
    prom5 = a5 - 0.5 * (np.roll(a5, 7) + np.roll(a5, -7))

    # Điều kiện là Góc Nhọn Thật:
    # 1. Góc sắc ở tỉ lệ nhỏ (w=3 -> 1.5px) HOẶC góc rõ ở tỉ lệ vừa (w=5 -> 2.5px)
    # 2. Độ nhô (prominence) phải vượt ngưỡng để không bắt nhầm cung tròn hẹp (round cap)
    prom_thresh = max(22.0, angle_deg_thresh * 0.58)
    is_micro_corner = (a3 >= angle_deg_thresh * 0.9) & (prom3 >= prom_thresh)
    is_macro_corner = (a5 >= angle_deg_thresh) & (prom5 >= prom_thresh * 1.1) & (a2 >= angle_deg_thresh * 0.45)

    cand_mask = is_micro_corner | is_macro_corner
    cand_indices = np.where(cand_mask)[0]
    if len(cand_indices) == 0:
        return []

    score = np.maximum(prom3, prom5) + 0.5 * a2
    order = cand_indices[np.argsort(-score[cand_indices])]

    selected = []
    # Khoảng cách tối thiểu giữa 2 góc: 6 bước (3.0 pixel) -> cho phép bắt các chi tiết sát nhau
    min_sep = min(6, max(3, n // 8))
    for idx in order:
        idx_int = int(idx)
        too_close = False
        for c in selected:
            dist = min((idx_int - c) % n, (c - idx_int) % n)
            if dist <= min_sep:
                too_close = True
                break
        if not too_close:
            selected.append(idx_int)

    return sorted(selected)


def restore_sharp_corner_apex(seg_in, seg_out, max_extend=2.2):
    """Chỉ phóng nhẹ đỉnh nhọn cho các góc nhọn sắc (không áp dụng lên góc tù)"""
    if len(seg_in) < 7 or len(seg_out) < 7:
        return seg_in, seg_out

    corner_orig = seg_in[-1].copy()
    p_in_start = seg_in[-6]
    p_in_end = seg_in[-2]
    d_in = p_in_end - p_in_start
    norm_in = np.hypot(d_in[0], d_in[1])

    p_out_start = seg_out[5]
    p_out_end = seg_out[1]
    d_out = p_out_end - p_out_start
    norm_out = np.hypot(d_out[0], d_out[1])

    if norm_in < 1e-6 or norm_out < 1e-6:
        return seg_in, seg_out

    d_in /= norm_in
    d_out /= norm_out

    # Chỉ làm sắc nếu góc chuyển hướng thực sự gắt (> 55 độ)
    turn_dot = np.dot(d_in, -d_out)
    if turn_dot > np.cos(np.radians(55.0)):
        return seg_in, seg_out

    det = -d_in[0] * d_out[1] + d_in[1] * d_out[0]
    rhs = p_out_end - p_in_end

    if abs(det) > 0.2:
        t1 = (-rhs[0] * d_out[1] + rhs[1] * d_out[0]) / det
        t2 = (d_in[0] * rhs[1] - d_in[1] * rhs[0]) / det
        if 0.0 < t1 <= max_extend and 0.0 < t2 <= max_extend:
            apex = p_in_end + t1 * d_in
            if np.hypot(*(apex - corner_orig)) <= max_extend:
                new_in = seg_in.copy()
                new_out = seg_out.copy()
                new_in[-1] = apex
                new_out[0] = apex
                return new_in, new_out

    return seg_in, seg_out


# ==========================================================
# 3. THUẬT TOÁN KHỚP ĐƯỜNG CONG CUBIC BEZIER (SCHNEIDER)
# ==========================================================
def _chord_length_parameterize(pts):
    diffs = np.diff(pts, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate(([0.0], np.cumsum(dists)))
    total = cum[-1]
    if total < 1e-12:
        return np.linspace(0.0, 1.0, len(pts))
    return cum / total


def _eval_bezier(p0, p1, p2, p3, u):
    u1 = 1.0 - u
    b0 = (u1 ** 3)[:, None]
    b1 = (3.0 * (u1 ** 2) * u)[:, None]
    b2 = (3.0 * u1 * (u ** 2))[:, None]
    b3 = (u ** 3)[:, None]
    return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3


def _generate_bezier(pts, u, t_left, t_right):
    p0 = pts[0]
    p3 = pts[-1]
    u1 = 1.0 - u
    b0 = (u1 ** 3)[:, None]
    b1 = (3.0 * (u1 ** 2) * u)[:, None]
    b2 = (3.0 * u1 * (u ** 2))[:, None]
    b3 = (u ** 3)[:, None]

    A1 = b1 * t_left[None, :]
    A2 = b2 * t_right[None, :]

    C00 = np.sum(A1 * A1)
    C01 = np.sum(A1 * A2)
    C11 = np.sum(A2 * A2)

    rhs = pts - (b0 * p0 + b1 * p0 + b2 * p3 + b3 * p3)
    X0 = np.sum(A1 * rhs)
    X1 = np.sum(A2 * rhs)

    det = C00 * C11 - C01 * C01
    chord = np.hypot(p3[0] - p0[0], p3[1] - p0[1])
    if abs(det) > 1e-8:
        alpha_l = (X0 * C11 - X1 * C01) / det
        alpha_r = (C00 * X1 - C01 * X0) / det
    else:
        alpha_l = alpha_r = chord / 3.0

    if alpha_l < chord * 0.05 or alpha_l > chord * 1.25:
        alpha_l = chord / 3.0
    if alpha_r < chord * 0.05 or alpha_r > chord * 1.25:
        alpha_r = chord / 3.0

    p1 = p0 + t_left * alpha_l
    p2 = p3 + t_right * alpha_r
    return p0, p1, p2, p3


def _reparameterize(pts, u, p0, p1, p2, p3):
    u1 = 1.0 - u
    Q = _eval_bezier(p0, p1, p2, p3, u)
    d0 = 3.0 * (p1 - p0)
    d1 = 3.0 * (p2 - p1)
    d2 = 3.0 * (p3 - p2)
    Q1 = ((u1 ** 2)[:, None] * d0 + (2.0 * u1 * u)[:, None] * d1 + (u ** 2)[:, None] * d2)
    dd0 = 2.0 * (d1 - d0)
    dd1 = 2.0 * (d2 - d1)
    Q2 = (u1[:, None] * dd0 + u[:, None] * dd1)

    diff = Q - pts
    num = np.sum(diff * Q1, axis=1)
    den = np.sum(Q1 * Q1, axis=1) + np.sum(diff * Q2, axis=1)
    mask = np.abs(den) > 1e-12
    u_new = u.copy()
    u_new[mask] = u[mask] - num[mask] / den[mask]
    return np.clip(u_new, 0.0, 1.0)


def _fit_cubic_recursive(pts, t_left, t_right, max_error, depth=0):
    n = len(pts)
    if n <= 2:
        p0, p3 = pts[0], pts[-1]
        chord = np.hypot(p3[0] - p0[0], p3[1] - p0[1])
        p1 = p0 + t_left * (chord / 3.0)
        p2 = p3 + t_right * (chord / 3.0)
        return [(p0, p1, p2, p3)]

    u = _chord_length_parameterize(pts)
    p0, p1, p2, p3 = _generate_bezier(pts, u, t_left, t_right)

    Q = _eval_bezier(p0, p1, p2, p3, u)
    dists_sq = np.sum((pts - Q) ** 2, axis=1)
    split_idx = int(np.argmax(dists_sq))
    max_dist_sq = float(dists_sq[split_idx])

    tol_sq = max_error * max_error
    if max_dist_sq <= tol_sq:
        return [(p0, p1, p2, p3)]

    if max_dist_sq <= tol_sq * 16.0:
        for _ in range(4):
            u = _reparameterize(pts, u, p0, p1, p2, p3)
            p0, p1, p2, p3 = _generate_bezier(pts, u, t_left, t_right)
            Q = _eval_bezier(p0, p1, p2, p3, u)
            dists_sq = np.sum((pts - Q) ** 2, axis=1)
            split_idx = int(np.argmax(dists_sq))
            max_dist_sq = float(dists_sq[split_idx])
            if max_dist_sq <= tol_sq:
                return [(p0, p1, p2, p3)]

    if depth >= 9 or n <= 4:
        return [(p0, p1, p2, p3)]

    split_idx = max(1, min(n - 2, split_idx))
    k = min(4, split_idx, n - 1 - split_idx)
    t_center = pts[split_idx + k] - pts[split_idx - k]
    norm_c = np.hypot(t_center[0], t_center[1])
    t_center = t_center / norm_c if norm_c > 1e-12 else np.array([1.0, 0.0])

    left_segs = _fit_cubic_recursive(pts[:split_idx + 1], t_left, -t_center, max_error, depth + 1)
    right_segs = _fit_cubic_recursive(pts[split_idx:], t_center, t_right, max_error, depth + 1)
    return left_segs + right_segs


def trace_contour_to_beziers(
    contour,
    smooth_strength=4.0,
    corner_angle=42.0,
    fit_tolerance=0.55,
    sharpen_tips=True,
    preserve_micro_details=True,
):
    """Chuyển đổi 1 đường bao kín thành chuỗi Cubic Bezier tự thích ứng với chi tiết nhỏ"""
    r_pts, perimeter_px = resample_closed_contour(contour, step=0.5)
    n = len(r_pts)
    if n < 8:
        return []

    # Làm mượt nhẹ 2 bước Taubin (khử bậc thang 0.5px) trước khi dò góc
    pre_pts = smooth_closed_loop_taubin(r_pts, iterations=2, lam=0.42, mu=-0.44, max_dev=0.4)
    corners = detect_true_corners_multiscale(pre_pts, angle_deg_thresh=corner_angle)

    # Tự động điều chỉnh sai số Bezier & biên độ làm mượt cho các chi tiết nhỏ (như dấu chấm trái tim, lỗ chữ e, k)
    if preserve_micro_details and perimeter_px < 120.0:
        scale_ratio = np.clip(perimeter_px / 120.0, 0.35, 1.0)
        eff_tol = max(0.18, fit_tolerance * scale_ratio)
        max_dev = 0.35 + 0.35 * scale_ratio
    else:
        eff_tol = fit_tolerance
        max_dev = 0.75

    base_iters = int(round(smooth_strength * 2.5))

    if len(corners) == 0:
        iters = max(2, min(base_iters, n // 6))
        s_pts = smooth_closed_loop_taubin(r_pts, iterations=iters, max_dev=max_dev)
        mid = n // 2
        seg1 = s_pts[:mid + 1]
        seg2 = np.vstack([s_pts[mid:], s_pts[0:1]])

        k = min(4, max(1, n // 8))
        t0 = s_pts[k] - s_pts[-k]
        t0 /= (np.hypot(t0[0], t0[1]) + 1e-12)
        t_mid = s_pts[(mid + k) % n] - s_pts[(mid - k) % n]
        t_mid /= (np.hypot(t_mid[0], t_mid[1]) + 1e-12)

        b1 = _fit_cubic_recursive(seg1, t0, -t_mid, eff_tol)
        b2 = _fit_cubic_recursive(seg2, t_mid, -t0, eff_tol)
        return b1 + b2

    segments = []
    num_c = len(corners)
    for i in range(num_c):
        c_start = corners[i]
        c_end = corners[(i + 1) % num_c]
        if num_c == 1:
            seg = np.vstack([r_pts[c_start:], r_pts[:c_start + 1]])
        elif c_end > c_start:
            seg = r_pts[c_start:c_end + 1].copy()
        else:
            seg = np.vstack([r_pts[c_start:], r_pts[:c_end + 1]])
        segments.append(seg)

    if sharpen_tips:
        for i in range(num_c):
            prev_i = (i - 1) % num_c
            segments[prev_i], segments[i] = restore_sharp_corner_apex(
                segments[prev_i], segments[i], max_extend=2.0
            )

    bezier_spans = []
    for seg in segments:
        m = len(seg)
        if m < 2:
            continue
        elif m == 2:
            p0, p3 = seg[0], seg[1]
            p1 = p0 + (p3 - p0) / 3.0
            p2 = p0 + (p3 - p0) * (2.0 / 3.0)
            bezier_spans.append((p0, p1, p2, p3))
            continue

        # Số bước làm mượt Taubin tự co giãn theo độ dài đoạn cong để không làm bẹp chi tiết nhỏ
        seg_iters = max(1, min(base_iters, m // 4)) if smooth_strength > 0.0 else 0
        seg_s = smooth_open_segment_taubin(seg, iterations=seg_iters, max_dev=max_dev)

        # Tính tiếp tuyến đầu/cuối chính xác trên lưới 0.5px
        v1 = seg_s[min(2, m - 1)] - seg_s[0]
        v2 = seg_s[min(4, m - 1)] - seg_s[0]
        v3 = seg_s[min(7, m - 1)] - seg_s[0]
        t_left = 0.5 * v1 + 0.35 * v2 + 0.15 * v3
        nl = np.hypot(t_left[0], t_left[1])
        t_left = t_left / nl if nl > 1e-12 else np.array([1.0, 0.0])

        vr1 = seg_s[max(0, m - 3)] - seg_s[-1]
        vr2 = seg_s[max(0, m - 5)] - seg_s[-1]
        vr3 = seg_s[max(0, m - 8)] - seg_s[-1]
        t_right = 0.5 * vr1 + 0.35 * vr2 + 0.15 * vr3
        nr = np.hypot(t_right[0], t_right[1])
        t_right = t_right / nr if nr > 1e-12 else np.array([-1.0, 0.0])

        spans = _fit_cubic_recursive(seg_s, t_left, t_right, eff_tol)
        bezier_spans.extend(spans)

    return bezier_spans


# ==========================================================
# 4. HÀM CHÍNH TẠO CURVE / MESH TRONG BLENDER
# ==========================================================
def trace_image_to_geometry(context, img, settings, display_size=5.0):
    if bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode='OBJECT')

    W, H = img.size[0], img.size[1]
    channels = img.channels
    if W == 0 or H == 0:
        raise RuntimeError("Ảnh không hợp lệ hoặc có kích thước bằng 0!")

    raw = np.empty(W * H * channels, dtype=np.float32)
    img.pixels.foreach_get(raw)
    arr = raw.reshape((H, W, channels))

    if channels >= 4:
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3:4]
        rgb = rgb * alpha + (1.0 - alpha)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    elif channels >= 3:
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    else:
        gray = arr[:, :, 0]

    field = gray if settings.invert_image else (1.0 - gray)
    iso_level = 1.0 - settings.threshold if not settings.invert_image else settings.threshold

    if settings.pre_blur > 0.0:
        field = fast_gaussian_blur_2d(field, sigma=settings.pre_blur)

    if settings.use_symmetry_x:
        field = symmetrize_field_x(field, level=iso_level)

    contours = marching_squares_subpixel(field, level=iso_level, min_perimeter=settings.min_island_size)
    if not contours:
        raise RuntimeError("Không tìm thấy nét nào! Hãy thử chỉnh lại thanh Threshold (Ngưỡng đen/trắng).")

    base_name = os.path.splitext(img.name)[0]
    curve_data = bpy.data.curves.new(name=f"{base_name}_Curve", type='CURVE')
    curve_data.dimensions = '2D'
    curve_data.fill_mode = 'BOTH' if settings.fill_shape else 'NONE'
    curve_data.extrude = settings.extrude_depth
    curve_data.resolution_u = settings.resolution

    max_dim = float(max(W, H))
    scale_factor = display_size / max_dim
    cx_img = W * 0.5
    cy_img = H * 0.5

    def to_3d(pt):
        return ((pt[0] - cx_img) * scale_factor, (pt[1] - cy_img) * scale_factor, 0.0)

    total_knots = 0
    for contour in contours:
        spans = trace_contour_to_beziers(
            contour,
            smooth_strength=settings.smooth_strength,
            corner_angle=settings.corner_angle,
            fit_tolerance=settings.fit_tolerance,
            sharpen_tips=settings.sharpen_tips,
            preserve_micro_details=settings.preserve_micro_details,
        )
        if not spans:
            continue

        k = len(spans)
        total_knots += k
        spline = curve_data.splines.new(type='BEZIER')
        spline.bezier_points.add(k - 1)
        spline.use_cyclic_u = True

        for i in range(k):
            p0, p1, _, _ = spans[i]
            _, _, prev_p2, _ = spans[(i - 1) % k]

            bp = spline.bezier_points[i]
            bp.handle_left_type = 'FREE'
            bp.handle_right_type = 'FREE'
            bp.co = to_3d(p0)
            bp.handle_left = to_3d(prev_p2)
            bp.handle_right = to_3d(p1)
            bp.radius = 1.0

    if total_knots == 0:
        raise RuntimeError("Không tạo được đường cong hợp lệ. Hãy thử giảm Lọc bỏ hạt bụi (px).")

    curve_obj = bpy.data.objects.new(f"{base_name}_Path", curve_data)
    context.collection.objects.link(curve_obj)

    bpy.ops.object.select_all(action='DESELECT')
    curve_obj.select_set(True)
    context.view_layer.objects.active = curve_obj

    if settings.output_type == 'MESH':
        bpy.ops.object.convert(target='MESH')
        mesh_obj = context.active_object
        mesh_obj.name = f"{base_name}_Mesh"
        return mesh_obj

    return curve_obj


# ==========================================================
# 5. CÀI ĐẶT THÔNG SỐ TRÊN GIAO DIỆN
# ==========================================================
class ImageTracerSettings(PropertyGroup):
    output_type: EnumProperty(
        name="Đầu ra",
        items=[
            ('CURVE', 'Đường Path (Curve)', 'Tạo đường cong Bezier 2D cực mượt và ít điểm neo'),
            ('MESH', 'Lưới 3D (Mesh)', 'Chuyển thành lưới Mesh để Extrude / Sculpt'),
        ],
        default='CURVE',
    )

    threshold: FloatProperty(
        name="Ngưỡng đen/trắng",
        description="Ngưỡng phân tách nét đen và nền trắng (mặc định: 0.5)",
        default=0.5,
        min=0.05,
        max=0.95,
    )

    preserve_micro_details: BoolProperty(
        name="Bảo toàn chi tiết nhỏ (Micro-Detail)",
        description="Tự động giữ sắc nét các chi tiết nhỏ (như dấu chấm trái tim, lỗ nhỏ trong chữ) không bị biến dạng",
        default=True,
    )

    smooth_strength: FloatProperty(
        name="Độ mượt cung tròn (Smooth)",
        description="Làm mượt Taubin không gây co rút (mặc định: 3.5)",
        default=3.5,
        min=0.0,
        max=10.0,
    )

    fit_tolerance: FloatProperty(
        name="Độ gọn điểm neo (Tolerance)",
        description="Nhỏ (0.3 - 0.5) = bám sát từng chi tiết nhỏ; Lớn (0.8 - 1.5) = ít điểm neo hơn",
        default=0.5,
        min=0.15,
        max=3.0,
    )

    corner_angle: FloatProperty(
        name="Góc bắt đỉnh nhọn (°)",
        description="Góc bẻ tối thiểu để khóa làm đỉnh nhọn (mặc định 42 độ)",
        default=42.0,
        min=20.0,
        max=120.0,
    )

    pre_blur: FloatProperty(
        name="Khử răng cưa ảnh (Pre-Blur)",
        description="Để thấp (0.2 - 0.4) để giữ khe hẹp; tăng lên (0.8 - 1.2) nếu ảnh gốc bị vỡ hạt nặng",
        default=0.35,
        min=0.0,
        max=2.5,
    )

    min_island_size: IntProperty(
        name="Lọc bỏ hạt bụi (px)",
        description="Bỏ qua các đốm nhiễu cực nhỏ (mặc định 8px để giữ trọn dấu chấm chữ i)",
        default=8,
        min=4,
        max=200,
    )

    sharpen_tips: BoolProperty(
        name="Làm sắc mũi nhọn (Sharpen Tips)",
        description="Khôi phục mũi nhọn bị tù do điểm ảnh",
        default=True,
    )

    use_symmetry_x: BoolProperty(
        name="Đối xứng Trái/Phải (Symmetry X)",
        description="Chỉ bật cho hình Logo/Tribal đối xứng 2 bên trái phải (TẮT khi chuyển chữ viết!)",
        default=False,
    )

    invert_image: BoolProperty(
        name="Đảo ngược màu (Nét trắng nền đen)",
        default=False,
    )

    resolution: IntProperty(
        name="Độ phân giải Curve",
        default=16,
        min=4,
        max=64,
    )

    fill_shape: BoolProperty(
        name="Tô đặc bề mặt (Fill 2D)",
        default=True,
    )

    extrude_depth: FloatProperty(
        name="Độ dày 3D (Extrude)",
        default=0.0,
        min=0.0,
        max=10.0,
    )


# ==========================================================
# 6. OPERATORS & PANEL
# ==========================================================
class OBJECT_OT_TraceSelectedImage(Operator):
    """Chuyển đổi trực tiếp đối tượng Ảnh (Empty Image) đang chọn trong Viewport"""
    bl_idname = "object.trace_selected_image"
    bl_label = "Chuyển Ảnh Đang Chọn"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'EMPTY' and obj.empty_display_type == 'IMAGE' and obj.data is not None

    def execute(self, context):
        settings = context.scene.image_tracer_settings
        src_obj = context.active_object
        img = src_obj.data
        loc = src_obj.location.copy()
        rot = src_obj.rotation_euler.copy()
        scale = src_obj.scale.copy()
        disp_size = getattr(src_obj, "empty_display_size", 5.0)

        try:
            result_obj = trace_image_to_geometry(context, img, settings, display_size=disp_size)
            result_obj.location = loc
            result_obj.rotation_euler = rot
            result_obj.scale = scale
            self.report({'INFO'}, f"Hoàn tất sắc nét: {result_obj.name}")
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}


class OBJECT_OT_TraceImageFromFile(Operator, ImportHelper):
    """Chọn file ảnh từ máy tính và chuyển thành Path hoặc Mesh"""
    bl_idname = "object.trace_image_from_file"
    bl_label = "Chọn Ảnh & Chuyển Đổi"
    bl_options = {'REGISTER', 'UNDO'}

    filter_glob: StringProperty(
        default="*.jpg;*.jpeg;*.png;*.bmp;*.tga;*.webp",
        options={'HIDDEN'},
        maxlen=255,
    )

    def execute(self, context):
        if not os.path.exists(self.filepath):
            self.report({'ERROR'}, "Không tìm thấy file ảnh!")
            return {'CANCELLED'}

        try:
            img = bpy.data.images.load(self.filepath, check_existing=True)
        except Exception as e:
            self.report({'ERROR'}, f"Không thể đọc ảnh: {str(e)}")
            return {'CANCELLED'}

        settings = context.scene.image_tracer_settings
        try:
            result_obj = trace_image_to_geometry(context, img, settings, display_size=5.0)
            self.report({'INFO'}, f"Hoàn tất sắc nét: {result_obj.name}")
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}


class VIEW3D_PT_ImageTracerPanel(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Image Tracer'
    bl_label = 'Image Tracer Pro v4.0'

    def draw(self, context):
        layout = self.layout
        settings = context.scene.image_tracer_settings

        box = layout.box()
        box.label(text="1. Chất lượng & Chi tiết nhỏ:", icon='IPO_BEZIER')
        box.prop(settings, "output_type")
        box.prop(settings, "preserve_micro_details")
        box.prop(settings, "threshold", slider=True)
        box.prop(settings, "smooth_strength", slider=True)
        box.prop(settings, "fit_tolerance", slider=True)
        box.prop(settings, "pre_blur", slider=True)
        box.prop(settings, "corner_angle", slider=True)
        box.prop(settings, "min_island_size")
        box.prop(settings, "sharpen_tips")
        box.prop(settings, "use_symmetry_x")
        box.prop(settings, "invert_image")

        box2 = layout.box()
        box2.label(text="2. Định dạng 2D / 3D:", icon='MOD_SOLIDIFY')
        box2.prop(settings, "resolution")
        box2.prop(settings, "fill_shape")
        box2.prop(settings, "extrude_depth")

        layout.separator()

        col = layout.column(align=True)
        col.scale_y = 1.4
        col.operator("object.trace_selected_image", text="✨ Chuyển Ảnh Đang Chọn", icon='IMAGE_REFERENCE')
        col.separator()
        col.operator("object.trace_image_from_file", text="📂 Chọn File Ảnh Từ Máy", icon='FILE_FOLDER')


classes = (
    ImageTracerSettings,
    OBJECT_OT_TraceSelectedImage,
    OBJECT_OT_TraceImageFromFile,
    VIEW3D_PT_ImageTracerPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.image_tracer_settings = PointerProperty(type=ImageTracerSettings)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.image_tracer_settings


if __name__ == "__main__":
    register()