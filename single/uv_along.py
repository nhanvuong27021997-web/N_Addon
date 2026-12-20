bl_info = {
    "name": "Unfold Along",
    "author": "Custom Blender Addon",
    "version": (2, 4, 1),
    "blender": (3, 0, 0),
    "location": "UV Editor > Sidebar (N) > Unfold Along | UV Menu",
    "description": "Bộ công cụ Unfold Along U/V (hỗ trợ Tách-Giải-Nối chống Overlap dây uốn lượn), Straighten UVs & Shell trên mọi tỉ lệ Map",
    "category": "UV",
}

import bpy
import bmesh
import math
from collections import deque
from mathutils import Vector
from bpy.props import EnumProperty, IntProperty, FloatProperty, BoolProperty


# =====================================================================
# CẤU TRÚC DỮ LIỆU & HÀM DÙNG CHUNG
# =====================================================================

class UVNode:
    """Đại diện cho 1 đỉnh UV đã được hàn (welded) từ các BMLoop trùng vị trí."""
    __slots__ = (
        "index", "vert", "co_3d", "loops",
        "u0", "v0", "u", "v",
        "selected", "pinned", "movable"
    )

    def __init__(self, index, vert, co_3d, u, v):
        self.index = index
        self.vert = vert
        self.co_3d = co_3d
        self.loops = []
        self.u0 = u
        self.v0 = v
        self.u = u
        self.v = v
        self.selected = False
        self.pinned = False
        self.movable = False


class DisjointSet:
    """Cấu trúc Union-Find dùng để gom nhóm các hàng (V-Row) và cột (U-Col)."""
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        path = []
        while self.parent[x] != x:
            path.append(x)
            x = self.parent[x]
        for node in path:
            self.parent[node] = x
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self):
        res = {}
        for x in self.parent:
            root = self.find(x)
            res.setdefault(root, []).append(x)
        return list(res.values())


def find_active_image(context, obj=None, bm=None):
    """Tìm Image Texture đang sử dụng trong UV Editor hoặc Material."""
    space = getattr(context, "space_data", None)
    if space and space.type == 'IMAGE_EDITOR':
        img = getattr(space, "image", None)
        if img and img.size[0] > 0 and img.size[1] > 0:
            return img

    screen = getattr(context, "screen", None)
    if screen:
        for area in screen.areas:
            if area.type == 'IMAGE_EDITOR':
                sp = area.spaces.active
                img = getattr(sp, "image", None)
                if img and img.size[0] > 0 and img.size[1] > 0:
                    return img

    if obj and obj.type == 'MESH':
        mat_indices = []
        if bm is not None:
            if bm.faces.active and not bm.faces.active.hide:
                mat_indices.append(bm.faces.active.material_index)
            for f in bm.faces:
                if not f.hide and f.select and f.material_index not in mat_indices:
                    mat_indices.append(f.material_index)

        mats = []
        for idx in mat_indices:
            if 0 <= idx < len(obj.material_slots):
                m = obj.material_slots[idx].material
                if m and m not in mats:
                    mats.append(m)
        if obj.active_material and obj.active_material not in mats:
            mats.append(obj.active_material)
        for slot in obj.material_slots:
            if slot.material and slot.material not in mats:
                mats.append(slot.material)

        for mat in mats:
            if mat.use_nodes and mat.node_tree:
                nodes = mat.node_tree.nodes
                act = nodes.active
                if act and act.type == 'TEX_IMAGE' and act.image:
                    if act.image.size[0] > 0 and act.image.size[1] > 0:
                        return act.image
                for nd in nodes:
                    if nd.type == 'TEX_IMAGE' and nd.image:
                        if nd.image.size[0] > 0 and nd.image.size[1] > 0:
                            return nd.image

    return None


def get_uv_aspect_scale(context, obj=None, bm=None, correct_aspect=True, aspect_source='AUTO', custom_x=2048.0, custom_y=2048.0):
    """Trả về hệ số (scale_u, scale_v) quy đổi từ không gian UV [0, 1] sang Metric UV."""
    if not correct_aspect:
        return 1.0, 1.0

    w, h = 1.0, 1.0
    if aspect_source == 'CUSTOM':
        w = max(1e-4, float(custom_x))
        h = max(1e-4, float(custom_y))
    else:
        img = find_active_image(context, obj, bm)
        if img:
            aspx = float(getattr(img, "aspx", 1.0) or 1.0)
            aspy = float(getattr(img, "aspy", 1.0) or 1.0)
            w = max(1.0, float(img.size[0]) * aspx)
            h = max(1.0, float(img.size[1]) * aspy)

    base = min(w, h)
    if base < 1e-8:
        return 1.0, 1.0
    return w / base, h / base


def get_object_shape_matrix(obj):
    """Ma trận 3x3 quy đổi tọa độ Mesh sang hình dạng 3D dùng để đo đạc UV.

    Chỉ dùng Transform riêng của Object (Rotation/Scale của chính nó), BỎ QUA Parent:
    Object nằm dưới Parent chưa apply Transform (xoay, scale đều/không đều, scale âm)
    vẫn cho kết quả UV giống hệt khi không có Parent.
    """
    try:
        return obj.matrix_basis.to_3x3()
    except Exception:
        return obj.matrix_world.to_3x3()


def compute_island_normal_3d(comp_faces):
    """Pháp tuyến trung bình của đảo, tính từ tọa độ 3D đã quy đổi (cùng hệ với co_3d)."""
    total = Vector((0.0, 0.0, 0.0))
    for _f, f_nodes in comp_faces:
        if len(f_nodes) < 3:
            continue
        p0 = f_nodes[0].co_3d
        for i in range(1, len(f_nodes) - 1):
            total += (f_nodes[i].co_3d - p0).cross(f_nodes[i + 1].co_3d - p0)
    if total.length < 1e-12:
        return Vector((0.0, 0.0, 1.0))
    return total.normalized()


def is_loop_uv_selected(loop, uv_layer, context):
    """Kiểm tra trạng thái chọn của UV Loop (tương thích Blender 3.x & 4.x)."""
    ts = context.scene.tool_settings
    if ts.use_uv_select_sync:
        if ts.mesh_select_mode[2]:
            return loop.face.select
        return loop.vert.select
    else:
        if not loop.face.select:
            return False
        luv = loop[uv_layer]
        if hasattr(luv, "select"):
            return luv.select
        return getattr(loop, "uv_select_vert", loop.vert.select)


def build_uv_islands(
    bm, uv_layer, mat_3x3, context,
    respect_pins, lock_unselected,
    full_island=False, scale_u=1.0, scale_v=1.0
):
    """Xây dựng đồ thị UVNode trong không gian Metric UV và tách thành các Island."""
    ts = context.scene.tool_settings
    sync = ts.use_uv_select_sync

    valid_faces = [
        f for f in bm.faces
        if not f.hide and (sync or f.select)
    ]

    vert_to_nodes = {}
    all_nodes = []
    loop_to_node = {}

    tol_u = 1e-5 * scale_u
    tol_v = 1e-5 * scale_v

    for f in valid_faces:
        for l in f.loops:
            uv = l[uv_layer].uv
            u_m = uv.x * scale_u
            v_m = uv.y * scale_v
            v_idx = l.vert.index
            nodes_on_v = vert_to_nodes.get(v_idx)
            matched_node = None

            if nodes_on_v:
                for node in nodes_on_v:
                    if abs(node.u0 - u_m) < tol_u and abs(node.v0 - v_m) < tol_v:
                        matched_node = node
                        break
            else:
                nodes_on_v = []
                vert_to_nodes[v_idx] = nodes_on_v

            if matched_node is None:
                co_3d = mat_3x3 @ l.vert.co
                matched_node = UVNode(len(all_nodes), l.vert, co_3d, u_m, v_m)
                all_nodes.append(matched_node)
                nodes_on_v.append(matched_node)

            matched_node.loops.append(l)
            loop_to_node[l] = matched_node
            if is_loop_uv_selected(l, uv_layer, context):
                matched_node.selected = True
            if l[uv_layer].pin_uv:
                matched_node.pinned = True

    for node in all_nodes:
        is_pinned = respect_pins and node.pinned
        if full_island:
            node.movable = not is_pinned
        else:
            node.movable = node.selected and (not is_pinned)

    adj = {i: set() for i in range(len(all_nodes))}
    face_nodes_map = {}

    for f in valid_faces:
        f_nodes = [loop_to_node[l] for l in f.loops]
        if not full_island and not lock_unselected:
            selected_in_face = [n for n in f_nodes if n.selected]
            if len(selected_in_face) >= 2:
                m = len(f_nodes)
                for i in range(m):
                    na = f_nodes[i]
                    nb = f_nodes[(i + 1) % m]
                    if na.selected and nb.selected and na.index != nb.index:
                        adj[na.index].add(nb.index)
                        adj[nb.index].add(na.index)
                if len(selected_in_face) == len(f_nodes):
                    face_nodes_map[f] = f_nodes
        else:
            face_nodes_map[f] = f_nodes
            m = len(f_nodes)
            for i in range(m):
                na = f_nodes[i]
                nb = f_nodes[(i + 1) % m]
                if na.index != nb.index:
                    adj[na.index].add(nb.index)
                    adj[nb.index].add(na.index)

    visited = set()
    islands = []

    for node in all_nodes:
        if node.index in visited or not node.selected:
            continue

        comp_indices = set()
        queue = deque([node.index])
        visited.add(node.index)

        while queue:
            curr = queue.popleft()
            comp_indices.add(curr)
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        comp_nodes = [all_nodes[i] for i in comp_indices]
        if not any(n.movable for n in comp_nodes):
            continue

        comp_faces = [
            (f, f_nodes) for f, f_nodes in face_nodes_map.items()
            if all(n.index in comp_indices for n in f_nodes)
        ]

        edge_set = set()
        for idx in comp_indices:
            for nxt in adj[idx]:
                if nxt in comp_indices and idx < nxt:
                    edge_set.add((idx, nxt))

        islands.append((comp_nodes, comp_faces, list(edge_set)))

    return all_nodes, islands


# =====================================================================
# ĐO LƯỜNG HÌNH HỌC, DIỆN TÍCH & MẬT ĐỘ TEXEL
# =====================================================================

def compute_face_uv_area2(f_nodes):
    """Tính 2 lần diện tích có hướng (Signed Area * 2) của 1 mặt trong không gian UV."""
    m = len(f_nodes)
    area2 = 0.0
    for i in range(m):
        na = f_nodes[i]
        nb = f_nodes[(i + 1) % m]
        area2 += (na.u * nb.v - nb.u * na.v)
    return area2


def compute_face_3d_area2(f_nodes):
    """Tính 2 lần diện tích thực 3D của 1 mặt."""
    m = len(f_nodes)
    if m < 3:
        return 0.0
    p0 = f_nodes[0].co_3d
    normal = Vector((0.0, 0.0, 0.0))
    for i in range(1, m - 1):
        normal += (f_nodes[i].co_3d - p0).cross(f_nodes[i + 1].co_3d - p0)
    return normal.length


def compute_island_dominant_uv_sign(comp_faces):
    """Xác định chiều xoay chuẩn (+1.0 cho CCW, -1.0 cho CW/Mirrored) của toàn bộ đảo UV."""
    total_signed = 0.0
    for _, f_nodes in comp_faces:
        total_signed += compute_face_uv_area2(f_nodes)
    return -1.0 if total_signed < -1e-10 else 1.0


def compute_face_3d_basis(f_nodes, uv_sign=1.0):
    """Chiếu các đỉnh 3D của 1 mặt xuống hệ trục 2D trực chuẩn cục bộ."""
    m = len(f_nodes)
    if m < 3:
        return None
    p0 = f_nodes[0].co_3d
    p1 = f_nodes[1].co_3d
    t1 = p1 - p0
    if t1.length < 1e-8:
        return None
    t1.normalize()

    normal = Vector((0.0, 0.0, 0.0))
    for i in range(1, m - 1):
        normal += (f_nodes[i].co_3d - p0).cross(f_nodes[i + 1].co_3d - p0)
    if normal.length < 1e-8:
        return None
    normal.normalize()
    t2 = normal.cross(t1).normalized() * uv_sign

    center_3d = sum((n.co_3d for n in f_nodes), Vector((0.0, 0.0, 0.0))) / m
    coords_2d = []
    for n in f_nodes:
        rel = n.co_3d - center_3d
        coords_2d.append((rel.dot(t1), rel.dot(t2)))
    return coords_2d


def compute_axis_gradient_scale(comp_faces, coord_axis):
    """Tính mật độ (Metric UV / 3D length) dọc theo đúng 1 trục ('U' hoặc 'V')."""
    weighted_sum = 0.0
    area_sum = 0.0

    for _, f_nodes in comp_faces:
        coords_2d = compute_face_3d_basis(f_nodes, 1.0)
        if not coords_2d:
            continue
        m = len(f_nodes)
        x0, y0 = coords_2d[0]
        w0 = f_nodes[0].u if coord_axis == 'U' else f_nodes[0].v

        for k in range(1, m - 1):
            x1, y1 = coords_2d[k]
            x2, y2 = coords_2d[k + 1]
            dx1, dy1 = x1 - x0, y1 - y0
            dx2, dy2 = x2 - x0, y2 - y0
            det = dx1 * dy2 - dy1 * dx2
            area2 = abs(det)
            if area2 < 1e-10:
                continue

            w1 = f_nodes[k].u if coord_axis == 'U' else f_nodes[k].v
            w2 = f_nodes[k + 1].u if coord_axis == 'U' else f_nodes[k + 1].v
            dw1, dw2 = w1 - w0, w2 - w0

            gx = (dw1 * dy2 - dw2 * dy1) / det
            gy = (dx1 * dw2 - dx2 * dw1) / det
            grad_norm = math.hypot(gx, gy)

            if grad_norm > 1e-7:
                weighted_sum += area2 * grad_norm
                area_sum += area2

    if area_sum > 1e-9 and weighted_sum > 1e-9:
        return weighted_sum / area_sum
    return None


def compute_island_scale(all_nodes, edges):
    """Tính tỉ lệ quy đổi bằng MEDIAN thay vì mean — chống lệnh khi mật độ cạnh không đều."""
    ratios = []
    for ia, ib in edges:
        na, nb = all_nodes[ia], all_nodes[ib]
        l_3d = (nb.co_3d - na.co_3d).length
        if l_3d > 1e-7:
            l_2d = math.hypot(nb.u - na.u, nb.v - na.v)
            ratios.append(l_2d / l_3d)

    if not ratios:
        return 1.0
    ratios.sort()
    n = len(ratios)
    if n % 2 == 1:
        return ratios[n // 2]
    return (ratios[n // 2 - 1] + ratios[n // 2]) * 0.5


def compute_target_scale_1d(all_nodes, comp_faces, edges, axis, match_locked_axis=True):
    """Tính tỉ lệ đích khi Unfold 1 chiều."""
    if match_locked_axis and comp_faces:
        locked_axis = 'V' if axis == 'U' else 'U'
        locked_scale = compute_axis_gradient_scale(comp_faces, locked_axis)
        if locked_scale is not None and locked_scale > 1e-6:
            return locked_scale

        sum_2d, sum_3d = 0.0, 0.0
        for ia, ib in edges:
            na, nb = all_nodes[ia], all_nodes[ib]
            du = abs(nb.u - na.u)
            dv = abs(nb.v - na.v)
            l_3d = (nb.co_3d - na.co_3d).length
            if l_3d > 1e-7:
                if axis == 'U' and dv > du:
                    sum_2d += math.hypot(du, dv)
                    sum_3d += l_3d
                elif axis == 'V' and du > dv:
                    sum_2d += math.hypot(du, dv)
                    sum_3d += l_3d
        if sum_3d > 1e-8 and sum_2d > 1e-8:
            return sum_2d / sum_3d

    return compute_island_scale(all_nodes, edges)


# =====================================================================
# PHÁT HIỆN OVERLAP, TRUYỀN SONG SONG GÓC XOAY & RÀO CẢN CHỐNG ĐÈ MẶT
# =====================================================================

def segments_intersect_2d(ax, ay, bx, by, cx, cy, dx, dy):
    """Kiểm tra 2 đoạn thẳng AB và CD có cắt nhau thực sự trong mặt phẳng UV hay không."""
    def ccw(px, py, qx, qy, rx, ry):
        return (qy - py) * (rx - px) - (qx - px) * (ry - py)

    d1 = ccw(cx, cy, dx, dy, ax, ay)
    d2 = ccw(cx, cy, dx, dy, bx, by)
    d3 = ccw(ax, ay, bx, by, cx, cy)
    d4 = ccw(ax, ay, bx, by, dx, dy)

    if ((d1 > 1e-9 and d2 < -1e-9) or (d1 < -1e-9 and d2 > 1e-9)) and \
       ((d3 > 1e-9 and d4 < -1e-9) or (d3 < -1e-9 and d4 > 1e-9)):
        return True
    return False


def point_in_poly_2d(px, py, f_nodes):
    """Kiểm tra điểm (px, py) có nằm trong đa giác f_nodes hay không."""
    inside = False
    m = len(f_nodes)
    j = m - 1
    for i in range(m):
        xi, yi = f_nodes[i].u, f_nodes[i].v
        xj, yj = f_nodes[j].u, f_nodes[j].v
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def faces_overlap_2d(nodes_a, nodes_b):
    """Kiểm tra 2 mặt không kề nhau có đè lên nhau trong không gian UV hay không."""
    ma, mb = len(nodes_a), len(nodes_b)
    for i in range(ma):
        a1 = nodes_a[i]
        a2 = nodes_a[(i + 1) % ma]
        for j in range(mb):
            b1 = nodes_b[j]
            b2 = nodes_b[(j + 1) % mb]
            if segments_intersect_2d(a1.u, a1.v, a2.u, a2.v, b1.u, b1.v, b2.u, b2.v):
                return True

    ca_u = sum(n.u for n in nodes_a) / ma
    ca_v = sum(n.v for n in nodes_a) / ma
    if point_in_poly_2d(ca_u, ca_v, nodes_b):
        return True

    cb_u = sum(n.u for n in nodes_b) / mb
    cb_v = sum(n.v for n in nodes_b) / mb
    if point_in_poly_2d(cb_u, cb_v, nodes_a):
        return True

    return False


def build_face_transport_graph(comp_faces, local_coords_list):
    """Xây dựng đồ thị liên thông giữa các mặt kèm toán tử truyền song song (Parallel Transport)."""
    num_faces = len(comp_faces)
    face_nbrs = [[] for _ in range(num_faces)]
    edge_to_faces = {}

    for p_idx, (_, f_nodes) in enumerate(comp_faces):
        m = len(f_nodes)
        for i in range(m):
            j = (i + 1) % m
            na = f_nodes[i].index
            nb = f_nodes[j].index
            if na == nb:
                continue
            key = (min(na, nb), max(na, nb))
            edge_to_faces.setdefault(key, []).append((p_idx, i, j, na, nb))

    for key, items in edge_to_faces.items():
        if len(items) < 2:
            continue
        for idx1 in range(len(items)):
            p, ip, jp, na_p, nb_p = items[idx1]
            coords_p = local_coords_list[p]
            if not coords_p:
                continue

            for idx2 in range(idx1 + 1, len(items)):
                q, iq, jq, na_q, nb_q = items[idx2]
                coords_q = local_coords_list[q]
                if not coords_q:
                    continue

                if na_p == key[0]:
                    epx = coords_p[jp][0] - coords_p[ip][0]
                    epy = coords_p[jp][1] - coords_p[ip][1]
                else:
                    epx = coords_p[ip][0] - coords_p[jp][0]
                    epy = coords_p[ip][1] - coords_p[jp][1]

                if na_q == key[0]:
                    eqx = coords_q[jq][0] - coords_q[iq][0]
                    eqy = coords_q[jq][1] - coords_q[iq][1]
                else:
                    eqx = coords_q[iq][0] - coords_q[jq][0]
                    eqy = coords_q[iq][1] - coords_q[jq][1]

                len_p = math.hypot(epx, epy)
                len_q = math.hypot(eqx, eqy)
                denom = len_p * len_q
                if denom < 1e-12:
                    continue

                t_cos = (eqx * epx + eqy * epy) / denom
                t_sin = (eqy * epx - eqx * epy) / denom

                face_nbrs[p].append((q, t_cos, t_sin, key))
                face_nbrs[q].append((p, t_cos, -t_sin, key))

    return face_nbrs, edge_to_faces


def detect_overlap_and_fold_faces(comp_faces, scale, dominant_sign, face_nbrs, edge_to_faces):
    """Quét toàn bộ đảo UV để tìm các mặt và đường cạnh bị Overlap / Lật / Xoắn ở các đoạn uốn lượn."""
    num_faces = len(comp_faces)
    bad_faces = set()
    hinge_edges = set()

    bboxes = []
    node_sets = []
    sum_span = 0.0

    for p_idx, (_, f_nodes) in enumerate(comp_faces):
        m = len(f_nodes)
        us = [n.u for n in f_nodes]
        vs = [n.v for n in f_nodes]
        min_u, max_u = min(us), max(us)
        min_v, max_v = min(vs), max(vs)
        bboxes.append((min_u, max_u, min_v, max_v))
        node_sets.append({n.index for n in f_nodes})
        sum_span += (max_u - min_u) + (max_v - min_v)

        area3d_2 = compute_face_3d_area2(f_nodes)
        ideal_uv_area2 = max(1e-10, area3d_2 * (scale ** 2))
        uv_area2 = compute_face_uv_area2(f_nodes)

        if uv_area2 * dominant_sign <= 0.05 * ideal_uv_area2:
            bad_faces.add(p_idx)
            continue

        if m >= 4:
            for i in range(m):
                na = f_nodes[(i - 1) % m]
                nb = f_nodes[i]
                nc = f_nodes[(i + 1) % m]
                tri_area2 = (na.u * (nb.v - nc.v) + nb.u * (nc.v - na.v) + nc.u * (na.v - nb.v))
                if tri_area2 * dominant_sign <= 0.02 * (ideal_uv_area2 / m):
                    bad_faces.add(p_idx)
                    break

    for key, items in edge_to_faces.items():
        if len(items) != 2:
            continue
        p, ip, jp, na_p, _ = items[0]
        q, iq, jq, _, _ = items[1]
        nodes_p = comp_faces[p][1]
        nodes_q = comp_faces[q][1]

        na = nodes_p[ip]
        nb = nodes_p[jp]
        du = nb.u - na.u
        dv = nb.v - na.v
        if du * du + dv * dv < 1e-12:
            bad_faces.add(p)
            bad_faces.add(q)
            hinge_edges.add(key)
            continue

        cp_u = sum(n.u for n in nodes_p) / len(nodes_p)
        cp_v = sum(n.v for n in nodes_p) / len(nodes_p)
        cq_u = sum(n.u for n in nodes_q) / len(nodes_q)
        cq_v = sum(n.v for n in nodes_q) / len(nodes_q)

        side_p = du * (cp_v - na.v) - dv * (cp_u - na.u)
        side_q = du * (cq_v - na.v) - dv * (cq_u - na.u)

        if side_p * side_q > 0.0:
            bad_faces.add(p)
            bad_faces.add(q)
            hinge_edges.add(key)

    if num_faces >= 3:
        cell_size = max(1e-4, (sum_span / (2.0 * num_faces)) * 2.0)
        grid = {}
        candidate_pairs = set()

        for p_idx, (min_u, max_u, min_v, max_v) in enumerate(bboxes):
            gx0, gx1 = int(math.floor(min_u / cell_size)), int(math.floor(max_u / cell_size))
            gy0, gy1 = int(math.floor(min_v / cell_size)), int(math.floor(max_v / cell_size))
            if (gx1 - gx0) > 12:
                gx1 = gx0 + 12
            if (gy1 - gy0) > 12:
                gy1 = gy0 + 12

            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    cell = grid.setdefault((gx, gy), [])
                    for other_idx in cell:
                        pair = (other_idx, p_idx) if other_idx < p_idx else (p_idx, other_idx)
                        candidate_pairs.add(pair)
                    cell.append(p_idx)

        overlapping_pairs = []
        for p, q in candidate_pairs:
            if not node_sets[p].isdisjoint(node_sets[q]):
                continue
            b_p, b_q = bboxes[p], bboxes[q]
            if b_p[1] < b_q[0] or b_q[1] < b_p[0] or b_p[3] < b_q[2] or b_q[3] < b_p[2]:
                continue
            if faces_overlap_2d(comp_faces[p][1], comp_faces[q][1]):
                overlapping_pairs.append((p, q))

        for p, q in overlapping_pairs:
            bad_faces.add(p)
            bad_faces.add(q)
            parent_map = {p: None}
            bfs_q = deque([p])
            found = False
            while bfs_q and len(parent_map) < 60:
                curr = bfs_q.popleft()
                if curr == q:
                    found = True
                    break
                for nbr, _, _, edge_key in face_nbrs[curr]:
                    if nbr not in parent_map:
                        parent_map[nbr] = (curr, edge_key)
                        bfs_q.append(nbr)
            if found:
                path_faces = []
                path_edges = []
                step_curr = q
                while parent_map[step_curr] is not None:
                    prev_f, e_key = parent_map[step_curr]
                    path_faces.append(step_curr)
                    path_edges.append(e_key)
                    step_curr = prev_f
                path_faces.append(p)
                mid = len(path_faces) // 2
                bad_faces.add(path_faces[mid])
                if path_edges:
                    hinge_edges.add(path_edges[len(path_edges) // 2])

    return bad_faces, hinge_edges


def compute_smoothed_face_rotations(comp_faces, local_coords_list, face_nbrs, dominant_sign, bad_faces=None, smooth_iters=4):
    """Tính và làm mượt trường góc xoay (cos_t, sin_t) cho từng mặt trong ARAP."""
    num_faces = len(comp_faces)
    rots = [(1.0, 0.0)] * num_faces
    confs = [1.0] * num_faces

    for p_idx, (_, f_nodes) in enumerate(comp_faces):
        local_coords = local_coords_list[p_idx]
        if not local_coords:
            confs[p_idx] = 0.0
            continue

        m = len(f_nodes)
        ubar = sum(n.u for n in f_nodes) / m
        vbar = sum(n.v for n in f_nodes) / m

        A = 0.0
        B = 0.0
        for i in range(m):
            lx, ly = local_coords[i]
            wu = f_nodes[i].u - ubar
            wv = f_nodes[i].v - vbar
            A += lx * wu + ly * wv
            B += lx * wv - ly * wu

        norm = math.hypot(A, B)
        uv_area2 = compute_face_uv_area2(f_nodes)
        is_bad = (bad_faces and p_idx in bad_faces) or (uv_area2 * dominant_sign <= 1e-9) or (norm < 1e-8)

        if norm > 1e-8:
            rots[p_idx] = (A / norm, B / norm)
        confs[p_idx] = 0.02 if is_bad else 1.0

    healthy_seeds = [i for i, c in enumerate(confs) if c > 0.5]
    if healthy_seeds and len(healthy_seeds) < num_faces:
        visited = set(healthy_seeds)
        queue = deque(healthy_seeds)
        while queue:
            curr = queue.popleft()
            cq, sq = rots[curr]
            for nbr, t_cos, t_sin, _ in face_nbrs[curr]:
                if nbr not in visited:
                    visited.add(nbr)
                    c_trans = cq * t_cos + sq * t_sin
                    s_trans = sq * t_cos - cq * t_sin
                    nrm = math.hypot(c_trans, s_trans)
                    if nrm > 1e-8:
                        rots[nbr] = (c_trans / nrm, s_trans / nrm)
                    confs[nbr] = 0.35
                    queue.append(nbr)

    for _ in range(smooth_iters):
        new_rots = list(rots)
        for p_idx in range(num_faces):
            nbrs = face_nbrs[p_idx]
            if not nbrs:
                continue
            w_self = 1.5 * confs[p_idx]
            sum_c = w_self * rots[p_idx][0]
            sum_s = w_self * rots[p_idx][1]

            for q_idx, t_cos, t_sin, _ in nbrs:
                cq, sq = rots[q_idx]
                c_q2p = cq * t_cos - sq * t_sin
                s_q2p = sq * t_cos + cq * t_sin
                wq = confs[q_idx]
                sum_c += wq * c_q2p
                sum_s += wq * s_q2p

            nrm = math.hypot(sum_c, sum_s)
            if nrm > 1e-8:
                new_rots[p_idx] = (sum_c / nrm, sum_s / nrm)
        rots = new_rots

    return rots


def enforce_non_overlapping_1d(comp_faces, axis, dominant_sign, scale):
    """Rào cản diện tích tuyến tính chống đè mặt ở góc cua trong."""
    scale2 = scale * scale
    for _, f_nodes in comp_faces:
        m = len(f_nodes)
        if m < 3:
            continue

        if m == 3:
            tris = ((f_nodes[0], f_nodes[1], f_nodes[2]),)
        elif m == 4:
            tris = (
                (f_nodes[0], f_nodes[1], f_nodes[2]),
                (f_nodes[1], f_nodes[2], f_nodes[3]),
                (f_nodes[2], f_nodes[3], f_nodes[0]),
                (f_nodes[3], f_nodes[0], f_nodes[1]),
            )
        else:
            tris = [
                (f_nodes[(i - 1) % m], f_nodes[i], f_nodes[(i + 1) % m])
                for i in range(m)
            ]

        for na, nb, nc in tris:
            if not (na.movable or nb.movable or nc.movable):
                continue

            area3d_2 = ((nb.co_3d - na.co_3d).cross(nc.co_3d - na.co_3d)).length
            ideal_2a = area3d_2 * scale2
            if ideal_2a < 1e-12:
                continue

            tau = 0.22 * ideal_2a
            cur_2a = dominant_sign * (
                na.u * (nb.v - nc.v) +
                nb.u * (nc.v - na.v) +
                nc.u * (na.v - nb.v)
            )

            if cur_2a < tau:
                max_step = 1.5 * math.sqrt(ideal_2a)
                if axis == 'U':
                    ga = dominant_sign * (nb.v - nc.v) if na.movable else 0.0
                    gb = dominant_sign * (nc.v - na.v) if nb.movable else 0.0
                    gc = dominant_sign * (na.v - nb.v) if nc.movable else 0.0
                    denom = ga * ga + gb * gb + gc * gc
                    if denom > 1e-11:
                        delta = (tau - cur_2a) / denom
                        if na.movable:
                            na.u += max(-max_step, min(max_step, delta * ga))
                        if nb.movable:
                            nb.u += max(-max_step, min(max_step, delta * gb))
                        if nc.movable:
                            nc.u += max(-max_step, min(max_step, delta * gc))
                else:
                    ga = dominant_sign * (nc.u - nb.u) if na.movable else 0.0
                    gb = dominant_sign * (na.u - nc.u) if nb.movable else 0.0
                    gc = dominant_sign * (nb.u - na.u) if nc.movable else 0.0
                    denom = ga * ga + gb * gb + gc * gc
                    if denom > 1e-11:
                        delta = (tau - cur_2a) / denom
                        if na.movable:
                            na.v += max(-max_step, min(max_step, delta * ga))
                        if nb.movable:
                            nb.v += max(-max_step, min(max_step, delta * gb))
                        if nc.movable:
                            nc.v += max(-max_step, min(max_step, delta * gc))


# =====================================================================
# HÀM RELAX UV (LAPLACIAN) & CLAMP CẠNH — GIỐNG MAYA
# =====================================================================

def relax_uv_laplacian(comp_nodes, comp_faces, iterations=6, factor=0.5, pinned=()):
    """Laplacian relax thuần trên không gian UV, giữ pin. Giống 'Relax' của Maya."""
    if not comp_nodes or iterations <= 0:
        return
    pinned = set(pinned)

    adj = {n.index: set() for n in comp_nodes}
    for _, f_nodes in comp_faces:
        m = len(f_nodes)
        for i in range(m):
            a = f_nodes[i].index
            b = f_nodes[(i + 1) % m].index
            if a != b:
                adj[a].add(b)
                adj[b].add(a)

    idx_to_node = {n.index: n for n in comp_nodes}

    for _ in range(iterations):
        new_uv = {}
        for n in comp_nodes:
            if not n.movable or n.index in pinned:
                continue
            nbrs = adj[n.index]
            if not nbrs:
                continue
            su = sv = 0.0
            count = 0
            for nb_idx in nbrs:
                nb = idx_to_node.get(nb_idx)
                if nb is not None:
                    su += nb.u
                    sv += nb.v
                    count += 1
            if count == 0:
                continue
            cu = su / count
            cv = sv / count
            new_uv[n.index] = (n.u + (cu - n.u) * factor, n.v + (cv - n.v) * factor)

        for n_idx, (nu, nv) in new_uv.items():
            n = idx_to_node[n_idx]
            n.u = nu
            n.v = nv


def clamp_edges_uv_length(all_nodes, comp_nodes, edges, scale, max_ratio=1.35, min_ratio=0.4):
    """Giới hạn độ dài cạnh UV theo cạnh 3D*scale để tránh 1 cạnh dài bất thường gây overlap."""
    if not edges or scale < 1e-8:
        return
    for _ in range(3):
        changed = False
        for ia, ib in edges:
            na, nb = all_nodes[ia], all_nodes[ib]
            if not (na.movable or nb.movable):
                continue
            l3d = (nb.co_3d - na.co_3d).length
            if l3d < 1e-8:
                continue
            target = l3d * scale
            du = nb.u - na.u
            dv = nb.v - na.v
            luv = math.hypot(du, dv)
            if luv < 1e-9 or target < 1e-9:
                continue
            allowed_max = target * max_ratio
            allowed_min = target * min_ratio
            if luv > allowed_max:
                k = allowed_max / luv
                mu = du * (1 - k) * 0.5
                mv = dv * (1 - k) * 0.5
                if na.movable and nb.movable:
                    na.u += mu; na.v += mv
                    nb.u -= mu; nb.v -= mv
                elif na.movable:
                    na.u += du * (1 - k); na.v += dv * (1 - k)
                elif nb.movable:
                    nb.u += du * (1 - k); nb.v += dv * (1 - k)
                changed = True
            elif luv < allowed_min:
                k = allowed_min / max(1e-9, luv)
                mu = du * (k - 1) * 0.5
                mv = dv * (k - 1) * 0.5
                if na.movable and nb.movable:
                    na.u -= mu; na.v -= mv
                    nb.u += mu; nb.v += mv
                elif na.movable:
                    na.u -= du * (k - 1); na.v -= dv * (k - 1)
                elif nb.movable:
                    nb.u -= du * (k - 1); nb.v -= dv * (k - 1)
                changed = True
        if not changed:
            break


# =====================================================================
# THUẬT TOÁN 1: UNFOLD ALONG U / V & CƠ CHẾ TÁCH - GIẢI - NỐI (SPLIT & STITCH)
# =====================================================================

def solve_island_1d(
    all_nodes, comp_nodes, comp_faces, edges,
    axis, solver_mode, iterations,
    u_groups=None, v_groups=None,
    match_locked_axis=True, fixed_scale=None,
    dominant_sign=None, bad_faces=None, enforce_barrier=True
):
    """Giải bài toán Unfold 1D dọc theo trục U hoặc V trong không gian Metric UV."""
    if len(comp_nodes) < 2 or not edges:
        return

    scale = fixed_scale if (fixed_scale is not None and fixed_scale > 1e-7) else compute_target_scale_1d(
        all_nodes, comp_faces, edges, axis, match_locked_axis=match_locked_axis
    )

    if dominant_sign is None:
        dominant_sign = compute_island_dominant_uv_sign(comp_faces) if comp_faces else 1.0

    pinned_nodes = [n for n in comp_nodes if not n.movable]
    has_anchor = len(pinned_nodes) > 0

    orig_center_u = sum(n.u for n in comp_nodes) / len(comp_nodes)
    orig_center_v = sum(n.v for n in comp_nodes) / len(comp_nodes)

    effective_mode = solver_mode if comp_faces else 'STRIP'

    u_vals = [n.u for n in comp_nodes]
    v_vals = [n.v for n in comp_nodes]
    span_u = max(u_vals) - min(u_vals)
    span_v = max(v_vals) - min(v_vals)

    if axis == 'U' and span_u < 1e-5 and span_v > 1e-5:
        grad_v = Vector((0.0, 0.0, 0.0))
        for ia, ib in edges:
            na, nb = all_nodes[ia], all_nodes[ib]
            grad_v += (nb.v - na.v) * (nb.co_3d - na.co_3d)
        avg_norm = compute_island_normal_3d(comp_faces)
        tangent_u = grad_v.cross(avg_norm)
        if tangent_u.length > 1e-7:
            tangent_u.normalize()
            for n in comp_nodes:
                if n.movable:
                    n.u = orig_center_u + scale * n.co_3d.dot(tangent_u)

    elif axis == 'V' and span_v < 1e-5 and span_u > 1e-5:
        grad_u = Vector((0.0, 0.0, 0.0))
        for ia, ib in edges:
            na, nb = all_nodes[ia], all_nodes[ib]
            grad_u += (nb.u - na.u) * (nb.co_3d - na.co_3d)
        avg_norm = compute_island_normal_3d(comp_faces)
        tangent_v = avg_norm.cross(grad_u)
        if tangent_v.length > 1e-7:
            tangent_v.normalize()
            for n in comp_nodes:
                if n.movable:
                    n.v = orig_center_v + scale * n.co_3d.dot(tangent_v)

    if comp_faces:
        cur_axis_scale = compute_axis_gradient_scale(comp_faces, axis)
        if cur_axis_scale is not None and cur_axis_scale > 1e-6:
            ratio = max(0.05, min(25.0, scale / cur_axis_scale))
            if abs(ratio - 1.0) > 1e-3:
                if not has_anchor:
                    if axis == 'U':
                        for n in comp_nodes:
                            n.u = orig_center_u + (n.u - orig_center_u) * ratio
                    else:
                        for n in comp_nodes:
                            n.v = orig_center_v + (n.v - orig_center_v) * ratio
                else:
                    if axis == 'U':
                        p_u = [p.u for p in pinned_nodes]
                        if max(p_u) - min(p_u) < 1e-3:
                            anchor_u = sum(p_u) / len(p_u)
                            for n in comp_nodes:
                                if n.movable:
                                    n.u = anchor_u + (n.u - anchor_u) * ratio
                    else:
                        p_v = [p.v for p in pinned_nodes]
                        if max(p_v) - min(p_v) < 1e-3:
                            anchor_v = sum(p_v) / len(p_v)
                            for n in comp_nodes:
                                if n.movable:
                                    n.v = anchor_v + (n.v - anchor_v) * ratio

    local_coords_list = []
    for _, f_nodes in comp_faces:
        coords_2d = compute_face_3d_basis(f_nodes, dominant_sign)
        if coords_2d:
            local_coords_list.append([(x * scale, y * scale) for x, y in coords_2d])
        else:
            local_coords_list.append(None)

    face_nbrs, _ = build_face_transport_graph(comp_faces, local_coords_list) if comp_faces else ([], {})

    edge_targets_len = [
        (all_nodes[ia], all_nodes[ib], (all_nodes[ib].co_3d - all_nodes[ia].co_3d).length * scale)
        for ia, ib in edges
    ]

    use_sor = (u_groups is None and v_groups is None)
    omega = 1.15 if use_sor else 1.0

    for _ in range(iterations):
        constraints = {n.index: [] for n in comp_nodes if n.movable}

        if effective_mode == 'ARAP' and comp_faces:
            smoothed_rots = compute_smoothed_face_rotations(
                comp_faces, local_coords_list, face_nbrs, dominant_sign, bad_faces=bad_faces, smooth_iters=3
            )

            for p_idx, (_, f_nodes) in enumerate(comp_faces):
                local_coords = local_coords_list[p_idx]
                if not local_coords:
                    continue
                cos_t, sin_t = smoothed_rots[p_idx]
                m = len(f_nodes)

                rot_coords = [
                    (cos_t * lx - sin_t * ly, sin_t * lx + cos_t * ly)
                    for lx, ly in local_coords
                ]

                steps = (1, 2) if m >= 4 else (1,)
                for step in steps:
                    w = 1.0 if step == 1 else 0.45
                    for i in range(m):
                        j = (i + step) % m
                        na, nb = f_nodes[i], f_nodes[j]
                        if na.index == nb.index:
                            continue
                        diff_ab = (rot_coords[j][0] - rot_coords[i][0]) if axis == 'U' else (rot_coords[j][1] - rot_coords[i][1])
                        if na.movable:
                            constraints[na.index].append((nb, -diff_ab, w))
                        if nb.movable:
                            constraints[nb.index].append((na, diff_ab, w))
        else:
            for na, nb, d_target in edge_targets_len:
                du = nb.u - na.u
                dv = nb.v - na.v
                cur_len = math.hypot(du, dv)

                if axis == 'U':
                    rem_sq = d_target * d_target - dv * dv
                    mag_u = math.sqrt(rem_sq) if rem_sq > 0.0 else (d_target * abs(du) / max(1e-8, cur_len))
                    sign_u = 1.0 if du >= 0.0 else -1.0
                    diff_ab = sign_u * mag_u if cur_len > 1e-8 else 0.0
                else:
                    rem_sq = d_target * d_target - du * du
                    mag_v = math.sqrt(rem_sq) if rem_sq > 0.0 else (d_target * abs(dv) / max(1e-8, cur_len))
                    sign_v = 1.0 if dv >= 0.0 else -1.0
                    diff_ab = sign_v * mag_v if cur_len > 1e-8 else 0.0

                if na.movable:
                    constraints[na.index].append((nb, -diff_ab, 1.0))
                if nb.movable:
                    constraints[nb.index].append((na, diff_ab, 1.0))

        for _ in range(4):
            for n in comp_nodes:
                if not n.movable:
                    continue
                n_cons = constraints.get(n.index)
                if not n_cons:
                    continue

                num = 0.0
                den = 0.0
                if axis == 'U':
                    for nb, delta, w in n_cons:
                        num += w * (nb.u + delta)
                        den += w
                    if den > 1e-8:
                        target_val = num / den
                        n.u = n.u + omega * (target_val - n.u)
                else:
                    for nb, delta, w in n_cons:
                        num += w * (nb.v + delta)
                        den += w
                    if den > 1e-8:
                        target_val = num / den
                        n.v = n.v + omega * (target_val - n.v)

            if axis == 'U' and u_groups:
                for grp in u_groups:
                    if len(grp) < 2:
                        continue
                    pinned_in_grp = [all_nodes[idx] for idx in grp if not all_nodes[idx].movable]
                    target_u = (sum(p.u for p in pinned_in_grp) / len(pinned_in_grp)) if pinned_in_grp else (sum(all_nodes[idx].u for idx in grp) / len(grp))
                    for idx in grp:
                        if all_nodes[idx].movable:
                            all_nodes[idx].u = target_u

            elif axis == 'V' and v_groups:
                for grp in v_groups:
                    if len(grp) < 2:
                        continue
                    pinned_in_grp = [all_nodes[idx] for idx in grp if not all_nodes[idx].movable]
                    target_v = (sum(p.v for p in pinned_in_grp) / len(pinned_in_grp)) if pinned_in_grp else (sum(all_nodes[idx].v for idx in grp) / len(grp))
                    for idx in grp:
                        if all_nodes[idx].movable:
                            all_nodes[idx].v = target_v

            if enforce_barrier and comp_faces and u_groups is None and v_groups is None:
                enforce_non_overlapping_1d(comp_faces, axis, dominant_sign, scale)

        if not has_anchor:
            if axis == 'U':
                cur_center = sum(n.u for n in comp_nodes) / len(comp_nodes)
                shift = orig_center_u - cur_center
                for n in comp_nodes:
                    n.u += shift
            else:
                cur_center = sum(n.v for n in comp_nodes) / len(comp_nodes)
                shift = orig_center_v - cur_center
                for n in comp_nodes:
                    n.v += shift

    # === RELAX + CLAMP GIỐNG MAYA ===
    if comp_faces and len(comp_nodes) >= 3:
        pinned_idx = [n.index for n in comp_nodes if not n.movable]
        relax_uv_laplacian(comp_nodes, comp_faces, iterations=6, factor=0.35, pinned=pinned_idx)
        clamp_edges_uv_length(all_nodes, comp_nodes, edges, scale, max_ratio=1.35, min_ratio=0.4)
        relax_uv_laplacian(comp_nodes, comp_faces, iterations=3, factor=0.25, pinned=pinned_idx)


def unroll_subchunk_from_3d(
    sub_nodes, sub_faces, local_coords_sub, sub_face_nbrs,
    anchor_node_indices, seed_face_idx, seed_rot, axis
):
    """Trải phẳng (Geodesic 3D Unroll) một đoạn khúc cua bị rối/overlap."""
    num_sub_faces = len(sub_faces)
    if num_sub_faces == 0:
        return

    face_rots = [seed_rot] * num_sub_faces
    visited_f = {seed_face_idx}
    f_queue = deque([seed_face_idx])

    while f_queue:
        curr_f = f_queue.popleft()
        cq, sq = face_rots[curr_f]
        for nbr_f, t_cos, t_sin, _ in sub_face_nbrs[curr_f]:
            if nbr_f not in visited_f:
                visited_f.add(nbr_f)
                c_tr = cq * t_cos + sq * t_sin
                s_tr = sq * t_cos - cq * t_sin
                nrm = math.hypot(c_tr, s_tr)
                if nrm > 1e-8:
                    face_rots[nbr_f] = (c_tr / nrm, s_tr / nrm)
                f_queue.append(nbr_f)

    node_adj = {n.index: [] for n in sub_nodes}
    for f_idx, (_, f_nodes) in enumerate(sub_faces):
        l_coords = local_coords_sub[f_idx]
        if not l_coords:
            continue
        cos_t, sin_t = face_rots[f_idx]
        m = len(f_nodes)
        rot_c = [(cos_t * lx - sin_t * ly, sin_t * lx + cos_t * ly) for lx, ly in l_coords]

        for i in range(m):
            j = (i + 1) % m
            na, nb = f_nodes[i], f_nodes[j]
            du_ij = rot_c[j][0] - rot_c[i][0]
            dv_ij = rot_c[j][1] - rot_c[i][1]
            node_adj[na.index].append((nb.index, du_ij, dv_ij))
            node_adj[nb.index].append((na.index, -du_ij, -dv_ij))

    placed_nodes = set(anchor_node_indices)
    if not placed_nodes:
        placed_nodes.add(0)
    n_queue = deque(placed_nodes)

    while n_queue:
        curr_n = n_queue.popleft()
        base_node = sub_nodes[curr_n]
        for nxt_n, du_step, dv_step in node_adj[curr_n]:
            if nxt_n not in placed_nodes:
                placed_nodes.add(nxt_n)
                target_node = sub_nodes[nxt_n]
                if target_node.movable:
                    if axis in {'U', 'BOTH'}:
                        target_node.u = base_node.u + du_step
                    if axis in {'V', 'BOTH'}:
                        target_node.v = base_node.v + dv_step
                n_queue.append(nxt_n)


def solve_island_1d_split_stitch(
    all_nodes, comp_nodes, comp_faces, edges,
    axis, solver_mode, iterations,
    match_locked_axis=True
):
    """Quy trình Tách - Giải - Hàn nối (Split -> Solve -> Stitch) chống Overlap cho dây uốn lượn."""
    if len(comp_faces) < 2:
        solve_island_1d(
            all_nodes, comp_nodes, comp_faces, edges,
            axis=axis, solver_mode=solver_mode, iterations=iterations,
            match_locked_axis=match_locked_axis
        )
        return

    scale = compute_target_scale_1d(all_nodes, comp_faces, edges, axis, match_locked_axis=match_locked_axis)
    dominant_sign = compute_island_dominant_uv_sign(comp_faces)

    local_coords_list = []
    for _, f_nodes in comp_faces:
        coords_2d = compute_face_3d_basis(f_nodes, dominant_sign)
        local_coords_list.append([(x * scale, y * scale) for x, y in coords_2d] if coords_2d else None)

    # === SOLVE NHANH 1 PASS ĐỂ CÓ UV "THỬ" RỒI MỚI DETECT OVERLAP ===
    save_uv = {n.index: (n.u, n.v) for n in comp_nodes}

    solve_island_1d(
        all_nodes, comp_nodes, comp_faces, edges,
        axis=axis, solver_mode=solver_mode, iterations=max(10, iterations // 3),
        match_locked_axis=match_locked_axis, fixed_scale=scale,
        dominant_sign=dominant_sign, bad_faces=None, enforce_barrier=True
    )

    face_nbrs, edge_to_faces = build_face_transport_graph(comp_faces, local_coords_list)
    bad_faces, hinge_edges = detect_overlap_and_fold_faces(
        comp_faces, scale, dominant_sign, face_nbrs, edge_to_faces
    )

    if not bad_faces and not hinge_edges:
        for n in comp_nodes:
            n.u, n.v = save_uv[n.index]
        solve_island_1d(
            all_nodes, comp_nodes, comp_faces, edges,
            axis=axis, solver_mode=solver_mode, iterations=iterations,
            match_locked_axis=match_locked_axis, fixed_scale=scale,
            dominant_sign=dominant_sign, bad_faces=None, enforce_barrier=True
        )
        return

    for n in comp_nodes:
        n.u, n.v = save_uv[n.index]

    expanded_bad = set(bad_faces)
    for bf in list(bad_faces):
        for nbr, _, _, _ in face_nbrs[bf]:
            expanded_bad.add(nbr)

    num_faces = len(comp_faces)
    visited_faces = set()
    chunks = []

    for f_idx in range(num_faces):
        if f_idx in visited_faces:
            continue
        is_bad = (f_idx in expanded_bad)
        max_chunk_size = 10 if is_bad else num_faces

        comp_f = []
        queue = deque([f_idx])
        visited_faces.add(f_idx)

        while queue and len(comp_f) < max_chunk_size:
            curr = queue.popleft()
            comp_f.append(curr)
            for nbr, _, _, edge_key in face_nbrs[curr]:
                if nbr in visited_faces:
                    continue
                if edge_key in hinge_edges:
                    continue
                if (nbr in expanded_bad) != is_bad:
                    continue
                visited_faces.add(nbr)
                queue.append(nbr)

        chunks.append((comp_f, is_bad))

    if len(chunks) <= 1:
        solve_island_1d(
            all_nodes, comp_nodes, comp_faces, edges,
            axis=axis, solver_mode=solver_mode, iterations=iterations,
            match_locked_axis=match_locked_axis, fixed_scale=scale,
            dominant_sign=dominant_sign, bad_faces=bad_faces, enforce_barrier=True
        )
        return

    orig_center_u = sum(n.u for n in comp_nodes) / len(comp_nodes)
    orig_center_v = sum(n.v for n in comp_nodes) / len(comp_nodes)
    has_global_anchor = any(not n.movable for n in comp_nodes)

    root_c_idx = 0
    best_score = -1
    for c_idx, (f_list, is_bad) in enumerate(chunks):
        has_pin = any(not n.movable for fi in f_list for n in comp_faces[fi][1])
        score = (100000 if has_pin else 0) + (0 if is_bad else 5000) + len(f_list)
        if score > best_score:
            best_score = score
            root_c_idx = c_idx

    global_smoothed_rots = compute_smoothed_face_rotations(
        comp_faces, local_coords_list, face_nbrs, dominant_sign, bad_faces=bad_faces, smooth_iters=5
    )

    def run_isolated_chunk(c_idx, stitched_coords_map):
        f_list, is_bad = chunks[c_idx]
        orig_to_sub = {}
        sub_nodes = []
        sub_faces = []
        local_coords_sub = []

        for fi in f_list:
            f_bm, f_nodes = comp_faces[fi]
            s_f_nodes = []
            for n in f_nodes:
                s_idx = orig_to_sub.get(n.index)
                if s_idx is None:
                    s_idx = len(sub_nodes)
                    orig_to_sub[n.index] = s_idx
                    if n.index in stitched_coords_map:
                        su, sv = stitched_coords_map[n.index]
                    else:
                        su, sv = n.u, n.v
                    sn = UVNode(s_idx, n.vert, n.co_3d, su, sv)
                    sn.movable = n.movable
                    sn.selected = n.selected
                    sn.pinned = n.pinned
                    sub_nodes.append(sn)
                s_f_nodes.append(sub_nodes[s_idx])
            sub_faces.append((f_bm, s_f_nodes))
            local_coords_sub.append(local_coords_list[fi])

        sub_edge_set = set()
        for _, s_f_nodes in sub_faces:
            m = len(s_f_nodes)
            for i in range(m):
                ia = s_f_nodes[i].index
                ib = s_f_nodes[(i + 1) % m].index
                if ia != ib:
                    sub_edge_set.add((min(ia, ib), max(ia, ib)))
        sub_edges = list(sub_edge_set)

        seam_sub_indices = [
            orig_to_sub[orig_i] for orig_i in orig_to_sub
            if orig_i in stitched_coords_map
        ]

        if is_bad:
            sub_nbrs, _ = build_face_transport_graph(sub_faces, local_coords_sub)
            seed_rot = global_smoothed_rots[f_list[0]]
            unroll_subchunk_from_3d(
                sub_nodes, sub_faces, local_coords_sub, sub_nbrs,
                seam_sub_indices, 0, seed_rot, axis
            )
            saved_mov = [sn.movable for sn in sub_nodes]
            for s_i in seam_sub_indices:
                sub_nodes[s_i].movable = False

            solve_island_1d(
                sub_nodes, sub_nodes, sub_faces, sub_edges,
                axis=axis, solver_mode=solver_mode, iterations=max(15, iterations // 2),
                match_locked_axis=False, fixed_scale=scale,
                dominant_sign=dominant_sign, bad_faces=None, enforce_barrier=False
            )
            for s_i, mv in enumerate(saved_mov):
                sub_nodes[s_i].movable = mv
        else:
            solve_island_1d(
                sub_nodes, sub_nodes, sub_faces, sub_edges,
                axis=axis, solver_mode=solver_mode, iterations=max(15, iterations // 2),
                match_locked_axis=False, fixed_scale=scale,
                dominant_sign=dominant_sign, bad_faces=None, enforce_barrier=False
            )

            if seam_sub_indices:
                fi0 = f_list[0]
                target_cos, target_sin = global_smoothed_rots[fi0]
                l_c0 = local_coords_sub[0]
                s_fn0 = sub_faces[0][1]
                if l_c0 and len(s_fn0) >= 3:
                    pred_du = (target_cos * (l_c0[1][0] - l_c0[0][0]) - target_sin * (l_c0[1][1] - l_c0[0][1]))
                    pred_dv = (target_sin * (l_c0[1][0] - l_c0[0][0]) + target_cos * (l_c0[1][1] - l_c0[0][1]))
                    actual_du = s_fn0[1].u - s_fn0[0].u
                    actual_dv = s_fn0[1].v - s_fn0[0].v
                    if axis == 'U' and pred_du * actual_du < -1e-6:
                        seam_u = sum(sub_nodes[si].u for si in seam_sub_indices) / len(seam_sub_indices)
                        for sn in sub_nodes:
                            if sn.movable:
                                sn.u = 2.0 * seam_u - sn.u
                    elif axis == 'V' and pred_dv * actual_dv < -1e-6:
                        seam_v = sum(sub_nodes[si].v for si in seam_sub_indices) / len(seam_sub_indices)
                        for sn in sub_nodes:
                            if sn.movable:
                                sn.v = 2.0 * seam_v - sn.v

                if axis == 'U':
                    shift_u = sum(
                        stitched_coords_map[orig_i][0] - sub_nodes[sub_i].u
                        for orig_i, sub_i in orig_to_sub.items() if orig_i in stitched_coords_map
                    ) / len(seam_sub_indices)
                    for sn in sub_nodes:
                        if sn.movable:
                            sn.u += shift_u
                else:
                    shift_v = sum(
                        stitched_coords_map[orig_i][1] - sub_nodes[sub_i].v
                        for orig_i, sub_i in orig_to_sub.items() if orig_i in stitched_coords_map
                    ) / len(seam_sub_indices)
                    for sn in sub_nodes:
                        if sn.movable:
                            sn.v += shift_v

        return orig_to_sub, sub_nodes

    stitched_map = {}
    placed_chunks = set()

    node_to_chunks = {}
    for c_idx, (f_list, _) in enumerate(chunks):
        for fi in f_list:
            for n in comp_faces[fi][1]:
                node_to_chunks.setdefault(n.index, set()).add(c_idx)

    chunk_queue = deque([root_c_idx])
    placed_chunks.add(root_c_idx)

    while len(placed_chunks) <= len(chunks):
        while chunk_queue:
            curr_c = chunk_queue.popleft()
            current_stitched_uv = {
                k: (val[0] / val[2], val[1] / val[2])
                for k, val in stitched_map.items()
            }
            orig_to_sub, sub_nodes = run_isolated_chunk(curr_c, current_stitched_uv)

            for orig_i, sub_i in orig_to_sub.items():
                sn = sub_nodes[sub_i]
                entry = stitched_map.get(orig_i)
                if entry is None:
                    stitched_map[orig_i] = [sn.u, sn.v, 1]
                else:
                    entry[0] += sn.u
                    entry[1] += sn.v
                    entry[2] += 1

                for nbr_c in node_to_chunks.get(orig_i, ()):
                    if nbr_c not in placed_chunks:
                        placed_chunks.add(nbr_c)
                        chunk_queue.append(nbr_c)

        if len(placed_chunks) < len(chunks):
            for c_idx in range(len(chunks)):
                if c_idx not in placed_chunks:
                    placed_chunks.add(c_idx)
                    chunk_queue.append(c_idx)
                    break
        else:
            break

    for n in comp_nodes:
        if not n.movable:
            continue
        if n.index in stitched_map:
            su, sv, cnt = stitched_map[n.index]
            if axis == 'U':
                n.u = su / cnt
            else:
                n.v = sv / cnt

    post_iters = max(25, iterations)
    solve_island_1d(
        all_nodes, comp_nodes, comp_faces, edges,
        axis=axis, solver_mode=solver_mode, iterations=post_iters,
        match_locked_axis=False, fixed_scale=scale,
        dominant_sign=dominant_sign, bad_faces=bad_faces, enforce_barrier=True
    )

    # === VÒNG LẶP CONVERGENCE: CHẠY LẠI ĐẾN KHI HẾT OVERLAP ===
    for _conv_iter in range(3):
        fn, et = build_face_transport_graph(comp_faces, local_coords_list)
        bad, hinge = detect_overlap_and_fold_faces(comp_faces, scale, dominant_sign, fn, et)
        if not bad and not hinge:
            break
        solve_island_1d(
            all_nodes, comp_nodes, comp_faces, edges,
            axis=axis, solver_mode=solver_mode, iterations=max(20, iterations // 2),
            match_locked_axis=False, fixed_scale=scale,
            dominant_sign=dominant_sign, bad_faces=bad, enforce_barrier=True
        )

    if not has_global_anchor:
        if axis == 'U':
            cur_center = sum(n.u for n in comp_nodes) / len(comp_nodes)
            shift = orig_center_u - cur_center
            for n in comp_nodes:
                n.u += shift
        else:
            cur_center = sum(n.v for n in comp_nodes) / len(comp_nodes)
            shift = orig_center_v - cur_center
            for n in comp_nodes:
                n.v += shift


def solve_lscm_locked(bm, uv_layer, all_nodes, islands, axis, scale_u=1.0, scale_v=1.0):
    """Chạy Unwrap LSCM của Blender trong không gian Metric rồi khóa cứng trục còn lại."""
    orig_pins = {l: l[uv_layer].pin_uv for f in bm.faces for l in f.loops}
    movable_loops = {l for node in all_nodes if node.movable for l in node.loops}

    for node in all_nodes:
        for l in node.loops:
            l[uv_layer].uv.x = node.u
            l[uv_layer].uv.y = node.v

    for f in bm.faces:
        for l in f.loops:
            l[uv_layer].pin_uv = (l not in movable_loops)

    try:
        bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.0, correct_aspect=False)
    except Exception:
        pass

    for comp_nodes, _, _ in islands:
        has_anchor = any(not n.movable for n in comp_nodes)
        raw_uvs = [(n.loops[0][uv_layer].uv.x, n.loops[0][uv_layer].uv.y) for n in comp_nodes]

        if not has_anchor and len(comp_nodes) >= 2:
            m = len(comp_nodes)
            u0_bar = sum(n.u for n in comp_nodes) / m
            v0_bar = sum(n.v for n in comp_nodes) / m
            ur_bar = sum(p[0] for p in raw_uvs) / m
            vr_bar = sum(p[1] for p in raw_uvs) / m

            A, B, denom = 0.0, 0.0, 0.0
            for i, n in enumerate(comp_nodes):
                rx, ry = raw_uvs[i][0] - ur_bar, raw_uvs[i][1] - vr_bar
                ox, oy = n.u - u0_bar, n.v - v0_bar
                A += rx * ox + ry * oy
                B += rx * oy - ry * ox
                denom += rx * rx + ry * ry

            if denom > 1e-8 and math.hypot(A, B) > 1e-8:
                a_s, b_s = A / denom, B / denom
            else:
                a_s, b_s = 1.0, 0.0

            rot_u = [a_s * (p[0] - ur_bar) - b_s * (p[1] - vr_bar) for p in raw_uvs]
            rot_v = [b_s * (p[0] - ur_bar) + a_s * (p[1] - vr_bar) for p in raw_uvs]
            if axis == 'U':
                span_locked_orig = max(n.v for n in comp_nodes) - min(n.v for n in comp_nodes)
                span_locked_rot = max(rot_v) - min(rot_v)
            else:
                span_locked_orig = max(n.u for n in comp_nodes) - min(n.u for n in comp_nodes)
                span_locked_rot = max(rot_u) - min(rot_u)

            corr = (span_locked_orig / span_locked_rot) if (span_locked_rot > 1e-6 and span_locked_orig > 1e-6) else 1.0

            for i, n in enumerate(comp_nodes):
                if not n.movable:
                    continue
                if axis == 'U':
                    n.u = u0_bar + rot_u[i] * corr
                else:
                    n.v = v0_bar + rot_v[i] * corr
        else:
            for i, n in enumerate(comp_nodes):
                if not n.movable:
                    continue
                if axis == 'U':
                    n.u = raw_uvs[i][0]
                else:
                    n.v = raw_uvs[i][1]

    for l, pin_state in orig_pins.items():
        l[uv_layer].pin_uv = pin_state


# =====================================================================
# THUẬT TOÁN 2: STRAIGHTEN SHELL (XOAY THẲNG ĐẢO UV)
# =====================================================================

def compute_dominant_angle_mod90(edges_nodes):
    """Tính góc lệch chủ đạo [-45°, +45°] của tập hợp cạnh UV."""
    sum_cos4 = 0.0
    sum_sin4 = 0.0

    for na, nb in edges_nodes:
        du = nb.u - na.u
        dv = nb.v - na.v
        length = math.hypot(du, dv)
        if length > 1e-7:
            theta = math.atan2(dv, du)
            sum_cos4 += length * math.cos(4.0 * theta)
            sum_sin4 += length * math.sin(4.0 * theta)

    if math.hypot(sum_cos4, sum_sin4) < 1e-8:
        return 0.0

    return 0.25 * math.atan2(sum_sin4, sum_cos4)


def rotate_island_nodes(comp_nodes, angle_rad, pivot_u=None, pivot_v=None):
    """Xoay danh sách UVNode quanh tâm Pivot trong không gian Metric UV."""
    if not comp_nodes or abs(angle_rad) < 1e-7:
        return

    if pivot_u is None or pivot_v is None:
        pivot_u = sum(n.u for n in comp_nodes) / len(comp_nodes)
        pivot_v = sum(n.v for n in comp_nodes) / len(comp_nodes)

    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    for n in comp_nodes:
        if not n.movable:
            continue
        du = n.u - pivot_u
        dv = n.v - pivot_v
        n.u = pivot_u + (cos_a * du - sin_a * dv)
        n.v = pivot_v + (sin_a * du + cos_a * dv)


# =====================================================================
# THUẬT TOÁN 3: STRAIGHTEN UVs — ÉP THẲNG CẠNH THEO 1 TRỤC, GIỮ TRỤC CÒN LẠI
# =====================================================================

def build_edge_alignment_groups(all_nodes, comp_nodes, edges, axis, angle_tol_deg):
    """
    Gom các đỉnh thành từng nhóm (Group) dựa trên CHUỖI CẠNH có hướng gần với trục cần ép thẳng.

    - axis == 'U': các cạnh gần như chạy dọc trục V (tức |dv| >> |du|) — khi ép thẳng U,
      ta muốn các cạnh đó thành thẳng đứng (cùng U cho cả 2 đầu), nên gom các đỉnh nối với nhau
      bằng các cạnh "gần song song với V" thành 1 nhóm → nhóm = 1 cột U.
    - axis == 'V': ngược lại, các cạnh gần song song với U → gom thành 1 nhóm = 1 hàng V.

    Nhóm được xây bằng Union-Find, chỉ union các đỉnh nối với nhau bằng cạnh thuộc hướng đó.
    """
    tol = math.radians(angle_tol_deg)
    dsu = DisjointSet([n.index for n in comp_nodes])

    # Vector hướng "trục khóa" (perpendicular của trục cần ép):
    # Ép U thẳng → ta quan tâm cạnh gần song song với V.
    # Ép V thẳng → ta quan tâm cạnh gần song song với U.
    for ia, ib in edges:
        na, nb = all_nodes[ia], all_nodes[ib]
        du = nb.u - na.u
        dv = nb.v - na.v
        length = math.hypot(du, dv)
        if length < 1e-8:
            continue

        # angle_to_u = góc của cạnh so với trục U
        angle_to_u = abs(math.atan2(dv, du))
        if angle_to_u > math.pi * 0.5:
            angle_to_u = math.pi - angle_to_u  # fold về [0, pi/2]

        if axis == 'U':
            # Cần cạnh gần song song V → angle_to_u gần 90°
            if (math.pi * 0.5 - angle_to_u) <= tol:
                dsu.union(ia, ib)
        else:  # axis == 'V'
            # Cần cạnh gần song song U → angle_to_u gần 0°
            if angle_to_u <= tol:
                dsu.union(ia, ib)

    return dsu.groups()


def straighten_uvs_along_axis(all_nodes, comp_nodes, comp_faces, edges, axis, angle_tol_deg):
    """
    Ép thẳng UV theo 1 trục, GIỮ NGUYÊN vị trí trục còn lại của TỪNG ĐỈNH.

    - axis == 'U': các cạnh gần song song V sẽ bị ép thành thẳng đứng (cùng U).
      U của từng nhóm bị ghi đè bằng trung bình U của nhóm; V của TỪNG ĐỈNH được giữ nguyên.
    - axis == 'V': các cạnh gần song song U sẽ bị ép thành nằm ngang (cùng V).
      V của từng nhóm bị ghi đè bằng trung bình V của nhóm; U của TỪNG ĐỈNH được giữ nguyên.
    """
    groups = build_edge_alignment_groups(all_nodes, comp_nodes, edges, axis, angle_tol_deg)

    if axis == 'U':
        for grp in groups:
            if len(grp) < 2:
                continue
            movable_idx = [i for i in grp if all_nodes[i].movable]
            if not movable_idx:
                continue

            # Nếu có đỉnh không movable trong nhóm → lấy vị trí của nó làm mốc
            pinned_in_grp = [all_nodes[i] for i in grp if not all_nodes[i].movable]
            if pinned_in_grp:
                target_u = sum(p.u for p in pinned_in_grp) / len(pinned_in_grp)
            else:
                target_u = sum(all_nodes[i].u for i in grp) / len(grp)

            for i in movable_idx:
                all_nodes[i].u = target_u
    else:  # axis == 'V'
        for grp in groups:
            if len(grp) < 2:
                continue
            movable_idx = [i for i in grp if all_nodes[i].movable]
            if not movable_idx:
                continue

            pinned_in_grp = [all_nodes[i] for i in grp if not all_nodes[i].movable]
            if pinned_in_grp:
                target_v = sum(p.v for p in pinned_in_grp) / len(pinned_in_grp)
            else:
                target_v = sum(all_nodes[i].v for i in grp) / len(grp)

            for i in movable_idx:
                all_nodes[i].v = target_v


def apply_straighten_island(
    all_nodes, comp_nodes, comp_faces, edges,
    axis, method, angle_tol_deg, auto_unfold, iterations, active_face,
    match_locked_axis=True
):
    """
    Thực thi duỗi thẳng UV cho 1 Island.

    axis == 'U': ép thẳng các cạnh gần song song V (giữ nguyên V từng đỉnh).
    axis == 'V': ép thẳng các cạnh gần song song U (giữ nguyên U từng đỉnh).

    Sau khi ép thẳng, nếu auto_unfold bật thì gọi solve_island_1d trên trục TƯƠNG ỨNG
    để chia lại khoảng cách dọc theo trục còn lại (giữ vị trí đã ép thẳng).
    """
    if len(comp_nodes) < 2:
        return

    if axis in {'U', 'V'}:
        property_scale = compute_island_scale(all_nodes, edges)
        target_scale = compute_target_scale_1d(
            all_nodes, comp_faces, edges, axis, match_locked_axis=match_locked_axis
        ) if comp_faces else property_scale

        # Ép thẳng theo trục yêu cầu, giữ trục kia
        straighten_uvs_along_axis(all_nodes, comp_nodes, comp_faces, edges, axis, angle_tol_deg)

        # Nếu người dùng bật auto_unfold: chạy solve dọc theo trục còn lại
        # để các khoảng cách dọc theo trục còn lại (VD: ép U xong, giãn V) đều theo 3D.
        if auto_unfold and comp_faces:
            solve_island_1d(
                all_nodes, comp_nodes, comp_faces, edges,
                axis='V' if axis == 'U' else 'U',
                solver_mode='STRIP', iterations=iterations,
                match_locked_axis=False,
                fixed_scale=target_scale, enforce_barrier=False
            )

    else:  # axis == 'BOTH' — duỗi thẳng theo cả 2 trục như hành vi cũ (giữ thuật toán cũ)
        center_u = sum(n.u for n in comp_nodes) / len(comp_nodes)
        center_v = sum(n.v for n in comp_nodes) / len(comp_nodes)

        base_scale = compute_island_scale(all_nodes, edges)
        target_scale = base_scale

        avg_edge_uv = 0.05
        if edges:
            total_len = sum(
                (all_nodes[ib].co_3d - all_nodes[ia].co_3d).length * target_scale
                for ia, ib in edges
            )
            avg_edge_uv = max(1e-4, total_len / len(edges))

        u_groups, v_groups, node_grid = None, None, None

        if method == 'AUTO' and any(len(fn) == 4 for _, fn in comp_faces):
            dom_angle = compute_dominant_angle_mod90([(all_nodes[ia], all_nodes[ib]) for ia, ib in edges])
            rotate_island_nodes(comp_nodes, -dom_angle, center_u, center_v)

            u_groups, v_groups, node_grid = build_quad_strip_groups(
                all_nodes, comp_nodes, comp_faces, edges, active_face
            )

            if node_grid and len(node_grid) < len(comp_nodes):
                ang_u, ang_v = build_angle_based_groups(all_nodes, comp_nodes, edges, angle_tol_deg)
                u_groups, v_groups = ang_u, ang_v
                node_grid = None
        else:
            u_groups, v_groups = build_angle_based_groups(all_nodes, comp_nodes, edges, angle_tol_deg)

        if node_grid and len(node_grid) == len(comp_nodes):
            gx_mean = sum(g[0] for g in node_grid.values()) / len(node_grid)
            gy_mean = sum(g[1] for g in node_grid.values()) / len(node_grid)

            for n in comp_nodes:
                if not n.movable:
                    continue
                gx, gy = node_grid[n.index]
                if axis in {'U', 'BOTH'}:
                    n.u = center_u + (gx - gx_mean) * avg_edge_uv
                if axis in {'V', 'BOTH'}:
                    n.v = center_v + (gy - gy_mean) * avg_edge_uv

        if u_groups:
            for grp in u_groups:
                if len(grp) < 2:
                    continue
                pinned = [all_nodes[i] for i in grp if not all_nodes[i].movable]
                u_val = (sum(p.u for p in pinned) / len(pinned)) if pinned else (sum(all_nodes[i].u for i in grp) / len(grp))
                for i in grp:
                    if all_nodes[i].movable:
                        all_nodes[i].u = u_val

        if v_groups:
            for grp in v_groups:
                if len(grp) < 2:
                    continue
                pinned = [all_nodes[i] for i in grp if not all_nodes[i].movable]
                v_val = (sum(p.v for p in pinned) / len(pinned)) if pinned else (sum(all_nodes[i].v for i in grp) / len(grp))
                for i in grp:
                    if all_nodes[i].movable:
                        all_nodes[i].v = v_val

        if auto_unfold:
            solve_island_1d(
                all_nodes, comp_nodes, comp_faces, edges,
                axis='U', solver_mode='STRIP', iterations=iterations,
                u_groups=u_groups, v_groups=None,
                match_locked_axis=match_locked_axis,
                fixed_scale=target_scale, enforce_barrier=False
            )
            solve_island_1d(
                all_nodes, comp_nodes, comp_faces, edges,
                axis='V', solver_mode='STRIP', iterations=iterations,
                u_groups=None, v_groups=v_groups,
                match_locked_axis=match_locked_axis,
                fixed_scale=target_scale, enforce_barrier=False
            )


# =====================================================================
# CÁC HÀM GROUP CŨ (giữ lại cho BOTH mode trong straighten_island)
# =====================================================================

def build_quad_strip_groups(all_nodes, comp_nodes, comp_faces, edges, active_face):
    """Thuật toán duyệt lưới Quad theo Liên thông Topo 3D (Topological BFS)."""
    quads = [(f, f_nodes) for f, f_nodes in comp_faces if len(f_nodes) == 4]
    if not quads:
        return None, None, None

    dominant_sign = compute_island_dominant_uv_sign(comp_faces)

    seed_idx = 0
    cx = sum(n.u for n in comp_nodes) / len(comp_nodes)
    cy = sum(n.v for n in comp_nodes) / len(comp_nodes)
    best_dist = 1e30

    for idx, (f, f_nodes) in enumerate(quads):
        if active_face and f == active_face:
            seed_idx = idx
            break
        area2 = compute_face_uv_area2(f_nodes)
        penalty = 0.0 if (area2 * dominant_sign > 1e-9) else 1e12
        qcx = sum(n.u for n in f_nodes) * 0.25
        qcy = sum(n.v for n in f_nodes) * 0.25
        d = (qcx - cx) ** 2 + (qcy - cy) ** 2 + penalty
        if d < best_dist:
            best_dist = d
            seed_idx = idx

    edge_to_quads = {}
    for q_idx, (_, f_nodes) in enumerate(quads):
        for k in range(4):
            na = f_nodes[k].index
            nb = f_nodes[(k + 1) % 4].index
            key = (min(na, nb), max(na, nb))
            edge_to_quads.setdefault(key, []).append((q_idx, k))

    _, s_nodes = quads[seed_idx]
    du0 = s_nodes[1].u - s_nodes[0].u
    dv0 = s_nodes[1].v - s_nodes[0].v
    ang0 = math.atan2(dv0, du0)

    cardinal_steps = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    snap_idx = int(round(ang0 / (math.pi * 0.5))) % 4
    seed_step0 = cardinal_steps[snap_idx]

    seed_area2 = compute_face_uv_area2(s_nodes)
    ccw0 = (1 if seed_area2 >= 0.0 else -1) if abs(seed_area2) > 1e-9 else int(dominant_sign)

    def get_quad_steps(k_known, step_known, ccw):
        steps = [None] * 4
        steps[k_known] = step_known
        dx, dy = step_known
        for offset in range(1, 4):
            dx, dy = (-ccw * dy, ccw * dx)
            steps[(k_known + offset) % 4] = (dx, dy)
        return steps

    visited_quads = {seed_idx}
    quad_ccw = {seed_idx: ccw0}
    quad_edge_steps = {seed_idx: get_quad_steps(0, seed_step0, ccw0)}

    node_grid = {s_nodes[0].index: (0, 0)}
    queue = deque([seed_idx])

    dsu_u = DisjointSet([n.index for n in comp_nodes])
    dsu_v = DisjointSet([n.index for n in comp_nodes])

    while queue:
        q_idx = queue.popleft()
        _, f_nodes = quads[q_idx]
        steps = quad_edge_steps[q_idx]
        curr_ccw = quad_ccw[q_idx]

        anchor_k = None
        for k in range(4):
            if f_nodes[k].index in node_grid:
                anchor_k = k
                break
        if anchor_k is None:
            node_grid[f_nodes[0].index] = (0, 0)
            anchor_k = 0

        for offset in range(4):
            k = (anchor_k + offset) % 4
            na = f_nodes[k].index
            nb = f_nodes[(k + 1) % 4].index
            dx, dy = steps[k]

            if na in node_grid and nb not in node_grid:
                gx, gy = node_grid[na]
                node_grid[nb] = (gx + dx, gy + dy)

            if dx != 0 and dy == 0:
                dsu_v.union(na, nb)
            elif dx == 0 and dy != 0:
                dsu_u.union(na, nb)

        for k in range(4):
            na = f_nodes[k].index
            nb = f_nodes[(k + 1) % 4].index
            dx, dy = steps[k]
            key = (min(na, nb), max(na, nb))

            for nbr_q_idx, nbr_k in edge_to_quads.get(key, []):
                if nbr_q_idx in visited_quads:
                    continue
                _, nbr_nodes = quads[nbr_q_idx]
                nbr_na = nbr_nodes[nbr_k].index
                nbr_nb = nbr_nodes[(nbr_k + 1) % 4].index

                if nbr_na == nb and nbr_nb == na:
                    nbr_step = (-dx, -dy)
                    nbr_ccw = curr_ccw
                else:
                    nbr_step = (dx, dy)
                    nbr_ccw = -curr_ccw

                quad_ccw[nbr_q_idx] = nbr_ccw
                quad_edge_steps[nbr_q_idx] = get_quad_steps(nbr_k, nbr_step, nbr_ccw)
                visited_quads.add(nbr_q_idx)
                queue.append(nbr_q_idx)

    return dsu_u.groups(), dsu_v.groups(), node_grid


def build_angle_based_groups(all_nodes, comp_nodes, edges, angle_tol_deg):
    """Phân nhóm hàng/cột dựa trên góc nghiêng hiện tại của cạnh UV."""
    tol_rad = math.radians(angle_tol_deg)
    dsu_u = DisjointSet([n.index for n in comp_nodes])
    dsu_v = DisjointSet([n.index for n in comp_nodes])

    for ia, ib in edges:
        na, nb = all_nodes[ia], all_nodes[ib]
        du = abs(nb.u - na.u)
        dv = abs(nb.v - na.v)
        if du < 1e-8 and dv < 1e-8:
            continue

        angle_to_u = math.atan2(dv, du)
        angle_to_v = (math.pi * 0.5) - angle_to_u

        if angle_to_u <= tol_rad:
            dsu_v.union(ia, ib)
        elif angle_to_v <= tol_rad:
            dsu_u.union(ia, ib)

    return dsu_u.groups(), dsu_v.groups()


# =====================================================================
# OPERATORS (CÁC LỆNH THỰC THI TRONG BLENDER)
# =====================================================================

class UV_OT_unfold_along(bpy.types.Operator):
    """Unfold UV dọc theo trục U / V hỗ trợ Tách - Giải - Nối chống Overlap cho dây uốn lượn"""
    bl_idname = "uv.unfold_along"
    bl_label = "Unfold Along U/V"
    bl_options = {'REGISTER', 'UNDO'}

    axis: EnumProperty(
        name="Axis",
        description="Hướng trục muốn Unfold",
        items=[
            ('U', "Along U (Trục X - Ngang)", "Chỉ giãn UV theo chiều ngang U (X), giữ nguyên V (Y)"),
            ('V', "Along V (Trục Y - Dọc)", "Chỉ giãn UV theo chiều dọc V (Y), giữ nguyên U (X)"),
            ('BOTH', "Along U & V (Cả 2 trục)", "Giãn và gỡ overlap lần lượt theo cả U và V")
        ],
        default='U'
    )
    solver_mode: EnumProperty(
        name="Solver Mode",
        description="Thuật toán tính toán độ giãn UV",
        items=[
            ('ARAP', "Unfold (Tự nhiên)", "Chiếu mặt 3D xuống UV và giãn tự nhiên theo trục đã chọn"),
            ('STRIP', "Grid / Strip (Giữ thẳng hàng)", "Giữ nguyên các hàng/cột đã gióng thẳng, chia lại khoảng cách theo cạnh 3D"),
            ('LSCM', "Native Unwrap (Gỡ chồng chéo)", "Dùng bộ giải LSCM của Blender rồi khóa cứng trục còn lại")
        ],
        default='ARAP'
    )
    anti_overlap_split: BoolProperty(
        name="Tách & Nối chống Overlap (Khúc cua)",
        description="Tự động tách rời các đoạn khúc cua bị overlap/lật mặt, gỡ rối riêng theo 3D rồi hàn nối lại",
        default=True
    )
    correct_aspect: BoolProperty(
        name="Correct Map Aspect (Map chữ nhật)",
        description="Tự động bù tỉ lệ khung hình (Aspect Ratio) của Texture chữ nhật để không bị méo",
        default=True
    )
    aspect_source: EnumProperty(
        name="Aspect Source",
        items=[
            ('AUTO', "Auto (Từ UV Editor / Material)", "Tự động lấy kích thước từ Map đang mở hoặc Material"),
            ('CUSTOM', "Custom Size (Tự nhập)", "Tự nhập kích thước chiều ngang / chiều dọc của Map")
        ],
        default='AUTO'
    )
    custom_aspect_x: FloatProperty(name="Map Width (U)", default=2048.0, min=1.0, max=65536.0)
    custom_aspect_y: FloatProperty(name="Map Height (V)", default=2048.0, min=1.0, max=65536.0)
    match_locked_axis: BoolProperty(
        name="Match Locked Axis Density",
        description="Giãn trục được chọn theo đúng mật độ Texel của trục đang khóa để ô checker luôn vuông",
        default=True
    )
    iterations: IntProperty(name="Iterations", default=40, min=1, max=200)
    influence: FloatProperty(name="Influence", default=1.0, min=0.0, max=1.0, subtype='FACTOR')
    respect_pins: BoolProperty(name="Respect Pinned UVs", default=True)
    lock_unselected: BoolProperty(name="Pin Unselected UVs", default=False)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def invoke(self, context, event):
        props = getattr(context.scene, "unfold_along_props", None)
        if props:
            self.solver_mode = props.solver_mode
            self.anti_overlap_split = props.anti_overlap_split
            self.correct_aspect = props.correct_aspect
            self.aspect_source = props.aspect_source
            self.custom_aspect_x = props.custom_aspect_x
            self.custom_aspect_y = props.custom_aspect_y
            self.match_locked_axis = props.match_locked_axis
            self.iterations = props.iterations
            self.influence = props.influence
            self.respect_pins = props.respect_pins
            self.lock_unselected = props.lock_unselected
        return self.execute(context)

    def execute(self, context):
        objects = [obj for obj in context.objects_in_mode_unique_data if obj.type == 'MESH']
        total_unfolded = 0

        for obj in objects:
            me = obj.data
            bm = bmesh.from_edit_mesh(me)
            uv_layer = bm.loops.layers.uv.active
            if not uv_layer:
                continue

            scale_u, scale_v = get_uv_aspect_scale(
                context, obj, bm,
                correct_aspect=self.correct_aspect,
                aspect_source=self.aspect_source,
                custom_x=self.custom_aspect_x,
                custom_y=self.custom_aspect_y
            )

            mat_3x3 = get_object_shape_matrix(obj)
            all_nodes, islands = build_uv_islands(
                bm, uv_layer, mat_3x3, context,
                self.respect_pins, self.lock_unselected,
                scale_u=scale_u, scale_v=scale_v
            )
            if not islands:
                continue

            total_unfolded += len(islands)
            axes_to_run = ('U', 'V') if self.axis == 'BOTH' else (self.axis,)

            for ax in axes_to_run:
                if self.solver_mode == 'LSCM':
                    solve_lscm_locked(bm, uv_layer, all_nodes, islands, ax, scale_u=scale_u, scale_v=scale_v)
                else:
                    for comp_nodes, comp_faces, edges in islands:
                        if self.anti_overlap_split:
                            solve_island_1d_split_stitch(
                                all_nodes, comp_nodes, comp_faces, edges,
                                ax, self.solver_mode, self.iterations,
                                match_locked_axis=self.match_locked_axis
                            )
                        else:
                            solve_island_1d(
                                all_nodes, comp_nodes, comp_faces, edges,
                                ax, self.solver_mode, self.iterations,
                                match_locked_axis=self.match_locked_axis
                            )

            fac = self.influence
            for node in all_nodes:
                if not node.movable:
                    continue
                if self.axis in {'U', 'BOTH'}:
                    final_u = (node.u0 + (node.u - node.u0) * fac) / scale_u
                    for l in node.loops:
                        l[uv_layer].uv.x = final_u
                if self.axis in {'V', 'BOTH'}:
                    final_v = (node.v0 + (node.v - node.v0) * fac) / scale_v
                    for l in node.loops:
                        l[uv_layer].uv.y = final_v

            bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)

        if total_unfolded == 0:
            self.report({'WARNING'}, "Hãy chọn ít nhất 2 điểm UV (hoặc 1 mặt UV)!")
            return {'CANCELLED'}
        return {'FINISHED'}


class UV_OT_unfold_along_straighten_uvs(bpy.types.Operator):
    """Ép thẳng cạnh UV theo 1 trục, giữ nguyên vị trí trục còn lại của từng đỉnh"""
    bl_idname = "uv.unfold_along_straighten_uvs"
    bl_label = "Straighten UVs"
    bl_options = {'REGISTER', 'UNDO'}

    axis: EnumProperty(
        name="Straighten Direction",
        items=[
            ('U', "Only U (Ép thẳng cột - giữ V)", "Ép thẳng các cạnh gần trục dọc V về cùng 1 tọa độ U. V của từng đỉnh giữ nguyên"),
            ('V', "Only V (Ép thẳng hàng - giữ U)", "Ép thẳng các cạnh gần trục ngang U về cùng 1 tọa độ V. U của từng đỉnh giữ nguyên"),
            ('BOTH', "U & V (Lưới chữ nhật)", "Ép thẳng cả 2 trục (giữ nguyên hành vi cũ với Quad Strip)")
        ],
        default='U'
    )
    method: EnumProperty(
        name="Method",
        items=[
            ('AUTO', "Auto Quad Strip / Grid", "Tự động lần theo cấu trúc mặt Quad 3D (chỉ áp dụng cho BOTH)"),
            ('ANGLE', "Angle Tolerance", "Dựa theo góc nghiêng của cạnh (dùng cho U / V chỉ ép 1 trục)")
        ],
        default='ANGLE'
    )
    angle_tolerance: FloatProperty(
        name="Angle Tolerance",
        description="Ngưỡng góc tối đa để xem cạnh là 'gần song song' với trục cần ép thẳng (Độ)",
        default=35.0,
        min=1.0,
        max=44.9
    )
    auto_unfold: BoolProperty(
        name="Auto Unfold Along U/V",
        description="Sau khi ép thẳng, tự giãn khoảng cách dọc theo trục còn lại theo tỉ lệ cạnh 3D",
        default=True
    )
    correct_aspect: BoolProperty(name="Correct Map Aspect (Map chữ nhật)", default=True)
    aspect_source: EnumProperty(
        name="Aspect Source",
        items=[
            ('AUTO', "Auto (Từ UV Editor / Material)", ""),
            ('CUSTOM', "Custom Size (Tự nhập)", "")
        ],
        default='AUTO'
    )
    custom_aspect_x: FloatProperty(name="Map Width (U)", default=2048.0, min=1.0, max=65536.0)
    custom_aspect_y: FloatProperty(name="Map Height (V)", default=2048.0, min=1.0, max=65536.0)
    match_locked_axis: BoolProperty(name="Match Locked Axis Density", default=True)
    iterations: IntProperty(name="Iterations", default=40, min=1, max=200)
    influence: FloatProperty(name="Influence", default=1.0, min=0.0, max=1.0, subtype='FACTOR')
    respect_pins: BoolProperty(name="Respect Pinned UVs", default=True)
    lock_unselected: BoolProperty(name="Pin Unselected UVs", default=False)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def invoke(self, context, event):
        props = getattr(context.scene, "unfold_along_props", None)
        if props:
            self.method = props.straighten_method
            self.angle_tolerance = props.angle_tolerance
            self.auto_unfold = props.auto_unfold
            self.correct_aspect = props.correct_aspect
            self.aspect_source = props.aspect_source
            self.custom_aspect_x = props.custom_aspect_x
            self.custom_aspect_y = props.custom_aspect_y
            self.match_locked_axis = props.match_locked_axis
            self.iterations = props.iterations
            self.influence = props.influence
            self.respect_pins = props.respect_pins
            self.lock_unselected = props.lock_unselected
        return self.execute(context)

    def execute(self, context):
        objects = [obj for obj in context.objects_in_mode_unique_data if obj.type == 'MESH']
        total_processed = 0

        for obj in objects:
            me = obj.data
            bm = bmesh.from_edit_mesh(me)
            uv_layer = bm.loops.layers.uv.active
            if not uv_layer:
                continue

            scale_u, scale_v = get_uv_aspect_scale(
                context, obj, bm,
                correct_aspect=self.correct_aspect,
                aspect_source=self.aspect_source,
                custom_x=self.custom_aspect_x,
                custom_y=self.custom_aspect_y
            )

            mat_3x3 = get_object_shape_matrix(obj)
            all_nodes, islands = build_uv_islands(
                bm, uv_layer, mat_3x3, context,
                self.respect_pins, self.lock_unselected,
                scale_u=scale_u, scale_v=scale_v
            )
            if not islands:
                continue

            total_processed += len(islands)
            active_face = bm.faces.active

            for comp_nodes, comp_faces, edges in islands:
                apply_straighten_island(
                    all_nodes, comp_nodes, comp_faces, edges,
                    axis=self.axis,
                    method=self.method,
                    angle_tol_deg=self.angle_tolerance,
                    auto_unfold=self.auto_unfold,
                    iterations=self.iterations,
                    active_face=active_face,
                    match_locked_axis=self.match_locked_axis
                )

            fac = self.influence
            for node in all_nodes:
                if not node.movable:
                    continue
                if self.axis in {'U', 'BOTH'}:
                    final_u = (node.u0 + (node.u - node.u0) * fac) / scale_u
                    for l in node.loops:
                        l[uv_layer].uv.x = final_u
                if self.axis in {'V', 'BOTH'}:
                    final_v = (node.v0 + (node.v - node.v0) * fac) / scale_v
                    for l in node.loops:
                        l[uv_layer].uv.y = final_v

            bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)

        if total_processed == 0:
            self.report({'WARNING'}, "Hãy chọn dải mặt UV hoặc các cạnh UV cần làm thẳng!")
            return {'CANCELLED'}
        return {'FINISHED'}


class UV_OT_unfold_along_straighten_shell(bpy.types.Operator):
    """Xoay toàn bộ đảo UV (UV Shell) thẳng góc với trục U/V có bù tỉ lệ Map chữ nhật"""
    bl_idname = "uv.unfold_along_straighten_shell"
    bl_label = "Straighten Shell (Orient)"
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(
        name="Action",
        items=[
            ('ALIGN', "Auto Orient to U/V", "Tự động xoay thẳng đảo UV theo cạnh đang chọn hoặc hướng chủ đạo"),
            ('ROT_CCW', "Rotate +90°", "Xoay đảo UV 90 độ ngược chiều kim đồng hồ"),
            ('ROT_CW', "Rotate -90°", "Xoay đảo UV 90 độ cùng chiều kim đồng hồ")
        ],
        default='ALIGN'
    )
    correct_aspect: BoolProperty(name="Correct Map Aspect", default=True)
    aspect_source: EnumProperty(
        name="Aspect Source",
        items=[
            ('AUTO', "Auto (Từ UV Editor / Material)", ""),
            ('CUSTOM', "Custom Size (Tự nhập)", "")
        ],
        default='AUTO'
    )
    custom_aspect_x: FloatProperty(name="Map Width (U)", default=2048.0, min=1.0, max=65536.0)
    custom_aspect_y: FloatProperty(name="Map Height (V)", default=2048.0, min=1.0, max=65536.0)
    respect_pins: BoolProperty(name="Respect Pinned UVs", default=True)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def invoke(self, context, event):
        props = getattr(context.scene, "unfold_along_props", None)
        if props:
            self.correct_aspect = props.correct_aspect
            self.aspect_source = props.aspect_source
            self.custom_aspect_x = props.custom_aspect_x
            self.custom_aspect_y = props.custom_aspect_y
            self.respect_pins = props.respect_pins
        return self.execute(context)

    def execute(self, context):
        objects = [obj for obj in context.objects_in_mode_unique_data if obj.type == 'MESH']
        total_shells = 0

        for obj in objects:
            me = obj.data
            bm = bmesh.from_edit_mesh(me)
            uv_layer = bm.loops.layers.uv.active
            if not uv_layer:
                continue

            scale_u, scale_v = get_uv_aspect_scale(
                context, obj, bm,
                correct_aspect=self.correct_aspect,
                aspect_source=self.aspect_source,
                custom_x=self.custom_aspect_x,
                custom_y=self.custom_aspect_y
            )

            mat_3x3 = get_object_shape_matrix(obj)
            all_nodes, islands = build_uv_islands(
                bm, uv_layer, mat_3x3, context,
                respect_pins=self.respect_pins,
                lock_unselected=False,
                full_island=True,
                scale_u=scale_u,
                scale_v=scale_v
            )
            if not islands:
                continue

            total_shells += len(islands)

            for comp_nodes, _, edges in islands:
                if self.mode == 'ROT_CCW':
                    rotate_island_nodes(comp_nodes, math.pi * 0.5)
                elif self.mode == 'ROT_CW':
                    rotate_island_nodes(comp_nodes, -math.pi * 0.5)
                else:
                    selected_edges = [
                        (all_nodes[ia], all_nodes[ib])
                        for ia, ib in edges
                        if all_nodes[ia].selected and all_nodes[ib].selected
                    ]
                    all_island_edges = [(all_nodes[ia], all_nodes[ib]) for ia, ib in edges]

                    ref_edges = selected_edges if selected_edges else all_island_edges
                    delta_angle = compute_dominant_angle_mod90(ref_edges)
                    rotate_island_nodes(comp_nodes, -delta_angle)

            for node in all_nodes:
                if not node.movable:
                    continue
                raw_u = node.u / scale_u
                raw_v = node.v / scale_v
                for l in node.loops:
                    l[uv_layer].uv.x = raw_u
                    l[uv_layer].uv.y = raw_v

            bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)

        if total_shells == 0:
            self.report({'WARNING'}, "Hãy chọn ít nhất 1 cạnh hoặc 1 đảo UV!")
            return {'CANCELLED'}
        return {'FINISHED'}


# =====================================================================
# GIAO DIỆN PANEL (SIDEBAR N TRONG UV EDITOR & 3D VIEWPORT)
# =====================================================================

class UnfoldAlongProperties(bpy.types.PropertyGroup):
    solver_mode: EnumProperty(
        name="Unfold Mode",
        items=[
            ('ARAP', "Unfold (Tự nhiên)", "Chiếu mặt 3D xuống UV và giãn tự nhiên theo trục đã chọn"),
            ('STRIP', "Grid / Strip (Giữ thẳng hàng)", "Giữ nguyên các hàng/cột đã gióng thẳng, chia lại khoảng cách theo cạnh 3D"),
            ('LSCM', "Native Unwrap (Gỡ chồng chéo)", "Dùng bộ giải LSCM của Blender rồi khóa cứng trục còn lại")
        ],
        default='ARAP'
    )
    anti_overlap_split: BoolProperty(
        name="Tách & Nối chống Overlap (Khúc cua)",
        description="Tự động phát hiện các đoạn uốn lượn bị đè/lật mặt, tách ra gỡ rối riêng theo 3D rồi hàn nối lại mượt mà",
        default=True
    )
    straighten_method: EnumProperty(
        name="Straighten Mode",
        items=[
            ('AUTO', "Auto Quad Strip / Grid", "Tự động tháo phẳng dải Quad cong gập thành lưới vuông (dùng cho BOTH)"),
            ('ANGLE', "Angle Tolerance (Theo góc)", "Ép thẳng dựa trên cạnh gần song song với trục đã chọn (dùng cho U / V)")
        ],
        default='ANGLE'
    )
    angle_tolerance: FloatProperty(
        name="Angle Tolerance",
        default=35.0,
        min=1.0,
        max=44.9
    )
    auto_unfold: BoolProperty(
        name="Auto Unfold Along U/V (3D Ratio)",
        description="Tự động chạy Unfold Along U/V ngay sau khi làm thẳng để chống méo Texture",
        default=True
    )
    correct_aspect: BoolProperty(
        name="Bù tỉ lệ Map chữ nhật (Correct Aspect)",
        description="Tự động tính theo kích thước thật (Width x Height) của Texture để relax 1 chiều chuẩn trên mọi loại Map",
        default=True
    )
    aspect_source: EnumProperty(
        name="Nguồn tỉ lệ Map",
        items=[
            ('AUTO', "Auto (UV Editor / Material)", "Tự động lấy kích thước từ Map đang mở trong UV Editor hoặc Material"),
            ('CUSTOM', "Custom (Tự nhập W x H)", "Tự nhập kích thước chiều ngang và chiều dọc của Map")
        ],
        default='AUTO'
    )
    custom_aspect_x: FloatProperty(
        name="Ngang (U)",
        default=2048.0,
        min=1.0,
        max=65536.0
    )
    custom_aspect_y: FloatProperty(
        name="Dọc (V)",
        default=1024.0,
        min=1.0,
        max=65536.0
    )
    match_locked_axis: BoolProperty(
        name="Đồng bộ Texel với trục khóa",
        description="Khi Unfold 1 chiều, tự động giãn bằng đúng mật độ Texel của trục đang khóa để ô checker vuông ngay trong 1 click",
        default=True
    )
    iterations: IntProperty(
        name="Iterations",
        default=40,
        min=1,
        max=200
    )
    influence: FloatProperty(
        name="Influence",
        default=1.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR'
    )
    respect_pins: BoolProperty(name="Giữ điểm Pin (P)", default=True)
    lock_unselected: BoolProperty(name="Neo vào UV không chọn", default=False)


def draw_unfold_along_ui(layout, context):
    props = context.scene.unfold_along_props

    box_str = layout.box()
    box_str.label(text="1. Straighten UVs (Ép thẳng cạnh):", icon='GRID')

    col_s = box_str.column(align=True)
    col_s.scale_y = 1.35
    op_su = col_s.operator("uv.unfold_along_straighten_uvs", text="Straighten U (Ép cột dọc - giữ V)", icon='TRIA_RIGHT')
    op_su.axis = 'U'
    op_sv = col_s.operator("uv.unfold_along_straighten_uvs", text="Straighten V (Ép hàng ngang - giữ U)", icon='TRIA_UP')
    op_sv.axis = 'V'
    op_both = col_s.operator("uv.unfold_along_straighten_uvs", text="Straighten U & V (Lưới chữ nhật)", icon='MOD_LATTICE')
    op_both.axis = 'BOTH'

    row_axis = box_str.row(align=True)
    box_str.prop(props, "angle_tolerance", text="Góc tối đa (°)", slider=True)
    box_str.prop(props, "auto_unfold", text="Tự giãn theo tỉ lệ 3D sau khi ép")

    box_str.separator()
    box_str.label(text="Straighten Shell (Xoay thẳng đảo):", icon='CON_ROTLIKE')
    col_sh = box_str.column(align=True)
    op_align = col_sh.operator("uv.unfold_along_straighten_shell", text="Straighten Shell (Theo cạnh/trục)", icon='ORIENTATION_VIEW')
    op_align.mode = 'ALIGN'

    row_rot = col_sh.row(align=True)
    op_cw = row_rot.operator("uv.unfold_along_straighten_shell", text="Xoay -90°", icon='LOOP_BACK')
    op_cw.mode = 'ROT_CW'
    op_ccw = row_rot.operator("uv.unfold_along_straighten_shell", text="Xoay +90°", icon='LOOP_FORWARDS')
    op_ccw.mode = 'ROT_CCW'

    layout.separator()

    box_unf = layout.box()
    box_unf.label(text="2. Unfold Along (Giãn 1 chiều):", icon='UV')

    col_u = box_unf.column(align=True)
    col_u.scale_y = 1.35
    op_u = col_u.operator("uv.unfold_along", text="Unfold Along U (X - Ngang)", icon='ARROW_LEFTRIGHT')
    op_u.axis = 'U'
    op_v = col_u.operator("uv.unfold_along", text="Unfold Along V (Y - Dọc)", icon='SORT_ASC')
    op_v.axis = 'V'
    op_uv = col_u.operator("uv.unfold_along", text="Unfold U & V (Gỡ Overlap Dây)", icon='FORCE_CURVE')
    op_uv.axis = 'BOTH'

    box_unf.prop(props, "solver_mode", text="Thuật toán")
    box_unf.prop(props, "anti_overlap_split", text="Tách & Nối chống Overlap (Khúc cua)")
    box_unf.prop(props, "match_locked_axis", text="Đồng bộ Texel với trục khóa")

    box_cfg = layout.box()
    box_cfg.label(text="Tỉ lệ Map & Thiết lập chung:", icon='PREFERENCES')
    box_cfg.prop(props, "correct_aspect", text="Bù tỉ lệ Map chữ nhật")

    if props.correct_aspect:
        box_cfg.prop(props, "aspect_source", text="Nguồn")
        if props.aspect_source == 'CUSTOM':
            row_asp = box_cfg.row(align=True)
            row_asp.prop(props, "custom_aspect_x", text="W")
            row_asp.prop(props, "custom_aspect_y", text="H")
        else:
            img = find_active_image(context, context.edit_object)
            if img:
                w, h = img.size[0], img.size[1]
                gcd = math.gcd(int(w), int(h)) if (w > 0 and h > 0) else 1
                rw, rh = int(w) // max(1, gcd), int(h) // max(1, gcd)
                box_cfg.label(text=f"Map: {w} x {h} ({rw}:{rh})", icon='IMAGE_DATA')
            else:
                box_cfg.label(text="Map: Không tìm thấy ảnh (1:1)", icon='INFO')

    box_cfg.separator()
    box_cfg.prop(props, "iterations")
    box_cfg.prop(props, "influence", slider=True)
    row_p = box_cfg.row(align=True)
    row_p.prop(props, "respect_pins")
    row_p.prop(props, "lock_unselected")


class IMAGE_PT_unfold_along(bpy.types.Panel):
    bl_label = "Unfold Along"
    bl_idname = "IMAGE_PT_unfold_along"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Unfold Along'

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        draw_unfold_along_ui(self.layout, context)


class VIEW3D_PT_unfold_along(bpy.types.Panel):
    bl_label = "Unfold Along"
    bl_idname = "VIEW3D_PT_unfold_along"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Unfold Along'

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        draw_unfold_along_ui(self.layout, context)


def menu_func_unfold_along(self, context):
    self.layout.separator()
    op_su = self.layout.operator("uv.unfold_along_straighten_uvs", text="Straighten U (Ép cột - giữ V)")
    op_su.axis = 'U'
    op_sv = self.layout.operator("uv.unfold_along_straighten_uvs", text="Straighten V (Ép hàng - giữ U)")
    op_sv.axis = 'V'
    op_sh = self.layout.operator("uv.unfold_along_straighten_shell", text="Straighten Shell")
    op_sh.mode = 'ALIGN'
    op_u = self.layout.operator("uv.unfold_along", text="Unfold Along U (X)")
    op_u.axis = 'U'
    op_v = self.layout.operator("uv.unfold_along", text="Unfold Along V (Y)")
    op_v.axis = 'V'


classes = (
    UnfoldAlongProperties,
    UV_OT_unfold_along,
    UV_OT_unfold_along_straighten_uvs,
    UV_OT_unfold_along_straighten_shell,
    IMAGE_PT_unfold_along,
    VIEW3D_PT_unfold_along,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.unfold_along_props = bpy.props.PointerProperty(type=UnfoldAlongProperties)
    bpy.types.IMAGE_MT_uvs.append(menu_func_unfold_along)


def unregister():
    bpy.types.IMAGE_MT_uvs.remove(menu_func_unfold_along)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.unfold_along_props


if __name__ == "__main__":
    register()