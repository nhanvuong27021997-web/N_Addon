bl_info = {
    "name": "Gem Wrap (Ốp ngọc lên mặt cong)",
    "author": "N_Addons",
    "version": (1, 3, 2),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > Edit > Ốp Ngọc",
    "description": "Ốp viên ngọc chạy theo 1 hoặc 2 đường cạnh / curve trên bề mặt cong. Chỉnh số lượng, khoảng cách, "
                   "độ trượt trực tiếp. Viên ngọc giữ nguyên dáng; có ô tích Biến dạng theo mặt và ô tích Instance. "
                   "Kèm kiểu Hàng rào: nhân object rào theo line / curve, giữ thẳng theo trục thế giới",
    "category": "Object",
}

"""Gem Wrap — ốp ngọc.

Dữ liệu
  Mỗi lần ốp = 1 "bộ" = 1 Collection có `collection.gem_wrap.is_set`. Thông số nằm trên Collection nên lưu theo file,
  Ctrl+Z được, và sửa lại lúc nào cũng được cho tới khi bấm Chốt.
  `scene.gem_wrap_draft` chỉ giữ phần chuẩn bị (viên ngọc, bề mặt, đường ốp) trước khi có bộ.

Cách tính (mọi thứ trong World)
  1. Surf   : bề mặt đã qua modifier + pháp tuyến mượt (chỉ mượt qua cạnh < 40°, nên cạnh cứng của khối không làm nghiêng ngọc).
  2. Guide  : 1 đường (kèm lệch ngang) hoặc 2 đường (điểm giữa, ghép vuông góc) → đường tâm nằm trên mặt,
              kèm lưới P(s, y), N(s, y) để tra vị trí / pháp tuyến quanh đường tâm mà không phải bắn tia lại.
  3. Layout : vị trí s của từng viên. Khoảng cách = khe hở thật giữa 2 viên cạnh nhau (đo bằng bao lồi của viên trên mặt phẳng
              phân giác), nên chỗ cong lõm hay cua gắt viên vẫn không đâm nhau.
  Hàng rào (mode 'FENCE') không dùng Guide / Layout mà dùng FenceRail + Fence: chia đường thành các mốc cách đều (đo dây cung),
     tấm nối giữa 2 mốc hoặc cọc đứng tại mốc, có mốc ở góc gắt.
  4. Output : Instance → mỗi viên 1 object chung mesh data. Không Instance / Biến dạng → gộp 1 mesh.
"""

import heapq
import json
import math
import zlib
from collections import defaultdict

import bmesh
import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty,
                       StringProperty)
from bpy.types import Menu, Operator, Panel, PropertyGroup
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import convex_hull_2d, interpolate_bezier
from mathutils.interpolate import poly_3d_calc

MAX_GEMS = 3000
SMOOTH_COS = math.cos(math.radians(40.0))
CORNER_ANGLE = math.radians(35.0)
FENCE_CORNER = math.radians(20.0)
TINY = 1e-12


class GemError(Exception):
    pass


# =====================================================================
# Tiện ích
# =====================================================================
def _unit(v):
    n = np.sqrt((v * v).sum(-1, keepdims=True))
    return v / np.maximum(n, 1e-20)


def _dot(a, b):
    return (a * b).sum(-1)


def _to_world(M, P):
    M = np.array(M, dtype=float)
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    return P @ M[:3, :3].T + M[:3, 3]


def _crc(*arrays):
    c = 0
    for a in arrays:
        c = zlib.crc32(np.ascontiguousarray(a).tobytes(), c)
    return c


def chains_from_pairs(pairs):
    """Tách các cạnh (cặp chỉ số đỉnh) thành chuỗi đơn → list (path, closed). Dừng ở đỉnh rẽ nhánh / đầu mút."""
    adj = defaultdict(list)
    for a, b in pairs:
        if a != b and b not in adj[a]:
            adj[a].append(b)
            adj[b].append(a)
    used = set()

    def key(a, b):
        return (a, b) if a < b else (b, a)

    out = []
    for only_open in (True, False):
        for s in list(adj):
            if only_open and len(adj[s]) == 2:
                continue
            for nb in adj[s]:
                if key(s, nb) in used:
                    continue
                used.add(key(s, nb))
                path = [s]
                prev, cur = s, nb
                while True:
                    path.append(cur)
                    if cur == s or len(adj[cur]) != 2:
                        break
                    nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                    if key(cur, nxt) in used:
                        break
                    used.add(key(cur, nxt))
                    prev, cur = cur, nxt
                if len(path) > 3 and path[0] == path[-1]:
                    out.append((path[:-1], True))
                else:
                    out.append((path, False))
    return out


class Path:
    """Đường gấp khúc, tham số = chiều dài cung. Hở: ngoài [0, L] thì kéo thẳng theo 2 đầu."""

    def __init__(self, pts, closed=False):
        P = np.asarray(pts, dtype=float).reshape(-1, 3)
        if len(P) > 1:
            d = np.sqrt(((P[1:] - P[:-1]) ** 2).sum(1))
            size = float(np.ptp(P, axis=0).max())
            P = P[np.concatenate([[True], d > max(size * 1e-7, TINY)])]
        if closed and len(P) > 2 and np.linalg.norm(P[0] - P[-1]) < 1e-9:
            P = P[:-1]
        if len(P) < 2 or (closed and len(P) < 3):
            raise GemError("Đường ốp quá ngắn")
        self.pts = P
        self.closed = bool(closed)
        self.Q = np.vstack([P, P[:1]]) if closed else P
        self.seg = np.sqrt(((self.Q[1:] - self.Q[:-1]) ** 2).sum(1))
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg)])
        self.L = float(self.cum[-1])

    def eval(self, t):
        t = np.asarray(t, dtype=float)
        if self.closed:
            t = np.mod(t, self.L)
        i = np.clip(np.searchsorted(self.cum, t, 'right') - 1, 0, len(self.seg) - 1)
        w = ((t - self.cum[i]) / np.maximum(self.seg[i], TINY))[..., None]
        return self.Q[i] * (1.0 - w) + self.Q[i + 1] * w

    def tangent(self, t, d):
        t = np.asarray(t, dtype=float)
        if self.closed:
            return _unit(self.eval(t + d) - self.eval(t - d))
        d = min(d, self.L * 0.25)
        return _unit(self.eval(np.minimum(t + d, self.L)) - self.eval(np.maximum(t - d, 0.0)))

    def samples(self, step, nmin=48, nmax=900):
        """Tham số lấy mẫu: rải đều + đúng các đỉnh gốc (để không cắt góc)."""
        n = int(np.clip(math.ceil(self.L / max(step, TINY)), nmin, nmax))
        base = np.linspace(0.0, self.L, n + 1)
        if self.closed:
            base = base[:-1]
        own = self.cum[:-1] if self.closed else self.cum
        if len(own) > nmax:
            return base
        h = self.L / n * 0.3
        j = np.clip(np.searchsorted(own, base), 1, len(own) - 1) if len(own) > 1 else np.zeros(len(base), int)
        near = np.minimum(np.abs(base - own[j]), np.abs(base - own[j - 1]))
        if self.closed:
            near = np.minimum(near, np.abs(base - self.L))
        return np.sort(np.concatenate([base[near > h], own]))

    def nearest(self, p):
        t = np.linspace(0.0, self.L, 2001)
        d = self.eval(np.minimum(t, self.L * (1 - 1e-12))) - np.asarray(p, dtype=float)
        return float(t[int(np.argmin(_dot(d, d)))])

    def reversed(self):
        return Path(self.pts[::-1], self.closed)


# =====================================================================
# Đọc mesh / đường ốp
# =====================================================================
class _EvalMesh:
    """with _EvalMesh(ob) as me: mesh đã qua modifier (kể cả khi ob đang Edit Mode)."""

    def __init__(self, ob):
        self.ob = ob

    def __enter__(self):
        if self.ob.mode == 'EDIT':
            self.ob.update_from_editmode()
        self.ev = self.ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        self.me = self.ev.to_mesh()
        if self.me is None:
            raise GemError(f"Không đọc được mesh '{self.ob.name}'")
        return self.me

    def __exit__(self, *_a):
        self.ev.to_mesh_clear()


def _read(coll, attr, n, dtype=np.float32):
    a = np.empty(n, dtype=dtype)
    coll.foreach_get(attr, a)
    return a


def _mesh_fp(me):
    co = _read(me.vertices, "co", len(me.vertices) * 3)
    lv = _read(me.loops, "vertex_index", len(me.loops), np.int32)
    return f"{len(me.vertices)}.{len(me.polygons)}.{_crc(co, lv):x}"


def _mat_fp(M, rotation_only=False):
    a = np.round(np.array(M, dtype=float), 7)
    return f"{_crc(a[:3, :3] if rotation_only else a):x}"


def curve_lines(ob):
    """→ list (chỉ số spline, điểm World, kín)."""
    mw = ob.matrix_world
    out = []
    for si, sp in enumerate(ob.data.splines):
        cyc = bool(sp.use_cyclic_u)
        pts = []
        if sp.type == 'BEZIER':
            bp = sp.bezier_points
            if len(bp) < 2:
                continue
            nseg = len(bp) if cyc else len(bp) - 1
            res = int(max(8, min(48, 3000 // nseg)))
            for i in range(nseg):
                a, b = bp[i], bp[(i + 1) % len(bp)]
                seg = interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, res + 1)
                pts.extend(seg if (i == nseg - 1 and not cyc) else seg[:-1])
        elif sp.type == 'POLY' or len(sp.points) < 3:
            pts = [p.co.xyz for p in sp.points]
        else:
            pts = _nurbs_points(sp, cyc)
        if len(pts) >= 2:
            out.append((si, np.array([tuple(mw @ Vector(p)) for p in pts]), cyc))
    return out


def _nurbs_points(sp, cyc):
    """Chép riêng 1 spline NURBS sang curve tạm rồi để Blender tính → đúng dáng, đúng thứ tự."""
    cu = bpy.data.curves.new("_gemwrap_tmp", 'CURVE')
    ob = bpy.data.objects.new("_gemwrap_tmp", cu)
    try:
        cu.dimensions = '3D'
        t = cu.splines.new('NURBS')
        t.points.add(len(sp.points) - 1)
        for a, b in zip(t.points, sp.points):
            a.co, a.weight = b.co, b.weight
        t.use_cyclic_u, t.use_endpoint_u, t.use_bezier_u = cyc, sp.use_endpoint_u, sp.use_bezier_u
        t.order_u, t.resolution_u = sp.order_u, max(8, sp.resolution_u)
        me = ob.to_mesh()
        pts = [v.co.copy() for v in me.vertices] if me else []
        ob.to_mesh_clear()
    finally:
        bpy.data.objects.remove(ob)
        bpy.data.curves.remove(cu)
    return pts if len(pts) >= 2 else [p.co.xyz for p in sp.points]


def _vertex_world(ob, idx):
    """→ (số đỉnh, toạ độ World của idx) theo dữ liệu đang sống."""
    if ob.mode == 'EDIT':
        bm = bmesh.from_edit_mesh(ob.data)
        bm.verts.ensure_lookup_table()
        vs = bm.verts
    else:
        vs = ob.data.vertices
    n = len(vs)
    if any(i >= n for i in idx):
        return n, None
    return n, _to_world(ob.matrix_world, [vs[i].co for i in idx])


def _mesh_rail(ob, path, closed):
    n, co = _vertex_world(ob, path)
    return {"ob": ob, "kind": 'MESH', "data": list(path), "vcount": n, "closed": closed, "co": co}


def _curve_rails(ob):
    return [{"ob": ob, "kind": 'CURVE', "data": [si], "vcount": 0, "closed": cl, "co": co}
            for si, co, cl in curve_lines(ob)]


def store_rails(s, rails):
    s.rails.clear()
    for r in rails:
        it = s.rails.add()
        it.ob, it.kind, it.vcount, it.closed = r["ob"], r["kind"], r["vcount"], r["closed"]
        it.data = json.dumps(r["data"])
        it.snap = json.dumps(np.round(r["co"], 7).ravel().tolist())


def read_rails(s):
    """→ (list Path, ghi chú). Đọc dữ liệu sống; đường đã mất / đổi lưới thì dùng vị trí lúc lấy."""
    out, note = [], ""
    for it in s.rails:
        ob, co, closed = it.ob, None, it.closed
        data = json.loads(it.data or "[]")
        if ob is not None and it.kind == 'MESH' and ob.type == 'MESH':
            n, co = _vertex_world(ob, data)
            if n != it.vcount:
                co = None
        elif ob is not None and it.kind == 'CURVE' and ob.type == 'CURVE':
            for si, pts, cl in curve_lines(ob):
                if si == data[0]:
                    co, closed = pts, cl
        if co is None:
            co = np.array(json.loads(it.snap or "[]"), dtype=float).reshape(-1, 3)
            note = "Đường ốp đã đổi lưới, đang dùng vị trí cũ. Bấm Lấy đường lại"
        out.append(Path(co, closed))
    return out, note


# =====================================================================
# Tự tìm 2 viền dài của dải mặt
# =====================================================================
def rails_from_faces(ob, polys):
    """polys = list danh sách đỉnh của các mặt. Viền kín có 4 góc → 2 cạnh dài; 2 viền kín → cả 2; 1 viền tròn → nó."""
    count = defaultdict(int)
    for vs in polys:
        for a, b in zip(vs, vs[1:] + vs[:1]):
            count[(a, b) if a < b else (b, a)] += 1
    loops = [(p, c) for p, c in chains_from_pairs([e for e, n in count.items() if n == 1])]
    if len(loops) == 2 and all(c for _p, c in loops):
        return [_mesh_rail(ob, p, True) for p, _c in loops]
    if len(loops) != 1 or not loops[0][1]:
        raise GemError("Chưa rõ ốp theo đường nào. Vào Edit Mode chọn 1 hoặc 2 đường cạnh")
    path = loops[0][0]
    _n, co = _vertex_world(ob, path)
    a = _unit(co - np.roll(co, 1, axis=0))
    b = _unit(np.roll(co, -1, axis=0) - co)
    turn = np.arccos(np.clip(_dot(a, b), -1.0, 1.0))
    idx = np.sort(np.argsort(-turn)[:4])
    if len(path) < 4 or turn[idx].min() < CORNER_ANGLE:
        return [_mesh_rail(ob, path, True)]
    sides = []
    for k in range(4):
        i, j = int(idx[k]), int(idx[(k + 1) % 4])
        if j <= i:
            j += len(path)
        sides.append([path[m % len(path)] for m in range(i, j + 1)])
    rails = [_mesh_rail(ob, p, False) for p in sides]
    ln = [float(np.sqrt((np.diff(r["co"], axis=0) ** 2).sum(1)).sum()) for r in rails]
    return [rails[0], rails[2]] if ln[0] + ln[2] >= ln[1] + ln[3] else [rails[1], rails[3]]


def pick_from_edit_mesh(ob):
    """Cạnh đang chọn → 1-2 đường. Đang chọn mặt (dải mặt) → 2 viền dài của dải."""
    bm = bmesh.from_edit_mesh(ob.data)
    bm.verts.index_update()
    faces = [[v.index for v in f.verts] for f in bm.faces if f.select and not f.hide]
    pairs = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select and not e.hide]
    face_mode = tuple(bpy.context.tool_settings.mesh_select_mode) == (False, False, True)
    if faces and face_mode:
        return rails_from_faces(ob, faces)
    chains = chains_from_pairs(pairs)
    if len(chains) > 2 and faces:
        return rails_from_faces(ob, faces)
    return [_mesh_rail(ob, p, c) for p, c in chains]


def pick_rails(context, gem=None, many=False):
    """Đường ốp từ vùng chọn hiện tại → (rails, bề mặt gợi ý). gem = object viên ngọc: bỏ qua cạnh của nó
    (chọn cả ngọc lẫn bề mặt rồi Tab thì Blender cho cả hai vào Edit Mode). many: lấy hết, không giới hạn 2 đường."""
    rails, surface = [], None
    if context.mode == 'EDIT_MESH':
        for ob in context.objects_in_mode_unique_data:
            if ob.type == 'MESH' and ob != gem:
                got = pick_from_edit_mesh(ob)
                if got and len(ob.data.polygons):
                    surface = ob
                rails += got
    if context.mode in {'EDIT_MESH', 'OBJECT'}:
        for ob in context.selected_objects:
            if ob.type == 'CURVE':
                rails += _curve_rails(ob)
    elif context.mode == 'EDIT_CURVE':
        for ob in context.objects_in_mode_unique_data:
            if ob.type == 'CURVE':
                sel = [i for i, sp in enumerate(ob.data.splines)
                       if any(p.select_control_point for p in sp.bezier_points) or any(p.select for p in sp.points)]
                rails += [r for r in _curve_rails(ob) if not sel or r["data"][0] in sel]
    if context.mode == 'OBJECT' and (many or not rails):
        for ob in context.selected_objects:          # mesh dây (không có mặt) cũng dùng làm đường được
            if ob.type == 'MESH' and ob != gem and not len(ob.data.polygons) and len(ob.data.edges):
                rails += [_mesh_rail(ob, p, c) for p, c in chains_from_pairs([tuple(e.vertices) for e in ob.data.edges])]
    if many:
        return rails, surface
    if len(rails) > 2:
        raise GemError(f"Đang chọn {len(rails)} đường rời nhau, chỉ dùng được 1 hoặc 2")
    if len(rails) == 2 and rails[0]["closed"] != rails[1]["closed"]:
        raise GemError("1 đường kín, 1 đường hở: phải cùng kiểu")
    return rails, surface


# =====================================================================
# Bề mặt
# =====================================================================
class Surf:
    def __init__(self, ob, me):
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if not nt:
            raise GemError(f"'{ob.name}' không có mặt nào để ốp")
        M = np.array(ob.matrix_world, dtype=float)
        self.co = _to_world(M, _read(me.vertices, "co", len(me.vertices) * 3))
        T = _read(me.loop_triangles, "vertices", nt * 3, np.int32).reshape(-1, 3)
        tp = _read(me.loop_triangles, "polygon_index", nt, np.int32)
        A, B, C = self.co[T[:, 0]], self.co[T[:, 1]], self.co[T[:, 2]]
        cr = np.cross(B - A, C - A)
        if np.linalg.det(M[:3, :3]) < 0:
            cr = -cr
        PN = np.zeros((len(me.polygons), 3))
        np.add.at(PN, tp, cr)
        self.PA = 0.5 * np.sqrt((PN * PN).sum(1))
        self.PN = _unit(PN)
        ok = np.sqrt((cr * cr).sum(1)) > self.PA.max() * 1e-9
        self.T, self.tp, self.TN = T[ok], tp[ok], _unit(cr[ok])
        self.size = float(np.linalg.norm(np.ptp(self.co, axis=0)))
        self.eps = max(self.size * 1e-5, float(np.abs(self.co).max()) * 1e-6)      # BVH dùng số thực 32 bit
        self.bvh = BVHTree.FromPolygons(self.co.tolist(), self.T.tolist(), all_triangles=True)
        ang = np.empty((len(T), 3))
        for k, (p, q, r) in enumerate(((A, B, C), (B, C, A), (C, A, B))):
            ang[:, k] = np.arccos(np.clip(_dot(_unit(q - p), _unit(r - p)), -1.0, 1.0))
        flat = T.ravel()
        order = np.argsort(flat, kind='stable')
        self._start = np.searchsorted(flat[order], np.arange(len(self.co) + 1))
        self._cp, self._ca = np.repeat(tp, 3)[order], ang.ravel()[order]
        self._cn = {}

    def _corner(self, f, v):
        n = self._cn.get((f, v))
        if n is None:
            a, b = self._start[v], self._start[v + 1]
            N = self.PN[self._cp[a:b]]
            w = self._ca[a:b] * (N @ self.PN[f] > SMOOTH_COS)
            n = Vector(_unit((N * w[:, None]).sum(0)))
            self._cn[(f, v)] = n
        return n

    def normal(self, p, ti):
        """Pháp tuyến mượt tại điểm p nằm trên tam giác ti."""
        f = int(self.tp[ti])
        vs = [int(v) for v in self.T[ti]]
        w = poly_3d_calc([Vector(self.co[v]) for v in vs], p)
        n = Vector((0.0, 0.0, 0.0))
        for k, v in enumerate(vs):
            n += self._corner(f, v) * w[k]
        return n.normalized() if n.length > 1e-9 else Vector(self.PN[f])

    def hit(self, p, n, maxd):
        """Điểm trên mặt gần p nhất dọc theo ±n, chỉ nhận mặt cùng hướng n → (điểm, pháp tuyến) hoặc None."""
        best = None
        for sg in (1.0, -1.0):
            o, d = p + n * (self.eps * sg), n * -sg
            left = maxd
            for _try in range(4):
                loc, _nn, ti, dist = self.bvh.ray_cast(o, d, left)
                if loc is None:
                    break
                if Vector(self.TN[ti]).dot(n) > 0.1:
                    dd = abs((loc - p).dot(n))
                    if best is None or dd < best[0]:
                        best = (dd, loc, ti)
                    break
                left -= dist + self.eps
                o = loc + d * self.eps
                if left <= 0:
                    break
        return None if best is None else (best[1], self.normal(best[1], best[2]))

    def nearest(self, p, maxd=None):
        r = self.bvh.find_nearest(p, maxd) if maxd is not None else self.bvh.find_nearest(p)
        return None if r[0] is None else (r[0], self.normal(r[0], r[2]), r[2])


def _march(surf, p, n, t, dist, steps):
    """Đi ngang trên mặt 1 đoạn dist theo hướng n×t (âm = ngược lại) → list (điểm, pháp tuyến) từng bước."""
    out = []
    dy = dist / steps
    for _k in range(steps):
        d = n.cross(t)
        if d.length < 1e-9:
            out.append((p, n))
            continue
        q = p + d.normalized() * dy
        h = surf.hit(q, n, abs(dy) * 1.5 + surf.eps) if surf else None
        p, n = h if h else (q, n)
        out.append((p, n))
    return out


# =====================================================================
# Đường tâm + lưới bề mặt quanh nó
# =====================================================================
def _classify_rail(surf, P, T, delta):
    """1 đường nằm trên mặt: ở giữa mặt / ở mép / ở cạnh cứng của khối?
    → (kind, P đã áp vào mặt, N, dấu hướng vào trong theo N×T)."""
    K = len(P)
    P = P.copy()
    both, one, area = [None] * K, {1: [None] * K, -1: [None] * K}, {1: 0.0, -1: 0.0}
    for k in range(K):
        p, t = Vector(P[k]), Vector(T[k])
        r = surf.nearest(p)
        if r is None:
            continue
        if (r[0] - p).length > surf.eps * 4:
            p = r[0]
            P[k] = p
        groups = []
        seen = set()
        for _c, _n, ti, _d in surf.bvh.find_nearest_range(p, surf.eps * 8):
            f = int(surf.tp[ti])
            if f in seen:
                continue
            seen.add(f)
            nn = surf.normal(p, ti)
            for g in groups:
                if g[0].dot(nn) > SMOOTH_COS:
                    g[1] += nn
                    g[2] += surf.PA[f]
                    break
            else:
                groups.append([nn.copy(), nn.copy(), float(surf.PA[f])])
        for _g0, nsum, ar in groups:
            n = nsum.normalized()
            d = n.cross(t).normalized()
            has = {}
            for sg in (1, -1):
                r = surf.nearest(p + d * (delta * sg), delta * 0.35)
                has[sg] = r is not None and r[1].dot(n) > 0.7
            if has[1] and has[-1]:
                both[k] = n
            else:
                for sg in (1, -1):
                    if has[sg]:
                        one[sg][k] = n
                        area[sg] += ar
    nb = sum(n is not None for n in both)
    n1, n2 = (sum(n is not None for n in one[sg]) for sg in (1, -1))
    if nb >= max(n1, n2):
        kind, pick, inward = 'SMOOTH', both, 1
    else:
        inward = 1 if (area[1] >= area[-1] if min(n1, n2) > 0.5 * max(n1, n2) else n1 >= n2) else -1
        kind = 'SHARP' if min(n1, n2) > 0.5 * max(n1, n2) else 'BORDER'
        pick = one[inward]
    if nb + n1 + n2 == 0:
        raise GemError("Đường ốp không nằm gần bề mặt")
    return kind, P, _fill(pick, P, surf), inward, _fill(one[-inward], P, surf) if kind == 'SHARP' else None


def _fill(normals, P, surf):
    """Chỗ thiếu pháp tuyến lấy theo chỗ gần nhất có."""
    ok = np.array([i for i, n in enumerate(normals) if n is not None])
    if not len(ok):
        return np.array([tuple(surf.nearest(Vector(p))[1]) for p in P])
    j = ok[np.argmin(np.abs(np.arange(len(P))[:, None] - ok[None, :]), axis=1)]
    return np.array([tuple(normals[i]) for i in j])


def _free_normals(P, T):
    """Không có bề mặt. Curve nằm trong 1 mặt phẳng: phẳng dưới đất thì ngọc ngửa lên, còn lại thì quay ra phía lưng
    chỗ cong (như ốp mặt ngoài của vòng). Curve lượn 3 chiều: khung không xoắn, mốc là hướng lên (Z)."""
    K = len(T)
    X = P - P.mean(0)
    _u, sv, vt = np.linalg.svd(X, full_matrices=False)
    if sv[1] > sv[0] * 1e-3 and sv[2] < sv[0] * 0.02:
        m = vt[2] if vt[2][2] >= 0 else -vt[2]
        if m[2] > 0.95:
            return _unit(m - T * (T @ m)[:, None])
        N = _unit(np.cross(T, m))
        bend = np.gradient(T, axis=0)                     # vector cong chỉ vào phía lõm
        return -N if _dot(N, bend).sum() > 0 else N
    i0 = int(np.argmin(np.abs(T[:, 2])))
    n = np.array([0.0, 0.0, 1.0]) - T[i0] * T[i0, 2]
    if np.linalg.norm(n) < 1e-3:
        n = np.cross(T[i0], [1.0, 0.0, 0.0])
    N = np.empty((K, 3))
    N[i0] = _unit(n)
    for rng in (range(i0 + 1, K), range(i0 - 1, -1, -1)):
        cur = N[i0]
        for k in rng:
            cur = cur - T[k] * cur.dot(T[k])
            cur = _unit(cur) if np.linalg.norm(cur) > 1e-9 else N[i0]
            N[k] = cur
    return N


def _local_project(path, M, t, win):
    """Điểm trên path gần M[k] nhất, chỉ tìm quanh t[k]."""
    for w, n in ((win, 61), (win / 25.0, 21)):
        c = t[:, None] + np.linspace(-w, w, n)[None, :]
        if not path.closed:
            c = np.clip(c, 0.0, path.L)
        d = path.eval(c) - M[:, None, :]
        t = np.take_along_axis(c, np.argmin(_dot(d, d), axis=1)[:, None], 1)[:, 0]
    return t


def pair_rails(A, B, K):
    """Ghép 2 đường thành từng cặp điểm đối diện (nối ngang gần vuông góc) → (Pa, Pb)."""
    if A.closed != B.closed:
        raise GemError("1 đường kín, 1 đường hở: phải cùng kiểu")
    u = np.linspace(0.0, 1.0, K, endpoint=not A.closed)
    ta = u * A.L
    if A.closed:
        Pa = A.eval(ta)
        best = None
        for R in (B, B.reversed()):
            tb = R.nearest(Pa[0]) + u * R.L
            e = float(np.sqrt(((R.eval(tb) - Pa) ** 2).sum(1)).sum())
            if best is None or e < best[0]:
                best = (e, R, tb)
        _e, B, tb = best
    else:
        a0, a1, b0, b1 = A.pts[0], A.pts[-1], B.pts[0], B.pts[-1]
        if (np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1)) > (np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0)):
            B = B.reversed()
        tb = u * B.L
    ta0, tb0 = ta, tb
    for _it in range(5):
        M = (A.eval(ta) + B.eval(tb)) * 0.5
        out = []
        for path, t in ((A, ta), (B, tb)):
            q = 0.5 * (t + _local_project(path, M, t, path.L * 0.12))
            if not path.closed:
                q[0], q[-1] = 0.0, path.L
            out.append(np.maximum.accumulate(q))
        ta, tb = out
    for t, L in ((ta, A.L), (tb, B.L)):
        if (np.diff(t) < 1e-3 * L / K).mean() > 0.1:      # ghép hỏng (2 đường quá khác nhau) → chia theo tỉ lệ
            ta, tb = ta0, tb0
            break
    if len(A.cum) + len(B.cum) <= 900:                    # thêm đúng các đỉnh gốc 2 bên để lưới không cắt góc
        idx = np.arange(K, dtype=float)
        if A.closed:
            idx, ta, tb = np.append(idx, K), np.append(ta, ta[0] + A.L), np.append(tb, tb[0] + B.L)
        own = []
        for path, t in ((A, ta), (B, tb)):
            v = path.cum[:-1] if path.closed else path.cum
            own.append(np.interp(t[0] + np.mod(v - t[0], path.L) if path.closed else v, t, idx))
        own = np.sort(np.concatenate(own))
        own = own[np.concatenate([[True], np.diff(own) > 0.05])]
        near = np.abs(idx[:K, None] - own[None, :]).min(1)
        k = np.sort(np.concatenate([idx[:K][near > 0.3], own]))
        if not A.closed:
            k[0], k[-1] = 0.0, K - 1
        k = k[k < K - 0.05] if A.closed else k
        ta, tb = np.interp(k, idx, ta), np.interp(k, idx, tb)
    return A.eval(ta), B.eval(tb)


class Guide:
    """Đường tâm + lưới P / N quanh nó. s = chiều dài dọc đường tâm, y = khoảng cách ngang (dương theo N×T)."""

    def __init__(self, C, N, surf, closed, Y, rad, A=None, B=None, neg=False):
        ds = np.sqrt((np.diff(C, axis=0) ** 2).sum(1))
        keep = np.concatenate([[True], ds > max(ds.max() * 1e-6, TINY)])
        C, N = C[keep], N[keep]
        path = Path(C, closed)
        if len(path.pts) != len(C):
            raise GemError("Đường ốp bị gấp khúc / trùng điểm")
        self.closed, self.L = closed, path.L
        self.on_surface = surf is not None
        self.s = path.cum[:len(C)]
        T = path.tangent(self.s, rad * 0.5)
        K, half = len(C), 4
        self.y = np.linspace(-Y, Y, 2 * half + 1)
        self.P = np.empty((K, 2 * half + 1, 3))
        self.N = np.empty_like(self.P)
        self.P[:, half], self.N[:, half] = C, N
        for k in range(K):
            p, n, t = Vector(C[k]), Vector(N[k]), Vector(T[k])
            for sg in (1, -1):
                for j, (q, m) in enumerate(_march(surf, p, n, t, Y * sg, half)):
                    self.P[k, half + sg * (j + 1)] = q
                    self.N[k, half + sg * (j + 1)] = m
        self.W = self.FP = self.FN = None
        self._ab = None
        if A is not None:
            A, B = A[keep], B[keep]
            self.W = np.sqrt(((B - A) ** 2).sum(1))
            self._ab = (A, B, N, surf, neg)
        if neg:                                           # ốp sang mặt kia: N đảo thì N×T cũng đảo
            self.P, self.N = self.P[:, ::-1], -self.N[:, ::-1]
        d = min(rad * 0.5, self.L * 0.25)
        self.T0 = _unit(path.eval(d) - path.eval(0.0))
        self.T1 = _unit(path.eval(self.L) - path.eval(self.L - d)) if not closed else self.T0
        if closed:
            self.s = np.append(self.s, self.L)
            self.P = np.concatenate([self.P, self.P[:1]])
            self.N = np.concatenate([self.N, self.N[:1]])
            if self.W is not None:
                self.W = np.append(self.W, self.W[:1])

    def _row(self, s):
        """→ (chỉ số hàng, trọng số, phần vượt 2 đầu)."""
        over = np.zeros_like(s)
        if self.closed:
            s = np.mod(s, self.L)
        else:
            c = np.clip(s, 0.0, self.L)
            over, s = s - c, c
        i = np.clip(np.searchsorted(self.s, s, 'right') - 1, 0, len(self.s) - 2)
        return i, (s - self.s[i]) / np.maximum(self.s[i + 1] - self.s[i], TINY), over

    def _grid(self, G, i, w, j, v):
        w, v = w[..., None], v[..., None]
        return (G[i, j] * (1 - w) + G[i + 1, j] * w) * (1 - v) + (G[i, j + 1] * (1 - w) + G[i + 1, j + 1] * w) * v

    def at(self, s, y, frac=False):
        """Vị trí + pháp tuyến trên mặt tại (s, y). frac: y = tỉ lệ 0..1 từ đường này sang đường kia."""
        s, y = np.broadcast_arrays(np.asarray(s, dtype=float), np.asarray(y, dtype=float))
        i, w, over = self._row(s)
        cols, GP, GN = (self.fy, self.FP, self.FN) if frac else (self.y, self.P, self.N)
        j = np.clip(np.searchsorted(cols, y, 'right') - 1, 0, len(cols) - 2)
        v = (y - cols[j]) / (cols[j + 1] - cols[j])
        P = self._grid(GP, i, w, j, v)
        N = _unit(self._grid(GN, i, w, j, np.clip(v, 0.0, 1.0)))
        if np.any(over):
            P = P + np.where((over < 0)[..., None], self.T0, self.T1) * over[..., None]
        return P, N

    def near(self, s, reach):
        """Các hàng lưới nằm trong đoạn s ± reach → (P (n, hàng, cột, 3), hàng nào dùng được)."""
        K = len(self.s) - (1 if self.closed else 0)
        row = self.s[:K]
        if self.closed:
            s, row = np.mod(s, self.L), np.concatenate([row - self.L, row, row + self.L])
        a, b = np.searchsorted(row, s - reach), np.searchsorted(row, s + reach)
        i = a[:, None] + np.arange(max(int((b - a).max()), 1))
        return self.P[np.minimum(i, len(row) - 1) % K], i < b[:, None]

    def width(self, s):
        i, w, _o = self._row(np.asarray(s, dtype=float))
        return self.W[i] * (1 - w) + self.W[i + 1] * w

    def build_frac(self):
        """Lưới từ đường này sang đường kia (dùng khi vừa biến dạng vừa khít 2 đường)."""
        if self.FP is not None:
            return
        A, B, N, surf, neg = self._ab
        J = 9
        self.fy = np.linspace(0.0, 1.0, J)
        P = A[:, None] * (1 - self.fy[None, :, None]) + B[:, None] * self.fy[None, :, None]
        G = np.repeat(N[:, None], J, axis=1)
        if surf:
            for k in range(len(A)):
                n, wd = Vector(N[k]), float(np.linalg.norm(B[k] - A[k]))
                for j in range(J):
                    h = surf.hit(Vector(P[k, j]), n, wd + surf.eps)
                    if h:
                        P[k, j], G[k, j] = h
                    elif 0 < j:
                        G[k, j] = G[k, j - 1]
        if neg:
            P, G = P[:, ::-1], -G[:, ::-1]
        if self.closed:
            P, G = np.concatenate([P, P[:1]]), np.concatenate([G, G[:1]])
        self.FP, self.FN = P, G


def _trim_offset(C, P):
    """Lệch ngang ở góc gắt làm đường tâm thắt nút: bỏ các điểm nằm gần đường gốc hơn độ lệch của chính nó."""
    d0 = np.sqrt(((C - P) ** 2).sum(1))
    keep = np.empty(len(C), bool)
    for a in range(0, len(C), 200):
        d = np.sqrt(((C[a:a + 200, None] - P[None]) ** 2).sum(2)).min(1)
        keep[a:a + 200] = d >= d0[a:a + 200] * 0.97
    return keep if keep.sum() >= 4 else np.ones(len(C), bool)


def guide_one(rail, surf, offset, flip, Y, rad):
    """offset > 0 = vào phía trong mặt (với đường ở mép / cạnh cứng)."""
    t = rail.samples(rad / 5.0)
    P, T = rail.eval(t), rail.tangent(t, rad * 0.5)
    neg = flip
    if surf is None:
        N, inward = _free_normals(P, T), 1
    else:
        kind, P, N, inward, N2 = _classify_rail(surf, P, T, max(rad * 0.05, surf.eps * 20))
        if kind == 'SHARP' and flip:                      # cạnh cứng: Lật mặt = sang mặt bên kia của cạnh
            N, inward, neg = N2, -inward, False
    C = P
    if abs(offset) > 1e-9:
        steps = int(np.clip(math.ceil(abs(offset) / (rad * 0.25)), 1, 12))
        C = P.copy()
        N = N.copy()
        for k in range(len(P)):
            C[k], N[k] = _march(surf, Vector(P[k]), Vector(N[k]), Vector(T[k]), offset * inward, steps)[-1]
        keep = _trim_offset(C, P)
        C, N = C[keep], N[keep]
    return Guide(C, N, surf, rail.closed, Y, rad, neg=neg)


def guide_two(ra, rb, surf, mix, flip, Y, rad):
    K = int(np.clip(math.ceil(max(ra.L, rb.L) / (rad / 5.0)), 64, 900))
    A, B = pair_rails(ra, rb, K)
    K = len(A)
    C = A * (1 - mix) + B * mix
    mid = Path((A + B) * 0.5, ra.closed)
    T = mid.tangent(mid.cum[:len(mid.pts)], rad * 0.5)
    if len(T) != K:
        raise GemError("2 đường trùng nhau hoặc bị gấp khúc")
    side = B - A
    wd = np.sqrt((side * side).sum(1))
    if wd.max() < TINY:
        raise GemError("2 đường trùng nhau")
    side = _unit(side - T * _dot(side, T)[:, None])
    N = np.cross(T, side)                                 # N × T = side
    if surf is None:
        if N[:, 2].mean() < -1e-6:
            N, A, B = -N, B, A
    else:
        vote = 0.0
        for k in np.unique(np.linspace(0, K - 1, 40).astype(int)):
            d = max(wd[k] * 0.03, surf.eps * 20)
            for p, sg in ((A[k], 1.0), (B[k], -1.0)):
                r = surf.nearest(Vector(p + side[k] * d * sg), d * 0.35)
                if r:
                    vote += float(np.dot(r[1], N[k]))
        if abs(vote) < 1e-6:
            for k in range(0, K, max(1, K // 40)):
                r = surf.nearest(Vector(C[k]))
                vote += float(np.dot(r[1], N[k])) if r else 0.0
        if vote < 0:
            N, A, B = -N, B, A
        N = N.copy()
        for k in range(K):
            p, n = Vector(C[k]), Vector(N[k])
            h = surf.hit(p, n, wd[k] + surf.eps)
            if h is None:
                r = surf.nearest(p, wd[k])
                h = r[:2] if r and r[1].dot(n) > 0.1 else None
            if h:
                C[k], N[k] = h
    return Guide(C, N, surf, ra.closed, Y, rad, A, B, neg=flip)


# =====================================================================
# Viên ngọc: tìm mặt đáy, hướng dọc, bao lồi
# =====================================================================
def _fib_dirs(n):
    i = np.arange(n) + 0.5
    ph, th = np.arccos(1 - 2 * i / n), math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)


_DIRS = _fib_dirs(260)


def _support(P, dirs):
    return P[np.unique(np.argmax(P @ dirs.T, axis=0))]


def _hull_planes(P):
    """Bao lồi → list (pháp tuyến ra ngoài, diện tích) đã gộp các mặt cùng hướng."""
    if len(P) > 3000:
        P = _support(P, _fib_dirs(1500))
    bm = bmesh.new()
    try:
        for p in P:
            bm.verts.new(p)
        r = bmesh.ops.convex_hull(bm, input=bm.verts, use_existing_faces=False)
        faces = [g for g in r["geom"] if isinstance(g, bmesh.types.BMFace)]
        ctr = P.mean(0)
        out = []
        data = []
        for f in faces:
            n, a = np.array(f.normal), f.calc_area()
            if np.dot(n, np.array(f.verts[0].co) - ctr) < 0:
                n = -n
            data.append((a, n))
        for a, n in sorted(data, key=lambda x: -x[0]):
            for g in out:
                if np.dot(g[0], n) > 0.9994:
                    g[1] += a
                    break
            else:
                out.append([n, a])
        return out
    finally:
        bm.free()


def _hull2d(P2):
    P2 = np.asarray(P2, dtype=float)
    if len(P2) < 3:
        return P2
    idx = convex_hull_2d([Vector(p) for p in P2])
    return P2[idx] if len(idx) else P2


def _area2d(H):
    x, y = H[:, 0], H[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _moments2d(H):
    """Trọng tâm + ma trận phân bố diện tích của đa giác lồi."""
    o = H.mean(0)
    P, Q = H - o, np.roll(H, -1, axis=0) - o
    a = 0.5 * np.abs(P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0])
    A = max(float(a.sum()), 1e-30)
    c = ((P + Q) / 3 * a[:, None]).sum(0) / A
    P, Q, O = P - c, Q - c, np.broadcast_to(-c, P.shape)
    S = P + Q + O
    J = sum(np.einsum('i,ij,ik->jk', a, X, X) for X in (P, Q, O, S)) / 12.0 / A
    return o + c, J


def _plane_axes(u):
    a = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.8 else [0.0, 1.0, 0.0])
    a = _unit(a)
    return a, np.cross(u, a)


def _axis_vec(keep):
    """Trục thế giới đang giữ thẳng ('NONE' thì mốc hướng lên vẫn là Z)."""
    return np.eye(3)['XYZ'.index(keep) if keep in 'XYZ' else 2]


class Gem:
    def __init__(self, ob, me, up_axis, stand=''):
        M3 = np.array(ob.matrix_world, dtype=float)[:3, :3]
        nv = len(me.vertices)
        if nv < 3 or not len(me.polygons):
            raise GemError(f"'{ob.name}' không có mặt nào")
        V = _read(me.vertices, "co", nv * 3).reshape(-1, 3).astype(float) @ M3.T
        self.M3 = M3
        self.nv = nv
        size = float(np.linalg.norm(np.ptp(V, axis=0)))
        if size < TINY:
            raise GemError(f"'{ob.name}' có kích thước bằng 0")
        axes = _unit(M3.T)                                # hàng i = trục local i trong World
        self.sheared = bool(np.abs(axes @ axes.T - np.eye(3)).max() > 1e-4)
        self.pointed = False
        self._planes = None
        if up_axis == 'AUTO' and stand:                   # hàng rào: giữ y như đang đứng trong scene
            u = _axis_vec(stand)
        elif up_axis == 'AUTO':
            u = self._auto_up(V, axes, me, size)
        else:
            u = axes['XYZ'.index(up_axis[-1])] * (-1.0 if up_axis[0] == '-' else 1.0)
        a = (self._stand_along if stand else self._auto_along)(V, axes, u)
        self.R = np.stack([a, np.cross(u, a), u])         # World → (dọc, ngang, lên)
        Q = V @ self.R.T
        lo, hi = Q.min(0), Q.max(0)
        self.c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        self.V = Q - self.c
        self.h = float(hi[2] - lo[2])
        self.rad = float(np.sqrt((self.V[:, :2] ** 2).sum(1)).max())
        self.hull = _support(self.V, _DIRS)
        base = self.V[self.V[:, 2] <= max(self.h * 0.02, size * 1e-5)]
        H = _hull2d(np.unique(np.round(base[:, :2], 9), axis=0))
        if len(H) >= 3:
            n = max(1, 24 // len(H))
            w = np.linspace(0, 1, n, endpoint=False)[None, :, None]
            H = (H[:, None] * (1 - w) + np.roll(H, -1, axis=0)[:, None] * w).reshape(-1, 2)
        flat = lambda P: np.column_stack([P, np.zeros(len(P))])
        self.rim = flat(H)                                # mép đáy: để hạ cho kín mép
        self.touch = np.vstack([flat(H), _support(self.V, _DIRS[::4])])      # mép + góc có thể tì lên mặt
        # viên đáy nhọn (kim cương): hạ xuống tới vành rộng nhất
        self.auto_depth = 0.0
        if self.pointed and self.h > 0:
            r = np.sqrt((self.V[:, :2] ** 2).sum(1))
            self.auto_depth = float(np.median(self.V[r > r.max() * 0.98, 2])) / self.h * 100.0

    def _auto_up(self, V, axes, me, size):
        z = axes[2]
        sv = np.linalg.svd(_support(V, _DIRS) - V.mean(0), full_matrices=False)
        if sv[1][2] < size * 1e-4:                        # phẳng lì: theo pháp tuyến mặt
            n = sv[2][2]
            fn = np.array([tuple(p.normal) for p in list(me.polygons)[:200]]).sum(0) @ np.linalg.inv(self.M3)
            return -n if np.dot(n, fn) < 0 else n
        planes = _hull_planes(V)
        if not planes:
            return z
        amax = max(p[1] for p in planes)
        n, a = max((p for p in planes if p[1] > amax * 0.97), key=lambda p: -np.dot(p[0], z))   # hoà thì đáy là -Z
        e1, e2 = _plane_axes(n)
        ratio = a / max(_area2d(_hull2d(np.stack([V @ e1, V @ e2], 1))), 1e-20)
        if ratio > 0.55:
            return -n                                     # mặt phẳng lớn nhất là đáy
        if ratio > 0.15:
            self.pointed = True
            return n                                      # kim cương: mặt phẳng lớn nhất là mặt trên
        return z

    def planes(self):
        """Các mặt của bao lồi → (pháp tuyến ra ngoài, khoảng cách): điểm p nằm trong viên khi n·p <= d với mọi mặt."""
        if self._planes is None:
            if self.h > self.rad * 1e-3:
                top = sorted(_hull_planes(self.V), key=lambda x: -x[1])[:60]
                n = np.array([p[0] for p in top])
            else:                                         # miếng phẳng
                H = _hull2d(self.V[:, :2])
                e = _unit(np.roll(H, -1, axis=0) - H)
                o = np.column_stack([e[:, 1], -e[:, 0]])
                o *= np.sign(_dot(H - H.mean(0), o))[:, None]
                n = np.vstack([np.column_stack([o, np.zeros(len(o))]), [(0, 0, 1), (0, 0, -1)]])
            self._planes = n, (self.V @ n.T).max(0)
        return self._planes

    @staticmethod
    def _stand_along(V, axes, u):
        """Chiều dài của tấm rào: theo trục của object / trục thế giới; mesh vẽ xéo hẳn thì theo khung ôm nhỏ nhất."""
        e1, e2 = _plane_axes(u)
        H = _hull2d(np.stack([V @ e1, V @ e2], 1))
        own = np.array([(d @ e1, d @ e2) for d in np.vstack([axes, np.eye(3)])])
        own = own[np.sqrt((own ** 2).sum(1)) > 0.5]
        edge = np.roll(H, -1, axis=0) - H                 # Blender 4.5 trả cả điểm trùng → có cạnh dài 0
        ln = np.sqrt((edge ** 2).sum(1))
        edge = edge[ln > ln.max() * 1e-4] if ln.max() > 0 else own

        def best(D):
            D = _unit(D)
            w, h = np.ptp(H @ D.T, axis=0), np.ptp(H @ np.stack([-D[:, 1], D[:, 0]]), axis=0)
            i = int(np.argmin(w * h))
            return w[i] * h[i], D[i] if w[i] >= h[i] * 0.98 else np.array([-D[i, 1], D[i, 0]])
        (area, a), (amin, b) = best(own), best(edge)
        if area > amin * 1.1 + float(np.ptp(H, axis=0).max()) ** 2 * 1e-4:
            a = b
        a = e1 * a[0] + e2 * a[1]
        k = int(np.argmax(np.abs(axes @ a)))
        return a if np.dot(axes[k], a) >= 0 else -a

    @staticmethod
    def _auto_along(V, axes, u):
        """Hướng dọc của viên = trục đối xứng (thoi: đường chéo, chữ nhật: song song cạnh, giọt nước: trục giữa).
        Nhiều trục (vuông, lục giác, tròn) → trục có khung ôm nhỏ nhất, gần bằng nhau thì theo trục sẵn có của object.
        Không đối xứng → trục chính của hình. Chiều dài hơn nằm dọc đường."""
        e1, e2 = _plane_axes(u)
        H = _hull2d(np.stack([V @ e1, V @ e2], 1))
        if len(H) >= 3:
            ctr, J = _moments2d(H)
            H = H - ctr
        else:
            J = np.eye(2)
        size = float(np.sqrt((H * H).sum(1)).max())
        cand = []
        for ax in axes:
            p = np.array([np.dot(ax, e1), np.dot(ax, e2)])
            if np.linalg.norm(p) > 0.5:
                cand.append(math.atan2(p[1], p[0]))
        nax = len(cand)
        ev, evec = np.linalg.eigh(J)                      # trục chính: chiều hình trải dài nhất
        main = math.atan2(evec[1, 1], evec[0, 1])
        d = np.roll(H, -1, axis=0) - H
        cand += [main] + np.arctan2(d[:, 1], d[:, 0]).tolist() + np.arctan2(H[:, 1], H[:, 0]).tolist()
        th = np.array(cand)
        X, Y = H @ np.stack([np.cos(th), np.sin(th)]), H @ np.stack([-np.sin(th), np.cos(th)])
        w, h = np.ptp(X, axis=0), np.ptp(Y, axis=0)
        # lệch đối xứng: tầm với của hình ở 2 phía của trục phải bằng nhau
        dl = np.radians(np.arange(2.0, 180.0, 4.0))
        reach = lambda a: np.max(H[:, :1] * np.cos(a).ravel() + H[:, 1:] * np.sin(a).ravel(), axis=0).reshape(a.shape)
        err = np.abs(reach(th[:, None] + dl) - reach(th[:, None] - dl)).max(1) / max(size, TINY)
        ok = np.nonzero(err < 0.02)[0]
        if not len(ok):
            ok = np.array([nax]) if ev[1] > ev[0] * 1.15 else np.arange(len(th))
        area = w * h
        i = int(ok[np.argmin(area[ok])])
        near = [int(k) for k in ok if k < nax and area[k] <= area[i] * 1.015]
        if near:
            i = near[0]
        a = th[i] if w[i] >= h[i] * 0.98 else th[i] + math.pi / 2
        a = e1 * math.cos(a) + e2 * math.sin(a)
        k = int(np.argmax(np.abs(axes @ a)))
        return a if np.dot(axes[k], a) >= 0 else -a


# =====================================================================
# Rải viên
# =====================================================================
class Layout:
    """Tính vị trí từng viên. Kết quả: s, O (tâm đáy), T, S, N, k (cỡ), gap (khe hở từng cặp)."""

    def __init__(self, st, gem, guide):
        self.g, self.gem = guide, gem
        self.closed = self.slides = guide.closed
        self.deform = st.deform
        self.R3 = gem_rot(st)
        self.H = gem.hull @ self.R3.T
        self.xmin, self.xmax = float(self.H[:, 0].min()), float(self.H[:, 0].max())
        self.ymin, self.ymax = float(self.H[:, 1].min()), float(self.H[:, 1].max())
        self.gw = max(self.ymax - self.ymin, TINY)
        self.fit = bool(st.fit and guide.W is not None)
        self.size = st.size
        self.ratio = st.fit_ratio / 100.0
        self.lift = -st.depth / 100.0 * max(gem.h, gem.rad * 0.1)
        self.seal = st.seal
        self.touch = None                                 # không có mặt / đang uốn: đáy nằm ngay trên đường
        if guide.on_surface and not self.deform:
            self.touch = (gem.rim if st.seal else gem.touch) @ self.R3.T
        self.limit = 0
        L = guide.L
        self.lo, self.hi = (0.0, L) if guide.closed else (L * st.start / 100.0, L * (1.0 - st.end / 100.0))
        if self.hi <= self.lo:
            raise GemError("Chừa đầu + Chừa cuối đã hết chiều dài đường")
        km = float(np.median(self.scale(np.linspace(self.lo, self.hi, 33))))
        self.len = (self.xmax - self.xmin) * km           # chiều dài viên dọc đường
        self.tol = self.len * 1e-3
        self.pmin = self.len * 0.03
        n, gap, slide = max(1, min(st.count, MAX_GEMS)), st.gap, st.slide / 100.0
        self.s = self._closed(st.dist, n, gap, slide) if guide.closed else self._open(st.dist, n, gap, slide)
        self.frames(self.s)
        self.gap = self.gaps(self.s, guide.closed and len(self.s) > 1)
        self.kx = np.ones(len(self.s))

    def scale(self, s):
        s = np.asarray(s, dtype=float)
        if self.fit:
            return self.g.width(s) * self.ratio / self.gw
        return np.full(s.shape, self.size)

    def frames(self, s):
        k = self.scale(s)
        hl, hw = k * (self.xmax - self.xmin) / 2, k * self.gw / 2
        mid = k * (self.xmax + self.xmin) / 2
        C, _n = self.g.at(s, 0.0)
        T = _unit(self.g.at(s + mid + hl, 0.0)[0] - self.g.at(s + mid - hl, 0.0)[0])
        X, Y = np.meshgrid([-0.8, -0.4, 0.0, 0.4, 0.8], [-0.6, 0.0, 0.6])
        N = self.g.at((s + mid)[:, None] + hl[:, None] * X.ravel(), hw[:, None] * Y.ravel())[1].mean(1)
        N = _unit(N - T * _dot(N, T)[:, None])
        S = np.cross(N, T)
        O = C
        if self.touch is not None:
            # Mặc định: đặt viên vừa chạm chỗ cao nhất của mặt (không lún). Kín mép: hạ tới khi mép đáy hết hở
            x, y, z = (self.touch[None, :, i] * k[:, None] for i in range(3))
            Q = C[:, None] + x[..., None] * T[:, None] + y[..., None] * S[:, None] + z[..., None] * N[:, None]
            D = _dot(Q - self.g.at(s[:, None] + x, y)[0], N[:, None])
            up = -D.max(1) if self.seal else np.maximum(-D.min(1), self._bulge(s + mid, hl, C, T, S, N, k))
            O = C + N * up[:, None]
        self.O = O + N * (self.lift * k)[:, None]         # tâm đáy viên
        self.T, self.S, self.N, self.k = T, S, N, k
        return self.O, T, S, N, k

    def _bulge(self, s, hl, C, T, S, N, k):
        """Mặt (từng nếp gấp của nó) lấn vào thân viên bao nhiêu → phải nhấc viên lên chừng đó."""
        P, ok = self.g.near(s, hl * 1.02)
        V = (P - C[:, None, None]) / k[:, None, None, None]
        x, y, z = (np.einsum('nmjc,nc->nmj', V, A) for A in (T, S, N))
        n, d = self.gem.planes()
        n = n @ self.R3.T
        lo, hi = np.full(x.shape, -np.inf), np.full(x.shape, np.inf)
        ok = np.broadcast_to(ok[..., None], x.shape).copy()
        for (a, b, c), e in zip(n, d):
            r = e - a * x - b * y
            if c < -1e-5:
                lo = np.maximum(lo, r / c)
            elif c > 1e-5:
                hi = np.minimum(hi, r / c)
            else:
                ok &= r >= 0
        pen = np.where(ok & (lo <= hi + 1e-9), z - lo, -np.inf)
        return pen.reshape(len(k), -1).max(1) * k

    def gaps(self, s, wrap=False):
        """Khe hở thật giữa viên i và i+1 (âm = đâm nhau)."""
        if len(s) < 2:
            return np.array([self.g.L - self.len]) if wrap else np.empty(0)
        k = self.scale(s)
        if self.deform:
            nxt, kn = (np.append(s[1:], s[0] + self.g.L), np.roll(k, -1)) if wrap else (s[1:], k[1:])
            m = len(nxt)
            return nxt - s[:m] - k[:m] * self.xmax + kn * self.xmin
        O, T, S, N, k = self.frames(s)
        H = self.H * k[:, None, None]
        W = O[:, None] + H[..., :1] * T[:, None] + H[..., 1:2] * S[:, None] + H[..., 2:] * N[:, None]
        if wrap:
            W2, T2, W1, T1 = np.roll(W, -1, axis=0), np.roll(T, -1, axis=0), W, T
        else:
            W2, T2, W1, T1 = W[1:], T[1:], W[:-1], T[:-1]
        D = _unit(T1 + T2)[:, None]
        return _dot(W2, D).min(1) - _dot(W1, D).max(1)

    def _chain(self, n, start, gap):
        """n viên nối nhau từ start, khe hở mỗi cặp = gap."""
        p = np.full(max(n - 1, 0), max(self.len + gap, self.pmin))
        for _it in range(8):
            s = start + np.concatenate([[0.0], np.cumsum(p)])
            if n < 2:
                break
            e = gap - self.gaps(s)
            p = np.maximum(p + e, self.pmin)
            if np.abs(e).max() < self.tol * 0.05:
                break
        return start + np.concatenate([[0.0], np.cumsum(p)])

    def _ends(self):
        """Vị trí tâm viên đầu / cuối sao cho cả viên nằm gọn trong đoạn được phép."""
        a, b = self.lo, self.hi
        for _it in range(3):
            a = self.lo - self.xmin * float(self.scale(min(max(a, self.lo), self.hi)))
            b = self.hi - self.xmax * float(self.scale(min(max(b, self.lo), self.hi)))
        return a, b

    def _fit_open(self, s, b):
        return int((s <= b + self.tol).sum())

    def _open(self, dist, n, gap, slide):
        a, b = self._ends()
        if b <= a:
            return np.array([(a + b) / 2])                # viên dài hơn đường: đặt 1 viên ở giữa
        cap = lambda g: int(min(MAX_GEMS, (b - a) / max(self.len * 0.7 + g, self.pmin) + 3))
        if dist == 'COUNT':
            if n == 1:
                return np.array([(a + b) / 2])
            D = b - a
            p = np.full(n - 1, D / (n - 1))
            for _it in range(12):
                e = self.gaps(a + np.concatenate([[0.0], np.cumsum(p)]))
                e = e.mean() - e
                p = np.maximum(p + e * 0.9, D / (n - 1) * 0.05)
                p *= D / p.sum()
                if np.abs(e).max() < self.tol * 0.1:
                    break
            s = a + np.concatenate([[0.0], np.cumsum(p)])
            if self.gaps(s).min() < -self.tol:
                self.limit = self._fit_open(self._chain(cap(0.0), a, 0.0), b)
            return s
        s = self._chain(cap(gap), a, gap)
        fit = max(1, self._fit_open(s, b))
        if dist == 'GAP':
            rest, pitch = max(b - s[fit - 1], 0.0), max(self.len + gap, self.pmin)
            ph = rest / 2
            if abs(slide) > 1e-9:
                ph = (ph + slide * pitch) % pitch
            s = self._chain(min(fit + 1, MAX_GEMS), a + ph, gap)
            return s[:max(1, self._fit_open(s, b))]
        if n > fit:
            self.limit, n = fit, fit
        s = s[:n]
        for _it in range(4):                              # chỗ cong khác nhau thì dãy dài ngắn khác nhau → lặp lại
            s = self._chain(n, a + max(b - a - (s[-1] - s[0]), 0.0) * (0.5 + slide / 2), gap)
        return s

    def _even(self, n, s0):
        """n viên cách đều quanh vòng kín."""
        L = self.g.L
        p = np.full(n, L / n)
        for _it in range(12):
            s = s0 + np.concatenate([[0.0], np.cumsum(p[:-1])])
            g = self.gaps(s, True)
            e = g.mean() - g
            if n < 2 or np.abs(e).max() < self.tol * 0.1:
                break
            p = np.maximum(p + e * 0.9, L / n * 0.05)
            p *= L / p.sum()
        return s, float(g.min())

    def _closed(self, dist, n, gap, slide):
        L = self.g.L
        s0 = slide * L / 2

        def most(g):
            m = int(np.clip(L / max(self.len + g, self.pmin), 1, MAX_GEMS))
            while m > 1 and self._even(m, s0)[1] < g - self.tol:
                m -= max(1, m // 60)
            while m < MAX_GEMS and self._even(m + 1, s0)[1] >= g - self.tol:
                m += 1
            return m
        if dist == 'COUNT':
            s, g = self._even(n, s0)
            if g < -self.tol:
                self.limit = most(0.0)
            return s
        m = most(gap)
        if dist == 'GAP':
            return self._even(m, s0)[0]
        if n > m:
            self.limit, n = m, m
        return self._even(n, s0)[0] if n == m else self._chain(n, s0, gap)

    def cuts(self):
        """Biến dạng: cần cắt viên thành mấy lát (dọc, ngang) để ôm được mặt cong → (số nhát dọc, số nhát ngang)."""
        out = []
        hl, hw = self.k * (self.xmax - self.xmin) / 2, self.k * self.gw / 2
        u = np.linspace(-1, 1, 7)[None]
        for x, y in ((hl[:, None] * u, 0.0 * u), (0.0 * u, hw[:, None] * u)):
            N = self.g.at(self.s[:, None] + x, y)[1]
            a = np.arccos(np.clip(_dot(N[:, 1:], N[:, :-1]), -1.0, 1.0)).sum(1).max()
            out.append(0 if a < math.radians(1.5) else min(24, math.ceil(a / math.radians(8.0))))
        return tuple(out)

    def bent(self, V):
        """Biến dạng: từng đỉnh đi theo mặt → (n, số đỉnh, 3). V: đỉnh viên theo (dọc, ngang, lên)."""
        k = self.k[:, None]
        s = self.s[:, None] + V[None, :, 0] * k
        if self.fit:
            self.g.build_frac()
            y = 0.5 + (V[:, 1] - (self.ymin + self.ymax) / 2) / self.gw * self.ratio
            P, N = self.g.at(s, np.broadcast_to(y, s.shape), frac=True)
        else:
            P, N = self.g.at(s, V[None, :, 1] * k)
        return P + N * ((V[None, :, 2] + self.lift) * k)[..., None]


# =====================================================================
# Hàng rào
# =====================================================================
class FenceRail:
    """1 đường đặt hàng rào. Tham số t = chiều dài đo trên mặt phẳng vuông góc với trục đang giữ thẳng (U),
    nên đường lên dốc mấy thì tấm rào vẫn nối đúng nhau. U = None: đo chiều dài thật."""

    def __init__(self, path, U, off):
        P = path.Q
        if abs(off) > 1e-9:
            P = self._offset(P, path.closed, _axis_vec('Z') if U is None else U, off)
        self.P, self.U, self.closed = P, U, path.closed
        self.F = P if U is None else P - np.outer(P @ U, U)
        d = self.F[1:] - self.F[:-1]
        seg = np.sqrt((d * d).sum(1))
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.L = float(self.cum[-1])
        if self.L < path.L * 1e-3:
            raise GemError("Đường chạy dọc theo đúng trục đang giữ thẳng, đổi sang trục khác")
        ok = np.nonzero(seg > self.L * 1e-7)[0]           # bỏ các đoạn dựng đứng
        u = d[ok] / seg[ok, None]
        turn = np.arccos(np.clip(_dot(u, np.roll(u, 1, axis=0)), -1.0, 1.0))
        if not self.closed:
            turn[0] = 0.0
        self.corners = [(float(a), float(self.cum[k])) for a, k in zip(turn, ok) if a > FENCE_CORNER]

    @staticmethod
    def _offset(P, closed, U, off):
        """Dời đường sang ngang, giữ góc nhọn; bỏ khúc bị thắt nút ở chỗ cua gắt."""
        d = P[1:] - P[:-1]
        d = d - np.outer(d @ U, U)
        ln = np.sqrt((d * d).sum(1))
        good = np.nonzero(ln > ln.max() * 1e-6)[0]
        n = np.cross(U, d[good] / ln[good, None])[np.clip(np.searchsorted(good, np.arange(len(d))), 0, len(good) - 1)]
        a = np.vstack([n[-1:] if closed else n[:1], n])   # pháp tuyến đoạn trước / đoạn sau mỗi đỉnh
        b = np.vstack([n, n[:1] if closed else n[-1:]])
        C = P + (a + b) / np.maximum(1.0 + _dot(a, b), 0.15)[:, None] * off
        A, D = P[:-1] - np.outer(P[:-1] @ U, U), d
        Cf = C - np.outer(C @ U, U)
        keep = np.empty(len(C), bool)
        for i in range(0, len(C), 200):
            v = Cf[i:i + 200, None] - A[None]
            w = np.clip((v * D[None]).sum(2) / np.maximum(ln * ln, TINY), 0.0, 1.0)
            v = v - w[..., None] * D[None]
            keep[i:i + 200] = np.sqrt((v * v).sum(2)).min(1) >= abs(off) * 0.97
        C = C[keep]
        if len(C) < 3 and not keep.all():
            raise GemError("Lệch ngang quá nhiều so với chỗ cua của đường")
        return np.vstack([C, C[:1]]) if closed and not (keep[0] and keep[-1]) else C

    def at(self, t, flat=False):
        t = np.mod(t, self.L) if self.closed else np.clip(t, 0.0, self.L)
        G = self.F if flat else self.P
        return np.stack([np.interp(t, self.cum, G[:, i]) for i in range(3)], -1)

    def along(self, t, d, sec):
        """Vị trí + hướng tại t, không nhìn qua khỏi 2 đầu đoạn (ra ngoài đoạn thì kéo thẳng tiếp)."""
        if sec.loop:
            return self.at(t), _unit(self.at(t + d, True) - self.at(t - d, True))
        c = np.clip(t, sec.a, sec.b)
        lo, hi = np.maximum(c - d, sec.a), np.minimum(c + d, sec.b)
        P, over = self.at(c), (t - c)[..., None]
        T = self.at(hi, True) - self.at(lo, True)
        D = (self.at(hi) - self.at(lo)) / np.maximum(hi - lo, TINY)[..., None]
        return P + D * over, _unit(T)


class _Sec:
    """Đoạn đường giữa 2 góc: từ a tới b. loop = cả vòng kín, không có góc nào."""
    __slots__ = ("rail", "ri", "a", "b", "loop")

    def __init__(self, rail, ri, a, b, loop=False):
        self.rail, self.ri, self.a, self.b, self.loop = rail, ri, a, b, loop


class Fence:
    """Rải tấm / cọc. Cùng giao diện với Layout: s, O, T, S, N, k, kx (co giãn chiều dài), gap, cuts(), bent()."""

    def __init__(self, st, gem, rails):
        self.gem, self.rails = gem, rails
        self.keep = st.keep
        self.U = _axis_vec(st.keep)
        self.R3 = gem_rot(st)
        H = gem.hull @ self.R3.T
        self.xmin, self.xmax = float(H[:, 0].min()), float(H[:, 0].max())
        self.ymin, self.ymax = float(H[:, 1].min()), float(H[:, 1].max())
        self.size = st.size
        self.lift = -st.depth / 100.0 * max(gem.h, gem.rad * 0.1)
        self.w = w = max((self.xmax - self.xmin) * st.size, TINY)
        self.post = st.kind == 'POST'
        # điểm của object nằm đúng trên đường, trong toạ độ (dọc, ngang, lên) tính từ tâm đáy
        o, lo, hi = -gem.c, gem.V.min(0), gem.V.max(0)
        tol = float(np.linalg.norm(hi - lo)) * 0.1
        self.far = st.anchor == 'ORIGIN' and bool(np.any(o < lo - tol) or np.any(o > hi + tol))
        self.pin = self.R3 @ o * st.size if st.anchor == 'ORIGIN' and not self.far else np.zeros(3)
        self.tol, self.limit = w * 1e-3, 0
        self.closed = all(r.closed for r in rails)
        gap = max(st.gap, -0.9 * w)                       # âm: 2 tấm gối lên nhau (vd chung 1 cây cọc)
        count = max(1, min(st.count, MAX_GEMS)) if st.dist == 'COUNT' else 0
        fill = st.fill and not self.post
        slide = st.slide / 100.0

        self.span = [(0.0, r.L) if r.closed else (r.L * st.start / 100.0, r.L * (1.0 - st.end / 100.0)) for r in rails]
        if any(b <= a for a, b in self.span):
            raise GemError("Chừa đầu + Chừa cuối đã hết chiều dài đường")
        if count and not self.post and count < len(rails):     # ít tấm hơn số đường: ưu tiên đường dài
            order = sorted(range(len(rails)), key=lambda i: self.span[i][0] - self.span[i][1])[:count]
        else:
            order = list(range(len(rails)))
        opened = sum(not rails[i].closed for i in order)
        steps = max(count - opened, 1) if self.post and count else count
        secs = self._sections(order, w + gap, steps, st.corner)
        lens = [c.b - c.a for c in secs]
        exact = not count and not fill and not self.post
        self.slides = exact or any(c.loop for c in secs)
        if count:
            num = self._share(lens, steps)
        elif self.post:
            num = [max(1, int(round(ln / (w + gap)))) for ln in lens]
        elif fill:
            num = [self._best(ln, w, gap) for ln in lens]
        else:
            num = [max(1, int((ln + self.tol) / (w + gap))) for ln in lens]
        total = sum(num)
        if total > MAX_GEMS:
            raise GemError(f"Cần tới {total} {unit_name(st)}, giới hạn là {MAX_GEMS}")

        J = []
        for c, m in zip(secs, num):
            a = c.a + (slide * c.rail.L / 2 if c.loop else 0.0)
            J.append(self._walk(c, a, m, w + gap, slide) if exact else self._even(c, a, m))
        if self.post:
            if count == 1:
                c = secs[0]
                J, secs = [(np.array([(c.a + c.b) / 2]), w)], secs[:1]
            self._posts(secs, J)
        else:
            self._panels(secs, J, gap if fill else None)
        if count and not fill and len(self.gap) and self.gap.min() < -self.tol:
            self.limit = sum(max(1, int((ln + self.tol) / w)) for ln in lens) + (opened if self.post else 0)
        self.s = np.arange(len(self.O), dtype=float)
        self.k = np.full(len(self.O), st.size)
        self.O = self.O + self.N * (self.lift * st.size - self.pin[2]) - self.S * self.pin[1]
        if self.post:                                     # tấm thì chiều dọc do 2 mốc quyết định, cọc thì theo gốc
            self.O = self.O - self.T * self.pin[0]

    def _sections(self, order, pitch, steps, corner):
        """Cắt đường tại các góc, góc gắt trước. Không cắt khi đoạn còn lại ngắn hơn nửa tấm."""
        lens = {i: self.span[i][1] - self.span[i][0] for i in order}
        if steps:
            pitch = sum(lens.values()) / steps
        cuts, have = {i: [] for i in order}, len(order)
        cand = sorted(((-round(a, 4), i, t) for i in order for a, t in self.rails[i].corners), key=lambda c: c[0]) if corner else []
        for _a, i, t in cand:
            rl, (lo, hi) = self.rails[i], self.span[i]
            first = rl.closed and not cuts[i]
            if steps and have >= steps and not first:
                continue
            if rl.closed:
                near = [abs((t - c + rl.L / 2) % rl.L - rl.L / 2) for c in cuts[i]]
            else:
                near = [abs(t - c) for c in cuts[i]] + [t - lo, hi - t]
            if near and min(near) < pitch * 0.5:
                continue
            cuts[i].append(t)
            have += not first
        out = []
        for i in order:
            rl, (lo, hi), c = self.rails[i], self.span[i], sorted(cuts[i])
            if not rl.closed:
                c = [lo] + c + [hi]
            elif c:
                c = c + [c[0] + rl.L]
            else:
                out.append(_Sec(rl, i, lo, hi, True))
                continue
            out += [_Sec(rl, i, a, b) for a, b in zip(c, c[1:])]
        return out

    @staticmethod
    def _share(lens, n):
        """Chia n khoảng cho các đoạn sao cho khoảng dài nhất là ngắn nhất, đoạn nào cũng có ít nhất 1."""
        num = [1] * len(lens)
        q = [(-ln, i) for i, ln in enumerate(lens)]
        heapq.heapify(q)
        for _k in range(n - len(lens)):
            _v, i = q[0]
            num[i] += 1
            heapq.heapreplace(q, (-lens[i] / num[i], i))
        return num

    @staticmethod
    def _best(ln, w, gap):
        """Số tấm để phải co giãn ít nhất."""
        m = max(1, int(ln / (w + gap)))
        return min((m, m + 1), key=lambda n: abs(math.log(max((ln / n - gap) / w, 1e-3))))

    @staticmethod
    def _chords(c, t):
        P = c.rail.at(t, True)
        return np.sqrt(((P[1:] - P[:-1]) ** 2).sum(1))

    def _even(self, c, a, m):
        """m khoảng bằng nhau (đo thẳng từ mốc này sang mốc kia) → (m + 1 mốc, độ dài 1 khoảng)."""
        ln = c.b - c.a
        dt = np.full(m, ln / m)
        for _it in range(40):
            t = a + np.concatenate([[0.0], np.cumsum(dt)])
            t[-1] = a + ln
            d = self._chords(c, t)
            e = d.mean() - d
            if np.abs(e).max() < self.tol * 0.1 or m == 1:
                break
            dt = np.maximum(dt + e, ln / m * 0.05)
            dt *= ln / dt.sum()
        return t, d

    def _walk(self, c, a, m, pitch, slide):
        """Khoảng nào cũng đúng bằng pitch, phần thừa dồn về 2 đầu theo ô Trượt."""
        ln = c.b - c.a
        if m == 1 and ln < pitch:
            return np.array([c.a, c.b]), np.array([pitch])
        off = 0.0
        dt = np.full(m, pitch)
        for _it in range(60):
            t = a + off + np.concatenate([[0.0], np.cumsum(dt)])
            d = self._chords(c, t)
            e = pitch - d
            dt = dt + e
            rest = ln - dt.sum()
            if rest < -self.tol and len(dt) > 1:
                dt = dt[:-1]
                continue
            new = 0.0 if c.loop else max(rest, 0.0) * (0.5 + slide / 2)
            done = np.abs(e).max() < self.tol * 0.1 and abs(new - off) < self.tol * 0.1
            off = new
            if done:
                break
        return t, d

    def _frame(self, T):
        """T → (T, S, N): giữ trục thì N đúng bằng trục đó, không thì N là hướng lên vuông góc với T."""
        if self.keep != 'NONE':
            N = np.broadcast_to(self.U, T.shape)
        else:
            N = self.U - T * (T @ self.U)[..., None]
            up = np.sqrt((N * N).sum(-1)) < 1e-4          # đường dựng đứng
            N = _unit(np.where(up[..., None], np.array([0.0, 1.0, 0.0]), N))
        return T, np.cross(N, T), N

    def _panels(self, secs, J, gap):
        """Tấm nằm giữa 2 mốc. gap = khe hở cần giữ, tấm co giãn cho vừa; None = tấm giữ nguyên dài.
        Tấm sát nhau: 2 đầu nằm trên đường để nối liền. Tấm thưa: tâm nằm ngay trên đường, hướng theo chính khúc nó đứng."""
        A, B, W, D, self.parts = [], [], [], [], []
        for c, (t, d) in zip(secs, J):
            wi = np.full(len(d), self.w) if gap is None else np.maximum(d - gap, self.w * 0.1)
            tm, full = (t[:-1] + t[1:]) / 2, (t[1:] - t[:-1]) / 2
            half = full * wi / np.maximum(d, TINY)
            self.parts.append((c, tm, half))
            half = np.minimum(half, full)
            free = np.clip((d - wi) / (wi * 0.25), 0.0, 1.0)[:, None]
            A.append((c.rail.at(tm - half) + c.rail.at(tm + half)) / 2 * (1 - free) + c.rail.at(tm) * free)
            B.append(c.rail.at(tm + half, True) - c.rail.at(tm - half, True))
            W.append(wi)
            D.append(d - wi)
        self.T, self.S, self.N = self._frame(_unit(np.concatenate(B)))
        self.kx, self.gap = np.concatenate(W) / self.w, np.concatenate(D)
        mid = (self.xmin + self.xmax) / 2 * self.size
        self.O = np.concatenate(A) - self.T * (mid * self.kx)[:, None]

    def _posts(self, secs, J):
        """Cọc đứng ngay tại mốc; góc thì quay theo đường phân giác, 2 đường gặp nhau thì chung 1 cọc."""
        O, T, G = [], [], []
        for i in sorted({c.ri for c in secs}):
            own = [(c, j) for c, j in zip(secs, J) if c.ri == i]
            c = own[0][0]
            if len(own[0][1][0]) == 1:                    # chỉ 1 cọc
                t = own[0][1][0]
                O.append(c.rail.at(t))
                T.append(c.rail.along(t, self.w * 0.5, c)[1])
                continue
            t = np.concatenate([j[0][:-1] for _c, j in own] + [own[-1][1][0][-1:]])
            P, F = c.rail.at(t), c.rail.at(t, True)
            u = _unit(F[1:] - F[:-1])
            if c.rail.closed:
                P, a, b = P[:-1], np.roll(u, 1, axis=0), u
            else:
                a, b = np.vstack([u[:1], u]), np.vstack([u, u[-1:]])
            s = a + b
            T.append(_unit(np.where((_dot(s, s) < 1e-6)[:, None], b, s)))
            O.append(P)
            G.append(np.concatenate([j[1] for _c, j in own]) - self.w)
        O, T = np.concatenate(O), np.concatenate(T)
        _u, first = np.unique(np.round(O / (self.w * 0.01)), axis=0, return_index=True)
        first = np.sort(first)
        self.O, (self.T, self.S, self.N) = O[first], self._frame(T[first])
        self.kx = np.ones(len(first))
        self.gap = np.concatenate(G) if G else np.empty(0)
        self.parts = []

    def cuts(self):
        """Uốn theo đường: số lát cần cắt dọc tấm = theo chỗ đường đổi hướng nhiều nhất trong 1 tấm."""
        u, most = np.linspace(-1, 1, 17), 0.0
        for c, tm, half in self.parts:
            P = c.rail.along(tm[:, None] + half[:, None] * u, self.w * 0.02, c)[0]
            d = _unit(P[:, 1:] - P[:, :-1])
            a = np.arccos(np.clip(_dot(d[:, 1:], d[:, :-1]), -1.0, 1.0)).sum(1).max()
            most = max(most, float(a))
        return (0 if most < math.radians(1.5) else min(24, math.ceil(most / math.radians(8.0))), 0)

    def bent(self, V):
        """Uốn tấm theo đường, cọc trong tấm vẫn thẳng theo trục đang giữ → (n, số đỉnh, 3)."""
        x = (V[:, 0] - (self.xmin + self.xmax) / 2) / max((self.xmax - self.xmin) / 2, TINY)
        y, z = V[:, 1] * self.size - self.pin[1], (V[:, 2] + self.lift) * self.size - self.pin[2]
        out = []
        for c, tm, half in self.parts:
            P, T = c.rail.along(tm[:, None] + half[:, None] * x, self.w * 0.03, c)
            _t, S, N = self._frame(T)
            out.append(P + S * y[None, :, None] + N * z[None, :, None])
        return np.concatenate(out)


# =====================================================================
# Dựng / cập nhật 1 bộ
# =====================================================================
_BUSY = [0]
_CACHE = {}


def _cached(kind, key, build):
    old = _CACHE.setdefault(kind, [])
    for k, v in old:
        if k == key:
            return v
    v = build()
    old.append((key, v))
    del old[:-6]
    return v


def _load_surface(s):
    ob = s.surface
    if ob is None:
        return "-", None
    with _EvalMesh(ob) as me:
        fp = _mesh_fp(me) + _mat_fp(ob.matrix_world)
        return fp, _cached('surf', fp, lambda: Surf(ob, me))


def _load_gem(s):
    ob = s.gem
    if ob is None:
        raise GemError("Chưa chọn viên ngọc")
    with _EvalMesh(ob) as me:
        fp = _mesh_fp(me) + _mat_fp(ob.matrix_world, True)
        stand = s.keep if s.mode == 'FENCE' else ""
        return fp, _cached('gem', fp + s.up_axis + stand, lambda: Gem(ob, me, s.up_axis, stand))


def _rails_fp(rails):
    return f"{_crc(*[np.round(r.pts, 7) for r in rails]):x}.{''.join('01'[r.closed] for r in rails)}"


def input_fp(s):
    """Dấu vết của mọi thứ bên ngoài mà bộ này phụ thuộc (ngọc, bề mặt, đường)."""
    return "|".join((_load_gem(s)[0], _load_surface(s)[0], _rails_fp(read_rails(s)[0])))


def _bends(s):
    return s.deform and not (s.mode == 'FENCE' and s.kind == 'POST')


def unit_name(s):
    return "viên" if s.mode != 'FENCE' else "cọc" if s.kind == 'POST' else "tấm"


def gem_rot(s):
    """Ma trận xoay viên trong toạ độ (dọc, ngang, lên) của chính nó: quanh mặt → ngửa / cúi → quanh đường."""
    def R(a, i, j):
        M = np.eye(3)
        M[i, i] = M[j, j] = math.cos(a)
        M[i, j], M[j, i] = -math.sin(a), math.sin(a)
        return M
    a = s.rot + (math.pi / 2 if s.lay == 'ACROSS' else 0.0)
    if s.mode == 'FENCE' and s.flip:                      # hàng rào: Lật = quay mặt trước ra sau
        a += math.pi
    Rz = R(a, 0, 1)
    if _bends(s):                                          # viên uốn theo mặt thì chỉ xoay được trong mặt
        return Rz
    return R(s.tilt, 1, 2) @ R(s.pitch, 2, 0) @ Rz


def _auto_side(rail, surf, gem_w, rad, flip):
    """Lệch ngang tự động của 1 đường (% bề ngang viên): đường ở giữa mặt / không có mặt → nằm ngay trên đường.
    Đường ở mép: dải hẹp (tới 4 lần bề ngang viên) → ra giữa dải, mặt rộng → nép sát vào trong mép."""
    if surf is None:
        return 0.0
    t = (np.arange(24) + 0.5) / 24 * rail.L
    P, T = rail.eval(t), rail.tangent(t, rad * 0.5)
    kind, P, N, inward, N2 = _classify_rail(surf, P, T, max(rad * 0.05, surf.eps * 20))
    if kind == 'SMOOTH':
        return 0.0
    if kind == 'SHARP' and flip:
        N, inward = N2, -inward
    step, wide = gem_w / 8, []
    for k in range(len(P)):
        p, n, tt, w = Vector(P[k]), Vector(N[k]), Vector(T[k]), 0.0
        while w < gem_w * 4.0:
            d = n.cross(tt).normalized() * (step * inward)
            h = surf.hit(p + d, n, step * 1.5 + surf.eps)
            if h is None:                                 # vừa ra khỏi mép bên kia: dò chính xác chỗ hết mặt
                a, b = 0.0, 1.0
                for _i in range(8):
                    m = (a + b) / 2
                    a, b = (m, b) if surf.hit(p + d * m, n, step * 1.5 + surf.eps) else (a, m)
                w += step * a
                break
            p, n = h
            w += step
        wide.append(w)
    w = float(np.median(wide))
    if w >= gem_w * 4.0 or np.percentile(np.abs(np.array(wide) - w), 75) > 0.2 * w:
        return 50.0
    return w / 2 / gem_w * 100.0


def compute_fence(s):
    gfp, gem = _load_gem(s)
    paths, note = read_rails(s)
    if not paths:
        raise GemError("Chưa có đường để đặt hàng rào")
    rfp = _rails_fp(paths)
    U = None if s.keep == 'NONE' else _axis_vec(s.keep)
    off = s.side / 100.0 * float(np.ptp(gem.hull @ gem_rot(s)[1])) * s.size
    rails = _cached('fence', (rfp, s.keep, round(off, 9)), lambda: [FenceRail(p, U, off) for p in paths])
    lay = Fence(s, gem, rails)
    if lay.far and not note:
        note = "Gốc object nằm ngoài rào, đang bám bằng chân"
    return gem, lay, "|".join((gfp, "-", rfp)), note


def compute(s):
    """→ (Gem, Layout, dấu vết, ghi chú)."""
    if s.mode == 'FENCE':
        return compute_fence(s)
    if s.gem is not None and s.gem == s.surface:
        raise GemError("Viên ngọc và bề mặt đang là cùng 1 object")
    gfp, gem = _load_gem(s)
    sfp, surf = _load_surface(s)
    rails, note = read_rails(s)
    if not rails:
        raise GemError("Chưa có đường ốp")
    if len(rails) > 2:
        raise GemError(f"Đang có {len(rails)} đường, ốp ngọc chỉ dùng được 1 hoặc 2")
    rfp = _rails_fp(rails)
    two = len(rails) == 2
    size = s.size
    if two and s.fit:
        n = 65
        A, B = _cached('pair', rfp, lambda: pair_rails(rails[0], rails[1], n))
        w = np.sqrt(((A - B) ** 2).sum(1))
        yy = gem.hull @ gem_rot(s)[1]
        size = float(w.max()) * s.fit_ratio / 100.0 / max(float(np.ptp(yy)), TINY)
    rad = gem.rad * max(size, 1e-6)
    if two:
        mix = 0.5 if s.fit else s.mix / 100.0
        key = (sfp, rfp, round(rad, 9), mix, s.flip)
        guide = _cached('guide', key, lambda: guide_two(rails[0], rails[1], surf, mix, s.flip, rad * 1.05, rad))
    else:
        gw = max(float(np.ptp(gem.hull @ gem_rot(s)[1])) * size, TINY)
        if s.side_auto:
            key = (sfp, rfp, round(rad, 9), round(gw, 9), s.flip)
            s.side = _cached('side', key, lambda: _auto_side(rails[0], surf, gw, rad, s.flip))
        off = s.side / 100.0 * gw
        key = (sfp, rfp, round(rad, 9), round(off, 9), s.flip)
        guide = _cached('guide', key, lambda: guide_one(rails[0], surf, off, s.flip, rad * 1.05, rad))
    return gem, Layout(s, gem, guide), "|".join((gfp, sfp, rfp)), note


def _managed(coll, s):
    """Các object do bộ này sinh ra và còn nằm trong collection (viên user tự nhân bản thì không tính)."""
    names = {o.as_pointer() for o in coll.objects}
    return [it.ob for it in s.items if it.ob is not None and it.ob.as_pointer() in names]


def _remove_objects(obs):
    datas = {o.data for o in obs if o.data is not None}
    for o in obs:
        bpy.data.objects.remove(o)
    for d in datas:
        if d.users == 0 and isinstance(d, bpy.types.Mesh):
            bpy.data.meshes.remove(d)


def _set_items(s, obs):
    if [it.ob for it in s.items] != obs:
        s.items.clear()
        for o in obs:
            s.items.add().ob = o


def _base_mesh(ob, name):
    """Mesh đã qua modifier, còn ở toạ độ local, chỉ dùng để chép lưới."""
    if ob.mode == 'EDIT':
        ob.update_from_editmode()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    me.name = name
    return me


def _write_instances(coll, s, gem, lay, recreate, gem_changed):
    src = s.gem
    obs = _managed(coll, s)
    R3, lin, ctr, bake = lay.R3, gem.R @ gem.M3, gem.c, None
    if gem.sheared:                                       # scale lệch do parent: object không chứa được → nướng vào mesh
        lin, bake = gem.R, gem.M3
    if np.abs(lay.kx - 1.0).max() > 1e-6:                 # kéo dài theo hướng không trùng trục nào của object: cũng vậy
        B = R3 @ gem.R @ gem.M3
        if np.sort(np.abs(B[0]) / np.sqrt((B * B).sum(0)))[1] > 1e-4 or gem.sheared:
            R3, lin, ctr, bake = np.eye(3), np.eye(3), R3 @ gem.c, B
    key = "B" + _mat_fp(bake) if bake is not None else ""
    if (s.out != 'INST' or recreate or key != (s.mesh_key if s.mesh_key[:1] == "B" else "")
            or (gem_changed and bake is not None)):
        _remove_objects(obs)
        obs = []
    s.mesh_key = key
    data = src.data
    if bake is not None:
        if obs:
            data = obs[0].data
        else:
            data = _base_mesh(src, f"{src.name}_wrap")
            data.transform(Matrix(bake.tolist()).to_4x4())
            if np.linalg.det(gem.M3) < 0:
                data.flip_normals()
    n = len(lay.s)
    F = np.stack([lay.T * lay.kx[:, None], lay.S, lay.N], 2) * lay.k[:, None, None]      # cột = dọc, ngang, lên
    A = F @ R3
    M = np.zeros((n, 4, 4))
    M[:, :3, :3] = A @ lin
    M[:, :3, 3] = lay.O - (A @ ctr)
    M[:, 3, 3] = 1.0
    for ob in obs[n:]:
        bpy.data.objects.remove(ob)
    obs = obs[:n]
    while len(obs) < n:
        if bake is not None:
            ob = bpy.data.objects.new(f"{src.name}_wrap", data)
        else:
            ob = src.copy()                               # giữ modifier, vật liệu gán ở object
            ob.name = f"{src.name}_wrap"
            ob.animation_data_clear()
            ob.constraints.clear()
            ob.parent = None
            ob.hide_viewport = ob.hide_render = False
        coll.objects.link(ob)
        obs.append(ob)
    for ob, m in zip(obs, M.tolist()):
        if ob.parent is None:
            ob.matrix_basis = Matrix(m)
        else:
            ob.matrix_world = Matrix(m)
    s.out = 'INST'
    _set_items(s, obs)


def _sliced(src, gem, lay, cuts):
    """Mesh viên ngọc (đã xoay về dọc / ngang / lên) cắt thêm lát để uốn được."""
    me = _base_mesh(src, "_gemwrap_base")
    M = np.eye(4)
    A = lay.R3 @ gem.R
    M[:3, :3], M[:3, 3] = A @ gem.M3, -(lay.R3 @ gem.c)
    me.transform(Matrix(M.tolist()))
    if np.linalg.det(gem.M3) < 0:
        me.flip_normals()
    if any(cuts):
        bm = bmesh.new()
        bm.from_mesh(me)
        for ax, n, lo, hi in ((0, cuts[0], lay.xmin, lay.xmax), (1, cuts[1], lay.ymin, lay.ymax)):
            no = Vector((1.0 - ax, float(ax), 0.0))
            for v in np.linspace(lo, hi, n + 2)[1:-1]:
                bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=(hi - lo) * 1e-5,
                                       plane_co=no * float(v), plane_no=no)
        bm.to_mesh(me)
        bm.free()
    return me


def _write_mesh(coll, s, gem, lay, gem_fp, recreate):
    src = s.gem
    obs = _managed(coll, s)
    if s.out != 'MESH' or len(obs) != 1:
        _remove_objects(obs)
        obs = []
    n = len(lay.s)
    base = None
    bend = _bends(s)
    if bend:
        cuts = lay.cuts() if s.slice else (0, 0)
        key = f"{gem_fp}|{s.up_axis}|{s.lay}{s.rot:.6f}|{cuts}" + (
            f"|{s.keep}{s.flip}" if s.mode == 'FENCE' else "")
        V = _cached('slice', key, lambda: None)
        if V is None:
            base = _sliced(src, gem, lay, cuts)
            V = _read(base.vertices, "co", len(base.vertices) * 3).reshape(-1, 3).astype(float)
            _CACHE['slice'][-1] = (key, V)
        W = lay.bent(V)
    else:
        key = gem_fp
        V = (gem.V @ lay.R3.T)[None] * lay.k[:, None, None]
        W = lay.O[:, None] + V[..., :1] * (lay.T * lay.kx[:, None])[:, None] + V[..., 1:2] * lay.S[:, None] + V[..., 2:] * lay.N[:, None]
    ctr = lay.O.mean(0)
    ob = obs[0] if obs else None
    key = f"{n}|{key}"
    if ob is None or recreate or s.mesh_key != key or len(ob.data.vertices) != W.shape[0] * W.shape[1]:
        if base is None and bend:
            base = _sliced(src, gem, lay, cuts)
        elif base is None:
            base = _base_mesh(src, "_gemwrap_base")
            if np.linalg.det(gem.M3) < 0:
                base.flip_normals()
        bm = bmesh.new()
        for _i in range(n):
            bm.from_mesh(base)
        me = ob.data if ob else bpy.data.meshes.new(f"{src.name}_wrap")
        bm.to_mesh(me)
        bm.free()
        me.materials.clear()
        for m in base.materials:
            me.materials.append(m)
        s.mesh_key = key
        if ob is None:
            ob = bpy.data.objects.new(f"{src.name}_wrap", me)
            coll.objects.link(ob)
    if base is not None:
        bpy.data.meshes.remove(base)
    ob.data.vertices.foreach_set("co", (W - ctr).astype(np.float32).ravel())
    ob.data.update()
    ob.matrix_world = Matrix.Translation(Vector(ctr))
    s.out = 'MESH'
    _set_items(s, [ob])


def fmt_len(v):
    us = bpy.context.scene.unit_settings
    if us.system == 'NONE':
        return f"{v:.4g}"
    return bpy.utils.units.to_string(us.system, 'LENGTH', v * us.scale_length, precision=3, split_unit=False)


def rebuild(coll, force=False):
    """Tính lại và ghi ra scene. Lỗi → GemError (viên đang có giữ nguyên)."""
    s = coll.gem_wrap
    _BUSY[0] += 1
    try:
        if force:
            _CACHE.clear()
        gem, lay, fp, note = compute(s)
        gem_changed = s.fp.split("|")[0] != fp.split("|")[0]
        old = _managed(coll, s)[:1]
        if (s.made is not None and s.made != s.gem) or (
                old and s.out == 'INST' and s.mesh_key[:1] != "B" and old[0].data != s.gem.data):
            force = True                                  # đổi object mẫu: các bản nhân đang giữ mesh / vật liệu của mẫu cũ
        if s.instance and not _bends(s):
            mods = len(s.gem.modifiers) or any(len(o.modifiers) for o in _managed(coll, s)[:1])
            _write_instances(coll, s, gem, lay, force or (gem_changed and bool(mods)), gem_changed)
        else:
            _write_mesh(coll, s, gem, lay, fp.split("|")[0], force)
        s.made = s.gem
        n = len(lay.s)
        s.fp = fp
        s.cur_count = n
        g = lay.gap
        s.cur_gap = float(g.mean()) if len(g) else 0.0
        if lay.closed and s.dist == 'BOTH' and len(g):
            s.cur_gap = float(np.median(g))
        s.closed, s.slides = lay.closed, lay.slides
        what = unit_name(s)
        shown = 0.0 if abs(s.cur_gap) < lay.tol else s.cur_gap
        s.info = f"{n} {what}" + (f", hở {fmt_len(shown)}" if n > 1 else "")
        if s.mode == 'FENCE' and shown <= 0 and n > 1:
            s.info = f"{n} {what}, gối {fmt_len(-shown)}" if shown else f"{n} {what} sát nhau"
        far = float(np.abs(lay.kx - 1.0).max()) * 100.0
        if far >= 0.05:
            s.info += f", co giãn {far:.1f}%"
        s.warn = note
        if lay.limit and s.dist == 'BOTH':
            s.warn = f"Chỉ đủ chỗ cho {lay.limit} {what}"
        elif lay.limit:
            s.warn = f"{what.capitalize()} đè nhau, vừa nhất là {lay.limit} {what}"
        elif n >= MAX_GEMS:
            s.warn = f"Giới hạn {MAX_GEMS} {what}"
        return lay
    finally:
        _BUSY[0] -= 1


def rebuild_safe(coll, force=False):
    s = coll.gem_wrap
    try:
        rebuild(coll, force)
        return True
    except GemError as ex:
        s.warn = str(ex)
    except Exception as ex:                               # không để lỗi lạ làm kẹt thanh trượt
        import traceback
        traceback.print_exc()
        s.warn = f"Lỗi: {type(ex).__name__}: {ex}"
    return False


# =====================================================================
# Tự cập nhật khi bề mặt / đường / viên ngọc bị sửa
# =====================================================================
_PENDING = set()
_SEEN = {}
_UNDONE = [False]
_WAIT_OPS = ("TRANSFORM_", "MESH_", "CURVE_", "SCULPT_", "OBJECT_OT_modifier")


def _sets(scene=None):
    return [c for c in bpy.data.collections if c.library is None and c.gem_wrap.is_set]


def _watched(s):
    obs = [s.gem, s.surface] + [r.ob for r in s.rails]
    return {o.as_pointer() for o in obs if o is not None}


def _schedule(delay=0.05):
    if not bpy.app.background and not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=delay)


@persistent
def _on_depsgraph(_scene, dg):
    if _BUSY[0]:
        return
    live = [c for c in _sets() if c.gem_wrap.live]
    if not live:
        return
    hot = {u.id.original.as_pointer() for u in dg.updates
           if isinstance(u.id, bpy.types.Object) and (u.is_updated_geometry or u.is_updated_transform)}
    if not hot:
        return
    for c in live:
        if hot & _watched(c.gem_wrap):
            _PENDING.add(c.name)
    if _PENDING:
        _schedule()


@persistent
def _on_undo(*_a):
    _UNDONE[0] = True
    _schedule()


@persistent
def _on_load(*_a):
    _CACHE.clear()
    _SEEN.clear()
    _PENDING.clear()
    _UNDONE[0] = False


def update_pending():
    """Chạy phần đang chờ → True nếu có bộ được dựng lại."""
    names = set(_PENDING)
    _PENDING.clear()
    if _UNDONE[0]:
        # Vừa Ctrl+Z / Ctrl+Shift+Z: ghi nhận trạng thái này, không dựng lại (dựng lại sẽ làm kẹt lịch sử undo)
        _UNDONE[0] = False
        for c in _sets():
            try:
                _SEEN[c.name] = input_fp(c.gem_wrap)
            except GemError:
                pass
        return False
    done = False
    for name in names:
        c = bpy.data.collections.get(name)
        if c is None or not c.gem_wrap.is_set or not c.gem_wrap.live:
            continue
        try:
            fp = input_fp(c.gem_wrap)
        except GemError:
            continue
        if fp in (c.gem_wrap.fp, _SEEN.get(name)):
            continue
        _SEEN.pop(name, None)
        done = rebuild_safe(c) or done
    return done


def _tick():
    try:
        wm = bpy.context.window_manager
        for w in wm.windows:
            if any(op.bl_idname.startswith(_WAIT_OPS) for op in getattr(w, "modal_operators", ())):
                return 0.15
        with bpy.context.temp_override(window=wm.windows[0]):
            if update_pending():
                bpy.ops.ed.undo_push(message="Ốp ngọc: cập nhật")
                _tag_redraw()
    except Exception:
        import traceback
        traceback.print_exc()
    return None


def _tag_redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


# =====================================================================
# Thuộc tính
# =====================================================================
def _on_change(self, context):
    coll = self.id_data
    if _BUSY[0] or not self.is_set or not isinstance(coll, bpy.types.Collection):
        return
    scene = getattr(context, "scene", None)
    if scene is not None and scene.gem_wrap_active != coll:
        scene.gem_wrap_active = coll                      # viên đang chọn có thể bị tạo lại: bảng vẫn phải ở bộ này
    rebuild_safe(coll)


def _on_dist(self, context):
    """Đổi kiểu chia: mang số đang có sang để viên không nhảy."""
    if not _BUSY[0] and self.is_set:
        _BUSY[0] += 1
        try:
            if self.dist != 'COUNT' and not (self.mode == 'FENCE' and self.kind == 'PANEL' and self.fill):
                self.gap = max(self.cur_gap, 0.0)
            if self.dist != 'GAP':
                self.count = max(self.cur_count, 1)
        finally:
            _BUSY[0] -= 1
    _on_change(self, context)


_PER_MODE = ("dist", "count", "gap", "slide", "lay", "rot", "tilt", "pitch", "depth", "side_auto", "side", "deform", "flip")


def _on_mode(self, context):
    """Chuyển bộ này sang ngọc / hàng rào. Lần đầu lấy thông số mặc định của kiểu đó, lần sau trả lại số cũ."""
    if _BUSY[0] or not self.is_set:
        return
    _BUSY[0] += 1
    try:
        stash = json.loads(self.stash or "{}")
        stash['GEM' if self.mode == 'FENCE' else 'FENCE'] = {k: getattr(self, k) for k in _PER_MODE}
        self.stash = json.dumps(stash)
        if self.mode in stash:
            for k, v in stash[self.mode].items():
                setattr(self, k, v)
        else:
            for k in _PER_MODE:
                self.property_unset(k)
            preset(self)
    except GemError:
        pass                                              # thiếu mẫu / đường: lỗi hiện ra ở bước dựng bên dưới
    finally:
        _BUSY[0] -= 1
    _on_change(self, context)


def _on_side(self, context):
    if not _BUSY[0]:
        self.side_auto = False                            # user đã tự chỉnh thì thôi tự tính
    _on_change(self, context)


def _on_surface(self, context):
    if not _BUSY[0]:
        self.side_auto = True
    _on_change(self, context)


DIST_ITEMS = [
    ('COUNT', "Số lượng", "Nhập số viên, khoảng cách tự chia đều cho vừa đường"),
    ('GAP', "Khoảng cách", "Nhập khe hở giữa 2 viên, số viên tự tính cho đầy đường"),
    ('BOTH', "Cả hai", "Nhập cả số viên và khe hở, rồi trượt cả dãy dọc đường"),
]
KIND_ITEMS = [('PANEL', "Tấm nối nhau", "Mỗi object là 1 tấm rào, đầu tấm này nối đầu tấm kia"),
              ('POST', "Cọc rời", "Mỗi object là 1 cọc / 1 thanh, đứng cách nhau; đầu đường, cuối đường và góc đều có cọc")]
KEEP_ITEMS = [('NONE', "Không", "Ngả theo đường: đường dốc thì rào nghiêng theo")] + [
    (a, a, f"Trục {a} luôn thẳng với trục {a} của thế giới, rào chỉ xoay quanh trục này để theo đường") for a in "XYZ"]
ANCHOR_ITEMS = [('ORIGIN', "Gốc object", "Gốc (origin) của object rào nằm đúng trên đường"),
                ('BASE', "Chân rào", "Đáy của rào nằm trên đường, không cần biết gốc ở đâu")]
LAY_ITEMS = [('ALONG', "Dọc đường", "Chiều dài của viên nằm dọc theo đường"),
             ('ACROSS', "Ngang đường", "Chiều dài của viên nằm ngang, vuông góc với đường")]
AXIS_ITEMS = [('AUTO', "Tự tìm", "Mặt phẳng lớn nhất là đáy (viên kiểu kim cương thì là mặt trên)")] + [
    (a, a.replace('-', '−'), f"Trục {a} của viên ngọc hướng ra ngoài") for a in ('X', '-X', 'Y', '-Y', 'Z', '-Z')]


def _is_mesh(_self, ob):
    return ob.type == 'MESH'


class GEMWRAP_PG_rail(PropertyGroup):
    ob: PointerProperty(type=bpy.types.Object)
    kind: StringProperty()
    data: StringProperty()
    vcount: IntProperty()
    closed: BoolProperty()
    snap: StringProperty()


class GEMWRAP_PG_item(PropertyGroup):
    ob: PointerProperty(type=bpy.types.Object)


class GEMWRAP_PG_set(PropertyGroup):
    is_set: BoolProperty(options={'HIDDEN'})
    mode: EnumProperty(name="Kiểu", default='GEM', update=_on_mode, items=[
        ('GEM', "Ốp ngọc", "Object nằm áp lên bề mặt / theo đường", 'OUTLINER_OB_POINTCLOUD', 0),
        ('FENCE', "Hàng rào", "Object đứng thẳng theo trục thế giới, nối nhau chạy theo đường", 'MOD_ARRAY', 1)])
    gem: PointerProperty(name="Viên ngọc", type=bpy.types.Object, poll=_is_mesh, update=_on_change,
                         description="Object mesh làm viên ngọc mẫu")
    surface: PointerProperty(name="Bề mặt", type=bpy.types.Object, poll=_is_mesh, update=_on_surface,
                             description="Object mesh để ốp lên. Để trống thì ngọc chỉ chạy theo đường")
    rails: CollectionProperty(type=GEMWRAP_PG_rail)
    items: CollectionProperty(type=GEMWRAP_PG_item)
    made: PointerProperty(type=bpy.types.Object)          # mẫu đã dùng để tạo các bản nhân hiện có
    stash: StringProperty(options={'HIDDEN'})             # thông số của kiểu kia (ngọc / rào), để bấm qua lại không mất
    out: StringProperty(options={'HIDDEN'})
    fp: StringProperty(options={'HIDDEN'})
    mesh_key: StringProperty(options={'HIDDEN'})
    info: StringProperty(options={'HIDDEN'})
    warn: StringProperty(options={'HIDDEN'})
    cur_count: IntProperty(options={'HIDDEN'})
    cur_gap: FloatProperty(options={'HIDDEN'})
    closed: BoolProperty(options={'HIDDEN'})
    slides: BoolProperty(options={'HIDDEN'})

    kind: EnumProperty(name="Kiểu rào", items=KIND_ITEMS, default='PANEL', update=_on_change)
    keep: EnumProperty(name="Giữ thẳng trục", items=KEEP_ITEMS, default='Z', update=_on_change,
                       description="Trục của hàng rào luôn song song với trục thế giới, đường có dốc cũng không ngả")
    anchor: EnumProperty(name="Bám đường bằng", items=ANCHOR_ITEMS, default='ORIGIN', update=_on_change)
    fill: BoolProperty(name="Co giãn cho khít", default=True, update=_on_change,
                       description="Kéo dài / thu ngắn đều các tấm một chút để vừa khít từng đoạn đường, không hở ở góc và cuối "
                                   "đường. Tắt: tấm giữ nguyên chiều dài")
    corner: BoolProperty(name="Nối đúng góc", default=True, update=_on_change,
                         description="Đường gấp góc thì đầu tấm / cọc nằm đúng ngay góc, không cắt chéo qua góc")
    dist: EnumProperty(name="Cách chia", items=DIST_ITEMS, default='COUNT', update=_on_dist)
    count: IntProperty(name="Số lượng", default=10, min=1, max=MAX_GEMS, soft_max=200, update=_on_change,
                       description="Số viên ngọc trên đường")
    gap: FloatProperty(name="Khoảng cách", default=0.0, soft_min=0.0, min=-1000.0, subtype='DISTANCE', precision=4,
                       step=0.1, update=_on_change, description="Khe hở giữa 2 viên cạnh nhau. Số âm thì viên gối lên nhau")
    slide: FloatProperty(name="Trượt", default=0.0, min=-100.0, max=100.0, subtype='PERCENTAGE', precision=1, update=_on_change,
                         description="Trượt cả dãy ngọc dọc theo đường")
    start: FloatProperty(name="Chừa đầu", default=0.0, min=0.0, max=99.0, subtype='PERCENTAGE', precision=1, update=_on_change,
                         description="Bỏ trống phần đầu đường")
    end: FloatProperty(name="Chừa cuối", default=0.0, min=0.0, max=99.0, subtype='PERCENTAGE', precision=1, update=_on_change,
                       description="Bỏ trống phần cuối đường")
    size: FloatProperty(name="Cỡ", default=1.0, min=0.001, soft_min=0.1, soft_max=5.0, step=1, precision=3,
                        update=_on_change, description="Phóng to / thu nhỏ đều viên ngọc")
    fit: BoolProperty(name="Vừa khít 2 đường", default=False, update=_on_change,
                      description="Phóng đều từng viên cho bề ngang vừa khoảng cách giữa 2 đường")
    fit_ratio: FloatProperty(name="Chiếm bề ngang", default=100.0, min=1.0, max=300.0, soft_max=100.0,
                             subtype='PERCENTAGE', precision=1, update=_on_change)
    lay: EnumProperty(name="Hướng viên", items=LAY_ITEMS, default='ALONG', update=_on_change)
    rot: FloatProperty(name="Quanh mặt", default=0.0, soft_min=-math.pi, soft_max=math.pi, subtype='ANGLE', step=100,
                       update=_on_change, description="Xoay viên tại chỗ, đáy vẫn áp mặt")
    tilt: FloatProperty(name="Quanh đường", default=0.0, min=-math.pi, max=math.pi, subtype='ANGLE', step=100,
                        update=_on_change, description="Lật viên quanh hướng của đường, nghiêng sang 2 bên")
    pitch: FloatProperty(name="Ngửa / cúi", default=0.0, min=-math.pi, max=math.pi, subtype='ANGLE', step=100,
                         update=_on_change, description="Ngóc đầu viên lên / cúi xuống theo chiều của đường")
    depth: FloatProperty(name="Độ sâu", default=0.0, soft_min=-100.0, soft_max=100.0, subtype='PERCENTAGE', precision=1,
                         update=_on_change, description="0% là viên vừa chạm mặt. Số dương ấn chìm vào mặt, số âm nhấc nổi lên "
                                                        "(theo % bề dày viên)")
    side_auto: BoolProperty(default=True, options={'HIDDEN'})
    side: FloatProperty(name="Lệch ngang", default=0.0, soft_min=-200.0, soft_max=200.0, subtype='PERCENTAGE', precision=1,
                        update=_on_side, description="Dời viên sang bên theo % bề ngang viên. 0% là nằm ngay trên đường. "
                                                     "Đường ở mép: số dương là đi vào trong mặt, 50% là sát mép")
    mix: FloatProperty(name="Vị trí giữa 2 đường", default=50.0, min=0.0, max=100.0, subtype='PERCENTAGE', precision=1,
                       update=_on_change, description="50% là chính giữa, 0% / 100% là nằm trên từng đường")
    deform: BoolProperty(name="Biến dạng theo mặt", default=False, update=_on_change,
                         description="Uốn viên ngọc ôm theo bề mặt. Tắt: viên ngọc giữ nguyên dáng gốc")
    slice: BoolProperty(name="Tự chia lưới để uốn", default=True, update=_on_change,
                        description="Cắt thêm lát theo độ cong để viên ít lưới vẫn ôm được mặt. "
                                    "Tắt: giữ nguyên lưới của viên gốc")
    instance: BoolProperty(name="Instance", default=True, update=_on_change,
                           description="Mỗi viên là 1 object dùng chung mesh với viên gốc (sửa viên gốc là đổi hết). "
                                       "Tắt: gộp thành 1 mesh thật")
    flip: BoolProperty(name="Lật mặt", default=False, update=_on_change, description="Ốp sang mặt bên kia")
    seal: BoolProperty(name="Kín mép đáy", default=False, update=_on_change,
                       description="Hạ từng viên vừa đủ để mép đáy không hở khỏi mặt cong. "
                                   "Chỗ cong gắt thì viên lún nhiều hơn")
    up_axis: EnumProperty(name="Hướng lên", items=AXIS_ITEMS, default='AUTO', update=_on_change,
                          description="Phía nào của viên ngọc hướng ra ngoài")
    live: BoolProperty(name="Tự cập nhật", default=True, update=_on_change,
                       description="Sửa bề mặt, đường hoặc viên ngọc gốc thì ngọc chạy theo")
    show_more: BoolProperty(name="Thêm", default=False)


# =====================================================================
# Chọn bộ đang làm việc
# =====================================================================
def current_set(context):
    """Collection của bộ đang làm: viên đang chọn thuộc bộ nào thì là bộ đó, không thì bộ dùng gần nhất."""
    ob = context.active_object
    if ob is not None and ob.select_get():
        for c in ob.users_collection:
            if c.gem_wrap.is_set:
                return c
    c = getattr(context.scene, "gem_wrap_active", None)
    return c if c is not None and c.gem_wrap.is_set else None


def current_settings(context):
    c = current_set(context)
    return c.gem_wrap if c is not None else context.scene.gem_wrap_draft


def _world_size(ob):
    c = [ob.matrix_world @ Vector(p) for p in ob.bound_box]
    return max((a - c[0]).length for a in c)


def _own_objects():
    return {it.ob for c in _sets() for it in c.gem_wrap.items if it.ob is not None}


def _picks_line(ob):
    """Object đang Edit Mode có đang chọn đúng 1-2 đường cạnh không (chọn hết / không chọn gì = không)."""
    bm = bmesh.from_edit_mesh(ob.data)
    pairs = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select and not e.hide]
    return 0 < len(pairs) < len(bm.edges) and len(chains_from_pairs(pairs)) <= 2


def _guess_gem(context, meshes, gem):
    """Edit Mode: trong các mesh đang chọn, cái nào là viên ngọc? meshes xếp từ nhỏ tới lớn."""
    outside = [m for m in meshes if m.mode != 'EDIT']
    if outside:
        return outside[0]
    if len(meshes) >= 2 and gem not in meshes and (gem is None or not _picks_line(meshes[0])):
        return meshes[0]
    return gem


def _rails_on(s, ob):
    """Đường ốp có nằm trên mặt của object này không."""
    P = np.concatenate([np.array(json.loads(r.snap or "[]"), dtype=float).reshape(-1, 3) for r in s.rails])
    tol, inv = float(np.linalg.norm(np.ptp(P, axis=0))) * 0.03, ob.matrix_world.inverted_safe()
    near = 0
    P = P[np.unique(np.linspace(0, len(P) - 1, 24).astype(int))]
    for p in P:
        ok, co, _n, _i = ob.closest_point_on_mesh(inv @ Vector(p))
        near += ok and (ob.matrix_world @ co - Vector(p)).length < tol
    return near > len(P) * 0.7


def fresh_meshes(context, s):
    """Mesh đang chọn mà bộ này chưa dùng tới, cũng không phải bản nhân của bộ nào → chắc là muốn làm bộ mới."""
    sel = context.selected_objects
    if not 0 < len(sel) <= 8:
        return []
    used = [s.gem, s.surface] + [r.ob for r in s.rails]
    return [o for o in sel if o.type == 'MESH' and len(o.data.polygons) and o not in used
            and not any(c.gem_wrap.is_set for c in o.users_collection)]


def fill_draft(context):
    """Điền phần còn thiếu của bản nháp từ vùng chọn."""
    d = context.scene.gem_wrap_draft
    own = _own_objects()
    meshes = [o for o in context.selected_objects if o.type == 'MESH' and len(o.data.polygons) and o not in own]
    meshes.sort(key=_world_size)
    if context.mode == 'EDIT_MESH':
        d.gem = _guess_gem(context, meshes, d.gem)
    rails, surface = pick_rails(context, d.gem)
    if rails:
        store_rails(d, rails)
        if surface is not None:
            d.surface = surface
    if context.mode == 'EDIT_MESH':
        rest = [m for m in meshes if m.mode == 'EDIT' and m != d.gem]
        if d.surface is None and rest:
            d.surface = rest[-1]
    elif len(meshes) >= 2:
        d.gem, d.surface = meshes[0], meshes[-1]
    elif len(meshes) == 1 and meshes[0] not in (d.gem, d.surface):
        if d.gem is None or (d.rails and not _rails_on(d, meshes[0])):
            d.gem = meshes[0]                             # đường không nằm trên nó: là viên ngọc mới, không phải bề mặt
        elif d.surface is None:
            d.surface = meshes[0]
    if d.gem is None:
        raise GemError("Chưa có viên ngọc: chọn thêm object viên ngọc, hoặc điền ô Mẫu")
    if not d.rails:
        if d.surface is None:
            raise GemError("Chưa có đường ốp: chọn 1-2 đường cạnh trên bề mặt, hoặc 1-2 curve")
        ob = d.surface
        if ob.mode == 'EDIT':
            ob.update_from_editmode()
        store_rails(d, rails_from_faces(ob, [list(p.vertices) for p in ob.data.polygons]))
    return d


def fill_fence(context):
    """Hàng rào: object mẫu + bao nhiêu line / curve / cạnh cũng được."""
    d = context.scene.gem_wrap_draft
    own = _own_objects()
    meshes = [o for o in context.selected_objects if o.type == 'MESH' and len(o.data.polygons) and o not in own]
    meshes.sort(key=_world_size)
    if context.mode == 'EDIT_MESH':
        wire = any(not len(o.data.polygons) for o in context.objects_in_mode_unique_data)
        d.gem = meshes[0] if wire and len(meshes) == 1 else _guess_gem(context, meshes, d.gem)
    elif len(meshes) > 1:
        raise GemError("Đang chọn nhiều object có mặt: chỉ chọn 1 object rào (nhiều mảnh thì Ctrl+J gộp lại) + line / curve. "
                       "Muốn chạy theo cạnh của khối thì Tab vào chọn cạnh")
    elif meshes:
        d.gem = meshes[0]
    rails = pick_rails(context, d.gem, True)[0]
    if rails:
        store_rails(d, rails)
    if d.gem is None:
        raise GemError("Chưa có object hàng rào: chọn thêm object rào, hoặc điền ô Mẫu")
    if not d.rails:
        raise GemError("Chưa có đường: chọn thêm line / curve, hoặc Tab vào chọn cạnh")
    d.surface = None
    return d


def _nice(v):
    """Làm tròn 2 chữ số có nghĩa."""
    return 0.0 if v <= 0 else round(v, 1 - int(math.floor(math.log10(v))))


def preset(s):
    """Thông số khởi đầu theo mẫu và đường: lấp đầy đường (ngọc hở 10% chiều dài viên, tấm rào nối sát nhau)."""
    fence = s.mode == 'FENCE'
    gem = _load_gem(s)[1]
    s.depth = gem.auto_depth
    wide, deep = (float(v) for v in np.ptp(gem.hull[:, :2], axis=0))
    if fence:                                             # mảnh và cao: 1 cây cọc / 1 thanh rào
        s.kind = 'POST' if wide < gem.h * 0.3 and wide < deep * 8 else 'PANEL'
    s.gap = _nice(wide * 0.1) if not fence else _nice(wide * 2) if s.kind == 'POST' else 0.0
    s.dist = 'GAP'
    s.count = len(compute(s)[1].s)
    if not fence:
        s.dist = 'COUNT'


def create_set(context, mode='GEM'):
    fence = mode == 'FENCE'
    d = fill_fence(context) if fence else fill_draft(context)
    if d.gem == d.surface:
        raise GemError("Viên ngọc và bề mặt đang là cùng 1 object")
    if context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    coll = bpy.data.collections.new(f"{d.gem.name}_{'rao' if fence else 'op'}")
    s = coll.gem_wrap
    _BUSY[0] += 1
    try:
        s.mode = mode
        s.gem, s.surface = d.gem, d.surface
        for r in d.rails:
            it = s.rails.add()
            for k in ("ob", "kind", "data", "vcount", "closed", "snap"):
                setattr(it, k, getattr(r, k))
        context.scene.collection.children.link(coll)
        preset(s)
        s.is_set = True
        rebuild(coll)
    except Exception:
        bpy.data.collections.remove(coll)
        raise
    finally:
        _BUSY[0] -= 1
    d.rails.clear()
    d.surface = None
    context.scene.gem_wrap_active = coll
    return coll


# =====================================================================
# Operators
# =====================================================================
class _Op:
    bl_options = {'REGISTER', 'UNDO'}

    def fail(self, ex):
        self.report({'ERROR'}, str(ex))
        return {'CANCELLED'}


class GEMWRAP_OT_create(_Op, Operator):
    bl_idname = "gemwrap.create"
    bl_label = "Ốp ngọc"
    bl_description = ("Ốp ngọc từ những gì đang chọn.\n"
                      "• Edit Mode trên bề mặt: chọn 1-2 đường cạnh, viên ngọc chọn kèm từ trước.\n"
                      "• Object Mode: chọn viên ngọc + bề mặt (tự tìm 2 viền dài), hoặc chọn thêm 1-2 curve")

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH', 'EDIT_CURVE'}

    def execute(self, context):
        try:
            coll = create_set(context)
        except GemError as ex:
            return self.fail(ex)
        self.report({'INFO'}, coll.gem_wrap.info)
        return {'FINISHED'}


class GEMWRAP_OT_fence(_Op, Operator):
    bl_idname = "gemwrap.fence"
    bl_label = "Hàng rào"
    bl_description = ("Nhân object hàng rào chạy theo đường, luôn đứng thẳng.\n"
                      "• Object Mode: chọn object rào + 1 hay nhiều line / curve.\n"
                      "• Edit Mode: chọn cạnh làm đường, object rào chọn kèm từ trước")

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH', 'EDIT_CURVE'}

    def execute(self, context):
        try:
            coll = create_set(context, 'FENCE')
        except GemError as ex:
            return self.fail(ex)
        self.report({'INFO'}, coll.gem_wrap.info)
        return {'FINISHED'}


class GEMWRAP_OT_pick(_Op, Operator):
    bl_idname = "gemwrap.pick"
    bl_label = "Lấy đường"
    bl_description = "Lấy 1-2 đường cạnh đang chọn (Edit Mode) hoặc 1-2 curve đang chọn làm đường ốp"

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH', 'EDIT_CURVE'}

    def execute(self, context):
        coll = current_set(context)
        s = coll.gem_wrap if coll else context.scene.gem_wrap_draft
        fence = s.mode == 'FENCE'
        try:
            rails, surface = pick_rails(context, s.gem, fence)
            if not rails:
                raise GemError("Chưa chọn đường nào: chọn cạnh trong Edit Mode, hoặc chọn object curve")
            _BUSY[0] += 1
            try:
                store_rails(s, rails)
                if surface is not None and not fence:
                    s.surface = surface
                s.side_auto = True
            finally:
                _BUSY[0] -= 1
        except GemError as ex:
            return self.fail(ex)
        if coll:
            rebuild_safe(coll)
        self.report({'INFO'}, f"Đã lấy {len(rails)} đường")
        return {'FINISHED'}


class GEMWRAP_OT_new(_Op, Operator):
    bl_idname = "gemwrap.new"
    bl_label = "Bộ mới"
    bl_description = "Để yên bộ này, chuẩn bị ốp bộ khác"

    def execute(self, context):
        coll = current_set(context)
        d = context.scene.gem_wrap_draft
        if coll is not None:
            new = fresh_meshes(context, coll.gem_wrap)
            d.gem = new[0] if len(new) == 1 else coll.gem_wrap.gem
            for ob in coll.objects:
                if ob.name in context.view_layer.objects:
                    ob.select_set(False)
        d.rails.clear()
        d.surface = None
        context.scene.gem_wrap_active = None
        return {'FINISHED'}


class GEMWRAP_OT_choose(_Op, Operator):
    bl_idname = "gemwrap.choose"
    bl_label = "Chọn bộ"
    bl_description = "Chuyển sang chỉnh bộ này"
    name: StringProperty(options={'HIDDEN'})

    def execute(self, context):
        coll = bpy.data.collections.get(self.name)
        if coll is None or not coll.gem_wrap.is_set:
            return {'CANCELLED'}
        ob = context.active_object
        if ob is not None and any(c.gem_wrap.is_set for c in ob.users_collection):
            ob.select_set(False)
        context.scene.gem_wrap_active = coll
        return {'FINISHED'}


class GEMWRAP_OT_refresh(_Op, Operator):
    bl_idname = "gemwrap.refresh"
    bl_label = "Cập nhật"
    bl_description = "Đọc lại bề mặt, đường, viên ngọc (cả UV, vật liệu) rồi dựng lại từ đầu"

    @classmethod
    def poll(cls, context):
        return current_set(context) is not None

    def execute(self, context):
        coll = current_set(context)
        if not rebuild_safe(coll, force=True):
            return self.fail(coll.gem_wrap.warn)
        return {'FINISHED'}


class GEMWRAP_OT_apply(_Op, Operator):
    bl_idname = "gemwrap.apply"
    bl_label = "Chốt"
    bl_description = "Xong bộ này: các viên thành object bình thường, không chạy theo thông số nữa"

    @classmethod
    def poll(cls, context):
        return current_set(context) is not None

    def execute(self, context):
        coll = current_set(context)
        s = coll.gem_wrap
        n, what = s.cur_count, unit_name(s)
        s.is_set = False
        _BUSY[0] += 1
        try:
            s.gem = s.surface = s.made = None
            s.rails.clear()
            s.items.clear()
        finally:
            _BUSY[0] -= 1
        context.scene.gem_wrap_active = None
        self.report({'INFO'}, f"Đã chốt {n} {what} trong collection {coll.name}")
        return {'FINISHED'}


class GEMWRAP_OT_delete(_Op, Operator):
    bl_idname = "gemwrap.delete"
    bl_label = "Xóa bộ"
    bl_description = "Xóa các viên đã ốp của bộ này. Viên ngọc gốc và bề mặt giữ nguyên"

    @classmethod
    def poll(cls, context):
        return current_set(context) is not None

    def execute(self, context):
        coll = current_set(context)
        d = context.scene.gem_wrap_draft
        d.gem = coll.gem_wrap.gem
        context.scene.gem_wrap_active = None
        _remove_objects(_managed(coll, coll.gem_wrap))
        for ob in list(coll.objects):                     # viên user tự thêm vào: trả ra scene, không xóa
            if len(ob.users_collection) == 1:
                context.scene.collection.objects.link(ob)
        bpy.data.collections.remove(coll)
        return {'FINISHED'}


# =====================================================================
# Giao diện
# =====================================================================
class GEMWRAP_MT_sets(Menu):
    bl_idname = "GEMWRAP_MT_sets"
    bl_label = "Chọn bộ"

    def draw(self, context):
        for c in _sets():
            self.layout.operator("gemwrap.choose", text=f"{c.name}  ({c.gem_wrap.cur_count} {unit_name(c.gem_wrap)})").name = c.name


def _rails_label(s):
    n = len(s.rails)
    if not n:
        return "Chưa có đường"
    kinds = {r.kind for r in s.rails}
    what = "curve" if kinds == {'CURVE'} else ("cạnh" if kinds == {'MESH'} else "đường")
    return f"{n} {what}"


def _draw_more(layout, s):
    col = layout.column(align=True)
    col.prop(s, "show_more", icon='TRIA_DOWN' if s.show_more else 'TRIA_RIGHT', emboss=False)
    if s.show_more:
        row = col.split(factor=0.4, align=True)
        row.label(text="Hướng lên")
        row.prop(s, "up_axis", text="")
        col.prop(s, "live")
    row = layout.row(align=True)
    row.operator("gemwrap.refresh", icon='FILE_REFRESH')
    row.operator("gemwrap.apply", icon='CHECKMARK')


def _draw_fence(layout, s):
    panel = s.kind == 'PANEL'
    col = layout.column(align=True)
    col.label(text="Giữ thẳng theo trục thế giới", icon='ORIENTATION_GLOBAL')
    col.row(align=True).prop(s, "keep", expand=True)

    col = layout.column(align=True)
    col.row(align=True).prop(s, "kind", expand=True)
    row = col.row(align=True)
    row.prop_enum(s, "dist", 'COUNT')
    row.prop_enum(s, "dist", 'GAP')
    if s.dist == 'COUNT':
        col.prop(s, "count")
    if s.dist == 'GAP' or (panel and s.fill):
        col.prop(s, "gap")
    if s.slides:
        col.prop(s, "slide", slider=True)
    if not s.closed:
        col.prop(s, "start", slider=True)
        col.prop(s, "end", slider=True)
    if s.warn:
        col.label(text=s.warn, icon='ERROR')
    elif s.info:
        col.label(text=s.info, icon='INFO')
    if panel:
        col.prop(s, "fill")
    col.prop(s, "corner")

    col = layout.column(align=True)
    col.label(text="Bám đường bằng", icon='OBJECT_ORIGIN')
    col.row(align=True).prop(s, "anchor", expand=True)
    col.prop(s, "size")
    col.prop(s, "side")
    col.prop(s, "depth", slider=True)

    bend = _bends(s)
    col = layout.column(align=True)
    col.label(text="Xoay", icon='ORIENTATION_GIMBAL')
    col.row(align=True).prop(s, "lay", expand=True)
    col.prop(s, "rot", text="Quanh trục đứng")
    sub = col.column(align=True)
    sub.enabled = not bend
    sub.prop(s, "tilt")
    sub.prop(s, "pitch")

    col = layout.column(align=True)
    if panel:
        col.prop(s, "deform", text="Uốn theo đường")
        if s.deform:
            col.prop(s, "slice")
    sub = col.row()
    sub.enabled = not bend
    sub.prop(s, "instance")
    col.prop(s, "flip", text="Quay mặt trước ra sau")
    _draw_more(layout, s)


def draw_gem_wrap_ui(layout, context):
    """Vẽ UI (panel riêng + bảng N_Addons). Chỉ dùng layout."""
    if not hasattr(context.scene, "gem_wrap_draft"):
        layout.label(text="Addon chưa đăng ký đủ.", icon='ERROR')
        return
    coll = current_set(context)
    s = coll.gem_wrap if coll else context.scene.gem_wrap_draft
    if coll:
        row = layout.row(align=True)
        row.menu("GEMWRAP_MT_sets", text=coll.name, icon='OUTLINER_COLLECTION')
        row.operator("gemwrap.new", text="", icon='ADD')
        row.operator("gemwrap.delete", text="", icon='TRASH')
        new = fresh_meshes(context, s)
        if new:
            col = layout.box().column(align=True)
            col.label(text=f"Làm bộ mới từ {new[0].name if len(new) == 1 else 'vùng chọn'}:")
            row = col.row(align=True)
            row.operator("gemwrap.create", icon='OUTLINER_OB_POINTCLOUD')
            row.operator("gemwrap.fence", icon='MOD_ARRAY')
        layout.row(align=True).prop(s, "mode", expand=True)
    elif _sets():
        layout.menu("GEMWRAP_MT_sets", text="Chỉnh bộ đã ốp", icon='OUTLINER_COLLECTION')

    fence = coll is not None and s.mode == 'FENCE'
    col = layout.column(align=True)
    col.prop(s, "gem", text="Rào" if fence else "Ngọc" if coll else "Mẫu", icon='MESH_ICOSPHERE')
    if not fence:
        col.prop(s, "surface", text="Bề mặt", icon='SURFACE_DATA')
    row = col.row(align=True)
    row.label(text=_rails_label(s), icon='CHECKMARK' if s.rails else 'BLANK1')
    row.operator("gemwrap.pick", icon='EYEDROPPER')

    if not coll:
        row = layout.row(align=True)
        row.scale_y = 1.5
        row.operator("gemwrap.create", icon='OUTLINER_OB_POINTCLOUD')
        row.operator("gemwrap.fence", icon='MOD_ARRAY')
        tips = layout.column(align=True)
        tips.scale_y = 0.8
        tips.enabled = False
        tips.label(text="Ngọc: chọn ngọc + bề mặt, Tab vào")
        tips.label(text="chọn 1-2 đường cạnh, bấm Ốp ngọc")
        tips.label(text="Rào: chọn object rào + line / curve,")
        tips.label(text="bấm Hàng rào")
        return
    if fence:
        _draw_fence(layout, s)
        return

    two = len(s.rails) == 2
    col = layout.column(align=True)
    col.row(align=True).prop(s, "dist", expand=True)
    if s.dist != 'GAP':
        col.prop(s, "count")
    if s.dist != 'COUNT':
        col.prop(s, "gap")
    if s.closed or s.dist != 'COUNT':
        col.prop(s, "slide", slider=True)
    if not s.closed:
        col.prop(s, "start", slider=True)
        col.prop(s, "end", slider=True)
    if s.warn:
        col.label(text=s.warn, icon='ERROR')
    elif s.info:
        col.label(text=s.info, icon='INFO')

    col = layout.column(align=True)
    if two:
        col.prop(s, "fit")
    if two and s.fit:
        col.prop(s, "fit_ratio", slider=True)
    else:
        col.prop(s, "size")
        if two:
            col.prop(s, "mix", slider=True)
        else:
            col.prop(s, "side")
    col.prop(s, "depth", slider=True)
    if not s.deform and s.surface:
        col.prop(s, "seal")

    col = layout.column(align=True)
    col.label(text="Xoay viên", icon='ORIENTATION_GIMBAL')
    col.row(align=True).prop(s, "lay", expand=True)
    col.prop(s, "rot")
    sub = col.column(align=True)
    sub.enabled = not s.deform                            # viên uốn theo mặt thì không lật / ngửa được
    sub.prop(s, "tilt")
    sub.prop(s, "pitch")

    col = layout.column(align=True)
    col.prop(s, "deform")
    if s.deform:
        col.prop(s, "slice")
    sub = col.row()
    sub.enabled = not s.deform                            # mỗi viên uốn một kiểu nên không chung mesh được
    sub.prop(s, "instance")
    col.prop(s, "flip")

    _draw_more(layout, s)


class GEMWRAP_PT_panel(Panel):
    bl_idname = "GEMWRAP_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Edit'
    bl_label = "Ốp Ngọc"

    def draw(self, context):
        draw_gem_wrap_ui(self.layout, context)


classes = (
    GEMWRAP_PG_rail,
    GEMWRAP_PG_item,
    GEMWRAP_PG_set,
    GEMWRAP_OT_create,
    GEMWRAP_OT_fence,
    GEMWRAP_OT_pick,
    GEMWRAP_OT_new,
    GEMWRAP_OT_choose,
    GEMWRAP_OT_refresh,
    GEMWRAP_OT_apply,
    GEMWRAP_OT_delete,
    GEMWRAP_MT_sets,
    GEMWRAP_PT_panel,
)
_HANDLERS = (("depsgraph_update_post", _on_depsgraph), ("undo_post", _on_undo), ("redo_post", _on_undo),
             ("load_post", _on_load))


def register():
    for c in classes:
        if not getattr(c, "is_registered", False):
            bpy.utils.register_class(c)
    bpy.types.Collection.gem_wrap = PointerProperty(type=GEMWRAP_PG_set)
    bpy.types.Scene.gem_wrap_draft = PointerProperty(type=GEMWRAP_PG_set)
    bpy.types.Scene.gem_wrap_active = PointerProperty(type=bpy.types.Collection)
    for name, fn in _HANDLERS:
        lst = getattr(bpy.app.handlers, name)
        if fn not in lst:
            lst.append(fn)


def unregister():
    for name, fn in _HANDLERS:
        lst = getattr(bpy.app.handlers, name)
        if fn in lst:
            lst.remove(fn)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _on_load()
    for owner, attr in ((bpy.types.Scene, "gem_wrap_active"), (bpy.types.Scene, "gem_wrap_draft"),
                        (bpy.types.Collection, "gem_wrap")):
        if hasattr(owner, attr):
            delattr(owner, attr)
    for c in reversed(classes):
        if getattr(c, "is_registered", False):
            bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
