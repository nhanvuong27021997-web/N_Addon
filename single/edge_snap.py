bl_info = {
    "name": "Edge Snap & Fill (Bám cạnh theo mẫu + Tạo face)",
    "author": "N_Addons",
    "version": (1, 1, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > Edit > Edge Snap & Fill",
    "description": "Căn đường cạnh xấu theo cạnh / curve mẫu (không đụng mẫu, ít lệch khoảng cách). "
                   "Tạo face đều từ 2 đường cạnh: chỉnh mật độ, giữ điểm cũ, thêm lưới chỗ cong, nối tiếp face mẫu",
    "category": "Mesh",
}

"""Edge Snap & Fill.

1. BÁM CẠNH THEO MẪU
   - "Lấy mẫu": cạnh đang chọn (Edit Mode, được nhiều object), hoặc object Curve / mesh dây (Object Mode,
     hay chọn kèm khi đang Edit Mode). Mẫu nhớ theo object (sửa mẫu rồi căn tiếp vẫn theo dáng mới) + bản chụp
     vị trí (dùng khi mẫu đã bị xoá / đổi topo).
   - "Căn theo mẫu": từng chuỗi cạnh đang chọn được kéo lên đường mẫu gần nhất.
       Bám gần nhất (mặc định): mỗi điểm đi thẳng tới chỗ gần nhất trên mẫu → ít xê dịch nhất, cạnh ngang
       không bị xiên. Điểm nào chiếu ra bị đảo thứ tự / chồng nhau (chỗ cong gắt) thì được rải lại theo tỉ lệ
       khoảng cách cũ giữa 2 điểm tốt hai bên → không gập, không dồn cục.
       Giữ tỉ lệ / Chia đều: rải lại dọc mẫu giữa 2 đầu.
   - Điểm thuộc chính mẫu (mẫu cùng mesh) không bao giờ bị dời.

2. TẠO FACE TỪ 2 CẠNH
   - Chọn 2 đường cạnh (hở hoặc cùng kín). Lưới quad nối 2 đường, cột ghép theo tỉ lệ chiều dài.
     Đều: rải đều theo Số đoạn. Giữ điểm: giữ nguyên điểm cũ 2 bên, chỉ chèn điểm vào bên thưa cho khớp.
     Thêm chỗ cong: như Đều + tự thêm cột ở chỗ cong (mỗi ô không quẹo quá Góc tối đa).
   - Một đường là viền của face có sẵn (face mẫu): giữ nguyên điểm của nó, đường kia rải theo → Số đoạn dọc
     không chỉnh được. Số hàng ngang chỉnh được (0 = tự lấy theo cỡ ô của face mẫu). Face mới cùng chiều pháp tuyến, cùng vật liệu với face mẫu.
"""

import json
import math
from bisect import bisect_left
from collections import defaultdict

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Matrix, Vector
from mathutils.geometry import interpolate_bezier

TINY = 1e-12
CORNER_ANGLE = math.radians(30.0)   # góc quẹo ≥ ngưỡng này = góc nhọn (giữ lại khi căn / rải điểm)


class SnapError(Exception):
    pass


class FillError(Exception):
    pass


# =====================================================================
# Tiện ích chung
# =====================================================================
def _norm(a, axis=-1):
    return np.sqrt((a * a).sum(axis))


def _to_world(M, P):
    M = np.array(M, dtype=float)
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    return P @ M[:3, :3].T + M[:3, 3]


def chains_from_pairs(pairs):
    """Tách đồ thị cạnh (cặp chỉ số đỉnh) thành các chuỗi đơn → list (path, closed).
    Chuỗi dừng ở đỉnh rẽ nhánh / đầu mút; vòng kín không nhánh → closed=True."""
    adj = defaultdict(list)
    for a, b in pairs:
        if a != b and b not in adj[a]:
            adj[a].append(b)
            adj[b].append(a)
    used = set()

    def key(a, b):
        return (a, b) if a < b else (b, a)

    out = []
    for s in list(adj):
        if len(adj[s]) == 2:
            continue
        for nb in adj[s]:
            if key(s, nb) in used:
                continue
            used.add(key(s, nb))
            path = [s]
            prev, cur = s, nb
            while True:
                path.append(cur)
                if len(adj[cur]) != 2:
                    break
                nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                if key(cur, nxt) in used:
                    break
                used.add(key(cur, nxt))
                prev, cur = cur, nxt
            if len(path) > 2 and path[0] == path[-1]:
                out.append((path[:-1], True))
            else:
                out.append((path, False))
    for s in list(adj):
        for nb in adj[s]:
            if key(s, nb) in used:
                continue
            used.add(key(s, nb))
            path = [s]
            prev, cur = s, nb
            guard = 0
            while cur != s and guard < 10_000_000:
                path.append(cur)
                nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                used.add(key(cur, nxt))
                prev, cur = cur, nxt
                guard += 1
            out.append((path, True))
    return out


# =====================================================================
# Đường mẫu (polyline) — chiếu điểm / lấy điểm theo chiều dài
# =====================================================================
class Poly:
    """Polyline mẫu trong World. t = chiều dài cung tính từ điểm đầu.
    Mẫu hở: t < 0 hoặc t > L = kéo dài thẳng theo hướng 2 đầu."""

    def __init__(self, pts, closed=False):
        P = np.asarray(pts, dtype=float).reshape(-1, 3)
        if len(P):
            keep = [0]
            for i in range(1, len(P)):
                if np.linalg.norm(P[i] - P[keep[-1]]) > 1e-9:
                    keep.append(i)
            P = P[keep]
        if closed and len(P) > 2 and np.linalg.norm(P[-1] - P[0]) <= 1e-9:
            P = P[:-1]
        if closed and len(P) < 3:
            closed = False
        if len(P) < 2:
            raise SnapError("Mẫu cần ít nhất 2 điểm")
        self.pts = P
        self.closed = bool(closed)
        if self.closed:
            A, B = P, np.roll(P, -1, axis=0)
        else:
            A, B = P[:-1], P[1:]
        self.A = A
        self.D = B - A
        self.seg = _norm(self.D)
        self.S = np.concatenate([[0.0], np.cumsum(self.seg)])
        self.L = float(self.S[-1])
        self.dir0 = self.D[0] / max(self.seg[0], TINY)
        self.dir1 = self.D[-1] / max(self.seg[-1], TINY)
        # góc nhọn của mẫu (tham số t) — để điểm gần nhất bám đúng vào góc, không cắt góc
        T = self.D / np.maximum(self.seg, TINY)[:, None]
        if self.closed:
            cosang = (np.roll(T, 1, axis=0) * T).sum(-1)
            idx = np.arange(len(T))
        else:
            cosang = (T[:-1] * T[1:]).sum(-1)
            idx = np.arange(1, len(T))
        ang = np.arccos(np.clip(cosang, -1.0, 1.0))
        sel = ang >= CORNER_ANGLE
        self.corner_t = self.S[idx[sel]].astype(float)
        self.corner_ang = ang[sel]

    def project(self, P, extend=True):
        """→ (t, dist): tham số chiều dài + khoảng cách tới điểm gần nhất."""
        P = np.asarray(P, dtype=float).reshape(-1, 3)
        n, m = len(P), len(self.A)
        t = np.empty(n)
        d = np.empty(n)
        inv = 1.0 / np.maximum(self.seg ** 2, TINY)
        chunk = max(1, 400_000 // max(m, 1))
        for s0 in range(0, n, chunk):
            Pc = P[s0:s0 + chunk]
            AP = Pc[:, None, :] - self.A[None, :, :]
            raw = np.einsum('kmj,mj->km', AP, self.D) * inv
            s = np.clip(raw, 0.0, 1.0)
            F = self.A[None, :, :] + s[..., None] * self.D[None, :, :]
            d2 = ((Pc[:, None, :] - F) ** 2).sum(-1)
            idx = d2.argmin(1)
            r = np.arange(len(Pc))
            tt = self.S[idx] + s[r, idx] * self.seg[idx]
            dd = np.sqrt(d2[r, idx])
            if extend and not self.closed:
                lo = (idx == 0) & (raw[r, idx] < 0)
                if lo.any():
                    q = Pc[lo] - self.A[0]
                    tl = q @ self.dir0
                    tt[lo] = tl
                    dd[lo] = _norm(q - tl[:, None] * self.dir0)
                hi = (idx == m - 1) & (raw[r, idx] > 1)
                if hi.any():
                    q = Pc[hi] - (self.A[-1] + self.D[-1])
                    th = q @ self.dir1
                    tt[hi] = self.L + th
                    dd[hi] = _norm(q - th[:, None] * self.dir1)
            t[s0:s0 + chunk] = tt
            d[s0:s0 + chunk] = dd
        return t, d

    def eval(self, t):
        t = np.asarray(t, dtype=float).reshape(-1)
        if self.closed:
            t = np.mod(t, self.L)
        idx = np.clip(np.searchsorted(self.S, t, side='right') - 1, 0, len(self.seg) - 1)
        f = (t - self.S[idx]) / np.maximum(self.seg[idx], TINY)
        if self.closed:
            f = np.clip(f, 0.0, 1.0)
        return self.A[idx] + f[:, None] * self.D[idx]


def _lis(vals, gap):
    """Dãy con tăng dài nhất (bước tăng > gap) → list chỉ số."""
    tails, tidx = [], []
    prev = [-1] * len(vals)
    for i, x in enumerate(vals):
        p = bisect_left(tails, x - gap)
        if p == len(tails):
            tails.append(x)
            tidx.append(i)
        elif x < tails[p]:
            tails[p] = x
            tidx[p] = i
        else:
            continue
        prev[i] = tidx[p - 1] if p > 0 else -1
    out = []
    i = tidx[-1] if tidx else -1
    while i >= 0:
        out.append(i)
        i = prev[i]
    return out[::-1]


def _fill_between(T, c, anchors):
    """Giữ T ở các điểm neo, điểm còn lại rải theo tỉ lệ chiều dài cũ c giữa 2 neo kề."""
    out = np.array(T, dtype=float)
    n = len(out)
    a = list(anchors)
    if not a:
        return out
    for k in range(len(a) - 1):
        i, j = a[k], a[k + 1]
        if j - i > 1:
            span = c[j] - c[i]
            for m in range(i + 1, j):
                f = (c[m] - c[i]) / span if span > TINY else (m - i) / (j - i)
                out[m] = T[i] + f * (T[j] - T[i])
    scale = 1.0
    if len(a) >= 2:
        dc = c[a[-1]] - c[a[0]]
        if dc > TINY:
            s = (T[a[-1]] - T[a[0]]) / dc
            if s > 1e-9:
                scale = s
    for m in range(0, a[0]):
        out[m] = T[a[0]] - (c[a[0]] - c[m]) * scale
    for m in range(a[-1] + 1, n):
        out[m] = T[a[-1]] + (c[m] - c[a[-1]]) * scale
    return out


def _wrap(x, L):
    return (x + 0.5 * L) % L - 0.5 * L


def _snap_corner_params(T, sign, poly, closed):
    """Góc nhọn của mẫu nằm giữa 2 điểm liền kề → dời điểm gần hơn (theo dọc mẫu) vào đúng góc."""
    n = len(T)
    if n < 2 or not len(poly.corner_t):
        return T
    L = poly.L
    V = sign * np.asarray(T, dtype=float)
    Vx = np.concatenate([V, [V[0] + L]]) if closed else V.copy()
    lo, hi = Vx[0], Vx[-1]
    tol = 1e-9 * max(L, 1.0)
    fixed = set()
    for k in np.argsort(-poly.corner_ang):
        c = sign * float(poly.corner_t[k])
        if poly.closed:
            c = lo + ((c - lo) % L)
        if not (lo - tol <= c <= hi + tol):
            continue
        j = int(np.searchsorted(Vx, c))
        cands = [x for x in (j - 1, j) if 0 <= x < len(Vx)]
        if any(abs(Vx[x] - c) <= tol for x in cands):
            continue
        cands.sort(key=lambda x: abs(Vx[x] - c))
        for x in cands:
            vid = x % n if closed else x
            if vid in fixed:
                continue
            left = Vx[x - 1] if x > 0 else -np.inf
            right = Vx[x + 1] if x + 1 < len(Vx) else np.inf
            if not (left < c < right):
                continue
            Vx[x] = c
            if closed and x == len(Vx) - 1:
                Vx[0] = c - L
            elif closed and x == 0:
                Vx[-1] = c + L
            fixed.add(vid)
            break
    return sign * Vx[:n]


def solve_chain(P, closed, poly, spacing='NEAREST', outside='EXTEND', corners=True):
    """Đưa chuỗi điểm P (n×3, World, theo thứ tự) lên đường mẫu poly.
    → (Q n×3, moved bool n). Điểm 'moved'=False giữ nguyên (ngoài mẫu khi outside='KEEP').
    corners: góc nhọn của mẫu được 1 điểm bám đúng vào (không cắt góc)."""
    P = np.asarray(P, dtype=float).reshape(-1, 3)
    n = len(P)
    if n == 0:
        return P.copy(), np.zeros(0, bool)
    if closed and n < 3:
        closed = False
    if closed and not poly.closed:
        raise SnapError("Vòng cạnh kín cần mẫu kín (curve cyclic / vòng cạnh)")
    t, dist = poly.project(P)
    L = poly.L
    rot = 0
    if closed:
        rot = int(np.argmin(dist))
        P = np.roll(P, -rot, axis=0)
        t = np.roll(t, -rot)
        dist = np.roll(dist, -rot)
    seg = _norm(np.diff(P, axis=0)) if n > 1 else np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(seg)])
    C = float(c[-1])
    if poly.closed:
        dt = _wrap(np.diff(t), L) if n > 1 else np.zeros(0)
        T = t[0] + np.concatenate([[0.0], np.cumsum(dt)])
    else:
        T = t.copy()
    Cc = C
    if closed:
        total = T[-1] - T[0] + _wrap(t[0] - t[-1], L)
        if abs(total) < 0.5 * L:
            raise SnapError("Vòng cạnh không chạy vòng quanh mẫu kín")
        sign = 1.0 if total > 0 else -1.0
        Cc = C + float(np.linalg.norm(P[0] - P[-1]))
    else:
        sign = 1.0 if T[-1] >= T[0] else -1.0
    avg = (Cc if closed else C) / max(n if closed else n - 1, 1)
    gap = max(avg, L * 1e-6, 1e-9) * 1e-3

    if n > 1 and spacing == 'NEAREST':
        Vv = sign * T
        if closed:
            start, end = Vv[0], Vv[0] + L
            cand = [i for i in range(1, n) if start + gap < Vv[i] < end - gap]
            sub = _lis([Vv[i] for i in cand], gap)
            anchors = [0] + [cand[i] for i in sub] + [n]
            Vx = np.concatenate([Vv, [end]])
            cx = np.concatenate([c, [Cc]])
            T = sign * _fill_between(Vx, cx, anchors)[:n]
        else:
            anchors = _lis(list(Vv), gap)
            T = sign * _fill_between(Vv, c, anchors)
    elif n > 1 and spacing in ('KEEP', 'EVEN'):
        if closed:
            frac = c / Cc if (spacing == 'KEEP' and Cc > TINY) else np.arange(n) / n
            ang = 2.0 * math.pi * (t - sign * frac * L) / L
            off = math.atan2(np.sin(ang).mean(), np.cos(ang).mean()) * L / (2.0 * math.pi)
            T = off + sign * frac * L
        else:
            frac = c / C if (spacing == 'KEEP' and C > TINY) else np.linspace(0.0, 1.0, n)
            T = T[0] + frac * (T[-1] - T[0])

    if corners and n > 1:
        T = _snap_corner_params(T, sign, poly, closed)
    moved = np.ones(n, bool)
    if outside == 'KEEP' and not poly.closed:
        tol = 1e-6 * max(L, 1e-9)
        moved = (T >= -tol) & (T <= L + tol)
    Q = poly.eval(T)
    Q[~moved] = P[~moved]
    if rot:
        Q = np.roll(Q, rot, axis=0)
        moved = np.roll(moved, rot)
    return Q, moved


def _best_poly(Pw, polys):
    best, bd = None, None
    for p in polys:
        d = float(p.project(Pw)[1].mean())
        if bd is None or d < bd:
            best, bd = p, d
    return best


def align_bmesh(bm, mw, polys, locked=(), spacing='NEAREST', outside='EXTEND', factor=1.0, corners=True):
    """Căn các chuỗi cạnh đang chọn trong bm theo polys (World). locked = chỉ số đỉnh không được dời.
    → (số điểm đã dời, list cảnh báo)."""
    if not polys:
        raise SnapError("Chưa có mẫu")
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    locked = set(locked)
    warn = []
    pairs = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select and not e.hide]
    in_edge = {i for p in pairs for i in p}
    loose = [v.index for v in bm.verts if v.select and not v.hide and v.index not in in_edge]
    M = np.array(mw, dtype=float)
    acc = {}

    def add(i, q):
        if i in acc:
            acc[i][0] += q
            acc[i][1] += 1
        else:
            acc[i] = [np.array(q, dtype=float), 1]

    for path, closed in chains_from_pairs(pairs):
        if all(i in locked for i in path):
            continue
        Pw = _to_world(M, [bm.verts[i].co for i in path])
        poly = _best_poly(Pw, polys)
        try:
            Q, mv = solve_chain(Pw, closed, poly, spacing, outside, corners)
        except SnapError as ex:
            if str(ex) not in warn:
                warn.append(str(ex))
            continue
        for i, q, m in zip(path, Q, mv):
            if m:
                add(i, q)
    if loose:
        Pw = _to_world(M, [bm.verts[i].co for i in loose])
        best_q = None
        best_d = None
        for p in polys:
            t, d = p.project(Pw, extend=(outside != 'KEEP'))
            if outside == 'KEEP' and not p.closed:
                t = np.clip(t, 0.0, p.L)
            q = p.eval(t)
            d = _norm(q - Pw)
            if best_q is None:
                best_q, best_d = q, d
            else:
                better = d < best_d
                best_q[better] = q[better]
                best_d[better] = d[better]
        for i, q in zip(loose, best_q):
            add(i, q)

    inv = mw.inverted_safe()
    moved = 0
    for i, (s, k) in acc.items():
        if i in locked:
            continue
        v = bm.verts[i]
        tgt = inv @ Vector((s / k).tolist())
        new = v.co.lerp(tgt, factor)
        if (new - v.co).length > 0.0:
            moved += 1
        v.co = new
    return moved, warn


# =====================================================================
# Lấy mẫu: mesh / curve → polylines (World)
# =====================================================================
def curve_polylines(ob, spline_ids=None, depsgraph=None):
    """Polyline World của các spline (Bezier/Poly tính trực tiếp, NURBS qua mesh đã evaluate)."""
    mw = ob.matrix_world
    out = []
    has_nurbs = False
    splines = list(ob.data.splines)
    for si, sp in enumerate(splines):
        if spline_ids is not None and si not in spline_ids:
            continue
        cyc = bool(sp.use_cyclic_u)
        pts = []
        if sp.type == 'BEZIER':
            bp = sp.bezier_points
            if len(bp) < 2:
                continue
            nseg = len(bp) if cyc else len(bp) - 1
            res = int(max(8, min(64, 4000 // max(nseg, 1))))
            for i in range(nseg):
                a, b = bp[i], bp[(i + 1) % len(bp)]
                seg = interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, res + 1)
                pts.extend(seg if (i == nseg - 1 and not cyc) else seg[:-1])
        elif sp.type == 'POLY':
            pts = [p.co.xyz for p in sp.points]
        else:
            has_nurbs = True
            continue
        if len(pts) >= 2:
            out.append(([tuple(mw @ Vector(p)) for p in pts], cyc))
    if has_nurbs:
        dg = depsgraph or bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = None
        try:
            me = ev.to_mesh()
            if me is not None and len(me.polygons) == 0:
                co = [tuple(mw @ v.co) for v in me.vertices]
                for path, cl in chains_from_pairs([tuple(e.vertices) for e in me.edges]):
                    out.append(([co[i] for i in path], cl))
            else:
                for sp in splines:
                    if sp.type == 'NURBS':
                        out.append(([tuple(mw @ p.co.xyz) for p in sp.points], bool(sp.use_cyclic_u)))
        finally:
            if me is not None:
                ev.to_mesh_clear()
    return out


def _selected_spline_ids(ob):
    ids = []
    for si, sp in enumerate(ob.data.splines):
        if sp.type == 'BEZIER':
            sel = any(p.select_control_point for p in sp.bezier_points)
        else:
            sel = any(p.select for p in sp.points)
        if sel:
            ids.append(si)
    return ids or None


def _mesh_coords_for(ob, idx):
    """→ (vcount, World coords của idx) đọc dữ liệu đang sống (Edit Mode thì từ bmesh)."""
    M = np.array(ob.matrix_world, dtype=float)
    if ob.mode == 'EDIT':
        bm = bmesh.from_edit_mesh(ob.data)
        bm.verts.ensure_lookup_table()
        n = len(bm.verts)
        if any(i >= n for i in idx):
            return n, None
        return n, _to_world(M, [bm.verts[i].co for i in idx])
    vs = ob.data.vertices
    n = len(vs)
    if any(i >= n for i in idx):
        return n, None
    return n, _to_world(M, [vs[i].co for i in idx])


def _mesh_entry_from_edit(ob):
    bm = bmesh.from_edit_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    pairs = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select and not e.hide]
    if not pairs:
        return None
    chains = chains_from_pairs(pairs)
    M = np.array(ob.matrix_world, dtype=float)
    snap = [_to_world(M, [bm.verts[i].co for i in p]).ravel().tolist() for p, _c in chains]
    return {"kind": "MESH", "obj": ob.name, "vcount": len(bm.verts),
            "chains": [p for p, _c in chains], "closed": [c for _p, c in chains], "snap": snap}


def _mesh_entry_from_object(ob):
    me = ob.data
    face_keys = set()
    for poly in me.polygons:
        face_keys.update(poly.edge_keys)
    pairs = [tuple(e.vertices) for e in me.edges if e.key not in face_keys]
    if not pairs:
        return None
    chains = chains_from_pairs(pairs)
    M = np.array(ob.matrix_world, dtype=float)
    snap = [_to_world(M, [me.vertices[i].co for i in p]).ravel().tolist() for p, _c in chains]
    return {"kind": "MESH", "obj": ob.name, "vcount": len(me.vertices),
            "chains": [p for p, _c in chains], "closed": [c for _p, c in chains], "snap": snap}


def _curve_entry(ob, spline_ids=None):
    lines = curve_polylines(ob, spline_ids)
    if not lines:
        return None
    return {"kind": "CURVE", "obj": ob.name, "splines": spline_ids,
            "closed": [c for _p, c in lines],
            "snap": [np.asarray(p, dtype=float).ravel().tolist() for p, _c in lines]}


def build_reference(context):
    """Đọc mẫu từ ngữ cảnh hiện tại → (entries, nhãn) hoặc raise SnapError."""
    entries = []
    mode = context.mode
    if mode == 'EDIT_MESH':
        for ob in context.objects_in_mode_unique_data:
            if ob.type == 'MESH':
                ent = _mesh_entry_from_edit(ob)
                if ent:
                    entries.append(ent)
        if not entries:
            for ob in context.selected_objects:
                if ob.mode == 'EDIT':
                    continue
                if ob.type == 'CURVE':
                    ent = _curve_entry(ob)
                elif ob.type == 'MESH':
                    ent = _mesh_entry_from_object(ob)
                else:
                    ent = None
                if ent:
                    entries.append(ent)
        if not entries:
            raise SnapError("Chọn cạnh làm mẫu (hoặc chọn kèm 1 object Curve)")
    elif mode == 'EDIT_CURVE':
        for ob in context.objects_in_mode_unique_data:
            if ob.type == 'CURVE':
                ent = _curve_entry(ob, _selected_spline_ids(ob))
                if ent:
                    entries.append(ent)
        if not entries:
            raise SnapError("Curve chưa có đoạn nào dùng được")
    elif mode == 'OBJECT':
        obs = list(context.selected_objects)
        if context.active_object and context.active_object not in obs:
            obs.append(context.active_object)
        bad_mesh = False
        for ob in obs:
            ent = None
            if ob.type == 'CURVE':
                ent = _curve_entry(ob)
            elif ob.type == 'MESH':
                ent = _mesh_entry_from_object(ob)
                bad_mesh = bad_mesh or ent is None
            if ent:
                entries.append(ent)
        if not entries:
            if bad_mesh:
                raise SnapError("Mesh có face: vào Edit Mode chọn cạnh mẫu rồi bấm Lấy mẫu")
            raise SnapError("Chọn object Curve / mesh dây làm mẫu")
    else:
        raise SnapError("Dùng trong Object Mode, Edit Mesh hoặc Edit Curve")
    nline = sum(len(e["snap"]) for e in entries)
    names = ", ".join(sorted({e["obj"] for e in entries}))
    kinds = {e["kind"] for e in entries}
    kind_txt = "curve" if kinds == {"CURVE"} else ("cạnh" if kinds == {"MESH"} else "cạnh + curve")
    label = f"{nline} đường · {names} ({kind_txt})"
    return entries, label


def resolve_reference(data):
    """entries (đã lưu) → (polys, locks {tên object: set chỉ số đỉnh}, ghi chú, entries với snap mới)."""
    polys, notes = [], []
    locks = defaultdict(set)
    for ent in data.get("entries", []):
        ob = bpy.data.objects.get(ent.get("obj", ""))
        lines = None
        if ent.get("kind") == "MESH" and ob is not None and ob.type == 'MESH':
            idx = [i for ch in ent["chains"] for i in ch]
            n, co = _mesh_coords_for(ob, idx)
            if co is not None and n == ent.get("vcount"):
                lines, k = [], 0
                for ch, cl in zip(ent["chains"], ent["closed"]):
                    lines.append((co[k:k + len(ch)], cl))
                    k += len(ch)
                locks[ob.name].update(idx)
        elif ent.get("kind") == "CURVE" and ob is not None and ob.type == 'CURVE':
            ids = ent.get("splines")
            if ids is not None and any(i >= len(ob.data.splines) for i in ids):
                ids = None
            lines = curve_polylines(ob, ids) or None
        if lines is None:
            lines = [(np.asarray(s, dtype=float).reshape(-1, 3), cl) for s, cl in zip(ent["snap"], ent["closed"])]
            notes.append(f"Mẫu '{ent.get('obj', '?')}' đã đổi / mất → dùng vị trí lúc lấy mẫu")
        else:
            ent["snap"] = [np.asarray(p, dtype=float).ravel().tolist() for p, _c in lines]
            ent["closed"] = [bool(c) for _p, c in lines]
        for pts, cl in lines:
            try:
                polys.append(Poly(pts, cl))
            except SnapError:
                pass
    return polys, locks, notes


def _ref_data(scene):
    s = getattr(scene, "edge_snap", None)
    if s is None or not s.ref_json:
        return None
    try:
        return json.loads(s.ref_json)
    except ValueError:
        return None


def _store_ref(scene, data, label=None):
    s = scene.edge_snap
    s.ref_json = json.dumps(data) if data else ""
    if label is not None:
        s.ref_label = label
    s.ref_version += 1
    _tag_redraw()


# =====================================================================
# TẠO FACE TỪ 2 ĐƯỜNG CẠNH
# =====================================================================
class _Rail:
    """Một đường cạnh (BMVert theo thứ tự). P/u: polyline World + tham số chiều dài chuẩn hoá 0..1."""

    def __init__(self, bm, verts, closed, M):
        self.bm = bm
        self.M = M
        self.closed = bool(closed)
        self.offset = 0.0
        self.set_verts(verts)

    def set_verts(self, verts):
        self.verts = list(verts)
        n = len(self.verts)
        cnt = n if self.closed else n - 1
        self.edges = [self.bm.edges.get((self.verts[k], self.verts[(k + 1) % n])) for k in range(cnt)]
        P = _to_world(self.M, [v.co for v in self.verts])
        if self.closed:
            P = np.vstack([P, P[:1]])
        seg = _norm(np.diff(P, axis=0))
        s = np.concatenate([[0.0], np.cumsum(seg)])
        self.L = float(s[-1])
        self.u = s / self.L if self.L > TINY else np.linspace(0.0, 1.0, len(P))
        self.P = P

    @property
    def nseg(self):
        return len(self.P) - 1

    def eval(self, u):
        u = np.asarray(u, dtype=float).reshape(-1)
        if self.closed:
            u = np.mod(u + self.offset, 1.0)
        idx = np.clip(np.searchsorted(self.u, u, side='right') - 1, 0, len(self.P) - 2)
        du = np.maximum(self.u[idx + 1] - self.u[idx], TINY)
        f = np.clip((u - self.u[idx]) / du, 0.0, 1.0)
        return self.P[idx] + f[:, None] * (self.P[idx + 1] - self.P[idx])

    def vertex_u(self, i):
        return float(self.u[i])

    def vertex_s(self, i):
        """Tham số (theo eval, đã trừ offset) của đỉnh i."""
        return float((self.u[i] - self.offset) % 1.0) if (self.closed and self.offset) else float(self.u[i])

    def reversed_copy(self):
        r = _Rail(self.bm, self.verts[::-1] if not self.closed else [self.verts[0]] + self.verts[:0:-1],
                  self.closed, self.M)
        return r

    def rotated(self, k):
        return _Rail(self.bm, self.verts[k:] + self.verts[:k], self.closed, self.M)


def _turning(P, closed):
    """Góc quẹo (rad) tại mỗi đỉnh của polyline P (closed: P có điểm cuối = điểm đầu)."""
    D = np.diff(P, axis=0)
    ln = _norm(D)
    T = D / np.maximum(ln, TINY)[:, None]
    n = len(P)
    phi = np.zeros(n)
    if len(T) >= 2:
        cosang = np.clip((T[:-1] * T[1:]).sum(-1), -1.0, 1.0)
        phi[1:-1] = np.arccos(cosang)
    if closed and len(T) >= 2:
        a = float(np.arccos(np.clip((T[-1] * T[0]).sum(), -1.0, 1.0)))
        phi[0] = phi[-1] = a
    return phi


def _smooth_map(g, k=15):
    """Làm mượt ánh xạ (bỏ bậc thang của DTW), giữ 2 đầu 0 / 1, không giảm."""
    pad = k // 2
    gp = np.concatenate([2 * g[0] - g[pad:0:-1], g, 2 * g[-1] - g[-2:-pad - 2:-1]])
    out = np.convolve(gp, np.ones(k) / k, mode='valid')
    out = np.maximum.accumulate(np.clip(out, 0.0, 1.0))
    out[0], out[-1] = 0.0, 1.0
    return out


class _Corr:
    """Ghép 2 đường theo khoảng cách gần nhất (DTW) → tham số chung w ∈ [0,1].
    Đoạn song song: cạnh ngang đi thẳng sang đường kia; chỗ cong: xoè quạt tự nhiên."""

    def __init__(self, A, B):
        h = max(0.5 * (A.L + B.L) / 400.0, TINY)
        nA = int(min(1500, max(32, round(A.L / h))))
        nB = int(min(1500, max(32, round(B.L / h))))
        sa = np.linspace(0.0, 1.0, nA + 1)
        sb = np.linspace(0.0, 1.0, nB + 1)
        PA, PB = A.eval(sa), B.eval(sb)
        D2 = (PA * PA).sum(1)[:, None] + (PB * PB).sum(1)[None, :] - 2.0 * (PA @ PB.T)
        D = np.sqrt(np.maximum(D2, 0.0))
        C = np.empty_like(D)
        C[0] = np.cumsum(D[0])
        inf = np.array([np.inf])
        for i in range(1, nA + 1):
            prev = C[i - 1]
            tmp = D[i] + np.minimum(prev, np.concatenate([inf, prev[:-1]]))
            S = np.cumsum(D[i])
            C[i] = np.minimum.accumulate(tmp - S) + S
        i, j = nA, nB
        pi, pj = [i], [j]
        while i > 0 or j > 0:
            if i == 0:
                j -= 1
            elif j == 0:
                i -= 1
            else:
                a, b, c = C[i - 1, j - 1], C[i - 1, j], C[i, j - 1]
                if a <= b and a <= c:
                    i, j = i - 1, j - 1
                elif b <= c:
                    i -= 1
                else:
                    j -= 1
            pi.append(i)
            pj.append(j)
        ua = sa[np.array(pi[::-1])]
        ub = sb[np.array(pj[::-1])]
        dw = 0.5 * (np.abs(np.diff(ua)) * A.L + np.abs(np.diff(ub)) * B.L) + 1e-12
        W = np.concatenate([[0.0], np.cumsum(dw)])
        W /= W[-1]
        G = np.linspace(0.0, 1.0, 2001)
        self.G = G
        self.gA = _smooth_map(np.interp(G, W, ua))
        self.gB = _smooth_map(np.interp(G, W, ub))
        self._iA = self.gA + G * 1e-9
        self._iB = self.gB + G * 1e-9

    def sa(self, w):
        return float(np.interp(w, self.G, self.gA))

    def sb(self, w):
        return float(np.interp(w, self.G, self.gB))

    def w_from_a(self, s):
        return float(np.interp(s, self._iA, self.G))

    def w_from_b(self, s):
        return float(np.interp(s, self._iB, self.G))


def _adaptive_w(corr, rails_maps, base, angle, closed):
    """Phân bố cột theo w: tối thiểu 'base' đoạn đều, chỗ cong thêm cột để mỗi đoạn quẹo ≤ angle."""
    K = 2048
    grid = np.linspace(0.0, 1.0, K + 1)
    mids = 0.5 * (grid[:-1] + grid[1:])
    rate = np.zeros(K)
    for r, g in rails_maps:
        phi = _turning(r.P, closed)
        segturn = 0.5 * (phi[:-1] + phi[1:])
        du = np.maximum(np.diff(r.u), TINY)
        seg_rate = segturn / du
        s_mid = np.interp(mids, corr.G, g)
        ds_dw = np.diff(np.interp(grid, corr.G, g)) * K
        uu = np.mod(s_mid + r.offset, 1.0) if closed else s_mid
        idx = np.clip(np.searchsorted(r.u, uu, side='right') - 1, 0, len(du) - 1)
        rate = np.maximum(rate, seg_rate[idx] * ds_dw)
    sigma = max(1.0, K * 0.35 / max(base, 1))
    rad = int(min(K // 2, math.ceil(3 * sigma)))
    if rad:
        ker = np.exp(-0.5 * (np.arange(-rad, rad + 1) / sigma) ** 2)
        ker /= ker.sum()
        padded = np.concatenate([rate[-rad:], rate, rate[:rad]]) if closed else np.pad(rate, rad, mode='edge')
        rate = np.convolve(padded, ker, mode='valid')
    dens = np.maximum(float(base), rate / max(angle, 1e-4))
    cum = np.concatenate([[0.0], np.cumsum(dens) / K])
    M = int(max(base, min(4000, round(float(cum[-1])))))
    if closed:
        target = np.linspace(0.0, cum[-1], M, endpoint=False)
    else:
        target = np.linspace(0.0, cum[-1], M + 1)
    w = np.interp(target, cum, grid)
    if not closed:
        w[0], w[-1] = 0.0, 1.0
    return w


def _side_vals(cols, side, rail):
    return [rail.vertex_s(c[side][1]) if c[side][0] == 'v' else float(c[side][1]) for c in cols]


def _snap_rail_corners(cols, side, rail, closed):
    """Đường được rải lại: mỗi góc nhọn (≥ CORNER_ANGLE) lấy đúng đỉnh góc làm điểm của cột gần nhất."""
    nv = len(rail.verts)
    phi = _turning(rail.P, closed)
    rng = range(nv) if closed else range(1, nv - 1)
    corners = sorted(((phi[i], i) for i in rng if phi[i] >= CORNER_ANGLE), reverse=True)
    n = len(cols)
    for _a, i in corners:
        if any(c[side] == ('v', i) for c in cols):
            continue
        si = rail.vertex_s(i)
        vals = _side_vals(cols, side, rail)
        best = None
        for q in range(n):
            if (not closed and q in (0, n - 1)) or cols[q][side][0] == 'v':
                continue
            d = abs(vals[q] - si)
            if closed:
                d = min(d, 1.0 - d)
            if best is None or d < best[0]:
                best = (d, q)
        if best is None:
            continue
        q = best[1]
        sq = si
        if closed:
            sq = si + round(vals[q] - si)
        lo = vals[q - 1] if q > 0 else (vals[-1] - 1.0 if closed else -np.inf)
        hi = vals[q + 1] if q + 1 < n else (vals[0] + 1.0 if closed else np.inf)
        if not (lo < sq < hi):
            continue
        c = list(cols[q])
        c[side] = ('v', i)
        cols[q] = tuple(c)


def _fix_monotone(seq, anch, min_gap):
    """Sửa cục bộ chỗ 2 điểm liền nhau quá sát / đảo thứ tự: rải đều lại trong cửa sổ nhỏ nhất đủ chỗ."""
    seq = list(seq)
    n = len(seq)
    for _ in range(2 * n):
        bad = next((m for m in range(1, n) if seq[m] - seq[m - 1] < min_gap), None)
        if bad is None:
            break
        a, b = bad - 1, bad
        while True:
            free = all(not anch[x] for x in range(a + 1, b))
            if b - a >= 2 and free and seq[b] - seq[a] >= (b - a) * min_gap:
                break
            can_a = a > 0 and not anch[a]
            can_b = b < n - 1 and not anch[b]
            if not can_a and not can_b:
                if b - a < 2 or not free or seq[b] <= seq[a]:
                    return seq
                break
            if can_a and (not can_b or seq[a] - seq[a - 1] <= seq[b + 1] - seq[b]):
                a -= 1
            else:
                b += 1
        k = b - a
        for x in range(a + 1, b):
            seq[x] = seq[a] + (seq[b] - seq[a]) * (x - a) / k
    return seq


def _spread_side(cols, side, rail, closed):
    """Bảo đảm điểm mới 1 bên đi tăng dần thật sự (không 2 điểm trùng chỗ / đảo thứ tự)."""
    n = len(cols)
    if not any(c[side][0] == 'u' for c in cols):
        return
    vals = _side_vals(cols, side, rail)
    anch = [c[side][0] == 'v' for c in cols]
    if closed:
        base = vals[0]
        vals = [base] + [base + ((v - base) % 1.0) for v in vals[1:]] + [base + 1.0]
        anch = [True] + anch[1:] + [True]
    span = vals[-1] - vals[0]
    if span <= TINY:
        return
    out = _fix_monotone(vals, anch, 0.1 * span / (len(vals) - 1))
    for q in range(n):
        if cols[q][side][0] == 'u':
            c = list(cols[q])
            c[side] = ('u', float(out[q] % 1.0) if closed else float(out[q]))
            cols[q] = tuple(c)


def _align_dp(uA, uB, insA, insB):
    """Ghép điểm cũ 2 bên theo thứ tự (cột), cho phép chèn điểm mới vào bên được phép.
    → list (ia|None, ib|None). Đầu / cuối luôn ghép với nhau."""
    nA, nB = len(uA), len(uB)
    if not insA and not insB:
        if nA != nB:
            raise FillError(f"2 đường đều không thêm điểm được mà số điểm khác nhau ({nA} ≠ {nB})")
        return [(i, i) for i in range(nA)]
    if not insA and nB > nA:
        raise FillError(f"Đường kia nhiều điểm hơn ({nB} > {nA})")
    if not insB and nA > nB:
        raise FillError(f"Đường kia nhiều điểm hơn ({nA} > {nB})")
    sp = 1.0 / max(nA - 1, nB - 1, 1)
    g = (0.75 * sp) ** 2
    INF = float('inf')
    cost = np.full((nA, nB), INF)
    back = np.zeros((nA, nB), dtype=np.int8)
    cost[0, 0] = 0.0
    for i in range(nA):
        for j in range(nB):
            if i == 0 and j == 0:
                continue
            best, b = INF, 0
            if i > 0 and j > 0:
                c = cost[i - 1, j - 1] + (uA[i] - uB[j]) ** 2
                if c < best:
                    best, b = c, 1
            last = (i == nA - 1 and j == nB - 1)
            if not last:
                if insA and j > 0 and i < nA - 1:
                    c = cost[i, j - 1] + g
                    if c < best:
                        best, b = c, 2
                if insB and i > 0 and j < nB - 1:
                    c = cost[i - 1, j] + g
                    if c < best:
                        best, b = c, 3
            cost[i, j] = best
            back[i, j] = b
    if not np.isfinite(cost[nA - 1, nB - 1]):
        raise FillError("Không ghép được điểm 2 bên")
    cols = []
    i, j = nA - 1, nB - 1
    while not (i == 0 and j == 0):
        b = back[i, j]
        if b == 1:
            cols.append((i, j))
            i, j = i - 1, j - 1
        elif b == 2:
            cols.append((None, j))
            j -= 1
        elif b == 3:
            cols.append((i, None))
            i -= 1
        else:
            raise FillError("Không ghép được điểm 2 bên")
    cols.append((0, 0))
    return cols[::-1]


def _fill_new_u(cols, uA, uB, side):
    """u cho điểm mới chèn (None) ở 1 bên: nội suy theo u cột giữa 2 điểm cũ kề bên."""
    cu = []
    for a, b in cols:
        vals = []
        if a is not None:
            vals.append(uA[a])
        if b is not None:
            vals.append(uB[b])
        cu.append(sum(vals) / len(vals))
    own = uA if side == 0 else uB
    res = []
    n = len(cols)
    k = 0
    while k < n:
        idx = cols[k][side]
        if idx is not None:
            res.append(float(own[idx]))
            k += 1
            continue
        k0 = k - 1
        k1 = k
        while cols[k1][side] is None:
            k1 += 1
        u0, u1 = own[cols[k0][side]], own[cols[k1][side]]
        c0, c1 = cu[k0], cu[k1]
        run = list(range(k, k1))
        cs = [cu[m] for m in run]
        ok = c1 - c0 > TINY and all(c0 < x < c1 for x in cs) and all(cs[q] < cs[q + 1] for q in range(len(cs) - 1))
        for q, m in enumerate(run):
            f = (cu[m] - c0) / (c1 - c0) if ok else (q + 1) / (len(run) + 1)
            res.append(float(u0 + f * (u1 - u0)))
        k = k1
    return res


def _cross_dirs(rail, M, toward_face):
    """Hướng cạnh ngang của face có sẵn ở mỗi đỉnh rail (World, đơn vị). toward_face=False: hướng ra khỏi face."""
    rail_edges = set(e for e in rail.edges if e is not None)
    Mx = np.array(M, dtype=float)
    out = []
    for v in rail.verts:
        acc = np.zeros(3)
        pv = _to_world(Mx, [v.co])[0]
        for e in v.link_edges:
            if e in rail_edges or not e.link_faces:
                continue
            q = _to_world(Mx, [e.other_vert(v).co])[0]
            d = (q - pv) if toward_face else (pv - q)
            ln = np.linalg.norm(d)
            if ln > TINY:
                acc += d / ln
        ln = np.linalg.norm(acc)
        out.append(acc / ln if ln > TINY else None)
    return out


def _template_cell(rail, M):
    """Cỡ ô (cạnh ngang) của face mẫu kề rail."""
    rail_edges = set(e for e in rail.edges if e is not None)
    rail_verts = set(rail.verts)
    Mx = np.array(M, dtype=float)
    lens = []
    faces = set()
    for e in rail_edges:
        faces.update(e.link_faces)
    for f in faces:
        for e in f.edges:
            if e in rail_edges:
                continue
            a, b = e.verts
            if (a in rail_verts) != (b in rail_verts):
                pa, pb = _to_world(Mx, [a.co, b.co])
                lens.append(float(np.linalg.norm(pa - pb)))
    if not lens:
        for f in faces:
            for e in f.edges:
                if e not in rail_edges:
                    pa, pb = _to_world(Mx, [e.verts[0].co, e.verts[1].co])
                    lens.append(float(np.linalg.norm(pa - pb)))
    return float(np.median(lens)) if lens else None


def _side_chain(v0, v1, rail_edges):
    """Chuỗi cạnh dây (không face) có sẵn nối v0 → v1 (cạnh bên). → list BMVert hoặc None."""
    for e in v0.link_edges:
        if e in rail_edges or not e.is_wire:
            continue
        path = [v0]
        ce = e
        cur = e.other_vert(v0)
        seen = {v0}
        while True:
            path.append(cur)
            if cur is v1:
                return path
            if cur in seen or len(path) > 1024:
                break
            seen.add(cur)
            nxt = [x for x in cur.link_edges if x is not ce and x.is_wire and x not in rail_edges]
            if len(cur.link_edges) != 2 or len(nxt) != 1:
                break
            ce = nxt[0]
            cur = ce.other_vert(cur)
    return None


def _split_single(bm, path, closed):
    """1 chuỗi chọn → tách thành 2 đường (đổi giữa cạnh có face / cạnh dây, hoặc góc gắt nhất)."""
    V = bm.verts
    vs = [V[i] for i in path]
    n = len(vs)
    cnt = n if closed else n - 1
    cls = []
    for k in range(cnt):
        e = bm.edges.get((vs[k], vs[(k + 1) % n]))
        cls.append(bool(e is not None and e.link_faces))
    if closed:
        trans = [k for k in range(cnt) if cls[k] != cls[k - 1]]
        if len(trans) == 2:
            s, t = trans
            a = [vs[(s + i) % n] for i in range((t - s) % n + 1)]
            b = [vs[(t + i) % n] for i in range((s - t) % n + 1)]
            return a, b
        raise FillError("Đang chọn 1 vòng kín: chọn 2 đường cạnh riêng")
    trans = [k for k in range(1, cnt) if cls[k] != cls[k - 1]]
    if len(trans) == 1:
        s = trans[0]
        return vs[:s + 1], vs[s:]
    if n >= 3:
        P = np.array([v.co for v in vs])
        phi = _turning(P, False)
        k = int(np.argmax(phi[1:-1])) + 1
        if phi[k] > math.radians(25):
            return vs[:k + 1], vs[k:]
    raise FillError("Chỉ có 1 đường cạnh: chọn thêm đường thứ 2")


def fill_between(bm, mw, mode='EVEN', segments=0, rows=0, angle=math.radians(10.0), smooth=0.0, view_dir=None):
    """Tạo lưới face giữa 2 đường cạnh đang chọn. → dict báo cáo. Lỗi → FillError (bm chưa bị đổi)."""
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.verts.index_update()
    M = Matrix(mw)
    Mx = np.array(M, dtype=float)
    sel = [e for e in bm.edges if e.select and not e.hide]
    if not sel:
        raise FillError("Chọn 2 đường cạnh")
    deg = defaultdict(int)
    for e in sel:
        for v in e.verts:
            deg[v.index] += 1
    if max(deg.values()) > 2:
        raise FillError("Cạnh chọn bị rẽ nhánh: chọn 2 đường cạnh đơn")
    for e in sel:
        if len(e.link_faces) >= 2:
            raise FillError("Có cạnh đã nằm giữa 2 face: chỉ chọn cạnh viền / cạnh dây")
    chains = chains_from_pairs([(e.verts[0].index, e.verts[1].index) for e in sel])
    V = bm.verts
    if len(chains) == 2:
        (pa, ca), (pb, cb) = chains
        if ca != cb:
            raise FillError("1 đường kín, 1 đường hở: chọn 2 đường cùng loại")
        va, vb, closed = [V[i] for i in pa], [V[i] for i in pb], ca
    elif len(chains) == 1:
        va, vb = _split_single(bm, chains[0][0], chains[0][1])
        closed = False
    else:
        raise FillError(f"Đang chọn {len(chains)} đường cạnh: chọn đúng 2")

    A = _Rail(bm, va, closed, M)
    B = _Rail(bm, vb, closed, M)

    def rail_flags(r):
        face = any(e is not None and e.link_faces for e in r.edges)
        rail_edges = set(r.edges)
        inner = r.verts if r.closed else r.verts[1:-1]
        conn = any(any(e not in rail_edges for e in v.link_edges) for v in inner)
        return face, conn

    faceA, connA = rail_flags(A)
    faceB, connB = rail_flags(B)
    if faceB and not faceA:
        A, B = B, A
        faceA, connA, faceB, connB = faceB, connB, faceA, connA
    has_face = faceA or faceB
    warn = []

    keepA = faceA or connA or mode == 'KEEP'
    keepB = faceB or connB or mode == 'KEEP'
    insA, insB = not faceA, not faceB
    if faceA and not faceB and not connB and mode == 'KEEP' and len(B.verts) > len(A.verts):
        keepB = False
        warn.append("Đường mới nhiều điểm hơn viền face mẫu → rải lại theo face mẫu")

    # ---- hướng / điểm đầu
    if not closed:
        a0, a1 = A.P[0], A.P[-1]
        b0, b1 = B.P[0], B.P[-1]
        if np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1) > np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0) + 1e-12:
            B = B.reversed_copy()
    else:
        samples = (np.arange(48) + 0.5) / 48
        PA = A.eval(samples)
        best = None
        for rev in (False, True):
            Bc = B.reversed_copy() if rev else B
            for k in range(len(Bc.verts)):
                s = Bc.u[k]
                cst = float(((PA - Bc.eval(np.mod(samples + s, 1.0))) ** 2).sum())
                if best is None or cst < best[0]:
                    best = (cst, rev, k)
        _c, rev, k = best
        B = (B.reversed_copy() if rev else B).rotated(k)
        if not keepB:
            span = 1.0 / max(len(B.verts), 1)
            bestd = (float(((PA - B.eval(samples)) ** 2).sum()), 0.0)
            for d in np.linspace(-0.5 * span, 0.5 * span, 21):
                B.offset = float(d)
                cst = float(((PA - B.eval(samples)) ** 2).sum())
                if cst < bestd[0]:
                    bestd = (cst, float(d))
            B.offset = bestd[1]
        if not keepA:
            A.offset = 0.0

    # ---- ghép 2 đường theo khoảng cách (tham số chung w) → cột: ('v', đỉnh cũ) | ('u', tham số)
    corr = _Corr(A, B)
    nA, nB = len(A.verts), len(B.verts)
    wA = [corr.w_from_a(A.vertex_s(i)) for i in range(nA)]
    wB = [corr.w_from_b(B.vertex_s(i)) for i in range(nB)]
    if not closed:
        wA[0] = wB[0] = 0.0
        wA[-1] = wB[-1] = 1.0
    else:
        wA[0] = 0.0
        if keepB:
            wB[0] = 0.0
    wA_x, wB_x = (wA + [1.0], wB + [1.0]) if closed else (wA, wB)
    cols = []
    if not keepA and not keepB:
        base_seg = max(A.nseg, B.nseg)
        if mode == 'ADAPTIVE':
            n0 = segments if segments > 0 else max(1, int(math.ceil(base_seg / 2)))
            ws = _adaptive_w(corr, ((A, corr.gA), (B, corr.gB)), n0, angle, closed)
        else:
            n0 = max(segments if segments > 0 else base_seg, 3 if closed else 1)
            ws = np.linspace(0.0, 1.0, n0, endpoint=False) if closed else np.linspace(0.0, 1.0, n0 + 1)
        last = len(ws) - 1
        for q, w in enumerate(ws):
            if not closed and q == 0:
                cols.append((('v', 0), ('v', 0)))
            elif not closed and q == last:
                cols.append((('v', nA - 1), ('v', nB - 1)))
            else:
                cols.append((('u', corr.sa(w)), ('u', corr.sb(w))))
    elif keepA and not keepB:
        for i in range(nA):
            if not closed and i == 0:
                cols.append((('v', 0), ('v', 0)))
            elif not closed and i == nA - 1:
                cols.append((('v', i), ('v', nB - 1)))
            else:
                cols.append((('v', i), ('u', corr.sb(wA[i]))))
    elif keepB and not keepA:
        for i in range(nB):
            if not closed and i == 0:
                cols.append((('v', 0), ('v', 0)))
            elif not closed and i == nB - 1:
                cols.append((('v', nA - 1), ('v', i)))
            else:
                cols.append((('u', corr.sa(wB[i])), ('v', i)))
    else:
        pairs = _align_dp(wA_x, wB_x, insA, insB)
        newA = _fill_new_u(pairs, wA_x, wB_x, 0)
        newB = _fill_new_u(pairs, wA_x, wB_x, 1)
        for q, (ia, ib) in enumerate(pairs):
            ca = ('v', ia % nA) if ia is not None else ('u', corr.sa(newA[q]))
            cb = ('v', ib % nB) if ib is not None else ('u', corr.sb(newB[q]))
            cols.append((ca, cb))
        if closed:
            cols = cols[:-1]
    # góc nhọn của đường được rải lại giữ nguyên + không để 2 điểm trùng chỗ
    for side, rail, keep in ((0, A, keepA), (1, B, keepB)):
        if not keep:
            _snap_rail_corners(cols, side, rail, closed)
        _spread_side(cols, side, rail, closed)
    nC = len(cols)
    if nC < (3 if closed else 2):
        raise FillError("Quá ít cột để tạo face")

    def pos(rail, ref):
        kind, val = ref
        if kind == 'v':
            return rail.P[val]
        return rail.eval([val])[0]

    PA = np.array([pos(A, ca) for ca, _cb in cols])
    PB = np.array([pos(B, cb) for _ca, cb in cols])
    vertA = [A.verts[ca[1]] if ca[0] == 'v' else None for ca, _cb in cols]
    vertB = [B.verts[cb[1]] if cb[0] == 'v' else None for _ca, cb in cols]

    # ---- số hàng
    gaps = _norm(PA - PB)
    nz = gaps[gaps > TINY]
    D = float(np.median(nz)) if len(nz) else 0.0
    if D <= TINY:
        raise FillError("2 đường trùng nhau")
    rail_edges_all = set(e for e in A.edges + B.edges if e is not None)
    side0 = side1 = None
    if not closed:
        if A.verts[0] is not B.verts[0]:
            side0 = _side_chain(A.verts[0], B.verts[0], rail_edges_all)
        if A.verts[-1] is not B.verts[-1]:
            side1 = _side_chain(A.verts[-1], B.verts[-1], rail_edges_all)
    if has_face:
        cell = _template_cell(A, M) if faceA else None
        if faceB:
            cb_ = _template_cell(B, M)
            cell = cb_ if cell is None else (cell + cb_) / 2 if cb_ else cell
        v_auto = max(1, min(500, int(round(D / cell)))) if cell else 1
    else:
        wA = _norm(np.diff(PA, axis=0))
        wB = _norm(np.diff(PB, axis=0))
        W = float(np.mean(0.5 * (wA + wB))) if len(wA) else D
        v_auto = max(1, min(500, int(round(D / max(W, TINY)))))
    nrows = v_auto if rows <= 0 else int(rows)
    sides = [s for s in (side0, side1) if s is not None]
    if sides and (rows <= 0 or any(len(s) - 1 == rows for s in sides)):
        ks = {len(s) - 1 for s in sides}
        nrows = len(side0) - 1 if side0 is not None else len(side1) - 1
        if len(ks) > 1:
            warn.append("2 cạnh bên có số đoạn khác nhau: chỉ nối theo 1 bên")
    use0 = side0 is not None and len(side0) - 1 == nrows
    use1 = side1 is not None and len(side1) - 1 == nrows
    Vn = nrows

    # ---- độ cong ngang (theo face mẫu)
    TA = TB = None
    if smooth > 0.0 and has_face:
        if faceA:
            d = _cross_dirs(A, M, toward_face=False)
            TA = [d[ca[1]] if ca[0] == 'v' else None for ca, _cb in cols]
        if faceB:
            d = _cross_dirs(B, M, toward_face=True)
            TB = [d[cb[1]] if cb[0] == 'v' else None for _ca, cb in cols]

    def row_pos(c, f):
        pa, pb = PA[c], PB[c]
        lin = pa + f * (pb - pa)
        if TA is None and TB is None:
            return lin
        chord = pb - pa
        m = float(np.linalg.norm(chord))
        if m <= TINY:
            return lin
        nat = chord / m
        ta = TA[c] if TA is not None and TA[c] is not None else nat
        tb = TB[c] if TB is not None and TB[c] is not None else nat
        h00 = 2 * f ** 3 - 3 * f ** 2 + 1
        h10 = f ** 3 - 2 * f ** 2 + f
        h01 = -2 * f ** 3 + 3 * f ** 2
        h11 = f ** 3 - f ** 2
        her = h00 * pa + h10 * m * ta + h01 * pb + h11 * m * tb
        return lin + smooth * (her - lin)

    # ================= SỬA MESH (từ đây không raise nữa)
    inv = M.inverted_safe()
    example = None
    for r, isface in ((A, faceA), (B, faceB)):
        if isface and example is None:
            for e in r.edges:
                if e is not None and e.link_faces:
                    example = e.link_faces[0]
                    break
    old_faces = set(bm.faces)
    used = set(v for v in vertA + vertB if v is not None)
    if side0 is not None and use0:
        used.update(side0)
    if side1 is not None and use1:
        used.update(side1)
    for r, isface in ((A, faceA), (B, faceB)):
        if isface:
            continue
        for e in r.edges:
            if e is not None and e.is_valid:
                bm.edges.remove(e)
        for v in r.verts:
            if v.is_valid and v not in used and not v.link_edges:
                bm.verts.remove(v)

    def new_vert(p):
        return bm.verts.new(inv @ Vector(tuple(p)))

    grid = []
    for c in range(nC):
        a, b = vertA[c], vertB[c]
        if a is not None and a is b:
            grid.append([a] * (Vn + 1))
            continue
        col = [None] * (Vn + 1)
        col[0] = a if a is not None else new_vert(PA[c])
        col[Vn] = b if b is not None else new_vert(PB[c])
        side = side0 if (c == 0 and use0) else (side1 if (c == nC - 1 and use1) else None)
        for j in range(1, Vn):
            col[j] = side[j] if side is not None else new_vert(row_pos(c, j / Vn))
        grid.append(col)

    new_faces = []
    ncell = nC if closed else nC - 1
    for c in range(ncell):
        c2 = (c + 1) % nC
        for j in range(Vn):
            q = [grid[c][j], grid[c2][j], grid[c2][j + 1], grid[c][j + 1]]
            vs = []
            for v in q:
                if not vs or vs[-1] is not v:
                    vs.append(v)
            if len(vs) > 1 and vs[0] is vs[-1]:
                vs.pop()
            if len(vs) < 3 or len(set(vs)) != len(vs):
                continue
            if bm.faces.get(vs) is not None:
                continue
            try:
                f = bm.faces.new(vs, example) if example is not None else bm.faces.new(vs)
            except ValueError:
                continue
            new_faces.append(f)

    if not closed and Vn > 1:
        for v0, v1, usedside in ((A.verts[0], B.verts[0], use0), (A.verts[-1], B.verts[-1], use1)):
            if v0 is v1 or usedside:
                continue
            e = bm.edges.get((v0, v1))
            if e is not None and e.is_wire:
                bm.edges.remove(e)

    for f in new_faces:
        f.normal_update()
    flip = None
    nset = set(new_faces)
    for f in new_faces:
        for lp in f.loops:
            for l2 in lp.edge.link_loops:
                if l2.face not in nset and l2.face in old_faces:
                    flip = (l2.vert is lp.vert)
                    break
            if flip is not None:
                break
        if flip is not None:
            break
    if flip is None and view_dir is not None and new_faces:
        n = Vector((0.0, 0.0, 0.0))
        for f in new_faces:
            n += f.normal * f.calc_area()
        nw = (M.to_3x3().inverted_safe().transposed() @ n)
        flip = nw.dot(Vector(view_dir)) > 0.0
    if flip:
        bmesh.ops.reverse_faces(bm, faces=new_faces)
        for f in new_faces:
            f.normal_update()

    for v in bm.verts:
        v.select = False
    for e in bm.edges:
        e.select = False
    for f in bm.faces:
        f.select = False
    for f in new_faces:
        f.select_set(True)
    bm.select_flush_mode()

    return {"faces": len(new_faces), "cols": nC - (0 if closed else 1), "rows": Vn,
            "face_template": has_face, "closed": closed, "warn": warn}


# =====================================================================
# Vẽ mẫu trong viewport
# =====================================================================
_DRAW = {"handle": None, "key": None, "batch": None, "draws": 0, "err": None}


def _tag_redraw():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _draw_ref():
    try:
        import gpu
        from gpu_extras.batch import batch_for_shader
        scene = bpy.context.scene
        s = getattr(scene, "edge_snap", None)
        if s is None or not s.show_ref or not s.ref_json:
            return
        shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        key = (scene.as_pointer(), s.ref_version)
        if _DRAW["key"] != key:
            data = json.loads(s.ref_json)
            coords = []
            for ent in data.get("entries", []):
                for flat, cl in zip(ent.get("snap", []), ent.get("closed", [])):
                    P = [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]
                    for k in range(len(P) - 1):
                        coords += [P[k], P[k + 1]]
                    if cl and len(P) > 2:
                        coords += [P[-1], P[0]]
            _DRAW["batch"] = batch_for_shader(shader, 'LINES', {"pos": coords}) if coords else None
            _DRAW["key"] = key
        batch = _DRAW["batch"]
        if batch is None:
            return
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", 2.0)
        shader.uniform_float("color", (0.15, 0.85, 1.0, 0.85))
        batch.draw(shader)
        gpu.state.blend_set('NONE')
        gpu.state.depth_test_set('LESS_EQUAL')
        _DRAW["draws"] += 1
    except Exception as ex:          # không làm hỏng viewport; ghi lại để test / debug đọc
        _DRAW["err"] = f"{type(ex).__name__}: {ex}"


# =====================================================================
# Operators
# =====================================================================
SPACING_ITEMS = [
    ('NEAREST', "Bám gần nhất", "Mỗi điểm đi thẳng tới chỗ gần nhất trên mẫu: ít xê dịch nhất, cạnh ngang không bị xiên. "
                                "Chỗ điểm bị chồng / đảo thứ tự được rải lại theo khoảng cách cũ"),
    ('KEEP', "Giữ tỉ lệ", "Rải điểm dọc mẫu (giữa 2 đầu) giữ tỉ lệ khoảng cách ban đầu"),
    ('EVEN', "Chia đều", "Rải điểm đều nhau dọc mẫu (giữa 2 đầu)"),
]
OUTSIDE_ITEMS = [
    ('EXTEND', "Kéo dài mẫu", "Điểm vượt quá đầu mẫu: bám theo đường kéo dài thẳng của mẫu"),
    ('KEEP', "Giữ nguyên", "Điểm vượt quá đầu mẫu: giữ nguyên vị trí"),
]
FILL_ITEMS = [
    ('EVEN', "Đều", "Rải đều 2 đường theo Số đoạn (0 = theo đường nhiều điểm hơn)"),
    ('KEEP', "Giữ điểm", "Giữ nguyên điểm cũ 2 bên, chỉ chèn điểm vào bên thưa cho khớp"),
    ('ADAPTIVE', "Thêm chỗ cong", "Như Đều nhưng tự thêm lưới ở chỗ cong (mỗi ô quẹo không quá Góc tối đa)"),
]


class MESH_OT_edge_snap_pick(Operator):
    bl_idname = "mesh.edge_snap_pick"
    bl_label = "Lấy mẫu"
    bl_description = ("Lấy cạnh đang chọn / object Curve đang chọn làm đường mẫu.\n"
                      "Edit Mode: cạnh đang chọn (không chọn cạnh nào thì lấy Curve chọn kèm). "
                      "Object Mode: Curve / mesh dây đang chọn")
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return context.mode in {'EDIT_MESH', 'EDIT_CURVE', 'OBJECT'} and context.scene is not None

    def execute(self, context):
        try:
            entries, label = build_reference(context)
        except SnapError as ex:
            self.report({'WARNING'}, str(ex))
            return {'CANCELLED'}
        _store_ref(context.scene, {"entries": entries}, label)
        self.report({'INFO'}, "Mẫu: " + label)
        return {'FINISHED'}


class MESH_OT_edge_snap_clear(Operator):
    bl_idname = "mesh.edge_snap_clear"
    bl_label = "Bỏ mẫu"
    bl_description = "Xoá đường mẫu đã lấy"
    bl_options = {'REGISTER', 'INTERNAL'}

    def execute(self, context):
        _store_ref(context.scene, None, "")
        return {'FINISHED'}


class MESH_OT_edge_snap_align(Operator):
    bl_idname = "mesh.edge_snap_align"
    bl_label = "Căn theo mẫu"
    bl_description = ("Kéo các chuỗi cạnh (hoặc điểm) đang chọn lên đường mẫu gần nhất.\n"
                      "Không dời điểm của chính mẫu. F9 để chỉnh kiểu rải điểm / mức bám")
    bl_options = {'REGISTER', 'UNDO'}

    spacing: EnumProperty(name="Rải điểm", items=SPACING_ITEMS, default='NEAREST')
    outside: EnumProperty(name="Ngoài mẫu", items=OUTSIDE_ITEMS, default='EXTEND')
    factor: FloatProperty(name="Mức bám", default=1.0, min=0.0, max=1.0, subtype='FACTOR',
                          description="1 = nằm hẳn trên mẫu, nhỏ hơn = kéo một phần")
    corners: BoolProperty(name="Giữ góc nhọn", default=True,
                          description="Góc nhọn của mẫu (≥ 30°) được điểm gần nhất bám đúng vào, không bị cắt góc")

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        data = _ref_data(context.scene)
        if not data or not data.get("entries"):
            self.report({'WARNING'}, "Chưa có mẫu: chọn cạnh / curve mẫu rồi bấm Lấy mẫu")
            return {'CANCELLED'}
        polys, locks, notes = resolve_reference(data)
        if not polys:
            self.report({'WARNING'}, "Mẫu không dùng được (quá ít điểm)")
            return {'CANCELLED'}
        total, warns = 0, list(notes)
        for ob in context.objects_in_mode_unique_data:
            if ob.type != 'MESH':
                continue
            bm = bmesh.from_edit_mesh(ob.data)
            try:
                moved, w = align_bmesh(bm, ob.matrix_world, polys, locks.get(ob.name, ()),
                                       self.spacing, self.outside, self.factor, self.corners)
            except SnapError as ex:
                warns.append(str(ex))
                continue
            for x in w:
                if x not in warns:
                    warns.append(x)
            if moved:
                total += moved
                bmesh.update_edit_mesh(ob.data, loop_triangles=True, destructive=False)
        s = context.scene.edge_snap
        s.ref_json = json.dumps(data)
        s.ref_version += 1
        if total == 0:
            self.report({'WARNING'}, "Không có điểm nào được căn" + (": " + "; ".join(warns) if warns else
                                                                     " (đang chọn chính mẫu?)"))
            return {'CANCELLED'}
        msg = f"Đã căn {total} điểm theo mẫu"
        if warns:
            msg += " · " + "; ".join(warns)
        self.report({'INFO'} if not warns else {'WARNING'}, msg)
        return {'FINISHED'}

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.prop(self, "spacing")
        lay.prop(self, "outside")
        lay.prop(self, "factor")
        lay.prop(self, "corners")


class MESH_OT_edge_snap_fill(Operator):
    bl_idname = "mesh.edge_snap_fill"
    bl_label = "Tạo face từ 2 cạnh"
    bl_description = ("Tạo lưới face đều giữa 2 đường cạnh đang chọn (số điểm 2 bên khác nhau vẫn được).\n"
                      "1 đường là viền face có sẵn → nối tiếp theo face đó (số đoạn dọc theo viền face, số hàng ngang chỉnh được)")
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(name="Kiểu lưới", items=FILL_ITEMS, default='EVEN')
    segments: IntProperty(name="Số đoạn dọc", default=0, min=0, max=2000,
                          description="Số ô dọc theo 2 đường. 0 = tự động (theo đường nhiều điểm hơn)")
    rows: IntProperty(name="Số hàng ngang", default=0, min=0, max=500,
                      description="Số ô từ đường này sang đường kia. 0 = tự động (ô gần vuông; có face mẫu: theo cỡ ô face mẫu)")
    angle: FloatProperty(name="Góc tối đa", default=math.radians(10.0), min=math.radians(1.0),
                         max=math.radians(90.0), subtype='ANGLE',
                         description="Kiểu Thêm chỗ cong: mỗi ô dọc quẹo không quá góc này")
    smooth: FloatProperty(name="Cong theo face mẫu", default=0.0, min=0.0, max=1.0, subtype='FACTOR',
                          description="Có face mẫu: hàng ngang uốn tiếp độ cong của face mẫu (0 = thẳng)")
    info: StringProperty(options={'SKIP_SAVE', 'HIDDEN'})
    face_mode: BoolProperty(options={'SKIP_SAVE', 'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        ob = context.edit_object
        cands = [o for o in context.objects_in_mode_unique_data if o.type == 'MESH']
        with_sel = []
        for o in cands:
            bm = bmesh.from_edit_mesh(o.data)
            if any(e.select for e in bm.edges):
                with_sel.append(o)
        if len(with_sel) > 1:
            self.report({'WARNING'}, "2 đường cạnh phải nằm trong cùng 1 object")
            return {'CANCELLED'}
        if with_sel:
            ob = with_sel[0]
        if ob is None or ob.type != 'MESH':
            return {'CANCELLED'}
        view_dir = None
        rv3d = getattr(context, "region_data", None)
        if rv3d is not None and hasattr(rv3d, "view_rotation"):
            view_dir = tuple(rv3d.view_rotation @ Vector((0.0, 0.0, -1.0)))
        bm = bmesh.from_edit_mesh(ob.data)
        try:
            rep = fill_between(bm, ob.matrix_world, self.mode, self.segments, self.rows,
                               self.angle, self.smooth, view_dir)
        except FillError as ex:
            self.report({'WARNING'}, str(ex))
            return {'CANCELLED'}
        bmesh.update_edit_mesh(ob.data, loop_triangles=True, destructive=True)
        self.face_mode = rep["face_template"]
        self.info = f"{rep['faces']} face · {rep['cols']} cột × {rep['rows']} hàng"
        msg = "Đã tạo " + self.info + (" (theo face mẫu)" if rep["face_template"] else "")
        if rep["warn"]:
            msg += " · " + "; ".join(rep["warn"])
        self.report({'INFO'}, msg)
        return {'FINISHED'}

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        if self.info:
            lay.label(text=self.info, icon='INFO')
        if self.face_mode:
            col = lay.column()
            col.label(text="Số đoạn dọc theo viền face mẫu", icon='LOCKED')
            col.prop(self, "mode")
            col.prop(self, "rows", text="Số hàng (0=theo face mẫu)")
            col.prop(self, "smooth")
            return
        lay.prop(self, "mode")
        sub = lay.column()
        sub.enabled = self.mode != 'KEEP'
        sub.prop(self, "segments", text="Số đoạn dọc (0=tự động)" if self.mode == 'EVEN' else "Số đoạn tối thiểu")
        if self.mode == 'ADAPTIVE':
            lay.prop(self, "angle")
        lay.prop(self, "rows", text="Số hàng (0=tự động)")


# =====================================================================
# UI
# =====================================================================
class EDGESNAP_PG_settings(PropertyGroup):
    ref_json: StringProperty(default="", options={'HIDDEN'})
    ref_label: StringProperty(default="")
    ref_version: IntProperty(default=0, options={'HIDDEN'})
    show_ref: BoolProperty(name="Hiện mẫu", default=True, description="Vẽ đường mẫu (xanh) trong viewport",
                           update=lambda self, ctx: _tag_redraw())
    spacing: EnumProperty(name="Rải điểm", items=SPACING_ITEMS, default='NEAREST')
    outside: EnumProperty(name="Ngoài mẫu", items=OUTSIDE_ITEMS, default='EXTEND')
    factor: FloatProperty(name="Mức bám", default=1.0, min=0.0, max=1.0, subtype='FACTOR')
    corners: BoolProperty(name="Giữ góc nhọn", default=True,
                          description="Góc nhọn của mẫu (≥ 30°) được điểm gần nhất bám đúng vào")
    show_opts: BoolProperty(name="Tuỳ chọn", default=False)
    fill_mode: EnumProperty(name="Kiểu lưới", items=FILL_ITEMS, default='EVEN')
    fill_segments: IntProperty(name="Số đoạn dọc", default=0, min=0, max=2000,
                               description="0 = tự động (theo đường nhiều điểm hơn)")
    fill_rows: IntProperty(name="Số hàng ngang", default=0, min=0, max=500,
                           description="0 = tự động (ô gần vuông; có face mẫu: theo cỡ ô face mẫu)")
    fill_angle: FloatProperty(name="Góc tối đa", default=math.radians(10.0), min=math.radians(1.0),
                              max=math.radians(90.0), subtype='ANGLE')
    fill_smooth: FloatProperty(name="Cong theo face mẫu", default=0.0, min=0.0, max=1.0, subtype='FACTOR')


def draw_edge_snap_ui(layout, context):
    """Vẽ UI (panel riêng + bảng N_Addons). Chỉ dùng layout."""
    s = getattr(context.scene, "edge_snap", None)
    if s is None:
        layout.label(text="Addon chưa đăng ký đủ.", icon='ERROR')
        return
    col = layout.column(align=True)
    col.label(text="Bám cạnh theo mẫu", icon='SNAP_EDGE')
    row = col.row(align=True)
    if s.ref_json:
        row.label(text=s.ref_label or "Đã có mẫu", icon='CHECKMARK')
        row.prop(s, "show_ref", text="", icon='HIDE_OFF' if s.show_ref else 'HIDE_ON', emboss=False)
        row.operator("mesh.edge_snap_clear", text="", icon='X', emboss=False)
    else:
        row.label(text="Chưa có mẫu", icon='INFO')
    row = col.row(align=True)
    row.scale_y = 1.3
    row.operator("mesh.edge_snap_pick", text="Lấy mẫu", icon='EYEDROPPER')
    op = row.operator("mesh.edge_snap_align", text="Căn theo mẫu", icon='SNAP_ON')
    op.spacing, op.outside, op.factor, op.corners = s.spacing, s.outside, s.factor, s.corners
    sub = col.column(align=True)
    sub.prop(s, "show_opts", text="Tuỳ chọn", icon='TRIA_DOWN' if s.show_opts else 'TRIA_RIGHT', emboss=False)
    if s.show_opts:
        sub.prop(s, "spacing", text="")
        sub.prop(s, "outside", text="")
        sub.prop(s, "factor")
        sub.prop(s, "corners")

    layout.separator()
    col = layout.column(align=True)
    col.label(text="Tạo face từ 2 cạnh", icon='MESH_GRID')
    col.row(align=True).prop(s, "fill_mode", expand=True)
    if s.fill_mode != 'KEEP':
        col.prop(s, "fill_segments", text="Số đoạn dọc" if s.fill_mode == 'EVEN' else "Số đoạn tối thiểu")
    if s.fill_mode == 'ADAPTIVE':
        col.prop(s, "fill_angle")
    col.prop(s, "fill_rows", text="Số hàng ngang")
    col.prop(s, "fill_smooth")
    row = col.row(align=True)
    row.scale_y = 1.3
    op = row.operator("mesh.edge_snap_fill", text="Tạo face", icon='FACESEL')
    op.mode, op.segments, op.rows = s.fill_mode, s.fill_segments, s.fill_rows
    op.angle, op.smooth = s.fill_angle, s.fill_smooth
    tips = layout.column(align=True)
    tips.scale_y = 0.8
    tips.enabled = False
    tips.label(text="• 0 = tự động · F9 chỉnh lại sau khi tạo")
    tips.label(text="• Nối face có sẵn: chỉ chỉnh Số hàng")


class EDGESNAP_PT_panel(Panel):
    bl_idname = "EDGESNAP_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Edit'
    bl_label = "Edge Snap & Fill"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        draw_edge_snap_ui(self.layout, context)


classes = (
    EDGESNAP_PG_settings,
    MESH_OT_edge_snap_pick,
    MESH_OT_edge_snap_clear,
    MESH_OT_edge_snap_align,
    MESH_OT_edge_snap_fill,
    EDGESNAP_PT_panel,
)


def register():
    for c in classes:
        if not getattr(c, "is_registered", False):
            bpy.utils.register_class(c)
    bpy.types.Scene.edge_snap = PointerProperty(type=EDGESNAP_PG_settings)
    if _DRAW["handle"] is None:
        _DRAW["handle"] = bpy.types.SpaceView3D.draw_handler_add(_draw_ref, (), 'WINDOW', 'POST_VIEW')


def unregister():
    if _DRAW["handle"] is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_DRAW["handle"], 'WINDOW')
        except (ValueError, RuntimeError):
            pass
        _DRAW["handle"] = None
    _DRAW["key"] = _DRAW["batch"] = None
    if hasattr(bpy.types.Scene, "edge_snap"):
        del bpy.types.Scene.edge_snap
    for c in reversed(classes):
        if getattr(c, "is_registered", False):
            bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
