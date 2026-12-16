bl_info = {
    "name": "Interactive ReBevel (Unbevel & Re-Bevel)",
    "author": "Gemini",
    "version": (2, 0, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Edit Mode > Alt + B / Edge Menu",
    "description": "ReBevel dải bevel có sẵn: đổi độ rộng từng đường cắt (rail), bevel biến thiên, "
                   "đổi số cạnh, unbevel về góc sắc, bo lại các cung đỉnh trên mặt phẳng. Giữ UV.",
    "category": "Mesh",
}

import math
import bpy
import bmesh
import blf
from mathutils import Vector, geometry
from bpy.props import IntProperty, FloatProperty, BoolProperty
from bpy_extras import view3d_utils

ADDON_KEYMAPS = []

# Ngưỡng góc
EPS_ANG = math.radians(1.0)            # nhỏ hơn -> coi như phẳng
SHARP_ANG = math.radians(88.0)         # lớn hơn -> góc sắc, không phải bevel
PERP_COS = 0.70                        # |cos| < 0.70 -> 2 cạnh coi như vuông góc (> ~45°)
LONG_PARALLEL_ANG = math.radians(30.0) # các cạnh dọc giữa 2 rail liền kề phải gần song song
INF = float("inf")


# =====================================================================
# HÀM HỖ TRỢ TOPOLOGY
# =====================================================================

def other_vert(e, v):
    return e.verts[1] if e.verts[0] == v else e.verts[0]


def edge_between(a, b):
    for e in a.link_edges:
        if e.verts[0] == b or e.verts[1] == b:
            return e
    return None


def loop_of(face, v):
    for l in face.loops:
        if l.vert == v:
            return l
    return None


def edge_dihedral(e):
    fs = e.link_faces
    if len(fs) != 2:
        return 0.0
    n0 = fs[0].normal
    n1 = fs[1].normal
    if n0.length_squared < 1e-20 or n1.length_squared < 1e-20:
        return 0.0
    return n0.angle(n1, 0.0)


def is_bevel_angle(a):
    return EPS_ANG < a < SHARP_ANG


def edge_dir(e):
    d = e.verts[1].co - e.verts[0].co
    if d.length_squared < 1e-24:
        return None
    return d.normalized()


def is_perpendicular(e1, e2):
    d1 = edge_dir(e1)
    d2 = edge_dir(e2)
    if d1 is None or d2 is None:
        return False
    return abs(d1.dot(d2)) < PERP_COS


def side_edges(v, e):
    """Các cạnh tại v nằm chung mặt với cạnh e (không tính e)."""
    res = []
    for f in e.link_faces:
        l = loop_of(f, v)
        if l is None:
            continue
        for ce in (l.edge, l.link_loop_prev.edge):
            if ce != e and ce not in res:
                res.append(ce)
    return res


def straight_next(x, e_in):
    """Cạnh đi 'thẳng qua' đỉnh x khi đến từ cạnh e_in (giống Edge Loop)."""
    edges = x.link_edges
    if len(edges) == 2:
        return edges[0] if edges[1] == e_in else edges[1]
    sides = side_edges(x, e_in)
    cands = [e for e in edges if e != e_in and e not in sides]
    if len(cands) == 1:
        return cands[0]
    if cands:
        return None
    # Đỉnh bậc 3 nằm trên mặt hông N-gon (bevel không có lưới phụ):
    # chọn cạnh kề thẳng hàng nhất, chỉ khi nó rõ ràng thẳng hơn cạnh còn lại.
    w = other_vert(e_in, x)
    a = x.co - w.co
    if a.length_squared < 1e-24:
        return None
    scored = []
    for s in sides:
        b = other_vert(s, x).co - x.co
        if b.length_squared < 1e-24:
            continue
        scored.append((a.angle(b, 0.0), s))
    if not scored:
        return None
    scored.sort(key=lambda t: t[0])
    if scored[0][0] >= math.radians(80.0):
        return None
    if len(scored) > 1 and scored[1][0] - scored[0][0] < math.radians(20.0):
        return None
    return scored[0][1]


def bend_at(x, e_in):
    """Góc bẻ của đường thẳng-qua-lưới tại x. None nếu không đi tiếp được."""
    en = straight_next(x, e_in)
    if en is None:
        return None
    w = other_vert(e_in, x)
    y = other_vert(en, x)
    a = x.co - w.co
    b = y.co - x.co
    if a.length_squared < 1e-24 or b.length_squared < 1e-24:
        return 0.0
    return a.angle(b, 0.0)


def is_profile_vertex(x, e_in):
    """Đỉnh x (đến từ e_in) có thuộc mặt cắt cong của bevel không."""
    ang = bend_at(x, e_in)
    if ang is not None:
        return is_bevel_angle(ang)
    for s in side_edges(x, e_in):
        if is_perpendicular(s, e_in) and is_bevel_angle(edge_dihedral(s)):
            return True
    return False


def walk_profile(start, e_first, blocked, limit=1024):
    """Đi thẳng qua lưới từ start theo e_first, gom các đỉnh còn nằm trên mặt cắt bevel."""
    out = []
    seen = set(blocked)
    e_in = e_first
    x = other_vert(e_in, start)
    for _ in range(limit):
        if x in seen or not is_profile_vertex(x, e_in):
            break
        out.append(x)
        seen.add(x)
        en = straight_next(x, e_in)
        if en is None:
            break
        e_in = en
        x = other_vert(en, x)
    return out


def classify_edge(e):
    """Trả về (điểm 'cạnh cắt ngang', điểm 'cạnh chạy dọc') của 1 cạnh được chọn."""
    d = edge_dihedral(e)
    long_s = d if is_bevel_angle(d) else 0.0
    vals = []
    for v in e.verts:
        best = 0.0
        for s in side_edges(v, e):
            if not is_perpendicular(s, e):
                continue
            ds = edge_dihedral(s)
            if is_bevel_angle(ds) and ds > best:
                best = ds
        vals.append(best)
    return (vals[0] + vals[1]) * 0.5, long_s


def edge_is_flat(e):
    if edge_dihedral(e) >= EPS_ANG:
        return False
    for v in e.verts:
        for s in side_edges(v, e):
            if edge_dihedral(s) >= EPS_ANG:
                return False
    return True


def order_path(edges):
    """Sắp các cạnh thành chuỗi đỉnh. Trả về (path, closed) hoặc (None, False) nếu rẽ nhánh."""
    adj = {}
    for e in edges:
        a, b = e.verts
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if any(len(n) > 2 for n in adj.values()):
        return None, False
    ends = [v for v, n in adj.items() if len(n) == 1]
    closed = not ends
    start = ends[0] if ends else next(iter(adj))
    path = [start]
    prev = None
    cur = start
    while True:
        nxt = [n for n in adj[cur] if n != prev]
        if not nxt:
            break
        n = nxt[0]
        if n == start:
            break
        path.append(n)
        prev, cur = cur, n
    return path, closed


# =====================================================================
# NHẬN DẠNG RAIL (ĐƯỜNG CẮT NGANG CỦA BEVEL) & CHUỖI ĐỈNH PHẲNG
# =====================================================================

def extend_rail_path(path):
    """Từ 1 đoạn rail (chuỗi đỉnh) mở rộng ra hết mặt cắt bevel ở 2 đầu."""
    rail = list(path)
    while len(rail) >= 2:
        e = edge_between(rail[0], rail[1])
        if e is not None and is_profile_vertex(rail[0], e):
            break
        rail.pop(0)
    while len(rail) >= 2:
        e = edge_between(rail[-1], rail[-2])
        if e is not None and is_profile_vertex(rail[-1], e):
            break
        rail.pop()
    if len(rail) < 2:
        return None
    blocked = set(rail)
    e = edge_between(rail[0], rail[1])
    en = straight_next(rail[0], e)
    left = walk_profile(rail[0], en, blocked) if en is not None else []
    blocked |= set(left)
    e = edge_between(rail[-1], rail[-2])
    en = straight_next(rail[-1], e)
    right = walk_profile(rail[-1], en, blocked) if en is not None else []
    return list(reversed(left)) + rail + right


def rail_through_vertex(v, e_long):
    """Rail cắt ngang qua đỉnh v của 1 cạnh chạy dọc dải bevel."""
    cands = [s for s in side_edges(v, e_long) if is_perpendicular(s, e_long)]
    if not cands:
        return None
    c1 = cands[0]
    c2 = straight_next(v, c1)
    if c2 is not None and (c2 == e_long or not is_perpendicular(c2, e_long)):
        c2 = None
    r1 = walk_profile(v, c1, {v})
    r2 = walk_profile(v, c2, {v} | set(r1)) if c2 is not None else []
    rail = list(reversed(r2)) + [v] + r1
    return rail if len(rail) >= 2 else None


def detect_selection(bm, expand):
    """Phân tích vùng chọn -> (danh sách rail 3D, danh sách chuỗi đỉnh phẳng)."""
    sel_edges = [e for e in bm.edges if e.select]
    sel_set = set(sel_edges)
    rail_lists = []
    chain_lists = []

    comps = []
    visited = set()
    for e in sel_edges:
        if e in visited:
            continue
        comp = []
        stack = [e]
        visited.add(e)
        while stack:
            ce = stack.pop()
            comp.append(ce)
            for v in ce.verts:
                for ne in v.link_edges:
                    if ne in sel_set and ne not in visited:
                        visited.add(ne)
                        stack.append(ne)
        comps.append(comp)

    for comp in comps:
        path, closed = order_path(comp)

        # Hình phẳng (clip "ReBevel vertices on planar geometry"): chuỗi chính là cung bo
        if all(edge_is_flat(e) for e in comp):
            if path is not None and not closed and len(path) >= 2:
                chain_lists.append(path)
            continue

        scores = [classify_edge(e) for e in comp]
        sc = sum(s[0] for s in scores)
        sl = sum(s[1] for s in scores)
        if sc <= 1e-9 and sl <= 1e-9:
            continue

        if path is not None and not closed and sc >= sl:
            r = extend_rail_path(path) if expand else path
            if r and len(r) >= 2:
                rail_lists.append(r)
            continue

        for e, (c, l) in zip(comp, scores):
            if path is not None:
                is_cross = sc >= sl
            else:
                if c <= 1e-9 and l <= 1e-9:
                    continue
                is_cross = c > l
            if is_cross:
                r = extend_rail_path([e.verts[0], e.verts[1]]) if expand else [e.verts[0], e.verts[1]]
                if r:
                    rail_lists.append(r)
            else:
                for v in e.verts:
                    r = rail_through_vertex(v, e)
                    if r:
                        rail_lists.append(r)

    # Đỉnh lẻ được chọn trên hình phẳng (góc sắc) -> bevel đỉnh
    for v in bm.verts:
        if v.select and not any(e.select for e in v.link_edges):
            if len(v.link_edges) == 2 and all(edge_is_flat(e) for e in v.link_edges):
                chain_lists.append([v])

    return rail_lists, chain_lists


def rail_outer(rail):
    """Đỉnh ngoài (nằm trên mặt phẳng lớn) nối thẳng với 2 đầu rail."""
    rs = set(rail)
    o0 = ok = None
    e0 = edge_between(rail[0], rail[1])
    if e0 is not None:
        en = straight_next(rail[0], e0)
        if en is not None:
            o0 = other_vert(en, rail[0])
    ek = edge_between(rail[-1], rail[-2])
    if ek is not None:
        en = straight_next(rail[-1], ek)
        if en is not None:
            ok = other_vert(en, rail[-1])
    if o0 in rs:
        o0 = None
    if ok in rs:
        ok = None
    return o0, ok


def chain_outer(chain):
    cs = set(chain)

    def pick(v, inner):
        cands = [other_vert(e, v) for e in v.link_edges if other_vert(e, v) not in cs]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        bnd = [other_vert(e, v) for e in v.link_edges
               if other_vert(e, v) not in cs and len(e.link_faces) < 2]
        if len(bnd) == 1:
            return bnd[0]
        pool = bnd if bnd else cands
        ref = inner.co - v.co
        return max(pool, key=lambda x: (x.co - v.co).angle(ref, 0.0))

    if len(chain) == 1:
        v = chain[0]
        nb = [other_vert(e, v) for e in v.link_edges]
        if len(nb) != 2:
            return None, None
        return nb[0], nb[1]
    return pick(chain[0], chain[1]), pick(chain[-1], chain[-2])


def end_slide_dir(v_end, v_in, o):
    """Hướng trượt của đầu rail (chỉ về phía góc sắc)."""
    if o is not None:
        d = v_end.co - o.co
        if d.length_squared > 1e-24:
            return d.normalized()
    if v_in is None:
        return None
    faces = [f for f in v_end.link_faces if v_in not in f.verts]
    if not faces:
        return None
    n = Vector((0.0, 0.0, 0.0))
    for f in faces:
        n += f.normal
    if n.length_squared < 1e-20:
        return None
    n.normalize()
    t = v_in.co - v_end.co
    t = t - n * t.dot(n)
    if t.length_squared < 1e-24:
        return None
    return t.normalized()


def make_geom(verts, o0, ok):
    """Tính góc sắc C, hướng trượt d0/dk và độ rộng gốc w0/wk của 1 rail / chuỗi."""
    v0 = verts[0]
    vk = verts[-1]
    k = len(verts) - 1
    if k == 0:
        if o0 is None or ok is None:
            return None
        d0 = v0.co - o0.co
        dk = vk.co - ok.co
        if d0.length_squared < 1e-24 or dk.length_squared < 1e-24:
            return None
        d0.normalize()
        dk.normalize()
        if d0.cross(dk).length < 1e-3:
            return None
        C = v0.co.copy()
        w0 = wk = 0.0
    else:
        d0 = end_slide_dir(v0, verts[1], o0)
        dk = end_slide_dir(vk, verts[-2], ok)
        if d0 is None or dk is None:
            return None
        if d0.cross(dk).length < 1e-3:
            return None
        res = geometry.intersect_line_line(v0.co, v0.co + d0, vk.co, vk.co + dk)
        if res is None:
            return None
        p0, pk = res
        C = (p0 + pk) * 0.5
        w0 = (C - v0.co).dot(d0)
        wk = (C - vk.co).dot(dk)
        if w0 <= 1e-7 or wk <= 1e-7:
            return None
        chord = (vk.co - v0.co).length
        if (p0 - pk).length > 0.75 * (w0 + wk) or max(w0, wk) > 50.0 * max(chord, 1e-9):
            return None
    max0 = INF if o0 is None else w0 + max(0.0, (v0.co - o0.co).dot(d0)) * 0.98
    maxk = INF if ok is None else wk + max(0.0, (vk.co - ok.co).dot(dk)) * 0.98
    return {
        "C": C, "d0": d0.copy(), "dk": dk.copy(),
        "w0": w0, "wk": wk, "max0": max0, "maxk": maxk,
    }


# =====================================================================
# PROFILE SUPERELLIPSE (giống Bevel của Blender: 0.5 = tròn, 0.25 = vát phẳng, 1 = vuông)
# =====================================================================

def superellipse_r(p):
    p = min(max(p, 0.001), 0.999)
    return math.log(2.0) / (-0.5 * math.log(p))


def resample_polyline(pts, n):
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + (pts[i] - pts[i - 1]).length)
    total = cum[-1]
    if total < 1e-12:
        return [pts[0].lerp(pts[-1], i / n) for i in range(n + 1)]
    out = [pts[0].copy()]
    j = 0
    for i in range(1, n):
        target = total * i / n
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        seg = cum[j + 1] - cum[j]
        t = (target - cum[j]) / seg if seg > 1e-15 else 0.0
        out.append(pts[j].lerp(pts[j + 1], t))
    out.append(pts[-1].copy())
    return out


def profile_points(A, B, C, n, tension, dense=None):
    """(n+1) điểm mặt cắt từ A đến B, tiếp tuyến với 2 cạnh qua góc C."""
    if n <= 0:
        return [C.copy()]
    if n == 1:
        return [A.copy(), B.copy()]
    O = A + B - C
    u = A - O
    v = B - O
    r = min(max(superellipse_r(tension), 0.02), 500.0)
    ex = 2.0 / r
    M = dense if dense else max(64, 16 * n)
    pts = []
    for i in range(M + 1):
        th = (i / M) * (math.pi * 0.5)
        c = max(0.0, math.cos(th))
        s = max(0.0, math.sin(th))
        x = c ** ex if c > 0.0 else 0.0
        y = s ** ex if s > 0.0 else 0.0
        pts.append(O + u * x + v * y)
    pts[0] = A.copy()
    pts[-1] = B.copy()
    return resample_polyline(pts, n)


def estimate_tension(samples):
    """samples: list (danh sách toạ độ rail, C). Tìm tension khớp nhất với hình gốc."""
    cands = [i / 50.0 for i in range(1, 50)]
    errs = [0.0] * len(cands)
    used = 0
    for pos, C in samples[:24]:
        k = len(pos) - 1
        if k < 2:
            continue
        A = pos[0]
        B = pos[-1]
        scale2 = max((B - A).length_squared, 1e-18)
        for ci, p in enumerate(cands):
            pts = profile_points(A, B, C, k, p, dense=max(48, 4 * k))
            errs[ci] += sum((pts[i] - pos[i]).length_squared for i in range(1, k)) / scale2
        used += 1
    if not used:
        return 0.5
    return cands[min(range(len(cands)), key=errs.__getitem__)]


def arc_params(points):
    n = len(points) - 1
    if n <= 0:
        return [0.0]
    cum = [0.0]
    for i in range(1, len(points)):
        cum.append(cum[-1] + (points[i] - points[i - 1]).length)
    total = cum[-1]
    if total < 1e-12:
        return [i / n for i in range(n + 1)]
    return [c / total for c in cum]


def interp_uv(uvs, ts, s):
    if s <= ts[0]:
        return uvs[0].copy()
    for i in range(len(ts) - 1):
        if s <= ts[i + 1]:
            d = ts[i + 1] - ts[i]
            t = (s - ts[i]) / d if d > 1e-12 else 0.0
            return uvs[i].lerp(uvs[i + 1], t)
    return uvs[-1].copy()


# =====================================================================
# UV: NỘI/NGOẠI SUY AFFINE THEO MẶT GỐC
# =====================================================================

def pick_triangle(pts):
    n = len(pts)
    if n < 3:
        return None
    cen = sum(pts, Vector((0.0, 0.0, 0.0))) / n
    a = max(range(n), key=lambda i: (pts[i] - cen).length_squared)
    b = max(range(n), key=lambda i: (pts[i] - pts[a]).length_squared)
    ab = pts[b] - pts[a]
    if ab.length_squared < 1e-20:
        return None
    c = max(range(n), key=lambda i: ab.cross(pts[i] - pts[a]).length_squared)
    if ab.cross(pts[c] - pts[a]).length < 1e-6 * ab.length_squared:
        return None
    return a, b, c


def build_face_affine(face, uv_layers, avoid):
    loops = list(face.loops)
    pools = []
    fixed = [l for l in loops if l.vert not in avoid]
    if len(fixed) >= 3:
        pools.append(fixed)
    pools.append(loops)
    for pool in pools:
        tri = pick_triangle([l.vert.co for l in pool])
        if tri is None:
            continue
        la, lb, lc = pool[tri[0]], pool[tri[1]], pool[tri[2]]
        return (la.vert.co.copy(), lb.vert.co.copy(), lc.vert.co.copy(),
                [(la[u].uv.copy(), lb[u].uv.copy(), lc[u].uv.copy()) for u in uv_layers])
    return None


def affine_uv(aff, p, li):
    P0, P1, P2, uvs = aff
    e1 = P1 - P0
    e2 = P2 - P0
    q = p - P0
    d11 = e1.dot(e1)
    d12 = e1.dot(e2)
    d22 = e2.dot(e2)
    den = d11 * d22 - d12 * d12
    if abs(den) < 1e-30:
        return None
    q1 = q.dot(e1)
    q2 = q.dot(e2)
    a = (d22 * q1 - d12 * q2) / den
    b = (d11 * q2 - d12 * q1) / den
    u0, u1, u2 = uvs[li]
    return u0 + (u1 - u0) * a + (u2 - u0) * b


# =====================================================================
# DẢI BEVEL (STRIP): LAN TRUYỀN CÁC RAIL QUA LƯỚI QUAD
# =====================================================================

def next_rail_via_quads(rail, exclude):
    """Các rail kề bên (qua 1 hàng quad). Trả về list (rail_mới, faces)."""
    k = len(rail) - 1
    rs = set(rail)
    out = []
    e0 = edge_between(rail[0], rail[1])
    if e0 is None:
        return out
    for f0 in e0.link_faces:
        if len(f0.verts) != 4:
            continue
        others = [v for v in f0.verts if v not in rs]
        if len(others) != 2 or any(v in exclude for v in others):
            continue
        l = loop_of(f0, rail[0])
        n0 = l.link_loop_prev.vert if l.link_loop_next.vert == rail[1] else l.link_loop_next.vert
        l = loop_of(f0, rail[1])
        n1 = l.link_loop_prev.vert if l.link_loop_next.vert == rail[0] else l.link_loop_next.vert
        if n0 == n1:
            continue
        N = [n0, n1]
        faces = [f0]
        good = True
        for i in range(1, k):
            e = edge_between(rail[i], rail[i + 1])
            f = None
            if e is not None:
                for ff in e.link_faces:
                    if len(ff.verts) == 4 and ff not in faces and N[i] in ff.verts:
                        f = ff
                        break
            if f is None:
                good = False
                break
            li = loop_of(f, rail[i])
            if N[i] not in (li.link_loop_next.vert, li.link_loop_prev.vert):
                good = False
                break
            l = loop_of(f, rail[i + 1])
            nxt = l.link_loop_prev.vert if l.link_loop_next.vert == rail[i] else l.link_loop_next.vert
            if nxt in rs or nxt in exclude or nxt in N:
                good = False
                break
            N.append(nxt)
            faces.append(f)
        if good and len(N) == k + 1:
            out.append((N, faces))
    return out


def rails_parallel(R, N):
    ref = None
    for a, b in zip(R, N):
        d = b.co - a.co
        if d.length_squared < 1e-24:
            return False
        d.normalize()
        if ref is None:
            ref = d
        elif ref.angle(d, 0.0) > LONG_PARALLEL_ANG:
            return False
    return True


def rail_is_valid(N):
    o0, ok = rail_outer(N)
    return make_geom(N, o0, ok) is not None


def build_strip(seed):
    """Lan truyền 2 phía từ rail hạt giống -> (rails có thứ tự, bays, closed)."""
    seed_key = frozenset(seed)
    used_faces = set()
    first = [c for c in next_rail_via_quads(seed, set())
             if rails_parallel(seed, c[0]) and rail_is_valid(c[0])]
    sides = []
    closed = False
    closing_bay = None
    for N0, F0 in first[:2]:
        if closed:
            break
        if any(f in used_faces for f in F0):
            continue
        seq_r = []
        seq_b = []
        prev, cur, cur_f = seed, N0, F0
        for _ in range(1000000):
            if frozenset(cur) == seed_key:
                if list(cur) == list(seed):
                    closed = True
                    closing_bay = cur_f
                break
            if any(f in used_faces for f in cur_f):
                break
            used_faces.update(cur_f)
            seq_r.append(cur)
            seq_b.append(cur_f)
            nxt = [c for c in next_rail_via_quads(cur, set(prev))
                   if rails_parallel(cur, c[0]) and rail_is_valid(c[0])
                   and not any(f in used_faces for f in c[1])]
            if not nxt:
                break
            prev, cur, cur_f = cur, nxt[0][0], nxt[0][1]
        sides.append((seq_r, seq_b))

    if closed:
        seq_r, seq_b = sides[0]
        return [seed] + seq_r, seq_b + [closing_bay], True

    fr, fb = sides[0] if len(sides) > 0 else ([], [])
    br, bb = sides[1] if len(sides) > 1 else ([], [])
    rails = list(reversed(br)) + [seed] + fr
    bays = list(reversed(bb)) + fb
    return rails, bays, False


def face_rail_run(f, R):
    """Mặt f chứa 1 đoạn liên tiếp R[a..b] (b > a) của rail? Trả về (a, b) hoặc None."""
    L = [l.vert for l in f.loops]
    n = len(L)
    pos = {v: i for i, v in enumerate(L)}
    present = [i for i, v in enumerate(R) if v in pos]
    if len(present) < 2:
        return None
    a, b = present[0], present[-1]
    if present != list(range(a, b + 1)):
        return None
    if n - (b - a + 1) < 1:
        return None
    p = pos[R[a]]
    cnt = b - a + 1
    fwd = all(L[(p + t) % n] == R[a + t] for t in range(cnt))
    bwd = all(L[(p - t) % n] == R[a + t] for t in range(cnt))
    if not (fwd or bwd):
        return None
    return a, b


def strip_caps(rails, bays, closed):
    """Kiểm tra dải có dựng lại được (đổi số cạnh) không. Trả về (caps, lý do).
    Mặt hông (cap) ở 2 đầu dải có thể là 1 N-gon chứa cả rail hoặc nhiều ô lưới,
    mỗi ô chứa 1 đoạn liên tiếp của rail."""
    bay_faces = set(f for b in bays for f in b)
    caps = []
    m = len(rails)
    for j, R in enumerate(rails):
        others = set()
        for i in range(len(R) - 1):
            e = edge_between(R[i], R[i + 1])
            for f in e.link_faces:
                if f not in bay_faces:
                    others.add(f)
        is_end = (not closed) and (j == 0 or j == m - 1)
        if others and not is_end:
            return None, "Dải bevel bị rẽ nhánh giữa chừng"
        for f in others:
            if face_rail_run(f, R) is None:
                return None, "Đầu dải bevel nối vào góc bo phức tạp"
            if f not in caps:
                caps.append(f)
    allowed = bay_faces | set(caps)
    for R in rails:
        for v in R[1:-1]:
            for f in v.link_faces:
                if f not in allowed:
                    return None, "Đỉnh giữa dải bevel nối vào mặt lạ"
    return caps, ""


# =====================================================================
# PHÂN TÍCH (1 lần) -> DỮ LIỆU THEO CHỈ SỐ
# =====================================================================

def _make_item(kind, verts, o0, ok, g, sel, strip):
    return {
        "kind": kind,
        "verts": [v.index for v in verts],
        "o0": o0.index if o0 is not None else None,
        "ok": ok.index if ok is not None else None,
        "C": g["C"], "d0": g["d0"], "dk": g["dk"],
        "w0": g["w0"], "wk": g["wk"], "max0": g["max0"], "maxk": g["maxk"],
        "k": len(verts) - 1,
        "sel": sel,
        "strip": strip,
    }


def analyze_rebevel(bm, expand=True):
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.normal_update()

    rail_lists, chain_lists = detect_selection(bm, expand)

    sel_rails = []
    seen = set()
    for r in rail_lists:
        key = frozenset(r)
        if len(r) < 2 or key in seen:
            continue
        seen.add(key)
        o0, ok = rail_outer(r)
        g = make_geom(r, o0, ok)
        if g is None:
            continue
        sel_rails.append((r, o0, ok, g))

    chains = []
    chain_seen = set()
    for c in chain_lists:
        key = frozenset(c)
        if key in chain_seen:
            continue
        chain_seen.add(key)
        o0, ok = chain_outer(c)
        if o0 is None or ok is None:
            continue
        g = make_geom(c, o0, ok)
        if g is None:
            continue
        chains.append(_make_item("CHAIN", c, o0, ok, g, True, None))

    if not sel_rails and not chains:
        return None

    sel_keys = set(frozenset(r) for r, _, _, _ in sel_rails)
    rails = []
    strips = []
    placed = set()
    claimed = set()
    for r, o0, ok, g in sel_rails:
        key = frozenset(r)
        if key in placed:
            continue
        if any(v in claimed for v in r):
            rails.append(_make_item("RAIL", r, o0, ok, g, True, None))
            placed.add(key)
            continue
        st_rails, st_bays, st_closed = build_strip(r)
        sidx = len(strips)
        idxs = []
        for N in st_rails:
            nk = frozenset(N)
            if N is r:
                it = _make_item("RAIL", r, o0, ok, g, True, sidx)
            else:
                no0, nok = rail_outer(N)
                gn = make_geom(N, no0, nok)
                if gn is None:
                    continue
                it = _make_item("RAIL", N, no0, nok, gn, nk in sel_keys, sidx)
            idxs.append(len(rails))
            rails.append(it)
            placed.add(nk)
            claimed.update(N)
        if len(idxs) != len(st_rails):
            caps, reason = None, "Dải bevel không đồng nhất"
        else:
            caps, reason = strip_caps(st_rails, st_bays, st_closed)
        strips.append({
            "rails": idxs,
            "bays": [[f.index for f in b] for b in st_bays],
            "closed": st_closed,
            "caps": None if caps is None else [f.index for f in caps],
            "reason": reason,
        })

    sel_items = [it for it in rails + chains if it["sel"]]
    ks = [it["k"] for it in sel_items if it["k"] >= 1]
    segments = max(set(ks), key=ks.count) if ks else 2
    ws = [0.5 * (it["w0"] + it["wk"]) for it in sel_items if it["w0"] + it["wk"] > 1e-9]
    size = sum(ws) / len(ws) if ws else 0.0

    bm.verts.ensure_lookup_table()
    samples = []
    for it in sel_items:
        if it["k"] >= 2:
            samples.append(([bm.verts[i].co.copy() for i in it["verts"]], it["C"]))
    tension = estimate_tension(samples) if samples else 0.5

    center = Vector((0.0, 0.0, 0.0))
    for it in sel_items:
        center += it["C"]
    center /= max(len(sel_items), 1)

    return {
        "rails": rails,
        "strips": strips,
        "chains": chains,
        "segments": segments,
        "size": size,
        "tension": tension,
        "center": center,
        "num_sel_rails": sum(1 for it in rails if it["sel"]),
        "num_chains": len(chains),
    }


# =====================================================================
# ÁP DỤNG REBEVEL
# =====================================================================

def rebuild_strip(bm, R_list, bays_f, caps_f, closed, new_pts, n, uv_layers, aff_maps):
    """Dựng lại toàn dải với n cạnh mới (giữ bay quad, dựng lại mặt hông, nội suy UV)."""
    k = len(R_list[0]) - 1
    m = len(R_list)

    bay_info = []
    for j, bay in enumerate(bays_f):
        Ra = R_list[j]
        Rb = R_list[(j + 1) % m]
        l = loop_of(bay[0], Ra[0])
        fwd = l is not None and l.link_loop_next.vert == Ra[1]
        uvA = []
        uvB = []
        for uvl in uv_layers:
            la = []
            lb = []
            for i in range(k + 1):
                f = bay[min(i, k - 1)]
                la.append(loop_of(f, Ra[i])[uvl].uv.copy())
                lb.append(loop_of(f, Rb[i])[uvl].uv.copy())
            uvA.append(la)
            uvB.append(lb)
        bay_info.append({
            "fwd": fwd, "uvA": uvA, "uvB": uvB,
            "tA": arc_params([v.co for v in Ra]), "tB": arc_params([v.co for v in Rb]),
            "mats": [f.material_index for f in bay], "smooth": [f.smooth for f in bay],
        })

    rail_pos = {}
    for j, R in enumerate(R_list):
        for i, v in enumerate(R):
            rail_pos[v] = (j, i)

    # Ánh xạ đỉnh rail cũ -> đỉnh rail mới gần nhất theo tham số chiều dài cung
    old_t = [arc_params([v.co for v in R]) for R in R_list]
    new_t = [arc_params(p) for p in new_pts]

    def map_idx(j, i):
        if i <= 0:
            return 0
        if i >= k:
            return n
        t = old_t[j][i]
        return min(range(n + 1), key=lambda x: abs(new_t[j][x] - t))

    def key_of(j, x):
        if x == 0:
            return ("O", R_list[j][0])
        if x == n:
            return ("O", R_list[j][-1])
        return ("N", j, x)

    cap_info = []
    for cf in caps_f:
        L = [l.vert for l in cf.loops]
        s = next((i for i, v in enumerate(L) if v not in rail_pos), None)
        if s is None:
            return None
        L = L[s:] + L[:s]
        keys = []
        i = 0
        while i < len(L):
            v = L[i]
            if v not in rail_pos:
                keys.append(("O", v))
                i += 1
                continue
            j, idx = rail_pos[v]
            R = R_list[j]
            run_f = 1
            while i + run_f < len(L) and idx + run_f <= k and L[i + run_f] == R[idx + run_f]:
                run_f += 1
            run_b = 1
            while i + run_b < len(L) and idx - run_b >= 0 and L[i + run_b] == R[idx - run_b]:
                run_b += 1
            if run_f >= 2 and run_f >= run_b:
                xa, xb = map_idx(j, idx), map_idx(j, idx + run_f - 1)
                keys.extend(key_of(j, x) for x in range(xa, xb + 1))
                i += run_f
            elif run_b >= 2:
                xa, xb = map_idx(j, idx - run_b + 1), map_idx(j, idx)
                keys.extend(key_of(j, x) for x in range(xb, xa - 1, -1))
                i += run_b
            elif idx in (0, k):
                keys.append(("O", v))
                i += 1
            else:
                return None
        # bỏ đỉnh trùng liên tiếp (khi nhiều đỉnh cũ dồn về cùng 1 đỉnh mới)
        clean = []
        for kk in keys:
            if not clean or clean[-1] != kk:
                clean.append(kk)
        while len(clean) > 1 and clean[0] == clean[-1]:
            clean.pop()
        if len(clean) < 3:
            clean = None   # ô bị thu thành 1 cạnh -> bỏ mặt suy biến
        elif len(set(clean)) != len(clean):
            return None
        cap_info.append({
            "keys": clean,
            "uv": [{l.vert: l[uvl].uv.copy() for l in cf.loops} for uvl in uv_layers],
            "mat": cf.material_index, "smooth": cf.smooth,
            "aff": aff_maps.get(cf),
        })

    del_faces = set(f for b in bays_f for f in b) | set(caps_f)
    for f in del_faces:
        aff_maps.pop(f, None)
    bmesh.ops.delete(bm, geom=list(del_faces), context='FACES_ONLY')
    for R in R_list:
        if k == 1:
            e = edge_between(R[0], R[1])
            if e is not None and not e.link_faces:
                bm.edges.remove(e)
        else:
            for v in R[1:-1]:
                if v.is_valid:
                    bm.verts.remove(v)

    new_R = []
    for j, R in enumerate(R_list):
        pts = new_pts[j]
        R[0].co = pts[0]
        R[-1].co = pts[-1]
        mids = [bm.verts.new(p) for p in pts[1:-1]]
        new_R.append([R[0]] + mids + [R[-1]])

    for j, info in enumerate(bay_info):
        Na = new_R[j]
        Nb = new_R[(j + 1) % m]
        sA = arc_params([v.co for v in Na])
        sB = arc_params([v.co for v in Nb])
        for i in range(n):
            if info["fwd"]:
                quad = [Na[i], Na[i + 1], Nb[i + 1], Nb[i]]
            else:
                quad = [Na[i], Nb[i], Nb[i + 1], Na[i + 1]]
            try:
                f = bm.faces.new(quad)
            except ValueError:
                continue
            src = min(k - 1, int((i + 0.5) * k / n))
            f.material_index = info["mats"][src]
            f.smooth = info["smooth"][src]
            if uv_layers:
                where = {Na[i]: ("A", i), Na[i + 1]: ("A", i + 1), Nb[i]: ("B", i), Nb[i + 1]: ("B", i + 1)}
                for l in f.loops:
                    side, idx = where[l.vert]
                    for li, uvl in enumerate(uv_layers):
                        if side == "A":
                            l[uvl].uv = interp_uv(info["uvA"][li], info["tA"], sA[idx])
                        else:
                            l[uvl].uv = interp_uv(info["uvB"][li], info["tB"], sB[idx])

    new_rail_verts = set(v for R in new_R for v in R)
    for ci in cap_info:
        if ci["keys"] is None:
            continue
        seq = [kk[1] if kk[0] == "O" else new_R[kk[1]][kk[2]] for kk in ci["keys"]]
        try:
            f = bm.faces.new(seq)
        except ValueError:
            continue
        f.material_index = ci["mat"]
        f.smooth = ci["smooth"]
        for li, uvl in enumerate(uv_layers):
            for l in f.loops:
                uv = None
                if l.vert in new_rail_verts and ci["aff"] is not None:
                    uv = affine_uv(ci["aff"], l.vert.co, li)
                if uv is None:
                    uv = ci["uv"][li].get(l.vert)
                if uv is not None:
                    l[uvl].uv = uv
    return new_R


def unbevel_strip(bm, R_list, Cs, uv_layers, aff_maps):
    """Thu cả dải về cạnh sắc (weld từng rail về góc C) và ngoại suy UV."""
    all_v = set(v for R in R_list for v in R)
    sig_map = {}
    for v in all_v:
        for f in v.link_faces:
            aff = aff_maps.get(f)
            if aff is None:
                continue
            sig = frozenset(x for x in f.verts if x not in all_v)
            if sig and sig not in sig_map:
                sig_map[sig] = aff
    targetmap = {}
    for R, C in zip(R_list, Cs):
        for v in R:
            v.co = C.copy()
        for v in R[1:]:
            targetmap[v] = R[0]
    if targetmap:
        bmesh.ops.weld_verts(bm, targetmap=targetmap)
    survivors = [R[0] for R in R_list]
    sset = set(survivors)
    if uv_layers:
        for s in survivors:
            if not s.is_valid:
                continue
            for l in s.link_loops:
                aff = sig_map.get(frozenset(x for x in l.face.verts if x not in sset))
                if aff is None:
                    continue
                for li, uvl in enumerate(uv_layers):
                    uv = affine_uv(aff, s.co, li)
                    if uv is not None:
                        l[uvl].uv = uv
    return survivors


def apply_chain(bm, chain, A, B, C, n, tension):
    """Bo lại 1 chuỗi đỉnh phẳng (cung tròn trên N-gon). Trả về (chuỗi mới, cảnh báo)."""
    warn = ""
    if n <= 0 or ((A - C).length < 1e-7 and (B - C).length < 1e-7):
        if len(chain) == 1:
            chain[0].co = C.copy()
            return chain, warn
        keep = max(chain, key=lambda v: len(v.link_edges))
        for v in chain:
            if v == keep:
                continue
            if len(v.link_edges) != 2:
                return chain, "Có đỉnh của cung nối thêm cạnh khác, không thu về góc sắc được"
        for v in list(chain):
            if v == keep:
                continue
            bmesh.utils.vert_collapse_edge(v, v.link_edges[0])
        keep.co = C.copy()
        return [keep], warn

    if len(chain) == 1:
        v = chain[0]
        nbs = [other_vert(e, v) for e in v.link_edges]
        if len(nbs) != 2:
            return chain, "Đỉnh không nằm trên đường viền đơn"
        _, a = bmesh.utils.edge_split(edge_between(v, nbs[0]), v, 0.5)
        _, b = bmesh.utils.edge_split(edge_between(v, nbs[1]), v, 0.5)
        # Sắp lại theo hướng A -> B
        if (a.co - A).length_squared > (b.co - A).length_squared:
            a, b = b, a
        chain = [a, v, b]

    while len(chain) - 1 > n:
        mid = (len(chain) - 1) * 0.5
        cands = [i for i in range(1, len(chain) - 1) if len(chain[i].link_edges) == 2]
        if not cands:
            warn = "Cung có đỉnh nối thêm cạnh khác, không giảm số cạnh được"
            break
        i = min(cands, key=lambda c: abs(c - mid))
        v = chain[i]
        bmesh.utils.vert_collapse_edge(v, v.link_edges[0])
        chain.pop(i)

    j = 0
    while len(chain) - 1 < n:
        m = len(chain) - 1
        idx = j % m
        e = edge_between(chain[idx], chain[idx + 1])
        _, nv = bmesh.utils.edge_split(e, chain[idx], 0.5)
        chain.insert(idx + 1, nv)
        j += 2

    pts = profile_points(A, B, C, len(chain) - 1, tension)
    for v, p in zip(chain, pts):
        v.co = p
    return chain, warn


def apply_rebevel(bm, data, prm):
    """
    prm: size, segments, use_segments, tension, whole, relative, clamp
    Trả về danh sách cảnh báo.
    """
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    V = bm.verts
    FS = bm.faces
    uv_layers = list(bm.loops.layers.uv.values())
    warnings = []

    rails = data["rails"]
    strips = data["strips"]
    chains = data["chains"]
    items = rails + chains

    def affected(it):
        return it["sel"] or (prm["whole"] and it["kind"] == "RAIL" and it["strip"] is not None)

    aff_items = [it for it in items if affected(it)]
    ws = [0.5 * (it["w0"] + it["wk"]) for it in aff_items if it["w0"] + it["wk"] > 1e-9]
    avg_w = sum(ws) / len(ws) if ws else 0.0
    size = max(0.0, prm["size"])

    new_w = {}
    for idx, it in enumerate(items):
        if affected(it):
            mw = 0.5 * (it["w0"] + it["wk"])
            if prm["relative"] and avg_w > 1e-9 and mw > 1e-9:
                f = size / avg_w
                nw0, nwk = it["w0"] * f, it["wk"] * f
            else:
                nw0 = nwk = size
            if prm["clamp"]:
                nw0 = min(nw0, it["max0"])
                nwk = min(nwk, it["maxk"])
        else:
            nw0, nwk = it["w0"], it["wk"]
        new_w[idx] = (max(0.0, nw0), max(0.0, nwk))

    def target_n(it):
        if prm["use_segments"] or it["k"] == 0:
            return max(0, prm["segments"])
        return it["k"]

    # Toạ độ gốc & điểm mới (tính trước mọi thay đổi topology)
    refs = [[V[i] for i in it["verts"]] for it in items]
    ends = []
    for idx, it in enumerate(items):
        nw0, nwk = new_w[idx]
        v0 = refs[idx][0]
        vk = refs[idx][-1]
        A = v0.co + it["d0"] * (it["w0"] - nw0)
        B = vk.co + it["dk"] * (it["wk"] - nwk)
        ends.append((A, B))

    def pts_for(idx, n):
        A, B = ends[idx]
        return profile_points(A, B, items[idx]["C"], n, prm["tension"])

    # Bản đồ UV affine của các mặt quanh vùng thay đổi
    aff_maps = {}
    if uv_layers:
        all_item_verts = set(v for r in refs for v in r)
        for v in all_item_verts:
            for f in v.link_faces:
                if f not in aff_maps:
                    aff_maps[f] = build_face_affine(f, uv_layers, all_item_verts)

    moved = set()
    keep_uv_faces = set()
    sel_paths = []
    sharp_paths = []
    rail_done = set()

    # 1) Các dải cần đổi số cạnh
    for st in strips:
        ridx = st["rails"]
        if not ridx:
            continue
        k = rails[ridx[0]]["k"]
        n = target_n(rails[ridx[0]])
        if n == k:
            continue
        R_list = [refs[i] for i in ridx]
        if n == 0:
            Cs = [rails[i]["C"] for i in ridx]
            survivors = unbevel_strip(bm, R_list, Cs, uv_layers, aff_maps)
            aff_maps = {f: m for f, m in aff_maps.items() if f.is_valid}
            seq = [s for s in survivors if s.is_valid]
            if st["closed"] and seq:
                seq = seq + [seq[0]]
            sharp_paths.append(seq)
            rail_done.update(ridx)
            continue
        if st["caps"] is None:
            warnings.append("Không đổi được số cạnh: " + (st["reason"] or "dải bevel phức tạp"))
            continue
        new_pts = [pts_for(i, n) for i in ridx]
        bays_f = [[FS[fi] for fi in b] for b in st["bays"]]
        caps_f = [FS[fi] for fi in st["caps"]]
        new_R = rebuild_strip(bm, R_list, bays_f, caps_f, st["closed"], new_pts, n, uv_layers, aff_maps)
        if new_R is None:
            warnings.append("Không đổi được số cạnh: mặt hông không hợp lệ")
            continue
        aff_maps = {f: m for f, m in aff_maps.items() if f.is_valid}
        for i, R in zip(ridx, new_R):
            moved.add(R[0])
            moved.add(R[-1])
            if rails[i]["sel"]:
                sel_paths.append(R)
        rail_done.update(ridx)

    # 2) Rail chỉ di chuyển đỉnh (giữ topology)
    for idx, it in enumerate(rails):
        if idx in rail_done:
            continue
        n = target_n(it)
        if n != it["k"] and it["strip"] is None:
            warnings.append("Không đổi được số cạnh cho rail nằm chồng lên dải khác")
        R = refs[idx]
        if affected(it):
            pts = pts_for(idx, it["k"])
            rset = set(R)
            for i in range(len(R) - 1):
                e = edge_between(R[i], R[i + 1])
                if e is None:
                    continue
                for f in e.link_faces:
                    if len(f.verts) == 4 and sum(1 for x in f.verts if x in rset) == 2:
                        keep_uv_faces.add(f)
            for v, p in zip(R, pts):
                v.co = p
                moved.add(v)
        if it["sel"]:
            sel_paths.append(R)

    # 3) Chuỗi đỉnh phẳng
    base = len(rails)
    for ci, it in enumerate(chains):
        idx = base + ci
        A, B = ends[idx]
        new_chain, warn = apply_chain(bm, list(refs[idx]), A, B, it["C"], target_n(it), prm["tension"])
        if warn:
            warnings.append(warn)
        for v in new_chain:
            moved.add(v)
        sel_paths.append(new_chain)

    # 4) UV cho các đỉnh đã di chuyển / tạo mới
    if uv_layers:
        for v in moved:
            if not v.is_valid:
                continue
            for l in v.link_loops:
                f = l.face
                if f in keep_uv_faces:
                    continue
                aff = aff_maps.get(f)
                if aff is None:
                    continue
                for li, uvl in enumerate(uv_layers):
                    uv = affine_uv(aff, v.co, li)
                    if uv is not None:
                        l[uvl].uv = uv

    # 5) Chọn lại kết quả
    for v in bm.verts:
        v.select = False
    for e in bm.edges:
        e.select = False
    for f in bm.faces:
        f.select = False
    for path in sel_paths + sharp_paths:
        path = [v for v in path if v.is_valid]
        for v in path:
            v.select = True
        for a, b in zip(path, path[1:]):
            e = edge_between(a, b)
            if e is not None:
                e.select = True
    bm.select_flush_mode()
    bm.normal_update()

    out = []
    for w in warnings:
        if w not in out:
            out.append(w)
    return out


# =====================================================================
# HUD
# =====================================================================

def draw_rebevel_hud(op, _context):
    try:
        font_id = 0
        ui = bpy.context.preferences.system.ui_scale
        if bpy.app.version >= (4, 0, 0):
            blf.size(font_id, int(14 * ui))
        else:
            blf.size(font_id, int(14 * ui), 72)
        x = int(24 * ui)
        y = int(30 * ui)
        lh = int(22 * ui)

        lines = []
        for w in getattr(op, "_warnings", [])[:2]:
            lines.append(((1.0, 0.45, 0.35, 1.0), "(!) " + w))
        lines.append(((0.85, 0.85, 0.85, 1.0),
                      "[Kéo chuột] Độ rộng  [Shift] Chậm  [Lăn chuột / +-] Số cạnh  [P] Độ căng  "
                      "[U] Unbevel  [S] Toàn dải  [V] Tương đối  [C] Chặn chồng  [A] Mở rộng  [R] Reset  [N] Bevel gốc"))
        seg_txt = (f"{op.segments}" if op.use_segments else "giữ nguyên")
        if op.use_segments and op.segments == 0:
            seg_txt = "0 (UNBEVEL)"
        lines.append(((1.0, 0.85, 0.3, 1.0),
                      f"Độ rộng: {op.size:.4f}{' (tương đối)' if op.relative else ''}   |   "
                      f"Số cạnh: {seg_txt}   |   Độ căng: {op.tension:.2f}{'  << đang chỉnh' if getattr(op, '_adjust', '') == 'TENSION' else ''}"))
        scope = "TOÀN DẢI" if op.whole_strip else "CHỈ ĐƯỜNG CẮT ĐÃ CHỌN"
        nr = getattr(op, "_num_rails", 0)
        nc = getattr(op, "_num_chains", 0)
        lines.append(((0.35, 0.95, 0.65, 1.0),
                      f"ReBevel  |  {nr} đường cắt, {nc} cung phẳng  |  Phạm vi: {scope}  |  "
                      f"Chặn chồng: {'Bật' if op.clamp_overlap else 'Tắt'}"))

        blf.enable(font_id, blf.SHADOW)
        if bpy.app.version >= (4, 0, 0):
            blf.shadow(font_id, 3, 0.0, 0.0, 0.0, 0.85)
        for i, (col, txt) in enumerate(lines):
            blf.color(font_id, *col)
            blf.position(font_id, x, y + i * lh, 0)
            blf.draw(font_id, txt)
        blf.disable(font_id, blf.SHADOW)
    except Exception:
        pass


# =====================================================================
# OPERATOR
# =====================================================================

class MESH_OT_rebevel(bpy.types.Operator):
    bl_idname = "mesh.rebevel"
    bl_label = "Interactive ReBevel"
    bl_description = ("ReBevel dải bevel có sẵn (Alt + B): chọn đường cắt ngang / vòng dọc của bevel, "
                      "hoặc các đỉnh cung bo trên mặt phẳng rồi kéo chuột đổi độ rộng, lăn chuột đổi số cạnh")
    bl_options = {'REGISTER', 'UNDO'}

    size: FloatProperty(
        name="Độ rộng (Size)",
        description="Độ rộng bevel mới (khoảng cách từ góc sắc tới mép bevel)",
        default=0.05, min=0.0, soft_max=10.0, subtype='DISTANCE', unit='LENGTH',
    )
    use_segments: BoolProperty(
        name="Đổi số cạnh",
        description="Bật để đổi số cạnh của bevel (áp dụng cho cả dải chứa đường cắt đã chọn)",
        default=False,
    )
    segments: IntProperty(
        name="Số cạnh (Segments)",
        description="Số cạnh bevel (0 = unbevel về góc sắc)",
        default=2, min=0, max=64,
    )
    tension: FloatProperty(
        name="Độ căng (Tension)",
        description="Hình dạng mặt cắt: 0.5 = tròn, 0.25 = vát phẳng, 1 = vuông, 0 = lõm",
        default=0.5, min=0.0, max=1.0,
    )
    whole_strip: BoolProperty(
        name="Toàn dải bevel",
        description="Áp dụng độ rộng cho toàn bộ dải bevel thay vì chỉ các đường cắt đã chọn (Phím S)",
        default=False,
    )
    relative: BoolProperty(
        name="Tương đối (giữ tỉ lệ)",
        description="Giữ tỉ lệ độ rộng giữa các đường cắt (bevel biến thiên). Tắt = mọi đường cắt cùng độ rộng (Phím V)",
        default=True,
    )
    clamp_overlap: BoolProperty(
        name="Chặn chồng lấn",
        description="Không cho mép bevel trượt vượt qua đỉnh lưới kế bên (Phím C)",
        default=True,
    )
    auto_expand: BoolProperty(
        name="Tự mở rộng mặt cắt",
        description="Tự mở rộng đường cắt đã chọn ra hết bề rộng bevel (Phím A)",
        default=True,
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode == 'EDIT_MESH'

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.prop(self, "size")
        row = col.row(align=True)
        row.prop(self, "use_segments", text="")
        sub = row.row(align=True)
        sub.active = self.use_segments
        sub.prop(self, "segments")
        col.prop(self, "tension", slider=True)
        col = layout.column(align=True)
        col.prop(self, "whole_strip")
        col.prop(self, "relative")
        col.prop(self, "clamp_overlap")
        col.prop(self, "auto_expand")

    # ---------------------------------------------------------------
    def _params(self):
        return {
            "size": self.size,
            "segments": self.segments,
            "use_segments": self.use_segments,
            "tension": self.tension,
            "whole": self.whole_strip,
            "relative": self.relative,
            "clamp": self.clamp_overlap,
        }

    def execute(self, context):
        me = context.active_object.data
        bm = bmesh.from_edit_mesh(me)
        data = analyze_rebevel(bm, self.auto_expand)
        if data is None:
            self.report({'WARNING'}, "Không tìm thấy dải bevel / cung bo hợp lệ trong vùng chọn.")
            return {'CANCELLED'}
        try:
            warns = apply_rebevel(bm, data, self._params())
        except Exception as ex:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, f"ReBevel lỗi: {ex}")
            return {'CANCELLED'}
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
        if warns:
            self.report({'WARNING'}, warns[0])
        return {'FINISHED'}

    def _restore_bm(self, context):
        me = context.active_object.data
        bm = bmesh.from_edit_mesh(me)
        bm.clear()
        bm.from_mesh(self._backup)
        return me, bm

    def _update(self, context):
        me, bm = self._restore_bm(context)
        try:
            self._warnings = apply_rebevel(bm, self._data, self._params())
        except Exception as ex:
            import traceback
            traceback.print_exc()
            me, bm = self._restore_bm(context)
            self._warnings = [f"Lỗi khi ReBevel ({ex}) - đã giữ nguyên lưới gốc"]
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)

    def _reanalyze(self, context):
        me, bm = self._restore_bm(context)
        data = analyze_rebevel(bm, self.auto_expand)
        if data is not None:
            self._data = data
            self._num_rails = data["num_sel_rails"]
            self._num_chains = data["num_chains"]
        return data is not None

    def _pixel_size(self, context):
        obj = context.active_object
        area = context.area
        region = None
        rv3d = None
        if area is not None and area.type == 'VIEW_3D':
            for r in area.regions:
                if r.type == 'WINDOW':
                    region = r
            rv3d = area.spaces.active.region_3d
        if region is None or rv3d is None:
            return max(self.size, 0.01) * 0.005
        center = obj.matrix_world @ self._data["center"]
        mx = region.width * 0.5
        my = region.height * 0.5
        p1 = view3d_utils.region_2d_to_location_3d(region, rv3d, (mx, my), center)
        p2 = view3d_utils.region_2d_to_location_3d(region, rv3d, (mx + 1.0, my), center)
        sc = obj.matrix_world.to_scale()
        s = (abs(sc.x) + abs(sc.y) + abs(sc.z)) / 3.0 or 1.0
        return max((p2 - p1).length / s, 1e-7)

    def _rebase(self, event):
        self._start_x = event.mouse_x
        self._base_size = self.size
        self._base_tension = self.tension

    def _cleanup(self, context):
        if getattr(self, "_draw_handle", None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle, 'WINDOW')
            self._draw_handle = None
        if getattr(self, "_backup", None) is not None:
            bpy.data.meshes.remove(self._backup)
            self._backup = None
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def invoke(self, context, event):
        self._draw_handle = None
        self._backup = None
        self._warnings = []
        self._adjust = 'SIZE'

        me = context.active_object.data
        bm = bmesh.from_edit_mesh(me)
        data = analyze_rebevel(bm, self.auto_expand)
        if data is None:
            if any(e.select for e in bm.edges):
                self.report({'INFO'}, "Không phát hiện dải bevel có sẵn → chuyển sang Bevel gốc của Blender")
                if bpy.app.version >= (4, 0, 0):
                    bpy.ops.mesh.bevel('INVOKE_DEFAULT', affect='EDGES')
                else:
                    bpy.ops.mesh.bevel('INVOKE_DEFAULT', vertex_only=False)
                return {'CANCELLED'}
            self.report({'WARNING'}, "Hãy chọn đường cắt ngang / vòng dọc của dải bevel, hoặc các đỉnh cung bo trên mặt phẳng.")
            return {'CANCELLED'}

        self._backup = bpy.data.meshes.new("_rebevel_backup")
        bm_copy = bm.copy()
        bm_copy.to_mesh(self._backup)
        bm_copy.free()

        self._data = data
        self._num_rails = data["num_sel_rails"]
        self._num_chains = data["num_chains"]

        all_sharp = all(it["k"] == 0 for it in data["chains"]) and not data["rails"]
        self.size = data["size"]
        self.segments = data["segments"]
        self.use_segments = False
        self.tension = data["tension"]
        self.whole_strip = False
        self._detected = (self.size, self.segments, self.tension)
        self._prev_segments = max(1, self.segments)
        if all_sharp:
            self.segments = max(1, self.segments)

        self._px = self._pixel_size(context)
        self._rebase(event)
        self._update(context)

        self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_rebevel_hud, (self, context), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if context.area:
            context.area.tag_redraw()
        et = event.type
        ev = event.value

        if et in {'MIDDLEMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM', 'MOUSEROTATE'} or et.startswith('NDOF'):
            return {'PASS_THROUGH'}

        if et in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'} and ev == 'PRESS':
            self._cleanup(context)
            return {'FINISHED'}

        if et in {'RIGHTMOUSE', 'ESC'} and ev == 'PRESS':
            me, bm = self._restore_bm(context)
            bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
            self._cleanup(context)
            return {'CANCELLED'}

        if et in {'LEFT_SHIFT', 'RIGHT_SHIFT'} and ev in {'PRESS', 'RELEASE'}:
            self._rebase(event)
            return {'RUNNING_MODAL'}

        if et == 'MOUSEMOVE':
            dx = event.mouse_x - self._start_x
            fine = 0.1 if event.shift else 1.0
            if self._adjust == 'TENSION':
                self.tension = max(0.0, min(1.0, self._base_tension + dx * 0.0025 * fine))
            else:
                self.size = max(0.0, self._base_size + dx * self._px * fine)
            self._update(context)
            return {'RUNNING_MODAL'}

        if ev != 'PRESS':
            return {'RUNNING_MODAL'}

        changed = True
        if et in {'WHEELUPMOUSE', 'NUMPAD_PLUS', 'PAGE_UP', 'EQUAL'}:
            if not self.use_segments:
                self.use_segments = True
            self.segments = min(64, self.segments + 1)
        elif et in {'WHEELDOWNMOUSE', 'NUMPAD_MINUS', 'PAGE_DOWN', 'MINUS'}:
            if not self.use_segments:
                self.use_segments = True
            self.segments = max(0, self.segments - 1)
        elif et == 'U':
            self.use_segments = True
            if self.segments > 0:
                self._prev_segments = self.segments
                self.segments = 0
            else:
                self.segments = max(1, self._prev_segments)
        elif et == 'P':
            self._adjust = 'SIZE' if self._adjust == 'TENSION' else 'TENSION'
            self._rebase(event)
            changed = False
        elif et == 'S':
            self.whole_strip = not self.whole_strip
        elif et == 'V':
            self.relative = not self.relative
        elif et == 'C':
            self.clamp_overlap = not self.clamp_overlap
        elif et == 'A':
            self.auto_expand = not self.auto_expand
            if not self._reanalyze(context):
                self.auto_expand = not self.auto_expand
                self._reanalyze(context)
        elif et == 'R':
            self.size, self.segments, self.tension = self._detected
            self.use_segments = False
            self._rebase(event)
        elif et == 'N':
            me, bm = self._restore_bm(context)
            bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
            self._cleanup(context)
            if bpy.app.version >= (4, 0, 0):
                bpy.ops.mesh.bevel('INVOKE_DEFAULT', affect='EDGES')
            else:
                bpy.ops.mesh.bevel('INVOKE_DEFAULT', vertex_only=False)
            return {'CANCELLED'}
        else:
            changed = False

        if changed:
            self._update(context)
        return {'RUNNING_MODAL'}


# =====================================================================
# PREFERENCES & KEYMAP
# =====================================================================

class REBEVEL_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        box.label(text="Tùy chỉnh phím tắt ReBevel (Mặc định: Alt + B):", icon='KEYINGSET')

        wm = context.window_manager
        kc = wm.keyconfigs.user
        if kc:
            km = kc.keymaps.get('Mesh')
            if km:
                for kmi in km.keymap_items:
                    if kmi.idname == MESH_OT_rebevel.bl_idname:
                        row = box.row(align=True)
                        row.prop(kmi, "active", text="")
                        row.prop(kmi, "type", text="Phím", full_event=True)
                        break


def menu_func_edges(self, context):
    self.layout.separator()
    self.layout.operator(MESH_OT_rebevel.bl_idname, text="Interactive ReBevel (Unbevel/Bevel)", icon='MOD_BEVEL')


classes = (
    MESH_OT_rebevel,
    REBEVEL_AddonPreferences,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.VIEW3D_MT_edit_mesh_edges.append(menu_func_edges)

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name='Mesh', space_type='EMPTY')
        kmi = km.keymap_items.new(
            MESH_OT_rebevel.bl_idname,
            type='B',
            value='PRESS',
            alt=True,
        )
        ADDON_KEYMAPS.append((km, kmi))


def unregister():
    for km, kmi in ADDON_KEYMAPS:
        km.keymap_items.remove(kmi)
    ADDON_KEYMAPS.clear()

    bpy.types.VIEW3D_MT_edit_mesh_edges.remove(menu_func_edges)

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
