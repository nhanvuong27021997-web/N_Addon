bl_info = {
    "name": "UV Overlap Bake (Dời UV chồng để bake)",
    "author": "N_Addons",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D / UV Editor > Sidebar (N) > Edit > UV Overlap Bake",
    "description": "Tìm các miếng UV thật sự chồng nhau, giữ lại 1 miếng trong ô 0-1 (ưu tiên miếng to, miếng cùng khối đi cùng nhau), "
                   "dời các miếng còn lại đúng số nguyên ô UV để bake không bị dính. Xem trước, dời, trả về chỗ cũ",
    "category": "UV",
}

"""UV Overlap Bake.

QUY TẮC LỰA MIẾNG
  1. Miếng UV = các mặt nối liền nhau trên UV. UV gập đôi ngay trên 1 cạnh (nửa trái / nửa phải đối xứng dùng chung đường
     giữa) được tách thành 2 miếng; vài mặt lật nhỏ xíu do unwrap xấu thì không tách (khỏi xé miếng).
  2. Chồng = phần giao nhau có bề dày thật. Chạm mép / chạm điểm / lấn dưới ngưỡng (mặc định 0.25 px ở 4K) không tính.
  3. Miếng to giữ lại, miếng nhỏ hơn chồng với nó thì dời. Miếng đã dời không còn đè ai: A to đè B, B đè C, A không đè C → chỉ dời B.
  4. To bằng nhau (chênh <= "Coi là bằng nhau") thì xét lần lượt: khối đang được giữ nhiều hơn > khối ít bị lật gương hơn >
     object active > khối nằm phía +X, +Y, +Z; trong cùng 1 khối: miếng nằm cạnh miếng đã giữ > miếng không lật gương > phía +X, +Y, +Z.
  5. Chỉ dời miếng đang chồng với 1 miếng được giữ. Miếng không chồng ai luôn nằm yên (dời đi là mất phần texture của nó).
Khối = phần mesh nối liền nhau (kể cả mép chưa weld nhưng trùng vị trí).

Dời = cộng số nguyên vào UV, không xoay / scale. Số ô đã dời lưu ở thuộc tính ẩn ".uvob.<tên UV>" của mặt để "Trả về" dùng lại
được cả sau khi lưu file.
"""

import math
from collections import defaultdict, deque

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

CONNECT = 1e-4          # 2 góc mặt lệch nhau dưới mức này là 1 điểm UV (giống phím L của Blender)
NOISE_FLIP = 0.05       # phần bị gập nhỏ hơn 5% phần lớn nhất của miếng: coi là mặt lật lặt vặt, không tách
PARTIAL = 0.02          # miếng dời có trên 2% diện tích không được miếng giữ lại che = "chồng một phần"
SELF_PART = 0.005       # miếng có trên 0.5% diện tích tự đè lên chính nó thì báo
EPS = 1e-5
ATTR = ".uvob."
PER_ROW = 10            # tách tầng: 10 ô / hàng như UDIM (dời quá xa thì float mất độ chính xác)
CHUNK = 1_500_000

_NONE, _UNDECIDED, _KEEP, _MOVE = 0, 1, 2, 3


# =====================================================================
# TIỆN ÍCH NUMPY
# =====================================================================
def _labels(n, a, b):
    """Nhãn nhóm liên thông của n phần tử với các cặp (a, b)."""
    lab = np.arange(n, dtype=np.int64)
    while len(a):
        la, lb = lab[a], lab[b]
        diff = la != lb
        if not diff.any():
            break
        a, b, la, lb = a[diff], b[diff], la[diff], lb[diff]
        lab[np.maximum(la, lb)] = np.minimum(la, lb)
        while True:
            up = lab[lab]
            if np.array_equal(up, lab):
                break
            lab = up
    return lab


def _compact(lab):
    """Đánh số lại nhãn 0..k-1."""
    uniq, inv = np.unique(lab, return_inverse=True)
    return inv.reshape(-1), len(uniq)


def _ranges(first, count):
    """Bung các đoạn [first, first + count) → (đoạn thứ mấy, chỉ số)."""
    which = np.repeat(np.arange(len(count)), count)
    if not len(which):
        return which, which
    ends = np.cumsum(count)
    return which, np.arange(ends[-1]) - np.repeat(ends - count, count) + np.repeat(first, count)


def _chunks(count, limit=CHUNK):
    """Chia dãy thành các khúc có tổng count <= limit (mỗi khúc ít nhất 1 phần tử)."""
    ends = np.cumsum(count)
    i, n = 0, len(count)
    while i < n:
        base = ends[i - 1] if i else 0
        j = max(i + 1, int(np.searchsorted(ends, base + limit, 'right')))
        yield i, j
        i = j


def _top(x):
    """Max của 2 cột (nhanh hơn x.max(1) nhiều lần)."""
    return np.maximum(x[:, 0], x[:, 1])


def _both(m):
    return m[:, 0] & m[:, 1]


def _bounds(P):
    """Khung bao của từng tam giác."""
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    return np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)


def _size(P):
    """2 lần diện tích có dấu, cạnh dài nhất."""
    e = [P[:, 1] - P[:, 0], P[:, 2] - P[:, 1], P[:, 0] - P[:, 2]]
    n = [x[:, 0] * x[:, 0] + x[:, 1] * x[:, 1] for x in e]
    return _cross(e[0], -e[2]), np.sqrt(np.maximum(np.maximum(n[0], n[1]), n[2]))


def _cross(d, p):
    return d[..., 0] * p[..., 1] - d[..., 1] * p[..., 0]


def _mix(q):
    """Băm 1 hàng số nguyên thành 1 số 64 bit."""
    h = np.zeros(len(q), np.uint64)
    for k in range(q.shape[1]):
        h = (h ^ q[:, k].astype(np.int64).view(np.uint64)) * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


# =====================================================================
# ĐỌC MESH
# =====================================================================
class _Mesh:
    """Ảnh chụp 1 mesh: topology, UV đang active, vùng chọn, số ô đã dời."""
    __slots__ = ("ob", "me", "layer", "n", "nf", "uv", "cv", "ce", "start", "total", "nxt", "face", "co", "sel", "code",
                 "tri", "tface", "area", "isl", "nisl", "block", "nblock", "seams", "first")


def attr_name(layer):
    return (ATTR + layer)[:60]


def _attr(me, name, domain, count, dtype, prop="value"):
    out = np.zeros(count, dtype)
    attr = me.attributes.get(name)
    if attr is not None and attr.domain == domain and count:
        attr.data.foreach_get(prop, out)
    return out


def _edit_layer(me):
    return bmesh.from_edit_mesh(me).loops.layers.uv.active


def read_mesh(ob, uv_sel=False):
    """uv_sel: lấy vùng chọn trong UV Editor (UV Sync tắt) thay cho mặt đang chọn."""
    me = ob.data
    if not me.is_editmode:
        layer = me.uv_layers.active
        return _read(ob, me, layer.name, uv_sel) if layer and len(me.polygons) else None
    layer = _edit_layer(me)
    if layer is None:
        return None
    name = layer.name
    tmp = bpy.data.meshes.new(".uv_overlap_bake")       # không flush object → không bắt Blender tính lại modifier
    try:
        bmesh.from_edit_mesh(me).to_mesh(tmp)
        return _read(ob, tmp, name, uv_sel) if len(tmp.polygons) else None
    finally:
        bpy.data.meshes.remove(tmp)


def _read(ob, me, layer, uv_sel):
    d = _Mesh()
    d.ob, d.me, d.layer = ob, ob.data, layer
    d.n, d.nf = n, nf = len(me.loops), len(me.polygons)
    uv = np.empty(n * 2, np.float32)
    me.uv_layers[layer].uv.foreach_get("vector", uv)
    d.uv = np.nan_to_num(uv.reshape(n, 2), nan=0.0, posinf=0.0, neginf=0.0)
    d.cv = _attr(me, ".corner_vert", 'CORNER', n, np.intc)
    d.ce = _attr(me, ".corner_edge", 'CORNER', n, np.intc)
    d.start = np.empty(nf, np.intc)
    me.polygons.foreach_get("loop_start", d.start)
    d.total = np.diff(np.append(d.start, n))
    d.face = np.repeat(np.arange(nf), d.total)
    d.nxt = np.arange(1, n + 1)
    d.nxt[d.start + d.total - 1] = d.start
    d.co = _attr(me, "position", 'POINT', len(me.vertices) * 3, np.float32, "vector").reshape(-1, 3)
    if uv_sel:
        name = ".uv_select_vert" if bpy.app.version >= (5, 0, 0) else ".vs." + layer
        d.sel = np.logical_and.reduceat(_attr(me, name, 'CORNER', n, bool), d.start)
        d.sel &= _attr(me, ".select_poly", 'FACE', nf, bool)
    else:
        d.sel = _attr(me, ".select_poly", 'FACE', nf, bool)
    d.code = _attr(me, attr_name(layer), 'FACE', nf, np.intc)
    _triangulate(d, me)
    return d


def _triangulate(d, me):
    """Tam giác UV của từng mặt. Cách chia 3D của Blender bị lật trên UV (ngon méo) thì chia lại theo UV."""
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tri, tface = np.empty(nt * 3, np.intc), np.empty(nt, np.intc)
    me.loop_triangles.foreach_get("loops", tri)
    me.loop_triangles.foreach_get("polygon_index", tface)
    tri = tri.reshape(nt, 3)
    org = d.uv[d.start[d.face]].astype(np.float64)
    a, b = d.uv - org, d.uv[d.nxt] - org
    d.area = np.add.reduceat(_cross(a, b), d.start) * 0.5
    p = d.uv[tri].astype(np.float64)
    ta = np.abs(_cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])) * 0.5
    spread = np.bincount(tface, ta, d.nf)
    bad = np.nonzero(spread > np.abs(d.area) * 1.001 + 1e-11)[0]
    bad = bad[d.total[bad] > 3][:20000]
    if len(bad):
        redo = np.zeros(d.nf, bool)
        redo[bad] = True
        rows, owners = [], []
        for f in bad.tolist():
            s, c = int(d.start[f]), int(d.total[f])
            try:
                new = tessellate_polygon([[Vector((x, y, 0.0)) for x, y in d.uv[s:s + c].tolist()]])
            except Exception:
                new = []
            rows += [(s + i, s + j, s + k) for i, j, k in new]
            owners += [f] * len(new)
        keep = ~redo[tface]
        if rows:
            tri = np.concatenate((tri[keep], np.array(rows, np.intc)))
            tface = np.concatenate((tface[keep], np.array(owners, np.intc)))
        else:
            tri, tface = tri[keep], tface[keep]
    d.tri, d.tface = tri, tface


def _edge_pairs(ce):
    """Cặp góc mặt nằm trên cùng 1 cạnh mesh."""
    order = np.argsort(ce, kind='stable')
    s = ce[order]
    left, right = [], []
    for k in (1, 2, 3):                                 # k > 1 chỉ gặp ở cạnh có từ 3 mặt
        same = s[k:] == s[:-k]
        if not same.any():
            break
        left.append(order[:-k][same])
        right.append(order[k:][same])
    if not left:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate(left), np.concatenate(right)


def find_islands(d):
    """Chia mặt thành miếng UV (d.isl), gộp miếng thành khối (d.block), tìm các miếng kề nhau qua seam (d.seams)."""
    uv, nxt, cv, face = d.uv, d.nxt, d.cv, d.face
    a, b = _edge_pairs(d.ce)
    fa, fb = face[a], face[b]
    same_dir = cv[a] == cv[b]
    b0, b1 = np.where(same_dir, b, nxt[b]), np.where(same_dir, nxt[b], b)
    end = uv[nxt]
    gap = np.maximum(_top(np.abs(uv[a] - uv[b0])), _top(np.abs(end[a] - uv[b1])))
    edge = uv - end
    edge_len = np.hypot(edge[:, 0], edge[:, 1])
    size = edge_len[a]
    joined = gap <= np.clip(size * 0.25, 2e-7, CONNECT)

    rim = np.add.reduceat(edge_len, d.start)
    reach = np.maximum(1.0, _top(np.abs(uv[d.start])))
    sign = np.where(np.abs(d.area) <= rim * reach * 1.2e-7, 0, np.sign(d.area)).astype(np.int8)
    # 2 mặt nằm cùng phía so với cạnh chung trên UV = gập đôi tại cạnh đó
    side_a, side_b = sign[fa], np.where(same_dir, sign[fb], -sign[fb])
    flat_ok = (side_a * side_b < 0) | ((side_a == 0) & (side_b == 0))
    plain = joined & flat_ok
    sub, ns = _compact(_labels(d.nf, fa[plain], fb[plain]))

    fold = joined & (sub[fa] != sub[fb])
    if fold.any():
        sub = _absorb_small_flips(d, sub, ns, sub[fa[fold]], sub[fb[fold]], size[fold])
        sub, ns = _compact(sub)
    d.isl, d.nisl = sub, ns
    _find_blocks(d, a, b)


def _absorb_small_flips(d, sub, ns, pa, pb, size):
    """Mảnh gập lặt vặt nhập vào mảnh kề dài nhất; chỉ giữ tách các mảnh gập đáng kể."""
    area = np.bincount(sub, np.abs(d.area), ns)
    whole = _labels(ns, pa, pb)
    biggest = np.zeros(ns)
    np.maximum.at(biggest, whole, area)
    done = area >= biggest[whole] * NOISE_FLIP
    owner = np.arange(ns)
    key = np.minimum(pa, pb) * ns + np.maximum(pa, pb)
    uniq, inv = np.unique(key, return_inverse=True)
    length = np.bincount(inv.reshape(-1), size)
    pa, pb = uniq // ns, uniq % ns
    pa, pb, length = np.concatenate((pa, pb)), np.concatenate((pb, pa)), np.concatenate((length, length))
    while True:
        m = done[pa] & ~done[pb]
        if not m.any():
            break
        src, dst = pa[m], pb[m]
        order = np.lexsort((length[m], dst))
        src, dst = src[order], dst[order]
        last = np.append(dst[1:] != dst[:-1], True)
        owner[dst[last]] = owner[src[last]]
        done[dst[last]] = True
    return owner[sub]


def _find_blocks(d, a, b):
    nv = len(d.co)
    isl_c = d.isl[d.face]
    rep = np.zeros(nv, np.int64)
    rep[d.cv] = isl_c
    link_a, link_b = isl_c, rep[d.cv]
    m = link_a != link_b
    link_a, link_b = link_a[m], link_b[m]

    # mép hở trùng vị trí (chưa weld) cũng là 1 khối
    count = np.bincount(d.ce)
    rim = np.nonzero(count[d.ce] == 1)[0]
    sa, sb = np.empty(0, np.int64), np.empty(0, np.int64)
    if len(rim) > 1:
        span = float((d.co.max(0) - d.co.min(0)).max()) or 1.0
        pos = np.round(d.co.astype(np.float64) / (span * 1e-5)).astype(np.int64)
        h = _mix(pos)
        h0, h1 = h[d.cv[rim]], h[d.cv[d.nxt[rim]]]
        h0, h1 = np.minimum(h0, h1), np.maximum(h0, h1)
        order = np.lexsort((h1, h0))
        h0, h1, rim = h0[order], h1[order], rim[order]
        same = (h0[1:] == h0[:-1]) & (h1[1:] == h1[:-1])
        sa, sb = rim[:-1][same], rim[1:][same]
    d.block, d.nblock = _compact(_labels(d.nisl, np.concatenate((link_a, isl_c[sa])), np.concatenate((link_b, isl_c[sb]))))

    a, b = np.concatenate((a, sa)), np.concatenate((b, sb))
    ia, ib = isl_c[a], isl_c[b]
    m = ia != ib
    a, ia, ib = a[m], ia[m], ib[m]
    length = np.linalg.norm(d.co[d.cv[a]] - d.co[d.cv[d.nxt[a]]], axis=1)
    key = np.minimum(ia, ib) * d.nisl + np.maximum(ia, ib)
    uniq, inv = np.unique(key, return_inverse=True)
    d.seams = (uniq // d.nisl, uniq % d.nisl, np.bincount(inv.reshape(-1), length) if len(uniq) else np.empty(0))


# =====================================================================
# TÌM MIẾNG CHỒNG NHAU
# =====================================================================
class _Grid:
    """Lưới ô vuông chứa tam giác UV, tra theo (nhóm, ô)."""

    def __init__(self, P, grp, ngrp):
        self.P, self.grp = P, grp
        self.lo, self.hi = lo, hi = _bounds(P)
        self.size, rim = _size(P)
        self.high = self.size / np.maximum(rim, 1e-30)  # chiều cao nhỏ nhất của tam giác
        self.org = lo.min(0)
        size = hi - lo
        ext = hi.max(0) - self.org
        budget = 2.0 * len(P) + 20000.0                 # chọn cỡ ô sao cho tổng số lần ghi tam giác vào ô không quá nhiều
        A, B = float((size[:, 0] * size[:, 1]).sum()), float(size.sum())
        self.c = c = max((B + math.sqrt(B * B + 4.0 * A * budget)) / (2.0 * budget), float(ext.max()) / 2 ** 20, 1e-9)
        self.w, self.h = (int(v) + 1 for v in np.floor(ext / c))
        self.stride = self.w * self.h
        i0, i1 = ((lo - self.org) / c).astype(np.int64), ((hi - self.org) / c).astype(np.int64)
        nx, ny = (i1 - i0 + 1).T
        tri, off = _ranges(np.zeros(len(P), np.int64), nx * ny)
        cx, cy = i0[tri, 0] + off % nx[tri], i0[tri, 1] + off // nx[tri]
        wide = np.nonzero((nx[tri] > 1) & (ny[tri] > 1))[0]
        if len(wide):                                   # tam giác chéo: bỏ các ô nó không đi qua
            out = np.zeros(len(wide), bool)
            cell = np.stack((cx[wide], cy[wide]), 1) * c + self.org
            for k in range(3):
                p = P[tri[wide], k]
                e = P[tri[wide], (k + 1) % 3] - p
                far = cell + np.stack((e[:, 1] < 0, e[:, 0] > 0), 1) * c      # góc ô nằm sâu nhất về phía trong cạnh
                out |= _cross(e, far - p) < -1e-12
            keep = np.ones(len(tri), bool)
            keep[wide[out]] = False
            tri, cx, cy = tri[keep], cx[keep], cy[keep]
        key = grp[tri] * self.stride + cy * self.w + cx
        order = np.argsort(key, kind='stable')
        self.key, self.tri = key[order], tri[order]
        g = self.grp[self.tri]
        self.first = np.searchsorted(g, np.arange(ngrp), 'left')
        self.count = np.searchsorted(g, np.arange(ngrp), 'right') - self.first

    def find(self, key):
        first = np.searchsorted(self.key, key, 'left')
        return first, np.searchsorted(self.key, key, 'right') - first

    def depth(self, pts, grp):
        """Điểm pts[i] nằm trong bao nhiêu tam giác của nhóm grp[i]."""
        hit = np.zeros(len(pts), np.int64)
        cell = np.floor((pts - self.org) / self.c).astype(np.int64)
        ok = np.nonzero((cell >= 0).all(1) & (cell[:, 0] < self.w) & (cell[:, 1] < self.h))[0]
        first, count = self.find(grp[ok] * self.stride + cell[ok, 1] * self.w + cell[ok, 0])
        for i, j in _chunks(count):
            which, k = _ranges(first[i:j], count[i:j])
            who = ok[i:j][which]
            t = self.tri[k]
            for e in range(3):
                q = self.P[t, e]
                m = _cross(self.P[t, (e + 1) % 3] - q, pts[who] - q) >= -1e-13
                t, who = t[m], who[m]
            hit += np.bincount(who, minlength=len(pts))
        return hit

    def inside(self, pts, grp):
        return self.depth(pts, grp) > 0

    def touch(self, t1, t2, tol):
        """Vị trí các cặp tam giác (t1, t2) lấn vào nhau sâu hơn tol. Tam giác nhỏ thì ngưỡng theo cỡ của nó."""
        P = self.P
        idx = np.nonzero(_both(np.minimum(self.hi[t1], self.hi[t2]) - np.maximum(self.lo[t1], self.lo[t2]) > 1e-6))[0]
        t1, t2 = t1[idx], t2[idx]
        tol = np.clip(np.minimum(self.high[t1], self.high[t2]) * 0.5, 1e-6, tol)
        for turn in range(6):                           # 3 cạnh của tam giác này, rồi 3 cạnh của tam giác kia
            k = turn % 3
            x, y = (t1, t2) if turn < 3 else (t2, t1)
            a = P[x, k]
            e = P[x, (k + 1) % 3] - a
            deep = np.maximum(np.maximum(_cross(e, P[y, 0] - a), _cross(e, P[y, 1] - a)), _cross(e, P[y, 2] - a))
            m = deep > tol * np.hypot(e[:, 0], e[:, 1])
            idx, t1, t2, tol = idx[m], t1[m], t2[m], tol[m]
        return idx

    def sample(self, groups, ns):
        """ns điểm rải đều theo diện tích trong mỗi nhóm → mảng len(groups) * ns điểm."""
        order = np.argsort(self.grp, kind='stable')
        g = self.grp[order]
        run = np.cumsum(self.size[order])
        first, last = np.searchsorted(g, groups, 'left'), np.searchsorted(g, groups, 'right')
        low = np.where(first > 0, run[first - 1], 0.0)
        step = (np.arange(ns) + 0.5) / ns
        pos = (low[:, None] + (run[last - 1] - low)[:, None] * step).reshape(-1)
        t = order[np.clip(np.searchsorted(run, pos, 'left'), 0, len(order) - 1)]
        rng = np.random.default_rng(1)
        r1, r2 = np.sqrt(rng.random(len(t))), rng.random(len(t))
        P = self.P
        return P[t, 0] * (1 - r1)[:, None] + P[t, 1] * (r1 * (1 - r2))[:, None] + P[t, 2] * (r1 * r2)[:, None]


def _box_pairs(lo, hi):
    """Cặp nhóm có khung bao đè lên nhau."""
    best = None
    for ax in (0, 1):                                   # quét theo trục ít ứng viên hơn
        order = np.argsort(lo[:, ax], kind='stable')
        last = np.searchsorted(lo[order, ax], hi[order, ax] - 1e-6, 'left')
        count = np.maximum(last - np.arange(len(lo)) - 1, 0)
        if best is None or count.sum() < best[2].sum():
            best = (ax, order, count)
    ax, order, count = best
    lo_y, hi_y = lo[order, 1 - ax], hi[order, 1 - ax]
    out_a, out_b = [], []
    for i, j in _chunks(count, 6_000_000):
        which, k = _ranges(np.arange(i, j) + 1, count[i:j])
        which += i
        m = np.minimum(hi_y[which], hi_y[k]) - np.maximum(lo_y[which], lo_y[k]) > 1e-6
        out_a.append(order[which[m]])
        out_b.append(order[k[m]])
    if not out_a:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate(out_a), np.concatenate(out_b)


def overlap_pairs(grid, lo, hi, tol):
    """Các cặp nhóm thật sự chồng nhau."""
    a, b = _box_pairs(lo, hi)
    if not len(a):
        return a, b
    swap = grid.count[a] > grid.count[b]
    a, b = np.where(swap, b, a), np.where(swap, a, b)   # a = nhóm ít tam giác hơn
    ok = np.zeros(len(a), bool)

    # Lượt 1: tâm của 1 trong 6 tam giác to nhất của a nằm trong b → chồng chắc chắn (đa số cặp xong ở đây)
    order = np.lexsort((-grid.size, grid.grp))
    ng = len(lo)
    first = np.searchsorted(grid.grp[order], np.arange(ng), 'left')
    total = np.searchsorted(grid.grp[order], np.arange(ng), 'right') - first
    for k in range(6):
        rest = np.nonzero(~ok & (total[a] > k))[0]
        for i in range(0, len(rest), CHUNK):
            r = rest[i:i + CHUNK]
            mid = grid.P[order[first[a[r]] + k]]
            ok[r] = grid.inside((mid[:, 0] + mid[:, 1] + mid[:, 2]) / 3.0, b[r])

    # Lượt 2: các cặp còn lại so từng tam giác nằm chung ô
    rest = np.nonzero(~ok)[0]
    for i, j in _chunks(grid.count[a[rest]]):
        pair = rest[i:j]
        which, k = _ranges(grid.first[a[pair]], grid.count[a[pair]])
        t, other = grid.tri[k], b[pair][which]
        m = _both((grid.lo[t] < hi[other]) & (grid.hi[t] > lo[other]))
        which, k, t, other = which[m], k[m], t[m], other[m]
        first2, count2 = grid.find(other * grid.stride + grid.key[k] % grid.stride)
        for x, y in _chunks(count2):
            w2, k2 = _ranges(first2[x:y], count2[x:y])
            who, t1, t2 = pair[which[x:y]][w2], t[x:y][w2], grid.tri[k2]
            m = ~ok[who]
            who, t1, t2 = who[m], t1[m], t2[m]
            ok[who[grid.touch(t1, t2, tol)]] = True
    return a[ok], b[ok]


def self_overlap(grid, groups, verts, tol, limit=120_000):
    """Phần diện tích của từng nhóm đang tự đè lên chính nó. verts: 3 đỉnh mesh của từng tam giác."""
    ng = len(grid.count)
    part = np.zeros(ng)
    want = np.zeros(ng, bool)
    want[groups] = True
    tris = np.nonzero(want[grid.grp])[0]
    if not len(tris):
        return part
    if len(tris) > limit:                               # mesh quá nặng: lấy mẫu rải đều
        tris = tris[np.linspace(0, len(tris) - 1, limit).astype(np.int64)]
    pick = np.zeros(len(grid.P), bool)
    pick[tris] = True
    ent = np.nonzero(pick[grid.tri])[0]
    first, count = grid.find(grid.key[ent])
    bad = np.zeros(ng, bool)
    for i, j in _chunks(count):
        which, k = _ranges(first[i:j], count[i:j])
        t1, t2 = grid.tri[ent[i:j]][which], grid.tri[k]
        m = (t1 != t2) & ~bad[grid.grp[t1]]
        t1, t2 = t1[m], t2[m]
        hit = grid.touch(t1, t2, tol)
        t1, t2 = t1[hit], t2[hit]
        apart = ~(verts[t1][:, :, None] == verts[t2][:, None, :]).any((1, 2))      # 2 mặt kề nhau thì không tính
        bad[grid.grp[t1[apart]]] = True
    bad = np.nonzero(bad)[0]
    if len(bad):                                        # đo phần đè thật: điểm nằm trong từ 2 tam giác trở lên
        ns = int(np.clip(400_000 // len(bad), 200, 2000))
        depth = grid.depth(grid.sample(bad, ns), np.repeat(bad, ns))
        part[bad] = (depth.reshape(-1, ns) > 1).mean(1)
    return part


# =====================================================================
# LỰA MIẾNG GIỮ / DỜI
# =====================================================================
class Plan:
    """Kết quả phân tích mọi object. Mảng theo miếng (đánh số chung cho tất cả object)."""

    def __init__(self):
        self.meshes = []
        self.state = np.empty(0, np.int64)
        self.n = 0

    def islands(self, d):
        return slice(d.first, d.first + d.nisl)

    def faces(self, d, mask):
        """Mặt của mesh d thuộc các miếng được đánh dấu trong mask."""
        return mask[self.islands(d)][d.isl]


def _gather(plan):
    """Gộp dữ liệu từng mesh thành mảng chung theo miếng."""
    keys = ("area", "flip", "lo", "hi", "mid", "block", "obj", "sel", "moved")
    col = {k: [] for k in keys}
    seams = [[], [], []]
    first = nblock = 0
    for oi, d in enumerate(plan.meshes):
        d.first = first
        n, isl = d.nisl, d.isl
        isl_c = isl[d.face]
        col["area"].append(np.bincount(isl, np.abs(d.area), n))
        mirror = -1.0 if d.ob.matrix_world.determinant() < 0 else 1.0
        col["flip"].append(np.bincount(isl, d.area, n) * mirror < 0)
        order = np.argsort(isl_c, kind='stable')
        begin = np.searchsorted(isl_c[order], np.arange(n))
        uv = d.uv[order].astype(np.float64)
        col["lo"].append(np.minimum.reduceat(uv, begin))
        col["hi"].append(np.maximum.reduceat(uv, begin))
        count = np.bincount(isl_c, minlength=n)
        span = float((d.co.max(0) - d.co.min(0)).max()) or 1.0
        pos = d.co[d.cv]
        col["mid"].append(np.stack([np.bincount(isl_c, pos[:, k], n) / count / span for k in range(3)], 1))
        col["block"].append(d.block + nblock)
        col["obj"].append(np.full(n, oi))
        col["sel"].append(np.bincount(isl, d.sel, n) > 0)
        col["moved"].append(np.bincount(isl, valid_shift(d) != 0, n) > 0)
        for k in range(2):
            seams[k].append(d.seams[k] + first)
        seams[2].append(d.seams[2])
        first += n
        nblock += d.nblock
    plan.n, plan.nblock = first, nblock
    for k in keys:
        setattr(plan, k, np.concatenate(col[k]))
    plan.seams = [np.concatenate(s) for s in seams]


def analyze(meshes, scope='TILE', tie=0.02, px=0.25, keep_selected=False, check=True):
    """Phân tích và chọn miếng giữ / dời. Không sửa gì trong mesh."""
    plan = Plan()
    plan.meshes = meshes
    for d in meshes:
        find_islands(d)
    _gather(plan)
    tol = max(px, 0.02) / 4096.0
    plan.scope, plan.tol = scope, tol
    n = plan.n
    plan.state = np.full(n, _NONE)
    plan.partial = np.zeros(n, bool)
    plan.selfover = np.zeros(n, bool)
    plan.pairs = 0

    P = np.concatenate([d.uv[d.tri] for d in meshes]).astype(np.float64)
    owner = np.concatenate([d.isl[d.tface] + d.first for d in meshes])
    nv = np.cumsum([0] + [len(d.co) for d in meshes])
    verts = np.concatenate([d.cv[d.tri].astype(np.int64) + nv[i] for i, d in enumerate(meshes)])
    lo, hi = _bounds(P)
    if scope == 'TILE':
        use = _both(lo < 1.0 - tol) & _both(hi > tol)
    else:
        use = ~plan.moved[owner]                        # miếng addon đã dời ra ngoài thì không xét lại
    cr, rim = _size(P)
    use &= np.abs(cr) > rim * 2e-7
    if not use.all():
        P, owner, verts, cr = P[use], owner[use], verts[use], cr[use]
    if not len(P):
        return plan
    back = cr < 0
    if back.any():
        P[back] = P[back][:, (0, 2, 1)]

    # Miếng trùng khít nhau (cùng tập điểm UV) gom thành 1 lớp, chỉ 1 miếng đại diện phải so hình
    inside = np.zeros(n, bool)
    inside[owner] = True
    sig = np.zeros((n, 2), np.uint64)
    for d in meshes:
        isl_c = d.isl[d.face]
        order = np.argsort(isl_c, kind='stable')
        begin = np.searchsorted(isl_c[order], np.arange(d.nisl))
        q = np.round(d.uv.astype(np.float64) * 2 ** 20).astype(np.int64)
        sig[plan.islands(d), 0] = np.add.reduceat(_mix(q)[order], begin)
        sig[plan.islands(d), 1] = np.bincount(isl_c, minlength=d.nisl).astype(np.uint64)
    live = np.nonzero(inside)[0]
    _, rep, cls_live = np.unique(sig[live], axis=0, return_index=True, return_inverse=True)
    rep, cls_live = live[rep], cls_live.reshape(-1)
    nc = len(rep)
    cls = np.full(n, -1)
    cls[live] = cls_live
    plan.cls = cls
    plan.state[live] = _KEEP

    is_rep = np.zeros(n, bool)
    is_rep[rep] = True
    m = is_rep[owner]
    if not m.all():
        P, owner, verts = P[m], owner[m], verts[m]
    grid = _Grid(P, cls[owner], nc)
    a, b = overlap_pairs(grid, plan.lo[rep], plan.hi[rep], tol)
    plan.pairs = len(a)
    members = np.bincount(cls_live, minlength=nc)
    if len(a) or (members > 1).any():
        _choose(plan, cls_live, live, nc, a, b, rep, tie, keep_selected)
    plan.link = (a, b)
    if check:
        _check_partial(plan, grid, a, b, nc)
        kept = np.zeros(nc, bool)
        kept[cls[plan.state == _KEEP]] = True
        part = self_overlap(grid, np.nonzero(kept)[0], verts, tol)
        plan.selfover = (plan.state == _KEEP) & (part[cls] > SELF_PART)
    return plan


def _neighbors(nc, a, b):
    src, dst = np.concatenate((a, b)), np.concatenate((b, a))
    order = np.argsort(src, kind='stable')
    ends = np.searchsorted(src[order], np.arange(nc + 1))
    dst = dst[order].tolist()
    return [dst[ends[i]:ends[i + 1]] for i in range(nc)]


def _choose(plan, cls_live, live, nc, a, b, rep, tie, keep_selected):
    """Chọn tập miếng giữ lại: to trước; to bằng nhau thì theo khối (xem quy tắc ở đầu file)."""
    area = plan.area.copy()
    if keep_selected:
        area[plan.sel] += float(area.sum()) * 1000.0 + 1.0     # miếng đang chọn thắng mọi miếng khác
    size = np.zeros(nc)
    np.maximum.at(size, cls_live, area[live])
    near = 1.0 + max(tie, 1e-6)
    nbr = _neighbors(nc, a, b)
    bigger, ties = np.zeros(nc, np.int64), np.zeros(nc, np.int64)
    for x, y in ((a, b), (b, a)):
        big = size[y] > size[x] * near
        bigger += np.bincount(x[big], minlength=nc)
        ties += np.bincount(x[~big & (size[y] * near >= size[x])], minlength=nc)
    bigger, ties, size = bigger.tolist(), ties.tolist(), size.tolist()
    order = np.argsort(cls_live, kind='stable')
    ends = np.searchsorted(cls_live[order], np.arange(nc + 1))
    ids = live[order].tolist()
    members = [ids[ends[i]:ends[i + 1]] for i in range(nc)]

    blk, real = plan.block.tolist(), plan.area.tolist()
    nb = plan.nblock
    total = np.maximum(np.bincount(plan.block[live], plan.area[live], nb), 1e-30).tolist()
    flipped = np.bincount(plan.block[live], plan.area[live] * plan.flip[live], nb) / total
    flipped = np.round(flipped, 2).tolist()
    count = np.maximum(np.bincount(plan.block, minlength=nb), 1)
    where = np.stack([np.bincount(plan.block, plan.mid[:, k], nb) / count for k in range(3)], 1)
    where = [tuple(r) for r in np.round(where, 3).tolist()]
    side = [tuple(r) for r in np.round(plan.mid, 3).tolist()]
    flip, obj, sel = plan.flip.tolist(), plan.obj.tolist(), plan.sel.tolist()
    adj = defaultdict(list)
    for i, j, w in zip(*(s.tolist() for s in plan.seams)):
        adj[i].append((j, w))
        adj[j].append((i, w))

    cls = plan.cls.tolist()
    state = {}                                          # miếng → giữ / dời
    score = [0.0] * nb                                  # diện tích đã giữ - đã dời của từng khối
    st = [_UNDECIDED] * nc
    pending = [False] * nc                              # lớp chắc chắn được giữ nhưng chưa chọn miếng nào trong lớp
    ready = deque(c for c in range(nc) if not bigger[c] and not ties[c])

    def mark(i, what):
        state[i] = what
        score[blk[i]] += real[i] if what == _KEEP else -real[i]

    def drop(c):
        st[c] = _MOVE
        for i in members[c]:
            mark(i, _MOVE)
        for k in nbr[c]:
            if st[k] == _UNDECIDED:
                if size[c] > size[k] * near:
                    bigger[k] -= 1
                elif size[c] * near >= size[k]:
                    ties[k] -= 1
                if not bigger[k] and not ties[k]:
                    ready.append(k)

    def hold(c):
        st[c] = _KEEP
        if len(members[c]) == 1:
            mark(members[c][0], _KEEP)
        else:
            pending[c] = True
        for k in nbr[c]:
            if st[k] == _UNDECIDED:
                drop(k)

    def settle():
        while ready:
            c = ready.popleft()
            if st[c] == _UNDECIDED:
                hold(c)

    def rank(i):
        k = blk[i]
        near_by = whole = 0.0
        for j, w in adj.get(i, ()):
            whole += w
            s = state.get(j)
            near_by += w if s == _KEEP else -w if s == _MOVE else 0.0
        return (sel[i] if keep_selected else 0, round(score[k] / total[k], 3), -flipped[k], -obj[i], where[k], -k,
                round(near_by / whole, 3) if whole else 0.0, -flip[i], side[i], -i)

    def decide(c, queue):
        cand = [c]
        if st[c] == _UNDECIDED:
            cand += [k for k in nbr[c] if st[k] == _UNDECIDED and not bigger[k] and size[k] * near >= size[c]]
        best = max((i for k in cand for i in members[k]), key=rank)
        win = cls[best]
        if st[win] == _UNDECIDED:
            hold(win)
        if pending[win]:
            pending[win] = False
            for i in members[win]:
                mark(i, _KEEP if i == best else _MOVE)
        settle()
        for j, _w in adj.get(best, ()):                 # đi tiếp sang miếng kề để cả mảng cùng phía được giữ
            if cls[j] >= 0:
                queue.append(cls[j])

    settle()
    queue = deque()
    for c in sorted(range(nc), key=lambda k: (-size[k], k)):
        queue.append(c)
        while queue:
            k = queue.popleft()
            if pending[k] or (st[k] == _UNDECIDED and not bigger[k]):
                decide(k, queue)
    for i, s in state.items():
        plan.state[i] = s
    plan.nbr = nbr


def _check_partial(plan, grid, a, b, nc):
    """Miếng dời có phần không được miếng giữ lại che: bake xong phần đó sẽ trống."""
    kept = np.zeros(nc, bool)
    kept[plan.cls[plan.state == _KEEP]] = True
    src, dst = np.concatenate((a, b)), np.concatenate((b, a))
    m = ~kept[src] & kept[dst]
    src, dst = src[m], dst[m]
    if not len(src):
        return
    groups = np.unique(src)
    ns = 200
    pts = grid.sample(groups, ns)
    covered = np.zeros(len(pts), bool)
    if plan.scope == 'TILE':                            # phần nằm ngoài ô 0-1 vốn không bake
        covered |= ((pts < 0) | (pts > 1)).any(1)
    slot = np.full(nc, -1)
    slot[groups] = np.arange(len(groups))
    for i, j in _chunks(np.full(len(src), ns), CHUNK):
        ids = (slot[src[i:j], None] * ns + np.arange(ns)).reshape(-1)
        todo = ~covered[ids]
        hit = grid.inside(pts[ids[todo]], np.repeat(dst[i:j], ns)[todo])
        covered[ids[todo][hit]] = True
    loose = 1.0 - covered.reshape(-1, ns).mean(1)
    part = np.zeros(nc, bool)
    part[groups] = loose > PARTIAL
    plan.partial = (plan.state == _MOVE) & (plan.cls >= 0) & part[plan.cls]


# =====================================================================
# TÍNH Ô ĐÍCH
# =====================================================================
DIRECTIONS = {'U+': (0, 1), 'U-': (0, -1), 'V+': (1, 1), 'V-': (1, -1)}


def _clear_tiles(lo, hi, sign, tiles, low=0.0, high=1.0):
    """Số ô tối thiểu để khoảng [lo, hi] ra hẳn ngoài [low, high], cộng thêm (tiles - 1)."""
    if sign > 0:
        return np.maximum(np.ceil(high - lo - EPS), 1).astype(np.int64) + tiles - 1
    return -np.maximum(np.ceil(hi - low - EPS), 1).astype(np.int64) - tiles + 1


def plan_shift(plan, direction='U+', tiles=1, spread=False):
    """Số ô (U, V) mà từng miếng phải dời."""
    ax, sign = DIRECTIONS[direction]
    shift = np.zeros((plan.n, 2), np.int64)
    moving = np.nonzero(plan.state == _MOVE)[0]
    plan.layers = 0
    if not len(moving):
        return shift
    low, high = 0.0, 1.0
    if plan.scope == 'ALL':
        low, high = min(0.0, math.floor(plan.lo[:, ax].min() + EPS)), max(1.0, math.ceil(plan.hi[:, ax].max() - EPS))
    lo, hi = plan.lo[moving], plan.hi[moving]
    if not spread:
        shift[moving, ax] = _clear_tiles(lo[:, ax], hi[:, ax], sign, tiles, low, high)
        plan.layers = 1
        return shift
    layer = _layers(plan, moving)
    plan.layers = int(layer.max()) + 1
    # mỗi tầng 1 ô (hoặc 1 cụm ô nếu có miếng vắt qua nhiều ô), bỏ qua ô đang có miếng khác nằm
    box_lo, box_hi = np.floor(lo.min(0) + EPS), np.ceil(hi.max(0) - EPS)
    step = np.maximum(box_hi - box_lo, 1).astype(np.int64)
    base = int(_clear_tiles(box_lo[ax], box_hi[ax], sign, tiles, low, high))
    still = plan.state != _MOVE
    s_lo, s_hi = plan.lo[still], plan.hi[still]
    slots, i = [], 0
    while len(slots) < plan.layers:
        off = np.zeros(2, np.int64)
        off[ax] = base + sign * step[ax] * (i % PER_ROW)
        off[1 - ax] = step[1 - ax] * (i // PER_ROW)
        i += 1
        if not (np.minimum(s_hi, box_hi + off) - np.maximum(s_lo, box_lo + off) > EPS).all(1).any():
            slots.append(off)
    shift[moving] = np.array(slots)[layer]
    return shift


def _layers(plan, moving):
    """Xếp miếng dời thành tầng sao cho trong 1 tầng không ai chồng ai, miếng cùng khối ở cùng tầng khi có thể."""
    cls, nbr, blk = plan.cls.tolist(), plan.nbr, plan.block
    used = [0] * len(nbr)                               # mỗi bit = 1 tầng đã có miếng của lớp này
    out = np.zeros(plan.n, np.int64)

    def taken(c):
        mask = used[c]
        for k in nbr[c]:
            mask |= used[k]
        return mask

    def lowest(mask):
        return ((mask + 1) & ~mask).bit_length() - 1

    order = moving[np.lexsort((-plan.area[moving], blk[moving]))]
    cuts = np.nonzero(np.diff(blk[order]))[0] + 1
    for group in np.split(order, cuts):
        group = group.tolist()
        mask = 0
        for i in group:
            mask |= taken(cls[i])
        mine = [lowest(mask)]
        for i in group:
            mask = taken(cls[i])
            best = next((x for x in mine if not mask >> x & 1), None)
            if best is None:
                best = lowest(mask)
                mine.append(best)
            used[cls[i]] |= 1 << best
            out[i] = best
    return out[moving]


# =====================================================================
# GHI UV + NHỚ SỐ Ô ĐÃ DỜI
# =====================================================================
def _pack(shift):
    return ((shift[:, 0] + 8192) * 16384 + shift[:, 1] + 8192).astype(np.intc)


def _unpack(code):
    code = code.astype(np.int64)
    return np.stack((code // 16384 - 8192, code % 16384 - 8192), 1)


def valid_shift(d):
    """Mã số ô đã dời của từng mặt, 0 nếu không có hoặc đã cũ (user đã tự đưa miếng đó về / unwrap lại)."""
    if not d.code.any():
        return d.code
    s = _unpack(d.code)
    count = d.total[:, None]
    mid = np.add.reduceat(d.uv.astype(np.float64), d.start) / count
    away = ((s > 0) & (mid > 1.0)) | ((s < 0) & (mid < 0.0)) | (s == 0)
    return np.where((d.code != 0) & away.all(1) & (s != 0).any(1), d.code, 0)


def write_mesh(d, uv, faces, code):
    """Ghi UV mới của các mặt faces và mã số ô đã dời (cả mesh)."""
    me, name = d.me, attr_name(d.layer)
    if me.is_editmode:
        bm = bmesh.from_edit_mesh(me)
        flag = bm.faces.layers.int.get(name)
        if flag is None and code.any():
            flag = bm.faces.layers.int.new(name)
        layer = bm.loops.layers.uv.get(d.layer)
        bm.faces.ensure_lookup_table()
        bfaces = bm.faces
        start = d.start.tolist()
        values = uv.tolist()
        for f in np.nonzero(faces)[0].tolist():
            c = start[f]
            for loop in bfaces[f].loops:
                loop[layer].uv = values[c]
                c += 1
        if flag is not None:
            for f in np.nonzero(code != d.code)[0].tolist():
                bfaces[f][flag] = int(code[f])
            if not code.any():
                bm.faces.layers.int.remove(flag)
        bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
        return
    attr = me.attributes.get(name)
    if code.any():
        if attr is None:
            me.attributes.new(name, 'INT', 'FACE')
        me.attributes[name].data.foreach_set("value", code.astype(np.intc))
    elif attr is not None:
        me.attributes.remove(attr)
    # ghi qua attributes: trên 4.5, uv_layers[].uv ghi thẳng vào vùng nhớ đang dùng chung với bước undo → Ctrl+Z không trả về
    me.attributes[d.layer].data.foreach_set("vector", uv.astype(np.float32).ravel())
    me.update()


def apply_shift(plan, shift):
    """Dời các miếng. Trả về số object đã sửa."""
    done = 0
    for d in plan.meshes:
        s = shift[plan.islands(d)][d.isl]
        faces = (s != 0).any(1)
        if not faces.any():
            continue
        uv = (d.uv.astype(np.float64) + s[d.face]).astype(np.float32)
        old = valid_shift(d)
        total = s + np.where(old[:, None] != 0, _unpack(old), 0)
        code = np.where(faces, np.where((total != 0).any(1), _pack(total), 0), d.code).astype(np.intc)
        write_mesh(d, uv, faces, code)
        done += 1
    return done


def restore_mesh(d, only=None):
    """Đưa các miếng đã dời về chỗ cũ. only: chỉ các mặt này. Trả về mặt đã đưa về."""
    valid = valid_shift(d)
    faces = valid != 0
    if only is not None:
        faces &= only
    stale = (d.code != 0) & (valid == 0)
    if not faces.any() and not stale.any():
        return faces
    s = np.where(faces[:, None], _unpack(valid), 0)
    uv = (d.uv.astype(np.float64) - s[d.face]).astype(np.float32)
    _weld_back(d, uv, faces, valid)
    write_mesh(d, uv, faces, np.where(faces | stale, 0, d.code).astype(np.intc))
    return faces


def _weld_back(d, uv, faces, code):
    """Cộng rồi trừ số nguyên làm float32 lệch 1 bit → góc vốn trùng UV với miếng nằm yên phải được trả về trùng từng bit,
    nếu không UV Editor sẽ thấy đường giữa bị rời ra."""
    tag = np.where(faces, code, 0)[d.face]
    nv = len(d.co)
    low, high = np.full(nv, np.iinfo(np.int64).max), np.full(nv, -1)
    np.minimum.at(low, d.cv, tag)
    np.maximum.at(high, d.cv, tag)
    near = np.nonzero((low != high)[d.cv])[0]
    if not len(near):
        return
    far = int(np.abs(_unpack(code[faces])).max()) + 1
    eps = 1.3e-7 * far
    near = near[np.argsort(tag[near] != 0, kind='stable')]
    spots = defaultdict(list)
    for c, v, t, p in zip(near.tolist(), d.cv[near].tolist(), (tag[near] != 0).tolist(), uv[near].tolist()):
        if t:
            same = next((q for q in spots[v] if abs(q[0] - p[0]) <= eps and abs(q[1] - p[1]) <= eps), None)
            if same:
                uv[c] = same
                continue
        spots[v].append(p)


# =====================================================================
# CHỌN MIẾNG TRONG EDIT MODE
# =====================================================================
def select_faces(context, picks):
    """Vào Edit Mode và chọn đúng các mặt. picks: [(object, mask mặt)]."""
    if context.mode == 'EDIT_MESH':
        bpy.ops.object.mode_set(mode='OBJECT')
    for ob, mask in picks:
        me = ob.data
        mask = mask & ~_attr(me, ".hide_poly", 'FACE', len(me.polygons), bool)
        start = np.empty(len(me.polygons), np.intc)
        me.polygons.foreach_get("loop_start", start)
        corner = np.repeat(mask, np.diff(np.append(start, len(me.loops))))
        for name, count, coll in ((".corner_vert", len(me.vertices), me.vertices), (".corner_edge", len(me.edges), me.edges)):
            on = np.zeros(count, bool)
            on[_attr(me, name, 'CORNER', len(me.loops), np.intc)[corner]] = True
            coll.foreach_set("select", on)
        me.polygons.foreach_set("select", mask)
        layer = me.uv_layers.active
        if bpy.app.version >= (5, 0, 0):
            flags = ((".uv_select_vert", 'CORNER', corner), (".uv_select_edge", 'CORNER', corner), (".uv_select_face", 'FACE', mask))
        else:
            flags = ((".vs." + layer.name, 'CORNER', corner), (".es." + layer.name, 'CORNER', corner)) if layer else ()
        for name, domain, value in flags:
            if me.attributes.get(name) is None:
                me.attributes.new(name, 'BOOLEAN', domain)
            me.attributes[name].data.foreach_set("value", value)
        me.update()
    context.tool_settings.mesh_select_mode = (False, False, True)
    if context.view_layer.objects.active not in [ob for ob, _m in picks]:
        context.view_layer.objects.active = picks[0][0]
    bpy.ops.object.mode_set(mode='EDIT')


# =====================================================================
# OPERATOR
# =====================================================================
def _targets(context):
    """Object mesh đang xử lý (active đứng đầu), số object dùng chung mesh với object khác trong vùng chọn."""
    if context.mode == 'EDIT_MESH':
        obs = list(context.objects_in_mode_unique_data)
    else:
        obs = list(context.selected_objects)
    active = context.view_layer.objects.active
    obs = sorted((ob for ob in obs if ob.type == 'MESH' and ob.data.is_editable), key=lambda ob: (ob is not active, ob.name))
    unique, shared = {}, 0
    for ob in obs:
        if ob.data in unique:
            shared += 1
        else:
            unique[ob.data] = ob
    return list(unique.values()), shared


def _uses_uv_selection(context):
    return bool(context.mode == 'EDIT_MESH' and context.area and context.area.type == 'IMAGE_EDITOR'
                and not context.tool_settings.use_uv_select_sync)


def _read_all(context):
    obs, shared = _targets(context)
    uv_sel = _uses_uv_selection(context)
    meshes = [d for d in (read_mesh(ob, uv_sel) for ob in obs) if d is not None]
    return meshes, shared, len(obs) - len(meshes)


def _modifier_names(meshes):
    """Object có Mirror / Array còn bật mà chưa dời UV bản sao."""
    out = []
    for d in meshes:
        for m in d.ob.modifiers:
            if m.type in {'MIRROR', 'ARRAY'} and m.show_render and not getattr(m, "offset_u", 1) and not getattr(m, "offset_v", 1):
                out.append(d.ob.name)
                break
    return out


def _summary(plan, shared, no_uv, moved):
    """(dòng chính, [cảnh báo])"""
    move, keep = plan.state == _MOVE, plan.state == _KEEP
    n = int(move.sum())
    warns = []
    if not n:
        text = "Không có UV chồng nhau" + (" trong ô 0-1" if plan.scope == 'TILE' else "")
    else:
        hurt = np.bincount(plan.block[move], minlength=plan.nblock) > 0
        both = hurt & (np.bincount(plan.block[keep], minlength=plan.nblock) > 0)
        text = f"{'Đã dời' if moved else 'Sẽ dời'} {n} miếng, giữ {int(keep.sum())} miếng · {int((hurt & ~both).sum())} khối dời trọn"
        if both.any():
            text += f", {int(both.sum())} khối tách đôi"
        if moved and plan.layers > 1:
            text += f" · {plan.layers} tầng"
    if plan.partial.any():
        warns.append(f"{int(plan.partial.sum())} miếng dời thò ra ngoài miếng giữ: phần thò ra không có texture")
    if plan.selfover.any():
        warns.append(f"{int(plan.selfover.sum())} miếng tự đè lên chính nó: phải cắt seam mới tách được")
    if shared:
        warns.append(f"{shared} object dùng chung mesh (Alt+D): UV luôn trùng, cần Make Single User")
    if no_uv:
        warns.append(f"Bỏ qua {no_uv} object không có UV / không có mặt")
    names = _modifier_names(plan.meshes)
    if names:
        more = f" +{len(names) - 1}" if len(names) > 1 else ""
        warns.append(f"{names[0]}{more}: Mirror / Array chưa Apply, bản sao vẫn chồng UV (đặt Offset U = 1 trong modifier)")
    return text, warns


def _store(context, text, warns):
    s = context.scene.uv_overlap_bake
    s.result, s.warnings = text, "\n".join(warns)


_SCOPES = (
    ('TILE', "Ô 0-1", "Chỉ xét phần chồng nhau trong ô 0-1 (ô được bake). Miếng nằm ngoài để yên"),
    ('ALL', "Mọi ô (UDIM)", "Xét chồng nhau ở mọi ô. Miếng dời đi sang ô trống đầu tiên sau các ô đang dùng"),
)
_DIRS = (
    ('U+', "U +", "Dời sang phải"), ('U-', "U −", "Dời sang trái"),
    ('V+', "V +", "Dời lên trên"), ('V-', "V −", "Dời xuống dưới"),
)


class _PickProps:
    """Tuỳ chọn lựa miếng, dùng chung cho Xem trước, Dời và panel."""
    scope: EnumProperty(name="Phạm vi", items=_SCOPES, default='TILE')
    tie: FloatProperty(
        name="Coi là bằng nhau", default=2.0, min=0.0, max=50.0, subtype='PERCENTAGE', precision=1,
        description="2 miếng chênh diện tích không quá mức này thì lựa theo khối thay vì theo miếng nào to hơn. "
                    "Tăng lên để các miếng cùng khối ít bị tách hơn")
    px: FloatProperty(
        name="Bỏ qua lấn dưới (px ở 4K)", default=0.25, min=0.02, max=16.0, precision=2,
        description="2 miếng chỉ lấn mép vào nhau ít hơn mức này thì không tính là chồng")
    keep_selected: BoolProperty(
        name="Giữ miếng đang chọn", default=False,
        description="Edit Mode: miếng đang chọn luôn được giữ lại, miếng chồng với nó bị dời dù to hơn")


class _ShiftProps:
    direction: EnumProperty(name="Hướng", items=_DIRS, default='U+')
    tiles: IntProperty(name="Số ô", default=1, min=1, max=100, description="Dời mấy ô UV (số nguyên để texture lặp vẫn khớp)")


_PICK = ("scope", "tie", "px", "keep_selected")
_SHIFT = ("direction", "tiles")


class _Base:
    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'}

    def _analyze(self, context):
        meshes, shared, no_uv = _read_all(context)
        if not meshes:
            self.report({'WARNING'}, "Chọn object mesh có UV trước")
            return None, 0, 0
        plan = analyze(meshes, self.scope, self.tie / 100.0, self.px, self.keep_selected and context.mode == 'EDIT_MESH')
        return plan, shared, no_uv

    def _tell(self, context, text, warns):
        _store(context, text, warns)
        self.report({'WARNING'} if warns else {'INFO'}, " | ".join([text] + warns))


class UV_OT_overlap_bake_preview(_Base, _PickProps, Operator):
    bl_idname = "uv.overlap_bake_preview"
    bl_label = "Xem trước miếng UV sẽ dời"
    bl_description = "Vào Edit Mode và chọn sẵn các miếng UV sẽ bị dời (chưa dời gì cả)"
    bl_options = {'REGISTER', 'UNDO'}

    pick: EnumProperty(name="Chọn", items=(
        ('MOVE', "Miếng sẽ dời", ""),
        ('KEEP', "Miếng được giữ", "Các miếng được giữ lại trong số các miếng đang chồng nhau"),
        ('PARTIAL', "Miếng thò ra ngoài", "Miếng sẽ dời nhưng có phần không được miếng giữ lại che"),
        ('SELF', "Miếng tự đè", "Miếng tự đè lên chính nó"),
    ), default='MOVE')

    def execute(self, context):
        plan, shared, no_uv = self._analyze(context)
        if plan is None:
            return {'CANCELLED'}
        mask = plan.state == _MOVE
        if self.pick == 'PARTIAL':
            mask = plan.partial
        elif self.pick == 'SELF':
            mask = plan.selfover
        elif self.pick == 'KEEP' and mask.any():
            busy = np.zeros(int(plan.cls.max()) + 1, bool)
            busy[plan.cls[mask]] = True
            for k in np.nonzero(busy)[0].tolist():
                busy[plan.nbr[k]] = True
            mask = (plan.state == _KEEP) & (plan.cls >= 0) & busy[plan.cls]
        text, warns = _summary(plan, shared, no_uv, False)
        self._tell(context, text, warns)
        context.scene.uv_overlap_bake.can_pick = True
        if mask.any():
            select_faces(context, [(d.ob, plan.faces(d, mask)) for d in plan.meshes])
        return {'FINISHED'}


class UV_OT_overlap_bake_move(_Base, _PickProps, _ShiftProps, Operator):
    bl_idname = "uv.overlap_bake_move"
    bl_label = "Dời UV chồng"
    bl_description = ("Giữ lại 1 miếng ở mỗi chỗ chồng (ưu tiên miếng to, miếng cùng khối đi cùng nhau), "
                      "dời các miếng còn lại đúng số nguyên ô UV. F9 để chỉnh")
    bl_options = {'REGISTER', 'UNDO'}

    spread: BoolProperty(
        name="Tách tầng", default=False,
        description="Miếng đã dời cũng không chồng lên nhau ở chỗ mới: mỗi tầng sang 1 ô riêng. "
                    "Tắt = dồn hết vào 1 ô (đủ dùng để bake)")

    def execute(self, context):
        plan, shared, no_uv = self._analyze(context)
        if plan is None:
            return {'CANCELLED'}
        apply_shift(plan, plan_shift(plan, self.direction, self.tiles, self.spread))
        text, warns = _summary(plan, shared, no_uv, True)
        self._tell(context, text, warns)
        context.scene.uv_overlap_bake.can_pick = False
        return {'FINISHED'}


class UV_OT_overlap_bake_move_selected(_Base, _ShiftProps, Operator):
    bl_idname = "uv.overlap_bake_move_selected"
    bl_label = "Dời miếng đang chọn"
    bl_description = "Dời các miếng UV có mặt đang chọn (tự lấy cả miếng), dùng khi muốn tự lựa sau khi Xem trước"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        meshes, _shared, _no_uv = _read_all(context)
        meshes = [d for d in meshes if d.sel.any()]
        if not meshes:
            self.report({'WARNING'}, "Chưa chọn miếng UV nào")
            return {'CANCELLED'}
        plan = Plan()
        plan.meshes = meshes
        for d in meshes:
            find_islands(d)
        _gather(plan)
        ax, sign = DIRECTIONS[self.direction]
        shift = np.zeros((plan.n, 2), np.int64)
        lo, hi = plan.lo[:, ax], plan.hi[:, ax]
        home = ((plan.lo < 1.0 - EPS) & (plan.hi > EPS)).all(1)
        shift[:, ax] = np.where(home, _clear_tiles(lo, hi, sign, self.tiles), sign * self.tiles)
        shift[~plan.sel] = 0
        apply_shift(plan, shift)
        self._tell(context, f"Đã dời {int(plan.sel.sum())} miếng đang chọn", [])
        context.scene.uv_overlap_bake.can_pick = False
        return {'FINISHED'}


class UV_OT_overlap_bake_restore(_Base, Operator):
    bl_idname = "uv.overlap_bake_restore"
    bl_label = "Trả UV về chỗ cũ"
    bl_description = "Đưa các miếng đã dời về đúng chỗ cũ (dùng được cả sau khi lưu file và mở lại). Miếng bạn đã tự đưa về hoặc unwrap lại thì để yên"
    bl_options = {'REGISTER', 'UNDO'}

    only_selected: BoolProperty(name="Chỉ miếng đang chọn", default=False, description="Edit Mode: chỉ trả về các mặt đang chọn")

    def execute(self, context):
        meshes, _shared, _no_uv = _read_all(context)
        done = objects = 0
        for d in meshes:
            if not d.code.any():
                continue
            only = None
            find_islands(d)
            if self.only_selected and context.mode == 'EDIT_MESH':
                only = (np.bincount(d.isl, d.sel, d.nisl) > 0)[d.isl]
            faces = restore_mesh(d, only)
            if faces.any():
                done += len(np.unique(d.isl[faces]))
                objects += 1
        if not done:
            self.report({'INFO'}, "Không có miếng nào đã dời để trả về")
            return {'CANCELLED'}
        self._tell(context, f"Đã trả {done} miếng ({objects} object) về chỗ cũ", [])
        context.scene.uv_overlap_bake.can_pick = False
        return {'FINISHED'}


# =====================================================================
# UI
# =====================================================================
class UVOVERLAP_PG_settings(_PickProps, _ShiftProps, PropertyGroup):
    spread: BoolProperty(name="Tách tầng (mỗi tầng 1 ô)", default=False,
                         description="Miếng đã dời cũng không chồng lên nhau ở chỗ mới. Tắt = dồn hết vào 1 ô (đủ dùng để bake)")
    show_opts: BoolProperty(name="Tuỳ chọn", default=False)
    result: StringProperty()
    warnings: StringProperty()
    can_pick: BoolProperty()


def _fill(op, s, names):
    for k in names:
        setattr(op, k, getattr(s, k))
    return op


def draw_uv_overlap_bake_ui(layout, context):
    """Vẽ UI (panel riêng + bảng N_Addons). Chỉ dùng layout."""
    s = getattr(context.scene, "uv_overlap_bake", None)
    if s is None:
        layout.label(text="Addon chưa đăng ký đủ.", icon='ERROR')
        return
    edit = context.mode == 'EDIT_MESH'
    col = layout.column(align=True)
    row = col.row(align=True)
    row.prop(s, "direction", expand=True)
    col.prop(s, "tiles")
    col.prop(s, "spread")

    col = layout.column(align=True)
    row = col.row(align=True)
    row.scale_y = 1.4
    _fill(row.operator("uv.overlap_bake_preview", text="Xem trước", icon='RESTRICT_SELECT_OFF'), s, _PICK).pick = 'MOVE'
    op = _fill(row.operator("uv.overlap_bake_move", text="Dời UV chồng", icon='UV_ISLANDSEL'), s, _PICK + _SHIFT)
    op.spread = s.spread
    if edit:
        _fill(col.operator("uv.overlap_bake_move_selected", icon='FORWARD'), s, _SHIFT)
    col.operator("uv.overlap_bake_restore", text="Trả về chỗ cũ", icon='LOOP_BACK').only_selected = False

    col = layout.column(align=True)
    row = col.row()
    row.alignment = 'LEFT'
    row.prop(s, "show_opts", icon='TRIA_DOWN' if s.show_opts else 'TRIA_RIGHT', emboss=False)
    if s.show_opts:
        col.row(align=True).prop(s, "scope", expand=True)
        col.prop(s, "tie")
        col.prop(s, "px")
        row = col.row()
        row.enabled = edit
        row.prop(s, "keep_selected")

    if s.result:
        box = layout.box().column(align=True)
        box.scale_y = 0.85
        scale = context.preferences.system.ui_scale
        width = max(20, int(context.region.width / scale / 7.5) - 4) if context.region else 34     # số chữ vừa 1 dòng
        for text in _wrap(s.result, width):
            box.label(text=text)
        for line in s.warnings.split("\n") if s.warnings else ():
            pick = 'PARTIAL' if "thò ra" in line else 'SELF' if "tự đè" in line else None
            for i, text in enumerate(_wrap(line, width - 7)):
                row = box.row(align=True)
                row.label(text=text, icon='BLANK1' if i else 'ERROR')
                if pick and not i and s.can_pick:
                    _fill(row.operator("uv.overlap_bake_preview", text="", icon='RESTRICT_SELECT_OFF', emboss=False), s, _PICK).pick = pick


def _wrap(text, width):
    lines, cur = [], ""
    for word in text.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    return lines + [cur]


class UVOVERLAP_PT_panel(Panel):
    bl_idname = "UVOVERLAP_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Edit'
    bl_label = "UV Overlap Bake"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        draw_uv_overlap_bake_ui(self.layout, context)


class UVOVERLAP_PT_panel_uv(Panel):
    bl_idname = "UVOVERLAP_PT_panel_uv"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Edit'
    bl_label = "UV Overlap Bake"

    @classmethod
    def poll(cls, context):
        return context.mode in {'OBJECT', 'EDIT_MESH'}

    def draw(self, context):
        draw_uv_overlap_bake_ui(self.layout, context)


classes = (
    UVOVERLAP_PG_settings,
    UV_OT_overlap_bake_preview,
    UV_OT_overlap_bake_move,
    UV_OT_overlap_bake_move_selected,
    UV_OT_overlap_bake_restore,
    UVOVERLAP_PT_panel,
    UVOVERLAP_PT_panel_uv,
)


def register():
    for c in classes:
        if not getattr(c, "is_registered", False):
            bpy.utils.register_class(c)
    bpy.types.Scene.uv_overlap_bake = PointerProperty(type=UVOVERLAP_PG_settings)


def unregister():
    if hasattr(bpy.types.Scene, "uv_overlap_bake"):
        del bpy.types.Scene.uv_overlap_bake
    for c in reversed(classes):
        if getattr(c, "is_registered", False):
            bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
