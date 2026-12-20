"""Phát hiện shell UV chồng nhau (thuật toán lấy từ uv_overlap_bake.py của bộ N_Addons, đã kiểm chứng ở đó)."""

import math

import numpy as np

CHUNK = 1_500_000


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


# =====================================================================
# GỌI TỪ OPERATOR
# =====================================================================
def ccw(P):
    """Đưa tam giác về ngược chiều kim đồng hồ, bỏ tam giác dẹp. Trả về (P, mask tam giác được giữ)."""
    area = _cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    keep = np.abs(area) > 1e-14
    P = P[keep]
    back = area[keep] < 0
    P[back] = P[back][:, ::-1]
    return P, keep


def gather(shots, pick=None):
    """Tam giác UV của mọi shell (pick[i]: mask shell của object i). Trả về (P, nhóm, vị trí bắt đầu của từng object, tổng số nhóm)."""
    P, grp, off, base = [], [], [], 0
    for k, d in enumerate(shots):
        off.append(base)
        sh = d.shell[d.tface]
        ok = sh >= 0
        if pick is not None:
            ok &= np.append(pick[k], False)[sh]
        q, keep = ccw(d.uv[d.tri[ok]])
        P.append(q)
        grp.append(sh[ok][keep] + base)
        base += d.ns
    return np.concatenate(P), np.concatenate(grp), off, base


def shell_overlaps(shots, pick=None, px=0.25):
    """Các cặp shell chồng nhau sâu hơn px pixel: (a, b, off, tổng số shell); số thứ tự shell tính chung mọi object."""
    P, grp, off, total = gather(shots, pick)
    none = np.empty(0, np.int64)
    if not len(P):
        return none, none, off, total
    lo, hi = np.full((total, 2), np.inf), np.full((total, 2), -np.inf)
    tlo, thi = _bounds(P)
    for k in (0, 1):
        np.minimum.at(lo[:, k], grp, tlo[:, k])
        np.maximum.at(hi[:, k], grp, thi[:, k])
    used = np.nonzero(np.isfinite(lo[:, 0]))[0]
    remap = np.zeros(total, np.int64)
    remap[used] = np.arange(len(used))
    tol = px / max(float(max(d.map.max() for d in shots)), 1.0)
    a, b = overlap_pairs(_Grid(P, remap[grp], len(used)), lo[used], hi[used], tol)
    return used[a], used[b], off, total


def folded_faces(P, grp, pts, faces, total, tol):
    """Các mặt đè lên mặt khác của cùng shell. pts: 3 điểm UV của từng tam giác (kề nhau thì không tính)."""
    P, keep = ccw(P)
    grp, pts, faces = grp[keep], pts[keep], faces[keep]
    if not len(P):
        return np.empty(0, np.int64)
    grid = _Grid(P, grp, total)
    first, count = grid.find(grid.key)
    out = []
    for i, j in _chunks(count):
        which, k = _ranges(first[i:j], count[i:j])
        t1, t2 = grid.tri[i:j][which], grid.tri[k]
        m = t1 < t2
        t1, t2 = t1[m], t2[m]
        hit = grid.touch(t1, t2, tol)
        t1, t2 = t1[hit], t2[hit]
        apart = ~(pts[t1][:, :, None] == pts[t2][:, None, :]).any((1, 2)) & (faces[t1] != faces[t2])
        out += [faces[t1[apart]], faces[t2[apart]]]
    return np.unique(np.concatenate(out)) if out else np.empty(0, np.int64)
