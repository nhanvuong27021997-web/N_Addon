"""Quadrify: nắn miếng UV gồm các mặt tứ giác thành lưới vuông vắn.

Cách làm: mỗi dãy cạnh song song (edge ring) có 1 chiều dài chung đo từ hình 3D, rồi trải lần lượt từ mặt mẫu sang các mặt kề.
Vì cả dãy dùng chung 1 số đo nên lưới luôn khít. Chỗ không thể khít (ống kín chưa có seam, cực 3 / 5 cạnh) thì cắt ra và đánh seam,
phần đè lên nhau được tách thành miếng riêng nằm cạnh. Tam giác / n-gon xen giữa được giãn theo phần lưới.
"""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty

from . import core, geom
from .core import Base
from .ops_unwrap import chosen_faces
from .overlap import _box_pairs, _ranges

DIR = np.array(((1, 0), (0, 1), (-1, 0), (0, -1)), np.float64)
QUARTER = math.pi / 2


class Arcs:
    """Đường đi từ mặt sang mặt kề, xếp theo mặt xuất phát."""

    def __init__(self, d, use):
        a, b, same = d.pairs[0][use], d.pairs[1][use], d.same_dir[use]
        x, y = np.concatenate((a, b)), np.concatenate((b, a))
        order = np.argsort(d.face[x], kind='stable')
        self.x, self.y, self.same = x[order], y[order], np.concatenate((same, same))[order]
        self.first = np.searchsorted(d.face[self.x], np.arange(d.nf + 1))


def ring_lengths(d, quad, link):
    """Chiều dài chung của từng dãy cạnh, trả về theo góc mặt."""
    s = d.start[quad]
    a, b = d.pairs[0][link], d.pairs[1][link]
    ring = core.labels(d.n, np.concatenate((s, s + 1, a)), np.concatenate((s + 2, s + 3, b)))
    c = np.nonzero(quad[d.face])[0]
    w = 1.0 / np.bincount(d.ce[c], minlength=d.ne)[d.ce[c]]         # cạnh giữa 2 mặt chỉ tính 1 lần
    total, count = np.bincount(ring[c], core.edge_len3(d)[c] * w, d.n), np.bincount(ring[c], w, d.n)
    return np.maximum(total / np.maximum(count, 1e-30), 1e-12)[ring]


def spread(d, arcs, allowed, seeds, L, P, way, level):
    """Trải các mặt trong allowed, bắt đầu từ seeds. Ghi vào P (vị trí góc), way (hướng cạnh 0..3), level (lượt trải)."""
    turn = np.ones(d.nf, np.int64)                      # -1: mặt có chiều ngược (normal lật)

    def put(f, corner, pos, go):
        """Đặt mặt f sao cho cạnh đi từ corner bắt đầu ở pos theo hướng go."""
        base = d.start[f]
        k = corner - base
        t = turn[f]
        p = pos
        for i in range(4):
            c = base + (k + i) % 4
            g = (go + t * i) % 4
            P[c], way[c] = p, g
            p = p + DIR[g] * L[c][:, None]
    level[seeds] = 0
    put(seeds, d.start[seeds], np.zeros((len(seeds), 2)), np.zeros(len(seeds), np.int64))
    front, step = seeds, 0
    while len(front):
        step += 1
        _w, k = _ranges(arcs.first[front], arcs.first[front + 1] - arcs.first[front])
        g = d.face[arcs.y[k]]
        m = allowed[g] & (level[g] < 0)
        k, g = k[m], g[m]
        if not len(k):
            break
        x, y, same = arcs.x[k], arcs.y[k], arcs.same[k]
        pos = np.where(same[:, None], P[x], P[d.nxt[x]])
        go = np.where(same, way[x], way[x] + 2) % 4
        t = np.where(same, -turn[d.face[x]], turn[d.face[x]])
        mid = pos + 0.5 * (DIR[go] * L[y][:, None] + DIR[(go + t) % 4] * L[d.nxt[y]][:, None])
        # 2 mặt cùng dẫn tới 1 mặt: luôn lấy phía trái / dưới để đường cắt thẳng hàng
        order = np.lexsort((np.round(mid[:, 1], 9), np.round(mid[:, 0], 9), g))
        take = order[np.append(True, g[order][1:] != g[order][:-1])]
        g, y, pos, go = g[take], y[take], pos[take], go[take]
        turn[g] = t[take]
        level[g] = step
        put(g, y, pos, go)
        front = g


def boxes(d, f, P):
    """Khung của các mặt tứ giác f."""
    q = P[d.start[f][:, None] + np.arange(4)]
    return q.min(1), q.max(1)


def torn_pairs(d, link, P, unit):
    """Cặp góc mặt đáng lẽ dính nhau mà vị trí mới lại khác nhau."""
    a = d.pairs[0][link]
    gap = np.maximum(core.top(np.abs(P[a] - P[d.b0[link]])), core.top(np.abs(P[d.nxt[a]] - P[d.b1[link]])))
    return gap > unit * 1e-5


def seeds_of(d, lab, n, faces):
    """Mặt bắt đầu của từng nhóm: mặt active, không có thì mặt gần giữa nhóm nhất trên UV."""
    mid = np.add.reduceat(d.uv, d.start) / d.total[:, None]
    lf = lab[faces]
    center = core.sum_by(lf, mid[faces], n) / np.bincount(lf, minlength=n)[:, None]
    dist = np.abs(mid[faces] - center[lf]).sum(1)
    if d.active >= 0:
        dist[faces == d.active] = -1.0
    order = np.lexsort((faces, np.round(dist, 9), lf))
    return faces[order[np.append(True, lf[order][1:] != lf[order][:-1])]]


def lay_out(d, quad, walls, shape):
    """Trải mọi mặt tứ giác. Trả về (P, nhóm của từng mặt, số nhóm, nhóm bị tách vì đè, mặt bắt đầu từng nhóm)."""
    fa, fb = d.face[d.pairs[0]], d.face[d.pairs[1]]
    ring = d.joined & quad[fa] & quad[fb]
    link = ring & ~walls[d.ce[d.pairs[0]]]
    arcs = Arcs(d, link)
    L = ring_lengths(d, quad, ring)
    P, way, level = np.zeros((d.n, 2)), np.zeros(d.n, np.int64), np.full(d.nf, -1)
    piece, late, starts, count = np.full(d.nf, -1), [], [], 0
    todo, first = quad.copy(), True
    for _round in range(64):
        both = link & todo[fa] & todo[fb]
        faces = np.nonzero(todo)[0]
        lab = np.full(d.nf, -1)
        lab[faces], n = core.compact(core.labels(d.nf, fa[both], fb[both])[faces])
        seeds = seeds_of(d, lab, n, faces)
        level[faces] = -1
        spread(d, arcs, todo, seeds, L, P, way, level)
        c = np.nonzero(todo[d.face])[0]
        if shape != 'AVERAGE' and first:                # đều / theo mặt mẫu: mỗi hướng U, V có 1 số đo chung
            key = lab[d.face[c]] * 2 + way[c] % 2
            if shape == 'EVEN':
                w = 1.0 / np.bincount(d.ce[c], minlength=d.ne)[d.ce[c]]
                size = np.bincount(key, core.edge_len3(d)[c] * w, n * 2) / np.maximum(np.bincount(key, w, n * 2), 1e-30)
            else:
                size = np.zeros(n * 2)
                e = core.edge_len3(d)
                s = d.start[seeds]
                size[0::2], size[1::2] = (e[s] + e[s + 2]) * 0.5, (e[s + 1] + e[s + 3]) * 0.5
            L = L.copy()
            L[c] = np.maximum(size[key], 1e-12)
            level[faces] = -1
            spread(d, arcs, todo, seeds, L, P, way, level)
        unit = float(np.median(L[c]))
        out = evicted(d, faces, lab, n, both, P, level, unit)
        kept = faces[~out]
        piece[kept] = lab[kept] + count
        late += [not first] * n
        starts += seeds.tolist()
        count += n
        first = False
        if not out.any():
            break
        todo = np.zeros(d.nf, bool)
        todo[faces[out]] = True
    return P, piece, count, np.array(late, bool), np.array(starts), L


def evicted(d, faces, lab, n, both, P, level, unit):
    """Mask các mặt phải tách ra vì đè lên mặt đã trải trước."""
    lo, hi = boxes(d, faces, P)
    lf = lab[faces]
    size = hi - lo
    blo, bhi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    for k in (0, 1):
        np.minimum.at(blo[:, k], lf, lo[:, k])
        np.maximum.at(bhi[:, k], lf, hi[:, k])
    filled = np.bincount(lf, size[:, 0] * size[:, 1], n)
    whole = (bhi - blo).prod(1)
    check = np.abs(filled - whole) > whole * 1e-6       # đầy khít khung chữ nhật và không rách thì không thể đè
    torn = torn_pairs(d, both, P, unit)
    check[lab[d.face[d.pairs[0][both][torn]]]] = True
    out = np.zeros(len(faces), bool)
    look = np.nonzero(check[lf])[0]
    if not len(look):
        return out
    # đặt các nhóm cách xa nhau trên trục U để chỉ so trong cùng nhóm
    span = np.where(check, bhi[:, 0] - blo[:, 0] + unit, 0.0)
    move = np.cumsum(span) - span - blo[:, 0]
    lo, hi = lo[look].copy(), hi[look].copy()
    lo[:, 0] += move[lf[look]]
    hi[:, 0] += move[lf[look]]
    thin = np.minimum(hi - lo, unit) * 0.02
    a, b = _box_pairs((lo + thin) / unit, (hi - thin) / unit)
    if not len(a):
        return out
    rank = np.empty(len(look), np.int64)
    rank[np.lexsort((look, level[faces[look]]))] = np.arange(len(look))
    near = {}
    for x, y in zip(a.tolist(), b.tolist()):
        if rank[x] < rank[y]:
            x, y = y, x
        near.setdefault(x, []).append(y)
    gone = set()
    for x in sorted(near, key=lambda i: rank[i]):
        if any(y not in gone for y in near[x]):
            gone.add(x)
    out[look[list(gone)]] = True
    return out


def fit_by(lab, src, dst, w, n):
    """geom.fit cho từng nhóm: (z, tâm src, tâm dst), số phức."""
    a, b = src[:, 0] + 1j * src[:, 1], dst[:, 0] + 1j * dst[:, 1]
    total = np.maximum(np.bincount(lab, w, n), 1e-30)

    def add(v):
        return np.bincount(lab, v.real, n) + 1j * np.bincount(lab, v.imag, n)
    ca, cb = add(w * a) / total, add(w * b) / total
    a, b = a - ca[lab], b - cb[lab]
    den = np.bincount(lab, w * np.abs(a) ** 2, n)
    num = add(w * np.conj(a) * b)
    ok = (den > 1e-30) & (np.abs(num) > 1e-30)
    return np.where(ok, num / np.where(ok, den, 1.0), 1.0 + 0j), ca, cb


def quadrify(d, region, walls=None, shape='AVERAGE', orient='AUTO', density=0.0, seam=True, rest=False):
    """Nắn các mặt trong region. density: texel density đích (pixel / đơn vị), 0 = giữ như cũ.
    Trả về (số miếng, số mặt tứ giác, số mặt khác, số cạnh bị rách)."""
    quad = region & (d.total == 4)
    if not quad.any():
        return 0, 0, int(region.sum()), 0
    walls = np.zeros(d.ne, bool) if walls is None else walls
    P, piece, count, late, starts, L = lay_out(d, quad, walls, shape)
    old = core.to_map(d)
    c = np.nonzero(quad[d.face])[0]
    sh, pc = d.cshell[c], piece[d.face[c]]
    a_old, a_new = np.zeros(d.nf), np.zeros(d.nf)
    a_old[quad] = core.face_uv_area(d, old)[quad]
    a_new[quad] = np.abs(core.face_uv_area(d, P))[quad]
    real = np.where(quad, core.face_area3(d), 0.0)
    pshell = np.full(count, -1)
    pshell[piece[quad]] = d.shell[quad]

    signed = core.shell_sum(d, a_old)
    flip = signed < 0
    P[c, 0] *= np.where(flip[sh], -1.0, 1.0)
    w = np.maximum(a_new, 1e-18)[d.face[c]]
    z, _ca, _cb = fit_by(pc, P[c], old[c], w, count)
    angle = np.angle(z)

    # nhóm chính của mỗi miếng: có mặt active, không thì nhóm to nhất
    size = np.bincount(piece[quad], a_new[quad], count)
    score = np.where(late, -1.0, size)
    if d.active >= 0 and quad[d.active]:
        score[piece[d.active]] = np.inf
    main = np.full(d.ns, -1)
    live = np.nonzero(pshell >= 0)[0]
    order = live[np.lexsort((-live, score[live], pshell[live]))]
    main[pshell[order]] = order
    extra = [p for p in live.tolist() if main[pshell[p]] != p]
    if extra:
        ref = old
        if not late[extra].all():                       # UV cũ méo thì không tin được vị trí giữa các nhóm: giãn thử rồi đo trên đó
            free = np.zeros(d.np, bool)
            free[d.pt[np.isin(d.cshell, pshell[[p for p in extra if not late[p]]])]] = True
            ref = geom.relax(d, geom.point_pos(d), free, 60)[d.pt]
        arrange_extra(d, P, ref, c, pc, pshell, main, extra, late, w)

    # xoay + phóng + đặt cả miếng
    lo, hi = core.bounds_by(sh, P[c], d.ns)
    used = np.nonzero(main >= 0)[0]
    ang = np.zeros(d.ns)
    ang[used] = angle[main[used]]
    if orient != 'KEEP':
        ang = np.round(ang / QUARTER) * QUARTER
    if orient in {'U', 'V'}:
        long_u = np.zeros(d.ns, bool)
        long_u[used] = (hi - lo)[used, 0] >= (hi - lo)[used, 1]
        want_even = long_u if orient == 'U' else ~long_u            # số lần xoay 90° phải chẵn hay lẻ
        k = np.round(ang / QUARTER).astype(np.int64)
        wrong = (k % 2 == 0) != want_even
        base = np.zeros(d.ns)
        base[used] = angle[main[used]]
        ang = np.where(wrong, (k + np.where(base > k * QUARTER, 1, -1)) * QUARTER, ang)
    area_old, area_new, area_real = (core.shell_sum(d, v) for v in (np.abs(a_old), a_new, real))
    good = area_old > np.maximum(area_real, 1e-12) * 1e-9 + 1e-14
    if density > 0:
        scale = np.sqrt(area_real / np.maximum(area_new, 1e-30)) * density / d.map.min(1)
    else:
        ok = good & (main >= 0)
        common = area_old[ok].sum() / area_real[ok].sum() if ok.any() else 0.0
        if not common:                                  # chưa có UV nào dùng được: miếng lớn nhất dài nửa ô
            common = (0.5 / max(float((hi - lo)[used].max()), 1e-12)) ** 2
        scale = np.sqrt(np.where(good, area_old, common * area_real) / np.maximum(area_new, 1e-30))
    Q = np.round(P[c] * 1e10 / unit_of(L, c)) * 1e-10 * unit_of(L, c)          # cùng cột thì cùng đúng 1 số
    Q = geom.spin(Q, ang[sh], np.zeros(2)) * scale[sh, None]
    lo, hi = core.bounds_by(sh, Q, d.ns)
    olo, ohi = core.bounds_by(sh, old[c], d.ns)
    shift = np.zeros((d.ns, 2))
    shift[used] = (olo[used] + ohi[used] - lo[used] - hi[used]) * 0.5
    pin = d.pin[c]
    if pin.any():
        n = np.bincount(sh, pin, d.ns)
        mean = core.sum_by(sh[pin], (old[c] - Q)[pin], d.ns) / np.maximum(n, 1)[:, None]
        shift = np.where(n[:, None] > 0, mean, shift)
    new = old.copy()
    new[c] = Q + shift[sh]

    torn = follow(d, quad, region, walls, old, new, c, sh, w, rest, scale * np.where(flip, -1.0, 1.0))
    d.uv = np.where((d.cshell >= 0)[:, None], core.from_map(d, new), d.uv)
    if seam and torn.any():
        edges = d.seam.copy()
        edges[torn] = True
        core.write_edges(d, edges)
    return len(used), int(quad.sum()), int((region & ~quad).sum()), int(torn.sum())


def unit_of(L, c):
    return float(np.median(L[c]))


def arrange_extra(d, P, ref, c, pc, pshell, main, extra, late, w):
    """Miếng có nhiều nhóm tứ giác rời nhau: xếp các nhóm phụ theo nhóm chính (sửa thẳng P). ref: UV ít méo để đo vị trí tương đối."""
    angle = np.angle(fit_by(pc, P[c], ref[c], w, len(pshell))[0])
    order = np.argsort(pc, kind='stable')
    cut = np.searchsorted(pc[order], np.arange(len(pshell) + 1))
    member = [c[order[cut[p]:cut[p + 1]]] for p in range(len(pshell))]
    weight = np.zeros(d.n)
    weight[c] = w
    by_shell = {}
    for p in extra:
        by_shell.setdefault(int(pshell[p]), []).append(p)
    for s, parts in by_shell.items():
        m = member[main[s]]
        z, t = geom.fit(P[m], ref[m], weight[m])
        spot = {}
        for q, pos in zip(d.pt[m].tolist(), P[m]):
            spot.setdefault(q, pos)
        lo, hi = P[m].min(0), P[m].max(0)
        # nhóm ngăn cách bởi tam giác: nối vào điểm chung với phần đã xếp; nhóm bị tách vì đè: để sang bên cạnh
        for p in sorted(parts, key=lambda q: (late[q], -len(member[q]), q)):
            r = member[p]
            if not late[p]:
                P[r] = geom.spin(P[r], round((angle[p] - angle[main[s]]) / QUARTER) * QUARTER, np.zeros(2))
                pts = d.pt[r].tolist()
                shared = [i for i, q in enumerate(pts) if q in spot]
                if shared:
                    P[r] += np.mean([spot[pts[i]] - P[r[i]] for i in shared], 0)
                else:
                    mid = np.average(ref[r], axis=0, weights=weight[r])
                    v = (complex(*mid) - t) / z
                    P[r] += np.array((v.real, v.imag)) - np.average(P[r], axis=0, weights=weight[r])
            else:
                gap = 0.02 * float((hi - lo).max())
                P[r] += np.array((hi[0] + gap, lo[1])) - P[r].min(0)
            for q, pos in zip(d.pt[r].tolist(), P[r]):
                spot.setdefault(q, pos)
            lo, hi = np.minimum(lo, P[r].min(0)), np.maximum(hi, P[r].max(0))


def follow(d, quad, region, walls, old, new, c, sh, w, rest, size):
    """Đưa các mặt còn lại của miếng đi theo phần lưới (sửa thẳng new). size: cỡ từng miếng. Trả về mask cạnh bị rách."""
    touched = np.zeros(d.ns + 1, bool)
    touched[sh] = True
    other = np.nonzero(~quad[d.face] & touched[d.cshell] & (d.cshell >= 0))[0]
    on = np.zeros(d.np, bool)
    on[d.pt[c]] = True
    if len(other):
        z, ca, cb = fit_by(sh, old[c], new[c], w, d.ns)
        loose = other[~on[d.pt[other]]]                 # điểm riêng của tam giác / n-gon: tạm đi theo cả miếng rồi giãn sau
        loose = loose[region[d.face[loose]] | rest]
        v = z[d.cshell[loose]] * (old[loose, 0] + 1j * old[loose, 1] - ca[d.cshell[loose]]) + cb[d.cshell[loose]]
        new[loose] = np.stack((v.real, v.imag), 1)
        stick = other[on[d.pt[other]]]                  # điểm chung với lưới: lấy theo mặt tứ giác dính cạnh, rồi tới bất kỳ góc nào
        any_of = np.zeros(d.np, np.int64)
        any_of[d.pt[c[::-1]]] = c[::-1]
        new[stick] = new[any_of[d.pt[stick]]]
        a, b = d.pairs
        j = np.nonzero(d.joined)[0]
        for x, y in ((a[j], d.b0[j]), (d.nxt[a[j]], d.b1[j]), (d.b0[j], a[j]), (d.b1[j], d.nxt[a[j]])):
            m = ~quad[d.face[x]] & quad[d.face[y]]
            new[x[m]] = new[y[m]]

    a = d.pairs[0]
    e = d.ce[a]
    span = np.maximum(core.top(np.abs(new[a] - new[d.nxt[a]])), 1e-7) if len(a) else np.empty(0)
    gap = np.maximum(core.top(np.abs(new[a] - new[d.b0])), core.top(np.abs(new[d.nxt[a]] - new[d.b1]))) if len(a) else np.empty(0)
    torn = np.zeros(d.ne, bool)
    torn[e[d.joined & (gap > span * 1e-4)]] = True
    torn |= walls & np.isin(np.arange(d.ne), e[d.joined & region[d.face[a]] & region[d.face[d.pairs[1]]]])
    if len(other):
        # giãn phần không phải tứ giác, lưới đứng yên
        keep = d.uv
        d.uv = core.from_map(d, new)
        scale, cshell, size = d.scale, d.cshell, np.append(size, 1.0)[d.shell]
        core.build_shells(d, wall=torn)
        free = np.zeros(d.np, bool)
        m = ~quad[d.face] & (cshell >= 0) & (region[d.face] | rest)
        free[d.pt[m]] = True
        free[d.pt[~m]] = free[d.pt[d.pin]] = False
        if free.any():
            pos = np.zeros((d.np, 2))
            pos[d.pt] = new
            pos = geom.relax(d, pos, free, 30, size)
            f = free[d.pt]
            new[f] = pos[d.pt[f]]
        d.uv = keep
        core.build_shells(d)
        d.scale, d.cshell = scale, cshell
    return torn


class UVSK_OT_quadrify(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_quadrify"
    bl_label = "Quadrify (nắn thành lưới)"
    bl_description = ("Nắn các mặt tứ giác thành lưới thẳng hàng, tỉ lệ ô theo hình 3D. Chọn 1 phần thì chỉ nắn phần đó. "
                      "Mặt active là mặt bắt đầu")

    shape: EnumProperty(name="Cỡ ô", default='AVERAGE', items=(
        ('AVERAGE', "Theo từng dãy", "Mỗi hàng / cột rộng bằng trung bình của dãy cạnh đó ngoài 3D, ít méo nhất"),
        ('EVEN', "Đều nhau", "Mọi cột rộng bằng nhau, mọi hàng cao bằng nhau"),
        ('ACTIVE', "Theo mặt mẫu", "Mọi ô bằng mặt active")))
    orient: EnumProperty(name="Hướng", default='AUTO', items=(
        ('AUTO', "Trục gần nhất", "Thẳng theo U / V, gần với hướng cũ nhất"),
        ('U', "Nằm ngang", "Cạnh dài của miếng nằm ngang"),
        ('V', "Dựng dọc", "Cạnh dài của miếng dựng đứng"),
        ('KEEP', "Giữ góc cũ", "Vẫn nghiêng như cũ")))
    td: EnumProperty(name="Texel density", default='KEEP', items=(
        ('KEEP', "Giữ như cũ", "Diện tích UV không đổi"), ('TARGET', "Theo TD đích", "Dùng số trong ô Texel Density của bảng")))
    cut: BoolProperty(name="Cắt ở cạnh đang chọn", default=False, description="Kiểu chọn cạnh: cạnh đang chọn là chỗ được phép cắt ra (vd ống kín)")
    seam: BoolProperty(name="Đánh seam chỗ bị cắt", default=True)
    rest: BoolProperty(name="Giãn phần còn lại", default=False, description="Khi chỉ nắn 1 phần của miếng: giãn luôn phần không chọn cho đỡ méo")

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, _count, _ = got
        density = 0.0
        if self.td == 'TARGET':
            from .texel import target_density
            density = target_density(context)
        shells = quads = others = torn = 0
        for d, region in zip(shots, chosen_faces(shots)):
            walls = None
            if self.cut and d.edit and d.mode == 'EDGE':
                walls = np.zeros(d.ne, bool)
                walls[d.ce[d.sel_e]] = True
                region = np.append(d.pick, False)[d.shell]
            if not region.any():
                continue
            n, q, o, t = quadrify(d, region, walls, self.shape, self.orient, density, self.seam, self.rest)
            shells, quads, others, torn = shells + n, quads + q, others + o, torn + t
        if not shells:
            self.report({'WARNING'}, "Không có mặt tứ giác nào trong vùng chọn")
            return {'CANCELLED'}
        text = f"Đã nắn {shells} miếng, {quads} mặt"
        if others:
            text += f" ({others} mặt không phải tứ giác được giãn theo)"
        if torn:
            text += f", phải cắt {torn} cạnh" + (" (đã đánh seam)" if self.seam else "")
        return self.finish(context, shots, text)


classes = (UVSK_OT_quadrify,)
