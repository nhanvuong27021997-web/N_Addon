"""Hình học 2D dùng chung: khớp hình, chuỗi cạnh, khung bao nghiêng, và bộ giải "giãn UV" (ARAP) viết bằng numpy."""

import math

import numpy as np

from .core import bounds_by, cross, face_area3, labels, shell_sum, to_map


# =====================================================================
# PHÉP BIẾN ĐỔI
# =====================================================================
def rotation(angle):
    """Ma trận xoay ngược chiều kim đồng hồ; bội số của 90° cho ra đúng 0 / 1 / -1."""
    quarter = angle / (math.pi / 2)
    if abs(quarter - round(quarter)) < 1e-9:
        c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(round(quarter)) % 4]
    else:
        c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s), (s, c)), np.float64)


def spin(p, angle, pivot):
    """Xoay từng điểm p[i] quanh pivot (chung hoặc riêng từng điểm), angle 1 số hoặc mảng."""
    q = p - pivot
    if np.ndim(angle) == 0:
        return q @ rotation(angle).T + pivot
    quarter = angle / (math.pi / 2)
    near = np.abs(quarter - np.round(quarter)) < 1e-9
    k = np.round(quarter).astype(np.int64) % 4
    c = np.where(near, np.array((1.0, 0.0, -1.0, 0.0))[k], np.cos(angle))
    s = np.where(near, np.array((0.0, 1.0, 0.0, -1.0))[k], np.sin(angle))
    return np.stack((c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]), 1) + pivot


def fit(src, dst, weight=None, scale=True):
    """Phép dời + xoay (+ phóng) đưa src khớp dst nhất. Trả về (z, t): dst ≈ z * src + t, số phức."""
    w = np.ones(len(src)) if weight is None else weight
    total = w.sum()
    if total <= 0:
        return 1 + 0j, 0j
    a, b = src[:, 0] + 1j * src[:, 1], dst[:, 0] + 1j * dst[:, 1]
    ca, cb = (w * a).sum() / total, (w * b).sum() / total
    num, den = (w * np.conj(a - ca) * (b - cb)).sum(), (w * np.abs(a - ca) ** 2).sum()
    if den < 1e-30 or abs(num) < 1e-30:
        return 1 + 0j, cb - ca
    z = num / den if scale else num / abs(num)
    return z, cb - z * ca


def apply_fit(p, z, t):
    q = z * (p[:, 0] + 1j * p[:, 1]) + t
    return np.stack((q.real, q.imag), 1)


def straight_angle(vectors, weight=None):
    """Góc phải xoay thêm (trong ±45°) để các đoạn nằm ngang / dọc nhất có thể."""
    size = np.hypot(vectors[:, 0], vectors[:, 1])
    w = size if weight is None else weight
    a = np.arctan2(vectors[:, 1], vectors[:, 0]) * 4.0
    s, c = float((w * np.sin(a)).sum()), float((w * np.cos(a)).sum())
    if math.hypot(s, c) < 1e-12 * max(float(w.sum()), 1e-12):
        return 0.0
    return -math.atan2(s, c) / 4.0


def straight_angles(lab, vectors, n, limit=0.2):
    """Như straight_angle cho từng nhóm. Nhóm không có hướng rõ ràng (viền tròn) trả về nan."""
    size = np.hypot(vectors[:, 0], vectors[:, 1])
    a = np.arctan2(vectors[:, 1], vectors[:, 0]) * 4.0
    s, c, w = np.bincount(lab, size * np.sin(a), n), np.bincount(lab, size * np.cos(a), n), np.bincount(lab, size, n)
    ok = np.hypot(s, c) > np.maximum(w * limit, 1e-12)
    return np.where(ok, -np.arctan2(s, c) / 4.0, np.nan)


def hull(p):
    """Bao lồi (ngược chiều kim đồng hồ)."""
    p = np.unique(np.round(p, 12), axis=0)
    if len(p) < 3:
        return p
    if len(p) > 4000:                                   # chỉ giữ điểm ngoài cùng theo 64 hướng
        a = np.linspace(0, math.tau, 2048, endpoint=False)
        p = p[np.unique((p @ np.stack((np.cos(a), np.sin(a)))).argmax(0))]
        p = np.unique(p, axis=0)
    pts = p.tolist()

    def half(seq):
        out = []
        for q in seq:
            while len(out) > 1 and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(q)
        return out[:-1]
    return np.array(half(pts) + half(pts[::-1]))


def tight_rect(p):
    """Khung chữ nhật nhỏ nhất ôm các điểm: (góc của cạnh dài trong [-90°, 90°), dài, rộng)."""
    h = hull(p)
    if len(h) < 2:
        return 0.0, 0.0, 0.0
    e = np.roll(h, -1, 0) - h
    e = e[np.hypot(e[:, 0], e[:, 1]) > 1e-14]
    if not len(e):
        return 0.0, 0.0, 0.0
    a = np.arctan2(e[:, 1], e[:, 0])
    c, s = np.cos(a), np.sin(a)
    x = h[:, :1] * c + h[:, 1:] * s
    y = -h[:, :1] * s + h[:, 1:] * c
    w, t = np.ptp(x, axis=0), np.ptp(y, axis=0)
    area = w * t
    # nhiều cạnh cho khung gần bằng nhau: lấy cạnh ít phải xoay nhất cho ổn định
    turn = np.abs((a + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    best = np.nonzero(area <= area.min() * (1 + 1e-6) + 1e-18)[0]
    k = best[turn[best].argmin()]
    ang, long, short = a[k], w[k], t[k]
    if short > long:
        ang, long, short = ang + math.pi / 2, short, long
    return (ang + math.pi / 2) % math.pi - math.pi / 2, float(long), float(short)


# =====================================================================
# CHUỖI CẠNH UV
# =====================================================================
def rims(d, faces):
    """Cạnh viền của 1 nhóm mặt trên UV (mask theo góc mặt): bên kia không nối liền hoặc không thuộc nhóm."""
    inner = np.zeros(d.n, bool)
    a, b = d.pairs
    ok = d.joined & faces[d.face[a]] & faces[d.face[b]]
    inner[a[ok]] = inner[b[ok]] = True
    return faces[d.face] & ~inner


# =====================================================================
# GIÃN UV (As-Rigid-As-Possible)
# =====================================================================
def flat_triangles(d, tris):
    """Trải từng tam giác 3D ra phẳng, giữ nguyên hình: mảng (n, 3, 2)."""
    q = d.co[d.cv[d.tri[tris]]]
    e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    l1 = np.linalg.norm(e1, axis=1)
    x = np.einsum('ij,ij->i', e1, e2) / np.maximum(l1, 1e-30)
    y = np.linalg.norm(np.cross(e1, e2), axis=1) / np.maximum(l1, 1e-30)
    out = np.zeros((len(tris), 3, 2))
    out[:, 1, 0] = l1
    out[:, 2, 0], out[:, 2, 1] = x, y
    return out


def gradients(d, tris):
    """Đạo hàm map theo mặt phẳng 3D của từng tam giác, đã nhân sẵn diện tích (tam giác dẹp không làm nổ số).
    Trả về (mảng (n, 2, 2): hàng = U / V của map, cột = 2 trục của mặt phẳng; diện tích)."""
    flat = flat_triangles(d, tris)
    p = to_map(d)[d.tri[tris]]
    f1, f2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    x1, x2, y2 = flat[:, 1, 0], flat[:, 2, 0], flat[:, 2, 1]
    out = np.empty((len(tris), 2, 2))
    out[:, :, 0] = f1 * (y2 * 0.5)[:, None]
    out[:, :, 1] = (f2 * x1[:, None] - f1 * x2[:, None]) * 0.5
    return out, x1 * y2 * 0.5


def shell_size(d, pos):
    """1 đơn vị 3D dài bao nhiêu trên map, theo từng shell; âm = shell đang soi gương."""
    q = pos[d.pt[d.tri]]
    part = cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * 0.5
    ok = d.shell[d.tface] >= 0
    lab, part = d.shell[d.tface[ok]], part[ok]
    flat, real = np.bincount(lab, np.abs(part), d.ns), shell_sum(d, face_area3(d))
    return np.sqrt(np.where(flat > 1e-14, flat, real) / np.maximum(real, 1e-30)) * np.where(np.bincount(lab, part, d.ns) < 0, -1.0, 1.0)


def cot_edges(flat, tp):
    """3 cạnh của từng tam giác: (điểm đầu, điểm cuối, trọng số cotang, vector cạnh trên hình trải phẳng), nối đuôi nhau theo góc đối diện."""
    ii, jj, ww, rest = [], [], [], []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        u, v = flat[:, i] - flat[:, k], flat[:, j] - flat[:, k]
        w = 0.5 * np.einsum('ij,ij->i', u, v) / np.maximum(np.abs(cross(u, v)), 1e-18)
        ii.append(tp[:, i])
        jj.append(tp[:, j])
        ww.append(np.clip(w, 1e-3, 1e3))
        rest.append(flat[:, j] - flat[:, i])
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(ww), np.concatenate(rest)


class Laplace:
    """Ma trận Laplace của lưới tam giác n điểm, cạnh (i, j) nặng w; giá trị mỗi điểm là số thực hoặc số phức."""

    def __init__(self, n, i, j, w):
        # cạnh chung của 2 tam giác gộp làm 1, xếp theo hàng
        key, back = np.unique(np.minimum(i, j) * n + np.maximum(i, j), return_inverse=True)
        weight = np.bincount(back.reshape(-1), w)
        lo, hi = np.divmod(key, n)
        row, col, val = np.concatenate((lo, hi)), np.concatenate((hi, lo)), np.concatenate((weight, weight))
        order = np.argsort(row, kind='stable')
        self.col, self.val = col[order], val[order]
        self.starts = np.searchsorted(row[order], np.arange(n))     # điểm nào cũng có ít nhất 1 cạnh
        self.diag = np.maximum(np.add.reduceat(self.val, self.starts), 1e-12)

    def __call__(self, v):
        return self.diag * v - np.add.reduceat(self.val * v[self.col], self.starts)

    def solve(self, x, b, live, rounds, tol, least=1e-12):
        """Gradient liên hợp cho L(x) = b, chỉ trên các điểm live (sửa thẳng x). live: mask, hoặc hàm chiếu vector lên phần được phép đổi.
        Dừng khi sai số còn tol lần lúc đầu, hoặc dưới least. Trả về sai số lúc đầu."""
        keep = live if callable(live) else lambda v: np.where(live, v, 0.0)
        res = keep(b - self(x))
        z = res / self.diag
        p = z.copy()
        rz = np.vdot(res, z).real
        begin = float(np.abs(res).max())
        stop = max(begin * tol, least)
        if begin <= stop:
            return begin
        for _k in range(rounds):
            ap = keep(self(p))
            den = np.vdot(p, ap).real
            if den <= 1e-30:
                break
            alpha = rz / den
            x += alpha * p
            res -= alpha * ap
            if float(np.abs(res).max()) < stop:
                break
            z = res / self.diag
            rz, old = np.vdot(res, z).real, rz
            p = z + rz / old * p
        return begin


def relax(d, pos, free, iterations=20, size=None, harmonic=False):
    """Giãn UV cho giống hình 3D nhất. pos: tọa độ map của từng điểm UV (d.np, 2); free: điểm được phép dời.

    size: cỡ đích của từng mặt (xem shell_size), mặc định theo shell hiện tại.
    harmonic: bỏ vị trí cũ của điểm free, trải lại từ các điểm đứng yên trước khi giãn.
    Trả về pos mới (điểm không free giữ nguyên tuyệt đối).
    """
    tris = np.nonzero(d.shell[d.tface] >= 0)[0]
    tp = d.pt[d.tri[tris]]
    use = free[tp].any(axis=1)                          # tam giác nằm yên hoàn toàn thì không ảnh hưởng gì
    tris, tp = tris[use], tp[use]
    if not len(tris):
        return pos
    flat = flat_triangles(d, tris)
    size = shell_size(d, pos)[d.shell[d.tface[tris]]] if size is None else size[d.tface[tris]]
    flat *= np.abs(size)[:, None, None]
    flat[:, :, 1] *= np.sign(size)[:, None]

    nt = len(tris)
    i, j, w, rest = cot_edges(flat, tp)
    rest = as_complex(rest)                               # từ đây mỗi điểm là 1 số phức u + iv
    owner = np.tile(np.arange(nt), 3)

    used, inv = np.unique(np.concatenate((i, j)), return_inverse=True)
    inv = inv.reshape(-1)
    i, j = inv[:len(i)], inv[len(i):]
    n = len(used)
    move = free[used]
    x = as_complex(pos[used])
    home = x.copy()
    group = labels(n, i, j)                             # mỗi nhóm rời nhau: nhóm không có điểm đứng yên thì phải giữ tâm
    held = np.zeros(n, bool)
    held[group[~move]] = True
    loose = ~held[group]

    net = Laplace(n, i, j, w)

    if harmonic:
        net.solve(x, np.zeros_like(x), move & held[group], 600, 1e-5)
    for _step in range(iterations):
        # góc xoay tốt nhất của từng tam giác (dạng đóng trong 2D, không bao giờ lật)
        t = w * np.conj(rest) * (x[j] - x[i])
        t = np.bincount(owner, t.real, nt) + 1j * np.bincount(owner, t.imag, nt)
        r = np.abs(t)
        want = np.where(r > 1e-30, t / np.maximum(r, 1e-30), 1.0)[owner] * rest * w
        b = (np.bincount(j, want.real, n) - np.bincount(i, want.real, n)) + 1j * (np.bincount(j, want.imag, n) - np.bincount(i, want.imag, n))
        before = x.copy()
        net.solve(x, b, move, 40, 1e-2)
        if float(np.abs(x - before).max()) < 2e-6:
            break
    x, home = as_plane(x), as_plane(home)
    if loose.any():                                     # shell thả tự do: đưa về đúng chỗ và hướng cũ
        g, count = np.unique(group[loose], return_inverse=True)
        count = count.reshape(-1)
        ids = np.nonzero(loose)[0]
        order = np.argsort(count, kind='stable')
        for part in np.split(ids[order], np.cumsum(np.bincount(count))[:-1]):
            z, t = fit(x[part], home[part], net.diag[part], scale=False)
            x[part] = apply_fit(x[part], z, t)
    out = pos.copy()
    out[used[move]] = x[move]
    return out


def as_complex(p):
    return np.ascontiguousarray(p, np.float64).view(np.complex128)[:, 0].copy()


def as_plane(z):
    return z.view(np.float64).reshape(-1, 2)


def point_pos(d, p=None):
    """Tọa độ map của từng điểm UV (lấy 1 góc đại diện)."""
    p = to_map(d) if p is None else p
    out = np.zeros((d.np, 2))
    out[d.pt] = p
    return out


def shell_bounds(d, p=None):
    """Khung bao từng shell (lo, hi)."""
    p = d.uv if p is None else p
    ok = d.cshell >= 0
    return bounds_by(d.cshell[ok], p[ok], d.ns)
