bl_info = {
    "name": "Cylinder Segments (Đổi số cạnh khối trụ)",
    "author": "N_Addons",
    "version": (1, 1, 2),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > Edit > Cylinder Segments | Chuột phải (Edit Mode) > Cạnh khối trụ",
    "description": "Thêm / bớt số cạnh (segment) của khối trụ, cả khối đã boolean, bevel, bóp dáng (côn, phình, dẹt). "
                   "Giữ đường cạnh nằm trên trục giữa (Y)",
    "category": "Mesh",
}

"""Đổi số cạnh của khối trụ đã dựng xong (kể cả đã boolean / bevel / bóp dáng).

Nguyên lý (làm trong "không gian chuẩn": trục = Z, tâm = gốc, mặt cắt elip đã kéo về tròn):
  1. Nhận trục, tâm, số cạnh hiện tại N và góc pha θ0 (đường cạnh dọc k nằm ở θ0 + k·2π/N).
  2. "Mặt trụ" = các mặt nằm gọn trong 1 múi (giữa 2 đường cạnh dọc cũ), pháp tuyến nằm trong mặt phẳng
     chứa trục, nối liền với các đường cạnh dọc → mặt bên, mặt bevel, nắp quạt/inset. Mặt boolean (thành lỗ,
     đáy rãnh, khối dính) không thuộc nhóm này → giữ nguyên.
  3. Cắt mặt trụ bằng nửa mặt phẳng qua trục tại các góc mới; xoá đường cạnh dọc cũ (không trùng góc mới).
  4. Nắn: mỗi đỉnh mặt trụ giữ chiều cao + "bán kính thật" R của nó, chỉ đổi khoảng cách tới trục để nằm
     đúng mặt lăng trụ M cạnh mới:  r_mới = R·cos(π/M) / cos(θ − giữa múi mới),  R = r·cos(θ − giữa múi cũ) / cos(π/N).
     → giữ nguyên dáng côn / phình / bevel; đường viền lỗ boolean đi theo mặt mới.
Hạn chế: trục phải thẳng, không xoắn (khối uốn cong / xoắn không xử lý được).
"""

import math

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Menu, Operator, Panel, PropertyGroup
from mathutils import Matrix, Vector

TWO_PI = math.tau
EPS_REL = 1e-4             # dung sai khoảng cách (tỉ lệ theo kích thước khối)
ANG_TOL = math.radians(0.15)
NORMAL_TOL = 0.05          # pháp tuyến lệch khỏi mặt phẳng chứa trục (sin góc)
MIN_SCORE = 0.5            # độ tin cậy tối thiểu khi tự nhận số cạnh
LAYER = "_cylseg_region"   # face int layer tạm: 1 = vùng xử lý, 2 = mặt trụ


class CylError(Exception):
    pass


class CylInfo:
    """Kết quả phân tích 1 khối trụ (toạ độ local của mesh)."""

    def __init__(self):
        self.matrix = Matrix.Identity(4)       # local → không gian chuẩn
        self.matrix_inv = Matrix.Identity(4)
        self.n = 0                             # số cạnh hiện tại
        self.theta0 = 0.0                      # góc 1 đường cạnh dọc cũ (không gian chuẩn)
        self.psi = 0.0                         # góc trục đối xứng chính (không gian chuẩn)
        self.ellipse = False
        self.ratio = 1.0                       # tỉ lệ 2 trục elip
        self.axis = Vector((0.0, 0.0, 1.0))
        self.score = 0.0
        self.source = ""
        self.sym_lines = []                    # các trục đối xứng gương thật của khối (góc, [0, π))

    def describe(self):
        ax = self.axis
        names = {0: "X", 1: "Y", 2: "Z"}
        i = max(range(3), key=lambda k: abs(ax[k]))
        axn = names[i] if abs(ax[i]) > 0.999 else "xiên"
        sec = f"elip {self.ratio:.2f}" if self.ellipse else "tròn"
        return f"{self.n} cạnh · trục {axn} · {sec}"


# =====================================================================
# Toán phụ
# =====================================================================
def _kasa(pts):
    """Fit đường tròn (Kasa). pts: (n,2). Trả (cx, cy, r) hoặc None."""
    P = np.asarray(pts, dtype=float)
    if len(P) < 3:
        return None
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    if np.linalg.matrix_rank(A) < 3:
        return None
    b = (P ** 2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    return cx, cy, math.sqrt(r2)


def _rings(P, cx, cy, tol):
    """Gom điểm theo bán kính quanh (cx, cy): nhóm ≥ 3 điểm cùng bán kính (sai ≤ tol) = 1 vòng tròn."""
    r = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
    order = np.argsort(r)
    rs = r[order]
    cuts = np.nonzero(np.diff(rs) > tol)[0] + 1
    return [g for g in np.split(order, cuts) if len(g) >= 3]


def _concentric_fit(pts, size):
    """Tâm chung của các vòng tròn đồng tâm (thành ngoài + thành trong cốc, trục bậc...).
    RANSAC: ứng viên = tâm Kasa, gốc object, tâm đường tròn qua 3 điểm ngẫu nhiên; tâm đúng là tâm có NHIỀU
    điểm nằm thành vòng (≥ 3 điểm cùng bán kính) nhất → cạnh đứng lẻ ở viền rãnh / lỗ / hộp dính bị loại.
    Sau đó bình phương tối thiểu: mỗi vòng 1 bán kính riêng, chung tâm. Trả (cx, cy, r) hoặc None."""
    # khử điểm trùng (2 đầu của cùng 1 cạnh đứng) theo KHOẢNG CÁCH — làm tròn lưới có thể tách đôi
    # 2 điểm chỉ lệch nhau sai số float → điểm bị đếm đôi làm tâm sai cũng "thấy vòng"
    from mathutils.kdtree import KDTree
    Q = np.asarray(pts, dtype=float)
    kd = KDTree(len(Q))
    for i, (x, y) in enumerate(Q):
        kd.insert((x, y, 0.0), i)
    kd.balance()
    taken = np.zeros(len(Q), dtype=bool)
    keep = []
    for i, (x, y) in enumerate(Q):
        if taken[i]:
            continue
        keep.append(i)
        for _co, j, _d in kd.find_range((x, y, 0.0), 1e-6 * size):
            taken[j] = True
    P = Q[keep]
    n = len(P)
    k = _kasa(P)
    if n < 6:
        return k
    cands = [(0.0, 0.0)]
    if k is not None:
        cands.append((k[0], k[1]))
    rng = np.random.default_rng(1234)
    T = np.array([rng.choice(n, 3, replace=False) for _ in range(300)])
    A_, B_, C_ = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    dd = 2 * (A_[:, 0] * (B_[:, 1] - C_[:, 1]) + B_[:, 0] * (C_[:, 1] - A_[:, 1]) + C_[:, 0] * (A_[:, 1] - B_[:, 1]))
    ok = np.abs(dd) > 1e-12 * size * size
    a2, b2, c2 = (A_ ** 2).sum(1), (B_ ** 2).sum(1), (C_ ** 2).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ux = (a2 * (B_[:, 1] - C_[:, 1]) + b2 * (C_[:, 1] - A_[:, 1]) + c2 * (A_[:, 1] - B_[:, 1])) / dd
        uy = (a2 * (C_[:, 0] - B_[:, 0]) + b2 * (A_[:, 0] - C_[:, 0]) + c2 * (B_[:, 0] - A_[:, 0])) / dd
    lim = 10 * size
    for x, y, o in zip(ux, uy, ok):
        if o and abs(x) < lim and abs(y) < lim:
            cands.append((float(x), float(y)))
    # chấm điểm 2 tầng: số điểm nằm ĐÚNG vòng (dung sai chặt) trước, dung sai rộng để phân định
    # (dung sai rộng một mình: tâm lệch nhẹ vẫn gom đủ vòng + "ăn" thêm đỉnh viền rãnh sát vòng → thắng tâm đúng)
    tol_t, tol_l = 1e-5 * size, 2e-4 * size
    best, bc = (-1, -1), cands[0]
    for c in cands:
        sc = (sum(len(g) for g in _rings(P, c[0], c[1], tol_t)),
              sum(len(g) for g in _rings(P, c[0], c[1], tol_l)))
        if sc > best:
            best, bc = sc, c
    if best[1] < 3:
        return k
    cx, cy = bc
    rr = 0.0
    start = tol_t if best[0] >= 6 else tol_l
    for tl in (start, start * 0.1):
        sel = _rings(P, cx, cy, tl)
        if not sel:
            break
        rows = sum(len(g) for g in sel)
        A = np.zeros((rows, 2 + len(sel)))
        b = np.zeros(rows)
        i = 0
        for gi, g in enumerate(sel):
            Q = P[g]
            A[i:i + len(g), 0] = Q[:, 0]
            A[i:i + len(g), 1] = Q[:, 1]
            A[i:i + len(g), 2 + gi] = 1.0
            b[i:i + len(g)] = (Q ** 2).sum(1)
            i += len(g)
        if np.linalg.matrix_rank(A) < A.shape[1]:
            break
        sol = np.linalg.lstsq(A, b, rcond=None)[0]
        cx, cy = float(sol[0] / 2.0), float(sol[1] / 2.0)
        rr = max(math.sqrt(max(c + cx * cx + cy * cy, 0.0)) for c in sol[2:])
    if rr <= 0.0:
        sel = _rings(P, cx, cy, tol_l)
        rr = max(float(np.hypot(P[g[0], 0] - cx, P[g[0], 1] - cy)) for g in sel) if sel else 0.0
    return cx, cy, rr


def _fourier(angles, current=0, weights=None):
    """Tìm số cạnh N và pha: các góc θ0 + k·2π/N cho |Σ e^{iNθ}| lớn nhất.
    Lấy N NHỎ nhất đạt ≥ 75% điểm cao nhất (bội số của N cũng đạt điểm cao)."""
    a = np.asarray(angles, dtype=float)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    if current >= 3:
        Ns = np.array([int(current)])
    else:
        nmax = int(min(1024, max(64, 4 * len(a))))
        Ns = np.arange(3, nmax + 1)
    ph = np.outer(Ns, a)
    cs = (np.cos(ph) * w).sum(1)
    sn = (np.sin(ph) * w).sum(1)
    sc = np.hypot(cs, sn) / max(w.sum(), 1e-30)
    if current >= 3:
        i = 0
    else:
        i = int(np.nonzero(sc >= 0.75 * sc.max())[0][0])
    n = int(Ns[i])
    return n, float(sc[i]), math.atan2(sn[i], cs[i]) / n


def _refine_phase(angles, n, th0, weights=None):
    """Pha Fourier là TRUNG BÌNH nên bị đỉnh chi tiết (viền rãnh / lỗ không nằm trên cạnh dọc) kéo lệch chút ít.
    Lấy nhóm góc NẶNG NHẤT trùng lưới θ0 + k·2π/N rồi khớp pha đúng vào nhóm đó; siết cửa sổ dần
    (0.15° → 0.00015°) để loại cả điểm lạc nằm rất sát cạnh dọc thật. angles: góc TỪNG cạnh (không gom cụm)."""
    d = TWO_PI / n
    if not len(angles):
        return th0
    A = np.asarray(angles, dtype=float)
    W = np.ones(len(A)) if weights is None else np.asarray(weights, dtype=float)
    for tol in (ANG_TOL, ANG_TOL * 0.1, ANG_TOL * 0.01, ANG_TOL * 0.001):
        res = ((A - th0 + d / 2) % d) - d / 2
        o = np.argsort(res)
        r2 = np.concatenate([res[o], res[o] + d])      # nối vòng để cửa sổ đi qua ±d/2
        w2 = np.concatenate([W[o], W[o]])
        cw = np.concatenate([[0.0], np.cumsum(w2)])
        j = np.searchsorted(r2, r2[:len(res)] + tol, side='right')
        tot = cw[j] - cw[:len(res)]
        i = int(np.argmax(tot))
        if tot[i] <= 0:
            break
        seg = slice(i, int(j[i]))
        th0 = th0 + float((r2[seg] * w2[seg]).sum() / w2[seg].sum())
    return th0


def _clusters(items, tol=ANG_TOL):
    """items: [(x, y, r, w)] (toạ độ so với tâm, w = trọng số). Gom theo góc
    → [(góc TB, x, y, r của điểm xa nhất, tổng trọng số)]."""
    arr = sorted((math.atan2(y, x), x, y, r, w) for x, y, r, w in items)
    groups = []
    for it in arr:
        if groups and it[0] - groups[-1][-1][0] <= tol:
            groups[-1].append(it)
        else:
            groups.append([it])
    if len(groups) > 1 and (groups[0][0][0] + TWO_PI) - groups[-1][-1][0] <= tol:
        groups[0] = groups.pop() + groups[0]
    out = []
    for g in groups:
        sx = sum(math.cos(t[0]) for t in g)
        sy = sum(math.sin(t[0]) for t in g)
        rep = max(g, key=lambda t: t[3])
        out.append((math.atan2(sy, sx), rep[1], rep[2], rep[3], sum(t[4] for t in g)))
    return out


def _radial_items(edges, P2, cx, cy, eps):
    """Cạnh nằm trong 1 mặt phẳng chứa trục (= đường cạnh dọc / cạnh nan của nắp quạt).
    Trả [(x, y, r, độ dài cạnh)] của đầu xa trục (so với tâm) và list điểm tuyệt đối của 2 đầu.
    Trọng số = độ dài: cạnh dọc thật của trụ dài, cạnh đứng ngắn ở viền rãnh / lỗ boolean nhẹ ký."""
    items, absolute = [], []
    for e in edges:
        v1, v2 = e.verts
        x1, y1 = P2[v1]
        x2, y2 = P2[v2]
        a1, b1, a2, b2 = x1 - cx, y1 - cy, x2 - cx, y2 - cy
        r1, r2 = math.hypot(a1, b1), math.hypot(a2, b2)
        if r1 <= eps and r2 <= eps:
            continue
        if r1 <= eps or r2 <= eps:
            far = (a2, b2, r2) if r2 > r1 else (a1, b1, r1)
        else:
            if a1 * a2 + b1 * b2 <= 0 or abs(a1 * b2 - b1 * a2) > eps * max(r1, r2):
                continue
            far = (a2, b2, r2) if r2 > r1 else (a1, b1, r1)
        items.append(far + (e.calc_length(),))
        absolute.append((x1, y1))
        absolute.append((x2, y2))
    return items, absolute


# =====================================================================
# Phân tích: trục, tâm, số cạnh, elip
# =====================================================================
def _detect_axis(faces, mode):
    if mode in ('X', 'Y', 'Z'):
        return Vector({'X': (1, 0, 0), 'Y': (0, 1, 0), 'Z': (0, 0, 1)}[mode])
    N = np.array([f.normal[:] for f in faces], dtype=float)
    A = np.array([f.calc_area() for f in faces], dtype=float)
    tot = A.sum()
    if tot <= 1e-20:
        raise CylError("Các mặt đang chọn không có diện tích.")
    C = (N * A[:, None]).T @ N
    _w, V = np.linalg.eigh(C)

    # Trục đúng → giá trị |n·a| dồn vào ít nhóm (0 = mặt bên, 1 = nắp, sinβ = mặt côn...)
    def score(ax):
        t = np.abs(N @ ax)
        bins = np.clip(np.rint(t / 0.005).astype(int), 0, 200)
        h = np.bincount(bins, weights=A, minlength=201)
        return (round(float((h ** 2).sum() / tot ** 2), 6), float((A * t).sum()))

    # Trục đúng: quanh nó có NHIỀU hướng mặt bên chia đều (cùng góc nghiêng |n·a|) → đếm số hướng
    # phân biệt trong mỗi nhóm |n·a| (khối hộp / tấm chỉ có 4 hướng, trụ có N hướng)
    def order(ax):
        at = np.abs(N @ ax)
        ref = np.array([1.0, 0.0, 0.0]) if abs(ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = ref - ax * (ref @ ax)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        az = np.rint(np.degrees(np.arctan2(N @ e2, N @ e1)) / 0.5).astype(int)
        bins = np.rint(at / 0.005).astype(int)
        best = 0.0
        for b in np.unique(bins[at < 0.99]):
            sel = bins == b
            _u, inv = np.unique(az[sel], return_inverse=True)
            if len(_u) < 6:
                continue
            # mỗi hướng mặt tính √diện tích: thân trụ lớn thắng lỗ / trụ con nhỏ cùng số cạnh
            best = max(best, float(np.sqrt(np.bincount(inv, weights=A[sel])).sum()))
        return best

    # Ứng viên: hướng cạnh gãy (cạnh dọc trụ song song TUYỆT ĐỐI với trục, kể cả khi boolean / rãnh
    # lệch một bên làm vector riêng bị nghiêng) + 3 vector riêng
    buckets = {}
    for e in {e for f in faces for e in f.edges}:
        lf = e.link_faces
        if len(lf) == 2 and lf[0].normal.dot(lf[1].normal) > 0.99999:
            continue                                    # cạnh nằm giữa mặt phẳng: không mang thông tin
        d = e.verts[1].co - e.verts[0].co
        ln = d.length
        if ln <= 1e-12:
            continue
        d /= ln
        i = max(range(3), key=lambda k: abs(d[k]))
        if d[i] < 0:
            d = -d
        key = (round(d.x * 2000), round(d.y * 2000), round(d.z * 2000))
        b = buckets.get(key)
        if b is None:
            buckets[key] = [d * ln, ln]
        else:
            b[0] += d * ln
            b[1] += ln
    top = sorted(buckets.values(), key=lambda b: -b[1])[:8]
    cands = [np.array(b[0].normalized()[:]) for b in top] + [V[:, i] for i in range(3)]
    ks = [order(c) for c in cands]
    if max(ks) > 0:
        a = cands[int(np.argmax(ks))]
    else:
        a = max(cands[-3:], key=score)
    # tinh chỉnh bằng các mặt bên thẳng đứng (lăng trụ): pháp tuyến ⟂ trục
    for _ in range(2):
        m = np.abs(N @ a) < 0.05
        if A[m].sum() < 0.2 * tot:
            break
        for _k in range(3):                             # loại mặt hơi nghiêng (méo / chi tiết) rồi tính lại
            Cs = (N[m] * A[m, None]).T @ N[m]
            a2 = np.linalg.eigh(Cs)[1][:, 0]
            res = np.abs(N @ a2)
            keep = m & (res <= max(1e-4, 3.0 * float(np.median(res[m]))))
            if keep.sum() == m.sum() or A[keep].sum() < 0.2 * tot:
                break
            m = keep
        if abs(float(a2 @ a)) < 0.996:
            break
        a = a2 if float(a2 @ a) > 0 else -a2
    a = Vector(a).normalized()
    i = max(range(3), key=lambda k: abs(a[k]))
    if a[i] < 0:
        a = -a
    return a


def _detect_center(edges, P2, a, mode, cursor_local, R3, size):
    if mode == 'ORIGIN':
        return 0.0, 0.0
    if mode == 'CURSOR':
        q = R3 @ Vector(cursor_local)
        return q.x, q.y
    # 1) lăng trụ: cạnh song song trục chiếu xuống thành các góc của đa giác
    par = []
    for e in edges:
        v1, v2 = e.verts
        d = v2.co - v1.co
        L = d.length
        if L > 1e-12 and abs(d.dot(a)) > 0.9995 * L:
            par.append(P2[v1])
            par.append(P2[v2])
    if len(par) >= 6:
        fit = _concentric_fit(par, size)
        if fit is not None and fit[2] > EPS_REL * size:
            return fit[0], fit[1]
    # 2) côn / đĩa: fit mọi đỉnh, rồi tinh chỉnh bằng các cạnh nằm trong mặt phẳng chứa trục
    fit = _kasa(list(P2.values()))
    if fit is None:
        raise CylError("Không tìm được tâm khối trụ. Thử đặt Tâm = Gốc object / 3D Cursor.")
    cx, cy = fit[0], fit[1]
    for tol in (1e-2, 1e-3, EPS_REL):
        _items, pts = _radial_items(edges, P2, cx, cy, tol * size)
        fit = _kasa(pts) if len(pts) >= 6 else None
        if fit is None:
            break
        cx, cy = fit[0], fit[1]
    return cx, cy


def _symmetry_lines(points, th0, n, tol):
    """Trong các đường đối xứng của đa giác cũ (qua đỉnh / giữa cạnh), đường nào là trục đối xứng
    gương THẬT của cả khối (tính cả chi tiết boolean). points: toạ độ không gian chuẩn."""
    from mathutils.kdtree import KDTree
    pts = points
    if len(pts) > 3000:
        step = len(pts) / 3000.0
        pts = [pts[int(i * step)] for i in range(3000)]
    kd = KDTree(len(points))
    for i, p in enumerate(points):
        kd.insert(p, i)
    kd.balance()
    out = []
    half = math.pi / n
    for i in range(n):
        phi = (th0 + i * half) % math.pi
        c, s_ = math.cos(phi), math.sin(phi)
        ok = True
        for p in pts:
            dot = p.x * c + p.y * s_
            q = Vector((2 * dot * c - p.x, 2 * dot * s_ - p.y, p.z))
            if kd.find(q)[2] > tol:
                ok = False
                break
        if ok:
            out.append(phi)
    return out


def analyze(bm, faces, axis_mode='AUTO', center_mode='AUTO', section_mode='AUTO', current=0,
            cursor_local=(0.0, 0.0, 0.0)):
    """Phân tích khối trụ từ danh sách mặt. Không sửa mesh. Lỗi → CylError (thông báo tiếng Việt)."""
    faces = [f for f in faces if f.is_valid and not f.hide]
    if not faces:
        raise CylError("Không có mặt nào để xử lý.")
    verts = list({v for f in faces for v in f.verts})
    edges = list({e for f in faces for e in f.edges})
    if len(verts) < 3:
        raise CylError("Quá ít đỉnh.")

    a = _detect_axis(faces, axis_mode)
    ref = Vector((0.0, 1.0, 0.0)) if abs(a.y) < 0.9 else Vector((0.0, 0.0, 1.0))
    u = (ref - a * ref.dot(a)).normalized()       # trục đối xứng chính: +Y (hoặc +Z nếu trụ dọc Y)
    w = a.cross(u)
    R3 = Matrix((u, w, a))
    P2 = {}
    for v in verts:
        q = R3 @ v.co
        P2[v] = (q.x, q.y)
    xs = [p[0] for p in P2.values()]
    ys = [p[1] for p in P2.values()]
    size = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
    eps = EPS_REL * size

    cx, cy = _detect_center(edges, P2, a, center_mode, cursor_local, R3, size)

    items, _pts = _radial_items(edges, P2, cx, cy, eps)
    clusters = _clusters(items)
    source = "cạnh dọc"
    if len(clusters) < 3:
        items = []
        for v in verts:
            x, y = P2[v][0] - cx, P2[v][1] - cy
            r = math.hypot(x, y)
            if r > eps:
                items.append((x, y, r, 1.0))
        clusters = _clusters(items)
        source = "đỉnh"

    info = CylInfo()
    S = np.eye(2)
    eig = None
    if len(clusters) >= 3:
        angs = [c[0] for c in clusters]
        cw = [c[4] for c in clusters]
        n, sc, th0 = _fourier(angs, current, cw)
        if section_mode == 'AUTO':
            Pts = np.array([[c[1], c[2]] for c in clusters], dtype=float)
            Wc = np.asarray(cw, dtype=float)
            Mc = (Pts * Wc[:, None]).T @ Pts / Wc.sum()
            wv, V = np.linalg.eigh(Mc)
            if wv[0] > 1e-20 and math.sqrt(wv[1] / wv[0]) > 1.01:
                S2 = V @ np.diag(1.0 / np.sqrt(wv)) @ V.T
                S2 /= math.sqrt(abs(np.linalg.det(S2)))
                Q = Pts @ S2.T
                angs2 = [float(x) for x in np.arctan2(Q[:, 1], Q[:, 0])]
                n2, sc2, th2 = _fourier(angs2, current, cw)
                if sc2 > sc + 0.05:
                    n, sc, th0, S, eig, angs = n2, sc2, th2, S2, (wv, V), angs2
        # tinh chỉnh pha trên TỪNG cạnh (cụm gom 0.15° có thể lẫn cạnh đứng ở viền rãnh sát cạnh dọc thật)
        Rx = np.array([[it[0], it[1]] for it in items], dtype=float)
        if eig is not None:
            Rx = Rx @ S.T
        th0 = _refine_phase(np.arctan2(Rx[:, 1], Rx[:, 0]), n, th0, [it[3] for it in items])
    else:
        # dự phòng: hướng pháp tuyến các mặt bên (nằm giữa mỗi múi)
        angs, wts = [], []
        for f in faces:
            q = R3 @ f.normal
            L = math.hypot(q.x, q.y)
            if L > 0.3:
                angs.append(math.atan2(q.y, q.x))
                wts.append(f.calc_area() * L)
        if len(angs) < 3:
            raise CylError("Không nhận ra khối trụ (không thấy cạnh dọc / mặt bên).")
        n, sc, ph = _fourier(angs, current, wts)
        th0 = ph - math.pi / n
        source = "pháp tuyến"

    if sc < MIN_SCORE and current < 3:
        raise CylError(f"Không chắc số cạnh hiện tại (độ tin cậy {sc:.0%}). "
                       "Chọn đúng phần khối trụ, hoặc nhập 'Số cạnh hiện tại' trong F9 / Nâng cao.")

    L2 = Matrix(((S[0, 0], S[0, 1], 0.0), (S[1, 0], S[1, 1], 0.0), (0.0, 0.0, 1.0)))
    lin = L2 @ R3
    M4 = lin.to_4x4()
    M4.translation = L2 @ Vector((-cx, -cy, 0.0))
    info.matrix = M4
    info.matrix_inv = M4.inverted()
    info.n = n
    d = TWO_PI / n
    info.theta0 = th0 % d
    if info.theta0 > d - 1e-9:
        info.theta0 = 0.0
    info.axis = a
    info.score = sc
    info.source = source
    if eig is not None:
        wv, V = eig
        info.ellipse = True
        info.ratio = math.sqrt(wv[1] / wv[0])
        e = V[:, 0] if abs(V[0, 0]) >= abs(V[0, 1]) else V[:, 1]
        if e[0] < 0:
            e = -e
        info.psi = math.atan2(e[1], e[0])
    pts = [M4 @ v.co for v in verts]
    info.sym_lines = _symmetry_lines(pts, info.theta0, n, 2e-4 * size)
    return info


def choose_phase(info, m, mode='AUTO', rotate=0.0):
    """Góc 1 đỉnh của đa giác M cạnh mới (không gian chuẩn).

    AUTO (giữ đường giữa): giữ ĐƯỜNG CẠNH nằm trên trục giữa của object — ưu tiên đỉnh cũ ở ±Y (trục chính),
    rồi ±X (trục vuông góc); không có đỉnh thì giữ giữa-cạnh ở ±Y / ±X. Lưới bị xoay lệch (trục giữa không
    trùng đỉnh / giữa cạnh nào): giữ trục đối xứng gương thật của khối gần +Y, không có thì đỉnh cũ gần +Y."""
    n, th0, psi = info.n, info.theta0, info.psi
    d_old, d_new = TWO_PI / n, TWO_PI / m

    def kind(ang):
        x = (ang - th0) / d_old
        fr = x - math.floor(x)
        if fr < 0.02 or fr > 0.98:
            return 'V'
        if abs(fr - 0.5) < 0.02:
            return 'E'
        return None

    def adist(a1, a2):
        return abs((a1 - a2 + math.pi) % TWO_PI - math.pi)

    if mode == 'KEEP':
        return th0 + rotate
    if mode == 'VERTEX':
        return psi + rotate
    if mode == 'EDGE':
        return psi + d_new / 2 + rotate

    # 1) đường giữa: đỉnh cũ trên ±Y rồi ±X → giữ đỉnh; 2) giữa cạnh trên ±Y / ±X → giữ giữa cạnh
    for want in ('V', 'E'):
        for c in (psi, psi + math.pi, psi + math.pi / 2, psi - math.pi / 2):
            if kind(c) == want:                     # lấy đúng góc đỉnh / giữa cạnh cũ (không lấy góc trục)
                if want == 'V':
                    return th0 + round((c - th0) / d_old) * d_old + rotate
                return th0 + (math.floor((c - th0) / d_old) + 0.5) * d_old + d_new / 2 + rotate
    line = None
    if info.sym_lines:
        line = min(info.sym_lines, key=lambda p: min(adist(p, psi), adist(p + math.pi, psi)))
    if line is None:
        ph = th0 + round((psi - th0) / d_old) * d_old       # đỉnh cũ gần +Y nhất
        return ph + rotate
    # 2 hướng của trục, hướng gần +Y trước
    dirs = sorted((line % TWO_PI, (line + math.pi) % TWO_PI), key=lambda a: adist(a, psi))
    kinds = [kind(a) for a in dirs]
    if m % 2 == 0:
        ph = dirs[0] if 'V' in kinds or kinds == [None, None] else dirs[0] + d_new / 2
    else:
        if kinds[0] == 'V' or kinds[0] is None:
            ph = dirs[0]
        elif kinds[1] == 'V':
            ph = dirs[1]
        else:
            ph = dirs[0] + d_new / 2
    return ph + rotate


# =====================================================================
# Biến đổi mesh
# =====================================================================
def _newell(cos_):
    n = Vector((0.0, 0.0, 0.0))
    k = len(cos_)
    for i in range(k):
        a, b = cos_[i], cos_[(i + 1) % k]
        n.x += (a.y - b.y) * (a.z + b.z)
        n.y += (a.z - b.z) * (a.x + b.x)
        n.z += (a.x - b.x) * (a.y + b.y)
    return n


def _on_line(co, ang, eps):
    c, s = math.cos(ang), math.sin(ang)
    return abs(-s * co.x + c * co.y) <= eps and (c * co.x + s * co.y) > eps


def _line_index(co, th0, d, n, eps):
    """Chỉ số đường cạnh dọc cũ mà điểm nằm trên (None nếu không nằm trên đường nào)."""
    r = math.hypot(co.x, co.y)
    if r <= eps:
        return None
    k = round(((math.atan2(co.y, co.x) - th0) % TWO_PI) / d) % n
    return k if _on_line(co, th0 + k * d, eps) else None


def _split_missed(bm, faces, nrm, eps):
    """bisect_plane bỏ sót mặt khi mặt phẳng cắt đi qua đúng đỉnh + cạnh có sẵn (vd thành rãnh nằm trên đường
    cạnh mới): mặt còn đỉnh ở cả 2 phía → tự nối các cặp đỉnh nằm trên mặt phẳng cắt. Trả về mặt mới tạo."""
    out = []
    todo = [f for f in faces if f.is_valid]
    guard = 0
    while todo and guard < 10000:
        guard += 1
        f = todo.pop()
        if not f.is_valid:
            continue
        vs = list(f.verts)
        sd = [v.co.dot(nrm) for v in vs]
        if not (max(sd) > eps and min(sd) < -eps):
            continue
        on = [v for v, x in zip(vs, sd) if abs(x) <= eps]
        fn = _newell([v.co for v in vs])
        if len(on) < 2 or fn.length < 1e-20:
            continue
        fn.normalize()
        ld = fn.cross(nrm)
        if ld.length < 1e-9:
            continue
        ld.normalize()
        ax2 = fn.cross(ld)
        poly = [(v.co.dot(ld), v.co.dot(ax2)) for v in vs]
        on.sort(key=lambda v: v.co.dot(ld))
        for a, b in zip(on, on[1:]):
            if bm.edges.get((a, b)) is not None:
                continue
            mid = (a.co + b.co) * 0.5
            px, py = mid.dot(ld), mid.dot(ax2)
            inside, near = False, False
            for i in range(len(poly)):
                (x1, y1), (x2, y2) = poly[i - 1], poly[i]
                if (y1 > py) != (y2 > py) and px < x1 + (py - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
                ex, ey = x2 - x1, y2 - y1
                ll = ex * ex + ey * ey
                t = 0.0 if ll < 1e-30 else max(0.0, min(1.0, ((px - x1) * ex + (py - y1) * ey) / ll))
                if math.hypot(px - x1 - t * ex, py - y1 - t * ey) <= eps:
                    near = True                     # đoạn nối chạy dọc mép mặt → không phải đường cắt
            if not inside or near:
                continue
            nf, _l = bmesh.utils.face_split(f, a, b)
            if nf is not None:
                out.append(nf)
                todo += [f, nf]
                break
    return out


def _face_sector(f, th0, d, n, eps):
    """Múi (sector) chứa trọn mặt f nếu f là mặt trụ, ngược lại None.
    Mặt suy biến (diện tích ~0, vd boolean để lại dọc đường cạnh cũ) không có pháp tuyến thật → không tính."""
    if f.calc_area() <= eps * eps:
        return None
    cx = cy = 0.0
    vs = f.verts
    for v in vs:
        cx += v.co.x
        cy += v.co.y
    cx /= len(vs)
    cy /= len(vs)
    if math.hypot(cx, cy) <= eps * 10:
        return None
    k = int(((math.atan2(cy, cx) - th0) % TWO_PI) // d) % n
    a0 = th0 + k * d
    for v in vs:
        x, y = v.co.x, v.co.y
        r = math.hypot(x, y)
        if r <= eps:
            continue
        rel = (math.atan2(y, x) - a0) % TWO_PI
        if rel > math.pi:
            rel -= TWO_PI
        tol = eps / r
        if rel < -tol or rel > d + tol:
            return None
    nm = f.normal
    am = a0 + d * 0.5
    if abs(-math.sin(am) * nm.x + math.cos(am) * nm.y) > NORMAL_TOL:
        return None
    return k


def _fit_ratio(info, faces):
    """Tỉ lệ mặt (không suy biến) trong `faces` là mặt trụ của khối `info`: nằm gọn 1 múi + pháp tuyến
    nằm trong mặt phẳng chứa trục (đo trong không gian chuẩn)."""
    n, th0 = info.n, info.theta0
    d = TWO_PI / n
    M = info.matrix
    ok = tot = 0
    for f in faces:
        q = [M @ v.co for v in f.verts]
        nl = _newell(q)
        if nl.length < 1e-20:
            continue
        tot += 1
        nl.normalize()
        rmax = max(math.hypot(p.x, p.y) for p in q)
        eps = EPS_REL * max(rmax, 1e-9) * 10
        cx = sum(p.x for p in q) / len(q)
        cy = sum(p.y for p in q) / len(q)
        if math.hypot(cx, cy) <= eps:
            continue
        k = int(((math.atan2(cy, cx) - th0) % TWO_PI) // d) % n
        a0 = th0 + k * d
        inside = True
        for p in q:
            r = math.hypot(p.x, p.y)
            if r <= eps:
                continue
            rel = (math.atan2(p.y, p.x) - a0) % TWO_PI
            if rel > math.pi:
                rel -= TWO_PI
            if rel < -eps / r or rel > d + eps / r:
                inside = False
                break
        am = a0 + d * 0.5
        if inside and abs(-math.sin(am) * nl.x + math.cos(am) * nl.y) <= NORMAL_TOL:
            ok += 1
    return ok / tot if tot else 0.0


def _linked_faces(bm, faces):
    """Mọi mặt (không ẩn) nối liền với `faces`: qua cạnh, hoặc qua ĐỈNH TRÙNG VỊ TRÍ chưa merge (vd lòng cốc dựng riêng
    đặt khít vào viền: chọn bằng L chỉ lấy 1 mảnh, nhưng 2 mảnh dùng chung đường cạnh dọc → phải đổi cùng nhau)."""
    from mathutils.kdtree import KDTree
    seen = {f for f in faces if f.is_valid}
    if not seen:
        return []
    allv = [v for v in bm.verts if not v.hide]
    lo = [min(v.co[i] for v in allv) for i in range(3)]
    hi = [max(v.co[i] for v in allv) for i in range(3)]
    tol = max(1e-6, 1e-5 * max(h - l for h, l in zip(hi, lo)))
    kd = KDTree(len(allv))
    for i, v in enumerate(allv):
        kd.insert(v.co, i)
    kd.balance()
    done_v = set()
    stack = list(seen)
    while stack:
        f = stack.pop()
        nb = set()
        for e in f.edges:
            nb.update(e.link_faces)
        for v in f.verts:
            if v in done_v:
                continue
            done_v.add(v)
            for _co, i, _d in kd.find_range(v.co, tol):
                if allv[i] is not v:
                    nb.update(allv[i].link_faces)
        for g in nb:
            if g not in seen and not g.hide:
                seen.add(g)
                stack.append(g)
    return list(seen)


def change_segments(bm, faces, info, m, phase, seed=None):
    """Đổi khối trụ (các mặt `faces` của bm) thành M cạnh, 1 đỉnh mới ở góc `phase` (không gian chuẩn).
    seed: mặt user chọn (⊂ faces) — chỉ nhận mặt trụ loang ra từ các mặt này; mặt khác trong `faces` chỉ bị đụng
    nếu là mặt trụ nối liền (vd chọn thành trong cốc → viền miệng, mép vát, thành ngoài đổi theo cho khớp).
    Trả về số mặt trụ đã xử lý."""
    faces = [f for f in faces if f.is_valid and not f.hide]
    n = info.n
    d = TWO_PI / n
    th0 = info.theta0
    dn = TWO_PI / m
    M, Mi = info.matrix, info.matrix_inv

    # tạo layer làm mất hiệu lực tham chiếu BMFace cũ → lấy lại theo index
    bm.faces.index_update()
    idx = [f.index for f in faces]
    sidx = None if seed is None else {f.index for f in seed if f.is_valid}
    lay = bm.faces.layers.int.get(LAYER) or bm.faces.layers.int.new(LAYER)
    bm.faces.ensure_lookup_table()
    faces = [bm.faces[i] for i in idx]
    seed = None if sidx is None else {bm.faces[i] for i in sidx}
    for f in bm.faces:
        f[lay] = 0
    for f in faces:
        f[lay] = 1
    rverts = {v for f in faces for v in f.verts}
    orig = {v: v.co.copy() for v in rverts}
    moved = set()
    for v in rverts:
        v.co = M @ v.co
    for f in faces:
        f.normal_update()
    rmax = max(math.hypot(v.co.x, v.co.y) for v in rverts)
    eps = EPS_REL * max(rmax, 1e-9)
    n_rev = 0
    try:
        # ---- 1. nhận mặt trụ: nằm gọn 1 múi + pháp tuyến trong mặt phẳng chứa trục + nối liền đường cạnh dọc
        cand = {}
        for f in faces:
            k = _face_sector(f, th0, d, n, eps)
            if k is not None:
                cand[f] = k
        rev, stack = set(), []
        for f, k in cand.items():
            if seed is not None and f not in seed:
                continue
            lo, hi = th0 + k * d, th0 + (k + 1) * d
            if any(_on_line(v.co, lo, eps) or _on_line(v.co, hi, eps) for v in f.verts):
                rev.add(f)
                stack.append(f)
        # đỉnh trùng vị trí chưa merge (2 mảnh đặt khít nhau) cũng tính là nối liền
        twin = {}
        if seed is not None:
            from mathutils.kdtree import KDTree
            rl = list(rverts)
            kd = KDTree(len(rl))
            for i, v in enumerate(rl):
                kd.insert(v.co, i)
            kd.balance()
            for v in rl:
                tw = [rl[i] for _c, i, _d in kd.find_range(v.co, eps * 0.1) if rl[i] is not v]
                if tw:
                    twin[v] = tw
        while stack:
            f = stack.pop()
            nb = [g for e in f.edges for g in e.link_faces]
            if twin:
                nb += [g for v in f.verts for u in twin.get(v, ()) for g in u.link_faces]
            for g in nb:
                if g in cand and g not in rev:
                    rev.add(g)
                    stack.append(g)
        if not rev and not any(
                _line_index(e.verts[0].co, th0, d, n, eps) is not None
                and _line_index(e.verts[1].co, th0, d, n, eps) is not None for f in faces for e in f.edges):
            raise CylError("Không tìm thấy mặt bên khối trụ trong vùng chọn.")
        n_rev = len(rev)
        sectors = {}
        for f in rev:
            f[lay] = 2
            sectors.setdefault(cand[f], set()).add(f)

        # ---- 2. cắt đường cạnh dọc mới (bỏ qua góc trùng đường cũ)
        kept = set()
        for j in range(m):
            ang = phase + j * dn
            x = ((ang - th0) % TWO_PI) / d
            kr = round(x)
            if abs(x - kr) * d * rmax <= eps:
                kept.add(kr % n)
                continue
            k = int(x) % n
            fs = [f for f in sectors.get(k, ()) if f.is_valid]
            if not fs:
                continue
            geom = fs + list({e for f in fs for e in f.edges}) + list({v for f in fs for v in f.verts})
            res = bmesh.ops.bisect_plane(
                bm, geom=geom, dist=eps, plane_co=(0.0, 0.0, 0.0),
                plane_no=(-math.sin(ang), math.cos(ang), 0.0),
                use_snap_center=False, clear_outer=False, clear_inner=False)
            new = {g for g in res["geom"] if isinstance(g, bmesh.types.BMFace) and g.is_valid}
            cur = {f for f in fs if f.is_valid} | {g for g in new if g[lay] == 2}
            cur.update(_split_missed(bm, cur, Vector((-math.sin(ang), math.cos(ang), 0.0)), eps))
            sectors[k] = cur

        # ---- 2b. cạnh viền nối 2 đường cạnh dọc cũ kề nhau nhưng không thuộc mặt trụ nào
        #          (vd đĩa phẳng 1 ngon): chèn đỉnh mới trực tiếp lên cạnh
        ring_verts = set()
        rev_e = {e for f in bm.faces if f[lay] == 2 for e in f.edges}
        for e in [e for f in faces if f.is_valid for e in f.edges]:
            if e in rev_e or not e.is_valid:
                continue
            v1, v2 = e.verts
            k1 = _line_index(v1.co, th0, d, n, eps)
            k2 = _line_index(v2.co, th0, d, n, eps)
            if k1 is None or k2 is None or (k2 - k1) % n not in (1, n - 1):
                continue
            ring_verts.update((v1, v2))
            if (k2 - k1) % n == n - 1:
                v1, v2 = v2, v1
                k1, k2 = k2, k1
            a1 = th0 + k1 * d
            ts = []
            for j in range(m):
                ang = phase + j * dn
                rel = (ang - a1) % TWO_PI
                if rel * rmax <= eps or (d - rel) * rmax <= eps or rel >= d:
                    continue
                nrm = Vector((-math.sin(ang), math.cos(ang), 0.0))
                den = (v2.co - v1.co).dot(nrm)
                if abs(den) < 1e-15:
                    continue
                t = -v1.co.dot(nrm) / den
                if 1e-6 < t < 1 - 1e-6:
                    ts.append(t)
            cur, start, done = e, v1, 0.0
            for t in sorted(ts):
                fac = (t - done) / (1.0 - done)
                ne, nv = bmesh.utils.edge_split(cur, start, fac)
                ring_verts.add(nv)
                cur = next(x for x in nv.link_edges if x.other_vert(nv) is v2)
                start, done = nv, t

        # ---- 3. xoá đường cạnh dọc cũ
        rev_verts = {v for f in bm.faces if f[lay] == 2 for v in f.verts} | {v for v in ring_verts if v.is_valid}
        line_v, center_v = {}, set()
        for v in rev_verts:
            x, y = v.co.x, v.co.y
            r = math.hypot(x, y)
            if r <= eps:
                center_v.add(v)
                continue
            k = round(((math.atan2(y, x) - th0) % TWO_PI) / d) % n
            if k not in kept and _on_line(v.co, th0 + k * d, eps):
                line_v[v] = k
        dis_e = set()
        for v, k in line_v.items():
            for e in v.link_edges:
                o = e.other_vert(v)
                if line_v.get(o) != k and o not in center_v:
                    continue
                lf = e.link_faces
                if (len(lf) == 2 and lf[0] is not lf[1] and lf[0][lay] == 2 and lf[1][lay] == 2
                        and e.calc_length() > eps):             # cạnh dài 0 (2 đỉnh trùng): không xoá xuyên qua
                    dis_e.add(e)
        # cạnh nằm trên đường cũ chia đôi 1 mặt PHẲNG không thuộc mặt xoay (boolean hay chia viền miệng cốc,
        # đáy rãnh, nắp ngon thành nhiều mảnh theo đường cạnh dọc) → gộp lại, không để sót đường cũ
        dis_p = []
        for v, k in line_v.items():
            for e in v.link_edges:
                if e in dis_e or line_v.get(e.other_vert(v)) != k or e.calc_length() <= eps:
                    continue
                lf = e.link_faces
                if len(lf) != 2 or lf[0] is lf[1] or lf[0][lay] == 2 or lf[1][lay] == 2:
                    continue
                n1 = _newell([u.co for u in lf[0].verts])
                n2 = _newell([u.co for u in lf[1].verts])
                if (n1.length > 2 * eps * eps and n2.length > 2 * eps * eps
                        and n1.normalized().dot(n2.normalized()) > 1.0 - 1e-7):
                    dis_p.append(e)
        if dis_e:
            bmesh.ops.dissolve_edges(bm, edges=list(dis_e), use_verts=False, use_face_split=False)
        for e in dict.fromkeys(dis_p):
            if not e.is_valid:
                continue
            lf = e.link_faces
            # 2 mặt chỉ chung đúng cạnh này (chung 2 cạnh rời nhau → gộp sẽ thành mặt có lỗ: bỏ qua)
            if len(lf) == 2 and lf[0] is not lf[1] and len(set(lf[0].edges) & set(lf[1].edges)) == 1:
                bmesh.ops.dissolve_edges(bm, edges=[e], use_verts=False, use_face_split=False)
        dis_v = [v for v in line_v if v.is_valid and len(v.link_edges) == 2]
        if dis_v:
            bmesh.ops.dissolve_verts(bm, verts=dis_v, use_face_split=False, use_boundary_tear=False)

        # ---- 4. nắn đỉnh lên mặt lăng trụ M cạnh
        #  - đỉnh chỉ thuộc mặt trụ: đẩy theo hướng tâm (giữ chiều cao + bán kính thật R)
        #  - đỉnh ở mép chi tiết khác (lỗ / rãnh boolean, khối dính, nắp): trượt TRONG mặt phẳng chi tiết
        #    (1 mặt) hoặc dọc cạnh chi tiết (2 mặt) tới mặt trụ mới → chi tiết boolean giữ phẳng, đúng hình
        cd, cdn = math.cos(d / 2), math.cos(dn / 2)
        vr = {v for f in bm.faces if f[lay] == 2 for v in f.verts} | {v for v in ring_verts if v.is_valid}
        NT = M.to_3x3().inverted().transposed()
        feat_n = {}
        for v in vr:
            for f in v.link_faces:
                if f[lay] == 2 or f in feat_n:
                    continue
                cos_ = [orig[u] if u in orig else Mi @ u.co for u in f.verts]
                nl = _newell(cos_)
                nn = NT @ nl
                # |Newell| = 2·diện tích; bề rộng ≈ diện tích / cạnh dài nhất. Mặt suy biến / mặt "sợi chỉ"
                # (rộng < 10·eps, vd boolean + bevel chồng đúng đường cạnh) không có hướng tin được → bỏ
                lmax = max((cos_[i] - cos_[i - 1]).length for i in range(len(cos_)))
                feat_n[f] = (nn.normalized() if nn.length > 2 * eps * eps and nl.length > 20 * eps * lmax
                             else None)
        for v in vr:
            x, y = v.co.x, v.co.y
            r = math.hypot(x, y)
            if r <= eps:
                continue
            th = math.atan2(y, x)
            tm = th0 + (math.floor(((th - th0) % TWO_PI) / d) + 0.5) * d
            tn = phase + (math.floor(((th - phase) % TWO_PI) / dn) + 0.5) * dn
            big_r = r * math.cos(th - tm) / cd          # bán kính thật (đỉnh đa giác cũ)
            target = big_r * cdn                        # khoảng cách mặt mới tới trục
            nh = Vector((math.cos(tn), math.sin(tn), 0.0))
            feats = []
            for f in v.link_faces:
                nn = feat_n.get(f)
                if nn is not None and all(abs(nn.dot(q)) < 0.9999 for q in feats):
                    feats.append(nn)
            # đỉnh nằm trên 1 đường cạnh dọc MỚI phải ở yên trong nửa mặt phẳng của đường đó
            # (trừ đỉnh đã nằm trên cạnh chi tiết — 2 mặt phẳng: ưu tiên giữ chi tiết phẳng, trượt dọc cạnh đó)
            jl = (th - phase) / dn
            if len(feats) < 2 and abs(jl - round(jl)) * dn * r <= eps:
                al = phase + round(jl) * dn
                nl = Vector((-math.sin(al), math.cos(al), 0.0))
                if all(abs(nl.dot(q)) < 0.9999 for q in feats):
                    feats.append(nl)
            rd = Vector((x / r, y / r, 0.0))
            if not feats:
                dvec = rd
            elif len(feats) == 1:
                dvec = rd - feats[0] * rd.dot(feats[0])
            elif len(feats) == 2:
                dvec = feats[0].cross(feats[1])
            else:
                continue                                # góc nhọn của chi tiết: giữ nguyên
            den = dvec.dot(nh)
            if dvec.length < 1e-9 or abs(den) < 1e-6 * dvec.length:
                continue
            p = v.co.copy()
            t = (target - p.dot(nh)) / den
            if abs(t) * dvec.length > 0.25 * big_r:     # an toàn: bỏ qua bước nhảy bất thường
                continue
            if abs(t) * dvec.length > 1e-12:
                v.co = p + dvec * t
                moved.add(v)
    finally:
        new_verts = {v for f in bm.faces if f[lay] >= 1 for v in f.verts} - set(orig)
        for v, co in orig.items():
            if v.is_valid:
                v.co = (Mi @ v.co) if v in moved else co
        for v in new_verts:
            v.co = Mi @ v.co
        bm.normal_update()
    if seed is not None:
        # mặt nối thêm nhưng không phải mặt trụ (vd đáy ngon) → coi như ngoài vùng (không chọn lại sau khi đổi)
        for f in bm.faces:
            if f[lay] == 1 and f not in seed:
                f[lay] = 0
    return n_rev


def region_faces(bm):
    """Mặt cần xử lý (Edit Mode): mặt đang chọn → các mặt đó (process_bmesh grow: dò khối từ đây rồi đổi cả mặt
    trụ nối liền); chỉ chọn đỉnh/cạnh (vd 1 vòng cạnh) → cả khối nối liền; không chọn gì → cả mesh.
    Trả (faces, from_face_selection)."""
    sel_f = [f for f in bm.faces if f.select and not f.hide]
    if sel_f:
        return sel_f, True
    sel_v = [v for v in bm.verts if v.select and not v.hide]
    if sel_v:
        seed = {f for v in sel_v for f in v.link_faces if not f.hide}
        return _linked_faces(bm, seed), False
    return [f for f in bm.faces if not f.hide], False


def analyze_region(bm, faces, axis='AUTO', center='AUTO', section='AUTO', current=0,
                   cursor_local=(0.0, 0.0, 0.0), grow=False):
    """analyze(); grow (mặt user chọn trong Edit Mode): ưu tiên dò trên cả khối nối liền."""
    info = None
    if grow:
        # chọn 1 phần (vd 1 mặt / 1 dải) không đủ để tự dò → dò trên cả khối nối liền; dùng kết quả đó nếu các mặt
        # đang chọn thuộc đúng khối trụ ấy (chọn ống nhánh của khối chữ T → không khớp → dò theo phần chọn)
        linked = _linked_faces(bm, faces)
        if len(linked) > len(faces):
            try:
                il = analyze(bm, linked, axis, center, section, current, cursor_local)
            except CylError:
                il = None
            if il is not None and _fit_ratio(il, faces) >= 0.6:
                info = il
    if info is None:
        info = analyze(bm, faces, axis, center, section, current, cursor_local)
    return info


def process_bmesh(bm, faces, m, align='AUTO', rotate=0.0, axis='AUTO', center='AUTO', section='AUTO',
                  current=0, cursor_local=(0.0, 0.0, 0.0), grow=False):
    """Phân tích + đổi số cạnh. Trả (info, đã_đổi: bool).
    grow: `faces` là mặt user chọn (Edit Mode) — dùng để dò khối trụ, rồi đổi cả các mặt trụ nối liền
    (chọn 1 phần khối, vd thành trong cốc, không làm lệch viền / thành ngoài dùng chung đường cạnh)."""
    info = analyze_region(bm, faces, axis, center, section, current, cursor_local, grow)
    if m < 3:
        raise CylError("Số cạnh mới phải ≥ 3.")
    phase = choose_phase(info, m, align, rotate)
    d = TWO_PI / info.n
    x = ((phase - info.theta0) % d) / d
    if m == info.n and min(x, 1.0 - x) < 1e-6:
        return info, False
    if grow:
        change_segments(bm, _linked_faces(bm, faces), info, m, phase, seed=faces)
    else:
        change_segments(bm, faces, info, m, phase)
    return info, True


# =====================================================================
# Operators
# =====================================================================
ALIGN_ITEMS = (
    ('AUTO', "Giữ đường giữa", "Giữ đường cạnh nằm trên trục giữa của object (±Y; không có thì ±X): đỉnh cũ ở đó "
     "→ vẫn là đỉnh. Lưới xoay lệch: giữ trục đối xứng của khối"),
    ('KEEP', "Giữ đỉnh cũ", "1 đỉnh mới trùng 1 đỉnh cũ (giữ lại nhiều đường cạnh cũ nhất)"),
    ('VERTEX', "Đỉnh trên trục", "Luôn đặt 1 đỉnh trên trục chính (+Y; trụ nằm dọc Y thì +Z)"),
    ('EDGE', "Cạnh trên trục", "Luôn đặt giữa 1 cạnh trên trục chính"),
)
AXIS_ITEMS = (
    ('AUTO', "Tự động", "Tự tìm trục khối trụ"),
    ('X', "X", "Trục X của object (local)"),
    ('Y', "Y", "Trục Y của object (local)"),
    ('Z', "Z", "Trục Z của object (local)"),
)
CENTER_ITEMS = (
    ('AUTO', "Tự động", "Tự tìm tâm từ các cạnh dọc"),
    ('ORIGIN', "Gốc object", "Tâm nằm trên trục đi qua gốc object"),
    ('CURSOR', "3D Cursor", "Tâm nằm trên trục đi qua 3D Cursor"),
)
SECTION_ITEMS = (
    ('AUTO', "Tự động", "Tự nhận mặt cắt tròn hay elip (khối bị bóp dẹt)"),
    ('CIRCLE', "Tròn", "Luôn coi mặt cắt là tròn"),
)

OP_IDNAME = "mesh.cylinder_segments"


def _targets(context):
    """[(object, is_edit)] cần xử lý."""
    if context.mode == 'EDIT_MESH':
        objs = [o for o in getattr(context, "objects_in_mode_unique_data", None) or [context.edit_object]
                if o is not None and o.type == 'MESH']
        return [(o, True) for o in objs]
    objs = [o for o in context.selected_objects if o.type == 'MESH']
    if not objs and context.active_object and context.active_object.type == 'MESH':
        objs = [context.active_object]
    return [(o, False) for o in objs]


def _cursor_local(context, ob):
    return tuple(ob.matrix_world.inverted() @ context.scene.cursor.location)


def _run(op, context, m=None, analyze_only=False):
    """Chạy trên mọi object mục tiêu. Trả (list info, số object đã đổi, list lỗi)."""
    infos, changed, errors = [], 0, []
    targets = _targets(context)
    edit_sel = {}
    for ob, is_edit in targets:
        if is_edit:
            bm = bmesh.from_edit_mesh(ob.data)
            edit_sel[ob] = any(f.select for f in bm.faces) or any(v.select for v in bm.verts)
    any_sel = any(edit_sel.values())
    for ob, is_edit in targets:
        if is_edit and any_sel and not edit_sel.get(ob):
            continue
        if is_edit:
            bm = bmesh.from_edit_mesh(ob.data)
        else:
            bm = bmesh.new()
            bm.from_mesh(ob.data)
        bm.verts.ensure_lookup_table()
        bm.normal_update()
        try:
            if is_edit:
                faces, from_sel = region_faces(bm)
            else:
                faces, from_sel = [f for f in bm.faces if not f.hide], False
            kw = dict(axis=op.axis, center=op.center, section=op.section, current=op.current,
                      cursor_local=_cursor_local(context, ob))
            if analyze_only:
                infos.append((ob, analyze_region(bm, faces, grow=from_sel, **kw)))
                continue
            info, did = process_bmesh(bm, faces, m, op.align, op.rotate, grow=from_sel, **kw)
            infos.append((ob, info))
            if did:
                changed += 1
                if is_edit:
                    lay = bm.faces.layers.int.get(LAYER)
                    if from_sel and lay is not None:
                        for f in bm.faces:
                            f.select_set(f[lay] >= 1)
                        bm.select_flush_mode()
        except CylError as ex:
            errors.append(f"{ob.name}: {ex}")
        finally:
            lay = bm.faces.layers.int.get(LAYER)
            if lay is not None:
                bm.faces.layers.int.remove(lay)
            if is_edit:
                if not analyze_only:
                    bmesh.update_edit_mesh(ob.data, loop_triangles=True, destructive=True)
            else:
                if not analyze_only:
                    bm.to_mesh(ob.data)
                    ob.data.update()
                bm.free()
    return infos, changed, errors


class MESH_OT_cylinder_segments(Operator):
    bl_idname = OP_IDNAME
    bl_label = "Đổi số cạnh khối trụ"
    bl_description = ("Thêm / bớt số cạnh khối trụ (cả khối đã boolean, bevel, côn, phình, dẹt).\n"
                      "Edit Mode: chọn 1 phần khối trụ (vài mặt / 1 vòng cạnh) → cả khối nối liền đổi theo; "
                      "không chọn = cả mesh.\n"
                      "Object Mode: cả object. Giữ đường cạnh nằm trên trục giữa (Y)")
    bl_options = {'REGISTER', 'UNDO'}

    align: EnumProperty(name="Căn", items=ALIGN_ITEMS, default='AUTO')
    axis: EnumProperty(name="Trục", items=AXIS_ITEMS, default='AUTO')
    center: EnumProperty(name="Tâm", items=CENTER_ITEMS, default='AUTO')
    section: EnumProperty(name="Mặt cắt", items=SECTION_ITEMS, default='AUTO')
    current: IntProperty(name="Số cạnh hiện tại", default=0, min=0, max=1024,
                         description="0 = tự nhận. Nhập tay nếu addon nhận sai (khối boolean quá nát)")
    segments: IntProperty(name="Số cạnh mới", default=32, min=3, max=1024)
    rotate: FloatProperty(name="Xoay thêm", subtype='ANGLE', default=0.0, soft_min=-math.pi, soft_max=math.pi,
                          description="Xoay vị trí các cạnh mới quanh trục")
    step: IntProperty(default=0, options={'HIDDEN', 'SKIP_SAVE'})
    factor: FloatProperty(default=0.0, options={'HIDDEN', 'SKIP_SAVE'})
    detected: IntProperty(default=0, options={'HIDDEN', 'SKIP_SAVE'})
    detected_text: StringProperty(default="", options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def execute(self, context):
        if self.step or self.factor:
            # nút −2 / +2 / ÷2 / ×2: tính số cạnh mới từ số cạnh hiện tại (1 lần, F9 thấy số tuyệt đối)
            infos, _c, errors = _run(self, context, analyze_only=True)
            if not infos:
                self.report({'ERROR'}, errors[0] if errors else "Không có khối trụ để xử lý.")
                return {'CANCELLED'}
            act = context.active_object
            n = next((i.n for o, i in infos if o == act), infos[0][1].n)
            m = n + self.step if self.step else int(round(n * self.factor))
            self.segments = max(3, min(1024, m))
            self.step, self.factor = 0, 0.0
        infos, changed, errors = _run(self, context, m=self.segments)
        for e in errors:
            self.report({'WARNING'}, e)
        if not infos:
            if not errors:
                self.report({'WARNING'}, "Không có khối trụ để xử lý.")
            return {'CANCELLED'}
        act = context.active_object
        info = next((i for o, i in infos if o == act), infos[0][1])
        self.detected = info.n
        self.detected_text = info.describe()
        s = getattr(context.scene, "cylseg", None)
        if s is not None:
            s.info = f"Trước: {info.describe()}"
            s.target = self.segments
        if changed:
            self.report({'INFO'}, f"Khối trụ: {info.n} → {self.segments} cạnh")
        else:
            self.report({'INFO'}, f"Khối trụ đã có {info.n} cạnh, không cần đổi")
        return {'FINISHED'}

    def draw(self, context):
        col = self.layout.column()
        if self.detected_text:
            col.label(text=f"Trước: {self.detected_text}", icon='INFO')
        col.prop(self, "segments")
        col.prop(self, "align")
        col.prop(self, "rotate")
        col.separator()
        sub = col.column(align=True)
        sub.prop(self, "axis")
        sub.prop(self, "center")
        sub.prop(self, "section")
        sub.prop(self, "current")


class MESH_OT_cylinder_segments_detect(Operator):
    bl_idname = "mesh.cylinder_segments_detect"
    bl_label = "Đếm số cạnh khối trụ"
    bl_description = "Nhận số cạnh hiện tại của khối trụ (không sửa mesh), ghi vào ô Số cạnh"
    bl_options = {'REGISTER'}

    align: EnumProperty(items=ALIGN_ITEMS, default='AUTO', options={'HIDDEN'})
    axis: EnumProperty(name="Trục", items=AXIS_ITEMS, default='AUTO')
    center: EnumProperty(name="Tâm", items=CENTER_ITEMS, default='AUTO')
    section: EnumProperty(name="Mặt cắt", items=SECTION_ITEMS, default='AUTO')
    current: IntProperty(name="Số cạnh hiện tại", default=0, min=0, max=1024,
                         description="0 = tự nhận. Nhập tay nếu addon nhận sai (khối boolean quá nát)")

    @classmethod
    def poll(cls, context):
        return MESH_OT_cylinder_segments.poll(context)

    def execute(self, context):
        infos, _c, errors = _run(self, context, analyze_only=True)
        if not infos:
            self.report({'ERROR'}, errors[0] if errors else "Không có khối trụ.")
            return {'CANCELLED'}
        act = context.active_object
        info = next((i for o, i in infos if o == act), infos[0][1])
        s = getattr(context.scene, "cylseg", None)
        if s is not None:
            s.target = info.n
            s.info = info.describe()
        self.report({'INFO'}, f"Khối trụ: {info.describe()}")
        return {'FINISHED'}


# =====================================================================
# UI
# =====================================================================
class CYLSEG_PG_settings(PropertyGroup):
    target: IntProperty(name="Số cạnh", default=32, min=3, max=1024, description="Số cạnh mới cho nút Áp dụng")
    align: EnumProperty(name="Căn", items=ALIGN_ITEMS, default='AUTO')
    axis: EnumProperty(name="Trục", items=AXIS_ITEMS, default='AUTO')
    center: EnumProperty(name="Tâm", items=CENTER_ITEMS, default='AUTO')
    section: EnumProperty(name="Mặt cắt", items=SECTION_ITEMS, default='AUTO')
    show_advanced: BoolProperty(name="Nâng cao", default=False)
    info: StringProperty(name="Kết quả đếm", default="")


def _fill(op, s):
    op.align = s.align
    op.axis = s.axis
    op.center = s.center
    op.section = s.section


def draw_cylinder_segments_ui(layout, context):
    """Vẽ UI (dùng cho panel riêng và bảng N_Addons)."""
    s = getattr(context.scene, "cylseg", None)
    if s is None:
        layout.label(text="Addon chưa đăng ký đủ.", icon='ERROR')
        return
    col = layout.column(align=True)
    row = col.row(align=True)
    row.scale_y = 1.2
    row.prop(s, "target", text="Số cạnh")
    op = row.operator(OP_IDNAME, text="Áp dụng", icon='CHECKMARK')
    _fill(op, s)
    op.segments = s.target
    row = col.row(align=True)
    for txt, key, val in (("−2", "step", -2), ("+2", "step", 2), ("÷2", "factor", 0.5), ("×2", "factor", 2.0)):
        op = row.operator(OP_IDNAME, text=txt)
        _fill(op, s)
        setattr(op, key, val)
    op = col.operator("mesh.cylinder_segments_detect", text="Đếm số cạnh hiện tại", icon='VIEWZOOM')
    op.axis, op.center, op.section = s.axis, s.center, s.section
    if s.info:
        col.label(text=s.info, icon='MESH_CYLINDER')

    layout.prop(s, "align", text="Căn")
    box = layout.column(align=True)
    box.prop(s, "show_advanced", text="Nâng cao (trục / tâm / mặt cắt)",
             icon='TRIA_DOWN' if s.show_advanced else 'TRIA_RIGHT', emboss=False)
    if s.show_advanced:
        box.prop(s, "axis")
        box.prop(s, "center")
        box.prop(s, "section")

    tips = layout.column(align=True)
    tips.scale_y = 0.8
    tips.enabled = False
    tips.label(text="• Chọn vài mặt / 1 vòng cạnh của khối")
    tips.label(text="• Không chọn = cả mesh")
    tips.label(text="• Giữ đường giữa (trục Y) · F9 chỉnh")


class CYLSEG_PT_panel(Panel):
    bl_idname = "CYLSEG_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Edit'
    bl_label = "Cylinder Segments"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        draw_cylinder_segments_ui(self.layout, context)


class CYLSEG_MT_menu(Menu):
    bl_idname = "CYLSEG_MT_menu"
    bl_label = "Cạnh khối trụ"

    def draw(self, context):
        layout = self.layout
        s = getattr(context.scene, "cylseg", None)
        for txt, key, val in (("Thêm 2 cạnh", "step", 2), ("Bớt 2 cạnh", "step", -2),
                              ("Gấp đôi (×2)", "factor", 2.0), ("Giảm nửa (÷2)", "factor", 0.5)):
            op = layout.operator(OP_IDNAME, text=txt)
            if s is not None:
                _fill(op, s)
            setattr(op, key, val)
        layout.separator()
        layout.operator("mesh.cylinder_segments_detect", text="Đếm số cạnh", icon='VIEWZOOM')


def menu_func(self, context):
    self.layout.menu(CYLSEG_MT_menu.bl_idname, icon='MESH_CYLINDER')


classes = (
    CYLSEG_PG_settings,
    MESH_OT_cylinder_segments,
    MESH_OT_cylinder_segments_detect,
    CYLSEG_MT_menu,
    CYLSEG_PT_panel,
)


def register():
    for c in classes:
        if not getattr(c, "is_registered", False):
            bpy.utils.register_class(c)
    bpy.types.Scene.cylseg = PointerProperty(type=CYLSEG_PG_settings)
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.remove(menu_func)
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.append(menu_func)


def unregister():
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.remove(menu_func)
    if hasattr(bpy.types.Scene, "cylseg"):
        del bpy.types.Scene.cylseg
    for c in reversed(classes):
        if getattr(c, "is_registered", False):
            bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
