bl_info = {
    "name": "FFD Cage (Edit Mode)",
    "author": "Custom",
    "version": (1, 3, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Object / Edit Mode > Sidebar (N) > FFD  |  Chuột phải > FFD Cage",
    "description": "Khung FFD kiểu 3ds Max ngay trong Edit Mode: chọn -> FFD -> kéo khung -> Apply",
    "category": "Mesh",
}

"""
FFD Cage — biến dạng tự do (Free-Form Deformation) ngay trong Edit Mode.

Cách hoạt động:
  * Khung là các đỉnh + cạnh TẠM được thêm thẳng vào mesh đang edit (không tạo object/lattice riêng)
    -> kéo điểm khung bằng G/R/S, khóa trục, snap, proportional... như đỉnh bình thường.
  * Mọi dữ liệu phiên FFD nằm trong layer của mesh (n_ffd_*) -> Ctrl+Z / Redo / lưu file đều an toàn.
  * Một timer theo dõi vị trí điểm khung và cập nhật đỉnh mesh:
        đỉnh = vị trí gốc + Σ w(s,t,u) · (điểm khung hiện tại - điểm khung nghỉ)
    w là hàm cơ sở tích tensor (Smooth = Bernstein như FFD Max, B-Spline cục bộ, Linear).
  * Set Volume: chỉnh khung mà mesh đứng yên; tắt đi thì khung hiện tại thành khung nghỉ mới
    (tham số s,t,u của từng đỉnh được tính ngược bằng Gauss-Newton).
  * Vùng chọn thẳng hàng / đồng phẳng: khung tự ôm theo hướng vùng chọn, trục dày ~0 chỉ còn 1 lớp điểm.
"""

import math
import random
import traceback

import bpy
import bmesh
import blf
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Vector, Matrix, geometry, kdtree
from bpy.props import IntProperty, EnumProperty, FloatProperty, BoolProperty, PointerProperty
from bpy.app.handlers import persistent


# =====================================================================
# HẰNG SỐ
# =====================================================================

L_TAG = "n_ffd_tag"     # int (vert): >0 = điểm khung (mã ô lưới), -1 = đỉnh mesh bị FFD, 0 = khác
L_INFO = "n_ffd_info"   # int (vert, chỉ trên điểm khung): kiểu nội suy | set volume | select mode cũ
L_STU = "n_ffd_stu"     # float vector (vert): tham số (s,t,u) của đỉnh mesh trong khung nghỉ
L_BIND = "n_ffd_bind"   # float vector (vert): vị trí nghỉ (đỉnh mesh) / vị trí khung nghỉ (điểm khung)
L_ORIG = "n_ffd_orig"   # float vector (vert): vị trí ban đầu trước FFD (để Cancel)
L_SEL = "n_ffd_sel"     # int (edge, face): trạng thái chọn ban đầu

MAX_POINTS = 10
MODES = ('SMOOTH', 'BSPLINE', 'LINEAR', 'CATMULL')     # chỉ số = mã lưu trong layer (2 bit)
UI_MODES = ('CATMULL', 'SMOOTH', 'BSPLINE', 'LINEAR')   # thứ tự hiện trên panel
MODE_LABEL = {'CATMULL': "Bám điểm", 'SMOOTH': "Smooth", 'BSPLINE': "B-Spline", 'LINEAR': "Linear"}

INFO_SETVOL = 4
INFO_SEL_SHIFT = 3      # 3 bit: vert / edge / face
INFO_FROMOBJ = 64       # khung tạo từ Object Mode -> Apply / Cancel xong quay về Object Mode

MODE_ITEMS = [
    ('CATMULL', "Bám điểm (đi qua điểm khung)",
     "Mượt và ĐI QUA đúng điểm khung: đỉnh mesh nằm trên điểm khung luôn dính chặt theo điểm đó"),
    ('SMOOTH', "Smooth (giống FFD Max)", "Bernstein: mượt, kéo 1 điểm cả vùng uốn theo (mesh không chạm tới điểm khung)"),
    ('BSPLINE', "B-Spline (cục bộ)", "Mượt nhưng chỉ ảnh hưởng quanh điểm được kéo"),
    ('LINEAR', "Linear (gãy góc)", "Nội suy tuyến tính từng ô, gãy góc rõ ràng"),
]
ORIENT_ITEMS = [
    ('AUTO', "Tự động (ôm sát)", "Tự chọn hướng khung ôm sát vùng chọn nhất (vùng chọn nghiêng/phẳng/thẳng hàng)"),
    ('LOCAL', "Local", "Theo trục của Object"),
    ('GLOBAL', "Global", "Theo trục World"),
]

_LAST_ERROR = [None]


# =====================================================================
# TOÁN: HÀM CƠ SỞ
# =====================================================================

def _basis_bernstein(n, s):
    d = n - 1
    one = 1.0 - s
    W = np.empty((s.shape[0], n))
    dW = np.empty((s.shape[0], n))
    for i in range(n):
        W[:, i] = math.comb(d, i) * np.power(s, i) * np.power(one, d - i)
        a = math.comb(d - 1, i - 1) * np.power(s, i - 1) * np.power(one, d - i) if i >= 1 else 0.0
        b = math.comb(d - 1, i) * np.power(s, i) * np.power(one, d - 1 - i) if i <= d - 1 else 0.0
        dW[:, i] = d * (a - b)
    return W, dW


def _coeffs_bspline(t):
    t2 = t * t
    t3 = t2 * t
    b = ((1 - t) ** 3 / 6.0, (3 * t3 - 6 * t2 + 4) / 6.0, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6.0, t3 / 6.0)
    db = (-(1 - t) ** 2 / 2.0, (9 * t2 - 12 * t) / 6.0, (-9 * t2 + 6 * t + 3) / 6.0, t2 / 2.0)
    return b, db


def _coeffs_catmull(t):
    """Catmull-Rom: đi qua điểm điều khiển (tại nút: trọng số = 1 cho đúng điểm đó, 0 cho điểm khác)."""
    t2 = t * t
    t3 = t2 * t
    b = ((-t3 + 2 * t2 - t) / 2.0, (3 * t3 - 5 * t2 + 2) / 2.0, (-3 * t3 + 4 * t2 + t) / 2.0, (t3 - t2) / 2.0)
    db = ((-3 * t2 + 4 * t - 1) / 2.0, (9 * t2 - 10 * t) / 2.0, (-9 * t2 + 8 * t + 1) / 2.0, (3 * t2 - 2 * t) / 2.0)
    return b, db


def _basis_cubic(n, s, coeffs):
    """Spline bậc 3 đều (4 điểm / đoạn), điểm ảo 2 đầu ngoại suy tuyến tính (P-1 = 2P0 - P1) -> giữ tuyến tính."""
    N = s.shape[0]
    m = n - 1
    W = np.zeros((N, n))
    dW = np.zeros((N, n))
    x = s * m
    seg = np.clip(np.floor(x), 0, m - 1).astype(np.int64)
    t = x - seg
    b, db = coeffs(t)
    rows = np.arange(N)
    for k in range(4):
        idx = seg - 1 + k
        bk = b[k]
        dbk = db[k] * m
        lo = idx < 0
        hi = idx > m
        mid = ~(lo | hi)
        for A, val in ((W, bk), (dW, dbk)):
            np.add.at(A, (rows[mid], idx[mid]), val[mid])
            if lo.any():
                np.add.at(A, (rows[lo], np.zeros(lo.sum(), np.int64)), 2.0 * val[lo])
                np.add.at(A, (rows[lo], np.ones(lo.sum(), np.int64)), -val[lo])
            if hi.any():
                np.add.at(A, (rows[hi], np.full(hi.sum(), m, np.int64)), 2.0 * val[hi])
                np.add.at(A, (rows[hi], np.full(hi.sum(), m - 1, np.int64)), -val[hi])
    return W, dW


def _basis_bspline(n, s):
    return _basis_cubic(n, s, _coeffs_bspline)


def _basis_catmull(n, s):
    return _basis_cubic(n, s, _coeffs_catmull)


def _basis_linear(n, s):
    N = s.shape[0]
    m = n - 1
    W = np.zeros((N, n))
    dW = np.zeros((N, n))
    x = s * m
    seg = np.clip(np.floor(x), 0, m - 1).astype(np.int64)
    t = x - seg
    rows = np.arange(N)
    W[rows, seg] = 1.0 - t
    W[rows, seg + 1] = t
    dW[rows, seg] = -m
    dW[rows, seg + 1] = m
    return W, dW


_BASIS = {'SMOOTH': _basis_bernstein, 'BSPLINE': _basis_bspline, 'LINEAR': _basis_linear,
          'CATMULL': _basis_catmull}


def basis(mode, n, s):
    """Trọng số (N, n) và đạo hàm theo s. Ngoài [0,1] ngoại suy tuyến tính (vẫn tổng = 1, mượt C1)."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    N = s.shape[0]
    if n <= 1:
        return np.ones((N, 1)), np.zeros((N, 1))
    fn = _BASIS.get(mode, _basis_bernstein)
    W, dW = fn(n, np.clip(s, 0.0, 1.0))
    lo = s < 0.0
    hi = s > 1.0
    if lo.any():
        W0, dW0 = fn(n, np.zeros(1))
        W[lo] = W0 + s[lo, None] * dW0
        dW[lo] = dW0
    if hi.any():
        W1, dW1 = fn(n, np.ones(1))
        W[hi] = W1 + (s[hi, None] - 1.0) * dW1
        dW[hi] = dW1
    return W, dW


def grid_params(n):
    return np.array([0.5]) if n <= 1 else np.linspace(0.0, 1.0, n)


def flat_index(i, j, k, dims):
    return (i * dims[1] + j) * dims[2] + k


def code_of(i, j, k):
    return 1 + i + 16 * j + 256 * k


def decode(c):
    c -= 1
    return c & 15, (c >> 4) & 15, (c >> 8) & 15


def grid_edges(dims):
    nu, nv, nw = dims
    out = []
    for i in range(nu):
        for j in range(nv):
            for k in range(nw):
                f = flat_index(i, j, k, dims)
                if i + 1 < nu:
                    out.append((f, flat_index(i + 1, j, k, dims)))
                if j + 1 < nv:
                    out.append((f, flat_index(i, j + 1, k, dims)))
                if k + 1 < nw:
                    out.append((f, flat_index(i, j, k + 1, dims)))
    return out


def eval_grid(Wu, Wv, Ww, G):
    """Σ Wu[a] Wv[b] Ww[c] G[a,b,c]  ->  (N, 3). G có shape (nu, nv, nw, 3)."""
    N = Wu.shape[0]
    out = np.empty((N, 3))
    CH = 8192
    for a in range(0, N, CH):
        b = min(N, a + CH)
        T = np.einsum('nc,abcx->nabx', Ww[a:b], G)
        T = np.einsum('nb,nabx->nax', Wv[a:b], T)
        out[a:b] = np.einsum('na,nax->nx', Wu[a:b], T)
    return out


def _weights(mode, dims, stu):
    return [basis(mode, dims[a], stu[:, a])[0] for a in range(3)]


def _batched_pinv(J, rel=1e-9):
    u, s, vt = np.linalg.svd(J)
    smax = s[:, :1]
    inv = np.where(s > rel * np.maximum(smax, 1e-300), 1.0 / np.where(s > 0, s, 1.0), 0.0)
    return np.einsum('nji,nj,nkj->nik', vt, inv, u)


def invert_map(mode, dims, G, X, guess=None, max_iter=60):
    """Tìm (s,t,u) cho từng điểm X sao cho FFD(G, stu) = X (Gauss-Newton, chịu được khung suy biến)."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    N = X.shape[0]
    if N == 0:
        return np.zeros((0, 3)), np.zeros(0)
    G = np.asarray(G, dtype=np.float64).reshape(dims[0], dims[1], dims[2], 3)
    active = [a for a in range(3) if dims[a] > 1]
    inactive = [a for a in range(3) if dims[a] <= 1]

    # Dự đoán ban đầu: khớp affine của khung
    gu, gv, gw = (grid_params(n) for n in dims)
    U, V, Wg = np.meshgrid(gu, gv, gw, indexing='ij')
    Pm = np.stack([U.ravel(), V.ravel(), Wg.ravel(), np.ones(U.size)], axis=1)
    Gf = G.reshape(-1, 3)
    M, *_ = np.linalg.lstsq(Pm, Gf, rcond=None)
    A = M[:3].T
    O = M[3]
    Ap = np.linalg.pinv(A, 1e-9)
    x_aff = (X - O) @ Ap.T
    x_aff[:, inactive] = 0.5

    size = float(np.ptp(Gf, axis=0).max()) if Gf.shape[0] > 1 else 0.0
    if size < 1e-12:
        size = float(np.abs(X).max()) + 1.0
    tol = 1e-6 * size           # tọa độ BMesh là float32 -> không cần chặt hơn
    stall_ok = 1e-4 * size      # không cải thiện được nữa mà đã đủ gần -> dừng

    def resid_sub(x, sub):
        W = _weights(mode, dims, x)
        return np.linalg.norm(eval_grid(W[0], W[1], W[2], G) - X[sub], axis=1)

    x = x_aff.copy()
    r = resid_sub(x, slice(None))
    if guess is not None and np.asarray(guess).shape == (N, 3):
        g = np.array(guess, dtype=np.float64)
        g[:, inactive] = 0.5
        rg = resid_sub(g, slice(None))
        better = rg < r
        x[better] = g[better]
        r[better] = rg[better]

    best_x = x.copy()
    best_r = r.copy()
    lam = np.ones(N)
    todo = np.nonzero(best_r > tol)[0]
    for _it in range(max_iter):
        if todo.size == 0 or not active:
            break
        xt = best_x[todo]
        B = [basis(mode, dims[a], xt[:, a]) for a in range(3)]
        W = [b[0] for b in B]
        dW = [b[1] for b in B]
        F = eval_grid(W[0], W[1], W[2], G)
        res = X[todo] - F
        J = np.zeros((todo.size, 3, 3))
        for a in active:
            Ws = list(W)
            Ws[a] = dW[a]
            J[:, :, a] = eval_grid(Ws[0], Ws[1], Ws[2], G)
        dx = np.einsum('nij,nj->ni', _batched_pinv(J), res)
        nrm = np.linalg.norm(dx, axis=1)
        # Bước Gauss-Newton ~0: đã tới điểm gần nhất (khung phẳng mà điểm nằm ngoài mặt khung) -> xong
        at_opt = nrm < 1e-7
        dx *= (np.minimum(1.0, 0.5 / np.maximum(nrm, 1e-300)) * lam[todo])[:, None]
        xn = np.clip(xt + dx, -2.0, 3.0)
        xn[:, inactive] = 0.5
        rn = resid_sub(xn, todo)
        imp = rn < best_r[todo]
        ti = todo[imp]
        best_x[ti] = xn[imp]
        best_r[ti] = rn[imp]
        lam[ti] = np.minimum(1.0, lam[ti] * 2.0)
        tn = todo[~imp]
        lam[tn] *= 0.5
        stalled = np.zeros(todo.size, dtype=bool)
        stalled[~imp] = (best_r[tn] < stall_ok) | (lam[tn] < 1e-3)
        keep = (best_r[todo] > tol) & (lam[todo] > 1e-4) & ~stalled & ~at_opt
        todo = todo[keep]
    return best_x, best_r


def fit_matrix(mode_old, n_old, mode_new, n_new):
    """Ma trận (n_new, n_old): điểm khung mới khớp gần nhất (bình phương tối thiểu) với khung cũ."""
    S = max(9, 4 * max(n_old, n_new) + 1)
    s = np.linspace(0.0, 1.0, S)
    Bo = basis(mode_old, n_old, s)[0]
    Bn = basis(mode_new, n_new, s)[0]
    return np.linalg.pinv(Bn, 1e-10) @ Bo


def tensor_apply(Au, Av, Aw, G):
    return np.einsum('ia,jb,kc,abcx->ijkx', Au, Av, Aw, G)


# =====================================================================
# TOÁN: DỰNG KHUNG ÔM VÙNG CHỌN (kể cả thẳng hàng / đồng phẳng)
# =====================================================================

def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _gram_schmidt(M3):
    a = _unit(M3[:, 0].copy())
    if np.linalg.norm(a) < 1e-12:
        a = np.array([1.0, 0.0, 0.0])
    b = M3[:, 1] - np.dot(M3[:, 1], a) * a
    if np.linalg.norm(b) < 1e-9:
        b = _perp(a)
    b = _unit(b)
    c = np.cross(a, b)
    if np.dot(c, M3[:, 2]) < 0:
        c = -c
    return np.column_stack([a, b, c])


def _perp(n):
    e = np.eye(3)[int(np.argmin(np.abs(n)))]
    return _unit(np.cross(n, e))


def _plane_frame(C, normal):
    """Khung có trục 3 = pháp tuyến, 2 trục trong mặt phẳng ôm sát nhất (hình chữ nhật diện tích nhỏ nhất)."""
    n = _unit(np.asarray(normal, dtype=np.float64))
    if np.linalg.norm(n) < 1e-12:
        n = np.array([0.0, 0.0, 1.0])
    a = _perp(n)
    b = np.cross(n, a)
    uv = C @ np.column_stack([a, b])
    pts = uv
    if pts.shape[0] > 20000:
        try:
            hull = geometry.convex_hull_2d([tuple(p) for p in pts.tolist()])
            pts = pts[np.asarray(hull, dtype=np.int64)]
        except Exception:
            pts = pts[:: max(1, pts.shape[0] // 20000)]
    try:
        ang = float(geometry.box_fit_2d([tuple(p) for p in pts.tolist()])) if pts.shape[0] >= 3 else 0.0
    except Exception:
        ang = 0.0
    best = None
    for th in (0.0, ang, -ang):
        c, s = math.cos(th), math.sin(th)
        a2 = c * a + s * b
        b2 = -s * a + c * b
        area = float(np.ptp(C @ a2)) * float(np.ptp(C @ b2))
        if best is None or area < best[0] - 1e-12:
            best = (area, a2, b2)
    return np.column_stack([best[1], best[2], n])


def _line_frame(d, ref):
    d = _unit(np.asarray(d, dtype=np.float64))
    k = int(np.argmin(np.abs(ref.T @ d)))
    v = ref[:, k] - np.dot(ref[:, k], d) * d
    if np.linalg.norm(v) < 1e-9:
        v = _perp(d)
    v = _unit(v)
    return np.column_stack([d, v, np.cross(d, v)])


def _frame_score(C, R):
    ext = np.ptp(C @ R, axis=0)
    L = float(ext.max())
    return float(np.prod(ext + 1e-3 * L + 1e-12))


def _align_to_axes(R, ref):
    """Đổi thứ tự + dấu các trục khung cho gần trục Local nhất (để U/V/W ứng với X/Y/Z)."""
    import itertools
    best = None
    for perm in itertools.permutations(range(3)):
        sc = sum(abs(float(np.dot(R[:, perm[a]], ref[:, a]))) for a in range(3))
        if best is None or sc > best[0] + 1e-9:
            best = (sc, perm)
    perm = best[1]
    out = np.column_stack([R[:, perm[a]] for a in range(3)])
    for a in range(3):
        if np.dot(out[:, a], ref[:, a]) < 0:
            out[:, a] = -out[:, a]
    return out


def choose_auto_frame(Pw, local_axes_w, face_normal_w=None):
    """Chọn khung (trong World) ôm sát vùng chọn nhất. Ưu tiên Local/Global nếu gần bằng."""
    C = Pw - Pw.mean(axis=0)
    cands = [('LOCAL', local_axes_w), ('GLOBAL', np.eye(3))]
    if Pw.shape[0] >= 2:
        _evals, evecs = np.linalg.eigh(C.T @ C)
        cands.append(('PLANE', _plane_frame(C, evecs[:, 0])))
        cands.append(('LINE', _line_frame(evecs[:, 2], local_axes_w)))
        if face_normal_w is not None and np.linalg.norm(face_normal_w) > 1e-12:
            cands.append(('NORMAL', _plane_frame(C, face_normal_w)))
    scores = [(_frame_score(C, R), name, R) for name, R in cands]
    best = min(s[0] for s in scores)
    for pref in ('LOCAL', 'GLOBAL'):
        for sc, name, R in scores:
            if name == pref and sc <= best * 1.05 + 1e-30:
                return name, R
    sc, name, R = min(scores, key=lambda s: s[0])
    return name, _align_to_axes(R, local_axes_w)


def build_box(P, R, counts, auto_flat=True, flat_tol=0.01, margin=0.0, point_size=0.25):
    """Dựng khung hộp theo khung R (trong cùng không gian với P).

    Trả về dims (số điểm thật dùng), stu (N,3), lưới điểm khung G (nu,nv,nw,3).
    Trục có độ dày ~0 (vùng chọn phẳng / thẳng hàng): auto_flat -> chỉ 1 lớp điểm,
    ngược lại cho độ dày tối thiểu để vẫn kéo được.
    """
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    c0 = P.mean(axis=0)
    proj = (P - c0) @ R
    lo = proj.min(axis=0)
    hi = proj.max(axis=0)
    ext = hi - lo
    L = float(ext.max())
    scale_ref = 1.0 + float(np.abs(P).max())
    if L <= 1e-9 * scale_ref:
        # Một điểm (hoặc các điểm trùng nhau): khung lập phương nhỏ
        mid = (lo + hi) * 0.5
        lo = mid - point_size * 0.5
        hi = mid + point_size * 0.5
        L = point_size
        flat = [False, False, False]
    else:
        thr = max(flat_tol * L, 1e-9 * scale_ref)
        flat = [bool(ext[a] <= thr) for a in range(3)]
    dims = []
    for a in range(3):
        n = max(1, min(MAX_POINTS, int(counts[a])))
        if flat[a]:
            if auto_flat:
                n = 1
            else:
                mid = (lo[a] + hi[a]) * 0.5
                T = max(0.1 * L, hi[a] - lo[a])
                lo[a] = mid - T * 0.5
                hi[a] = mid + T * 0.5
        if n > 1:
            pad = margin * L
            lo[a] -= pad
            hi[a] += pad
        dims.append(n)
    ext = hi - lo
    stu = np.full((P.shape[0], 3), 0.5)
    for a in range(3):
        if dims[a] > 1 and ext[a] > 1e-300:
            stu[:, a] = (proj[:, a] - lo[a]) / ext[a]
    gu, gv, gw = (lo[a] + grid_params(dims[a]) * ext[a] for a in range(3))
    U, V, W = np.meshgrid(gu, gv, gw, indexing='ij')
    G = c0 + U[..., None] * R[:, 0] + V[..., None] * R[:, 1] + W[..., None] * R[:, 2]
    return tuple(dims), stu, G


# =====================================================================
# PHIÊN FFD (dữ liệu nằm trong layer của mesh)
# =====================================================================
#  tag  (vert): >0 = điểm khung (mã ô lưới) | <0 = đỉnh mesh bị FFD, -tag = mã nhóm (gid) | 0 = không liên quan
#  info (vert, điểm khung): bit 0-1 kiểu nội suy, bit 2 Set Volume, bit 3-5 select mode cũ, bit 8+ = gid
#  1 nhóm = 1 khung (nằm trong mesh của object "chủ") + các đỉnh bị FFD, có thể thuộc NHIỀU object
#  (1 khung chung cho nhiều object). Khung tính trong không gian local của object chủ.

INFO_GID_SHIFT = 8

GROUPS = {}         # gid -> FFDGroup
MESH_GID = {}       # tên mesh -> gid
_TRACKED = set()    # mesh có phiên ở lần quét trước (để tự Apply khi rời Edit Mode)
_WATCH = set()      # mesh còn dữ liệu FFD lúc mở file


def _get_layers(bm, create=False):
    vi = bm.verts.layers.int
    vf = bm.verts.layers.float_vector
    if create:
        get = lambda coll, name: coll.get(name) or coll.new(name)
        return {
            'tag': get(vi, L_TAG), 'info': get(vi, L_INFO),
            'stu': get(vf, L_STU), 'bind': get(vf, L_BIND), 'orig': get(vf, L_ORIG),
            'esel': get(bm.edges.layers.int, L_SEL), 'fsel': get(bm.faces.layers.int, L_SEL),
            'vsel': get(vi, L_SEL),
        }
    return {
        'tag': vi.get(L_TAG), 'info': vi.get(L_INFO),
        'stu': vf.get(L_STU), 'bind': vf.get(L_BIND), 'orig': vf.get(L_ORIG),
        'esel': bm.edges.layers.int.get(L_SEL), 'fsel': bm.faces.layers.int.get(L_SEL),
        'vsel': vi.get(L_SEL),
    }


def _remove_layers(bm):
    for coll, name in (
        (bm.verts.layers.int, L_TAG), (bm.verts.layers.int, L_INFO),
        (bm.verts.layers.float_vector, L_STU), (bm.verts.layers.float_vector, L_BIND),
        (bm.verts.layers.float_vector, L_ORIG),
        (bm.edges.layers.int, L_SEL), (bm.faces.layers.int, L_SEL), (bm.verts.layers.int, L_SEL),
    ):
        lay = coll.get(name)
        if lay is not None:
            coll.remove(lay)


def has_ffd_layers(bm):
    return bm.verts.layers.int.get(L_TAG) is not None


def _np_mat(obj):
    return np.array(obj.matrix_world, dtype=np.float64)


def _inv4(M):
    try:
        return np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M)


def _apply(M, X):
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    return X @ M[:3, :3].T + M[:3, 3]


def _cage_gid(info):
    g = info >> INFO_GID_SHIFT
    return g if g > 0 else 1        # khung của bản cũ (chưa có gid) -> nhóm 1 (đỉnh cũ có tag = -1)


def _new_gid():
    while True:
        g = random.randrange(2, 1 << 22)
        if g not in GROUPS:
            return g


class FFDMember:
    """Các đỉnh bị FFD của 1 object (tọa độ local của object đó)."""

    def __init__(self, obj, me, bm):
        self.obj = obj
        self.me = me
        self.bm = bm
        self.aff = []
        self.faces = []
        self.stu = np.zeros((0, 3))
        self.bind = np.zeros((0, 3))
        self.W = None
        self.to_owner = np.eye(4)    # local object này -> local object chủ khung
        self.disp = np.eye(3)        # độ dời trong không gian chủ -> không gian object này

    def set_owner(self, owner_obj):
        if owner_obj is None or self.obj is None or owner_obj == self.obj:
            self.to_owner = np.eye(4)
            self.disp = np.eye(3)
            return
        A = _inv4(_np_mat(owner_obj)) @ _np_mat(self.obj)
        self.to_owner = A
        self.disp = np.linalg.pinv(A[:3, :3])

    def coords(self):
        return np.array([v.co[:] for v in self.aff], dtype=np.float64).reshape(-1, 3)

    def owner_coords(self, X=None):
        return _apply(self.to_owner, self.coords() if X is None else X)

    def deformed(self, D):
        """D: lưới độ dời điểm khung (nu,nv,nw,3) trong không gian chủ."""
        if self.W is None:
            return self.bind.copy()
        return self.bind + eval_grid(self.W[0], self.W[1], self.W[2], D) @ self.disp.T

    def write(self, coords):
        for v, c in zip(self.aff, coords.tolist()):
            v.co = c
        for f in self.faces:
            f.normal_update()
        for v in self.aff:
            v.normal_update()

    def write_bind(self):
        lay = _get_layers(self.bm)
        for v, s, b in zip(self.aff, self.stu.tolist(), self.bind.tolist()):
            v[lay['stu']] = s
            v[lay['bind']] = b


class FFDGroup:
    """1 khung FFD + các đỉnh nó điều khiển (có thể ở nhiều object). Dựng lại từ layer khi cần."""

    def __init__(self, gid):
        self.gid = gid
        self.owner_obj = None
        self.owner_me = None
        self.owner_bm = None
        self.dims = (1, 1, 1)
        self.mode = 'CATMULL'
        self.setvol = False
        self.selbits = 1
        self.cage = []
        self.edges = []
        self.rest = np.zeros((0, 3))
        self.members = []
        self.meshes = {}            # tên mesh -> [obj, me, bm, số đỉnh]
        self.last = None
        self.broken = None
        self.dirty = False
        self.needs_force = True
        self.from_object = False    # tạo từ Object Mode

    # ---------- gộp mọi object (panel / test) ----------
    @property
    def aff(self):
        return [v for m in self.members for v in m.aff]

    @property
    def n_aff(self):
        return sum(len(m.aff) for m in self.members)

    @property
    def stu(self):
        return np.vstack([m.stu for m in self.members]) if self.members else np.zeros((0, 3))

    @property
    def bind(self):
        return np.vstack([m.bind for m in self.members]) if self.members else np.zeros((0, 3))

    def bind_owner(self):
        if not self.members:
            return np.zeros((0, 3))
        return np.vstack([m.owner_coords(m.bind) for m in self.members])

    def aff_coords(self):
        return np.vstack([m.coords() for m in self.members]) if self.members else np.zeros((0, 3))

    def deformed(self, P):
        D = self.disp_grid(P)
        return np.vstack([m.deformed(D) for m in self.members]) if self.members else np.zeros((0, 3))

    # ---------- dữ liệu ----------
    def track(self, obj, me, bm):
        self.meshes[me.name] = [obj, me, bm, len(bm.verts)]

    def recount(self):
        for rec in self.meshes.values():
            rec[3] = len(rec[2].verts)

    def load_cage(self, cage_by_code, dup):
        ijk = [decode(c) for c in cage_by_code]
        dims = tuple(max(x[a] for x in ijk) + 1 for a in range(3))
        if dup or len(cage_by_code) != dims[0] * dims[1] * dims[2]:
            self.broken = "Khung FFD bị mất/thừa điểm (xóa, merge...). Bấm Ctrl+Z hoặc Cancel."
            return
        lay = _get_layers(self.owner_bm)
        self.dims = dims
        self.cage = [None] * len(cage_by_code)
        for c, v in cage_by_code.items():
            i, j, k = decode(c)
            self.cage[flat_index(i, j, k, dims)] = v
        info = self.cage[0][lay['info']]
        self.mode = MODES[info & 3]
        self.setvol = bool(info & INFO_SETVOL)
        self.selbits = (info >> INFO_SEL_SHIFT) & 7 or 1
        self.from_object = bool(info & INFO_FROMOBJ)
        self.rest = np.array([v[lay['bind']][:] for v in self.cage], dtype=np.float64)
        self.edges = grid_edges(dims)

    def is_current(self):
        if self.dirty:
            return False
        try:
            for obj, me, bm, n in self.meshes.values():
                if not me.is_editmode or bmesh.from_edit_mesh(me) is not bm or len(bm.verts) != n:
                    return False
            if self.cage and not (self.cage[0].is_valid and self.cage[-1].is_valid):
                return False
            for m in self.members:
                if m.aff and not (m.aff[0].is_valid and m.aff[-1].is_valid):
                    return False
        except ReferenceError:
            return False
        return True

    def compute_weights(self):
        for m in self.members:
            m.W = _weights(self.mode, self.dims, m.stu) if m.aff else None

    def info_value(self):
        v = MODES.index(self.mode) if self.mode in MODES else 0
        if self.setvol:
            v |= INFO_SETVOL
        v |= (self.selbits & 7) << INFO_SEL_SHIFT
        if self.from_object:
            v |= INFO_FROMOBJ
        return v | (int(self.gid) << INFO_GID_SHIFT)

    def cage_coords(self):
        return np.array([v.co[:] for v in self.cage], dtype=np.float64).reshape(-1, 3)

    def cage_world(self):
        return _apply(_np_mat(self.owner_obj), self.cage_coords())

    def disp_grid(self, P):
        return (np.asarray(P, dtype=np.float64).reshape(-1, 3) - self.rest).reshape(*self.dims, 3)

    def write_info(self):
        lay = _get_layers(self.owner_bm)
        val = self.info_value()
        for v in self.cage:
            v[lay['info']] = val

    def write_bind(self):
        for m in self.members:
            m.write_bind()
        lay = _get_layers(self.owner_bm)
        for v, r in zip(self.cage, self.rest.tolist()):
            v[lay['bind']] = r

    def update_meshes(self, names=None, destructive=False):
        for name, (obj, me, bm, n) in self.meshes.items():
            if names is None or name in names:
                bmesh.update_edit_mesh(me, loop_triangles=True, destructive=destructive)

    def sync(self, force=False, edit=True):
        """Cập nhật mesh theo khung. Trả về True nếu đã ghi mesh."""
        if self.broken or not self.cage:
            return False
        force = force or self.needs_force
        self.needs_force = False
        P = self.cage_coords()
        if not force and self.last is not None and self.last.shape == P.shape and np.array_equal(P, self.last):
            return False
        self.last = P
        if self.setvol:
            return False
        D = self.disp_grid(P)
        changed = set()
        for m in self.members:
            if m.aff:
                m.write(m.deformed(D))
                changed.add(m.me.name)
        if edit and changed:
            self.update_meshes(changed)
        return bool(changed)

    # ---------- thao tác ----------
    def rebind(self, rest_P):
        """Khung rest_P thành khung nghỉ mới, vị trí hiện tại của mesh thành vị trí nghỉ mới."""
        rest_P = np.array(rest_P, dtype=np.float64).reshape(-1, 3)
        G = rest_P.reshape(*self.dims, 3)
        for m in self.members:
            if not m.aff:
                continue
            X = m.coords()
            guess = m.stu if m.stu.shape == X.shape else None
            m.stu, _r = invert_map(self.mode, self.dims, G, m.owner_coords(X), guess=guess)
            m.bind = X
        self.rest = rest_P
        self.compute_weights()
        self.write_bind()
        self.last = None

    def rebuild_cage(self, dims, rest_G, cur_G):
        """Xóa khung cũ, dựng khung mới (dims) với vị trí nghỉ rest_G, vị trí hiện tại cur_G (local chủ)."""
        bm = self.owner_bm
        lay = _get_layers(bm)
        if self.cage:
            bmesh.ops.delete(bm, geom=[v for v in self.cage if v.is_valid], context='VERTS')
        self.dims = tuple(dims)
        info = self.info_value()
        rest = np.asarray(rest_G, dtype=np.float64).reshape(-1, 3)
        cur = np.asarray(cur_G, dtype=np.float64).reshape(-1, 3)
        new = [None] * rest.shape[0]
        for i in range(dims[0]):
            for j in range(dims[1]):
                for k in range(dims[2]):
                    f = flat_index(i, j, k, dims)
                    v = bm.verts.new(cur[f])
                    v[lay['tag']] = code_of(i, j, k)
                    v[lay['info']] = info
                    v[lay['bind']] = rest[f]
                    v.select = False
                    new[f] = v
        self.edges = grid_edges(dims)
        for a, b in self.edges:
            e = bm.edges.new((new[a], new[b]))
            e.select = False
        self.cage = new
        self.rest = rest.copy()
        self.recount()
        self.last = None


def scan_groups(entries):
    """Dựng các nhóm FFD từ layer. entries: [(obj, me, bm)] -> ({gid: FFDGroup}, {tên mesh: gid})."""
    cages = {}      # gid -> (obj, me, bm, {mã: đỉnh}, trùng?)
    affs = {}       # gid -> {tên mesh: (obj, me, bm, [đỉnh])}
    groups = {}
    mesh_gid = {}
    for obj, me, bm in entries:
        lay = _get_layers(bm)
        if any(lay[k] is None for k in ('tag', 'info', 'stu', 'bind')):
            g = FFDGroup(('thiếu', me.name))
            g.broken = "Dữ liệu FFD bị thiếu. Bấm Cancel để dọn."
            g.track(obj, me, bm)
            groups[g.gid] = g
            mesh_gid[me.name] = g.gid
            continue
        tag, info = lay['tag'], lay['info']
        local = {}
        for v in bm.verts:
            t = v[tag]
            if t > 0:
                d, dup = local.setdefault(_cage_gid(v[info]), ({}, [False]))
                if t in d:
                    dup[0] = True
                d[t] = v
            elif t < 0:
                affs.setdefault(-t, {}).setdefault(me.name, (obj, me, bm, []))[3].append(v)
        for gid, (d, dup) in local.items():
            cages[gid] = (obj, me, bm, d, dup[0] or gid in cages)
    for gid in set(cages) | set(affs):
        g = FFDGroup(gid)
        groups[gid] = g
        if gid in cages:
            obj, me, bm, d, dup = cages[gid]
            g.owner_obj, g.owner_me, g.owner_bm = obj, me, bm
            g.track(obj, me, bm)
            mesh_gid[me.name] = gid
            g.load_cage(d, dup)
        else:
            g.broken = "Khung FFD nằm ở object không còn trong Edit Mode. Bấm Cancel hoặc Apply để dọn."
        for name, (obj, me, bm, verts) in affs.get(gid, {}).items():
            g.track(obj, me, bm)
            mesh_gid[me.name] = gid
            lay = _get_layers(bm)
            m = FFDMember(obj, me, bm)
            m.aff = verts
            m.stu = np.array([v[lay['stu']][:] for v in verts], dtype=np.float64).reshape(-1, 3)
            m.bind = np.array([v[lay['bind']][:] for v in verts], dtype=np.float64).reshape(-1, 3)
            m.faces = list({f for v in verts for f in v.link_faces})
            m.set_owner(g.owner_obj)
            g.members.append(m)
        if not g.broken:
            g.compute_weights()
    for obj, me, bm in entries:
        if me.name not in mesh_gid:
            g = FFDGroup(('trống', me.name))
            g.broken = "Khung FFD đã bị xóa. Bấm Ctrl+Z hoặc Cancel."
            g.track(obj, me, bm)
            groups[g.gid] = g
            mesh_gid[me.name] = g.gid
    return groups, mesh_gid


def edit_mesh_objects(context=None):
    ctx = context or bpy.context
    objs = None
    try:
        objs = list(ctx.objects_in_mode_unique_data)
    except Exception:
        objs = None
    if not objs:
        vl = getattr(ctx, "view_layer", None)
        if vl is None:
            return []
        seen = set()
        objs = []
        for o in vl.objects:
            if o.type == 'MESH' and o.mode == 'EDIT' and o.data.name not in seen:
                seen.add(o.data.name)
                objs.append(o)
    return [o for o in objs if o.type == 'MESH' and o.data.is_editmode]


def _ffd_entries(context=None):
    out = []
    for obj in edit_mesh_objects(context):
        me = obj.data
        try:
            bm = bmesh.from_edit_mesh(me)
        except Exception:
            continue
        if has_ffd_layers(bm):
            out.append((obj, me, bm))
    return out


def refresh_groups(context=None):
    """Đảm bảo cache nhóm khớp dữ liệu hiện tại (dựng lại sau undo / đổi topo / vào lại Edit Mode)."""
    entries = _ffd_entries(context)
    names = {me.name for _o, me, _b in entries}
    current = set(MESH_GID) == names
    if current:
        for g in GROUPS.values():
            if not g.is_current():
                current = False
                break
    if not current:
        GROUPS.clear()
        MESH_GID.clear()
        if entries:
            groups, mesh_gid = scan_groups(entries)
            GROUPS.update(groups)
            MESH_GID.update(mesh_gid)
    return entries


def get_session(me, bm=None, context=None):
    """Nhóm FFD mà mesh đang edit tham gia (chủ khung hoặc chỉ có đỉnh bị FFD). None nếu không có."""
    if not me.is_editmode:
        return None
    refresh_groups(context)
    gid = MESH_GID.get(me.name)
    return GROUPS.get(gid) if gid is not None else None


def sessions_in_context(context=None):
    refresh_groups(context)
    return list(GROUPS.values())


def active_group(context):
    obj = getattr(context, "edit_object", None)
    if obj is not None and obj.type == 'MESH':
        g = get_session(obj.data, context=context)
        if g is not None:
            return g
    refresh_groups(context)
    return next(iter(GROUPS.values()), None)


# =====================================================================
# TẠO / KẾT THÚC PHIÊN
# =====================================================================

def _fit_cage(owner_obj, items, counts, orientation, auto_flat, flat_tol, margin, face_normal_w=None):
    """Dựng khung ôm các điểm của nhiều object.

    items: [(obj, Pl (N,3) local, [BMVert])]. Trả về dims, stu (gộp theo thứ tự items), lưới G (local chủ).
    """
    Mo = _np_mat(owner_obj)
    Mo_inv = _inv4(Mo)
    Mw = {id(o): _np_mat(o) for o, _p, _v in items}
    Pw = np.vstack([_apply(Mw[id(o)], Pl) for o, Pl, _v in items])
    space, R = 'OWNER', np.eye(3)
    if orientation == 'GLOBAL':
        space = 'WORLD'
    elif orientation == 'AUTO':
        name, Rw = choose_auto_frame(Pw, _gram_schmidt(Mo[:3, :3]), face_normal_w)
        if name != 'LOCAL':
            space, R = 'WORLD', Rw
    if space == 'OWNER':
        P = np.vstack([_apply(Mo_inv @ Mw[id(o)], Pl) for o, Pl, _v in items])
    else:
        P = Pw
    # Kích thước khung khi vùng chọn chỉ là 1 điểm: theo độ dài cạnh quanh nó (chỉ tính khi cần)
    point_size = 0.25
    if float(np.ptp(P, axis=0).max()) <= 1e-9 * (1.0 + float(np.abs(P).max())):
        lens = []
        for o, _Pl, verts in items:
            L3 = Matrix((Mw[id(o)] if space == 'WORLD' else Mo_inv @ Mw[id(o)])[:3, :3].tolist())
            for v in verts[:1000]:
                for e in v.link_edges:
                    lens.append((L3 @ (e.other_vert(v).co - v.co)).length)
        point_size = max(float(np.mean(lens)) if lens else 0.25, 1e-4)
    dims, stu, G = build_box(P, R, counts, auto_flat=auto_flat, flat_tol=flat_tol, margin=margin,
                             point_size=point_size)
    if space == 'WORLD':
        G = _apply(Mo_inv, G.reshape(-1, 3)).reshape(G.shape)
    return dims, stu, G


def _selected_face_normal_world(items_bm):
    n = np.zeros(3)
    for obj, bm in items_bm:
        nm = np.array(obj.matrix_world.to_3x3().inverted_safe().transposed(), dtype=np.float64)
        acc = Vector((0.0, 0.0, 0.0))
        for f in bm.faces:
            if f.select and not f.hide:
                acc += f.normal * f.calc_area()
        n += nm @ np.array(acc[:], dtype=np.float64)
    return n if np.linalg.norm(n) > 1e-12 else None


def create_group(owner_obj, objs, counts, mode, orientation, auto_flat, flat_tol, margin, selbits,
                 use_all=False, from_object=False):
    """Tạo 1 khung cho các đỉnh đang chọn của objs (khung nằm trong mesh của owner_obj). -> (nhóm, lỗi).

    use_all: lấy TOÀN BỘ đỉnh (kể cả đang ẩn) — dùng khi tạo từ Object Mode (khung bao trọn object).
    """
    bms = []
    for obj in objs:
        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        if has_ffd_layers(bm):
            g = get_session(me)
            if g is not None and not g.broken and g.cage:
                return None, f"'{obj.name}' đang có khung FFD — bấm Apply hoặc Cancel trước."
            _finish_bm(bm, restore=True)
            MESH_GID.pop(me.name, None)
        bms.append((obj, bm))
    # Tạo layer TRƯỚC khi giữ tham chiếu đỉnh (thêm layer làm mất hiệu lực tham chiếu cũ)
    lays = [_get_layers(bm, create=True) for _o, bm in bms]
    sel = [[v for v in bm.verts if use_all or (v.select and not v.hide)] for _o, bm in bms]
    keep = [i for i in range(len(bms)) if sel[i]]
    for i in range(len(bms)):
        if i not in keep:
            _remove_layers(bms[i][1])
    if not keep:
        return None, "Chưa chọn điểm / cạnh / mặt nào."
    objs_k = [bms[i][0] for i in keep]
    if owner_obj not in objs_k:
        owner_obj = objs_k[0]

    items = []
    for i in keep:
        obj = bms[i][0]
        items.append((obj, np.array([v.co[:] for v in sel[i]], dtype=np.float64).reshape(-1, 3), sel[i]))
    fn = _selected_face_normal_world([(bms[i][0], bms[i][1]) for i in keep])
    dims, stu, G = _fit_cage(owner_obj, items, counts, orientation, auto_flat, flat_tol, margin, fn)

    g = FFDGroup(_new_gid())
    g.mode = mode
    g.selbits = selbits
    g.from_object = from_object
    g.needs_force = False
    off = 0
    for n_i, i in enumerate(keep):
        obj, bm = bms[i]
        lay = lays[i]
        verts = sel[i]
        Pl = items[n_i][1]
        st_o = stu[off:off + len(verts)]
        off += len(verts)
        for v in bm.verts:
            v[lay['vsel']] = 1 if v.select else 0
        for e in bm.edges:
            e[lay['esel']] = 1 if e.select else 0
        for f in bm.faces:
            f[lay['fsel']] = 1 if f.select else 0
        for v, s in zip(verts, st_o.tolist()):
            v[lay['tag']] = -g.gid
            v[lay['stu']] = s
            v[lay['bind']] = v.co
            v[lay['orig']] = v.co
        for f in bm.faces:
            f.select = False
        for e in bm.edges:
            e.select = False
        for v in bm.verts:
            v.select = False
        bm.select_history.clear()
        m = FFDMember(obj, obj.data, bm)
        m.aff = verts
        m.stu = st_o.copy()
        m.bind = Pl.copy()
        m.faces = list({f for v in verts for f in v.link_faces})
        m.set_owner(owner_obj)
        g.members.append(m)
        g.track(obj, obj.data, bm)
        if obj == owner_obj:
            g.owner_obj, g.owner_me, g.owner_bm = obj, obj.data, bm
    g.rebuild_cage(dims, G, G)
    g.compute_weights()
    g.write_info()
    g.update_meshes(destructive=True)
    g.recount()
    g.last = g.cage_coords()
    GROUPS[g.gid] = g
    for name in g.meshes:
        MESH_GID[name] = g.gid
    return g, None


def _finish_bm(bm, restore, _unused=None):
    """Kết thúc phiên trên 1 mesh: (restore -> trả đỉnh về ban đầu), xóa khung + layer, khôi phục vùng chọn."""
    lay = _get_layers(bm)
    tag = lay['tag']
    if tag is not None:
        cage = []
        for v in bm.verts:
            t = v[tag]
            if t > 0:
                cage.append(v)
            elif t < 0 and restore and lay['orig'] is not None:
                v.co = v[lay['orig']]
        if cage:
            bmesh.ops.delete(bm, geom=cage, context='VERTS')
        for f in bm.faces:
            f.select = bool(lay['fsel'] is not None and f[lay['fsel']])
        for e in bm.edges:
            e.select = bool(lay['esel'] is not None and e[lay['esel']])
        vsel = lay['vsel']
        for v in bm.verts:
            v.select = bool(v[vsel]) if vsel is not None else bool(v[tag] < 0)
    bm.select_history.clear()
    _remove_layers(bm)
    bm.normal_update()


def _restore_select_mode(context, selbits):
    if not selbits:
        return
    try:
        ts = context.scene.tool_settings
        want = (bool(selbits & 1), bool(selbits & 2), bool(selbits & 4))
        if not any(want) or tuple(ts.mesh_select_mode) == want:
            return
        objs = edit_mesh_objects(context)
        # đổi select mode làm Blender chuyển đổi vùng chọn -> khôi phục lại vùng chọn sau đó
        saved = []
        for obj in objs:
            bm = bmesh.from_edit_mesh(obj.data)
            saved.append((obj, [v.select for v in bm.verts], [e.select for e in bm.edges],
                          [f.select for f in bm.faces]))
        ts.mesh_select_mode = want
        for obj, vs, es, fs in saved:
            bm = bmesh.from_edit_mesh(obj.data)
            for v, x in zip(bm.verts, vs):
                v.select = x
            for e, x in zip(bm.edges, es):
                e.select = x
            for f, x in zip(bm.faces, fs):
                f.select = x
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    except Exception:
        pass


def finish_sessions(context, restore):
    """Apply (restore=False) hoặc Cancel (restore=True) mọi khung FFD đang có."""
    refresh_groups(context)
    groups = list(GROUPS.values())
    if not groups:
        return 0
    act = active_group(context)
    order = ([act] if act is not None else []) + [g for g in groups if g is not act]
    selbits = next((g.selbits for g in order if not g.broken), None)
    back_to_object = any(g.from_object for g in groups if not g.broken)
    if not restore:
        for g in groups:
            if not g.broken and g.cage:
                try:
                    g.sync(force=True)
                except ReferenceError:
                    pass
    done = set()
    for g in groups:
        for name, (obj, me, bm, _n) in g.meshes.items():
            if name in done:
                continue
            done.add(name)
            _finish_bm(bm, restore)
            bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
    GROUPS.clear()
    MESH_GID.clear()
    _restore_select_mode(context, selbits)
    if back_to_object:
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
        except RuntimeError:
            pass
    return len(done)


def _thicken_flat_axes(R_new, P_new, dims, old_dims):
    """Trục vừa tăng từ 1 điểm lên nhiều điểm (khung đang phẳng) -> cho độ dày để các lớp không trùng nhau."""
    nu, nv, nw = dims
    G = R_new.reshape(nu, nv, nw, 3)
    pts = G.reshape(-1, 3)
    size = float(np.ptp(pts, axis=0).max()) if pts.shape[0] > 1 else 0.0
    dirs = [None, None, None]
    thick = []
    for a in range(3):
        if dims[a] > 1:
            spread = float(np.linalg.norm(np.take(G, -1, axis=a) - np.take(G, 0, axis=a), axis=-1).max())
            if spread > 1e-6 * max(size, 1e-12):
                dirs[a] = _unit((np.take(G, -1, axis=a) - np.take(G, 0, axis=a)).reshape(-1, 3).mean(axis=0))
            else:
                thick.append(a)
    if not thick:
        return R_new, P_new
    known = [d for d in dirs if d is not None]
    for a in thick:
        if len(known) >= 2:
            d = _unit(np.cross(known[0], known[1]))
        elif len(known) == 1:
            d = _perp(known[0])
        else:
            d = np.eye(3)[a]
        dirs[a] = d
        known.append(d)
    T = 0.2 * size if size > 1e-9 else 0.25
    Rg = R_new.reshape(nu, nv, nw, 3).copy()
    Pg = P_new.reshape(nu, nv, nw, 3).copy()
    for a in thick:
        gp = grid_params(dims[a]) - 0.5
        shape = [1, 1, 1, 1]
        shape[a] = dims[a]
        off = (gp.reshape(shape[:3] + [1])) * T * dirs[a].reshape(1, 1, 1, 3)
        Rg += off
        Pg += off
    return Rg.reshape(-1, 3), Pg.reshape(-1, 3)


def resample_group(g, new_dims, new_mode):
    """Đổi số điểm / kiểu nội suy, giữ hình dạng khung (và biến dạng) gần nhất có thể."""
    new_dims = tuple(max(1, min(MAX_POINTS, int(n))) for n in new_dims)
    if new_dims == tuple(g.dims) and new_mode == g.mode:
        return False
    old_dims = g.dims
    A = [fit_matrix(g.mode, old_dims[a], new_mode, new_dims[a]) for a in range(3)]
    Rg = g.rest.reshape(*old_dims, 3)
    Pg = g.cage_coords().reshape(*old_dims, 3)
    R_new = tensor_apply(A[0], A[1], A[2], Rg).reshape(-1, 3)
    P_new = tensor_apply(A[0], A[1], A[2], Pg).reshape(-1, 3)
    R_new, P_new = _thicken_flat_axes(R_new, P_new, new_dims, old_dims)
    g.mode = new_mode
    g.rebuild_cage(new_dims, R_new, P_new)
    G = R_new.reshape(*new_dims, 3)
    for m in g.members:
        if m.aff:
            m.stu, _r = invert_map(new_mode, new_dims, G, m.owner_coords(m.bind), guess=m.stu)
    g.compute_weights()
    g.write_bind()
    g.write_info()
    g.sync(force=True)
    g.update_meshes(destructive=True)
    return True


def _grid_axis_dirs(G, dims):
    """Hướng (đơn vị) 3 trục U/V/W của lưới khung. Trục chỉ có 1 lớp điểm suy ra từ 2 trục còn lại nếu được."""
    G = np.asarray(G, dtype=np.float64).reshape(*dims, 3)
    dirs = [None, None, None]
    for a in range(3):
        if dims[a] > 1:
            d = (np.take(G, -1, axis=a) - np.take(G, 0, axis=a)).reshape(-1, 3).mean(axis=0)
            if np.linalg.norm(d) > 1e-12:
                dirs[a] = _unit(d)
    known = [a for a in range(3) if dirs[a] is not None]
    if len(known) == 2:
        miss = [a for a in range(3) if a not in known][0]
        dirs[miss] = _unit(np.cross(dirs[known[0]], dirs[known[1]]))
    return dirs


def refit_group(g, settings, orientation=None):
    """Dựng lại khung hộp ôm sát hình dạng hiện tại của vùng FFD (giữ biến dạng đang có).

    orientation: None = theo panel; 'AUTO' / 'LOCAL' / 'GLOBAL' (GLOBAL = khung thẳng theo trục World).
    Số điểm mỗi trục được giữ theo trục cũ cùng hướng nhất (khung 4x3x2 vẫn là 4x3x2 sau khi xoay thẳng).
    """
    if g.broken or not g.members:
        return False
    g.sync()
    items = [(m.obj, m.coords(), m.aff) for m in g.members if m.aff]
    if not items:
        return False
    orient = orientation or settings.orientation
    counts = [settings.points_u, settings.points_v, settings.points_w]
    if g.cage:
        _d, _s, G1 = _fit_cage(g.owner_obj, items, (2, 2, 2), orient, False, settings.flat_tolerance, 0.0)
        new_dirs = _grid_axis_dirs(G1, (2, 2, 2))
        old_dirs = _grid_axis_dirs(g.rest, g.dims)
        for b in range(3):
            if new_dirs[b] is None:
                continue
            best = None
            for a in range(3):
                if old_dirs[a] is None:
                    continue
                c = abs(float(np.dot(new_dirs[b], old_dirs[a])))
                if best is None or c > best[0]:
                    best = (c, a)
            if best is not None and g.dims[best[1]] > 1:
                counts[b] = g.dims[best[1]]
    dims, stu, G = _fit_cage(g.owner_obj, items, counts, orient, settings.auto_flat,
                             settings.flat_tolerance, settings.padding)
    g.setvol = False
    g.rebuild_cage(dims, G, G)
    off = 0
    for m in g.members:
        if not m.aff:
            continue
        n = len(m.aff)
        m.stu = stu[off:off + n].copy()
        m.bind = m.coords()
        off += n
    g.compute_weights()
    g.write_bind()
    g.write_info()
    g.update_meshes(destructive=True)
    g.last = g.cage_coords()
    return True


def _axis_is_flat(g, a):
    """Khung có 1 lớp điểm theo trục a và vùng mesh cũng không có độ dày theo trục đó."""
    if g.dims[a] != 1 or not g.members:
        return g.dims[a] == 1
    G = g.rest.reshape(*g.dims, 3)
    others = [b for b in range(3) if b != a and g.dims[b] > 1]
    if len(others) == 2:
        d1 = (np.take(G, -1, axis=others[0]) - np.take(G, 0, axis=others[0])).reshape(-1, 3).mean(axis=0)
        d2 = (np.take(G, -1, axis=others[1]) - np.take(G, 0, axis=others[1])).reshape(-1, 3).mean(axis=0)
        n = _unit(np.cross(d1, d2))
        h = g.bind_owner() @ n
        size = float(np.ptp(g.rest, axis=0).max()) or 1.0
        return float(np.ptp(h)) <= 0.02 * size
    return True


# =====================================================================
# CHỈ CHỌN ĐIỂM KHUNG + TỰ APPLY KHI RỜI EDIT MODE
# =====================================================================

def enforce_cage_selection(g):
    """Trong lúc có khung chỉ cho chọn điểm khung (như sub-object Control Points của FFD Max).

    * Bấm A / box select (kể cả X-Ray) -> chỉ còn lại điểm khung -> G/R/S luôn tác động lên khung.
    * Khung ôm sát nên điểm khung hay TRÙNG đỉnh mesh (góc hộp, cực quả cầu...): click trúng đỉnh mesh
      (của bất kỳ object nào trong nhóm) thì chuyển vùng chọn sang điểm khung trùng chỗ đó (kể cả active).
    Trả về True nếu đã đổi vùng chọn.
    """
    if g.broken or not g.cage or g.owner_me is None:
        return False
    owner = g.owner_me.name
    picked = []
    act_w = None
    changed = set()
    for name, (obj, me, bm, _n) in g.meshes.items():
        try:
            total = me.total_vert_sel
        except Exception:
            continue
        n_cage = sum(1 for v in g.cage if v.select) if name == owner else 0
        if total <= n_cage:
            continue
        tag = bm.verts.layers.int.get(L_TAG)
        if tag is None:
            continue
        M = _np_mat(obj)
        pts = [v.co[:] for v in bm.verts if v.select and v[tag] <= 0]
        if pts:
            picked.append(_apply(M, pts))
        act = bm.select_history.active
        if isinstance(act, bmesh.types.BMVert) and act[tag] <= 0:
            act_w = _apply(M, [act.co[:]])[0]
        for f in bm.faces:
            if f.select:
                f.select = False
        for e in bm.edges:
            if e.select:
                a, b = e.verts
                if a[tag] <= 0 or b[tag] <= 0:
                    e.select = False
        for v in bm.verts:
            if v.select and v[tag] <= 0:
                v.select = False
        for h in list(bm.select_history):
            if not isinstance(h, bmesh.types.BMVert) or h[tag] <= 0:
                bm.select_history.remove(h)
        changed.add(name)
    if not changed:
        return False

    if picked:
        Pw = g.cage_world()
        size = float(np.ptp(Pw, axis=0).max()) if Pw.shape[0] > 1 else 0.0
        tol = max(1e-4 * size, 1e-6)
        kd = kdtree.KDTree(len(g.cage))
        for i, p in enumerate(Pw.tolist()):
            kd.insert(p, i)
        kd.balance()
        targets = set()
        for co in np.vstack(picked).tolist():
            _c, i, d = kd.find(co)
            if i is not None and d <= tol:
                targets.add(i)
        act_target = None
        if act_w is not None:
            _c, i, d = kd.find(act_w.tolist())
            if i is not None and d <= tol:
                act_target = i
        if targets:
            for i in targets:
                g.cage[i].select = True
            for a, b in g.edges:
                va, vb = g.cage[a], g.cage[b]
                if va.select and vb.select:
                    e = g.owner_bm.edges.get((va, vb))
                    if e is not None and not e.select:
                        e.select = True
            if act_target is not None:
                v = g.cage[act_target]
                g.owner_bm.select_history.discard(v)
                g.owner_bm.select_history.add(v)
            changed.add(owner)
    for name in changed:
        bmesh.update_edit_mesh(g.meshes[name][1], loop_triangles=False, destructive=False)
    return True


def _object_for_mesh(me):
    try:
        for o in bpy.context.view_layer.objects:
            if o.data == me:
                return o
    except Exception:
        pass
    for o in bpy.data.objects:
        if o.data == me:
            return o
    return None


def finalize_object_mode(meshes):
    """Mesh còn khung FFD nhưng đã rời Edit Mode -> tự Apply (không để khung tạm kẹt lại trong mesh)."""
    entries = []
    for me in meshes:
        if me is None or me.is_editmode or me.attributes.get(L_TAG) is None:
            continue
        bm = bmesh.new()
        bm.from_mesh(me)
        entries.append((_object_for_mesh(me), me, bm))
    if not entries:
        return 0
    selbits = None
    try:
        groups, _mg = scan_groups(entries)
        for g in groups.values():
            if not g.broken and g.cage and not g.setvol:
                g.sync(force=True, edit=False)
            if not g.broken and selbits is None:
                selbits = g.selbits
        for _obj, me, bm in entries:
            _finish_bm(bm, restore=False)
            bm.to_mesh(me)
            me.update()
            print(f"[FFD Cage] '{me.name}' rời Edit Mode khi còn khung -> đã tự Apply")
    finally:
        for _o, _m, bm in entries:
            bm.free()
    if selbits:
        try:
            ts = bpy.context.scene.tool_settings
            ts.mesh_select_mode = (bool(selbits & 1), bool(selbits & 2), bool(selbits & 4))
        except Exception:
            pass
    return len(entries)


# =====================================================================
# TIMER + HANDLER
# =====================================================================

def process_all(force=False):
    """Đồng bộ mọi khung FFD đang edit. Trả về True nếu có khung đang hoạt động."""
    global _TRACKED
    before = set(MESH_GID)      # gồm cả khung vừa tạo mà timer chưa kịp thấy
    refresh_groups()
    for g in list(GROUPS.values()):
        try:
            enforce_cage_selection(g)
            g.sync(force=force)
        except ReferenceError:
            g.dirty = True
    live = set(MESH_GID)
    gone = (_TRACKED | before | _WATCH) - live
    _WATCH.clear()
    _TRACKED = live
    if gone:
        meshes = [bpy.data.meshes.get(n) for n in gone]
        meshes = [m for m in meshes if m is not None and not m.is_editmode]
        if meshes:
            try:
                finalize_object_mode(meshes)
            except Exception:
                traceback.print_exc()
    return bool(GROUPS)


def _ffd_timer():
    try:
        active = process_all()
    except Exception:
        msg = traceback.format_exc()
        if msg != _LAST_ERROR[0]:
            _LAST_ERROR[0] = msg
            print("[FFD Cage]", msg)
        active = False
    return (1.0 / 60.0) if active else 0.25


@persistent
def _on_undo_redo(*_args):
    for g in GROUPS.values():
        g.dirty = True


@persistent
def _on_load(*_args):
    GROUPS.clear()
    MESH_GID.clear()
    _TRACKED.clear()
    _WATCH.clear()
    for me in bpy.data.meshes:
        try:
            if me.attributes.get(L_TAG) is not None:
                _WATCH.add(me.name)
        except Exception:
            pass


# =====================================================================
# VẼ KHUNG (OVERLAY)
# =====================================================================

_DRAW_HANDLES = []


def _uniform_shader():
    try:
        return gpu.shader.from_builtin('UNIFORM_COLOR')
    except Exception:
        return gpu.shader.from_builtin('3D_UNIFORM_COLOR')


def _polyline_shader():
    try:
        return gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    except Exception:
        return None


def cage_draw_data(objs=None):
    """Dữ liệu vẽ khung (tọa độ World): list (màu, các cặp điểm cạnh, điểm thường, điểm đang chọn)."""
    out = []
    for g in list(GROUPS.values()):
        if g.broken or not g.cage or g.owner_obj is None:
            continue
        try:
            if not (g.cage[0].is_valid and g.cage[-1].is_valid):
                continue
            mw = g.owner_obj.matrix_world
            pts = [(mw @ v.co)[:] for v in g.cage]
            sel = [v.select for v in g.cage]
        except ReferenceError:
            continue
        col = (0.25, 0.8, 1.0, 0.95) if g.setvol else (1.0, 0.55, 0.1, 0.95)
        lines = []
        for a, b in g.edges:
            lines.append(pts[a])
            lines.append(pts[b])
        unsel = [p for p, x in zip(pts, sel) if not x]
        chosen = [p for p, x in zip(pts, sel) if x]
        out.append((col, lines, unsel, chosen))
    return out


def _draw_cage_3d():
    if not GROUPS or bpy.app.background:
        return
    try:
        data = cage_draw_data()
    except Exception:
        return
    if not data:
        return
    shader = _uniform_shader()
    poly = _polyline_shader()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')
    vp = gpu.state.viewport_get()
    for col, lines, unsel, chosen in data:
        if lines:
            if poly is not None:
                poly.bind()
                poly.uniform_float("viewportSize", (float(vp[2]), float(vp[3])))
                poly.uniform_float("lineWidth", 2.0)
                poly.uniform_float("color", col)
                batch_for_shader(poly, 'LINES', {"pos": lines}).draw(poly)
            else:
                shader.bind()
                gpu.state.line_width_set(2.0)
                shader.uniform_float("color", col)
                batch_for_shader(shader, 'LINES', {"pos": lines}).draw(shader)
        shader.bind()
        if unsel:
            gpu.state.point_size_set(8.0)
            shader.uniform_float("color", (col[0] * 0.8, col[1] * 0.8, col[2] * 0.8, 1.0))
            batch_for_shader(shader, 'POINTS', {"pos": unsel}).draw(shader)
        if chosen:
            gpu.state.point_size_set(10.0)
            shader.uniform_float("color", (1.0, 0.95, 0.35, 1.0))
            batch_for_shader(shader, 'POINTS', {"pos": chosen}).draw(shader)
    gpu.state.point_size_set(1.0)
    gpu.state.line_width_set(1.0)
    gpu.state.blend_set('NONE')


def _draw_cage_text():
    if not GROUPS or bpy.app.background:
        return
    ctx = bpy.context
    obj = getattr(ctx, "edit_object", None)
    if obj is None or obj.type != 'MESH':
        return
    gid = MESH_GID.get(obj.data.name)
    g = GROUPS.get(gid) if gid is not None else next(iter(GROUPS.values()), None)
    if g is None:
        return
    try:
        scale = ctx.preferences.system.ui_scale
    except Exception:
        scale = 1.0
    font = 0
    try:
        blf.size(font, int(13 * scale))
    except TypeError:
        blf.size(font, int(13 * scale), 72)
    x = int(20 * scale)
    y = int(60 * scale)
    if g.broken:
        lines = [((1.0, 0.35, 0.3, 1.0), "FFD: " + g.broken)]
    elif g.setvol:
        lines = [((0.35, 0.85, 1.0, 1.0), "FFD · SET VOLUME — chỉnh khung tự do, mesh KHÔNG bị biến dạng"),
                 ((0.8, 0.8, 0.8, 0.9), "Bấm Set Volume lần nữa để quay lại chế độ biến dạng")]
    else:
        n_obj = len(g.members)
        objs_txt = f", {n_obj} object" if n_obj > 1 else ""
        lines = [((1.0, 0.65, 0.25, 1.0),
                  f"FFD {g.dims[0]}×{g.dims[1]}×{g.dims[2]} · {MODE_LABEL.get(g.mode, g.mode)} — "
                  f"chọn điểm khung rồi G / R / S để biến dạng ({g.n_aff} đỉnh{objs_txt})"),
                 ((0.8, 0.8, 0.8, 0.9), "A = chọn cả khung · Alt+Z (X-Ray) để chọn điểm bị mesh che"),
                 ((0.8, 0.8, 0.8, 0.9), "Apply để giữ kết quả · Cancel để trả lại như cũ"
                  + (" · xong tự về Object Mode (Tab = Apply)" if g.from_object else ""))]
    for col, text in lines:
        blf.color(font, *col)
        blf.position(font, x, y, 0)
        blf.draw(font, text)
        y -= int(18 * scale)


# =====================================================================
# OPERATORS
# =====================================================================

def _poll_session(context):
    if context.mode != 'EDIT_MESH':
        return False
    for obj in edit_mesh_objects(context):
        try:
            if has_ffd_layers(bmesh.from_edit_mesh(obj.data)):
                return True
        except Exception:
            pass
    return False


def _select_mode_bits(context):
    m = context.scene.tool_settings.mesh_select_mode
    return (1 if m[0] else 0) | (2 if m[1] else 0) | (4 if m[2] else 0)


def _enter_edit_from_object(context):
    """Object Mode -> Edit Mode cho các object mesh đang chọn. Trả về (danh sách object có đỉnh, lỗi)."""
    vl = context.view_layer
    meshes = [o for o in context.selected_objects if o.type == 'MESH']
    if not meshes:
        return [], "Chọn ít nhất 1 object mesh."
    if vl.objects.active not in meshes:
        vl.objects.active = meshes[0]
    try:
        bpy.ops.object.mode_set(mode='EDIT')
    except RuntimeError as ex:
        return [], f"Không vào được Edit Mode: {ex}"
    objs = []
    seen = set()
    for o in meshes:
        me = o.data
        if not me.is_editmode or me.name in seen:
            continue
        seen.add(me.name)
        if len(bmesh.from_edit_mesh(me).verts):
            objs.append(o)
    if not objs:
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
        except RuntimeError:
            pass
        return [], "Object đang chọn không có đỉnh nào."
    return objs, None


class MESH_OT_n_ffd_create(bpy.types.Operator):
    """Tạo khung FFD: Edit Mode = ôm vùng đang chọn (Vertex / Edge / Face); Object Mode = bao trọn các object đang chọn"""
    bl_idname = "mesh.n_ffd_create"
    bl_label = "FFD"
    bl_options = {'REGISTER', 'UNDO'}

    # SKIP_SAVE: không nhớ giá trị lần trước -> luôn lấy theo thông số trong panel (scene)
    points_u: IntProperty(name="Điểm U (X)", default=3, min=1, max=MAX_POINTS, options={'SKIP_SAVE'})
    points_v: IntProperty(name="Điểm V (Y)", default=3, min=1, max=MAX_POINTS, options={'SKIP_SAVE'})
    points_w: IntProperty(name="Điểm W (Z)", default=3, min=1, max=MAX_POINTS, options={'SKIP_SAVE'})
    interp_mode: EnumProperty(name="Nội suy", items=MODE_ITEMS, default='CATMULL', options={'SKIP_SAVE'})
    orientation: EnumProperty(name="Hướng khung", items=ORIENT_ITEMS, default='AUTO', options={'SKIP_SAVE'})
    padding: FloatProperty(name="Nới khung", default=0.0, min=0.0, max=0.5, subtype='FACTOR', options={'SKIP_SAVE'},
                           description="Nới thêm quanh vùng chọn (tỷ lệ theo chiều lớn nhất). 0 = khung ôm sát")
    auto_flat: BoolProperty(name="Tự làm phẳng", default=True, options={'SKIP_SAVE'},
                            description="Vùng chọn phẳng / thẳng hàng: trục không có độ dày chỉ dùng 1 lớp điểm")
    flat_tolerance: FloatProperty(name="Ngưỡng phẳng", default=0.01, min=0.0, max=0.2, subtype='FACTOR',
                                  options={'SKIP_SAVE'},
                                  description="Trục dày dưới tỷ lệ này (so với chiều lớn nhất) được coi là phẳng")
    shared: BoolProperty(name="1 khung chung", default=True, options={'SKIP_SAVE'},
                         description="Nhiều object đang edit: bật = 1 khung chung ôm tất cả, tắt = mỗi object 1 khung")

    _SETTING_NAMES = ("points_u", "points_v", "points_w", "interp_mode", "orientation",
                      "padding", "auto_flat", "flat_tolerance", "shared")

    @classmethod
    def poll(cls, context):
        if context.mode == 'EDIT_MESH':
            return True
        return context.mode == 'OBJECT' and any(o.type == 'MESH' for o in context.selected_objects)

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(self, "points_u", text="U")
        row.prop(self, "points_v", text="V")
        row.prop(self, "points_w", text="W")
        layout.prop(self, "interp_mode")
        layout.prop(self, "orientation")
        layout.prop(self, "padding")
        row = layout.row(align=True)
        row.prop(self, "auto_flat")
        sub = row.row(align=True)
        sub.active = self.auto_flat
        sub.prop(self, "flat_tolerance", text="Ngưỡng")
        if len(edit_mesh_objects(context)) > 1:
            layout.prop(self, "shared", text="1 khung chung cho mọi object")
        for g in list(GROUPS.values()):
            if not g.broken and g.cage:
                txt = f"Khung thật: {g.dims[0]} × {g.dims[1]} × {g.dims[2]} · {g.n_aff} đỉnh"
                if len(g.members) > 1:
                    txt += f" · {len(g.members)} object"
                layout.label(text=txt, icon='MOD_LATTICE')

    def execute(self, context):
        st = getattr(context.scene, "n_ffd_settings", None)
        if st is not None:
            # Thông số nào nút bấm / redo panel không đặt -> lấy theo panel (scene)
            for name in self._SETTING_NAMES:
                if not self.properties.is_property_set(name):
                    setattr(self, name, getattr(st, name))
            for name in self._SETTING_NAMES:
                setattr(st, name, getattr(self, name))
        selbits = _select_mode_bits(context)
        from_object = context.mode == 'OBJECT'
        if from_object:
            # Object Mode: vào Edit Mode các object mesh đang chọn, khung bao trọn toàn bộ object
            objs, err = _enter_edit_from_object(context)
            if err:
                self.report({'WARNING'}, err)
                return {'CANCELLED'}
        else:
            objs = []
            for obj in edit_mesh_objects(context):
                bm = bmesh.from_edit_mesh(obj.data)
                if any(v.select and not v.hide for v in bm.verts):
                    objs.append(obj)
        if not objs:
            self.report({'WARNING'}, "Chưa chọn điểm / cạnh / mặt nào.")
            return {'CANCELLED'}
        act_obj = bpy.context.view_layer.objects.active
        active = act_obj if act_obj in objs else objs[0]
        batches = [objs] if self.shared else [[o] for o in objs]
        made = 0
        errors = []
        counts = (self.points_u, self.points_v, self.points_w)
        for batch in batches:
            owner = active if active in batch else batch[0]
            try:
                g, err = create_group(owner, batch, counts, self.interp_mode, self.orientation,
                                      self.auto_flat, self.flat_tolerance, self.padding, selbits,
                                      use_all=from_object, from_object=from_object)
            except Exception as ex:
                traceback.print_exc()
                g, err = None, f"Lỗi tạo khung: {ex}"
            if err:
                errors.append(err)
            if g is not None:
                made += 1
        if not made:
            if from_object:
                try:
                    bpy.ops.object.mode_set(mode='OBJECT')
                except RuntimeError:
                    pass
            self.report({'WARNING'}, errors[0] if errors else "Chưa chọn điểm / cạnh / mặt nào.")
            return {'CANCELLED'}
        if tuple(context.scene.tool_settings.mesh_select_mode) != (True, False, False):
            context.scene.tool_settings.mesh_select_mode = (True, False, False)
        _ensure_timer()
        if errors:
            self.report({'WARNING'}, errors[0])
        return {'FINISHED'}


class MESH_OT_n_ffd_apply(bpy.types.Operator):
    """Giữ biến dạng hiện tại, xóa khung FFD"""
    bl_idname = "mesh.n_ffd_apply"
    bl_label = "Apply FFD"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _poll_session(context)

    def execute(self, context):
        finish_sessions(context, restore=False)
        return {'FINISHED'}


class MESH_OT_n_ffd_cancel(bpy.types.Operator):
    """Hủy FFD: trả mesh về như trước khi tạo khung"""
    bl_idname = "mesh.n_ffd_cancel"
    bl_label = "Cancel FFD"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _poll_session(context)

    def execute(self, context):
        finish_sessions(context, restore=True)
        return {'FINISHED'}


class MESH_OT_n_ffd_reset(bpy.types.Operator):
    """Đưa khung về hình dạng nghỉ (mesh về trạng thái lúc gắn khung)"""
    bl_idname = "mesh.n_ffd_reset"
    bl_label = "Reset khung"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _poll_session(context)

    def execute(self, context):
        for g in sessions_in_context(context):
            if g.broken or not g.cage:
                continue
            for v, r in zip(g.cage, g.rest.tolist()):
                v.co = r
            g.sync(force=True)
            g.update_meshes()
        return {'FINISHED'}


class MESH_OT_n_ffd_set_volume(bpy.types.Operator):
    """Set Volume: chỉnh khung (move / xoay / scale / từng điểm) mà KHÔNG làm biến dạng mesh.
Tắt đi thì hình khung hiện tại thành khung gốc mới"""
    bl_idname = "mesh.n_ffd_set_volume"
    bl_label = "Set Volume"
    bl_options = {'REGISTER', 'UNDO'}

    state: EnumProperty(items=[('TOGGLE', "Toggle", ""), ('ON', "On", ""), ('OFF', "Off", "")],
                        default='TOGGLE', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return _poll_session(context)

    def execute(self, context):
        groups = [g for g in sessions_in_context(context) if not g.broken and g.cage]
        if not groups:
            return {'CANCELLED'}
        act = active_group(context)
        ref = act if act in groups else groups[0]
        want = (not ref.setvol) if self.state == 'TOGGLE' else (self.state == 'ON')
        for g in groups:
            if want == g.setvol:
                continue
            if want:
                g.sync()    # mesh bắt kịp khung trước khi đóng băng
            else:
                # Thoát Set Volume: khung hiện tại = khung nghỉ mới, mesh hiện tại = vị trí nghỉ mới
                g.rebind(g.cage_coords())
            g.setvol = want
            g.write_info()
            g.last = None
            g.update_meshes()
        return {'FINISHED'}


class MESH_OT_n_ffd_refit(bpy.types.Operator):
    """Dựng lại khung hộp ôm sát hình dạng hiện tại của vùng FFD (giữ biến dạng đang có)"""
    bl_idname = "mesh.n_ffd_refit"
    bl_label = "Fit lại khung"
    bl_options = {'REGISTER', 'UNDO'}

    orientation: EnumProperty(
        name="Hướng khung",
        items=[('SETTING', "Theo panel", "Dùng hướng khung đang chọn trong panel")] + ORIENT_ITEMS,
        default='SETTING', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return _poll_session(context)

    @classmethod
    def description(cls, context, properties):
        o = properties.orientation
        if o == 'GLOBAL':
            return ("Dựng lại khung THẲNG theo trục World (X/Y/Z thế giới), ôm sát vùng FFD.\n"
                    "Mesh giữ nguyên, số điểm giữ nguyên theo hướng tương ứng")
        if o == 'LOCAL':
            return ("Dựng lại khung thẳng theo trục Local của object (object active nếu khung chung).\n"
                    "Mesh giữ nguyên, số điểm giữ nguyên theo hướng tương ứng")
        if o == 'AUTO':
            return "Dựng lại khung theo hướng tự động ôm sát nhất (giữ biến dạng đang có)"
        return "Dựng lại khung hộp ôm sát hình dạng hiện tại của vùng FFD (giữ biến dạng đang có)"

    def execute(self, context):
        st = context.scene.n_ffd_settings
        orient = None if self.orientation == 'SETTING' else self.orientation
        done = False
        for g in sessions_in_context(context):
            done |= refit_group(g, st, orient)
        return {'FINISHED'} if done else {'CANCELLED'}


class MESH_OT_n_ffd_resample(bpy.types.Operator):
    """Đổi số điểm khung / kiểu nội suy (giữ hình dạng đang kéo gần nhất có thể)"""
    bl_idname = "mesh.n_ffd_resample"
    bl_label = "Đổi số điểm FFD"
    bl_options = {'REGISTER', 'UNDO'}

    axis: IntProperty(default=-1, min=-1, max=2, options={'SKIP_SAVE'})
    delta: IntProperty(default=0, options={'SKIP_SAVE'})
    preset: IntProperty(default=0, min=0, max=MAX_POINTS, options={'SKIP_SAVE'})
    points_u: IntProperty(name="U", default=0, min=0, max=MAX_POINTS, options={'SKIP_SAVE'})
    points_v: IntProperty(name="V", default=0, min=0, max=MAX_POINTS, options={'SKIP_SAVE'})
    points_w: IntProperty(name="W", default=0, min=0, max=MAX_POINTS, options={'SKIP_SAVE'})
    interpolation: EnumProperty(name="Nội suy", items=[('KEEP', "Giữ nguyên", "")] + MODE_ITEMS,
                                default='KEEP', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return _poll_session(context)

    def execute(self, context):
        changed = False
        for g in sessions_in_context(context):
            if g.broken or not g.cage:
                continue
            dims = list(g.dims)
            if self.preset > 0:
                for a in range(3):
                    if not (dims[a] == 1 and _axis_is_flat(g, a)):
                        dims[a] = self.preset
            if self.axis >= 0 and self.delta:
                dims[self.axis] = dims[self.axis] + self.delta
            for a, val in enumerate((self.points_u, self.points_v, self.points_w)):
                if val > 0:
                    dims[a] = val
            mode = g.mode if self.interpolation == 'KEEP' else self.interpolation
            if resample_group(g, dims, mode):
                changed = True
        if changed and self.interpolation != 'KEEP':
            context.scene.n_ffd_settings.interp_mode = self.interpolation
        return {'FINISHED'} if changed else {'CANCELLED'}


# =====================================================================
# GIAO DIỆN
# =====================================================================

class N_FFD_Settings(bpy.types.PropertyGroup):
    points_u: IntProperty(name="U", default=3, min=1, max=MAX_POINTS)
    points_v: IntProperty(name="V", default=3, min=1, max=MAX_POINTS)
    points_w: IntProperty(name="W", default=3, min=1, max=MAX_POINTS)
    interp_mode: EnumProperty(name="Nội suy", items=MODE_ITEMS, default='CATMULL')
    orientation: EnumProperty(name="Hướng khung", items=ORIENT_ITEMS, default='AUTO')
    padding: FloatProperty(name="Nới khung", default=0.0, min=0.0, max=0.5, subtype='FACTOR',
                           description="Nới thêm quanh vùng chọn (tỷ lệ theo chiều lớn nhất). 0 = khung ôm sát")
    auto_flat: BoolProperty(name="Tự làm phẳng", default=True,
                            description="Vùng chọn phẳng / thẳng hàng: trục không có độ dày chỉ dùng 1 lớp điểm")
    flat_tolerance: FloatProperty(name="Ngưỡng phẳng", default=0.01, min=0.0, max=0.2, subtype='FACTOR')
    shared: BoolProperty(name="1 khung chung cho mọi object", default=True,
                         description="Nhiều object đang edit: bật = 1 khung chung ôm tất cả, tắt = mỗi object 1 khung")


def draw_ffd_ui(layout, context):
    """Vẽ UI FFD (dùng chung cho panel riêng và bộ N_Addons)."""
    st = getattr(context.scene, "n_ffd_settings", None)
    mode = context.mode
    if mode not in {'EDIT_MESH', 'OBJECT'}:
        layout.label(text="Vào Object / Edit Mode rồi bấm FFD", icon='INFO')
        return
    g = None
    if mode == 'EDIT_MESH':
        try:
            g = active_group(context)
        except Exception:
            g = None

    if g is None:
        if mode == 'OBJECT':
            n_mesh = sum(1 for o in context.selected_objects if o.type == 'MESH')
            if n_mesh:
                layout.label(text=f"Khung bao trọn {n_mesh} object đang chọn", icon='OBJECT_DATA')
            else:
                layout.label(text="Chọn object mesh rồi bấm FFD", icon='INFO')
        else:
            n_mesh = len(edit_mesh_objects(context))
        col = layout.column(align=True)
        row = col.row(align=True)
        row.prop(st, "points_u")
        row.prop(st, "points_v")
        row.prop(st, "points_w")
        col.prop(st, "interp_mode", text="")
        col.prop(st, "orientation", text="")
        col.prop(st, "padding")
        row = col.row(align=True)
        row.prop(st, "auto_flat")
        sub = row.row(align=True)
        sub.active = st.auto_flat
        sub.prop(st, "flat_tolerance", text="Ngưỡng")
        if n_mesh > 1:
            col.prop(st, "shared")
        row = layout.row()
        row.scale_y = 1.5
        row.operator("mesh.n_ffd_create", text="FFD", icon='MOD_LATTICE')
        row = layout.row(align=True)
        for n in (2, 3, 4):
            op = row.operator("mesh.n_ffd_create", text=f"{n}×{n}×{n}")
            op.points_u = op.points_v = op.points_w = n
        return

    box = layout.box()
    if g.broken:
        box.alert = True
        box.label(text=g.broken, icon='ERROR')
        row = box.row(align=True)
        row.operator("mesh.n_ffd_cancel", text="Cancel (dọn)", icon='X')
        row.operator("mesh.n_ffd_apply", text="Apply", icon='CHECKMARK')
        return
    txt = f"Khung {g.dims[0]} × {g.dims[1]} × {g.dims[2]} · {g.n_aff} đỉnh"
    if len(g.members) > 1:
        txt += f" · {len(g.members)} object"
    box.label(text=txt, icon='MOD_LATTICE')
    row = box.row(align=True)
    for m in UI_MODES:
        op = row.operator("mesh.n_ffd_resample", text=MODE_LABEL[m], depress=(g.mode == m))
        op.interpolation = m
    col = box.column(align=True)
    for a, name in enumerate(("U", "V", "W")):
        r = col.row(align=True)
        op = r.operator("mesh.n_ffd_resample", text="", icon='REMOVE')
        op.axis, op.delta = a, -1
        r.label(text=f"{name}: {g.dims[a]}")
        op = r.operator("mesh.n_ffd_resample", text="", icon='ADD')
        op.axis, op.delta = a, 1
    row = box.row(align=True)
    for n in (2, 3, 4):
        op = row.operator("mesh.n_ffd_resample", text=f"{n}×{n}×{n}")
        op.preset = n

    col = layout.column(align=True)
    col.operator("mesh.n_ffd_set_volume",
                 text="Set Volume (đang bật — mesh đứng yên)" if g.setvol else "Set Volume (chỉnh khung)",
                 icon='EDITMODE_HLT', depress=g.setvol)
    row = col.row(align=True)
    row.operator("mesh.n_ffd_reset", text="Reset", icon='LOOP_BACK')
    row.operator("mesh.n_ffd_refit", text="Fit lại", icon='SHADING_BBOX')
    row = col.row(align=True)
    row.operator("mesh.n_ffd_refit", text="Thẳng trục World", icon='WORLD').orientation = 'GLOBAL'
    row.operator("mesh.n_ffd_refit", text="Thẳng trục Local", icon='OBJECT_DATA').orientation = 'LOCAL'
    row = layout.row(align=True)
    row.scale_y = 1.4
    row.operator("mesh.n_ffd_apply", text="Apply", icon='CHECKMARK')
    row.operator("mesh.n_ffd_cancel", text="Cancel", icon='X')
    try:
        if context.scene.tool_settings.use_mesh_automerge:
            r = layout.row()
            r.alert = True
            r.label(text="Nên tắt Auto Merge: kéo điểm khung trúng đỉnh mesh sẽ bị dính", icon='ERROR')
    except Exception:
        pass


class FFDCAGE_PT_panel(bpy.types.Panel):
    bl_label = "FFD Cage"
    bl_idname = "FFDCAGE_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "FFD"

    @classmethod
    def poll(cls, context):
        return context.mode in {'EDIT_MESH', 'OBJECT'}

    def draw(self, context):
        draw_ffd_ui(self.layout, context)


def menu_func_object(self, context):
    if any(o.type == 'MESH' for o in context.selected_objects):
        layout = self.layout
        layout.separator()
        layout.operator("mesh.n_ffd_create", text="FFD Cage", icon='MOD_LATTICE')


def menu_func_context(self, context):
    layout = self.layout
    layout.separator()
    if _poll_session(context):
        layout.operator("mesh.n_ffd_apply", text="FFD: Apply", icon='CHECKMARK')
        layout.operator("mesh.n_ffd_cancel", text="FFD: Cancel", icon='X')
        layout.operator("mesh.n_ffd_set_volume", text="FFD: Set Volume (bật/tắt)", icon='EDITMODE_HLT')
        layout.operator("mesh.n_ffd_reset", text="FFD: Reset khung", icon='LOOP_BACK')
        layout.operator("mesh.n_ffd_refit", text="FFD: Khung thẳng trục World", icon='WORLD').orientation = 'GLOBAL'
    else:
        layout.operator("mesh.n_ffd_create", text="FFD Cage", icon='MOD_LATTICE')


# =====================================================================
# ĐĂNG KÝ
# =====================================================================

def _ensure_timer():
    try:
        if not bpy.app.timers.is_registered(_ffd_timer):
            bpy.app.timers.register(_ffd_timer, first_interval=0.05, persistent=True)
    except Exception:
        pass


classes = (
    N_FFD_Settings,
    MESH_OT_n_ffd_create,
    MESH_OT_n_ffd_apply,
    MESH_OT_n_ffd_cancel,
    MESH_OT_n_ffd_reset,
    MESH_OT_n_ffd_set_volume,
    MESH_OT_n_ffd_refit,
    MESH_OT_n_ffd_resample,
    FFDCAGE_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.n_ffd_settings = PointerProperty(type=N_FFD_Settings)
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.append(menu_func_context)
    bpy.types.VIEW3D_MT_object_context_menu.append(menu_func_object)
    for lst, fn in ((bpy.app.handlers.undo_post, _on_undo_redo), (bpy.app.handlers.redo_post, _on_undo_redo),
                    (bpy.app.handlers.load_post, _on_load)):
        if fn not in lst:
            lst.append(fn)
    if not _DRAW_HANDLES:
        _DRAW_HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(_draw_cage_3d, (), 'WINDOW', 'POST_VIEW'))
        _DRAW_HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(_draw_cage_text, (), 'WINDOW', 'POST_PIXEL'))
    _ensure_timer()


def unregister():
    try:
        if bpy.app.timers.is_registered(_ffd_timer):
            bpy.app.timers.unregister(_ffd_timer)
    except Exception:
        pass
    for h in _DRAW_HANDLES:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
        except Exception:
            pass
    _DRAW_HANDLES.clear()
    for lst, fn in ((bpy.app.handlers.undo_post, _on_undo_redo), (bpy.app.handlers.redo_post, _on_undo_redo),
                    (bpy.app.handlers.load_post, _on_load)):
        if fn in lst:
            lst.remove(fn)
    for menu, fn in ((bpy.types.VIEW3D_MT_edit_mesh_context_menu, menu_func_context),
                     (bpy.types.VIEW3D_MT_object_context_menu, menu_func_object)):
        try:
            menu.remove(fn)
        except Exception:
            pass
    if hasattr(bpy.types.Scene, "n_ffd_settings"):
        del bpy.types.Scene.n_ffd_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    GROUPS.clear()
    MESH_GID.clear()


if __name__ == "__main__":
    register()
