bl_info = {
    "name": "Topo & UV Symmetry Pro",
    "author": "AI Collaborator",
    "version": (9, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Tool Header (cạnh nút Symmetry mặc định) / N_Addons > MODEL",
    "description": "Bật symmetry là topo được 1 bên: extrude, cắt, xóa, merge, bevel... bên kia tự theo, "
                   "không hư mesh; giữ UV / seam / material; Ctrl+Z đúng",
    "category": "Mesh",
}

# ----------------------------------------------------------------------------
# CƠ CHẾ (v9 — viết lại toàn bộ, bản cũ: backup/symmetry_pro_v8.0.0.py)
#
# - Phần đối xứng của mesh luôn đối xứng TUYỆT ĐỐI theo bit float (x <-> -x), nên tìm đỉnh / mặt đối xứng
#   bằng hash vị trí (numpy), không cần đoán, không cần sai số.
# - Mỗi khi mesh đổi (depsgraph báo) và không còn modal nào đang chạy, so với baseline (trạng thái lần trước):
#     * topo không đổi  -> đỉnh bị dời / thuộc tính (seam, sharp, crease, bevel, material, smooth, UV) bị đổi
#       ở 1 bên thì chép sang phần tử đối xứng (theo bản đồ cặp ở baseline).
#     * topo đổi        -> chọn BÊN NGUỒN (bên có thay đổi; cả 2 bên thì bên có vùng chọn), rồi:
#         - mặt bên nguồn chưa có mặt đối xứng           -> tạo bản soi (giữ material / smooth / seam / UV)
#         - mặt bên kia không còn mặt đối xứng           -> xóa
#         - mặt vắt ngang tâm bị lệch                    -> cắt tạm ở tâm, dựng lại, rồi hàn lại (dissolve)
#       Chỉ đụng tới mặt VỪA ĐỔI hoặc TRƯỚC ĐÓ CÓ ĐỐI XỨNG, và cụm thay đổi phải nằm trong vùng đối xứng
#       -> phần lệch có sẵn (mesh lệch tâm, chi tiết riêng 1 bên) không bị đụng.
# - Undo / Redo / chỉnh "Adjust Last Operation": Blender chỉ lưu trạng thái thô (chưa đồng bộ), nên mỗi lần đồng bộ
#   lưu lại QUYẾT ĐỊNH (theo hash) cho trạng thái thô đó -> undo_post / redo_post phát lại y hệt.
# ----------------------------------------------------------------------------

import bpy
import bmesh
import gpu
import time
import numpy as np
from collections import OrderedDict
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.kdtree import KDTree
from bpy.app.handlers import persistent

AXES = ("X", "Y", "Z")
TIMER_KEY = "_topo_uv_sym_v9_timer"
DRAW_3D_KEY = "_topo_uv_sym_v9_draw3d"
DRAW_UV_KEY = "_topo_uv_sym_v9_drawuv"
TMP_MESH = ".topo_sym_tmp"
EXACT_TOL = 1e-6            # dist cho bisect
UV_SNAP = 1e-5              # UV mới gần UV có sẵn tại cùng đỉnh -> lấy đúng bit UV có sẵn
MEMORY_MAX = 256

# Modal đang chạy có tên bắt đầu thế này -> đang kéo / cắt / chọn: chờ xong mới đồng bộ
_BUSY_OPS = ("TRANSFORM_OT_", "MESH_OT_", "VIEW3D_OT_", "UV_OT_", "GIZMOGROUP_OT_", "SCULPT_OT_",
             "OBJECT_OT_", "WM_OT_gizmo", "IMAGE_OT_")

STATE = {
    "bases": {},                 # mesh key -> Base
    "memory": OrderedDict(),     # (mesh key, fingerprint trạng thái thô) -> các bước đã làm
    "dirty": {},                 # mesh key -> thời điểm geometry đổi
    "sel_dirty": set(),          # mesh key -> vùng chọn đổi (vẽ lại tím)
    "edit_keys": set(),          # mesh đang ở Edit Mode lần trước
    "pref_side": {0: 1, 1: 1, 2: 1},
    "busy_until": 0.0,
    "processing": False,
    "last_error": "",
    "live": None,                # nguồn vẽ tím lúc đang kéo
    "fresh": set(),              # mesh key vừa đọc lại trong lượt này (vẽ tím dùng luôn, khỏi đọc lại)
}

OVERLAY_DATA = {"points": [], "lines": [], "tris": [], "uv_points": [], "uv_lines": []}


# ============================================================================
# Hash vị trí + đọc mesh sang numpy
# ============================================================================
_K = [np.uint64(c) for c in (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
                              0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x632BE59BD9B4E019, 0x8CB92BA72F3D8DD7)]


def _mix(h):
    h = h ^ (h >> np.uint64(30))
    h = h * _K[3]
    h = h ^ (h >> np.uint64(27))
    h = h * _K[4]
    return h ^ (h >> np.uint64(31))


def vhash(co):
    """co: (n,3) float32 đã chuẩn hóa -0 -> 0. Trả hash uint64 theo đúng bit float."""
    co = np.ascontiguousarray(co, dtype=np.float32)
    u = co.view(np.uint32).reshape(-1, 3).astype(np.uint64)
    return _mix(_mix(_mix(u[:, 0] * _K[0] + np.uint64(1)) ^ (u[:, 1] * _K[1])) ^ (u[:, 2] * _K[2]))


def mirrored(co, a):
    m = co.copy()
    m[:, a] = -m[:, a]
    m += np.float32(0.0)      # -0 -> 0
    return m


def face_sum(hv, cv, ls, lt):
    if len(ls) == 0:
        return np.zeros(0, np.uint64)
    return np.add.reduceat(hv[cv], ls) + lt.astype(np.uint64) * _K[5]


def edge_sum(hv, ev):
    if len(ev) == 0:
        return np.zeros(0, np.uint64)
    return hv[ev[:, 0]] + hv[ev[:, 1]] + _K[6]


def member(a, sorted_b):
    a = np.asarray(a)
    if len(sorted_b) == 0 or len(a) == 0:
        return np.zeros(len(a), bool)
    i = np.searchsorted(sorted_b, a)
    i[i >= len(sorted_b)] = 0
    return sorted_b[i] == a


def lookup_first(keys, query):
    """Chỉ số đầu tiên trong keys có giá trị = query (-1 nếu không có)."""
    query = np.asarray(query)
    if len(keys) == 0 or len(query) == 0:
        return np.full(len(query), -1, np.int64)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    i = np.searchsorted(sk, query)
    i[i >= len(sk)] = 0
    ok = sk[i] == query
    return np.where(ok, order[i], -1).astype(np.int64)


def indices_of(keys, wanted):
    """Mọi chỉ số i có keys[i] nằm trong wanted."""
    if len(keys) == 0 or len(wanted) == 0:
        return np.zeros(0, np.int64)
    return np.nonzero(member(keys, np.sort(np.asarray(wanted, np.uint64))))[0]


def _tmp_mesh():
    me = bpy.data.meshes.get(TMP_MESH)
    if me is None:
        me = bpy.data.meshes.new(TMP_MESH)
    return me


def _get(coll, prop, n, dtype, width=1):
    arr = np.empty(n * width, dtype)
    if n:
        coll.foreach_get(prop, arr)
    return arr.reshape(-1, width) if width > 1 else arr


class MeshData:
    """Ảnh chụp mesh (numpy) — chỉ số trùng đúng thứ tự bm.verts / bm.edges / bm.faces lúc đọc."""

    def __init__(self):
        self.attrs = {}
        self.uv = {}
        self._cache = {}

    def sorted(self, name):
        c = self._cache.get(name)
        if c is None:
            o = self._cache.get(("order", name))
            c = getattr(self, name)[o] if o is not None else np.sort(getattr(self, name))
            self._cache[name] = c
        return c

    def order(self, name):
        k = ("order", name)
        c = self._cache.get(k)
        if c is None:
            c = np.argsort(getattr(self, name), kind="stable")
            self._cache[k] = c
            self._cache[name] = getattr(self, name)[c]
        return c

    def find(self, name, query):
        """Chỉ số đầu tiên có hash = query (-1 nếu không có) — dùng argsort đã cache."""
        query = np.asarray(query, np.uint64)
        keys = getattr(self, name)
        if len(keys) == 0 or len(query) == 0:
            return np.full(len(query), -1, np.int64)
        o = self.order(name)
        sk = self._cache[name]
        i = np.searchsorted(sk, query)
        i[i >= len(sk)] = 0
        return np.where(sk[i] == query, o[i], -1).astype(np.int64)

    @property
    def loop_face(self):
        c = self._cache.get("loop_face")
        if c is None:
            c = np.repeat(np.arange(self.nf, dtype=np.int64), self.lt)
            self._cache["loop_face"] = c
        return c

    def mirror_hv(self, a):
        k = ("hmv", a)
        c = self._cache.get(k)
        if c is None:
            c = vhash(mirrored(self.co, a))
            self._cache[k] = c
        return c

    def mirror_fh(self, a):
        k = ("fmh", a)
        c = self._cache.get(k)
        if c is None:
            c = face_sum(self.mirror_hv(a), self.cv, self.ls, self.lt)
            self._cache[k] = c
        return c

    def mirror_eh(self, a):
        k = ("emh", a)
        c = self._cache.get(k)
        if c is None:
            c = edge_sum(self.mirror_hv(a), self.ev)
            self._cache[k] = c
        return c

    def face_any(self, mask_v):
        if self.nf == 0:
            return np.zeros(0, bool)
        return np.add.reduceat(mask_v[self.cv].astype(np.int32), self.ls) > 0

    @property
    def wire(self):
        """Cạnh không thuộc mặt nào."""
        c = self._cache.get("wire")
        if c is None:
            c = np.bincount(self.ce, minlength=self.ne)[:self.ne] == 0 if self.ne else np.zeros(0, bool)
            self._cache["wire"] = c
        return c

    @property
    def loose(self):
        """Đỉnh không có cạnh."""
        c = self._cache.get("loose")
        if c is None:
            if self.nv:
                c = np.bincount(self.ev.reshape(-1), minlength=self.nv)[:self.nv] == 0
            else:
                c = np.zeros(0, bool)
            self._cache["loose"] = c
        return c

    def diff(self, B):
        """(mặt mới so với B, mặt của B đã biến mất) — theo hash."""
        k = ("diff", id(B))
        c = self._cache.get(k)
        if c is None:
            c = (~member(self.fh, B.sorted("fh")), ~member(B.fh, self.sorted("fh")))
            self._cache[k] = c
        return c


EDGE_ATTRS = ("crease_edge", "bevel_weight_edge")
VERT_ATTRS = ("crease_vert", "bevel_weight_vert")


def _attr(me, names, n, dtype, prop="value", width=1, types=None):
    """Đọc attribute theo đường nhanh (memcpy). None nếu không có.
    Số nguyên phải dùng np.intc (Windows: np.int32 là 'l' -> Blender đi đường chậm gấp ~50 lần)."""
    for name in names:
        at = me.attributes.get(name)
        if at is None or len(at.data) != n or (types and at.data_type not in types):
            continue
        arr = np.empty(n * width, dtype)
        if n:
            try:
                at.data.foreach_get(prop, arr)
            except Exception:
                continue
        return arr.reshape(-1, width) if width > 1 else arr
    return None


def read_mesh(bm, attrs=False, sel=False):
    me = _tmp_mesh()
    bm.to_mesh(me)
    d = MeshData()
    d.nv, d.ne, d.nf, d.nl = len(me.vertices), len(me.edges), len(me.polygons), len(me.loops)
    co = _attr(me, ("position",), d.nv, np.float32, "vector", 3)
    if co is None:
        co = _get(me.vertices, "co", d.nv, np.float32, 3)
    d.co = co.reshape(-1, 3) + np.float32(0.0)
    ev = _attr(me, (".edge_verts",), d.ne, np.intc, "value", 2)
    if ev is None:
        ev = _get(me.edges, "vertices", d.ne, np.intc, 2)
    d.ev = ev.reshape(-1, 2).astype(np.int64)
    cv = _attr(me, (".corner_vert",), d.nl, np.intc)
    if cv is None:
        cv = _get(me.loops, "vertex_index", d.nl, np.intc)
    d.cv = cv.astype(np.int64)
    ce = _attr(me, (".corner_edge",), d.nl, np.intc)
    if ce is None:
        ce = _get(me.loops, "edge_index", d.nl, np.intc)
    d.ce = ce.astype(np.int64)
    d.ls = _get(me.polygons, "loop_start", d.nf, np.intc).astype(np.int64)
    d.lt = (np.diff(np.append(d.ls, d.nl)) if d.nf else np.zeros(0, np.int64)).astype(np.int64)
    vs = _attr(me, (".select_vert",), d.nv, bool)
    d.vsel = vs if vs is not None else np.zeros(d.nv, bool)
    d.hv = vhash(d.co)
    d.fh = face_sum(d.hv, d.cv, d.ls, d.lt)
    d.eh = edge_sum(d.hv, d.ev)
    d.fp = hash((d.co.tobytes(), d.cv.tobytes(), d.ls.tobytes(), d.ev.tobytes()))
    if sel:
        es = _attr(me, (".select_edge",), d.ne, bool)
        fs = _attr(me, (".select_poly",), d.nf, bool)
        d.esel = es if es is not None else np.zeros(d.ne, bool)
        d.fsel = fs if fs is not None else np.zeros(d.nf, bool)
    if attrs:
        a = d.attrs
        x = _attr(me, ("uv_seam", ".uv_seam"), d.ne, bool, types=("BOOLEAN",))
        a["seam"] = x if x is not None else np.zeros(d.ne, bool)
        x = _attr(me, ("sharp_edge",), d.ne, bool, types=("BOOLEAN",))
        a["sharp"] = x if x is not None else np.zeros(d.ne, bool)
        x = _attr(me, ("material_index",), d.nf, np.intc, types=("INT",))
        a["material"] = x if x is not None else np.zeros(d.nf, np.intc)
        x = _attr(me, ("sharp_face",), d.nf, bool, types=("BOOLEAN",))
        a["smooth"] = ~x if x is not None else np.ones(d.nf, bool)
        for name in EDGE_ATTRS:
            x = _attr(me, (name,), d.ne, np.float32, types=("FLOAT",))
            if x is not None:
                a[name] = x
        for name in VERT_ATTRS:
            x = _attr(me, (name,), d.nv, np.float32, types=("FLOAT",))
            if x is not None:
                a[name] = x
        for lay in me.uv_layers:
            x = _attr(me, (lay.name,), d.nl, np.float32, "vector", 2, types=("FLOAT2",))
            if x is None:
                x = np.empty(d.nl * 2, np.float32)
                if d.nl:
                    lay.data.foreach_get("uv", x)
            d.uv[lay.name] = x.reshape(-1, 2)
    return d


# ============================================================================
# Baseline: trạng thái sau lần đồng bộ trước
# ============================================================================
class Base:
    """Trạng thái sau lần đồng bộ trước. Mọi thứ nặng đều tính lười (chỉ khi cần)."""

    def __init__(self, R, axes_idx, tol):
        self.R = R
        self.tol = tol
        self.axes = tuple(axes_idx)
        self._maps = {}
        self._stats = {}

    def stats(self, a):
        """(tỉ lệ mặt không nằm trên tâm đã có mặt đối xứng, số mặt chưa đối xứng)."""
        s = self._stats.get(a)
        if s is None:
            R, tol = self.R, self.tol
            x = R.co[:, a]
            f_has = member(R.mirror_fh(a), R.sorted("fh"))
            not_c = R.face_any(x > tol) | R.face_any(x < -tol)
            n = int(np.count_nonzero(not_c))
            s = (float(np.count_nonzero(f_has & not_c)) / n if n else 1.0, int(np.count_nonzero(~f_has & not_c)))
            self._stats[a] = s
        return s

    def ratio(self, a):
        return self.stats(a)[0]

    def face_side(self, idx, a):
        """+1 / -1 / 0 cho các mặt idx của baseline (hẳn bên +, hẳn bên -, chạm tâm/vắt ngang)."""
        R, tol = self.R, self.tol
        out = np.zeros(len(idx), np.int8)
        for k, f in enumerate(idx.tolist()):
            xs = R.co[R.cv[R.ls[f]:R.ls[f] + R.lt[f]], a]
            p, n = bool((xs > tol).any()), bool((xs < -tol).any())
            out[k] = 1 if p and not n else (-1 if n and not p else 0)
        return out

    # ---- bản đồ cặp theo chỉ số (dùng khi topo không đổi)
    def vmap(self, a):
        k = ("v", a)
        if k not in self._maps:
            R = self.R
            hv, mh = R.hv, R.mirror_hv(a)
            sk = R.sorted("hv")
            if len(sk) > 1 and np.any(sk[1:] == sk[:-1]):
                # có đỉnh trùng chỗ (mắt chạm đầu, 2 nửa chưa hàn...): phân biệt bằng hash các đỉnh kề
                key = _mix(hv ^ (_neighbor_sum(R, hv) * _K[2]))
                mkey = _mix(mh ^ (_neighbor_sum(R, mh) * _K[2]))
                res = lookup_first(key, mkey)
                miss = res < 0
                if miss.any():
                    res[miss] = lookup_first(hv, mh[miss])
            else:
                res = R.find("hv", mh)
            self._maps[k] = res
        return self._maps[k]

    def emap(self, a):
        k = ("e", a)
        if k not in self._maps:
            self._maps[k] = self.R.find("eh", self.R.mirror_eh(a))
        return self._maps[k]

    def fmap(self, a):
        k = ("f", a)
        if k not in self._maps:
            self._maps[k] = self.R.find("fh", self.R.mirror_fh(a))
        return self._maps[k]

    def lmap(self, a):
        k = ("l", a)
        if k not in self._maps:
            R = self.R
            lf = R.loop_face
            key = lf * max(R.nv, 1) + R.cv
            fm, vm = self.fmap(a), self.vmap(a)
            g, w = fm[lf], vm[R.cv]
            q = np.where((g >= 0) & (w >= 0), g * max(R.nv, 1) + w, -1)
            res = lookup_first(key, q)
            res[q < 0] = -1
            self._maps[k] = res
        return self._maps[k]


def _neighbor_sum(R, h):
    out = np.zeros(R.nv, np.uint64)
    if R.ne:
        np.add.at(out, R.ev[:, 0], h[R.ev[:, 1]])
        np.add.at(out, R.ev[:, 1], h[R.ev[:, 0]])
    return out


# ============================================================================
# Tiện ích bmesh
# ============================================================================
def _ensure(bm):
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()


def _layer_items(layers, skip_uv=False):
    out = []
    for kind in ("uv", "color", "float_color", "float", "int", "bool", "float_vector", "string"):
        if skip_uv and kind == "uv":
            continue
        coll = getattr(layers, kind, None)
        if coll is None:
            continue
        try:
            for name, lay in coll.items():
                if not name.startswith("."):
                    out.append((kind, lay))
        except Exception:
            pass
    return out


def _copy_edge_attrs(src, dst, items):
    dst.seam = src.seam
    dst.smooth = src.smooth
    for kind, lay in items:
        try:
            dst[lay] = src[lay]
        except Exception:
            pass


def _flip_group_map(ob):
    if ob is None:
        return {}
    groups = ob.vertex_groups
    names = {g.name: g.index for g in groups}
    out = {}
    flip = getattr(bpy.utils, "flip_name", None)
    if not flip:
        return out
    for g in groups:
        try:
            f = flip(g.name)
        except Exception:
            continue
        if f != g.name and f in names:
            out[g.index] = names[f]
    return out


def _mirror_co(co, a):
    m = co.copy()
    m[a] = -m[a]
    if m[a] == 0.0:
        m[a] = 0.0
    return m


def fit_2d_similarity_transform(uvs_a, uvs_b):
    """Tìm T: b ≈ c_b + M (a - c_a), M là xoay+scale hoặc lật+scale (chọn cái khớp hơn)."""
    n = len(uvs_a)
    if n == 0 or len(uvs_b) != n:
        return None
    c_a = sum(uvs_a, Vector((0.0, 0.0))) / n
    c_b = sum(uvs_b, Vector((0.0, 0.0))) / n
    denom = s1 = s2 = r1 = r2 = 0.0
    for ua, ub in zip(uvs_a, uvs_b):
        ax, ay = ua.x - c_a.x, ua.y - c_a.y
        bx, by = ub.x - c_b.x, ub.y - c_b.y
        denom += ax * ax + ay * ay
        s1 += ax * bx + ay * by
        s2 += ax * by - ay * bx
        r1 += ax * bx - ay * by
        r2 += ay * bx + ax * by
    if denom <= 1e-18:
        return (c_a, c_b, ((1.0, 0.0), (0.0, 1.0)))
    if (r1 * r1 + r2 * r2) > (s1 * s1 + s2 * s2):
        p, q = r1 / denom, r2 / denom
        mat = ((p, q), (q, -p))
    else:
        p, q = s1 / denom, s2 / denom
        mat = ((p, -q), (q, p))
    return (c_a, c_b, mat)


def apply_2d_mat(mat, vec):
    return Vector((mat[0][0] * vec.x + mat[0][1] * vec.y, mat[1][0] * vec.x + mat[1][1] * vec.y))


def _apply_T(T, uv):
    if T is None:
        return uv.copy()
    c_a, c_b, mat = T
    return c_b + apply_2d_mat(mat, uv - c_a)


# ============================================================================
# 1. Nắn đỉnh: sát tâm -> đúng tâm, cặp gần đối xứng -> đối xứng tuyệt đối
# ============================================================================
def plan_snap(R, a, side, tol, cand=None):
    """Nắn: đỉnh sát tâm -> đúng tâm; cặp đỉnh gần đối xứng (lệch <= tol) -> bên `side` làm chuẩn.
    cand: chỉ số đỉnh được xét (None = tất cả). Trả list (hash đỉnh, toạ độ mới)."""
    x = R.co[:, a]
    if cand is None:
        cand = np.arange(R.nv)
    cand = np.asarray(cand, np.int64)
    moves = {}
    if not len(cand):
        return []
    xc = x[cand]
    near = cand[(np.abs(xc) <= tol) & (xc != 0)]
    for i in near.tolist():
        c = R.co[i].copy()
        c[a] = 0.0
        moves[int(R.hv[i])] = c
    far = cand[np.abs(xc) > tol]
    far = far[~member(R.mirror_hv(a)[far], R.sorted("hv"))]
    S = far[x[far] * side > 0]
    M = far[x[far] * side < 0]
    if len(S) and len(M):
        mco = mirrored(R.co[M], a)
        kd = KDTree(len(M))
        for k, c in enumerate(mco):
            kd.insert(c, k)
        kd.balance()
        kd2 = KDTree(len(S))
        for k, i in enumerate(S.tolist()):
            kd2.insert(R.co[i], k)
        kd2.balance()
        for k, i in enumerate(S.tolist()):
            _, j, d = kd.find(R.co[i])
            if j is None or d > tol:
                continue
            _, back, _ = kd2.find(mco[j])
            if back != k:
                continue
            m = M[j]
            moves[int(R.hv[m])] = mirrored(R.co[i:i + 1], a)[0]
    return [(h, tuple(float(v) for v in c)) for h, c in moves.items()]


def snap_candidates(R, B, a):
    """Đỉnh mới (so với B) + đỉnh cũ mà đỉnh đối xứng của nó vừa mất (vd bên kia bị dời nhẹ)."""
    new = ~member(R.hv, B.sorted("hv"))
    idx = np.nonzero(new)[0]
    van = ~member(B.hv, R.sorted("hv"))
    if van.any():
        mh = np.sort(B.mirror_hv(a)[van])
        old = np.nonzero(member(R.hv, mh) & ~new)[0]
        idx = np.union1d(idx, old)
    return idx


def apply_moves(bm, R, moves):
    if not moves:
        return
    _ensure(bm)
    hs = np.array([h for h, _ in moves], np.uint64)
    order = R.order("hv")
    sk = R.sorted("hv")
    lo = np.searchsorted(sk, hs, "left")
    hi = np.searchsorted(sk, hs, "right")
    for (h, co), l, r in zip(moves, lo.tolist(), hi.tolist()):
        for k in range(l, r):
            bm.verts[int(order[k])].co = co


# ============================================================================
# 2. Topo đổi: lập kế hoạch (theo hash) + thi hành
# ============================================================================
def _empty_plan():
    return {"bisect": [], "delete": [], "mirror": [], "walls": [],
            "wire_add": [], "wire_del": [], "loose_add": [], "loose_del": []}


def _plan_empty(p):
    return not any(p[k] for k in ("bisect", "delete", "mirror", "wire_add", "wire_del", "loose_add", "loose_del"))


def decide_side(R, base, a, tol):
    B = base.R
    x = R.co[:, a]
    chg, van = R.diff(B)
    pos, neg = R.face_any(x > tol), R.face_any(x < -tol)
    n_pos = int(np.count_nonzero(chg & pos & ~neg))
    n_neg = int(np.count_nonzero(chg & neg & ~pos))
    if van.any():
        fs = base.face_side(np.nonzero(van)[0], a)
        n_pos += int(np.count_nonzero(fs > 0))
        n_neg += int(np.count_nonzero(fs < 0))
    if n_pos and not n_neg:
        return 1
    if n_neg and not n_pos:
        return -1
    sp = int(np.count_nonzero(R.vsel & (x > tol)))
    sn = int(np.count_nonzero(R.vsel & (x < -tol)))
    if sp != sn:
        return 1 if sp > sn else -1
    if n_pos != n_neg:
        return 1 if n_pos > n_neg else -1
    return STATE["pref_side"].get(a, 1)


def _context_ok(bm, R, base, a, chg, need, kX):
    """Cụm mặt vừa đổi có nằm trong vùng đối xứng không (dựa vào mặt xung quanh + đỉnh cũ trong cụm).
    need: chỉ số mặt cần xét. Trả tập chỉ số mặt được phép."""
    B = base.R
    faces = bm.faces
    ok = set()
    done = set()
    for s in need.tolist():
        if s in done:
            continue
        cluster = [s]
        seen = {s}
        boundary = set()
        cverts = set()
        k = 0
        while k < len(cluster):
            f = faces[cluster[k]]
            k += 1
            for v in f.verts:
                cverts.add(v.index)
                for g in v.link_faces:
                    gi = g.index
                    if gi in seen:
                        continue
                    seen.add(gi)
                    if chg[gi]:
                        cluster.append(gi)
                    else:
                        boundary.add(gi)
        done.update(cluster)
        ci = np.fromiter(cluster, np.int64, len(cluster))
        sym = asym = 0
        if boundary:
            b = np.fromiter(boundary, np.int64, len(boundary))
            m = member(R.mirror_fh(a)[b], B.sorted("fh"))       # mặt cũ: lúc trước có mặt đối xứng không
            sym += int(np.count_nonzero(m))
            asym += int(len(b) - np.count_nonzero(m))
        vi = np.fromiter(cverts, np.int64, len(cverts))
        old = member(R.hv[vi], B.sorted("hv"))
        if old.any():
            m = member(R.mirror_hv(a)[vi[old]], B.sorted("hv"))
            sym += int(np.count_nonzero(m))
            asym += int(np.count_nonzero(~m))
        if sym or asym:
            good = sym > 0 and sym >= asym
        else:
            # khối mới tinh (Shift+D, thêm khối): soi nếu nằm hẳn 1 bên và mesh vốn đối xứng
            good = (not kX[ci].any()) and base.ratio(a) >= 0.9
        if good:
            ok.update(cluster)
    return ok


def _mask(n, idx):
    m = np.zeros(n, bool)
    if len(idx):
        m[idx] = True
    return m


def plan_topology(bm, R, base, a, side, tol, force=False):
    """Lập kế hoạch topo (theo hash) cho 1 trục. base=None hoặc force: xét cả mesh (Symmetrize)."""
    _ensure(bm)
    plan = _empty_plan()
    x = R.co[:, a]
    S = (x * side) > tol
    M = (x * side) < -tol
    full = force or base is None
    B = None if full else base.R
    if R.nf:
        fS, fM = R.face_any(S), R.face_any(M)
        kX, kC = fS & fM, ~fS & ~fM
        kS, kM = fS & ~fM, fM & ~fS
        if full:
            chg = np.ones(R.nf, bool)
            idx = np.arange(R.nf)
        else:
            chg, van = R.diff(B)
            idx = np.nonzero(chg)[0]
            if van.any():
                # mặt cũ mà mặt đối xứng của nó vừa mất -> có thể phải xóa
                mh = np.sort(B.mirror_fh(a)[van])
                old = np.nonzero(member(R.fh, mh) & ~chg)[0]
                idx = np.union1d(idx, old)
        idx = idx[~kC[idx]]
        idx = idx[~member(R.mirror_fh(a)[idx], R.sorted("fh"))]
        if not full and len(idx):
            need = idx[chg[idx]]
            if len(need):
                ok = _context_ok(bm, R, base, a, chg, need, kX)
                idx = np.array([i for i in idx.tolist() if not chg[i] or i in ok], np.int64)
        cand = _mask(R.nf, idx)
        bis = cand & kX
        if bis.any():
            plan["bisect"] = R.fh[bis].tolist()
            return plan
        plan["delete"] = R.fh[cand & kM].tolist()
        plan["mirror"] = R.fh[cand & kS].tolist()
        walls = kC & chg
        if walls.any() and (plan["mirror"] or plan["delete"] or force):
            plan["walls"] = R.fh[walls].tolist()
    # cạnh rời (không thuộc mặt nào) + đỉnh rời — chỉ xét khi có
    ratio_ok = full or base.ratio(a) >= 0.5
    wi = np.nonzero(R.wire)[0]
    if len(wi):
        e_has = member(R.mirror_eh(a)[wi], R.sorted("eh"))
        if full:
            e_chg = np.ones(len(wi), bool)
            e_b = np.zeros(len(wi), bool)
        else:
            e_chg = ~member(R.eh[wi], B.sorted("eh"))
            e_b = member(R.mirror_eh(a)[wi], B.sorted("eh"))
        for k in np.nonzero(~e_has & (e_chg | e_b))[0].tolist():
            i = int(wi[k])
            v0, v1 = R.ev[i]
            s0, s1 = x[v0] * side, x[v1] * side
            if (s0 > tol or s1 > tol) and s0 >= -tol and s1 >= -tol:
                if e_b[k] or ratio_ok:
                    plan["wire_add"].append(int(R.eh[i]))
            elif (s0 < -tol or s1 < -tol) and s0 <= tol and s1 <= tol:
                plan["wire_del"].append(int(R.eh[i]))
            elif e_chg[k]:
                plan["wire_add"].append(int(R.eh[i]))      # cạnh rời mới vắt ngang tâm: thêm bản soi
            elif e_b[k]:
                plan["wire_del"].append(int(R.eh[i]))      # bản soi của nó vừa bị xóa
    li = np.nonzero(R.loose & (np.abs(x) > tol))[0]
    if len(li):
        v_has = member(R.mirror_hv(a)[li], R.sorted("hv"))
        if full:
            v_chg = np.ones(len(li), bool)
            v_b = np.zeros(len(li), bool)
        else:
            v_chg = ~member(R.hv[li], B.sorted("hv"))
            v_b = member(R.mirror_hv(a)[li], B.sorted("hv"))
        for k in np.nonzero(~v_has & (v_chg | v_b))[0].tolist():
            i = int(li[k])
            if x[i] * side > 0:
                if v_b[k] or ratio_ok:
                    plan["loose_add"].append(int(R.hv[i]))
            else:
                plan["loose_del"].append(int(R.hv[i]))
    # cạnh rời / đỉnh rời bên kia mà bản gốc vừa bị xóa (không còn trong R)
    if not full:
        for kind, wmask_b, hb, mfun, Rs in (("wire_del", B.wire, B.eh, B.mirror_eh, "eh"),
                                            ("loose_del", B.loose, B.hv, B.mirror_hv, "hv")):
            bi = np.nonzero(wmask_b)[0]
            if not len(bi):
                continue
            gone = bi[~member(hb[bi], R.sorted(Rs))]
            if not len(gone):
                continue
            mh = mfun(a)[gone]
            Rh = R.eh if Rs == "eh" else R.hv
            Rw = R.wire if Rs == "eh" else R.loose
            for i in indices_of(Rh, mh).tolist():
                if Rw[i]:
                    h = int(Rh[i])
                    if Rs == "eh":
                        v0, v1 = R.ev[i]
                        on_m = x[v0] * side <= tol and x[v1] * side <= tol and min(x[v0] * side, x[v1] * side) < -tol
                    else:
                        on_m = x[i] * side < -tol
                    if on_m and h not in plan[kind]:
                        plan[kind].append(h)
    return None if _plan_empty(plan) else plan


class _Applier:
    """Thi hành 1 kế hoạch topo trên bm (chỉ số trong R phải khớp bm lúc gọi)."""

    def __init__(self, bm, R, a, side, tol, ob=None):
        self.bm, self.R, self.a, self.side, self.tol = bm, R, a, side, tol
        self.ob = ob
        self.vmap = {}
        self.created = set()
        self.used = set()
        self._order = R.order("hv")
        self._sk = R.sorted("hv")
        self._cands = {}

    # ---- đỉnh đối xứng: lấy đỉnh có sẵn đúng vị trí soi, không có thì tạo
    def prepare_vert(self, v):
        """Gọi TRƯỚC khi xóa: nhớ sẵn các đỉnh đang nằm đúng chỗ soi của v (ref còn sống sau khi xóa thì dùng)."""
        if v in self._cands:
            return
        i = v.index
        if self.R.co[i, self.a] == 0.0:
            q = self.R.hv[i]
        else:
            q = self.R.mirror_hv(self.a)[i]
        l = int(np.searchsorted(self._sk, q, "left"))
        r = int(np.searchsorted(self._sk, q, "right"))
        self._cands[v] = [self.bm.verts[int(self._order[k])] for k in range(l, r)]

    def mirror_vert(self, v):
        m = self.vmap.get(v)
        if m is not None:
            return m
        a = self.a
        co = v.co
        if co[a] == 0.0:
            m = v
            # 2 nửa chưa hàn ở tâm: dùng đỉnh trùng chỗ thuộc nửa bên kia
            for c in self._cands.get(v, ()):
                if c is v or not c.is_valid or c.co != co:
                    continue
                if any(w.co[a] * self.side < -self.tol for f in c.link_faces for w in f.verts):
                    m = c
                    break
        else:
            mco = _mirror_co(co, a)
            cands = [c for c in self._cands.get(v, ()) if c.is_valid and c is not v and c.co == mco]
            # nhiều đỉnh trùng chỗ (mắt chạm đầu, bevel ra cạnh dài 0...): mỗi đỉnh nguồn 1 đỉnh đích riêng,
            # ưu tiên đỉnh có hàng xóm là ảnh soi hàng xóm của đỉnh nguồn
            cands = [c for c in cands if c not in self.used]
            if len(cands) > 1:
                want = {_mirror_co(e.other_vert(v).co, a).to_tuple() for e in v.link_edges}
                cands.sort(key=lambda c: -sum(1 for e in c.link_edges if e.other_vert(c).co.to_tuple() in want))
            if cands:
                m = cands[0]
            if m is None:
                m = self.bm.verts.new(mco, v)
                m.select = False
                m.hide = False
                self._fix_vert(v, m)
                self.created.add(m)
        self.vmap[v] = m
        self.used.add(m)
        return m

    def _fix_vert(self, src, dst):
        bm, a = self.bm, self.a
        for lay in bm.verts.layers.shape.values():
            try:
                dst[lay] = _mirror_co(src[lay], a)
            except Exception:
                pass
        dl = bm.verts.layers.deform.active
        if dl is not None:
            fm = getattr(self, "_flip", None)
            if fm is None:
                fm = self._flip = _flip_group_map(self.ob)
            if fm:
                dv = dst[dl]
                items = list(dv.items())
                if any(g in fm for g, _ in items):
                    dv.clear()
                    for g, w in items:
                        dv[fm.get(g, g)] = w

    # ---- UV: phép biến đổi UV bên nguồn -> bên kia, rút từ các cặp mặt có sẵn quanh cụm
    def uv_transforms(self, src_faces, del_idx, fm_of):
        bm = self.bm
        uv_layers = list(bm.loops.layers.uv.values())
        out = {}
        if not uv_layers or not src_faces:
            return out
        a, side, tol = self.a, self.side, self.tol
        # chia cụm theo đỉnh chung
        idx = {f.index: f for f in src_faces}
        comp = {}
        for f in src_faces:
            if f.index in comp:
                continue
            stack = [f]
            comp[f.index] = f.index
            while stack:
                g = stack.pop()
                for v in g.verts:
                    for h in v.link_faces:
                        if h.index in idx and h.index not in comp:
                            comp[h.index] = f.index
                            stack.append(h)
        clusters = {}
        for fi, root in comp.items():
            clusters.setdefault(root, []).append(idx[fi])
        for lay in uv_layers:
            for root, faces in clusters.items():
                T = self._fit_cluster(faces, lay, del_idx, fm_of)
                for f in faces:
                    out[(f.index, lay.name)] = T
        return out

    def _fit_cluster(self, faces, lay, del_idx, fm_of):
        """Phép biến đổi UV (bên nguồn -> bên kia) cho 1 cụm mặt: lấy các mặt gần nhất cùng đảo UV đã có mặt đối xứng,
        mỗi mặt cho 1 phép similarity; chọn nhóm đồng thuận lớn nhất (tránh lẫn đảo khác / vùng UV méo) rồi khớp lại."""
        a, side, tol = self.a, self.side, self.tol
        seen = {f.index for f in faces}
        queue = list(faces)
        pairs = []
        qi = 0
        while qi < len(queue) and len(seen) < 600 and len(pairs) < 12:
            f = queue[qi]
            qi += 1
            for e in f.edges:
                v0, v1 = e.verts
                for g in e.link_faces:
                    if g.index in seen:
                        continue
                    if any(w.co[a] * side < -tol for w in g.verts) and not any(w.co[a] * side > tol for w in g.verts):
                        continue          # không đi sang hẳn bên kia
                    if not _uv_linked(f, g, v0, v1, lay):
                        continue
                    seen.add(g.index)
                    queue.append(g)
                    j = fm_of(g.index)
                    if j < 0 or j in del_idx or j == g.index:
                        continue
                    gm = self.bm.faces[j]
                    by_co = {l.vert.co.to_tuple(): l for l in gm.loops}
                    ua, ub = [], []
                    for l in g.loops:
                        ml = by_co.get(_mirror_co(l.vert.co, a).to_tuple())
                        if ml is not None:
                            ua.append(l[lay].uv.copy())
                            ub.append(ml[lay].uv.copy())
                    if len(ua) >= 3:
                        pairs.append((ua, ub))
        if not pairs:
            return None
        Ts = [fit_2d_similarity_transform(ua, ub) for ua, ub in pairs]

        def agree(T, ua, ub):
            ext = max(max(p.x for p in ua) - min(p.x for p in ua), max(p.y for p in ua) - min(p.y for p in ua))
            eps = max(1e-6, ext * 1e-3)
            return all((_apply_T(T, p) - q).length <= eps for p, q in zip(ua, ub))
        best = None
        for T in Ts[:6]:
            grp = [k for k, (ua, ub) in enumerate(pairs) if agree(T, ua, ub)]
            if best is None or len(grp) > len(best):
                best = grp
        ua = [p for k in best for p in pairs[k][0]]
        ub = [q for k in best for q in pairs[k][1]]
        if all(tuple(p) == tuple(q) for p, q in zip(ua, ub)):
            return None                   # 2 bên dùng chung chỗ UV -> chép nguyên
        return fit_2d_similarity_transform(ua, ub)

    def run(self, plan):
        bm, R, a = self.bm, self.R, self.a
        _ensure(bm)
        temp = ([], [])
        if plan["bisect"]:
            return self._bisect(plan)
        faces = bm.faces
        del_idx = set(indices_of(R.fh, plan["delete"]).tolist())
        dfaces = [faces[i] for i in del_idx]
        mfaces = [faces[i] for i in indices_of(R.fh, plan["mirror"]).tolist()]
        wfaces = [faces[i] for i in indices_of(R.fh, plan["walls"]).tolist()]
        wire_del = [bm.edges[i] for i in indices_of(R.eh, plan["wire_del"]).tolist()]
        wire_add = [bm.edges[i] for i in indices_of(R.eh, plan["wire_add"]).tolist()]
        loose_del = [bm.verts[i] for i in indices_of(R.hv, plan["loose_del"]).tolist()]
        loose_add = [bm.verts[i] for i in indices_of(R.hv, plan["loose_add"]).tolist()]
        for f in mfaces:
            for v in f.verts:
                self.prepare_vert(v)
        for e in wire_add:
            for v in e.verts:
                self.prepare_vert(v)
        for v in loose_add:
            self.prepare_vert(v)
        mfh = R.mirror_fh(a)
        uvT = self.uv_transforms(mfaces, del_idx, (lambda i: int(R.find("fh", mfh[i:i + 1])[0]))) if mfaces else {}

        # --- xóa bên kia
        dverts = list(dict.fromkeys(v for f in dfaces for v in f.verts))     # giữ thứ tự (kết quả luôn như nhau)
        dedges = list(dict.fromkeys(e for f in dfaces for e in f.edges))
        # cạnh / đỉnh bên kia mà bản gốc bên nguồn đang là cạnh rời / đỉnh rời -> giữ lại (vd xóa đỉnh để lại cạnh rời)
        keep_e, keep_v = set(), set()
        if dedges and R.wire.any():
            q = R.mirror_eh(a)[np.fromiter((e.index for e in dedges), np.int64, len(dedges))]
            jj = R.find("eh", q)
            keep_e = {e for e, j in zip(dedges, jj.tolist()) if j >= 0 and R.wire[j] and j != e.index}
        if dverts and R.loose.any():
            q = R.mirror_hv(a)[np.fromiter((v.index for v in dverts), np.int64, len(dverts))]
            jj = R.find("hv", q)
            keep_v = {v for v, j in zip(dverts, jj.tolist()) if j >= 0 and R.loose[j] and j != v.index}
        for f in dfaces:
            if f.is_valid:
                bm.faces.remove(f)
        for e in dedges:
            if e.is_valid and not e.link_faces and e not in keep_e:
                bm.edges.remove(e)
        for v in dverts:
            if v.is_valid and not v.link_edges and v not in keep_v:
                bm.verts.remove(v)
        for e in wire_del:
            if e.is_valid and not e.link_faces:
                vs = list(e.verts)
                bm.edges.remove(e)
                for v in vs:
                    if v.is_valid and not v.link_edges:
                        bm.verts.remove(v)
        for v in loose_del:
            if v.is_valid and not v.link_edges:
                bm.verts.remove(v)

        # --- dựng bản soi
        e_items = _layer_items(bm.edges.layers)
        l_items = _layer_items(bm.loops.layers, skip_uv=True)
        uv_layers = list(bm.loops.layers.uv.values())
        new_faces = []
        for f in mfaces:
            if not f.is_valid:
                continue
            mv = [self.mirror_vert(v) for v in f.verts]
            rv = mv[::-1]
            if len(set(rv)) != len(rv) or bm.faces.get(rv) is not None:
                continue
            try:
                nf = bm.faces.new(rv, f)
            except ValueError:
                continue
            nf.select = False
            nf.hide = False
            nf.material_index = f.material_index
            nf.smooth = f.smooth
            new_faces.append((f, nf))
        new_set = {nf for _, nf in new_faces}
        for f, nf in new_faces:
            lm = {l.vert: l for l in nf.loops}
            for sl in f.loops:
                ml = lm[self.vmap[sl.vert]]
                for kind, lay in l_items:
                    try:
                        ml[lay] = sl[lay]
                    except Exception:
                        pass
                for lay in uv_layers:
                    su = sl[lay]
                    mu = ml[lay]
                    mu.uv = _apply_T(uvT.get((f.index, lay.name)), su.uv)
                    mu.pin_uv = su.pin_uv
            for se in f.edges:
                m0, m1 = self.vmap.get(se.verts[0]), self.vmap.get(se.verts[1])
                if m0 is None or m1 is None:
                    continue
                me = bm.edges.get((m0, m1))
                if me is not None and me is not se:
                    _copy_edge_attrs(se, me, e_items)
                    if not (m0.select and m1.select):
                        me.select = False
            nf.normal_update()
        # UV mới: khớp đúng bit với UV có sẵn của bên kia tại cùng đỉnh (không tạo đường rách li ti)
        if uv_layers and new_faces:
            for _, nf in new_faces:
                for ml in nf.loops:
                    v = ml.vert
                    if v in self.created:
                        continue
                    for lay in uv_layers:
                        u = ml[lay].uv
                        tu = tuple(u)
                        for ol in v.link_loops:
                            if ol.face in new_set:
                                continue
                            ou = ol[lay].uv
                            # so bằng tuple: Vector == của mathutils coi lệch 1 ulp là bằng nhau
                            if tuple(ou) != tu and (ou - u).length < UV_SNAP:
                                ml[lay].uv = ou.copy()
                                break
        # đỉnh mới: ẩn nếu vùng bên kia đang ẩn
        for _, nf in new_faces:
            if any(v.hide for v in nf.verts if v not in self.created and v.co[a] != 0.0):
                nf.hide = True
                for e in nf.edges:
                    if all(w.hide or w in self.created for w in e.verts):
                        e.hide = True
                for v in nf.verts:
                    if v in self.created:
                        v.hide = True

        # --- cạnh rời / đỉnh rời
        for e in wire_add:
            if not e.is_valid:
                continue
            m0, m1 = self.mirror_vert(e.verts[0]), self.mirror_vert(e.verts[1])
            if m0 is m1 or bm.edges.get((m0, m1)) is not None:
                continue
            ne = bm.edges.new((m0, m1), e)
            ne.select = False
            ne.hide = False
        for v in loose_add:
            if v.is_valid:
                self.mirror_vert(v)

        # --- vách trong nằm ở tâm (extrude mặt sát tâm): bỏ nếu kẹp giữa 2 nửa và bỏ đi không thủng
        for w in wfaces:
            if not w.is_valid or any(v.co[a] != 0.0 for v in w.verts):
                continue
            n = [len(e.link_faces) for e in w.edges]
            if any(c >= 3 for c in n) and not any(c == 2 for c in n):
                es, vs = list(w.edges), list(w.verts)
                bm.faces.remove(w)
                for e in es:
                    if e.is_valid and not e.link_faces:
                        bm.edges.remove(e)
                for v in vs:
                    if v.is_valid and not v.link_edges:
                        bm.verts.remove(v)
        return temp

    def _bisect(self, plan):
        bm, R, a = self.bm, self.R, self.a
        faces = [bm.faces[i] for i in indices_of(R.fh, plan["bisect"]).tolist()]
        if not faces:
            return ([], [])
        edges = list(dict.fromkeys(e for f in faces for e in f.edges))
        verts = list(dict.fromkeys(v for f in faces for v in f.verts))
        no = Vector((0.0, 0.0, 0.0))
        no[a] = 1.0
        res = bmesh.ops.bisect_plane(bm, geom=list(faces) + list(edges) + list(verts), dist=EXACT_TOL,
                                     plane_co=(0.0, 0.0, 0.0), plane_no=no,
                                     use_snap_center=False, clear_outer=False, clear_inner=False)
        tv, te = [], []
        for g in res["geom_cut"]:
            if isinstance(g, bmesh.types.BMVert):
                if g not in verts:
                    c = g.co.copy()
                    c[a] = 0.0
                    g.co = c
                    tv.append(g)
            elif isinstance(g, bmesh.types.BMEdge):
                if g not in edges:
                    te.append(g)
        return (tv, te)


def _uv_linked(f, g, v0, v1, lay):
    fa = fb = ga = gb = None
    for l in f.loops:
        if l.vert is v0:
            fa = l[lay].uv
        elif l.vert is v1:
            fb = l[lay].uv
    for l in g.loops:
        if l.vert is v0:
            ga = l[lay].uv
        elif l.vert is v1:
            gb = l[lay].uv
    return fa is not None and fb is not None and ga is not None and gb is not None and fa == ga and fb == gb


def _faces_mirror(f, g, a):
    fs = {_mirror_co(v.co, a).to_tuple() for v in f.verts}
    gs = {v.co.to_tuple() for v in g.verts}
    return fs == gs


def unbisect(bm, temp, a):
    """Hàn lại các vết cắt tạm ở tâm (nếu 2 bên là ảnh soi của nhau)."""
    tv, te = temp
    es = []
    for e in te:
        if e.is_valid and len(e.link_faces) == 2 and all(v.co[a] == 0.0 for v in e.verts):
            f, g = e.link_faces
            if _faces_mirror(f, g, a):
                es.append(e)
    if es:
        bmesh.ops.dissolve_edges(bm, edges=es, use_verts=False, use_face_split=False)
    vs = []
    for v in tv:
        if not v.is_valid or len(v.link_edges) != 2:
            continue
        e0, e1 = v.link_edges
        o0, o1 = e0.other_vert(v), e1.other_vert(v)
        if o1.co == _mirror_co(o0.co, a):
            vs.append(v)
    if vs:
        bmesh.ops.dissolve_verts(bm, verts=vs, use_face_split=False, use_boundary_tear=False)


def run_topology(bm, R, a, side, tol, plans, ob=None):
    """Thi hành lần lượt các pha (đã lập sẵn). Trả R cuối."""
    temp = ([], [])
    for plan in plans:
        t = _Applier(bm, R, a, side, tol, ob).run(plan)
        temp[0].extend(t[0])
        temp[1].extend(t[1])
        R = read_mesh(bm)
    if temp[0] or temp[1]:
        unbisect(bm, temp, a)
        R = read_mesh(bm)
    return R


# ============================================================================
# 3. Topo không đổi: dời đỉnh + thuộc tính + UV
# ============================================================================
def plan_moves(R, base, axes_idx):
    B = base.R
    if R.nv != B.nv:
        return []
    moved0 = np.any(R.co != B.co, axis=1)
    if not moved0.any():
        return []
    if R.vsel.all() and moved0.all():
        return []                     # dời cả mesh: tôn trọng thao tác của user
    co = R.co.copy()
    for a in axes_idx:
        vm = base.vmap(a)
        moved = np.any(co != B.co, axis=1)
        idx = np.nonzero(moved)[0]
        if not len(idx):
            continue
        j = vm[idx]
        okp = j >= 0
        i, j = idx[okp], j[okp]
        # đỉnh trên tâm: giữ trên tâm
        c = i == j
        ci = i[c]
        if len(ci):
            was0 = B.co[ci, a] == 0.0
            co[ci[was0], a] = 0.0
        i, j = i[~c], j[~c]
        if not len(i):
            continue
        exp = co[i].copy()
        exp[:, a] = -exp[:, a]
        exp += np.float32(0.0)
        bad = np.any(co[j] != exp, axis=1)
        i, j, exp = i[bad], j[bad], exp[bad]
        if not len(i):
            continue
        mj = moved[j]
        si, sj = R.vsel[i], R.vsel[j]
        side_i = np.sign(B.co[i, a]).astype(np.int64)
        pref = STATE["pref_side"].get(a, 1)
        take = (~mj) | (si & ~sj) | ((~si) & (~sj) & (side_i == pref))
        co[j[take]] = exp[take]
    ch = np.nonzero(np.any(co != R.co, axis=1))[0]
    return [(int(R.hv[k]), tuple(float(t) for t in co[k])) for k in ch.tolist()]


def plan_attrs(R, base, axes_idx, use_uv):
    B = base.R
    out = {"edge": [], "face": [], "vert": [], "uv": []}
    if (R.nv, R.ne, R.nf, R.nl) != (B.nv, B.ne, B.nf, B.nl) or not B.attrs or not R.attrs:
        return out
    groups = (("edge", ("seam", "sharp") + EDGE_ATTRS, base.emap, R.eh),
              ("face", ("material", "smooth"), base.fmap, R.fh),
              ("vert", VERT_ATTRS, base.vmap, R.hv))
    for kind, names, mapf, hashes in groups:
        for name in names:
            cur0, old = R.attrs.get(name), B.attrs.get(name)
            if cur0 is None or old is None or len(cur0) != len(old):
                continue
            if np.array_equal(cur0, old):
                continue
            cur = cur0.copy()
            for a in axes_idx:
                m = mapf(a)
                i = np.nonzero(cur != old)[0]
                j = m[i]
                ok = (j >= 0) & (j != i)
                i, j = i[ok], j[ok]
                ok = (cur0[j] == old[j]) & (cur[j] != cur[i])
                i, j = i[ok], j[ok]
                cur[j] = cur[i]
            for k in np.nonzero(cur != cur0)[0].tolist():
                v = cur[k]
                out[kind].append((int(hashes[k]), name, v.item() if hasattr(v, "item") else v))
    if use_uv and R.uv and B.uv:
        for name, cur0 in R.uv.items():
            old = B.uv.get(name)
            if old is None or old.shape != cur0.shape or np.array_equal(cur0, old):
                continue
            cur = cur0.copy()
            for a in axes_idx:
                lm, fm = base.lmap(a), base.fmap(a)
                ch = np.any(cur != old, axis=1)
                i = np.nonzero(ch)[0]
                j = lm[i]
                ok = (j >= 0) & (j != i)
                i, j = i[ok], j[ok]
                ok = ~np.any(cur0[j] != old[j], axis=1)
                i, j = i[ok], j[ok]
                if not len(i):
                    continue
                lf = R.loop_face
                mats = {}
                groups = {}
                for li, lj in zip(i.tolist(), j.tolist()):
                    f = int(lf[li])
                    g = int(fm[f])
                    T = mats.get(f)
                    if T is None:
                        sa = [Vector(old[k]) for k in range(B.ls[f], B.ls[f] + B.lt[f])]
                        sb = []
                        for k in range(B.ls[f], B.ls[f] + B.lt[f]):
                            mk = lm[k]
                            sb.append(Vector(old[mk]) if mk >= 0 else None)
                        if None in sb:
                            T = False
                        elif all(p == q for p, q in zip(sa, sb)):
                            T = True
                        else:
                            T = fit_2d_similarity_transform(sa, sb) or False
                        mats[f] = T
                    if T is False:
                        continue
                    key = (int(R.cv[lj]), float(old[lj][0]), float(old[lj][1]))
                    val = groups.get(key)
                    if val is None:
                        if T is True:
                            val = Vector(cur[li])
                        else:
                            d = Vector(cur[li]) - Vector(old[li])
                            val = Vector(old[lj]) + apply_2d_mat(T[2], d)
                        groups[key] = val
                    cur[lj] = (val.x, val.y)
            for k in np.nonzero(np.any(cur != cur0, axis=1))[0].tolist():
                f = int(R.loop_face[k])
                out["uv"].append((int(R.fh[f]), int(R.hv[R.cv[k]]), name, (float(cur[k][0]), float(cur[k][1]))))
    return out


def _attrs_empty(at):
    return not any(at[k] for k in at)


def apply_attrs(bm, R, at):
    _ensure(bm)
    name_of = {"edge": "eh", "face": "fh", "vert": "hv"}
    for kind, seq, keys in (("edge", bm.edges, R.eh), ("face", bm.faces, R.fh), ("vert", bm.verts, R.hv)):
        items = at.get(kind) or []
        if not items:
            continue
        idx = R.find(name_of[kind], np.array([h for h, _, _ in items], np.uint64))
        for (h, name, val), i in zip(items, idx.tolist()):
            if i < 0:
                continue
            el = seq[i]
            if name == "seam":
                el.seam = bool(val)
            elif name == "sharp":
                el.smooth = not bool(val)
            elif name == "material":
                el.material_index = int(val)
            elif name == "smooth":
                el.smooth = bool(val)
            else:
                lay = (bm.edges if kind == "edge" else bm.verts).layers.float.get(name)
                if lay is not None:
                    el[lay] = float(val)
    items = at.get("uv") or []
    if items:
        idx = R.find("fh", np.array([h for h, _, _, _ in items], np.uint64))
        for (fh, vh, name, uv), fi in zip(items, idx.tolist()):
            if fi < 0:
                continue
            lay = bm.loops.layers.uv.get(name)
            if lay is None:
                continue
            for l in bm.faces[fi].loops:
                if int(R.hv[l.vert.index]) == vh:
                    l[lay].uv = uv
                    break


# ============================================================================
# 4. Điều phối: đồng bộ 1 mesh, ghi nhớ để undo phát lại
# ============================================================================
def mesh_key(me):
    return getattr(me, "session_uid", None) or me.name


def native_axes(me):
    return tuple(i for i, k in enumerate(("use_mirror_x", "use_mirror_y", "use_mirror_z")) if getattr(me, k, False))


def get_settings(scene=None):
    scene = scene or bpy.context.scene
    return getattr(scene, "topo_uv_sym_v8", None)


def _remember(key, fp, steps):
    mem = STATE["memory"]
    mem[(key, fp)] = steps
    mem.move_to_end((key, fp))
    while len(mem) > MEMORY_MAX:
        mem.popitem(last=False)


def _update_pref_side(R, axes_idx, tol):
    if not R.vsel.any():
        return
    c = R.co[R.vsel].mean(axis=0)
    for a in axes_idx:
        if c[a] > tol:
            STATE["pref_side"][a] = 1
        elif c[a] < -tol:
            STATE["pref_side"][a] = -1


def _finish(ob, bm, topo):
    me = ob.data
    if topo:
        bm.normal_update()
    try:
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=topo)
    except TypeError:
        bmesh.update_edit_mesh(me)


def establish(ob, settings, snap=True):
    """Lấy baseline mới (khi bật, vào Edit Mode). snap: nắn các cặp lệch < sai số cho đối xứng tuyệt đối."""
    me = ob.data
    axes_idx = native_axes(me)
    key = mesh_key(me)
    if not axes_idx:
        STATE["bases"].pop(key, None)
        return None
    bm = bmesh.from_edit_mesh(me)
    tol = settings.merge_dist
    R = read_mesh(bm)
    fp0 = R.fp
    steps = []
    if snap:
        for a in axes_idx:
            mv = plan_snap(R, a, 1, tol)
            if mv:
                apply_moves(bm, R, mv)
                steps.append(("moves", mv))
                R = read_mesh(bm)
    if steps:
        _remember(key, fp0, steps)      # Ctrl+Z về lúc vào Edit Mode -> nắn lại y hệt
        _finish(ob, bm, False)
    R = read_mesh(bm, attrs=True, sel=True)
    base = Base(R, axes_idx, tol)
    STATE["bases"][key] = base
    STATE["fresh"].add(key)
    return base


def sync_object(ob, settings):
    """Đồng bộ 1 object đang Edit Mode. Trả True nếu đã sửa mesh."""
    me = ob.data
    axes_idx = native_axes(me)
    key = mesh_key(me)
    if not axes_idx:
        STATE["bases"].pop(key, None)
        return False
    base = STATE["bases"].get(key)
    if base is None or base.tol != settings.merge_dist:
        establish(ob, settings, snap=base is None)
        return False
    bm = bmesh.from_edit_mesh(me)
    tol = settings.merge_dist
    R = read_mesh(bm, attrs=True, sel=True)
    B = base.R
    if R.fp == B.fp and _attrs_same(R, B):
        base.R = R                      # chỉ đổi vùng chọn: giữ baseline, cập nhật selection
        STATE["fresh"].add(key)
        return False
    _update_pref_side(R, axes_idx, tol)
    fp0 = R.fp
    steps = []
    topo = False
    same_topo = (R.nv, R.ne, R.nf, R.nl) == (B.nv, B.ne, B.nf, B.nl) and np.array_equal(R.cv, B.cv) \
        and np.array_equal(R.ev, B.ev) and np.array_equal(R.ls, B.ls)
    if same_topo:
        # thuộc tính trước, dời đỉnh sau: cả 2 dùng chung 1 lần đọc (hash theo vị trí lúc đọc)
        at = plan_attrs(R, base, axes_idx, settings.preserve_uv)
        moves = plan_moves(R, base, axes_idx)
        if not _attrs_empty(at):
            apply_attrs(bm, R, at)
            steps.append(("attrs", at))
        if moves:
            apply_moves(bm, R, moves)
            steps.append(("moves", moves))
    else:
        for n_axis, a in enumerate(axes_idx):
            if R is None:
                R = read_mesh(bm)
            side = decide_side(R, base, a, tol)
            mv = plan_snap(R, a, side, tol, cand=snap_candidates(R, B, a))
            if mv:
                apply_moves(bm, R, mv)
                steps.append(("moves", mv))
                R = read_mesh(bm)
            plans = []
            temp = ([], [])
            for _phase in range(4):
                plan = plan_topology(bm, R, base, a, side, tol)
                if plan is None:
                    break
                t = _Applier(bm, R, a, side, tol, ob).run(plan)
                temp[0].extend(t[0])
                temp[1].extend(t[1])
                plans.append(plan)
                topo = True
                R = None
                if not plan["bisect"]:
                    break
                R = read_mesh(bm)
            if temp[0] or temp[1]:
                unbisect(bm, temp, a)
                R = None
            if plans:
                steps.append(("topo", a, side, plans))
    if steps:
        _remember(key, fp0, steps)
        _finish(ob, bm, topo)
        R = read_mesh(bm, attrs=True, sel=True)
    elif not hasattr(R, "esel") or not R.attrs:
        R = read_mesh(bm, attrs=True, sel=True)
    STATE["bases"][key] = Base(R, axes_idx, tol)
    STATE["fresh"].add(key)
    return bool(steps)


def _attrs_same(R, B):
    if R.attrs.keys() != B.attrs.keys() or R.uv.keys() != B.uv.keys():
        return False
    for k, v in R.attrs.items():
        if not np.array_equal(v, B.attrs[k]):
            return False
    for k, v in R.uv.items():
        if not np.array_equal(v, B.uv[k]):
            return False
    return True


def replay(ob, settings, steps):
    me = ob.data
    bm = bmesh.from_edit_mesh(me)
    tol = settings.merge_dist
    topo = False
    for st in steps:
        R = read_mesh(bm)
        if st[0] == "moves":
            apply_moves(bm, R, st[1])
        elif st[0] == "attrs":
            apply_attrs(bm, R, st[1])
        elif st[0] == "topo":
            _, a, side, plans = st
            run_topology(bm, R, a, side, tol, plans, ob)
            topo = True
    _finish(ob, bm, topo)


def edit_mesh_objects():
    out = []
    seen = set()
    wm = bpy.context.window_manager
    wins = list(wm.windows) if wm else []
    layers = [w.view_layer for w in wins if w.view_layer] or [bpy.context.view_layer]
    for vl in layers:
        if vl is None:
            continue
        obs = list(vl.objects.selected)
        act = vl.objects.active
        if act is not None and act not in obs:
            obs.append(act)
        for ob in obs:
            if ob and ob.type == 'MESH' and ob.mode == 'EDIT' and ob.data is not None:
                k = mesh_key(ob.data)
                if k not in seen:
                    seen.add(k)
                    out.append(ob)
    return out


def sync_now(context=None):
    """Đồng bộ ngay mọi mesh đang Edit Mode (bỏ qua chờ modal). Dùng cho test / nút bấm."""
    settings = get_settings()
    if not settings or not settings.enabled:
        return False
    did = False
    for ob in edit_mesh_objects():
        did |= sync_object(ob, settings)
        STATE["sel_dirty"].add(mesh_key(ob.data))
    update_overlay_all()
    return did


# ============================================================================
# 5. Timer + handler
# ============================================================================
def _busy(wm):
    other = False
    for win in wm.windows:
        for op in getattr(win, "modal_operators", ()):
            if op.bl_idname.startswith(_BUSY_OPS):
                return True
            other = True
    if other and time.perf_counter() < STATE["busy_until"]:
        return True
    return False


def topo_symmetry_timer():
    if STATE["processing"]:
        return 0.05
    try:
        settings = get_settings()
        if not settings or not settings.enabled:
            if STATE["bases"]:
                STATE["bases"].clear()
            clear_overlay_data()
            return 0.25
        obs = edit_mesh_objects()
        keys = {mesh_key(ob.data) for ob in obs}
        for k in list(STATE["bases"]):
            if k not in keys:
                STATE["bases"].pop(k, None)
        if not obs:
            STATE["edit_keys"] = set()
            clear_overlay_data()
            return 0.2
        wm = bpy.context.window_manager
        if _busy(wm):
            refresh_overlay_live()
            return 0.03
        STATE["processing"] = True
        try:
            for ob in obs:
                k = mesh_key(ob.data)
                fresh = k not in STATE["edit_keys"] or k not in STATE["bases"]
                if fresh:
                    establish(ob, settings, snap=True)
                    STATE["sel_dirty"].add(k)
                elif k in STATE["dirty"]:
                    STATE["dirty"].pop(k, None)
                    sync_object(ob, settings)
                    STATE["sel_dirty"].add(k)
            STATE["edit_keys"] = keys
            if STATE["sel_dirty"]:
                update_overlay_all()
            for ob in obs:                       # thống kê cho popover (số mặt chưa đối xứng)
                base = STATE["bases"].get(mesh_key(ob.data))
                if base is not None:
                    for a in base.axes:
                        if a not in base._stats:
                            base.stats(a)
        finally:
            STATE["processing"] = False
    except Exception as ex:
        STATE["processing"] = False
        STATE["last_error"] = repr(ex)
        import traceback
        traceback.print_exc()
    return 0.05


@persistent
def on_depsgraph_update(scene, depsgraph):
    if STATE["processing"]:
        return
    settings = getattr(scene, "topo_uv_sym_v8", None)
    if not settings or not settings.enabled:
        return
    now = time.perf_counter()
    for u in depsgraph.updates:
        idb = u.id
        if not isinstance(idb, bpy.types.Mesh):
            continue
        orig = getattr(idb, "original", idb)
        if not getattr(orig, "is_editmode", False):
            continue
        k = mesh_key(orig)
        if u.is_updated_geometry:
            STATE["dirty"][k] = now
            STATE["busy_until"] = now + 0.3
        STATE["sel_dirty"].add(k)


@persistent
def on_undo_redo_post(scene, *_):
    settings = getattr(scene, "topo_uv_sym_v8", None)
    if not settings or not settings.enabled or STATE["processing"]:
        return
    STATE["processing"] = True
    try:
        for ob in edit_mesh_objects():
            me = ob.data
            key = mesh_key(me)
            STATE["dirty"].pop(key, None)
            if not native_axes(me):
                continue
            bm = bmesh.from_edit_mesh(me)
            R = read_mesh(bm)
            steps = STATE["memory"].get((key, R.fp))
            if steps:
                replay(ob, settings, steps)
            STATE["bases"].pop(key, None)
            establish(ob, settings, snap=False)
            STATE["sel_dirty"].add(key)
        STATE["edit_keys"] = {mesh_key(o.data) for o in edit_mesh_objects()}
        update_overlay_all()
    except Exception as ex:
        STATE["last_error"] = repr(ex)
        import traceback
        traceback.print_exc()
    finally:
        STATE["processing"] = False


@persistent
def on_load_post(*_):
    STATE["bases"].clear()
    STATE["memory"].clear()
    STATE["dirty"].clear()
    STATE["sel_dirty"].clear()
    STATE["edit_keys"] = set()
    OVERLAY_DATA_clear()


# ============================================================================
# 6. Vẽ màu tím: phần tử đối xứng của vùng đang chọn (3D + UV Editor)
# ============================================================================
def OVERLAY_DATA_clear():
    for v in OVERLAY_DATA.values():
        v.clear()


def tag_redraw_all_views():
    wm = bpy.context.window_manager
    if not wm:
        return
    for win in wm.windows:
        scr = win.screen
        if not scr:
            continue
        for area in scr.areas:
            if area.type in ("VIEW_3D", "IMAGE_EDITOR"):
                area.tag_redraw()


def clear_overlay_data():
    if any(OVERLAY_DATA.values()):
        OVERLAY_DATA_clear()
        STATE["live"] = None
        tag_redraw_all_views()


def _combos(axes_idx):
    out = []
    n = len(axes_idx)
    for m in range(1, 1 << n):
        out.append(tuple(axes_idx[k] for k in range(n) if m >> k & 1))
    return out


def update_overlay_all():
    settings = get_settings()
    STATE["sel_dirty"].clear()
    OVERLAY_DATA_clear()
    STATE["live"] = None
    fresh = STATE["fresh"]
    if not settings or not settings.enabled or not settings.show_purple_mirror:
        fresh.clear()
        tag_redraw_all_views()
        return
    try:
        for ob in edit_mesh_objects():
            k = mesh_key(ob.data)
            base = STATE["bases"].get(k)
            R = base.R if (base is not None and k in fresh and hasattr(base.R, "esel")) else None
            _overlay_object(ob, settings, R)
    except Exception as ex:
        STATE["last_error"] = repr(ex)
    fresh.clear()
    tag_redraw_all_views()


def _overlay_object(ob, settings, R=None):
    me = ob.data
    axes_idx = native_axes(me)
    if not axes_idx:
        return
    bm = bmesh.from_edit_mesh(me)
    if R is None or R.nv != len(bm.verts):
        R = read_mesh(bm, sel=True)
    if not R.vsel.any():
        return
    mode = bm.select_mode
    mw = np.array(ob.matrix_world, np.float64)
    live = {"ob": ob.name, "vidx": [], "lines": [], "tris": [], "flips": [], "mw": mw}
    sv = np.nonzero(R.vsel)[0]
    se = np.nonzero(R.esel)[0] if R.ne else np.zeros(0, np.int64)
    sf = np.nonzero(R.fsel)[0] if R.nf else np.zeros(0, np.int64)
    hsv, hse, hsf = np.sort(R.hv[sv]), np.sort(R.eh[se]), np.sort(R.fh[sf])
    for combo in _combos(axes_idx):
        flip = np.ones(3, np.float32)
        for a in combo:
            flip[a] = -1
        hm = vhash(R.co * flip + np.float32(0.0))
        pts, lines, tris = [], [], []
        # bỏ phần tử mà ảnh soi của nó cũng đang được chọn (chọn cả 2 bên thì không cần tô)
        if "VERT" in mode and len(sv):
            pts = sv[~member(hm[sv], hsv)]
        if len(se):
            lines = R.ev[se[~member(edge_sum(hm, R.ev[se]), hse)]]
        if len(sf) and ("FACE" in mode or "EDGE" in mode):
            fl = R.loop_face
            sel_l = R.fsel[fl]
            fmh = np.zeros(R.nf, np.uint64)
            fmh[sf] = np.add.reduceat(np.where(sel_l, hm[R.cv], np.uint64(0)), R.ls)[sf] + \
                R.lt[sf].astype(np.uint64) * _K[5]
            vis = sf[~member(fmh[sf], hsf)]
            if "FACE" in mode:
                for f in vis.tolist():
                    s0, n = int(R.ls[f]), int(R.lt[f])
                    vs = R.cv[s0:s0 + n]
                    for k in range(1, n - 1):
                        tris.append((vs[0], vs[k], vs[k + 1]))
            if len(vis) and len(vis) < 20000:
                _uv_overlay(R, bm, vis, R.find("fh", fmh[vis]), combo)
        live["vidx"].append(np.asarray(pts, np.int64))
        live["lines"].append(np.asarray(lines, np.int64).reshape(-1, 2))
        live["tris"].append(np.asarray(tris, np.int64).reshape(-1, 3))
        live["flips"].append(flip)
    STATE["live"] = live
    _emit_live(live, R.co)


def _emit_live(live, co):
    mw = live["mw"]

    def world(p):
        p = p.astype(np.float64)
        return (p @ mw[:3, :3].T + mw[:3, 3]).tolist()
    for vidx, lines, tris, flip in zip(live["vidx"], live["lines"], live["tris"], live["flips"]):
        mco = co * flip
        if len(vidx):
            OVERLAY_DATA["points"].extend(world(mco[vidx]))
        if len(lines):
            OVERLAY_DATA["lines"].extend(world(mco[lines.reshape(-1)]))
        if len(tris):
            OVERLAY_DATA["tris"].extend(world(mco[tris.reshape(-1)]))


def refresh_overlay_live():
    """Đang kéo (modal): cập nhật vị trí tím theo đỉnh thật, chỉ khi vùng chọn nhỏ."""
    live = STATE.get("live")
    if not live:
        return
    ob = bpy.data.objects.get(live["ob"])
    if ob is None or ob.mode != 'EDIT':
        return
    idx = set()
    for vidx, lines, tris in zip(live["vidx"], live["lines"], live["tris"]):
        idx.update(vidx.tolist())
        idx.update(lines.reshape(-1).tolist())
        idx.update(tris.reshape(-1).tolist())
    if not idx or len(idx) > 4000:
        return
    bm = bmesh.from_edit_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    n = len(bm.verts)
    if max(idx) >= n:
        return
    co = np.zeros((n, 3), np.float32) if n < 200000 else None
    if co is None:
        return
    for i in idx:
        co[i] = bm.verts[i].co
    live["mw"] = np.array(ob.matrix_world, np.float64)
    for k in ("points", "lines", "tris"):
        OVERLAY_DATA[k].clear()
    _emit_live(live, co)
    tag_redraw_all_views()


def _uv_overlay(R, bm, vis, fm, combo):
    lay = bm.loops.layers.uv.active
    if lay is None:
        return
    uv = R.uv.get(lay.name) if R.uv else None
    if uv is None:
        me = _tmp_mesh()        # R vừa đọc từ bm này: đọc riêng lớp UV đang dùng
        if len(me.loops) != R.nl:
            return
        uv = _attr(me, (lay.name,), R.nl, np.float32, "vector", 2)
        if uv is None:
            return
    pts = set()
    for g in fm.tolist():
        if g < 0:
            continue
        s0, n = int(R.ls[g]), int(R.lt[g])
        for k in range(n):
            a = uv[s0 + k]
            b = uv[s0 + (k + 1) % n]
            OVERLAY_DATA["uv_lines"].append((float(a[0]), float(a[1])))
            OVERLAY_DATA["uv_lines"].append((float(b[0]), float(b[1])))
            pts.add((round(float(a[0]), 5), round(float(a[1]), 5)))
    OVERLAY_DATA["uv_points"].extend(pts)


def get_uniform_shader():
    try:
        return gpu.shader.from_builtin("UNIFORM_COLOR")
    except Exception:
        return gpu.shader.from_builtin("3D_UNIFORM_COLOR")


def draw_purple_mirror_3d_callback():
    context = bpy.context
    if context.mode != "EDIT_MESH":
        return
    settings = get_settings(context.scene)
    if not settings or not settings.enabled or not settings.show_purple_mirror:
        return
    pts, lines, tris = OVERLAY_DATA["points"], OVERLAY_DATA["lines"], OVERLAY_DATA["tris"]
    if not pts and not lines and not tris:
        return
    shader = get_uniform_shader()
    alpha = settings.overlay_alpha
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    try:
        shader.bind()
        if tris:
            shader.uniform_float("color", (0.75, 0.20, 1.0, alpha))
            batch_for_shader(shader, "TRIS", {"pos": tris}).draw(shader)
        if lines:
            gpu.state.line_width_set(3.0)
            shader.uniform_float("color", (0.85, 0.30, 1.0, min(1.0, alpha + 0.55)))
            batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)
        if pts:
            gpu.state.point_size_set(9.0)
            shader.uniform_float("color", (0.92, 0.38, 1.0, 1.0))
            batch_for_shader(shader, "POINTS", {"pos": pts}).draw(shader)
    except Exception:
        pass
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.line_width_set(1.0)
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


def draw_purple_mirror_uv_callback():
    context = bpy.context
    if context.mode != "EDIT_MESH":
        return
    space = context.space_data
    if not space or space.type != "IMAGE_EDITOR" or getattr(space, "mode", "") != "UV":
        return
    settings = get_settings(context.scene)
    if not settings or not settings.enabled or not settings.show_purple_mirror:
        return
    uv_pts, uv_lines = OVERLAY_DATA["uv_points"], OVERLAY_DATA["uv_lines"]
    if not uv_pts and not uv_lines:
        return
    region = context.region
    if not region or not hasattr(region, "view2d"):
        return
    v2d = region.view2d
    pixel_pts = [v2d.view_to_region(u, v, clip=False) for u, v in uv_pts]
    pixel_lines = [v2d.view_to_region(u, v, clip=False) for u, v in uv_lines]
    shader = get_uniform_shader()
    gpu.state.blend_set("ALPHA")
    try:
        shader.bind()
        if pixel_lines:
            gpu.state.line_width_set(2.5)
            shader.uniform_float("color", (0.85, 0.30, 1.0, 0.85))
            batch_for_shader(shader, "LINES", {"pos": pixel_lines}).draw(shader)
        if pixel_pts:
            gpu.state.point_size_set(8.0)
            shader.uniform_float("color", (0.95, 0.40, 1.0, 1.0))
            batch_for_shader(shader, "POINTS", {"pos": pixel_pts}).draw(shader)
    except Exception:
        pass
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")


# ============================================================================
# 7. Operator
# ============================================================================
class MESH_OT_topo_sym_snap_selected(bpy.types.Operator):
    bl_idname = "mesh.topo_sym_snap_selected"
    bl_label = "Ép đối xứng đỉnh đang chọn"
    bl_description = "Các đỉnh bên kia (màu tím) nhảy về đúng tọa độ đối xứng tuyệt đối của các đỉnh đang chọn"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        ob = context.edit_object
        return ob is not None and ob.type == 'MESH'

    def execute(self, context):
        settings = get_settings(context.scene)
        ob = context.edit_object
        me = ob.data
        axes_idx = native_axes(me)
        if not axes_idx:
            me.use_mirror_x = True
            axes_idx = (0,)
        tol = settings.merge_dist if settings else 0.0005
        bm = bmesh.from_edit_mesh(me)
        _ensure(bm)
        sel = [v for v in bm.verts if v.select]
        if not sel:
            self.report({'WARNING'}, "Chưa chọn đỉnh nào")
            return {'CANCELLED'}
        radius = max(tol * 20.0, 0.01)
        n = 0
        for a in axes_idx:
            kd = KDTree(len(bm.verts))
            for v in bm.verts:
                kd.insert(v.co, v.index)
            kd.balance()
            for v in sel:
                if abs(v.co[a]) <= tol:
                    c = v.co.copy()
                    c[a] = 0.0
                    v.co = c
                    continue
                target = _mirror_co(v.co, a)
                best = None
                for co, i, d in kd.find_range(target, radius):
                    w = bm.verts[i]
                    if w is v or w.select or w.co[a] * v.co[a] > 0:
                        continue
                    if best is None or d < best[1]:
                        best = (w, d)
                if best is not None and best[0].co != target:
                    best[0].co = target
                    n += 1
        bm.normal_update()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=False)
        if settings and settings.enabled:
            establish(ob, settings, snap=False)
            update_overlay_all()
        self.report({'INFO'}, f"Đã ép {n} đỉnh về đúng đối xứng")
        return {"FINISHED"}


class MESH_OT_topo_sym_symmetrize(bpy.types.Operator):
    bl_idname = "mesh.topo_sym_symmetrize"
    bl_label = "Làm đối xứng cả mesh"
    bl_description = ("Dựng lại bên kia theo bên nguồn (giữ UV / seam / material, không cắt thêm đường tâm nếu không cần). "
                      "Dùng khi mesh chưa đối xứng nên Symmetry chưa đồng bộ được")
    bl_options = {"REGISTER", "UNDO"}

    direction: bpy.props.EnumProperty(
        name="Hướng",
        items=[("POS", "+ → −", "Lấy bên dương làm gốc"), ("NEG", "− → +", "Lấy bên âm làm gốc")],
        default="POS",
    )
    axis: bpy.props.EnumProperty(
        name="Trục",
        items=[("AUTO", "Theo trục đang bật", ""), ("X", "X", ""), ("Y", "Y", ""), ("Z", "Z", "")],
        default="AUTO",
    )

    @classmethod
    def poll(cls, context):
        ob = context.edit_object
        return ob is not None and ob.type == 'MESH'

    def execute(self, context):
        settings = get_settings(context.scene)
        tol = settings.merge_dist if settings else 0.0005
        side = 1 if self.direction == "POS" else -1
        n_total = 0
        for ob in edit_mesh_objects() or [context.edit_object]:
            me = ob.data
            if self.axis == "AUTO":
                axes_idx = native_axes(me) or (0,)
            else:
                axes_idx = ("XYZ".index(self.axis),)
            bm = bmesh.from_edit_mesh(me)
            R = read_mesh(bm)
            for a in axes_idx:
                mv = plan_snap(R, a, side, tol)
                if mv:
                    apply_moves(bm, R, mv)
                    R = read_mesh(bm)
                temp = ([], [])
                for _phase in range(4):
                    plan = plan_topology(bm, R, None, a, side, tol, force=True)
                    if plan is None:
                        break
                    n_total += sum(len(plan[k]) for k in ("bisect", "delete", "mirror"))
                    t = _Applier(bm, R, a, side, tol, ob).run(plan)
                    temp[0].extend(t[0])
                    temp[1].extend(t[1])
                    R = read_mesh(bm)
                    if not plan["bisect"]:
                        break
                if temp[0] or temp[1]:
                    unbisect(bm, temp, a)
                    R = read_mesh(bm)
            _finish(ob, bm, True)
            if settings and settings.enabled:
                STATE["bases"].pop(mesh_key(me), None)
                establish(ob, settings, snap=False)
        update_overlay_all()
        self.report({'INFO'}, f"Đã làm đối xứng ({n_total} mặt được dựng lại / xóa)")
        return {"FINISHED"}


# ============================================================================
# 8. Giao diện
# ============================================================================
def on_toggle_enabled(settings, context):
    STATE["bases"].clear()
    STATE["dirty"].clear()
    if settings.enabled:
        for ob in edit_mesh_objects():
            me = ob.data
            if not native_axes(me):
                me.use_mirror_x = True
            establish(ob, settings, snap=True)
        STATE["edit_keys"] = {mesh_key(o.data) for o in edit_mesh_objects()}
        update_overlay_all()
    else:
        clear_overlay_data()


class TOPOSYM_PG_settings_v8(bpy.types.PropertyGroup):
    enabled: bpy.props.BoolProperty(
        name="Topo & UV Symmetry",
        description="Topo 1 bên, bên kia tự cập nhật (extrude, cắt, xóa, merge, bevel...). Trục theo nút Symmetry X/Y/Z của Blender",
        default=False,
        update=on_toggle_enabled,
    )
    show_purple_mirror: bpy.props.BoolProperty(
        name="Highlight tím (3D & UV)",
        description="Tô tím phần tử đối xứng của vùng đang chọn trên 3D Viewport và UV Editor",
        default=True,
        update=lambda s, c: update_overlay_all(),
    )
    overlay_alpha: bpy.props.FloatProperty(
        name="Độ đậm màu tím",
        description="Độ đậm của lớp phủ màu tím bên phía đối xứng",
        default=0.35, min=0.05, max=0.9, subtype="FACTOR",
        update=lambda s, c: tag_redraw_all_views(),
    )
    preserve_uv: bpy.props.BoolProperty(
        name="Đồng bộ & Bảo toàn UV",
        description="Mặt dựng lại bên kia lấy UV theo bố cục UV có sẵn; sửa UV 1 bên trong UV Editor thì bên kia theo",
        default=True,
    )
    merge_dist: bpy.props.FloatProperty(
        name="Merge Distance",
        description="Đỉnh cách tâm ít hơn mức này coi là nằm trên tâm; cặp đỉnh lệch ít hơn mức này được nắn cho đối xứng",
        default=0.0005, min=0.00001, max=0.1, step=0.01, precision=4,
    )


def status_lines(context):
    out = []
    ob = context.edit_object
    if not ob or ob.type != 'MESH':
        return out
    base = STATE["bases"].get(mesh_key(ob.data))
    if base is None:
        return out
    for a in native_axes(ob.data):
        st = base._stats.get(a)          # timer tính sẵn lúc rảnh (không tính nặng trong lúc vẽ)
        if st is None:
            continue
        out.append((a, st[1]))
    return out


def draw_symmetry_ui(layout, context, compact=False):
    """Vẽ UI đầy đủ (dùng cho popover và có thể gọi từ N_Addons). Chỉ dùng layout truyền vào."""
    settings = get_settings(context.scene)
    if not settings:
        return
    col = layout.column(align=True)
    if not compact:
        row = col.row(align=True)
        row.scale_y = 1.2
        row.prop(settings, "enabled", text="Bật Topo & UV Symmetry",
                 icon="CHECKBOX_HLT" if settings.enabled else "CHECKBOX_DEHLT", toggle=True)
    ob = context.edit_object
    if ob and ob.type == 'MESH':
        row = col.row(align=True)
        row.label(text="Trục:")
        row.prop(ob.data, "use_mirror_x", text="X", toggle=True)
        row.prop(ob.data, "use_mirror_y", text="Y", toggle=True)
        row.prop(ob.data, "use_mirror_z", text="Z", toggle=True)
    if settings.enabled:
        for a, n in status_lines(context):
            r = col.row()
            if n:
                r.alert = True
                r.label(text=f"{AXES[a]}: {n} mặt chưa đối xứng (không đồng bộ chỗ đó)", icon="ERROR")
            else:
                r.label(text=f"{AXES[a]}: đối xứng ✓", icon="CHECKMARK")
    col.separator()
    col.prop(settings, "show_purple_mirror")
    if settings.show_purple_mirror:
        col.prop(settings, "overlay_alpha")
    col.separator()
    col.prop(settings, "preserve_uv")
    col.prop(settings, "merge_dist", text="Sai số tâm")
    if ob and ob.type == 'MESH':
        col.separator()
        col.operator("mesh.topo_sym_snap_selected", icon="MOD_MIRROR")
        row = col.row(align=True)
        op = row.operator("mesh.topo_sym_symmetrize", text="Đối xứng  + → −", icon="MOD_MIRROR")
        op.direction = "POS"
        op = row.operator("mesh.topo_sym_symmetrize", text="− → +")
        op.direction = "NEG"
    if STATE.get("last_error"):
        col.label(text="Lỗi: " + STATE["last_error"][:60], icon="ERROR")


class VIEW3D_PT_topo_symmetry_popover_v8(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "HEADER"
    bl_label = "Topo & UV Symmetry"
    bl_ui_units_x = 15

    def draw(self, context):
        draw_symmetry_ui(self.layout, context, compact=True)


def draw_compact_button(layout, context):
    settings = get_settings(context.scene)
    if not settings:
        return
    row = layout.row(align=True)
    row.prop(settings, "enabled", text="",
             icon="CHECKBOX_HLT" if settings.enabled else "CHECKBOX_DEHLT", toggle=True)
    row.popover(panel="VIEW3D_PT_topo_symmetry_popover_v8", text="")


def draw_in_tool_header(self, context):
    if context.mode == "EDIT_MESH":
        draw_compact_button(self.layout, context)


def draw_in_main_header(self, context):
    if context.mode == "EDIT_MESH" and not context.space_data.show_region_tool_header:
        draw_compact_button(self.layout, context)


# ============================================================================
# 9. Đăng ký
# ============================================================================
CLASSES = (
    MESH_OT_topo_sym_snap_selected,
    MESH_OT_topo_sym_symmetrize,
    TOPOSYM_PG_settings_v8,
    VIEW3D_PT_topo_symmetry_popover_v8,
)

_HANDLER_NAMES = ("on_undo_redo_post", "on_depsgraph_update", "on_load_post")


def cleanup_legacy_timers_and_handlers():
    for prop_name in ("topo_sym_settings", "topo_uv_sym_v3", "topo_uv_sym_v4", "topo_uv_sym_v5",
                      "topo_uv_sym_v6", "topo_uv_sym_v7", "topo_uv_sym_v8"):
        if hasattr(bpy.types.Scene, prop_name):
            try:
                delattr(bpy.types.Scene, prop_name)
            except Exception:
                pass
    ns = bpy.app.driver_namespace
    for t_key in ("_topo_uv_sym_v3_timer", "_topo_uv_sym_v4_timer", "_topo_uv_sym_v5_timer", "_topo_uv_sym_v6_timer",
                  "_topo_uv_sym_v7_timer", "_topo_uv_sym_v8_timer", TIMER_KEY):
        old = ns.get(t_key)
        if old is not None:
            try:
                if bpy.app.timers.is_registered(old):
                    bpy.app.timers.unregister(old)
            except Exception:
                pass
            ns.pop(t_key, None)
    for d_key in ("_topo_uv_sym_v5_draw", "_topo_uv_sym_v6_draw", "_topo_uv_sym_v7_draw",
                  "_topo_uv_sym_v8_draw3d", DRAW_3D_KEY):
        old = ns.get(d_key)
        if old is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(old, "WINDOW")
            except Exception:
                pass
            ns.pop(d_key, None)
    for d_key in ("_topo_uv_sym_v8_drawuv", DRAW_UV_KEY):
        old = ns.get(d_key)
        if old is not None:
            try:
                bpy.types.SpaceImageEditor.draw_handler_remove(old, "WINDOW")
            except Exception:
                pass
            ns.pop(d_key, None)
    for h_list in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post,
                   bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.load_post):
        for fn in list(h_list):
            if getattr(fn, "__name__", "") in _HANDLER_NAMES and \
                    "symmetry_pro" in (getattr(fn, "__module__", "") or ""):
                try:
                    h_list.remove(fn)
                except ValueError:
                    pass


def register():
    cleanup_legacy_timers_and_handlers()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.topo_uv_sym_v8 = bpy.props.PointerProperty(type=TOPOSYM_PG_settings_v8)
    bpy.types.VIEW3D_HT_tool_header.append(draw_in_tool_header)
    bpy.types.VIEW3D_HT_header.append(draw_in_main_header)
    bpy.app.handlers.undo_post.append(on_undo_redo_post)
    bpy.app.handlers.redo_post.append(on_undo_redo_post)
    bpy.app.handlers.depsgraph_update_post.append(on_depsgraph_update)
    bpy.app.handlers.load_post.append(on_load_post)
    ns = bpy.app.driver_namespace
    ns[DRAW_3D_KEY] = bpy.types.SpaceView3D.draw_handler_add(draw_purple_mirror_3d_callback, (), "WINDOW", "POST_VIEW")
    ns[DRAW_UV_KEY] = bpy.types.SpaceImageEditor.draw_handler_add(draw_purple_mirror_uv_callback, (), "WINDOW", "POST_PIXEL")
    ns[TIMER_KEY] = topo_symmetry_timer
    bpy.app.timers.register(topo_symmetry_timer, first_interval=0.2, persistent=True)


def unregister():
    cleanup_legacy_timers_and_handlers()
    OVERLAY_DATA_clear()
    STATE["bases"].clear()
    STATE["memory"].clear()
    try:
        bpy.types.VIEW3D_HT_tool_header.remove(draw_in_tool_header)
        bpy.types.VIEW3D_HT_header.remove(draw_in_main_header)
    except Exception:
        pass
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    tmp = bpy.data.meshes.get(TMP_MESH)
    if tmp is not None and tmp.users == 0:
        try:
            bpy.data.meshes.remove(tmp)
        except Exception:
            pass


if __name__ == "__main__":
    register()
