bl_info = {
    "name": "UV Keep Split (Chống dính UV)",
    "author": "Nhan",
    "version": (1, 1, 0),
    "blender": (4, 0, 0),
    "location": "UV Editor > Sidebar (N) > UV Split | UV Menu",
    "description": "Các UV shell chồng khít lên nhau (object đối xứng) vẫn là mảnh riêng như 3ds Max: chọn / move không kéo theo shell nằm chồng",
    "category": "UV",
}

# Blender không có danh sách điểm UV riêng như 3ds Max: UV chỉ là tọa độ của từng góc mặt. Hai góc cùng đỉnh mesh mà
# trùng tọa độ thì bị coi là 1 điểm (chọn / move: trùng tuyệt đối; phím L / Island: cách nhau <= 0.0001).
# → 2 shell chồng khít dính nhau ở đúng các đỉnh dùng chung (đường symmetry). Cách xử lý:
#   - Đang sửa UV: cho các điểm đó khác nhau vài bit (~0.0000005, nhỏ hơn mức GPU phân biệt được) → chọn / move thấy 2 shell.
#   - Phím L: nới tạm ra WIDE, gọi lệnh gốc của Blender, trả về ngay trong cùng 1 lệnh. Kiểu chọn Island: nới suốt lúc bật.
#   - Ra khỏi Edit Mode / đóng UV Editor / lưu file: trả về trùng khít từng bit.

import json
import math
import os
import time
import traceback
import zlib

import bmesh
import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatVectorProperty

LIMIT = 1e-4        # ngưỡng "trùng điểm" của Blender (STD_UV_CONNECT_LIMIT)
WIDE = 1.2e-4       # khoảng cách để L / Island cũng thấy 2 shell, phải > LIMIT
TICK = .1           # giây, nhịp kiểm tra của chế độ tự động
# thuộc tính ẩn theo góc mặt: 0 = thường; > 0 = đang bị dịch tới ô số mấy của _SPOTS (cỡ WIDE, hoặc cỡ vài bit nếu cộng TINY);
# < 0 = đang trùng khít nhưng nhớ là điểm riêng
FLAG_PREFIX = ".uvks."
TINY = 1000

# các chỗ để đặt điểm tách ra, gần trước xa sau: (số nấc vào trong lòng shell, số nấc lệch ngang)
_SPOTS = [(i, j) for i in range(1, 12) for j in sorted(range(-i, i + 1), key=abs)]


# =====================================================================
# ĐỌC MESH (numpy)
# =====================================================================
class _Data:
    """Ảnh chụp topology + UV đang active của 1 mesh trong Edit Mode."""
    __slots__ = ("uv", "lv", "le", "face", "start", "nxt", "prv", "seam", "pin", "flag", "layer", "size", "topo", "key", "wide")


def _corner_attr(me, name, dtype, count):
    out = np.zeros(count, dtype)
    attr = me.attributes.get(name)
    if attr and attr.domain == 'CORNER' and len(attr.data) == count:
        attr.data.foreach_get("value", out)
    return out


def _flag_name(layer):
    return (FLAG_PREFIX + layer)[:60]


def read_mesh(me, old=None, layer=None):
    """Đọc mesh bằng numpy. Đang Edit Mode thì chép ra mesh tạm (không flush object → không bắt Blender tính lại modifier).

    old: ảnh chụp lần trước; UV, seam và số phần tử không đổi thì trả lại chính nó, khỏi đọc tiếp. layer: mặc định kênh đang active.
    """
    if not me.is_editmode:
        return _read(me, old, layer or (me.uv_layers.active.name if me.uv_layers.active else ""))
    bm = bmesh.from_edit_mesh(me)
    uv = bm.loops.layers.uv.active
    if not uv or not bm.faces:
        return None
    layer = layer or uv.name
    tmp = bpy.data.meshes.new(".uv_keep_split")
    try:
        bm.to_mesh(tmp)
        return _read(tmp, old, layer)
    finally:
        bpy.data.meshes.remove(tmp)


def _read(me, old, name):
    n, nf = len(me.loops), len(me.polygons)
    layer = me.uv_layers.get(name)
    if not layer or not n:
        return None
    d = _Data()
    d.layer, d.wide = name, False
    co = np.empty(n * 2, np.float32)
    if hasattr(layer, "uv"):
        layer.uv.foreach_get("vector", co)
    else:
        layer.data.foreach_get("uv", co)
    d.uv = co.reshape(n, 2)
    d.seam = np.empty(len(me.edges), bool)
    me.edges.foreach_get("use_seam", d.seam)
    d.size = (name, len(me.vertices), len(me.edges), nf, n)
    if old is not None and old.size == d.size and np.array_equal(old.uv, d.uv) and np.array_equal(old.seam, d.seam):
        return old
    d.lv, d.le = np.empty(n, np.int32), np.empty(n, np.int32)
    me.loops.foreach_get("vertex_index", d.lv)
    me.loops.foreach_get("edge_index", d.le)
    start, total = np.empty(nf, np.int32), np.empty(nf, np.int32)
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    d.pin = _corner_attr(me, ".pn." + name, bool, n)
    d.flag = _corner_attr(me, _flag_name(name), np.int32, n)
    d.start = start
    d.face = np.repeat(np.arange(nf, dtype=np.int32), total)
    d.nxt = np.arange(1, n + 1, dtype=np.int32)
    d.nxt[start + total - 1] = start
    d.prv = np.empty(n, np.int32)
    d.prv[d.nxt] = np.arange(n, dtype=np.int32)
    d.topo = (d.layer, n, zlib.crc32(d.lv.tobytes()))
    d.key = _state_key(d)
    return d


def _state_key(d):
    return d.topo + (zlib.crc32(d.uv.tobytes()), zlib.crc32(d.seam.tobytes()))


def _arrays(changes):
    """{góc mặt: (u, v, mã)} → (chỉ số góc, bảng giá trị)."""
    return np.fromiter(changes, np.int64, len(changes)), np.array(list(changes.values()), np.float64).reshape(-1, 3)


def _patched(d, changes):
    """Bản sao của d sau khi áp changes, chưa ghi vào mesh."""
    if not changes:
        return d
    new = _Data()
    for name in _Data.__slots__:
        setattr(new, name, getattr(d, name))
    new.uv, new.flag = d.uv.copy(), d.flag.copy()
    idx, values = _arrays(changes)
    new.uv[idx], new.flag[idx] = values[:, :2], values[:, 2]
    return new


def _dist(uv, a, b):
    return np.abs(uv[a] - uv[b]).max(axis=1) if len(a) else np.empty(0, np.float32)


def _noise(uv, a):
    """Sai khác tối đa (1 bit) mà vẫn coi là trùng tuyệt đối. mathutils cũng so Vector == như vậy."""
    return np.maximum(np.spacing(np.abs(uv[a]).max(axis=1)), 3e-8) * 1.5 if len(a) else np.empty(0, np.float32)


def _tiny(pos):
    """Cỡ nấc dịch khi đang sửa UV: 4 bit của float ở tọa độ đó."""
    return 4.0 * float(np.spacing(np.float32(max(1.0, abs(pos[0]), abs(pos[1])))))


def _labels(n, a, b):
    """Nhãn nhóm liên thông (nhãn = chỉ số nhỏ nhất trong nhóm)."""
    lab = np.arange(n, dtype=np.int64)
    while len(a):
        la, lb = lab[a], lab[b]
        diff = la != lb
        if not diff.any():
            break
        a, b, la, lb = a[diff], b[diff], la[diff], lb[diff]
        np.minimum.at(lab, np.maximum(la, lb), np.minimum(la, lb))
        while True:
            up = lab[lab]
            if np.array_equal(up, lab):
                break
            lab = up
    return lab


def _pair_keys(a, b, n):
    return np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)


# =====================================================================
# TÌM ĐIỂM BỊ DÍNH
# =====================================================================
def _face_sides(d):
    """Chiều của từng mặt trên UV: 1 / -1, mặt bẹp = 0."""
    rel = (d.uv - d.uv[d.start[d.face]]).astype(np.float64)
    nx = rel[d.nxt]
    area = np.bincount(d.face, rel[:, 0] * nx[:, 1] - nx[:, 0] * rel[:, 1]) * .5
    size = np.bincount(d.face, ((nx - rel) ** 2).sum(axis=1))
    return area, np.where(np.abs(area) > 1e-5 * size, np.sign(area), 0).astype(np.int8)


def _mirrored(d, comp, area, ca, cb):
    """Cặp mảnh (ca, cb) có phải bản lật úp khít lên nhau không: diện tích bằng nhau nhưng ngược chiều, cùng khung bao."""
    n = len(area)
    total = np.bincount(comp, area, minlength=n)
    lc = comp[d.face]
    lo, hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    np.minimum.at(lo, lc, d.uv)
    np.maximum.at(hi, lc, d.uv)
    size = np.maximum((hi[ca] - lo[ca]).max(axis=1), 1e-9)
    box = np.maximum(np.abs(lo[ca] - lo[cb]), np.abs(hi[ca] - hi[cb])).max(axis=1)
    return (ca != cb) & (total[ca] * total[cb] < 0) & (np.abs(total[ca] + total[cb]) <= .02 * np.abs(total[ca])) & (box <= .01 * size + 4 * WIDE)


def _sectors(d, sides, loops):
    """Các góc quạt (góc bắt đầu, độ rộng) mà nhóm mặt chiếm quanh 1 điểm UV."""
    out = []
    for l in loops:
        side = sides[d.face[l]]
        if not side:
            continue
        a, b = (d.nxt[l], d.prv[l]) if side > 0 else (d.prv[l], d.nxt[l])
        p, pa, pb = d.uv[l], d.uv[a], d.uv[b]
        s = math.atan2(pa[1] - p[1], pa[0] - p[0])
        e = math.atan2(pb[1] - p[1], pb[0] - p[0])
        out.append((s, (e - s) % math.tau))
    return out


def _sectors_overlap(sa, sb, tol=.05):
    for s1, w1 in sa:
        for s2, w2 in sb:
            if min(w1 - (s2 - s1) % math.tau, w2) > tol or min(w2 - (s1 - s2) % math.tau, w1) > tol:
                return True
    return False


def find_stuck(d, mirror=True, prev=None, moved=False, raw=None):
    """Tìm các cặp điểm trùng nhau nhưng thuộc 2 shell khác nhau.

    prev: UV lần trước (cùng topology). moved: vừa chạy lệnh move → điểm nào trước đó còn tách, giờ mới trùng thì không được dính;
    không phải lệnh move (Weld, Stitch...) thì điểm mới trùng là user cố ý hàn.
    raw: ảnh chụp thật, nếu d là bản đã trả về chỗ trùng khít.
    Trả về dict: comp (shell của từng mặt), fan (điểm UV của từng góc mặt), rep (góc đại diện mỗi điểm), split (các cặp điểm phải tách),
    weld (các cặp gần nhau nhưng được phép dính), lonely (góc có flag mà không còn nằm cạnh điểm nào).
    """
    raw = raw or d
    n = len(d.uv)
    none = np.empty(0, np.int64)
    flagged = d.flag != 0
    found = {"fan": None, "comp": None, "rep": none, "split": (none, none), "weld": (none, none), "lonely": np.flatnonzero(flagged)}
    order = np.argsort(d.le, kind='stable')
    e = d.le[order]
    pa, pb = [], []
    for k in range(1, min(8, n)):
        same = e[k:] == e[:-k]
        if not same.any():
            break
        pa.append(order[:-k][same])
        pb.append(order[k:][same])
    if not pa:
        return found
    la, lb = np.concatenate(pa), np.concatenate(pb)
    opposite = d.lv[la] != d.lv[lb]
    a1 = d.nxt[la]
    b0, b1 = np.where(opposite, d.nxt[lb], lb), np.where(opposite, lb, d.nxt[lb])
    near = (_dist(d.uv, la, b0) <= LIMIT) & (_dist(d.uv, a1, b1) <= LIMIT)
    seam = d.seam[d.le[la]]

    # 2 mặt nằm cùng 1 phía của cạnh UV chung = gập chồng lên nhau
    area, sides = _face_sides(d)
    fa, fb = d.face[la], d.face[lb]
    fold = near & (sides[fa] * sides[fb] * np.where(opposite, -1, 1) > 0)
    cut = fold & seam

    no = np.abs(d.flag) % TINY

    def apart(x, y):
        """Đã được giữ tách từ trước và vẫn đang lệch nhau."""
        return (no[x] != no[y]) & ((raw.flag[x] > 0) | (raw.flag[y] > 0)) & (_dist(raw.uv, x, y) > _noise(raw.uv, x))

    kept = apart(la, b0) | apart(a1, b1)
    memory = seam & (no[la] != no[b0]) & (no[a1] != no[b1])     # từng được giữ tách, đã trả về trùng khít
    if prev is not None:
        was0, was1 = _dist(prev, la, b0), _dist(prev, a1, b1)
        off0, off1 = was0 > _noise(prev, la), was1 > _noise(prev, a1)
        if moved:
            kept |= (was0 > LIMIT) | (was1 > LIMIT) | (off0 & (no[la] != no[b0])) | (off1 & (no[a1] != no[b1]))
        else:
            memory &= ~((off0 & (_dist(raw.uv, la, b0) <= _noise(raw.uv, la))) | (off1 & (_dist(raw.uv, a1, b1) <= _noise(raw.uv, a1))))
    cut |= near & (kept | memory)

    comp = None
    bare = fold & ~cut              # gập ở cạnh không có seam: chỉ tách khi 2 bên là bản đối xứng của nhau
    if bare.any() and mirror:
        ok = near & ~cut & ~bare
        comp = _labels(len(d.start), fa[ok], fb[ok])
        i = np.flatnonzero(bare)
        twin = _mirrored(d, comp, area, comp[fa[i]], comp[fb[i]])
        if twin.any():
            cut[i[twin]] = True
        if not twin.all():
            comp = None
    joined = near & ~cut

    # chỉ xét các đỉnh nằm trên mép shell
    border = np.zeros(int(d.lv.max()) + 1, bool)
    single = np.bincount(d.le, minlength=len(d.seam))[d.le] == 1
    for m in (la[~joined], a1[~joined], np.flatnonzero(single), d.nxt[single]):
        border[d.lv[m]] = True
    inb = border[d.lv]

    def corner_labels(mask):
        x, y = np.concatenate((la[mask], a1[mask])), np.concatenate((b0[mask], b1[mask]))
        keep = inb[x]
        return _labels(n, x[keep], y[keep])

    fan = corner_labels(joined)     # các góc quanh đỉnh liền nhau qua cạnh = 1 điểm UV
    rep = np.flatnonzero(inb & (fan == np.arange(n)))
    rep = rep[np.argsort(d.lv[rep], kind='stable')]
    ia, ib = [], []
    for k in range(1, len(rep)):
        i, j = rep[:-k], rep[k:]
        same = d.lv[i] == d.lv[j]
        if not same.any():
            break
        i, j = i[same], j[same]
        hit = _dist(d.uv, i, j) <= LIMIT
        ia.append(i[hit])
        ib.append(j[hit])
    found["fan"] = fan
    if not ia or not any(len(x) for x in ia):
        return found
    i, j = np.concatenate(ia), np.concatenate(ib)
    together = np.zeros(n, bool)
    together[i] = together[j] = True
    found["lonely"] = np.flatnonzero(flagged & ~together[fan])

    if comp is None:
        comp = _labels(len(d.start), fa[joined], fb[joined])
    ci, cj = comp[d.face[i]], comp[d.face[j]]
    pair = _pair_keys(i, j, n)
    cut_fans = np.concatenate((_pair_keys(fan[la[cut]], fan[b0[cut]], n), _pair_keys(fan[a1[cut]], fan[b1[cut]], n)))
    split = np.isin(pair, cut_fans)                                             # chung 1 cạnh đã cắt
    stack = _labels(len(d.start), comp[fa[cut]], comp[fb[cut]])
    split |= (ci != cj) & (stack[ci] == stack[cj])                              # 2 shell trong cùng 1 chồng
    split |= apart(i, j)                                                        # đã giữ tách từ trước
    if prev is not None and moved:
        split |= _dist(prev, i, j) > LIMIT                                      # vừa bị move tụ lại
    rest = np.flatnonzero(~split & (ci != cj))
    if len(rest):                                                               # 2 shell chỉ chạm nhau ở 1 điểm
        side_of_seam = corner_labels(~seam)
        rest = rest[side_of_seam[i[rest]] != side_of_seam[j[rest]]]
    if len(rest):
        members = _group(fan, np.flatnonzero(np.isin(fan, np.concatenate((i[rest], j[rest])))))
        for r in rest:
            split[r] = _sectors_overlap(_sectors(d, sides, members[i[r]]), _sectors(d, sides, members[j[r]]))
    found.update(comp=comp, rep=rep, split=(i[split], j[split]), weld=(i[~split], j[~split]))
    return found


def _group(labels, idx):
    out = {}
    for k, v in zip(labels[idx].tolist(), idx.tolist()):
        out.setdefault(k, []).append(v)
    return out


# =====================================================================
# DỊCH ĐIỂM RA / TRẢ ĐIỂM VỀ
# =====================================================================
def _inward(d, loops, uv=None):
    """Hướng từ điểm UV vào lòng nhóm mặt (chuẩn hóa theo trục lớn nhất) và cạnh UV ngắn nhất quanh điểm."""
    uv = d.uv if uv is None else uv
    x = y = cx = cy = 0.0
    short = math.inf
    for l in loops:
        px, py = map(float, uv[l])
        for o in (d.nxt[l], d.prv[l]):
            ex, ey = float(uv[o][0]) - px, float(uv[o][1]) - py
            length = math.hypot(ex, ey)
            short = min(short, length)
            if length > 1e-9:
                x, y = x + ex / length, y + ey / length
                cx, cy = cx + ex, cy + ey
    if max(abs(x), abs(y)) < .05:
        x, y = cx, cy
    size = max(abs(x), abs(y))
    return ((x / size, y / size) if size > 1e-9 else None), short


def _spot_offset(no, direction, size):
    i, j = _SPOTS[min(no, len(_SPOTS)) - 1]
    x, y = direction
    return (i * x - j * y) * size, (i * y + j * x) * size


def _cheb(p, q):
    return max(abs(p[0] - q[0]), abs(p[1] - q[1]))


def _step_size(flag, pos):
    return _tiny(pos) if flag > TINY else WIDE


def unshift(d, only=None, prev=None, moved=False):
    """{góc mặt: (u, v, mã)} đưa các góc đang bị dịch về chỗ trùng khít. only: chỉ xét các góc này (không còn nằm cạnh điểm nào)."""
    flagged = np.flatnonzero(d.flag > 0) if only is None else only
    out = {}
    if not len(flagged):
        return out
    todo = set(flagged.tolist())
    for loops in _group(d.lv, np.flatnonzero(np.isin(d.lv, np.unique(d.lv[flagged])))).values():
        points = []                                     # [tọa độ, flag, các góc]
        for l in loops:
            pos, flag = tuple(map(float, d.uv[l])), int(d.flag[l])
            for p in points:
                if p[1] == flag and _cheb(p[0], pos) <= 1e-7:
                    p[2].append(l)
                    break
            else:
                points.append((pos, flag, [l]))
        fixed = [p[0] for p in points if p[1] <= 0]     # các chỗ trùng khít đã biết
        for pos, flag, ls in points:
            if ls[0] not in todo:
                continue
            if flag < 0:
                out.update((l, (*pos, 0)) for l in ls)  # trí nhớ cũ, không còn dùng
                continue
            size, no = _step_size(flag, pos), flag % TINY
            reach = size * (sum(map(abs, _SPOTS[min(no, len(_SPOTS)) - 1])) + .5)
            near = min(fixed, key=lambda q: _cheb(q, pos), default=None)
            mark = -no
            if near is None or _cheb(near, pos) > reach:
                if not any(p[1] > 0 and p[2] is not ls and _cheb(p[0], pos) <= 2 * reach for p in points):
                    mark = 0
                near = _back(d, ls, pos, no, size, prev, moved)
            elif near == pos:
                mark = 0                                # đã bị hàn vào điểm khác
            fixed.append(near)
            out.update((l, (*near, mark)) for l in ls)
    return out


def _back(d, loops, pos, no, size, prev, moved):
    """Shell đã đi chỗ khác: trừ lại khoảng đã dịch, biến đổi theo đúng cách góc mặt đó vừa bị move / xoay / scale / lật.

    Không chắc shell chỉ bị move thì để nguyên."""
    if prev is None:
        return pos
    direction, _short = _inward(d, loops, prev)
    best = None
    for l in loops:
        was, now = (np.array((uv[d.nxt[l]] - uv[l], uv[d.prv[l]] - uv[l]), np.float64) for uv in (prev, d.uv))
        lengths = np.linalg.norm(was, axis=1).prod()
        sharp = abs(np.linalg.det(was)) / lengths if lengths > 1e-18 else 0.0
        if sharp > .05 and (best is None or sharp > best[0]):
            best = sharp, was, now
    if direction is None or best is None or (not moved and np.abs(best[2] - best[1]).max() > 1e-6):
        return pos
    x, y = np.array(_spot_offset(no, direction, size)) @ np.linalg.solve(best[1], best[2])
    return pos[0] - float(x), pos[1] - float(y)


def solve(d, stuck, wide=False, reach=0.0, prev=None):
    """Trả về {góc mặt: (u, v, mã)} cho các góc cần dịch. wide: dịch cỡ WIDE thay vì vài bit.

    reach: cặp điểm cách nhau tới mức này vẫn phải dịch (0 = chỉ các cặp trùng tuyệt đối).
    """
    need = _dist(d.uv, *stuck["split"]) <= np.maximum(_noise(d.uv, stuck["split"][0]), reach)
    if not need.any():
        return {}
    fan, comp = stuck["fan"], stuck["comp"]
    comp_size = np.bincount(comp)
    si, sj = (x.tolist() for x in stuck["split"])
    verts = np.unique(d.lv[stuck["split"][0][need]])
    rep = stuck["rep"]
    fans_at = _group(d.lv, rep[np.isin(d.lv[rep], verts)])
    loops = np.flatnonzero(np.isin(d.lv, verts))
    members = _group(fan, loops)
    splits, welds, on = {}, {}, set(verts.tolist())
    for a, b, hit in zip(si, sj, need.tolist()):
        if int(d.lv[a]) in on:
            splits.setdefault(int(d.lv[a]), []).append((a, b, hit))
    for a, b in zip(*(x.tolist() for x in stuck["weld"])):
        welds.setdefault(int(d.lv[a]), []).append((a, b))

    out = {}
    for v, pairs in splits.items():
        fans = fans_at[v]
        # gộp các nhóm được phép dính (trùng điểm nhưng không phải 2 shell chồng nhau)
        group = {f: f for f in fans}
        bad = {frozenset(p[:2]) for p in pairs}
        for a, b in welds.get(v, ()):
            ga, gb = group[a], group[b]
            left, right = [f for f in fans if group[f] == ga], [f for f in fans if group[f] == gb]
            if ga != gb and not any(frozenset((x, y)) in bad for x in left for y in right):
                for f in right:
                    group[f] = ga
        sets = {}
        for f in fans:
            sets.setdefault(group[f], []).append(f)
        info = {}
        for g, fs in sets.items():
            ls = [l for f in fs for l in members[f]]
            direction, short = _inward(d, ls)
            face = int(comp[d.face[g]])
            went = prev is not None and _cheb(d.uv[g], prev[g]) > 1e-6
            info[g] = dict(loops=ls, dir=direction, short=short, flag=max(int(d.flag[l]) for l in ls), pos=tuple(map(float, d.uv[g])),
                           rank=(not any(d.pin[l] for l in ls), went, any(d.flag[l] for l in ls), -int(comp_size[face]), face))
        # cụm các nhóm đang đè lên nhau
        links = {}
        for a, b, hit in pairs:
            if not hit:
                continue
            ga, gb = info[group[a]], info[group[b]]
            if not ga["dir"] or not gb["dir"] or min(ga["short"], gb["short"]) < 1e-6:
                continue                                    # UV co thành 1 điểm (tô màu theo ô): để nguyên
            links.setdefault(group[a], set()).add(group[b])
            links.setdefault(group[b], set()).add(group[a])
        done = set()
        for g in links:
            if g in done:
                continue
            cluster, todo = [], [g]
            while todo:
                x = todo.pop()
                if x not in done:
                    done.add(x)
                    cluster.append(x)
                    todo.extend(links[x])
            cluster.sort(key=lambda x: info[x]["rank"])
            taken = [info[x]["pos"] for x in info if x not in cluster]
            first = info[cluster[0]]
            base = first["pos"]
            if first["flag"] > 0:                           # cả cụm đều đang bị dịch (symmetrize chép lại) → lấy lại chỗ gốc
                x, y = _spot_offset(first["flag"] % TINY, first["dir"], _step_size(first["flag"], base))
                if all(_cheb((base[0] - x, base[1] - y), t) > 0 for t in taken):
                    base = base[0] - x, base[1] - y
            step = WIDE if wide else _tiny(base)
            placed = [(first, base, 0)]
            for x in cluster[1:]:
                it = info[x]
                for no in range(1, len(_SPOTS) + 1):
                    i, j = _SPOTS[no - 1]
                    small = it["short"] < 4 * step * i      # mặt quá nhỏ: chỉ tách vừa đủ khác nhau, không để lật mặt
                    size = it["short"] * .25 * no / (no + 1) / (i + abs(j)) if small else step
                    dx, dy = _spot_offset(no, it["dir"], size)
                    pos = base[0] + dx, base[1] + dy
                    gap = LIMIT if wide and not small else .6 * _tiny(base)
                    if all(_cheb(pos, t) > gap for t in taken) and all(_cheb(pos, p[1]) > gap for p in placed):
                        break
                placed.append((it, pos, no if wide else no + TINY))
            for it, pos, flag in placed:
                du, dv = pos[0] - it["pos"][0], pos[1] - it["pos"][1]
                for l in it["loops"]:
                    out[l] = (float(d.uv[l][0]) + du, float(d.uv[l][1]) + dv, flag)
    return out


def plan(d, wide=False, mirror=True, prev=None, moved=False, reach=0.0):
    """Mọi thay đổi cần ghi để các shell chồng nhau không dính: {góc mặt: (u, v, mã)}."""
    now, fix = d, {}
    if wide or ((d.flag > 0) & (d.flag < TINY)).any():      # đang ở cỡ WIDE: trả về trùng khít rồi dịch lại từ đầu
        fix = unshift(d, None, prev, moved)
        now = _patched(d, fix)
    stuck = find_stuck(now, mirror, prev, moved, d)
    if len(stuck["lonely"]):
        more = unshift(now, stuck["lonely"], prev, moved)
        fix.update(more)
        now = _patched(now, more)
    fix.update(solve(now, stuck, wide, reach, prev))
    return _diff(d, fix)


def _diff(d, changes):
    """Bỏ các góc mà ghi vào cũng không đổi gì."""
    if not changes:
        return changes
    idx, values = _arrays(changes)
    keep = (values[:, :2].astype(np.float32) != d.uv[idx]).any(axis=1) | (values[:, 2] != d.flag[idx])
    return {l: changes[l] for l in idx[keep].tolist()}


def _current(d, loops):
    return {l: (float(d.uv[l][0]), float(d.uv[l][1]), int(d.flag[l])) for l in loops}


def write_uv(me, d, changes):
    """Ghi tọa độ mới vào mesh và cập nhật luôn ảnh chụp d."""
    if not changes:
        return
    name = _flag_name(d.layer)
    if me.is_editmode:
        bm = bmesh.from_edit_mesh(me)
        flag = bm.loops.layers.int.get(name) or bm.loops.layers.int.new(name)
        uv = bm.loops.layers.uv.get(d.layer)
        bm.faces.ensure_lookup_table()
        for l, (u, v, mark) in changes.items():
            f = int(d.face[l])
            loop = bm.faces[f].loops[l - int(d.start[f])]
            loop[uv].uv = (u, v)
            loop[flag] = mark
        bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)
    else:
        marks = (me.attributes.get(name) or me.attributes.new(name, 'INT', 'CORNER')).data
        layer = me.uv_layers[d.layer]
        for l, (u, v, mark) in changes.items():
            marks[l].value = mark
            if hasattr(layer, "uv"):
                layer.uv[l].vector = (u, v)
            else:
                layer.data[l].uv = (u, v)
        me.update_tag()
    idx, values = _arrays(changes)
    d.uv[idx], d.flag[idx] = values[:, :2], values[:, 2]
    d.key = _state_key(d)


def split_mesh(me, wide=False, mirror=True, prev=None, moved=False):
    """Giữ tách mọi điểm đang dính của 1 mesh. Trả về (ảnh chụp sau khi sửa, số góc mặt đã đổi)."""
    d = read_mesh(me)
    if d is None:
        return None, 0
    changes = plan(d, wide, mirror, prev, moved)
    write_uv(me, d, changes)
    return d, len(changes)


def settle_mesh(me):
    """Trả mọi kênh UV của mesh về trùng khít từng bit. Trả về số góc mặt đã đổi."""
    total = 0
    for layer in [x.name for x in me.uv_layers]:
        if not me.is_editmode and _flag_name(layer) not in me.attributes:
            continue
        d = read_mesh(me, None, layer)
        if d is not None and (d.flag > 0).any():
            wide = bool(((d.flag > 0) & (d.flag < TINY)).any())
            changes = _diff(d, unshift(d))
            before = _current(d, changes)
            write_uv(me, d, changes)
            _remember((me.name, d.key, wide), before)       # sửa UV tiếp mà chưa đổi gì → giữ tách lại y như cũ
            total += len(changes)
    return total


# =====================================================================
# CHẾ ĐỘ TỰ ĐỘNG
# =====================================================================
_settings = {"auto": True, "mirror": True}


class _State:
    def __init__(self):
        self.dirty = 0.0        # lúc mesh đổi lần cuối (0 = không có gì mới)
        self.undone = False
        self.scan = True        # cần rà mọi mesh xem có cái nào chưa trả về trùng khít
        self.last_op = 0
        self.seen = None
        self.snap = {}          # tên mesh → _Data sau lần kiểm tra trước
        self.live = set()       # tên các mesh có thể đang có điểm bị dịch
        self.memo = {}          # trạng thái UV → các góc đã đổi, để gặp lại đúng trạng thái đó (undo / redo) thì làm lại y như cũ
        self.cost = 0.0
        self.kept = 0


_state = _State()

# lệnh chỉ di chuyển UV, không có ý hàn điểm → điểm nào vừa tụ lại thì giữ tách
_MOVE_OPS = ("TRANSFORM_OT_", "UV_OT_snap_selected", "UV_OT_align", "UV_OT_move_on_axis", "UV_OT_pack_islands", "UV_OT_arrange_islands")
_BUSY_OPS = ("TRANSFORM_OT_", "MESH_OT_", "SCULPT_OT_", "UV_OT_rip", "UV_OT_stitch", "UV_OT_minimize", "UV_OT_sculpt",
             "UV_OT_select", "UV_OT_pack", "UV_OT_unwrap")


def _settings_path():
    return os.environ.get("UV_KEEP_SPLIT_SETTINGS") or os.path.join(bpy.utils.user_resource('CONFIG'), "uv_keep_split.json")


def load_settings():
    try:
        with open(_settings_path(), encoding="utf-8") as f:
            data = json.load(f)
        for k in _settings:
            if isinstance(data.get(k), bool):
                _settings[k] = data[k]
    except (OSError, ValueError, AttributeError):
        pass


def _set(name, value):
    if _settings[name] == bool(value):
        return
    _settings[name] = bool(value)
    settle_all()
    _reset()
    try:
        path = _settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_settings, f, indent=1)
    except OSError as ex:
        print("UV Keep Split: không lưu được cài đặt:", ex)


def _reset():
    _state.__init__()


def _edit_meshes(objects):
    return list({ob.data.name_full: ob.data for ob in objects if ob.type == 'MESH' and ob.mode == 'EDIT'}.values())


def _remember(key, changes):
    if changes:
        _state.memo.pop(key, None)
        if len(_state.memo) > 64:
            _state.memo.pop(next(iter(_state.memo)))
        _state.memo[key] = changes


def settle_all(editing=True):
    """Trả các mesh đang bị dịch về trùng khít từng bit. editing=False: chừa mesh đang Edit Mode."""
    if _state.scan:
        _state.scan = False
        _state.live.update(me.name for me in bpy.data.meshes
                           if not me.library and any(a.name.startswith(FLAG_PREFIX) for a in me.attributes))
    for name in list(_state.live):
        me = bpy.data.meshes.get(name)
        if me is not None and me.is_editmode and not editing:
            continue
        if me is not None:
            settle_mesh(me)
        _state.live.discard(name)
        _state.snap.pop(name, None)


def _island_mode(scene):
    """Kiểu chọn Island đang bật: Blender dò shell với sai số 0.0001 nên phải giữ khoảng cách WIDE."""
    ts = scene.tool_settings
    if hasattr(ts, "use_uv_select_island"):
        return ts.use_uv_select_island
    return ts.uv_select_mode == 'ISLAND' and not ts.use_uv_select_sync


def _uv_window(wm):
    """Cửa sổ đang mở UV Editor và có mesh trong Edit Mode."""
    for win in wm.windows:
        ob = win.view_layer.objects.active
        if ob and ob.type == 'MESH' and ob.mode == 'EDIT' and any(a.type == 'IMAGE_EDITOR' and a.ui_type == 'UV' for a in win.screen.areas):
            return win, ob
    return None, None


def _busy(wm):
    """Đang kéo chuột / chạy modal thì chờ."""
    other = not hasattr(wm.windows[0], "modal_operators")
    for win in wm.windows:
        for op in getattr(win, "modal_operators", ()):
            if op.bl_idname.startswith(_BUSY_OPS):
                return True
            other = True
    wait = .4 if other else 0.0             # modal của addon khác có thể chạy suốt → chỉ chờ tới khi mesh ngừng đổi
    return time.perf_counter() - _state.dirty < max(wait, min(_state.cost, 1.0))


def _new_ops(wm):
    names, newest = [], 0
    for op in reversed(list(wm.operators)[-10:]):
        ptr = op.as_pointer()
        newest = newest or ptr
        if ptr == _state.last_op:
            break
        names.append(op.bl_idname)
    _state.last_op = newest
    return names


def auto_check(objects, ops=(), wide=False):
    """1 lượt kiểm tra tự động. ops: tên các lệnh vừa chạy từ lần kiểm tra trước."""
    undone, _state.undone = _state.undone, False
    moved = any(o.startswith(_MOVE_OPS) for o in ops)
    kept = total = 0
    for me in _edit_meshes(objects):
        name = me.name
        old = _state.snap.get(name)
        d = read_mesh(me, old)
        if d is None:
            _state.snap.pop(name, None)
            continue
        if d is not old or d.wide != wide:
            key = (name, d.key, wide)
            changes = _state.memo.get(key)
            if changes is None:
                prev = old.uv if not undone and old is not None and old is not d and old.topo == d.topo else None
                changes = plan(d, wide, _settings["mirror"], prev, moved)
                _remember(key, changes)
            write_uv(me, d, changes)
            d.wide = wide
            total += len(changes)
        _state.snap[name] = d
        live = int(np.count_nonzero(d.flag > 0))
        if live:
            _state.live.add(name)
        kept += live
    _state.kept = kept
    return total


def _auto():
    wm = getattr(bpy.context, "window_manager", None)
    if not wm:
        return
    if _state.scan or _state.live:
        settle_all(editing=False)               # vừa ra khỏi Edit Mode, hoặc undo về lúc đang sửa
    if not _settings["auto"]:
        return
    win, ob = _uv_window(wm)
    if not win:
        settle_all()                            # còn Edit Mode nhưng không mở UV Editor
        _state.seen, _state.kept = None, 0
        _state.snap.clear()
        return
    wide = _island_mode(win.scene)
    seen = (ob.name_full, ob.data.name_full, ob.data.uv_layers.active_index, wide)
    if (not _state.dirty and seen == _state.seen) or _busy(wm):
        return
    t = time.perf_counter()
    _state.dirty, _state.seen = 0.0, seen
    with bpy.context.temp_override(window=win):
        objects = list(bpy.context.objects_in_mode_unique_data) or [ob]
    changed = auto_check(objects, _new_ops(wm), wide)
    _state.cost = time.perf_counter() - t
    if changed:
        for area in win.screen.areas:
            if area.type in {'IMAGE_EDITOR', 'VIEW_3D'}:
                area.tag_redraw()


def _tick():
    try:
        _auto()
    except ReferenceError:
        _reset()
    except Exception:
        traceback.print_exc()
        _reset()
        return 2.0
    return TICK


@persistent
def _on_depsgraph(_scene, depsgraph):
    if _settings["auto"]:
        for u in depsgraph.updates:
            if u.is_updated_geometry and isinstance(u.id, bpy.types.Mesh):
                _state.dirty = time.perf_counter()
                return


@persistent
def _on_undo(*_args):
    _state.undone = _state.scan = True
    _state.dirty = time.perf_counter()


@persistent
def _on_load(*_args):
    _reset()


@persistent
def _on_save(*_args):
    """File lưu ra luôn trùng khít; đang sửa UV thì timer giữ tách lại ngay sau đó."""
    settle_all()
    _state.dirty = time.perf_counter()


# =====================================================================
# OPERATOR & UI
# =====================================================================
class UV_OT_keep_split_linked(bpy.types.Operator):
    """Select Linked của Blender nhưng không lấy luôn shell nằm chồng"""
    bl_idname = "uv.keep_split_linked"
    bl_label = "Select Linked (không dính shell chồng)"
    bl_options = {'REGISTER', 'UNDO'}

    pick: BoolProperty(name="Theo con trỏ", default=True, options={'HIDDEN'})
    deselect: BoolProperty(name="Deselect", default=False)
    location: FloatVectorProperty(size=2, options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and bpy.ops.uv.select_linked.poll()

    def invoke(self, context, event):
        if _settings["auto"] and _state.dirty:
            _auto()                                     # vừa move xong bấm L ngay
        if not _settings["auto"] or not _state.kept:
            return {'PASS_THROUGH'}                     # không có shell chồng: để phím L gốc chạy
        self.location = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
        return self.execute(context)

    def execute(self, context):
        back = []
        try:
            for me in _edit_meshes(context.objects_in_mode_unique_data):
                d = read_mesh(me, _state.snap.get(me.name))
                changes = plan(d, True, _settings["mirror"], reach=LIMIT) if d is not None else {}
                if changes:
                    back.append((me, d, _current(d, changes)))
                    write_uv(me, d, changes)
            if self.pick:
                return bpy.ops.uv.select_linked_pick(extend=not self.deselect, deselect=self.deselect, location=self.location)
            return bpy.ops.uv.select_linked()
        finally:
            for me, d, before in back:
                write_uv(me, d, before)


def draw_uv_keep_split_ui(layout, context):
    wm = context.window_manager
    on = _settings["auto"]
    col = layout.column(align=True)
    col.scale_y = 1.3
    col.prop(wm, "uv_keep_split_auto", toggle=True, icon='UNLINKED' if on else 'LINKED',
             text="Chống dính UV: BẬT" if on else "Chống dính UV: TẮT")
    col = layout.column(align=True)
    if on and _state.kept:
        col.label(text=f"Đang giữ tách {_state.kept} góc UV", icon='INFO')
    col.prop(wm, "uv_keep_split_mirror")


class IMAGE_PT_uv_keep_split(bpy.types.Panel):
    bl_label = "UV Keep Split (Chống dính)"
    bl_idname = "IMAGE_PT_uv_keep_split"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "UV Split"

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        draw_uv_keep_split_ui(self.layout, context)


def _draw_menu(self, context):
    self.layout.separator()
    self.layout.prop(context.window_manager, "uv_keep_split_auto")


classes = (
    UV_OT_keep_split_linked,
    IMAGE_PT_uv_keep_split,
)

_HANDLERS = (("depsgraph_update_post", _on_depsgraph), ("undo_post", _on_undo), ("redo_post", _on_undo), ("load_post", _on_load),
             ("save_pre", _on_save))
_keymaps = []


def register():
    load_settings()
    _reset()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.uv_keep_split_auto = BoolProperty(
        name="Chống dính UV (kiểu 3ds Max)",
        description="Shell UV chồng khít lên nhau vẫn là mảnh riêng: chọn / move shell này không kéo theo shell kia. "
                    "UV không bị lệch: ra khỏi Edit Mode hoặc lưu file thì 2 shell trùng khít từng bit",
        get=lambda self: _settings["auto"], set=lambda self, v: _set("auto", v))
    bpy.types.WindowManager.uv_keep_split_mirror = BoolProperty(
        name="Tách cả khi không có seam",
        description="2 nửa lật úp khít lên nhau được coi là 2 shell dù đường symmetry chưa đánh seam",
        get=lambda self: _settings["mirror"], set=lambda self, v: _set("mirror", v))
    bpy.types.IMAGE_MT_uvs.append(_draw_menu)
    for name, fn in _HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig:
        keymap = keyconfig.keymaps.new(name='UV Editor', space_type='EMPTY')
        for keys, pick, deselect in (({}, True, False), ({"shift": True}, True, True), ({"ctrl": True}, False, False)):
            item = keymap.keymap_items.new(UV_OT_keep_split_linked.bl_idname, 'L', 'PRESS', **keys)
            item.properties.pick, item.properties.deselect = pick, deselect
            _keymaps.append((keymap, item))
    if not bpy.app.background:
        bpy.app.timers.register(_tick, first_interval=TICK, persistent=True)


def unregister():
    try:
        _state.scan = True
        settle_all()
    except Exception:
        traceback.print_exc()
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    for name, fn in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if fn in handlers:
            handlers.remove(fn)
    bpy.types.IMAGE_MT_uvs.remove(_draw_menu)
    del bpy.types.WindowManager.uv_keep_split_mirror
    del bpy.types.WindowManager.uv_keep_split_auto
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    _reset()


if __name__ == "__main__":
    register()
