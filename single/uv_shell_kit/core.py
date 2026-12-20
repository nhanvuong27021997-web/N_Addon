"""Lõi dùng chung: đọc mesh bằng numpy, tìm shell UV, bù tỉ lệ map, ghi UV / seam / ghim / vùng chọn.

Mọi phép xoay / đo / nắn đều làm trong "không gian map": p = uv * map_scale, ở đó 1 đơn vị U và 1 đơn vị V dài bằng nhau
trên ảnh thật. Map vuông thì map_scale = (1, 1); map 2048x1024 thì (2, 1); 1024x4096 thì (1, 4).
"""

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty

V5 = bpy.app.version >= (5, 0, 0)
JOIN = 1e-5             # 2 góc mặt lệch nhau dưới mức này là 1 điểm UV (0.04 px ở map 4K)
LOOSE = 2e-5            # Break không đánh seam: lệch chừng này để mọi lệnh đều thấy 2 shell
WIDE = 1.2e-4           # kiểu chọn Island của Blender gộp các shell lệch dưới 0.0001
CUT = ".uvsk_cut"       # thuộc tính ẩn trên cạnh: cạnh đã bị Break tách ra
GROUP = ".uvsk_group"   # thuộc tính ẩn trên mặt: số của group pack, 0 = không có
DEFAULT_MAP = (2048, 2048)


# =====================================================================
# TIỆN ÍCH NUMPY
# =====================================================================
def labels(n, a, b):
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


def compact(lab):
    """Đánh số lại nhãn 0..k-1."""
    uniq, inv = np.unique(lab, return_inverse=True)
    return inv.reshape(-1), len(uniq)


def top(x):
    return np.maximum(x[:, 0], x[:, 1])


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def sum_by(lab, val, n):
    """Cộng dồn theo nhãn, val 1 hoặc 2 cột."""
    if val.ndim == 1:
        return np.bincount(lab, val, n)
    return np.stack([np.bincount(lab, val[:, k], n) for k in range(val.shape[1])], 1)


def bounds_by(lab, val, n):
    """Khung bao theo nhãn."""
    lo, hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    for k in (0, 1):
        np.minimum.at(lo[:, k], lab, val[:, k])
        np.maximum.at(hi[:, k], lab, val[:, k])
    return lo, hi


def edge_pairs(ce):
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


def noise(p):
    """Sai khác (1 bit float32) mà vẫn coi là trùng tuyệt đối."""
    return np.maximum(np.spacing(np.abs(p).max(axis=1).astype(np.float32)), 3e-8) * 1.5 if len(p) else np.empty(0)


# =====================================================================
# MAP: CỠ ẢNH
# =====================================================================
def _size_of(image):
    if image is None or image.type in {'RENDER_RESULT', 'COMPOSITING'}:
        return None
    w, h = image.size
    if image.source == 'TILED' and image.tiles and image.tiles.active and not (w and h):
        w, h = image.tiles.active.size
    return (int(w), int(h)) if w > 0 and h > 0 else None


def material_image(mat):
    """Ảnh của material: node ảnh đang active, không có thì ảnh nối vào Base Color, rồi tới node ảnh đầu tiên."""
    tree = mat.node_tree if mat is not None else None
    if tree is None:
        return None
    nodes = [n for n in tree.nodes if n.type == 'TEX_IMAGE' and n.image]
    if not nodes:
        return None
    if tree.nodes.active in nodes:
        return tree.nodes.active.image
    for link in tree.links:
        if link.to_socket.name == "Base Color" and link.from_node in nodes:
            return link.from_node.image
    return nodes[0].image


def editor_image(context):
    """Ảnh đang mở trong UV Editor: ưu tiên cửa sổ đang thao tác."""
    space = getattr(context, "space_data", None)
    if space is not None and space.type == 'IMAGE_EDITOR':
        return space.image if _size_of(space.image) else None
    screen = getattr(context, "screen", None)
    for area in (screen.areas if screen else ()):
        if area.type == 'IMAGE_EDITOR' and area.ui_type == 'UV' and _size_of(area.spaces.active.image):
            return area.spaces.active.image
    return None


def in_uv_editor(context):
    area = getattr(context, "area", None)
    return area is not None and area.type == 'IMAGE_EDITOR'


def map_sizes(context, ob):
    """Cỡ map cho từng ô material của object → [(w, h)], ô cuối dành cho mặt không có material."""
    s = context.scene.uvsk
    if s.map_mode == 'CUSTOM':
        return [(s.map_w, s.map_h)] * (len(ob.material_slots) + 1)
    shown = _size_of(editor_image(context))
    if shown and in_uv_editor(context):                 # đang nhìn ảnh nào thì tính theo ảnh đó
        return [shown] * (len(ob.material_slots) + 1)
    rest = shown or DEFAULT_MAP
    return [_size_of(material_image(slot.material)) or rest for slot in ob.material_slots] + [rest]


def map_label(context):
    """Dòng chữ cho panel: cỡ map đang dùng và nó lấy ở đâu."""
    s = context.scene.uvsk
    if s.map_mode == 'CUSTOM':
        return f"{s.map_w} x {s.map_h} (nhập tay)"
    size = _size_of(editor_image(context))
    if size and in_uv_editor(context):
        return f"{size[0]} x {size[1]} (ảnh đang mở)"
    ob = context.active_object
    if ob is not None and ob.type == 'MESH':
        size_m = _size_of(material_image(ob.active_material))
        if size_m:
            return f"{size_m[0]} x {size_m[1]} (ảnh của material)"
    if size:
        return f"{size[0]} x {size[1]} (ảnh trong UV Editor)"
    return f"{DEFAULT_MAP[0]} x {DEFAULT_MAP[1]} (không có ảnh)"


# =====================================================================
# ĐỌC MESH
# =====================================================================
class Shot:
    """Ảnh chụp 1 mesh: topology, UV đang active, vùng chọn, shell."""
    pass


def use_sync(context):
    """Bấm từ 3D View thì luôn theo vùng chọn của mesh."""
    area = getattr(context, "area", None)
    return context.scene.tool_settings.use_uv_select_sync or (area is not None and area.type == 'VIEW_3D')


def elem_mode(context):
    """Kiểu chọn đang dùng: 'VERT' / 'EDGE' / 'FACE'."""
    ts = context.scene.tool_settings
    if context.mode != 'EDIT_MESH':
        return 'FACE'
    if use_sync(context):
        v, e, _f = ts.mesh_select_mode
        return 'VERT' if v else 'EDGE' if e else 'FACE'
    return {'VERTEX': 'VERT', 'EDGE': 'EDGE'}.get(ts.uv_select_mode, 'FACE')


def target_objects(context):
    if context.mode == 'EDIT_MESH':
        return [ob for ob in context.objects_in_mode_unique_data if ob.type == 'MESH']
    if context.mode != 'OBJECT':
        return []
    seen, out = set(), []
    active = context.view_layer.objects.active
    obs = [ob for ob in context.selected_objects if ob.type == 'MESH' and ob.data.library is None]
    for ob in sorted(obs, key=lambda o: o is not active):       # chung mesh (Alt+D) thì tính theo object active
        if ob.data.name_full not in seen:
            seen.add(ob.data.name_full)
            out.append(ob)
    return out


def _attr(me, name, domain, count, dtype, prop="value", size=1):
    out = np.zeros(count * size, dtype)
    attr = me.attributes.get(name)
    if attr is not None and attr.domain == domain and count:
        attr.data.foreach_get(prop, out)
    return out


def read_all(context):
    """[Shot] của mọi object đang làm việc có UV và có mặt nhìn thấy được."""
    out = [read(context, ob) for ob in target_objects(context)]
    return [d for d in out if d is not None and d.vis.any()]


def read(context, ob):
    me = ob.data
    if not len(me.uv_layers) and not me.is_editmode:
        return None
    if not me.is_editmode:
        layer = me.uv_layers.active
        return _read(context, ob, me, layer.name, None) if len(me.polygons) else None
    bm = bmesh.from_edit_mesh(me)
    layer = bm.loops.layers.uv.active
    if layer is None or not bm.faces:
        return None
    name = layer.name
    tmp = bpy.data.meshes.new(".uv_shell_kit")          # không flush object → undo và modifier không bị đụng
    try:
        bm.to_mesh(tmp)
        return _read(context, ob, tmp, name, bm)
    finally:
        bpy.data.meshes.remove(tmp)


def _read(context, ob, me, layer, bm):
    d = Shot()
    d.ob, d.me, d.layer, d.edit = ob, ob.data, layer, bm is not None
    d.n, d.nf, d.nv, d.ne = n, nf, nv, ne = len(me.loops), len(me.polygons), len(me.vertices), len(me.edges)
    uv = np.empty(n * 2, np.float32)
    me.uv_layers[layer].uv.foreach_get("vector", uv)
    d.uv0 = np.nan_to_num(uv.reshape(n, 2), nan=0.0, posinf=0.0, neginf=0.0)
    d.uv = d.uv0.astype(np.float64)
    d.cv = _attr(me, ".corner_vert", 'CORNER', n, np.intc)
    d.ce = _attr(me, ".corner_edge", 'CORNER', n, np.intc)
    d.start = np.empty(nf, np.intc)
    me.polygons.foreach_get("loop_start", d.start)
    d.total = np.diff(np.append(d.start, n))
    d.face = np.repeat(np.arange(nf), d.total)
    d.nxt = np.arange(1, n + 1)
    d.nxt[d.start + d.total - 1] = d.start
    d.prv = np.empty(n, np.int64)
    d.prv[d.nxt] = np.arange(n)
    co = _attr(me, "position", 'POINT', nv, np.float32, "vector", 3).reshape(-1, 3).astype(np.float64)
    d.local = co
    mat = np.array(ob.matrix_world, np.float64)
    d.co = co @ mat[:3, :3].T + mat[:3, 3]
    d.seam, d.sharp = np.empty(ne, bool), np.empty(ne, bool)
    me.edges.foreach_get("use_seam", d.seam)
    me.edges.foreach_get("use_edge_sharp", d.sharp)
    d.cut = _attr(me, CUT, 'EDGE', ne, bool)
    d.group = _attr(me, GROUP, 'FACE', nf, np.intc)
    d.pin = _attr(me, ".pn." + layer, 'CORNER', n, bool)
    d.mat = np.clip(_attr(me, "material_index", 'FACE', nf, np.intc), 0, None)
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tri, tface = np.empty(nt * 3, np.intc), np.empty(nt, np.intc)
    me.loop_triangles.foreach_get("loops", tri)
    me.loop_triangles.foreach_get("polygon_index", tface)
    d.tri, d.tface = tri.reshape(nt, 3), tface
    d.active = bm.faces.active.index if bm is not None and bm.faces.active else -1
    d.pairs = edge_pairs(d.ce)
    d.mode = elem_mode(context)
    _read_selection(context, d, me, bm)
    d.sizes = np.array(map_sizes(context, ob), np.float64)
    build_shells(d)
    _stick(d)
    return d


def _read_selection(context, d, me, bm):
    n, nf = d.n, d.nf
    d.shared = False                                    # vùng chọn lấy từ mesh: 2 miếng kề nhau chung cạnh đang chọn
    if bm is None:
        d.vis = np.ones(nf, bool)
        d.sel_f, d.sel_v, d.sel_e = np.ones(nf, bool), np.ones(n, bool), np.ones(n, bool)
        return
    mesh_f = _attr(me, ".select_poly", 'FACE', nf, bool)
    mesh_v, mesh_e = _attr(me, ".select_vert", 'POINT', d.nv, bool), _attr(me, ".select_edge", 'EDGE', d.ne, bool)
    d.vis = ~_attr(me, ".hide_poly", 'FACE', nf, bool)
    sync = use_sync(context)
    names = (".uv_select_vert", ".uv_select_edge") if V5 else (".vs." + d.layer, ".es." + d.layer)
    flags = [_attr(me, x, 'CORNER', n, bool) for x in names]
    d.kept = (mesh_v, mesh_e, mesh_f, *flags, _attr(me, ".uv_select_face", 'FACE', nf, bool), V5 and bm.uv_select_sync_valid)
    if not sync:
        d.vis &= mesh_f
        d.sel_v, d.sel_e = flags
    elif V5 and in_uv_editor(context) and bm.uv_select_sync_valid:
        d.sel_v, d.sel_e = flags
    else:
        d.shared = d.mode != 'FACE'
        if d.mode == 'FACE':
            d.sel_v = d.sel_e = mesh_f[d.face]
        else:
            d.sel_v, d.sel_e = mesh_v[d.cv], mesh_e[d.ce]
    d.sel_v, d.sel_e = d.sel_v & d.vis[d.face], d.sel_e & d.vis[d.face]
    d.sel_f = np.logical_and.reduceat(d.sel_v, d.start) & d.vis
    if d.shared or sync and d.mode == 'FACE':           # miếng hẹp kẹp giữa 2 miếng đang chọn: đủ điểm nhưng mặt không được chọn
        d.sel_f &= mesh_f


def build_shells(d, wall=None):
    """Chia mặt nhìn thấy được thành shell (d.shell, -1 = mặt ẩn) và điểm UV (d.pt).

    Cạnh có seam, cạnh đã Break và cạnh lệch UV là ranh giới giữa 2 shell. wall: mask cạnh mesh luôn coi là ranh giới.
    """
    a, b = d.pairs
    uv, nxt, face = d.uv, d.nxt, d.face
    d.same_dir = same = d.cv[a] == d.cv[b]
    d.b0, d.b1 = b0, b1 = np.where(same, b, nxt[b]), np.where(same, nxt[b], b)
    gap = np.maximum(top(np.abs(uv[a] - uv[b0])), top(np.abs(uv[nxt[a]] - uv[b1]))) if len(a) else np.empty(0)
    size = top(np.abs(uv[nxt[a]] - uv[a])) if len(a) else np.empty(0)
    e = d.ce[a]
    d.touch = gap <= np.clip(size * 0.25, 2e-7, JOIN)   # UV 2 bên trùng nhau, chưa xét seam / mặt ẩn
    joined = d.touch & d.vis[face[a]] & d.vis[face[b]] & ~d.seam[e]
    joined &= ~(d.cut[e] & (gap > noise(uv[a])))
    if wall is not None:
        joined &= ~wall[e]
    d.joined = joined
    lab, count = compact(np.where(d.vis, labels(d.nf, face[a[joined]], face[b[joined]]), -1))
    hidden = int(not d.vis.all())
    d.shell, d.ns = lab - hidden, count - hidden
    j = joined
    d.pt, d.np = compact(labels(d.n, np.concatenate((a[j], nxt[a[j]])), np.concatenate((b0[j], b1[j]))))
    d.cshell = d.shell[face]
    _shell_maps(d)


def _shell_maps(d):
    """Cỡ map của từng shell: theo material chiếm nhiều mặt nhất trong shell."""
    slots = len(d.sizes)
    m = np.minimum(d.mat, slots - 1)
    if slots == 1 or (d.sizes == d.sizes[0]).all():
        d.map = np.repeat(d.sizes[:1], max(d.ns, 1), 0)
    else:
        ok = d.shell >= 0
        count = np.bincount(d.shell[ok] * slots + m[ok], minlength=d.ns * slots).reshape(d.ns, slots)
        d.map = d.sizes[count.argmax(1)]
    d.scale = d.map / d.map.min(1, keepdims=True)       # uv * scale = không gian map


def _stick(d):
    """Chọn 1 góc của điểm UV là chọn cả điểm đó (trong cùng shell)."""
    hit = np.zeros(d.np, bool)
    hit[d.pt[d.sel_v]] = True
    d.sel_p = hit
    d.sel_v = hit[d.pt] & d.vis[d.face]


# =====================================================================
# KHÔNG GIAN MAP, ĐO ĐẠC
# =====================================================================
def to_map(d, uv=None, shell=None):
    s = d.scale[np.maximum(d.cshell if shell is None else shell, 0)]
    return (d.uv if uv is None else uv) * s


def from_map(d, p, shell=None):
    return p / d.scale[np.maximum(d.cshell if shell is None else shell, 0)]


def face_uv_area(d, p=None):
    """Diện tích có dấu của từng mặt (p: tọa độ theo góc mặt, mặc định UV)."""
    p = d.uv if p is None else p
    org = p[d.start[d.face]]
    return np.add.reduceat(cross(p - org, p[d.nxt] - org), d.start) * 0.5


def face_area3(d):
    """Diện tích thật của từng mặt (world, tính cả scale lệch của object)."""
    if not hasattr(d, "_a3"):
        q = d.co[d.cv[d.tri]]
        area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) * 0.5
        d._a3 = np.bincount(d.tface, area, d.nf)
    return d._a3


def shell_sum(d, per_face):
    ok = d.shell >= 0
    return np.bincount(d.shell[ok], per_face[ok], d.ns)


def edge_len3(d):
    """Chiều dài thật của cạnh đi từ mỗi góc mặt."""
    return np.linalg.norm(d.co[d.cv[d.nxt]] - d.co[d.cv], axis=1)


def shells_of(d, fallback=True):
    """Mask các shell đang được chọn. Không chọn gì thì lấy mọi shell nhìn thấy (fallback)."""
    hit = np.zeros(d.ns, bool)
    if not d.edit:
        return np.ones(d.ns, bool)
    hit[d.shell[d.sel_f]] = True
    if hit.any():
        return hit
    for m in (d.sel_e, d.sel_v):                        # không có mặt nào chọn trọn → shell chứa cạnh / điểm đang chọn
        if m.any():
            hit[d.cshell[m]] = True
            return hit
    return ~hit if fallback else hit


def chosen_edges(d):
    """(mask cạnh UV đang chọn theo góc mặt, mask shell được chọn trọn), mỗi shell xét riêng."""
    if d.mode == 'FACE':
        edge = held = d.sel_f[d.face]
    elif d.mode == 'EDGE':
        edge = held = d.sel_e.copy()
        a, b = (x[d.joined] for x in d.pairs)
        both = held[a] | held[b]
        held[a[both]] = held[b[both]] = True
    else:
        edge, held = d.sel_v & d.sel_v[d.nxt], d.sel_v
    whole = np.ones(d.ns + 1, bool)
    whole[d.cshell[~held]] = whole[-1] = False
    if d.shared and whole.any():                        # cạnh chung với shell đã chọn trọn là của shell đó, không phải của shell kề
        taken = np.zeros(d.ne, bool)
        taken[d.ce[whole[d.cshell]]] = True
        edge = edge & (whole[d.cshell] | ~taken[d.ce])
    return edge & (d.cshell >= 0), whole[:-1]


def nothing_selected(shots):
    return all(d.edit and not d.sel_v.any() and not d.sel_e.any() for d in shots)


def pick_shells(shots, skip_pinned=False):
    """Đánh dấu d.pick = shell sẽ xử lý trên mọi object. Trả về (số shell, số shell bỏ qua vì có ghim)."""
    everything = nothing_selected(shots)
    total = skipped = 0
    for d in shots:
        d.pick = shells_of(d, fallback=everything)
        if skip_pinned and d.pin.any():
            pinned = np.zeros(d.ns, bool)
            pinned[d.cshell[d.pin & (d.cshell >= 0)]] = True
            skipped += int((d.pick & pinned).sum())
            d.pick = d.pick & ~pinned
        total += int(d.pick.sum())
        d.cpick = np.append(d.pick, False)[d.cshell]    # theo góc mặt
    return total, skipped


# =====================================================================
# GHI
# =====================================================================
def nudge(d, corners, step=None):
    """Dịch các điểm UV chứa những góc này vào lòng shell của nó, chỉ vài bit float (không thấy được trên map)."""
    if not len(corners):
        return
    pts = np.unique(d.pt[corners])
    member = np.zeros(d.np, bool)
    member[pts] = True
    c = np.nonzero(member[d.pt])[0]
    way = np.zeros((len(c), 2))
    for o in (d.nxt[c], d.prv[c]):
        e = d.uv[o] - d.uv[c]
        size = np.hypot(e[:, 0], e[:, 1])
        way += np.where(size[:, None] > 1e-9, e / np.maximum(size, 1e-9)[:, None], 0.0)
    way = sum_by(d.pt[c], way, d.np)[d.pt[c]]
    big = top(np.abs(way))
    way = np.where(big[:, None] > 1e-3, way / np.maximum(big, 1e-3)[:, None], 1.0)
    way = np.where(np.abs(way) < 0.25, 0.0, way)
    base = d.uv[c].astype(np.float32)
    if step is None:
        step = 4.0 * np.spacing(np.maximum(1.0, np.abs(base)).max(axis=1).astype(np.float32))[:, None]
    d.uv[c] = base.astype(np.float64) + way * step


def keep_apart(d):
    """Sau khi dời: shell nào vừa nằm trùng khít lên mép shell kề (seam / đã Break) thì cho khác nhau vài bit,
    để lần sau bấm chọn hay kéo không dính cả hai."""
    a, _b = d.pairs
    if not len(a):
        return 0
    e = d.ce[a]
    look = np.nonzero((d.cut[e] | d.seam[e]) & (d.shell[d.face[a]] != d.shell[d.face[d.pairs[1]]]))[0]
    if not len(look):
        return 0
    now = d.uv.astype(np.float32)
    moved = (now != d.uv0).any(axis=1)
    size = np.bincount(d.cshell[d.cshell >= 0], minlength=d.ns)
    todo = []
    for x, y in ((a[look], d.b0[look]), (d.nxt[a[look]], d.b1[look])):
        lim = noise(now[x])
        close = top(np.abs(now[x] - now[y])) <= lim
        before = top(np.abs(d.uv0[x] - d.uv0[y])) <= lim
        hit = close & (d.cut[e[look]] | ~before) & (moved[x] | moved[y])
        x, y = x[hit], y[hit]
        # dịch shell vừa dời; cả 2 cùng dời thì dịch shell nhỏ
        own = np.where(moved[x] != moved[y], moved[x], size[d.cshell[x]] <= size[d.cshell[y]])
        todo.append(np.where(own, x, y))
    todo = np.concatenate(todo)
    nudge(d, todo)
    return len(todo)


def part(d, wide=False):
    """Mọi cạnh đã Break mà 2 bên đang trùng khít: dịch bên shell nhỏ vài bit. Trả về số góc phải dịch."""
    build_shells(d, wall=d.cut)
    a, b = d.pairs
    look = np.nonzero(d.cut[d.ce[a]])[0]
    a, b, b0, b1 = a[look], b[look], d.b0[look], d.b1[look]
    size = np.bincount(d.cshell[d.cshell >= 0], minlength=d.ns + 1)
    own = size[d.cshell[a]] < size[d.cshell[b]]
    todo = []
    for x, y in ((a, b0), (d.nxt[a], b1)):
        hit = top(np.abs(d.uv[x] - d.uv[y])) <= (1.05e-4 if wide else noise(d.uv[x]) * 2.0)
        todo.append(np.where(own, x, y)[hit])
    todo = np.concatenate(todo)
    nudge(d, todo, WIDE if wide else None)
    return len(todo)


def write_uv(d, apart=True):
    """Ghi d.uv vào mesh, chỉ những góc có đổi. Trả về số góc đã đổi."""
    if apart and d.edit:
        keep_apart(d)
    new = d.uv.astype(np.float32)
    bad = ~np.isfinite(new).all(axis=1)
    if bad.any():
        new[bad] = d.uv0[bad]
    changed = (new != d.uv0).any(axis=1)
    count = int(changed.sum())
    if not count:
        return 0
    if d.edit:
        bm = bmesh.from_edit_mesh(d.me)
        bm.faces.ensure_lookup_table()
        layer, faces = bm.loops.layers.uv[d.layer], bm.faces
        rows, flags = new.tolist(), changed.tolist()
        starts = d.start.tolist()
        for f in np.unique(d.face[changed]).tolist():
            i = starts[f]
            for loop in faces[f].loops:
                if flags[i]:
                    loop[layer].uv = rows[i]
                i += 1
    else:
        # ghi qua attributes: trên 4.5 ghi thẳng uv_layers[].uv làm Ctrl+Z không trả lại được
        d.me.attributes[d.layer].data.foreach_set("vector", new.ravel())
    d.uv0 = new
    d.uv = new.astype(np.float64)
    return count


def write_edges(d, seam=None, cut=None):
    """Ghi seam / dấu Break theo cạnh. Gọi TRƯỚC write_uv (thêm lớp dữ liệu làm hỏng tham chiếu cũ)."""
    changed = 0
    if seam is not None:
        ids = np.nonzero(seam != d.seam)[0]
        changed = len(ids)
        if len(ids):
            if d.edit:
                bm = bmesh.from_edit_mesh(d.me)
                bm.edges.ensure_lookup_table()
                for i, v in zip(ids.tolist(), seam[ids].tolist()):
                    bm.edges[i].seam = v
            else:
                d.me.edges.foreach_set("use_seam", seam)
            d.seam = seam.copy()
    if cut is not None and (cut != d.cut).any():
        ids = np.nonzero(cut != d.cut)[0]
        if d.edit:
            bm = bmesh.from_edit_mesh(d.me)
            layer = bm.edges.layers.bool.get(CUT) or bm.edges.layers.bool.new(CUT)
            bm.edges.ensure_lookup_table()
            for i, v in zip(ids.tolist(), cut[ids].tolist()):
                bm.edges[i][layer] = v
        else:
            attr = d.me.attributes.get(CUT) or d.me.attributes.new(CUT, 'BOOLEAN', 'EDGE')
            attr.data.foreach_set("value", cut)
        d.cut = cut.copy()
    return changed


def group_of(d):
    """Số group của từng miếng, 0 = không có."""
    out = np.zeros(d.ns, np.int64)
    ok = d.shell >= 0
    np.maximum.at(out, d.shell[ok], d.group[ok])
    return out


def write_group(d, group):
    """Ghi số group theo mặt. Trả về số mặt đã đổi."""
    ids = np.nonzero(group != d.group)[0]
    if not len(ids):
        return 0
    if d.edit:
        bm = bmesh.from_edit_mesh(d.me)
        layer = bm.faces.layers.int.get(GROUP) or bm.faces.layers.int.new(GROUP)
        bm.faces.ensure_lookup_table()
        for i, v in zip(ids.tolist(), group[ids].tolist()):
            bm.faces[i][layer] = v
    else:
        attr = d.me.attributes.get(GROUP) or d.me.attributes.new(GROUP, 'INT', 'FACE')
        attr.data.foreach_set("value", group.astype(np.intc))
    d.group = group.copy()
    return len(ids)


def write_pins(d, pin):
    ids = np.nonzero(pin != d.pin)[0]
    if not len(ids):
        return
    if d.edit:
        bm = bmesh.from_edit_mesh(d.me)
        bm.faces.ensure_lookup_table()
        layer = bm.loops.layers.uv[d.layer]
        for c, v in zip(ids.tolist(), pin[ids].tolist()):
            f = int(d.face[c])
            bm.faces[f].loops[c - int(d.start[f])][layer].pin_uv = v
    d.pin = pin.copy()


def poke_uv(d, uv, faces):
    """Ghi thẳng UV của các mặt trong mask vào bmesh, không đổi trạng thái của d."""
    bm = bmesh.from_edit_mesh(d.me)
    bm.faces.ensure_lookup_table()
    layer, bf = bm.loops.layers.uv[d.layer], bm.faces
    rows, starts = np.asarray(uv, np.float32).tolist(), d.start.tolist()
    for f in np.nonzero(faces)[0].tolist():
        i = starts[f]
        for loop in bf[f].loops:
            loop[layer].uv = rows[i]
            i += 1


def peek_uv(d, faces, base):
    """Đọc UV của các mặt trong mask từ bmesh, các góc khác lấy theo base."""
    bm = bmesh.from_edit_mesh(d.me)
    bm.faces.ensure_lookup_table()
    layer, bf = bm.loops.layers.uv[d.layer], bm.faces
    out = np.array(base, np.float64)
    ids = np.nonzero(faces)[0]
    flat = [x for f in ids.tolist() for loop in bf[f].loops for x in loop[layer].uv]
    out[faces[d.face]] = np.nan_to_num(np.array(flat).reshape(-1, 2))
    return out


def other_layers(d):
    """UV của các UV Map khác trên cùng mesh."""
    tmp = None
    if d.edit:
        tmp = bpy.data.meshes.new(".uv_shell_kit")
        bmesh.from_edit_mesh(d.me).to_mesh(tmp)
    try:
        out = []
        for layer in (tmp or d.me).uv_layers:
            if layer.name != d.layer:
                uv = np.empty(d.n * 2, np.float32)
                layer.uv.foreach_get("vector", uv)
                out.append(uv.reshape(d.n, 2).astype(np.float64))
        return out
    finally:
        if tmp:
            bpy.data.meshes.remove(tmp)


def update(d, context=None):
    """Báo Blender mesh đã đổi."""
    if d.edit:
        bmesh.update_edit_mesh(d.me, loop_triangles=False, destructive=False)
    else:
        d.me.update_tag()
        screen = getattr(context, "screen", None) if context else None
        for area in (screen.areas if screen else ()):
            if area.type in {'VIEW_3D', 'IMAGE_EDITOR'}:
                area.tag_redraw()


# =====================================================================
# VÙNG CHỌN
# =====================================================================
def _clear_selection(context, shots, sync):
    for d in shots:
        bm = bmesh.from_edit_mesh(d.me)
        if sync:
            for seq in (bm.faces, bm.edges, bm.verts):
                for x in seq:
                    if x.select:
                        x.select = False
            if V5:
                bm.uv_select_sync_valid = False
        else:
            set_loop_flags(d, bm, np.zeros(d.n, bool), np.zeros(d.n, bool), np.zeros(d.nf, bool))


def set_loop_flags(d, bm, vert, edge, face):
    """Ghi cờ chọn UV theo góc mặt (UV Sync tắt)."""
    bm.faces.ensure_lookup_table()
    vert, edge, face = vert.tolist(), edge.tolist(), face.tolist()
    vis = np.nonzero(d.vis)[0].tolist()
    starts = d.start.tolist()
    if V5:
        for f in vis:
            i, bf = starts[f], bm.faces[f]
            for loop in bf.loops:
                loop.uv_select_vert, loop.uv_select_edge = vert[i], edge[i]
                i += 1
            bf.uv_select = face[f]
    else:
        layer = bm.loops.layers.uv[d.layer]
        for f in vis:
            i = starts[f]
            for loop in bm.faces[f].loops:
                luv = loop[layer]
                luv.select, luv.select_edge = vert[i], edge[i]
                i += 1


def restore_selection(d):
    """Trả vùng chọn của mesh và của UV về đúng như lúc đọc."""
    bm = bmesh.from_edit_mesh(d.me)
    v, e, f, uv_v, uv_e, uv_f, valid = d.kept
    for seq in (bm.faces, bm.edges, bm.verts):
        for x in seq:
            if x.select:
                x.select = False
    for seq, flags in ((bm.verts, v), (bm.edges, e), (bm.faces, f)):
        seq.ensure_lookup_table()
        for i in np.nonzero(flags)[0].tolist():
            seq[i].select = True
    if V5:
        set_loop_flags(d, bm, uv_v, uv_e, uv_f)
        bm.uv_select_sync_valid = valid


def select_faces(context, shots, masks, how='SET'):
    """Chọn mặt theo mask. how: SET = chọn mới, ADD = thêm, SUB = bớt. Trả về số mặt trong mask."""
    return _select(context, shots, masks, how, 'FACE')


def select_edges(context, shots, masks, how='SET'):
    """Chọn cạnh UV, mask theo góc mặt (cạnh đi từ góc đó)."""
    return _select(context, shots, masks, how, 'EDGE')


def _flag(d, bm, want, kind, sticky):
    """Đánh dấu vùng chọn theo từng bên của cạnh UV."""
    if kind == 'FACE':
        vert = edge = want[d.face]
        face = want
    else:
        edge, vert = want.copy(), want.copy()
        vert[d.nxt[want]] = True
        face = np.zeros(d.nf, bool)
    if sticky:                                          # điểm chung trong cùng shell thì chọn luôn, kéo không rách
        hit = np.zeros(d.np, bool)
        hit[d.pt[vert]] = True
        vert = hit[d.pt]
        a, b = d.pairs
        j = d.joined
        edge = edge.copy()
        both = edge[a[j]] | edge[b[j]]
        edge[a[j][both]] = edge[b[j][both]] = True
    set_loop_flags(d, bm, vert & d.vis[d.face], edge & d.vis[d.face], face & d.vis)


def _select(context, shots, masks, how, kind):
    ts, sync = context.scene.tool_settings, use_sync(context)
    total = 0
    if sync:
        ts.mesh_select_mode = (False, kind == 'EDGE', kind == 'FACE')
    else:
        ts.uv_select_mode = 'EDGE' if kind == 'EDGE' else 'FACE'
    for d, mask in zip(shots, masks):
        mask = mask & (d.vis if kind == 'FACE' else d.vis[d.face])
        total += int(mask.sum())
        old = d.sel_f if kind == 'FACE' else d.sel_e
        want = mask if how == 'SET' else old | mask if how == 'ADD' else old & ~mask
        bm = bmesh.from_edit_mesh(d.me)
        if sync:
            _clear_selection(context, [d], True)
            if kind == 'FACE':
                bm.faces.ensure_lookup_table()
                for f in np.nonzero(want)[0].tolist():
                    bm.faces[f].select_set(True)
            else:
                bm.edges.ensure_lookup_table()
                for e in np.unique(d.ce[want]).tolist():
                    bm.edges[e].select_set(True)
            bm.select_flush_mode()
            if V5 and kind == 'EDGE' and ts.use_uv_select_sync:         # cạnh chung của 2 miếng: chỉ bên thuộc miếng cần chọn sáng lên
                _flag(d, bm, want, kind, True)
                bm.uv_select_sync_valid = True
        else:
            _flag(d, bm, want, kind, ts.uv_sticky_select_mode != 'DISABLED')
        bmesh.update_edit_mesh(d.me, loop_triangles=False, destructive=False)
    return total


# =====================================================================
# CHUNG CHO OPERATOR
# =====================================================================
def cursor_uv(context):
    """Vị trí con trỏ 2D (UV), None nếu không có UV Editor nào."""
    space = getattr(context, "space_data", None)
    if space is None or space.type != 'IMAGE_EDITOR':
        screen = getattr(context, "screen", None)
        spaces = [a.spaces.active for a in (screen.areas if screen else ()) if a.type == 'IMAGE_EDITOR' and a.ui_type == 'UV']
        if not spaces:
            return None
        space = spaces[0]
    loc = np.array(space.cursor_location, np.float64)
    if space.uv_editor.show_pixel_coords:
        size = _size_of(space.image) or (256, 256)
        loc = loc / np.array(size, np.float64)
    return loc


class Keyed:
    """Bấm nút hoặc phím tắt thì lấy cài đặt đang có trên bảng (gọi bằng script thì không)."""
    store = "uvsk"                                      # PropertyGroup của Scene chứa cài đặt
    panel = {}                                          # thuộc tính của lệnh → tên cài đặt trên bảng

    only_uv: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})          # phím đăng ký ở keymap Frames: ngoài UV Editor thì nhường

    def invoke(self, context, event):
        if self.only_uv and not (in_uv_editor(context) and context.mode == 'EDIT_MESH'):
            return {'PASS_THROUGH'}
        self.from_panel(context)
        return self.go(context, event)

    def go(self, context, _event):
        return self.execute(context)

    def from_panel(self, context):
        s = getattr(context.scene, self.store, None)
        for prop, name in self.panel.items():
            if s is not None and not self.properties.is_property_set(prop):
                setattr(self, prop, getattr(s, name))


class Base(Keyed):
    """Phần chung của mọi lệnh: 1 bước undo, F9, chạy trên nhiều object."""
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return context.mode in {'EDIT_MESH', 'OBJECT'} and ob is not None and ob.type == 'MESH'

    def shots(self, context):
        shots = read_all(context)
        if not shots:
            self.report({'WARNING'}, "Không có UV để xử lý (chưa có UV Map, hoặc mặt đang ẩn / chưa chọn bên 3D)")
        return shots

    def begin(self, context, skip_pinned=False):
        """Đọc mesh và đánh dấu shell cần xử lý. Trả về ([Shot], số shell, số shell bỏ qua) hoặc None."""
        shots = self.shots(context)
        if not shots:
            return None
        count, skipped = pick_shells(shots, skip_pinned)
        if not count:
            self.report({'WARNING'}, f"{skipped} miếng đang chọn đều có ghim (tắt 'Bỏ qua miếng có ghim' để vẫn làm)" if skipped
                        else "Chưa chọn miếng nào")
            return None
        return shots, count, skipped

    def finish(self, context, shots, what, skipped=0, apart=True):
        changed = 0
        for d in shots:
            n = write_uv(d, apart)
            if n:
                update(d, context)
            changed += n
        if skipped:
            what += f" (bỏ qua {skipped} miếng có ghim)"
        self.report({'INFO'}, what if changed else "UV không đổi: " + what)
        return {'FINISHED'}


class EditBase(Base):
    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'
