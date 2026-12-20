"""Quản lí group pack: danh sách có số, tên, màu; tô màu + đánh số lên UV Editor; thêm / bỏ miếng.

Miếng thuộc group nào được ghi trên mặt của mesh (`core.GROUP`, 1 số ngẫu nhiên cho mỗi group) nên Ctrl+Z, chép object, lưu file đều đúng.
Danh sách trong Scene chỉ giữ số thứ tự, tên, màu. Ctrl+Z trong Edit Mode không đụng tới Scene, nên dòng nào hết miếng thì chỉ ẩn đi:
lấy lại miếng là có lại đúng số, tên, màu cũ.

Đọc mesh không làm được trong lúc Blender đang vẽ: lúc vẽ chỉ xem có gì đổi rồi hẹn timer đọc lại. Mesh không có group thì không tốn gì.
"""

import colorsys
import random
import time
import traceback

import blf
import bmesh
import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from gpu_extras.batch import batch_for_shader

from . import core
from .actions import button
from .core import Base, Keyed

# không dùng màu cam: trùng màu vùng chọn của Blender
PALETTE = ((0.23, 0.56, 1.0), (0.25, 0.85, 0.35), (1.0, 0.35, 0.75), (0.95, 0.90, 0.20), (0.60, 0.40, 1.0), (0.15, 0.88, 0.88),
           (0.95, 0.25, 0.25), (0.65, 1.0, 0.30), (0.92, 0.92, 0.92), (0.10, 0.60, 0.50), (0.98, 0.64, 0.72), (0.32, 0.32, 0.64))
CHEAP = 0.02                                            # đọc lại nhanh hơn chừng này giây thì đọc theo từng lần dời chuột
CALM = 0.25                                             # mesh nặng: đứng yên chừng này giây mới đọc lại
LABELS = 400                                            # số nhãn tối đa vẽ cùng lúc
SPARE = 64                                              # số dòng hết miếng còn giữ lại cho Ctrl+Z


def color_of(number):
    """Màu mặc định của group thứ number."""
    if number <= len(PALETTE):
        return PALETTE[number - 1]
    i = number - len(PALETTE)
    return colorsys.hsv_to_rgb((0.13 + i * 0.6180339887) % 1.0, (0.75, 0.45, 0.9)[i % 3], (1.0, 0.95, 0.75)[i % 3])


def redraw(_self=None, _context=None):
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {'IMAGE_EDITOR', 'VIEW_3D'}:
                area.tag_redraw()


# =====================================================================
# DANH SÁCH TRONG SCENE
# =====================================================================
class UVSK_PG_group(bpy.types.PropertyGroup):
    uid: IntProperty()
    number: IntProperty()
    name: StringProperty(name="Tên group", description="Bấm đúp để đặt tên cho dễ nhớ")
    color: FloatVectorProperty(name="Màu group", size=3, min=0.0, max=1.0, subtype='COLOR_GAMMA', update=redraw)
    show: BoolProperty(name="Hiện màu", default=True, description="Hiện / tắt màu của riêng group này trên UV Editor", update=redraw)


class UVSK_PG_groups(bpy.types.PropertyGroup):
    items: CollectionProperty(type=UVSK_PG_group)
    index: IntProperty(name="Group")
    show: BoolProperty(name="Hiện màu", default=True, description="Tô màu và đánh số các miếng có group trên UV Editor", update=redraw)
    alpha: FloatProperty(name="Đậm", default=0.35, min=0.05, max=1.0, subtype='FACTOR', description="Độ đậm của màu group", update=redraw)


def entry(scene, uid):
    return next((i for i in scene.uvsk_groups.items if i.uid == uid), None)


def active(context):
    """Dòng đang chọn trong danh sách, None nếu group đó không còn miếng nào."""
    s = context.scene.uvsk_groups
    if not 0 <= s.index < len(s.items):
        return None
    item = s.items[s.index]
    return item if item.uid in seen(context).uids else None


def by_number(context, number):
    """Dòng mang số number trong các group đang thấy."""
    uids = seen(context).uids
    return next((i for i in context.scene.uvsk_groups.items if i.number == number and i.uid in uids), None)


def _used():
    """Số hiệu của mọi group còn miếng, kể cả trên object không mở."""
    out = set()
    for me in bpy.data.meshes:
        attr = me.attributes.get(core.GROUP)
        if attr is not None and attr.domain == 'FACE' and len(attr.data):
            ids = np.zeros(len(attr.data), np.intc)
            attr.data.foreach_get("value", ids)
            out.update(np.unique(ids).tolist())
    return out


def enlist(scene, uids):
    """Group nào chưa có trong danh sách thì thêm vào, 2 group trùng số thì đánh lại số cho group sau."""
    items = scene.uvsk_groups.items
    have = {i.uid: i for i in items}
    live = set(uids)
    numbers = [have[u].number for u in live if u in have]
    if scene.library is not None or live <= have.keys() and len(set(numbers)) == len(numbers):
        return
    used = _used() | live
    taken = {i.number for i in items if i.uid in used and i.uid not in live}
    fresh = []
    for i in sorted((i for i in items if i.uid in live), key=lambda i: i.number):
        if i.number in taken:
            fresh.append(i.uid)
        taken.add(i.number)
    for uid in fresh + sorted(live - have.keys()):
        number = next(n for n in range(1, len(taken) + 2) if n not in taken)
        taken.add(number)
        item = entry(scene, uid) or items.add()
        item.uid, item.number, item.color = uid, number, color_of(number)
    dead = [k for k, i in enumerate(items) if i.uid not in used]
    if len(dead) > SPARE:
        s = scene.uvsk_groups
        keep = items[s.index].uid if 0 <= s.index < len(items) else 0
        for k in reversed(dead[:len(dead) - SPARE]):
            items.remove(k)
        s.index = next((k for k, i in enumerate(items) if i.uid == keep), 0)


# =====================================================================
# ĐỌC MESH
# =====================================================================
class Skin:
    """Các miếng có group của 1 object."""

    def build(self, d):
        ids = core.group_of(d)
        self.ids = np.unique(d.group[d.group > 0])
        at = np.full(d.ns + 1, -1)
        at[np.nonzero(ids)[0]] = np.arange(np.count_nonzero(ids))       # shell → thứ tự trong các miếng có group
        owner = at[d.shell[d.tface]]
        pick = owner >= 0
        self.uid, self.tri, self.owner = ids[ids > 0], d.tri[pick], owner[pick]
        self.place(d.uv0)

    def place(self, uv):
        """Tính lại tam giác và chỗ đặt số theo UV mới."""
        n = len(self.uid)
        self.tris = uv[self.tri]
        if not n:
            self.low = self.high = self.mark = np.empty((0, 2))
            return
        t, o = self.tris.astype(np.float64), self.owner
        self.low, self.high = core.bounds_by(np.repeat(o, 3), t.reshape(-1, 2), n)
        u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        turn = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        area, mid = np.abs(turn) + 1e-20, t.mean(1)
        total = np.bincount(o, area, n)
        mark = np.stack([np.bincount(o, mid[:, i] * area, n) / total for i in (0, 1)], 1)
        # trọng tâm rơi ra ngoài miếng (hình chữ L, vòng tròn rỗng): lấy tam giác gần đó nhất
        p = mark[o] - t[:, 0]
        a, b = p[:, 0] * v[:, 1] - p[:, 1] * v[:, 0], u[:, 0] * p[:, 1] - u[:, 1] * p[:, 0]
        a, b = a * np.sign(turn), b * np.sign(turn)
        edge = area * 1e-3
        inside = np.zeros(n, bool)
        inside[o[(a >= -edge) & (b >= -edge) & (a + b <= area + edge)]] = True
        far = np.nonzero(~inside[o] & (area > 0.1 * (total / np.maximum(np.bincount(o, minlength=n), 1))[o]))[0]
        if len(far):
            order = far[np.argsort(-((mid[far] - mark[o[far]]) ** 2).sum(1), kind='stable')]
            mark[o[order]] = mid[order]                 # ghi sau cùng = gần nhất
        self.mark = mark


def _arrays(me, layer, sync):
    """Những thứ mà đổi thì phải tính lại, UV đứng đầu."""
    n, nf = len(me.loops), len(me.polygons)
    uv = np.empty(n * 2, np.float32)
    me.uv_layers[layer].uv.foreach_get("vector", uv)
    seam = np.empty(len(me.edges), bool)
    me.edges.foreach_get("use_seam", seam)
    hide = core._attr(me, ".hide_poly", 'FACE', nf, bool)
    if not sync:                                        # tắt Sync: UV Editor chỉ hiện mặt đang chọn bên 3D
        hide = hide | ~core._attr(me, ".select_poly", 'FACE', nf, bool)
    return (uv, core._attr(me, core.GROUP, 'FACE', nf, np.intc), hide, seam, core._attr(me, core.CUT, 'EDGE', len(me.edges), bool),
            core._attr(me, ".corner_vert", 'CORNER', n, np.intc))


def _scan(context, ob, old, moving):
    """Skin mới nhất của ob, dùng lại old nếu không có gì đổi. None nếu không có group."""
    me, sync = ob.data, context.scene.tool_settings.use_uv_select_sync
    bm = tmp = None
    if me.is_editmode:
        bm = bmesh.from_edit_mesh(me)
        uv = bm.loops.layers.uv.active
        if bm.faces.layers.int.get(core.GROUP) is None or uv is None or not bm.faces:
            return None
        name = uv.name
        src = tmp = bpy.data.meshes.new(".uv_shell_kit")
        bm.to_mesh(tmp)
    else:
        if me.attributes.get(core.GROUP) is None or me.uv_layers.active is None or not len(me.polygons):
            return None
        name, src, sync = me.uv_layers.active.name, me, True
    try:
        now = _arrays(src, name, sync)
        if not now[1].any():
            return None
        if old is not None and all(a.shape == b.shape for a, b in zip(now, old.now)):
            same = [np.array_equal(a, b) for a, b in zip(now, old.now)]
            if all(same) and not (old.rough and not moving):
                return old
            if moving and all(same[1:]):                # đang kéo: miếng vẫn là miếng đó, chỉ dời chỗ
                old.now, old.rough = now, True
                old.place(np.nan_to_num(now[0].reshape(-1, 2), nan=0.0, posinf=0.0, neginf=0.0))
                return old
        new = Skin()
        new.now, new.rough = now, False
        new.build(core._read(context, ob, src, name, bm))
        return new
    finally:
        if tmp is not None:
            bpy.data.meshes.remove(tmp)


class View:
    """Những gì đã đọc được của 1 scene + view layer."""

    def __init__(self):
        self.key, self.dirty, self.stamp, self.cost = None, True, 0.0, 0.0
        self.skins, self.uids, self.count = {}, set(), {}
        self.batches = {}

    def refresh(self, context, moving=False):
        t = time.perf_counter()
        self.key = _key(context)
        old, self.skins = self.skins, {}
        for ob in core.target_objects(context):
            skin = _scan(context, ob, old.get(ob.name_full), moving)
            if skin is not None:
                self.skins[ob.name_full] = skin
        skins = list(self.skins.values())
        self.uids = {u for s in skins for u in s.ids.tolist()}
        self.count = dict.fromkeys(self.uids, 0)
        for s in skins:
            for u in s.uid.tolist():
                self.count[u] += 1
        self.batches = {}
        self.dirty = moving                             # đang kéo chỉ tính nhanh: xong phải tính lại cho đúng
        self.cost = time.perf_counter() - t
        enlist(context.scene, self.uids)

    def shapes(self):
        """{số hiệu group: batch tam giác theo tọa độ UV}."""
        if not self.batches and self.skins:
            parts = {}
            for s in self.skins.values():
                uid = s.uid[s.owner]
                for u in np.unique(uid).tolist():
                    parts.setdefault(u, []).append(s.tris[uid == u].reshape(-1, 2))
            shader = gpu.shader.from_builtin('UNIFORM_COLOR')
            self.batches = {u: batch_for_shader(shader, 'TRIS', {"pos": np.concatenate(p).astype(np.float32)}) for u, p in parts.items()}
        return self.batches


_views = {}


def _key(context):
    return (context.mode, context.scene.tool_settings.use_uv_select_sync,
            tuple((ob.name_full, ob.data.uv_layers.active_index) for ob in core.target_objects(context)))


def seen(context):
    """Kết quả đọc gần nhất của cửa sổ đang vẽ."""
    return _views.setdefault((context.scene.name_full, context.view_layer.name), View())


def view(context):
    """Như seen, nhưng có gì đổi thì hẹn đọc lại ngay sau đó."""
    v = seen(context)
    if not v.dirty and v.key != _key(context):
        v.dirty, v.stamp = True, 0.0
    if v.dirty:
        _ask()
    return v


def refresh(context):
    """Đọc lại ngay, gọi từ lệnh."""
    seen(context).refresh(context)
    redraw()


# ------------------------------------------------------------ hẹn giờ
def _ask():
    if not bpy.app.background and not bpy.app.timers.is_registered(_run):
        bpy.app.timers.register(_run, first_interval=0.0, persistent=True)


def _busy():
    return any(len(getattr(w, "modal_operators", ())) for w in bpy.context.window_manager.windows)


def _run():
    """Đọc lại các View đã cũ. Trả về số giây chờ tới lần sau, None = xong."""
    wait, seen = None, set()
    for window in bpy.context.window_manager.windows:
        name = window.scene.name_full, window.view_layer.name
        v = _views.get(name)
        if v is None or not v.dirty or name in seen:
            continue
        seen.add(name)
        calm = time.perf_counter() - v.stamp
        if v.cost > CHEAP and calm < CALM:
            wait = min(wait or CALM, CALM - calm)
            continue
        moving = _busy() and calm < 2 * CALM            # có addon chạy modal suốt: đứng yên 1 lúc thì cứ coi như đã xong
        try:
            with bpy.context.temp_override(window=window):
                v.refresh(bpy.context, moving)
        except Exception:
            traceback.print_exc()
            v.dirty = False                             # đừng báo lỗi lặp lại mãi, đợi lần đổi sau
            continue
        if moving:
            wait = min(wait or 0.1, 0.1)
    if seen:
        redraw()
    return wait


@persistent
def _on_depsgraph(_scene, depsgraph):
    if any(isinstance(u.id, bpy.types.Mesh) for u in depsgraph.updates):
        _on_change()


@persistent
def _on_change(*_args):
    now = time.perf_counter()
    for v in _views.values():
        v.dirty, v.stamp = True, now


@persistent
def _on_load(*_args):
    _views.clear()


_HANDLERS = (("depsgraph_update_post", _on_depsgraph), ("undo_post", _on_change), ("redo_post", _on_change), ("load_post", _on_load))


# =====================================================================
# TÔ MÀU LÊN UV EDITOR
# =====================================================================
def _draw_uv():
    context = bpy.context
    s = getattr(context.scene, "uvsk_groups", None)
    if s is None or not s.show or context.mode != 'EDIT_MESH' or context.area.ui_type != 'UV' or not context.space_data.overlay.show_overlays:
        return
    v = view(context)
    if not v.skins or v.dirty and v.cost > CHEAP and _busy():       # mesh nặng đang được kéo: màu cũ đứng sai chỗ, tạm giấu
        return
    look = {i.uid: i for i in s.items if i.show and i.uid in v.uids}
    region = context.region
    low, high = (np.array(region.view2d.region_to_view(x, y), float) for x, y in ((0, 0), (region.width, region.height)))
    scale = (region.width, region.height) / np.maximum(high - low, 1e-12)
    flat = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    with gpu.matrix.push_pop():
        gpu.matrix.scale((float(scale[0]), float(scale[1])))
        gpu.matrix.translate((-float(low[0]), -float(low[1])))
        for uid, batch in v.shapes().items():
            if uid in look:
                flat.bind()
                flat.uniform_float("color", (*look[uid].color, s.alpha))
                batch.draw(flat)
    _draw_numbers(context, v, look, low, scale)
    gpu.state.blend_set('NONE')


def spread(labels):
    """Chỗ đặt các nhãn (x, y, nửa rộng, nửa cao, số) sao cho không đè nhau: đụng nhãn cùng số thì bỏ (None), khác số thì đứng sát bên phải."""
    out, placed = [], {}
    cell = max((2 * max(w, h) for _x, _y, w, h, _n in labels), default=1.0)
    for x, y, w, h, number in labels:
        spot = None
        for _ in range(12):
            i, j = int(x // cell), int(y // cell)
            hit = next((p for a in (i - 1, i, i + 1) for b in (j - 1, j, j + 1) for p in placed.get((a, b), ())
                        if abs(p[0] - x) < p[2] + w and abs(p[1] - y) < p[3] + h), None)
            if hit is None:
                spot = x, y
                placed.setdefault((i, j), []).append((x, y, w, h, number))
                break
            if hit[4] == number:
                break
            x = hit[0] + hit[2] + w + 1.0
        out.append(spot)
    return out


def _draw_numbers(context, v, look, low, scale):
    """Số của group trong 1 ô màu ở giữa từng miếng. Miếng nhỏ quá thì bỏ, nhưng group nào cũng có ít nhất 1 số."""
    skins = [k for k in v.skins.values() if len(k.uid)]
    if not skins:
        return
    uid = np.concatenate([k.uid for k in skins])
    at = (np.concatenate([k.mark for k in skins]) - low) * scale
    size = ((np.concatenate([k.high for k in skins]) - np.concatenate([k.low for k in skins])) * scale).max(1)
    ui = context.preferences.system.ui_scale
    region = context.region
    live = np.isin(uid, list(look)) & (at > 0).all(1) & (at < (region.width, region.height)).all(1)
    order = np.nonzero(live)[0]
    order = order[np.argsort(-size[order], kind='stable')]
    _ids, first = np.unique(uid[order], return_index=True)
    big = size[order] > 22 * ui
    big[first] = True
    order = order[big][:LABELS]
    blf.size(0, 12 * ui)
    high = blf.dimensions(0, "0")[1]
    wide = {u: blf.dimensions(0, str(i.number))[0] / 2 + 5 * ui for u, i in look.items()}
    h = high / 2 + 4 * ui
    order = order.tolist()
    spots = spread([(*at[i].tolist(), wide[int(uid[i])], h, look[int(uid[i])].number) for i in order])
    pos, colors, index, texts = [], [], [], []
    for i, spot in zip(order, spots):
        if spot is None:
            continue
        item, (x, y) = look[int(uid[i])], spot
        text, w = str(item.number), wide[int(uid[i])]
        k, cut = len(pos), 3 * ui                       # ô bo góc
        pos += [(x - w + cut, y - h), (x + w - cut, y - h), (x + w, y - h + cut), (x + w, y + h - cut),
                (x + w - cut, y + h), (x - w + cut, y + h), (x - w, y + h - cut), (x - w, y - h + cut)]
        colors += [(*item.color, 1.0)] * 8
        index += [(k, k + j, k + j + 1) for j in range(1, 7)]
        r, g, b = item.color
        texts.append((text, x - w + 5 * ui, y - high / 2, 0.0 if 0.3 * r + 0.59 * g + 0.11 * b > 0.45 else 1.0))
    if not pos:
        return
    shader = gpu.shader.from_builtin('SMOOTH_COLOR')
    batch_for_shader(shader, 'TRIS', {"pos": pos, "color": colors}, indices=index).draw(shader)
    for text, x, y, ink in texts:
        blf.color(0, ink, ink, ink, 1.0)
        blf.position(0, round(x), round(y), 0)
        blf.draw(0, text)


_drawing = None


def start():
    global _drawing
    for name, fn in _HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)
    _drawing = bpy.types.SpaceImageEditor.draw_handler_add(_draw_uv, (), 'WINDOW', 'POST_PIXEL')


def stop():
    global _drawing
    if _drawing:
        bpy.types.SpaceImageEditor.draw_handler_remove(_drawing, 'WINDOW')
        _drawing = None
    if bpy.app.timers.is_registered(_run):
        bpy.app.timers.unregister(_run)
    for name, fn in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if fn in handlers:
            handlers.remove(fn)
    _views.clear()


# =====================================================================
# LỆNH
# =====================================================================
class UVSK_OT_pack_group(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_pack_group"
    bl_label = "Group miếng UV"
    bl_description = "Gom miếng thành group để pack mà không đổi vị trí so với nhau"

    action: EnumProperty(name="Việc", items=(
        ('SET', "Gộp group mới", "Gộp các miếng đang chọn thành 1 group mới (kể cả trên nhiều object). Lưu trong file"),
        ('ADD', "Thêm vào group", "Thêm các miếng đang chọn vào group này. Miếng đang ở group khác thì chuyển sang"),
        ('CLEAR', "Bỏ ra", "Đưa các miếng đang chọn ra khỏi group của nó (free). Các miếng khác trong group giữ nguyên"),
        ('SELECT', "Chọn cả group", "Từ miếng đang chọn, chọn hết các miếng cùng group. Không chọn gì: chọn mọi miếng có group"),
        ('PICK', "Chọn group này", "Chọn các miếng của group này. Giữ Shift: chọn thêm"),
        ('DELETE', "Xóa group", "Xóa group đang chọn trong danh sách: mọi miếng của nó được thả ra, UV giữ nguyên")))
    number: IntProperty(name="Group số", min=0, options={'SKIP_SAVE'}, description="Số của group. 0 = dòng đang chọn trong danh sách")
    extend: BoolProperty(name="Chọn thêm", options={'SKIP_SAVE'})

    @classmethod
    def description(cls, _context, props):
        return cls.bl_rna.properties['action'].enum_items[props.action].description

    def draw(self, _context):
        col = self.layout.column()
        col.use_property_split = True
        if self.action in {'ADD', 'PICK', 'DELETE'}:
            col.prop(self, "number")
        if self.action == 'PICK':
            col.prop(self, "extend")

    def go(self, context, event):
        self.extend = self.extend or event.shift and self.action == 'PICK'
        return self.execute(context)

    def stop(self, text):
        self.report({'WARNING'}, text)
        return {'CANCELLED'}

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        refresh(context)
        uid = 0
        if self.action in {'ADD', 'PICK', 'DELETE'}:
            item = by_number(context, self.number) if self.number else active(context)
            if item is None:
                return self.stop(f"Không có group {self.number}" if self.number else "Chọn 1 group trong danh sách trước")
            uid, self.number = item.uid, item.number
        nothing = core.nothing_selected(shots)
        if nothing and self.action in {'SET', 'ADD', 'CLEAR'}:
            return self.stop("Chưa chọn miếng nào")
        core.pick_shells(shots)
        if self.action in {'SELECT', 'PICK'}:
            return self.select(context, shots, uid, nothing)
        if self.action == 'DELETE':
            return self.delete(context, shots, uid)
        return self.assign(context, shots, uid)

    def assign(self, context, shots, uid):
        """Ghi group cho các miếng đang chọn: SET = group mới, ADD = group uid, CLEAR = không group."""
        if self.action == 'SET':
            uid = random.randrange(1, 2 ** 31 - 1)      # số ngẫu nhiên: gộp object của file khác vào không bị trùng
        old = [core.group_of(d) for d in shots]
        count = sum(int((d.pick & (g != uid)).sum()) for d, g in zip(shots, old))
        self.write(context, shots, [np.where(np.append(d.pick, False)[d.shell], uid, d.group) for d in shots])
        if not count:
            self.report({'INFO'}, f"Các miếng này đã ở sẵn trong group {self.number}" if uid else "Các miếng này không nằm trong group nào")
            return {'CANCELLED'}
        refresh(context)
        if uid:
            s = context.scene.uvsk_groups
            s.index = next((k for k, i in enumerate(s.items) if i.uid == uid), s.index)
            self.number = s.items[s.index].number
        self.report({'INFO'}, f"Đã gộp {count} miếng thành group {self.number}" if self.action == 'SET' else
                    f"Đã thêm {count} miếng vào group {self.number}" if uid else f"Đã bỏ {count} miếng ra khỏi group")
        return {'FINISHED'}

    def write(self, context, shots, groups):
        for d, g in zip(shots, groups):
            if core.write_group(d, g):
                core.update(d, context)

    def delete(self, context, shots, uid):
        self.write(context, shots, [np.where(d.group == uid, 0, d.group) for d in shots])
        refresh(context)
        busy = {d.me.name_full for d in shots}
        left = [me.name for me in bpy.data.meshes if me.name_full not in busy and (core._attr(me, core.GROUP, 'FACE', len(me.polygons), np.intc) == uid).any()]
        text = f"Đã xóa group {self.number}"
        self.report({'INFO'}, text + (f", còn miếng của nó ở mesh chưa mở: {', '.join(left[:3])}" if left else ""))
        return {'FINISHED'}

    def select(self, context, shots, uid, nothing):
        if context.mode != 'EDIT_MESH':
            return self.stop("Chỉ chọn được trong Edit Mode")
        ids = [core.group_of(d) for d in shots]
        want = np.array([uid]) if uid else np.unique(np.concatenate([i[d.pick] for d, i in zip(shots, ids)]))
        want = want[want > 0]
        if not len(want):
            return self.stop("Chưa có group nào" if nothing else "Miếng đang chọn không nằm trong group nào")
        hits = [np.isin(i, want) for i in ids]
        if not any(h.any() for h in hits):
            return self.stop("Các miếng của group này đang bị ẩn")
        core.select_faces(context, shots, [np.append(h, False)[d.shell] for d, h in zip(shots, hits)], 'ADD' if self.extend else 'SET')
        if len(want) == 1:                              # dòng của group đó sáng lên trong danh sách
            s = context.scene.uvsk_groups
            s.index = next((k for k, i in enumerate(s.items) if i.uid == want[0]), s.index)
        self.report({'INFO'}, f"{len(want)} group, {sum(int(h.sum()) for h in hits)} miếng")
        return {'FINISHED'}


class UVSK_OT_group_show(Keyed, bpy.types.Operator):
    bl_idname = "uv.uvsk_group_show"
    bl_label = "Hiện / tắt màu group"
    bl_description = "Hiện / tắt màu và số của mọi group trên UV Editor"
    bl_options = set()

    def execute(self, context):
        s = context.scene.uvsk_groups
        s.show = not s.show
        return {'FINISHED'}


# =====================================================================
# BẢNG
# =====================================================================
class UVSK_UL_groups(bpy.types.UIList):
    bl_idname = "UVSK_UL_groups"

    def draw_item(self, context, layout, _data, item, _icon, _active_data, _active_prop, _index):
        count = seen(context).count.get(item.uid, 0)
        row = layout.row(align=True)
        sub = row.row()
        sub.ui_units_x = 0.8
        sub.prop(item, "color", text="")
        sub = row.row()
        sub.ui_units_x = 1.0 if item.number < 10 else 1.4
        sub.alignment = 'CENTER'
        sub.label(text=str(item.number))
        row.prop(item, "name", text="", emboss=False, placeholder="đặt tên")
        sub = row.row()
        sub.ui_units_x = 1.1
        sub.alignment = 'RIGHT'
        sub.label(text=str(count) if count else "ẩn")
        for action, icon in (('ADD', 'ADD'), ('PICK', 'RESTRICT_SELECT_OFF')):
            op = row.operator("uv.uvsk_pack_group", text="", icon=icon, emboss=False)
            op.action, op.number = action, item.number
        row.prop(item, "show", text="", icon='HIDE_OFF' if item.show else 'HIDE_ON', emboss=False)

    def draw_filter(self, _context, _layout):
        pass

    def filter_items(self, context, data, name):
        items, uids = getattr(data, name), seen(context).uids
        rank = {k: r for r, k in enumerate(sorted(range(len(items)), key=lambda k: (items[k].uid not in uids, items[k].number)))}
        return [self.bitflag_filter_item if i.uid in uids else 0 for i in items], [rank[k] for k in range(len(items))]


def draw(col, context):
    s = context.scene.uvsk_groups
    v = view(context)
    sub = col.column(align=True)
    row = sub.row(align=True)
    row.label(text="Group: đi chung, giữ vị trí")
    if v.uids:
        row.prop(s, "show", text="", icon='HIDE_OFF' if s.show else 'HIDE_ON')
        sub.template_list("UVSK_UL_groups", "", s, "items", s, "index", rows=3, maxrows=8)
    button(sub, "group_set", icon='LINKED')
    if v.uids:
        item = active(context)
        row = sub.row(align=True)
        one = row.row(align=True)
        one.enabled = item is not None
        button(one, "group_add", f"Thêm vào {item.number}" if item else "Thêm vào", 'ADD')
        button(row, "group_clear", icon='REMOVE')
        row = sub.row(align=True)
        button(row, "group_select", icon='RESTRICT_SELECT_OFF')
        one = row.row(align=True)
        one.enabled = item is not None
        button(one, "group_delete", f"Xóa {item.number}" if item else "Xóa", 'X')
        if s.show:
            sub.prop(s, "alpha", slider=True)


classes = (UVSK_PG_group, UVSK_PG_groups, UVSK_OT_pack_group, UVSK_OT_group_show, UVSK_UL_groups)
