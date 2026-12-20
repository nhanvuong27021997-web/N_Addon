"""Pack UV: chèn miếng đang chọn vào chỗ còn trống hoặc xếp đầy 1 vùng, kèm khung giới hạn (group: xem groups.py).

Miếng chỉ được dời, xoay và (khi user muốn) phóng đều chung 1 hệ số: hình, tỉ lệ giữa các miếng và UV bên trong miếng không đổi.
Miếng không chọn, mặt đang ẩn và miếng có ghim đứng yên, được coi là vật cản.
"""

import math

import blf
import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatVectorProperty, IntProperty, IntVectorProperty
from gpu_extras.batch import batch_for_shader

from . import core, geom, groups, overlap, packing
from .actions import button
from .core import Base

AREAS = (
    ('TILE', "Ô 0-1", "Cả ô UV"),
    ('BOX', "Khung đã vẽ", "Chỉ xếp trong khung chữ nhật vẽ trên UV Editor"),
)
TURNS = (
    ('NONE', "Không", "Giữ nguyên hướng của miếng"),
    ('QUARTER', "90°", "Xoay từng nấc 90°"),
    ('FREE', "Tự do", "Dựng thẳng miếng đang nghiêng rồi mới xoay từng nấc 90°"),
)
CELLS = 1024                                            # số ô trên cạnh dài của vùng pack


class UVSK_PG_pack(bpy.types.PropertyGroup):
    padding: IntProperty(name="Đệm", default=8, min=0, soft_max=64, subtype='PIXEL',
                         description="Khoảng cách tối thiểu giữa 2 miếng, tính bằng pixel của cỡ map ở đầu bảng. Cách mép vùng pack thì bằng nửa số này")
    area: EnumProperty(name="Vùng", items=AREAS, default='TILE')
    box: FloatVectorProperty(name="Khung", size=4, description="Trái, dưới, phải, trên")
    turn: EnumProperty(name="Xoay", items=TURNS, default='QUARTER')
    stack: BoolProperty(name="Giữ miếng đang chồng", default=True,
                        description="Các miếng đang chồng lên nhau đi chung 1 khối, pack xong vẫn chồng y như cũ. Tắt: tách ra xếp riêng từng miếng")
    group: BoolProperty(name="Giữ group", default=True,
                        description="Miếng cùng group đi chung 1 khối, vị trí so với nhau không đổi")
    avoid: BoolProperty(name="Né miếng không chọn", default=True,
                        description="Miếng không chọn, mặt đang ẩn và miếng có ghim đứng yên, không miếng nào xếp đè lên. Tắt: coi như không có")
    shrink: BoolProperty(name="Thiếu chỗ thì thu nhỏ", default=False,
                         description="Khi chèn mà không đủ chỗ: thu nhỏ đều mọi miếng đang chọn cho vừa. Tắt: miếng nào hết chỗ thì báo lại")
    fine: BoolProperty(name="Xếp kỹ", default=False, description="Thử nhiều cách xếp hơn với ô nhỏ hơn: khít hơn một chút, lâu hơn vài lần")


def box_of(context):
    """Khung đã vẽ (trái, dưới, phải, trên) theo UV, None nếu chưa có."""
    b = np.array(context.scene.uvsk_pack.box, float)
    return b if b[2] - b[0] > 1e-6 and b[3] - b[1] > 1e-6 else None


def map_now(context):
    """Cỡ map của material đang active."""
    ob = context.active_object
    if ob is None or ob.type != 'MESH':
        return np.array(core.DEFAULT_MAP, float)
    sizes = core.map_sizes(context, ob)
    return np.array(sizes[min(ob.active_material_index, len(sizes) - 1)], float)


def box_text(context, box):
    w, h = (box[2:] - box[:2]) * map_now(context)
    return f"{w:.0f} x {h:.0f} px"


# =====================================================================
# GOM MIẾNG THÀNH KHỐI
# =====================================================================
class Load:
    """Các miếng cần xếp, gom thành khối, và vật cản. Tọa độ tính bằng pixel."""

    def __init__(self, shots, stack, group, skip_pinned):
        self.shots = shots
        self.off = off = np.cumsum([0] + [d.ns for d in shots])
        total = int(off[-1])
        picked = np.concatenate([d.pick for d in shots])
        self.asked = int(picked.sum())
        ids = np.concatenate([core.group_of(d) for d in shots])
        a = b = np.empty(0, np.int64)
        if group and ids.any():
            picked |= (ids > 0) & np.isin(ids, ids[picked & (ids > 0)])         # chọn 1 miếng thì cả group đi theo
            for d, o in zip(shots, off):
                d.pick = picked[o:o + d.ns]
            order = np.argsort(ids, kind='stable')
            same = (ids[order][1:] == ids[order][:-1]) & (ids[order][1:] > 0)
            a, b = order[1:][same], order[:-1][same]
        if stack:
            x, y, _off, _total = overlap.shell_overlaps(shots, [d.pick for d in shots])
            a, b = np.concatenate((a, x)), np.concatenate((b, y))
        m = picked[a] & picked[b]
        lab = core.labels(total, a[m], b[m])
        self.pinned = 0
        if skip_pinned:
            stay = np.zeros(total, bool)
            for d, o in zip(shots, off):
                stay[d.cshell[d.pin & (d.cshell >= 0)] + o] = True
            stay = np.bincount(lab, stay & picked, total)[lab] > 0              # 1 miếng có ghim thì cả khối đứng yên
            self.pinned = int((picked & stay).sum())
            picked &= ~stay
        self.picked = picked
        self.count = int(picked.sum())
        self.unit = np.full(total, -1)
        if not self.count:
            return
        self.unit[picked], self.units = core.compact(lab[picked])
        maps = np.concatenate([d.map[:d.ns] for d in shots])[picked]
        self.map = maps[maps.prod(1).argmin()]          # nhiều cỡ map: tính theo map nhỏ nhất để đệm không bao giờ thiếu
        tris = np.concatenate([d.uv[d.tri] for d in shots]) * self.map
        owner = np.concatenate([np.append(self.unit[o:o + d.ns], -1)[d.shell[d.tface]] for d, o in zip(shots, off)])
        move = owner >= 0
        self.fixed, self.tris, self.owner = tris[~move], tris[move], owner[move]
        self.lo, self.hi = core.bounds_by(np.repeat(self.owner, 3), self.tris.reshape(-1, 2), self.units)

    def tilt(self):
        """Góc phải xoay để từng khối đứng thẳng."""
        order = np.argsort(self.owner, kind='stable')
        cut = np.searchsorted(self.owner[order], np.arange(self.units + 1))
        pts = self.tris[order]
        out = np.array([-geom.tight_rect(pts[cut[u]:cut[u + 1]].reshape(-1, 2))[0] for u in range(self.units)])
        out = (out + math.pi / 4) % (math.pi / 2) - math.pi / 4
        return np.where(np.abs(out) < 1e-4, 0.0, out)[:, None]

    def apply(self, places):
        """Dời UV theo kết quả: [Place theo pixel, hoặc None = đứng yên]."""
        live = np.array([p is not None for p in places])
        scale = np.array([p.scale if p else 1.0 for p in places])
        angle = np.array([p.angle if p else 0.0 for p in places])
        shift = np.array([p.off if p else (0.0, 0.0) for p in places])
        for d, o in zip(self.shots, self.off):
            u = np.append(self.unit[o:o + d.ns], -1)[d.cshell]
            c = np.nonzero((u >= 0) & live[u])[0]
            u = u[c]
            turned = (angle[u] != 0) | (scale[u] != 1)
            p = geom.spin(d.uv[c] * self.map * scale[u][:, None], angle[u], np.zeros(2)) + shift[u]
            d.uv[c] = np.where(turned[:, None], p / self.map, d.uv[c] + shift[u] / self.map)

    def faces(self, units):
        """Mask mặt của các khối này, từng object."""
        hit = np.append(units, False)
        return [np.append(hit[self.unit[o:o + d.ns]], False)[d.shell] for d, o in zip(self.shots, self.off)]


class UVSK_OT_pack(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_pack"
    bl_label = "Pack UV"
    bl_description = "Xếp các miếng đang chọn theo hình thật, không chồng lên nhau"
    store = "uvsk_pack"
    panel = {k: k for k in ("padding", "area", "turn", "stack", "group", "avoid", "shrink", "fine")}

    size: EnumProperty(name="Cỡ", default='KEEP', items=(
        ('KEEP', "Chèn vào chỗ trống", "Giữ nguyên cỡ, tìm chỗ còn trống để đặt vào"),
        ('FILL', "Pack đầy vùng", "Phóng đều mọi miếng chung 1 hệ số cho đầy vùng pack")))
    padding: IntProperty(name="Đệm", default=8, min=0, soft_max=64, subtype='PIXEL')
    area: EnumProperty(name="Vùng", items=AREAS, default='TILE')
    tile: IntVectorProperty(name="Ô (U, V)", size=2, default=(0, 0))
    turn: EnumProperty(name="Xoay", items=TURNS, default='QUARTER')
    stack: BoolProperty(name="Giữ miếng đang chồng", default=True)
    group: BoolProperty(name="Giữ group", default=True)
    avoid: BoolProperty(name="Né miếng không chọn", default=True)
    shrink: BoolProperty(name="Thiếu chỗ thì thu nhỏ", default=False)
    skip_pinned: BoolProperty(name="Miếng có ghim đứng yên", default=True)
    fine: BoolProperty(name="Xếp kỹ", default=False)

    @classmethod
    def description(cls, _context, props):
        if props.size == 'KEEP':
            return ("Giữ nguyên cỡ miếng đang chọn, tìm chỗ còn trống giữa các miếng đã xếp (kể cả trong lỗ và khe lõm) để đặt vào. "
                    "Các miếng khác đứng yên")
        return ("Xếp các miếng đang chọn rồi phóng đều chung 1 hệ số cho đầy vùng pack. Không chọn gì thì lấy tất cả. "
                "Đang chọn vài miếng thì các miếng khác đứng yên")

    def draw(self, _context):
        col = self.layout.column()
        col.use_property_split = True
        for name in ("size", "padding", "area", "tile", "turn", "stack", "group", "avoid", "shrink", "skip_pinned", "fine"):
            if (name != "tile" or self.area == 'TILE') and (name != "shrink" or self.size == 'KEEP'):
                col.prop(self, name)

    def execute(self, context):
        box = box_of(context) if self.area == 'BOX' else np.array((*self.tile, self.tile[0] + 1, self.tile[1] + 1), float)
        if box is None:
            self.report({'WARNING'}, "Chưa có khung: bấm Vẽ khung rồi kéo trên UV Editor, hoặc đổi vùng về Ô 0-1")
            return {'CANCELLED'}
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        if self.size == 'KEEP' and core.nothing_selected(shots):
            self.report({'WARNING'}, "Chọn các miếng cần chèn trước (muốn xếp lại tất cả thì bấm Pack đầy vùng)")
            return {'CANCELLED'}
        core.pick_shells(shots)
        load = Load(shots, self.stack, self.group, self.skip_pinned)
        if not load.count:
            self.report({'WARNING'}, f"{load.pinned} miếng đang chọn đều có ghim nên đứng yên" if load.pinned else "Chưa chọn miếng nào")
            return {'CANCELLED'}

        org, end = box[:2] * load.map + self.padding * 0.5, box[2:] * load.map - self.padding * 0.5
        places = self.solve(load, org, end) if (end - org).min() > 0 else None
        if not places or not any(places):
            hint = ", hoặc tắt 'Né miếng không chọn'" if self.avoid and len(load.fixed) else ""
            self.report({'WARNING'}, "Không có chỗ trống nào vừa các miếng này: giảm Đệm, đổi vùng pack, bật 'Thiếu chỗ thì thu nhỏ'" + hint
                        if self.size == 'KEEP' else "Vùng pack không còn chỗ trống" + hint)
            return {'CANCELLED'}
        scale = next(p for p in places if p).scale
        left = np.array([p is None for p in places])
        pushed = self.push_out(load, left, org, end, places) if left.any() else 0
        load.apply(places)
        return self.tell(context, load, left, pushed, scale)

    def solve(self, load, org, end):
        turns = load.tilt() if self.turn == 'FREE' else np.zeros((load.units, 1))
        job = packing.Packer(load.tris, load.owner, load.units, end - org, load.fixed - org if self.avoid else load.fixed[:0],
                             float(self.padding), turns, 1 if self.turn == 'NONE' else 4)
        cells = CELLS * 2 if self.fine else CELLS
        if self.size == 'KEEP':
            places = job.keep_size(cells, self.fine)
            if self.shrink and not all(places):
                places = job.fill(cells, 256, self.fine, 1.0) or places
        else:
            places = job.fill(cells, 256, self.fine)
        for p in places or ():
            if p:
                p.off = p.off + org
        return places

    def push_out(self, load, left, org, end, places):
        """Miếng hết chỗ mà đang nằm trong vùng pack thì dời nguyên ô sang phải, không để miếng vừa xếp đè lên. Trả về số ô đã dời."""
        pad = self.padding
        inside = left & ((load.lo < end + pad) & (load.hi > org - pad)).all(1)
        if not inside.any():
            return 0
        lo, hi = load.lo[inside].min(0), load.hi[inside].max(0)
        rest = left & ~inside
        wlo, whi = np.concatenate((load.fixed.min(1), load.lo[rest])), np.concatenate((load.fixed.max(1), load.hi[rest]))
        tile = load.map[0]
        first = max(1, math.ceil(math.ceil(end[0] / tile - 1e-6) - lo[0] / tile - 1e-6))
        for k in range(first, first + 64):              # ô đầu tiên không đụng miếng nào đang đứng ngoài đó
            a, b = lo + (k * tile - pad, -pad), hi + (k * tile + pad, pad)
            if not ((wlo < b) & (whi > a)).all(1).any():
                break
        for u in np.nonzero(inside)[0].tolist():
            places[u] = packing.Place(1.0, 0.0, np.array((k * tile, 0.0)))
        return k

    def tell(self, context, load, left, pushed, scale):
        lost = int(left[load.unit[load.picked]].sum())
        text = f"Đã {'chèn' if self.size == 'KEEP' else 'pack'} {load.count - lost} miếng"
        if load.units < load.count:
            text += f" ({load.units - int(left.sum())} khối)"
        if abs(scale - 1.0) > 1e-6:
            text += f", cỡ x{scale:.3f}"
        extra = load.count + load.pinned - load.asked
        if extra > 0:
            text += f", kéo theo {extra} miếng cùng group"
        if load.pinned:
            text += f", {load.pinned} miếng có ghim đứng yên"
        if lost:
            text += f". {lost} miếng hết chỗ" + (f", đã dời sang phải {pushed} ô" if pushed else " nên để yên")
        done = self.finish(context, load.shots, text)
        if lost:
            if context.mode == 'EDIT_MESH':             # vùng chọn còn lại đúng các miếng chưa xếp được
                core.select_faces(context, load.shots, load.faces(left))
            self.report({'WARNING'}, text)
        return done


# =====================================================================
# KHUNG GIỚI HẠN
# =====================================================================
REACH = 9                                               # bấm cách cạnh khung dưới chừng này pixel màn hình là nắm cạnh đó


class UVSK_OT_pack_box(bpy.types.Operator):
    bl_idname = "uv.uvsk_pack_box"
    bl_label = "Khung giới hạn pack"
    bl_description = "Khung chữ nhật giới hạn vùng pack"
    bl_options = {'BLOCKING'}                           # khung là cài đặt: Ctrl+Z trong Edit Mode chỉ trả lại mesh, không trả được nó

    action: EnumProperty(name="Việc", items=(
        ('DRAW', "Vẽ / sửa khung", "Kéo chuột trên UV Editor để vẽ khung. Đã có khung: kéo cạnh hoặc góc để đổi cỡ, kéo bên trong để dời, "
                                   "kéo bên ngoài để vẽ khung mới"),
        ('CLEAR', "Xóa khung", "Xóa khung, vùng pack trở về ô 0-1")))
    only_uv: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, _context, props):
        return cls.bl_rna.properties['action'].enum_items[props.action].description

    @classmethod
    def poll(cls, context):
        return context.mode in {'EDIT_MESH', 'OBJECT'}

    def execute(self, context):
        s = context.scene.uvsk_pack
        if self.action == 'CLEAR':
            s.box, s.area = (0.0, 0.0, 0.0, 0.0), 'TILE'
            _redraw(context)
        return {'FINISHED'}

    def invoke(self, context, _event):
        if self.only_uv and not core.in_uv_editor(context):
            return {'PASS_THROUGH'}
        if self.action == 'CLEAR':
            return self.execute(context)
        if not core.in_uv_editor(context):
            self.report({'WARNING'}, "Khung chỉ vẽ được trong UV Editor")
            return {'CANCELLED'}
        s = context.scene.uvsk_pack
        self.region = next(r for r in context.area.regions if r.type == 'WINDOW')
        self.size = map_now(context)
        self.old, self.area = tuple(s.box), s.area
        self.grab = None
        s.area = 'BOX'
        context.window.cursor_modal_set('CROSSHAIR')
        context.window_manager.modal_handler_add(self)
        context.area.header_text_set("Khung pack: kéo để vẽ  ·  kéo cạnh / góc để đổi cỡ  ·  kéo bên trong để dời  ·  Ctrl: bắt lưới 1/16  ·  Esc: hủy")
        _redraw(context)
        return {'RUNNING_MODAL'}

    def _uv(self, x, y):
        return np.array(self.region.view2d.region_to_view(x, y), float)

    def _part(self, at):
        """Chuột đang ở phần nào của khung: 2 số theo U và V, -1 = cạnh thấp, 1 = cạnh cao, 0 = thân. None = ngoài khung."""
        box = box_of(bpy.context)
        if box is None:
            return None
        near = self._uv(REACH, REACH) - self._uv(0, 0)
        if (at < box[:2] - near).any() or (at > box[2:] + near).any():
            return None
        near = np.minimum(near, (box[2:] - box[:2]) / 3)                        # khung nhỏ xíu trên màn hình vẫn nắm được thân
        return np.where(at > box[2:] - near, 1, np.where(at < box[:2] + near, -1, 0))

    def _snap(self, at, event):
        """Làm tròn về pixel của map, giữ Ctrl: về lưới 1/16 ô."""
        step = np.full(2, 1 / 16) if event.ctrl else 1.0 / self.size
        return np.round(at / step) * step

    def _set(self, context, box):
        context.scene.uvsk_pack.box = (*np.minimum(box[:2], box[2:]), *np.maximum(box[:2], box[2:]))
        _redraw(context)

    def _end(self, context, keep):
        s = context.scene.uvsk_pack
        if not keep:
            s.box, s.area = self.old, self.area
        context.window.cursor_modal_restore()
        context.area.header_text_set(None)
        _redraw(context)
        return {'FINISHED'} if keep else {'CANCELLED'}

    def modal(self, context, event):
        x, y = event.mouse_x - self.region.x, event.mouse_y - self.region.y
        at = self._uv(x, y)
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            return self._end(context, False)
        if self.grab is None:
            return self._wait(context, event, at, 0 <= x < self.region.width and 0 <= y < self.region.height)
        if event.type == 'MOUSEMOVE':
            box, move = self.base.copy(), at - self.start
            if self.grab.any():
                low, high = self._snap(box[:2] + move, event), self._snap(box[2:] + move, event)
                box = np.append(np.where(self.grab < 0, low, box[:2]), np.where(self.grab > 0, high, box[2:]))
            else:                                       # dời cả khung, cỡ không đổi
                box = np.tile(self._snap(box[:2] + move, event), 2) + np.append(np.zeros(2), box[2:] - box[:2])
            self._set(context, box)
        elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if box_of(context) is not None:
                return self._end(context, True)
            self.grab = None                            # bấm mà không kéo: chờ kéo lại
            self._set(context, np.array(self.old))
        return {'RUNNING_MODAL'}

    def _wait(self, context, event, at, inside):
        """Chưa nắm gì: đổi hình con trỏ, chờ bấm. Zoom / dời khung nhìn vẫn chạy."""
        if event.type == 'MOUSEMOVE':
            part = self._part(at) if inside else None
            context.window.cursor_modal_set('DEFAULT' if not inside else 'CROSSHAIR' if part is None else 'SCROLL_XY' if part.all() or not part.any()
                                            else 'MOVE_X' if part[0] else 'MOVE_Y')
        elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            if not inside:                              # bấm sang chỗ khác: thôi không vẽ nữa
                self._end(context, False)
                return {'CANCELLED', 'PASS_THROUGH'}
            self.grab, self.base, self.start = self._part(at), box_of(context), at
            if self.grab is None:
                self.grab, self.base = np.array((1, 1)), np.tile(self._snap(at, event), 2)
            return {'RUNNING_MODAL'}
        elif event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            return self._end(context, box_of(context) is not None)
        return {'PASS_THROUGH'}

    def cancel(self, context):
        self._end(context, False)


def _redraw(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'IMAGE_EDITOR':
                area.tag_redraw()


def _draw_box():
    """Vẽ khung lên UV Editor khi vùng pack đang là khung."""
    context = bpy.context
    s = getattr(context.scene, "uvsk_pack", None)
    if s is None or s.area != 'BOX' or context.area.ui_type != 'UV' or context.mode not in {'EDIT_MESH', 'OBJECT'}:
        return
    box = box_of(context)
    if box is None:
        return
    view, scale = context.region.view2d, context.preferences.system.ui_scale
    x0, y0 = view.view_to_region(box[0], box[1], clip=False)
    x1, y1 = view.view_to_region(box[2], box[3], clip=False)
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    gpu.state.blend_set('ALPHA')
    flat = gpu.shader.from_builtin('UNIFORM_COLOR')
    flat.uniform_float("color", (1.0, 0.6, 0.1, 0.06))
    batch_for_shader(flat, 'TRIS', {"pos": corners}, indices=((0, 1, 2), (0, 2, 3))).draw(flat)
    line = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    line.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    line.uniform_float("lineWidth", 2.0 * scale)
    line.uniform_float("color", (1.0, 0.6, 0.1, 1.0))
    batch_for_shader(line, 'LINE_STRIP', {"pos": [(*c, 0.0) for c in (*corners, corners[0])]}).draw(line)
    gpu.state.blend_set('NONE')
    blf.size(0, 11 * scale)
    blf.color(0, 1.0, 0.7, 0.25, 1.0)
    blf.position(0, x0 + 4 * scale, y1 + 5 * scale, 0)
    blf.draw(0, "Khung pack  " + box_text(context, box))


_drawing = None


def start():
    global _drawing
    _drawing = bpy.types.SpaceImageEditor.draw_handler_add(_draw_box, (), 'WINDOW', 'POST_PIXEL')


def stop():
    global _drawing
    if _drawing:
        bpy.types.SpaceImageEditor.draw_handler_remove(_drawing, 'WINDOW')
        _drawing = None


# =====================================================================
# BẢNG
# =====================================================================
def draw(col, context):
    s = context.scene.uvsk_pack
    sub = col.column(align=True)
    sub.scale_y = 1.2
    button(sub, "pack_insert", icon='SNAP_ON')
    button(sub, "pack_fill", icon='FULLSCREEN_ENTER')

    sub = col.column(align=True)
    sub.prop(s, "padding")
    sub.row(align=True).prop(s, "area", expand=True)
    if s.area == 'BOX':
        box = box_of(context)
        row = sub.row(align=True)
        one = row.row(align=True)
        one.enabled = core.in_uv_editor(context)
        button(one, "pack_box", "Vẽ khung" if box is None else "Sửa: " + box_text(context, box), 'GREASEPENCIL')
        if box is not None:
            button(row, "pack_box_off", "", 'X')

    sub = col.column(align=True)
    sub.label(text="Cho xoay miếng")
    sub.row(align=True).prop(s, "turn", expand=True)
    for name in ("stack", "group", "avoid", "shrink", "fine"):
        sub.prop(s, name)

    groups.draw(col, context)


classes = (UVSK_PG_pack, UVSK_OT_pack, UVSK_OT_pack_box)
