"""Trim: nhớ vị trí các dải trim thành mẫu rồi phóng đều miếng UV cho vừa khít mẫu, không méo (gộp từ addon UV Trim Fit)."""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty

from . import core, geom
from .core import EditBase

OLD = "uv_trim_fit_props"                               # nơi addon UV Trim Fit cũ lưu mẫu trong file .blend


class UVSK_PG_trim_item(bpy.types.PropertyGroup):
    name: StringProperty(name="Tên", description="Bấm đúp để đổi tên", default="Trim")
    bounds: FloatVectorProperty(name="Khung (trái, phải, dưới, trên)", size=4, default=(0.0, 1.0, 0.0, 1.0))
    angle: FloatProperty(name="Góc nghiêng", subtype='ANGLE')


class UVSK_PG_trim(bpy.types.PropertyGroup):
    presets: CollectionProperty(type=UVSK_PG_trim_item)
    active: IntProperty(name="Mẫu đang dùng")
    other: EnumProperty(name="Trục còn lại", default='CENTER', items=(
        ('CENTER', "Giữa", "Tâm miếng nằm giữa mẫu"), ('MIN', "Trái / dưới", "Sát mép trái hoặc mép dưới của mẫu"),
        ('MAX', "Phải / trên", "Sát mép phải hoặc mép trên của mẫu"), ('KEEP', "Giữ nguyên", "Không đổi vị trí trên trục còn lại")))
    turn: EnumProperty(name="Xoay", default='QUARTER', items=(
        ('NONE', "Không", "Không xoay"), ('QUARTER', "90°", "Xoay 90° khi miếng và mẫu 1 cái nằm ngang 1 cái dựng dọc"),
        ('FREE', "Theo mẫu", "Xoay tự do cho cùng góc nghiêng với mẫu")))
    whole: BoolProperty(name="Lấy cả miếng", default=True, description="Chọn 1 phần cũng tính cả miếng. Tắt: chỉ tính phần đang chọn")
    each: BoolProperty(name="Từng miếng riêng", default=True, description="Tắt: cả nhóm đang chọn đi như 1 khối")


def groups(context, op, each):
    """Các cụm góc mặt cần xử lý: [[(Shot, góc mặt)]], None nếu chưa chọn gì."""
    s = context.scene.uvsk_trim
    shots = op.shots(context)
    if not shots:
        return None
    if core.nothing_selected(shots) or not core.pick_shells(shots)[0]:
        op.report({'WARNING'}, "Chưa chọn miếng UV nào")
        return None
    parts = []
    for d in shots:
        use = d.cpick if s.whole else d.sel_v
        for k in np.unique(d.cshell[use]).tolist():
            parts.append((d, np.nonzero(use & (d.cshell == k))[0]))
    return shots, [[p] for p in parts] if each else [parts]


def measure(group):
    """(khung thấp, cao theo UV, góc nghiêng của cạnh dài trên map) của 1 cụm."""
    uv = np.concatenate([d.uv[c] for d, c in group])
    d, c = group[0]
    return uv.min(0), uv.max(0), geom.tight_rect(uv * d.scale[d.cshell[c[0]]])[0]


def current(context):
    s = context.scene.uvsk_trim
    return s.presets[s.active] if 0 <= s.active < len(s.presets) else None


class UVSK_OT_trim_save(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_trim_save"
    bl_label = "Lưu mẫu Trim"
    bl_description = "Nhớ vị trí và cỡ của phần UV đang chọn thành 1 mẫu trim"

    replace: BoolProperty(name="Ghi đè mẫu đang dùng", default=False)

    def execute(self, context):
        s = context.scene.uvsk_trim
        got = groups(context, self, False)
        if got is None:
            return {'CANCELLED'}
        lo, hi, angle = measure(got[1][0])
        if (hi - lo).max() < 1e-6:
            self.report({'WARNING'}, "UV đang chọn không có diện tích")
            return {'CANCELLED'}
        item = current(context) if self.replace else None
        if item is None:
            item = s.presets.add()
            used = {p.name for p in s.presets}
            item.name = next(n for n in (f"Trim {i:02d}" for i in range(1, 1000)) if n not in used)
            s.active = len(s.presets) - 1
        item.bounds, item.angle = (lo[0], hi[0], lo[1], hi[1]), angle
        self.report({'INFO'}, f"Đã lưu mẫu '{item.name}'")
        return {'FINISHED'}


class UVSK_OT_trim_edit(bpy.types.Operator):
    bl_idname = "uv.uvsk_trim_edit"
    bl_label = "Sửa danh sách mẫu Trim"
    bl_description = "Xóa hoặc đổi thứ tự mẫu đang dùng"
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(items=(('REMOVE', "Xóa", "Xóa mẫu đang dùng"), ('UP', "Lên", "Đẩy mẫu lên"), ('DOWN', "Xuống", "Đẩy mẫu xuống")))

    @classmethod
    def poll(cls, context):
        return current(context) is not None

    def execute(self, context):
        s = context.scene.uvsk_trim
        if self.action == 'REMOVE':
            s.presets.remove(s.active)
            s.active = max(0, min(s.active, len(s.presets) - 1))
            return {'FINISHED'}
        to = s.active + (1 if self.action == 'DOWN' else -1)
        if not 0 <= to < len(s.presets):
            return {'CANCELLED'}
        s.presets.move(s.active, to)
        s.active = to
        return {'FINISHED'}


class UVSK_OT_trim_fit(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_trim_fit"
    bl_label = "Fit vào mẫu Trim"
    bl_description = "Phóng đều miếng đang chọn cho vừa khít mẫu trim đang dùng, không làm méo"

    axis: EnumProperty(name="Khớp theo", items=(('V', "Chiều cao", "Cao bằng mẫu"), ('U', "Chiều rộng", "Rộng bằng mẫu")))

    def execute(self, context):
        s = context.scene.uvsk_trim
        item = current(context)
        if item is None:
            self.report({'WARNING'}, "Chưa có mẫu trim nào: chọn UV rồi bấm Lưu mẫu")
            return {'CANCELLED'}
        got = groups(context, self, s.each)
        if got is None:
            return {'CANCELLED'}
        shots, jobs = got
        b = np.array(item.bounds)
        goal_lo, goal_hi = b[0::2], b[1::2]
        k = 'UV'.index(self.axis)
        done = 0
        for group in jobs:
            lo, hi, angle = measure(group)
            first, c0 = group[0]
            scale = first.scale[first.cshell[c0[0]]]
            size, goal = (hi - lo) * scale, (goal_hi - goal_lo) * scale
            turn = 0.0
            if s.turn == 'QUARTER' and (size[0] >= size[1]) != (goal[0] >= goal[1]):
                turn = math.pi / 2
            elif s.turn == 'FREE':
                turn = (item.angle - angle + math.pi / 2) % math.pi - math.pi / 2
            mid = (lo + hi) * 0.5 * scale
            moved = [geom.spin(d.uv[c] * scale, turn, mid) for d, c in group]
            p = np.concatenate(moved)
            lo, hi = p.min(0), p.max(0)
            if hi[k] - lo[k] < 1e-9:
                continue
            f = goal[k] / (hi[k] - lo[k])
            mid = (lo + hi) * 0.5
            lo, hi = mid + (lo - mid) * f, mid + (hi - mid) * f
            a, z = goal_lo * scale, goal_hi * scale
            shift = {'CENTER': (a + z - lo - hi) * 0.5, 'MIN': a - lo, 'MAX': z - hi, 'KEEP': np.zeros(2)}[s.other]
            shift[k] = (a + z - lo - hi)[k] * 0.5
            for (d, c), q in zip(group, moved):
                d.uv[c] = (mid + (q - mid) * f + shift) / scale
            done += 1
        if not done:
            self.report({'WARNING'}, "UV đang chọn không có chiều cao / rộng để khớp")
            return {'CANCELLED'}
        return self.finish(context, shots, f"Đã fit {done} miếng vào mẫu '{item.name}'")


def old_presets(scene):
    """Mẫu của addon UV Trim Fit cũ còn nằm trong file: [(tên, khung, góc)]."""
    group = getattr(scene, OLD, None)
    if group is not None:
        return [(p.name, tuple(p.bounds), p.angle) for p in group.presets]
    for store in (scene, getattr(scene, "bl_system_properties_get", lambda: None)()):
        try:
            raw = store.get(OLD) if store is not None else None
        except (AttributeError, TypeError):
            raw = None
        if raw is not None and raw.get("presets"):
            return [(p.get("name", "Trim"), tuple(p.get("bounds", (0, 1, 0, 1))), float(p.get("angle", 0.0))) for p in raw["presets"]]
    return []


class UVSK_OT_trim_import(bpy.types.Operator):
    bl_idname = "uv.uvsk_trim_import"
    bl_label = "Lấy mẫu từ UV Trim Fit cũ"
    bl_description = "Chép các mẫu trim đã lưu trong file này bằng addon UV Trim Fit"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(old_presets(context.scene))

    def execute(self, context):
        s = context.scene.uvsk_trim
        have = {p.name for p in s.presets}
        count = 0
        for name, bounds, angle in old_presets(context.scene):
            if name in have:
                continue
            item = s.presets.add()
            item.name, item.bounds, item.angle = name, bounds, angle
            count += 1
        self.report({'INFO'}, f"Đã lấy {count} mẫu")
        return {'FINISHED'} if count else {'CANCELLED'}


class UVSK_UL_trim(bpy.types.UIList):
    bl_idname = "UVSK_UL_trim"

    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active_prop, _index):
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon='SELECT_SET')
        sub = row.row()
        sub.alignment = 'RIGHT'
        sub.active = False
        b = item.bounds
        sub.label(text=f"{b[1] - b[0]:.2f} x {b[3] - b[2]:.2f}")


def draw(layout, context):
    s = context.scene.uvsk_trim
    row = layout.row()
    row.template_list("UVSK_UL_trim", "", s, "presets", s, "active", rows=4)
    col = row.column(align=True)
    col.operator("uv.uvsk_trim_save", text="", icon='ADD').replace = False
    col.operator("uv.uvsk_trim_edit", text="", icon='REMOVE').action = 'REMOVE'
    col.separator()
    col.operator("uv.uvsk_trim_edit", text="", icon='TRIA_UP').action = 'UP'
    col.operator("uv.uvsk_trim_edit", text="", icon='TRIA_DOWN').action = 'DOWN'
    col = layout.column(align=True)
    if not s.presets:
        col.label(text="Chọn UV trên dải trim rồi bấm +", icon='INFO')
        if old_presets(context.scene):
            col.operator("uv.uvsk_trim_import", icon='IMPORT')
    else:
        col.operator("uv.uvsk_trim_save", text="Ghi đè mẫu đang dùng", icon='EYEDROPPER').replace = True
    col = layout.column(align=True)
    row = col.row(align=True)
    row.scale_y = 1.3
    row.enabled = bool(s.presets)
    row.operator("uv.uvsk_trim_fit", text="Khớp cao").axis = 'V'
    row.operator("uv.uvsk_trim_fit", text="Khớp rộng").axis = 'U'
    col = layout.column(align=True)
    col.prop(s, "other", text="")
    col.row(align=True).prop(s, "turn", expand=True)
    row = col.row(align=True)
    row.prop(s, "whole", toggle=True)
    row.prop(s, "each", toggle=True)


classes = (UVSK_PG_trim_item, UVSK_PG_trim, UVSK_UL_trim, UVSK_OT_trim_save, UVSK_OT_trim_edit, UVSK_OT_trim_fit, UVSK_OT_trim_import)
