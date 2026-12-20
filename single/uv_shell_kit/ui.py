"""Cài đặt, bảng, menu."""

import math

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import channel, core, keep_split, keys, ops_select, ops_transform, overlap_bake, pack, texel, trim
from .actions import ACTIONS, button


def _keep_density(self, _context):
    """Đổi đơn vị thì đổi luôn con số, TD thật không đổi."""
    if self.td_unit != self.td_unit_old:
        self.td *= texel.METERS[self.td_unit] / texel.METERS[self.td_unit_old]
        self.td_unit_old = self.td_unit
        self.td_info = self.td_cover = ""


def _mark_unit(self, _context):
    """Ghi rõ đơn vị vào file cùng với con số."""
    if not self.is_property_set("td_unit_old"):
        self.td_unit_old = self.td_unit


@bpy.app.handlers.persistent
def fix_old_units(*_args):
    """File lưu từ v1.2.0 trở về trước: có số TD mà không ghi đơn vị nghĩa là px/cm (mặc định hồi đó)."""
    for scene in getattr(bpy.data, "scenes", ()):
        s = scene.uvsk
        if s.is_property_set("td") and not s.is_property_set("td_unit_old"):
            s.td_unit_old = s.td_unit
            if not s.is_property_set("td_unit"):
                s.td *= 100.0


class UVSK_PG_settings(bpy.types.PropertyGroup):
    map_mode: EnumProperty(name="Cỡ map", default='AUTO', items=(
        ('AUTO', "Tự động", "Lấy cỡ ảnh đang mở trong UV Editor, hoặc ảnh trong material. Không có ảnh: coi như vuông 2048",
         'IMAGE_DATA', 0),
        ('CUSTOM', "Nhập tay", "Tự nhập cỡ map", 'GREASEPENCIL', 1)))
    map_w: IntProperty(name="Rộng", default=2048, min=1, soft_max=16384, subtype='PIXEL')
    map_h: IntProperty(name="Cao", default=2048, min=1, soft_max=16384, subtype='PIXEL')

    pivot: EnumProperty(name="Tâm xoay / lật / phóng", items=ops_transform.PIVOTS, default='SHELL')
    angle: FloatProperty(name="Góc", subtype='ANGLE', default=math.pi / 2, min=0.0, max=math.pi)
    step: FloatProperty(name="Bước", default=1.0, min=0.0, soft_max=10.0, precision=3, description="1 = đúng 1 ô UV")
    align_to: EnumProperty(name="Căn theo", items=ops_transform.TARGETS, default='SELECTION')
    align_group: BoolProperty(name="Đi cả nhóm", description="Dời tất cả như 1 khối, không đổi vị trí so với nhau")

    offset: FloatProperty(name="Offset", default=4.0, min=0.0, soft_max=256.0, step=50, precision=1, subtype='PIXEL',
                          description="Mỗi lần bấm Co / Dãn thì viền dời bao nhiêu pixel của map")

    td: FloatProperty(name="TD đích", default=1024.0, min=1e-6, soft_max=1e5, precision=2, update=_mark_unit,
                      description="Texel density dùng cho Đặt, Normalize theo TD đích và Chọn miếng lệch TD")
    td_unit: EnumProperty(name="Đơn vị", items=texel.UNITS, default='M', update=_keep_density)
    td_unit_old: EnumProperty(items=texel.UNITS, default='M', options={'HIDDEN'})
    td_each: BoolProperty(name="Từng miếng", default=True, description="Tắt: cả nhóm phóng chung 1 hệ số, giữ tỉ lệ giữa các miếng")
    td_info: StringProperty(options={'SKIP_SAVE'})
    td_cover: StringProperty(options={'SKIP_SAVE'})

    how: EnumProperty(name="Cách chọn", items=ops_select.HOW, default='SET')

    stack_flipped: BoolProperty(name="Nhận cả miếng lật", default=True, description="Miếng soi gương cũng chồng lên miếng thường và ngược lại")
    stack_same_size: BoolProperty(name="Chỉ miếng cùng cỡ 3D", default=True, description="Cỡ thật ngoài 3D lệch không quá 5%. Tắt: miếng to / nhỏ hơn cũng nhận")
    stack_shape: FloatProperty(name="Lệch hình tối đa", default=0.05, min=0.0, max=1.0, subtype='FACTOR',
                               description="Chiều dài cạnh 3D được lệch tối đa bao nhiêu so với miếng mẫu")

    # số cuối nằm trong file .blend đã lưu: không đánh lại (1, 2 là 2 tab cũ đã gộp vào EDIT)
    tab: EnumProperty(name="Nhóm công cụ", default='EDIT', items=(
        ('EDIT', "Sửa UV", "Tách, dời, xoay, căn, trải, nắn, offset", 'EMPTY_ARROWS', 0),
        ('PACK', "Pack", "Chèn miếng vào chỗ trống, pack đầy, khung giới hạn, group", 'PACKAGE', 9),
        ('STACK', "Copy / Chồng", "Copy / Dán và chồng miếng UV, nhận cả miếng lật", 'DUPLICATE', 3),
        ('TD', "Texel Density", "Đo, đặt, đồng đều texel density", 'TEXTURE', 4),
        ('SELECT', "Chọn", "Loop, Ring, chọn theo điều kiện, UV chồng khi bake", 'RESTRICT_SELECT_OFF', 5),
        ('TRIM', "Trim", "Fit miếng UV vào mẫu trim", 'NLA', 6),
        ('CHANNEL', "Kênh UV", "Tạo, đổi, xóa, chép kênh UV cho nhiều object", 'GROUP_UVS', 7),
        ('KEYS', "Phím tắt / Cài đặt", "Các phím đang dùng và cài đặt chung", 'PREFERENCES', 8)))
    open_move: BoolProperty(name="Tách / Dời / Xoay", default=True, description="Thu gọn / mở nhóm này")
    open_align: BoolProperty(name="Căn / Xếp", default=True, description="Thu gọn / mở nhóm này")
    open_shape: BoolProperty(name="Trải / Nắn", default=True, description="Thu gọn / mở nhóm này")
    edit_keys: BoolProperty(name="Phím tắt", description="Đặt phím tắt cho từng lệnh trong nhóm này")


# =====================================================================
# BẢNG
# =====================================================================
def draw_uv_shell_kit_ui(layout, context):
    s = context.scene.uvsk
    _draw_top(layout.column(align=True), context, s)
    row = layout.row()
    col = row.column(align=True)
    col.scale_x, col.scale_y = 1.15, 1.35
    col.prop(s, "tab", expand=True, icon_only=True)
    body = row.column()
    head = body.row(align=True)
    tab = _tab(s)
    head.label(text=s.bl_rna.properties["tab"].enum_items[tab].name)
    if tab == 'KEYS':
        _draw_keys(body, context, s)
        return
    sub = head.row(align=True)
    sub.alignment = 'RIGHT'
    sub.prop(s, "edit_keys", text="Phím", icon='KEYINGSET', toggle=True)
    if s.edit_keys:
        body.label(text="Bấm vào ô rồi gõ phím", icon='INFO')
        _draw_tab_keys(body, s, tab)
    else:
        _DRAW[tab](body, context, s)


def _tab(s):
    return s.tab or 'EDIT'                              # file lưu lúc còn tab cũ thì rỗng


def _sections(col, s):
    """3 nhóm của tab Sửa UV, bấm tên để thu gọn. Trả về từng nhóm đang mở: (tên nhóm lệnh, hàm vẽ, chỗ vẽ)."""
    for prop, group, draw in (("open_move", 'MOVE', _draw_move), ("open_align", 'ALIGN', _draw_align), ("open_shape", 'SHAPE', _draw_shape)):
        box = col.column(align=True)
        on = getattr(s, prop)
        row = box.row()
        row.alignment = 'LEFT'
        row.prop(s, prop, icon='DOWNARROW_HLT' if on else 'RIGHTARROW', emboss=False)
        if on:
            yield group, draw, box.column()


def _draw_edit(col, context, s):
    for _group, draw, box in _sections(col, s):
        draw(box, context, s)


def _draw_tab_keys(col, s, tab):
    if tab != 'EDIT':
        keys.draw_list(col, [a for a in ACTIONS if a.tab == tab])
        return
    for group, _draw, box in _sections(col, s):
        keys.draw_list(box, [a for a in ACTIONS if a.tab == group])


def _draw_top(col, context, s):
    """Luôn hiện: nút Chống dính, kênh UV đang dùng, cỡ map."""
    row = col.row(align=True)
    on = keep_split.is_on()
    row.operator("uv.uvsk_split_toggle", text="", icon='UNLINKED' if on else 'LINKED', depress=on)
    row.separator()
    channel.draw_switch(row, context)
    row = col.row(align=True)
    row.prop(s, "map_mode", expand=True, icon_only=True)
    row.label(text=" Map " + core.map_label(context))
    row.menu("UVSK_MT_map_sizes", text="", icon='DOWNARROW_HLT')
    if s.map_mode == 'CUSTOM':
        row = col.row(align=True)
        row.prop(s, "map_w")
        row.prop(s, "map_h")


def _draw_move(col, context, s):
    sub = col.column(align=True)
    row = sub.row(align=True)
    row.scale_y = 1.2
    button(row, "break", icon='UNLINKED')
    one = row.row(align=True)
    one.enabled = core.in_uv_editor(context)
    button(one, "break_move", "+ Kéo")
    row = sub.row(align=True)
    button(row, "stitch", icon='SNAP_EDGE')
    button(row, "seam_border")

    sub = col.column(align=True)
    sub.prop(s, "pivot", text="")
    row = sub.row(align=True)
    button(row, "rotate_l", "", 'LOOP_BACK')
    row.prop(s, "angle", text="")
    button(row, "rotate_r", "", 'LOOP_FORWARDS')
    row = sub.row(align=True)
    button(row, "flip_u")
    button(row, "flip_v")
    button(row, "flip_fix", "Sửa ngược")

    sub = col.column(align=True)
    sub.prop(s, "step", text="Bước (1 = 1 ô)")
    row = sub.row(align=True)
    for name, icon in (("move_l", 'TRIA_LEFT'), ("move_r", 'TRIA_RIGHT'), ("move_u", 'TRIA_UP'), ("move_d", 'TRIA_DOWN')):
        button(row, name, "", icon)
    button(row, "to_tile")


def _draw_align(col, context, s):
    sub = col.column(align=True)
    sub.label(text="Làm thẳng cạnh đang chọn")
    row = sub.row(align=True)
    row.scale_y = 1.2
    button(row, "edges_u", "Cùng U")
    button(row, "edges_v", "Cùng V")
    button(row, "edges_auto", "Tự động")

    sub = col.column(align=True)
    sub.prop(s, "align_to", text="")
    row = sub.row(align=True)
    grid = row.column(align=True)
    for line in ((("align_lt", 'TRIA_UP_BAR'), ("align_t", 'TRIA_UP'), ("align_rt", 'TRIA_UP_BAR')),
                 (("align_l", 'TRIA_LEFT'), ("align_c", 'DOT'), ("align_r", 'TRIA_RIGHT')),
                 (("align_lb", 'TRIA_DOWN_BAR'), ("align_b", 'TRIA_DOWN'), ("align_rb", 'TRIA_DOWN_BAR'))):
        r = grid.row(align=True)
        for name, icon in line:
            button(r, name, "", icon)
    side = row.column(align=True)
    button(side, "align_cu", "Giữa U")
    button(side, "align_cv", "Giữa V")
    side.prop(s, "align_group", toggle=True)

    sub = col.column(align=True)
    row = sub.row(align=True)
    button(row, "straighten")
    button(row, "world_orient")
    button(sub, "random", icon='RNDCURVE')


def _draw_shape(col, context, s):
    sub = col.column(align=True)
    row = sub.row(align=True)
    row.scale_y = 1.2
    button(row, "unwrap", icon='UV')
    button(row, "relax", icon='MOD_SMOOTH')
    row = sub.row(align=True)
    button(row, "along_u")
    button(row, "along_v")
    button(sub, "normalize", icon='MOD_MESHDEFORM')
    sub = col.column(align=True)
    button(sub, "quadrify", icon='MESH_GRID')
    button(sub, "quad_edge", icon='MESH_CYLINDER')
    sub = col.column(align=True)
    row = sub.row(align=True)
    button(row, "circular", icon='MESH_CIRCLE')
    button(row, "reshape", icon='MOD_LATTICE')
    sub = col.column(align=True)
    sub.label(text="Offset viền / cả miếng")
    row = sub.row(align=True)
    row.scale_y = 1.2
    button(row, "offset_in", "Co")
    row.prop(s, "offset", text="")
    button(row, "offset_out", "Dãn")
    button(row, "offset", "", 'ARROW_LEFTRIGHT')


def _draw_stack(col, context, s):
    sub = col.column(align=True)
    sub.label(text="Copy / Dán (nhận cả miếng lật)")
    row = sub.row(align=True)
    row.scale_y = 1.2
    button(row, "copy", "Copy", 'COPYDOWN')
    button(row, "paste", "Dán chồng", 'PASTEDOWN')
    button(sub, "paste_stay")
    sub = col.column(align=True)
    sub.label(text="Chồng lên miếng đang chọn")
    row = sub.row(align=True)
    row.scale_y = 1.2
    button(row, "stack_select", "Xem trước", 'RESTRICT_SELECT_OFF')
    button(row, "stack", "Chồng", 'DUPLICATE')
    for prop in ("stack_flipped", "stack_same_size", "stack_shape"):
        sub.prop(s, prop)
    sub = col.column(align=True)
    sub.label(text="Gỡ chồng")
    button(sub, "shift_overlap", "Dời sang ô bên", 'MOD_ARRAY')


def _draw_td(col, context, s):
    sub = col.column(align=True)
    row = sub.row(align=True)
    row.prop(s, "td", text="")
    row.prop(s, "td_unit", text="")
    row.menu("UVSK_MT_td_presets", text="", icon='DOWNARROW_HLT')
    row = sub.row(align=True)
    button(row, "td_get", "Đo")
    button(row, "td_pick", "Lấy mẫu", 'EYEDROPPER')
    row = sub.row(align=True)
    row.scale_y = 1.2
    button(row, "td_set")
    one = row.row(align=True)
    one.scale_x = 0.6
    button(one, "td_half", "÷2")
    button(one, "td_double", "x2")
    sub.prop(s, "td_each")
    if s.td_info:
        sub.label(text=s.td_info, icon='INFO')
        sub.label(text="Phủ " + s.td_cover, icon='BLANK1')
    sub = col.column(align=True)
    button(sub, "td_off", "Chọn miếng lệch TD", 'RESTRICT_SELECT_OFF')


def _draw_select(col, context, s):
    sub = col.column(align=True)
    sub.row(align=True).prop(s, "how", expand=True)
    row = sub.row(align=True)
    row.scale_y = 1.2
    button(row, "loop")
    button(row, "ring")

    def more(idname, text):
        sub.operator_menu_enum(idname, "kind", text=text)
    sub = col.column(align=True)
    for pair in (("linked", "similar"), ("overlap", "flipped")):
        row = sub.row(align=True)
        for name in pair:
            button(row, name)
    more("uv.uvsk_select_shells", "Miếng theo điều kiện...")
    sub = col.column(align=True)
    row = sub.row(align=True)
    button(row, "stretch")
    button(row, "zero")
    more("uv.uvsk_select_faces", "Mặt theo điều kiện...")
    sub = col.column(align=True)
    row = sub.row(align=True)
    button(row, "border")
    button(row, "seams")
    more("uv.uvsk_select_edges", "Cạnh theo điều kiện...")
    button(col, "isolate", icon='HIDE_OFF')
    col.separator()
    col.label(text="UV chồng khi bake")
    overlap_bake.draw_bake(col, context)


def _draw_keys(col, context, _s):
    found = keys.stray()
    if found:
        box = col.box().column(align=True)
        box.label(text=f"{len(found)} phím gán bằng chuột phải", icon='ERROR')
        box.label(text="Phím kiểu này hay bị Blender giành mất")
        box.operator("uv.uvsk_key_adopt", text="Chuyển vào bảng phím", icon='IMPORT')
    used = [a for a in ACTIONS if keys.get(a.id)]
    col.label(text="Phím đang dùng" if used else "Chưa có phím nào")
    keys.draw_list(col, used)
    sub = col.column(align=True)
    sub.active = False
    sub.label(text="Mở nhóm khác để thêm phím")
    col.operator("uv.uvsk_key_edit", text="Trả phím về mặc định", icon='LOOP_BACK').what = 'RESET'
    wm = context.window_manager
    sub = col.column(align=True)
    sub.label(text="Cài đặt chung")
    if not keep_split.outside():
        sub.prop(wm, "uvsk_split_mirror")
    sub.prop(wm, "uvsk_guard")


_DRAW = {'EDIT': _draw_edit, 'PACK': lambda col, context, _s: pack.draw(col, context), 'STACK': _draw_stack, 'TD': _draw_td, 'SELECT': _draw_select,
         'TRIM': lambda col, context, _s: trim.draw(col, context), 'CHANNEL': lambda col, context, _s: channel.draw(col, context)}


class _Panel:
    bl_region_type = 'UI'
    bl_category = "Shell Kit"
    bl_label = "UV Shell Kit"

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'MESH' and context.mode in {'EDIT_MESH', 'OBJECT'}

    def draw(self, context):
        draw_uv_shell_kit_ui(self.layout, context)


class UVSK_PT_uv(_Panel, bpy.types.Panel):
    bl_idname = "UVSK_PT_uv"
    bl_space_type = 'IMAGE_EDITOR'

    @classmethod
    def poll(cls, context):
        return context.area.ui_type == 'UV' and _Panel.poll.__func__(cls, context)


class UVSK_PT_view(_Panel, bpy.types.Panel):
    bl_idname = "UVSK_PT_view"
    bl_space_type = 'VIEW_3D'


# =====================================================================
# MENU
# =====================================================================
class UVSK_OT_map_size(bpy.types.Operator):
    bl_idname = "uv.uvsk_map_size"
    bl_label = "Cỡ map"
    bl_description = "Dùng cỡ map này cho mọi phép đo bằng pixel: đệm khi pack, texel density, offset"
    bl_options = {'INTERNAL'}

    w: IntProperty()
    h: IntProperty()

    def execute(self, context):
        s = context.scene.uvsk
        s.map_mode, s.map_w, s.map_h = 'CUSTOM', self.w, self.h
        return {'FINISHED'}


class UVSK_MT_map_sizes(bpy.types.Menu):
    bl_idname = "UVSK_MT_map_sizes"
    bl_label = "Cỡ map hay dùng"

    def draw(self, _context):
        for w, h in ((512, 512), (1024, 1024), (2048, 2048), (4096, 4096), (8192, 8192), (2048, 1024), (4096, 2048)):
            op = self.layout.operator("uv.uvsk_map_size", text=f"{w} x {h}")
            op.w, op.h = w, h


class UVSK_MT_td_presets(bpy.types.Menu):
    bl_idname = "UVSK_MT_td_presets"
    bl_label = "TD hay dùng"

    def draw(self, context):
        unit = context.scene.uvsk.td_unit
        for per_meter in (128, 256, 512, 1024, 2048, 4096):
            v = per_meter * texel.METERS[unit]
            self.layout.operator("uv.uvsk_td_preset", text=f"{v:.4g} {texel.LABEL[unit]}").value = v


class UVSK_MT_main(bpy.types.Menu):
    bl_idname = "UVSK_MT_main"
    bl_label = "UV Shell Kit"

    def draw(self, context):
        col = self.layout
        for line in (("break", "break_move", "stitch", "seam_border"), ("unwrap", "relax", "along_u", "along_v"),
                     ("quadrify", "quad_edge", "circular", "reshape", "offset"), ("edges_auto", "straighten", "world_orient", "random"),
                     ("copy", "paste", "stack_select", "stack", "shift_overlap"), ("pack_insert", "pack_fill"), ("td_set", "normalize"), ("loop", "ring")):
            for name in line:
                button(col, name)
            col.separator()
        col.operator_menu_enum("uv.uvsk_select_shells", "kind", text="Chọn miếng")
        col.operator_menu_enum("uv.uvsk_select_faces", "kind", text="Chọn mặt")
        col.operator_menu_enum("uv.uvsk_select_edges", "kind", text="Chọn cạnh")


def _draw_menu(self, _context):
    self.layout.separator()
    self.layout.menu("UVSK_MT_main", icon='UV')


def add_menus():
    bpy.types.IMAGE_MT_uvs.append(_draw_menu)


def remove_menus():
    bpy.types.IMAGE_MT_uvs.remove(_draw_menu)


class UVSK_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    def draw(self, context):
        s = context.scene.uvsk
        col = self.layout.column()
        _draw_keys(col, context, s)
        col.separator()
        col.label(text="Đặt phím cho từng lệnh")
        row = col.row(align=True)
        row.prop(s, "tab", expand=True, icon_only=True)
        if _tab(s) != 'KEYS':
            _draw_tab_keys(col, s, _tab(s))


classes = (
    UVSK_OT_map_size,
    UVSK_MT_map_sizes,
    UVSK_MT_td_presets,
    UVSK_MT_main,
    UVSK_PT_uv,
    UVSK_PT_view,
    UVSK_AddonPreferences,
)
