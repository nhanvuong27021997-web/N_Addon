"""Phím tắt cho từng lệnh: bấm vào ô rồi gõ phím, lưu ở store, đăng ký vào keymap của addon.

Phím gán bằng chuột phải của Blender hay bị "chết": nó nằm cuối danh sách nên phím có sẵn (W, S, R...) chạy trước, và phím mũi tên
trong UV Editor bị bộ tua khung hình ("Frames") giành. Keymap của addon đứng trước phím có sẵn; riêng phím nằm trong Frames thì
đăng ký thêm 1 bản ở Frames, bản đó chỉ chạy khi chuột ở UV Editor (Base.only_uv).
"""

import bpy
from bpy.props import StringProperty

from . import store
from .actions import ACTIONS, BY_ID, DEFAULTS

MODS = ("ctrl", "shift", "alt", "oskey")
_MOD_TEXT = {"ctrl": "Ctrl", "shift": "Shift", "alt": "Alt", "oskey": "Win"}
_SHORT = {'LEFT_ARROW': "←", 'RIGHT_ARROW': "→", 'UP_ARROW': "↑", 'DOWN_ARROW': "↓"}
# nơi Blender có thể đang dùng phím đó
_UV_MAPS = ('UV Editor', 'Frames', 'Image', 'Image Generic', 'Screen', 'Window')
_VIEW_MAPS = ('Mesh', '3D View', '3D View Generic', 'Object Non-modal', 'Frames', 'Screen', 'Window')
_SKIP = ('MOUSE', 'TIMER', 'NDOF', 'TRACKPAD', 'WHEEL', 'PEN', 'ERASER', 'TEXTINPUT', 'WINDOW', 'ACTIONZONE', 'XR', 'INBETWEEN', 'NONE')
_HELD = {'LEFT_CTRL', 'RIGHT_CTRL', 'LEFT_SHIFT', 'RIGHT_SHIFT', 'LEFT_ALT', 'RIGHT_ALT', 'OSKEY', 'HYPER'}

_FRAME_KEYS = {'LEFT_ARROW', 'RIGHT_ARROW', 'UP_ARROW', 'DOWN_ARROW', 'SPACE'}

_items = []                                             # [(keymap, item)] đã đăng ký
_notes = {}                                             # (phím, nơi dùng) → tên lệnh của Blender đang bị thay
waiting = ""                                            # lệnh đang chờ gõ phím


def get(name):
    """Phím của lệnh: {"type", "ctrl", "shift", "alt", "oskey", "view"} hoặc None."""
    saved = store.get("keys", {})
    k = saved.get(name) if name in saved else DEFAULTS.get(name)
    return k if k and k.get("type") else None


def _same(a, b):
    return a["type"] == b["type"] and all(bool(a.get(m)) == bool(b.get(m)) for m in MODS)


def _settle():
    """Cho Blender gộp xong keymap. Sửa keymap addon khi keymap người dùng còn đang chờ gộp thì phím mới bị coi là "người dùng đã xóa"."""
    bpy.context.window_manager.keyconfigs.update()


def put(name, key):
    """Gán (hoặc xóa khi key là None). Trả về lệnh khác vừa bị lấy mất phím này."""
    saved = dict(store.get("keys", {}))
    taken = None
    if key:
        for a in ACTIONS:
            k = get(a.id)
            if a.id != name and k and _same(k, key):
                saved[a.id], taken = None, a
    saved[name] = key
    store.put("keys", saved)
    _settle()
    sync()
    _settle()
    return taken


def text(key):
    if not key:
        return "-"
    item = bpy.types.KeyMapItem.bl_rna.properties['type'].enum_items.get(key["type"])
    name = _SHORT.get(key["type"]) or (item.name.replace("Numpad", "Num") if item else key["type"])
    return " ".join([_MOD_TEXT[m] for m in MODS if key.get(m)] + [name])


def _hits(item, key):
    """Phím key có kích hoạt item của Blender không."""
    if item.type != key["type"] or not item.active or item.value in {'RELEASE', 'NOTHING'} or item.key_modifier != 'NONE':
        return False
    return item.any or all(getattr(item, m) in (-1, int(bool(key.get(m)))) for m in MODS)


def _used_by(key, maps):
    config = bpy.context.window_manager.keyconfigs.user
    for name in maps:
        keymap = config.keymaps.get(name) if config else None
        for item in keymap.keymap_items if keymap else ():
            if _hits(item, key) and "uvsk" not in item.idname:
                return item.name or item.idname
    return ""


def used_by(key, view):
    """Tên lệnh đang dùng phím này trong UV Editor (view=False) hoặc 3D View (view=True), "" nếu còn trống."""
    code = (key["type"], *(bool(key.get(m)) for m in MODS), view)
    if code not in _notes:
        _notes[code] = _used_by(key, _VIEW_MAPS if view else _UV_MAPS)
    return _notes[code]


# =====================================================================
# ĐĂNG KÝ
# =====================================================================
def _register(config, keymap, space, a, key, only_uv=False):
    held = {m: True for m in MODS if key.get(m)}
    keymap = config.keymaps.new(name=keymap, space_type=space)
    item = keymap.keymap_items.new(a.op, key["type"], 'PRESS', **held)
    for k, v in a.props.items():
        setattr(item.properties, k, v)
    if only_uv:
        item.properties.only_uv = True
    _items.append((keymap, item))
    return item


def needs_frames(key):
    """Phím này bị bộ tua khung hình giành trước UV Editor."""
    if key["type"] in _FRAME_KEYS:                      # lúc Blender vừa mở, bộ phím mặc định có thể chưa nạp để dò
        return True
    config = bpy.context.window_manager.keyconfigs.default
    frames = config.keymaps.get('Frames') if config else None
    return any(_hits(i, key) for i in frames.keymap_items) if frames else False


def can_frames(a):
    return "only_uv" in getattr(bpy.ops.uv, a.op[3:]).get_rna_type().properties


def sync():
    """Đăng ký lại toàn bộ phím theo cài đặt."""
    clear()
    config = bpy.context.window_manager.keyconfigs.addon
    if config is None:
        return
    for a in ACTIONS:
        key = get(a.id)
        if not key:
            continue
        _register(config, 'UV Editor', 'EMPTY', a, key)
        if a.op == "uv.uvsk_pick_linked":               # miếng chồng khít được Chống dính giữ tách: lệnh này lo phần còn lại
            _register(config, 'UV Editor', 'EMPTY', a._replace(op="uv.uvsk_split_linked"), key)
        if needs_frames(key) and can_frames(a):
            _register(config, 'Frames', 'EMPTY', a, key, True)
        if key.get("view") and a.where != 'UV':
            _register(config, 'Mesh', 'EMPTY', a, key)
            if a.where == 'OBJECT':
                _register(config, 'Object Mode', 'EMPTY', a, key)


def clear():
    for keymap, item in _items:
        try:
            keymap.keymap_items.remove(item)
        except (ReferenceError, RuntimeError):          # bị gỡ từ chỗ khác
            pass
    _items.clear()
    _notes.clear()


# =====================================================================
# PHÍM GÁN BẰNG CHUỘT PHẢI
# =====================================================================
def _match(item):
    """Lệnh ứng với 1 dòng keymap của Blender, None nếu không khớp."""
    for a in ACTIONS:
        if a.op != item.idname:
            continue
        for k, v in a.props.items():
            got = getattr(item.properties, k)
            if not (all(abs(x - y) < 1e-6 for x, y in zip(got, v)) if isinstance(v, tuple) else got == v):
                break
        else:
            return a
    return None


def stray():
    """Phím của addon này do người dùng gán / sửa thẳng trong Blender: [(keymap, item, lệnh)]."""
    config = bpy.context.window_manager.keyconfigs.user
    out = []
    for name in ('UV Editor', 'Mesh', 'Object Mode'):
        keymap = config.keymaps.get(name) if config else None
        for item in keymap.keymap_items if keymap else ():
            if item.idname.startswith("uv.uvsk_") and (item.is_user_defined or item.is_user_modified) and item.map_type == 'KEYBOARD':
                a = _match(item)
                if a is not None and item.type != 'NONE':
                    out.append((keymap, item, a))
    return out


class UVSK_OT_key_adopt(bpy.types.Operator):
    bl_idname = "uv.uvsk_key_adopt"
    bl_label = "Chuyển phím gán bằng chuột phải vào đây"
    bl_description = "Phím gán bằng chuột phải hay bị phím có sẵn của Blender chạy trước nên bấm không ăn. Chuyển vào bảng này thì chạy được"

    def execute(self, context):
        found = {}
        for keymap, item, a in stray():
            found[a.id] = {"type": item.type, **{m: True for m in MODS if getattr(item, m) > 0}}
            if item.is_user_defined:
                keymap.keymap_items.remove(item)
            else:
                keymap.restore_item_to_default(item)
        for name, key in found.items():
            put(name, _with_view(BY_ID[name], key))
        self.report({'INFO'}, f"Đã chuyển {len(found)} phím")
        return {'FINISHED'}


# =====================================================================
# LỆNH TRÊN BẢNG
# =====================================================================
def _with_view(a, key):
    """Dùng luôn ở 3D View khi phím đó đang trống bên 3D."""
    if a.where != 'UV' and not used_by(key, True):
        key["view"] = True
    return key


def _usable(kind):
    return kind not in _HELD and not any(w in kind for w in _SKIP)


def _redraw(context):
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type in {'IMAGE_EDITOR', 'VIEW_3D', 'PREFERENCES'}:
                area.tag_redraw()


class UVSK_OT_key_set(bpy.types.Operator):
    bl_idname = "uv.uvsk_key_set"
    bl_label = "Đặt phím tắt"
    bl_description = "Bấm vào đây rồi gõ phím muốn gán (kèm Ctrl / Shift / Alt được). Esc: thôi, Backspace: xóa phím"

    action: StringProperty(options={'HIDDEN'})

    def invoke(self, context, _event):
        global waiting
        waiting = self.action
        context.window_manager.modal_handler_add(self)
        _redraw(context)
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        global waiting
        waiting = ""
        _redraw(context)

    def modal(self, context, event):
        if event.value != 'PRESS':
            return {'RUNNING_MODAL'}
        a = BY_ID[self.action]
        if event.type in {'ESC', 'LEFTMOUSE', 'RIGHTMOUSE'}:
            self.cancel(context)
            return {'CANCELLED'}
        if event.type in {'BACK_SPACE', 'DEL'} and not (event.ctrl or event.shift or event.alt):
            put(a.id, None)
            self.cancel(context)
            return {'FINISHED'}
        if not _usable(event.type):
            return {'RUNNING_MODAL'}
        key = _with_view(a, {"type": event.type, **{m: True for m in MODS if getattr(event, m)}})
        taken = put(a.id, key)
        self.cancel(context)
        if needs_frames(key) and not can_frames(a):
            self.report({'WARNING'}, f"Phím {text(key)} bị lệnh tua khung hình giành trước: hãy chọn phím khác cho lệnh này")
            return {'FINISHED'}
        note = f"{a.text}: {text(key)}"
        if taken:
            note += f", lấy từ lệnh '{taken.text}'"
        self.report({'INFO'}, note)
        return {'FINISHED'}


class UVSK_OT_key_edit(bpy.types.Operator):
    bl_idname = "uv.uvsk_key_edit"
    bl_label = "Sửa phím tắt"
    bl_options = {'INTERNAL'}

    action: StringProperty()
    what: StringProperty()

    @classmethod
    def description(cls, _context, op):
        return {'CLEAR': "Xóa phím này", 'VIEW': "Sáng = phím này chạy cả khi chuột ở 3D View (Edit Mode). Tối = chỉ trong UV Editor",
                'RESET': "Trả mọi phím về như lúc mới cài"}.get(op.what, "")

    def execute(self, context):
        if self.what == 'RESET':
            store.put("keys", {})
            _settle()
            sync()
        elif self.what == 'CLEAR':
            put(self.action, None)
        else:
            key = dict(get(self.action) or {})
            if key:
                key["view"] = not key.get("view")
                put(self.action, key)
        _redraw(context)
        return {'FINISHED'}


def draw_list(layout, rows):
    """Danh sách lệnh kèm ô phím."""
    col = layout.column(align=True)
    for a in rows:
        key = get(a.id)
        row = col.row(align=True)
        split = row.split(factor=0.5, align=True)
        split.label(text=a.text)
        row = split.row(align=True)
        on = waiting == a.id
        row.operator("uv.uvsk_key_set", text="Gõ phím..." if on else text(key), depress=on).action = a.id
        if not key:
            continue
        if a.where != 'UV':
            op = row.operator("uv.uvsk_key_edit", text="", icon='VIEW3D', depress=bool(key.get("view")))
            op.action, op.what = a.id, 'VIEW'
        op = row.operator("uv.uvsk_key_edit", text="", icon='X')
        op.action, op.what = a.id, 'CLEAR'
        names = [n for n in (used_by(key, False), used_by(key, True) if key.get("view") else "") if n]
        if names:
            note = col.row()
            note.active = False
            note.label(text="Thay cho: " + " / ".join(dict.fromkeys(names)), icon='BLANK1')


classes = (UVSK_OT_key_set, UVSK_OT_key_edit, UVSK_OT_key_adopt)
