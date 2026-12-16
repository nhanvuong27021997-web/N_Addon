bl_info = {
    "name": "Addon Auto Reload (Tự nạp lại addon)",
    "author": "Nhan",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "Chạy nền, xem trạng thái trong Preferences > Add-ons",
    "description": "File addon lẻ trong thư mục scripts/addons đổi thì tự nạp lại, không phải bỏ tick / tick lại",
    "category": "Development",
}

import os
import sys
import time
import traceback

import addon_utils
import bpy

TICK = .5
SKIP = ("n_addons",)        # bộ cài tổng hợp: không tự nạp lại


class _State:
    def __init__(self):
        self.loaded = {}    # tên module → dấu (mtime, size) của bản đang chạy hoặc bản lỗi đã thử
        self.pending = {}   # tên module → dấu nhìn thấy ở lần trước, đợi file chép xong hẳn
        self.log = []       # các dòng trạng thái mới nhất
        self.clear_at = 0.0


_state = _State()


def _sources(name):
    """Các file .py của addon nằm ngay trong thư mục scripts/addons của user."""
    root = bpy.utils.user_resource('SCRIPTS', path="addons")
    single = os.path.join(root, name + ".py")
    if os.path.isfile(single):
        return [single]
    out = []
    for folder, dirs, files in os.walk(os.path.join(root, name)):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        out.extend(os.path.join(folder, f) for f in files if f.endswith(".py"))
    return sorted(out)


def _stamp(files):
    stats = [os.stat(f) for f in files]
    return tuple((f, s.st_mtime, s.st_size) for f, s in zip(files, stats))


def _watched():
    for name in bpy.context.preferences.addons.keys():
        if name != __name__ and "." not in name and not name.lower().startswith(SKIP):
            files = _sources(name)
            if files:
                yield name, files


def _busy():
    if bpy.app.is_job_running('RENDER') or bpy.app.is_job_running('OBJECT_BAKE'):
        return True
    return any(len(getattr(w, "modal_operators", ())) for w in bpy.context.window_manager.windows)


def _say(text, error=False):
    print("[Auto Reload]", text)
    _state.log = [(text, error)] + _state.log[:4]
    windows = bpy.context.window_manager.windows
    if bpy.app.background or not windows:
        return
    with bpy.context.temp_override(window=windows[0]):
        if error:
            bpy.context.window_manager.popup_menu(
                lambda self, _context: self.layout.label(text=text), title="Addon Auto Reload", icon='ERROR')
        else:
            bpy.context.workspace.status_text_set(text)
            _state.clear_at = time.monotonic() + 4


def reload_addon(name, files):
    """Tắt bản cũ, nạp bản mới. File sai cú pháp thì giữ nguyên bản đang chạy."""
    try:
        for path in files:
            with open(path, "rb") as f:
                compile(f.read(), path, "exec")
    except (SyntaxError, ValueError) as e:
        _say(f"{name}: file mới sai cú pháp, vẫn dùng bản cũ ({e})", True)
        return False
    errors = []

    def on_error(*args):
        traceback.print_exc()
        errors.append(str(args[0] if args else sys.exc_info()[1]))

    addon_utils.disable(name, default_set=False, handle_error=on_error)
    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        del sys.modules[key]
    mod = addon_utils.enable(name, default_set=False, handle_error=on_error)
    if mod is None or errors:
        _say(f"{name}: nạp lại bị lỗi ({errors[0] if errors else 'xem System Console'})", True)
        return False
    version = ".".join(map(str, getattr(mod, "bl_info", {}).get("version", ())))
    _say(f"Đã tự nạp lại {name} {version}")
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()
    return True


def check():
    for name, files in list(_watched()):
        try:
            stamp = _stamp(files)
        except OSError:
            continue                                    # đang bị ghi đè
        if name not in _state.loaded:
            mod = sys.modules.get(name)
            if mod is None:
                continue
            # bản đang chạy cũ hơn file trên đĩa → nạp luôn
            if len(files) > 1 or getattr(mod, "__time__", stamp[0][1]) == stamp[0][1]:
                _state.loaded[name] = stamp
                continue
            _state.loaded[name] = None
        if stamp == _state.loaded[name]:
            _state.pending.pop(name, None)
        elif _state.pending.get(name) != stamp:
            _state.pending[name] = stamp
        elif not _busy():
            _state.pending.pop(name)
            _state.loaded[name] = stamp                 # kể cả khi lỗi: đợi file đổi tiếp mới thử lại
            reload_addon(name, files)


def _tick():
    try:
        if _state.clear_at and time.monotonic() > _state.clear_at and not _busy():
            _state.clear_at = 0.0
            for workspace in bpy.data.workspaces:
                workspace.status_text_set(None)
        check()
    except Exception:
        traceback.print_exc()
    return TICK


class ADDONAUTORELOAD_Preferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    def draw(self, _context):
        col = self.layout.column(align=True)
        names = [name for name, _files in _watched()]
        col.label(text="Đang theo dõi: " + (", ".join(names) or "chưa có addon lẻ nào được bật"), icon='FILE_REFRESH')
        for text, error in _state.log:
            col.label(text=text, icon='ERROR' if error else 'CHECKMARK')


classes = (ADDONAUTORELOAD_Preferences,)


def register():
    _state.__init__()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.app.timers.register(_tick, first_interval=TICK, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _state.clear_at:
        for workspace in bpy.data.workspaces:
            workspace.status_text_set(None)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
