import bpy

# Bản N_Addons: không dùng AddonPreferences (addon con không có mục riêng trong Preferences).
# Các tùy chọn hay dùng nằm trong bpy.context.window_manager.mio3ce, màu/kích thước điểm là hằng số.

_COLORS = {
    "col_spline_default": (0.0, 0.7, 1.0, 1.0),
    "col_spline_active": (0.0, 0.7, 1.0, 1.0),
    "col_point_default": (0.36, 0.79, 1.00, 1.0),
    "col_point_active": (0.85, 0.85, 0.85, 1.0),
    "col_point_selected": (0.85, 0.85, 0.85, 1.0),
    "col_edge_original": (0.40, 0.54, 0.36, 1.0),
    "point_size_default": 8,
    "point_size_active": 10,
    "point_size_selected": 10,
}


class _Prefs:
    """Đối tượng giống AddonPreferences cũ: đọc tùy chọn từ WindowManager + hằng số màu."""

    def __init__(self, props):
        self._props = props

    def __getattr__(self, name):
        if name in _COLORS:
            return _COLORS[name]
        props = self.__dict__.get("_props")
        if props is not None and hasattr(props, name):
            return getattr(props, name)
        defaults = {"use_density": True, "show_original_edge": True, "right_click_action": "CANCEL"}
        if name in defaults:
            return defaults[name]
        raise AttributeError(name)


def get_preferences():
    wm = bpy.context.window_manager
    return _Prefs(getattr(wm, "mio3ce", None))


def get_preference(name):
    return getattr(get_preferences(), name, None)
