# -*- coding: utf-8 -*-
"""ZBrush Sculpt: phím tắt và cách di chuyển khung nhìn kiểu ZBrush cho Sculpt Mode.

Nguyên tắc: bấm trúng mesh thì nặn, bấm ra nền trống thì điều khiển khung nhìn.
  - Nét nặn / mask luôn do sculpt.brush_stroke gốc của Blender chạy thẳng từ keymap (ignore_background_click): không trễ, đủ lực bút.
    Bấm ra nền thì brush_stroke trả PASS_THROUGH, phím rơi xuống dòng kế tiếp là lệnh của addon (canvas / khung chọn).
  - KHÔNG gọi brush_stroke bằng bpy.ops lúc đang kéo: khi đó Blender không đưa lực bút vào, chấm đầu tiên bị mạnh hết cỡ.
  - Lệnh Blender gọi trong addon phải truyền undo=True (tham số thứ 2) thì mới có bước Ctrl+Z.
"""

bl_info = {
    "name": "ZBrush Sculpt",
    "author": "Nhan",
    "version": (1, 0, 1),
    "blender": (4, 3, 0),
    "location": "Sculpt Mode > Sidebar (N) > ZBrush",
    "description": "Phím tắt và cách xoay / pan / zoom kiểu ZBrush cho Sculpt Mode",
    "category": "Sculpt",
}

import json
import math
import os
import time

import blf
import bpy
import gpu
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector

V5 = bpy.app.version >= (5, 0, 0)       # 5.x: brush_stroke có brush_toggle MASK / SMOOTH, unified_paint_settings nằm trong sculpt
STROKE_OP = 'SCULPT_OT_brush_stroke'
BRUSH_LIB = "brushes/essentials_brushes-mesh_sculpt.blend/Brush/"
GIZMO_TOOLS = {'builtin.move', 'builtin.rotate', 'builtin.scale', 'builtin.transform'}
TAP_TIME = 0.35                         # giây: bấm rồi thả trong khoảng này và không di chuyển = 1 cú chạm
SNAP_TIME = 0.10


# ---------------------------------------------------------------------------------------------------------------------
# Cài đặt: giữ ở CONFIG/zbrush_sculpt.json để dùng được cả khi cài lẻ lẫn khi nằm trong bộ N_Addons
# ---------------------------------------------------------------------------------------------------------------------

_loading = False
_slots = {}                             # {"1": {"name", "type", "lib", "id"}}


def _settings_path():
    return os.environ.get("ZBS_SETTINGS") or os.path.join(bpy.utils.user_resource('CONFIG'), "zbrush_sculpt.json")


def _save(_self=None, _context=None):
    if _loading:
        return
    s = settings()
    data = {name: getattr(s, name) for name in SAVED}
    data["slots"] = _slots
    try:
        path = _settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
    except OSError as ex:
        print("ZBrush Sculpt: không lưu được cài đặt:", ex)


def _load():
    global _loading
    try:
        with open(_settings_path(), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    s = settings()
    _loading = True
    try:
        for name in SAVED:                      # cài đặt đi theo máy, không theo file .blend vừa mở
            try:
                setattr(s, name, data.get(name, s.bl_rna.properties[name].default))
            except (TypeError, ValueError):
                pass
    finally:
        _loading = False
    _slots.clear()
    slots = data.get("slots")
    if isinstance(slots, dict):
        _slots.update({k: v for k, v in slots.items() if isinstance(v, dict) and v.get("id")})


def _enabled_changed(self, context):
    _apply_enabled()
    _save()


class ZBSCULPT_PG_settings(bpy.types.PropertyGroup):
    enabled: BoolProperty(
        name="Điều khiển kiểu ZBrush", default=True, update=_enabled_changed,
        description="Bật / tắt toàn bộ phím và cách di chuyển kiểu ZBrush trong Sculpt Mode. Tắt thì trả lại phím gốc của Blender")
    orbit_style: EnumProperty(
        name="Kiểu xoay", default='FREE', update=_save,
        items=(('FREE', "Tự do", "Xoay tự do theo màn hình như ZBrush. Model có thể bị nghiêng, giữ Shift để bắt thẳng lại"),
               ('TABLE', "Giữ thẳng", "Trục Z luôn đứng thẳng, model không bao giờ bị nghiêng")))
    orbit_speed: FloatProperty(name="Tốc độ xoay", default=1.0, min=0.1, max=5.0, soft_max=3.0, update=_save)
    pivot: EnumProperty(
        name="Tâm xoay", default='STROKE', update=_save,
        items=(('STROKE', "Chỗ vừa nặn", "Xoay và zoom quanh chỗ vừa nặn (giống nút Local của ZBrush). Bấm F thì trở về tâm object"),
               ('OBJECT', "Tâm object", "Luôn xoay quanh tâm object đang nặn"),
               ('VIEW', "Tâm khung nhìn", "Xoay quanh giữa khung nhìn như Blender")))
    zoom_speed: FloatProperty(name="Tốc độ zoom", default=1.0, min=0.1, max=5.0, soft_max=3.0, update=_save)
    zoom_invert: BoolProperty(name="Đảo hướng zoom", default=False, update=_save,
                              description="Tắt: kéo lên là phóng to. Bật: kéo xuống là phóng to")
    zoom_to_mouse: BoolProperty(name="Zoom vào con trỏ", default=False, update=_save,
                                description="Phóng to vào chỗ con trỏ thay vì tâm xoay")
    quick_menu: BoolProperty(name="Chuột phải mở Quick Menu", default=True, update=_save,
                             description="Bấm chuột phải (không kéo) thì mở bảng cọ nhanh tại con trỏ")
    dynamesh: BoolProperty(name="DynaMesh", default=False, update=_save,
                           description="Bật: Ctrl kéo ra nền trống (khi không có mask) sẽ remesh lại model")
    dynamesh_res: IntProperty(name="Resolution", default=128, min=8, max=2048, soft_max=1024, update=_save,
                              description="Số ô voxel theo cạnh dài nhất của model")
    show_keys: BoolProperty(name="Bảng phím", default=False)
    show_view: BoolProperty(name="Di chuyển khung nhìn", default=True)


SAVED = ("enabled", "orbit_style", "orbit_speed", "pivot", "zoom_speed", "zoom_invert", "zoom_to_mouse", "quick_menu",
         "dynamesh", "dynamesh_res")


def settings():
    return bpy.context.window_manager.zbrush_sculpt


# ---------------------------------------------------------------------------------------------------------------------
# Toán khung nhìn (hàm thuần, test headless)
# ---------------------------------------------------------------------------------------------------------------------

AXIS_X, AXIS_Y, AXIS_Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def turn_free(q, ax, ay):
    """Xoay quanh trục dọc / ngang của màn hình. ax > 0: mặt trước model chạy sang phải, ay > 0: chạy lên."""
    out = q @ Quaternion(AXIS_Y, -ax) @ Quaternion(AXIS_X, ay)
    out.normalize()
    return out


def turn_table(q, ax, ay, flip=False):
    """Xoay kiểu bàn xoay: ngang quanh trục Z thế giới, dọc quanh trục ngang màn hình."""
    out = Quaternion(AXIS_Z, ax if flip else -ax) @ q @ Quaternion(AXIS_X, ay)
    out.normalize()
    return out


def turn_roll(q, a):
    """Xoay quanh trục nhìn. a > 0: model quay ngược chiều kim đồng hồ."""
    out = q @ Quaternion(AXIS_Z, -a)
    out.normalize()
    return out


def orbit_location(q_old, q_new, loc, pivot):
    """view_location mới để pivot đứng yên trên màn hình."""
    return pivot + (q_new @ q_old.inverted()) @ (loc - pivot)


def _axis_views():
    out = []
    axes = [Vector(v) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    for z in axes:
        for y in axes:
            if abs(z.dot(y)) < 0.5:
                x = y.cross(z)
                q = Matrix((x, y, z)).transposed().to_quaternion()
                upright = abs(z.z) > 0.5 or y.z > 0.5
                out.append((q, upright))
    return out


AXIS_VIEWS = _axis_views()


def nearest_axis_view(q, upright_only=False):
    """Góc nhìn thẳng (trước, sau, trái, phải, trên, dưới + nghiêng 90 độ) gần q nhất."""
    best = max((v for v, up in AXIS_VIEWS if up or not upright_only), key=lambda v: abs(v.dot(q)))
    return best.copy()


def frame_distance(r3d_persp, wm00, wm11, lo, hi, dist, margin=1.12):
    """Khoảng cách để hộp (lo..hi, theo trục màn hình, tâm ở 0) lọt khung nhìn."""
    hx, hy, hz = ((hi[i] - lo[i]) * 0.5 for i in range(3))
    if r3d_persp:
        return max(max(hx * wm00, hy * wm11) * margin + hz, 1e-5)
    return max(max(hx * wm00, hy * wm11) * margin * dist, 1e-5)


# ---------------------------------------------------------------------------------------------------------------------
# Đọc chiều sâu của khung nhìn: biết con trỏ (hoặc cả 1 khung) đang ở trên model hay nền, và chỗ vừa nặn nằm ở đâu.
# Không dùng ray_cast: sau mỗi nét nặn Blender phải dựng lại BVH, mesh vài triệu mặt là đứng hình.
# ---------------------------------------------------------------------------------------------------------------------

class _Probe:
    region = 0
    rect = (0, 0, 1, 1)                 # x, y, rộng, cao (px)
    waiting = False
    stroke = None                       # session_uid của object đang nặn → lưu điểm trúng làm tâm xoay
    depth = None                        # 0..1, 1 = nền. Đọc cả khung thì là chỗ gần mắt nhất
    point = None


_probe = _Probe()
_stroke_at = {}                         # session_uid → điểm nặn gần nhất (toạ độ object)
_side_ortho = {}                        # vùng 3D → trước khi vào góc nhìn thẳng user đang ở Ortho hay không
_handles = []


def ask_depth(region, x, y, width=1, height=1, stroke=None):
    """Xin đọc chiều sâu ở lần vẽ kế tiếp (chỉ lúc đang vẽ mới đọc được)."""
    _probe.region = region.as_pointer()
    x0, y0 = max(int(x), 0), max(int(y), 0)
    _probe.rect = (x0, y0, min(int(x) + width, region.width) - x0, min(int(y) + height, region.height) - y0)
    _probe.stroke = stroke
    _probe.depth = _probe.point = None
    _probe.waiting = True
    region.tag_redraw()


def _read_depth():
    if not _probe.waiting:
        return
    context = bpy.context
    region, r3d = context.region, context.region_data
    if region is None or r3d is None or region.as_pointer() != _probe.region:
        return
    _probe.waiting = False
    x, y, w, h = _probe.rect
    if w <= 0 or h <= 0:
        _probe.depth = 1.0
        return
    try:
        buf = gpu.state.active_framebuffer_get().read_depth(x, y, w, h)
        buf.dimensions = w * h
        d = float(np.asarray(buf, dtype=np.float32).min())
    except Exception as ex:             # card / backend không cho đọc: coi như không biết
        print("ZBrush Sculpt: không đọc được chiều sâu:", ex)
        return
    _probe.depth = d
    if d >= 1.0 or w * h > 1:
        return
    p = r3d.perspective_matrix.inverted() @ Vector((2 * (x + 0.5) / region.width - 1, 2 * (y + 0.5) / region.height - 1, 2 * d - 1, 1))
    if abs(p.w) < 1e-12:
        return
    _probe.point = p.xyz / p.w
    ob = context.active_object
    if _probe.stroke is not None and ob and ob.session_uid == _probe.stroke:
        _stroke_at[_probe.stroke] = ob.matrix_world.inverted_safe() @ _probe.point


# ---------------------------------------------------------------------------------------------------------------------
# Thông tin mesh
# ---------------------------------------------------------------------------------------------------------------------

def sculpt_poll(context):
    return context.mode == 'SCULPT' and settings().enabled


def view_poll(context):
    return sculpt_poll(context) and context.space_data is not None and context.space_data.type == 'VIEW_3D'


def active_tool(context):
    try:
        tool = context.workspace.tools.from_space_view3d_mode('SCULPT', create=False)
    except (AttributeError, RuntimeError):
        return ""
    return tool.idname if tool else ""


def is_brush_tool(name):
    return name == 'builtin.brush' or name.startswith('builtin_brush.') or name == ""


def multires(ob):
    return next((m for m in ob.modifiers if m.type == 'MULTIRES'), None)


def is_dyntopo(ob):
    return bool(getattr(ob, "use_dynamic_topology_sculpting", False))


def stale(ob):
    """Dyntopo / Multires giữ hình dạng và mask ở chỗ Python không đọc được, ob.data chỉ là bản cũ."""
    return multires(ob) is not None or is_dyntopo(ob)


def positions(mesh):
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def attribute(mesh, name, dtype, domain):
    a = mesh.attributes.get(name)
    if a is None or a.domain != domain or not len(a.data):
        return None
    out = np.empty(len(a.data), dtype=dtype)
    a.data.foreach_get("value", out)
    return out


def has_mask(ob):
    """Có mask hay không. None = không biết."""
    if stale(ob):
        return None
    m = attribute(ob.data, ".sculpt_mask", np.float32, 'POINT')
    return bool(m is not None and (m > 0.0).any())


def visible_positions(ob):
    mesh = ob.data
    co = positions(mesh)
    hide = attribute(mesh, ".hide_vert", bool, 'POINT')
    if hide is not None and len(hide) == len(co) and hide.any() and not hide.all():
        co = co[~hide]
    return co


def rect_touches(ob, matrix, width, height, rect):
    """Khung (px) có đụng vào phần đang hiện của ob không. matrix = perspective_matrix của khung nhìn."""
    mesh = ob.data
    co = positions(mesh)
    if not len(co):
        return False
    m = np.array(matrix @ ob.matrix_world, dtype=np.float32)
    clip = co @ m[:, :3].T + m[:, 3]
    front = clip[:, 3] > 1e-6
    w = np.where(front, clip[:, 3], 1.0)
    px = np.empty((len(co), 2), dtype=np.float32)
    px[:, 0] = (clip[:, 0] / w * 0.5 + 0.5) * width
    px[:, 1] = (clip[:, 1] / w * 0.5 + 0.5) * height
    x0, y0, x1, y1 = rect
    ok = front.copy()
    hide = attribute(mesh, ".hide_vert", bool, 'POINT')
    if hide is not None and len(hide) == len(ok):
        ok &= ~hide
    if (ok & (px[:, 0] >= x0) & (px[:, 0] <= x1) & (px[:, 1] >= y0) & (px[:, 1] <= y1)).any():
        return True
    # mặt to, đỉnh nằm hết ngoài khung (mesh thưa, lưới gốc của multires): so theo khung bao từng mặt
    n = len(mesh.polygons)
    if not n or n > 400_000:
        return False
    start = np.empty(n, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", start)
    vert = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", vert)
    good = np.logical_and.reduceat(ok[vert], start)
    lo = np.minimum.reduceat(px[vert], start, axis=0)
    hi = np.maximum.reduceat(px[vert], start, axis=0)
    return bool((good & (lo[:, 0] <= x1) & (hi[:, 0] >= x0) & (lo[:, 1] <= y1) & (hi[:, 1] >= y0)).any())


def world_center(ob):
    box = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    return sum(box, Vector()) / 8


def px_of(region, r3d, p):
    """Toạ độ px của điểm p, None nếu nằm sau lưng."""
    v = r3d.perspective_matrix @ Vector((p[0], p[1], p[2], 1))
    if v.w <= 1e-6:
        return None
    return Vector(((v.x / v.w * 0.5 + 0.5) * region.width, (v.y / v.w * 0.5 + 0.5) * region.height))


def find_pivot(context, region, r3d):
    """Tâm xoay / zoom theo cài đặt. Tâm nằm ngoài khung nhìn thì lùi dần về tâm object rồi giữa khung nhìn."""
    ob, kind = context.active_object, settings().pivot
    picks = []
    if ob and kind == 'STROKE':
        local = _stroke_at.get(ob.session_uid)
        if local is not None:
            picks.append(ob.matrix_world @ local)
    if ob and kind != 'VIEW':
        picks.append(world_center(ob))
    for p in picks:
        at = px_of(region, r3d, p)
        if at and 0 <= at.x <= region.width and 0 <= at.y <= region.height:
            return p
    return r3d.view_location.copy()


# ---------------------------------------------------------------------------------------------------------------------
# Lướt khung nhìn tới chỗ mới (phím F)
# ---------------------------------------------------------------------------------------------------------------------

class _Glide:
    r3d = 0
    start = 0.0
    time = 0.2
    a = b = None                        # (location, distance)


_glide = _Glide()


def _find_view(pointer):
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != 'VIEW_3D':
                continue
            space = area.spaces.active
            for r3d in [space.region_3d, *space.region_quadviews]:
                if r3d and r3d.as_pointer() == pointer:
                    return area, r3d
    return None, None


def _glide_step():
    if not _glide.r3d:
        return None
    area, r3d = _find_view(_glide.r3d)
    if r3d is None:
        _glide.r3d = 0
        return None
    t = 1.0 if _glide.time <= 0 else min((time.perf_counter() - _glide.start) / _glide.time, 1.0)
    k = t * t * (3 - 2 * t)
    (loc0, d0), (loc1, d1) = _glide.a, _glide.b
    r3d.view_location = loc0.lerp(loc1, k)
    r3d.view_distance = d0 * (d1 / d0) ** k
    area.tag_redraw()
    if t >= 1.0:
        _glide.r3d = 0
        return None
    return 1 / 120


def glide_to(context, r3d, loc, dist):
    stop_glide()
    _glide.a = (r3d.view_location.copy(), max(r3d.view_distance, 1e-6))
    _glide.b = (loc.copy(), max(dist, 1e-6))
    _glide.time = context.preferences.view.smooth_view / 1000
    _glide.start = time.perf_counter()
    _glide.r3d = r3d.as_pointer()
    if _glide_step() is not None:
        bpy.app.timers.register(_glide_step, first_interval=0.0)


def stop_glide():
    _glide.r3d = 0
    if bpy.app.timers.is_registered(_glide_step):
        bpy.app.timers.unregister(_glide_step)


# ---------------------------------------------------------------------------------------------------------------------
# Bộ điều khiển khung nhìn (dùng chung cho chuột trái ngoài nền và chuột phải)
# ---------------------------------------------------------------------------------------------------------------------

class Navigator:
    """Giữ trạng thái 1 lần kéo: xoay, pan, zoom, lăn. Đổi kiểu giữa chừng thì bắt đầu lại từ chỗ con trỏ đang đứng, không giật."""

    def __init__(self, context, region, r3d, mouse):
        s = settings()
        inputs = context.preferences.inputs
        self.region, self.r3d = region, r3d
        self.space = context.space_data
        self.style, self.invert, self.to_mouse = s.orbit_style, s.zoom_invert, s.zoom_to_mouse
        self.px = max(context.preferences.system.pixel_size, 1.0)
        self.turn = inputs.view_rotate_sensitivity_turntable / self.px * s.orbit_speed
        self.zoom = 0.005 / self.px * s.zoom_speed
        self.across = inputs.view_zoom_axis == 'HORIZONTAL'
        self.auto_persp = inputs.use_auto_perspective
        self.pivot = find_pivot(context, region, r3d)
        self.mouse = Vector(mouse)
        self.mode = None
        self.snap = False
        self.dead = 0.0                 # px phải kéo thêm trước khi ăn, để lỡ nhả phím sớm không làm giật khung nhìn
        self.q = r3d.view_rotation.copy()
        self.flip = False
        self.anim = None                # (góc đầu, góc đích, lúc bắt đầu) khi đang bắt thẳng
        self.key = region.as_pointer()
        if not r3d.is_orthographic_side_view:
            _side_ortho[self.key] = r3d.view_perspective == 'ORTHO'

    def set_mode(self, mode, dead=0.0):
        if mode == self.mode:
            return
        self.settle()
        self.r3d.update()
        self.mode = mode
        self.dead = dead * self.px
        self.q = self.r3d.view_rotation.copy()
        self.flip = (self.q @ AXIS_Y).z < 0
        if mode == 'ZOOM':
            self.anchor = self._under(self.mouse) if self.to_mouse else self.pivot

    def set_snap(self, on, dead=0.0):
        if on == self.snap:
            return
        self.snap = on
        if on:
            self._snap_to(nearest_axis_view(self.q, self.style == 'TABLE'))
        else:
            self.settle()
            self.q = self.r3d.view_rotation.copy()
            self.flip = (self.q @ AXIS_Y).z < 0
            self.dead = dead * self.px

    def depth(self, p):
        """Khoảng cách từ mắt tới p theo hướng nhìn."""
        r = self.r3d
        d = r.view_distance - (p - r.view_location).dot(r.view_rotation @ AXIS_Z)
        return d if d > r.view_distance * 0.01 else r.view_distance

    def shift(self, dx, dy, p):
        """Vector thế giới ứng với (dx, dy) px tại chiều sâu của p."""
        r = self.r3d
        w = r.window_matrix
        k = self.depth(p) if r.is_perspective else 1.0
        return r.view_rotation @ Vector((2 * dx / self.region.width * k / w[0][0], 2 * dy / self.region.height * k / w[1][1], 0))

    def _under(self, mouse):
        """Điểm dưới con trỏ, cùng chiều sâu với tâm xoay."""
        at = px_of(self.region, self.r3d, self.pivot)
        return self.pivot + self.shift(mouse.x - at.x, mouse.y - at.y, self.pivot) if at else self.pivot

    def move(self, mouse):
        """Con trỏ tới chỗ mới. Trả về True nếu khung nhìn đổi."""
        mouse = Vector(mouse)
        d = mouse - self.mouse
        if self.dead > 0:
            if d.length < self.dead:
                return False
            self.dead = 0.0
            self.mouse = mouse
            return False
        if d.length_squared == 0:
            return False
        r = self.r3d
        if self.mode == 'ROTATE':
            self._leave_side()
            ax, ay = d.x * self.turn, d.y * self.turn
            self.q = turn_free(self.q, ax, ay) if self.style == 'FREE' else turn_table(self.q, ax, ay, self.flip)
            if self.snap:
                self._snap_to(nearest_axis_view(self.q, self.style == 'TABLE'))
            else:
                self._apply(self.q)
        elif self.mode == 'ROLL':
            self._leave_side()
            c = Vector((self.region.width / 2, self.region.height / 2))
            arm = self.mouse - c
            reach = max(arm.length, 80 * self.px)
            self.q = turn_roll(self.q, (arm.x * d.y - arm.y * d.x) / (reach * reach))
            self._apply(self.q)
        elif self.mode == 'PAN':
            r.view_location = r.view_location - self.shift(d.x, d.y, self.pivot)
        elif self.mode == 'ZOOM':
            step = d.x if self.across else d.y
            f = math.exp((step if self.invert else -step) * self.zoom)
            lo, hi = 0.001 * max(self.space.overlay.grid_scale, 1e-4), self.space.clip_end * 10
            dist = min(max(r.view_distance * f, lo), hi)
            f = dist / r.view_distance
            r.view_location = self.anchor + (r.view_location - self.anchor) * f
            r.view_distance = dist
        self.mouse = mouse
        return True

    def _leave_side(self):
        """Đang ở góc nhìn thẳng (numpad 1, 3, 7) mà xoay đi: trả lại Perspective nếu trước đó đang dùng (Auto Perspective)."""
        r = self.r3d
        if self.snap or not r.is_orthographic_side_view:
            return
        if self.auto_persp and r.view_perspective == 'ORTHO' and not _side_ortho.get(self.key, False):
            r.view_perspective = 'PERSP'
        r.is_orthographic_side_view = False

    def _apply(self, q):
        r = self.r3d
        old = r.view_rotation.copy()
        r.view_location = orbit_location(old, q, r.view_location, self.pivot)
        r.view_rotation = q

    def _snap_to(self, q):
        goal = self.anim[1] if self.anim else self.r3d.view_rotation
        if abs(goal.dot(q)) > 0.99999:
            return
        self.anim = (self.r3d.view_rotation.copy(), q, time.perf_counter())

    def tick(self):
        """Chạy tiếp hiệu ứng bắt thẳng. True nếu khung nhìn đổi."""
        if not self.anim:
            return False
        a, b, start = self.anim
        t = (time.perf_counter() - start) / SNAP_TIME
        if t >= 1:
            return self.settle()
        self._apply(a.slerp(b, 1 - (1 - t) ** 2))
        return True

    def settle(self):
        if not self.anim:
            return False
        q = self.anim[1]
        self.anim = None
        self._apply(q)
        self.r3d.is_orthographic_side_view = True   # header hiện Front / Right / Top...
        return True


def native_view(context, r3d, space, mode):
    """Các trường hợp Blender xử lí riêng (góc camera, khung nhìn khóa vào object, quad view): trả tên lệnh gốc, None nếu tự làm được."""
    if r3d.view_perspective == 'CAMERA' or space.lock_object or space.lock_cursor or r3d.lock_rotation:
        if r3d.lock_rotation and mode in {'ROTATE', 'ROLL'}:
            mode = 'PAN'
        return {'ROTATE': bpy.ops.view3d.rotate, 'ROLL': bpy.ops.view3d.rotate, 'PAN': bpy.ops.view3d.move, 'ZOOM': bpy.ops.view3d.zoom}[mode]
    return None


def tap_distance(context, event):
    inputs = context.preferences.inputs
    return (inputs.drag_threshold_tablet if event.is_tablet else inputs.drag_threshold_mouse) * max(context.preferences.system.pixel_size, 1.0)


class _NavBase:
    """Phần chung của 2 lệnh di chuyển khung nhìn."""

    button = 'LEFTMOUSE'
    _nav = None
    _timer = None

    def begin(self, context, event, mode):
        """Bắt đầu kéo. Trả về None nếu tự làm, hoặc kết quả của lệnh gốc."""
        native = native_view(context, context.region_data, context.space_data, mode)
        if native:
            native('INVOKE_DEFAULT')
            return {'FINISHED'}
        self._nav = Navigator(context, context.region, context.region_data, (event.mouse_region_x, event.mouse_region_y))
        self._nav.set_mode(mode)
        self._nav.set_snap(mode == 'ROTATE' and event.shift)
        self._watch_timer(context)
        return None

    def _watch_timer(self, context):
        if self._nav.snap and not self._timer:
            self._timer = context.window_manager.event_timer_add(1 / 90, window=context.window)

    def end(self, context):
        if self._nav:
            self._nav.settle()
            context.area.tag_redraw()
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None

    def drive(self, context, event):
        """Xử lí chuột / phím bổ trợ khi đang kéo."""
        nav = self._nav
        changed = False
        if event.type == 'MOUSEMOVE':
            changed = nav.move((event.mouse_region_x, event.mouse_region_y))
        elif event.type == 'TIMER':
            changed = nav.tick()
        elif event.type in {'LEFT_ALT', 'RIGHT_ALT'}:
            if event.value == 'PRESS':
                nav.set_mode('PAN')
            elif event.value == 'RELEASE' and nav.mode == 'PAN':
                nav.set_mode('ZOOM', dead=4)
        elif event.type in {'LEFT_SHIFT', 'RIGHT_SHIFT'}:
            if event.value == 'PRESS' and nav.mode == 'ROTATE':
                nav.set_snap(True)
                changed = True
            elif event.value == 'RELEASE' and nav.snap:
                nav.set_snap(False, dead=8)
                if not self.turned:             # Shift bấm rồi nhả liền, chưa kéo: lăn quanh trục nhìn
                    nav.set_mode('ROLL', dead=2)
                changed = True
        elif event.type in {'LEFT_CTRL', 'RIGHT_CTRL'} and event.value == 'PRESS' and self.button == 'RIGHTMOUSE':
            nav.set_mode('ZOOM')
        self._watch_timer(context)
        if changed:
            context.area.tag_redraw()


class ZBSCULPT_OT_canvas(_NavBase, bpy.types.Operator):
    """Chuột trái ngoài nền trống: xoay. Alt: pan, nhả Alt: zoom. Shift: bắt thẳng, nhả Shift ngay: lăn"""
    bl_idname = "zbs.canvas"
    bl_label = "Xoay / pan / zoom (kéo ngoài nền)"
    bl_options = {'GRAB_CURSOR', 'BLOCKING'}

    @classmethod
    def poll(cls, context):
        return view_poll(context) and context.region_data is not None

    def invoke(self, context, event):
        tool = active_tool(context)
        if not is_brush_tool(tool) and tool not in GIZMO_TOOLS:
            return {'PASS_THROUGH'}             # Box Mask, Lasso Hide, Trim...: để tool đó tự chạy
        _press.background = True
        if is_brush_tool(tool):
            _probe.waiting = False
        else:                                   # đang cầm gizmo: có thể bấm trúng model
            ask_depth(context.region, event.mouse_region_x, event.mouse_region_y)
        stop_glide()
        self.tool = tool
        self.at = Vector((event.mouse_region_x, event.mouse_region_y))
        self.time = time.perf_counter()
        self.tap = event.alt
        self.limit = tap_distance(context, event)
        self.turned = False
        mode = 'PAN' if event.alt else 'ROTATE'
        if not event.alt:
            done = self.begin(context, event, mode)
            if done:
                return done
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == self.button and event.value == 'RELEASE':
            if self.tap and time.perf_counter() - self.time < TAP_TIME * 2:
                self.alt_tap(context)
            self.end(context)
            return {'FINISHED'}
        if event.type == 'ESC' or (event.type == 'RIGHTMOUSE' and event.value == 'PRESS'):
            self.end(context)
            return {'CANCELLED'}
        if event.type == 'MOUSEMOVE':
            far = (Vector((event.mouse_region_x, event.mouse_region_y)) - self.at).length
            if far > self.limit:
                self.tap = False
            if far > 8 * max(context.preferences.system.pixel_size, 1.0):
                self.turned = True
        if self._nav is None:
            if self.tap and event.type not in {'LEFT_ALT', 'RIGHT_ALT'}:
                return {'RUNNING_MODAL'}
            self.tap = False
            done = self.begin(context, event, 'PAN')
            if done:
                return done
            if event.type == 'MOUSEMOVE':
                return {'RUNNING_MODAL'}
        self.drive(context, event)
        return {'RUNNING_MODAL'}

    def alt_tap(self, context):
        x, y = self.at
        if self.tool in GIZMO_TOOLS and over_mesh(context, x, y):
            bpy.ops.sculpt.set_pivot_position('EXEC_DEFAULT', True, mode='SURFACE', mouse_x=x, mouse_y=y)
            context.area.tag_redraw()
        else:
            pick_object(self, context)


class ZBSCULPT_OT_right(_NavBase, bpy.types.Operator):
    """Chuột phải ở đâu cũng được: kéo để xoay, Alt pan, Ctrl zoom, Shift bắt thẳng. Bấm không kéo: Quick Menu"""
    bl_idname = "zbs.right"
    bl_label = "Xoay / pan / zoom (chuột phải)"
    bl_options = {'GRAB_CURSOR', 'BLOCKING'}
    button = 'RIGHTMOUSE'

    @classmethod
    def poll(cls, context):
        return view_poll(context) and context.region_data is not None

    def invoke(self, context, event):
        brush = context.tool_settings.sculpt.brush
        if brush and (brush.texture_slot.map_mode == 'STENCIL' or brush.mask_texture_slot.mask_map_mode == 'STENCIL'):
            return {'PASS_THROUGH'}             # chuột phải đang dùng để dời stencil
        stop_glide()
        self.at = Vector((event.mouse_region_x, event.mouse_region_y))
        self.limit = tap_distance(context, event)
        self.turned = False
        self.plain = not (event.alt or event.ctrl or event.shift)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'RIGHTMOUSE' and event.value == 'RELEASE':
            tap = self._nav is None
            self.end(context)
            if tap and self.plain and settings().quick_menu:
                bpy.ops.wm.call_panel('INVOKE_DEFAULT', name=ZBSCULPT_PT_quick.__name__, keep_open=True)
            return {'FINISHED'}
        if event.type == 'ESC':
            self.end(context)
            return {'CANCELLED'}
        far = (Vector((event.mouse_region_x, event.mouse_region_y)) - self.at).length
        if self._nav is None:
            if event.type != 'MOUSEMOVE' or far <= self.limit:
                return {'RUNNING_MODAL'}
            done = self.begin(context, event, 'PAN' if event.alt else 'ZOOM' if event.ctrl else 'ROTATE')
            return done or {'RUNNING_MODAL'}
        if far > self.limit + 8:
            self.turned = True
        self.drive(context, event)
        return {'RUNNING_MODAL'}


# ---------------------------------------------------------------------------------------------------------------------
# Bấm chuột trái trên mesh: Blender nặn, addon chỉ ghi lại chỗ bấm và nhận ra cú chạm (bấm rồi thả)
# ---------------------------------------------------------------------------------------------------------------------

class _Press:
    background = False                  # cú bấm này rơi ra nền
    brush = None                        # 4.5: cọ phải trả lại sau khi mask


_press = _Press()


def brush_ref(sculpt):
    r = sculpt.brush_asset_reference
    return (r.asset_library_type, r.asset_library_identifier, r.relative_asset_identifier) if r and r.relative_asset_identifier else None


def activate_brush(ref):
    kind, lib, ident = ref
    try:
        return 'FINISHED' in bpy.ops.brush.asset_activate(
            asset_library_type=kind, asset_library_identifier=lib, relative_asset_identifier=ident)
    except (RuntimeError, TypeError) as ex:
        print("ZBrush Sculpt: không lấy được cọ", ident, ex)
        return False


def restore_brush():
    """4.5 không có cọ mask tạm thời như 5.x: addon tự đổi sang Mask lúc bấm rồi trả lại cọ cũ ở đây."""
    ref, _press.brush = _press.brush, None
    if ref:
        activate_brush(ref)


def see_through(context):
    """Đang xem kiểu dây / X-Ray: chiều sâu của khung nhìn không tin được."""
    shading = context.space_data.shading
    return shading.type == 'WIREFRAME' or shading.show_xray


def over_mesh(context, x, y):
    """Con trỏ có đang ở trên model không (theo lần đọc chiều sâu gần nhất, không có thì tính bằng mesh)."""
    if _probe.depth is not None and _probe.depth < 1.0:
        return True
    if _probe.depth is not None and not see_through(context):
        return False
    ob = context.active_object
    return bool(ob) and rect_touches(ob, context.region_data.perspective_matrix, context.region.width, context.region.height,
                                     (x - 1, y - 1, x + 1, y + 1))


def others_under(context, x, y):
    """Có mesh khác nào có khung bao nằm dưới con trỏ không."""
    region, r3d = context.region, context.region_data
    for ob in context.visible_objects:
        if ob.type != 'MESH' or ob == context.active_object:
            continue
        pts = [px_of(region, r3d, ob.matrix_world @ Vector(c)) for c in ob.bound_box]
        if any(p is None for p in pts):
            return True
        if min(p.x for p in pts) <= x <= max(p.x for p in pts) and min(p.y for p in pts) <= y <= max(p.y for p in pts):
            return True
    return False


def pick_object(op, context):
    """Alt bấm vào mesh khác: chuyển sang nặn mesh đó (như chọn SubTool)."""
    old = context.active_object
    try:
        bpy.ops.object.transfer_mode('INVOKE_DEFAULT', True)
    except RuntimeError as ex:
        op.report({'WARNING'}, str(ex).strip())
    new = context.view_layer.objects.active
    if new and new != old:
        op.report({'INFO'}, "Đang nặn: " + new.name)
        return True
    return False


class ZBSCULPT_OT_press(bpy.types.Operator):
    """Ghi lại chỗ đặt cọ rồi nhường cho nét nặn của Blender"""
    bl_idname = "zbs.press"
    bl_label = "Đặt cọ"
    bl_options = {'INTERNAL'}

    kind: EnumProperty(items=[(k, k, "") for k in ('DRAW', 'SMOOTH', 'CARVE', 'MASK', 'UNMASK')])

    @classmethod
    def poll(cls, context):
        return view_poll(context) and context.region_data is not None

    def invoke(self, context, event):
        if not is_brush_tool(active_tool(context)):
            return {'PASS_THROUGH'}
        x, y = event.mouse_region_x, event.mouse_region_y
        _press.background = False
        stop_glide()
        mask = self.kind in {'MASK', 'UNMASK'}
        ask_depth(context.region, x, y, stroke=None if mask else context.active_object.session_uid)
        if mask and not V5:
            restore_brush()
            ref = brush_ref(context.tool_settings.sculpt)
            if ref and not ref[2].endswith("/Mask") and activate_brush(('ESSENTIALS', "", BRUSH_LIB + "Mask")):
                _press.brush = ref
        if mask or (self.kind == 'CARVE' and others_under(context, x, y)):
            bpy.ops.zbs.tap('INVOKE_DEFAULT', kind=self.kind)
        return {'PASS_THROUGH'}


class ZBSCULPT_OT_tap(bpy.types.Operator):
    """Theo dõi nét vừa đặt: nếu chỉ là 1 cú chạm thì bỏ chấm đó, chạy lệnh của cú chạm (blur / sharpen mask, đổi SubTool)"""
    bl_idname = "zbs.tap"
    bl_label = "Chạm cọ"
    bl_options = {'INTERNAL'}

    kind: StringProperty()

    def invoke(self, context, event):
        self.at = (event.mouse_x, event.mouse_y)
        self.time = time.perf_counter()
        self.limit = tap_distance(context, event)
        self.timer = context.window_manager.event_timer_add(0.02, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if any(op.bl_idname == STROKE_OP for op in context.window.modal_operators):
            return {'PASS_THROUGH'}
        context.window_manager.event_timer_remove(self.timer)
        restore_brush()
        still = math.dist(self.at, (event.mouse_x, event.mouse_y)) <= self.limit
        if not _press.background and still and time.perf_counter() - self.time < TAP_TIME and context.mode == 'SCULPT':
            self.tapped(context)
        return {'FINISHED', 'PASS_THROUGH'}

    def tapped(self, context):
        if not bpy.ops.ed.undo.poll():
            return
        bpy.ops.ed.undo()                       # bỏ chấm cọ vừa đặt
        if self.kind == 'CARVE':
            if not pick_object(self, context):
                bpy.ops.ed.redo()               # vẫn là mesh đang nặn: trả lại chấm
        elif has_mask(context.active_object) is not False:
            bpy.ops.sculpt.mask_filter('EXEC_DEFAULT', True, filter_type='SMOOTH' if self.kind == 'MASK' else 'SHARPEN')
        context.area.tag_redraw()


# ---------------------------------------------------------------------------------------------------------------------
# Khung chọn: Ctrl (mask) và Ctrl+Shift (ẩn / hiện)
# ---------------------------------------------------------------------------------------------------------------------

def _rects(rects, color):
    verts, tris = [], []
    for x0, y0, x1, y1 in rects:
        n = len(verts)
        verts += [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        tris += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    shader.bind()
    shader.uniform_float("color", color)
    batch_for_shader(shader, 'TRIS', {"pos": verts}, indices=tris).draw(shader)


def _frame(x0, y0, x1, y1, color, t=1):
    _rects([(x0, y0, x1, y0 + t), (x0, y1 - t, x1, y1), (x0, y0, x0 + t, y1), (x1 - t, y0, x1, y1)], color)


def run(op, *args, **kw):
    """Gọi lệnh Blender có ghi undo, gom lỗi thành None."""
    try:
        return op('EXEC_DEFAULT', True, *args, **kw)
    except RuntimeError as ex:
        print("ZBrush Sculpt:", str(ex).strip())
        return None


def click_visibility(ob, alt):
    """Ctrl+Shift bấm vào model: việc cần làm với face set dưới con trỏ."""
    if alt:
        return 'HIDE'
    if is_dyntopo(ob):
        return 'ISOLATE'
    hide = attribute(ob.data, ".hide_poly", bool, 'FACE')
    if hide is None or not hide.any():
        return 'ISOLATE'
    sets = attribute(ob.data, ".sculpt_face_set", np.int32, 'FACE')
    if sets is None or len(sets) != len(hide) or len(np.unique(sets[~hide])) <= 1:
        return 'INVERT'                         # chỉ còn 1 nhóm đang hiện: đảo sang phần còn lại
    return 'HIDE'


class ZBSCULPT_OT_marquee(bpy.types.Operator):
    """Kéo khung mask / ẩn hiện, bấm không kéo thì đảo mask, hiện tất cả, tách face set"""
    bl_idname = "zbs.marquee"
    bl_label = "Khung chọn"
    bl_options = {'BLOCKING'}

    kind: EnumProperty(items=(('MASK', "Mask", ""), ('VIS', "Ẩn / hiện", "")))

    @classmethod
    def poll(cls, context):
        return view_poll(context) and context.region_data is not None and context.active_object is not None

    def invoke(self, context, event):
        tool = active_tool(context)
        if not is_brush_tool(tool) and tool not in GIZMO_TOOLS:
            return {'PASS_THROUGH'}
        _press.background = True
        restore_brush()
        self.a = Vector((event.mouse_region_x, event.mouse_region_y))
        self.b = self.a.copy()
        self.alt = event.alt
        self.limit = tap_distance(context, event)
        self.moved = False
        self.space = False
        self.released = 0.0
        self.timer = None
        ask_depth(context.region, *self.a)
        self.region = context.region.as_pointer()
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.paint, (), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def paint(self):
        region = bpy.context.region
        if not self.moved or self.released or region is None or region.as_pointer() != self.region:
            return
        x0, x1 = sorted((self.a.x, self.b.x))
        y0, y1 = sorted((self.a.y, self.b.y))
        if self.kind == 'MASK':
            color = (0.9, 0.9, 0.9) if self.alt else (0.05, 0.05, 0.05)
        else:
            color = (0.9, 0.15, 0.1) if self.alt else (0.2, 0.85, 0.25)
        gpu.state.blend_set('ALPHA')
        _rects([(x0, y0, x1, y1)], (*color, 0.25))
        _frame(x0, y0, x1, y1, (*color, 0.9))
        gpu.state.blend_set('NONE')

    def close(self, context):
        if self.handle:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, 'WINDOW')
            self.handle = None
        if self.timer:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        context.area.tag_redraw()

    def modal(self, context, event):
        if self.released:                       # chờ khung nhìn vẽ xong để biết trúng model hay nền
            if _probe.waiting and time.perf_counter() - self.released < 0.5:
                context.region.tag_redraw()
                return {'RUNNING_MODAL'}
            self.close(context)
            if self.moved:
                self.box(context)
            else:
                self.click(context)
            return {'FINISHED'}
        if event.type == 'ESC' or (event.type == 'RIGHTMOUSE' and event.value == 'PRESS'):
            self.close(context)
            return {'CANCELLED'}
        if event.type == 'SPACE':
            self.space = event.value != 'RELEASE'
        elif event.type in {'LEFT_ALT', 'RIGHT_ALT'}:
            self.alt = event.value != 'RELEASE'
            context.area.tag_redraw()
        elif event.type == 'MOUSEMOVE':
            at = Vector((event.mouse_region_x, event.mouse_region_y))
            if self.space:
                self.a += at - self.b
            self.b = at
            if (self.b - self.a).length > self.limit:
                self.moved = True
            context.area.tag_redraw()
        elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if self.moved:
                if not stale(context.active_object):
                    self.close(context)
                    self.box(context)
                    return {'FINISHED'}
                x0, y0, x1, y1 = self.rect()
                ask_depth(context.region, x0, y0, x1 - x0 + 1, y1 - y0 + 1)
            self.released = time.perf_counter()
            self.timer = context.window_manager.event_timer_add(0.01, window=context.window)
        return {'RUNNING_MODAL'}

    def click(self, context):
        ob = context.active_object
        on_mesh = over_mesh(context, *self.a)
        if self.kind == 'MASK':
            if not on_mesh:
                run(bpy.ops.paint.mask_flood_fill, mode='INVERT')
            elif has_mask(ob) is not False:
                run(bpy.ops.sculpt.mask_filter, filter_type='SHARPEN' if self.alt else 'SMOOTH')
        elif not on_mesh:
            run(bpy.ops.paint.hide_show_all, action='SHOW')
        else:
            what = click_visibility(ob, self.alt)
            if what == 'INVERT':
                run(bpy.ops.paint.visibility_invert)
            else:                               # INVOKE để Blender tự lấy face set dưới con trỏ
                try:
                    bpy.ops.sculpt.face_set_change_visibility(
                        'INVOKE_DEFAULT', True, mode='TOGGLE' if what == 'ISOLATE' else 'HIDE_ACTIVE')
                except RuntimeError as ex:
                    self.report({'WARNING'}, str(ex).strip())
        context.area.tag_redraw()

    def rect(self):
        x0, x1 = sorted((int(self.a.x), int(self.b.x)))
        y0, y1 = sorted((int(self.a.y), int(self.b.y)))
        return x0, y0, x1, y1

    def box(self, context):
        ob, region = context.active_object, context.region
        x0, y0, x1, y1 = self.rect()
        # Luôn ăn xuyên cả model như ZBrush. "Front faces only" của Blender chỉ xét hướng từng đỉnh: model lồi lõm là lỗ chỗ
        area = dict(xmin=x0, xmax=x1, ymin=y0, ymax=y1, use_front_faces_only=False)
        if stale(ob) and _probe.depth is not None and not see_through(context):
            hit = _probe.depth < 1.0
        else:
            hit = rect_touches(ob, context.region_data.perspective_matrix, region.width, region.height, (x0, y0, x1, y1))
        if self.kind == 'MASK':
            if hit:
                run(bpy.ops.paint.mask_box_gesture, mode='VALUE', value=0.0 if self.alt else 1.0, **area)
            elif has_mask(ob) is not False:
                run(bpy.ops.paint.mask_flood_fill, mode='VALUE', value=0.0)
            elif settings().dynamesh:
                dynamesh(self, context)
        elif not hit:
            run(bpy.ops.paint.visibility_invert)
        elif self.alt:
            run(bpy.ops.paint.hide_show, action='HIDE', area='Inside', **area)
        else:
            run(bpy.ops.paint.hide_show, action='HIDE', area='OUTSIDE', **area)
        context.area.tag_redraw()


def dynamesh(op, context):
    ob = context.active_object
    if multires(ob) or is_dyntopo(ob):
        op.report({'WARNING'}, "DynaMesh không chạy khi đang có Multires hoặc Dyntopo")
        return False
    co = positions(ob.data)
    size = float((co.max(axis=0) - co.min(axis=0)).max()) if len(co) else 0.0
    if size <= 0:
        return False
    ob.data.remesh_mode = 'VOXEL'
    ob.data.remesh_voxel_size = size / settings().dynamesh_res
    if run(bpy.ops.object.voxel_remesh) is None:
        op.report({'WARNING'}, "Không remesh được, xem System Console")
        return False
    op.report({'INFO'}, f"DynaMesh: {len(ob.data.polygons):,} mặt")
    return True


# ---------------------------------------------------------------------------------------------------------------------
# Các phím bấm
# ---------------------------------------------------------------------------------------------------------------------

class _KeyOp:
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return sculpt_poll(context) and context.active_object is not None


class ZBSCULPT_OT_slider(_KeyOp, bpy.types.Operator):
    """Kéo chuột để chỉnh, bấm để nhận, chuột phải để hủy"""
    bl_idname = "zbs.slider"
    bl_label = "Thanh chỉnh cọ"

    prop: EnumProperty(name="Chỉnh", items=(('size', "Draw Size", ""), ('strength', "Intensity", ""), ('hardness', "Focal Shift", "")))

    def invoke(self, context, event):
        brush = "tool_settings.sculpt.brush"
        unified = "tool_settings.sculpt.unified_paint_settings" if V5 else "tool_settings.unified_paint_settings"
        shared = self.prop != 'hardness'
        try:
            bpy.ops.wm.radial_control(
                'INVOKE_DEFAULT', data_path_primary=f"{brush}.{self.prop}",
                data_path_secondary=f"{unified}.{self.prop}" if shared else "",
                use_secondary=f"{unified}.use_unified_{self.prop}" if shared else "",
                rotation_path=f"{brush}.texture_slot.angle", color_path=f"{brush}.cursor_color_add", image_id=brush)
        except RuntimeError as ex:
            self.report({'WARNING'}, str(ex).strip())
            return {'CANCELLED'}
        return {'FINISHED'}


class ZBSCULPT_OT_tool(_KeyOp, bpy.types.Operator):
    """Q: cọ, W: Move, E: Scale, R: Rotate. Gizmo đặt vào giữa phần không bị mask"""
    bl_idname = "zbs.tool"
    bl_label = "Đổi công cụ"

    tool: EnumProperty(name="Công cụ", items=(('builtin.brush', "Draw (cọ)", ""), ('builtin.move', "Move", ""),
                                             ('builtin.scale', "Scale", ""), ('builtin.rotate', "Rotate", "")))

    def execute(self, context):
        gizmo = self.tool in GIZMO_TOOLS
        if gizmo and active_tool(context) not in GIZMO_TOOLS:
            run(bpy.ops.sculpt.set_pivot_position, mode='UNMASKED')
        bpy.ops.wm.tool_set_by_id(name=self.tool, space_type='VIEW_3D')
        return {'FINISHED'}


class ZBSCULPT_OT_symmetry(_KeyOp, bpy.types.Operator):
    """Bật / tắt đối xứng (nhớ các trục đang chọn)"""
    bl_idname = "zbs.symmetry"
    bl_label = "Bật / tắt Symmetry"

    last = "x"

    def execute(self, context):
        mesh = context.active_object.data
        on = "".join(a for a in "xyz" if getattr(mesh, "use_mirror_" + a))
        cls = ZBSCULPT_OT_symmetry
        if on:
            cls.last = on
        for a in "xyz":
            setattr(mesh, "use_mirror_" + a, not on and a in cls.last)
        self.report({'INFO'}, "Symmetry: tắt" if on else "Symmetry: " + cls.last.upper())
        redraw_views(context)
        return {'FINISHED'}


class ZBSCULPT_OT_toggle(_KeyOp, bpy.types.Operator):
    """Bật / tắt 1 thứ trong khung nhìn hoặc cọ"""
    bl_idname = "zbs.toggle"
    bl_label = "Bật / tắt"

    what: EnumProperty(name="Mục", items=(('POLYFRAME', "PolyFrame", ""), ('PERSP', "Perspective", ""), ('FLOOR', "Floor Grid", ""),
                                         ('MASK', "Hiện mask", ""), ('LAZY', "Lazy Mouse", "")))

    def execute(self, context):
        space = context.space_data
        if self.what == 'LAZY':
            brush = context.tool_settings.sculpt.brush
            if not brush:
                return {'CANCELLED'}
            brush.use_smooth_stroke = on = not brush.use_smooth_stroke
            self.report({'INFO'}, "Lazy Mouse: " + ("bật" if on else "tắt"))
        elif space is None or space.type != 'VIEW_3D':
            return {'CANCELLED'}
        elif self.what == 'PERSP':
            r3d = context.region_data or space.region_3d
            bpy.ops.view3d.view_persportho()
            _side_ortho[context.region.as_pointer()] = r3d.view_perspective == 'ORTHO'
        else:
            o = space.overlay
            if self.what == 'POLYFRAME':
                on = not (o.show_overlays and o.show_wireframes)
                o.show_wireframes = o.show_sculpt_face_sets = on
                if on:
                    o.wireframe_threshold = 1.0
            elif self.what == 'FLOOR':
                on = not (o.show_overlays and o.show_floor)
                o.show_floor = o.show_axis_x = o.show_axis_y = on
            else:
                on = not (o.show_overlays and o.show_sculpt_mask)
                o.show_sculpt_mask = on
            if on:
                o.show_overlays = True
        redraw_views(context)
        return {'FINISHED'}


class ZBSCULPT_OT_frame(_KeyOp, bpy.types.Operator):
    """Đưa model vừa khung nhìn. Bấm lần nữa: lấy hết các mesh đang hiện"""
    bl_idname = "zbs.frame"
    bl_label = "Frame"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.region_data is not None

    def execute(self, context):
        r3d = context.region_data
        if r3d.view_perspective == 'CAMERA' or context.space_data.lock_object or context.space_data.lock_cursor:
            bpy.ops.view3d.view_selected('INVOKE_DEFAULT')
            return {'FINISHED'}
        stop_glide()
        r3d.update()
        ob = context.active_object
        _stroke_at.pop(ob.session_uid, None)
        goal = self.fit(r3d, [(visible_positions(ob), ob.matrix_world)])
        if goal and self.at(r3d, goal):
            goal = self.fit(r3d, [(np.array(o.bound_box, dtype=np.float32), o.matrix_world)
                                  for o in context.visible_objects if o.type == 'MESH' and len(o.data.vertices)])
        if not goal:
            return {'CANCELLED'}
        glide_to(context, r3d, *goal)
        return {'FINISHED'}

    @staticmethod
    def at(r3d, goal):
        loc, dist = goal
        return abs(dist / r3d.view_distance - 1) < 0.01 and (loc - r3d.view_location).length < dist * 0.01

    @staticmethod
    def fit(r3d, parts):
        turn = r3d.view_rotation.inverted().to_matrix().to_4x4()
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for co, matrix in parts:
            if len(co):
                m = np.array(turn @ matrix, dtype=np.float32)
                v = co @ m[:3, :3].T + m[:3, 3]
                lo, hi = np.minimum(lo, v.min(axis=0)), np.maximum(hi, v.max(axis=0))
        if not np.isfinite(lo).all() or (hi - lo).max() <= 0:
            return None
        w = r3d.window_matrix
        dist = frame_distance(r3d.is_perspective, w[0][0], w[1][1], lo, hi, r3d.view_distance)
        return r3d.view_rotation @ Vector((lo + hi) * 0.5), dist


class ZBSCULPT_OT_subdiv(_KeyOp, bpy.types.Operator):
    """D: lên 1 mức, Shift+D: xuống 1 mức, Ctrl+D: chia thêm (tự thêm Multires)"""
    bl_idname = "zbs.subdiv"
    bl_label = "Mức chia"

    action: EnumProperty(name="Việc", items=(('UP', "Lên 1 mức", ""), ('DOWN', "Xuống 1 mức", ""), ('DIVIDE', "Divide", "")))

    def execute(self, context):
        ob = context.active_object
        mod = multires(ob)
        if self.action == 'DIVIDE':
            if is_dyntopo(ob):
                self.report({'WARNING'}, "Tắt Dyntopo trước rồi mới Divide được")
                return {'CANCELLED'}
            if mod is None:
                mod = ob.modifiers.new("Multires", 'MULTIRES')
                if mod is None:
                    self.report({'WARNING'}, "Không thêm được Multires cho object này")
                    return {'CANCELLED'}
            mod.sculpt_levels = mod.total_levels
            if run(bpy.ops.object.multires_subdivide, modifier=mod.name, mode='CATMULL_CLARK') is None:
                self.report({'WARNING'}, "Không Divide được, xem System Console")
                return {'CANCELLED'}
            mod.sculpt_levels = mod.levels = mod.total_levels
        elif mod is None:
            self.report({'INFO'}, "Chưa có mức chia nào. Bấm Ctrl+D để Divide")
            return {'CANCELLED'}
        else:
            level = mod.sculpt_levels + (1 if self.action == 'UP' else -1)
            if 0 <= level <= mod.total_levels:
                mod.sculpt_levels = level
        self.report({'INFO'}, f"SDiv {mod.sculpt_levels + 1} / {mod.total_levels + 1}")
        redraw_views(context)
        return {'FINISHED'}


class ZBSCULPT_OT_mask(_KeyOp, bpy.types.Operator):
    """Lệnh mask, polygroup và ẩn / hiện"""
    bl_idname = "zbs.mask"
    bl_label = "Mask / Polygroup"

    action: EnumProperty(name="Việc", items=(
        ('ALL', "Mask hết", ""), ('INVERT', "Đảo mask", ""), ('CLEAR', "Xóa mask", ""), ('BLUR', "Làm mờ mask", ""),
        ('SHARPEN', "Làm nét mask", ""), ('GROUP', "Mask thành polygroup", "Có mask: phần mask thành face set mới rồi xóa mask. Không mask: phần đang hiện thành 1 face set"),
        ('GROW_VIS', "Nới phần đang hiện", ""), ('SHRINK_VIS', "Co phần đang hiện", ""), ('SHOW', "Hiện tất cả", "")))

    def execute(self, context):
        a = self.action
        if a == 'GROUP':
            if has_mask(context.active_object) is False:
                run(bpy.ops.sculpt.face_sets_create, mode='VISIBLE')
            else:
                run(bpy.ops.sculpt.face_sets_create, mode='MASKED')
                run(bpy.ops.paint.mask_flood_fill, mode='VALUE', value=0.0)
        elif a in {'BLUR', 'SHARPEN'}:
            run(bpy.ops.sculpt.mask_filter, filter_type='SMOOTH' if a == 'BLUR' else 'SHARPEN')
        elif a == 'INVERT':
            run(bpy.ops.paint.mask_flood_fill, mode='INVERT')
        elif a in {'ALL', 'CLEAR'}:
            run(bpy.ops.paint.mask_flood_fill, mode='VALUE', value=1.0 if a == 'ALL' else 0.0)
        elif a == 'SHOW':
            run(bpy.ops.paint.hide_show_all, action='SHOW')
        else:
            run(bpy.ops.paint.visibility_filter, action='GROW' if a == 'GROW_VIS' else 'SHRINK')
        redraw_views(context)
        return {'FINISHED'}


class ZBSCULPT_OT_color(_KeyOp, bpy.types.Operator):
    """C: lấy màu dưới con trỏ, V: đổi màu chính / phụ"""
    bl_idname = "zbs.color"
    bl_label = "Màu"

    action: EnumProperty(name="Việc", items=(('PICK', "Lấy màu dưới con trỏ", ""), ('FLIP', "Đổi màu chính / phụ", "")))

    def invoke(self, context, event):
        op = bpy.ops.paint.brush_colors_flip if self.action == 'FLIP' else bpy.ops.paint.sample_color if V5 else bpy.ops.sculpt.sample_color
        try:
            op('INVOKE_DEFAULT')
        except RuntimeError as ex:
            self.report({'INFO'}, str(ex).strip())
            return {'CANCELLED'}
        return {'FINISHED'}


class ZBSCULPT_OT_dynamesh(_KeyOp, bpy.types.Operator):
    """Remesh lại model theo Resolution"""
    bl_idname = "zbs.dynamesh"
    bl_label = "Remesh"

    def execute(self, context):
        done = dynamesh(self, context)
        redraw_views(context)
        return {'FINISHED'} if done else {'CANCELLED'}


class ZBSCULPT_OT_quick(_KeyOp, bpy.types.Operator):
    """Mở bảng cọ nhanh tại con trỏ"""
    bl_idname = "zbs.quick"
    bl_label = "Quick Menu"

    def invoke(self, context, event):
        bpy.ops.wm.call_panel('INVOKE_DEFAULT', name=ZBSCULPT_PT_quick.__name__, keep_open=True)
        return {'FINISHED'}


def redraw_views(context):
    for area in context.screen.areas:
        if area.type == 'VIEW_3D':
            area.tag_redraw()


# ---------------------------------------------------------------------------------------------------------------------
# Bảng cọ: B rồi gõ 2 chữ (B S T = Standard...), phím số = cọ tự gán
# ---------------------------------------------------------------------------------------------------------------------

BRUSHES = (                             # (2 chữ, tên kiểu ZBrush, cọ của Blender)
    ("BL", "Blob", "Blob"),
    ("BO", "Boundary", "Boundary"),
    ("CB", "ClayBuildup", "Clay Strips"),
    ("CL", "Clay", "Clay"),
    ("CT", "ClayTubes", "Clay Thumb"),
    ("CR", "Crease", "Crease Polish"),
    ("CH", "ClothHook", "Drag Cloth"),
    ("CI", "ClothInflate", "Inflate Cloth"),
    ("CP", "ClothPinch", "Pinch Folds Cloth"),
    ("CW", "ClothTwister", "Bend/Twist Cloth"),
    ("DS", "DamStandard", "Crease Sharp"),
    ("DR", "Draw Sharp", "Draw Sharp"),
    ("DE", "Density", "Density"),
    ("FL", "Flatten", "Flatten/Contrast"),
    ("FI", "Fill", "Fill/Deepen"),
    ("FS", "Face Set", "Face Set Paint"),
    ("HP", "hPolish", "Scrape/Fill"),
    ("IN", "Inflat", "Inflate/Deflate"),
    ("LA", "Layer", "Layer"),
    ("MV", "Move", "Grab"),
    ("ME", "Move Elastic", "Elastic Grab"),
    ("MP", "mPolish", "Scrape Multiplane"),
    ("MA", "MaskPen", "Mask"),
    ("NU", "Nudge", "Nudge"),
    ("PI", "Pinch", "Pinch/Magnify"),
    ("PL", "Planar", "Plateau"),
    ("PA", "Paint", "Paint Soft"),
    ("PH", "Paint Hard", "Paint Hard"),
    ("PO", "Pose", "Pose"),
    ("RE", "Relax", "Relax Slide"),
    ("ST", "Standard", "Draw"),
    ("SH", "SnakeHook", "Snake Hook"),
    ("SM", "Smooth", "Smooth"),
    ("SR", "Smear", "Smear"),
    ("SP", "Spiral", "Twist"),
    ("TD", "TrimDynamic", "Trim"),
    ("TH", "Thumb", "Thumb"),
)
DIGITS = {n: str(i) for i, n in enumerate(('ONE', 'TWO', 'THREE', 'FOUR', 'FIVE', 'SIX', 'SEVEN', 'EIGHT', 'NINE'), 1)}
DIGITS.update({'NUMPAD_%d' % i: str(i) for i in range(1, 10)})


def pick_brush(context, ref):
    if not activate_brush(ref):
        return False
    if active_tool(context) != 'builtin.brush':
        bpy.ops.wm.tool_set_by_id(name='builtin.brush', space_type='VIEW_3D')
        activate_brush(ref)
    redraw_views(context)
    return True


class ZBSCULPT_OT_brushes(_KeyOp, bpy.types.Operator):
    """B rồi gõ 2 chữ để lấy cọ (B S T, B C B, B M V...). Rê vào cọ rồi bấm số 1-9 để gán phím. Space: bảng cọ của Blender"""
    bl_idname = "zbs.brushes"
    bl_label = "Bảng cọ"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.region is not None and context.region.type == 'WINDOW' and context.region_data is not None

    def invoke(self, context, event):
        self.typed = ""
        self.hover = None
        self.region = context.region.as_pointer()
        self.cells, self.box = self.layout_cells(context, event.mouse_region_x, event.mouse_region_y)
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self.paint, (), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def layout_cells(self, context, mx, my):
        u = context.preferences.system.ui_scale
        self.font = 12 * u
        w, h, pad, cols = 150 * u, 21 * u, 10 * u, 4
        rows = math.ceil(len(BRUSHES) / cols)
        width, height = w * cols + pad * 2, h * rows + pad * 2 + 24 * u
        region = context.region
        x0 = min(max(mx - width / 2, 4), max(region.width - width - 4, 4))
        y1 = max(min(my + height / 2, region.height - 4), min(height + 4, region.height - 4))
        cells = []
        for i, (code, name, asset) in enumerate(sorted(BRUSHES)):
            c, r = divmod(i, rows)
            x, y = x0 + pad + c * w, y1 - pad - 24 * u - (r + 1) * h
            cells.append(((x, y, x + w, y + h), code, name, asset))
        return cells, (x0, y1 - height, x0 + width, y1)

    def paint(self):
        region = bpy.context.region
        if region is None or region.as_pointer() != self.region:
            return
        s = self.font
        gpu.state.blend_set('ALPHA')
        x0, y0, x1, y1 = self.box
        _rects([self.box], (0.10, 0.10, 0.11, 0.93))
        _frame(x0, y0, x1, y1, (0.9, 0.5, 0.1, 0.9))
        brush = bpy.context.tool_settings.sculpt.brush
        for i, ((cx0, cy0, cx1, cy1), code, _name, asset) in enumerate(self.cells):
            if i == self.hover and code.startswith(self.typed):
                _rects([(cx0, cy0, cx1 - 4, cy1)], (0.9, 0.5, 0.1, 0.45))
            elif brush and brush.name == asset:
                _rects([(cx0, cy0, cx1 - 4, cy1)], (1, 1, 1, 0.12))
        # vẽ chữ sau cùng: blf tắt chế độ trong suốt của lần vẽ kế tiếp
        blf.size(0, s)
        self.text(x0 + s, y1 - s * 1.8, f"Cọ: B {' '.join(self.typed)}_    gõ 2 chữ hoặc bấm chuột    1-9: gán phím    Space: tất cả cọ", (0.75, 0.75, 0.75, 1))
        slots = {v["id"]: k for k, v in _slots.items()}
        for (cx0, cy0, cx1, _cy1), code, name, asset in self.cells:
            a = 1.0 if code.startswith(self.typed) else 0.22
            y = cy0 + s * 0.45
            self.text(cx0 + s * 0.4, y, code, (1.0, 0.62, 0.2, a))
            self.text(cx0 + s * 2.6, y, name, (0.95, 0.95, 0.95, a))
            slot = slots.get(BRUSH_LIB + asset)
            if slot:
                self.text(cx1 - s * 1.6, y, slot, (0.4, 0.85, 1.0, a))
        gpu.state.blend_set('NONE')

    @staticmethod
    def text(x, y, value, color):
        blf.position(0, x, y, 0)
        blf.color(0, *color)
        blf.draw(0, value)

    def close(self, context):
        if self.handle:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle, 'WINDOW')
            self.handle = None
        context.area.tag_redraw()

    def choose(self, context, cell):
        self.close(context)
        _rect, _code, name, asset = cell
        if pick_brush(context, ('ESSENTIALS', "", BRUSH_LIB + asset)):
            self.report({'INFO'}, f"Cọ: {name} ({asset})" if name != asset else f"Cọ: {name}")
            return {'FINISHED'}
        self.report({'WARNING'}, f"Không tìm thấy cọ {asset}")
        return {'CANCELLED'}

    def modal(self, context, event):
        if event.type == 'MOUSEMOVE':
            x, y = event.mouse_region_x, event.mouse_region_y
            hover = next((i for i, (r, *_rest) in enumerate(self.cells) if r[0] <= x <= r[2] and r[1] <= y <= r[3]), None)
            if hover != self.hover:
                self.hover = hover
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.value != 'PRESS':
            return {'RUNNING_MODAL'}
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            self.close(context)
            return {'CANCELLED'}
        if event.type == 'LEFTMOUSE':
            if self.hover is not None:
                return self.choose(context, self.cells[self.hover])
            self.close(context)
            return {'CANCELLED'}
        if event.type in {'SPACE', 'RET', 'NUMPAD_ENTER'}:
            self.close(context)
            bpy.ops.wm.call_asset_shelf_popover('INVOKE_DEFAULT', name="VIEW3D_AST_brush_sculpt")
            return {'FINISHED'}
        if event.type == 'BACK_SPACE':
            self.typed = self.typed[:-1]
        elif event.type in DIGITS and self.hover is not None:
            _rect, _code, name, asset = self.cells[self.hover]
            set_slot(DIGITS[event.type], name, ('ESSENTIALS', "", BRUSH_LIB + asset))
        elif len(event.type) == 1:
            left = [c for c in self.cells if c[1].startswith(self.typed + event.type)]
            if left:
                self.typed += event.type
                if len(self.typed) == 2:
                    return self.choose(context, left[0])
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self.close(context)


def set_slot(digit, name, ref):
    for k in [k for k, v in _slots.items() if v["id"] == ref[2] and v.get("lib", "") == ref[1]]:
        del _slots[k]
    _slots[digit] = {"name": name, "type": ref[0], "lib": ref[1], "id": ref[2]}
    _save()


class ZBSCULPT_OT_slot(_KeyOp, bpy.types.Operator):
    """Lấy cọ đã gán vào phím số (gán: B, rê vào cọ, bấm số. Hoặc nút Gán trong bảng)"""
    bl_idname = "zbs.slot"
    bl_label = "Cọ theo phím số"

    digit: StringProperty()

    def invoke(self, context, event):
        v = _slots.get(self.digit or DIGITS.get(event.type, ""))
        if not v:
            return {'PASS_THROUGH'}
        if pick_brush(context, (v["type"], v.get("lib", ""), v["id"])):
            self.report({'INFO'}, "Cọ: " + v["name"])
        return {'FINISHED'}


class ZBSCULPT_OT_slot_edit(_KeyOp, bpy.types.Operator):
    """Gán cọ đang cầm vào phím số này. Ctrl bấm: bỏ gán"""
    bl_idname = "zbs.slot_edit"
    bl_label = "Gán cọ"

    digit: StringProperty()

    def invoke(self, context, event):
        sculpt = context.tool_settings.sculpt
        ref = brush_ref(sculpt)
        if event.ctrl:
            _slots.pop(self.digit, None)
            _save()
        elif ref:
            set_slot(self.digit, sculpt.brush.name, ref)
        return {'FINISHED'}


# ---------------------------------------------------------------------------------------------------------------------
# Keymap
# ---------------------------------------------------------------------------------------------------------------------

SMOOTH = {"brush_toggle": 'SMOOTH'} if V5 else {"mode": 'SMOOTH'}
MASK = {"brush_toggle": 'MASK'} if V5 else {}

# Thứ tự trong bảng = thứ tự Blender xét. Mỗi tổ hợp chuột trái có 3 dòng: ghi chỗ bấm → nét nặn gốc (trúng mesh) → lệnh ngoài nền.
MOUSE = (
    ("zbs.press", 'LEFTMOUSE', "", {"kind": 'DRAW'}),
    (STROKE_OP, 'LEFTMOUSE', "", {}),
    ("zbs.canvas", 'LEFTMOUSE', "", {}),
    ("zbs.press", 'LEFTMOUSE', "s", {"kind": 'SMOOTH'}),
    (STROKE_OP, 'LEFTMOUSE', "s", SMOOTH),
    ("zbs.canvas", 'LEFTMOUSE', "s", {}),
    ("zbs.press", 'LEFTMOUSE', "a", {"kind": 'CARVE'}),
    (STROKE_OP, 'LEFTMOUSE', "a", {"mode": 'INVERT'}),
    ("zbs.canvas", 'LEFTMOUSE', "a", {}),
    ("zbs.press", 'LEFTMOUSE', "c", {"kind": 'MASK'}),
    (STROKE_OP, 'LEFTMOUSE', "c", MASK),
    ("zbs.marquee", 'LEFTMOUSE', "c", {"kind": 'MASK'}),
    ("zbs.press", 'LEFTMOUSE', "ca", {"kind": 'UNMASK'}),
    (STROKE_OP, 'LEFTMOUSE', "ca", {"mode": 'INVERT', **MASK}),
    ("zbs.marquee", 'LEFTMOUSE', "ca", {"kind": 'MASK'}),
    ("zbs.marquee", 'LEFTMOUSE', "cs", {"kind": 'VIS'}),
    ("zbs.marquee", 'LEFTMOUSE', "csa", {"kind": 'VIS'}),
    ("zbs.right", 'RIGHTMOUSE', "", {}),
    ("zbs.right", 'RIGHTMOUSE', "s", {}),
    ("zbs.right", 'RIGHTMOUSE', "a", {}),
    ("zbs.right", 'RIGHTMOUSE', "c", {}),
)

# (nhóm, tên, lệnh, phím, phím bổ trợ, tham số, bật sẵn)
KEYS = (
    ("Cọ", "Bảng cọ, gõ tiếp 2 chữ", "zbs.brushes", 'B', "", {}, True),
    ("Cọ", "Quick Menu", "zbs.quick", 'SPACE', "", {}, True),
    ("Cọ", "Draw Size", "zbs.slider", 'S', "", {"prop": 'size'}, True),
    ("Cọ", "Z Intensity", "zbs.slider", 'U', "", {"prop": 'strength'}, True),
    ("Cọ", "RGB Intensity", "zbs.slider", 'I', "", {"prop": 'strength'}, True),
    ("Cọ", "Focal Shift", "zbs.slider", 'O', "", {"prop": 'hardness'}, True),
    ("Cọ", "Symmetry", "zbs.symmetry", 'X', "", {}, True),
    ("Cọ", "Lazy Mouse", "zbs.toggle", 'L', "", {"what": 'LAZY'}, True),
    ("Cọ", "Lấy màu dưới con trỏ", "zbs.color", 'C', "", {"action": 'PICK'}, True),
    ("Cọ", "Đổi màu chính / phụ", "zbs.color", 'V', "", {"action": 'FLIP'}, True),
    ("Công cụ", "Draw (cọ)", "zbs.tool", 'Q', "", {"tool": 'builtin.brush'}, True),
    ("Công cụ", "Move", "zbs.tool", 'W', "", {"tool": 'builtin.move'}, True),
    ("Công cụ", "Scale", "zbs.tool", 'E', "", {"tool": 'builtin.scale'}, True),
    ("Công cụ", "Rotate", "zbs.tool", 'R', "", {"tool": 'builtin.rotate'}, True),
    ("Khung nhìn", "Frame", "zbs.frame", 'F', "", {}, True),
    ("Khung nhìn", "Perspective", "zbs.toggle", 'P', "", {"what": 'PERSP'}, True),
    ("Khung nhìn", "Floor Grid", "zbs.toggle", 'P', "s", {"what": 'FLOOR'}, True),
    ("Khung nhìn", "PolyFrame", "zbs.toggle", 'F', "s", {"what": 'POLYFRAME'}, True),
    ("Mức chia", "Lên 1 mức", "zbs.subdiv", 'D', "", {"action": 'UP'}, True),
    ("Mức chia", "Xuống 1 mức", "zbs.subdiv", 'D', "s", {"action": 'DOWN'}, True),
    ("Mức chia", "Divide", "zbs.subdiv", 'D', "c", {"action": 'DIVIDE'}, True),
    ("Mask, polygroup", "Mask hết", "zbs.mask", 'A', "c", {"action": 'ALL'}, True),
    ("Mask, polygroup", "Đảo mask", "zbs.mask", 'I', "c", {"action": 'INVERT'}, True),
    ("Mask, polygroup", "Ẩn / hiện màu mask", "zbs.toggle", 'H', "c", {"what": 'MASK'}, True),
    ("Mask, polygroup", "Mask thành polygroup", "zbs.mask", 'W', "c", {"action": 'GROUP'}, True),
    ("Mask, polygroup", "Nới phần đang hiện", "zbs.mask", 'X', "cs", {"action": 'GROW_VIS'}, True),
    ("Mask, polygroup", "Co phần đang hiện (trùng Save As)", "zbs.mask", 'S', "cs", {"action": 'SHRINK_VIS'}, False),
    ("Mask, polygroup", "Hiện tất cả", "zbs.mask", 'A', "cs", {"action": 'SHOW'}, True),
)

_items = []                             # [(keymap, item, bật sẵn)]
_key_items = []                         # item ứng với từng dòng KEYS


def _mods(m):
    return {"ctrl": "c" in m, "shift": "s" in m, "alt": "a" in m}


def _register_keys():
    wm = bpy.context.window_manager
    config = wm.keyconfigs.addon
    if not config:                              # chạy nền
        return
    km = config.keymaps.new(name='Sculpt', space_type='EMPTY')

    def add(op, key, mods, props, on=True):
        native = op == STROKE_OP
        item = km.keymap_items.new("sculpt.brush_stroke" if native else op, key, 'PRESS', **_mods(mods))
        for name, value in props.items():
            setattr(item.properties, name, value)
        if native:
            item.properties.ignore_background_click = True
        item.active = on
        _items.append((km, item, on))
        return item

    # Blender chèn từng item của addon lên đầu keymap nên item thêm sau được xét trước → thêm từ dưới lên
    for digit_key, digit in reversed(DIGITS.items()):
        if not digit_key.startswith('NUMPAD'):
            add("zbs.slot", digit_key, "", {"digit": digit})
    keys = [add(op, key, mods, props, on) for _g, _n, op, key, mods, props, on in reversed(KEYS)]
    _key_items.extend(reversed(keys))
    for op, key, mods, props in reversed(MOUSE):
        add(op, key, mods, props)
    _apply_enabled()


def _unregister_keys():
    for km, item, _on in _items:
        try:
            km.keymap_items.remove(item)
        except (ReferenceError, RuntimeError):
            pass
    _items.clear()
    _key_items.clear()


def _apply_enabled():
    """Lệnh của addon tự nhường khi tắt (poll). Nét nặn gốc thì không, nên phải tắt hẳn dòng phím."""
    wm = bpy.context.window_manager
    on = settings().enabled
    wm.keyconfigs.update()
    for _km, item, default in _items:
        if item.idname == "sculpt.brush_stroke":
            item.active = on and default
    wm.keyconfigs.update()


def user_items(context):
    """Dòng phím trong keymap người dùng ứng với từng dòng KEYS (chỗ user sửa phím)."""
    user = context.window_manager.keyconfigs.user
    km = user.keymaps.get('Sculpt') if user else None
    if km is None or not _key_items:
        return [None] * len(KEYS)
    addon_km = _items[0][0]
    return [km.keymap_items.find_match(addon_km, item) for item in _key_items]


# ---------------------------------------------------------------------------------------------------------------------
# Giao diện
# ---------------------------------------------------------------------------------------------------------------------

MOUSE_HELP = (
    ("Trên model", (
        ("Kéo", "Nặn"), ("Alt kéo", "Nặn ngược (Zsub)"), ("Shift kéo", "Smooth"),
        ("Ctrl kéo", "Vẽ mask"), ("Ctrl Alt kéo", "Xóa bớt mask"),
        ("Ctrl bấm", "Làm mờ mask"), ("Ctrl Alt bấm", "Làm nét mask"),
        ("Ctrl Shift bấm", "Tách / ẩn polygroup"), ("Alt bấm mesh khác", "Đổi sang nặn mesh đó"))),
    ("Ngoài nền trống", (
        ("Kéo", "Xoay"), ("Shift kéo", "Xoay, bắt thẳng 90°"), ("Shift, nhả Shift, kéo", "Lăn nghiêng"),
        ("Alt kéo", "Pan"), ("Alt, nhả Alt, kéo", "Zoom"),
        ("Ctrl kéo trúng model", "Khung mask (Alt: bỏ mask)"), ("Ctrl kéo ra nền", "Xóa mask / DynaMesh"), ("Ctrl bấm", "Đảo mask"),
        ("Ctrl Shift kéo", "Chỉ hiện phần trong khung (Alt: ẩn)"), ("Ctrl Shift kéo ra nền", "Đảo phần ẩn / hiện"),
        ("Ctrl Shift bấm", "Hiện tất cả"))),
    ("Chuột phải, ở đâu cũng được", (
        ("Kéo", "Xoay"), ("Alt kéo", "Pan"), ("Ctrl kéo", "Zoom"), ("Bấm", "Quick Menu"))),
)


def _fold(layout, owner, prop, text):
    box = layout.box()
    row = box.row()
    on = getattr(owner, prop)
    row.prop(owner, prop, text=text, icon='DOWNARROW_HLT' if on else 'RIGHTARROW', emboss=False)
    return box if on else None


def draw_zbrush_sculpt_ui(layout, context):
    s = settings()
    row = layout.row()
    row.scale_y = 1.4
    row.prop(s, "enabled", text="Kiểu ZBrush: đang bật" if s.enabled else "Kiểu ZBrush: đang tắt", toggle=True,
             icon='CHECKMARK' if s.enabled else 'X')
    inputs = context.preferences.inputs
    if inputs.use_mouse_emulate_3_button:
        col = layout.column(align=True)
        col.alert = True
        col.label(text="Emulate 3 Button Mouse đang bật,", icon='ERROR')
        col.label(text="Alt + chuột trái sẽ không chạy đúng")
        col.prop(inputs, "use_mouse_emulate_3_button")
    if context.mode != 'SCULPT':
        layout.label(text="Vào Sculpt Mode để dùng", icon='INFO')

    body = layout.column()
    body.active = s.enabled
    box = _fold(body, s, "show_view", "Di chuyển khung nhìn")
    if box:
        col = box.column(align=True)
        col.row(align=True).prop(s, "orbit_style", expand=True)
        col.prop(s, "orbit_speed", slider=True)
        col = box.column(align=True)
        col.label(text="Tâm xoay:")
        col.prop(s, "pivot", text="")
        col = box.column(align=True)
        col.prop(s, "zoom_speed", slider=True)
        col.prop(s, "zoom_invert")
        col.prop(s, "zoom_to_mouse")
        col.prop(s, "quick_menu")

    box = body.box()
    row = box.row(align=True)
    row.prop(s, "dynamesh", toggle=True)
    row.prop(s, "dynamesh_res", text="Res")
    box.operator("zbs.dynamesh", icon='MOD_REMESH')

    box = body.box()
    box.label(text="Phím số: bấm để gán cọ đang cầm")
    grid = box.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
    for i in range(1, 10):
        v = _slots.get(str(i))
        grid.operator("zbs.slot_edit", text=f"{i}  {v['name']}" if v else f"{i}", depress=bool(v)).digit = str(i)

    box = _fold(body, s, "show_keys", "Bảng phím")
    if box:
        for title, rows in MOUSE_HELP:
            col = box.column(align=True)
            col.label(text=title, icon='MOUSE_LMB' if title != MOUSE_HELP[2][0] else 'MOUSE_RMB')
            for keys, what in rows:
                split = col.split(factor=0.45)
                split.label(text=keys)
                split.label(text=what)
        group = None
        for (title, name, *_rest), item in zip(KEYS, user_items(context)):
            if title != group:
                group = title
                col = box.column(align=True)
                col.label(text=title, icon='KEYINGSET')
            if item is None:
                continue
            split = col.split(factor=0.55, align=True)
            row = split.row(align=True)
            row.prop(item, "active", text="")
            row.label(text=name)
            split.prop(item, "type", text="", full_event=True)


class ZBSCULPT_PT_panel(bpy.types.Panel):
    bl_label = "ZBrush Sculpt"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "ZBrush"

    def draw(self, context):
        draw_zbrush_sculpt_ui(self.layout, context)


class ZBSCULPT_PT_quick(bpy.types.Panel):
    """Quick Menu tại con trỏ (Space / chuột phải)"""
    bl_label = "Quick Menu"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_ui_units_x = 13

    def draw(self, context):
        layout = self.layout
        ts = context.tool_settings
        brush = ts.sculpt.brush
        s = settings()
        mesh = context.active_object.data
        if brush:
            ups = ts.sculpt.unified_paint_settings if V5 else ts.unified_paint_settings
            row = layout.row(align=True)
            row.label(text=brush.name, icon='BRUSH_DATA')
            row.operator("wm.call_asset_shelf_popover", text="Đổi cọ").name = "VIEW3D_AST_brush_sculpt"
            col = layout.column(align=True)
            size = ups if ups.use_unified_size else brush
            row = col.row(align=True)
            scene = "unprojected_size" if V5 else "unprojected_radius"
            row.prop(size, scene if size.use_locked_size == 'SCENE' else "size", text="Draw Size", slider=True)
            row.prop(brush, "use_pressure_size", text="")
            row = col.row(align=True)
            row.prop(ups if ups.use_unified_strength else brush, "strength", text="Z Intensity", slider=True)
            row.prop(brush, "use_pressure_strength", text="")
            col.prop(brush, "hardness", text="Focal Shift", slider=True)
            cap = brush.sculpt_capabilities
            if cap.has_auto_smooth:
                col.prop(brush, "auto_smooth_factor", text="Auto Smooth", slider=True)
            if cap.has_direction:
                layout.row(align=True).prop(brush, "direction", expand=True)
            row = layout.row(align=True)
            row.prop(brush, "use_smooth_stroke", text="Lazy Mouse", toggle=True)
            row.prop(brush, "use_frontface", text="Chỉ mặt trước", toggle=True)
            if brush.use_smooth_stroke:
                layout.prop(brush, "smooth_stroke_radius", text="Lazy Radius", slider=True)
        row = layout.row(align=True)
        row.label(text="Symmetry")
        for a in "xyz":
            row.prop(mesh, "use_mirror_" + a, text=a.upper(), toggle=True)
        row = layout.row(align=True)
        for a, text in (('INVERT', "Đảo"), ('BLUR', "Mờ"), ('SHARPEN', "Nét"), ('CLEAR', "Xóa")):
            row.operator("zbs.mask", text=text + " mask" if a == 'INVERT' else text).action = a
        row = layout.row(align=True)
        for a, text in (('DOWN', "SDiv -"), ('UP', "SDiv +"), ('DIVIDE', "Divide")):
            row.operator("zbs.subdiv", text=text).action = a
        row = layout.row(align=True)
        row.prop(s, "dynamesh", toggle=True)
        row.prop(s, "dynamesh_res", text="Res")


def _draw_header(self, context):
    if context.mode == 'SCULPT':
        self.layout.prop(settings(), "enabled", text="ZBrush", toggle=True, icon='SCULPTMODE_HLT')


# ---------------------------------------------------------------------------------------------------------------------

classes = (
    ZBSCULPT_PG_settings,
    ZBSCULPT_OT_canvas,
    ZBSCULPT_OT_right,
    ZBSCULPT_OT_press,
    ZBSCULPT_OT_tap,
    ZBSCULPT_OT_marquee,
    ZBSCULPT_OT_slider,
    ZBSCULPT_OT_tool,
    ZBSCULPT_OT_symmetry,
    ZBSCULPT_OT_toggle,
    ZBSCULPT_OT_frame,
    ZBSCULPT_OT_subdiv,
    ZBSCULPT_OT_mask,
    ZBSCULPT_OT_color,
    ZBSCULPT_OT_dynamesh,
    ZBSCULPT_OT_quick,
    ZBSCULPT_OT_brushes,
    ZBSCULPT_OT_slot,
    ZBSCULPT_OT_slot_edit,
    ZBSCULPT_PT_quick,
    ZBSCULPT_PT_panel,
)


@bpy.app.handlers.persistent
def _forget(*_args):
    """Mở file khác: con trỏ khung nhìn và điểm nặn cũ không còn đúng."""
    stop_glide()
    _stroke_at.clear()
    _side_ortho.clear()
    _probe.waiting = False
    _press.brush = None


@bpy.app.handlers.persistent
def _reload_settings(*_args):
    _load()


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.zbrush_sculpt = PointerProperty(type=ZBSCULPT_PG_settings)
    _load()
    _register_keys()
    if not bpy.app.background:
        _handles.append(bpy.types.SpaceView3D.draw_handler_add(_read_depth, (), 'WINDOW', 'POST_VIEW'))
    bpy.types.VIEW3D_HT_header.append(_draw_header)
    bpy.app.handlers.load_pre.append(_forget)
    bpy.app.handlers.load_post.append(_reload_settings)


def unregister():
    stop_glide()
    if _forget in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_forget)
    if _reload_settings in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_reload_settings)
    bpy.types.VIEW3D_HT_header.remove(_draw_header)
    for h in _handles:
        bpy.types.SpaceView3D.draw_handler_remove(h, 'WINDOW')
    _handles.clear()
    _unregister_keys()
    del bpy.types.WindowManager.zbrush_sculpt
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
