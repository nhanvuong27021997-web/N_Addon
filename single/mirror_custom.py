bl_info = {
    "name": "Mirror Custom (Mirror theo trục tùy chỉnh)",
    "author": "N_Addons",
    "version": (1, 0, 1),
    "blender": (4, 0, 0),
    "location": "View3D > Object / Mesh / Curve... > Mirror > X / Y / Z Custom",
    "description": "Thêm X / Y / Z Custom vào menu Mirror gốc: lật theo trục Smart Pivot (Alt+Q), "
                   "trục tự tạo, hoặc trục lấy từ cạnh / mặt / object",
    "category": "3D View",
}

"""Mirror Custom.

Menu Mirror gốc chỉ có X / Y / Z của Global và Local. Addon thêm ngay bên dưới:

    Trục: <đang dùng trục nào>
    X Custom / Y Custom / Z Custom
    Lấy trục từ vùng chọn
    Bỏ trục đã lấy                 (chỉ hiện khi đã lấy trục)

Trục Custom là 1 trong 2 thứ, cái nào đặt SAU thì dùng cái đó:
  1. Trục đã lấy: hướng + VỊ TRÍ của cạnh / mặt / điểm đang chọn (Edit Mode) hoặc của object active (Object Mode).
     Lật qua đúng chỗ đó. Lưu theo Scene, có 3 vạch X Y Z vẽ trong khung nhìn.
  2. Transform Orientation đang bật (khác Global / Local), vd SmartPivot_Temp của Smart Pivot.
     Orientation chỉ có hướng, không có vị trí → lật quanh Pivot Point, y như X Global / X Local.

Phần lật do lệnh `transform.mirror` của Blender làm nên chạy với mọi loại object. Addon chỉ bù 2 chỗ lệnh gốc bỏ sót:
mặt bị lộn trong ra ngoài (Edit Mode) và object xoay kiểu Axis Angle bị lật sai.
"""

import blf
import bmesh
import bpy
import gpu
from bpy.props import BoolProperty, EnumProperty, FloatVectorProperty, PointerProperty, StringProperty
from bpy.types import Operator, PropertyGroup
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector

AXES = ('X', 'Y', 'Z')
TEMP_NAME = "MirrorCustom_Temp"
NO_AXIS = "Chưa có trục: bật Smart Pivot (Alt+Q) hoặc bấm Lấy trục từ vùng chọn"


# =====================================================================
# Trục đang dùng
# =====================================================================
class MIRRORCUSTOM_PG_axis(PropertyGroup):
    """Trục đã lấy (hệ tọa độ thế giới)."""
    is_set: BoolProperty(options={'HIDDEN'})
    origin: FloatVectorProperty(size=3, subtype='TRANSLATION', options={'HIDDEN'})
    rotation: FloatVectorProperty(size=4, subtype='QUATERNION', default=(1, 0, 0, 0), options={'HIDDEN'})
    source: StringProperty(options={'HIDDEN'})
    # orientation tùy chỉnh đang bật lúc lấy trục → khác đi nghĩa là user vừa đặt trục mới hơn
    seen: StringProperty(options={'HIDDEN'})


def _slot(context):
    return context.scene.transform_orientation_slots[0]


def _signature(slot):
    """Dấu vết của orientation tự tạo đang bật ('' nếu đang dùng loại có sẵn)."""
    custom = slot.custom_orientation
    if custom is None:
        return ""
    return custom.name + "|" + ",".join(f"{v:.5f}" for row in custom.matrix for v in row)


def current_axis(context):
    """→ (nhãn, orient_type, ma trận 3x3 có cột = trục | None, vị trí | None), hoặc None nếu chưa có trục."""
    slot = _slot(context)
    custom = slot.custom_orientation
    stored = context.scene.mirror_custom_axis
    if stored.is_set and (custom is None or _signature(slot) == stored.seen):
        return stored.source, 'GLOBAL', Quaternion(stored.rotation).to_matrix(), Vector(stored.origin)
    if custom is not None:
        return custom.name, 'GLOBAL', custom.matrix.copy(), None
    if slot.type not in {'GLOBAL', 'LOCAL'}:
        return slot.type.title(), slot.type, None, None
    return None


def _clean_rotation(matrix):
    """3 trục vuông góc, thuận tay phải, từ ma trận có thể có scale / scale âm / xiên."""
    z = matrix.col[2].normalized()
    y = matrix.col[1] - z * matrix.col[1].dot(z)
    if z.length < 0.5 or y.length < 1e-9:
        return None
    y.normalize()
    return Matrix((y.cross(z), y, z)).transposed()


def _closed_selection(ob):
    """Đang chọn trọn khối kín → các mặt hướng ra đều mọi phía, Blender lấy ra hướng rác."""
    if ob.type != 'MESH':
        return False
    total, area = Vector(), 0.0
    for f in bmesh.from_edit_mesh(ob.data).faces:
        if f.select:
            size = f.calc_area()
            total += f.normal * size
            area += size
    return area > 0.0 and total.length < 1e-3 * area


def _axis_from_selection(context):
    """Edit Mode: hướng lấy bằng chính lệnh Blender mà Smart Pivot dùng → X Y Z giống hệt gizmo của Alt+Q."""
    if _closed_selection(context.active_object):
        return None
    scene = context.scene
    slot, tools, cursor = _slot(context), scene.tool_settings, scene.cursor
    old_type, old_pivot, old_cursor = slot.type, tools.transform_pivot_point, cursor.location.copy()
    matrix = None
    try:
        bpy.ops.transform.create_orientation(name=TEMP_NAME, use=True, overwrite=True)
        if slot.custom_orientation is not None and slot.type == TEMP_NAME:
            matrix = slot.custom_orientation.matrix.copy()
            bpy.ops.transform.delete_orientation()
    except RuntimeError:        # không chọn gì
        pass
    finally:
        slot.type = old_type
    if matrix is None:
        return None
    try:
        tools.transform_pivot_point = 'MEDIAN_POINT'
        bpy.ops.view3d.snap_cursor_to_selected()
        origin = cursor.location.copy()
    finally:
        tools.transform_pivot_point = old_pivot
        cursor.location = old_cursor
    return matrix, origin


# =====================================================================
# Lệnh
# =====================================================================
def _uneven_parent(ob):
    """Cha (chưa được chọn cùng) scale không đều → bản lật của con có thể bị xiên, Blender không lưu được dáng đó."""
    parent = ob.parent
    while parent is not None:
        if parent.select_get():
            return False                        # cả cha lẫn con cùng lật, con đi theo cha
        parent = parent.parent
    if ob.parent is None:
        return False
    space = (ob.matrix_world @ ob.matrix_basis.inverted_safe()).to_3x3()
    gram = space.transposed() @ space           # scale đều thì là bội số của ma trận đơn vị
    size = max(gram[i][i] for i in range(3))
    return any(abs(gram[i][j] - (size if i == j else 0.0)) > 1e-4 * size for i in range(3) for j in range(3))


def _missed(ob, want):
    """Object không về đúng dáng đối xứng `want` (3x3)."""
    now = ob.matrix_world.to_3x3()
    size = max(want.col[i].length for i in range(3))
    return any((now.col[i] - want.col[i]).length > 1e-3 * size for i in range(3))


class VIEW3D_OT_mirror_custom(Operator):
    """Lật vùng chọn theo trục tùy chỉnh: trục đã lấy, hoặc Transform Orientation đang bật (vd Smart Pivot, Alt+Q)"""
    bl_idname = "view3d.mirror_custom"
    bl_label = "Mirror Custom"
    bl_options = {'REGISTER', 'UNDO'}

    axis: EnumProperty(
        name="Trục", items=[(a, a, f"Lật theo trục {a} của trục Custom") for a in AXES], default='X')
    at_axis: BoolProperty(
        name="Lật qua chỗ lấy trục", default=True, options={'SKIP_SAVE'},
        description="Bật: lật qua đúng vị trí đã lấy trục. Tắt: lật tại chỗ, quanh Pivot Point")
    fix_normals: BoolProperty(
        name="Giữ mặt ngoài", default=True,
        description="Lật mesh trong Edit Mode làm mặt bị lộn trong ra ngoài, bật ô này để lật lại cho đúng")

    @classmethod
    def poll(cls, context):
        if context.area is None or context.area.type != 'VIEW_3D':
            return False
        if current_axis(context) is None:
            cls.poll_message_set(NO_AXIS)
            return False
        return True

    def draw(self, context):
        layout = self.layout
        found = current_axis(context)
        if found:
            layout.label(text=f"Trục: {found[0]}", icon='ORIENTATION_GIMBAL')
        layout.row().prop(self, "axis", expand=True)
        if found and found[3] is not None:
            layout.prop(self, "at_axis")
        if context.mode == 'EDIT_MESH':
            layout.prop(self, "fix_normals")

    def execute(self, context):
        found = current_axis(context)
        if found is None:
            self.report({'WARNING'}, NO_AXIS)
            return {'CANCELLED'}
        _label, orient, matrix, origin = found
        index = AXES.index(self.axis)
        args = {"orient_type": orient, "constraint_axis": [i == index for i in range(3)]}
        if matrix is not None:
            args["orient_matrix"] = [list(matrix.col[i]) for i in range(3)]     # lệnh gốc nhận mỗi HÀNG là 1 trục
            args["orient_matrix_type"] = orient
        if origin is not None and self.at_axis:
            args["center_override"] = origin

        objects = list(context.selected_editable_objects) if context.mode == 'OBJECT' else []
        risky = []
        if matrix is not None and not context.scene.tool_settings.use_transform_pivot_point_align:
            normal = matrix.col[index].normalized()
            reflect = Matrix.Identity(3) - 2.0 * Matrix([normal * v for v in normal])
            risky = [(ob, reflect @ ob.matrix_world.to_3x3()) for ob in objects if _uneven_parent(ob)]
        # transform.mirror lật sai object xoay kiểu Axis Angle (4.5 và 5.2) → đổi tạm sang Quaternion
        angle = [ob for ob in objects if ob.rotation_mode == 'AXIS_ANGLE']
        for ob in angle:
            ob.rotation_mode = 'QUATERNION'
        try:
            result = bpy.ops.transform.mirror('EXEC_DEFAULT', **args)
        except RuntimeError as ex:
            self.report({'WARNING'}, str(ex).strip())
            return {'CANCELLED'}
        finally:
            for ob in angle:
                ob.rotation_mode = 'AXIS_ANGLE'
        if 'FINISHED' not in result:
            self.report({'WARNING'}, "Chưa chọn gì để lật")
            return {'CANCELLED'}

        if context.mode == 'EDIT_MESH' and self.fix_normals:
            bpy.ops.mesh.flip_normals()
        if risky:
            context.view_layer.update()
            bad = [ob.name for ob, want in risky if _missed(ob, want)]
            if bad:
                self.report({'WARNING'}, f"Lật không chuẩn vì cha scale không đều: {', '.join(bad[:3])}. "
                                         "Gỡ cha (Alt+P > Clear and Keep Transformation) rồi lật lại")
        return {'FINISHED'}


class VIEW3D_OT_mirror_custom_set(Operator):
    """Nhớ hướng và vị trí của cạnh / mặt / điểm đang chọn (Edit Mode) hoặc của object active (Object Mode) để lật qua đó"""
    bl_idname = "view3d.mirror_custom_set"
    bl_label = "Lấy trục từ vùng chọn"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D' and context.active_object is not None

    def execute(self, context):
        ob = context.active_object
        if context.mode == 'OBJECT':
            rotation, origin, source = _clean_rotation(ob.matrix_world.to_3x3()), ob.matrix_world.translation, ob.name
            if rotation is None:
                self.report({'WARNING'}, f"{ob.name} có scale bằng 0, không lấy trục được")
                return {'CANCELLED'}
        else:
            found = _axis_from_selection(context)
            if found is None:
                self.report({'WARNING'}, "Không lấy được trục: chọn 1 cạnh, 1 mặt hoặc vài điểm (đừng chọn cả khối)")
                return {'CANCELLED'}
            rotation, origin = _clean_rotation(found[0]), found[1]
            source = f"vùng chọn trên {ob.name}"
        axis = context.scene.mirror_custom_axis
        axis.origin = origin
        axis.rotation = rotation.to_quaternion()
        axis.source = source
        axis.seen = _signature(_slot(context))
        axis.is_set = True
        _redraw(context)
        self.report({'INFO'}, f"Đã lấy trục từ {source}. Chọn phần cần lật rồi Mirror > X / Y / Z Custom")
        return {'FINISHED'}


class VIEW3D_OT_mirror_custom_clear(Operator):
    """Quên trục đã lấy, quay về dùng Transform Orientation đang bật"""
    bl_idname = "view3d.mirror_custom_clear"
    bl_label = "Bỏ trục đã lấy"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene.mirror_custom_axis.is_set

    def execute(self, context):
        context.scene.mirror_custom_axis.is_set = False
        _redraw(context)
        return {'FINISHED'}


# =====================================================================
# Menu Mirror gốc
# =====================================================================
def draw_mirror_menu(self, context):
    layout = self.layout
    found = current_axis(context)
    layout.separator()
    layout.label(text=f"Trục: {found[0]}" if found else "Chưa có trục Custom", icon='ORIENTATION_GIMBAL')
    for a in AXES:
        layout.operator(VIEW3D_OT_mirror_custom.bl_idname, text=f"{a} Custom", translate=False).axis = a
    layout.separator()
    layout.operator(VIEW3D_OT_mirror_custom_set.bl_idname, icon='EYEDROPPER')
    if context.scene.mirror_custom_axis.is_set:
        layout.operator(VIEW3D_OT_mirror_custom_clear.bl_idname, icon='X')


def draw_mirror_custom_ui(layout, context):
    """Mục Mirror Custom trên bảng N_Addons."""
    found = current_axis(context)
    layout.label(text=f"Trục: {found[0]}" if found else "Chưa có trục Custom", icon='ORIENTATION_GIMBAL')
    row = layout.row(align=True)
    row.scale_y = 1.35
    for a in AXES:
        row.operator(VIEW3D_OT_mirror_custom.bl_idname, text=f"{a} Custom", translate=False).axis = a
    row = layout.row(align=True)
    row.operator(VIEW3D_OT_mirror_custom_set.bl_idname, icon='EYEDROPPER')
    if context.scene.mirror_custom_axis.is_set:
        row.operator(VIEW3D_OT_mirror_custom_clear.bl_idname, text="", icon='X')


# =====================================================================
# Vẽ trục đã lấy
# =====================================================================
def _redraw(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _draw_axis():
    context = bpy.context
    region, rv3d, space = context.region, context.region_data, context.space_data
    axis = getattr(context.scene, "mirror_custom_axis", None)
    if axis is None or not axis.is_set or rv3d is None or not space.overlay.show_overlays:
        return
    found = current_axis(context)
    if found is None or found[3] is None:       # đang dùng Smart Pivot / orientation khác
        return
    _label, _orient, matrix, origin = found
    center = location_3d_to_region_2d(region, rv3d, origin)
    right = rv3d.view_matrix.inverted().col[0].to_3d()
    side = location_3d_to_region_2d(region, rv3d, origin + right)
    if center is None or side is None:
        return
    scale = context.preferences.system.ui_scale
    unit = (side - center).length
    if unit < 1e-6:
        return
    length = 70.0 * scale / unit                # luôn dài ~70 px trên màn hình
    theme = context.preferences.themes[0].user_interface
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    shader.bind()
    shader.uniform_float("viewportSize", (region.width, region.height))
    shader.uniform_float("lineWidth", 3.0 * scale)
    tips = []
    for i, color in enumerate((theme.axis_x, theme.axis_y, theme.axis_z)):
        tip = location_3d_to_region_2d(region, rv3d, origin + matrix.col[i] * length)
        if tip is None:
            continue
        color = (*color[:3], 1.0)
        shader.uniform_float("color", color)
        batch_for_shader(shader, 'LINES', {"pos": [(*center, 0.0), (*tip, 0.0)]}).draw(shader)
        tips.append((AXES[i], tip, color))
    gpu.state.blend_set('NONE')
    blf.size(0, 14.0 * scale)
    for name, tip, color in tips:
        out = tip - center
        out = out.normalized() * 9.0 * scale if out.length > 1.0 else Vector((9.0, 9.0)) * scale
        width, height = blf.dimensions(0, name)
        blf.color(0, *color)
        blf.position(0, tip.x + out.x - width / 2, tip.y + out.y - height / 2, 0)
        blf.draw(0, name)


# =====================================================================
# Đăng ký
# =====================================================================
classes = (
    MIRRORCUSTOM_PG_axis,
    VIEW3D_OT_mirror_custom,
    VIEW3D_OT_mirror_custom_set,
    VIEW3D_OT_mirror_custom_clear,
)

_handle = None


def register():
    global _handle
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mirror_custom_axis = PointerProperty(type=MIRRORCUSTOM_PG_axis)
    bpy.types.VIEW3D_MT_mirror.append(draw_mirror_menu)
    _handle = bpy.types.SpaceView3D.draw_handler_add(_draw_axis, (), 'WINDOW', 'POST_PIXEL')


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, 'WINDOW')
        _handle = None
    bpy.types.VIEW3D_MT_mirror.remove(draw_mirror_menu)
    del bpy.types.Scene.mirror_custom_axis
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
