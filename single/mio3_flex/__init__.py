# SPDX-License-Identifier: GPL-3.0-or-later
# Mio3 Flex - Mio (https://github.com/mio3io/mio3_flex)
# Bản chỉnh sửa cho N_Addons: bỏ AddonPreferences/Translation, gom tùy chọn vào WindowManager,
# HUD tiếng Việt co giãn theo UI Scale, thêm hàm vẽ UI cho bảng N_Addons + menu chuột phải.

bl_info = {
    "name": "Mio3 Flex (N_Addons)",
    "author": "Mio, chỉnh sửa N_Addons",
    "version": (1, 1, 1),
    "blender": (4, 2, 0),
    "location": "Edit Mode > Sidebar > Edit > Mio3 Flex | Chuột phải",
    "description": "Uốn edge loop theo đường cong có điểm điều khiển (Path Deform)",
    "category": "Mesh",
}

if "bpy" in locals():
    import importlib
    importlib.reload(globals_mod)
    importlib.reload(utils)
    importlib.reload(curve_edges_utils)
    importlib.reload(curve_edges)
else:
    from . import globals as globals_mod
    from . import utils
    from .modules import curve_edges_utils
    from .modules import curve_edges

import bpy
from bpy.types import Panel, PropertyGroup
from bpy.props import BoolProperty, FloatProperty, IntProperty, EnumProperty, PointerProperty


class MIO3_PG_flex(PropertyGroup):
    control_num: IntProperty(name="Số điểm điều khiển", description="Trong lúc uốn: [Shift+Lăn] / [Alt+Lăn]",
                             default=3, min=2, max=30)
    clamp: FloatProperty(name="Độ tròn", description="Trong lúc uốn: [↑][↓]", default=1.0, min=1, max=2, step=5)
    hide_ui: BoolProperty(name="Ẩn đường", default=False)
    use_density: BoolProperty(
        name="Tự phân bố theo mật độ",
        description="Tự đặt điểm điều khiển theo mật độ cạnh (vùng dày cạnh → nhiều điểm hơn)",
        default=True,
    )
    show_original_edge: BoolProperty(
        name="Hiện loop gốc",
        description="Vẽ edge loop ban đầu để so sánh khi đang uốn",
        default=True,
    )
    right_click_action: EnumProperty(
        name="Chuột phải",
        description="Hành động của chuột phải khi đang uốn",
        items=[
            ('CANCEL', "Hủy", "Chuột phải = hủy thao tác"),
            ('CONFIRM', "Xác nhận", "Chuột phải = xác nhận"),
        ],
        default='CANCEL',
    )


def draw_mio3_flex_ui(layout, context):
    """Vẽ UI Mio3 Flex (dùng cho panel riêng và bảng N_Addons)."""
    props = getattr(context.window_manager, "mio3ce", None)
    is_edit = context.mode == 'EDIT_MESH'
    col = layout.column(align=True)
    col.enabled = is_edit
    row = col.row(align=True)
    row.scale_y = 1.3
    sp = row.split(factor=0.68, align=True)
    sp.operator("mesh.mio3_curve_edges", text="Path Deform", icon='CURVE_BEZCURVE')
    sp.operator("mesh.mio3_curve_edges_quick", text="Quick", icon='MOD_SMOOTH')
    if props is None:
        return
    col.separator(factor=0.5)
    col.prop(props, "control_num", text="Số điểm", icon='HANDLE_ALIGNED')
    col.prop(props, "clamp", text="Độ tròn", icon='SMOOTHCURVE')
    sub = layout.column(align=True)
    sub.prop(props, "use_density")
    sub.prop(props, "show_original_edge")
    row = sub.row(align=True)
    row.label(text="Chuột phải:")
    row.prop(props, "right_click_action", expand=True)
    tips = layout.column(align=True)
    tips.scale_y = 0.8
    tips.enabled = False
    tips.label(text="• Chọn ≥3 cạnh nối tiếp (1 hoặc nhiều loop)", icon='BLANK1')
    tips.label(text="• Kéo điểm xanh để uốn, Enter xác nhận", icon='BLANK1')
    if not is_edit:
        layout.label(text="Vào Edit Mode (Tab) để dùng Mio3 Flex.", icon='INFO')


class MIO3_PT_flex(Panel):
    bl_label = "Mio3 Flex"
    bl_idname = "MIO3_PT_flex"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Edit"
    bl_context = "mesh_edit"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return utils.is_local_obj(context.active_object)

    def draw(self, context):
        draw_mio3_flex_ui(self.layout, context)


def menu_func_context(self, context):
    layout = self.layout
    layout.operator_context = "INVOKE_DEFAULT"
    layout.operator("mesh.mio3_curve_edges", text="Path Deform (Mio3)", icon='CURVE_BEZCURVE')


classes = (
    MIO3_PG_flex,
    curve_edges.MESH_OT_mio3_curve_edges,
    curve_edges.MESH_OT_mio3_curve_edges_quick,
    MIO3_PT_flex,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mio3ce = PointerProperty(type=MIO3_PG_flex)
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.prepend(menu_func_context)


def unregister():
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.remove(menu_func_context)
    curve_edges.MESH_OT_mio3_curve_edges.remove_handler()
    curve_edges.MESH_OT_mio3_curve_edges_quick.remove_handler()
    if hasattr(bpy.types.WindowManager, "mio3ce"):
        del bpy.types.WindowManager.mio3ce
    for cls in reversed(classes):
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
