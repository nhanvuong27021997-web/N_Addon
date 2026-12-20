# SPDX-License-Identifier: GPL-3.0-or-later
# EdgeFlow - Benjamin Sauder (https://github.com/BenjaminSauder/EdgeFlow)
# Bản chỉnh sửa cho N_Addons: bỏ AddonPreferences (không dùng được khi là addon con),
# gom menu chuột phải, thêm hàm vẽ UI tiếng Việt cho bảng N_Addons.

bl_info = {
    "name": "EdgeFlow (N_Addons)",
    "category": "Mesh",
    "author": "Benjamin Sauder, chỉnh sửa N_Addons",
    "description": "Nắn edge loop theo bề mặt cong (Set Flow / Curve / Linear / Vertex Curve)",
    "version": (1, 2, 0),
    "location": "Edit Mode > Chuột phải > Set Flow | Mesh > Edge",
    "blender": (4, 2, 0),
}

if "bpy" in locals():
    import importlib
    importlib.reload(util)
    importlib.reload(interpolate)
    importlib.reload(dijkstra)
    importlib.reload(op_set_vertex_curve)
    importlib.reload(edgeloop)
    importlib.reload(op_set_edge_flow)
    importlib.reload(op_set_edge_linear)
    importlib.reload(op_set_edge_curve)
else:
    from . import (
        util,
        interpolate,
        dijkstra,
        op_set_vertex_curve,
        edgeloop,
        op_set_edge_flow,
        op_set_edge_linear,
        op_set_edge_curve,
    )

import bpy
from bpy.types import Menu, Panel


# Mô tả tiếng Việt (tooltip) cho các operator gốc
op_set_edge_flow.SetEdgeFlowOP.bl_description = (
    "Nắn cong edge loop cho khớp bề mặt tạo bởi các cạnh cắt ngang loop.\n"
    "Alt + bấm: dùng lại thông số lần trước")
op_set_edge_curve.SetEdgeCurveOP.bl_description = (
    "Uốn cong edge loop theo hướng chạy của loop (nội suy theo 2 đầu).\n"
    "Alt + bấm: dùng lại thông số lần trước")
op_set_edge_linear.SetEdgeLinearOP.bl_description = (
    "Kéo thẳng edge loop giữa 2 đỉnh đầu - cuối (tùy chọn chia đều)")
op_set_vertex_curve.SetVertexCurveOp.bl_description = (
    "Uốn cong các đỉnh nằm giữa những đỉnh đã chọn (theo thứ tự click chọn).\n"
    "Chọn 2 đỉnh: thẳng hàng | 3 đỉnh: cung tròn | 4+ đỉnh: spline đi qua các đỉnh chọn")


def _select_mode(context):
    return tuple(context.scene.tool_settings.mesh_select_mode[:3])


class VIEW3D_MT_edit_mesh_set_flow(Menu):
    bl_label = "Set Flow"

    def draw(self, context):
        layout = self.layout
        layout.operator_context = "INVOKE_DEFAULT"
        mode = _select_mode(context)
        if mode[0] and not mode[1]:
            layout.operator(op_set_vertex_curve.SetVertexCurveOp.bl_idname, text="Set Vertex Curve", icon='SMOOTHCURVE')
        else:
            layout.operator(op_set_edge_flow.SetEdgeFlowOP.bl_idname, text="Set Flow", icon='MOD_SMOOTH')
            layout.operator(op_set_edge_curve.SetEdgeCurveOP.bl_idname, text="Set Curve", icon='SPHERECURVE')
            layout.operator(op_set_edge_linear.SetEdgeLinearOP.bl_idname, text="Set Linear", icon='IPO_LINEAR')


def draw_edge_flow_ui(layout, context):
    """Vẽ UI EdgeFlow (dùng cho panel riêng và bảng N_Addons)."""
    is_edit = context.mode == 'EDIT_MESH'
    col = layout.column(align=True)
    col.enabled = is_edit
    col.operator_context = "INVOKE_DEFAULT"

    col.label(text="Cạnh (chọn edge loop):", icon='EDGESEL')
    row = col.row(align=True)
    row.scale_y = 1.25
    row.operator(op_set_edge_flow.SetEdgeFlowOP.bl_idname, text="Set Flow", icon='MOD_SMOOTH')
    row.operator(op_set_edge_curve.SetEdgeCurveOP.bl_idname, text="Curve", icon='SPHERECURVE')
    row.operator(op_set_edge_linear.SetEdgeLinearOP.bl_idname, text="Linear", icon='IPO_LINEAR')

    col.separator(factor=0.6)
    col.label(text="Đỉnh (click chọn lần lượt):", icon='VERTEXSEL')
    row = col.row(align=True)
    row.scale_y = 1.25
    row.operator(op_set_vertex_curve.SetVertexCurveOp.bl_idname, text="Set Vertex Curve", icon='SMOOTHCURVE')

    tips = layout.column(align=True)
    tips.scale_y = 0.8
    tips.enabled = False
    tips.label(text="• Set Flow: loop cắt ngang mặt cong → nắn theo bề mặt", icon='BLANK1')
    tips.label(text="• Alt + bấm: dùng lại thông số lần trước | F9: chỉnh", icon='BLANK1')
    if not is_edit:
        layout.label(text="Vào Edit Mode (Tab) để dùng EdgeFlow.", icon='INFO')


class EDGEFLOW_PT_panel(Panel):
    bl_label = "EdgeFlow"
    bl_idname = "EDGEFLOW_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Edit'
    bl_context = "mesh_edit"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        draw_edge_flow_ui(self.layout, context)


def menu_func_edges(self, context):
    layout = self.layout
    layout.separator()
    layout.operator_context = "INVOKE_DEFAULT"
    layout.operator(op_set_edge_flow.SetEdgeFlowOP.bl_idname, text='Set Flow')
    layout.operator(op_set_edge_curve.SetEdgeCurveOP.bl_idname, text='Set Curve')
    layout.operator(op_set_edge_linear.SetEdgeLinearOP.bl_idname, text='Set Linear')


def menu_func_vertices(self, context):
    layout = self.layout
    layout.separator()
    layout.operator_context = "INVOKE_DEFAULT"
    layout.operator(op_set_vertex_curve.SetVertexCurveOp.bl_idname, text='Set Vertex Curve')


def menu_func_context_menu(self, context):
    mode = _select_mode(context)
    if mode in {(True, False, False), (False, True, False)}:
        self.layout.menu("VIEW3D_MT_edit_mesh_set_flow", icon='MOD_SMOOTH')


classes = (
    op_set_edge_flow.SetEdgeFlowOP,
    op_set_edge_linear.SetEdgeLinearOP,
    op_set_edge_curve.SetEdgeCurveOP,
    op_set_vertex_curve.SetVertexCurveOp,
    VIEW3D_MT_edit_mesh_set_flow,
    EDGEFLOW_PT_panel,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.VIEW3D_MT_edit_mesh_edges.append(menu_func_edges)
    bpy.types.VIEW3D_MT_edit_mesh_vertices.append(menu_func_vertices)
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.prepend(menu_func_context_menu)


def unregister():
    bpy.types.VIEW3D_MT_edit_mesh_context_menu.remove(menu_func_context_menu)
    bpy.types.VIEW3D_MT_edit_mesh_vertices.remove(menu_func_vertices)
    bpy.types.VIEW3D_MT_edit_mesh_edges.remove(menu_func_edges)
    for c in reversed(classes):
        if getattr(c, "is_registered", False):
            bpy.utils.unregister_class(c)
