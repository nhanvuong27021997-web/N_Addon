# SPDX-License-Identifier: GPL-2.0-or-later
# Edit Mesh Tools - Meta-Androcto & cộng đồng (https://projects.blender.org/extensions/mesh_tools)
# Bản chỉnh sửa cho N_Addons:
#  - Bỏ các nút chỉ gọi lại lệnh gốc của Blender (Utility: Subdivide/Merge/Flip/Tris↔Quads, Inset, Extrude,
#    Bevel) và menu Multi-Select mode; bỏ Random Vertices (trùng Transform > Randomize),
#    Relax (trùng LoopTools Relax), Face Shape (pkhg_faces), Push/Pull (đã bị tắt ở bản gốc).
#  - Gộp menu chuột phải "Mesh Tools" + "Edge Tools" thành 1 menu; bỏ AddonPreferences.
#  - Tooltip tiếng Việt, thêm draw_edit_mesh_tools_ui() cho bảng N_Addons.

bl_info = {
    "name": "Edit Mesh Tools (N_Addons)",
    "author": "Meta-Androcto, chỉnh sửa N_Addons",
    "version": (0, 4, 0),
    "blender": (4, 2, 0),
    "location": "Edit Mode > Chuột phải > Mesh Tools | Sidebar > Edit",
    "description": "Offset Edges, Fillet, Roundifier, Edge Length, Edge Tools, Inset Fillet, Multi Extrude...",
    "category": "Mesh",
}

if "bpy" in locals():
    import importlib
    importlib.reload(core_ops)
    importlib.reload(mesh_offset_edges)
    importlib.reload(split_solidify)
    importlib.reload(mesh_filletplus)
    importlib.reload(mesh_vertex_chamfer)
    importlib.reload(mesh_edge_roundifier)
    importlib.reload(mesh_edgetools)
    importlib.reload(mesh_edges_floor_plan)
    importlib.reload(mesh_edges_length)
    importlib.reload(mesh_cut_faces)
else:
    from . import core_ops
    from . import mesh_offset_edges
    from . import split_solidify
    from . import mesh_filletplus
    from . import mesh_vertex_chamfer
    from . import mesh_edge_roundifier
    from . import mesh_edgetools
    from . import mesh_edges_floor_plan
    from . import mesh_edges_length
    from . import mesh_cut_faces

import bpy
from bpy.types import Menu, Panel, PropertyGroup
from bpy.props import BoolProperty, PointerProperty


# ---------------------------------------------------------------------------
# Tooltip tiếng Việt
# ---------------------------------------------------------------------------
_DESC = {
    core_ops.ME_OT_MExtrude: "Extrude các mặt chọn nhiều bước liên tiếp, mỗi bước có xoay / scale / lệch ngẫu nhiên (vây, sừng, rễ cây...)",
    core_ops.MESH_OT_face_inset_fillet: "Inset mặt chọn với góc bo tròn (số đoạn bo, bán kính chỉnh ở F9)",
    mesh_offset_edges.OffsetEdges: "Tạo đường cạnh song song cách cạnh chọn 1 khoảng (offset trên mặt, giữ góc) - giống Offset của CAD",
    mesh_filletplus.MESH_OT_fillet_plus: "Bo tròn góc giữa 2 cạnh nối nhau tại 1 đỉnh (Fillet), chọn đỉnh góc + 2 cạnh",
    mesh_edge_roundifier.EdgeRoundifier: "Biến cạnh chọn thành cung tròn (bán kính, góc, số đoạn, hướng chỉnh ở F9)",
    mesh_edges_length.LengthSet: "Đặt độ dài chính xác cho cạnh chọn (kéo dài / co lại theo 1 hoặc 2 đầu)",
    mesh_edges_floor_plan.MESH_OT_edges_floor_plan: "Dựng mặt sàn/tường từ đường cạnh viền (floor plan: extrude + fill)",
    mesh_vertex_chamfer.VertexChamfer: "Vát góc tại đỉnh chọn (chamfer), tùy chọn xóa đỉnh gốc",
    split_solidify.MESH_OT_split_solidify: "Tách rời từng mặt chọn rồi tạo độ dày riêng cho mỗi mặt (ván, vảy, mảnh vỡ)",
    mesh_cut_faces.MESH_xOT_cut_faces: "Cắt vòng cạnh chạy qua các mặt đang chọn (Cut Faces)",
    mesh_cut_faces.MESH_xOT_deselect_boundary: "Bỏ chọn các cạnh/đỉnh ở biên của vùng mặt đang chọn",
}
for _cls, _txt in _DESC.items():
    _cls.bl_description = _txt

_EDGETOOLS_DESC = {
    "Extend": "Kéo dài cạnh chọn tới giao điểm với cạnh/mặt khác",
    "Spline": "Nối 2 cạnh bằng đường cong spline",
    "Ortho": "Tạo cạnh vuông góc với cạnh chọn",
    "Shaft": "Tạo khối trụ (shaft) quanh cạnh chọn",
    "Slice": "Cắt mặt bằng cạnh chọn",
    "Project": "Chiếu cạnh chọn lên mặt phẳng",
    "Project_End": "Chiếu điểm đầu/cuối của cạnh",
}
for _name, _txt in _EDGETOOLS_DESC.items():
    _c = getattr(mesh_edgetools, _name, None)
    if _c is not None:
        _c.bl_description = _txt


# ---------------------------------------------------------------------------
# Menu & Panel
# ---------------------------------------------------------------------------
class VIEW3D_MT_edit_mesh_tools(Menu):
    bl_label = "Mesh Tools"

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_DEFAULT'
        layout.label(text="Cạnh", icon='EDGESEL')
        layout.operator("mesh.offset_edges", text="Offset Edges")
        layout.operator("mesh.fillet_plus", text="Fillet Edges")
        layout.operator("mesh.edge_roundifier", text="Edge Roundify")
        layout.operator("object.mesh_edge_length_set", text="Set Edge Length")
        layout.operator("mesh.edges_floor_plan", text="Edges Floor Plan")
        layout.menu("VIEW3D_MT_edit_mesh_edgetools", text="Edge Tools")
        layout.separator()
        layout.label(text="Mặt", icon='FACESEL')
        layout.operator("mesh.face_inset_fillet", text="Face Inset Fillet")
        layout.operator("mesh.ext_cut_faces", text="Cut Faces")
        layout.operator("object.mextrude", text="Multi Extrude")
        layout.operator("mesh.split_solidify", text="Split Solidify")
        layout.separator()
        layout.label(text="Đỉnh", icon='VERTEXSEL')
        layout.operator("mesh.vertex_chamfer", text="Vertex Chamfer")


class EDITMESHTOOLS_PG_ui(PropertyGroup):
    show_edge: BoolProperty(name="Cạnh", default=True)
    show_face: BoolProperty(name="Mặt", default=True)
    show_vert: BoolProperty(name="Đỉnh", default=False)


def _group(layout, props, attr, title, icon):
    box = layout.box()
    row = box.row(align=True)
    is_open = getattr(props, attr) if props else True
    if props:
        row.prop(props, attr, text=title, icon='TRIA_DOWN' if is_open else 'TRIA_RIGHT', emboss=False)
    else:
        row.label(text=title)
    row.label(text="", icon=icon)
    return box, is_open


def draw_edit_mesh_tools_ui(layout, context):
    """Vẽ UI Edit Mesh Tools gọn (dùng cho panel riêng và bảng N_Addons)."""
    props = getattr(context.window_manager, "edit_mesh_tools_ui", None)
    is_edit = context.mode == 'EDIT_MESH'
    col = layout.column(align=True)
    col.enabled = is_edit
    col.operator_context = 'INVOKE_DEFAULT'

    box, is_open = _group(col, props, "show_edge", "Cạnh", 'EDGESEL')
    if is_open:
        grid = box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid.operator("mesh.offset_edges", text="Offset Edges")
        grid.operator("mesh.fillet_plus", text="Fillet")
        grid.operator("mesh.edge_roundifier", text="Roundify")
        grid.operator("object.mesh_edge_length_set", text="Edge Length")
        grid.operator("mesh.edges_floor_plan", text="Floor Plan")
        grid.menu("VIEW3D_MT_edit_mesh_edgetools", text="Edge Tools")

    box, is_open = _group(col, props, "show_face", "Mặt", 'FACESEL')
    if is_open:
        grid = box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid.operator("mesh.face_inset_fillet", text="Inset Fillet")
        grid.operator("mesh.ext_cut_faces", text="Cut Faces")
        grid.operator("object.mextrude", text="Multi Extrude")
        grid.operator("mesh.split_solidify", text="Split Solidify")

    box, is_open = _group(col, props, "show_vert", "Đỉnh", 'VERTEXSEL')
    if is_open:
        box.operator("mesh.vertex_chamfer", text="Vertex Chamfer")

    if not is_edit:
        layout.label(text="Vào Edit Mode (Tab) để dùng Mesh Tools.", icon='INFO')


class VIEW3D_PT_edit_mesh_tools(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Edit'
    bl_context = "mesh_edit"
    bl_label = "Mesh Tools"
    bl_idname = "VIEW3D_PT_edit_mesh_tools"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        draw_edit_mesh_tools_ui(self.layout, context)


def menu_func(self, context):
    self.layout.menu("VIEW3D_MT_edit_mesh_tools")
    self.layout.separator()


# ---------------------------------------------------------------------------
# Đăng ký
# ---------------------------------------------------------------------------
classes = (
    EDITMESHTOOLS_PG_ui,
    VIEW3D_MT_edit_mesh_tools,
    VIEW3D_PT_edit_mesh_tools,
    core_ops.MESH_OT_face_inset_fillet,
    core_ops.ME_OT_MExtrude,
    *mesh_filletplus.classes,
    *mesh_offset_edges.classes,
    split_solidify.MESH_OT_split_solidify,
    mesh_vertex_chamfer.VertexChamfer,
    *mesh_edge_roundifier.classes,
    *mesh_edgetools.classes,
    mesh_edges_floor_plan.MESH_OT_edges_floor_plan,
    mesh_edges_length.LengthSet,
    mesh_cut_faces.MESH_xOT_deselect_boundary,
    mesh_cut_faces.MESH_xOT_cut_faces,
)

_MENU_HOOKS = (
    # (menu, hàm, prepend?)
    ("VIEW3D_MT_edit_mesh_context_menu", menu_func, True),
    ("VIEW3D_MT_edit_mesh_edges", mesh_offset_edges.draw_item, True),
    ("VIEW3D_MT_edit_mesh_edges", mesh_edge_roundifier.draw_item, False),
    ("VIEW3D_MT_select_edit_mesh", mesh_cut_faces.menu_deselect_boundary, False),
    ("VIEW3D_MT_edit_mesh_faces", mesh_cut_faces.menu_cut_faces, False),
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.edit_mesh_tools_ui = PointerProperty(type=EDITMESHTOOLS_PG_ui)
    for menu_name, fn, prepend in _MENU_HOOKS:
        menu = getattr(bpy.types, menu_name)
        (menu.prepend if prepend else menu.append)(fn)


def unregister():
    for menu_name, fn, _prepend in _MENU_HOOKS:
        getattr(bpy.types, menu_name).remove(fn)
    if hasattr(bpy.types.WindowManager, "edit_mesh_tools_ui"):
        del bpy.types.WindowManager.edit_mesh_tools_ui
    for cls in reversed(classes):
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
