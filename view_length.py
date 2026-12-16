bl_info = {
    "name": "Modeling HUD Overlay (Edge Length, Poly/Tri Count & Tool Warnings)",
    "author": "Gemini",
    "version": (1, 1, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Viewport Overlays > Modeling HUD",
    "description": "Hiển thị số Tri/Poly đang view (gồm cả Alt+D), cảnh báo Auto Merge, Correct Face Attributes và chiều dài cạnh",
    "category": "3D View",
}

import bpy
import blf
import bmesh

_draw_handler = None


def set_font_size(font_id, size):
    """Hỗ trợ tương thích hàm blf.size giữa Blender 3.x và Blender 4.0+."""
    if bpy.app.version >= (4, 0, 0):
        blf.size(font_id, size)
    else:
        blf.size(font_id, size, 72)


def draw_text_line(font_id, x, y, text, color):
    """Vẽ một dòng chữ có bóng đổ nhẹ giúp dễ đọc trên mọi nền."""
    blf.color(font_id, *color)
    blf.position(font_id, x, y, 0)
    blf.draw(font_id, text)


def format_length(context, length_val):
    """Định dạng chiều dài theo cài đặt Unit (m, cm, mm...) của Scene."""
    unit_settings = context.scene.unit_settings
    if unit_settings.system == 'NONE':
        return f"{length_val:.4f}"
    try:
        return bpy.utils.units.to_string(
            unit_settings.system,
            'LENGTH',
            length_val,
            precision=4,
            split_unit=False,
        )
    except Exception:
        return f"{length_val:.4f} m"


def get_selected_edges_info(context, use_global=True):
    """Tính số lượng cạnh đang chọn và tổng chiều dài trong Edit Mode."""
    obj = context.edit_object
    if not obj or obj.type != 'MESH':
        return 0, 0.0

    me = obj.data
    try:
        bm = bmesh.from_edit_mesh(me)
    except Exception:
        return 0, 0.0

    selected_edges = [e for e in bm.edges if e.select]
    count = len(selected_edges)
    if count == 0:
        return 0, 0.0

    if use_global:
        mw = obj.matrix_world
        total_len = sum((mw @ e.verts[0].co - mw @ e.verts[1].co).length for e in selected_edges)
    else:
        total_len = sum(e.calc_length() for e in selected_edges)

    return count, total_len


def get_visible_mesh_stats(context, space):
    """Tính tổng số Polygon và Triangle của tất cả các Mesh đang hiển thị trên Viewport (kể cả Alt+D)."""
    total_polys = 0
    total_tris = 0

    view_layer = context.view_layer
    depsgraph = context.evaluated_depsgraph_get()

    # Cache theo Mesh data cho các object không có modifier để tối ưu tốc độ khi Alt+D nhiều
    base_mesh_cache = {}

    for obj in view_layer.objects:
        if obj.type != 'MESH':
            continue
        # Kiểm tra object có đang hiển thị trên Viewport hiện tại không (hỗ trợ H, Local View '/', Collection)
        if not obj.visible_get(view_layer=view_layer, viewport=space):
            continue

        me_orig = obj.data
        if me_orig is None:
            continue

        has_modifiers = len(obj.modifiers) > 0
        if not has_modifiers and me_orig in base_mesh_cache:
            p_count, t_count = base_mesh_cache[me_orig]
            total_polys += p_count
            total_tris += t_count
            continue

        p_count = 0
        t_count = 0

        if me_orig.is_editmode:
            # Xử lý khi mesh đang mở trong Edit Mode (cập nhật thời gian thực cho cả các bản Alt+D)
            if has_modifiers:
                obj_eval = obj.evaluated_get(depsgraph)
                me_eval = obj_eval.to_mesh()
                if me_eval is not None:
                    p_count = len(me_eval.polygons)
                    t_count = len(me_eval.loops) - (p_count * 2)
                    obj_eval.to_mesh_clear()
            else:
                try:
                    bm = bmesh.from_edit_mesh(me_orig)
                    p_count = len(bm.faces)
                    t_count = sum(len(f.verts) - 2 for f in bm.faces)
                except Exception:
                    pass
        else:
            # Xử lý ở Object Mode
            if has_modifiers:
                obj_eval = obj.evaluated_get(depsgraph)
                me_eval = obj_eval.data
                if me_eval is not None and len(me_eval.polygons) > 0:
                    p_count = len(me_eval.polygons)
                    t_count = len(me_eval.loops) - (p_count * 2)
                else:
                    me_tmp = obj_eval.to_mesh()
                    if me_tmp is not None:
                        p_count = len(me_tmp.polygons)
                        t_count = len(me_tmp.loops) - (p_count * 2)
                        obj_eval.to_mesh_clear()
            else:
                p_count = len(me_orig.polygons)
                t_count = len(me_orig.loops) - (p_count * 2)

        if not has_modifiers:
            base_mesh_cache[me_orig] = (p_count, t_count)

        total_polys += p_count
        total_tris += t_count

    return total_polys, total_tris


def draw_modeling_hud():
    context = bpy.context
    space = context.space_data

    # Chỉ vẽ trong 3D Viewport và khi Viewport Overlays đang bật
    if not space or space.type != 'VIEW_3D':
        return
    if not space.overlay.show_overlays:
        return

    scene = context.scene
    if not hasattr(scene, "modeling_hud_props"):
        return
    props = scene.modeling_hud_props
    if not props.show_hud:
        return

    if props.only_edit_mode and context.mode != 'EDIT_MESH':
        return

    # Tự động tính khoảng cách né thanh T-Panel ở bên trái
    t_panel_width = 0
    if context.area:
        for reg in context.area.regions:
            if reg.type == 'TOOLS':
                t_panel_width = reg.width
                break

    x = t_panel_width + props.offset_x
    y = props.offset_y
    font_id = 0
    font_size = props.font_size
    line_height = int(font_size * 1.6)

    set_font_size(font_id, font_size)
    blf.enable(font_id, blf.SHADOW)
    blf.shadow(font_id, 3, 0.0, 0.0, 0.0, 0.85)
    blf.shadow_offset(font_id, 1, -1)

    ts = scene.tool_settings
    auto_merge_on = bool(getattr(ts, "use_mesh_automerge", False))
    correct_face_on = bool(getattr(ts, "use_transform_correct_face_attributes", False))

    # Bảng màu hiển thị
    col_warn_on = (1.0, 0.65, 0.15, 1.0)    # Vàng cam nổi bật khi BẬT
    col_off = (0.62, 0.62, 0.62, 0.75)      # Xám dịu khi TẮT
    col_edge_active = (0.4, 0.9, 1.0, 1.0)  # Xanh sáng khi có chọn cạnh
    col_stats = (0.55, 0.95, 0.65, 1.0)     # Xanh lá dịu cho thông số Poly/Tri

    lines = []

    # 1. Dòng thông tin số lượng Triangles & Polygons đang hiển thị
    if props.show_tris or props.show_polys:
        total_polys, total_tris = get_visible_mesh_stats(context, space)
        if props.show_tris:
            lines.append((f"Triangles: {total_tris:,}", col_stats))
        if props.show_polys:
            lines.append((f"Polygons: {total_polys:,}", col_stats))

    # 2. Dòng thông tin chiều dài cạnh (chỉ hiện khi ở trong Edit Mode)
    if context.mode == 'EDIT_MESH':
        edge_count, total_len = get_selected_edges_info(context, props.use_global_space)
        if edge_count == 1:
            len_str = format_length(context, total_len)
            lines.append((f"Edge Length: {len_str}", col_edge_active))
        elif edge_count > 1:
            len_str = format_length(context, total_len)
            lines.append((f"Total Edge Length ({edge_count} cạnh): {len_str}", col_edge_active))
        elif not props.hide_inactive:
            lines.append(("Edge Length: -- (0 cạnh)", col_off))

    # 3. Dòng cảnh báo Correct Face Attributes
    if correct_face_on:
        lines.append(("Correct Face Attributes: ON", col_warn_on))
    elif not props.hide_inactive:
        lines.append(("Correct Face Attributes: OFF", col_off))

    # 4. Dòng cảnh báo Auto Merge Vertices
    if auto_merge_on:
        lines.append(("Auto Merge Vertices: ON", col_warn_on))
    elif not props.hide_inactive:
        lines.append(("Auto Merge Vertices: OFF", col_off))

    # Vẽ từ dưới lên trên ở góc dưới bên trái
    curr_y = y
    for text, color in reversed(lines):
        draw_text_line(font_id, x, curr_y, text, color)
        curr_y += line_height

    blf.disable(font_id, blf.SHADOW)


class MODELINGHUD_Properties(bpy.types.PropertyGroup):
    show_hud: bpy.props.BoolProperty(
        name="Modeling HUD",
        description="Hiển thị cảnh báo Auto Merge, Correct Face Attributes, Poly/Tri và chiều dài cạnh ở góc dưới trái",
        default=True,
    )
    show_tris: bpy.props.BoolProperty(
        name="Hiện số Triangles",
        description="Hiển thị tổng số Triangle của các mesh đang hiện trên màn hình (bao gồm cả Alt+D)",
        default=True,
    )
    show_polys: bpy.props.BoolProperty(
        name="Hiện số Polygons",
        description="Hiển thị tổng số Polygon (Face) của các mesh đang hiện trên màn hình (bao gồm cả Alt+D)",
        default=True,
    )
    only_edit_mode: bpy.props.BoolProperty(
        name="Chỉ hiện trong Edit Mode",
        description="Ẩn bảng thông báo khi ra ngoài Object Mode",
        default=False,
    )
    hide_inactive: bpy.props.BoolProperty(
        name="Chỉ hiện khi đang BẬT / Có chọn cạnh",
        description="Ẩn các dòng cảnh báo đang ở trạng thái OFF để màn hình gọn nhất",
        default=False,
    )
    use_global_space: bpy.props.BoolProperty(
        name="Tính theo Global Scale",
        description="Tính chiều dài thực tế đã nhân với Scale của Object",
        default=True,
    )
    font_size: bpy.props.IntProperty(
        name="Cỡ chữ",
        default=13,
        min=9,
        max=28,
    )
    offset_x: bpy.props.IntProperty(
        name="Lề trái (X)",
        default=20,
        min=5,
        max=500,
    )
    offset_y: bpy.props.IntProperty(
        name="Lề dưới (Y)",
        default=25,
        min=5,
        max=500,
    )


def draw_overlay_popover(self, context):
    """Thêm phần điều khiển vào bảng Viewport Overlays của Blender."""
    if not hasattr(context.scene, "modeling_hud_props"):
        return
    props = context.scene.modeling_hud_props
    layout = self.layout
    layout.separator()

    col = layout.column(align=True)
    col.label(text="Modeling HUD (Góc dưới trái)")
    col.prop(props, "show_hud", text="Hiển thị Modeling HUD")

    if props.show_hud:
        sub = col.column(align=True)
        row_stats = sub.row(align=True)
        row_stats.prop(props, "show_tris", text="Triangles")
        row_stats.prop(props, "show_polys", text="Polygons")
        sub.separator()
        sub.prop(props, "only_edit_mode")
        sub.prop(props, "hide_inactive")
        sub.prop(props, "use_global_space")
        row = sub.row(align=True)
        row.prop(props, "font_size")
        row = sub.row(align=True)
        row.prop(props, "offset_x")
        row.prop(props, "offset_y")


classes = (MODELINGHUD_Properties,)


def register():
    global _draw_handler
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.modeling_hud_props = bpy.props.PointerProperty(type=MODELINGHUD_Properties)
    bpy.types.VIEW3D_PT_overlay.append(draw_overlay_popover)

    if _draw_handler is None:
        _draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            draw_modeling_hud, (), 'WINDOW', 'POST_PIXEL'
        )


def unregister():
    global _draw_handler
    if _draw_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, 'WINDOW')
        _draw_handler = None

    bpy.types.VIEW3D_PT_overlay.remove(draw_overlay_popover)
    del bpy.types.Scene.modeling_hud_props

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()