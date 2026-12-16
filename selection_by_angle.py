bl_info = {
    "name": "Max-Style Select By Angle",
    "author": "Custom Blender Addon",
    "version": (1, 0, 1),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > Max Angle (Edit Mode)",
    "description": "Chọn Face theo góc tương tự chức năng Select By Angle của 3ds Max",
    "category": "Mesh",
}

import bpy
import bmesh
import math
from collections import deque
from bpy.props import FloatProperty, BoolProperty, EnumProperty


def flood_fill_faces_by_angle(bm, seed_faces, angle_deg, mode='NEIGHBOR', stop_at_seam=False, stop_at_sharp=False):
    """Thuật toán BFS tìm các face liền kề nằm trong ngưỡng góc cho phép."""
    angle_rad = math.radians(angle_deg)
    visited = set(seed_faces)
    queue = deque((f, f.normal.copy()) for f in seed_faces)

    while queue:
        curr_face, seed_normal = queue.popleft()
        if curr_face.normal.length == 0:
            continue

        for edge in curr_face.edges:
            if stop_at_seam and edge.seam:
                continue
            if stop_at_sharp and not edge.smooth:
                continue

            for neighbor in edge.link_faces:
                if neighbor not in visited and not neighbor.hide:
                    if neighbor.normal.length == 0:
                        continue

                    ref_normal = seed_normal if mode == 'SEED' else curr_face.normal
                    if ref_normal.angle(neighbor.normal) <= angle_rad:
                        visited.add(neighbor)
                        queue.append((neighbor, seed_normal))

    return visited


class MESH_OT_expand_by_angle(bpy.types.Operator):
    """Mở rộng vùng chọn Face hiện tại theo góc (có thể kéo thanh trượt Live)"""
    bl_idname = "mesh.max_expand_by_angle"
    bl_label = "Select Contiguous Faces by Angle"
    bl_options = {'REGISTER', 'UNDO'}

    angle: FloatProperty(
        name="Angle Threshold",
        description="Góc tối đa giữa các mặt (Độ)",
        default=45.0,
        min=0.0,
        max=180.0,
        step=100,
        subtype='ANGLE' if bpy.app.version < (3, 0, 0) else 'NONE'
    )
    compare_mode: EnumProperty(
        name="Compare Mode",
        description="Cách tính góc giữa các mặt",
        items=[
            ('NEIGHBOR', "Step-by-Step (Liền kề)", "So góc giữa 2 mặt sát nhau"),
            ('SEED', "From Seed (Mặt gốc)", "So góc với mặt được chọn ban đầu (chuẩn cho bề mặt cong)")
        ],
        default='NEIGHBOR'
    )
    stop_at_seam: BoolProperty(
        name="Stop at UV Seam",
        description="Không lan qua cạnh UV Seam",
        default=False
    )
    stop_at_sharp: BoolProperty(
        name="Stop at Sharp Edge",
        description="Không lan qua cạnh đánh dấu Sharp",
        default=False
    )

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def invoke(self, context, event):
        scene_props = context.scene.max_angle_props
        self.angle = scene_props.angle
        self.compare_mode = scene_props.compare_mode
        self.stop_at_seam = scene_props.stop_at_seam
        self.stop_at_sharp = scene_props.stop_at_sharp
        return self.execute(context)

    def execute(self, context):
        obj = context.edit_object
        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()

        seed_faces = [f for f in bm.faces if f.select and not f.hide]
        if not seed_faces:
            self.report({'WARNING'}, "Hãy chọn ít nhất 1 Face trước!")
            return {'CANCELLED'}

        selected_faces = flood_fill_faces_by_angle(
            bm,
            seed_faces,
            self.angle,
            mode=self.compare_mode,
            stop_at_seam=self.stop_at_seam,
            stop_at_sharp=self.stop_at_sharp
        )

        for f in selected_faces:
            f.select = True

        bm.select_flush_mode()
        bmesh.update_edit_mesh(me)
        return {'FINISHED'}


# ---- Vùng 3D cho operator modal bấm từ Sidebar (N_Addons, 2026-12) ----
# Bấm nút trong Sidebar thì context.region là vùng UI (region_data = None): chiếu điểm / đọc chuột
# phải dùng vùng WINDOW của cùng area, chuột tính theo toạ độ cửa sổ.
def _view3d_region(context, event=None, prefer=None):
    """-> (region WINDOW, RegionView3D) của 3D View đang dùng; (None, None) nếu không có."""
    reg = context.region
    if reg is not None and reg.type == 'WINDOW' and context.region_data is not None:
        return reg, context.region_data
    area = context.area
    cands = [r for r in (area.regions if area else ()) if r.type == 'WINDOW' and r.data is not None]
    if not cands:
        return None, None
    if prefer is not None:
        for r in cands:
            if r == prefer:
                return r, r.data
    if event is not None:
        for r in cands:
            if r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height:
                return r, r.data
    return cands[-1], cands[-1].data


def _mouse_in_view(context, region, event):
    """Chuột nằm trong vùng 3D và KHÔNG đè lên Sidebar / Toolbar / Header (kể cả khi các vùng này nằm chồng lên viewport)."""
    mx, my = event.mouse_x, event.mouse_y
    if region is None or not (region.x <= mx < region.x + region.width and region.y <= my < region.y + region.height):
        return False
    for r in (context.area.regions if context.area else ()):
        if r.type == 'WINDOW' or r.width <= 1 or r.height <= 1:
            continue
        if r.x <= mx < r.x + r.width and r.y <= my < r.y + r.height:
            return False
    return True


def _mouse_region_co(region, event):
    return (event.mouse_x - region.x, event.mouse_y - region.y)


class VIEW3D_OT_modal_select_by_angle(bpy.types.Operator):
    """Chế độ Click chọn trực tiếp theo góc giống 3ds Max (By Angle Toggle)"""
    bl_idname = "view3d.max_modal_select_by_angle"
    bl_label = "3ds Max Interactive By Angle"
    bl_options = {'REGISTER', 'UNDO'}

    _is_running = False

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and context.edit_object is not None

    def update_header(self, context):
        props = context.scene.max_angle_props
        msg = (
            f"[3ds Max By Angle: ON]  Góc: {props.angle:.1f}°  |  "
            f"LMB: Chọn  |  Shift+LMB: Cộng thêm  |  Ctrl+LMB: Trừ bớt  |  "
            f"Ctrl+Wheel: Chỉnh góc  |  RMB / ESC: Thoát"
        )
        context.area.header_text_set(msg)

    def invoke(self, context, event):
        if VIEW3D_OT_modal_select_by_angle._is_running:
            VIEW3D_OT_modal_select_by_angle._is_running = False
            return {'CANCELLED'}

        self._region = _view3d_region(context, event)[0]
        if self._region is None:
            self.report({'WARNING'}, "Cần chạy trong cửa sổ 3D Viewport.")
            return {'CANCELLED'}

        # Tự động chuyển sang chế độ chọn Face
        context.tool_settings.mesh_select_mode = (False, False, True)

        VIEW3D_OT_modal_select_by_angle._is_running = True
        context.window_manager.modal_handler_add(self)
        self.update_header(context)
        context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        try:
            return self._modal(context, event)
        except Exception:
            import traceback
            traceback.print_exc()
            self.finish(context)
            self.report({'ERROR'}, "Select By Angle: lỗi, đã tắt chế độ (chi tiết trong System Console).")
            return {'CANCELLED'}

    def _modal(self, context, event):
        if not VIEW3D_OT_modal_select_by_angle._is_running or context.mode != 'EDIT_MESH':
            self.finish(context)
            return {'CANCELLED'}

        props = context.scene.max_angle_props

        # Thoát chế độ khi bấm ESC hoặc Chuột phải
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.finish(context)
            return {'FINISHED'}

        # Giữ Ctrl + Lăn chuột để tăng/giảm góc nhanh
        if event.ctrl and event.type in {'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} and event.value == 'PRESS':
            step = 5.0 if not event.shift else 1.0
            if event.type == 'WHEELUPMOUSE':
                props.angle = min(180.0, props.angle + step)
            else:
                props.angle = max(0.0, props.angle - step)
            self.update_header(context)
            context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        # Click chuột trái để chọn theo góc (Bỏ qua nếu giữ Alt để xoay camera kiểu 3ds Max)
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS' and not event.alt:
            # Kiểm tra xem click có nằm trong vùng 3D Viewport không (không tính Sidebar / Toolbar / Header)
            region, _rv3d = _view3d_region(context, event, self._region)
            if _mouse_in_view(context, region, event):

                obj = context.edit_object
                me = obj.data
                bm = bmesh.from_edit_mesh(me)
                bm.faces.ensure_lookup_table()

                # Lưu lại các face đang được chọn trước đó
                prev_selected_indices = {f.index for f in bm.faces if f.select}

                # Dùng bộ chọn native của Blender để lấy đúng face dưới trỏ chuột
                # chạy trong vùng 3D (bấm từ Sidebar thì context.region là vùng UI -> view3d.select làm crash Blender)
                with context.temp_override(region=region):
                    bpy.ops.view3d.select(
                        extend=False,
                        deselect_all=True,
                        location=_mouse_region_co(region, event)
                    )

                bm = bmesh.from_edit_mesh(me)
                bm.faces.ensure_lookup_table()
                clicked_faces = [f for f in bm.faces if f.select and not f.hide]

                if clicked_faces:
                    new_cluster = flood_fill_faces_by_angle(
                        bm,
                        clicked_faces,
                        props.angle,
                        mode=props.compare_mode,
                        stop_at_seam=props.stop_at_seam,
                        stop_at_sharp=props.stop_at_sharp
                    )
                    cluster_indices = {f.index for f in new_cluster}

                    if event.shift:
                        final_indices = prev_selected_indices | cluster_indices
                    elif event.ctrl:
                        final_indices = prev_selected_indices - cluster_indices
                    else:
                        final_indices = cluster_indices

                    for f in bm.faces:
                        f.select = (f.index in final_indices)
                else:
                    # Nếu click ra ngoài khoảng trống: giữ nguyên nếu bấm Shift/Ctrl, bỏ chọn nếu click thường
                    if event.shift or event.ctrl:
                        for f in bm.faces:
                            f.select = (f.index in prev_selected_indices)

                bm.select_flush_mode()
                bmesh.update_edit_mesh(me)
                bpy.ops.ed.undo_push(message="Select By Angle")
                return {'RUNNING_MODAL'}

        return {'PASS_THROUGH'}

    def finish(self, context):
        VIEW3D_OT_modal_select_by_angle._is_running = False
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()


class MaxAngleProperties(bpy.types.PropertyGroup):
    angle: FloatProperty(
        name="Angle",
        description="Ngưỡng góc tối đa (0° - 180°)",
        default=45.0,
        min=0.0,
        max=180.0
    )
    compare_mode: EnumProperty(
        name="Mode",
        description="Cách đo góc",
        items=[
            ('NEIGHBOR', "Liền kề (Step)", "Đo góc giữa 2 mặt sát nhau"),
            ('SEED', "Mặt gốc (Seed)", "Đo góc so với mặt được click ban đầu")
        ],
        default='NEIGHBOR'
    )
    stop_at_seam: BoolProperty(
        name="Chặn bởi UV Seam",
        default=False
    )
    stop_at_sharp: BoolProperty(
        name="Chặn bởi Sharp Edge",
        default=False
    )


class VIEW3D_PT_max_select_by_angle(bpy.types.Panel):
    bl_label = "Select By Angle (3ds Max)"
    bl_idname = "VIEW3D_PT_max_select_by_angle"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Max Angle'

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        layout = self.layout
        props = context.scene.max_angle_props

        box = layout.box()
        box.label(text="Thiết lập góc:", icon='DRIVER_ROTATIONAL_DIFFERENCE')
        box.prop(props, "angle", slider=True)
        box.prop(props, "compare_mode", text="Kiểu đo")
        box.prop(props, "stop_at_seam")
        box.prop(props, "stop_at_sharp")

        layout.separator()

        # Chế độ 1: Interactive Click giống 3ds Max
        col = layout.column(align=True)
        is_running = VIEW3D_OT_modal_select_by_angle._is_running
        btn_text = "Đang bật By Angle (ESC để tắt)" if is_running else "Bật Click By Angle (Kiểu 3ds Max)"
        btn_icon = 'PAUSE' if is_running else 'RESTRICT_SELECT_OFF'
        col.operator(
            "view3d.max_modal_select_by_angle",
            text=btn_text,
            icon=btn_icon,
            depress=is_running
        )

        layout.separator()

        # Chế độ 2: Lan từ mặt đang chọn
        col2 = layout.column(align=True)
        col2.operator(
            "mesh.max_expand_by_angle",
            text="Lan từ Face đang chọn",
            icon='FACESEL'
        )


classes = (
    MaxAngleProperties,
    MESH_OT_expand_by_angle,
    VIEW3D_OT_modal_select_by_angle,
    VIEW3D_PT_max_select_by_angle,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.max_angle_props = bpy.props.PointerProperty(type=MaxAngleProperties)


def unregister():
    VIEW3D_OT_modal_select_by_angle._is_running = False
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.max_angle_props


if __name__ == "__main__":
    register()