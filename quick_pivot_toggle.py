bl_info = {
    "name": "Smart Pivot Toggle",
    "author": "AI Collaborator",
    "version": (1, 1, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Edit Mode (Shortcut: Alt + Q)",
    "description": "Bấm 1 lần chỉnh trục theo Vertex/Edge/Face, bấm lần nữa trả về mặc định ban đầu",
    "category": "3D View",
}

import bpy
import bmesh

class VIEW3D_OT_smart_pivot_toggle(bpy.types.Operator):
    """Chuyển đổi trục Pivot theo vùng chọn hoặc khôi phục về mặc định"""
    bl_idname = "view3d.smart_pivot_toggle"
    bl_label = "Toggle Smart Pivot"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D'

    def execute(self, context):
        scene = context.scene
        slot = scene.transform_orientation_slots[0]
        
        # Kiểm tra trực tiếp xem trục SmartPivot_Temp có đang bật hay không
        is_active = (slot.type == "SmartPivot_Temp")

        if not is_active:
            # --- BẬT: CĂN CHỈNH HƯỚNG TRỤC THEO VÙNG CHỌN ---
            obj = context.active_object
            if not obj or obj.mode != 'EDIT' or obj.type != 'MESH':
                self.report({'WARNING'}, "Hãy vào chế độ Edit Mode của Mesh và chọn Vertex/Edge/Face!")
                return {'CANCELLED'}

            # Kiểm tra xem có điểm/cạnh/mặt nào đang được chọn không
            bm = bmesh.from_edit_mesh(obj.data)
            has_selection = any(v.select for v in bm.verts)
            
            if not has_selection:
                self.report({'WARNING'}, "Chưa chọn Vertex, Edge hoặc Face nào!")
                return {'CANCELLED'}

            # 1. Lưu lại trạng thái Orientation và Pivot ban đầu (không đụng tới 3D Cursor)
            scene["spt_prev_orientation"] = slot.type
            scene["spt_prev_pivot"] = scene.tool_settings.transform_pivot_point

            # 2. Tạo trục Orientation tùy chỉnh từ vùng chọn
            try:
                bpy.ops.transform.create_orientation(
                    name="SmartPivot_Temp", 
                    use=True, 
                    overwrite=True
                )
                slot.type = "SmartPivot_Temp"
            except Exception as e:
                self.report({'ERROR'}, f"Không thể tạo trục từ vùng chọn: {e}")
                return {'CANCELLED'}

            # 3. Đặt Pivot về MEDIAN_POINT để trục luôn đi theo lưới khi kéo
            scene.tool_settings.transform_pivot_point = 'MEDIAN_POINT'

            self.report({'INFO'}, "Smart Pivot: ĐÃ BẬT (Theo vùng chọn)")

        else:
            # --- TẮT: KHÔI PHỤC VỀ MẶC ĐỊNH BAN ĐẦU ---
            # 1. Xóa Orientation tạm thời
            try:
                slot.type = "SmartPivot_Temp"
                bpy.ops.transform.delete_orientation()
            except Exception:
                pass

            # 2. Khôi phục Orientation cũ
            prev_ori = scene.get("spt_prev_orientation", 'GLOBAL')
            if prev_ori == "SmartPivot_Temp":
                prev_ori = 'GLOBAL'
            try:
                slot.type = prev_ori
            except Exception:
                slot.type = 'GLOBAL'

            # 3. Khôi phục Pivot Point cũ (nếu trước đó lỡ kẹt ở CURSOR thì trả về MEDIAN_POINT)
            prev_pivot = scene.get("spt_prev_pivot", 'MEDIAN_POINT')
            if prev_pivot == 'CURSOR':
                prev_pivot = 'MEDIAN_POINT'
            scene.tool_settings.transform_pivot_point = prev_pivot

            self.report({'INFO'}, "Smart Pivot: ĐÃ TẮT (Về mặc định)")

        # Làm mới khung nhìn 3D View ngay lập tức
        if context.area:
            context.area.tag_redraw()

        return {'FINISHED'}


# --- GIAO DIỆN CHỈNH PHÍM TẮT TRONG PREFERENCES ---
class SmartPivotPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    def draw(self, context):
        layout = self.layout
        layout.label(text="Cài đặt phím tắt (Mặc định: Alt + Q):")
        
        wm = context.window_manager
        kc = wm.keyconfigs.user
        if kc:
            km = kc.keymaps.get('3D View')
            if km:
                for kmi in km.keymap_items:
                    if kmi.idname == VIEW3D_OT_smart_pivot_toggle.bl_idname:
                        col = layout.column()
                        col.context_pointer_set("keymap", km)
                        col.prop(kmi, "type", text="Phím tắt hiện tại", full_event=True)
                        col.prop(kmi, "active", text="Kích hoạt")
                        break


# --- ĐĂNG KÝ ADD-ON & PHÍM TẮT ---
addon_keymaps = []

def register():
    bpy.utils.register_class(VIEW3D_OT_smart_pivot_toggle)
    bpy.utils.register_class(SmartPivotPreferences)

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name='3D View', space_type='VIEW_3D')
        kmi = km.keymap_items.new(
            VIEW3D_OT_smart_pivot_toggle.bl_idname, 
            type='Q', 
            value='PRESS', 
            alt=True
        )
        addon_keymaps.append((km, kmi))

def unregister():
    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()

    bpy.utils.unregister_class(SmartPivotPreferences)
    bpy.utils.unregister_class(VIEW3D_OT_smart_pivot_toggle)

if __name__ == "__main__":
    register()