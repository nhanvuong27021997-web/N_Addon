bl_info = {
    "name": "Smart Clean Collapse (Building Merger)",
    "author": "3D Workflow Assistant",
    "version": (1, 0, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N) > Clean Collapse / Right-Click Object Menu",
    "description": "Collapse/Join multiple objects, instances, arrays, and mirrored meshes while fixing flipped faces and preserving locked custom normals.",
    "category": "Object",
}

import bpy
from mathutils import Matrix


class OBJECT_OT_smart_clean_collapse(bpy.types.Operator):
    bl_idname = "object.smart_clean_collapse"
    bl_label = "Smart Clean Collapse"
    bl_description = (
        "Gộp toàn bộ object đang chọn thành 1 mesh sạch: tự động bake Modifier/Array, "
        "xử lý Instance, tự flip lại mặt bị Mirror âm và bảo toàn Lock Normal"
    )
    bl_options = {'REGISTER', 'UNDO'}

    normal_mode: bpy.props.EnumProperty(
        name="Chế độ Normal",
        description="Cách xử lý Custom Split Normals (Lock Normal) khi gộp",
        items=[
            (
                'BAKE_ALL',
                "Lock toàn bộ Shading hiện tại (Khuyên dùng)",
                "Giữ nguyên 100% shading và Lock Normal hiện tại trên Viewport cho mọi object",
            ),
            (
                'PRESERVE_ONLY',
                "Chỉ giữ Object đã có Lock Normal",
                "Chỉ tính lại Custom Normal nếu trong nhóm gộp có sẵn Lock Normal",
            ),
            (
                'CLEAR',
                "Xóa hết Lock Normal",
                "Gộp, sửa mặt bị flip và mở khóa toàn bộ Custom Normal",
            ),
        ],
        default='BAKE_ALL',
    )

    reset_rotation_scale: bpy.props.BoolProperty(
        name="Reset Rotation & Scale về (0,0,0) / (1,1,1)",
        description="Giữ vị trí Pivot của Active Object nhưng đưa Rotation về 0 và Scale về 1 chuẩn Game Engine",
        default=True,
    )

    include_curves: bpy.props.BoolProperty(
        name="Gộp luôn cả Curve / Text",
        description="Tự động convert các ống nước, dây điện bằng Curve đang chọn sang Mesh để gộp chung",
        default=True,
    )

    realize_collection_instances: bpy.props.BoolProperty(
        name="Bung Collection Instance (Empty)",
        description="Nếu chọn cả Empty dạng Collection Instance thì tự bung ra thành Mesh thật để gộp",
        default=True,
    )

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        # 1. Bung Collection Instances nếu có chọn
        if self.realize_collection_instances:
            inst_empties = [
                o for o in context.selected_objects
                if o.type == 'EMPTY' and o.instance_type != 'NONE'
            ]
            if inst_empties:
                bpy.ops.object.duplicates_make_real(use_base_parent=False, use_hierarchy=False)
                for emp in inst_empties:
                    if emp.name in bpy.data.objects:
                        bpy.data.objects.remove(emp, do_unlink=True)

        valid_types = {'MESH', 'CURVE', 'SURFACE', 'FONT'} if self.include_curves else {'MESH'}
        selected_objs = [o for o in context.selected_objects if o.type in valid_types]

        if not selected_objs:
            self.report({'WARNING'}, "Hãy chọn ít nhất 1 Mesh Object để Collapse!")
            return {'CANCELLED'}

        active_obj = context.view_layer.objects.active
        if not active_obj or active_obj not in selected_objs:
            active_obj = selected_objs[0]

        # 2. Xác định ma trận gốc (Pivot) cho Mesh sau khi gộp
        if self.reset_rotation_scale:
            target_matrix = Matrix.Translation(active_obj.matrix_world.to_translation())
        else:
            loc, rot, _ = active_obj.matrix_world.decompose()
            target_matrix = Matrix.Translation(loc) @ rot.to_matrix().to_4x4()

        target_matrix_inv = target_matrix.inverted_safe()

        # 3. PASS 1: Đọc dữ liệu đã tính Modifier từ Depsgraph TRƯỚC KHI thay đổi bất kỳ Transform nào
        # Giúp Array (Object Offset / Constant Offset), Mirror, Shrinkwrap, Boolean không bao giờ bị lệch vị trí
        depsgraph = context.evaluated_depsgraph_get()
        eval_data = []
        any_custom_normals = (self.normal_mode == 'BAKE_ALL')

        for obj in selected_objs:
            eval_obj = obj.evaluated_get(depsgraph)
            try:
                new_mesh = bpy.data.meshes.new_from_object(
                    eval_obj,
                    preserve_all_data_layers=True,
                    depsgraph=depsgraph
                )
            except Exception:
                continue

            if len(new_mesh.vertices) == 0:
                bpy.data.meshes.remove(new_mesh)
                continue

            # Bảo toàn Material nếu được gán ở cấp Object thay vì cấp Data
            for i, slot in enumerate(obj.material_slots):
                if slot.link == 'OBJECT' and i < len(new_mesh.materials):
                    new_mesh.materials[i] = slot.material

            if new_mesh.has_custom_normals and self.normal_mode != 'CLEAR':
                any_custom_normals = True

            eval_data.append((obj, new_mesh, obj.matrix_world.copy()))

        if not eval_data:
            self.report({'WARNING'}, "Không có dữ liệu hình học hợp lệ để gộp!")
            return {'CANCELLED'}

        # 4. PASS 2: Biến đổi đỉnh về không gian đích, tự Flip mặt bị Scale âm và tái tạo Lock Normal
        flipped_count = 0
        for obj, new_mesh, orig_world_mat in eval_data:
            rel_mat = target_matrix_inv @ orig_world_mat
            mat_3x3 = rel_mat.to_3x3()
            is_negative = (mat_3x3.determinant() < 0.0)
            if is_negative:
                flipped_count += 1

            if len(new_mesh.loops) > 0 and len(new_mesh.polygons) > 0:
                if any_custom_normals and self.normal_mode != 'CLEAR':
                    # Hỗ trợ tương thích cả Blender 3.6 lẫn Blender 4.0 - 4.5+
                    if hasattr(new_mesh, "calc_normals_split"):
                        new_mesh.calc_normals_split()

                    if hasattr(new_mesh, "corner_normals"):
                        local_normals = [cn.vector.copy() for cn in new_mesh.corner_normals]
                    else:
                        local_normals = [l.normal.copy() for l in new_mesh.loops]

                    # Ma trận biến đổi chuẩn cho Vector pháp tuyến: Inverse-Transpose
                    normal_mat = mat_3x3.inverted_safe().transposed()

                    if is_negative:
                        # Lưu ánh xạ (Polygon Index -> {Vertex Index: World Normal}) trước khi đảo thứ tự đỉnh của mặt
                        loops = new_mesh.loops
                        poly_vert_normals = []
                        for p in new_mesh.polygons:
                            v_map = {}
                            for l_idx in p.loop_indices:
                                v_map[loops[l_idx].vertex_index] = (normal_mat @ local_normals[l_idx]).normalized()
                            poly_vert_normals.append(v_map)

                        new_mesh.transform(rel_mat)
                        new_mesh.flip_normals()
                        new_mesh.update()

                        new_normals = [None] * len(loops)
                        for p_idx, p in enumerate(new_mesh.polygons):
                            v_map = poly_vert_normals[p_idx]
                            for l_idx in p.loop_indices:
                                new_normals[l_idx] = v_map[loops[l_idx].vertex_index]
                    else:
                        new_mesh.transform(rel_mat)
                        new_mesh.update()
                        new_normals = [(normal_mat @ n).normalized() for n in local_normals]

                    if hasattr(new_mesh, "use_auto_smooth"):
                        new_mesh.use_auto_smooth = True
                    new_mesh.normals_split_custom_set(new_normals)
                else:
                    new_mesh.transform(rel_mat)
                    if is_negative:
                        new_mesh.flip_normals()
                    new_mesh.update()
            else:
                new_mesh.transform(rel_mat)

        # 5. PASS 3: Giữ nguyên vị trí các Object con bên ngoài (nếu không được chọn)
        selected_set = {item[0] for item in eval_data}
        for scene_obj in context.scene.objects:
            if scene_obj not in selected_set and scene_obj.parent in selected_set:
                saved_mat = scene_obj.matrix_world.copy()
                scene_obj.parent = None
                scene_obj.matrix_world = saved_mat

        # 6. PASS 4: Gán dữ liệu Mesh mới vào Object, đồng bộ Matrix và Join
        join_objs = []
        old_meshes_to_clean = set()

        for obj, new_mesh, _ in eval_data:
            obj.parent = None
            obj.constraints.clear()
            obj.modifiers.clear()

            if obj.type == 'MESH':
                old_me = obj.data
                for slot in obj.material_slots:
                    if slot.link == 'OBJECT':
                        slot.link = 'DATA'
                obj.data = new_mesh
                if old_me and old_me.users == 0:
                    old_meshes_to_clean.add(old_me)
                obj.matrix_world = target_matrix
                join_objs.append(obj)
            else:
                new_obj = bpy.data.objects.new(obj.name, new_mesh)
                for col in obj.users_collection:
                    col.objects.link(new_obj)
                new_obj.matrix_world = target_matrix
                if obj == active_obj:
                    active_obj = new_obj
                bpy.data.objects.remove(obj, do_unlink=True)
                join_objs.append(new_obj)

        if active_obj not in join_objs:
            active_obj = join_objs[0]

        bpy.ops.object.select_all(action='DESELECT')
        for o in join_objs:
            o.select_set(True)
        context.view_layer.objects.active = active_obj

        if len(join_objs) > 1:
            bpy.ops.object.join()

        if self.normal_mode == 'CLEAR' and active_obj.data.has_custom_normals:
            bpy.ops.mesh.customdata_custom_splitnormals_clear()

        # Dọn rác bộ nhớ các Mesh cũ không còn sử dụng
        for old_me in old_meshes_to_clean:
            try:
                if old_me.users == 0:
                    bpy.data.meshes.remove(old_me)
            except ReferenceError:
                pass

        self.report(
            {'INFO'},
            f"Đã gộp {len(join_objs)} object thành '{active_obj.name}' (Tự sửa {flipped_count} object bị ngược mặt Mirror)."
        )
        return {'FINISHED'}


class VIEW3D_PT_smart_clean_collapse(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Clean Collapse'
    bl_label = 'Smart Clean Collapse'

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.scale_y = 1.4
        col.operator("object.smart_clean_collapse", icon='AUTOMERGE_ON')


def draw_context_menu(self, context):
    self.layout.separator()
    self.layout.operator("object.smart_clean_collapse", icon='AUTOMERGE_ON')


classes = (
    OBJECT_OT_smart_clean_collapse,
    VIEW3D_PT_smart_clean_collapse,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_object_context_menu.append(draw_context_menu)


def unregister():
    bpy.types.VIEW3D_MT_object_context_menu.remove(draw_context_menu)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()