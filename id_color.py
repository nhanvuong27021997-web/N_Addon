bl_info = {
    "name": "ID Color Material",
    "author": "You",
    "version": (1, 5),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar > ID Color",
    "description": "Tạo material màu ID tương phản cao, gán theo face / object / random / chung 1 material + dọn dẹp",
    "category": "Material",
}

import bpy
import bmesh
import colorsys
import random

# ---- Sinh màu ID tương phản cao (golden ratio hue) ----
GOLDEN = 0.618033988749895


def _count_id_materials():
    """Đếm tổng số material ID đã tồn tại trong file để hue luôn tiến đều."""
    return sum(1 for m in bpy.data.materials if m.get("is_id_color"))


def get_next_id_color():
    count = _count_id_materials()
    h = (count * GOLDEN) % 1.0
    s = 0.85
    v = 0.9
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (r, g, b, 1.0)


def create_id_material(name="ID_Color", color=None):
    if color is None:
        color = get_next_id_color()
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat["is_id_color"] = True
    mat.diffuse_color = color

    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.0
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.0
    return mat


# ================= FACE MODE =================
def assign_material_to_selected_faces(context):
    obj = context.active_object
    if not obj or obj.type != 'MESH' or obj.mode != 'EDIT':
        return {'CANCELLED'}

    mesh = obj.data
    bm = bmesh.from_edit_mesh(mesh)
    selected_faces = [f for f in bm.faces if f.select]
    if not selected_faces:
        return {'CANCELLED'}

    mat = create_id_material()
    obj.data.materials.append(mat)
    mat_index = len(obj.data.materials) - 1

    for f in selected_faces:
        f.material_index = mat_index

    bmesh.update_edit_mesh(mesh)
    return {'FINISHED'}


# ================= OBJECT MODE =================
def assign_material_to_object(obj):
    """Gán material ID mới cho TOÀN BỘ mesh của object (thay slot cũ)."""
    if not obj or obj.type != 'MESH':
        return False

    mat = create_id_material()

    obj.data.materials.clear()
    obj.data.materials.append(mat)

    for poly in obj.data.polygons:
        poly.material_index = 0

    return True


# ================= RANDOM BATCH =================
def assign_random_unique_to_objects(objects):
    """Gán cho mỗi object một màu ID ngẫu nhiên KHÔNG TRÙNG nhau."""
    meshes = [o for o in objects if o and o.type == 'MESH']
    if not meshes:
        return 0, 0

    n = len(meshes)
    hues = [(i / n) % 1.0 for i in range(n)]
    random.shuffle(hues)
    jitter = (1.0 / n) * 0.35 if n > 1 else 0.0

    count = 0
    for obj, base_h in zip(meshes, hues):
        h = (base_h + random.uniform(-jitter, jitter)) % 1.0
        s = random.uniform(0.80, 0.95)
        v = random.uniform(0.85, 1.0)
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        color = (r, g, b, 1.0)

        mat = create_id_material(name=f"ID_{obj.name}", color=color)

        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for poly in obj.data.polygons:
            poly.material_index = 0

        count += 1

    return count, count


# ================= SHARED SINGLE MATERIAL =================
def assign_shared_material(objects, use_active_slot=False):
    """Gán CÙNG MỘT material cho tất cả object được chọn."""
    meshes = [o for o in objects if o and o.type == 'MESH']
    if not meshes:
        return 0, None

    shared_mat = None

    if use_active_slot:
        active = bpy.context.view_layer.objects.active
        candidates = ([active] + meshes) if active in meshes else meshes
        for o in candidates:
            if o and o.material_slots:
                if o.active_material_index < len(o.material_slots):
                    slot = o.material_slots[o.active_material_index]
                else:
                    slot = o.material_slots[0]
                if slot.material:
                    shared_mat = slot.material
                    break

    if shared_mat is None:
        shared_mat = create_id_material(name="ID_Shared")

    count = 0
    for obj in meshes:
        obj.data.materials.clear()
        obj.data.materials.append(shared_mat)
        for poly in obj.data.polygons:
            poly.material_index = 0
        count += 1

    return count, shared_mat


# ================= CLEANUP UNUSED ID MATERIALS =================
def _collect_used_materials():
    """Thu thập tất cả material đang được dùng bởi bất kỳ object / mesh nào."""
    used = set()

    # Material gán vào object (slots)
    for obj in bpy.data.objects:
        if obj.material_slots:
            for slot in obj.material_slots:
                if slot.material:
                    used.add(slot.material)

    # Material gán trong mesh data (slot dù object có thể đang override)
    for mesh in bpy.data.meshes:
        if mesh.materials:
            for mat in mesh.materials:
                if mat:
                    used.add(mat)

    # Material được dùng trong node group / node tree khác (an toàn)
    for mat in bpy.data.materials:
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if getattr(node, "material", None):
                    used.add(node.material)

    return used


def cleanup_unused_id_materials():
    """Xóa các material ID do addon tạo ra nhưng không còn được dùng.

    Chỉ đụng tới material có property 'is_id_color'. Không xóa material
    của người dùng tạo khác.

    Trả về (số đã xóa, danh sách tên).
    """
    used = _collect_used_materials()

    to_remove = []
    for mat in list(bpy.data.materials):
        # Chỉ material của addon
        if not mat.get("is_id_color"):
            continue
        # Còn được dùng thì giữ
        if mat in used:
            continue
        to_remove.append(mat)

    removed_names = [m.name for m in to_remove]
    # Đánh dấu user_clear trước khi xóa hàng loạt để tránh lỗi tham chiếu
    for mat in to_remove:
        try:
            mat.use_fake_user = False
        except Exception:
            pass
    for mat in to_remove:
        try:
            bpy.data.materials.remove(mat)
        except Exception:
            pass

    return len(to_remove), removed_names


# ================= OPERATORS =================
class IDCOLOR_OT_assign(bpy.types.Operator):
    """Tạo material ID mới và gán vào các face đang chọn (Edit Mode)"""
    bl_idname = "idcolor.assign_material"
    bl_label = "Assign New ID Color to Faces"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj and obj.type == 'MESH'

    def execute(self, context):
        return assign_material_to_selected_faces(context)


class IDCOLOR_OT_assign_object(bpy.types.Operator):
    """Tạo material ID mới và gán cho toàn bộ object đang chọn (Object Mode)"""
    bl_idname = "idcolor.assign_object"
    bl_label = "Assign New ID Color to Object"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects)

    def execute(self, context):
        targets = [o for o in context.selected_objects if o.type == 'MESH']
        if not targets:
            self.report({'WARNING'}, "Không có mesh object nào được chọn")
            return {'CANCELLED'}

        for obj in targets:
            assign_material_to_object(obj)

        self.report({'INFO'}, f"Đã gán ID color cho {len(targets)} object")
        return {'FINISHED'}


class IDCOLOR_OT_random_unique(bpy.types.Operator):
    """Gán màu ID ngẫu nhiên KHÔNG TRÙNG cho tất cả object mesh đang chọn"""
    bl_idname = "idcolor.assign_random_unique"
    bl_label = "Assign Random Unique Colors to Selected"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects)

    def execute(self, context):
        targets = [o for o in context.selected_objects if o.type == 'MESH']
        if not targets:
            self.report({'WARNING'}, "Không có mesh object nào được chọn")
            return {'CANCELLED'}

        n_done, _ = assign_random_unique_to_objects(targets)
        self.report({'INFO'}, f"Đã gán {n_done} màu ID khác nhau")
        return {'FINISHED'}


class IDCOLOR_OT_assign_shared(bpy.types.Operator):
    """Gán CÙNG MỘT material ID cho tất cả object mesh đang chọn"""
    bl_idname = "idcolor.assign_shared"
    bl_label = "Assign Shared Single Material to Selected"
    bl_options = {'REGISTER', 'UNDO'}

    use_active_slot: bpy.props.BoolProperty(
        name="Dùng material đang active",
        description="Dùng material active của object chủ làm material chung; "
                    "nếu không có sẽ tạo ID color mới",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects)

    def execute(self, context):
        targets = [o for o in context.selected_objects if o.type == 'MESH']
        if not targets:
            self.report({'WARNING'}, "Không có mesh object nào được chọn")
            return {'CANCELLED'}

        n_done, mat = assign_shared_material(targets, self.use_active_slot)
        if not mat:
            self.report({'WARNING'}, "Không gán được material chung")
            return {'CANCELLED'}

        self.report({'INFO'},
                    f"Đã gán chung material '{mat.name}' cho {n_done} object")
        return {'FINISHED'}


class IDCOLOR_OT_cleanup_unused(bpy.types.Operator):
    """Xóa các material ID do addon tạo ra nhưng không còn được dùng"""
    bl_idname = "idcolor.cleanup_unused"
    bl_label = "Cleanup Unused ID Materials"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        n_removed, names = cleanup_unused_id_materials()
        if n_removed == 0:
            self.report({'INFO'}, "Không có material ID nào cần dọn")
        else:
            preview = ", ".join(names[:5])
            if len(names) > 5:
                preview += ", ..."
            self.report({'INFO'},
                        f"Đã xóa {n_removed} material ID không dùng: {preview}")
        return {'FINISHED'}


# ================= PANEL =================
class IDCOLOR_PT_panel(bpy.types.Panel):
    bl_label = "ID Color Material"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'ID Color'

    def draw(self, context):
        layout = self.layout
        obj = context.active_object

        # --- Chế độ FACE ---
        col = layout.column(align=True)
        col.label(text="Theo Face (Edit Mode):", icon='FACESEL')
        col.operator("idcolor.assign_material", icon='MATERIAL')

        # --- Chế độ OBJECT ---
        col = layout.column(align=True)
        col.label(text="Theo Object (Object Mode):", icon='OBJECT_DATAMODE')
        col.operator("idcolor.assign_object", icon='MESH_CUBE')

        # --- Random hàng loạt ---
        box = layout.box()
        box.label(text="Hàng loạt (Object Mode):", icon='FILE_REFRESH')
        box.operator("idcolor.assign_random_unique",
                     text="Random Unique màu cho Object chọn",
                     icon='COLOR')

        # --- Chung 1 material ---
        box2 = layout.box()
        box2.label(text="Chung một Material:", icon='LINKED')
        op = box2.operator("idcolor.assign_shared",
                           text="Gán cùng Material cho Object chọn",
                           icon='LINKED')
        box2.prop(op, "use_active_slot")

        # --- Dọn dẹp ---
        box3 = layout.box()
        box3.label(text="Dọn dẹp:", icon='TRASH')
        box3.operator("idcolor.cleanup_unused",
                      text="Xóa material ID không dùng",
                      icon='X')

        # --- Danh sách material ---
        if obj and obj.type == 'MESH':
            box4 = layout.box()
            box4.label(text=f"Materials ({len(obj.material_slots)}):")
            for slot in obj.material_slots:
                mat = slot.material
                if mat:
                    row = box4.row()
                    row.label(text=mat.name, icon='COLOR')
                    row.prop(mat, "diffuse_color", text="")


classes = (
    IDCOLOR_OT_assign,
    IDCOLOR_OT_assign_object,
    IDCOLOR_OT_random_unique,
    IDCOLOR_OT_assign_shared,
    IDCOLOR_OT_cleanup_unused,
    IDCOLOR_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()