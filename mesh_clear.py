bl_info = {
    "name": "Batch Mesh Cleaner",
    "author": "Custom Tool",
    "version": (1, 3, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > CleanUp",
    "description": "Xóa hàng loạt Seam, Sharp, Bevel, Crease, Vertex Group, Normal, UV Channel, Material với giao diện thu gọn",
    "category": "Mesh",
}

import bpy
from bpy.app.handlers import persistent

_last_selection_signature = None


# ------------------------------------------------------------------------
# Hàm xử lý dọn dẹp dữ liệu Mesh cơ bản
# ------------------------------------------------------------------------

def clear_seam(mesh):
    if len(mesh.edges) > 0:
        try:
            mesh.edges.foreach_set("use_seam", [False] * len(mesh.edges))
        except Exception:
            pass
    attr = mesh.attributes.get(".edge_seam")
    if attr:
        try:
            mesh.attributes.remove(attr)
        except Exception:
            pass

def clear_sharp(mesh):
    if len(mesh.edges) > 0:
        try:
            mesh.edges.foreach_set("use_edge_sharp", [False] * len(mesh.edges))
        except Exception:
            pass
    for attr_name in ("sharp_edge", "sharp_face"):
        attr = mesh.attributes.get(attr_name)
        if attr:
            try:
                mesh.attributes.remove(attr)
            except Exception:
                pass

def clear_bevel_weight(mesh):
    if len(mesh.edges) > 0 and hasattr(mesh.edges[0], "bevel_weight"):
        mesh.edges.foreach_set("bevel_weight", [0.0] * len(mesh.edges))
    if len(mesh.vertices) > 0 and hasattr(mesh.vertices[0], "bevel_weight"):
        mesh.vertices.foreach_set("bevel_weight", [0.0] * len(mesh.vertices))
    
    for attr_name in ("bevel_weight_edge", "bevel_weight_vert"):
        attr = mesh.attributes.get(attr_name)
        if attr:
            try:
                mesh.attributes.remove(attr)
            except Exception:
                pass

def clear_crease(mesh):
    if len(mesh.edges) > 0 and hasattr(mesh.edges[0], "crease"):
        mesh.edges.foreach_set("crease", [0.0] * len(mesh.edges))
    if len(mesh.vertices) > 0 and hasattr(mesh.vertices[0], "crease"):
        mesh.vertices.foreach_set("crease", [0.0] * len(mesh.vertices))
        
    for attr_name in ("crease_edge", "crease_vert"):
        attr = mesh.attributes.get(attr_name)
        if attr:
            try:
                mesh.attributes.remove(attr)
            except Exception:
                pass

def clear_vertex_groups(obj):
    if obj.vertex_groups:
        obj.vertex_groups.clear()

def clear_custom_normals(context, obj, mesh):
    context.view_layer.objects.active = obj
    if mesh.has_custom_normals:
        try:
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        except Exception:
            pass
    attr = mesh.attributes.get("custom_normal")
    if attr:
        try:
            mesh.attributes.remove(attr)
        except Exception:
            pass

def clear_sculpt_data(context, obj, mesh):
    context.view_layer.objects.active = obj
    try:
        bpy.ops.mesh.customdata_mask_clear()
    except Exception:
        pass
    for attr_name in (".sculpt_mask", ".sculpt_face_set"):
        attr = mesh.attributes.get(attr_name)
        if attr:
            try:
                mesh.attributes.remove(attr)
            except Exception:
                pass

def clear_color_attributes(mesh):
    if hasattr(mesh, "color_attributes"):
        while len(mesh.color_attributes) > 0:
            mesh.color_attributes.remove(mesh.color_attributes[0])
    elif hasattr(mesh, "vertex_colors"):
        while len(mesh.vertex_colors) > 0:
            mesh.vertex_colors.remove(mesh.vertex_colors[0])

def clear_shape_keys(obj):
    if obj.data.shape_keys:
        obj.shape_key_clear()

def clear_all_uv_maps(mesh):
    while len(mesh.uv_layers) > 0:
        mesh.uv_layers.remove(mesh.uv_layers[0])

def clear_all_materials(mesh):
    mesh.materials.clear()


# ------------------------------------------------------------------------
# Hàm xử lý xóa UV Channel & Material có chọn lọc
# ------------------------------------------------------------------------

def clear_selected_uvs(mesh, props):
    if props.uv_filter_mode == 'BY_NAME':
        checked_names = {item.name for item in props.uv_items if item.is_checked}
        for uv_name in list(checked_names):
            uv_layer = mesh.uv_layers.get(uv_name)
            if uv_layer:
                mesh.uv_layers.remove(uv_layer)
    else:  # 'BY_INDEX'
        checked_indices = [item.index for item in props.uv_index_items if item.is_checked]
        for idx in sorted(checked_indices, reverse=True):
            if 0 <= idx < len(mesh.uv_layers):
                mesh.uv_layers.remove(mesh.uv_layers[idx])

def clear_selected_materials_on_object(context, obj, props):
    checked_mat_names = {item.name for item in props.mat_items if item.is_checked}
    clear_empty = props.clear_empty_mat_slots
    remove_slot = props.mat_remove_slot

    if not checked_mat_names and not clear_empty:
        return

    context.view_layer.objects.active = obj

    for i in range(len(obj.material_slots) - 1, -1, -1):
        slot = obj.material_slots[i]
        mat = slot.material
        should_clear = False

        if mat is None and clear_empty:
            should_clear = True
        elif mat is not None and mat.name in checked_mat_names:
            should_clear = True

        if should_clear:
            if remove_slot:
                obj.active_material_index = i
                try:
                    bpy.ops.object.material_slot_remove()
                except Exception:
                    if i < len(obj.data.materials):
                        obj.data.materials.pop(index=i)
            else:
                slot.material = None


# ------------------------------------------------------------------------
# Hàm đồng bộ danh sách UV & Material từ các Object đang chọn
# ------------------------------------------------------------------------

def sync_uv_and_material_lists(scene, selected_objects):
    props = getattr(scene, "batch_cleaner_props", None)
    if not props:
        return

    selected_meshes = [obj for obj in selected_objects if obj.type == 'MESH' and obj.data]

    old_uv_checks = {item.name: item.is_checked for item in props.uv_items}
    old_uv_idx_checks = {item.index: item.is_checked for item in props.uv_index_items}
    old_mat_checks = {item.name: item.is_checked for item in props.mat_items}

    uv_name_counts = {}
    uv_index_counts = {}
    uv_index_sample_names = {}
    mat_counts = {}
    empty_slot_count = 0

    for obj in selected_meshes:
        mesh = obj.data
        for idx, uv in enumerate(mesh.uv_layers):
            uv_name_counts[uv.name] = uv_name_counts.get(uv.name, 0) + 1
            uv_index_counts[idx] = uv_index_counts.get(idx, 0) + 1
            if idx not in uv_index_sample_names:
                uv_index_sample_names[idx] = set()
            if len(uv_index_sample_names[idx]) < 2:
                uv_index_sample_names[idx].add(uv.name)

        seen_mats_in_obj = set()
        has_empty_in_obj = False
        for slot in obj.material_slots:
            if slot.material:
                seen_mats_in_obj.add(slot.material.name)
            else:
                has_empty_in_obj = True

        for m_name in seen_mats_in_obj:
            mat_counts[m_name] = mat_counts.get(m_name, 0) + 1
        if has_empty_in_obj:
            empty_slot_count += 1

    props.uv_items.clear()
    for uv_name, count in sorted(uv_name_counts.items()):
        item = props.uv_items.add()
        item.name = uv_name
        item.obj_count = count
        item.is_checked = old_uv_checks.get(uv_name, False)

    props.uv_index_items.clear()
    for idx in sorted(uv_index_counts.keys()):
        item = props.uv_index_items.add()
        item.index = idx
        sample_str = ", ".join(sorted(uv_index_sample_names.get(idx, [])))
        item.label = f"Channel {idx + 1} (Slot {idx}): {sample_str}"
        item.obj_count = uv_index_counts[idx]
        item.is_checked = old_uv_idx_checks.get(idx, False)

    props.mat_items.clear()
    for mat_name, count in sorted(mat_counts.items()):
        item = props.mat_items.add()
        item.name = mat_name
        item.obj_count = count
        item.is_checked = old_mat_checks.get(mat_name, False)

    props.empty_slot_obj_count = empty_slot_count


@persistent
def depsgraph_update_handler(scene, depsgraph):
    global _last_selection_signature
    try:
        context = bpy.context
        if not context or not hasattr(context, "selected_objects"):
            return
        selected_meshes = [obj for obj in context.selected_objects if obj.type == 'MESH' and obj.data]
        sig = tuple(
            (
                obj.name,
                tuple(uv.name for uv in obj.data.uv_layers),
                tuple(s.material.name if s.material else "" for s in obj.material_slots),
            )
            for obj in selected_meshes
        )
        if sig != _last_selection_signature:
            _last_selection_signature = sig
            sync_uv_and_material_lists(context.scene, selected_meshes)
    except Exception:
        pass


# ------------------------------------------------------------------------
# Properties (Lưu trạng thái các Checkbox, Danh sách động & Đóng/Mở UI)
# ------------------------------------------------------------------------

class CleanerUVItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="UV Name")
    is_checked: bpy.props.BoolProperty(name="Select", default=False)
    obj_count: bpy.props.IntProperty(name="Object Count", default=0)

class CleanerUVIndexItem(bpy.types.PropertyGroup):
    index: bpy.props.IntProperty(name="Channel Index")
    label: bpy.props.StringProperty(name="Channel Label")
    is_checked: bpy.props.BoolProperty(name="Select", default=False)
    obj_count: bpy.props.IntProperty(name="Object Count", default=0)

class CleanerMaterialItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Material Name")
    is_checked: bpy.props.BoolProperty(name="Select", default=False)
    obj_count: bpy.props.IntProperty(name="Object Count", default=0)

class BatchCleanerProperties(bpy.types.PropertyGroup):
    # Trạng thái đóng/mở các mũi tên xổ xuống (Collapsible UI)
    ui_show_batch: bpy.props.BoolProperty(name="1. Chọn mục cần xóa (Batch)", default=True)
    ui_show_batch_adv: bpy.props.BoolProperty(name="Tùy chọn xóa sạch (Cẩn thận)", default=False)
    ui_show_uv: bpy.props.BoolProperty(name="2. Clear UV Map Channel", default=False)
    ui_show_mat: bpy.props.BoolProperty(name="3. Clear Material", default=False)
    ui_show_quick: bpy.props.BoolProperty(name="4. Xóa nhanh từng mục (1-Click)", default=False)

    # Các thuộc tính Batch cơ bản
    do_seam: bpy.props.BoolProperty(name="Seam", default=True)
    do_sharp: bpy.props.BoolProperty(name="Sharp", default=True)
    do_bevel: bpy.props.BoolProperty(name="Bevel Weight", default=True)
    do_crease: bpy.props.BoolProperty(name="Crease", default=True)
    do_vgroups: bpy.props.BoolProperty(name="Vertex Groups", default=True)
    do_normals: bpy.props.BoolProperty(name="Lock Normals", default=True)
    do_sculpt: bpy.props.BoolProperty(name="Sculpt Mask/Sets", default=True)
    do_colors: bpy.props.BoolProperty(name="Vertex Colors", default=False)
    do_shapekeys: bpy.props.BoolProperty(name="Shape Keys", default=False)
    do_uvs_all: bpy.props.BoolProperty(name="All UV Maps", default=False)
    do_materials_all: bpy.props.BoolProperty(name="All Materials", default=False)

    # Tùy chọn lọc UV Channel
    uv_filter_mode: bpy.props.EnumProperty(
        name="Chế độ lọc UV",
        items=[
            ('BY_NAME', "Theo Tên UV", "Tích chọn UV Map cần xóa theo tên"),
            ('BY_INDEX', "Theo Kênh (Slot)", "Tích chọn UV Map cần xóa theo vị trí Channel 1, 2, 3..."),
        ],
        default='BY_NAME'
    )
    uv_items: bpy.props.CollectionProperty(type=CleanerUVItem)
    uv_index_items: bpy.props.CollectionProperty(type=CleanerUVIndexItem)

    # Tùy chọn lọc Material
    mat_items: bpy.props.CollectionProperty(type=CleanerMaterialItem)
    clear_empty_mat_slots: bpy.props.BoolProperty(
        name="Xóa cả Slot trống (<Empty Slot>)",
        default=False,
        description="Xóa các Material Slot không chứa Material nào"
    )
    empty_slot_obj_count: bpy.props.IntProperty(default=0)
    mat_remove_slot: bpy.props.BoolProperty(
        name="Xóa luôn Slot khỏi Object",
        default=True,
        description="Nếu bật: xóa hẳn Material Slot và giữ nguyên đúng Material của các mặt còn lại. Nếu tắt: chỉ gỡ Material ra khỏi Slot"
    )


# ------------------------------------------------------------------------
# Operators (Thực thi lệnh)
# ------------------------------------------------------------------------

def process_selected_meshes(context, mode_action):
    selected_meshes = [obj for obj in context.selected_objects if obj.type == 'MESH' and obj.data]
    if not selected_meshes:
        return 0

    prev_active = context.view_layer.objects.active
    prev_mode = context.mode

    if prev_mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    props = context.scene.batch_cleaner_props
    processed_data = set()

    for obj in selected_meshes:
        mesh = obj.data

        if mode_action == 'BATCH':
            if props.do_vgroups:
                clear_vertex_groups(obj)
            if props.do_shapekeys:
                clear_shape_keys(obj)
        elif mode_action == 'VGROUPS':
            clear_vertex_groups(obj)
        elif mode_action == 'SHAPEKEYS':
            clear_shape_keys(obj)
        elif mode_action == 'SELECTED_MATERIALS':
            clear_selected_materials_on_object(context, obj, props)

        if mesh in processed_data:
            continue
        processed_data.add(mesh)

        if mode_action == 'BATCH':
            if props.do_seam:
                clear_seam(mesh)
            if props.do_sharp:
                clear_sharp(mesh)
            if props.do_bevel:
                clear_bevel_weight(mesh)
            if props.do_crease:
                clear_crease(mesh)
            if props.do_normals:
                clear_custom_normals(context, obj, mesh)
            if props.do_sculpt:
                clear_sculpt_data(context, obj, mesh)
            if props.do_colors:
                clear_color_attributes(mesh)
            if props.do_uvs_all:
                clear_all_uv_maps(mesh)
            if props.do_materials_all:
                clear_all_materials(mesh)
        elif mode_action == 'SEAM':
            clear_seam(mesh)
        elif mode_action == 'SHARP':
            clear_sharp(mesh)
        elif mode_action == 'BEVEL':
            clear_bevel_weight(mesh)
        elif mode_action == 'CREASE':
            clear_crease(mesh)
        elif mode_action == 'NORMALS':
            clear_custom_normals(context, obj, mesh)
        elif mode_action == 'SCULPT':
            clear_sculpt_data(context, obj, mesh)
        elif mode_action == 'COLORS':
            clear_color_attributes(mesh)
        elif mode_action == 'UVS_ALL':
            clear_all_uv_maps(mesh)
        elif mode_action == 'MATERIALS_ALL':
            clear_all_materials(mesh)
        elif mode_action == 'SELECTED_UVS':
            clear_selected_uvs(mesh, props)

        mesh.update()

    if prev_active:
        context.view_layer.objects.active = prev_active
    if prev_mode != 'OBJECT':
        edit_mode = 'EDIT' if 'EDIT' in prev_mode else prev_mode
        try:
            bpy.ops.object.mode_set(mode=edit_mode)
        except Exception:
            pass

    sync_uv_and_material_lists(context.scene, selected_meshes)
    return len(selected_meshes)


class MESH_OT_batch_cleaner_run(bpy.types.Operator):
    bl_idname = "mesh.batch_cleaner_run"
    bl_label = "Batch Clean Selected"
    bl_description = "Thực thi xóa dữ liệu trên toàn bộ các Object đang được chọn"
    bl_options = {'REGISTER', 'UNDO'}

    action: bpy.props.StringProperty(default='BATCH')

    def execute(self, context):
        count = process_selected_meshes(context, self.action)
        if count == 0:
            self.report({'WARNING'}, "Chưa chọn Object dạng Mesh nào!")
            return {'CANCELLED'}
        
        self.report({'INFO'}, f"Đã xử lý xong {count} Mesh Object!")
        return {'FINISHED'}


class MESH_OT_batch_cleaner_refresh(bpy.types.Operator):
    bl_idname = "mesh.batch_cleaner_refresh"
    bl_label = "Quét lại danh sách UV & Material"
    bl_description = "Quét lại danh sách UV Map và Material từ các Object đang được chọn"

    def execute(self, context):
        sync_uv_and_material_lists(context.scene, context.selected_objects)
        self.report({'INFO'}, "Đã cập nhật danh sách UV & Material!")
        return {'FINISHED'}


class MESH_OT_batch_cleaner_select_list(bpy.types.Operator):
    bl_idname = "mesh.batch_cleaner_select_list"
    bl_label = "Chọn nhanh danh sách"
    bl_description = "Chọn tất cả / Bỏ chọn / Đảo ngược vùng chọn trong danh sách"

    target: bpy.props.StringProperty()
    mode: bpy.props.StringProperty()

    def execute(self, context):
        props = context.scene.batch_cleaner_props
        if self.target == 'UV':
            collection = props.uv_items if props.uv_filter_mode == 'BY_NAME' else props.uv_index_items
        else:
            collection = props.mat_items

        for item in collection:
            if self.mode == 'ALL':
                item.is_checked = True
            elif self.mode == 'NONE':
                item.is_checked = False
            elif self.mode == 'INVERT':
                item.is_checked = not item.is_checked

        if self.target == 'MAT':
            if self.mode == 'ALL':
                props.clear_empty_mat_slots = True
            elif self.mode == 'NONE':
                props.clear_empty_mat_slots = False
            elif self.mode == 'INVERT':
                props.clear_empty_mat_slots = not props.clear_empty_mat_slots

        return {'FINISHED'}


# ------------------------------------------------------------------------
# Giao diện N-Panel (Sidebar) có mũi tên thu gọn
# ------------------------------------------------------------------------

def draw_collapsible_header(box, props, prop_name, title, icon_name=None, refresh_btn=False):
    row = box.row(align=True)
    is_open = getattr(props, prop_name)
    arrow_icon = 'TRIA_DOWN' if is_open else 'TRIA_RIGHT'
    row.prop(props, prop_name, text=title, icon=arrow_icon, emboss=False)
    if icon_name:
        row.label(text="", icon=icon_name)
    if refresh_btn:
        row.operator("mesh.batch_cleaner_refresh", text="", icon='FILE_REFRESH')
    return is_open


class VIEW3D_PT_batch_mesh_cleaner(bpy.types.Panel):
    bl_label = "Batch Mesh Cleaner"
    bl_idname = "VIEW3D_PT_batch_mesh_cleaner"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'CleanUp'

    def draw(self, context):
        layout = self.layout
        props = context.scene.batch_cleaner_props

        # ====================================================================
        # PHẦN 1: XÓA GỘP THEO CHECKBOX (BATCH)
        # ====================================================================
        box1 = layout.box()
        if draw_collapsible_header(box1, props, "ui_show_batch", "1. Xóa gộp (Batch Clean)", 'CHECKBOX_HLT'):
            grid = box1.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            grid.prop(props, "do_seam")
            grid.prop(props, "do_sharp")
            grid.prop(props, "do_bevel")
            grid.prop(props, "do_crease")
            grid.prop(props, "do_vgroups")
            grid.prop(props, "do_normals")
            grid.prop(props, "do_sculpt")

            # Mũi tên phụ cho Tùy chọn nâng cao
            sub_box = box1.box()
            row_adv = sub_box.row(align=True)
            adv_icon = 'TRIA_DOWN' if props.ui_show_batch_adv else 'TRIA_RIGHT'
            row_adv.prop(props, "ui_show_batch_adv", text="Tùy chọn xóa sạch (Cẩn thận)", icon=adv_icon, emboss=False)
            row_adv.label(text="", icon='ERROR')

            if props.ui_show_batch_adv:
                grid_adv = sub_box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
                grid_adv.prop(props, "do_colors")
                grid_adv.prop(props, "do_shapekeys")
                grid_adv.prop(props, "do_uvs_all")
                grid_adv.prop(props, "do_materials_all")

            row_exec = box1.row()
            row_exec.scale_y = 1.4
            op = row_exec.operator("mesh.batch_cleaner_run", text="XÓA CÁC MỤC ĐÃ CHỌN", icon='TRASH')
            op.action = 'BATCH'

        # ====================================================================
        # PHẦN 2: TÍCH CHỌN XÓA UV MAP CHANNEL
        # ====================================================================
        box_uv = layout.box()
        uv_count = len(props.uv_items) if props.uv_filter_mode == 'BY_NAME' else len(props.uv_index_items)
        uv_title = f"2. Clear UV Channel [{uv_count}]"

        if draw_collapsible_header(box_uv, props, "ui_show_uv", uv_title, 'GROUP_UVS', refresh_btn=True):
            row_mode = box_uv.row(align=True)
            row_mode.prop(props, "uv_filter_mode", expand=True)

            row_sel_uv = box_uv.row(align=True)
            op_all = row_sel_uv.operator("mesh.batch_cleaner_select_list", text="Tất cả")
            op_all.target, op_all.mode = 'UV', 'ALL'
            op_none = row_sel_uv.operator("mesh.batch_cleaner_select_list", text="Bỏ chọn")
            op_none.target, op_none.mode = 'UV', 'NONE'
            op_inv = row_sel_uv.operator("mesh.batch_cleaner_select_list", text="Đảo ngược")
            op_inv.target, op_inv.mode = 'UV', 'INVERT'

            col_uv_list = box_uv.column(align=True)
            if props.uv_filter_mode == 'BY_NAME':
                if len(props.uv_items) == 0:
                    col_uv_list.label(text="(Không có UV Map nào)", icon='INFO')
                else:
                    for item in props.uv_items:
                        row_item = col_uv_list.row(align=True)
                        row_item.prop(item, "is_checked", text=f"{item.name}  ({item.obj_count} obj)")
            else:
                if len(props.uv_index_items) == 0:
                    col_uv_list.label(text="(Không có UV Channel nào)", icon='INFO')
                else:
                    for item in props.uv_index_items:
                        row_item = col_uv_list.row(align=True)
                        row_item.prop(item, "is_checked", text=f"{item.label}  ({item.obj_count} obj)")

            row_uv_exec = box_uv.row(align=True)
            row_uv_exec.scale_y = 1.3
            op_uv = row_uv_exec.operator("mesh.batch_cleaner_run", text="Xóa UV Channel Đã Tích", icon='TRASH')
            op_uv.action = 'SELECTED_UVS'

        # ====================================================================
        # PHẦN 3: TÍCH CHỌN XÓA MATERIAL
        # ====================================================================
        box_mat = layout.box()
        mat_count = len(props.mat_items) + (1 if props.empty_slot_obj_count > 0 else 0)
        mat_title = f"3. Clear Material [{mat_count}]"

        if draw_collapsible_header(box_mat, props, "ui_show_mat", mat_title, 'MATERIAL', refresh_btn=True):
            box_mat.prop(props, "mat_remove_slot")

            row_sel_mat = box_mat.row(align=True)
            op_m_all = row_sel_mat.operator("mesh.batch_cleaner_select_list", text="Tất cả")
            op_m_all.target, op_m_all.mode = 'MAT', 'ALL'
            op_m_none = row_sel_mat.operator("mesh.batch_cleaner_select_list", text="Bỏ chọn")
            op_m_none.target, op_m_none.mode = 'MAT', 'NONE'
            op_m_inv = row_sel_mat.operator("mesh.batch_cleaner_select_list", text="Đảo ngược")
            op_m_inv.target, op_m_inv.mode = 'MAT', 'INVERT'

            col_mat_list = box_mat.column(align=True)
            if props.empty_slot_obj_count > 0:
                col_mat_list.prop(
                    props,
                    "clear_empty_mat_slots",
                    text=f"<Slot Trống / Empty>  ({props.empty_slot_obj_count} obj)"
                )

            if len(props.mat_items) == 0 and props.empty_slot_obj_count == 0:
                col_mat_list.label(text="(Không có Material nào)", icon='INFO')
            else:
                for item in props.mat_items:
                    row_item = col_mat_list.row(align=True)
                    mat_data = bpy.data.materials.get(item.name)
                    if mat_data:
                        row_item.prop(
                            item,
                            "is_checked",
                            text=f"{item.name}  ({item.obj_count} obj)",
                            icon_value=layout.icon(mat_data)
                        )
                    else:
                        row_item.prop(item, "is_checked", text=f"{item.name}  ({item.obj_count} obj)")

            row_mat_exec = box_mat.row(align=True)
            row_mat_exec.scale_y = 1.3
            op_mat = row_mat_exec.operator("mesh.batch_cleaner_run", text="Xóa Material Đã Tích", icon='TRASH')
            op_mat.action = 'SELECTED_MATERIALS'

        # ====================================================================
        # PHẦN 4: NÚT BẤM LẺ 1-CLICK
        # ====================================================================
        box_quick = layout.box()
        if draw_collapsible_header(box_quick, props, "ui_show_quick", "4. Xóa nhanh 1-Click", 'SNAP_ON'):
            grid_q = box_quick.grid_flow(row_major=True, columns=2, even_columns=True, align=True)

            quick_buttons = [
                ("Seam", 'SEAM', 'MOD_EDGESPLIT'),
                ("Sharp", 'SHARP', 'SHADING_SOLID'),
                ("Bevel Weight", 'BEVEL', 'MOD_BEVEL'),
                ("Crease", 'CREASE', 'MOD_SUBSURF'),
                ("Vertex Groups", 'VGROUPS', 'GROUP_VERTEX'),
                ("Lock Normals", 'NORMALS', 'NORMALS_VERTEX_FACE'),
                ("Sculpt Mask", 'SCULPT', 'SCULPTMODE_HLT'),
                ("Vertex Colors", 'COLORS', 'GROUP_VCOL'),
                ("Shape Keys", 'SHAPEKEYS', 'SHAPEKEY_DATA'),
                ("All UV Maps", 'UVS_ALL', 'GROUP_UVS'),
            ]

            for label, act, ic in quick_buttons:
                op = grid_q.operator("mesh.batch_cleaner_run", text=label, icon=ic)
                op.action = act

            row_last = box_quick.row(align=True)
            op_mat_all = row_last.operator("mesh.batch_cleaner_run", text="Clear All Materials", icon='MATERIAL')
            op_mat_all.action = 'MATERIALS_ALL'


# ------------------------------------------------------------------------
# Đăng ký Add-on
# ------------------------------------------------------------------------

classes = (
    CleanerUVItem,
    CleanerUVIndexItem,
    CleanerMaterialItem,
    BatchCleanerProperties,
    MESH_OT_batch_cleaner_run,
    MESH_OT_batch_cleaner_refresh,
    MESH_OT_batch_cleaner_select_list,
    VIEW3D_PT_batch_mesh_cleaner,
)

def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.batch_cleaner_props = bpy.props.PointerProperty(type=BatchCleanerProperties)
    if depsgraph_update_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(depsgraph_update_handler)

def unregister():
    if depsgraph_update_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(depsgraph_update_handler)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.batch_cleaner_props

if __name__ == "__main__":
    register()