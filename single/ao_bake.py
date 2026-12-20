bl_info = {
    "name": "Building Safe AO Baker",
    "author": "3D Pipeline Tool",
    "version": (1, 4, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > Safe AO Bake",
    "description": "Bake & View AO an toàn tuyệt đối cho Building lớn, hỗ trợ View Map có sẵn theo UV/Color Channel",
    "category": "Baking",
}

import bpy
import os
import json
import numpy as np
from bpy.props import (
    PointerProperty,
    EnumProperty,
    IntProperty,
    FloatProperty,
    BoolProperty,
    StringProperty,
    CollectionProperty,
)
from bpy.types import PropertyGroup, Operator, Panel, UIList
from bpy_extras.io_utils import ImportHelper


# =====================================================================
# HÀM HỖ TRỢ LẤY DANH SÁCH UV CHANNEL & MATERIAL TRONG COLLECTION
# =====================================================================
def get_uv_channels_callback(self, context):
    items = []
    seen = set()

    col = self.target_collection
    meshes = []

    if col:
        meshes = [obj.data for obj in col.all_objects if obj.type == 'MESH' and obj.data]

    # Bổ sung cả các mesh đang được chọn ngoài Viewport (phục vụ View nhanh)
    if context and context.selected_objects:
        for obj in context.selected_objects:
            if obj.type == 'MESH' and obj.data and obj.data not in meshes:
                meshes.append(obj.data)

    if not meshes and context and context.active_object and context.active_object.type == 'MESH':
        meshes = [context.active_object.data]

    for me in meshes:
        for uv in me.uv_layers:
            if uv.name not in seen:
                seen.add(uv.name)
                items.append((uv.name, f"UV: {uv.name}", f"Sử dụng kênh UV '{uv.name}'"))

    if not items:
        items.append(('NONE', "Chưa có UV (Chọn Collection/Object trước)", ""))

    return items


def get_collection_materials_callback(self, context):
    items = []
    seen = set()

    col = self.target_collection
    if col:
        for obj in col.all_objects:
            if obj.type == 'MESH':
                for slot in obj.material_slots:
                    if slot.material and slot.material.name not in seen:
                        seen.add(slot.material.name)
                        items.append((slot.material.name, slot.material.name, ""))

    if not items:
        for mat in bpy.data.materials:
            if not mat.name.startswith("__SAFE_AO") and not mat.name.startswith("__TEMP_SAFEAO"):
                items.append((mat.name, mat.name, ""))

    if not items:
        items.append(('NONE', "Không tìm thấy Material", ""))

    return items


def iter_layer_collections(layer_col):
    yield layer_col
    for child in layer_col.children:
        yield from iter_layer_collections(child)


# =====================================================================
# HÀM CẬP NHẬT NODE PREVIEW AO TRỰC TIẾP (LIVE UPDATE KHI ĐANG VIEW)
# =====================================================================
def build_preview_material_nodes(mat, img, uv_name, color_channel, use_two_sided):
    mat.use_nodes = True
    mat.use_backface_culling = (not use_two_sided)
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new('ShaderNodeOutputMaterial')
    out_node.location = (450, 0)

    emit_node = nt.nodes.new('ShaderNodeEmission')
    emit_node.location = (220, 0)

    tex_node = nt.nodes.new('ShaderNodeTexImage')
    tex_node.location = (-250, 0)
    tex_node.image = img

    uv_node = nt.nodes.new('ShaderNodeUVMap')
    uv_node.location = (-520, 0)
    if uv_name and uv_name != 'NONE':
        uv_node.uv_map = uv_name

    nt.links.new(uv_node.outputs['UV'], tex_node.inputs['Vector'])

    # Xử lý tách kênh màu (RGB / R / G / B / A) mà không chạm vào cài đặt gốc của Image
    if color_channel == 'RGB':
        nt.links.new(tex_node.outputs['Color'], emit_node.inputs['Color'])
    elif color_channel == 'A':
        nt.links.new(tex_node.outputs['Alpha'], emit_node.inputs['Color'])
    else:
        try:
            sep_node = nt.nodes.new('ShaderNodeSeparateColor')
            sep_node.location = (0, 0)
            nt.links.new(tex_node.outputs['Color'], sep_node.inputs['Color'])
            ch_map = {'R': 'Red', 'G': 'Green', 'B': 'Blue'}
            out_sock = sep_node.outputs.get(ch_map.get(color_channel, 'Red')) or sep_node.outputs[0]
            nt.links.new(out_sock, emit_node.inputs['Color'])
        except Exception:
            sep_node = nt.nodes.new('ShaderNodeSeparateRGB')
            sep_node.location = (0, 0)
            nt.links.new(tex_node.outputs['Color'], sep_node.inputs['Image'])
            nt.links.new(sep_node.outputs[color_channel], emit_node.inputs['Color'])

    nt.links.new(emit_node.outputs['Emission'], out_node.inputs['Surface'])
    nt.nodes.active = tex_node
    return mat


def update_live_ao_preview(self, context):
    """Tự động cập nhật UV, Kênh màu hoặc Image ngay lập tức nếu đang ở chế độ View AO"""
    if not any(obj.get("_safeao_is_previewing") for obj in bpy.data.objects):
        return

    props = context.scene.safe_ao_props
    scene = context.scene
    target_uv = props.uv_channel
    channel = props.view_color_channel
    two_sided = props.use_two_sided

    for mat in bpy.data.materials:
        if not mat.name.startswith("__SAFE_AO_PREVIEW_MAT"):
            continue

        img_to_use = None
        if props.view_image_source == 'CUSTOM':
            img_to_use = props.custom_view_image
        else:
            if mat.name == "__SAFE_AO_PREVIEW_MAT_ATLAS__" or mat.name == "__SAFE_AO_PREVIEW_MAT_CUSTOM__":
                col_name = props.target_collection.name if props.target_collection else "AO"
                base_name = props.custom_filename.strip() or f"{col_name}_AO"
                img_name = scene.get("_safeao_last_atlas_img", base_name)
                img_to_use = bpy.data.images.get(img_name) or bpy.data.images.get(base_name)
            else:
                # Chế độ Per-Object: tìm image hiện tại trong node cũ
                if mat.use_nodes and mat.node_tree:
                    for n in mat.node_tree.nodes:
                        if n.type == 'TEX_IMAGE' and n.image:
                            img_to_use = n.image
                            break

        if img_to_use:
            build_preview_material_nodes(mat, img_to_use, target_uv, channel, two_sided)


# =====================================================================
# CẤU TRÚC DỮ LIỆU DANH SÁCH LOẠI TRỪ (EXCLUDE LISTS)
# =====================================================================
class SAFEAO_PG_excluded_object(PropertyGroup):
    obj: PointerProperty(
        name="Object",
        type=bpy.types.Object,
        description="Object không đổ bóng AO lên vật khác nhưng vẫn nhận AO từ vật khác"
    )


class SAFEAO_PG_excluded_material(PropertyGroup):
    mat: PointerProperty(
        name="Material",
        type=bpy.types.Material,
        description="Material không đổ bóng AO lên vật khác nhưng vẫn nhận AO từ vật khác"
    )


class SAFEAO_UL_excluded_objects(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if item.obj:
            layout.label(text=item.obj.name, icon='OBJECT_DATA')
        else:
            layout.label(text="(Trống)", icon='ERROR')


class SAFEAO_UL_excluded_materials(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if item.mat:
            layout.label(text=item.mat.name, icon='MATERIAL')
        else:
            layout.label(text="(Trống)", icon='ERROR')


# =====================================================================
# THÔNG SỐ CÀI ĐẶT CHÍNH
# =====================================================================
class SAFEAO_PG_settings(PropertyGroup):
    target_collection: PointerProperty(
        name="Collection",
        type=bpy.types.Collection,
        description="Chọn Collection chứa tòa nhà cần Bake / View AO"
    )

    uv_channel: EnumProperty(
        name="UV Channel",
        items=get_uv_channels_callback,
        description="Chọn kênh UV dùng để Bake và View AO (Đổi trực tiếp khi đang View AO)",
        update=update_live_ao_preview
    )

    bake_Grouping: EnumProperty(
        name="Kiểu xuất Map",
        items=[
            ('ATLAS', "Gộp 1 Map chung (Atlas)", "Tất cả mesh trong Collection bake chung vào 1 tấm AO"),
            ('PER_OBJECT', "Tách riêng từng Mesh", "Mỗi object trong Collection xuất ra 1 tấm AO riêng"),
        ],
        default='ATLAS'
    )

    use_self_as_high: BoolProperty(
        name="Dùng chính nó làm High (Self Occlusion)",
        default=True,
        description="Dùng chính geometry của tòa nhà (và các phần trong Collection) để tính bóng đổ AO lên nhau"
    )

    high_collection: PointerProperty(
        name="High Poly Collection",
        type=bpy.types.Collection,
        description="Chọn Collection High Poly (nếu không dùng chính nó làm High)"
    )

    cage_extrusion: FloatProperty(
        name="Ray Distance / Extrusion",
        default=0.05,
        min=0.0,
        max=10.0,
        unit='LENGTH',
        description="Khoảng cách bắn tia khi bake từ High Poly Collection riêng"
    )

    isolate_collection: BoolProperty(
        name="Cô lập Collection khi Bake",
        default=True,
        description="Tạm ẩn các Collection khác để không bị đồ vật bên ngoài hắt bóng đen vào tòa nhà"
    )

    use_two_sided: BoolProperty(
        name="Two-Sided (Tính AO 2 mặt)",
        default=True,
        description="BẬT: Cả 2 mặt polygon đều cản tia AO (tốt cho mái tôn/plane mỏng). TẮT: Tia AO xuyên qua mặt trái (Backface), chống đen lem ở các khối đâm xuyên nhau",
        update=update_live_ao_preview
    )

    # --- Danh sách loại trừ ---
    exclude_mode: EnumProperty(
        name="Kiểu nhận AO",
        items=[
            (
                'RECEIVE_AND_SELF',
                "Nhận AO vật khác + Tự có AO (Cho Prop/Chi tiết)",
                "Vật loại trừ không làm đen vật khác, nhưng vẫn nhận AO từ vật khác VÀ tự đổ bóng AO lên chính nó"
            ),
            (
                'RECEIVE_ONLY',
                "Chỉ nhận AO từ vật khác (Cho Decal/Kính/Alpha)",
                "Vật loại trừ hoàn toàn trong suốt với mọi tia AO, chỉ hứng bóng AO từ các vật chính"
            ),
        ],
        default='RECEIVE_AND_SELF'
    )

    excluded_objects: CollectionProperty(type=SAFEAO_PG_excluded_object)
    excluded_objects_index: IntProperty(default=0)

    excluded_materials: CollectionProperty(type=SAFEAO_PG_excluded_material)
    excluded_materials_index: IntProperty(default=0)

    material_picker: EnumProperty(
        name="Chọn Material trong Collection",
        items=get_collection_materials_callback,
        description="Chọn nhanh Material có trong Collection để đưa vào danh sách loại trừ"
    )

    # --- Thông số AO ---
    map_size: EnumProperty(
        name="Size Map",
        items=[
            ('1024', "1024 x 1024 (1K)", ""),
            ('2048', "2048 x 2048 (2K)", ""),
            ('4096', "4096 x 4096 (4K - Khuyên dùng cho Building)", ""),
            ('8192', "8192 x 8192 (8K)", ""),
        ],
        default='4096'
    )

    samples: IntProperty(
        name="Samples (Độ mịn)",
        default=128,
        min=16,
        max=2048,
        description="Số lượng tia AO (Building lớn nên để 128 - 256)"
    )

    ao_distance: FloatProperty(
        name="AO Distance (Bán kính bóng)",
        default=3.5,
        min=0.05,
        max=100.0,
        unit='LENGTH',
        description="Khoảng cách tính AO (Building lớn để 2.5m - 5m giúp hốc tường có chiều sâu mà bên trong mái hiên không bị đen kịt)"
    )

    ao_contrast: FloatProperty(
        name="Độ đậm AO (Contrast)",
        default=1.15,
        min=0.2,
        max=4.0,
        description="Tăng giảm độ tương phản của bóng AO (1.0 là mặc định)"
    )

    ao_min_floor: FloatProperty(
        name="Giới hạn độ tối (Black Floor)",
        default=0.04,
        min=0.0,
        max=0.5,
        description="Giữ các khe hẹp sâu nhất của tòa nhà không bị đen chết 100% (0.04 = giữ 4% sáng tối thiểu)"
    )

    margin: IntProperty(
        name="Margin (Padding)",
        default=16,
        min=0,
        max=128,
        description="Độ giãn viền UV chống lộ seam khi mipmap ở xa (4K nên để 16px)"
    )

    use_gpu: BoolProperty(
        name="Bake bằng GPU",
        default=True,
        description="Sử dụng GPU Compute để tăng tốc độ Bake"
    )

    export_path: StringProperty(
        name="Thư mục lưu Map",
        subtype='DIR_PATH',
        default="//AO_Maps/",
        description="Đường dẫn thư mục xuất file AO"
    )

    custom_filename: StringProperty(
        name="Tên File (Để trống = lấy tên Collection)",
        default="",
        description="Tên file xuất ra khi dùng chế độ Gộp 1 Map"
    )

    file_format: EnumProperty(
        name="Định dạng",
        items=[
            ('PNG', "PNG (8-bit)", ""),
            ('PNG_16', "PNG (16-bit)", ""),
            ('TARGA', "TGA", ""),
            ('TIFF', "TIFF (16-bit)", ""),
        ],
        default='PNG'
    )

    # --- Thông số View AO (Hỗ trợ Map có sẵn & Chọn Channel) ---
    view_image_source: EnumProperty(
        name="Nguồn Map View",
        items=[
            ('LAST_BAKED', "Map vừa Bake xong", "Hiển thị Map AO vừa được Bake bởi Addon"),
            ('CUSTOM', "Chọn Map có sẵn (File / Data)", "Chọn bất kỳ Map AO / ORM nào có sẵn trong máy hoặc trong file Blend để kiểm tra"),
        ],
        default='LAST_BAKED',
        update=update_live_ao_preview
    )

    custom_view_image: PointerProperty(
        name="Map AO có sẵn",
        type=bpy.types.Image,
        description="Chọn Image có sẵn trong Blender hoặc bấm nút thư mục bên cạnh để mở từ ổ cứng (Không làm ảnh hưởng Texture gốc)",
        update=update_live_ao_preview
    )

    view_target_scope: EnumProperty(
        name="Phạm vi View",
        items=[
            ('COLLECTION', "Toàn bộ Collection (Mục 1)", "Hiển thị AO trên toàn bộ Mesh thuộc Collection đã chọn ở Mục 1"),
            ('SELECTED', "Object đang chọn (Viewport)", "Chỉ hiển thị AO trên các Mesh đang được chọn ngoài Viewport"),
        ],
        default='COLLECTION'
    )

    view_color_channel: EnumProperty(
        name="Kênh Màu (Channel)",
        items=[
            ('RGB', "RGB", "Xem toàn bộ màu RGB (Dành cho Map AO trắng đen thông thường)"),
            ('R', "R (Red)", "Chỉ xem kênh Đỏ (Chuẩn cho Map gộp ORM: Occlusion nằm ở kênh R)"),
            ('G', "G (Green)", "Chỉ xem kênh Xanh lá (Green)"),
            ('B', "B (Blue)", "Chỉ xem kênh Xanh dương (Blue)"),
            ('A', "A (Alpha)", "Chỉ xem kênh Alpha"),
        ],
        default='RGB',
        update=update_live_ao_preview
    )


# =====================================================================
# OPERATOR NẠP NHANH MAP CÓ SẴN TỪ Ổ CỨNG ĐỂ VIEW
# =====================================================================
class SAFEAO_OT_load_external_image(Operator, ImportHelper):
    bl_idname = "safeao.load_external_image"
    bl_label = "Chọn File Map AO từ ổ cứng"
    bl_description = "Mở file ảnh (PNG, TGA, TIF, JPG, EXR...) từ ổ cứng để kiểm tra AO"
    bl_options = {'REGISTER', 'UNDO'}

    filter_glob: StringProperty(
        default="*.png;*.tga;*.tif;*.tiff;*.jpg;*.jpeg;*.bmp;*.exr;*.hdr",
        options={'HIDDEN'}
    )

    def execute(self, context):
        props = context.scene.safe_ao_props
        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({'ERROR'}, "Đường dẫn file không hợp lệ!")
            return {'CANCELLED'}

        try:
            img = bpy.data.images.load(self.filepath, check_existing=True)
            props.custom_view_image = img
            props.view_image_source = 'CUSTOM'
            self.report({'INFO'}, f"Đã nạp Map: {img.name}")
            return {'FINISHED'}
        except Exception as e:
            self.report({'ERROR'}, f"Không thể mở file ảnh: {e}")
            return {'CANCELLED'}


# =====================================================================
# CÁC OPERATOR QUẢN LÝ DANH SÁCH LOẠI TRỪ OBJECT / MATERIAL
# =====================================================================
class SAFEAO_OT_add_selected_objects(Operator):
    bl_idname = "safeao.add_selected_objects"
    bl_label = "Thêm Object đang chọn"
    bl_description = "Đưa tất cả Mesh Object đang chọn trên Viewport vào danh sách loại trừ AO"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        existing = {item.obj for item in props.excluded_objects if item.obj}
        added = 0

        for obj in context.selected_objects:
            if obj.type == 'MESH' and obj not in existing:
                item = props.excluded_objects.add()
                item.obj = obj
                existing.add(obj)
                added += 1

        props.excluded_objects_index = max(0, len(props.excluded_objects) - 1)
        self.report({'INFO'}, f"Đã thêm {added} Object vào danh sách loại trừ.")
        return {'FINISHED'}


class SAFEAO_OT_remove_excluded_object(Operator):
    bl_idname = "safeao.remove_excluded_object"
    bl_label = "Bỏ Object khỏi danh sách"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        idx = props.excluded_objects_index
        if 0 <= idx < len(props.excluded_objects):
            props.excluded_objects.remove(idx)
            props.excluded_objects_index = max(0, min(idx, len(props.excluded_objects) - 1))
        return {'FINISHED'}


class SAFEAO_OT_clear_excluded_objects(Operator):
    bl_idname = "safeao.clear_excluded_objects"
    bl_label = "Xóa hết danh sách Object"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        props.excluded_objects.clear()
        props.excluded_objects_index = 0
        return {'FINISHED'}


class SAFEAO_OT_select_excluded_objects(Operator):
    bl_idname = "safeao.select_excluded_objects"
    bl_label = "Chọn các Object loại trừ trên Viewport"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.select_all(action='DESELECT')
        count = 0
        for item in props.excluded_objects:
            if item.obj and item.obj.name in context.view_layer.objects:
                item.obj.select_set(True)
                context.view_layer.objects.active = item.obj
                count += 1
        self.report({'INFO'}, f"Đã chọn {count} Object loại trừ.")
        return {'FINISHED'}


class SAFEAO_OT_add_selected_materials(Operator):
    bl_idname = "safeao.add_selected_materials"
    bl_label = "Lấy Material từ Object / Face đang chọn"
    bl_description = "Nếu ở Edit Mode sẽ lấy Material của các mặt đang chọn; nếu ở Object Mode sẽ lấy Material đang active của các Object đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        existing = {item.mat for item in props.excluded_materials if item.mat}
        mats_to_add = []

        if context.mode == 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='OBJECT')
            for obj in context.selected_objects:
                if obj.type == 'MESH' and obj.data:
                    used_indices = {p.material_index for p in obj.data.polygons if p.select}
                    for idx in used_indices:
                        if 0 <= idx < len(obj.material_slots):
                            mat = obj.material_slots[idx].material
                            if mat and mat not in existing and mat not in mats_to_add:
                                mats_to_add.append(mat)
            bpy.ops.object.mode_set(mode='EDIT')
        else:
            for obj in context.selected_objects:
                if obj.type == 'MESH':
                    if obj.active_material and obj.active_material not in existing and obj.active_material not in mats_to_add:
                        mats_to_add.append(obj.active_material)

        for mat in mats_to_add:
            if not mat.name.startswith("__SAFE_AO") and not mat.name.startswith("__TEMP_SAFEAO"):
                item = props.excluded_materials.add()
                item.mat = mat
                existing.add(mat)

        props.excluded_materials_index = max(0, len(props.excluded_materials) - 1)
        self.report({'INFO'}, f"Đã thêm {len(mats_to_add)} Material vào danh sách loại trừ.")
        return {'FINISHED'}


class SAFEAO_OT_add_picker_material(Operator):
    bl_idname = "safeao.add_picker_material"
    bl_label = "Thêm Material từ danh sách"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        mat_name = props.material_picker
        if not mat_name or mat_name == 'NONE':
            return {'CANCELLED'}
        mat = bpy.data.materials.get(mat_name)
        if not mat:
            return {'CANCELLED'}

        existing = {item.mat for item in props.excluded_materials if item.mat}
        if mat not in existing:
            item = props.excluded_materials.add()
            item.mat = mat
            props.excluded_materials_index = len(props.excluded_materials) - 1
        return {'FINISHED'}


class SAFEAO_OT_remove_excluded_material(Operator):
    bl_idname = "safeao.remove_excluded_material"
    bl_label = "Bỏ Material khỏi danh sách"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        idx = props.excluded_materials_index
        if 0 <= idx < len(props.excluded_materials):
            props.excluded_materials.remove(idx)
            props.excluded_materials_index = max(0, min(idx, len(props.excluded_materials) - 1))
        return {'FINISHED'}


class SAFEAO_OT_clear_excluded_materials(Operator):
    bl_idname = "safeao.clear_excluded_materials"
    bl_label = "Xóa hết danh sách Material"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        props.excluded_materials.clear()
        props.excluded_materials_index = 0
        return {'FINISHED'}


# =====================================================================
# HÀM KHÔI PHỤC MATERIAL GỐC (KHÔNG BAO GIỜ DÙNG .clear() ĐỂ BẢO VỆ INDEX)
# =====================================================================
def restore_original_materials(context):
    restored_count = 0

    for obj in bpy.data.objects:
        if obj.get("_safeao_is_previewing"):
            me = obj.data
            poly_indices = None
            if "_safeao_backup_poly_idx" in obj and me and len(me.polygons) > 0:
                try:
                    poly_indices = np.array(json.loads(obj["_safeao_backup_poly_idx"]), dtype=np.int32)
                except Exception:
                    poly_indices = None

            if obj.get("_safeao_had_no_slots"):
                for slot in obj.material_slots:
                    slot.link = 'OBJECT'
                    slot.material = None
                    slot.link = 'DATA'
                if me:
                    while len(me.materials) > 0:
                        me.materials.pop(index=0)
            else:
                slots_json = obj.get("_safeao_backup_slots", "[]")
                links_json = obj.get("_safeao_backup_links", "[]")
                slot_names = json.loads(slots_json)
                slot_links = json.loads(links_json)

                for idx, slot in enumerate(obj.material_slots):
                    slot.link = 'OBJECT'
                    slot.material = None
                    if idx < len(slot_links):
                        slot.link = slot_links[idx]
                    if idx < len(slot_names):
                        mat_name = slot_names[idx]
                        slot.material = bpy.data.materials.get(mat_name) if mat_name else None

                if "_safeao_backup_act_mat_idx" in obj:
                    try:
                        obj.active_material_index = int(obj["_safeao_backup_act_mat_idx"])
                    except Exception:
                        pass

            if poly_indices is not None and me and len(poly_indices) == len(me.polygons):
                curr_indices = np.empty(len(me.polygons), dtype=np.int32)
                me.polygons.foreach_get("material_index", curr_indices)
                if not np.array_equal(curr_indices, poly_indices):
                    me.polygons.foreach_set("material_index", poly_indices)
                    me.update()

            for key in [
                "_safeao_is_previewing",
                "_safeao_backup_slots",
                "_safeao_backup_links",
                "_safeao_had_no_slots",
                "_safeao_backup_poly_idx",
                "_safeao_backup_act_mat_idx",
            ]:
                if key in obj:
                    del obj[key]

            restored_count += 1

    for mat in list(bpy.data.materials):
        if "_safeao_orig_fake_user" in mat:
            mat.use_fake_user = bool(mat["_safeao_orig_fake_user"])
            del mat["_safeao_orig_fake_user"]
        if mat.name.startswith("__SAFE_AO_PREVIEW_MAT"):
            bpy.data.materials.remove(mat)

    scene = context.scene
    if "_safeao_orig_view_transform" in scene:
        try:
            scene.view_settings.view_transform = scene["_safeao_orig_view_transform"]
        except Exception:
            pass
        del scene["_safeao_orig_view_transform"]

    return restored_count


# =====================================================================
# HÀM TẠO SHADER BAKE TẠM (CHỈ ĐỊNH ĐÍCH DANH UV CHANNEL + TWO-SIDED)
# =====================================================================
def create_bake_shader_mat(name, target_img, shader_role, use_two_sided, uv_name):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new('ShaderNodeOutputMaterial')
    out_node.location = (500, 0)

    uv_node = nt.nodes.new('ShaderNodeUVMap')
    uv_node.location = (-750, 300)
    if uv_name and uv_name != 'NONE':
        uv_node.uv_map = uv_name

    tex_node = nt.nodes.new('ShaderNodeTexImage')
    tex_node.location = (-500, 300)
    tex_node.image = target_img
    nt.links.new(uv_node.outputs['UV'], tex_node.inputs['Vector'])

    for n in nt.nodes:
        n.select = False
    tex_node.select = True
    nt.nodes.active = tex_node

    transp_node = nt.nodes.new('ShaderNodeBsdfTransparent')
    transp_node.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    transp_node.location = (-200, -150)

    if shader_role == 'TRANSPARENT':
        nt.links.new(transp_node.outputs['BSDF'], out_node.inputs['Surface'])
        return mat

    diff_node = nt.nodes.new('ShaderNodeBsdfDiffuse')
    diff_node.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    diff_node.location = (-200, 100)

    if use_two_sided:
        base_bsdf_socket = diff_node.outputs['BSDF']
    else:
        geom_node = nt.nodes.new('ShaderNodeNewGeometry')
        geom_node.location = (-450, -50)

        lp_bf = nt.nodes.new('ShaderNodeLightPath')
        lp_bf.location = (-450, -250)

        sub_cam = nt.nodes.new('ShaderNodeMath')
        sub_cam.operation = 'SUBTRACT'
        sub_cam.inputs[0].default_value = 1.0
        sub_cam.location = (-250, -300)
        nt.links.new(lp_bf.outputs['Is Camera Ray'], sub_cam.inputs[1])

        mul_bf = nt.nodes.new('ShaderNodeMath')
        mul_bf.operation = 'MULTIPLY'
        mul_bf.location = (-50, -250)
        nt.links.new(geom_node.outputs['Backfacing'], mul_bf.inputs[0])
        nt.links.new(sub_cam.outputs['Value'], mul_bf.inputs[1])

        mix_bf = nt.nodes.new('ShaderNodeMixShader')
        mix_bf.location = (120, 50)
        nt.links.new(mul_bf.outputs['Value'], mix_bf.inputs['Fac'])
        nt.links.new(diff_node.outputs['BSDF'], mix_bf.inputs[1])
        nt.links.new(transp_node.outputs['BSDF'], mix_bf.inputs[2])
        base_bsdf_socket = mix_bf.outputs['Shader']

    if shader_role == 'OPAQUE':
        nt.links.new(base_bsdf_socket, out_node.inputs['Surface'])
    elif shader_role == 'RECEIVE_ONLY':
        lp_node = nt.nodes.new('ShaderNodeLightPath')
        lp_node.location = (0, 280)

        mix_excl = nt.nodes.new('ShaderNodeMixShader')
        mix_excl.location = (300, 0)
        nt.links.new(lp_node.outputs['Is Camera Ray'], mix_excl.inputs['Fac'])
        nt.links.new(transp_node.outputs['BSDF'], mix_excl.inputs[1])
        nt.links.new(base_bsdf_socket, mix_excl.inputs[2])
        nt.links.new(mix_excl.outputs['Shader'], out_node.inputs['Surface'])

    return mat


# =====================================================================
# HÀM XỬ LÝ HẬU KỲ PIXEL & LƯU FILE
# =====================================================================
def process_ao_pixels(img, contrast, min_floor):
    w, h = img.size
    pixels = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(pixels)
    pixels = pixels.reshape((-1, 4))

    rgb = pixels[:, :3]
    alpha = pixels[:, 3]

    rgb = np.clip(rgb, 0.0, 1.0)

    if abs(contrast - 1.0) >= 1e-4:
        rgb = np.power(rgb, contrast)

    if min_floor > 1e-4:
        rgb = rgb * (1.0 - min_floor) + min_floor

    bg_mask = alpha <= 1e-4
    rgb[bg_mask] = 1.0
    pixels[:, :3] = np.clip(rgb, 0.0, 1.0)
    pixels[:, 3] = 1.0

    img.pixels.foreach_set(pixels.ravel())
    img.update()


def save_baked_image(scene, img, folder_path, file_stem, fmt):
    abs_dir = bpy.path.abspath(folder_path)
    os.makedirs(abs_dir, exist_ok=True)

    ext_map = {
        'PNG': '.png',
        'PNG_16': '.png',
        'TARGA': '.tga',
        'TIFF': '.tif',
    }
    ext = ext_map.get(fmt, '.png')
    full_path = os.path.join(abs_dir, f"{file_stem}{ext}")

    img_settings = scene.render.image_settings
    orig_format = img_settings.file_format
    orig_depth = img_settings.color_depth

    try:
        img.filepath_raw = full_path
        if fmt == 'PNG_16':
            img.file_format = 'PNG'
            img_settings.file_format = 'PNG'
            img_settings.color_depth = '16'
        elif fmt == 'TIFF':
            img.file_format = 'TIFF'
            img_settings.file_format = 'TIFF'
            img_settings.color_depth = '16'
        else:
            img.file_format = fmt
            img_settings.file_format = fmt
            img_settings.color_depth = '8'

        img.save()
    finally:
        img_settings.file_format = orig_format
        img_settings.color_depth = orig_depth

    return full_path


# =====================================================================
# OPERATOR CHÍNH: BAKE AO AN TOÀN TUYỆT ĐỐI
# =====================================================================
class SAFEAO_OT_bake_ao(Operator):
    bl_idname = "safeao.bake_ao"
    bl_label = "Bake AO Map"
    bl_description = "Bake AO cho Collection đã chọn, tự động xử lý các Object/Material loại trừ và trả lại 100% dữ liệu gốc"
    bl_options = {'REGISTER'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        scene = context.scene
        col = props.target_collection

        if not col:
            self.report({'ERROR'}, "Vui lòng chọn Collection cần Bake!")
            return {'CANCELLED'}

        target_uv = props.uv_channel
        if not target_uv or target_uv == 'NONE':
            self.report({'ERROR'}, "Không tìm thấy UV Channel hợp lệ trong Collection!")
            return {'CANCELLED'}

        # Trả về Material gốc nếu đang ở chế độ View AO
        restore_original_materials(context)

        all_col_meshes = [
            obj for obj in col.all_objects
            if obj.type == 'MESH' and obj.data and len(obj.data.polygons) > 0
        ]
        if not all_col_meshes:
            self.report({'ERROR'}, "Collection không có Mesh nào chứa đa giác!")
            return {'CANCELLED'}

        bake_meshes = [obj for obj in all_col_meshes if target_uv in obj.data.uv_layers]
        if not bake_meshes:
            self.report({'ERROR'}, f"Không có Mesh nào trong Collection sở hữu kênh UV '{target_uv}'!")
            return {'CANCELLED'}

        excluded_obj_set = {item.obj for item in props.excluded_objects if item.obj is not None}
        excluded_mat_set = {item.mat for item in props.excluded_materials if item.mat is not None}

        # -----------------------------------------------------------------
        # 1. SAO LƯU TOÀN BỘ TRẠNG THÁI GỐC (ĐẢM BẢO ZERO-DESTRUCTION)
        # -----------------------------------------------------------------
        orig_mode = context.mode
        orig_active_obj = context.view_layer.objects.active
        orig_selected_objs = list(context.selected_objects)

        orig_engine = scene.render.engine
        orig_device = scene.cycles.device if hasattr(scene, "cycles") else 'CPU'
        orig_samples = scene.cycles.samples if hasattr(scene, "cycles") else 128
        orig_bake_type = scene.cycles.bake_type if hasattr(scene, "cycles") else 'AO'
        orig_transp_bounces = scene.cycles.transparent_max_bounces if hasattr(scene, "cycles") else 8

        bake_settings = scene.render.bake
        orig_margin = bake_settings.margin
        orig_margin_type = getattr(bake_settings, "margin_type", 'ADJACENT_FACES')
        orig_use_clear = bake_settings.use_clear
        orig_use_s2a = bake_settings.use_selected_to_active
        orig_cage_extrusion = bake_settings.cage_extrusion
        orig_target = bake_settings.target

        orig_world = scene.world
        temp_world = None
        orig_ao_dist = 1.0
        if scene.world and hasattr(scene.world, "light_settings"):
            orig_ao_dist = scene.world.light_settings.distance

        layer_col_backup = []
        if context.view_layer and context.view_layer.layer_collection:
            for lc in iter_layer_collections(context.view_layer.layer_collection):
                layer_col_backup.append((lc, lc.exclude, lc.hide_viewport))

        obj_vis_backup = {}
        for obj in bpy.data.objects:
            obj_vis_backup[obj] = (
                obj.hide_viewport,
                obj.hide_render,
                obj.hide_select,
                obj.hide_get()
            )

        mesh_uv_backup = {}
        mesh_poly_mat_backup = {}
        mesh_mats_backup = {}
        obj_slots_backup = {}
        orig_fake_users = {}
        temp_created_mats = []
        dummy_img = None

        try:
            if orig_mode != 'OBJECT' and orig_active_obj:
                bpy.ops.object.mode_set(mode='OBJECT')

            for lc, _, _ in layer_col_backup:
                if lc.hide_viewport:
                    lc.hide_viewport = False

            for obj in all_col_meshes:
                me = obj.data
                if me not in mesh_uv_backup:
                    act_uv = me.uv_layers.active.name if me.uv_layers.active else None
                    rnd_idx = next((i for i, uv in enumerate(me.uv_layers) if uv.active_render), 0)
                    mesh_uv_backup[me] = (act_uv, rnd_idx)

                    poly_indices = np.empty(len(me.polygons), dtype=np.int32)
                    me.polygons.foreach_get("material_index", poly_indices)
                    mesh_poly_mat_backup[me] = poly_indices

                    mesh_mats_backup[me] = list(me.materials)

                slot_info = []
                for slot in obj.material_slots:
                    mat = slot.material
                    if mat and mat not in orig_fake_users:
                        orig_fake_users[mat] = mat.use_fake_user
                        mat.use_fake_user = True
                    slot_info.append((slot.link, mat))
                obj_slots_backup[obj] = (len(obj.material_slots) == 0, slot_info, obj.active_material_index)

            if not scene.world:
                temp_world = bpy.data.worlds.new("__TEMP_SAFEAO_WORLD__")
                scene.world = temp_world
            if hasattr(scene.world, "light_settings"):
                scene.world.light_settings.distance = props.ao_distance

            scene.render.engine = 'CYCLES'
            scene.cycles.device = 'GPU' if props.use_gpu else 'CPU'
            scene.cycles.samples = props.samples
            scene.cycles.bake_type = 'AO'
            scene.cycles.transparent_max_bounces = max(orig_transp_bounces, 64)

            bake_settings.target = 'IMAGE_TEXTURES'
            bake_settings.margin = props.margin
            if hasattr(bake_settings, "margin_type"):
                bake_settings.margin_type = 'ADJACENT_FACES'
            bake_settings.use_clear = True

            use_s2a = (not props.use_self_as_high) and (props.high_collection is not None)
            bake_settings.use_selected_to_active = use_s2a
            bake_settings.cage_extrusion = props.cage_extrusion

            allowed_objs = set(col.all_objects)
            if use_s2a and props.high_collection:
                allowed_objs.update(props.high_collection.all_objects)

            if props.isolate_collection:
                for obj in bpy.data.objects:
                    if obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}:
                        obj.hide_render = (obj not in allowed_objs)

            for obj in allowed_objs:
                obj.hide_viewport = False
                obj.hide_render = False
                obj.hide_select = False
                obj.hide_set(False)

            for me in mesh_uv_backup.keys():
                if target_uv in me.uv_layers:
                    me.uv_layers.active = me.uv_layers[target_uv]
                    me.uv_layers[target_uv].active_render = True

            dummy_img = bpy.data.images.new("__TEMP_SAFEAO_DUMMY_IMG__", width=16, height=16, alpha=False)

            obj_slot_is_excluded = {}
            for obj in all_col_meshes:
                if len(obj.material_slots) == 0:
                    obj.data.materials.append(None)

                flags = []
                _, orig_slots, _ = obj_slots_backup[obj]
                for idx, slot in enumerate(obj.material_slots):
                    orig_mat = orig_slots[idx][1] if idx < len(orig_slots) else None
                    slot.link = 'OBJECT'
                    is_excl = (obj in excluded_obj_set) or (orig_mat is not None and orig_mat in excluded_mat_set)
                    flags.append(is_excl)
                obj_slot_is_excluded[obj] = flags

            res = int(props.map_size)
            saved_paths = []
            two_sided = props.use_two_sided

            # -----------------------------------------------------------------
            # 2A. CHẾ ĐỘ GỘP 1 MAP CHUNG (ATLAS CHO TOÀN BỘ BUILDING)
            # -----------------------------------------------------------------
            if props.bake_Grouping == 'ATLAS' and not use_s2a:
                base_name = props.custom_filename.strip() or f"{col.name}_AO"
                img = bpy.data.images.get(base_name)
                if img:
                    bpy.data.images.remove(img)

                img = bpy.data.images.new(name=base_name, width=res, height=res, alpha=True)
                img.colorspace_settings.name = 'sRGB'
                img.generated_color = (1.0, 1.0, 1.0, 0.0)

                mat_opaque_target = create_bake_shader_mat("__TEMP_SAFEAO_OPAQUE_TGT__", img, 'OPAQUE', two_sided, target_uv)
                mat_opaque_dummy = create_bake_shader_mat("__TEMP_SAFEAO_OPAQUE_DMY__", dummy_img, 'OPAQUE', two_sided, target_uv)
                mat_recv_only_target = create_bake_shader_mat("__TEMP_SAFEAO_RECV_TGT__", img, 'RECEIVE_ONLY', two_sided, target_uv)
                mat_transp_dummy = create_bake_shader_mat("__TEMP_SAFEAO_TRANSP_DMY__", dummy_img, 'TRANSPARENT', two_sided, target_uv)
                temp_created_mats.extend([mat_opaque_target, mat_opaque_dummy, mat_recv_only_target, mat_transp_dummy])

                non_bake_meshes = [o for o in all_col_meshes if o not in bake_meshes]
                for obj in non_bake_meshes:
                    for idx, is_excl in enumerate(obj_slot_is_excluded[obj]):
                        obj.material_slots[idx].material = mat_transp_dummy if is_excl else mat_opaque_dummy

                has_normal_slots = any(not f for obj in bake_meshes for f in obj_slot_is_excluded[obj])
                has_excl_slots = any(f for obj in bake_meshes for f in obj_slot_is_excluded[obj])

                if (not has_excl_slots) or (props.exclude_mode == 'RECEIVE_ONLY') or (not has_normal_slots):
                    for obj in bake_meshes:
                        for idx, is_excl in enumerate(obj_slot_is_excluded[obj]):
                            if not has_normal_slots and props.exclude_mode == 'RECEIVE_AND_SELF':
                                obj.material_slots[idx].material = mat_opaque_target
                            else:
                                obj.material_slots[idx].material = mat_recv_only_target if is_excl else mat_opaque_target

                    bpy.ops.object.select_all(action='DESELECT')
                    for obj in bake_meshes:
                        obj.select_set(True)
                    context.view_layer.objects.active = bake_meshes[0]

                    bpy.ops.object.bake(type='AO', use_clear=True, margin=props.margin)

                else:
                    pass1_objs = []
                    for obj in bake_meshes:
                        flags = obj_slot_is_excluded[obj]
                        if all(flags):
                            obj.hide_render = True
                        else:
                            obj.hide_render = False
                            pass1_objs.append(obj)
                            for idx, is_excl in enumerate(flags):
                                obj.material_slots[idx].material = mat_transp_dummy if is_excl else mat_opaque_target

                    bpy.ops.object.select_all(action='DESELECT')
                    for obj in pass1_objs:
                        obj.select_set(True)
                    context.view_layer.objects.active = pass1_objs[0]

                    bake_settings.margin = 0
                    bpy.ops.object.bake(type='AO', use_clear=True, margin=0)

                    pass2_objs = []
                    for obj in bake_meshes:
                        obj.hide_render = False
                        flags = obj_slot_is_excluded[obj]
                        if any(flags):
                            pass2_objs.append(obj)
                        for idx, is_excl in enumerate(flags):
                            obj.material_slots[idx].material = mat_opaque_target if is_excl else mat_opaque_dummy

                    bpy.ops.object.select_all(action='DESELECT')
                    for obj in pass2_objs:
                        obj.select_set(True)
                    context.view_layer.objects.active = pass2_objs[0]

                    bake_settings.margin = props.margin
                    bpy.ops.object.bake(type='AO', use_clear=False, margin=props.margin)

                process_ao_pixels(img, props.ao_contrast, props.ao_min_floor)
                out_path = save_baked_image(scene, img, props.export_path, base_name, props.file_format)
                saved_paths.append(out_path)
                scene["_safeao_last_atlas_img"] = img.name

            # -----------------------------------------------------------------
            # 2B. CHẾ ĐỘ TÁCH RIÊNG TỪNG OBJECT (HOẶC SELECTED TO ACTIVE)
            # -----------------------------------------------------------------
            else:
                high_objs = [
                    o for o in props.high_collection.all_objects
                    if o.type == 'MESH'
                ] if (use_s2a and props.high_collection) else []

                mat_opaque_dummy = create_bake_shader_mat("__TEMP_SAFEAO_OPAQUE_DMY__", dummy_img, 'OPAQUE', two_sided, target_uv)
                mat_transp_dummy = create_bake_shader_mat("__TEMP_SAFEAO_TRANSP_DMY__", dummy_img, 'TRANSPARENT', two_sided, target_uv)
                temp_created_mats.extend([mat_opaque_dummy, mat_transp_dummy])

                for obj in bake_meshes:
                    img_name = f"{obj.name}_AO"
                    img = bpy.data.images.get(img_name)
                    if img:
                        bpy.data.images.remove(img)

                    img = bpy.data.images.new(name=img_name, width=res, height=res, alpha=True)
                    img.colorspace_settings.name = 'sRGB'
                    img.generated_color = (1.0, 1.0, 1.0, 0.0)

                    mat_opaque_target = create_bake_shader_mat(f"__TEMP_SAFEAO_OPQ_{obj.name}__", img, 'OPAQUE', two_sided, target_uv)
                    mat_recv_target = create_bake_shader_mat(f"__TEMP_SAFEAO_RCV_{obj.name}__", img, 'RECEIVE_ONLY', two_sided, target_uv)
                    temp_created_mats.extend([mat_opaque_target, mat_recv_target])

                    for other_obj in all_col_meshes:
                        if other_obj != obj:
                            for idx, is_excl in enumerate(obj_slot_is_excluded[other_obj]):
                                other_obj.material_slots[idx].material = mat_transp_dummy if is_excl else mat_opaque_dummy

                    flags = obj_slot_is_excluded[obj]
                    bpy.ops.object.select_all(action='DESELECT')
                    if use_s2a:
                        for h_obj in high_objs:
                            if h_obj != obj:
                                h_obj.select_set(True)
                    obj.select_set(True)
                    context.view_layer.objects.active = obj

                    if all(flags):
                        chosen_mat = mat_opaque_target if props.exclude_mode == 'RECEIVE_AND_SELF' else mat_recv_target
                        for idx in range(len(flags)):
                            obj.material_slots[idx].material = chosen_mat
                        bpy.ops.object.bake(type='AO', use_clear=True, margin=props.margin)

                    elif not any(flags):
                        for idx in range(len(flags)):
                            obj.material_slots[idx].material = mat_opaque_target
                        bpy.ops.object.bake(type='AO', use_clear=True, margin=props.margin)

                    else:
                        if props.exclude_mode == 'RECEIVE_ONLY':
                            for idx, is_excl in enumerate(flags):
                                obj.material_slots[idx].material = mat_recv_target if is_excl else mat_opaque_target
                            bpy.ops.object.bake(type='AO', use_clear=True, margin=props.margin)
                        else:
                            for idx, is_excl in enumerate(flags):
                                obj.material_slots[idx].material = mat_transp_dummy if is_excl else mat_opaque_target
                            bake_settings.margin = 0
                            bpy.ops.object.bake(type='AO', use_clear=True, margin=0)

                            for idx, is_excl in enumerate(flags):
                                obj.material_slots[idx].material = mat_opaque_target if is_excl else mat_opaque_dummy
                            bake_settings.margin = props.margin
                            bpy.ops.object.bake(type='AO', use_clear=False, margin=props.margin)

                    process_ao_pixels(img, props.ao_contrast, props.ao_min_floor)
                    out_path = save_baked_image(scene, img, props.export_path, img_name, props.file_format)
                    saved_paths.append(out_path)
                    obj["_safeao_last_obj_img"] = img.name

            # Tự động đặt nguồn View về Map vừa Bake để bấm View thấy ngay
            props.view_image_source = 'LAST_BAKED'
            self.report({'INFO'}, f"Đã Bake & Lưu thành công {len(saved_paths)} Map AO! Bấm 'View AO' để kiểm tra.")
            return {'FINISHED'}

        finally:
            # -----------------------------------------------------------------
            # 3. KHÔI PHỤC NGUYÊN TRẠNG 100% MESH, POLYGON INDEX, UV & MATERIAL
            # -----------------------------------------------------------------
            for obj, (had_no_slots, slot_info, orig_act_idx) in obj_slots_backup.items():
                if had_no_slots:
                    for slot in obj.material_slots:
                        slot.link = 'OBJECT'
                        slot.material = None
                        slot.link = 'DATA'
                else:
                    for idx, (orig_link, orig_mat) in enumerate(slot_info):
                        if idx < len(obj.material_slots):
                            obj.material_slots[idx].link = 'OBJECT'
                            obj.material_slots[idx].material = None
                            obj.material_slots[idx].link = orig_link
                            obj.material_slots[idx].material = orig_mat
                    obj.active_material_index = orig_act_idx

            for me, orig_mats in mesh_mats_backup.items():
                if len(orig_mats) == 0:
                    while len(me.materials) > 0:
                        me.materials.pop(index=0)
                else:
                    for idx, orig_m in enumerate(orig_mats):
                        if idx < len(me.materials):
                            if me.materials[idx] != orig_m:
                                me.materials[idx] = orig_m
                        else:
                            me.materials.append(orig_m)

            for me, poly_indices in mesh_poly_mat_backup.items():
                if len(me.polygons) == len(poly_indices):
                    curr_indices = np.empty(len(me.polygons), dtype=np.int32)
                    me.polygons.foreach_get("material_index", curr_indices)
                    if not np.array_equal(curr_indices, poly_indices):
                        me.polygons.foreach_set("material_index", poly_indices)
                        me.update()

            for mat, orig_fu in orig_fake_users.items():
                try:
                    mat.use_fake_user = orig_fu
                except Exception:
                    pass

            for temp_mat in temp_created_mats:
                try:
                    bpy.data.materials.remove(temp_mat)
                except Exception:
                    pass

            if dummy_img:
                try:
                    bpy.data.images.remove(dummy_img)
                except Exception:
                    pass

            for me, (act_uv_name, rnd_idx) in mesh_uv_backup.items():
                if act_uv_name and act_uv_name in me.uv_layers:
                    me.uv_layers.active = me.uv_layers[act_uv_name]
                if 0 <= rnd_idx < len(me.uv_layers):
                    me.uv_layers[rnd_idx].active_render = True

            for obj, (h_vp, h_rnd, h_sel, h_get) in obj_vis_backup.items():
                try:
                    obj.hide_viewport = h_vp
                    obj.hide_render = h_rnd
                    obj.hide_select = h_sel
                    obj.hide_set(h_get)
                except Exception:
                    pass

            for lc, orig_excl, orig_hide_vp in layer_col_backup:
                try:
                    lc.exclude = orig_excl
                    lc.hide_viewport = orig_hide_vp
                except Exception:
                    pass

            bpy.ops.object.select_all(action='DESELECT')
            for obj in orig_selected_objs:
                if obj and obj.name in context.view_layer.objects:
                    try:
                        obj.select_set(True)
                    except Exception:
                        pass
            if orig_active_obj and orig_active_obj.name in context.view_layer.objects:
                context.view_layer.objects.active = orig_active_obj

            scene.render.engine = orig_engine
            if hasattr(scene, "cycles"):
                scene.cycles.device = orig_device
                scene.cycles.samples = orig_samples
                scene.cycles.bake_type = orig_bake_type
                scene.cycles.transparent_max_bounces = orig_transp_bounces

            bake_settings.margin = orig_margin
            if hasattr(bake_settings, "margin_type"):
                bake_settings.margin_type = orig_margin_type
            bake_settings.use_clear = orig_use_clear
            bake_settings.use_selected_to_active = orig_use_s2a
            bake_settings.cage_extrusion = orig_cage_extrusion
            bake_settings.target = orig_target

            if temp_world:
                scene.world = orig_world
                bpy.data.worlds.remove(temp_world)
            elif scene.world and hasattr(scene.world, "light_settings"):
                scene.world.light_settings.distance = orig_ao_dist

            if orig_mode != 'OBJECT' and context.view_layer.objects.active:
                try:
                    bpy.ops.object.mode_set(mode=orig_mode)
                except Exception:
                    pass


# =====================================================================
# OPERATOR VIEW AO CHECK (HỖ TRỢ MAP VỪA BAKE & MAP CÓ SẴN + CHANNEL)
# =====================================================================
class SAFEAO_OT_toggle_view_ao(Operator):
    bl_idname = "safeao.toggle_view_ao"
    bl_label = "View AO / Trả lại Material gốc"
    bl_description = "Bật/Tắt chế độ xem kiểm tra AO (từ Map vừa Bake hoặc Map có sẵn) mà không làm ảnh hưởng Material/Texture gốc"
    bl_options = {'REGISTER'}

    def execute(self, context):
        props = context.scene.safe_ao_props
        scene = context.scene

        # Nếu đang ở chế độ Preview -> Trả lại toàn bộ Material gốc
        is_any_previewing = any(obj.get("_safeao_is_previewing") for obj in bpy.data.objects)
        if is_any_previewing:
            count = restore_original_materials(context)
            self.report({'INFO'}, f"Đã trả lại Material gốc nguyên vẹn cho {count} Object!")
            return {'FINISHED'}

        # Xác định danh sách Mesh cần View AO (Theo Collection hoặc Theo Object đang chọn)
        meshes = []
        if props.view_target_scope == 'SELECTED':
            meshes = [obj for obj in context.selected_objects if obj.type == 'MESH' and obj.data]
            if not meshes and context.active_object and context.active_object.type == 'MESH':
                meshes = [context.active_object]
            if not meshes:
                self.report({'ERROR'}, "Vui lòng chọn ít nhất 1 Mesh trên Viewport để View AO!")
                return {'CANCELLED'}
        else:
            col = props.target_collection
            if not col:
                # Nếu chưa chọn Collection nhưng có chọn Object trên Viewport thì tự động lấy Object đang chọn
                meshes = [obj for obj in context.selected_objects if obj.type == 'MESH' and obj.data]
                if not meshes:
                    self.report({'ERROR'}, "Vui lòng chọn Collection (ở Mục 1) hoặc chọn Object cần View AO!")
                    return {'CANCELLED'}
            else:
                meshes = [obj for obj in col.all_objects if obj.type == 'MESH' and obj.data]
                if not meshes:
                    self.report({'ERROR'}, "Không tìm thấy Mesh nào trong Collection đã chọn!")
                    return {'CANCELLED'}

        target_uv = props.uv_channel
        color_ch = props.view_color_channel
        two_sided = props.use_two_sided

        def get_or_create_preview_mat(mat_name, img):
            mat = bpy.data.materials.get(mat_name)
            if mat:
                bpy.data.materials.remove(mat)
            mat = bpy.data.materials.new(name=mat_name)
            return build_preview_material_nodes(mat, img, target_uv, color_ch, two_sided)

        if "_safeao_orig_view_transform" not in scene:
            scene["_safeao_orig_view_transform"] = scene.view_settings.view_transform
            try:
                scene.view_settings.view_transform = 'Standard'
            except Exception:
                pass

        preview_applied = 0

        # TRƯỜNG HỢP 1: VIEW MAP CÓ SẴN DO NGƯỜI DÙNG CHỌN (CUSTOM IMAGE)
        if props.view_image_source == 'CUSTOM':
            img = props.custom_view_image
            if not img:
                restore_original_materials(context)
                self.report({'ERROR'}, "Vui lòng chọn 1 tấm Map AO có sẵn (hoặc bấm nút Thư mục để mở file) trước khi View!")
                return {'CANCELLED'}

            prev_mat = get_or_create_preview_mat("__SAFE_AO_PREVIEW_MAT_CUSTOM__", img)
            for obj in meshes:
                self._backup_and_assign_preview(obj, prev_mat)
                preview_applied += 1

        # TRƯỜNG HỢP 2: VIEW MAP VỪA BAKE XONG (LAST BAKED)
        else:
            if props.bake_Grouping == 'ATLAS':
                col_name = props.target_collection.name if props.target_collection else "AO"
                base_name = props.custom_filename.strip() or f"{col_name}_AO"
                img_name = scene.get("_safeao_last_atlas_img", base_name)
                img = bpy.data.images.get(img_name) or bpy.data.images.get(base_name)
                if not img:
                    restore_original_materials(context)
                    self.report({'ERROR'}, "Chưa tìm thấy Map AO vừa Bake! Hãy bấm Bake AO hoặc chuyển sang 'Chọn Map có sẵn'.")
                    return {'CANCELLED'}

                prev_mat = get_or_create_preview_mat("__SAFE_AO_PREVIEW_MAT_ATLAS__", img)
                for obj in meshes:
                    self._backup_and_assign_preview(obj, prev_mat)
                    preview_applied += 1
            else:
                for obj in meshes:
                    img_name = obj.get("_safeao_last_obj_img", f"{obj.name}_AO")
                    img = bpy.data.images.get(img_name)
                    if not img:
                        continue
                    prev_mat = get_or_create_preview_mat(f"__SAFE_AO_PREVIEW_MAT_{obj.name}__", img)
                    self._backup_and_assign_preview(obj, prev_mat)
                    preview_applied += 1

        if preview_applied == 0:
            restore_original_materials(context)
            self.report({'ERROR'}, "Chưa tìm thấy Map AO nào để hiển thị!")
            return {'CANCELLED'}

        # Tự động bật chế độ Material Preview trên Viewport
        for area in context.screen.areas:
            if area.type == 'VIEW_3D':
                for space in area.spaces:
                    if space.type == 'VIEW_3D' and space.shading.type in {'SOLID', 'WIREFRAME'}:
                        space.shading.type = 'MATERIAL'

        self.report(
            {'INFO'},
            f"Đang View AO trên {preview_applied} Object (UV: {target_uv} | Kênh: {color_ch}). Bấm lần nữa để trả về Material gốc."
        )
        return {'FINISHED'}

    def _backup_and_assign_preview(self, obj, prev_mat):
        me = obj.data
        if me and len(me.polygons) > 0:
            poly_indices = np.empty(len(me.polygons), dtype=np.int32)
            me.polygons.foreach_get("material_index", poly_indices)
            obj["_safeao_backup_poly_idx"] = json.dumps(poly_indices.tolist())

        obj["_safeao_backup_act_mat_idx"] = int(obj.active_material_index)

        if len(obj.material_slots) == 0:
            obj["_safeao_had_no_slots"] = True
            obj.data.materials.append(None)
            obj.material_slots[0].link = 'OBJECT'
            obj.material_slots[0].material = prev_mat
        else:
            obj["_safeao_had_no_slots"] = False
            slot_names = []
            slot_links = []
            for slot in obj.material_slots:
                slot_links.append(slot.link)
                if slot.material:
                    mat = slot.material
                    if "_safeao_orig_fake_user" not in mat:
                        mat["_safeao_orig_fake_user"] = int(mat.use_fake_user)
                    mat.use_fake_user = True
                    slot_names.append(mat.name)
                else:
                    slot_names.append("")
                slot.link = 'OBJECT'
                slot.material = prev_mat

            obj["_safeao_backup_slots"] = json.dumps(slot_names)
            obj["_safeao_backup_links"] = json.dumps(slot_links)

        obj["_safeao_is_previewing"] = True


# =====================================================================
# GIAO DIỆN PANEL TRÊN SIDEBAR (PHÍM N)
# =====================================================================
class SAFEAO_PT_main_panel(Panel):
    bl_label = "Building Safe AO Baker"
    bl_idname = "SAFEAO_PT_main_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Safe AO Bake"

    def draw(self, context):
        layout = self.layout
        props = context.scene.safe_ao_props
        is_previewing = any(obj.get("_safeao_is_previewing") for obj in bpy.data.objects)

        # 1. Chọn Collection & UV Channel
        box = layout.box()
        box.label(text="1. Nguồn Bake & Kênh UV", icon='OUTLINER_COLLECTION')
        box.prop(props, "target_collection")
        box.prop(props, "uv_channel", icon='GROUP_UVS')
        box.prop(props, "bake_Grouping")

        # 2. Tuỳ chọn High Poly & Two-Sided
        box = layout.box()
        box.label(text="2. Thiết lập High & Two-Sided", icon='MOD_MULTIRES')
        box.prop(props, "use_self_as_high")
        if not props.use_self_as_high:
            box.prop(props, "high_collection")
            box.prop(props, "cage_extrusion")
        box.prop(props, "isolate_collection")
        box.prop(props, "use_two_sided", icon='NORMALS_FACE')

        # 3. Loại trừ Object & Material (One-way AO)
        box = layout.box()
        box.label(text="3. Loại trừ AO 1 chiều (Nhận AO, Không đổ bóng)", icon='FILTER')
        box.prop(props, "exclude_mode", text="Chế độ")

        sub_obj = box.box()
        sub_obj.label(text="Object loại trừ:", icon='OBJECT_DATA')
        row = sub_obj.row()
        row.template_list(
            "SAFEAO_UL_excluded_objects", "",
            props, "excluded_objects",
            props, "excluded_objects_index",
            rows=3
        )
        col_btn = row.column(align=True)
        col_btn.operator("safeao.add_selected_objects", text="", icon='ADD')
        col_btn.operator("safeao.remove_excluded_object", text="", icon='REMOVE')
        col_btn.separator()
        col_btn.operator("safeao.select_excluded_objects", text="", icon='RESTRICT_SELECT_OFF')
        col_btn.operator("safeao.clear_excluded_objects", text="", icon='TRASH')

        sub_obj.operator("safeao.add_selected_objects", text="+ Thêm Object đang chọn trên Viewport", icon='PLUS')

        sub_mat = box.box()
        sub_mat.label(text="Material loại trừ (Áp dụng mọi Mesh):", icon='MATERIAL')
        row = sub_mat.row()
        row.template_list(
            "SAFEAO_UL_excluded_materials", "",
            props, "excluded_materials",
            props, "excluded_materials_index",
            rows=3
        )
        col_mbtn = row.column(align=True)
        col_mbtn.operator("safeao.add_selected_materials", text="", icon='ADD')
        col_mbtn.operator("safeao.remove_excluded_material", text="", icon='REMOVE')
        col_mbtn.separator()
        col_mbtn.operator("safeao.clear_excluded_materials", text="", icon='TRASH')

        sub_mat.operator(
            "safeao.add_selected_materials",
            text="+ Lấy Material từ Object / Face đang chọn",
            icon='EYEDROPPER'
        )
        row_pick = sub_mat.row(align=True)
        row_pick.prop(props, "material_picker", text="")
        row_pick.operator("safeao.add_picker_material", text="Thêm", icon='PLUS')

        # 4. Thông số AO
        box = layout.box()
        box.label(text="4. Thông số AO (Preset Building)", icon='SHADING_RENDERED')
        box.prop(props, "map_size")
        col = box.column(align=True)
        col.prop(props, "samples")
        col.prop(props, "ao_distance")
        col.prop(props, "ao_contrast")
        col.prop(props, "ao_min_floor")
        col.prop(props, "margin")
        box.prop(props, "use_gpu")

        # 5. Đường dẫn xuất file
        box = layout.box()
        box.label(text="5. Xuất Map (Export)", icon='FILE_FOLDER')
        box.prop(props, "export_path", text="Folder")
        if props.bake_Grouping == 'ATLAS':
            box.prop(props, "custom_filename", text="Tên File")
        box.prop(props, "file_format")

        layout.separator()

        # Nút Thực thi Bake
        col_bake = layout.column(align=True)
        col_bake.scale_y = 1.6
        col_bake.operator("safeao.bake_ao", text="BAKE & EXPORT AO MAP", icon='RENDER_STILL')

        layout.separator()

        # 6. Khu vực View & Kiểm tra AO (Hỗ trợ Map có sẵn + Chọn UV/Color Channel)
        view_box = layout.box()
        view_box.label(text="6. View & Kiểm tra AO (An toàn 100%)", icon='IMAGE_DATA')

        view_box.prop(props, "view_image_source", text="Nguồn Map")
        if props.view_image_source == 'CUSTOM':
            row_img = view_box.row(align=True)
            row_img.prop(props, "custom_view_image", text="")
            row_img.operator("safeao.load_external_image", text="Mở File", icon='FILE_FOLDER')

        view_box.prop(props, "view_target_scope", text="Áp dụng")
        view_box.prop(props, "uv_channel", text="Kênh UV", icon='GROUP_UVS')

        row_ch = view_box.row(align=True)
        row_ch.label(text="Kênh Màu:")
        row_ch.prop(props, "view_color_channel", expand=True)

        view_col = view_box.column(align=True)
        view_col.scale_y = 1.4
        if is_previewing:
            view_col.alert = True
            view_col.operator(
                "safeao.toggle_view_ao",
                text="TRẢ LẠI MATERIAL GỐC (ĐANG VIEW AO)",
                icon='LOOP_BACK'
            )
        else:
            view_col.operator(
                "safeao.toggle_view_ao",
                text="VIEW AO TRÊN MODEL ĐỂ CHECK",
                icon='HIDE_OFF'
            )


# =====================================================================
# ĐĂNG KÝ ADDON
# =====================================================================
classes = (
    SAFEAO_PG_excluded_object,
    SAFEAO_PG_excluded_material,
    SAFEAO_UL_excluded_objects,
    SAFEAO_UL_excluded_materials,
    SAFEAO_PG_settings,
    SAFEAO_OT_load_external_image,
    SAFEAO_OT_add_selected_objects,
    SAFEAO_OT_remove_excluded_object,
    SAFEAO_OT_clear_excluded_objects,
    SAFEAO_OT_select_excluded_objects,
    SAFEAO_OT_add_selected_materials,
    SAFEAO_OT_add_picker_material,
    SAFEAO_OT_remove_excluded_material,
    SAFEAO_OT_clear_excluded_materials,
    SAFEAO_OT_bake_ao,
    SAFEAO_OT_toggle_view_ao,
    SAFEAO_PT_main_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.safe_ao_props = PointerProperty(type=SAFEAO_PG_settings)


def unregister():
    try:
        restore_original_materials(bpy.context)
    except Exception:
        pass
    del bpy.types.Scene.safe_ao_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()