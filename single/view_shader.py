bl_info = {
    "name": "SP Channel Viewer (Non-Destructive + Custom Views)",
    "author": "Gemini",
    "version": (2, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > SP Viewer | Phím tắt: Alt + C",
    "description": "Soi kênh Texture như Substance Painter kèm Custom Channel (chọn Map, UV Collection, Material) an toàn 100%",
    "category": "Material",
}

import bpy
from bpy.app.handlers import persistent

PREFIX = "__SP_VIEWER_"
_PRE_SAVE_CHANNEL = "MATERIAL"
_UV_ITEMS_CACHE = []

CHANNELS = [
    ("MATERIAL", "Material (Lit)", "Hiển thị vật liệu gốc đầy đủ ánh sáng", "SHADING_RENDERED", 0),
    ("BASE_COLOR", "Base Color", "Xem kênh màu gốc (Albedo / Diffuse)", "COLOR", 1),
    ("METALLIC", "Metallic", "Xem kênh kim loại (Metallic)", "SHADING_SOLID", 2),
    ("ROUGHNESS", "Roughness", "Xem kênh độ nhám (Roughness)", "MATSPHERE", 3),
    ("SPECULAR", "Specular", "Xem kênh phản xạ (Specular)", "NODE_MATERIAL", 4),
    ("NORMAL_MAP", "Normal (Map RGB)", "Xem màu tím RGB của Normal Map (Tangent Space)", "IMAGE_RGB", 5),
    ("NORMAL_MESH", "Normal (Mesh + Map)", "Xem Normal tổng hợp trên bề mặt Mesh", "NORMALS_FACE", 6),
    ("AO", "Ambient Occlusion", "Tự động tìm và hiển thị kênh AO trong Material", "SHADING_TEXTURE", 7),
    ("EMISSION", "Emission", "Xem kênh phát sáng (Emission)", "LIGHT_SUN", 8),
    ("ALPHA", "Alpha / Opacity", "Xem kênh độ trong suốt (Alpha)", "IMAGE_ALPHA", 9),
    ("CUSTOM", "Custom Channel", "Xem kênh Custom đang chọn trong danh sách bên dưới", "IMAGE_DATA", 10),
]

SOCKET_ALIASES = {
    "BASE_COLOR": ["Base Color", "Color", "Albedo"],
    "METALLIC": ["Metallic"],
    "ROUGHNESS": ["Roughness"],
    "SPECULAR": ["Specular IOR Level", "Specular"],
    "EMISSION": ["Emission Color", "Emission"],
    "ALPHA": ["Alpha"],
}


# ==========================================
# DỌN DẸP & BẢO VỆ NODE GỐC
# ==========================================
def cleanup_material(mat):
    """Xóa toàn bộ node tạm của Viewer và khôi phục Material Output gốc."""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return
    nodes = mat.node_tree.nodes

    temp_nodes = [n for n in nodes if n.name.startswith(PREFIX)]
    for n in temp_nodes:
        nodes.remove(n)

    orig_outputs = [n for n in nodes if n.type == 'OUTPUT_MATERIAL']
    restored = False
    for out_node in orig_outputs:
        if out_node.get("__sp_was_active__", False):
            out_node.is_active_output = True
            del out_node["__sp_was_active__"]
            restored = True

    if not restored and orig_outputs:
        orig_outputs[0].is_active_output = True


def restore_all_materials():
    """Đưa toàn bộ Material trong file về trạng thái gốc 100%."""
    for mat in bpy.data.materials:
        cleanup_material(mat)


def find_main_shader(node_tree, orig_output):
    """Tìm Principled BSDF hoặc Shader chính đang nối vào Material Output."""
    if orig_output and orig_output.inputs.get("Surface") and orig_output.inputs["Surface"].is_linked:
        visited = set()
        queue = [orig_output.inputs["Surface"].links[0].from_node]
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            if curr.type == 'BSDF_PRINCIPLED':
                return curr
            for inp in curr.inputs:
                if inp.is_linked:
                    queue.append(inp.links[0].from_node)

    for n in node_tree.nodes:
        if n.type == 'BSDF_PRINCIPLED':
            return n
    return None


def find_ao_socket(node_tree):
    """Tự động dò tìm kênh AO từ node group hoặc Image Texture có tên AO / Occlusion."""
    for node in node_tree.nodes:
        if node.name.startswith(PREFIX):
            continue
        for inp in node.inputs:
            if inp.name.lower() in ("ao", "ambient occlusion", "occlusion") and inp.is_linked:
                return inp.links[0].from_socket

    for node in node_tree.nodes:
        if node.type == 'TEX_IMAGE' and not node.name.startswith(PREFIX):
            check_names = [node.name.lower(), node.label.lower()]
            if node.image:
                check_names.append(node.image.name.lower())
            for text in check_names:
                if "ambientocclusion" in text or "occlusion" in text or "_ao" in text or "ao_" in text:
                    return node.outputs.get("Color")
    return None


def create_temp_output_and_emission(nodes, links, active_orig, label_text):
    """Tạo cặp node Output và Emission tạm thời."""
    temp_out = nodes.new(type='ShaderNodeOutputMaterial')
    temp_out.name = PREFIX + "OUTPUT"
    temp_out.label = label_text
    temp_out.location = (active_orig.location.x, active_orig.location.y + 240)
    temp_out.is_active_output = True

    temp_em = nodes.new(type='ShaderNodeEmission')
    temp_em.name = PREFIX + "EMISSION"
    temp_em.location = (temp_out.location.x - 200, temp_out.location.y)
    links.new(temp_em.outputs["Emission"], temp_out.inputs["Surface"])
    return temp_out, temp_em


# ==========================================
# XỬ LÝ VIEW KÊNH MẶC ĐỊNH & KÊNH CUSTOM
# ==========================================
def apply_standard_channel_to_material(mat, channel):
    """Gắn node tạm để trích xuất kênh chuẩn mà không cắt dây gốc."""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return

    cleanup_material(mat)
    if channel == "MATERIAL":
        return

    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links

    orig_outputs = [n for n in nodes if n.type == 'OUTPUT_MATERIAL' and not n.name.startswith(PREFIX)]
    if not orig_outputs:
        return

    active_orig = next((n for n in orig_outputs if n.is_active_output), orig_outputs[0])
    active_orig["__sp_was_active__"] = True
    for n in orig_outputs:
        n.is_active_output = False

    shader = find_main_shader(tree, active_orig)
    _, temp_em = create_temp_output_and_emission(nodes, links, active_orig, f"SP Viewer: {channel}")

    if channel in SOCKET_ALIASES:
        target_socket = None
        if shader:
            for alias in SOCKET_ALIASES[channel]:
                if alias in shader.inputs:
                    target_socket = shader.inputs[alias]
                    break

        if target_socket:
            if target_socket.is_linked:
                links.new(target_socket.links[0].from_socket, temp_em.inputs["Color"])
            else:
                val = target_socket.default_value
                if isinstance(val, (int, float)):
                    temp_em.inputs["Color"].default_value = (val, val, val, 1.0)
                else:
                    temp_em.inputs["Color"].default_value = (val[0], val[1], val[2], 1.0)
        else:
            temp_em.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)

    elif channel == "NORMAL_MAP":
        normal_color_socket = None
        if shader and "Normal" in shader.inputs and shader.inputs["Normal"].is_linked:
            from_node = shader.inputs["Normal"].links[0].from_node
            if from_node.type == 'NORMAL_MAP' and from_node.inputs["Color"].is_linked:
                normal_color_socket = from_node.inputs["Color"].links[0].from_socket
            elif from_node.type == 'BUMP' and from_node.inputs["Height"].is_linked:
                normal_color_socket = from_node.inputs["Height"].links[0].from_socket
            else:
                normal_color_socket = shader.inputs["Normal"].links[0].from_socket

        if normal_color_socket:
            links.new(normal_color_socket, temp_em.inputs["Color"])
        else:
            temp_em.inputs["Color"].default_value = (0.5, 0.5, 1.0, 1.0)

    elif channel == "NORMAL_MESH":
        vec_math = nodes.new(type='ShaderNodeVectorMath')
        vec_math.name = PREFIX + "VEC_MATH"
        vec_math.operation = 'MULTIPLY_ADD'
        vec_math.location = (temp_em.location.x - 200, temp_em.location.y)
        vec_math.inputs[1].default_value = (0.5, 0.5, 0.5)
        vec_math.inputs[2].default_value = (0.5, 0.5, 0.5)

        if shader and "Normal" in shader.inputs and shader.inputs["Normal"].is_linked:
            links.new(shader.inputs["Normal"].links[0].from_socket, vec_math.inputs[0])
        else:
            geom = nodes.new(type='ShaderNodeNewGeometry')
            geom.name = PREFIX + "GEOM"
            geom.location = (vec_math.location.x - 200, vec_math.location.y)
            links.new(geom.outputs["Normal"], vec_math.inputs[0])

        links.new(vec_math.outputs["Vector"], temp_em.inputs["Color"])

    elif channel == "AO":
        ao_socket = find_ao_socket(tree)
        if ao_socket:
            links.new(ao_socket, temp_em.inputs["Color"])
        else:
            temp_em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)


def apply_custom_channel_to_material(mat, custom_item):
    """Tạo node tạm để xem Map Custom + UV Channel chỉ định trên Material."""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return

    cleanup_material(mat)

    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links

    orig_outputs = [n for n in nodes if n.type == 'OUTPUT_MATERIAL' and not n.name.startswith(PREFIX)]
    if not orig_outputs:
        return

    active_orig = next((n for n in orig_outputs if n.is_active_output), orig_outputs[0])
    active_orig["__sp_was_active__"] = True
    for n in orig_outputs:
        n.is_active_output = False

    _, temp_em = create_temp_output_and_emission(
        nodes, links, active_orig, f"SP Custom: {custom_item.name}"
    )

    # Nếu chưa chọn ảnh, hiển thị màu xám tối trung tính để báo hiệu
    if not custom_item.image:
        temp_em.inputs["Color"].default_value = (0.18, 0.18, 0.18, 1.0)
        return

    # Tạo node Image Texture tạm
    temp_tex = nodes.new(type='ShaderNodeTexImage')
    temp_tex.name = PREFIX + "TEX"
    temp_tex.location = (temp_em.location.x - 460, temp_em.location.y)
    temp_tex.image = custom_item.image

    # Tạo node UV Map tạm nếu người dùng chọn một kênh UV cụ thể
    uv_choice = custom_item.uv_name
    if uv_choice and uv_choice != "__ACTIVE__":
        temp_uv = nodes.new(type='ShaderNodeUVMap')
        temp_uv.name = PREFIX + "UV"
        temp_uv.location = (temp_tex.location.x - 220, temp_tex.location.y)
        temp_uv.uv_map = uv_choice
        links.new(temp_uv.outputs["UV"], temp_tex.inputs["Vector"])

    # Lựa chọn kênh màu đầu ra (RGB, Alpha, hoặc từng kênh R / G / B cho map đóng gói ORM)
    out_mode = custom_item.color_channel
    if out_mode == 'RGB':
        links.new(temp_tex.outputs["Color"], temp_em.inputs["Color"])
    elif out_mode == 'ALPHA':
        links.new(temp_tex.outputs["Alpha"], temp_em.inputs["Color"])
    elif out_mode in ('R', 'G', 'B'):
        idx_map = {'R': 0, 'G': 1, 'B': 2}
        try:
            sep = nodes.new(type='ShaderNodeSeparateColor')
            sep.mode = 'RGB'
        except Exception:
            sep = nodes.new(type='ShaderNodeSeparateRGB')
        sep.name = PREFIX + "SEP"
        sep.location = (temp_em.location.x - 190, temp_em.location.y)
        links.new(temp_tex.outputs["Color"], sep.inputs[0])
        links.new(sep.outputs[idx_map[out_mode]], temp_em.inputs["Color"])


def get_target_materials_by_scope(context, only_selected):
    """Lấy danh sách Material theo tuỳ chọn Chỉ Object đang chọn hoặc Toàn bộ Scene."""
    if only_selected:
        mats = set()
        for obj in context.selected_objects:
            if hasattr(obj.data, "materials"):
                for m in obj.data.materials:
                    if m:
                        mats.add(m)
        return mats
    return set(bpy.data.materials)


def update_channel_view(self, context):
    """Cập nhật Viewport ngay lập tức mỗi khi đổi kênh hoặc chỉnh thông số Custom."""
    if not context or not context.scene or not hasattr(context.scene, "sp_viewer_props"):
        return
    props = context.scene.sp_viewer_props
    channel = props.channel

    restore_all_materials()

    if channel == "MATERIAL":
        return

    if channel == "CUSTOM":
        if not props.custom_channels:
            return
        idx = props.active_custom_index
        if idx < 0 or idx >= len(props.custom_channels):
            return
        custom_item = props.custom_channels[idx]

        # Nếu chọn Chỉ 1 Material chỉ định
        if custom_item.material_scope == 'SINGLE':
            if custom_item.target_material:
                apply_custom_channel_to_material(custom_item.target_material, custom_item)
        else:
            # Áp dụng cho toàn bộ Material (hoặc theo Object đang chọn)
            for mat in get_target_materials_by_scope(context, props.only_selected):
                apply_custom_channel_to_material(mat, custom_item)
    else:
        for mat in get_target_materials_by_scope(context, props.only_selected):
            apply_standard_channel_to_material(mat, channel)


# ==========================================
# QUÉT UV TỪ COLLECTION / SCENE (CHỈ ĐỌC)
# ==========================================
def get_uv_enum_items(self, context):
    """Quét danh sách UV Map từ Collection hoặc Scene mà không chạm vào dữ liệu Mesh."""
    global _UV_ITEMS_CACHE
    _UV_ITEMS_CACHE = [
        ("__ACTIVE__", "UV Mặc định (Active Render UV)", "Dùng kênh UV đang active của từng Mesh")
    ]

    if not context or not context.scene:
        return _UV_ITEMS_CACHE

    objects_to_scan = []
    if self.uv_scan_source == 'COLLECTION':
        if self.uv_collection:
            objects_to_scan = list(self.uv_collection.all_objects)
    elif self.uv_scan_source == 'SELECTED':
        objects_to_scan = list(context.selected_objects)
    else:
        objects_to_scan = list(context.scene.objects)

    uv_names = []
    seen = set()
    for obj in objects_to_scan:
        if obj and obj.type == 'MESH' and obj.data and hasattr(obj.data, "uv_layers"):
            for uv in obj.data.uv_layers:
                if uv.name not in seen:
                    seen.add(uv.name)
                    uv_names.append(uv.name)

    for name in uv_names:
        _UV_ITEMS_CACHE.append((name, f"UV: {name}", f"Sử dụng UV channel '{name}'"))

    return _UV_ITEMS_CACHE


# ==========================================
# BẢO VỆ FILE GỐC KHI BẤM CTRL + S
# ==========================================
@persistent
def on_save_pre(dummy):
    global _PRE_SAVE_CHANNEL
    if bpy.context.scene and hasattr(bpy.context.scene, "sp_viewer_props"):
        _PRE_SAVE_CHANNEL = bpy.context.scene.sp_viewer_props.channel
    else:
        _PRE_SAVE_CHANNEL = "MATERIAL"
    restore_all_materials()


@persistent
def on_save_post(dummy):
    global _PRE_SAVE_CHANNEL
    if _PRE_SAVE_CHANNEL != "MATERIAL" and bpy.context.scene and hasattr(bpy.context.scene, "sp_viewer_props"):
        update_channel_view(None, bpy.context)


# ==========================================
# PROPERTIES & OPERATORS
# ==========================================
class SPVIEWER_CustomChannelItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(
        name="Tên kênh",
        default="Custom Map",
    )
    image: bpy.props.PointerProperty(
        name="Texture Map",
        type=bpy.types.Image,
        description="Chọn Map có sẵn trong file hoặc bấm biểu tượng Thư mục để mở ảnh từ bên ngoài",
        update=update_channel_view,
    )
    color_channel: bpy.props.EnumProperty(
        name="Kênh màu",
        items=[
            ('RGB', "RGB (Màu gốc)", "Hiển thị đầy đủ màu RGB của Map"),
            ('R', "Red (Kênh R)", "Chỉ xem kênh Đỏ (thường là AO trong map ORM)"),
            ('G', "Green (Kênh G)", "Chỉ xem kênh Xanh lá (thường là Roughness trong map ORM)"),
            ('B', "Blue (Kênh B)", "Chỉ xem kênh Xanh dương (thường là Metallic trong map ORM)"),
            ('ALPHA', "Alpha", "Chỉ xem kênh Alpha của Map"),
        ],
        default='RGB',
        update=update_channel_view,
    )
    uv_scan_source: bpy.props.EnumProperty(
        name="Nguồn quét UV",
        items=[
            ('SCENE', "Toàn bộ Scene", "Quét tất cả UV Map có trong Scene"),
            ('COLLECTION', "Theo Collection", "Chỉ quét các UV Map nằm trong Collection được chọn"),
            ('SELECTED', "Object đang chọn", "Chỉ quét UV Map của các Object đang chọn"),
        ],
        default='COLLECTION',
        update=update_channel_view,
    )
    uv_collection: bpy.props.PointerProperty(
        name="Collection quét UV",
        type=bpy.types.Collection,
        description="Chọn Collection để quét danh sách UV Channel",
        update=update_channel_view,
    )
    uv_name: bpy.props.EnumProperty(
        name="UV Channel",
        items=get_uv_enum_items,
        description="Chọn UV Channel muốn dùng để hiển thị Map này",
        update=update_channel_view,
    )
    material_scope: bpy.props.EnumProperty(
        name="Phạm vi Material",
        items=[
            ('ALL', "Toàn bộ Material", "Hiển thị Map này trên tất cả Material"),
            ('SINGLE', "Chỉ 1 Material", "Chỉ hiển thị Map này trên đúng 1 Material được chọn"),
        ],
        default='ALL',
        update=update_channel_view,
    )
    target_material: bpy.props.PointerProperty(
        name="Material chỉ định",
        type=bpy.types.Material,
        description="Chỉ áp dụng chế độ xem Custom Map cho Material này",
        update=update_channel_view,
    )


class SPVIEWER_Properties(bpy.types.PropertyGroup):
    channel: bpy.props.EnumProperty(
        name="Channel",
        items=CHANNELS,
        default="MATERIAL",
        update=update_channel_view,
    )
    only_selected: bpy.props.BoolProperty(
        name="Chỉ Object đang chọn",
        description="Bật để chỉ soi kênh trên các Object đang chọn",
        default=False,
        update=update_channel_view,
    )
    custom_channels: bpy.props.CollectionProperty(
        type=SPVIEWER_CustomChannelItem,
    )
    active_custom_index: bpy.props.IntProperty(
        name="Active Custom Channel",
        default=0,
        update=update_channel_view,
    )


class SPVIEWER_OT_SetChannel(bpy.types.Operator):
    bl_idname = "sp_viewer.set_channel"
    bl_label = "Chuyển kênh SP Viewer"
    bl_options = {'INTERNAL'}

    channel: bpy.props.StringProperty()

    def execute(self, context):
        context.scene.sp_viewer_props.channel = self.channel
        return {'FINISHED'}


class SPVIEWER_OT_ActivateCustomChannel(bpy.types.Operator):
    bl_idname = "sp_viewer.activate_custom_channel"
    bl_label = "Xem kênh Custom này"
    bl_description = "Bật xem kênh Custom này trên Viewport (Bấm lần nữa để quay về Material gốc)"
    bl_options = {'INTERNAL'}

    index: bpy.props.IntProperty()

    def execute(self, context):
        props = context.scene.sp_viewer_props
        if props.channel == "CUSTOM" and props.active_custom_index == self.index:
            props.channel = "MATERIAL"
        else:
            props.active_custom_index = self.index
            props.channel = "CUSTOM"
        return {'FINISHED'}


class SPVIEWER_OT_AddCustomChannel(bpy.types.Operator):
    bl_idname = "sp_viewer.add_custom_channel"
    bl_label = "Thêm Custom Channel (+)"
    bl_description = "Tạo thêm một kênh Custom View mới"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.sp_viewer_props
        new_item = props.custom_channels.add()
        new_item.name = f"Custom View {len(props.custom_channels)}"
        if context.collection and context.collection != context.scene.collection:
            new_item.uv_collection = context.collection
        if context.active_object and context.active_object.active_material:
            new_item.target_material = context.active_object.active_material

        props.active_custom_index = len(props.custom_channels) - 1
        props.channel = "CUSTOM"
        return {'FINISHED'}


class SPVIEWER_OT_RemoveCustomChannel(bpy.types.Operator):
    bl_idname = "sp_viewer.remove_custom_channel"
    bl_label = "Xóa Custom Channel (-)"
    bl_description = "Xóa kênh Custom đang chọn và trả lại trạng thái Material gốc"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.sp_viewer_props
        idx = props.active_custom_index
        if 0 <= idx < len(props.custom_channels):
            # Gỡ tham chiếu image trước khi xóa để không giữ rác ảnh tạm trong file
            props.custom_channels[idx].image = None
            props.custom_channels.remove(idx)

            if len(props.custom_channels) == 0:
                props.active_custom_index = 0
                if props.channel == "CUSTOM":
                    props.channel = "MATERIAL"
            else:
                props.active_custom_index = min(idx, len(props.custom_channels) - 1)
                update_channel_view(None, context)
        return {'FINISHED'}


# ==========================================
# GIAO DIỆN UI LIST & SIDEBAR PANEL
# ==========================================
class SPVIEWER_UL_CustomList(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        props = data
        is_viewing_this = (props.channel == "CUSTOM" and props.active_custom_index == index)

        row = layout.row(align=True)
        # Nút bấm xem trực tiếp từng kênh Custom
        op = row.operator(
            "sp_viewer.activate_custom_channel",
            text="",
            icon='HIDE_OFF' if is_viewing_this else 'HIDE_ON',
            depress=is_viewing_this,
        )
        op.index = index

        row.prop(item, "name", text="", emboss=False, icon='IMAGE_DATA')

        # Hiển thị tóm tắt phạm vi Material ở góc phải dòng
        sub = row.row(align=True)
        sub.alignment = 'RIGHT'
        if item.material_scope == 'SINGLE' and item.target_material:
            sub.label(text=item.target_material.name, icon='MATERIAL')
        else:
            sub.label(text="All Mats", icon='WORLD')


class SPVIEWER_PT_Panel(bpy.types.Panel):
    bl_label = "SP Channel Viewer"
    bl_idname = "SPVIEWER_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'SP Viewer'

    def draw(self, context):
        layout = self.layout
        props = context.scene.sp_viewer_props

        # 1. Tuỳ chọn phạm vi Object
        box = layout.box()
        box.prop(props, "only_selected", icon="RESTRICT_SELECT_OFF")

        # 2. Các kênh cơ bản của Substance Painter
        col = layout.column(align=True)
        for item in CHANNELS:
            identifier, name, _, icon, _ = item
            if identifier == "CUSTOM":
                continue
            row = col.row(align=True)
            row.scale_y = 1.2
            op = row.operator(
                "sp_viewer.set_channel",
                text=name,
                icon=icon,
                depress=(props.channel == identifier),
            )
            op.channel = identifier

        layout.separator()

        # 3. Khu vực Custom Channel Views (+ / -)
        custom_box = layout.box()
        header = custom_box.row(align=True)
        header.label(text="Custom Channel Views", icon='NODE_TEXTURE')

        list_row = custom_box.row()
        list_row.template_list(
            "SPVIEWER_UL_CustomList",
            "",
            props,
            "custom_channels",
            props,
            "active_custom_index",
            rows=3,
        )

        # Cột nút + và -
        btn_col = list_row.column(align=True)
        btn_col.operator("sp_viewer.add_custom_channel", icon='ADD', text="")
        btn_col.operator("sp_viewer.remove_custom_channel", icon='REMOVE', text="")

        # Bảng thiết lập chi tiết cho Custom Channel đang chọn
        if props.custom_channels and 0 <= props.active_custom_index < len(props.custom_channels):
            active_item = props.custom_channels[props.active_custom_index]
            is_active_custom = (props.channel == "CUSTOM")

            # Nút bật/tắt nhanh chế độ xem Custom
            toggle_row = custom_box.row(align=True)
            toggle_row.scale_y = 1.25
            op = toggle_row.operator(
                "sp_viewer.activate_custom_channel",
                text="ĐANG XEM CUSTOM NÀY (Bấm để về Material)" if is_active_custom else f"Xem kênh: {active_item.name}",
                icon='VIS_SEL_11' if is_active_custom else 'PLAY',
                depress=is_active_custom,
            )
            op.index = props.active_custom_index

            # Mục A: Chọn Texture Map (từ trong file hoặc mở từ ổ cứng)
            tex_box = custom_box.box()
            tex_box.label(text="1. Chọn Map Texture (Trong file / Mở file ngoài):", icon='IMAGE_DATA')
            tex_box.template_ID(active_item, "image", open="image.open")
            tex_box.prop(active_item, "color_channel", text="Kênh")

            # Mục B: Quét & Chọn UV Channel
            uv_box = custom_box.box()
            uv_box.label(text="2. Chọn UV Channel hiển thị:", icon='GROUP_UVS')
            uv_box.prop(active_item, "uv_scan_source", text="Quét từ")
            if active_item.uv_scan_source == 'COLLECTION':
                uv_box.prop(active_item, "uv_collection", text="Collection")
            uv_box.prop(active_item, "uv_name", text="UV Map")

            # Mục C: Phạm vi Material
            mat_box = custom_box.box()
            mat_box.label(text="3. Phạm vi Material:", icon='MATERIAL')
            mat_box.prop(active_item, "material_scope", expand=True)
            if active_item.material_scope == 'SINGLE':
                mat_box.prop(active_item, "target_material", text="Material")

        # 4. Thanh trạng thái an toàn
        if props.channel != "MATERIAL":
            layout.separator()
            warn = layout.box()
            warn.label(text=f"Đang bật: {props.channel}", icon="INFO")
            warn.label(text="Mesh/Mat/Tex gốc an toàn 100% khi Ctrl+S", icon="CHECKMARK")


class SPVIEWER_MT_PieMenu(bpy.types.Menu):
    bl_label = "SP Channel Viewer"
    bl_idname = "SPVIEWER_MT_pie_menu"

    def draw(self, context):
        pie = self.layout.menu_pie()
        pie_channels = [
            ("MATERIAL", "Material (Lit)", "SHADING_RENDERED"),
            ("BASE_COLOR", "Base Color", "COLOR"),
            ("ROUGHNESS", "Roughness", "MATSPHERE"),
            ("METALLIC", "Metallic", "SHADING_SOLID"),
            ("NORMAL_MAP", "Normal (Map RGB)", "IMAGE_RGB"),
            ("NORMAL_MESH", "Normal (Mesh)", "NORMALS_FACE"),
            ("AO", "Ambient Occlusion", "SHADING_TEXTURE"),
            ("CUSTOM", "Custom Channel", "IMAGE_DATA"),
        ]
        for ident, label, icon in pie_channels:
            op = pie.operator("sp_viewer.set_channel", text=label, icon=icon)
            op.channel = ident


addon_keymaps = []
classes = (
    SPVIEWER_CustomChannelItem,
    SPVIEWER_Properties,
    SPVIEWER_OT_SetChannel,
    SPVIEWER_OT_ActivateCustomChannel,
    SPVIEWER_OT_AddCustomChannel,
    SPVIEWER_OT_RemoveCustomChannel,
    SPVIEWER_UL_CustomList,
    SPVIEWER_PT_Panel,
    SPVIEWER_MT_PieMenu,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.sp_viewer_props = bpy.props.PointerProperty(type=SPVIEWER_Properties)

    if on_save_pre not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(on_save_pre)
    if on_save_post not in bpy.app.handlers.save_post:
        bpy.app.handlers.save_post.append(on_save_post)

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name='3D View', space_type='VIEW_3D')
        kmi = km.keymap_items.new("wm.call_menu_pie", 'C', 'PRESS', alt=True)
        kmi.properties.name = "SPVIEWER_MT_pie_menu"
        addon_keymaps.append((km, kmi))


def unregister():
    restore_all_materials()

    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()

    if on_save_pre in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(on_save_pre)
    if on_save_post in bpy.app.handlers.save_post:
        bpy.app.handlers.save_post.remove(on_save_post)

    del bpy.types.Scene.sp_viewer_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()