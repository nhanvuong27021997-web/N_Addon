bl_info = {
    "name": "Batch UV Channel Switcher Pro",
    "author": "Gemini",
    "version": (2, 2, 0),
    "blender": (3, 0, 0),
    "location": "View3D / UV Editor > Sidebar (N) > UV Batch",
    "description": "Bảng quản lý, tích chọn chuyển kênh UV, Tự động tạo bù & Move UV từ Active Channel cho nhiều Object",
    "category": "UV",
}

import bpy
from bpy.props import IntProperty, StringProperty, BoolProperty, EnumProperty, PointerProperty
from bpy.types import PropertyGroup, Operator, Panel


# =====================================================================
# HELPER FUNCTIONS (HÀM XỬ LÝ DỮ LIỆU)
# =====================================================================

def get_selected_meshes(context):
    """Lấy danh sách các Mesh duy nhất từ những Object đang chọn."""
    meshes = []
    seen = set()
    for obj in context.selected_objects:
        if obj.type == 'MESH' and obj.data and obj.data.name not in seen:
            seen.add(obj.data.name)
            meshes.append(obj.data)
    return meshes


class ModeGuard:
    """Chuyển tạm về Object Mode khi cần ghi dữ liệu UV sâu và trả lại Mode cũ."""
    def __init__(self, context):
        self.context = context
        self.prev_mode = context.active_object.mode if context.active_object else 'OBJECT'

    def __enter__(self):
        if self.context.active_object and self.prev_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.context.active_object and self.prev_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode=self.prev_mode)


def get_uv_coords(uv_layer, loop_count):
    coords = [0.0] * (loop_count * 2)
    if hasattr(uv_layer, "uv") and len(uv_layer.uv) == loop_count:
        uv_layer.uv.foreach_get("vector", coords)
    else:
        uv_layer.data.foreach_get("uv", coords)
    return coords


def set_uv_coords(uv_layer, coords):
    loop_count = len(coords) // 2
    if hasattr(uv_layer, "uv") and len(uv_layer.uv) == loop_count:
        uv_layer.uv.foreach_set("vector", coords)
    else:
        uv_layer.data.foreach_set("uv", coords)


def swap_uv_slots(mesh, idx_a, idx_b):
    """Đổi chỗ cả tên lẫn tọa độ UV giữa 2 vị trí slot trên 1 Mesh."""
    uvs = mesh.uv_layers
    if idx_a < 0 or idx_b < 0 or idx_a >= len(uvs) or idx_b >= len(uvs) or idx_a == idx_b:
        return False

    loop_count = len(mesh.loops)
    layer_a = uvs[idx_a]
    layer_b = uvs[idx_b]

    coords_a = get_uv_coords(layer_a, loop_count)
    coords_b = get_uv_coords(layer_b, loop_count)

    set_uv_coords(layer_a, coords_b)
    set_uv_coords(layer_b, coords_a)

    name_a = layer_a.name
    name_b = layer_b.name
    layer_a.name = "__temp_swap_uv__"
    layer_b.name = name_a
    layer_a.name = name_b

    mesh.update()
    return True


def create_layer_with_source_mode(mesh, target_name, source_mode, make_active=True):
    """
    Tạo kênh UV mới trên Mesh và xử lý dữ liệu UV từ kênh Active:
    - COPY_ACTIVE: Copy tọa độ UV từ kênh Active sang kênh mới.
    - MOVE_ACTIVE: Copy tọa độ UV từ kênh Active sang kênh mới và xóa kênh Active cũ.
    - BLANK: Tạo kênh mới mặc định.
    """
    uvs = mesh.uv_layers
    if len(uvs) >= 8 and source_mode != 'MOVE_ACTIVE':
        return None

    loop_count = len(mesh.loops)
    src_layer = uvs.active
    src_name = src_layer.name if src_layer else None
    src_coords = None

    if src_layer and source_mode in ('COPY_ACTIVE', 'MOVE_ACTIVE') and loop_count > 0:
        src_coords = get_uv_coords(src_layer, loop_count)

    # Nếu MOVE_ACTIVE và mesh đã đầy 8 kênh, chỉ cần đổi tên kênh Active thành target_name
    if source_mode == 'MOVE_ACTIVE' and src_layer and len(uvs) >= 8:
        src_layer.name = target_name
        mesh.update()
        return src_layer

    new_layer = uvs.new(name=target_name)
    if not new_layer:
        return None

    if src_coords is not None:
        set_uv_coords(new_layer, src_coords)

    if source_mode == 'MOVE_ACTIVE' and src_name and src_name in uvs and uvs[src_name] != new_layer:
        uvs.remove(uvs[src_name])
        new_layer.name = target_name

    if make_active:
        uvs.active = new_layer

    mesh.update()
    return new_layer


def collect_uv_channels_by_name(meshes):
    """Quét và gom danh sách các kênh UV theo Tên cùng số lượng Object sở hữu."""
    channel_dict = {}
    for mesh in meshes:
        for uv in mesh.uv_layers:
            if uv.name not in channel_dict:
                channel_dict[uv.name] = {
                    "count": 0,
                    "active_count": 0,
                    "render_count": 0,
                }
            channel_dict[uv.name]["count"] += 1
            if mesh.uv_layers.active == uv:
                channel_dict[uv.name]["active_count"] += 1
            if uv.active_render:
                channel_dict[uv.name]["render_count"] += 1
    return channel_dict


# =====================================================================
# PROPERTIES (CÀI ĐẶT GIAO DIỆN)
# =====================================================================

class BUV_PG_Settings(PropertyGroup):
    view_mode: EnumProperty(
        name="Chế độ hiển thị",
        items=[
            ('NAME', "Theo Tên Kênh", "Hiển thị danh sách gộp theo tên kênh UV"),
            ('SLOT', "Theo Vị Trí (Slot 1-8)", "Hiển thị cố định 8 khe cắm UV (Slot 1 đến 8)"),
        ],
        default='NAME'
    )
    create_source_mode: EnumProperty(
        name="Nguồn UV khi Tạo bù / Move",
        items=[
            ('COPY_ACTIVE', "Copy UV từ kênh Active qua", "Tạo kênh bị thiếu và sao chép UV từ kênh đang Active của Object đó sang"),
            ('MOVE_ACTIVE', "Move (Chuyển hẳn) từ kênh Active qua", "Chuyển UV từ kênh đang Active sang kênh mới và xóa kênh Active cũ"),
            ('BLANK', "Tạo kênh UV mặc định (Không lấy từ Active)", "Chỉ tạo kênh UV mới mặc định"),
        ],
        default='COPY_ACTIVE'
    )
    tick_behavior: EnumProperty(
        name="Khi bấm Tick ở kênh bị thiếu",
        items=[
            ('SWITCH_ONLY', "Chỉ chuyển trên các Object có sẵn", "Giữ nguyên vùng chọn, Object nào có kênh đó thì chuyển sang"),
            ('FILTER_OBJ', "Làm sáng Object có kênh đó (Bỏ chọn Object thiếu)", "Tự động lọc trên Viewport: giữ chọn Object có kênh này, làm tối Object không có"),
            ('AUTO_CREATE', "Tự động tạo bù kênh (theo chế độ Nguồn UV ở trên)", "Tự tạo thêm kênh UV này cho các Object chưa có khi bấm Tick"),
        ],
        default='SWITCH_ONLY'
    )
    sync_render_on_tick: BoolProperty(
        name="Tick chọn cả Active Render (Icon Camera)",
        default=False,
        description="Khi bấm nút Stick để chọn kênh UV, tự động bật luôn nút Render cho kênh đó"
    )
    new_custom_channel_name: StringProperty(
        name="Tên kênh mới",
        default="UVMap_2",
        description="Tên kênh UV muốn tạo mới hoặc Move từ Active qua"
    )
    clipboard_uv_name: StringProperty(name="Kênh nguồn Copy", default="")
    clipboard_slot_idx: IntProperty(name="Slot nguồn Copy", default=-1)


# =====================================================================
# OPERATORS (CÁC LỆNH THỰC THI)
# =====================================================================

class BUV_OT_TickChannel(Operator):
    bl_idname = "buv.tick_channel"
    bl_label = "Chọn kênh UV này"
    bl_description = "Stick chọn kênh này để làm việc (UV Edit) đồng loạt trên các Object đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    channel_name: StringProperty()
    slot_index: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)

    def execute(self, context):
        s = context.scene.buv_settings
        meshes = get_selected_meshes(context)
        if not meshes:
            return {'CANCELLED'}

        if s.tick_behavior == 'FILTER_OBJ':
            prev_mode = context.active_object.mode if context.active_object else 'OBJECT'
            if prev_mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')

            valid_objs = []
            for obj in context.selected_objects:
                if obj.type != 'MESH' or not obj.data:
                    obj.select_set(False)
                    continue
                uvs = obj.data.uv_layers
                has_channel = (0 <= self.slot_index < len(uvs)) if self.use_slot else (self.channel_name in uvs)
                obj.select_set(has_channel)
                if has_channel:
                    valid_objs.append(obj)

            if valid_objs and context.view_layer.objects.active not in valid_objs:
                context.view_layer.objects.active = valid_objs[0]

            if prev_mode != 'OBJECT' and context.view_layer.objects.active:
                bpy.ops.object.mode_set(mode=prev_mode)

            meshes = get_selected_meshes(context)

        switched = 0
        with ModeGuard(context):
            for mesh in meshes:
                uvs = mesh.uv_layers
                target_layer = None

                if self.use_slot:
                    if 0 <= self.slot_index < len(uvs):
                        target_layer = uvs[self.slot_index]
                    elif s.tick_behavior == 'AUTO_CREATE' and len(uvs) < 8:
                        while len(uvs) <= self.slot_index and len(uvs) < 8:
                            t_name = f"UVMap_{len(uvs)+1}"
                            # Chỉ dùng MOVE ở bước cuối nếu chọn MOVE_ACTIVE, các bước đệm dùng COPY
                            mode_use = s.create_source_mode if len(uvs) == self.slot_index else 'COPY_ACTIVE'
                            target_layer = create_layer_with_source_mode(mesh, t_name, mode_use, make_active=True)
                            if mode_use == 'MOVE_ACTIVE':
                                break
                else:
                    if self.channel_name in uvs:
                        target_layer = uvs[self.channel_name]
                    elif s.tick_behavior == 'AUTO_CREATE':
                        target_layer = create_layer_with_source_mode(
                            mesh, self.channel_name, s.create_source_mode, make_active=True
                        )

                if target_layer:
                    uvs.active = target_layer
                    if s.sync_render_on_tick:
                        target_layer.active_render = True
                    switched += 1

        for area in context.screen.areas:
            if area.type in ('IMAGE_EDITOR', 'VIEW_3D'):
                area.tag_redraw()

        label = f"Slot {self.slot_index + 1}" if self.use_slot else self.channel_name
        self.report({'INFO'}, f"Đã chuyển sang kênh '{label}' trên {switched} Mesh.")
        return {'FINISHED'}


class BUV_OT_SyncMissingChannel(Operator):
    bl_idname = "buv.sync_missing"
    bl_label = "Tạo bù kênh UV cho các Object bị thiếu"
    bl_description = "Tự động tạo kênh UV này cho những Object chưa có (Hỗ trợ Copy hoặc Move UV từ kênh đang Active sang)"
    bl_options = {'REGISTER', 'UNDO'}

    channel_name: StringProperty()
    slot_index: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)
    sync_all_missing: BoolProperty(default=False)

    def execute(self, context):
        s = context.scene.buv_settings
        meshes = get_selected_meshes(context)
        if not meshes:
            return {'CANCELLED'}

        created = 0
        with ModeGuard(context):
            if self.sync_all_missing:
                # Đồng bộ tất cả các kênh đang bị thiếu trên toàn bộ Object đã chọn
                all_channels = list(collect_uv_channels_by_name(meshes).keys())
                for mesh in meshes:
                    uvs = mesh.uv_layers
                    for ch_name in all_channels:
                        if ch_name not in uvs and len(uvs) < 8:
                            # Khi đồng bộ nhiều kênh cùng lúc, nếu chọn MOVE thì dùng COPY để không mất kênh gốc giữa chừng
                            mode_use = 'COPY_ACTIVE' if s.create_source_mode == 'MOVE_ACTIVE' else s.create_source_mode
                            new_l = create_layer_with_source_mode(mesh, ch_name, mode_use, make_active=False)
                            if new_l:
                                created += 1
            else:
                for mesh in meshes:
                    uvs = mesh.uv_layers
                    if self.use_slot:
                        while len(uvs) <= self.slot_index and len(uvs) < 8:
                            t_name = f"UVMap_{len(uvs)+1}"
                            mode_use = s.create_source_mode if len(uvs) == self.slot_index else 'COPY_ACTIVE'
                            new_l = create_layer_with_source_mode(mesh, t_name, mode_use, make_active=True)
                            if new_l:
                                created += 1
                            if mode_use == 'MOVE_ACTIVE':
                                break
                    else:
                        if self.channel_name not in uvs:
                            new_l = create_layer_with_source_mode(
                                mesh, self.channel_name, s.create_source_mode, make_active=True
                            )
                            if new_l:
                                created += 1

        mode_label = {
            'COPY_ACTIVE': "Copy UV từ Active",
            'MOVE_ACTIVE': "Move UV từ Active",
            'BLANK': "Kênh trống"
        }.get(s.create_source_mode, "")
        self.report({'INFO'}, f"Đã tạo bù {created} kênh UV ({mode_label}).")
        return {'FINISHED'}


class BUV_OT_TransferActiveToChannel(Operator):
    bl_idname = "buv.transfer_active_to_channel"
    bl_label = "Chuyển UV từ Active sang Kênh này"
    bl_description = "Copy hoặc Move (Chuyển hẳn) dữ liệu UV từ kênh đang Active sang kênh này trên tất cả Object (Tự động tạo kênh nếu Object chưa có)"
    bl_options = {'REGISTER', 'UNDO'}

    target_channel: StringProperty()
    target_slot: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)

    def execute(self, context):
        s = context.scene.buv_settings
        meshes = get_selected_meshes(context)
        if not meshes:
            return {'CANCELLED'}

        processed = 0
        with ModeGuard(context):
            for mesh in meshes:
                uvs = mesh.uv_layers
                src_layer = uvs.active
                if not src_layer:
                    continue

                loop_count = len(mesh.loops)
                src_coords = get_uv_coords(src_layer, loop_count)
                src_name = src_layer.name

                dst_layer = None
                if self.use_slot:
                    while len(uvs) <= self.target_slot and len(uvs) < 8:
                        uvs.new(name=f"UVMap_{len(uvs)+1}")
                    if 0 <= self.target_slot < len(uvs):
                        dst_layer = uvs[self.target_slot]
                else:
                    if self.target_channel in uvs:
                        dst_layer = uvs[self.target_channel]
                    elif len(uvs) < 8:
                        dst_layer = uvs.new(name=self.target_channel)

                if dst_layer and dst_layer != src_layer:
                    set_uv_coords(dst_layer, src_coords)
                    if s.create_source_mode == 'MOVE_ACTIVE' and src_name in uvs:
                        uvs.remove(uvs[src_name])
                    uvs.active = dst_layer
                    mesh.update()
                    processed += 1

        action_name = "Move (Chuyển hẳn)" if s.create_source_mode == 'MOVE_ACTIVE' else "Copy"
        target_lbl = f"Slot {self.target_slot + 1}" if self.use_slot else self.target_channel
        self.report({'INFO'}, f"Đã {action_name} UV từ Active sang '{target_lbl}' trên {processed} Mesh.")
        return {'FINISHED'}


class BUV_OT_CreateOrMoveNewChannel(Operator):
    bl_idname = "buv.create_or_move_new_channel"
    bl_label = "Tạo / Move sang Kênh UV mới"
    bl_description = "Tạo kênh UV mới (hoặc đồng bộ những Object chưa có kênh này) và lấy UV từ kênh đang Active chuyển qua"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.buv_settings
        target_name = s.new_custom_channel_name.strip()
        if not target_name:
            self.report({'WARNING'}, "Hãy nhập tên kênh UV!")
            return {'CANCELLED'}

        meshes = get_selected_meshes(context)
        count = 0
        with ModeGuard(context):
            for mesh in meshes:
                uvs = mesh.uv_layers
                if target_name not in uvs:
                    new_l = create_layer_with_source_mode(mesh, target_name, s.create_source_mode, make_active=True)
                    if new_l:
                        count += 1
                else:
                    # Nếu đã có kênh đó rồi và người dùng chọn COPY/MOVE từ Active sang
                    src_layer = uvs.active
                    dst_layer = uvs[target_name]
                    if src_layer and src_layer != dst_layer and s.create_source_mode in ('COPY_ACTIVE', 'MOVE_ACTIVE'):
                        coords = get_uv_coords(src_layer, len(mesh.loops))
                        src_name = src_layer.name
                        set_uv_coords(dst_layer, coords)
                        if s.create_source_mode == 'MOVE_ACTIVE' and src_name in uvs:
                            uvs.remove(uvs[src_name])
                        uvs.active = dst_layer
                        mesh.update()
                        count += 1

        self.report({'INFO'}, f"Đã xử lý kênh '{target_name}' trên {count} Mesh.")
        return {'FINISHED'}


class BUV_OT_SetRenderChannel(Operator):
    bl_idname = "buv.set_render_channel"
    bl_label = "Đặt làm kênh Render"
    bl_description = "Đặt kênh UV này làm Active Render trên toàn bộ Object đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    channel_name: StringProperty()
    slot_index: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)

    def execute(self, context):
        meshes = get_selected_meshes(context)
        for mesh in meshes:
            uvs = mesh.uv_layers
            if self.use_slot:
                if 0 <= self.slot_index < len(uvs):
                    uvs[self.slot_index].active_render = True
            else:
                if self.channel_name in uvs:
                    uvs[self.channel_name].active_render = True
        return {'FINISHED'}


class BUV_OT_FilterObjectsByChannel(Operator):
    bl_idname = "buv.filter_objects"
    bl_label = "Chỉ chọn các Object có kênh này"
    bl_description = "Làm sáng (giữ chọn) các Object có kênh này trên Viewport và làm tối (bỏ chọn) các Object không có"
    bl_options = {'REGISTER', 'UNDO'}

    channel_name: StringProperty()
    slot_index: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)

    def execute(self, context):
        with ModeGuard(context):
            kept = []
            for obj in context.selected_objects:
                if obj.type != 'MESH' or not obj.data:
                    obj.select_set(False)
                    continue
                uvs = obj.data.uv_layers
                has_it = (0 <= self.slot_index < len(uvs)) if self.use_slot else (self.channel_name in uvs)
                obj.select_set(has_it)
                if has_it:
                    kept.append(obj)

            if kept and context.view_layer.objects.active not in kept:
                context.view_layer.objects.active = kept[0]

        self.report({'INFO'}, f"Đang giữ chọn {len(kept)} Object có kênh yêu cầu.")
        return {'FINISHED'}


class BUV_OT_RenameChannelPopup(Operator):
    bl_idname = "buv.rename_channel_popup"
    bl_label = "Đổi tên Kênh UV đồng loạt"
    bl_description = "Đổi tên kênh UV này trên tất cả các Object đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    old_name: StringProperty(name="Tên cũ")
    slot_index: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)
    new_name: StringProperty(name="Tên mới", default="UVMap")

    def invoke(self, context, event):
        if not self.use_slot:
            self.new_name = self.old_name
        else:
            meshes = get_selected_meshes(context)
            for m in meshes:
                if 0 <= self.slot_index < len(m.uv_layers):
                    self.new_name = m.uv_layers[self.slot_index].name
                    break
        return context.window_manager.invoke_props_dialog(self, width=280)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "new_name", text="Tên mới")

    def execute(self, context):
        if not self.new_name.strip():
            return {'CANCELLED'}
        meshes = get_selected_meshes(context)
        count = 0
        with ModeGuard(context):
            for mesh in meshes:
                uvs = mesh.uv_layers
                target_idx = -1
                if self.use_slot:
                    if 0 <= self.slot_index < len(uvs):
                        target_idx = self.slot_index
                else:
                    for i, layer in enumerate(uvs):
                        if layer.name == self.old_name:
                            target_idx = i
                            break

                if target_idx != -1:
                    for i, layer in enumerate(uvs):
                        if i != target_idx and layer.name == self.new_name:
                            layer.name = f"{self.new_name}_old_{i}"
                    uvs[target_idx].name = self.new_name
                    count += 1

        self.report({'INFO'}, f"Đã đổi tên thành '{self.new_name}' trên {count} Mesh.")
        return {'FINISHED'}


class BUV_OT_DeleteChannelRow(Operator):
    bl_idname = "buv.delete_channel_row"
    bl_label = "Xóa kênh UV này"
    bl_description = "Xóa kênh UV này khỏi tất cả các Object đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    channel_name: StringProperty()
    slot_index: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)

    def execute(self, context):
        meshes = get_selected_meshes(context)
        removed = 0
        with ModeGuard(context):
            for mesh in meshes:
                uvs = mesh.uv_layers
                if self.use_slot:
                    if 0 <= self.slot_index < len(uvs):
                        uvs.remove(uvs[self.slot_index])
                        removed += 1
                else:
                    if self.channel_name in uvs:
                        uvs.remove(uvs[self.channel_name])
                        removed += 1

        self.report({'INFO'}, f"Đã xóa kênh UV trên {removed} Mesh.")
        return {'FINISHED'}


class BUV_OT_MoveTickedChannel(Operator):
    bl_idname = "buv.move_ticked_channel"
    bl_label = "Đổi chỗ (Swap) thứ tự kênh đang Tick"
    bl_description = "Di chuyển kênh UV đang Tick lên hoặc xuống (Swap vị trí Slot)"
    bl_options = {'REGISTER', 'UNDO'}

    direction: EnumProperty(items=[('UP', "Lên", ""), ('DOWN', "Xuống", "")])

    def execute(self, context):
        meshes = get_selected_meshes(context)
        moved = 0
        with ModeGuard(context):
            for mesh in meshes:
                uvs = mesh.uv_layers
                idx = uvs.active_index
                if idx < 0 or len(uvs) < 2:
                    continue
                target_idx = idx - 1 if self.direction == 'UP' else idx + 1
                if 0 <= target_idx < len(uvs):
                    if swap_uv_slots(mesh, idx, target_idx):
                        uvs.active_index = target_idx
                        moved += 1

        self.report({'INFO'}, f"Đã đổi chỗ thứ tự kênh trên {moved} Mesh.")
        return {'FINISHED'}


class BUV_OT_CopyPasteUV(Operator):
    bl_idname = "buv.copy_paste_uv"
    bl_label = "Copy / Paste / Duplicate UV"
    bl_description = "Sao chép hoặc nhân bản kênh UV đang được Tick chọn"
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(
        items=[
            ('DUPLICATE', "Duplicate", "Nhân bản kênh đang Tick ra 1 kênh mới"),
            ('COPY_SOURCE', "Mark Copy", "Đánh dấu kênh đang Tick làm nguồn để Copy"),
            ('PASTE_TARGET', "Paste Overwrite", "Dán đè UV từ kênh nguồn vào kênh đang Tick hiện tại"),
        ]
    )

    def execute(self, context):
        s = context.scene.buv_settings
        meshes = get_selected_meshes(context)
        if not meshes:
            return {'CANCELLED'}

        if self.action == 'COPY_SOURCE':
            for m in meshes:
                if m.uv_layers.active:
                    s.clipboard_uv_name = m.uv_layers.active.name
                    s.clipboard_slot_idx = m.uv_layers.active_index
                    self.report({'INFO'}, f"Đã nhớ kênh nguồn: '{s.clipboard_uv_name}' (Slot {s.clipboard_slot_idx + 1}). Hãy Tick kênh đích rồi bấm Paste!")
                    return {'FINISHED'}
            self.report({'WARNING'}, "Không tìm thấy kênh UV đang Active!")
            return {'CANCELLED'}

        count = 0
        with ModeGuard(context):
            for mesh in meshes:
                uvs = mesh.uv_layers
                active_uv = uvs.active
                if not active_uv:
                    continue
                loop_count = len(mesh.loops)

                if self.action == 'DUPLICATE':
                    if len(uvs) < 8:
                        coords = get_uv_coords(active_uv, loop_count)
                        new_layer = uvs.new(name=f"{active_uv.name}_Copy")
                        if new_layer:
                            set_uv_coords(new_layer, coords)
                            uvs.active = new_layer
                            mesh.update()
                            count += 1

                elif self.action == 'PASTE_TARGET':
                    src_layer = None
                    if s.view_mode == 'SLOT':
                        if 0 <= s.clipboard_slot_idx < len(uvs):
                            src_layer = uvs[s.clipboard_slot_idx]
                    else:
                        if s.clipboard_uv_name in uvs:
                            src_layer = uvs[s.clipboard_uv_name]

                    if src_layer and src_layer != active_uv:
                        coords = get_uv_coords(src_layer, loop_count)
                        set_uv_coords(active_uv, coords)
                        mesh.update()
                        count += 1

        if self.action == 'DUPLICATE':
            self.report({'INFO'}, f"Đã nhân bản kênh UV trên {count} Mesh.")
        elif self.action == 'PASTE_TARGET':
            self.report({'INFO'}, f"Đã Paste đè dữ liệu UV trên {count} Mesh.")
        return {'FINISHED'}


class BUV_OT_CleanChannels(Operator):
    bl_idname = "buv.clean_channels"
    bl_label = "Dọn dẹp kênh UV (Clean)"
    bl_description = "Xóa nhanh các kênh UV thừa theo điều kiện"
    bl_options = {'REGISTER', 'UNDO'}

    mode: EnumProperty(
        items=[
            ('KEEP_ACTIVE', "Chỉ giữ kênh đang Tick", "Xóa toàn bộ các kênh khác, chỉ giữ lại duy nhất kênh đang Tick"),
            ('REMOVE_DIMMED', "Xóa các kênh bị Tối (Không đồng bộ)", "Xóa tất cả những kênh UV mà không phải mọi Object đều có"),
            ('REMOVE_EMPTY', "Xóa kênh UV rỗng (Chưa Unwrap)", "Quét và xóa các kênh UV mà toàn bộ điểm chụm vào 1 chỗ"),
            ('STANDARD_NAMES', "Chuẩn hóa tên (UVMap_1, UVMap_2...)", "Đặt lại tên toàn bộ các kênh theo thứ tự chuẩn"),
        ]
    )

    def execute(self, context):
        meshes = get_selected_meshes(context)
        total_meshes = len(meshes)
        if total_meshes == 0:
            return {'CANCELLED'}

        removed = 0
        with ModeGuard(context):
            if self.mode == 'KEEP_ACTIVE':
                for mesh in meshes:
                    uvs = mesh.uv_layers
                    act = uvs.active
                    if not act:
                        continue
                    act_name = act.name
                    for i in range(len(uvs) - 1, -1, -1):
                        if uvs[i].name != act_name:
                            uvs.remove(uvs[i])
                            removed += 1

            elif self.mode == 'REMOVE_DIMMED':
                channel_info = collect_uv_channels_by_name(meshes)
                shared_names = {name for name, info in channel_info.items() if info["count"] == total_meshes}
                for mesh in meshes:
                    uvs = mesh.uv_layers
                    for i in range(len(uvs) - 1, -1, -1):
                        if uvs[i].name not in shared_names:
                            uvs.remove(uvs[i])
                            removed += 1

            elif self.mode == 'REMOVE_EMPTY':
                for mesh in meshes:
                    uvs = mesh.uv_layers
                    loop_count = len(mesh.loops)
                    if loop_count == 0:
                        continue
                    for i in range(len(uvs) - 1, -1, -1):
                        coords = get_uv_coords(uvs[i], loop_count)
                        u_vals = coords[0::2]
                        v_vals = coords[1::2]
                        if (max(u_vals) - min(u_vals) < 1e-4) and (max(v_vals) - min(v_vals) < 1e-4):
                            uvs.remove(uvs[i])
                            removed += 1

            elif self.mode == 'STANDARD_NAMES':
                for mesh in meshes:
                    uvs = mesh.uv_layers
                    for i, layer in enumerate(uvs):
                        layer.name = f"__temp_{i}__"
                    for i, layer in enumerate(uvs):
                        layer.name = f"UVMap_{i+1}"
                        removed += 1

        self.report({'INFO'}, f"Đã xử lý {removed} kênh UV.")
        return {'FINISHED'}


# =====================================================================
# UI PANELS (HIỂN THỊ CẢ Ở 3D VIEWPORT LẪN UV EDITOR)
# =====================================================================

def draw_uv_switcher_ui(layout, context):
    s = context.scene.buv_settings
    meshes = get_selected_meshes(context)
    total_meshes = len(meshes)

    if total_meshes == 0:
        box = layout.box()
        box.label(text="Hãy quét chọn ít nhất 1 Mesh!", icon='INFO')
        return

    top_box = layout.box()
    row = top_box.row(align=True)
    row.label(text=f"Đang quét: {total_meshes} Mesh", icon='GROUP_UVS')
    row.prop(s, "view_mode", text="")

    # BẢNG DANH SÁCH CHANNEL (SÁNG / TỐI + NÚT STICK)
    list_box = layout.box()
    header = list_box.row()
    header.label(text="Tick [✓] chọn kênh để UV:", icon='UV')

    col_list = list_box.column(align=True)
    has_any_missing = False

    if s.view_mode == 'NAME':
        channel_dict = collect_uv_channels_by_name(meshes)

        if not channel_dict:
            col_list.label(text="Các Object chưa có kênh UV nào!", icon='ERROR')
            op_add = col_list.operator("buv.sync_missing", text="Tạo kênh UVMap mới", icon='ADD')
            op_add.channel_name = "UVMap"
            op_add.use_slot = False
            op_add.sync_all_missing = False
        else:
            for ch_name, info in channel_dict.items():
                count = info["count"]
                is_shared_all = (count == total_meshes)
                if not is_shared_all:
                    has_any_missing = True
                is_ticked_all = (info["active_count"] == count and count > 0)
                is_render_all = (info["render_count"] == count and count > 0)

                row = col_list.row(align=True)
                # Sáng lên nếu tất cả Object đều có, Tối đi nếu bị thiếu
                sub_main = row.row(align=True)
                sub_main.active = is_shared_all

                tick_icon = 'CHECKBOX_HLT' if is_ticked_all else 'CHECKBOX_DEHLT'
                op_tick = sub_main.operator(
                    "buv.tick_channel",
                    text=f" {ch_name}  ({count}/{total_meshes})",
                    icon=tick_icon,
                    depress=is_ticked_all
                )
                op_tick.channel_name = ch_name
                op_tick.use_slot = False

                # NÚT TỰ ĐỘNG TẠO BÙ CHO OBJECT BỊ THIẾU (Luôn sáng để dễ bấm)
                if not is_shared_all:
                    op_sync = row.operator("buv.sync_missing", text="Tạo bù", icon='ADD')
                    op_sync.channel_name = ch_name
                    op_sync.use_slot = False
                    op_sync.sync_all_missing = False

                # Nút Move / Copy UV từ kênh đang Active sang kênh này
                op_tr = row.operator("buv.transfer_active_to_channel", text="", icon='FORWARD')
                op_tr.target_channel = ch_name
                op_tr.use_slot = False

                # Nút lọc làm sáng các Object có kênh này trên Viewport
                op_filt = row.operator("buv.filter_objects", text="", icon='RESTRICT_SELECT_OFF')
                op_filt.channel_name = ch_name
                op_filt.use_slot = False

                # Nút đặt làm Active Render
                ren_icon = 'RESTRICT_RENDER_OFF' if is_render_all else 'RESTRICT_RENDER_ON'
                op_ren = row.operator("buv.set_render_channel", text="", icon=ren_icon, depress=is_render_all)
                op_ren.channel_name = ch_name
                op_ren.use_slot = False

                # Nút Rename kênh
                op_edit = row.operator("buv.rename_channel_popup", text="", icon='GREASEPENCIL')
                op_edit.old_name = ch_name
                op_edit.use_slot = False

                # Nút Xóa kênh
                op_del = row.operator("buv.delete_channel_row", text="", icon='TRASH')
                op_del.channel_name = ch_name
                op_del.use_slot = False

    else:
        max_len = max((len(m.uv_layers) for m in meshes), default=0)
        display_slots = min(max(max_len + 1, 4), 8)

        for slot_idx in range(display_slots):
            count = 0
            active_count = 0
            render_count = 0
            names_in_slot = set()

            for m in meshes:
                uvs = m.uv_layers
                if slot_idx < len(uvs):
                    count += 1
                    names_in_slot.add(uvs[slot_idx].name)
                    if uvs.active_index == slot_idx:
                        active_count += 1
                    if uvs[slot_idx].active_render:
                        render_count += 1

            is_shared_all = (count == total_meshes and count > 0)
            if not is_shared_all and count > 0:
                has_any_missing = True
            is_ticked_all = (active_count == count and count > 0)
            is_render_all = (render_count == count and count > 0)

            if count == 0:
                slot_label = f"Slot {slot_idx + 1}: [Trống]"
            elif len(names_in_slot) == 1:
                slot_label = f"Slot {slot_idx + 1}: {next(iter(names_in_slot))} ({count}/{total_meshes})"
            else:
                slot_label = f"Slot {slot_idx + 1}: [Nhiều tên] ({count}/{total_meshes})"

            row = col_list.row(align=True)
            sub_main = row.row(align=True)
            sub_main.active = is_shared_all

            tick_icon = 'CHECKBOX_HLT' if is_ticked_all else 'CHECKBOX_DEHLT'
            op_tick = sub_main.operator(
                "buv.tick_channel",
                text=slot_label,
                icon=tick_icon,
                depress=is_ticked_all
            )
            op_tick.slot_index = slot_idx
            op_tick.use_slot = True

            if not is_shared_all:
                op_sync = row.operator("buv.sync_missing", text="Tạo bù", icon='ADD')
                op_sync.slot_index = slot_idx
                op_sync.use_slot = True
                op_sync.sync_all_missing = False

            op_tr = row.operator("buv.transfer_active_to_channel", text="", icon='FORWARD')
            op_tr.target_slot = slot_idx
            op_tr.use_slot = True

            if count > 0:
                op_filt = row.operator("buv.filter_objects", text="", icon='RESTRICT_SELECT_OFF')
                op_filt.slot_index = slot_idx
                op_filt.use_slot = True

                ren_icon = 'RESTRICT_RENDER_OFF' if is_render_all else 'RESTRICT_RENDER_ON'
                op_ren = row.operator("buv.set_render_channel", text="", icon=ren_icon, depress=is_render_all)
                op_ren.slot_index = slot_idx
                op_ren.use_slot = True

                op_edit = row.operator("buv.rename_channel_popup", text="", icon='GREASEPENCIL')
                op_edit.slot_index = slot_idx
                op_edit.use_slot = True

                op_del = row.operator("buv.delete_channel_row", text="", icon='TRASH')
                op_del.slot_index = slot_idx
                op_del.use_slot = True

    # KHỐI TỰ ĐỘNG TẠO BÙ & MOVE UV TỪ ACTIVE CHANNEL
    list_box.separator()
    sync_box = list_box.box()
    sync_box.label(text="Tạo bù UV & Move từ Kênh Active:", icon='UV_SYNC_SELECT')

    col_sync = sync_box.column(align=True)
    col_sync.label(text="Nguồn UV khi Tạo bù / Chuyển kênh:")
    col_sync.prop(s, "create_source_mode", text="")

    if has_any_missing and s.view_mode == 'NAME':
        col_sync.separator()
        op_all = col_sync.operator(
            "buv.sync_missing",
            text="Đồng bộ tất cả Kênh đang bị thiếu",
            icon='FILE_REFRESH'
        )
        op_all.sync_all_missing = True

    col_sync.separator()
    row_new = col_sync.row(align=True)
    row_new.prop(s, "new_custom_channel_name", text="")
    btn_txt = "Move Active -> Kênh này" if s.create_source_mode == 'MOVE_ACTIVE' else "Tạo / Copy từ Active"
    row_new.operator("buv.create_or_move_new_channel", text=btn_txt, icon='EXPORT')

    # Cài đặt hành vi khi bấm nút Stick
    list_box.separator()
    col_opt = list_box.column(align=True)
    col_opt.label(text="Khi bấm Tick ở kênh bị thiếu:")
    col_opt.prop(s, "tick_behavior", text="")
    col_opt.prop(s, "sync_render_on_tick")

    # CÔNG CỤ SWAP THỨ TỰ & COPY / PASTE KÊNH ĐANG TICK
    tool_box = layout.box()
    tool_box.label(text="Thao tác trên Kênh đang Tick [✓]:", icon='TOOL_SETTINGS')

    row_swap = tool_box.row(align=True)
    op_up = row_swap.operator("buv.move_ticked_channel", text="Đẩy Kênh Lên", icon='TRIA_UP')
    op_up.direction = 'UP'
    op_dn = row_swap.operator("buv.move_ticked_channel", text="Đẩy Kênh Xuống", icon='TRIA_DOWN')
    op_dn.direction = 'DOWN'

    row_cp = tool_box.row(align=True)
    op_dup = row_cp.operator("buv.copy_paste_uv", text="Nhân bản", icon='DUPLICATE')
    op_dup.action = 'DUPLICATE'

    op_cp = row_cp.operator("buv.copy_paste_uv", text="Copy UV", icon='COPYDOWN')
    op_cp.action = 'COPY_SOURCE'

    has_clip = bool(s.clipboard_uv_name) or (s.clipboard_slot_idx >= 0)
    sub_paste = row_cp.row(align=True)
    sub_paste.enabled = has_clip
    paste_label = f"Paste từ '{s.clipboard_uv_name}'" if s.clipboard_uv_name else "Paste đè UV"
    op_ps = sub_paste.operator("buv.copy_paste_uv", text=paste_label, icon='PASTEDOWN')
    op_ps.action = 'PASTE_TARGET'

    # DỌN DẸP NHANH (CLEAN UV)
    clean_box = layout.box()
    clean_box.label(text="Dọn dẹp & Chuẩn hóa (Clean):", icon='BRUSH_DATA')
    col_cl = clean_box.column(align=True)

    op_c1 = col_cl.operator("buv.clean_channels", text="Chỉ giữ lại duy nhất Kênh đang Tick", icon='CHECKMARK')
    op_c1.mode = 'KEEP_ACTIVE'

    op_c2 = col_cl.operator("buv.clean_channels", text="Xóa toàn bộ các Kênh bị Tối (Lệch)", icon='PANEL_CLOSE')
    op_c2.mode = 'REMOVE_DIMMED'

    op_c3 = col_cl.operator("buv.clean_channels", text="Xóa các Kênh UV rỗng (Chưa Unwrap)", icon='GROUP_UVS')
    op_c3.mode = 'REMOVE_EMPTY'

    op_c4 = col_cl.operator("buv.clean_channels", text="Chuẩn hóa tên: UVMap_1, UVMap_2...", icon='SORTALPHA')
    op_c4.mode = 'STANDARD_NAMES'


class BUV_PT_View3DPanel(Panel):
    bl_label = "UV Channel Switcher"
    bl_idname = "BUV_PT_view3d_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'UV Batch'

    def draw(self, context):
        draw_uv_switcher_ui(self.layout, context)


class BUV_PT_UVEditorPanel(Panel):
    bl_label = "UV Channel Switcher"
    bl_idname = "BUV_PT_uveditor_panel"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'UV Batch'

    def draw(self, context):
        draw_uv_switcher_ui(self.layout, context)


# =====================================================================
# REGISTRATION
# =====================================================================

classes = (
    BUV_PG_Settings,
    BUV_OT_TickChannel,
    BUV_OT_SyncMissingChannel,
    BUV_OT_TransferActiveToChannel,
    BUV_OT_CreateOrMoveNewChannel,
    BUV_OT_SetRenderChannel,
    BUV_OT_FilterObjectsByChannel,
    BUV_OT_RenameChannelPopup,
    BUV_OT_DeleteChannelRow,
    BUV_OT_MoveTickedChannel,
    BUV_OT_CopyPasteUV,
    BUV_OT_CleanChannels,
    BUV_PT_View3DPanel,
    BUV_PT_UVEditorPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.buv_settings = PointerProperty(type=BUV_PG_Settings)


def unregister():
    if hasattr(bpy.types.Scene, "buv_settings"):
        del bpy.types.Scene.buv_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()