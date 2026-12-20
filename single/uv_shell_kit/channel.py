"""Quản lý kênh UV hàng loạt trên nhiều object (gộp từ addon UV Channel Switcher)."""

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy.types import Operator, PropertyGroup

from .core import Keyed


# =====================================================================
# HELPER FUNCTIONS (HÀM XỬ LÝ DỮ LIỆU)
# =====================================================================

def get_selected_meshes(context):
    """Các mesh (không trùng) của object đang chọn và object đang sửa."""
    obs = {ob.data: None for ob in (*context.selected_objects, *getattr(context, "objects_in_mode", ())) if ob.type == 'MESH' and ob.data}
    return list(obs)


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
    # ghi qua attributes: trên 4.5 ghi thẳng uv_layers[].uv làm Ctrl+Z không trả lại được
    uv_layer.id_data.attributes[uv_layer.name].data.foreach_set("vector", coords)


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

class UVSK_PG_channel(PropertyGroup):
    view_mode: EnumProperty(
        name="Chế độ hiển thị",
        items=[
            ('NAME', "Theo tên", "Hiển thị danh sách gộp theo tên kênh UV"),
            ('SLOT', "Theo vị trí", "Hiển thị cố định 8 khe cắm UV (Slot 1 đến 8)"),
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

class _Meshes:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return bool(get_selected_meshes(context))


class UVSK_OT_channel_tick(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_tick"
    bl_label = "Chọn kênh UV này"
    bl_description = "Stick chọn kênh này để làm việc (UV Edit) đồng loạt trên các Object đang chọn"

    channel_name: StringProperty()
    slot_index: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)

    def execute(self, context):
        s = context.scene.uvsk_channel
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


class UVSK_OT_channel_sync(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_sync"
    bl_label = "Tạo bù kênh UV cho các Object bị thiếu"
    bl_description = "Tự động tạo kênh UV này cho những Object chưa có (Hỗ trợ Copy hoặc Move UV từ kênh đang Active sang)"

    channel_name: StringProperty()
    slot_index: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)
    sync_all_missing: BoolProperty(default=False)

    def execute(self, context):
        s = context.scene.uvsk_channel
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


class UVSK_OT_channel_transfer(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_transfer"
    bl_label = "Chuyển UV từ Active sang Kênh này"
    bl_description = "Copy hoặc Move (Chuyển hẳn) dữ liệu UV từ kênh đang Active sang kênh này trên tất cả Object (Tự động tạo kênh nếu Object chưa có)"

    target_channel: StringProperty()
    target_slot: IntProperty(default=-1)
    use_slot: BoolProperty(default=False)

    def execute(self, context):
        s = context.scene.uvsk_channel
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


class UVSK_OT_channel_new(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_new"
    bl_label = "Tạo / Move sang Kênh UV mới"
    bl_description = "Tạo kênh UV mới (hoặc đồng bộ những Object chưa có kênh này) và lấy UV từ kênh đang Active chuyển qua"

    def execute(self, context):
        s = context.scene.uvsk_channel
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


class UVSK_OT_channel_render(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_render"
    bl_label = "Đặt làm kênh Render"
    bl_description = "Đặt kênh UV này làm Active Render trên toàn bộ Object đang chọn"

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


class UVSK_OT_channel_filter(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_filter"
    bl_label = "Chỉ chọn các Object có kênh này"
    bl_description = "Làm sáng (giữ chọn) các Object có kênh này trên Viewport và làm tối (bỏ chọn) các Object không có"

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


class UVSK_OT_channel_rename(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_rename"
    bl_label = "Đổi tên Kênh UV đồng loạt"
    bl_description = "Đổi tên kênh UV này trên tất cả các Object đang chọn"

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


class UVSK_OT_channel_delete(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_delete"
    bl_label = "Xóa kênh UV này"
    bl_description = "Xóa kênh UV này khỏi tất cả các Object đang chọn"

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


class UVSK_OT_channel_move(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_move"
    bl_label = "Đổi chỗ (Swap) thứ tự kênh đang Tick"
    bl_description = "Di chuyển kênh UV đang Tick lên hoặc xuống (Swap vị trí Slot)"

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


class UVSK_OT_channel_copy(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_copy"
    bl_label = "Copy / Paste / Duplicate UV"
    bl_description = "Sao chép hoặc nhân bản kênh UV đang được Tick chọn"

    action: EnumProperty(
        items=[
            ('DUPLICATE', "Duplicate", "Nhân bản kênh đang Tick ra 1 kênh mới"),
            ('COPY_SOURCE', "Mark Copy", "Đánh dấu kênh đang Tick làm nguồn để Copy"),
            ('PASTE_TARGET', "Paste Overwrite", "Dán đè UV từ kênh nguồn vào kênh đang Tick hiện tại"),
        ]
    )

    def execute(self, context):
        s = context.scene.uvsk_channel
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


class UVSK_OT_channel_clean(_Meshes, Operator):
    bl_idname = "uv.uvsk_channel_clean"
    bl_label = "Dọn dẹp kênh UV (Clean)"
    bl_description = "Xóa nhanh các kênh UV thừa theo điều kiện"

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


class UVSK_OT_channel_go(_Meshes, Keyed, Operator):
    bl_idname = "uv.uvsk_channel_go"
    bl_label = "Chuyển kênh UV"
    bl_description = "Chuyển mọi object đang chọn sang kênh UV này, không cần thoát Edit Mode. Nút sáng = kênh đang dùng"

    index: IntProperty(name="Kênh", default=-1, min=-1, max=7, options={'HIDDEN'})
    step: IntProperty(default=1, options={'HIDDEN'})

    def execute(self, context):
        meshes = [m for m in get_selected_meshes(context) if m.uv_layers]
        most = max((len(m.uv_layers) for m in meshes), default=0)
        if not most:
            self.report({'WARNING'}, "Object đang chọn chưa có kênh UV nào")
            return {'CANCELLED'}
        ob = context.active_object
        first = ob.data if ob and ob.type == 'MESH' and ob.data in meshes else meshes[0]
        go = self.index if self.index >= 0 else (first.uv_layers.active_index + self.step) % most
        done = [m for m in meshes if go < len(m.uv_layers)]
        for m in done:
            m.uv_layers.active_index = go
            if context.scene.uvsk_channel.sync_render_on_tick:
                m.uv_layers[go].active_render = True
            m.update_tag()
        for area in context.screen.areas if context.screen else ():
            if area.type in {'IMAGE_EDITOR', 'VIEW_3D'}:
                area.tag_redraw()
        if not done:
            self.report({'WARNING'}, f"Không object nào có kênh {go + 1}")
            return {'CANCELLED'}
        left = len(meshes) - len(done)
        name = (first if first in done else done[0]).uv_layers[go].name
        self.report({'WARNING'} if left else {'INFO'}, f"Kênh {go + 1}: {name}" + (f" ({left} object không có kênh này)" if left else ""))
        return {'FINISHED'}


# =====================================================================
# GIAO DIỆN
# =====================================================================
def draw_switch(row, context):
    """Dãy nút 1 2 3... ở đầu bảng: nút sáng là kênh đang dùng, đỏ = các object đang ở kênh khác nhau."""
    meshes = [m for m in get_selected_meshes(context) if m.uv_layers]
    if not meshes:
        row.label(text="Chưa có kênh UV")
        return
    used = {m.uv_layers.active_index for m in meshes}
    sub = row.row(align=True)
    for i in range(max(len(m.uv_layers) for m in meshes)):
        one = sub.row(align=True)
        one.alert = len(used) > 1 and i in used
        one.operator("uv.uvsk_channel_go", text=str(i + 1), depress=i in used).index = i
    names = {m.uv_layers.active.name for m in meshes if m.uv_layers.active}
    if len(used) > 1:
        row.label(text="Lệch kênh", icon='ERROR')
    else:
        row.label(text=names.pop() if len(names) == 1 else "(nhiều tên)")


# 2 lệnh đặt tên tham số khác các lệnh còn lại
_ARGS = {("transfer", "channel_name"): "target_channel", ("transfer", "slot_index"): "target_slot", ("rename", "channel_name"): "old_name"}


def _rows(s, meshes):
    """[(tên lệnh dùng để gọi, nhãn, số mesh có, số mesh đang dùng, số mesh đang render)]"""
    if s.view_mode == 'NAME':
        return [({"channel_name": k}, k, v["count"], v["active_count"], v["render_count"]) for k, v in collect_uv_channels_by_name(meshes).items()]
    out = []
    for i in range(min(max((len(m.uv_layers) for m in meshes), default=0) + 1, 8)):
        have = [m for m in meshes if i < len(m.uv_layers)]
        names = {m.uv_layers[i].name for m in have}
        label = f"{i + 1}: " + (names.pop() if len(names) == 1 else "(nhiều tên)" if names else "(trống)")
        out.append(({"slot_index": i, "use_slot": True}, label, len(have), sum(m.uv_layers.active_index == i for m in have),
                    sum(m.uv_layers[i].active_render for m in have)))
    return out


def draw(layout, context):
    s = context.scene.uvsk_channel
    meshes = get_selected_meshes(context)
    if not meshes:
        layout.label(text="Chọn ít nhất 1 object mesh", icon='INFO')
        return
    total = len(meshes)
    col = layout.column(align=True)
    col.row(align=True).prop(s, "view_mode", expand=True)

    def call(row, name, icon, args, text="", **more):
        op = row.operator("uv.uvsk_channel_" + name, text=text, icon=icon, **more)
        for k, v in args.items():
            setattr(op, _ARGS.get((name, k), k), v)
        return op
    missing = False
    for args, label, have, active, render in _rows(s, meshes):
        missing |= 0 < have < total
        row = col.row(align=True)
        sub = row.row(align=True)
        sub.active = have == total
        call(sub, "tick", 'RADIOBUT_ON' if active and active == have else 'RADIOBUT_OFF', args, f"{label} ({have}/{total})",
             depress=bool(active) and active == have)
        if have < total:
            call(row, "sync", 'ADD', args)
        call(row, "transfer", 'PASTEDOWN', args)
        if have:
            call(row, "render", 'RESTRICT_RENDER_OFF' if render == have else 'RESTRICT_RENDER_ON', args, depress=render == have)
            if have < total:
                call(row, "filter", 'RESTRICT_SELECT_OFF', args)
            call(row, "rename", 'GREASEPENCIL', args)
            call(row, "delete", 'TRASH', args)
    if not any(m.uv_layers for m in meshes) and s.view_mode == 'NAME':
        op = col.operator("uv.uvsk_channel_sync", text="Tạo kênh UVMap", icon='ADD')
        op.channel_name = "UVMap"
    if missing and s.view_mode == 'NAME':
        col.operator("uv.uvsk_channel_sync", text="Tạo bù mọi kênh bị thiếu", icon='FILE_REFRESH').sync_all_missing = True

    col = layout.column(align=True)
    row = col.row(align=True)
    row.prop(s, "new_custom_channel_name", text="")
    row.operator("uv.uvsk_channel_new", text="Tạo", icon='ADD')
    col.prop(s, "create_source_mode", text="")

    col = layout.column(align=True)
    row = col.row(align=True)
    row.operator("uv.uvsk_channel_move", text="", icon='TRIA_UP').direction = 'UP'
    row.operator("uv.uvsk_channel_move", text="", icon='TRIA_DOWN').direction = 'DOWN'
    row.operator("uv.uvsk_channel_copy", text="Nhân bản", icon='DUPLICATE').action = 'DUPLICATE'
    row = col.row(align=True)
    row.operator("uv.uvsk_channel_copy", text="Copy").action = 'COPY_SOURCE'
    sub = row.row(align=True)
    sub.enabled = bool(s.clipboard_uv_name) or s.clipboard_slot_idx >= 0
    sub.operator("uv.uvsk_channel_copy", text="Dán").action = 'PASTE_TARGET'
    col.operator_menu_enum("uv.uvsk_channel_clean", "mode", text="Dọn kênh thừa / chuẩn hóa tên")

    col = layout.column(align=True)
    col.label(text="Khi bấm kênh mà có object thiếu")
    col.prop(s, "tick_behavior", text="")
    col.prop(s, "sync_render_on_tick", text="Đổi luôn kênh Render")


classes = (UVSK_PG_channel, UVSK_OT_channel_go, UVSK_OT_channel_tick, UVSK_OT_channel_sync, UVSK_OT_channel_transfer, UVSK_OT_channel_new,
           UVSK_OT_channel_render, UVSK_OT_channel_filter, UVSK_OT_channel_rename, UVSK_OT_channel_delete, UVSK_OT_channel_move,
           UVSK_OT_channel_copy, UVSK_OT_channel_clean)
