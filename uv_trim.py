bl_info = {
    "name": "UV Trim Fit (No Distortion)",
    "author": "Gemini",
    "version": (1, 3, 0),
    "blender": (3, 0, 0),
    "location": "UV Editor > Sidebar (N-Panel) > Trim Fit",
    "description": "Quản lý danh sách mẫu Trim, tự xoay, Scale và khớp vị trí UV Island không làm biến dạng",
    "category": "UV",
}

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.geometry import box_fit_2d
from collections import defaultdict, deque


# ==========================================
# HÀM HỖ TRỢ XỬ LÝ UV & BMesh
# ==========================================

def is_uv_loop_selected(bm, face, loop, luv, ts, poly_layer, vert_layer, edge_layer):
    """Kiểm tra UV loop có đang được chọn hay không trên mọi phiên bản Blender và chế độ chọn."""
    if ts.use_uv_select_sync:
        if ts.mesh_select_mode[2]:  # Face select mode
            return face.select
        elif ts.mesh_select_mode[1]:  # Edge select mode
            return loop.edge.select
        else:  # Vertex select mode
            return loop.vert.select
    else:
        if not face.select:
            return False

        # 1. Blender 4.3+ / 5.0+
        if hasattr(face, "uv_select") and face.uv_select:
            return True
        if hasattr(loop, "uv_select_vert") and loop.uv_select_vert:
            return True
        if hasattr(loop, "uv_select_edge") and loop.uv_select_edge:
            return True

        # 2. Blender 3.2 - 4.x CustomData boolean layers
        if poly_layer is not None and face[poly_layer]:
            return True
        if vert_layer is not None and loop[vert_layer]:
            return True
        if edge_layer is not None and loop[edge_layer]:
            return True

        # 3. Blender 2.8 - 3.x
        if hasattr(luv, "select") and luv.select:
            return True
        if hasattr(luv, "select_edge") and luv.select_edge:
            return True

        return False


def get_selected_uv_islands(context, auto_select_island=True, separate_islands=True):
    """Tìm các UV Islands đang được chọn."""
    ts = context.tool_settings
    objects = context.objects_in_mode_unique_data
    results = []
    combined_entries = []

    for obj in objects:
        if obj.type != 'MESH':
            continue
        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        uv_layer = bm.loops.layers.uv.verify()

        poly_layer = bm.faces.layers.bool.get(".select_poly")
        vert_layer = bm.loops.layers.bool.get(".select_vert")
        edge_layer = bm.loops.layers.bool.get(".select_edge")

        visible_faces = [
            f for f in bm.faces
            if not f.hide and (ts.use_uv_select_sync or f.select)
        ]
        if not visible_faces:
            continue

        if auto_select_island:
            vert_uv_to_faces = defaultdict(list)
            for f in visible_faces:
                for loop in f.loops:
                    luv = loop[uv_layer]
                    key = (loop.vert.index, round(luv.uv.x, 5), round(luv.uv.y, 5))
                    vert_uv_to_faces[key].append(f)

            visited_faces = set()
            full_face_islands = []
            partial_islands = []

            for f in visible_faces:
                if f in visited_faces:
                    continue

                island_faces = []
                queue = deque([f])
                visited_faces.add(f)

                while queue:
                    curr_f = queue.popleft()
                    island_faces.append(curr_f)
                    for loop in curr_f.loops:
                        luv = loop[uv_layer]
                        key = (loop.vert.index, round(luv.uv.x, 5), round(luv.uv.y, 5))
                        for nb_f in vert_uv_to_faces[key]:
                            if nb_f not in visited_faces:
                                visited_faces.add(nb_f)
                                queue.append(nb_f)

                has_full_face_sel = False
                has_any_loop_sel = False
                island_luvs = []

                for isl_f in island_faces:
                    face_loops_sel = []
                    for loop in isl_f.loops:
                        luv = loop[uv_layer]
                        island_luvs.append(luv)
                        sel = is_uv_loop_selected(
                            bm, isl_f, loop, luv, ts, poly_layer, vert_layer, edge_layer
                        )
                        face_loops_sel.append(sel)
                        if sel:
                            has_any_loop_sel = True
                    if all(face_loops_sel):
                        has_full_face_sel = True

                if has_full_face_sel:
                    full_face_islands.append(island_luvs)
                elif has_any_loop_sel:
                    partial_islands.append(island_luvs)

            chosen_islands = full_face_islands if full_face_islands else partial_islands

            for island_luvs in chosen_islands:
                if separate_islands:
                    results.append((me, bm, island_luvs))
                else:
                    combined_entries.append((me, bm, island_luvs))

        else:
            selected_pairs = []
            for f in visible_faces:
                for loop in f.loops:
                    luv = loop[uv_layer]
                    if is_uv_loop_selected(
                        bm, f, loop, luv, ts, poly_layer, vert_layer, edge_layer
                    ):
                        selected_pairs.append((loop, luv))

            if not selected_pairs:
                continue

            if not separate_islands:
                combined_entries.append((me, bm, [luv for _, luv in selected_pairs]))
            else:
                n = len(selected_pairs)
                visited = [False] * n
                face_map = defaultdict(list)
                vert_uv_map = defaultdict(list)

                for idx, (loop, luv) in enumerate(selected_pairs):
                    face_map[loop.face].append(idx)
                    key = (loop.vert.index, round(luv.uv.x, 5), round(luv.uv.y, 5))
                    vert_uv_map[key].append(idx)

                for i in range(n):
                    if visited[i]:
                        continue
                    island_luvs = []
                    queue = deque([i])
                    visited[i] = True

                    while queue:
                        curr = queue.popleft()
                        loop, luv = selected_pairs[curr]
                        island_luvs.append(luv)
                        for nb in face_map[loop.face]:
                            if not visited[nb]:
                                visited[nb] = True
                                queue.append(nb)
                        key = (loop.vert.index, round(luv.uv.x, 5), round(luv.uv.y, 5))
                        for nb in vert_uv_map[key]:
                            if not visited[nb]:
                                visited[nb] = True
                                queue.append(nb)

                    results.append((me, bm, island_luvs))

    if not separate_islands and combined_entries:
        all_luvs = []
        meshes_bms = []
        for me, bm, luvs in combined_entries:
            all_luvs.extend(luvs)
            meshes_bms.append((me, bm))
        return [(meshes_bms, None, all_luvs)]

    return results


def calc_bounds(luvs):
    """Tính toán Bounding Box của một tập hợp UV."""
    xs = [luv.uv.x for luv in luvs]
    ys = [luv.uv.y for luv in luvs]
    return min(xs), max(xs), min(ys), max(ys)


def get_island_principal_angle(luvs):
    """Tính góc hướng chính (cạnh dài nhất của Minimum Bounding Box) của miếng UV."""
    pts = [Vector((luv.uv.x, luv.uv.y)) for luv in luvs]
    if len(pts) < 2:
        return 0.0

    theta = box_fit_2d(pts)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    xs = [p.x * cos_t - p.y * sin_t for p in pts]
    ys = [p.x * sin_t + p.y * cos_t for p in pts]

    w = max(xs) - min(xs)
    h = max(ys) - min(ys)

    if w >= h:
        angle = -theta
    else:
        angle = (math.pi * 0.5) - theta

    angle = math.fmod(angle, math.pi)
    if angle > math.pi * 0.5:
        angle -= math.pi
    elif angle <= -math.pi * 0.5:
        angle += math.pi

    return angle


def rotate_uvs(luvs, cx, cy, angle_rad):
    """Xoay danh sách UV quanh tâm (cx, cy) một góc angle_rad."""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    for luv in luvs:
        dx = luv.uv.x - cx
        dy = luv.uv.y - cy
        luv.uv.x = cx + (dx * cos_a - dy * sin_a)
        luv.uv.y = cy + (dx * sin_a + dy * cos_a)


def update_meshes_and_redraw(context):
    """Cập nhật BMesh và làm mới giao diện UV Editor ngay lập tức."""
    for obj in context.objects_in_mode_unique_data:
        if obj.type == 'MESH':
            bmesh.update_edit_mesh(obj.data)
    if context.screen:
        for area in context.screen.areas:
            if area.type == 'IMAGE_EDITOR':
                area.tag_redraw()


# ==========================================
# OPERATORS QUẢN LÝ DANH SÁCH MẪU TRIM
# ==========================================

class UV_OT_add_trim_preset(bpy.types.Operator):
    """Lưu UV Island đang chọn vào danh sách Mẫu Trim mới"""
    bl_idname = "uv.add_trim_preset"
    bl_label = "Thêm Mẫu Trim Mới"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        props = context.scene.uv_trim_fit_props
        islands = get_selected_uv_islands(
            context,
            auto_select_island=props.auto_select_island,
            separate_islands=False,
        )

        if not islands:
            self.report({'WARNING'}, "Hãy chọn ít nhất 1 UV mẫu trong UV Editor trước!")
            return {'CANCELLED'}

        _, _, luvs = islands[0]
        min_x, max_x, min_y, max_y = calc_bounds(luvs)

        if (max_x - min_x) < 1e-6 and (max_y - min_y) < 1e-6:
            self.report({'WARNING'}, "UV mẫu có diện tích bằng 0, hãy chọn cả mảng UV!")
            return {'CANCELLED'}

        angle = get_island_principal_angle(luvs)

        # Tạo mẫu mới trong danh sách
        item = props.presets.add()
        custom_name = props.new_preset_name.strip()
        if custom_name:
            item.name = custom_name
        else:
            item.name = f"Trim {len(props.presets):02d}"

        item.bounds = (min_x, max_x, min_y, max_y)
        item.angle = angle

        # Chọn mẫu vừa tạo làm mẫu đang kích hoạt
        props.active_preset_index = len(props.presets) - 1
        # Tăng số thứ tự gợi ý cho lần lưu tiếp theo
        props.new_preset_name = f"Trim {len(props.presets) + 1:02d}"

        update_meshes_and_redraw(context)
        self.report({'INFO'}, f"Đã lưu mẫu '{item.name}' (X={max_x - min_x:.3f}, Y={max_y - min_y:.3f})")
        return {'FINISHED'}


class UV_OT_overwrite_trim_preset(bpy.types.Operator):
    """Cập nhật (ghi đè) kích thước và vị trí của UV đang chọn vào Mẫu Trim hiện tại trong bảng"""
    bl_idname = "uv.overwrite_trim_preset"
    bl_label = "Cập Nhật Mẫu Đang Chọn"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        if context.mode != 'EDIT_MESH':
            return False
        props = context.scene.uv_trim_fit_props
        return 0 <= props.active_preset_index < len(props.presets)

    def execute(self, context):
        props = context.scene.uv_trim_fit_props
        islands = get_selected_uv_islands(
            context,
            auto_select_island=props.auto_select_island,
            separate_islands=False,
        )

        if not islands:
            self.report({'WARNING'}, "Hãy chọn UV trong UV Editor để cập nhật lại mẫu!")
            return {'CANCELLED'}

        _, _, luvs = islands[0]
        min_x, max_x, min_y, max_y = calc_bounds(luvs)

        if (max_x - min_x) < 1e-6 and (max_y - min_y) < 1e-6:
            self.report({'WARNING'}, "UV mẫu có diện tích bằng 0!")
            return {'CANCELLED'}

        item = props.presets[props.active_preset_index]
        item.bounds = (min_x, max_x, min_y, max_y)
        item.angle = get_island_principal_angle(luvs)

        update_meshes_and_redraw(context)
        self.report({'INFO'}, f"Đã cập nhật lại mẫu '{item.name}'!")
        return {'FINISHED'}


class UV_OT_remove_trim_preset(bpy.types.Operator):
    """Xóa Mẫu Trim đang chọn khỏi danh sách"""
    bl_idname = "uv.remove_trim_preset"
    bl_label = "Xóa Mẫu Trim"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        props = context.scene.uv_trim_fit_props
        return 0 <= props.active_preset_index < len(props.presets)

    def execute(self, context):
        props = context.scene.uv_trim_fit_props
        idx = props.active_preset_index
        removed_name = props.presets[idx].name
        props.presets.remove(idx)

        if props.active_preset_index >= len(props.presets):
            props.active_preset_index = max(0, len(props.presets) - 1)

        self.report({'INFO'}, f"Đã xóa mẫu '{removed_name}'")
        return {'FINISHED'}


class UV_OT_move_trim_preset(bpy.types.Operator):
    """Di chuyển thứ tự Mẫu Trim lên hoặc xuống trong bảng"""
    bl_idname = "uv.move_trim_preset"
    bl_label = "Sắp xếp Mẫu Trim"
    bl_options = {'REGISTER', 'UNDO'}

    direction: bpy.props.EnumProperty(
        items=[
            ('UP', "Lên", "Di chuyển mẫu lên trên"),
            ('DOWN', "Xuống", "Di chuyển mẫu xuống dưới"),
        ]
    )

    @classmethod
    def poll(cls, context):
        props = context.scene.uv_trim_fit_props
        return len(props.presets) > 1 and (0 <= props.active_preset_index < len(props.presets))

    def execute(self, context):
        props = context.scene.uv_trim_fit_props
        idx = props.active_preset_index
        new_idx = idx - 1 if self.direction == 'UP' else idx + 1

        if 0 <= new_idx < len(props.presets):
            props.presets.move(idx, new_idx)
            props.active_preset_index = new_idx

        return {'FINISHED'}


# ==========================================
# OPERATOR FIT UV VÀO MẪU ĐANG CHỌN
# ==========================================

class UV_OT_fit_to_trim_reference(bpy.types.Operator):
    """Scale đồng đều (không biến dạng) và khớp vị trí vào Mẫu Trim đang chọn trong bảng"""
    bl_idname = "uv.fit_to_trim_reference"
    bl_label = "Fit UV vào Mẫu"
    bl_options = {'REGISTER', 'UNDO'}

    fit_axis: bpy.props.EnumProperty(
        name="Trục Fit",
        items=[
            ('Y', "Trục Y (Khớp Chiều Cao)", "Scale theo chiều cao Y của mẫu, giữ nguyên tỷ lệ"),
            ('X', "Trục X (Khớp Chiều Rộng)", "Scale theo chiều rộng X của mẫu, giữ nguyên tỷ lệ"),
        ],
        default='Y',
    )

    @classmethod
    def poll(cls, context):
        if context.mode != 'EDIT_MESH':
            return False
        props = context.scene.uv_trim_fit_props
        return 0 <= props.active_preset_index < len(props.presets)

    def execute(self, context):
        props = context.scene.uv_trim_fit_props
        active_preset = props.presets[props.active_preset_index]

        islands = get_selected_uv_islands(
            context,
            auto_select_island=props.auto_select_island,
            separate_islands=props.individual_islands,
        )

        if not islands:
            self.report({'WARNING'}, "Không tìm thấy UV đang chọn! Hãy chọn miếng UV cần Fit trước.")
            return {'CANCELLED'}

        ref_min_x, ref_max_x, ref_min_y, ref_max_y = active_preset.bounds
        ref_w = ref_max_x - ref_min_x
        ref_h = ref_max_y - ref_min_y
        ref_cx = (ref_min_x + ref_max_x) * 0.5
        ref_cy = (ref_min_y + ref_max_y) * 0.5
        ref_angle = active_preset.angle

        fitted_count = 0

        for _, _, luvs in islands:
            min_x, max_x, min_y, max_y = calc_bounds(luvs)
            w = max_x - min_x
            h = max_y - min_y
            cx = (min_x + max_x) * 0.5
            cy = (min_y + max_y) * 0.5

            # 1. Xoay vuông góc 90 độ cùng hướng mẫu
            if props.auto_orient_ortho:
                ref_is_horizontal = ref_w >= ref_h
                target_is_horizontal = w >= h
                if ref_is_horizontal != target_is_horizontal:
                    rotate_uvs(luvs, cx, cy, math.pi * 0.5)
                    min_x, max_x, min_y, max_y = calc_bounds(luvs)
                    w = max_x - min_x
                    h = max_y - min_y
                    cx = (min_x + max_x) * 0.5
                    cy = (min_y + max_y) * 0.5

            # 2. Xoay tự do theo đúng góc nghiêng của UV mẫu
            elif props.auto_orient_free:
                target_angle = get_island_principal_angle(luvs)
                delta_angle = ref_angle - target_angle

                while delta_angle > math.pi * 0.5:
                    delta_angle -= math.pi
                while delta_angle <= -math.pi * 0.5:
                    delta_angle += math.pi

                if abs(delta_angle) > 1e-5:
                    rotate_uvs(luvs, cx, cy, delta_angle)
                    min_x, max_x, min_y, max_y = calc_bounds(luvs)
                    w = max_x - min_x
                    h = max_y - min_y
                    cx = (min_x + max_x) * 0.5
                    cy = (min_y + max_y) * 0.5

            # Tính hệ số Scale dựa trên trục được chọn
            if self.fit_axis == 'Y':
                if h < 1e-6:
                    continue
                scale = ref_h / h
            else:
                if w < 1e-6:
                    continue
                scale = ref_w / w

            # Scale đồng đều cả X và Y quanh tâm để KHÔNG làm biến dạng UV
            for luv in luvs:
                luv.uv.x = cx + (luv.uv.x - cx) * scale
                luv.uv.y = cy + (luv.uv.y - cy) * scale

            # Tính lại Bounding Box sau khi Scale
            min_x, max_x, min_y, max_y = calc_bounds(luvs)
            cx = (min_x + max_x) * 0.5
            cy = (min_y + max_y) * 0.5

            # Dịch chuyển vào đúng vị trí của Mẫu Trim đang chọn
            if self.fit_axis == 'Y':
                offset_y = ref_cy - cy
                if props.other_axis_align == 'CENTER':
                    offset_x = ref_cx - cx
                elif props.other_axis_align == 'MIN':
                    offset_x = ref_min_x - min_x
                elif props.other_axis_align == 'MAX':
                    offset_x = ref_max_x - max_x
                else:  # KEEP
                    offset_x = 0.0
            else:
                offset_x = ref_cx - cx
                if props.other_axis_align == 'CENTER':
                    offset_y = ref_cy - cy
                elif props.other_axis_align == 'MIN':
                    offset_y = ref_min_y - min_y
                elif props.other_axis_align == 'MAX':
                    offset_y = ref_max_y - max_y
                else:  # KEEP
                    offset_y = 0.0

            for luv in luvs:
                luv.uv.x += offset_x
                luv.uv.y += offset_y

            fitted_count += 1

        update_meshes_and_redraw(context)
        self.report(
            {'INFO'},
            f"Đã Fit {fitted_count} UV Island vào mẫu '{active_preset.name}' (Trục {self.fit_axis})!"
        )
        return {'FINISHED'}


# ==========================================
# PROPERTIES & GIAO DIỆN DANH SÁCH (UILIST + PANEL)
# ==========================================

def update_orient_ortho(self, context):
    if self.auto_orient_ortho and self.auto_orient_free:
        self.auto_orient_free = False


def update_orient_free(self, context):
    if self.auto_orient_free and self.auto_orient_ortho:
        self.auto_orient_ortho = False


class UVTrimPresetItem(bpy.types.PropertyGroup):
    """Lưu thông tin của từng Mẫu Trim trong danh sách"""
    name: bpy.props.StringProperty(
        name="Tên Mẫu Trim",
        description="Click đúp để đổi tên mẫu Trim",
        default="Trim",
    )
    bounds: bpy.props.FloatVectorProperty(
        name="Bounds",
        size=4,
        default=(0.0, 1.0, 0.0, 1.0),
    )
    angle: bpy.props.FloatProperty(
        name="Angle",
        default=0.0,
    )


class UVTrimFitProperties(bpy.types.PropertyGroup):
    presets: bpy.props.CollectionProperty(
        type=UVTrimPresetItem,
        name="Danh sách Mẫu Trim",
    )
    active_preset_index: bpy.props.IntProperty(
        name="Mẫu đang chọn",
        default=0,
    )
    new_preset_name: bpy.props.StringProperty(
        name="Tên mẫu mới",
        description="Nhập tên cho mẫu Trim trước khi bấm Lưu",
        default="Trim 01",
    )
    auto_select_island: bpy.props.BoolProperty(
        name="Tự chọn cả Island (Select Linked)",
        description="Chỉ cần chọn 1 điểm/mặt bất kỳ trên miếng UV, tool sẽ tự mở rộng ra cả UV Island",
        default=True,
    )
    individual_islands: bpy.props.BoolProperty(
        name="Fit từng Island riêng lẻ",
        description="Nếu chọn nhiều UV Island cùng lúc, mỗi miếng sẽ tự scale riêng theo mẫu thay vì gộp chung",
        default=True,
    )
    auto_orient_ortho: bpy.props.BoolProperty(
        name="Tự xoay cùng hướng mẫu (Chỉ vuông góc)",
        description="Chỉ xoay đúng 90 độ nếu miếng UV đang nằm ngược chiều (ngang/dọc) so với miếng UV mẫu",
        default=True,
        update=update_orient_ortho,
    )
    auto_orient_free: bpy.props.BoolProperty(
        name="Tự xoay theo UV mẫu (Mọi góc độ)",
        description="Tự động tính góc nghiêng của miếng UV và xoay nắn thẳng cho khớp hoàn toàn theo hướng của UV mẫu",
        default=False,
        update=update_orient_free,
    )
    other_axis_align: bpy.props.EnumProperty(
        name="Vị trí trục còn lại",
        description="Cách đặt vị trí của trục không bị khóa kích thước",
        items=[
            ('CENTER', "Căn Giữa (Center)", "Đưa tâm của miếng UV vào giữa UV mẫu"),
            ('MIN', "Mép Trái / Dưới (Min)", "Dóng thẳng hàng với mép Trái (trục X) hoặc Dưới (trục Y) của mẫu"),
            ('MAX', "Mép Phải / Trên (Max)", "Dóng thẳng hàng với mép Phải (trục X) hoặc Trên (trục Y) của mẫu"),
            ('KEEP', "Giữ Nguyên (Keep)", "Chỉ kéo miếng UV khớp vào dải Trim, giữ nguyên vị trí trên trục còn lại"),
        ],
        default='CENTER',
    )


class UV_UL_trim_preset_list(bpy.types.UIList):
    """Bảng danh sách các Mẫu Trim (Click đúp vào tên để sửa trực tiếp)"""
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            # Cho phép click đúp vào dòng chữ để đổi tên trực tiếp
            row.prop(item, "name", text="", emboss=False, icon='UV_ISLANDSEL')

            w = item.bounds[1] - item.bounds[0]
            h = item.bounds[3] - item.bounds[2]
            orient_tag = "Ngang" if w >= h else "Dọc"

            sub = row.row(align=True)
            sub.alignment = 'RIGHT'
            sub.enabled = False
            sub.label(text=f"[{orient_tag}] {w:.2f}x{h:.2f}")
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text=item.name)


class UV_PT_trim_fit_panel(bpy.types.Panel):
    """Bảng điều khiển nằm trong UV Editor > N-Panel > Trim Fit"""
    bl_label = "UV Trim Fit (Không Méo)"
    bl_idname = "UV_PT_trim_fit_panel"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Trim Fit"

    def draw(self, context):
        layout = self.layout
        props = context.scene.uv_trim_fit_props

        # ==========================================
        # PHẦN 1: BẢNG QUẢN LÝ MẪU TRIM
        # ==========================================
        box = layout.box()
        box.label(text="Bước 1: Quản lý Danh sách Mẫu Trim", icon='PRESET')

        # Hàng nhập tên & nút thêm nhanh
        add_row = box.row(align=True)
        add_row.prop(props, "new_preset_name", text="")
        add_row.operator("uv.add_trim_preset", text="Lưu Mẫu Mới", icon='ADD')

        # Bảng UIList và cụm nút thao tác bên phải
        list_row = box.row()
        list_row.template_list(
            "UV_UL_trim_preset_list",
            "",
            props,
            "presets",
            props,
            "active_preset_index",
            rows=4,
        )

        col_btns = list_row.column(align=True)
        col_btns.operator("uv.add_trim_preset", text="", icon='ADD')
        col_btns.operator("uv.remove_trim_preset", text="", icon='REMOVE')
        col_btns.separator()
        col_btns.operator("uv.overwrite_trim_preset", text="", icon='FILE_REFRESH')
        col_btns.separator()
        op_up = col_btns.operator("uv.move_trim_preset", text="", icon='TRIA_UP')
        op_up.direction = 'UP'
        op_down = col_btns.operator("uv.move_trim_preset", text="", icon='TRIA_DOWN')
        op_down.direction = 'DOWN'

        # Hiển thị chi tiết & ô sửa tên của Mẫu đang chọn
        if 0 <= props.active_preset_index < len(props.presets):
            active_item = props.presets[props.active_preset_index]
            w = active_item.bounds[1] - active_item.bounds[0]
            h = active_item.bounds[3] - active_item.bounds[2]
            deg = math.degrees(active_item.angle)

            edit_row = box.row(align=True)
            edit_row.prop(active_item, "name", text="Đổi tên")
            edit_row.operator("uv.overwrite_trim_preset", text="Ghi đè UV", icon='EYEDROPPER')

            box.label(
                text=f"Đang dùng: '{active_item.name}' (X={w:.3f} | Y={h:.3f} | {deg:.1f}°)",
                icon='CHECKMARK',
            )
        else:
            box.label(text="Chưa có mẫu nào. Chọn UV rồi bấm 'Lưu Mẫu Mới'", icon='INFO')

        layout.separator()

        # ==========================================
        # PHẦN 2: TUỲ CHỈNH & FIT UV
        # ==========================================
        box2 = layout.box()
        box2.label(text="Bước 2: Chọn UV cần Fit vào Mẫu", icon='UV_SYNC_SELECT')
        box2.prop(props, "other_axis_align", text="Trục phụ")
        box2.prop(props, "auto_select_island")
        box2.prop(props, "individual_islands")

        box2.separator()
        box2.label(text="Chế độ xoay tự động:", icon='DRIVER_ROTATIONAL_DIFFERENCE')
        box2.prop(props, "auto_orient_ortho")
        box2.prop(props, "auto_orient_free")

        col = box2.column(align=True)
        col.scale_y = 1.4
        op_y = col.operator("uv.fit_to_trim_reference", text="Fit theo Trục Y (Khớp Cao)", icon='SORT_ASC')
        op_y.fit_axis = 'Y'

        op_x = col.operator("uv.fit_to_trim_reference", text="Fit theo Trục X (Khớp Rộng)", icon='FORWARD')
        op_x.fit_axis = 'X'


# ==========================================
# ĐĂNG KÝ ADD-ON
# ==========================================

classes = (
    UVTrimPresetItem,
    UVTrimFitProperties,
    UV_UL_trim_preset_list,
    UV_OT_add_trim_preset,
    UV_OT_overwrite_trim_preset,
    UV_OT_remove_trim_preset,
    UV_OT_move_trim_preset,
    UV_OT_fit_to_trim_reference,
    UV_PT_trim_fit_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.uv_trim_fit_props = bpy.props.PointerProperty(type=UVTrimFitProperties)


def unregister():
    if hasattr(bpy.types.Scene, "uv_trim_fit_props"):
        del bpy.types.Scene.uv_trim_fit_props
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


if __name__ == "__main__":
    try:
        unregister()
    except Exception:
        pass
    register()