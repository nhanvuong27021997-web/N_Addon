bl_info = {
    "name": "World Align Pro & 3-Point Align Suite",
    "author": "Custom Toolmaker",
    "version": (1, 4, 2),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > Align Tab",
    "description": "Suite gộp: Căn thẳng Object/Island theo trục World + Snap khớp 2 Object qua 3 điểm (Best-Fit)",
    "category": "Object",
}

import math
import bpy
import bmesh
import blf
import gpu
from gpu_extras.batch import batch_for_shader
from bpy_extras import view3d_utils
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector, Matrix
from bpy.props import (
    PointerProperty,
    FloatProperty,
    FloatVectorProperty,
    BoolProperty,
    EnumProperty,
    IntProperty,
    StringProperty,
)

# Biến toàn cục quản lý Draw Handler của 3-Point Align trên Viewport
_tpa_draw_handler = None


# =====================================================================
# PHẦN 1: WORLD ALIGN PRO - CORE MATH & HELPERS
# =====================================================================

def get_3d_uniform_shader():
    """Shader 3D tương thích cho cả Blender 3.6 và Blender 4.0/4.5/5.0+"""
    try:
        return gpu.shader.from_builtin('UNIFORM_COLOR')
    except Exception:
        return gpu.shader.from_builtin('3D_UNIFORM_COLOR')


def get_2d_uniform_shader():
    """Shader 2D tương thích cho cả Blender 3.x, 4.x và 5.x"""
    try:
        return gpu.shader.from_builtin('UNIFORM_COLOR')
    except ValueError:
        return gpu.shader.from_builtin('2D_UNIFORM_COLOR')


def build_orthonormal_basis(normal_vec: Vector, tangent_vec: Vector, priority='FACE') -> Matrix:
    """
    Dựng ma trận xoay 3x3 chuẩn trực (Orthonormal Right-Handed Basis)
    từ vector pháp tuyến (Z) và vector cạnh (X).
    """
    if priority == 'FACE':
        z_axis = normal_vec.normalized()
        if z_axis.length < 1e-6:
            z_axis = Vector((0.0, 0.0, 1.0))

        x_axis = tangent_vec - tangent_vec.dot(z_axis) * z_axis
        if x_axis.length < 1e-6:
            x_axis = z_axis.orthogonal().normalized()
        else:
            x_axis.normalize()

        y_axis = z_axis.cross(x_axis).normalized()
        x_axis = y_axis.cross(z_axis).normalized()
    else:
        x_axis = tangent_vec.normalized()
        if x_axis.length < 1e-6:
            x_axis = Vector((1.0, 0.0, 0.0))

        z_axis = normal_vec - normal_vec.dot(x_axis) * x_axis
        if z_axis.length < 1e-6:
            z_axis = x_axis.orthogonal().normalized()
        else:
            z_axis.normalize()

        y_axis = z_axis.cross(x_axis).normalized()
        z_axis = x_axis.cross(y_axis).normalized()

    return Matrix((x_axis, y_axis, z_axis)).transposed()


def get_signed_world_axes():
    return [
        Vector((1.0, 0.0, 0.0)),
        Vector((-1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, -1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
        Vector((0.0, 0.0, -1.0)),
    ]


def axis_enum_to_vector(axis_str: str) -> Vector:
    mapping = {
        'POS_X': Vector((1.0, 0.0, 0.0)),
        'NEG_X': Vector((-1.0, 0.0, 0.0)),
        'POS_Y': Vector((0.0, 1.0, 0.0)),
        'NEG_Y': Vector((0.0, -1.0, 0.0)),
        'POS_Z': Vector((0.0, 0.0, 1.0)),
        'NEG_Z': Vector((0.0, 0.0, -1.0)),
    }
    return mapping.get(axis_str, Vector((0.0, 0.0, 1.0)))


def compute_target_basis(r_elem: Matrix, align_mode: str, priority: str, target_axis_str: str, roll_deg: float) -> Matrix:
    x_elem = r_elem.col[0].to_3d()
    z_elem = r_elem.col[2].to_3d()
    world_axes = get_signed_world_axes()
    roll_rad = math.radians(roll_deg)

    if align_mode == 'NEAREST':
        if priority == 'FACE':
            z_t = max(world_axes, key=lambda a: a.dot(z_elem))
            ortho_axes = [a for a in world_axes if abs(a.dot(z_t)) < 0.1]
            x_t = max(ortho_axes, key=lambda a: a.dot(x_elem))
            if abs(roll_rad) > 1e-4:
                rot_roll = Matrix.Rotation(roll_rad, 3, z_t)
                x_t = (rot_roll @ x_t).normalized()
            y_t = z_t.cross(x_t).normalized()
        else:
            x_t = max(world_axes, key=lambda a: a.dot(x_elem))
            ortho_axes = [a for a in world_axes if abs(a.dot(x_t)) < 0.1]
            z_t = max(ortho_axes, key=lambda a: a.dot(z_elem))
            if abs(roll_rad) > 1e-4:
                rot_roll = Matrix.Rotation(roll_rad, 3, x_t)
                z_t = (rot_roll @ z_t).normalized()
            y_t = z_t.cross(x_t).normalized()
    else:
        target_vec = axis_enum_to_vector(target_axis_str)
        if priority == 'FACE':
            z_t = target_vec
            rot_diff = z_elem.rotation_difference(z_t).to_matrix()
            x_rot = rot_diff @ x_elem
            ortho_axes = [a for a in world_axes if abs(a.dot(z_t)) < 0.1]
            x_t = max(ortho_axes, key=lambda a: a.dot(x_rot))
            if abs(roll_rad) > 1e-4:
                rot_roll = Matrix.Rotation(roll_rad, 3, z_t)
                x_t = (rot_roll @ x_t).normalized()
            y_t = z_t.cross(x_t).normalized()
        else:
            x_t = target_vec
            rot_diff = x_elem.rotation_difference(x_t).to_matrix()
            z_rot = rot_diff @ z_elem
            ortho_axes = [a for a in world_axes if abs(a.dot(x_t)) < 0.1]
            z_t = max(ortho_axes, key=lambda a: a.dot(z_rot))
            if abs(roll_rad) > 1e-4:
                rot_roll = Matrix.Rotation(roll_rad, 3, x_t)
                z_t = (rot_roll @ z_t).normalized()
            y_t = z_t.cross(x_t).normalized()

    return Matrix((x_t, y_t, z_t)).transposed()


def get_object_bbox_center_world(obj: bpy.types.Object) -> Vector:
    """Lấy tâm Bounding Box của toàn bộ Object trong World Space"""
    local_center = sum((Vector(b) for b in obj.bound_box), Vector((0.0, 0.0, 0.0))) / 8.0
    return obj.matrix_world @ local_center


def get_linked_island_verts(seed_verts):
    """Tìm toàn bộ các đỉnh thuộc cùng một khối liên kết (Mesh Island)"""
    visited = set(seed_verts)
    queue = list(seed_verts)
    while queue:
        v = queue.pop()
        for e in v.link_edges:
            other = e.other_vert(v)
            if other not in visited:
                visited.add(other)
                queue.append(other)
    return list(visited)


def get_verts_bbox_center_world(verts, m_world: Matrix) -> Vector:
    """Tính tâm Bounding Box trong World Space của một nhóm đỉnh (Mesh Island)"""
    if not verts:
        return m_world.translation.copy()
    first_w = m_world @ verts[0].co
    min_v = first_w.copy()
    max_v = first_w.copy()
    for v in verts[1:]:
        vw = m_world @ v.co
        min_v.x = min(min_v.x, vw.x)
        min_v.y = min(min_v.y, vw.y)
        min_v.z = min(min_v.z, vw.z)
        max_v.x = max(max_v.x, vw.x)
        max_v.y = max(max_v.y, vw.y)
        max_v.z = max(max_v.z, vw.z)
    return (min_v + max_v) * 0.5


def apply_alignment_object_mode(
    context,
    obj: bpy.types.Object,
    r_elem_world: Matrix,
    r_target_world: Matrix,
    pivot_world: Vector,
):
    """[OBJECT MODE]: Xoay toàn bộ Object và Origin đi theo Object như một khối cứng.

    Hỗ trợ Object có Parent (kể cả cha chưa apply Rotation/Scale, scale không đều):
    tính trong không gian của cha, giữ nguyên Scale riêng của Object, chỉ đổi Location/Rotation.
    Hướng phần tử (pháp tuyến + cạnh) trong World khớp chính xác với hướng đích.
    """
    m_world = obj.matrix_world.copy()
    m_basis = obj.matrix_basis.copy()
    try:
        # Ma trận chuỗi cha (Parent World @ Parent Inverse) = World @ Basis^-1
        m_par = m_world @ m_basis.inverted()
        m_par_inv = m_par.inverted()
        m_world_inv = m_world.inverted()
    except ValueError:
        return

    w3 = m_world.to_3x3()
    p3 = m_par.to_3x3()
    _loc_b, _rot_b, scale_b = m_basis.decompose()
    s_mat = Matrix.Diagonal(scale_b)
    try:
        s_inv = s_mat.inverted()
        p3_inv = p3.inverted()
    except ValueError:
        return

    z_e = r_elem_world.col[2].to_3d()
    x_e = r_elem_world.col[0].to_3d()
    z_t = r_target_world.col[2].to_3d()
    x_t = r_target_world.col[0].to_3d()

    # Pháp tuyến / cạnh của phần tử trong không gian Mesh (Local)
    n_loc = w3.transposed() @ z_e          # pháp tuyến biến đổi theo ma trận nghịch đảo chuyển vị
    e_loc = w3.inverted_safe() @ x_e

    # Khung trước khi xoay (sau Scale riêng) và khung đích trong không gian cha
    a_src = s_inv @ n_loc
    b_src = s_mat @ e_loc
    a_dst = p3.transposed() @ z_t
    b_dst = p3_inv @ x_t

    def _frame(a, b):
        a = a.normalized()
        b = (b - b.dot(a) * a)
        if b.length < 1e-9:
            b = a.orthogonal()
        b.normalize()
        c = a.cross(b)
        return Matrix((b, c, a)).transposed()

    r_new = _frame(a_dst, b_dst) @ _frame(a_src, b_src).transposed()

    # Giữ điểm Pivot đứng yên trong World
    pivot_loc = m_world_inv @ pivot_world
    new_loc = (m_par_inv @ pivot_world) - (r_new @ (s_mat @ pivot_loc))

    obj.matrix_basis = Matrix.LocRotScale(new_loc, r_new.to_quaternion(), scale_b)
    obj.update_tag()

    try:
        context.scene.transform_orientation_slots[0].type = 'LOCAL'
    except Exception:
        pass


def apply_alignment_edit_mode_island(
    obj: bpy.types.Object,
    bm: bmesh.types.BMesh,
    island_verts: list,
    r_elem_world: Matrix,
    r_target_world: Matrix,
    pivot_world: Vector = None,
):
    """[EDIT MODE]: Origin đứng im 100%, chỉ xoay đúng khối (Mesh Island) được chọn."""
    m_world = obj.matrix_world
    m_inv = m_world.inverted_safe()

    if pivot_world is None:
        pivot_world = get_verts_bbox_center_world(island_verts, m_world)

    r_delta_4x4 = (r_target_world @ r_elem_world.inverted()).to_4x4()
    t_pivot = Matrix.Translation(pivot_world)

    m_delta_world = t_pivot @ r_delta_4x4 @ t_pivot.inverted()
    m_local_transform = m_inv @ m_delta_world @ m_world

    bmesh.ops.transform(bm, matrix=m_local_transform, verts=island_verts)
    bm.normal_update()
    bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=False)


def calc_face_world_area(face: bmesh.types.BMFace, m_world: Matrix) -> float:
    verts_w = [m_world @ v.co for v in face.verts]
    if len(verts_w) < 3:
        return 0.0
    area = 0.0
    v0 = verts_w[0]
    for i in range(1, len(verts_w) - 1):
        area += (verts_w[i] - v0).cross(verts_w[i + 1] - v0).length * 0.5
    return area


def extract_element_and_island_from_edit_mesh(obj: bpy.types.Object):
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    m_world = obj.matrix_world
    m_3x3 = m_world.to_3x3()
    normal_mat = m_3x3.inverted_safe().transposed()

    sel_faces = [f for f in bm.faces if f.select]
    sel_edges = [e for e in bm.edges if e.select]
    sel_verts = [v for v in bm.verts if v.select]

    if not sel_verts:
        return bm, None, None, None, None

    island_verts = get_linked_island_verts(sel_verts)
    active_elem = bm.select_history.active

    # 1. Chọn Edge
    if sel_edges and not sel_faces:
        if len(sel_edges) == 1:
            edge = sel_edges[0]
            local_tangent = edge.verts[1].co - edge.verts[0].co

            if edge.link_faces:
                avg_n = Vector((0.0, 0.0, 0.0))
                for f in edge.link_faces:
                    avg_n += f.normal
                normal_world = (normal_mat @ avg_n.normalized()).normalized()
            else:
                normal_world = Vector((0.0, 0.0, 1.0))

            tangent_world = (m_3x3 @ local_tangent).normalized()
            r_elem = build_orthonormal_basis(normal_world, tangent_world, priority='EDGE')
            return bm, island_verts, r_elem, 'EDGE', f"Edge #{edge.index} (Island: {len(island_verts)} verts)"
        else:
            e1 = active_elem if (isinstance(active_elem, bmesh.types.BMEdge) and active_elem in sel_edges) else sel_edges[0]
            e2 = [e for e in sel_edges if e != e1][0]

            v1_world = (m_3x3 @ (e1.verts[1].co - e1.verts[0].co)).normalized()
            v2_world = (m_3x3 @ (e2.verts[1].co - e2.verts[0].co)).normalized()

            normal_world = v1_world.cross(v2_world)
            if normal_world.length < 1e-6:
                if e1.link_faces:
                    normal_world = (normal_mat @ e1.link_faces[0].normal).normalized()
                else:
                    normal_world = Vector((0.0, 0.0, 1.0))
            else:
                normal_world.normalize()

            r_elem = build_orthonormal_basis(normal_world, v1_world, priority='EDGE')
            return bm, island_verts, r_elem, 'EDGE', f"Selected Edges (Island: {len(island_verts)} verts)"

    # 2. Chọn Face (hoặc cả khối)
    if sel_faces:
        if len(sel_faces) == 1:
            face = sel_faces[0]
        elif isinstance(active_elem, bmesh.types.BMFace) and active_elem in sel_faces:
            face = active_elem
        elif bm.faces.active and bm.faces.active in sel_faces:
            face = bm.faces.active
        else:
            face = max(sel_faces, key=lambda f: calc_face_world_area(f, m_world))

        local_normal = face.normal.copy()

        if isinstance(active_elem, bmesh.types.BMEdge) and active_elem in face.edges:
            best_edge = active_elem
        else:
            best_edge = max(
                face.edges,
                key=lambda e: (m_3x3 @ (e.verts[1].co - e.verts[0].co)).length
            )

        local_tangent = best_edge.verts[1].co - best_edge.verts[0].co
        normal_world = (normal_mat @ local_normal).normalized()
        tangent_world = (m_3x3 @ local_tangent).normalized()

        r_elem = build_orthonormal_basis(normal_world, tangent_world, priority='FACE')
        return bm, island_verts, r_elem, 'FACE', f"Face #{face.index} (Island: {len(island_verts)} verts)"

    # 3. Chọn >= 2 Vertices
    if len(sel_verts) >= 2:
        v0, v1 = sel_verts[0], sel_verts[1]
        tangent_world = (m_3x3 @ (v1.co - v0.co)).normalized()
        if len(sel_verts) >= 3:
            v2 = sel_verts[2]
            vec2_world = (m_3x3 @ (v2.co - v0.co)).normalized()
            normal_world = tangent_world.cross(vec2_world).normalized()
        else:
            normal_world = (normal_mat @ ((v0.normal + v1.normal) * 0.5)).normalized()

        r_elem = build_orthonormal_basis(normal_world, tangent_world, priority='EDGE')
        return bm, island_verts, r_elem, 'EDGE', f"Vertices (Island: {len(island_verts)} verts)"

    return bm, None, None, None, None


# =====================================================================
# PHẦN 1B: WORLD ALIGN PRO - OPERATORS
# =====================================================================

class OBJECT_OT_world_align_element(bpy.types.Operator):
    bl_idname = "object.world_align_element"
    bl_label = "Align to World"
    bl_description = (
        "Edit Mode: Rotate ONLY the selected Mesh Island straight to World (Origin & other islands stay still).\n"
        "Object Mode: Align the whole Object and its Origin to World"
    )
    bl_options = {'REGISTER', 'UNDO'}

    align_mode: EnumProperty(
        name="Mode",
        items=[
            ('NEAREST', "Nearest World Axis (Keep Upright)", "Snap to nearest ±X, ±Y, ±Z axes without flipping"),
            ('TARGET', "Target Axis (Force Direction)", "Force selected Face/Edge to point along the specified World axis"),
        ],
        default='NEAREST'
    )
    priority_override: EnumProperty(
        name="Priority",
        items=[
            ('AUTO', "Auto (By Selection)", "Face normal if Face selected, Edge vector if Edge selected"),
            ('FACE', "Face Normal Primary", "Prioritize Face Normal alignment"),
            ('EDGE', "Edge Vector Primary", "Prioritize Edge direction alignment"),
        ],
        default='AUTO'
    )
    target_axis: EnumProperty(
        name="Target Axis",
        items=[
            ('POS_Z', "+Z (Top / Up)", ""),
            ('NEG_Z', "-Z (Bottom / Down)", ""),
            ('POS_X', "+X (Right)", ""),
            ('NEG_X', "-X (Left)", ""),
            ('POS_Y', "+Y (Back)", ""),
            ('NEG_Y', "-Y (Front)", ""),
        ],
        default='POS_Z'
    )
    roll_angle: EnumProperty(
        name="Roll 90°",
        items=[
            ('0', "0°", ""),
            ('90', "90°", ""),
            ('180', "180°", ""),
            ('270', "270° (-90°)", ""),
        ],
        default='0'
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        props = context.scene.world_align_props

        if not self.options.is_repeat:
            self.align_mode = props.align_mode
            self.target_axis = props.target_axis

        if obj.mode == 'EDIT':
            bm, island_verts, r_elem, detected_prio, info = extract_element_and_island_from_edit_mesh(obj)
            if r_elem is None or not island_verts:
                self.report({'WARNING'}, "Hãy chọn ít nhất 1 Face, 1 Edge hoặc 1 Khối trong Edit Mode!")
                return {'CANCELLED'}

            prio = detected_prio if self.priority_override == 'AUTO' else self.priority_override
            if prio != detected_prio:
                x_col = r_elem.col[0].to_3d()
                z_col = r_elem.col[2].to_3d()
                r_elem = build_orthonormal_basis(z_col, x_col, priority=prio)

            r_target = compute_target_basis(
                r_elem=r_elem,
                align_mode=self.align_mode,
                priority=prio,
                target_axis_str=self.target_axis,
                roll_deg=float(self.roll_angle)
            )

            apply_alignment_edit_mode_island(
                obj=obj,
                bm=bm,
                island_verts=island_verts,
                r_elem_world=r_elem,
                r_target_world=r_target,
            )

            self.report({'INFO'}, f"Edit Mode: Snapped Island via {info} (Origin kept still)")
            return {'FINISHED'}

        mesh = obj.data
        if len(mesh.polygons) == 0:
            self.report({'WARNING'}, "Mesh không có Polygon nào!")
            return {'CANCELLED'}

        m_world = obj.matrix_world
        m_3x3 = m_world.to_3x3()
        normal_mat = m_3x3.inverted_safe().transposed()

        best_poly = max(mesh.polygons, key=lambda p: p.area)
        normal_world = (normal_mat @ best_poly.normal).normalized()
        pivot_world = get_object_bbox_center_world(obj)

        best_edge_vec = Vector((1.0, 0.0, 0.0))
        max_len = -1.0
        verts = mesh.vertices
        for v1_idx, v2_idx in best_poly.edge_keys:
            vec = m_3x3 @ (verts[v2_idx].co - verts[v1_idx].co)
            if vec.length > max_len:
                max_len = vec.length
                best_edge_vec = vec.normalized()

        detected_prio = 'FACE'
        r_elem = build_orthonormal_basis(normal_world, best_edge_vec, priority='FACE')
        prio = detected_prio if self.priority_override == 'AUTO' else self.priority_override
        if prio != detected_prio:
            x_col = r_elem.col[0].to_3d()
            z_col = r_elem.col[2].to_3d()
            r_elem = build_orthonormal_basis(z_col, x_col, priority=prio)

        r_target = compute_target_basis(
            r_elem=r_elem,
            align_mode=self.align_mode,
            priority=prio,
            target_axis_str=self.target_axis,
            roll_deg=float(self.roll_angle)
        )

        apply_alignment_object_mode(
            context=context,
            obj=obj,
            r_elem_world=r_elem,
            r_target_world=r_target,
            pivot_world=pivot_world,
        )

        self.report({'INFO'}, f"Object Mode: Aligned Object & Origin via Largest Face #{best_poly.index}")
        return {'FINISHED'}


def point_to_segment_dist_2d(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    ab_len_sq = ab.length_squared
    if ab_len_sq < 1e-6:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab_len_sq))
    proj = a + t * ab
    return (p - proj).length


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


class OBJECT_OT_world_align_modal_pick(bpy.types.Operator):
    bl_idname = "object.world_align_modal_pick"
    bl_label = "Pick Face / Edge to Align (Interactive)"
    bl_description = (
        "Interactive Picker: Hover over any Face or Edge and LMB Click to align.\n"
        "• In Object Mode: Rotates entire Object + Origin.\n"
        "• In Edit Mode: Rotates ONLY the clicked Mesh Island (Origin & other islands stay still)"
    )
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.area.type == 'VIEW_3D'

    def invoke(self, context, event):
        self._region = _view3d_region(context, event)[0]
        if self._region is None:
            self.report({'WARNING'}, "Cần chạy trong cửa sổ 3D Viewport.")
            return {'CANCELLED'}
        self.obj = context.active_object
        self.was_edit = (self.obj.mode == 'EDIT')
        if self.was_edit:
            self.obj.update_from_editmode()
            bpy.ops.object.mode_set(mode='OBJECT')

        props = context.scene.world_align_props
        self.align_mode = props.align_mode
        self.target_axis = props.target_axis
        self.roll_deg = 0.0
        self.force_mode = 'AUTO'

        self.hit_valid = False
        self.hit_poly_idx = -1
        self.face_verts_world = []
        self.edge_verts_world = []
        self.hit_pivot_world = Vector((0, 0, 0))
        self.r_elem_world = Matrix.Identity(3)
        self.current_prio = 'FACE'

        args = (context,)
        self._handle_3d = bpy.types.SpaceView3D.draw_handler_add(
            self.draw_callback_3d, args, 'WINDOW', 'POST_VIEW'
        )
        context.window_manager.modal_handler_add(self)
        context.window.cursor_set('CROSSHAIR')
        self.update_header(context)
        return {'RUNNING_MODAL'}

    def update_header(self, context):
        scope = "Island Only (Origin Still)" if self.was_edit else "Whole Object + Origin"
        txt = (
            f"[{scope}]  [LMB] Align  |  [TAB] Priority: {self.force_mode} ({self.current_prio})  |  "
            f"[A] Mode: {self.align_mode} ({self.target_axis})  |  "
            f"[R / Ctrl+Wheel] Roll: {int(self.roll_deg)}°  |  [RMB/ESC] Cancel"
        )
        context.area.header_text_set(txt)

    def cleanup(self, context):
        if self._handle_3d:
            bpy.types.SpaceView3D.draw_handler_remove(self._handle_3d, 'WINDOW')
            self._handle_3d = None
        context.area.header_text_set(None)
        context.window.cursor_set('DEFAULT')
        context.area.tag_redraw()

    def raycast_hover(self, context, event):
        region, rv3d = _view3d_region(context, event, getattr(self, "_region", None))
        if region is None or not _mouse_in_view(context, region, event):
            # chuột trên Sidebar / Toolbar / ngoài viewport -> không bắt mặt nào
            self.hit_valid = False
            self.hit_poly_idx = -1
            return
        coord = Vector(_mouse_region_co(region, event))

        ray_origin_world = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        ray_dir_world = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)

        m_world = self.obj.matrix_world
        m_inv = m_world.inverted_safe()

        ray_origin_local = m_inv @ ray_origin_world
        ray_dir_local = (m_inv.to_3x3() @ ray_dir_world).normalized()

        success, loc_local, norm_local, poly_idx = self.obj.ray_cast(ray_origin_local, ray_dir_local)
        if not success:
            self.hit_valid = False
            self.hit_poly_idx = -1
            return

        mesh = self.obj.data
        poly = mesh.polygons[poly_idx]
        verts = mesh.vertices

        normal_mat = m_world.to_3x3().inverted_safe().transposed()

        self.hit_poly_idx = poly_idx
        self.face_verts_world = [m_world @ verts[v_idx].co for v_idx in poly.vertices]
        normal_world = (normal_mat @ poly.normal).normalized()

        best_edge_world = (self.face_verts_world[0], self.face_verts_world[1])
        min_px_dist = 1e9

        n_verts = len(self.face_verts_world)
        for i in range(n_verts):
            p1_w = self.face_verts_world[i]
            p2_w = self.face_verts_world[(i + 1) % n_verts]
            p1_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, p1_w)
            p2_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, p2_w)
            if p1_2d is not None and p2_2d is not None:
                dist = point_to_segment_dist_2d(coord, p1_2d, p2_2d)
                if dist < min_px_dist:
                    min_px_dist = dist
                    best_edge_world = (p1_w, p2_w)

        self.edge_verts_world = [best_edge_world[0], best_edge_world[1]]
        tangent_world = (best_edge_world[1] - best_edge_world[0]).normalized()

        if self.force_mode == 'AUTO':
            self.current_prio = 'EDGE' if min_px_dist < 16.0 else 'FACE'
        else:
            self.current_prio = self.force_mode

        if self.current_prio == 'EDGE':
            self.hit_pivot_world = (best_edge_world[0] + best_edge_world[1]) * 0.5
        else:
            self.hit_pivot_world = m_world @ poly.center

        self.r_elem_world = build_orthonormal_basis(
            normal_vec=normal_world,
            tangent_vec=tangent_world,
            priority=self.current_prio
        )
        self.hit_valid = True

    def modal(self, context, event):
        try:
            return self._modal(context, event)
        except Exception:
            import traceback
            traceback.print_exc()
            try:
                if self.was_edit and self.obj.mode != 'EDIT':
                    bpy.ops.object.mode_set(mode='EDIT')
            except Exception:
                pass
            self.cleanup(context)
            self.report({'ERROR'}, "World Align: lỗi, đã hủy (chi tiết trong System Console).")
            return {'CANCELLED'}

    def _modal(self, context, event):
        context.area.tag_redraw()

        if event.type in {'MIDDLEMOUSE'} or (event.alt and event.type in {'LEFTMOUSE', 'RIGHTMOUSE'}):
            return {'PASS_THROUGH'}

        if event.type == 'MOUSEMOVE':
            self.raycast_hover(context, event)
            self.update_header(context)
            return {'RUNNING_MODAL'}

        if event.type == 'TAB' and event.value == 'PRESS':
            cycle = {'AUTO': 'FACE', 'FACE': 'EDGE', 'EDGE': 'AUTO'}
            self.force_mode = cycle[self.force_mode]
            self.raycast_hover(context, event)
            self.update_header(context)
            return {'RUNNING_MODAL'}

        if event.type == 'A' and event.value == 'PRESS':
            self.align_mode = 'TARGET' if self.align_mode == 'NEAREST' else 'NEAREST'
            self.update_header(context)
            return {'RUNNING_MODAL'}

        if (event.type == 'R' and event.value == 'PRESS') or event.type == 'WHEELUPMOUSE':
            if event.type == 'WHEELUPMOUSE' and not event.ctrl:
                return {'PASS_THROUGH'}
            self.roll_deg = (self.roll_deg + 90.0) % 360.0
            self.update_header(context)
            return {'RUNNING_MODAL'}

        if event.type == 'WHEELDOWNMOUSE':
            if not event.ctrl:
                return {'PASS_THROUGH'}
            self.roll_deg = (self.roll_deg - 90.0) % 360.0
            self.update_header(context)
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            if not _mouse_in_view(context, _view3d_region(context, event, getattr(self, "_region", None))[0], event):
                return {'RUNNING_MODAL'}     # click trên Sidebar / Toolbar: bỏ qua, không căn theo mặt nằm dưới
            if self.hit_valid:
                r_target = compute_target_basis(
                    r_elem=self.r_elem_world,
                    align_mode=self.align_mode,
                    priority=self.current_prio,
                    target_axis_str=self.target_axis,
                    roll_deg=self.roll_deg
                )

                if self.was_edit:
                    bpy.ops.object.mode_set(mode='EDIT')
                    bm = bmesh.from_edit_mesh(self.obj.data)
                    bm.faces.ensure_lookup_table()
                    bm.verts.ensure_lookup_table()

                    if 0 <= self.hit_poly_idx < len(bm.faces):
                        hit_face = bm.faces[self.hit_poly_idx]
                        island_verts = get_linked_island_verts(hit_face.verts)

                        apply_alignment_edit_mode_island(
                            obj=self.obj,
                            bm=bm,
                            island_verts=island_verts,
                            r_elem_world=self.r_elem_world,
                            r_target_world=r_target,
                        )
                    self.cleanup(context)
                    self.report({'INFO'}, f"Edit Mode: Snapped picked Island by {self.current_prio} (Origin still)")
                    return {'FINISHED'}
                else:
                    apply_alignment_object_mode(
                        context=context,
                        obj=self.obj,
                        r_elem_world=self.r_elem_world,
                        r_target_world=r_target,
                        pivot_world=self.hit_pivot_world,
                    )
                    self.cleanup(context)
                    self.report({'INFO'}, f"Object Mode: Snapped Object & Origin by {self.current_prio}")
                    return {'FINISHED'}
            else:
                self.report({'WARNING'}, "Hãy di chuột vào bên trong Mesh để chọn Face hoặc Edge!")
                return {'RUNNING_MODAL'}

        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            if self.was_edit:
                bpy.ops.object.mode_set(mode='EDIT')
            self.cleanup(context)
            return {'CANCELLED'}

        return {'RUNNING_MODAL'}

    def draw_callback_3d(self, context):
        if not self.hit_valid:
            return

        shader = get_3d_uniform_shader()
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('ALWAYS')

        if self.current_prio == 'FACE' and len(self.face_verts_world) >= 3:
            tris = []
            v0 = self.face_verts_world[0]
            for i in range(1, len(self.face_verts_world) - 1):
                tris.extend([v0, self.face_verts_world[i], self.face_verts_world[i + 1]])

            batch_face = batch_for_shader(shader, 'TRIS', {"pos": tris})
            shader.bind()
            shader.uniform_float("color", (0.15, 0.65, 1.0, 0.25))
            batch_face.draw(shader)

            loop_verts = self.face_verts_world + [self.face_verts_world[0]]
            batch_loop = batch_for_shader(shader, 'LINE_STRIP', {"pos": loop_verts})
            gpu.state.line_width_set(1.5)
            shader.uniform_float("color", (0.2, 0.75, 1.0, 0.7))
            batch_loop.draw(shader)

        if len(self.edge_verts_world) == 2:
            gpu.state.line_width_set(4.0 if self.current_prio == 'EDGE' else 3.0)
            batch_edge = batch_for_shader(shader, 'LINES', {"pos": self.edge_verts_world})
            shader.bind()
            if self.current_prio == 'EDGE':
                shader.uniform_float("color", (0.0, 1.0, 0.85, 1.0))
            else:
                shader.uniform_float("color", (1.0, 0.85, 0.1, 1.0))
            batch_edge.draw(shader)

        p = self.hit_pivot_world
        axis_len = (self.edge_verts_world[1] - self.edge_verts_world[0]).length * 0.35
        axis_len = max(0.15, min(axis_len, 2.0))

        x_dir = self.r_elem_world.col[0].to_3d() * axis_len
        y_dir = self.r_elem_world.col[1].to_3d() * axis_len
        z_dir = self.r_elem_world.col[2].to_3d() * axis_len

        gpu.state.line_width_set(2.5)
        for vec, col in [
            (x_dir, (1.0, 0.2, 0.2, 1.0)),
            (y_dir, (0.2, 1.0, 0.2, 1.0)),
            (z_dir, (0.2, 0.6, 1.0, 1.0)),
        ]:
            batch_axis = batch_for_shader(shader, 'LINES', {"pos": [p, p + vec]})
            shader.bind()
            shader.uniform_float("color", col)
            batch_axis.draw(shader)

        gpu.state.line_width_set(1.0)
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('NONE')


class OBJECT_OT_world_align_quick_rotate(bpy.types.Operator):
    bl_idname = "object.world_align_quick_rotate"
    bl_label = "Quick World Rotate 90°"
    bl_description = (
        "Object Mode: Rotate Object & Origin around World Axis.\n"
        "Edit Mode: Rotate ONLY the selected Mesh Island around World Axis (Origin stays still)"
    )
    bl_options = {'REGISTER', 'UNDO'}

    axis: EnumProperty(
        items=[('X', "X", ""), ('Y', "Y", ""), ('Z', "Z", "")],
        default='Z'
    )
    angle_deg: FloatProperty(default=90.0)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH'

    def execute(self, context):
        obj = context.active_object
        r_elem = Matrix.Identity(3)
        r_target = Matrix.Rotation(math.radians(self.angle_deg), 3, self.axis)

        if obj.mode == 'EDIT':
            bm = bmesh.from_edit_mesh(obj.data)
            sel_verts = [v for v in bm.verts if v.select]
            if not sel_verts:
                self.report({'WARNING'}, "Hãy chọn khối hoặc mặt/cạnh cần xoay trong Edit Mode!")
                return {'CANCELLED'}

            island_verts = get_linked_island_verts(sel_verts)
            apply_alignment_edit_mode_island(
                obj=obj,
                bm=bm,
                island_verts=island_verts,
                r_elem_world=r_elem,
                r_target_world=r_target,
            )
            return {'FINISHED'}

        pivot_world = get_object_bbox_center_world(obj)
        apply_alignment_object_mode(
            context=context,
            obj=obj,
            r_elem_world=r_elem,
            r_target_world=r_target,
            pivot_world=pivot_world,
        )
        return {'FINISHED'}


# =====================================================================
# PHẦN 2: 3-POINT ALIGN (OBJECT SNAP FIT) - CORE & OVERLAY
# =====================================================================

def tag_redraw_all_viewports(context):
    """Ép tất cả cửa sổ 3D Viewport vẽ lại ngay lập tức"""
    if not context or not context.window_manager:
        return
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def build_orthonormal_frame(p1: Vector, p2: Vector, p3: Vector) -> Matrix:
    """
    Tạo ma trận xoay trực chuẩn 3x3 từ 3 điểm (p1, p2, p3) trong không gian World:
    - Trục X (u): Hướng từ p1 đến p2
    - Trục Z (w): Pháp tuyến mặt phẳng (p1, p2, p3)
    - Trục Y (v): Vuông góc với Z và X nằm trong mặt phẳng (p1, p2, p3)
    """
    v12 = p2 - p1
    v13 = p3 - p1

    if v12.length < 1e-7:
        raise ValueError("Điểm 1 và Điểm 2 trùng nhau! Hãy chọn 3 điểm tách biệt.")

    u = v12.normalized()
    w_raw = u.cross(v13)

    if w_raw.length < 1e-7:
        raise ValueError("3 điểm thẳng hàng! Hãy chọn 3 điểm tạo thành 1 tam giác.")

    w = w_raw.normalized()
    v = w.cross(u).normalized()

    return Matrix((
        (u.x, v.x, w.x),
        (u.y, v.y, w.y),
        (u.z, v.z, w.z),
    ))


def compute_best_fit_rotation(a_pts: list, b_pts: list, rot_a: Matrix, rot_b: Matrix) -> Matrix:
    """
    Thuật toán Kabsch / Procrustes cho 3 điểm:
    Tìm ma trận xoay 3D trực chuẩn tối ưu sao cho khi 2 tam giác A và B lệch góc nhau,
    tổng bình phương khoảng cách giữa (A1->B1, A2->B2, A3->B3) là nhỏ nhất.
    """
    cent_a = (a_pts[0] + a_pts[1] + a_pts[2]) / 3.0
    cent_b = (b_pts[0] + b_pts[1] + b_pts[2]) / 3.0

    u_a = rot_a.col[0].to_3d()
    v_a = rot_a.col[1].to_3d()
    u_b = rot_b.col[0].to_3d()
    v_b = rot_b.col[1].to_3d()

    c_sum = 0.0
    s_sum = 0.0

    for pa, pb in zip(a_pts, b_pts):
        da = pa - cent_a
        db = pb - cent_b

        ax = da.dot(u_a)
        ay = da.dot(v_a)
        bx = db.dot(u_b)
        by = db.dot(v_b)

        c_sum += (ax * bx + ay * by)
        s_sum += (ax * by - ay * bx)

    theta = math.atan2(s_sum, c_sum) if (abs(c_sum) > 1e-10 or abs(s_sum) > 1e-10) else 0.0
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    rot_z_2d = Matrix((
        (cos_t, -sin_t, 0.0),
        (sin_t,  cos_t, 0.0),
        (0.0,    0.0,   1.0),
    ))

    return rot_b @ rot_z_2d @ rot_a.transposed()


def get_ordered_selected_coords(obj) -> list:
    """Lấy danh sách tọa độ Vector (.co.copy()) của các đỉnh đang chọn theo đúng thứ tự"""
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()

    history_verts = []
    seen_indices = set()

    for elem in bm.select_history:
        if isinstance(elem, bmesh.types.BMVert) and elem.is_valid and elem.select:
            if elem.index not in seen_indices:
                history_verts.append(elem)
                seen_indices.add(elem.index)

    all_selected = [v for v in bm.verts if v.is_valid and v.select]
    if len(all_selected) == 3 and len(history_verts) < 3:
        missing_verts = [v for v in all_selected if v.index not in seen_indices]
        ordered_verts = missing_verts + history_verts
    else:
        ordered_verts = history_verts

    return [v.co.copy() for v in ordered_verts]


def set_font_size(font_id: int, size: int):
    try:
        blf.size(font_id, size)
    except TypeError:
        blf.size(font_id, size, 72)


def draw_point_group(region, rv3d, shader, points_data, line_color, dot_color, text_color, y_offset, font_size):
    """Vẽ đường nối, chấm tròn tại đỉnh và nhãn chữ (có bóng đổ) cho 1 nhóm điểm"""
    screen_coords = []

    for label, world_co in points_data:
        co_2d = location_3d_to_region_2d(region, rv3d, world_co)
        if co_2d is not None:
            screen_coords.append((label, co_2d))

    if not screen_coords:
        return

    gpu.state.blend_set('ALPHA')

    if len(screen_coords) >= 2:
        line_pts = [pt[1] for pt in screen_coords]
        if len(screen_coords) == 3:
            line_pts.append(screen_coords[0][1])
        gpu.state.line_width_set(2.0)
        batch_lines = batch_for_shader(shader, 'LINE_STRIP', {"pos": line_pts})
        shader.bind()
        shader.uniform_float("color", line_color)
        batch_lines.draw(shader)

    dot_pts = [pt[1] for pt in screen_coords]
    gpu.state.point_size_set(9.0)
    batch_dots = batch_for_shader(shader, 'POINTS', {"pos": dot_pts})
    shader.bind()
    shader.uniform_float("color", dot_color)
    batch_dots.draw(shader)

    gpu.state.point_size_set(1.0)
    gpu.state.line_width_set(1.0)
    gpu.state.blend_set('NONE')

    font_id = 0
    set_font_size(font_id, font_size)
    blf.enable(font_id, blf.SHADOW)
    blf.shadow(font_id, 3, 0.0, 0.0, 0.0, 0.95)
    blf.shadow_offset(font_id, 1, -1)

    for label, co_2d in screen_coords:
        tx = co_2d.x + 10
        ty = co_2d.y + y_offset
        blf.position(font_id, tx, ty, 0)
        blf.color(font_id, *text_color)
        blf.draw(font_id, label)

    blf.disable(font_id, blf.SHADOW)


def tpa_draw_callback_px():
    context = bpy.context
    if not context or not context.scene or not hasattr(context.scene, "tpa_props"):
        return

    props = context.scene.tpa_props
    if not props.show_overlay:
        return

    region = context.region
    rv3d = context.region_data
    if not region or not rv3d:
        return

    shader = get_2d_uniform_shader()
    font_size = props.label_size

    # Nhóm điểm Object A (Cam/Vàng)
    obj_a = props.source_obj
    if obj_a and obj_a.name in context.view_layer.objects:
        mw_a = obj_a.matrix_world
        pts_a = []
        for idx in (1, 2, 3):
            if getattr(props, f"a{idx}_set"):
                local_co = Vector(getattr(props, f"a{idx}_local"))
                pts_a.append((f"A{idx}", mw_a @ local_co))

        if pts_a:
            draw_point_group(
                region, rv3d, shader, pts_a,
                line_color=(1.0, 0.55, 0.1, 0.65),
                dot_color=(1.0, 0.45, 0.0, 1.0),
                text_color=(1.0, 0.82, 0.2, 1.0),
                y_offset=8,
                font_size=font_size,
            )

    # Nhóm điểm Object B (Xanh Cyan)
    obj_b = props.target_obj
    if obj_b and obj_b.name in context.view_layer.objects:
        mw_b = obj_b.matrix_world
        pts_b = []
        for idx in (1, 2, 3):
            if getattr(props, f"b{idx}_set"):
                local_co = Vector(getattr(props, f"b{idx}_local"))
                pts_b.append((f"B{idx}", mw_b @ local_co))

        if pts_b:
            draw_point_group(
                region, rv3d, shader, pts_b,
                line_color=(0.1, 0.85, 1.0, 0.65),
                dot_color=(0.0, 0.75, 1.0, 1.0),
                text_color=(0.35, 0.95, 1.0, 1.0),
                y_offset=-font_size - 4,
                font_size=font_size,
            )


# =====================================================================
# PHẦN 2B: 3-POINT ALIGN - OPERATORS
# =====================================================================

class TPA_OT_CaptureThreePoints(bpy.types.Operator):
    """Lấy cùng lúc 3 điểm theo thứ tự Shift + Click trong Edit Mode"""
    bl_idname = "tpa.capture_three_points"
    bl_label = "Lấy 3 điểm đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    target_slot: StringProperty(default="A")
    auto_align: BoolProperty(default=False)

    def execute(self, context):
        obj = context.edit_object
        if not obj or obj.type != 'MESH':
            self.report({'WARNING'}, "Hãy vào Edit Mode của một Mesh để chọn 3 đỉnh (Vertex)!")
            return {'CANCELLED'}

        coords = get_ordered_selected_coords(obj)
        if len(coords) != 3:
            self.report(
                {'ERROR'},
                f"Hiện đang nhận diện được {len(coords)} đỉnh. "
                "Hãy chọn đúng 3 đỉnh (click lần lượt 1 -> 2 -> 3 bằng Shift+Click)!"
            )
            return {'CANCELLED'}

        props = context.scene.tpa_props

        if self.target_slot == "A":
            props.source_obj = obj
            props.a1_local = coords[0]
            props.a2_local = coords[1]
            props.a3_local = coords[2]
            props.a1_set = props.a2_set = props.a3_set = True
            tag_redraw_all_viewports(context)
            self.report({'INFO'}, f"Đã lưu 3 điểm (A1, A2, A3) từ '{obj.name}'.")
        else:
            props.target_obj = obj
            props.b1_local = coords[0]
            props.b2_local = coords[1]
            props.b3_local = coords[2]
            props.b1_set = props.b2_set = props.b3_set = True
            tag_redraw_all_viewports(context)
            self.report({'INFO'}, f"Đã lưu 3 điểm (B1, B2, B3) từ '{obj.name}'.")

            if self.auto_align:
                return bpy.ops.tpa.align_objects()

        return {'FINISHED'}


class TPA_OT_CaptureSinglePoint(bpy.types.Operator):
    """Lưu từng điểm riêng lẻ từ 1 Vertex đang chọn trong Edit Mode"""
    bl_idname = "tpa.capture_single_point"
    bl_label = "Gán 1 điểm"
    bl_options = {'REGISTER', 'UNDO'}

    slot_group: StringProperty(default="A")
    point_index: IntProperty(default=1)

    def execute(self, context):
        obj = context.edit_object
        if not obj or obj.type != 'MESH':
            self.report({'WARNING'}, "Hãy vào Edit Mode của Mesh và chọn 1 Vertex!")
            return {'CANCELLED'}

        bm = bmesh.from_edit_mesh(obj.data)
        selected_coords = [v.co.copy() for v in bm.verts if v.is_valid and v.select]

        if len(selected_coords) != 1:
            self.report({'ERROR'}, "Hãy chọn đúng 1 Vertex duy nhất để gán cho điểm này!")
            return {'CANCELLED'}

        v_co = selected_coords[0]
        props = context.scene.tpa_props

        if self.slot_group == "A":
            if props.source_obj and props.source_obj != obj:
                props.a1_set = props.a2_set = props.a3_set = False
            props.source_obj = obj
            setattr(props, f"a{self.point_index}_local", v_co)
            setattr(props, f"a{self.point_index}_set", True)
            tag_redraw_all_viewports(context)
            self.report({'INFO'}, f"Đã gán A{self.point_index} trên '{obj.name}'.")
        else:
            if props.target_obj and props.target_obj != obj:
                props.b1_set = props.b2_set = props.b3_set = False
            props.target_obj = obj
            setattr(props, f"b{self.point_index}_local", v_co)
            setattr(props, f"b{self.point_index}_set", True)
            tag_redraw_all_viewports(context)
            self.report({'INFO'}, f"Đã gán B{self.point_index} trên '{obj.name}'.")

        return {'FINISHED'}


class TPA_OT_AlignObjects(bpy.types.Operator):
    """Thực hiện biến đổi Move, Rotate, Uniform Scale (Best-Fit) để khớp Object A vào Object B"""
    bl_idname = "tpa.align_objects"
    bl_label = "Snap Object A -> Object B"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.tpa_props
        obj_a = props.source_obj
        obj_b = props.target_obj

        if not obj_a or not obj_b:
            self.report({'ERROR'}, "Chưa xác định đủ Object A và Object B!")
            return {'CANCELLED'}

        if obj_a == obj_b:
            self.report({'ERROR'}, "Object A và Object B phải là 2 Object khác nhau!")
            return {'CANCELLED'}

        if not (props.a1_set and props.a2_set and props.a3_set):
            self.report({'ERROR'}, "Chưa lấy đủ 3 điểm A1, A2, A3 trên Object A!")
            return {'CANCELLED'}

        if not (props.b1_set and props.b2_set and props.b3_set):
            self.report({'ERROR'}, "Chưa lấy đủ 3 điểm B1, B2, B3 trên Object B!")
            return {'CANCELLED'}

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        mw_a = obj_a.matrix_world
        mw_b = obj_b.matrix_world

        a1_w = mw_a @ Vector(props.a1_local)
        a2_w = mw_a @ Vector(props.a2_local)
        a3_w = mw_a @ Vector(props.a3_local)
        a_pts = [a1_w, a2_w, a3_w]

        b1_w = mw_b @ Vector(props.b1_local)
        b2_w = mw_b @ Vector(props.b2_local)
        b3_w = mw_b @ Vector(props.b3_local)
        b_pts = [b1_w, b2_w, b3_w]

        try:
            rot_a = build_orthonormal_frame(a1_w, a2_w, a3_w)
            rot_b = build_orthonormal_frame(b1_w, b2_w, b3_w)
        except ValueError as err:
            self.report({'ERROR'}, str(err))
            return {'CANCELLED'}

        if props.align_method == 'BEST_FIT':
            rot_delta = compute_best_fit_rotation(a_pts, b_pts, rot_a, rot_b)
        else:
            rot_delta = rot_b @ rot_a.transposed()

        quat_delta = rot_delta.to_quaternion()

        cent_a = (a1_w + a2_w + a3_w) / 3.0
        cent_b = (b1_w + b2_w + b3_w) / 3.0

        if props.scale_mode == 'BEST_FIT_RMS':
            sq_a = sum((p - cent_a).length_squared for p in a_pts)
            sq_b = sum((p - cent_b).length_squared for p in b_pts)
            s = math.sqrt(sq_b / sq_a) if sq_a > 1e-12 else 1.0
        elif props.scale_mode == 'UNIFORM_AVG':
            perim_a = (a2_w - a1_w).length + (a3_w - a2_w).length + (a1_w - a3_w).length
            perim_b = (b2_w - b1_w).length + (b3_w - b2_w).length + (b1_w - b3_w).length
            s = perim_b / perim_a if perim_a > 1e-7 else 1.0
        elif props.scale_mode == 'UNIFORM_P1P2':
            len_a = (a2_w - a1_w).length
            len_b = (b2_w - b1_w).length
            s = len_b / len_a if len_a > 1e-7 else 1.0
        else:
            s = 1.0

        if props.anchor_mode == 'CENTROID':
            anchor_a = cent_a
            anchor_b = cent_b
        else:
            anchor_a = a1_w
            anchor_b = b1_w

        loc_a, rot_quat_a, scale_vec_a = mw_a.decompose()

        new_loc = s * (rot_delta @ (loc_a - anchor_a)) + anchor_b
        new_rot = quat_delta @ rot_quat_a
        new_scale = scale_vec_a * s

        obj_a.matrix_world = Matrix.LocRotScale(new_loc, new_rot, new_scale)

        mw_a_new = obj_a.matrix_world
        err_1 = ((mw_a_new @ Vector(props.a1_local)) - b1_w).length
        err_2 = ((mw_a_new @ Vector(props.a2_local)) - b2_w).length
        err_3 = ((mw_a_new @ Vector(props.a3_local)) - b3_w).length
        avg_err = (err_1 + err_2 + err_3) / 3.0

        bpy.ops.object.select_all(action='DESELECT')
        obj_a.select_set(True)
        context.view_layer.objects.active = obj_a

        tag_redraw_all_viewports(context)
        self.report({'INFO'}, f"Đã Snap '{obj_a.name}' -> '{obj_b.name}' (Sai số trung bình: {avg_err:.5f})")
        return {'FINISHED'}


class TPA_OT_ClearPoints(bpy.types.Operator):
    """Xóa dữ liệu các điểm đã lưu để chọn lại từ đầu"""
    bl_idname = "tpa.clear_points"
    bl_label = "Xóa dữ liệu điểm"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.tpa_props
        props.source_obj = None
        props.target_obj = None
        props.a1_set = props.a2_set = props.a3_set = False
        props.b1_set = props.b2_set = props.b3_set = False
        tag_redraw_all_viewports(context)
        self.report({'INFO'}, "Đã đặt lại toàn bộ điểm.")
        return {'FINISHED'}


# =====================================================================
# PHẦN 3: PROPERTIES & COLLAPSIBLE UI PANELS (CHUNG TAB "ALIGN")
# =====================================================================

class WorldAlignProperties(bpy.types.PropertyGroup):
    align_mode: EnumProperty(
        name="Align Mode",
        items=[
            ('NEAREST', "Nearest Axis (Keep Upright)", "Snap to nearest World axis (±X, ±Y, ±Z) without flipping object"),
            ('TARGET', "Target Axis (Force Direction)", "Force selected Face/Edge to align with chosen Target Axis"),
        ],
        default='NEAREST'
    )
    target_axis: EnumProperty(
        name="Target",
        items=[
            ('POS_Z', "+Z (Up)", ""),
            ('NEG_Z', "-Z (Down)", ""),
            ('POS_X', "+X (Right)", ""),
            ('NEG_X', "-X (Left)", ""),
            ('POS_Y', "+Y (Back)", ""),
            ('NEG_Y', "-Y (Front)", ""),
        ],
        default='POS_Z'
    )
    ui_show_quick_rot: BoolProperty(
        name="Quick World Step Rotate",
        description="Hiện/Ẩn cụm nút xoay nhanh 90° / 180°",
        default=False
    )


class TPA_Properties(bpy.types.PropertyGroup):
    source_obj: PointerProperty(
        name="Object A (Source)",
        type=bpy.types.Object,
        description="Object cần di chuyển/xoay/scale để khớp vào đích",
    )
    target_obj: PointerProperty(
        name="Object B (Target)",
        type=bpy.types.Object,
        description="Object đích đứng yên làm chuẩn",
    )

    a1_local: FloatVectorProperty(name="A1", size=3, subtype='XYZ')
    a2_local: FloatVectorProperty(name="A2", size=3, subtype='XYZ')
    a3_local: FloatVectorProperty(name="A3", size=3, subtype='XYZ')
    a1_set: BoolProperty(default=False)
    a2_set: BoolProperty(default=False)
    a3_set: BoolProperty(default=False)

    b1_local: FloatVectorProperty(name="B1", size=3, subtype='XYZ')
    b2_local: FloatVectorProperty(name="B2", size=3, subtype='XYZ')
    b3_local: FloatVectorProperty(name="B3", size=3, subtype='XYZ')
    b1_set: BoolProperty(default=False)
    b2_set: BoolProperty(default=False)
    b3_set: BoolProperty(default=False)

    align_method: EnumProperty(
        name="Kiểu Xoay",
        description="Phương pháp tính góc xoay khi 2 tam giác trên A và B lệch nhau",
        items=[
            ('BEST_FIT', "Gần đúng nhất (Best-Fit Kabsch)", "Chia đều sai số góc cho cả 3 điểm để 2 object khớp sát nhau nhất"),
            ('EXACT_P1P2', "Ưu tiên cạnh 1-2 chuẩn 100%", "Khớp cứng hướng cạnh 1->2, dồn toàn bộ độ lệch về điểm 3"),
        ],
        default='BEST_FIT',
    )

    scale_mode: EnumProperty(
        name="Chế độ Scale",
        description="Cách tính tỷ lệ phóng to/thu nhỏ đồng nhất (Uniform) cho Object A",
        items=[
            ('BEST_FIT_RMS', "Gần đúng nhất 3 điểm (RMS)", "Scale đều 3 trục theo tỷ lệ khoảng cách trung bình bình phương từ tâm 3 điểm"),
            ('UNIFORM_AVG', "Theo chu vi tam giác (Uniform)", "Scale đều 3 trục theo tổng độ dài 3 cạnh tam giác A và B"),
            ('UNIFORM_P1P2', "Theo đúng cạnh 1-2 (Uniform)", "Scale đều 3 trục để khoảng cách A1-A2 bằng đúng B1-B2"),
            ('NONE', "Giữ nguyên Scale gốc", "Chỉ Move và Rotate, không thay đổi kích thước Object A"),
        ],
        default='NONE',
    )

    anchor_mode: EnumProperty(
        name="Điểm neo (Anchor)",
        description="Vị trí ưu tiên khớp khi 2 object có độ lệch nhẹ",
        items=[
            ('CENTROID', "Cân bằng tâm 3 điểm (Best-Fit)", "Trọng tâm 3 điểm A trùng trọng tâm 3 điểm B giúp sai số chia đều nhỏ nhất"),
            ('P1', "Khớp chặt tại Điểm 1 (A1 = B1)", "Ép điểm A1 trùng khít 100% vào điểm B1"),
        ],
        default='CENTROID',
    )

    show_overlay: BoolProperty(
        name="Hiện nhãn A1-A3 / B1-B3",
        description="Hiển thị chữ và khung tam giác đánh dấu các điểm trực tiếp trên 3D Viewport",
        default=True,
        update=lambda self, context: tag_redraw_all_viewports(context),
    )

    label_size: IntProperty(
        name="Cỡ chữ",
        description="Kích thước chữ A1-A3 và B1-B3 trên màn hình",
        default=16,
        min=10,
        max=36,
        update=lambda self, context: tag_redraw_all_viewports(context),
    )

    # Các biến đóng/mở rút gọn giao diện (Collapsible UI)
    ui_show_obj_a: BoolProperty(name="1. Object A (Source)", default=True)
    ui_show_obj_b: BoolProperty(name="2. Object B (Target)", default=True)
    ui_show_options: BoolProperty(name="Tùy chọn chế độ khớp", default=False)


class VIEW3D_PT_world_align_pro(bpy.types.Panel):
    bl_label = "World Align Pro (Face / Edge)"
    bl_idname = "VIEW3D_PT_world_align_pro"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Align"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        props = context.scene.world_align_props
        obj = context.active_object

        # 1. Cài đặt hướng Align
        box_cfg = layout.box()
        col_cfg = box_cfg.column(align=True)
        col_cfg.prop(props, "align_mode", text="Mode")
        if props.align_mode == 'TARGET':
            col_cfg.prop(props, "target_axis", text="Target")

        # 2. Nút hành động chính theo Mode
        box_main = layout.box()
        col_main = box_main.column(align=True)
        col_main.scale_y = 1.35

        if obj and obj.mode == 'EDIT':
            col_main.operator(
                "object.world_align_element",
                text="Snap by Selected Element",
                icon='SNAP_FACE'
            )
            sub = box_main.column(align=True)
            sub.operator(
                "object.world_align_modal_pick",
                text="Interactive Pick in Viewport",
                icon='EYEDROPPER'
            )
        else:
            col_main.operator(
                "object.world_align_modal_pick",
                text="Pick Face / Edge (Interactive)",
                icon='EYEDROPPER'
            )
            sub = box_main.column(align=True)
            sub.operator(
                "object.world_align_element",
                text="Auto Align (Largest Face)",
                icon='ORIENTATION_GLOBAL'
            )

        # 3. Cụm nút Xoay nhanh 90° / 180° (Có mũi tên thu gọn)
        box_rot = layout.box()
        row_hdr = box_rot.row(align=True)
        row_hdr.prop(
            props, "ui_show_quick_rot",
            icon='TRIA_DOWN' if props.ui_show_quick_rot else 'TRIA_RIGHT',
            text="Quick World Step Rotate (90°/180°)",
            emboss=False
        )
        if props.ui_show_quick_rot:
            col_rot = box_rot.column(align=True)
            for ax in ('X', 'Y', 'Z'):
                row = col_rot.row(align=True)
                row.label(text=f"Axis {ax}:")
                op1 = row.operator("object.world_align_quick_rotate", text="-90°")
                op1.axis = ax
                op1.angle_deg = -90.0

                op2 = row.operator("object.world_align_quick_rotate", text="+90°")
                op2.axis = ax
                op2.angle_deg = 90.0

                op3 = row.operator("object.world_align_quick_rotate", text="180°")
                op3.axis = ax
                op3.angle_deg = 180.0


class VIEW3D_PT_three_point_align(bpy.types.Panel):
    bl_label = "3-Point Align (Snap Fit A -> B)"
    bl_idname = "VIEW3D_PT_three_point_align"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Align"
    bl_order = 1
    bl_options = {'DEFAULT_CLOSED'}  # Mặc định thu gọn để đỡ rối mắt

    def draw(self, context):
        layout = self.layout
        props = context.scene.tpa_props

        # --- PHẦN 0: HIỂN THỊ OVERLAY TRÊN VIEWPORT ---
        box_vis = layout.box()
        row_vis = box_vis.row(align=True)
        row_vis.prop(
            props, "show_overlay",
            text="Hiện nhãn Viewport",
            toggle=True,
            icon='HIDE_OFF' if props.show_overlay else 'HIDE_ON'
        )
        if props.show_overlay:
            row_vis.prop(props, "label_size", text="Cỡ chữ")

        # --- PHẦN 1: OBJECT A (SOURCE) - Có mũi tên thu gọn ---
        box_a = layout.box()
        row_hdr_a = box_a.row(align=True)
        row_hdr_a.prop(
            props, "ui_show_obj_a",
            icon='TRIA_DOWN' if props.ui_show_obj_a else 'TRIA_RIGHT',
            text="1. Object A (Cam - Di chuyển)",
            emboss=False
        )
        if props.ui_show_obj_a:
            box_a.prop(props, "source_obj", text="")

            op_a = box_a.operator("tpa.capture_three_points", text="Lấy 3 điểm A (Shift+Click)", icon='VERTEXSEL')
            op_a.target_slot = "A"
            op_a.auto_align = False

            row_a_pts = box_a.row(align=True)
            for idx in (1, 2, 3):
                is_set = getattr(props, f"a{idx}_set")
                icon_name = 'CHECKMARK' if is_set else 'RADIOBUT_OFF'
                op = row_a_pts.operator("tpa.capture_single_point", text=f"A{idx}", icon=icon_name)
                op.slot_group = "A"
                op.point_index = idx

        # --- PHẦN 2: OBJECT B (TARGET) - Có mũi tên thu gọn ---
        box_b = layout.box()
        row_hdr_b = box_b.row(align=True)
        row_hdr_b.prop(
            props, "ui_show_obj_b",
            icon='TRIA_DOWN' if props.ui_show_obj_b else 'TRIA_RIGHT',
            text="2. Object B (Xanh - Đích cố định)",
            emboss=False
        )
        if props.ui_show_obj_b:
            box_b.prop(props, "target_obj", text="")

            op_b = box_b.operator("tpa.capture_three_points", text="Lấy 3 điểm B & Snap Ngay!", icon='SNAP_ON')
            op_b.target_slot = "B"
            op_b.auto_align = True

            row_b_pts = box_b.row(align=True)
            for idx in (1, 2, 3):
                is_set = getattr(props, f"b{idx}_set")
                icon_name = 'CHECKMARK' if is_set else 'RADIOBUT_OFF'
                op = row_b_pts.operator("tpa.capture_single_point", text=f"B{idx}", icon=icon_name)
                op.slot_group = "B"
                op.point_index = idx

        # --- PHẦN 3: TÙY CHỌN BEST-FIT (Có mũi tên thu gọn) ---
        box_opt = layout.box()
        row_hdr_opt = box_opt.row(align=True)
        row_hdr_opt.prop(
            props, "ui_show_options",
            icon='TRIA_DOWN' if props.ui_show_options else 'TRIA_RIGHT',
            text="Tùy chọn chế độ khớp (Xoay / Scale / Neo)",
            emboss=False
        )
        if props.ui_show_options:
            col_opt = box_opt.column(align=True)
            col_opt.prop(props, "align_method", text="Xoay")
            col_opt.prop(props, "scale_mode", text="Scale")
            col_opt.prop(props, "anchor_mode", text="Neo")

        # --- NÚT THỰC HIỆN SNAP & RESET ---
        col_act = layout.column(align=True)
        col_act.scale_y = 1.35
        col_act.operator("tpa.align_objects", text="Thực hiện Snap (A -> B)", icon='PIVOT_ACTIVE')

        row_reset = layout.row(align=True)
        row_reset.operator("tpa.clear_points", text="Reset lại các điểm", icon='TRASH')


def menu_func_apply(self, context):
    self.layout.separator()
    self.layout.operator("object.world_align_element", icon='SNAP_FACE')
    self.layout.operator("object.world_align_modal_pick", icon='EYEDROPPER')


classes = (
    WorldAlignProperties,
    TPA_Properties,
    OBJECT_OT_world_align_element,
    OBJECT_OT_world_align_modal_pick,
    OBJECT_OT_world_align_quick_rotate,
    TPA_OT_CaptureThreePoints,
    TPA_OT_CaptureSinglePoint,
    TPA_OT_AlignObjects,
    TPA_OT_ClearPoints,
    VIEW3D_PT_world_align_pro,
    VIEW3D_PT_three_point_align,
)


def register():
    global _tpa_draw_handler

    # Dọn dẹp các class cũ từ phiên bản rời (nếu đang bật trong RAM)
    legacy_cls_names = ["TPA_PT_MainPanel"]
    for name in legacy_cls_names:
        cls_obj = getattr(bpy.types, name, None)
        if cls_obj:
            try:
                bpy.utils.unregister_class(cls_obj)
            except Exception:
                pass

    for cls in classes:
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
        bpy.utils.register_class(cls)

    bpy.types.Scene.world_align_props = PointerProperty(type=WorldAlignProperties)
    bpy.types.Scene.tpa_props = PointerProperty(type=TPA_Properties)

    try:
        bpy.types.VIEW3D_MT_object_apply.remove(menu_func_apply)
    except Exception:
        pass
    bpy.types.VIEW3D_MT_object_apply.append(menu_func_apply)

    if _tpa_draw_handler is None:
        _tpa_draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            tpa_draw_callback_px, (), 'WINDOW', 'POST_PIXEL'
        )


def unregister():
    global _tpa_draw_handler
    if _tpa_draw_handler is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_tpa_draw_handler, 'WINDOW')
        except Exception:
            pass
        _tpa_draw_handler = None

    try:
        bpy.types.VIEW3D_MT_object_apply.remove(menu_func_apply)
    except Exception:
        pass

    if hasattr(bpy.types.Scene, "world_align_props"):
        del bpy.types.Scene.world_align_props
    if hasattr(bpy.types.Scene, "tpa_props"):
        del bpy.types.Scene.tpa_props

    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


if __name__ == "__main__":
    register()