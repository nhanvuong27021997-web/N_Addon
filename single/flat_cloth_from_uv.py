bl_info = {
    "name": "UV Flatten 3D (Trải Vải Từ UV & Trả Về 3D)",
    "author": "Gemini Collaborator",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > UV Flatten 3D",
    "description": "Trải phẳng mesh từ UV ra 3D để cắt/chỉnh sửa lưới và trả về đúng nếp gấp ban đầu",
    "category": "Mesh",
}

import bpy
import bmesh
from mathutils import Vector, kdtree
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform


class UV3D_Properties(bpy.types.PropertyGroup):
    auto_update_uv: bpy.props.BoolProperty(
        name="Tự cập nhật UV cho lưới mới",
        description="Tự động tính toán UV cho các đỉnh/cạnh mới cắt dựa trên vị trí 2D",
        default=True
    )
    merge_seams: bpy.props.BoolProperty(
        name="Hàn lại đường may (Merge Seams)",
        description="Tự động gộp các đỉnh ở ranh giới đường may (UV seams) khi trả về 3D",
        default=True
    )
    merge_threshold: bpy.props.FloatProperty(
        name="Khoảng cách hàn",
        description="Khoảng cách tối đa để gộp các đỉnh đường may",
        default=0.0001,
        min=0.000001,
        max=0.01,
        precision=6
    )
    keep_shapekey: bpy.props.BoolProperty(
        name="Tạo Shape Key sau khi trả về",
        description="Giữ lại 1 Shape Key (UV_Flat) để kéo qua lại giữa 3D và 2D (sẽ tắt Merge Seams để không rách UV)",
        default=False
    )


class UV3D_OT_flatten(bpy.types.Operator):
    """Trải phẳng Mesh ra mặt phẳng XY dựa trên UV Map hiện tại"""
    bl_idname = "mesh.uv3d_flatten"
    bl_label = "1. Trải Phẳng Từ UV (Flatten)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and not obj.get("uv3d_is_flat", False)

    def execute(self, context):
        obj = context.active_object
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        mesh = obj.data
        if not mesh.uv_layers.active:
            self.report({'ERROR'}, "Mesh chưa có UV Map!")
            return {'CANCELLED'}

        # Nếu mesh có sẵn Shape Keys, báo lỗi nhẹ hoặc nhắc người dùng
        if mesh.shape_keys:
            self.report({'ERROR'}, "Hãy xóa hoặc Apply các Shape Key cũ trước khi trải phẳng để cắt lưới không bị lỗi!")
            return {'CANCELLED'}

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.normal_update()

        # 1. Lưu lại Normal mượt ban đầu trước khi tách cạnh UV Seam
        kd = kdtree.KDTree(len(bm.verts))
        orig_normals = []
        for i, v in enumerate(bm.verts):
            kd.insert(v.co, i)
            orig_normals.append(v.normal.copy())
        kd.balance()

        # 2. Tìm tất cả cạnh là đường cắt UV (kể cả khi chưa đánh dấu Mark Seam)
        uv_layer = bm.loops.layers.uv.active
        seam_edges = []
        for e in bm.edges:
            if e.seam or len(e.link_loops) > 2:
                seam_edges.append(e)
            elif len(e.link_loops) == 2:
                l1, l2 = e.link_loops[0], e.link_loops[1]
                for v in e.verts:
                    uv1 = l1[uv_layer].uv if l1.vert == v else l1.link_loop_next[uv_layer].uv
                    uv2 = l2[uv_layer].uv if l2.vert == v else l2.link_loop_next[uv_layer].uv
                    if (uv1 - uv2).length > 1e-5:
                        seam_edges.append(e)
                        break

        if seam_edges:
            bmesh.ops.split_edges(bm, edges=seam_edges)

        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        uv_layer = bm.loops.layers.uv.active

        # 3. Tính tỷ lệ kích thước thực tế giữa 3D và UV để miếng vải trải ra đúng kích cỡ
        total_3d_len = 0.0
        total_uv_len = 0.0
        uv_min = Vector((1e9, 1e9))
        uv_max = Vector((-1e9, -1e9))

        for f in bm.faces:
            for l in f.loops:
                uv_a = l[uv_layer].uv
                uv_b = l.link_loop_next[uv_layer].uv
                uv_min.x = min(uv_min.x, uv_a.x)
                uv_min.y = min(uv_min.y, uv_a.y)
                uv_max.x = max(uv_max.x, uv_a.x)
                uv_max.y = max(uv_max.y, uv_a.y)
                total_uv_len += (uv_a - uv_b).length
                total_3d_len += (l.vert.co - l.link_loop_next.vert.co).length

        if total_uv_len <= 1e-8:
            bm.free()
            self.report({'ERROR'}, "UV Map có diện tích bằng 0, không thể trải phẳng!")
            return {'CANCELLED'}

        scale = total_3d_len / total_uv_len
        uv_center = (uv_min + uv_max) * 0.5

        # 4. Lưu tọa độ 3D, Normal gốc và tọa độ 2D
        coords_2d = []
        coords_3d = []
        coords_no = []

        for v in bm.verts:
            co_3d = v.co.copy()
            _, idx, _ = kd.find(co_3d)
            no_3d = orig_normals[idx]

            if v.link_loops:
                uv = v.link_loops[0][uv_layer].uv
                co_2d = Vector(((uv.x - uv_center.x) * scale, (uv.y - uv_center.y) * scale, 0.0))
            else:
                co_2d = Vector((co_3d.x, co_3d.y, 0.0))

            coords_2d.append(co_2d)
            coords_3d.append(co_3d)
            coords_no.append(co_3d + no_3d)
            v.co = co_2d

        # 5. Tạo Mesh tham chiếu ngầm (đã Triangulate) để lưu ma trận biến đổi
        bm_ref = bm.copy()
        bmesh.ops.triangulate(bm_ref, faces=bm_ref.faces)

        ref_mesh = bpy.data.meshes.new(f"{obj.name}_UV3D_RefData")
        bm_ref.to_mesh(ref_mesh)
        bm_ref.free()

        ref_obj = bpy.data.objects.new(f"_{obj.name}_UV3D_Ref", ref_mesh)
        context.collection.objects.link(ref_obj)
        ref_obj.matrix_world = obj.matrix_world.copy()

        # Lưu tọa độ 3D và Normal vào Shape Key của vật thể tham chiếu
        sk_basis = ref_obj.shape_key_add(name="Basis")
        sk_orig3d = ref_obj.shape_key_add(name="Orig3D")
        sk_origno = ref_obj.shape_key_add(name="OrigNo")

        for i in range(len(coords_3d)):
            sk_orig3d.data[i].co = coords_3d[i]
            sk_origno.data[i].co = coords_no[i]

        ref_obj.hide_set(True)
        ref_obj.hide_render = True

        # 6. Cập nhật Mesh đang chọn thành dạng phẳng (không vướng Shape Key)
        bm.normal_update()
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()

        # Lưu thông tin vào Custom Properties
        obj["uv3d_is_flat"] = True
        obj["uv3d_ref_name"] = ref_obj.name
        obj["uv3d_scale"] = float(scale)
        obj["uv3d_cx"] = float(uv_center.x)
        obj["uv3d_cy"] = float(uv_center.y)

        self.report({'INFO'}, "Đã trải phẳng! Hãy vào Edit Mode cắt/chỉnh sửa lưới thoải mái.")
        return {'FINISHED'}


class UV3D_OT_restore(bpy.types.Operator):
    """Đưa miếng vải đã chỉnh sửa về lại hình dáng nếp gấp 3D ban đầu"""
    bl_idname = "mesh.uv3d_restore"
    bl_label = "2. Trả Về Nếp Gấp 3D (Restore)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and obj.get("uv3d_is_flat", False)

    def execute(self, context):
        obj = context.active_object
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        props = context.scene.uv3d_props
        ref_name = obj.get("uv3d_ref_name", "")
        ref_obj = bpy.data.objects.get(ref_name)

        if not ref_obj or not ref_obj.data.shape_keys:
            self.report({'ERROR'}, "Không tìm thấy dữ liệu tham chiếu 3D gốc!")
            return {'CANCELLED'}

        scale = obj.get("uv3d_scale", 1.0)
        uv_cx = obj.get("uv3d_cx", 0.5)
        uv_cy = obj.get("uv3d_cy", 0.5)

        # 1. Lấy dữ liệu tam giác từ vật thể tham chiếu
        ref_mesh = ref_obj.data
        verts_2d = [v.co.copy() for v in ref_mesh.vertices]
        verts_3d = [kv.co.copy() for kv in ref_mesh.shape_keys.key_blocks["Orig3D"].data]
        verts_no = [kv.co.copy() for kv in ref_mesh.shape_keys.key_blocks["OrigNo"].data]
        tris = [list(p.vertices) for p in ref_mesh.polygons]

        bvh = BVHTree.FromPolygons(verts_2d, tris)

        # 2. Xử lý mesh đã được người dùng cắt/chỉnh sửa
        mesh = obj.data
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        uv_layer = bm.loops.layers.uv.active
        if not uv_layer:
            uv_layer = bm.loops.layers.uv.new("UVMap")

        # Tự động cập nhật UV cho mọi đỉnh mới cắt từ vị trí 2D
        if props.auto_update_uv:
            for f in bm.faces:
                for l in f.loops:
                    u = (l.vert.co.x / scale) + uv_cx
                    v = (l.vert.co.y / scale) + uv_cy
                    l[uv_layer].uv = (u, v)

        # 3. Nội suy Barycentric đưa từng đỉnh về không gian nếp gấp 3D
        flat_positions = []
        for v in bm.verts:
            flat_positions.append(v.co.copy())
            p_flat = Vector((v.co.x, v.co.y, 0.0))
            z_offset = v.co.z

            loc, norm, f_idx, dist = bvh.find_nearest(p_flat)
            if f_idx is not None:
                i0, i1, i2 = tris[f_idx]
                a2, b2, c2 = verts_2d[i0], verts_2d[i1], verts_2d[i2]
                a3, b3, c3 = verts_3d[i0], verts_3d[i1], verts_3d[i2]

                pos_3d = barycentric_transform(p_flat, a2, b2, c2, a3, b3, c3)

                # Nếu người dùng có tạo độ dày (Z != 0), đẩy theo hướng Normal 3D tại điểm đó
                if abs(z_offset) > 1e-6:
                    an, bn, cn = verts_no[i0], verts_no[i1], verts_no[i2]
                    pos_no = barycentric_transform(p_flat, a2, b2, c2, an, bn, cn)
                    n_dir = (pos_no - pos_3d).normalized()
                    pos_3d += n_dir * z_offset

                v.co = pos_3d

        # 4. Hàn lại các đỉnh ở ranh giới đường may (nếu bật và không tạo Shape Key)
        if props.merge_seams and not props.keep_shapekey:
            boundary_verts = [v for v in bm.verts if v.is_boundary]
            if boundary_verts:
                bmesh.ops.remove_doubles(bm, verts=boundary_verts, dist=props.merge_threshold)

        bm.normal_update()
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()

        # 5. Nếu người dùng muốn giữ Shape Key để kéo qua lại
        if props.keep_shapekey:
            if not mesh.shape_keys:
                obj.shape_key_add(name="Basis")
            sk_flat = obj.shape_key_add(name="UV_Flat")
            for i, co in enumerate(flat_positions):
                if i < len(sk_flat.data):
                    sk_flat.data[i].co = co

        # 6. Dọn dẹp dữ liệu tham chiếu
        bpy.data.objects.remove(ref_obj, do_unlink=True)
        bpy.data.meshes.remove(ref_mesh, do_unlink=True)

        for key in ["uv3d_is_flat", "uv3d_ref_name", "uv3d_scale", "uv3d_cx", "uv3d_cy"]:
            if key in obj:
                del obj[key]

        self.report({'INFO'}, "Đã trả miếng vải về trạng thái nếp gấp 3D!")
        return {'FINISHED'}


class UV3D_OT_cancel(bpy.types.Operator):
    """Hủy bỏ chỉnh sửa và khôi phục lại mesh 3D ban đầu"""
    bl_idname = "mesh.uv3d_cancel"
    bl_label = "Hủy & Khôi Phục Gốc"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and obj.get("uv3d_is_flat", False)

    def execute(self, context):
        obj = context.active_object
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        # Phục hồi bằng cách gọi Restore trên lưới tham chiếu hoặc chạy Restore nhanh
        bpy.ops.mesh.uv3d_restore()
        self.report({'WARNING'}, "Đã quay về trạng thái 3D.")
        return {'FINISHED'}


class UV3D_PT_panel(bpy.types.Panel):
    bl_label = "UV Flatten 3D (Trải Vải)"
    bl_idname = "UV3D_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'UV Flatten 3D'

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        props = context.scene.uv3d_props

        if not obj or obj.type != 'MESH':
            layout.label(text="Hãy chọn một Mesh (Miếng vải)", icon='INFO')
            return

        is_flat = obj.get("uv3d_is_flat", False)

        box = layout.box()
        if not is_flat:
            box.label(text="Trạng thái: Đang ở 3D", icon='MESH_GRID')
            col = box.column(align=True)
            col.scale_y = 1.5
            col.operator("mesh.uv3d_flatten", icon='UV_DATA')
        else:
            box.label(text="Trạng thái: Đang trải phẳng 2D", icon='MOD_OPACITY')
            box.label(text="Có thể dùng Knife, Loop Cut, Boolean...", icon='EDITMODE_HLT')

            col = layout.column(align=True)
            col.prop(props, "auto_update_uv")
            col.prop(props, "keep_shapekey")
            if not props.keep_shapekey:
                col.prop(props, "merge_seams")
                if props.merge_seams:
                    col.prop(props, "merge_threshold")

            layout.separator()
            col_btn = layout.column(align=True)
            col_btn.scale_y = 1.5
            col_btn.operator("mesh.uv3d_restore", icon=' SURFACE_NSPHERE' if False else 'MOD_CLOTH')
            layout.operator("mesh.uv3d_cancel", icon='LOOP_BACK')


classes = (
    UV3D_Properties,
    UV3D_OT_flatten,
    UV3D_OT_restore,
    UV3D_OT_cancel,
    UV3D_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.uv3d_props = bpy.props.PointerProperty(type=UV3D_Properties)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.uv3d_props


if __name__ == "__main__":
    register()