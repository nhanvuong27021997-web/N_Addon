bl_info = {
    "name": "Smart Backspace Dissolve",
    "author": "Custom",
    "version": (1, 0, 3),
    "blender": (3, 0, 0),
    "location": "View3D > Edit Mode > Backspace / Ctrl + Backspace",
    "description": "Dissolve nhanh Vertex, Edge, Face và tự động xóa điểm/cạnh rời",
    "category": "Mesh",
}

import bpy
import bmesh
import rna_keymap_ui


def smart_vertex_action(context):
    """Dissolve vertex nằm trên mặt/cạnh; tự động xóa thẳng nếu là điểm rời, cạnh rời hoặc cụm mặt chọn hết"""
    for obj in context.objects_in_mode_unique_data:
        if obj.type != 'MESH':
            continue
        me = obj.data
        bm = bmesh.from_edit_mesh(me)

        sel_verts = [v for v in bm.verts if v.select]
        if not sel_verts:
            continue

        verts_to_delete = []
        verts_to_dissolve = []
        wire_verts_to_collapse = []

        for v in sel_verts:
            # 1. Điểm rời (không nối cạnh nào)
            if len(v.link_edges) == 0:
                verts_to_delete.append(v)
            # 2. Điểm thuộc cạnh rời (không có mặt nào)
            elif len(v.link_faces) == 0:
                # Điểm giữa chuỗi cạnh rời (đúng 2 cạnh) -> Dissolve: gộp 2 cạnh thành 1, giữ đường cạnh
                if len(v.link_edges) == 2:
                    wire_verts_to_collapse.append(v)
                # Đầu mút cạnh rời hoặc điểm nối >= 3 cạnh rời -> Xóa
                else:
                    verts_to_delete.append(v)
            # 3. Điểm thuộc cụm mặt/tam giác mà tất cả các đỉnh của mặt đều đang được chọn
            elif all(all(fv.select for fv in f.verts) for f in v.link_faces) and all(
                e.other_vert(v).select for e in v.link_edges
            ):
                verts_to_delete.append(v)
            else:
                verts_to_dissolve.append(v)

        # Thực hiện Dissolve cho các điểm hợp lệ
        if verts_to_dissolve:
            try:
                bmesh.ops.dissolve_verts(bm, verts=verts_to_dissolve)
            except RuntimeError:
                pass
            # Những điểm không thể Dissolve (vẫn còn tồn tại sau lệnh trên) sẽ được đưa vào danh sách xóa
            for v in verts_to_dissolve:
                if v.is_valid:
                    verts_to_delete.append(v)

        # Dissolve các điểm giữa chuỗi cạnh rời (làm trước khi xóa đầu mút)
        for v in wire_verts_to_collapse:
            if not v.is_valid or v.link_faces or len(v.link_edges) != 2:
                continue
            a = v.link_edges[0].other_vert(v)
            b = v.link_edges[1].other_vert(v)
            if a == b or any(e.other_vert(a) == b for e in a.link_edges):
                # 2 điểm kề đã nối sẵn với nhau (vòng 3 điểm) -> chỉ cần xóa điểm này
                verts_to_delete.append(v)
                continue
            try:
                bmesh.utils.vert_collapse_edge(v, v.link_edges[0])
            except (ValueError, RuntimeError):
                verts_to_delete.append(v)

        # Xóa sạch các điểm rời / không thể Dissolve
        if verts_to_delete:
            valid_del = list({v for v in verts_to_delete if v.is_valid})
            if valid_del:
                bmesh.ops.delete(bm, geom=valid_del, context='VERTS')

        bm.select_flush_mode()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)


def smart_edge_action(context, use_verts=True):
    """
    use_verts=True (Backspace): Dissolve cả cạnh & vertex. Nếu là cạnh rời/cạnh biên thì xóa cả cạnh lẫn vertex rời.
    use_verts=False (Ctrl+Backspace): Chỉ Dissolve cạnh giữ vertex. Nếu là cạnh rời/cạnh biên thì xóa cạnh nhưng giữ vertex.
    """
    for obj in context.objects_in_mode_unique_data:
        if obj.type != 'MESH':
            continue
        me = obj.data
        bm = bmesh.from_edit_mesh(me)

        sel_edges = [e for e in bm.edges if e.select]
        if not sel_edges:
            continue

        edges_to_dissolve = []
        edges_to_delete = []

        for e in sel_edges:
            # Chỉ cạnh nối giữa 2 mặt trở lên và không bị chọn toàn bộ cụm mới có thể Dissolve gộp mặt
            if len(e.link_faces) >= 2 and not all(
                all(fe.select for fe in f.edges) for f in e.link_faces
            ):
                edges_to_dissolve.append(e)
            else:
                edges_to_delete.append(e)

        # 1. Dissolve các cạnh nội tiếp giữa các mặt
        if edges_to_dissolve:
            candidate_verts = {v for e in edges_to_dissolve for v in e.verts}
            try:
                bmesh.ops.dissolve_edges(
                    bm,
                    edges=edges_to_dissolve,
                    use_verts=use_verts,
                    use_face_split=False
                )
            except RuntimeError:
                pass

            # Cạnh nào không Dissolve được thì chuyển sang xóa
            for e in edges_to_dissolve:
                if e.is_valid:
                    edges_to_delete.append(e)

            # Dọn thêm các vertex thừa nằm trên viền nếu bật use_verts=True
            if use_verts:
                extra_verts = [
                    v for v in candidate_verts
                    if v.is_valid and len(v.link_edges) == 2
                ]
                if extra_verts:
                    try:
                        bmesh.ops.dissolve_verts(bm, verts=extra_verts)
                    except RuntimeError:
                        pass

        # 2. Xử lý các cạnh rời (Wire Edge) hoặc cạnh biên không thể Dissolve
        if edges_to_delete:
            valid_edges = list({e for e in edges_to_delete if e.is_valid})
            if valid_edges:
                if use_verts:
                    # Backspace: Xóa cả cạnh lẫn các vertex thuộc cạnh đó (nếu vertex không còn gắn với cạnh nào khác)
                    bmesh.ops.delete(bm, geom=valid_edges, context='EDGES')
                else:
                    # Ctrl + Backspace: Chỉ xóa cạnh, giữ nguyên các điểm Vertex
                    bmesh.ops.delete(bm, geom=valid_edges, context='EDGES_FACES')

        bm.select_flush_mode()
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)


class MESH_OT_smart_backspace(bpy.types.Operator):
    """Backspace: Dissolve Vertex / Dissolve Edge + Vertex / Delete Face"""
    bl_idname = "mesh.smart_backspace"
    bl_label = "Smart Backspace (Quick Dissolve/Delete)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        select_mode = context.tool_settings.mesh_select_mode

        try:
            if select_mode[2]:
                bpy.ops.mesh.delete(type='FACE')
            elif select_mode[1]:
                smart_edge_action(context, use_verts=True)
            elif select_mode[0]:
                smart_vertex_action(context)
        except RuntimeError:
            pass

        return {'FINISHED'}


class MESH_OT_smart_ctrl_backspace(bpy.types.Operator):
    """Ctrl + Backspace: Dissolve Edge (giữ Vertex) / Dissolve toàn bộ Edge & Vertex thừa trên Face"""
    bl_idname = "mesh.smart_ctrl_backspace"
    bl_label = "Smart Ctrl+Backspace (Clean Dissolve)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        select_mode = context.tool_settings.mesh_select_mode

        try:
            if select_mode[2]:
                try:
                    bpy.ops.mesh.dissolve_faces(use_verts=True)
                except RuntimeError:
                    pass

                for obj in context.objects_in_mode_unique_data:
                    if obj.type != 'MESH':
                        continue
                    me = obj.data
                    bm = bmesh.from_edit_mesh(me)

                    verts_to_dissolve = []
                    for f in bm.faces:
                        if f.select and len(f.verts) > 3:
                            for v in f.verts:
                                if len(v.link_edges) == 2:
                                    if len(v.link_faces) >= 2:
                                        verts_to_dissolve.append(v)
                                    elif len(v.link_faces) == 1:
                                        e1, e2 = v.link_edges[0], v.link_edges[1]
                                        v1 = e1.other_vert(v)
                                        v2 = e2.other_vert(v)
                                        vec1 = (v1.co - v.co).normalized()
                                        vec2 = (v2.co - v.co).normalized()
                                        if vec1.dot(vec2) < -0.95:
                                            verts_to_dissolve.append(v)

                    if verts_to_dissolve:
                        verts_to_dissolve = list(set(verts_to_dissolve))
                        bmesh.ops.dissolve_verts(bm, verts=verts_to_dissolve)
                        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)

            elif select_mode[1]:
                smart_edge_action(context, use_verts=False)

            elif select_mode[0]:
                smart_vertex_action(context)
        except RuntimeError:
            pass

        return {'FINISHED'}


class SmartBackspacePreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        box.label(text="Tùy chỉnh phím tắt (Mesh Edit Mode):", icon='KEYINGSET')

        wm = context.window_manager
        kc = wm.keyconfigs.user
        km = kc.keymaps.get('Mesh')

        if km:
            for kmi in km.keymap_items:
                if kmi.idname in {
                    MESH_OT_smart_backspace.bl_idname,
                    MESH_OT_smart_ctrl_backspace.bl_idname
                }:
                    col = box.column()
                    col.context_pointer_set("keymap", km)
                    rna_keymap_ui.draw_kmi([], kc, km, kmi, col, 0)


addon_keymaps = []

classes = (
    MESH_OT_smart_backspace,
    MESH_OT_smart_ctrl_backspace,
    SmartBackspacePreferences,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name='Mesh', space_type='EMPTY')

        kmi1 = km.keymap_items.new(
            MESH_OT_smart_backspace.bl_idname,
            type='BACK_SPACE',
            value='PRESS',
            ctrl=False,
            shift=False,
            alt=False
        )
        addon_keymaps.append((km, kmi1))

        kmi2 = km.keymap_items.new(
            MESH_OT_smart_ctrl_backspace.bl_idname,
            type='BACK_SPACE',
            value='PRESS',
            ctrl=True,
            shift=False,
            alt=False
        )
        addon_keymaps.append((km, kmi2))


def unregister():
    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()