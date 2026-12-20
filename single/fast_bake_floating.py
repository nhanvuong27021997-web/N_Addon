bl_info = {
    "name": "Fast Floating & Project Texture Baker (with Bevel Shader)",
    "author": "Gemini Collaborator",
    "version": (1, 6, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar (N) > Door Baker",
    "description": "Bake nhanh Floating Cửa & Project Bake kèm Bevel Shader. Bake cả khi tắt Con mắt (👁️), tự bỏ qua Object tắt Màn hình (🖥️)",
    "category": "Baking",
}

import bpy
import os
import re
import time
import zlib
import struct
import numpy as np
from mathutils import Vector

CUSTOM_BEVEL_PROP = "doorbaker_bevel_radius"


# ==========================================
# HÀM GHI ẢNH TRỰC TIẾP (CHỐNG LỖI ONEDRIVE & TIẾNG VIỆT)
# ==========================================

def save_pixels_directly(img, filepath, file_format='PNG', is_non_color=True):
    """
    Ghi trực tiếp dữ liệu pixel từ RAM ra đĩa bằng Python thuần + NumPy.
    Khắc phục hoàn toàn lỗi 'Could not write image: internal error' của Blender 5.x
    trên đường dẫn tiếng Việt hoặc thư mục đồng bộ OneDrive.
    """
    w, h = img.size[0], img.size[1]
    if w <= 0 or h <= 0:
        return False

    pixels = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(pixels)
    pixels = pixels.reshape((h, w, 4))
    pixels = np.clip(pixels, 0.0, 1.0)

    if not is_non_color:
        rgb = pixels[:, :, :3]
        pixels[:, :, :3] = np.where(
            rgb <= 0.0031308,
            rgb * 12.92,
            1.055 * np.power(np.maximum(rgb, 0.0), 1.0 / 2.4) - 0.055
        )

    if file_format == 'TARGA':
        rgba8 = (pixels * 255.0 + 0.5).astype(np.uint8)
        bgra8 = rgba8[:, :, [2, 1, 0, 3]]
        header = struct.pack('<BBBHHBHHHHBB', 0, 0, 2, 0, 0, 0, 0, 0, w, h, 32, 8)
        file_bytes = header + bgra8.tobytes()
    else:
        pixels_flipped = np.flipud(pixels)
        rgba8 = (pixels_flipped * 255.0 + 0.5).astype(np.uint8)
        scanlines = np.hstack([
            np.zeros((h, 1), dtype=np.uint8),
            rgba8.reshape((h, w * 4))
        ]).tobytes()

        def make_chunk(chunk_type, data):
            chunk = chunk_type + data
            return struct.pack('>I', len(data)) + chunk + struct.pack('>I', zlib.crc32(chunk) & 0xffffffff)

        ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
        idat = zlib.compress(scanlines, level=6)
        file_bytes = (
            b'\x89PNG\r\n\x1a\n' +
            make_chunk(b'IHDR', ihdr) +
            make_chunk(b'IDAT', idat) +
            make_chunk(b'IEND', b'')
        )

    for _ in range(5):
        try:
            with open(filepath, 'wb') as f:
                f.write(file_bytes)
            return True
        except PermissionError:
            time.sleep(0.2)
        except Exception:
            time.sleep(0.1)
    return False


def sanitize_filename(name):
    """Loại bỏ các ký tự không hợp lệ trong tên file Windows"""
    clean = re.sub(r'[\\/*?:"<>|.]', '_', name.strip())
    return clean if clean else "BakedMap"


# ==========================================
# XỬ LÝ CON MẮT (👁️) VÀ MÀN HÌNH (🖥️) KHI BAKE
# ==========================================

def _find_layer_collection_paths(root_lc, target_col, current_path=None):
    if current_path is None:
        current_path = []
    path = current_path + [root_lc]
    found_paths = []
    if root_lc.collection == target_col:
        found_paths.append(path)
    for child in root_lc.children:
        found_paths.extend(_find_layer_collection_paths(child, target_col, path))
    return found_paths


def _get_descendant_layer_collections(lc):
    res = [lc]
    for child in lc.children:
        res.extend(_get_descendant_layer_collections(child))
    return res


def force_unhide_eye_only_for_bake(context, target_collections):
    """
    - Chỉ mở tạm thời Con mắt (👁️ - hide_viewport của LayerCollection và hide_get() của Object).
    - TÔN TRỌNG TUYỆT ĐỐI nút Màn hình (🖥️ - obj.hide_viewport / col.hide_viewport):
      Nếu Object nào đang tắt Màn hình (obj.hide_viewport == True), giữ nguyên không bật
      và tạm khóa luôn hide_render = True để Cycles không chiếu tia trúng khi Bake.
    """
    view_layer = context.view_layer
    root_lc = view_layer.layer_collection
    space_data = context.space_data if (context.space_data and context.space_data.type == 'VIEW_3D') else None
    in_local_view = bool(space_data and getattr(space_data, "local_view", None))

    state = {
        "lc_exclude": [],
        "lc_vis": [],
        "col_select": [],
        "obj_vis": [],
        "local_view_objs": [],
        "space_data": space_data,
    }

    visited_lcs = set()
    visited_cols = set()

    for target_col in target_collections:
        if not target_col:
            continue

        paths = _find_layer_collection_paths(root_lc, target_col)
        for path in paths:
            # Mở khóa các LayerCollection cha dẫn tới Collection mục tiêu
            for lc in path:
                if lc not in visited_lcs and lc != root_lc:
                    visited_lcs.add(lc)
                    state["lc_exclude"].append((lc, lc.exclude))
                    if lc.exclude:
                        lc.exclude = False
                    state["lc_vis"].append((lc, lc.hide_viewport))
                    lc.hide_viewport = False  # Mở con mắt 👁️ của Collection

            # Mở con mắt 👁️ cho các LayerCollection con (trừ những Collection con bị tắt Màn hình 🖥️)
            target_lc = path[-1]
            for sub_lc in _get_descendant_layer_collections(target_lc):
                c = sub_lc.collection
                # Nếu Collection con bị tắt Màn hình (🖥️ c.hide_viewport == True), bỏ qua không mở
                if c and c != target_col and c.hide_viewport:
                    continue

                if sub_lc not in visited_lcs and sub_lc != root_lc:
                    visited_lcs.add(sub_lc)
                    state["lc_exclude"].append((sub_lc, sub_lc.exclude))
                    if sub_lc.exclude:
                        sub_lc.exclude = False

                state["lc_vis"].append((sub_lc, sub_lc.hide_viewport))
                sub_lc.hide_viewport = False  # Mở con mắt 👁️

                if c and c not in visited_cols:
                    visited_cols.add(c)
                    state["col_select"].append((c, c.hide_select))
                    c.hide_select = False

    view_layer.update()

    # Xử lý từng Object bên trong Collection
    visited_objs = set()
    for target_col in target_collections:
        if not target_col:
            continue
        for obj in target_col.all_objects:
            if obj in visited_objs:
                continue
            visited_objs.add(obj)

            try:
                hg = obj.hide_get(view_layer=view_layer)
            except Exception:
                hg = False

            # Lưu trạng thái gốc của Object (không bao giờ sửa đổi obj.hide_viewport - nút Màn hình 🖥️)
            state["obj_vis"].append((obj, obj.hide_render, obj.hide_select, hg))

            if obj.hide_viewport:
                # Object đang TẮT MÀN HÌNH (🖥️) -> Người dùng không muốn Bake object này!
                # Tạm thời khóa luôn Render (📷) để không bị dính bóng AO hoặc Raycast
                obj.hide_render = True
            else:
                # Object đang BẬT MÀN HÌNH (🖥️), chỉ bị tắt Con mắt (👁️) -> Bật con mắt tạm thời để Bake
                obj.hide_render = False
                obj.hide_select = False
                try:
                    obj.hide_set(False, view_layer=view_layer)
                except Exception:
                    pass

                if in_local_view:
                    try:
                        if not obj.local_view_get(space_data):
                            obj.local_view_set(space_data, True)
                            state["local_view_objs"].append(obj)
                    except Exception:
                        pass

    view_layer.update()
    return state


def restore_visibility_after_bake(context, state):
    """Khôi phục lại nguyên trạng Con mắt (👁️) và Render sau khi Bake xong"""
    view_layer = context.view_layer
    space_data = state.get("space_data")

    if space_data and getattr(space_data, "local_view", None):
        for obj in state["local_view_objs"]:
            try:
                obj.local_view_set(space_data, False)
            except Exception:
                pass

    for obj, hr, hs, hg in reversed(state["obj_vis"]):
        try:
            obj.hide_set(hg, view_layer=view_layer)
            obj.hide_render = hr
            obj.hide_select = hs
        except Exception:
            pass

    for c, hs in reversed(state["col_select"]):
        try:
            c.hide_select = hs
        except Exception:
            pass

    for lc, hv in reversed(state["lc_vis"]):
        try:
            lc.hide_viewport = hv
        except Exception:
            pass

    for lc, exc in reversed(state["lc_exclude"]):
        try:
            lc.exclude = exc
        except Exception:
            pass

    view_layer.update()


def is_obj_in_disabled_collection(obj, root_high_col):
    """Kiểm tra xem Object có nằm trong Collection con đang bị tắt Màn hình (🖥️) hay không"""
    valid_cols = [
        c for c in obj.users_collection
        if c == root_high_col or c in root_high_col.children_recursive
    ]
    if not valid_cols:
        return False
    # Nếu tất cả các Collection chứa object này đều bị tắt Màn hình (hide_viewport == True) -> Bỏ qua
    return all(c.hide_viewport for c in valid_cols if c != root_high_col) and (root_high_col not in valid_cols)


# ==========================================
# HÀM BỔ TRỢ TOÁN HỌC & UV
# ==========================================

def get_world_aabb(obj, padding=0.0):
    bbox_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_co = Vector((
        min(c.x for c in bbox_corners) - padding,
        min(c.y for c in bbox_corners) - padding,
        min(c.z for c in bbox_corners) - padding
    ))
    max_co = Vector((
        max(c.x for c in bbox_corners) + padding,
        max(c.y for c in bbox_corners) + padding,
        max(c.z for c in bbox_corners) + padding
    ))
    return min_co, max_co


def aabb_intersect(min_a, max_a, min_b, max_b):
    return (
        min_a.x <= max_b.x and max_a.x >= min_b.x and
        min_a.y <= max_b.y and max_a.y >= min_b.y and
        min_a.z <= max_b.z and max_a.z >= min_b.z
    )


def get_matching_high_objects(low_obj, high_col, match_mode='OVERLAP', padding=0.25):
    """
    Tìm các Object Highpoly khớp với Lowpoly.
    LƯU Ý: Tự động loại bỏ mọi Object đang tắt Màn hình (🖥️ obj.hide_viewport == True).
    """
    valid_highs = [
        obj for obj in high_col.all_objects
        if obj.type == 'MESH'
        and obj != low_obj
        and not obj.hide_viewport  # Tắt màn hình (🖥️) -> Không Bake!
        and not is_obj_in_disabled_collection(obj, high_col)
        and len(obj.data.polygons) > 0
    ]

    if match_mode == 'ALL':
        return valid_highs

    low_min, low_max = get_world_aabb(low_obj, padding=padding)
    matched = []
    for obj in valid_highs:
        h_min, h_max = get_world_aabb(obj, padding=0.0)
        if aabb_intersect(low_min, low_max, h_min, h_max):
            matched.append(obj)
    return matched


def process_uv_and_calc_resolution(low_obj, max_size, auto_crop_aspect=True, auto_fit_uv=True, round_to_4=True):
    mesh = low_obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")

    uv_layer = mesh.uv_layers.active.data
    if len(uv_layer) == 0:
        return max_size, max_size

    us = [loop_uv.uv[0] for loop_uv in uv_layer]
    vs = [loop_uv.uv[1] for loop_uv in uv_layer]
    min_u, max_u = min(us), max(us)
    min_v, max_v = min(vs), max(vs)

    span_u = max_u - min_u
    span_v = max_v - min_v

    if auto_fit_uv and span_u > 1e-5 and span_v > 1e-5:
        for loop_uv in uv_layer:
            loop_uv.uv[0] = (loop_uv.uv[0] - min_u) / span_u
            loop_uv.uv[1] = (loop_uv.uv[1] - min_v) / span_v
        span_u, span_v = 1.0, 1.0

    if not auto_crop_aspect:
        return max_size, max_size

    mesh.calc_loop_triangles()
    u_lengths = []
    v_lengths = []
    mw = low_obj.matrix_world

    for tri in mesh.loop_triangles:
        l0, l1, l2 = tri.loops
        p0 = mw @ mesh.vertices[mesh.loops[l0].vertex_index].co
        p1 = mw @ mesh.vertices[mesh.loops[l1].vertex_index].co
        p2 = mw @ mesh.vertices[mesh.loops[l2].vertex_index].co

        uv0 = uv_layer[l0].uv
        uv1 = uv_layer[l1].uv
        uv2 = uv_layer[l2].uv

        dp1 = p1 - p0
        dp2 = p2 - p0
        du1 = uv1[0] - uv0[0]
        dv1 = uv1[1] - uv0[1]
        du2 = uv2[0] - uv0[0]
        dv2 = uv2[1] - uv0[1]

        det = du1 * dv2 - du2 * dv1
        if abs(det) > 1e-6:
            tangent = (dp1 * dv2 - dp2 * dv1) / det
            bitangent = (dp2 * du1 - dp1 * du2) / det
            u_lengths.append(tangent.length * span_u)
            v_lengths.append(bitangent.length * span_v)

    if u_lengths and v_lengths:
        width_3d = sum(u_lengths) / len(u_lengths)
        height_3d = sum(v_lengths) / len(v_lengths)
    else:
        dims = sorted(low_obj.dimensions)[1:]
        width_3d, height_3d = dims[0], dims[1]

    max_dim = max(width_3d, height_3d, 1e-5)
    img_w = max(16, int(round(max_size * (width_3d / max_dim))))
    img_h = max(16, int(round(max_size * (height_3d / max_dim))))

    if round_to_4:
        img_w = max(4, (img_w // 4) * 4)
        img_h = max(4, (img_h // 4) * 4)

    return img_w, img_h


# ==========================================
# XỬ LÝ BEVEL SHADER (KIỂU MARMOSET 5)
# ==========================================

def setup_high_bevel_shader(high_objs, default_radius=0.005, samples=8):
    bevel_restore = {
        "temp_mats_objs": [],
        "modified_normals": [],
        "temp_obj_props": []
    }

    has_custom_per_obj = any(CUSTOM_BEVEL_PROP in obj for obj in high_objs)
    if has_custom_per_obj:
        for obj in high_objs:
            if CUSTOM_BEVEL_PROP not in obj:
                obj[CUSTOM_BEVEL_PROP] = float(default_radius)
                bevel_restore["temp_obj_props"].append(obj)

    visited_mats = set()
    visited_meshes = set()

    for obj in high_objs:
        if (len(obj.material_slots) == 0 or obj.material_slots[0].material is None) and obj.data not in visited_meshes:
            visited_meshes.add(obj.data)
            temp_mat = bpy.data.materials.new(name="__Temp_Bevel_Mat__")
            temp_mat.use_nodes = True
            if len(obj.material_slots) == 0:
                obj.data.materials.append(temp_mat)
            else:
                obj.material_slots[0].material = temp_mat
            bevel_restore["temp_mats_objs"].append((obj, temp_mat))

        for slot in obj.material_slots:
            mat = slot.material
            if not mat or mat in visited_mats:
                continue
            visited_mats.add(mat)

            if not mat.use_nodes:
                mat.use_nodes = True

            tree = mat.node_tree
            nodes = tree.nodes
            links = tree.links

            shader_nodes_with_normal = [
                n for n in nodes
                if n.type in {'BSDF_PRINCIPLED', 'BSDF_DIFFUSE', 'BSDF_GLOSSY', 'BSDF_ANISOTROPIC', 'BSDF_GLASS'}
                and 'Normal' in n.inputs
            ]

            if not shader_nodes_with_normal:
                continue

            bevel_node = nodes.new('ShaderNodeBevel')
            bevel_node.name = "__TEMP_BAKE_BEVEL__"
            bevel_node.samples = samples
            bevel_node.inputs['Radius'].default_value = default_radius

            attr_node = None
            if has_custom_per_obj:
                attr_node = nodes.new('ShaderNodeAttribute')
                attr_node.name = "__TEMP_BAKE_BEVEL_ATTR__"
                attr_node.attribute_type = 'OBJECT'
                attr_node.attribute_name = CUSTOM_BEVEL_PROP
                links.new(attr_node.outputs['Fac'], bevel_node.inputs['Radius'])

            primary_bsdf = shader_nodes_with_normal[0]
            orig_normal_socket = None
            if primary_bsdf.inputs['Normal'].is_linked:
                orig_normal_socket = primary_bsdf.inputs['Normal'].links[0].from_socket
                if orig_normal_socket.node.type != 'BEVEL':
                    links.new(orig_normal_socket, bevel_node.inputs['Normal'])

            bsdf_records = []
            for s_node in shader_nodes_with_normal:
                prev_sock = None
                if s_node.inputs['Normal'].is_linked:
                    prev_sock = s_node.inputs['Normal'].links[0].from_socket
                links.new(bevel_node.outputs['Normal'], s_node.inputs['Normal'])
                bsdf_records.append((s_node, prev_sock))

            bevel_restore["modified_normals"].append((mat, bevel_node, attr_node, bsdf_records))

    return bevel_restore


def restore_high_bevel_shader(bevel_restore):
    for mat, bevel_node, attr_node, bsdf_records in bevel_restore["modified_normals"]:
        tree = mat.node_tree
        for s_node, prev_sock in bsdf_records:
            if prev_sock:
                tree.links.new(prev_sock, s_node.inputs['Normal'])
            else:
                for l in list(s_node.inputs['Normal'].links):
                    tree.links.remove(l)
        if bevel_node and bevel_node.name in tree.nodes:
            tree.nodes.remove(bevel_node)
        if attr_node and attr_node.name in tree.nodes:
            tree.nodes.remove(attr_node)

    for obj, temp_mat in bevel_restore["temp_mats_objs"]:
        if len(obj.material_slots) > 0 and obj.material_slots[0].material == temp_mat:
            obj.data.materials.pop(index=0)
        if temp_mat.name in bpy.data.materials:
            bpy.data.materials.remove(temp_mat)

    for obj in bevel_restore["temp_obj_props"]:
        if CUSTOM_BEVEL_PROP in obj:
            del obj[CUSTOM_BEVEL_PROP]


# ==========================================
# XỬ LÝ OVERRIDE SHADER CHO CÁC KÊNH PBR
# ==========================================

def setup_high_materials_override(high_objs, mode, color_id_source='SHADER', glass_as_transparent=True):
    restore_data = {
        "temp_mats_objs": [],
        "mat_links": []
    }

    visited_mats = set()
    visited_meshes = set()

    for obj in high_objs:
        if (len(obj.material_slots) == 0 or obj.material_slots[0].material is None) and obj.data not in visited_meshes:
            visited_meshes.add(obj.data)
            temp_mat = bpy.data.materials.new(name="__Temp_Bake_Mat__")
            temp_mat.use_nodes = True
            if len(obj.material_slots) == 0:
                obj.data.materials.append(temp_mat)
            else:
                obj.material_slots[0].material = temp_mat
            restore_data["temp_mats_objs"].append((obj, temp_mat))

        for slot in obj.material_slots:
            mat = slot.material
            if not mat or mat in visited_mats:
                continue
            visited_mats.add(mat)

            if not mat.use_nodes:
                mat.use_nodes = True

            tree = mat.node_tree
            nodes = tree.nodes
            links = tree.links

            out_node = None
            for n in nodes:
                if n.type == 'OUTPUT_MATERIAL' and n.is_active_output:
                    out_node = n
                    break
            if not out_node:
                for n in nodes:
                    if n.type == 'OUTPUT_MATERIAL':
                        out_node = n
                        break
            if not out_node:
                out_node = nodes.new('ShaderNodeOutputMaterial')

            orig_from_socket = None
            if out_node.inputs['Surface'].is_linked:
                orig_from_socket = out_node.inputs['Surface'].links[0].from_socket

            emit_node = nodes.new('ShaderNodeEmission')
            emit_node.name = "__TEMP_BAKE_EMIT__"

            bsdf_node = None
            if orig_from_socket:
                n = orig_from_socket.node
                if n.type in {'BSDF_PRINCIPLED', 'BSDF_DIFFUSE', 'BSDF_GLASS', 'BSDF_TRANSPARENT'}:
                    bsdf_node = n
            if not bsdf_node:
                for n in nodes:
                    if n.type == 'BSDF_PRINCIPLED':
                        bsdf_node = n
                        break

            if mode == 'COLOR_ID':
                if color_id_source == 'VIEWPORT':
                    c = mat.diffuse_color
                    emit_node.inputs['Color'].default_value = (c[0], c[1], c[2], 1.0)
                else:
                    if bsdf_node and 'Base Color' in bsdf_node.inputs:
                        bc_in = bsdf_node.inputs['Base Color']
                        if bc_in.is_linked:
                            links.new(bc_in.links[0].from_socket, emit_node.inputs['Color'])
                        else:
                            c = bc_in.default_value
                            emit_node.inputs['Color'].default_value = (c[0], c[1], c[2], 1.0)
                    elif bsdf_node and 'Color' in bsdf_node.inputs:
                        c_in = bsdf_node.inputs['Color']
                        if c_in.is_linked:
                            links.new(c_in.links[0].from_socket, emit_node.inputs['Color'])
                        else:
                            c = c_in.default_value
                            emit_node.inputs['Color'].default_value = (c[0], c[1], c[2], 1.0)
                    elif orig_from_socket and orig_from_socket.node.type == 'EMISSION':
                        em_in = orig_from_socket.node.inputs['Color']
                        if em_in.is_linked:
                            links.new(em_in.links[0].from_socket, emit_node.inputs['Color'])
                        else:
                            c = em_in.default_value
                            emit_node.inputs['Color'].default_value = (c[0], c[1], c[2], 1.0)
                    else:
                        c = mat.diffuse_color
                        emit_node.inputs['Color'].default_value = (c[0], c[1], c[2], 1.0)

            elif mode == 'ROUGHNESS':
                rough_val = 0.5
                rough_socket = None
                if bsdf_node and 'Roughness' in bsdf_node.inputs:
                    r_in = bsdf_node.inputs['Roughness']
                    if r_in.is_linked:
                        rough_socket = r_in.links[0].from_socket
                    else:
                        rough_val = r_in.default_value
                if rough_socket:
                    links.new(rough_socket, emit_node.inputs['Color'])
                else:
                    emit_node.inputs['Color'].default_value = (rough_val, rough_val, rough_val, 1.0)

            elif mode == 'METALLIC':
                metal_val = 0.0
                metal_socket = None
                if bsdf_node and 'Metallic' in bsdf_node.inputs:
                    m_in = bsdf_node.inputs['Metallic']
                    if m_in.is_linked:
                        metal_socket = m_in.links[0].from_socket
                    else:
                        metal_val = m_in.default_value
                if metal_socket:
                    links.new(metal_socket, emit_node.inputs['Color'])
                else:
                    emit_node.inputs['Color'].default_value = (metal_val, metal_val, metal_val, 1.0)

            elif mode == 'ALPHA':
                alpha_val = 1.0
                alpha_linked_socket = None

                if bsdf_node:
                    if bsdf_node.type in {'BSDF_GLASS', 'BSDF_TRANSPARENT'} and glass_as_transparent:
                        alpha_val = 0.0
                    elif bsdf_node.type == 'BSDF_PRINCIPLED':
                        trans_in = bsdf_node.inputs.get('Transmission Weight') or bsdf_node.inputs.get('Transmission')
                        if glass_as_transparent and trans_in and not trans_in.is_linked and trans_in.default_value > 0.5:
                            alpha_val = 0.0
                        elif 'Alpha' in bsdf_node.inputs:
                            a_in = bsdf_node.inputs['Alpha']
                            if a_in.is_linked:
                                alpha_linked_socket = a_in.links[0].from_socket
                            else:
                                alpha_val = a_in.default_value

                if alpha_linked_socket:
                    links.new(alpha_linked_socket, emit_node.inputs['Color'])
                else:
                    emit_node.inputs['Color'].default_value = (alpha_val, alpha_val, alpha_val, 1.0)

            links.new(emit_node.outputs['Emission'], out_node.inputs['Surface'])
            restore_data["mat_links"].append((mat, out_node, orig_from_socket, emit_node))

    return restore_data


def restore_high_materials(restore_data):
    for mat, out_node, orig_from_socket, emit_node in restore_data["mat_links"]:
        tree = mat.node_tree
        if orig_from_socket:
            tree.links.new(orig_from_socket, out_node.inputs['Surface'])
        else:
            for l in list(out_node.inputs['Surface'].links):
                tree.links.remove(l)
        tree.nodes.remove(emit_node)

    for obj, temp_mat in restore_data["temp_mats_objs"]:
        if len(obj.material_slots) > 0 and obj.material_slots[0].material == temp_mat:
            obj.data.materials.pop(index=0)
        if temp_mat.name in bpy.data.materials:
            bpy.data.materials.remove(temp_mat)


def resolve_base_name(props, low_obj, index=1, total_count=1):
    obj_clean = sanitize_filename(low_obj.name)
    custom_clean = sanitize_filename(props.custom_base_name)

    if props.naming_mode == 'OBJECT':
        return obj_clean
    elif props.naming_mode == 'CUSTOM_PLUS_OBJ':
        return f"{custom_clean}_{obj_clean}"
    else:
        if total_count > 1:
            return f"{custom_clean}_{index:02d}"
        return custom_clean


# ==========================================
# OPERATORS PHỤ TRỢ CHO BEVEL RIÊNG TỪNG OBJECT
# ==========================================

class DOORBAKER_OT_set_obj_bevel(bpy.types.Operator):
    bl_idname = "doorbaker.set_obj_bevel"
    bl_label = "Gán Radius Riêng Cho Object Chọn"
    bl_description = "Gán giá trị Bevel Radius hiện tại làm thông số riêng cho các Object Highpoly đang chọn (giống Marmoset 5)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.door_baker_props
        meshes = [o for o in context.selected_objects if o.type == 'MESH']
        if not meshes:
            self.report({'WARNING'}, "Hãy chọn ít nhất 1 Mesh để gán Bevel Radius riêng!")
            return {'CANCELLED'}
        for obj in meshes:
            obj[CUSTOM_BEVEL_PROP] = float(props.bevel_radius)
        self.report({'INFO'}, f"Đã gán Bevel Radius = {props.bevel_radius:.4f}m cho {len(meshes)} object.")
        return {'FINISHED'}


class DOORBAKER_OT_clear_obj_bevel(bpy.types.Operator):
    bl_idname = "doorbaker.clear_obj_bevel"
    bl_label = "Xóa Radius Riêng"
    bl_description = "Xóa Bevel Radius riêng trên các Object đang chọn để dùng lại Radius chung"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        meshes = [o for o in context.selected_objects if o.type == 'MESH']
        count = 0
        for obj in meshes:
            if CUSTOM_BEVEL_PROP in obj:
                del obj[CUSTOM_BEVEL_PROP]
                count += 1
        self.report({'INFO'}, f"Đã xóa Bevel Radius riêng trên {count} object.")
        return {'FINISHED'}


# ==========================================
# OPERATOR CHÍNH ĐỂ BAKE
# ==========================================

class DOORBAKER_OT_bake_selected(bpy.types.Operator):
    bl_idname = "doorbaker.bake_selected"
    bl_label = "Bắt Đầu Bake"
    bl_description = "Bake các mesh Lowpoly đang chọn (Bake cả khi tắt Con mắt 👁️, tự bỏ qua các Object tắt Màn hình 🖥️)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.door_baker_props

        if not props.high_collection:
            self.report({'ERROR'}, "Vui lòng chọn Highpoly Collection (chứa object gốc)!")
            return {'CANCELLED'}

        base_out_dir = os.path.normpath(bpy.path.abspath(props.output_dir))
        if not base_out_dir:
            self.report({'ERROR'}, "Vui lòng chọn thư mục xuất file (Output Folder)!")
            return {'CANCELLED'}
        os.makedirs(base_out_dir, exist_ok=True)

        high_all_objs_set = set(props.high_collection.all_objects[:])
        selected_lows = [
            obj for obj in context.selected_objects
            if obj.type == 'MESH'
            and len(obj.data.polygons) > 0
            and obj not in high_all_objs_set
        ]
        if props.low_collection:
            low_all_objs_set = set(props.low_collection.all_objects[:])
            selected_lows = [
                obj for obj in selected_lows
                if obj in low_all_objs_set
            ]

        if not selected_lows:
            self.report({'ERROR'}, "Hãy chọn ít nhất 1 mesh Lowpoly (thuộc Low Collection) để nhận map!")
            return {'CANCELLED'}

        if context.object and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        scene = context.scene
        orig_engine = scene.render.engine
        orig_samples = scene.cycles.samples
        orig_view_transform = scene.view_settings.view_transform

        scene.render.engine = 'CYCLES'
        scene.view_settings.view_transform = 'Standard'

        # CHỈ MỞ TẠM THỜI CON MẮT (👁️), GIỮ NGUYÊN CÁC OBJECT TẮT MÀN HÌNH (🖥️) ĐỂ KHÔNG BỊ DÍNH VÀO BAKE
        vis_state = force_unhide_eye_only_for_bake(context, [props.high_collection, props.low_collection])

        ext_map = {
            'PNG': '.png',
            'TARGA': '.tga',
            'TIFF': '.tif',
            'OPEN_EXR': '.exr'
        }
        file_ext = ext_map.get(props.file_format, '.png')

        suf_gl = sanitize_filename(props.suffix_normal_gl) if props.use_custom_suffixes else "Normal_GL"
        suf_dx = sanitize_filename(props.suffix_normal_dx) if props.use_custom_suffixes else "Normal_DX"
        suf_col = sanitize_filename(props.suffix_color_id) if props.use_custom_suffixes else "BaseColor"
        suf_rough = sanitize_filename(props.suffix_roughness) if props.use_custom_suffixes else "Roughness"
        suf_metal = sanitize_filename(props.suffix_metallic) if props.use_custom_suffixes else "Metallic"
        suf_ao = sanitize_filename(props.suffix_ao) if props.use_custom_suffixes else "AO"
        suf_alpha = sanitize_filename(props.suffix_alpha) if props.use_custom_suffixes else "Alpha"

        baked_count = 0
        total_lows = len(selected_lows)

        try:
            for idx, low_obj in enumerate(selected_lows, start=1):
                search_pad = max(props.cage_extrusion, props.max_ray_distance, 0.25)
                high_objs = get_matching_high_objects(
                    low_obj,
                    props.high_collection,
                    match_mode=props.high_match_mode,
                    padding=search_pad
                )

                if not high_objs:
                    self.report(
                        {'WARNING'},
                        f"Không tìm thấy Highpoly nào (đang bật Màn hình 🖥️) khớp với '{low_obj.name}', bỏ qua!"
                    )
                    continue

                base_name = resolve_base_name(props, low_obj, index=idx, total_count=total_lows)

                if props.create_subfolder:
                    out_dir = os.path.join(base_out_dir, base_name)
                    os.makedirs(out_dir, exist_ok=True)
                else:
                    out_dir = base_out_dir

                img_w, img_h = process_uv_and_calc_resolution(
                    low_obj,
                    max_size=props.base_size,
                    auto_crop_aspect=props.auto_crop_aspect,
                    auto_fit_uv=props.auto_fit_uv,
                    round_to_4=props.round_to_4
                )

                preview_mat = bpy.data.materials.get(f"Mat_{base_name}")
                if not preview_mat:
                    preview_mat = bpy.data.materials.new(name=f"Mat_{base_name}")
                preview_mat.use_nodes = True

                nodes = preview_mat.node_tree.nodes
                links = preview_mat.node_tree.links
                nodes.clear()

                out_node = nodes.new('ShaderNodeOutputMaterial')
                out_node.location = (300, 0)
                bsdf = nodes.new('ShaderNodeBsdfPrincipled')
                bsdf.location = (0, 0)
                links.new(bsdf.outputs['BSDF'], out_node.inputs['Surface'])

                if len(low_obj.material_slots) == 0:
                    low_obj.data.materials.append(preview_mat)
                else:
                    for slot in low_obj.material_slots:
                        slot.material = preview_mat

                bake_tex_node = nodes.new('ShaderNodeTexImage')
                bake_tex_node.name = "__TEMP_BAKE_TARGET__"
                for n in nodes:
                    n.select = False
                bake_tex_node.select = True
                nodes.active = bake_tex_node

                bpy.ops.object.select_all(action='DESELECT')
                for h_obj in high_objs:
                    h_obj.select_set(True)
                low_obj.select_set(True)
                context.view_layer.objects.active = low_obj

                bake_settings = scene.render.bake
                bake_settings.use_selected_to_active = True
                bake_settings.use_cage = False
                bake_settings.cage_extrusion = props.cage_extrusion
                bake_settings.max_ray_distance = props.max_ray_distance
                bake_settings.use_clear = True

                saved_maps = {}

                def create_bake_image(custom_suffix, is_non_color=True):
                    img_name = f"{base_name}_{custom_suffix}" if custom_suffix else base_name
                    if img_name in bpy.data.images:
                        bpy.data.images.remove(bpy.data.images[img_name])
                    img = bpy.data.images.new(name=img_name, width=img_w, height=img_h, alpha=True)
                    img.colorspace_settings.name = 'Non-Color' if is_non_color else 'sRGB'
                    bake_tex_node.image = img
                    for n in nodes:
                        n.select = False
                    bake_tex_node.select = True
                    nodes.active = bake_tex_node
                    return img

                def save_img_to_disk(img, map_key, custom_suffix, is_non_color=True):
                    file_stem = f"{base_name}_{custom_suffix}" if custom_suffix else base_name
                    filepath = os.path.join(out_dir, f"{file_stem}{file_ext}")
                    saved_ok = False

                    if props.file_format in {'PNG', 'TARGA'}:
                        saved_ok = save_pixels_directly(
                            img, filepath, file_format=props.file_format, is_non_color=is_non_color
                        )

                    if not saved_ok:
                        try:
                            img.filepath_raw = filepath
                            img.file_format = props.file_format
                            img.save()
                            saved_ok = True
                        except RuntimeError:
                            saved_ok = save_pixels_directly(
                                img, filepath, file_format='PNG', is_non_color=is_non_color
                            )

                    try:
                        img.filepath_raw = filepath
                    except Exception:
                        pass
                    saved_maps[map_key] = img

                # ----------------------------------------------------
                # A. BAKE NORMAL (Hỗ trợ Bevel Shader kiểu Marmoset 5)
                # ----------------------------------------------------
                if props.bake_normal_gl or props.bake_normal_dx:
                    scene.cycles.samples = props.bevel_bake_samples if props.use_bevel_shader else 1
                    bake_settings.margin = props.margin
                    bake_settings.normal_space = 'TANGENT'
                    bake_settings.normal_r = 'POS_X'
                    bake_settings.normal_b = 'POS_Z'

                    bevel_restore = None
                    if props.use_bevel_shader:
                        bevel_restore = setup_high_bevel_shader(
                            high_objs,
                            default_radius=props.bevel_radius,
                            samples=props.bevel_samples
                        )

                    try:
                        if props.bake_normal_gl:
                            bake_settings.normal_g = 'POS_Y'
                            img_gl = create_bake_image(suf_gl, is_non_color=True)
                            bpy.ops.object.bake(type='NORMAL')
                            save_img_to_disk(img_gl, "Normal_GL", suf_gl, is_non_color=True)

                            if props.bake_normal_dx:
                                dx_name = f"{base_name}_{suf_dx}" if suf_dx else f"{base_name}_DX"
                                if dx_name in bpy.data.images:
                                    bpy.data.images.remove(bpy.data.images[dx_name])
                                img_dx = img_gl.copy()
                                img_dx.name = dx_name
                                pixels = np.empty(len(img_dx.pixels), dtype=np.float32)
                                img_dx.pixels.foreach_get(pixels)
                                pixels[1::4] = 1.0 - pixels[1::4]
                                img_dx.pixels.foreach_set(pixels)
                                img_dx.update()
                                save_img_to_disk(img_dx, "Normal_DX", suf_dx, is_non_color=True)
                        else:
                            bake_settings.normal_g = 'NEG_Y'
                            img_dx = create_bake_image(suf_dx, is_non_color=True)
                            bpy.ops.object.bake(type='NORMAL')
                            save_img_to_disk(img_dx, "Normal_DX", suf_dx, is_non_color=True)
                    finally:
                        if bevel_restore is not None:
                            restore_high_bevel_shader(bevel_restore)

                # ----------------------------------------------------
                # B. BAKE BASE COLOR / COLOR ID
                # ----------------------------------------------------
                if props.bake_color_id:
                    scene.cycles.samples = 1
                    bake_settings.margin = props.margin
                    restore_mat = setup_high_materials_override(
                        high_objs, mode='COLOR_ID', color_id_source=props.color_id_mode
                    )
                    try:
                        img_col = create_bake_image(suf_col, is_non_color=False)
                        bpy.ops.object.bake(type='EMIT')
                        save_img_to_disk(img_col, "ColorID", suf_col, is_non_color=False)
                    finally:
                        restore_high_materials(restore_mat)

                # ----------------------------------------------------
                # C. BAKE ROUGHNESS
                # ----------------------------------------------------
                if props.bake_roughness:
                    scene.cycles.samples = 1
                    bake_settings.margin = props.margin
                    restore_mat = setup_high_materials_override(high_objs, mode='ROUGHNESS')
                    try:
                        img_rough = create_bake_image(suf_rough, is_non_color=True)
                        bpy.ops.object.bake(type='EMIT')
                        save_img_to_disk(img_rough, "Roughness", suf_rough, is_non_color=True)
                    finally:
                        restore_high_materials(restore_mat)

                # ----------------------------------------------------
                # D. BAKE METALLIC
                # ----------------------------------------------------
                if props.bake_metallic:
                    scene.cycles.samples = 1
                    bake_settings.margin = props.margin
                    restore_mat = setup_high_materials_override(high_objs, mode='METALLIC')
                    try:
                        img_metal = create_bake_image(suf_metal, is_non_color=True)
                        bpy.ops.object.bake(type='EMIT')
                        save_img_to_disk(img_metal, "Metallic", suf_metal, is_non_color=True)
                    finally:
                        restore_high_materials(restore_mat)

                # ----------------------------------------------------
                # E. BAKE AMBIENT OCCLUSION (AO)
                # ----------------------------------------------------
                if props.bake_ao:
                    scene.cycles.samples = props.ao_samples
                    bake_settings.margin = props.margin
                    img_ao = create_bake_image(suf_ao, is_non_color=True)
                    bpy.ops.object.bake(type='AO')
                    save_img_to_disk(img_ao, "AO", suf_ao, is_non_color=True)

                # ----------------------------------------------------
                # F. BAKE ALPHA (OPACITY / CUTOUT)
                # ----------------------------------------------------
                if props.bake_alpha:
                    scene.cycles.samples = 1
                    bake_settings.margin = 2 if props.bake_mode == 'FLOATING' else props.margin
                    restore_mat = setup_high_materials_override(
                        high_objs, mode='ALPHA', glass_as_transparent=props.glass_as_transparent
                    )
                    try:
                        img_alpha = create_bake_image(suf_alpha, is_non_color=True)
                        bpy.ops.object.bake(type='EMIT')
                        save_img_to_disk(img_alpha, "Alpha", suf_alpha, is_non_color=True)
                    finally:
                        restore_high_materials(restore_mat)

                nodes.remove(bake_tex_node)

                if props.apply_preview_mat and bsdf:
                    if "ColorID" in saved_maps:
                        tex_c = nodes.new('ShaderNodeTexImage')
                        tex_c.image = saved_maps["ColorID"]
                        tex_c.location = (-450, 350)
                        links.new(tex_c.outputs['Color'], bsdf.inputs['Base Color'])

                    if "Metallic" in saved_maps and 'Metallic' in bsdf.inputs:
                        tex_m = nodes.new('ShaderNodeTexImage')
                        tex_m.image = saved_maps["Metallic"]
                        tex_m.location = (-450, 100)
                        links.new(tex_m.outputs['Color'], bsdf.inputs['Metallic'])

                    if "Roughness" in saved_maps and 'Roughness' in bsdf.inputs:
                        tex_r = nodes.new('ShaderNodeTexImage')
                        tex_r.image = saved_maps["Roughness"]
                        tex_r.location = (-450, -150)
                        links.new(tex_r.outputs['Color'], bsdf.inputs['Roughness'])

                    norm_img = saved_maps.get("Normal_GL") or saved_maps.get("Normal_DX")
                    if norm_img:
                        tex_n = nodes.new('ShaderNodeTexImage')
                        tex_n.image = norm_img
                        tex_n.location = (-650, -400)
                        norm_node = nodes.new('ShaderNodeNormalMap')
                        norm_node.location = (-350, -400)
                        links.new(tex_n.outputs['Color'], norm_node.inputs['Color'])
                        links.new(norm_node.outputs['Normal'], bsdf.inputs['Normal'])

                    if "Alpha" in saved_maps and 'Alpha' in bsdf.inputs:
                        tex_a = nodes.new('ShaderNodeTexImage')
                        tex_a.image = saved_maps["Alpha"]
                        tex_a.location = (-450, -650)
                        links.new(tex_a.outputs['Color'], bsdf.inputs['Alpha'])
                        if hasattr(preview_mat, "blend_method"):
                            preview_mat.blend_method = 'CLIP'

                baked_count += 1

        finally:
            scene.render.engine = orig_engine
            scene.cycles.samples = orig_samples
            scene.view_settings.view_transform = orig_view_transform

            # Khôi phục nguyên trạng thái Con mắt (👁️) của Collection và Object
            restore_visibility_after_bake(context, vis_state)

            bpy.ops.object.select_all(action='DESELECT')
            for low_obj in selected_lows:
                try:
                    low_obj.select_set(True)
                except Exception:
                    pass
            if selected_lows:
                context.view_layer.objects.active = selected_lows[0]

        self.report({'INFO'}, f"Đã Bake & Xuất thành công {baked_count} đối tượng vào: {base_out_dir}")
        return {'FINISHED'}


# ==========================================
# THUỘC TÍNH & GIAO DIỆN PANEL (N-PANEL)
# ==========================================

def on_bake_mode_change(self, context):
    if self.bake_mode == 'FLOATING':
        self.auto_crop_aspect = True
        self.auto_fit_uv = True
        self.high_match_mode = 'OVERLAP'
    else:
        self.auto_crop_aspect = False
        self.auto_fit_uv = False
        self.color_id_mode = 'SHADER'
        self.bake_color_id = True
        self.bake_roughness = True
        self.bake_metallic = True


class DoorBakerProperties(bpy.types.PropertyGroup):
    bake_mode: bpy.props.EnumProperty(
        name="Chế độ Bake",
        items=[
            ('FLOATING', "Floating Cửa (Auto-Crop)", "Bake cửa/cửa sổ lên tấm Plane, tự động Fit UV và Crop ảnh hình chữ nhật"),
            ('PROJECT', "Project Bake (Transfer UV)", "Truyền toàn bộ Texture từ các object có sẵn sang object mới có UV khác"),
        ],
        default='FLOATING',
        update=on_bake_mode_change
    )
    high_collection: bpy.props.PointerProperty(
        name="High / Source Collection",
        type=bpy.types.Collection,
        description="Collection chứa mesh gốc (Tắt Con mắt 👁️ vẫn Bake bình thường; tắt Màn hình 🖥️ trên Object nào sẽ bỏ qua Object đó)"
    )
    low_collection: bpy.props.PointerProperty(
        name="Low / Target Collection",
        type=bpy.types.Collection,
        description="Collection chứa các mesh đích (Lowpoly / Object có UV mới)"
    )
    high_match_mode: bpy.props.EnumProperty(
        name="Cách lấy High",
        items=[
            ('OVERLAP', "Tự tìm theo vị trí (Overlap)", "Chỉ lấy những object High nằm đè lên vị trí của object Low đang chọn"),
            ('ALL', "Gộp toàn bộ High Collection", "Lấy tất cả object (đang bật Màn hình 🖥️) trong High Collection chiếu vào Low"),
        ],
        default='OVERLAP'
    )
    output_dir: bpy.props.StringProperty(
        name="Output Folder",
        subtype='DIR_PATH',
        default="//Baked_Maps/",
        description="Thư mục lưu các tấm Map xuất ra"
    )
    file_format: bpy.props.EnumProperty(
        name="Format",
        items=[
            ('PNG', "PNG (.png)", ""),
            ('TARGA', "TGA (.tga)", ""),
            ('TIFF', "TIFF (.tif)", ""),
            ('OPEN_EXR', "OpenEXR (.exr)", ""),
        ],
        default='PNG'
    )

    # --- PHẦN ĐẶT TÊN (NAMING) ---
    naming_mode: bpy.props.EnumProperty(
        name="Kiểu tên",
        items=[
            ('CUSTOM', "Tên tự đặt (Custom)", "Dùng tên bạn nhập bên dưới (tự đánh số _01, _02 nếu chọn nhiều object)"),
            ('OBJECT', "Theo tên Mesh Low", "Lấy theo tên Object Lowpoly đang chọn"),
            ('CUSTOM_PLUS_OBJ', "Tiền tố + Tên Mesh", "Ghép tên bạn nhập ở đầu + tên Object Lowpoly"),
        ],
        default='CUSTOM'
    )
    custom_base_name: bpy.props.StringProperty(
        name="Tên File",
        default="CuaGo_01",
        description="Tên cơ sở (Base Name) dùng để đặt cho bộ Map xuất ra"
    )
    create_subfolder: bpy.props.BoolProperty(
        name="Tạo thư mục con riêng theo tên",
        default=False
    )
    use_custom_suffixes: bpy.props.BoolProperty(
        name="Tùy chỉnh hậu tố (Suffix) từng Map",
        default=False
    )
    suffix_normal_gl: bpy.props.StringProperty(name="Normal GL", default="Normal_GL")
    suffix_normal_dx: bpy.props.StringProperty(name="Normal DX", default="Normal_DX")
    suffix_color_id: bpy.props.StringProperty(name="BaseColor / ID", default="BaseColor")
    suffix_roughness: bpy.props.StringProperty(name="Roughness", default="Roughness")
    suffix_metallic: bpy.props.StringProperty(name="Metallic", default="Metallic")
    suffix_ao: bpy.props.StringProperty(name="AO", default="AO")
    suffix_alpha: bpy.props.StringProperty(name="Alpha", default="Alpha")

    # --- KÍCH THƯỚC & UV ---
    base_size: bpy.props.IntProperty(
        name="Map Size (Độ phân giải)",
        default=2048,
        min=64,
        max=8192
    )
    auto_crop_aspect: bpy.props.BoolProperty(
        name="Tự động Crop ảnh chữ nhật theo tỉ lệ 3D",
        default=True
    )
    auto_fit_uv: bpy.props.BoolProperty(
        name="Tự động Fit UV tràn khung [0-1]",
        default=True
    )
    round_to_4: bpy.props.BoolProperty(
        name="Làm tròn kích thước chia hết cho 4",
        default=True
    )

    # --- BEVEL SHADER (KIỂU MARMOSET 5) ---
    use_bevel_shader: bpy.props.BoolProperty(
        name="Bật Bevel Shader khi Bake Normal",
        default=True,
        description="Tự động vát mềm cạnh sắc trên Highpoly bằng Bevel Shader (không cần Bevel Modifier) ở cả 2 chế độ"
    )
    bevel_radius: bpy.props.FloatProperty(
        name="Bevel Radius (Độ rộng vát)",
        default=0.004,
        min=0.0001,
        max=0.5,
        step=0.05,
        precision=4,
        subtype='DISTANCE',
        description="Bán kính vát cạnh (VD: 0.004m = 4mm). Không nên tăng quá lớn để tránh bị vệt bóng đen giả"
    )
    bevel_samples: bpy.props.IntProperty(
        name="Bevel Node Samples",
        default=8,
        min=2,
        max=32,
        description="Số mẫu tia của node Bevel (càng cao cạnh vát càng mịn)"
    )
    bevel_bake_samples: bpy.props.IntProperty(
        name="Normal AA Samples",
        default=16,
        min=4,
        max=128,
        description="Số mẫu Cycles khi Bake Normal có Bevel Shader để khử răng cưa và khử nhiễu hạt"
    )

    # --- THÔNG SỐ BAKE & MAP ---
    cage_extrusion: bpy.props.FloatProperty(
        name="Extrusion (Độ phóng tia)",
        default=0.15,
        min=0.0,
        max=10.0,
        subtype='DISTANCE'
    )
    max_ray_distance: bpy.props.FloatProperty(
        name="Max Ray Distance",
        default=0.35,
        min=0.0,
        max=10.0,
        subtype='DISTANCE'
    )
    margin: bpy.props.IntProperty(
        name="Bake Margin (px)",
        default=16,
        min=0,
        max=64
    )
    ao_samples: bpy.props.IntProperty(
        name="AO Samples",
        default=32,
        min=1,
        max=512
    )
    bake_normal_gl: bpy.props.BoolProperty(name="Normal (OpenGL +Y)", default=True)
    bake_normal_dx: bpy.props.BoolProperty(name="Normal (DirectX -Y)", default=True)
    bake_color_id: bpy.props.BoolProperty(name="Base Color / Color ID", default=True)
    color_id_mode: bpy.props.EnumProperty(
        name="Nguồn Màu",
        items=[
            ('SHADER', "Texture / Shader Base Color", "Lấy toàn bộ Texture màu từ Shader của Highpoly truyền sang"),
            ('VIEWPORT', "Viewport Color", "Lấy màu từ Viewport Display của Material"),
        ],
        default='SHADER'
    )
    bake_roughness: bpy.props.BoolProperty(name="Roughness (Độ nhám)", default=False)
    bake_metallic: bpy.props.BoolProperty(name="Metallic (Kim loại)", default=False)
    bake_ao: bpy.props.BoolProperty(name="Ambient Occlusion (AO)", default=True)
    bake_alpha: bpy.props.BoolProperty(name="Alpha (Cutout / Opacity)", default=True)
    glass_as_transparent: bpy.props.BoolProperty(
        name="Coi vật liệu Kính (Glass) là trong suốt",
        default=True
    )
    apply_preview_mat: bpy.props.BoolProperty(
        name="Tự gắn Material mới lên Lowpoly",
        default=True
    )


class DOORBAKER_PT_main_panel(bpy.types.Panel):
    bl_label = "Floating & Project Texture Baker"
    bl_idname = "DOORBAKER_PT_main_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Door Baker'

    def draw(self, context):
        layout = self.layout
        props = context.scene.door_baker_props

        # 0. Chọn Chế Độ Bake
        box = layout.box()
        box.label(text="Chế độ hoạt động (Bake Mode):", icon='MOD_UVPROJECT')
        row = box.row(align=True)
        row.prop(props, "bake_mode", expand=True)

        # 1. Collections & Đường dẫn
        box = layout.box()
        box.label(text="1. Collections & Đường dẫn:", icon='OUTLINER_COLLECTION')
        box.prop(props, "high_collection", text="High (Gốc)")
        box.prop(props, "low_collection", text="Low (Đích)")
        box.prop(props, "high_match_mode", text="Quét High")
        box.prop(props, "output_dir", text="Folder")
        box.prop(props, "file_format")

        # 2. Đặt tên File (Naming)
        box = layout.box()
        box.label(text="2. Đặt tên Map (Naming):", icon='SORTALPHA')
        box.prop(props, "naming_mode", text="Chế độ")
        if props.naming_mode in {'CUSTOM', 'CUSTOM_PLUS_OBJ'}:
            label_txt = "Tên đặt" if props.naming_mode == 'CUSTOM' else "Tiền tố"
            box.prop(props, "custom_base_name", text=label_txt)

        box.prop(props, "create_subfolder")
        box.prop(props, "use_custom_suffixes")
        if props.use_custom_suffixes:
            col = box.column(align=True)
            col.prop(props, "suffix_normal_gl")
            col.prop(props, "suffix_normal_dx")
            col.prop(props, "suffix_color_id")
            col.prop(props, "suffix_roughness")
            col.prop(props, "suffix_metallic")
            col.prop(props, "suffix_ao")
            col.prop(props, "suffix_alpha")

        ext_map = {'PNG': '.png', 'TARGA': '.tga', 'TIFF': '.tif', 'OPEN_EXR': '.exr'}
        ext = ext_map.get(props.file_format, '.png')
        active_obj = context.active_object
        sample_base = resolve_base_name(props, active_obj, 1, 1) if active_obj else sanitize_filename(props.custom_base_name)
        sample_suf = sanitize_filename(props.suffix_color_id) if props.use_custom_suffixes else "BaseColor"
        preview_str = f"{sample_base}_{sample_suf}{ext}"
        if props.create_subfolder:
            preview_str = f"{sample_base}/{preview_str}"
        box.label(text=f"VD: {preview_str}", icon='FILE_IMAGE')

        # 3. Kích thước & UV
        box = layout.box()
        box.label(text="3. Kích thước & Xử lý UV:", icon='FULLSCREEN_ENTER')
        box.prop(props, "base_size")
        box.prop(props, "auto_crop_aspect")
        if props.auto_crop_aspect:
            box.prop(props, "round_to_4")
        box.prop(props, "auto_fit_uv")

        # 4. Bevel Shader (Marmoset 5 Style)
        box = layout.box()
        box.label(text="4. Bevel Shader (Marmoset 5 Style):", icon='MOD_BEVEL')
        box.prop(props, "use_bevel_shader")
        if props.use_bevel_shader:
            box.prop(props, "bevel_radius")
            row_b = box.row(align=True)
            row_b.prop(props, "bevel_samples", text="Node Samples")
            row_b.prop(props, "bevel_bake_samples", text="Bake AA")

            row_op = box.row(align=True)
            row_op.operator("doorbaker.set_obj_bevel", text="Gán Radius Riêng", icon='OBJECT_DATA')
            row_op.operator("doorbaker.clear_obj_bevel", text="Xóa Riêng", icon='X')

            if active_obj and CUSTOM_BEVEL_PROP in active_obj:
                box.label(
                    text=f"Active '{active_obj.name}' Radius riêng: {active_obj[CUSTOM_BEVEL_PROP]:.4f}m",
                    icon='CHECKMARK'
                )

        # 5. Chọn bộ Map cần xuất
        box = layout.box()
        box.label(text="5. Chọn bộ Map cần xuất / truyền:", icon='TEXTURE')
        row = box.row()
        row.prop(props, "bake_normal_gl")
        row.prop(props, "bake_normal_dx")

        box.prop(props, "bake_color_id")
        if props.bake_color_id:
            box.prop(props, "color_id_mode", text="Nguồn")

        row_pbr = box.row()
        row_pbr.prop(props, "bake_roughness")
        row_pbr.prop(props, "bake_metallic")

        box.prop(props, "bake_ao")
        if props.bake_ao:
            box.prop(props, "ao_samples")

        box.prop(props, "bake_alpha")
        if props.bake_alpha:
            box.prop(props, "glass_as_transparent")

        # 6. Khoảng cách Tia
        box = layout.box()
        box.label(text="6. Khoảng cách Tia (Ray):", icon='DRIVER_DISTANCE')
        box.prop(props, "cage_extrusion")
        box.prop(props, "max_ray_distance")
        box.prop(props, "margin")
        box.prop(props, "apply_preview_mat")

        layout.separator()
        row = layout.row(align=True)
        row.scale_y = 1.8
        btn_text = "Bake Floating Cửa" if props.bake_mode == 'FLOATING' else "Project Bake (Transfer UV)"
        row.operator("doorbaker.bake_selected", text=btn_text, icon='RENDER_STILL')


classes = (
    DoorBakerProperties,
    DOORBAKER_OT_set_obj_bevel,
    DOORBAKER_OT_clear_obj_bevel,
    DOORBAKER_OT_bake_selected,
    DOORBAKER_PT_main_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.door_baker_props = bpy.props.PointerProperty(type=DoorBakerProperties)


def unregister():
    del bpy.types.Scene.door_baker_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()