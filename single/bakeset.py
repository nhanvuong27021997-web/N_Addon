bl_info = {
    "name": "Bake Set Manager & Safe Exporter",
    "author": "Custom Pipeline Tool",
    "version": (1, 6, 1),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > Bake Set",
    "description": "Quản lý Bake Set, Smart Auto-Match (Floater), Cảnh báo UV Craft lấn vùng Bake [0-1], Explode Slider & Safe Exporter",
    "category": "Object",
}

import bpy
import os
import re
import colorsys
import hashlib
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy.props import (
    PointerProperty,
    StringProperty,
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    CollectionProperty,
)
from bpy.types import PropertyGroup, Operator, Panel, UIList

_IS_SYNCING_LIST = False


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_obj_collection_type(obj, high_col, low_col):
    """Kiểm tra object thuộc collection High hay Low (tính cả collection con)."""
    in_high = high_col and (obj.name in high_col.all_objects)
    in_low = low_col and (obj.name in low_col.all_objects)

    if in_high and in_low:
        return 'BOTH'
    elif in_high:
        return 'HIGH'
    elif in_low:
        return 'LOW'
    return None


def parse_bakeset_name(obj_name):
    """
    Tách tên gốc (prefix) và loại (low/high) từ tên object.
    Ví dụ: 'bakeset_01_low.002' -> ('bakeset_01', 'LOW')
    """
    pattern = r"^(.*?)_(low|high)(?:\.\d+)?$"
    match = re.match(pattern, obj_name, re.IGNORECASE)
    if match:
        return match.group(1), match.group(2).upper()
    return None, None


def extract_bakeset_prefix(obj_name):
    prefix, _ = parse_bakeset_name(obj_name)
    return prefix


def get_next_available_name(base_tag):
    """Trả về tên khả dụng không bị trùng lặp trong Blender."""
    if base_tag not in bpy.data.objects:
        return base_tag

    index = 1
    while True:
        candidate = f"{base_tag}.{index:03d}"
        if candidate not in bpy.data.objects:
            return candidate
        index += 1


def assign_bakeset_names(objs, target_prefix, suffix_type, sync_mesh_name=True):
    """Đổi tên danh sách object sang chuẩn <target_prefix>_<low/high>(.###)."""
    base_tag = f"{target_prefix}_{suffix_type}"

    for i, obj in enumerate(objs):
        obj.name = f"__temp_bakeset_{suffix_type}_{i}__"

    for obj in objs:
        new_name = get_next_available_name(base_tag)
        obj.name = new_name
        if sync_mesh_name and obj.data and obj.data.users == 1:
            obj.data.name = new_name


def increment_bakeset_string(name_str):
    """Tự động tăng số thứ tự ở cuối tên (vd: bakeset_01 -> bakeset_02)."""
    match = re.search(r"(\d+)$", name_str)
    if match:
        num_str = match.group(1)
        next_num = int(num_str) + 1
        padding = len(num_str)
        return name_str[:match.start()] + f"{next_num:0{padding}d}"
    return f"{name_str}_01"


def format_bakeset_index_name(base_str, index_offset):
    """Tạo tên Bake Set tăng dần từ chuỗi gốc (vd: 'bakeset_01' + offset 2 -> 'bakeset_03')."""
    clean = re.sub(r"_(?:low|high)$", "", base_str.strip(), flags=re.IGNORECASE)
    if not clean:
        clean = "bakeset_01"
    match = re.search(r"(\d+)$", clean)
    if match:
        num_str = match.group(1)
        start_num = int(num_str) + index_offset
        padding = max(2, len(num_str))
        return clean[:match.start()] + f"{start_num:0{padding}d}"
    return f"{clean}_{index_offset + 1:02d}"


def get_all_bakesets_detailed(scene):
    """
    CHỈ quét các Mesh nằm trực tiếp trong Low Collection và High Collection đã chỉ định.
    Mọi Collection nhân bản (Duplicate) bên ngoài hoặc Craft Collection sẽ bị bỏ qua hoàn toàn.
    """
    props = scene.bakeset_props
    high_col = props.high_col
    low_col = props.low_col

    bakesets = {}
    seen_low = set()
    seen_high = set()

    if low_col:
        for obj in low_col.all_objects:
            if obj.type != 'MESH' or obj.name in seen_low or obj.name not in scene.objects:
                continue
            if high_col and obj.name in high_col.all_objects:
                continue
            prefix, side = parse_bakeset_name(obj.name)
            if prefix and side == 'LOW':
                seen_low.add(obj.name)
                if prefix not in bakesets:
                    bakesets[prefix] = {'LOW': [], 'HIGH': [], 'ALL': []}
                bakesets[prefix]['LOW'].append(obj)
                bakesets[prefix]['ALL'].append(obj)

    if high_col:
        for obj in high_col.all_objects:
            if obj.type != 'MESH' or obj.name in seen_high or obj.name not in scene.objects:
                continue
            if low_col and obj.name in low_col.all_objects:
                continue
            prefix, side = parse_bakeset_name(obj.name)
            if prefix and side == 'HIGH':
                seen_high.add(obj.name)
                if prefix not in bakesets:
                    bakesets[prefix] = {'LOW': [], 'HIGH': [], 'ALL': []}
                bakesets[prefix]['HIGH'].append(obj)
                bakesets[prefix]['ALL'].append(obj)

    return bakesets


def get_all_bakesets(scene):
    detailed = get_all_bakesets_detailed(scene)
    return {k: v['ALL'] for k, v in detailed.items()}


def sync_bakeset_list(scene):
    """Đồng bộ hóa danh sách UIList với các Bake Set thực tế trong High/Low Collection."""
    global _IS_SYNCING_LIST
    _IS_SYNCING_LIST = True
    try:
        props = scene.bakeset_props
        detailed = get_all_bakesets_detailed(scene)

        old_export_states = {item.name: item.export_enabled for item in props.bakeset_list}
        old_active_name = ""
        if 0 <= props.bakeset_index < len(props.bakeset_list):
            old_active_name = props.bakeset_list[props.bakeset_index].name

        props.bakeset_list.clear()

        sorted_prefixes = sorted(detailed.keys())
        new_index = 0

        for idx, prefix in enumerate(sorted_prefixes):
            info = detailed[prefix]
            item = props.bakeset_list.add()
            item.name = prefix
            item.edit_name = prefix
            item.low_count = len(info['LOW'])
            item.high_count = len(info['HIGH'])
            item.export_enabled = old_export_states.get(prefix, True)

            all_objs = info['ALL']
            item.is_hidden = all(o.hide_get() for o in all_objs) if all_objs else False

            if prefix == old_active_name:
                new_index = idx

        props.bakeset_index = new_index if sorted_prefixes else 0
    finally:
        _IS_SYNCING_LIST = False


def on_collection_changed(self, context):
    if context and context.scene:
        sync_bakeset_list(context.scene)


# ==========================================
# CRAFT COLLECTION UV [0-1] OVERLAP CHECKER
# ==========================================

def _check_mesh_uv_in_01_space(mesh, eps=0.0005, check_poly_straddle=False):
    """
    Kiểm tra xem Mesh có tọa độ UV nào lấn vào vùng Bake [0, 1] (UDIM 1001) hay không.
    - Trả về (True, 'NO_UV') nếu mesh có mặt nhưng chưa có UV Map.
    - Trả về (True, 'OVERLAP') nếu có đỉnh UV hoặc mặt UV cắt vào vùng (eps, 1.0 - eps).
    - Trả về (False, 'OK') nếu toàn bộ UV đã nằm ngoài vùng [0, 1].
    """
    if not mesh or len(mesh.polygons) == 0:
        return False, 'EMPTY'

    uv_layer = mesh.uv_layers.active
    if not uv_layer or len(uv_layer.data) == 0:
        return True, 'NO_UV'

    n_loops = len(uv_layer.data)
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uvs = uv_flat.reshape((-1, 2))

    low_bound = eps
    high_bound = 1.0 - eps

    # 1. Kiểm tra siêu tốc bằng Numpy xem có điểm UV nào nằm trong (0, 1) không
    in_u = (uvs[:, 0] > low_bound) & (uvs[:, 0] < high_bound)
    in_v = (uvs[:, 1] > low_bound) & (uvs[:, 1] < high_bound)
    if np.any(in_u & in_v):
        return True, 'OVERLAP'

    # 2. Nếu tất cả các điểm đều nằm hẳn về 1 phía ngoài [0, 1] (vd toàn bộ U >= 1.0), chắc chắn an toàn
    if (np.all(uvs[:, 0] <= low_bound) or np.all(uvs[:, 0] >= high_bound) or
            np.all(uvs[:, 1] <= low_bound) or np.all(uvs[:, 1] >= high_bound)):
        return False, 'OK'

    # 3. Kiểm tra trường hợp một Polygon lớn có các đỉnh nằm ngoài [0, 1] nhưng thân vắt ngang qua ô [0, 1]
    if check_poly_straddle:
        for poly in mesh.polygons:
            p_uvs = uvs[poly.loop_start: poly.loop_start + poly.loop_total]
            u_min, v_min = p_uvs.min(axis=0)
            u_max, v_max = p_uvs.max(axis=0)
            if u_max > low_bound and u_min < high_bound and v_max > low_bound and v_min < high_bound:
                return True, 'OVERLAP'

    return False, 'OK'


def get_exportable_names(context):
    """
    Tên các object được phép export: chỉ icon màn hình (Disable in Viewports) của object hoặc của Collection chứa nó mới chặn export.
    Con mắt (Hide in Viewport) và con trỏ chuột (Disable Selection) không ảnh hưởng.
    """
    names = set()

    def walk(layer_col):
        if layer_col.collection.hide_viewport:
            return
        if not layer_col.exclude:
            names.update(o.name for o in layer_col.collection.objects if not o.hide_viewport)
        for child in layer_col.children:
            walk(child)

    walk(context.view_layer.layer_collection)
    return names


def reveal_collections(context, objs):
    """Tạm bật con mắt các Collection chứa objs (để Blender tính modifier và export được). Trả về danh sách cần tắt lại."""
    objs = set(objs)
    hidden = []

    def walk(layer_col):
        if layer_col.hide_viewport and not objs.isdisjoint(layer_col.collection.all_objects):
            layer_col.hide_viewport = False
            hidden.append(layer_col)
        for child in layer_col.children:
            walk(child)

    walk(context.view_layer.layer_collection)
    return hidden


def scan_craft_uv_violations(context, craft_col, use_evaluated=False):
    """
    Quét toàn bộ Mesh trong Craft Collection để tìm các Object có UV lấn vào vùng Bake [0, 1].
    Bỏ qua object đã tắt icon màn hình vì chúng không được export.
    Trả về danh sách: [(obj, reason), ...]
    """
    if not craft_col:
        return []

    violations = []
    seen = set()
    depsgraph = context.evaluated_depsgraph_get() if use_evaluated else None
    exportable = get_exportable_names(context)

    for obj in craft_col.all_objects:
        if obj.type != 'MESH' or obj.name in seen:
            continue
        if obj.name not in exportable:
            continue
        seen.add(obj.name)

        if use_evaluated and depsgraph is not None:
            eval_obj = obj.evaluated_get(depsgraph)
            temp_mesh = None
            try:
                temp_mesh = eval_obj.to_mesh()
                is_bad, reason = _check_mesh_uv_in_01_space(temp_mesh, check_poly_straddle=True)
                if is_bad:
                    violations.append((obj, reason))
            except Exception:
                pass
            finally:
                if temp_mesh is not None:
                    eval_obj.to_mesh_clear()
        else:
            is_bad, reason = _check_mesh_uv_in_01_space(obj.data, check_poly_straddle=False)
            if is_bad:
                violations.append((obj, reason))

    return violations


# ==========================================
# SMART AUTO-MATCH GEOMETRY ENGINE (BVHTREE)
# ==========================================

def get_world_bbox(obj):
    mat = obj.matrix_world
    corners = [mat @ Vector(corner) for corner in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    b_min = Vector((min(xs), min(ys), min(zs)))
    b_max = Vector((max(xs), max(ys), max(zs)))
    center = (b_min + b_max) * 0.5
    diag = (b_max - b_min).length
    return b_min, b_max, center, diag


def aabb_distance_sq(min_a, max_a, min_b, max_b):
    dx = max(0.0, max(min_a.x - max_b.x, min_b.x - max_a.x))
    dy = max(0.0, max(min_a.y - max_b.y, min_b.y - max_a.y))
    dz = max(0.0, max(min_a.z - max_b.z, min_b.z - max_a.z))
    return dx * dx + dy * dy + dz * dz


def build_low_poly_bvh_data(obj, depsgraph):
    b_min, b_max, center, diag = get_world_bbox(obj)
    eval_obj = obj.evaluated_get(depsgraph)
    temp_mesh = None
    bvh = None
    sample_pts = [center]

    try:
        temp_mesh = eval_obj.to_mesh()
        if temp_mesh and len(temp_mesh.polygons) > 0:
            mat = eval_obj.matrix_world
            verts = [mat @ v.co for v in temp_mesh.vertices]
            polys = [p.vertices[:] for p in temp_mesh.polygons]
            bvh = BVHTree.FromPolygons(verts, polys)

            xs = [v.x for v in verts]
            ys = [v.y for v in verts]
            zs = [v.z for v in verts]
            b_min = Vector((min(xs), min(ys), min(zs)))
            b_max = Vector((max(xs), max(ys), max(zs)))
            center = (b_min + b_max) * 0.5
            diag = (b_max - b_min).length

            step = max(1, len(verts) // 40)
            sample_pts = verts[::step]
    except Exception:
        bvh = None
    finally:
        if temp_mesh is not None:
            eval_obj.to_mesh_clear()

    return {
        'obj': obj,
        'bvh': bvh,
        'min': b_min,
        'max': b_max,
        'center': center,
        'diag': diag,
        'samples': sample_pts,
    }


def extract_high_poly_samples(obj, depsgraph, max_samples=56):
    b_min, b_max, center, diag = get_world_bbox(obj)
    has_generative_mod = any(m.type in {'MIRROR', 'ARRAY'} and m.show_viewport for m in obj.modifiers)

    samples = []
    if has_generative_mod:
        eval_obj = obj.evaluated_get(depsgraph)
        temp_mesh = None
        try:
            temp_mesh = eval_obj.to_mesh()
            if temp_mesh and len(temp_mesh.vertices) > 0:
                mat = eval_obj.matrix_world
                v_count = len(temp_mesh.vertices)
                step = max(1, v_count // max_samples)
                samples = [mat @ temp_mesh.vertices[i].co for i in range(0, v_count, step)]
                xs = [p.x for p in samples]
                ys = [p.y for p in samples]
                zs = [p.z for p in samples]
                b_min = Vector((min(xs), min(ys), min(zs)))
                b_max = Vector((max(xs), max(ys), max(zs)))
                center = (b_min + b_max) * 0.5
                diag = (b_max - b_min).length
        except Exception:
            pass
        finally:
            if temp_mesh is not None:
                eval_obj.to_mesh_clear()
    else:
        me = obj.data
        if me and len(me.vertices) > 0:
            mat = obj.matrix_world
            v_count = len(me.vertices)
            step = max(1, v_count // max_samples)
            samples = [mat @ me.vertices[i].co for i in range(0, v_count, step)]

    if not samples:
        samples = [center]
    else:
        samples.append(center)

    return {
        'obj': obj,
        'min': b_min,
        'max': b_max,
        'center': center,
        'diag': diag,
        'samples': samples,
    }


def cluster_low_poly_data(low_data_list, mode, cluster_dist):
    n = len(low_data_list)
    if mode == 'PER_LOW_OBJ' or n <= 1:
        clusters = []
        for d in low_data_list:
            clusters.append({
                'low_items': [d],
                'min': d['min'].copy(),
                'max': d['max'].copy(),
                'center': d['center'].copy(),
            })
        return clusters

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    thresh_sq = cluster_dist * cluster_dist

    for i in range(n):
        di = low_data_list[i]
        for j in range(i + 1, n):
            dj = low_data_list[j]
            if aabb_distance_sq(di['min'], di['max'], dj['min'], dj['max']) > thresh_sq:
                continue

            is_close = False
            if di['bvh'] and dj['bvh']:
                if cluster_dist <= 0.0001 and di['bvh'].overlap(dj['bvh']):
                    is_close = True
                else:
                    for pt in dj['samples']:
                        loc, _, _, dist = di['bvh'].find_nearest(pt)
                        if loc is not None and dist <= cluster_dist:
                            is_close = True
                            break
                    if not is_close:
                        for pt in di['samples']:
                            loc, _, _, dist = dj['bvh'].find_nearest(pt)
                            if loc is not None and dist <= cluster_dist:
                                is_close = True
                                break
            else:
                is_close = True

            if is_close:
                union(i, j)

    grouped = {}
    for i in range(n):
        root = find(i)
        grouped.setdefault(root, []).append(low_data_list[i])

    clusters = []
    for items in grouped.values():
        b_min = Vector((
            min(x['min'].x for x in items),
            min(x['min'].y for x in items),
            min(x['min'].z for x in items),
        ))
        b_max = Vector((
            max(x['max'].x for x in items),
            max(x['max'].y for x in items),
            max(x['max'].z for x in items),
        ))
        clusters.append({
            'low_items': items,
            'min': b_min,
            'max': b_max,
            'center': (b_min + b_max) * 0.5,
        })

    return clusters


def compute_high_to_cluster_score(high_info, cluster, max_search_dist):
    if aabb_distance_sq(high_info['min'], high_info['max'], cluster['min'], cluster['max']) > (max_search_dist * max_search_dist):
        return None

    eff_distances = []
    raw_min_dist = float('inf')

    for pt in high_info['samples']:
        best_pt_eff = float('inf')
        for low_item in cluster['low_items']:
            bvh = low_item['bvh']
            if not bvh:
                continue
            loc, norm, _, dist = bvh.find_nearest(pt)
            if loc is None:
                continue

            if dist < raw_min_dist:
                raw_min_dist = dist

            if dist > 0.0005 and norm and norm.length > 0.0001:
                delta_dir = (pt - loc).normalized()
                normal_align = abs(delta_dir.dot(norm))
                sideways_penalty = 1.0 + (1.0 - normal_align) * 0.85
                eff_d = dist * sideways_penalty
            else:
                eff_d = dist

            if eff_d < best_pt_eff:
                best_pt_eff = eff_d

        if best_pt_eff < float('inf'):
            eff_distances.append(best_pt_eff)

    if not eff_distances or raw_min_dist > max_search_dist:
        return None

    eff_distances.sort()
    keep_count = max(1, int(len(eff_distances) * 0.6))
    trimmed_mean = sum(eff_distances[:keep_count]) / keep_count

    return trimmed_mean * 0.75 + raw_min_dist * 0.25


# ==========================================
# COLOR & LIVE EXPLODE LOGIC
# ==========================================

def generate_bakeset_color(prefix, seed=0):
    hash_input = f"{prefix.lower()}_{seed}".encode('utf-8')
    digest = hashlib.md5(hash_input).hexdigest()
    hue = (int(digest[:8], 16) % 360) / 360.0
    sat = 0.65 + ((int(digest[8:12], 16) % 25) / 100.0)
    val = 0.75 + ((int(digest[12:16], 16) % 20) / 100.0)
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (r, g, b, 1.0)


def apply_color_to_bakeset(scene, target_prefix=None):
    props = scene.bakeset_props
    bakesets = get_all_bakesets(scene)

    if target_prefix:
        if target_prefix in bakesets:
            col = generate_bakeset_color(target_prefix, props.color_seed)
            for obj in bakesets[target_prefix]:
                obj.color = col
    else:
        sorted_prefixes = sorted(bakesets.keys())
        golden_ratio = 0.618033988749895
        base_hue = (props.color_seed * 0.17) % 1.0
        for idx, prefix in enumerate(sorted_prefixes):
            hue = (base_hue + idx * golden_ratio) % 1.0
            r, g, b = colorsys.hsv_to_rgb(hue, 0.72, 0.9)
            for obj in bakesets[prefix]:
                obj.color = (r, g, b, 1.0)


def set_viewport_color_mode(context, mode='OBJECT'):
    if not context.screen:
        return
    for area in context.screen.areas:
        if area.type == 'VIEW_3D':
            for space in area.spaces:
                if space.type == 'VIEW_3D':
                    space.shading.color_type = mode


def update_explode_positions(self, context):
    scene = context.scene
    props = scene.bakeset_props
    factor = props.explode_factor
    dist = props.explode_distance
    axis = props.explode_axis

    bakesets = get_all_bakesets(scene)
    if not bakesets:
        return

    if factor <= 0.0001:
        for obj in scene.objects:
            if "bakeset_orig_loc" in obj:
                orig = obj["bakeset_orig_loc"]
                obj.location = Vector((orig[0], orig[1], orig[2]))
                del obj["bakeset_orig_loc"]
        return

    sorted_keys = sorted(bakesets.keys())
    overall_center = Vector((0.0, 0.0, 0.0))
    set_centers = {}

    for prefix in sorted_keys:
        objs = bakesets[prefix]
        for obj in objs:
            if "bakeset_orig_loc" not in obj:
                obj["bakeset_orig_loc"] = [obj.location.x, obj.location.y, obj.location.z]

        center = Vector((0.0, 0.0, 0.0))
        for obj in objs:
            orig = obj["bakeset_orig_loc"]
            center += Vector((orig[0], orig[1], orig[2]))
        if objs:
            center /= len(objs)
        set_centers[prefix] = center
        overall_center += center

    if sorted_keys:
        overall_center /= len(sorted_keys)

    for i, prefix in enumerate(sorted_keys):
        objs = bakesets[prefix]
        obj_set = set(objs)

        if axis == 'X':
            direction = Vector((1.0, 0.0, 0.0)) * (i * dist)
        elif axis == 'Y':
            direction = Vector((0.0, 1.0, 0.0)) * (i * dist)
        elif axis == 'Z':
            direction = Vector((0.0, 0.0, 1.0)) * (i * dist)
        elif axis == 'RADIAL':
            vec = set_centers[prefix] - overall_center
            if vec.length > 0.0001:
                direction = vec.normalized() * (i * dist * 0.6)
            else:
                direction = Vector((1.0, 0.0, 0.0)) * (i * dist * 0.6)

        offset = direction * factor

        for obj in objs:
            if obj.parent and obj.parent in obj_set:
                continue
            orig = Vector(obj["bakeset_orig_loc"])
            obj.location = orig + offset


def on_bakeset_item_rename(self, context):
    global _IS_SYNCING_LIST
    if _IS_SYNCING_LIST:
        return

    old_prefix = self.name
    new_prefix = self.edit_name.strip()
    new_prefix = re.sub(r"_(?:low|high)$", "", new_prefix, flags=re.IGNORECASE)

    if not new_prefix or new_prefix == old_prefix:
        _IS_SYNCING_LIST = True
        self.edit_name = old_prefix
        _IS_SYNCING_LIST = False
        return

    scene = context.scene
    props = scene.bakeset_props
    detailed = get_all_bakesets_detailed(scene)

    if old_prefix not in detailed:
        return

    low_objs = sorted(detailed[old_prefix]['LOW'], key=lambda x: x.name)
    high_objs = sorted(detailed[old_prefix]['HIGH'], key=lambda x: x.name)

    assign_bakeset_names(low_objs, new_prefix, "low", props.sync_mesh_data)
    assign_bakeset_names(high_objs, new_prefix, "high", props.sync_mesh_data)

    sync_bakeset_list(scene)


# ==========================================
# PROPERTIES
# ==========================================

class BAKESET_PG_Item(PropertyGroup):
    name: StringProperty(name="Internal Prefix")
    edit_name: StringProperty(
        name="Bake Set Name",
        description="Click đúp để đổi tên toàn bộ Bake Set này",
        update=on_bakeset_item_rename
    )
    low_count: IntProperty(name="Low Count", default=0)
    high_count: IntProperty(name="High Count", default=0)
    is_hidden: BoolProperty(name="Hidden", default=False)
    export_enabled: BoolProperty(
        name="Export",
        default=True,
        description="Tích chọn để xuất Bake Set này khi dùng chế độ Xuất theo tích chọn"
    )


class BAKESET_PG_Settings(PropertyGroup):
    high_col: PointerProperty(
        name="High Collection",
        type=bpy.types.Collection,
        description="Collection chứa các mesh High Poly (Chỉ đếm Bake Set trong Collection này)",
        update=on_collection_changed
    )
    low_col: PointerProperty(
        name="Low Collection",
        type=bpy.types.Collection,
        description="Collection chứa các mesh Low Poly (Chỉ đếm Bake Set trong Collection này)",
        update=on_collection_changed
    )
    craft_col: PointerProperty(
        name="Craft Collection",
        type=bpy.types.Collection,
        description="Collection chứa các mesh lắp ráp hoàn chỉnh (UV phải được dời ra ngoài vùng 0-1) để xuất kèm với Low Poly"
    )

    bakeset_name: StringProperty(
        name="Bake Set Name",
        default="bakeset_01",
        description="Tên gốc của Bake Set (hậu tố _low và _high sẽ tự động thêm vào)"
    )
    auto_increment: BoolProperty(
        name="Tự động tăng số thứ tự (01 -> 02)",
        default=True,
        description="Tự động cộng thêm 1 vào đuôi số sau mỗi lần bấm Create Bake Set"
    )
    sync_mesh_data: BoolProperty(
        name="Đồng bộ tên Mesh Data",
        default=True,
        description="Đổi tên cả Mesh Data bên trong giống với tên Object"
    )
    auto_color: BoolProperty(
        name="Tự tô màu khi Tạo / Chuyển Bake Set",
        default=True,
        description="Tự động gán màu đồng bộ cho từng Bake Set ngay khi tạo hoặc chuyển nhóm"
    )
    color_seed: IntProperty(name="Color Seed", default=1)

    # Smart Auto Bake Set Settings
    auto_scope: EnumProperty(
        name="Phạm vi quét",
        items=[
            ('ALL', "Toàn bộ High & Low Collection", "Quét tất cả Mesh đang hiển thị trong 2 Collection High & Low và tự chia thành các Bake Set"),
            ('SELECTED', "Chỉ các Object đang chọn", "Chỉ tự động phân tích và chia cặp cho những Object bạn đang quét chọn trên màn hình"),
            ('UNASSIGNED', "Chỉ Object chưa có Bake Set", "Chỉ gom cặp cho những Object chưa được đặt tên _low / _high"),
        ],
        default='ALL'
    )
    auto_low_mode: EnumProperty(
        name="Cách gom Low",
        items=[
            ('PER_LOW_OBJ', "Mỗi Object Low = 1 Bake Set", "Tách mỗi Object Low Poly thành 1 Bake Set riêng (Chống lem AO/Normal tuyệt đối giữa các mảnh Low)"),
            ('OVERLAP_CLUSTER', "Gom các mảnh Low chạm nhau", "Nếu nhiều mảnh Low Poly giao nhau hoặc nằm sát nhau trong ngưỡng Cluster thì gom chung vào 1 Bake Set"),
        ],
        default='PER_LOW_OBJ'
    )
    auto_low_cluster_dist: FloatProperty(
        name="Ngưỡng chạm Low (m)",
        default=0.002,
        min=0.0,
        max=5.0,
        step=1,
        precision=4,
        description="Khoảng cách tối đa giữa các mảnh Low Poly để gom chung thành 1 cụm Bake Set"
    )
    auto_floater_dist: FloatProperty(
        name="Bán kính hút High / Floater (m)",
        default=0.25,
        min=0.001,
        max=50.0,
        step=5,
        precision=3,
        description="Khoảng cách tối đa tính từ bề mặt Low Poly để hút các mảnh High Poly và Floating Geometry vào cùng Bake Set"
    )

    # UIList Data
    bakeset_list: CollectionProperty(type=BAKESET_PG_Item)
    bakeset_index: IntProperty(name="Active Bake Set Index", default=0)
    solo_active_prefix: StringProperty(name="Current Solo Prefix", default="")

    # Interactive Explode Settings
    explode_factor: FloatProperty(
        name="Thanh trượt Bung (Explode)",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        description="Kéo từ 0 đến 1 để trượt bung các Bake Set trong High/Low ra xa nhau (không ảnh hưởng Craft Collection)",
        update=update_explode_positions
    )
    explode_distance: FloatProperty(
        name="Khoảng cách mỗi cụm (m)",
        default=1.5,
        min=0.05,
        max=100.0,
        step=10,
        description="Khoảng cách giãn cách giữa từng Bake Set khi kéo thanh trượt lên 1.0",
        update=update_explode_positions
    )
    explode_axis: EnumProperty(
        name="Hướng trượt",
        items=[
            ('X', "Trục X", "Trượt dàn hàng ngang theo trục X"),
            ('Y', "Trục Y", "Trượt dàn hàng dọc theo trục Y"),
            ('Z', "Trục Z", "Trượt theo chiều cao trục Z"),
            ('RADIAL', "Tỏa tròn", "Bung tỏa ra xung quanh từ tâm model"),
        ],
        default='X',
        update=update_explode_positions
    )

    # Export Settings
    export_path: StringProperty(
        name="Folder",
        subtype='DIR_PATH',
        default="//",
        description="Thư mục xuất file FBX"
    )
    export_filename: StringProperty(
        name="File / Prefix",
        default="house_module",
        description="Tên file FBX (khi xuất gộp) hoặc Tiền tố đứng trước tên Bake Set (khi xuất từng Bake Set)"
    )
    export_target: EnumProperty(
        name="Kiểu xuất",
        items=[
            ('COLLECTION_ALL', "Gộp chung toàn bộ Collection (1 bộ FBX)", "Gộp tất cả Low (+ Craft) vào 1 file _low.fbx và tất cả High vào 1 file _high.fbx"),
            ('PER_SET_ALL', "Từng Bake Set riêng (Tất cả)", "Xuất mỗi Bake Set thành 1 bộ file FBX riêng biệt"),
            ('PER_SET_CHECKED', "Từng Bake Set riêng (Theo tích chọn bảng)", "Chỉ xuất các Bake Set có đánh dấu tích trong bảng danh sách"),
            ('PER_SET_ACTIVE', "Chỉ 1 Bake Set đang chọn trên bảng", "Chỉ xuất đúng Bake Set đang bôi chọn trong bảng danh sách"),
            ('VIEWPORT_SELECTED', "Chỉ Object đang chọn trên Viewport", "Chỉ xuất những object đang được chọn trên màn hình 3D"),
        ],
        default='COLLECTION_ALL'
    )
    export_include_craft: BoolProperty(
        name="Xuất kèm Craft Collection chung với Low",
        default=True,
        description="Tự động gộp các Mesh trong Craft Collection vào chung với Low Poly khi xuất FBX"
    )
    export_block_on_craft_uv: BoolProperty(
        name="Chặn xuất nếu UV Craft lấn vùng Bake [0-1]",
        default=True,
        description="Nếu phát hiện có Object trong Craft Collection còn UV nằm trong vùng [0, 1], tự động dừng xuất và bôi chọn các Object lỗi đó"
    )
    craft_per_set_mode: EnumProperty(
        name="Chế độ Craft (Khi xuất lẻ)",
        items=[
            ('ALL_CRAFT', "Gộp toàn bộ Craft vào mỗi file _low", "Mỗi file _low.fbx của từng Bake Set đều chứa kèm toàn bộ Craft Collection"),
            ('MATCH_PREFIX', "Chỉ gộp mesh Craft trùng tên Bake Set", "Chỉ những mesh trong Craft có tên bắt đầu bằng tên Bake Set đó mới được gộp vào"),
            ('SEPARATE_CRAFT', "Xuất Craft thành 1 file _craft.fbx riêng", "Các Bake Set xuất riêng và toàn bộ Craft Collection xuất ra 1 file _craft.fbx"),
        ],
        default='ALL_CRAFT'
    )
    export_use_prefix_for_sets: BoolProperty(
        name="Ghép thêm tên File làm tiền tố (vd: file_bakeset_01_low.fbx)",
        default=False
    )
    export_mode: EnumProperty(
        name="Chế độ File",
        items=[
            ('SEPARATE', "Tách riêng 2 file (_low & _high)", "Xuất ra 2 file riêng: _low.fbx (kèm Craft) và _high.fbx"),
            ('COMBINED', "Gộp chung High & Low vào 1 file", "Xuất cả High, Low (và Craft) vào chung 1 file .fbx"),
            ('LOW_ONLY', "Chỉ xuất Low Poly (+ Craft)", "Chỉ xuất các mesh thuộc nhóm Low (và Craft nếu bật)"),
            ('HIGH_ONLY', "Chỉ xuất High Poly", "Chỉ xuất các mesh thuộc nhóm High"),
        ],
        default='SEPARATE'
    )
    export_reset_explode: BoolProperty(
        name="Tự thu về vị trí gốc khi Xuất",
        default=True
    )
    export_apply_modifiers: BoolProperty(
        name="Apply Modifiers (An toàn)",
        default=True
    )
    export_triangulate: BoolProperty(
        name="Triangulate (An toàn)",
        default=False
    )
    export_tangent_space: BoolProperty(
        name="Tangent Space (Mikktspace)",
        default=True
    )
    export_smoothing: EnumProperty(
        name="Smoothing",
        items=[
            ('OFF', "Normals Only", "Giữ nguyên Custom Normals / Auto Smooth"),
            ('FACE', "Face", "Smoothing theo Face"),
            ('EDGE', "Edge", "Smoothing theo Edge"),
        ],
        default='OFF'
    )
    export_scale: FloatProperty(
        name="Scale",
        default=1.0,
        min=0.001,
        max=1000.0
    )


# ==========================================
# UILIST
# ==========================================

class BAKESET_UL_List(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.prop(item, "export_enabled", text="")

            is_valid = (item.low_count > 0 and item.high_count > 0)
            status_icon = 'CHECKMARK' if is_valid else 'ERROR'

            row.prop(item, "edit_name", text="", emboss=False, icon=status_icon)

            sub = row.row(align=True)
            sub.alignment = 'RIGHT'
            sub.ui_units_x = 4.2
            sub.label(text=f"L:{item.low_count} H:{item.high_count}")

            act_row = row.row(align=True)
            op_sel = act_row.operator("bakeset.list_select_item", text="", icon='RESTRICT_SELECT_OFF', emboss=False)
            op_sel.target_prefix = item.name

            is_solo = (data.solo_active_prefix == item.name)
            solo_icon = 'SOLO_ON' if is_solo else 'SOLO_OFF'
            op_solo = act_row.operator("bakeset.list_solo_item", text="", icon=solo_icon, emboss=False)
            op_solo.target_prefix = item.name

            hide_icon = 'HIDE_ON' if item.is_hidden else 'HIDE_OFF'
            op_hide = act_row.operator("bakeset.list_toggle_hide", text="", icon=hide_icon, emboss=False)
            op_hide.target_prefix = item.name

        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text=item.name)


# ==========================================
# OPERATORS: CRAFT UV CHECKER
# ==========================================

class BAKESET_OT_CheckCraftUV(Operator):
    bl_idname = "bakeset.check_craft_uv"
    bl_label = "Kiểm tra & Chọn Object Craft lấn UV [0-1]"
    bl_description = "Quét toàn bộ Mesh trong Craft Collection và tự động bôi chọn những Object có UV nằm trong vùng Bake [0, 1]"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.bakeset_props
        craft_col = props.craft_col

        if not craft_col:
            self.report({'WARNING'}, "Bạn chưa chọn Craft Collection!")
            return {'CANCELLED'}

        if context.mode != 'OBJECT' and context.object:
            bpy.ops.object.mode_set(mode='OBJECT')

        violations = scan_craft_uv_violations(context, craft_col, use_evaluated=True)

        if not violations:
            self.report({'INFO'}, f"An toàn! Toàn bộ Mesh trong '{craft_col.name}' đều có UV nằm ngoài vùng Bake [0, 1].")
            return {'FINISHED'}

        bpy.ops.object.select_all(action='DESELECT')
        bad_names = []
        for obj, reason in violations:
            if obj.name in context.view_layer.objects:
                obj.hide_set(False)
                obj.select_set(True)
                tag = f"{obj.name} (Chưa có UV)" if reason == 'NO_UV' else obj.name
                bad_names.append(tag)

        if violations and violations[0][0].name in context.view_layer.objects:
            context.view_layer.objects.active = violations[0][0]

        preview_names = ", ".join(bad_names[:4])
        if len(bad_names) > 4:
            preview_names += f", ... (+{len(bad_names) - 4})"

        self.report(
            {'ERROR'},
            f"CẢNH BÁO: Phát hiện {len(violations)} object trong Craft có UV lấn vùng Bake [0-1] (Đã chọn trên màn hình): {preview_names}"
        )
        return {'FINISHED'}


# ==========================================
# OPERATORS: NAMING, SMART AUTO & LIST ACTIONS
# ==========================================

class BAKESET_OT_RefreshList(Operator):
    bl_idname = "bakeset.refresh_list"
    bl_label = "Làm mới danh sách"
    bl_description = "Quét lại 2 Collection High và Low để cập nhật danh sách Bake Set"

    def execute(self, context):
        sync_bakeset_list(context.scene)
        self.report({'INFO'}, f"Đã cập nhật {len(context.scene.bakeset_props.bakeset_list)} Bake Set.")
        return {'FINISHED'}


class BAKESET_OT_SmartAutoBakeSet(Operator):
    bl_idname = "bakeset.smart_auto_set"
    bl_label = "Smart Auto Bake Set (Hỗ trợ Floater)"
    bl_description = "Tự động phân tích không gian 3D & pháp tuyến bề mặt để ghép cặp High Poly (kể cả Floating Geometry) vào đúng Low Poly và đặt tên hàng loạt"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.bakeset_props
        high_col = props.high_col
        low_col = props.low_col

        if not high_col or not low_col:
            self.report({'ERROR'}, "Vui lòng chọn đủ cả High Collection và Low Collection!")
            return {'CANCELLED'}

        if high_col == low_col:
            self.report({'ERROR'}, "High Collection và Low Collection không được trùng nhau!")
            return {'CANCELLED'}

        prev_explode = props.explode_factor
        if prev_explode > 0.0:
            props.explode_factor = 0.0

        selected_set = set(context.selected_objects) if props.auto_scope == 'SELECTED' else None

        low_candidates = []
        high_candidates = []
        seen_low, seen_high = set(), set()

        for obj in low_col.all_objects:
            if obj.type != 'MESH' or obj.name in seen_low or obj.name not in context.view_layer.objects:
                continue
            if obj.hide_get() or obj.hide_viewport:
                continue
            if high_col and obj.name in high_col.all_objects:
                continue
            if selected_set is not None and obj not in selected_set:
                continue
            if props.auto_scope == 'UNASSIGNED' and extract_bakeset_prefix(obj.name) is not None:
                continue
            seen_low.add(obj.name)
            low_candidates.append(obj)

        for obj in high_col.all_objects:
            if obj.type != 'MESH' or obj.name in seen_high or obj.name not in context.view_layer.objects:
                continue
            if obj.hide_get() or obj.hide_viewport:
                continue
            if low_col and obj.name in low_col.all_objects:
                continue
            if selected_set is not None and obj not in selected_set:
                continue
            if props.auto_scope == 'UNASSIGNED' and extract_bakeset_prefix(obj.name) is not None:
                continue
            seen_high.add(obj.name)
            high_candidates.append(obj)

        if not low_candidates:
            self.report({'WARNING'}, "Không tìm thấy Mesh Low Poly nào trong phạm vi đã chọn!")
            return {'CANCELLED'}

        if not high_candidates:
            self.report({'WARNING'}, "Không tìm thấy Mesh High Poly nào trong phạm vi đã chọn!")
            return {'CANCELLED'}

        depsgraph = context.evaluated_depsgraph_get()

        low_data_list = [build_low_poly_bvh_data(obj, depsgraph) for obj in low_candidates]
        clusters = cluster_low_poly_data(low_data_list, props.auto_low_mode, props.auto_low_cluster_dist)
        clusters.sort(key=lambda c: (round(c['center'].x, 1), round(c['center'].y, 1), round(c['center'].z, 1)))

        for c in clusters:
            c['high_objs'] = []
            c['high_infos'] = []

        high_infos = [extract_high_poly_samples(obj, depsgraph) for obj in high_candidates]

        unmatched_high_infos = []
        max_dist = props.auto_floater_dist

        for h_info in high_infos:
            best_cluster = None
            best_score = float('inf')

            for cluster in clusters:
                score = compute_high_to_cluster_score(h_info, cluster, max_dist)
                if score is not None and score < best_score:
                    best_score = score
                    best_cluster = cluster

            if best_cluster is not None:
                best_cluster['high_objs'].append(h_info['obj'])
                best_cluster['high_infos'].append(h_info)
            else:
                unmatched_high_infos.append(h_info)

        still_unmatched = []
        if unmatched_high_infos:
            max_dist_sq = max_dist * max_dist
            for h_info in unmatched_high_infos:
                best_cluster = None
                best_dist_sq = float('inf')

                for cluster in clusters:
                    for matched_h in cluster['high_infos']:
                        d_sq = aabb_distance_sq(h_info['min'], h_info['max'], matched_h['min'], matched_h['max'])
                        if d_sq <= max_dist_sq:
                            for pt in h_info['samples'][::4]:
                                for m_pt in matched_h['samples'][::4]:
                                    pt_d_sq = (pt - m_pt).length_squared
                                    if pt_d_sq < best_dist_sq and pt_d_sq <= max_dist_sq:
                                        best_dist_sq = pt_d_sq
                                        best_cluster = cluster

                if best_cluster is not None:
                    best_cluster['high_objs'].append(h_info['obj'])
                    best_cluster['high_infos'].append(h_info)
                else:
                    still_unmatched.append(h_info['obj'])

        existing_prefixes = set(get_all_bakesets_detailed(context.scene).keys())
        base_name_str = props.bakeset_name.strip() or "bakeset_01"

        if props.auto_scope == 'ALL':
            existing_prefixes.clear()
            for i, obj in enumerate(low_candidates):
                obj.name = f"__auto_reset_low_{i}__"
            for i, obj in enumerate(high_candidates):
                obj.name = f"__auto_reset_high_{i}__"

        created_sets = 0
        total_matched_high = 0
        offset_idx = 0
        last_assigned_prefix = base_name_str

        for cluster in clusters:
            while True:
                candidate_prefix = format_bakeset_index_name(base_name_str, offset_idx)
                offset_idx += 1
                if candidate_prefix not in existing_prefixes:
                    break

            existing_prefixes.add(candidate_prefix)
            last_assigned_prefix = candidate_prefix

            low_objs = sorted([item['obj'] for item in cluster['low_items']], key=lambda x: x.name)
            high_objs = sorted(cluster['high_objs'], key=lambda x: x.name)

            assign_bakeset_names(low_objs, candidate_prefix, "low", props.sync_mesh_data)
            assign_bakeset_names(high_objs, candidate_prefix, "high", props.sync_mesh_data)

            created_sets += 1
            total_matched_high += len(high_objs)

        if props.auto_increment and created_sets > 0:
            props.bakeset_name = increment_bakeset_string(last_assigned_prefix)

        if props.auto_color:
            apply_color_to_bakeset(context.scene, target_prefix=None)
            set_viewport_color_mode(context, 'OBJECT')

        if prev_explode > 0.0:
            props.explode_factor = prev_explode

        sync_bakeset_list(context.scene)

        if still_unmatched:
            bpy.ops.object.select_all(action='DESELECT')
            for obj in still_unmatched:
                obj.select_set(True)
            context.view_layer.objects.active = still_unmatched[0]
            self.report(
                {'WARNING'},
                f"Đã tạo {created_sets} Bake Set ({total_matched_high} High). Còn {len(still_unmatched)} High nằm xa hơn {max_dist}m (đã bôi chọn trên màn hình)!"
            )
        else:
            self.report(
                {'INFO'},
                f"Hoàn tất! Tự động gom thành công {created_sets} Bake Set ({len(low_candidates)} Low & {total_matched_high} High/Floater)."
            )

        return {'FINISHED'}


class BAKESET_OT_CreateBakeSet(Operator):
    bl_idname = "bakeset.create_set"
    bl_label = "Create Bake Set"
    bl_description = "Đặt tên các object đang chọn trong High và Low collection thành 1 Bake Set"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.bakeset_props
        high_col = props.high_col
        low_col = props.low_col

        if not high_col or not low_col:
            self.report({'ERROR'}, "Vui lòng chọn đủ cả High Collection và Low Collection!")
            return {'CANCELLED'}

        if high_col == low_col:
            self.report({'ERROR'}, "High Collection và Low Collection không được trùng nhau!")
            return {'CANCELLED'}

        clean_prefix = props.bakeset_name.strip()
        clean_prefix = re.sub(r"_(?:low|high)$", "", clean_prefix, flags=re.IGNORECASE)

        if not clean_prefix:
            self.report({'ERROR'}, "Tên Bake Set không được để trống!")
            return {'CANCELLED'}

        selected_objs = [obj for obj in context.selected_objects if obj.type == 'MESH']
        if not selected_objs:
            self.report({'WARNING'}, "Hãy quét chọn các Mesh cần gom vào Bake Set trước!")
            return {'CANCELLED'}

        high_objs, low_objs, both_objs = [], [], []

        for obj in selected_objs:
            col_type = get_obj_collection_type(obj, high_col, low_col)
            if col_type == 'HIGH':
                high_objs.append(obj)
            elif col_type == 'LOW':
                low_objs.append(obj)
            elif col_type == 'BOTH':
                both_objs.append(obj)

        if both_objs:
            self.report({'ERROR'}, f"Object '{both_objs[0].name}' đang nằm ở cả 2 Collection High và Low!")
            return {'CANCELLED'}

        if not high_objs and not low_objs:
            self.report({'WARNING'}, "Không có Object đang chọn nào nằm trong High hoặc Low Collection!")
            return {'CANCELLED'}

        high_objs.sort(key=lambda x: x.name)
        low_objs.sort(key=lambda x: x.name)

        assign_bakeset_names(high_objs, clean_prefix, "high", props.sync_mesh_data)
        assign_bakeset_names(low_objs, clean_prefix, "low", props.sync_mesh_data)

        if props.auto_color:
            apply_color_to_bakeset(context.scene, target_prefix=clean_prefix)
            set_viewport_color_mode(context, 'OBJECT')

        if props.explode_factor > 0.0:
            update_explode_positions(props, context)

        if props.auto_increment:
            props.bakeset_name = increment_bakeset_string(clean_prefix)

        sync_bakeset_list(context.scene)

        self.report({'INFO'}, f"Đã tạo '{clean_prefix}': {len(low_objs)} Low, {len(high_objs)} High.")
        return {'FINISHED'}


def _move_objects_to_target_prefix(context, objs_to_move, target_prefix, ref_color=None):
    props = context.scene.bakeset_props
    high_col = props.high_col
    low_col = props.low_col

    prev_factor = props.explode_factor
    if prev_factor > 0.0:
        props.explode_factor = 0.0

    moved_high, moved_low, skipped = 0, 0, 0

    for obj in objs_to_move:
        col_type = get_obj_collection_type(obj, high_col, low_col)
        if col_type == 'HIGH':
            suffix = "high"
            moved_high += 1
        elif col_type == 'LOW':
            suffix = "low"
            moved_low += 1
        else:
            skipped += 1
            continue

        current_prefix = extract_bakeset_prefix(obj.name)
        is_already_matching_side = re.search(rf"_{suffix}(?:\.\d+)?$", obj.name, re.IGNORECASE)
        if current_prefix == target_prefix and is_already_matching_side:
            continue

        base_tag = f"{target_prefix}_{suffix}"
        obj.name = "__temp_move_bakeset__"
        new_name = get_next_available_name(base_tag)
        obj.name = new_name
        if props.sync_mesh_data and obj.data and obj.data.users == 1:
            obj.data.name = new_name

        if props.auto_color:
            if ref_color is not None:
                obj.color = ref_color
            else:
                obj.color = generate_bakeset_color(target_prefix, props.color_seed)

    if prev_factor > 0.0:
        props.explode_factor = prev_factor

    sync_bakeset_list(context.scene)
    return moved_low, moved_high, skipped


class BAKESET_OT_MoveToActiveSet(Operator):
    bl_idname = "bakeset.move_to_active"
    bl_label = "Move to Active Object's Set"
    bl_description = "Chuyển các object đang chọn sang cùng Bake Set với Active Object trên màn hình 3D"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.bakeset_props
        if not props.high_col or not props.low_col:
            self.report({'ERROR'}, "Vui lòng chọn đủ cả High Collection và Low Collection!")
            return {'CANCELLED'}

        active_obj = context.active_object
        if not active_obj or not active_obj.select_get():
            self.report({'ERROR'}, "Vui lòng chọn 1 object đích làm Active Object (màu vàng sáng)!")
            return {'CANCELLED'}

        target_prefix = extract_bakeset_prefix(active_obj.name)
        if not target_prefix:
            self.report({'ERROR'}, f"Active Object '{active_obj.name}' chưa thuộc Bake Set nào!")
            return {'CANCELLED'}

        objs_to_move = [obj for obj in context.selected_objects if obj != active_obj and obj.type == 'MESH']
        if not objs_to_move:
            self.report({'WARNING'}, "Hãy chọn ít nhất 1 object cần chuyển và chọn cuối vào object đích!")
            return {'CANCELLED'}

        moved_low, moved_high, skipped = _move_objects_to_target_prefix(
            context, objs_to_move, target_prefix, ref_color=active_obj.color
        )
        self.report({'INFO'}, f"Đã chuyển sang '{target_prefix}': {moved_low} Low, {moved_high} High (Bỏ qua ngoài High/Low: {skipped}).")
        return {'FINISHED'}


class BAKESET_OT_MoveToListSet(Operator):
    bl_idname = "bakeset.move_to_list_set"
    bl_label = "Gán vào Bake Set đang chọn trên bảng"
    bl_description = "Chuyển các Mesh đang chọn trên màn hình 3D vào Bake Set đang được chọn trong bảng danh sách"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.bakeset_props
        if not props.high_col or not props.low_col:
            self.report({'ERROR'}, "Vui lòng chọn đủ cả High Collection và Low Collection!")
            return {'CANCELLED'}

        if not (0 <= props.bakeset_index < len(props.bakeset_list)):
            self.report({'WARNING'}, "Hãy chọn 1 dòng Bake Set trên bảng danh sách trước!")
            return {'CANCELLED'}

        target_prefix = props.bakeset_list[props.bakeset_index].name
        objs_to_move = [obj for obj in context.selected_objects if obj.type == 'MESH']
        if not objs_to_move:
            self.report({'WARNING'}, "Hãy chọn các Mesh trên màn hình 3D cần chuyển!")
            return {'CANCELLED'}

        bakesets = get_all_bakesets(context.scene)
        ref_col = bakesets[target_prefix][0].color if bakesets.get(target_prefix) else None

        moved_low, moved_high, skipped = _move_objects_to_target_prefix(
            context, objs_to_move, target_prefix, ref_color=ref_col
        )
        self.report({'INFO'}, f"Đã gán vào '{target_prefix}': {moved_low} Low, {moved_high} High (Bỏ qua ngoài High/Low: {skipped}).")
        return {'FINISHED'}


class BAKESET_OT_SelectSameBakeSet(Operator):
    bl_idname = "bakeset.select_same_set"
    bl_label = "Select Same Bake Set"
    bl_description = "Chọn toàn bộ cả High và Low (chỉ trong High/Low Collection) thuộc cùng Bake Set với Active Object"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        active_obj = context.active_object
        if not active_obj:
            self.report({'WARNING'}, "Hãy chọn 1 Object thuộc Bake Set cần kiểm tra!")
            return {'CANCELLED'}

        target_prefix = extract_bakeset_prefix(active_obj.name)
        if not target_prefix:
            self.report({'WARNING'}, f"Object '{active_obj.name}' không thuộc Bake Set nào!")
            return {'CANCELLED'}

        bakesets = get_all_bakesets(context.scene)
        objs = bakesets.get(target_prefix, [])

        count = 0
        for obj in objs:
            if obj.name in context.view_layer.objects:
                obj.hide_set(False)
                obj.select_set(True)
                count += 1

        self.report({'INFO'}, f"Đã chọn {count} object trong High/Low thuộc Bake Set '{target_prefix}'.")
        return {'FINISHED'}


class BAKESET_OT_ListSelectItem(Operator):
    bl_idname = "bakeset.list_select_item"
    bl_label = "Chọn Bake Set này"
    bl_description = "Chọn toàn bộ Mesh Low & High của Bake Set này trên Viewport (Giữ Shift để chọn cộng dồn)"
    bl_options = {'REGISTER', 'UNDO'}

    target_prefix: StringProperty()
    extend: BoolProperty(default=False)

    def invoke(self, context, event):
        self.extend = event.shift
        return self.execute(context)

    def execute(self, context):
        props = context.scene.bakeset_props
        if not self.extend:
            bpy.ops.object.select_all(action='DESELECT')

        bakesets = get_all_bakesets(context.scene)
        objs = bakesets.get(self.target_prefix, [])

        for obj in objs:
            if obj.name in context.view_layer.objects:
                obj.hide_set(False)
                obj.select_set(True)

        if objs and objs[0].name in context.view_layer.objects:
            context.view_layer.objects.active = objs[0]

        for idx, item in enumerate(props.bakeset_list):
            if item.name == self.target_prefix:
                props.bakeset_index = idx
                break

        return {'FINISHED'}


class BAKESET_OT_ListToggleHide(Operator):
    bl_idname = "bakeset.list_toggle_hide"
    bl_label = "Ẩn / Hiện Bake Set"
    bl_description = "Ẩn hoặc hiện Bake Set này trên Viewport"
    bl_options = {'REGISTER', 'UNDO'}

    target_prefix: StringProperty()

    def execute(self, context):
        bakesets = get_all_bakesets(context.scene)
        objs = bakesets.get(self.target_prefix, [])
        if not objs:
            return {'CANCELLED'}

        currently_hidden = all(o.hide_get() for o in objs)
        new_state = not currently_hidden

        for obj in objs:
            if obj.name in context.view_layer.objects:
                obj.hide_set(new_state)

        sync_bakeset_list(context.scene)
        return {'FINISHED'}


class BAKESET_OT_ListSoloItem(Operator):
    bl_idname = "bakeset.list_solo_item"
    bl_label = "Cô lập (Solo) Bake Set"
    bl_description = "Chỉ hiện duy nhất Bake Set này trong High/Low để kiểm tra, bấm lần nữa để hiện lại tất cả"
    bl_options = {'REGISTER', 'UNDO'}

    target_prefix: StringProperty()

    def execute(self, context):
        props = context.scene.bakeset_props
        bakesets = get_all_bakesets(context.scene)

        if props.solo_active_prefix == self.target_prefix:
            for prefix, objs in bakesets.items():
                for obj in objs:
                    if obj.name in context.view_layer.objects:
                        obj.hide_set(False)
            props.solo_active_prefix = ""
        else:
            for prefix, objs in bakesets.items():
                should_hide = (prefix != self.target_prefix)
                for obj in objs:
                    if obj.name in context.view_layer.objects:
                        obj.hide_set(should_hide)
            props.solo_active_prefix = self.target_prefix

        sync_bakeset_list(context.scene)
        return {'FINISHED'}


class BAKESET_OT_ShowAllSets(Operator):
    bl_idname = "bakeset.show_all_sets"
    bl_label = "Hiện tất cả"
    bl_description = "Hiện lại toàn bộ các Bake Set đang bị ẩn trong High/Low Collection"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.bakeset_props
        bakesets = get_all_bakesets(context.scene)
        for objs in bakesets.values():
            for obj in objs:
                if obj.name in context.view_layer.objects:
                    obj.hide_set(False)
        props.solo_active_prefix = ""
        sync_bakeset_list(context.scene)
        return {'FINISHED'}


class BAKESET_OT_SetAllExportChecks(Operator):
    bl_idname = "bakeset.set_all_checks"
    bl_label = "Tích chọn / Bỏ chọn tất cả"
    bl_description = "Tích chọn hoặc bỏ tích toàn bộ các Bake Set trong danh sách"

    state: BoolProperty(default=True)

    def execute(self, context):
        props = context.scene.bakeset_props
        if not props.bakeset_list:
            sync_bakeset_list(context.scene)
        for item in props.bakeset_list:
            item.export_enabled = self.state
        return {'FINISHED'}


# ==========================================
# OPERATORS: EXPLODE & COLORS
# ==========================================

class BAKESET_OT_ResetExplode(Operator):
    bl_idname = "bakeset.reset_explode"
    bl_label = "Reset về vị trí gốc (0%)"
    bl_description = "Đưa thanh trượt Explode về 0 và khôi phục toàn bộ Object về đúng tọa độ gốc"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.bakeset_props
        props.explode_factor = 0.0
        for obj in context.scene.objects:
            if "bakeset_orig_loc" in obj:
                orig = obj["bakeset_orig_loc"]
                obj.location = Vector((orig[0], orig[1], orig[2]))
                del obj["bakeset_orig_loc"]
        self.report({'INFO'}, "Đã thu toàn bộ Bake Set về vị trí gốc.")
        return {'FINISHED'}


class BAKESET_OT_RandomizeColors(Operator):
    bl_idname = "bakeset.randomize_colors"
    bl_label = "Đổi màu từng Bake Set"
    bl_description = "Phối lại bảng màu riêng biệt cho từng Bake Set trong High/Low Collection"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        bakesets = get_all_bakesets(context.scene)
        if not bakesets:
            self.report({'WARNING'}, "Chưa có Bake Set nào trong High/Low Collection!")
            return {'CANCELLED'}

        props = context.scene.bakeset_props
        props.color_seed += 1
        apply_color_to_bakeset(context.scene, target_prefix=None)
        set_viewport_color_mode(context, 'OBJECT')
        sync_bakeset_list(context.scene)

        self.report({'INFO'}, f"Đã cập nhật màu cho {len(bakesets)} Bake Set.")
        return {'FINISHED'}


class BAKESET_OT_ToggleViewportColor(Operator):
    bl_idname = "bakeset.toggle_viewport_color"
    bl_label = "Bật/Tắt Màu Bake Set"
    bl_description = "Chuyển đổi nhanh chế độ hiển thị màu trên Viewport (giữa Màu Bake Set và Màu Material)"

    def execute(self, context):
        current_mode = 'MATERIAL'
        if context.screen:
            for area in context.screen.areas:
                if area.type == 'VIEW_3D':
                    for space in area.spaces:
                        if space.type == 'VIEW_3D':
                            current_mode = space.shading.color_type
                            break

        new_mode = 'MATERIAL' if current_mode == 'OBJECT' else 'OBJECT'
        set_viewport_color_mode(context, new_mode)
        return {'FINISHED'}


# ==========================================
# SAFE EXPORT OPERATOR (WITH CRAFT UV GUARD)
# ==========================================

class BAKESET_OT_SafeExport(Operator):
    bl_idname = "bakeset.safe_export"
    bl_label = "Safe Export FBX"
    bl_description = "Xuất FBX an toàn (tự kiểm tra UV Craft lấn vùng Bake [0-1]) mà không làm hỏng Modifier"

    def _collect_collection_objects(self, context, collection, only_selected_set=None):
        valid_objs = []
        seen = set()
        if not collection:
            return valid_objs
        exportable = get_exportable_names(context)
        for obj in collection.all_objects:
            if obj.type != 'MESH' or obj.name in seen:
                continue
            if obj.name not in exportable:
                continue
            if only_selected_set is not None and obj not in only_selected_set:
                continue
            seen.add(obj.name)
            valid_objs.append(obj)
        return valid_objs

    def _run_fbx_export(self, context, objs, filepath, props):
        bpy.ops.object.select_all(action='DESELECT')
        valid_export_objs = []
        seen = set()
        for obj in objs:
            if obj.name in context.view_layer.objects and obj.name not in seen:
                seen.add(obj.name)
                obj.hide_set(False)
                obj.hide_select = False
                obj.select_set(True)
                valid_export_objs.append(obj)

        if not valid_export_objs:
            return False

        context.view_layer.objects.active = valid_export_objs[0]
        hidden_cols = reveal_collections(context, valid_export_objs)
        context.view_layer.update()

        try:
            # truyền thẳng danh sách object: Collection bị khóa chọn hay đang Local View vẫn export đủ
            with context.temp_override(selected_objects=valid_export_objs):
                bpy.ops.export_scene.fbx(
                    filepath=filepath,
                    use_selection=True,
                    object_types={'MESH'},
                    use_mesh_modifiers=props.export_apply_modifiers,
                    use_triangles=props.export_triangulate,
                    use_tspace=props.export_tangent_space,
                    mesh_smooth_type=props.export_smoothing,
                    global_scale=props.export_scale,
                    apply_unit_scale=True,
                    apply_scale_options='FBX_SCALE_NONE',
                    bake_space_transform=False,
                    add_leaf_bones=False,
                    path_mode='AUTO'
                )
        finally:
            for obj in valid_export_objs:       # select_all bỏ sót object nằm trong Collection đang ẩn
                obj.select_set(False)
            for layer_col in hidden_cols:
                layer_col.hide_viewport = True
        return True

    def _export_pair_or_combined(self, context, low_objs, high_objs, base_name, raw_dir, props, exported_log):
        mode = props.export_mode

        if mode == 'SEPARATE':
            if low_objs:
                low_path = os.path.join(raw_dir, f"{base_name}_low.fbx")
                if self._run_fbx_export(context, low_objs, low_path, props):
                    exported_log.append(f"{base_name}_low.fbx")
            if high_objs:
                high_path = os.path.join(raw_dir, f"{base_name}_high.fbx")
                if self._run_fbx_export(context, high_objs, high_path, props):
                    exported_log.append(f"{base_name}_high.fbx")

        elif mode == 'COMBINED':
            combined = list(dict.fromkeys(low_objs + high_objs))
            if combined:
                out_path = os.path.join(raw_dir, f"{base_name}.fbx")
                if self._run_fbx_export(context, combined, out_path, props):
                    exported_log.append(f"{base_name}.fbx")

        elif mode == 'LOW_ONLY':
            if low_objs:
                out_path = os.path.join(raw_dir, f"{base_name}_low.fbx")
                if self._run_fbx_export(context, low_objs, out_path, props):
                    exported_log.append(f"{base_name}_low.fbx")

        elif mode == 'HIGH_ONLY':
            if high_objs:
                out_path = os.path.join(raw_dir, f"{base_name}_high.fbx")
                if self._run_fbx_export(context, high_objs, out_path, props):
                    exported_log.append(f"{base_name}_high.fbx")

    def execute(self, context):
        props = context.scene.bakeset_props
        high_col = props.high_col
        low_col = props.low_col
        craft_col = props.craft_col

        raw_dir = bpy.path.abspath(props.export_path)
        if not raw_dir or not os.path.exists(raw_dir):
            try:
                os.makedirs(raw_dir, exist_ok=True)
            except Exception as e:
                self.report({'ERROR'}, f"Đường dẫn thư mục không hợp lệ (Hãy lưu file Blend hoặc chọn thư mục): {e}")
                return {'CANCELLED'}

        base_filename = props.export_filename.strip()
        if base_filename.lower().endswith(".fbx"):
            base_filename = base_filename[:-4]

        orig_mode = context.mode
        orig_active = context.view_layer.objects.active
        orig_selected = [obj for obj in context.view_layer.objects if obj.select_get()]
        saved_explode_factor = props.explode_factor

        orig_visibility = {}
        for obj in context.scene.objects:
            if obj.type == 'MESH' and obj.name in context.view_layer.objects:
                orig_visibility[obj.name] = (
                    obj.hide_get(),
                    obj.hide_viewport,
                    obj.hide_select,
                )

        craft_objs = []
        craft_uv_violations = []
        if props.export_include_craft and craft_col and props.export_mode != 'HIGH_ONLY':
            only_sel_craft = set(orig_selected) if props.export_target == 'VIEWPORT_SELECTED' else None
            craft_objs = self._collect_collection_objects(context, craft_col, only_sel_craft)

            # Kiểm tra UV vùng Bake [0, 1] trên các object Craft sẽ được xuất (tạm hiện ra để modifier được tính)
            hidden_craft = [o for o in craft_objs if o.hide_get()]
            for c_obj in hidden_craft:
                c_obj.hide_set(False)
            hidden_cols = reveal_collections(context, craft_objs)
            context.view_layer.update()
            depsgraph = context.evaluated_depsgraph_get()
            for c_obj in craft_objs:
                eval_obj = c_obj.evaluated_get(depsgraph)
                temp_mesh = None
                try:
                    temp_mesh = eval_obj.to_mesh()
                    is_bad, reason = _check_mesh_uv_in_01_space(temp_mesh, check_poly_straddle=True)
                    if is_bad:
                        craft_uv_violations.append((c_obj, reason))
                except Exception:
                    pass
                finally:
                    if temp_mesh is not None:
                        eval_obj.to_mesh_clear()
            for c_obj in hidden_craft:
                c_obj.hide_set(True)
            for layer_col in hidden_cols:
                layer_col.hide_viewport = True

            # Nếu phát hiện UV Craft lấn vào vùng [0, 1] và đang bật chế độ chặn xuất:
            if craft_uv_violations and props.export_block_on_craft_uv:
                if orig_mode != 'OBJECT' and context.object:
                    bpy.ops.object.mode_set(mode='OBJECT')
                bpy.ops.object.select_all(action='DESELECT')
                bad_names = []
                for bad_obj, reason in craft_uv_violations:
                    bad_obj.hide_set(False)
                    bad_obj.select_set(True)
                    bad_names.append(f"{bad_obj.name} (No UV)" if reason == 'NO_UV' else bad_obj.name)

                context.view_layer.objects.active = craft_uv_violations[0][0]
                preview_str = ", ".join(bad_names[:4])
                if len(bad_names) > 4:
                    preview_str += f", ... (+{len(bad_names) - 4})"

                self.report(
                    {'ERROR'},
                    f"ĐÃ DỪNG EXPORT! Có {len(craft_uv_violations)} object trong Craft lấn UV vào vùng Bake [0-1] (Đã chọn trên màn hình): {preview_str}"
                )
                return {'CANCELLED'}

        try:
            if orig_mode != 'OBJECT' and context.object:
                bpy.ops.object.mode_set(mode='OBJECT')

            if props.export_reset_explode and saved_explode_factor > 0.0:
                props.explode_factor = 0.0

            exported_files = []
            target = props.export_target

            if target in {'PER_SET_ALL', 'PER_SET_CHECKED', 'PER_SET_ACTIVE'}:
                if not high_col or not low_col:
                    self.report({'ERROR'}, "Vui lòng chọn đủ High Collection và Low Collection!")
                    return {'CANCELLED'}

                sync_bakeset_list(context.scene)
                detailed_sets = get_all_bakesets_detailed(context.scene)

                if not detailed_sets:
                    self.report({'WARNING'}, "Chưa có Bake Set nào trong High/Low Collection để xuất!")
                    return {'CANCELLED'}

                target_prefixes = []
                if target == 'PER_SET_ALL':
                    target_prefixes = sorted(detailed_sets.keys())
                elif target == 'PER_SET_CHECKED':
                    target_prefixes = [item.name for item in props.bakeset_list if item.export_enabled and item.name in detailed_sets]
                elif target == 'PER_SET_ACTIVE':
                    if 0 <= props.bakeset_index < len(props.bakeset_list):
                        act_name = props.bakeset_list[props.bakeset_index].name
                        if act_name in detailed_sets:
                            target_prefixes = [act_name]

                if not target_prefixes:
                    self.report({'WARNING'}, "Không có Bake Set nào được chọn để xuất!")
                    return {'CANCELLED'}

                exportable = get_exportable_names(context)
                for prefix in target_prefixes:
                    low_objs = [o for o in detailed_sets[prefix]['LOW'] if o.name in exportable]
                    high_objs = [o for o in detailed_sets[prefix]['HIGH'] if o.name in exportable]
                    if not low_objs and not high_objs:
                        continue

                    if craft_objs and props.export_mode in {'SEPARATE', 'COMBINED', 'LOW_ONLY'}:
                        if props.craft_per_set_mode == 'ALL_CRAFT':
                            low_objs = list(dict.fromkeys(low_objs + craft_objs))
                        elif props.craft_per_set_mode == 'MATCH_PREFIX':
                            matched_craft = [
                                o for o in craft_objs
                                if extract_bakeset_prefix(o.name) == prefix or o.name.lower().startswith(prefix.lower())
                            ]
                            low_objs = list(dict.fromkeys(low_objs + matched_craft))

                    if props.export_use_prefix_for_sets and base_filename:
                        set_export_name = f"{base_filename}_{prefix}"
                    else:
                        set_export_name = prefix

                    self._export_pair_or_combined(
                        context, low_objs, high_objs, set_export_name, raw_dir, props, exported_files
                    )

                if craft_objs and props.craft_per_set_mode == 'SEPARATE_CRAFT' and props.export_mode != 'HIGH_ONLY':
                    craft_export_name = f"{base_filename}_craft" if base_filename else "craft"
                    craft_path = os.path.join(raw_dir, f"{craft_export_name}.fbx")
                    if self._run_fbx_export(context, craft_objs, craft_path, props):
                        exported_files.append(f"{craft_export_name}.fbx")

            else:
                if props.export_mode in {'SEPARATE', 'COMBINED', 'HIGH_ONLY'} and not high_col:
                    self.report({'ERROR'}, "Chưa chọn High Collection!")
                    return {'CANCELLED'}
                if props.export_mode in {'SEPARATE', 'COMBINED', 'LOW_ONLY'} and not low_col:
                    self.report({'ERROR'}, "Chưa chọn Low Collection!")
                    return {'CANCELLED'}

                only_selected = set(orig_selected) if target == 'VIEWPORT_SELECTED' else None
                low_objs = self._collect_collection_objects(context, low_col, only_selected)
                high_objs = self._collect_collection_objects(context, high_col, only_selected)

                if craft_objs:
                    low_objs = list(dict.fromkeys(low_objs + craft_objs))

                out_name = base_filename if base_filename else "export_mesh"
                self._export_pair_or_combined(
                    context, low_objs, high_objs, out_name, raw_dir, props, exported_files
                )

            if not exported_files:
                self.report({'WARNING'}, "Không có Mesh nào hợp lệ được xuất!")
                return {'CANCELLED'}

            craft_msg = f" (Đã gộp {len(craft_objs)} mesh Craft vào Low)" if craft_objs else ""
            if craft_uv_violations:
                bad_list = ", ".join(o.name for o, _ in craft_uv_violations[:3])
                self.report(
                    {'WARNING'},
                    f"Đã xuất {len(exported_files)} file FBX, NHƯNG có {len(craft_uv_violations)} object Craft lấn UV [0-1]: {bad_list}!"
                )
            else:
                self.report({'INFO'}, f"Đã xuất {len(exported_files)} file FBX thành công!{craft_msg}")

        except Exception as e:
            self.report({'ERROR'}, f"Lỗi khi xuất FBX: {str(e)}")
            return {'CANCELLED'}

        finally:
            if props.export_reset_explode and saved_explode_factor > 0.0:
                props.explode_factor = saved_explode_factor

            for obj_name, (h_view, h_vp, h_sel) in orig_visibility.items():
                if obj_name in context.view_layer.objects:
                    obj = context.view_layer.objects[obj_name]
                    obj.hide_viewport = h_vp
                    obj.hide_set(h_view)
                    obj.hide_select = h_sel

            bpy.ops.object.select_all(action='DESELECT')
            for obj in orig_selected:
                if obj.name in context.view_layer.objects and not obj.hide_get():
                    obj.select_set(True)
            if orig_active and orig_active.name in context.view_layer.objects:
                context.view_layer.objects.active = orig_active
            if orig_mode != 'OBJECT' and context.object:
                try:
                    bpy.ops.object.mode_set(mode=orig_mode.split('_')[0])
                except Exception:
                    pass

        return {'FINISHED'}


# ==========================================
# UI PANEL
# ==========================================

class BAKESET_PT_MainPanel(Panel):
    bl_label = "Bake Set Manager"
    bl_idname = "BAKESET_PT_main_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Bake Set'

    def draw(self, context):
        layout = self.layout
        props = context.scene.bakeset_props

        # Quét nhanh UV của Craft Collection để hiển thị cảnh báo trực tiếp
        craft_violations = []
        if props.craft_col:
            craft_violations = scan_craft_uv_violations(context, props.craft_col, use_evaluated=False)

        # 1. COLLECTIONS
        box = layout.box()
        box.label(text="1. Collections", icon='OUTLINER_COLLECTION')
        col = box.column(align=True)
        col.prop(props, "low_col", text="Low")
        col.prop(props, "high_col", text="High")
        col.separator(factor=0.4)
        col.prop(props, "craft_col", text="Craft (Kèm Low)", icon='HOME')

        if props.craft_col:
            col.separator(factor=0.4)
            if craft_violations:
                warn_box = col.box()
                warn_col = warn_box.column(align=True)
                warn_row = warn_col.row(align=True)
                warn_row.alert = True
                warn_row.label(text=f"CẢNH BÁO: {len(craft_violations)} mesh Craft lấn UV [0-1]!", icon='ERROR')

                names_preview = ", ".join(o.name for o, _ in craft_violations[:3])
                if len(craft_violations) > 3:
                    names_preview += f" (+{len(craft_violations) - 3})"
                warn_col.label(text=f"Lỗi: {names_preview}", icon='UV')

                btn_row = warn_col.row(align=True)
                btn_row.alert = True
                btn_row.scale_y = 1.2
                btn_row.operator("bakeset.check_craft_uv", icon='RESTRICT_SELECT_OFF', text="Chọn các Object Craft lỗi UV")
            else:
                ok_row = col.row(align=True)
                ok_row.operator("bakeset.check_craft_uv", icon='CHECKMARK', text="UV Craft An toàn (Kiểm tra lại)")

        layout.separator(factor=0.3)

        # 2. CREATE, SMART AUTO & MOVE BAKE SET
        box = layout.box()
        box.label(text="2. Tạo & Chuyển Bake Set", icon='SORTALPHA')
        col = box.column(align=True)
        col.prop(props, "bakeset_name", text="Name")
        col.prop(props, "auto_increment")
        col.prop(props, "sync_mesh_data")
        col.prop(props, "auto_color")

        col.separator(factor=0.5)
        row = col.row(align=True)
        row.scale_y = 1.3
        row.operator("bakeset.create_set", icon='ADD', text="Create Bake Set (Thủ công)")

        col.separator(factor=0.7)
        auto_box = col.box()
        auto_col = auto_box.column(align=True)
        auto_col.label(text="Tự động gom cặp thông minh (Floater):", icon='SHADERFX')
        auto_col.prop(props, "auto_scope", text="Phạm vi")
        auto_col.prop(props, "auto_low_mode", text="Chế độ")
        if props.auto_low_mode == 'OVERLAP_CLUSTER':
            auto_col.prop(props, "auto_low_cluster_dist", text="Ngưỡng chạm Low")
        auto_col.prop(props, "auto_floater_dist", text="Bán kính hút Floater")
        auto_col.separator(factor=0.4)
        btn_auto = auto_col.row(align=True)
        btn_auto.scale_y = 1.35
        btn_auto.operator("bakeset.smart_auto_set", icon='AUTO', text="Smart Auto Bake Set")

        col.separator(factor=0.6)
        row = col.row(align=True)
        row.operator("bakeset.move_to_active", icon='FORWARD', text="Move to Active Object")
        row.operator("bakeset.select_same_set", icon='RESTRICT_SELECT_OFF', text="Select Same Set")

        layout.separator(factor=0.3)

        # 3. BAKE SET UILIST
        box = layout.box()
        header_row = box.row(align=True)
        header_row.label(text=f"3. Danh sách Bake Set ({len(props.bakeset_list)})", icon='LINENUMBERS_ON')
        header_row.operator("bakeset.refresh_list", text="", icon='FILE_REFRESH')

        box.template_list(
            "BAKESET_UL_List", "",
            props, "bakeset_list",
            props, "bakeset_index",
            rows=5
        )

        list_tools = box.column(align=True)
        row_t1 = list_tools.row(align=True)
        op_all = row_t1.operator("bakeset.set_all_checks", text="Tích hết", icon='CHECKBOX_HLT')
        op_all.state = True
        op_none = row_t1.operator("bakeset.set_all_checks", text="Bỏ tích", icon='CHECKBOX_DEHLT')
        op_none.state = False
        row_t1.operator("bakeset.show_all_sets", text="Hiện tất cả", icon='HIDE_OFF')

        list_tools.separator(factor=0.4)
        row_t2 = list_tools.row(align=True)
        row_t2.scale_y = 1.15
        row_t2.operator("bakeset.move_to_list_set", icon='IMPORT', text="Gán Mesh đang chọn vào dòng này")

        layout.separator(factor=0.3)

        # 4. LIVE EXPLODE SLIDER & VIEWPORT COLOR
        box = layout.box()
        box.label(text="4. Quan sát: Bung & Màu sắc", icon='VIEW3D')
        col = box.column(align=True)

        slider_row = col.row(align=True)
        slider_row.scale_y = 1.3
        slider_row.prop(props, "explode_factor", text="Trượt Bung", slider=True)
        if props.explode_factor > 0.0:
            slider_row.operator("bakeset.reset_explode", text="", icon='LOOP_BACK')

        col.separator(factor=0.4)
        split = col.split(factor=0.55, align=True)
        split.prop(props, "explode_distance", text="Cách")
        split.prop(props, "explode_axis", text="")

        col.separator(factor=0.6)
        row_col = col.row(align=True)
        row_col.operator("bakeset.randomize_colors", icon='COLOR', text="Đổi màu mới")
        row_col.operator("bakeset.toggle_viewport_color", icon='SHADING_SOLID', text="Bật/Tắt màu")

        layout.separator(factor=0.3)

        # 5. SAFE EXPORT
        box = layout.box()
        box.label(text="5. Safe FBX Exporter", icon='EXPORT')
        col = box.column(align=True)
        col.prop(props, "export_path", text="Folder")
        col.prop(props, "export_target", text="Kiểu xuất")
        col.prop(props, "export_mode", text="Chế độ")

        if props.export_target in {'PER_SET_ALL', 'PER_SET_CHECKED', 'PER_SET_ACTIVE'}:
            col.separator(factor=0.4)
            col.prop(props, "export_use_prefix_for_sets")
            if props.export_use_prefix_for_sets:
                col.prop(props, "export_filename", text="Prefix")
        else:
            col.prop(props, "export_filename", text="File Name")

        if props.craft_col:
            col.separator(factor=0.5)
            craft_box = col.box()
            craft_col_ui = craft_box.column(align=True)
            craft_col_ui.prop(props, "export_include_craft", icon='HOME')
            if props.export_include_craft:
                craft_col_ui.prop(props, "export_block_on_craft_uv")
                if props.export_target in {'PER_SET_ALL', 'PER_SET_CHECKED', 'PER_SET_ACTIVE'}:
                    craft_col_ui.prop(props, "craft_per_set_mode", text="Gộp Craft")
                if craft_violations:
                    alert_row = craft_col_ui.row(align=True)
                    alert_row.alert = True
                    alert_row.operator(
                        "bakeset.check_craft_uv",
                        icon='ERROR',
                        text=f"Đang có {len(craft_violations)} mesh Craft lấn UV [0-1]!"
                    )

        col.separator(factor=0.6)
        sub_box = col.box()
        sub_col = sub_box.column(align=True)
        sub_col.label(text="FBX Settings (Non-Destructive):")
        sub_col.prop(props, "export_reset_explode")
        sub_col.prop(props, "export_apply_modifiers")
        sub_col.prop(props, "export_triangulate")
        sub_col.prop(props, "export_tangent_space")
        sub_col.prop(props, "export_smoothing")
        sub_col.prop(props, "export_scale")

        col.separator(factor=0.6)
        row = col.row(align=True)
        row.scale_y = 1.45
        row.operator("bakeset.safe_export", icon='CHECKMARK', text="Export FBX")


# ==========================================
# REGISTRATION
# ==========================================

classes = (
    BAKESET_PG_Item,
    BAKESET_PG_Settings,
    BAKESET_UL_List,
    BAKESET_OT_CheckCraftUV,
    BAKESET_OT_RefreshList,
    BAKESET_OT_SmartAutoBakeSet,
    BAKESET_OT_CreateBakeSet,
    BAKESET_OT_MoveToActiveSet,
    BAKESET_OT_MoveToListSet,
    BAKESET_OT_SelectSameBakeSet,
    BAKESET_OT_ListSelectItem,
    BAKESET_OT_ListToggleHide,
    BAKESET_OT_ListSoloItem,
    BAKESET_OT_ShowAllSets,
    BAKESET_OT_SetAllExportChecks,
    BAKESET_OT_ResetExplode,
    BAKESET_OT_RandomizeColors,
    BAKESET_OT_ToggleViewportColor,
    BAKESET_OT_SafeExport,
    BAKESET_PT_MainPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.bakeset_props = PointerProperty(type=BAKESET_PG_Settings)


def unregister():
    del bpy.types.Scene.bakeset_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()