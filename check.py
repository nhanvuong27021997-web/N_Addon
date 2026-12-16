bl_info = {
    "name": "Mesh Doctor - Topology & UV Checker",
    "author": "AI Assistant",
    "version": (1, 4, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar (N-Panel) > Mesh Doctor",
    "description": "Kiểm tra, chọn và sửa nhanh lỗi Topology (Maya Cleanup) & UV trên mọi object đang chọn",
    "category": "Mesh",
}

import importlib.util
import math
import os

import bmesh
import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree

# (mã, tên, mô tả, icon, mức độ): 'ERROR' = đỏ, phải sửa; 'WARN' = vàng, cần biết, không chắc là lỗi
CHECK_TYPES = [
    ("UNWELD", "Unweld (cùng khối)", "Đỉnh trùng vị trí của cùng 1 khối nhưng chưa weld", "VERTEXSEL", 'ERROR'),
    ("UNWELD_BLOCK", "Trùng điểm (khác khối)", "Đỉnh trùng vị trí nhưng thuộc 2 khối khác nhau: không được weld, có thể nhích nhẹ ra", "VERTEXSEL", 'WARN'),
    ("MAYA_NON_MANIFOLD", "Non-Manifold (Maya)", "Chuẩn Maya: cạnh >= 3 mặt, đỉnh thắt nơ (bowtie), 2 mặt kề ngược normal", "ERROR", 'ERROR'),
    ("LAMINA", "Lamina Faces (Maya)", "Các mặt chồng khít lên nhau dùng chung toàn bộ đỉnh", "MOD_SOLIDIFY", 'ERROR'),
    ("NON_MANIFOLD", "Open / Non-Manifold (3D Print)", "Chuẩn Blender: tính cả cạnh biên hở (boundary) cho khối in 3D", "MESH_CUBE", 'ERROR'),
    ("LOOSE", "Loose Geometry", "Đỉnh/cạnh rời rạc không tạo thành mặt", "STICKY_UVS_DISABLE", 'ERROR'),
    ("INTERIOR", "Interior Faces", "Mặt nằm khuất trong lòng khối, kể cả nhiều lớp chồng nhau hoặc có góc chưa weld vào vỏ", "FACESEL", 'ERROR'),
    ("NGONS", "N-Gons (>4 cạnh)", "Mặt có nhiều hơn 4 cạnh", "MOD_DECIM", 'ERROR'),
    ("CONCAVE", "Concave Faces", "Mặt bị lõm (có góc trong > 180 độ) hoặc tự cắt chính nó", "MOD_WAVE", 'ERROR'),
    ("ZERO_FACE", "Zero Area Faces", "Mặt bị ép dẹt, bề ngang gần bằng 0", "FULLSCREEN_EXIT", 'ERROR'),
    ("ZERO_EDGE", "Zero Length Edges", "Cạnh có độ dài gần bằng 0", "SHORTDISPLAY", 'ERROR'),
    ("UV_STRETCH", "UV Stretch (Bị giãn)", "Mặt có UV bị kéo giãn góc hoặc sai lệch tỷ lệ cạnh so với 3D", "MOD_UVPROJECT", 'ERROR'),
    ("UV_COMPRESS", "UV Compress (Bị nén)", "Mặt có diện tích UV bị bóp quá nhỏ so với mật độ trung bình hoặc bằng 0", "FULLSCREEN_EXIT", 'ERROR'),
    ("UV_FLIPPED", "UV Flipped (Lật ngược)", "Mặt có UV bị lật ngược mặt trái (gây lỗi khi Bake Normal)", "UV_SYNC_SELECT", 'ERROR'),
]
UV_TYPES = {"UV_STRETCH", "UV_COMPRESS", "UV_FLIPPED"}
CONCAVE_SIN = math.sin(math.radians(0.05))      # lõm ít hơn mức này coi là thẳng
TAU = math.tau


class MESHDOCTOR_Properties(bpy.types.PropertyGroup):
    merge_dist: bpy.props.FloatProperty(
        name="Merge Distance",
        description="Khoảng cách tối đa để coi 2 đỉnh là trùng nhau (Unweld)",
        default=0.0001,
        min=0.000001,
        max=0.1,
        precision=5,
        step=0.01
    )
    nudge_dist: bpy.props.FloatProperty(
        name="Khoảng nhích",
        description="Nút Nhích ra: dịch các điểm trùng của khối nhỏ hơn lùi vào trong chính nó chừng này. "
                    "Nhỏ hơn Merge Distance thì tự nâng lên vừa đủ để hết trùng",
        default=0.0005,
        min=0.000001,
        max=1.0,
        precision=5,
        step=0.01
    )
    zero_threshold: bpy.props.FloatProperty(
        name="Zero Threshold",
        description="Bề ngang mặt / độ dài cạnh từ mức này trở xuống bị coi là bằng 0",
        default=0.00001,
        min=0.0000001,
        max=0.01,
        precision=6
    )
    uv_stretch_limit: bpy.props.FloatProperty(
        name="UV Stretch Limit",
        description="Ngưỡng báo lỗi kéo giãn UV (càng nhỏ kiểm tra càng khắt khe)",
        default=0.25,
        min=0.05,
        max=0.95,
        precision=2,
        subtype='FACTOR'
    )
    uv_compress_limit: bpy.props.FloatProperty(
        name="UV Compress Limit",
        description="Ngưỡng báo lỗi nén UV (báo lỗi khi mật độ UV/3D thấp hơn tỷ lệ này so với trung bình)",
        default=0.30,
        min=0.01,
        max=0.90,
        precision=2,
        subtype='FACTOR'
    )

    # Kết quả lần quét gần nhất (-1 = chưa quét)
    scan_objects: bpy.props.IntProperty(default=0)
    scan_bad: bpy.props.IntProperty(default=0)
    count_UNWELD: bpy.props.IntProperty(default=-1)
    count_UNWELD_BLOCK: bpy.props.IntProperty(default=-1)
    count_MAYA_NON_MANIFOLD: bpy.props.IntProperty(default=-1)
    count_LAMINA: bpy.props.IntProperty(default=-1)
    count_NON_MANIFOLD: bpy.props.IntProperty(default=-1)
    count_LOOSE: bpy.props.IntProperty(default=-1)
    count_INTERIOR: bpy.props.IntProperty(default=-1)
    count_NGONS: bpy.props.IntProperty(default=-1)
    count_CONCAVE: bpy.props.IntProperty(default=-1)
    count_ZERO_FACE: bpy.props.IntProperty(default=-1)
    count_ZERO_EDGE: bpy.props.IntProperty(default=-1)
    count_UV_STRETCH: bpy.props.IntProperty(default=-1)
    count_UV_COMPRESS: bpy.props.IntProperty(default=-1)
    count_UV_FLIPPED: bpy.props.IntProperty(default=-1)


# -------------------------------------------------------------------
# OBJECT & MODE
# -------------------------------------------------------------------
def target_objects(context):
    """Các object mesh cần xử lý: đang Edit Mode thì lấy mọi object đang sửa, không thì mọi object đang chọn."""
    objects = context.view_layer.objects
    active = objects.active
    if context.mode == 'EDIT_MESH':
        found = [o for o in objects if o.type == 'MESH' and o.mode == 'EDIT']
    else:
        found = [o for o in objects if o.type == 'MESH' and o.select_get()]
        if not found and active and active.type == 'MESH':
            found = [active]
    found.sort(key=lambda o: o != active)
    unique = {}
    for o in found:
        if not o.data.library:
            unique.setdefault(o.data.name_full, o)      # object dùng chung mesh chỉ tính 1 lần
    return list(unique.values())


def enter_edit_mode(context):
    """Đưa mọi object cần xử lý vào Edit Mode cùng lúc."""
    objs = target_objects(context)
    if not objs:
        return []
    if context.mode != 'EDIT_MESH':
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        if context.view_layer.objects.active not in objs:
            context.view_layer.objects.active = objs[0]
        bpy.ops.object.mode_set(mode='EDIT')
    return [o for o in objs if o.mode == 'EDIT']


class _Work:
    """Bản sao bmesh để kiểm tra: không đụng tới vùng chọn, phần đang ẩn hay mode của user."""

    def __init__(self, obj):
        me = obj.data
        if me.is_editmode:
            self.bm = bmesh.from_edit_mesh(me).copy()
        else:
            self.bm = bmesh.new()
            self.bm.from_mesh(me)
        bm = self.bm
        bm.normal_update()
        for seq in (bm.verts, bm.edges, bm.faces):
            seq.ensure_lookup_table()
            seq.index_update()
        self.overlap = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.bm.free()


# -------------------------------------------------------------------
# KHỐI & CẠNH NHIỀU MẶT
# -------------------------------------------------------------------
def face_regions(bm):
    """Chia mặt thành các mảnh liền nhau qua cạnh đúng 2 mặt. Trả về (mảnh của từng mặt, danh sách mặt từng mảnh)."""
    region = [-1] * len(bm.faces)
    members = []
    for start in bm.faces:
        if region[start.index] >= 0:
            continue
        idx = len(members)
        region[start.index] = idx
        faces = [start]
        for f in faces:
            for loop in f.loops:
                other = loop.link_loop_radial_next
                if other is not loop and other.link_loop_radial_next is loop and region[other.face.index] < 0:
                    region[other.face.index] = idx
                    faces.append(other.face)
        members.append(faces)
    return region, members


def is_flipped_edge(edge):
    """Cạnh 2 mặt mà 2 mặt quay normal ngược phía nhau."""
    loops = edge.link_loops
    return len(loops) == 2 and loops[0].vert == loops[1].vert


def vertex_fans(vert, linked=None):
    """Chia các mặt quanh đỉnh thành từng cụm liền nhau qua cạnh. linked(cạnh) = các cặp mặt được coi là liền ở cạnh > 2 mặt."""
    faces = list(vert.link_faces)
    parent = {f: f for f in faces}

    def find(f):
        while parent[f] is not f:
            parent[f] = f = parent[parent[f]]
        return f

    for e in vert.link_edges:
        around = e.link_faces
        if len(around) == 2:
            parent[find(around[0])] = find(around[1])
        elif len(around) > 2:
            for a, b in (linked(e) if linked else [(around[0], f) for f in around[1:]]):
                parent[find(a)] = find(b)
    fans = {}
    for f in faces:
        fans.setdefault(find(f), []).append(f)
    return list(fans.values())


def is_bowtie(vert):
    return len(vert.link_faces) > 1 and len(vertex_fans(vert)) > 1


def edge_spokes(edge):
    """Các mặt quanh cạnh: [(mặt, góc, chiều)]. chiều +1 = pháp tuyến chỉ về phía góc tăng."""
    v0, v1 = edge.verts
    axis = (v1.co - v0.co).normalized()
    spokes = []
    u = w = None
    for loop in edge.link_loops:
        sign = 1 if loop.vert == v0 else -1
        inward = loop.face.normal.cross(axis * sign)
        if inward.length_squared < 1e-12:
            spokes.append((loop.face, 0.0, sign))
            continue
        inward.normalize()
        if u is None:
            u, w = inward, axis.cross(inward)
        spokes.append((loop.face, math.atan2(inward.dot(w), inward.dot(u)) % TAU, sign))
    return spokes


def front_sector(a, b):
    """(góc bắt đầu, độ rộng) của khoảng không trước pháp tuyến giữa 2 mặt cùng chiều; None nếu 2 mặt ngược chiều."""
    if a[2] == b[2]:
        return None
    if a[2] < 0:
        a, b = b, a
    return a[1], (b[1] - a[1]) % TAU


def in_sector(spoke, sector):
    d = (spoke[1] - sector[0]) % TAU
    return 1e-4 < d < sector[1] - 1e-4


def pair_faces(edge, region, opened):
    """Cạnh > 2 mặt: ghép từng cặp mặt thuộc cùng 1 khối, mặt thừa (vây, vách trong) đứng riêng."""
    spokes = edge_spokes(edge)
    odd = len(spokes) % 2
    options = []
    for i, a in enumerate(spokes):
        for j in range(i + 1, len(spokes)):
            b = spokes[j]
            others = [s for k, s in enumerate(spokes) if k != i and k != j]
            gap = abs(a[1] - b[1]) % TAU
            gap = min(gap, TAU - gap)
            if gap < 0.005:
                continue                                        # 2 mặt chồng lên nhau
            sector = front_sector(a, b)
            if sector:
                inside = sum(in_sector(s, sector) for s in others)
                # số lẻ: có vách bên trong → vỏ là cặp có phía trước trống; số chẵn: nhiều khối → cặp có phía sau trống
                empty = inside == 0 if odd else inside == len(others)
                solid = TAU - sector[1]
            else:
                empty, solid = False, gap
            ra, rb = region[a[0].index], region[b[0].index]
            options.append((ra != rb, (ra in opened) + (rb in opened), sector is None, not empty,
                            abs(solid - math.pi) if odd else solid, i, j))
    used, pairs = set(), []
    for *_score, i, j in sorted(options):
        if i not in used and j not in used:
            used.update((i, j))
            pairs.append((spokes[i][0], spokes[j][0]))
    return pairs


# -------------------------------------------------------------------
# UNWELD: CÙNG KHỐI (ĐỎ) / KHÁC KHỐI (VÀNG)
# -------------------------------------------------------------------
_smart_merge = {"stamp": None, "mod": None}


def smart_merge():
    """Lõi nhận diện khối của Smart Merge (smart_merge.py nằm cạnh file này hoặc trong scripts/addons)."""
    places = [os.path.dirname(os.path.abspath(__file__))]
    places += [os.path.join(p, "addons") for p in bpy.utils.script_paths() if p]
    places.append(bpy.utils.user_resource('SCRIPTS', path="addons"))
    for folder in places:
        path = os.path.join(folder, "smart_merge.py")
        if not os.path.isfile(path):
            continue
        stamp = path, os.stat(path).st_mtime
        if _smart_merge["stamp"] != stamp:
            # nạp thành module riêng, không lẫn với addon Smart Merge đang bật
            spec = importlib.util.spec_from_file_location("_mesh_doctor_smart_merge", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _smart_merge.update(stamp=stamp, mod=mod)
        return _smart_merge["mod"]
    return None


class _Overlap:
    """groups: các nhóm đỉnh cần weld (cùng khối). pairs: các cặp đỉnh trùng nhau nhưng không được weld."""

    def __init__(self, bm, dist):
        for v in bm.verts:
            v.hide = False
            v.select = True
        for e in bm.edges:
            e.hide = False
        core = smart_merge()
        self.groups = core.find_weld_groups(bm, dist) if core else []
        for seq in (bm.verts, bm.edges, bm.faces):
            seq.ensure_lookup_table()
        self.group_of = {i: g for g, group in enumerate(self.groups) for i in group}
        kd = KDTree(len(bm.verts))
        for v in bm.verts:
            kd.insert(v.co, v.index)
        kd.balance()
        self.pairs = []
        for v in bm.verts:
            i = v.index
            for _co, j, _d in kd.find_range(v.co, dist):
                if j <= i or self.group_of.get(i, -1) == self.group_of.get(j, -2):
                    continue
                if not set(v.link_faces).isdisjoint(bm.verts[j].link_faces):
                    continue                            # 2 góc của 1 mặt bị ép dẹt: mục Zero Area lo
                self.pairs.append((i, j))


def get_overlap(work, props):
    if work.overlap is None:
        work.overlap = _Overlap(work.bm, props.merge_dist)
    return work.overlap


# -------------------------------------------------------------------
# HÀM HỖ TRỢ PHÂN TÍCH MESH & UV
# -------------------------------------------------------------------
def is_face_concave(face):
    """Có góc trong > 180 độ khi nhìn theo hướng mặt, hoặc mặt tự cắt. So theo góc nên đúng với mọi kích thước mesh."""
    if len(face.verts) < 4:
        return False
    points = [l.vert.co for l in face.loops]
    noise = max(max(abs(c) for c in p) for p in points) * 2.4e-7       # sai số của tọa độ float
    edges = []
    for i, p in enumerate(points):
        d = p - points[i - 1]
        length = d.length
        if length > noise and length > 1e-12:
            edges.append((d / length, length))
    if len(edges) < 4:
        return False
    turns = [(edges[i - 1][0].cross(e[0]), min(edges[i - 1][1], e[1])) for i, e in enumerate(edges)]
    normal = face.normal
    if normal.length_squared < 0.5:             # 2 nửa triệt tiêu nhau: chỉ có mặt tự cắt hoặc mặt dẹt
        normal = max((t for t, _l in turns), key=lambda t: t.length_squared)
        if normal.length < 1e-3:
            return False
        normal = normal.normalized()
    if any(t.dot(normal) < -max(CONCAVE_SIN, noise / short) for t, short in turns):
        return True
    if len(edges) < 5:
        return False
    # hình sao: góc nào cũng rẽ cùng chiều nhưng đi hơn 1 vòng → tự cắt
    total = sum(math.atan2(t.dot(normal), edges[i - 1][0].dot(edges[i][0])) for i, (t, _short) in enumerate(turns))
    return total > 3.0 * math.pi


def is_face_flat(face, limit):
    """Mọi đỉnh nằm trên 1 đường thẳng (bề ngang <= limit)."""
    points = [v.co for v in face.verts]
    a = max(points, key=lambda p: (p - points[0]).length_squared)
    b = max(points, key=lambda p: (p - a).length_squared)
    line = b - a
    if line.length <= limit:
        return True
    if face.calc_area() > limit * line.length * len(points):
        return False
    line.normalize()
    return all((p - a).cross(line).length <= limit for p in points)


def find_lamina_faces(bm):
    """Các nhóm mặt dùng chung đúng 1 bộ đỉnh."""
    same = {}
    for f in bm.faces:
        same.setdefault(frozenset(v.index for v in f.verts), []).append(f)
    return [faces for faces in same.values() if len(faces) > 1]


def find_maya_non_manifold(bm):
    """Cạnh >= 3 mặt, cạnh có 2 mặt ngược normal, và đỉnh thắt nơ (không tính đỉnh đã nằm trên cạnh lỗi)."""
    edges = [e for e in bm.edges if len(e.link_faces) > 2 or is_flipped_edge(e)]
    on_edge = {v for e in edges for v in e.verts}
    return [v for v in bm.verts if v not in on_edge and is_bowtie(v)], edges


def find_open(bm):
    edges = [e for e in bm.edges if len(e.link_faces) != 2 or is_flipped_edge(e)]
    on_edge = {v for e in edges for v in e.verts}
    return [v for v in bm.verts if v not in on_edge and (not v.link_edges or is_bowtie(v))], edges


# -------------------------------------------------------------------
# INTERIOR FACES
# Mỗi mặt có 2 phía: trước = 2i, sau = 2i + 1. Đi vòng quanh từng cạnh, 2 phía nhìn thẳng vào nhau thuộc cùng 1 khoang
# → không gian quanh mesh chia thành các khoang. Mặt có cả 2 phía đều là khoang khuất = mặt nằm trong lòng khối.
# Đỉnh trùng vị trí được tính là 1 (chỉ để tính, không sửa mesh) nên mặt chồng nhau, chưa weld hết góc vẫn được thấy.
# -------------------------------------------------------------------
SAME_ANGLE = 0.005          # 2 mặt quanh 1 cạnh lệch góc ít hơn mức này = chồng khít lên nhau


class _Sets:
    """Gộp nhóm (union-find)."""

    def __init__(self, count):
        self.parent = list(range(count))

    def find(self, i):
        parent = self.parent
        while parent[i] != i:
            parent[i] = i = parent[parent[i]]
        return i

    def join(self, a, b):
        self.parent[self.find(a)] = self.find(b)

    def roots(self):
        return [self.find(i) for i in range(len(self.parent))]


def join_positions(bm, overlap):
    """(đỉnh → vị trí, đỉnh → đỉnh sau khi weld đúng khối)"""
    place, weld = _Sets(len(bm.verts)), _Sets(len(bm.verts))
    for group in overlap.groups:
        first, *rest = group
        for i in rest:
            place.join(i, first)
            weld.join(i, first)
    for a, b in overlap.pairs:
        place.join(a, b)
    return place.roots(), weld.roots()


def edges_by_place(bm, corners):
    """{(vị trí, vị trí): [(mặt, chiều đi)]}. corners: vị trí từng góc của mỗi mặt."""
    around = {}
    for f in bm.faces:
        ids = corners[f.index]
        a = ids[-1]
        for b in ids:
            if a != b:
                around.setdefault((a, b) if a < b else (b, a), []).append((f, 1 if a < b else -1))
            a = b
    return around


def split_long_edges(around, co, crowded, dist):
    """Mặt rời có cạnh dài nằm đè lên cạnh đã chia nhỏ của vỏ (hoặc ngược lại): chia cạnh dài theo đúng các điểm đó."""
    hanging = {}
    free = [key for key, uses in around.items() if len(uses) == 1]
    for key in free:
        for p in key:
            hanging[p] = hanging.get(p, 0) + 1
    crowded = crowded | {p for p, n in hanging.items() if n > 2}
    free = [key for key in free if key[0] in crowded or key[1] in crowded]
    if not free:
        return
    near = {}
    for a, b in around:
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)

    def ahead(a, b):
        """Các điểm nối với a, nằm trên tia a → b: [(khoảng cách, điểm)]"""
        line = co[b] - co[a]
        size = line.length
        if size <= dist:
            return []
        line /= size
        found = []
        for p in near[a]:
            d = co[p] - co[a]
            t = d.dot(line)
            if t > dist and (d - line * t).length <= max(dist, t * 1e-5):
                found.append((t, p))
        return sorted(found)

    long = set(free)
    for a, b in free:
        for p, q in ((a, b), (b, a)):
            long.update((p, r) if p < r else (r, p) for _t, r in ahead(p, q))
    for key in long:
        a, b = key
        chain = [a]
        while chain[-1] != b and len(chain) < 1000:
            step = ahead(chain[-1], b)
            if not step:
                break
            chain.append(step[0][1])
        if chain[-1] != b or len(chain) < 3:
            continue
        for f, sign in around.pop(key):
            for p, q in zip(chain, chain[1:]):
                around.setdefault((p, q) if p < q else (q, p), []).append((f, sign if p < q else -sign))


def radial_groups(key, uses, co):
    """Các mặt quanh 1 cạnh xếp theo góc: [(góc, [(mặt, normal quay về phía góc tăng?)])]. Mặt chồng khít lên nhau chung 1 nhóm.
    Trả về thêm hàm đo góc của 1 hướng bất kỳ quanh cạnh đó."""
    axis = (co[key[1]] - co[key[0]]).normalized()
    u = axis.orthogonal().normalized()
    w = axis.cross(u)
    spokes = []
    for f, sign in uses:
        inward = f.normal.cross(axis * sign)
        if inward.length_squared > 1e-12:                           # mặt dẹt không có hướng → bỏ qua
            spokes.append((math.atan2(inward.dot(w), inward.dot(u)) % TAU, f.index, sign > 0))
    spokes.sort()
    groups = []
    for angle, index, up in spokes:
        if groups and angle - groups[-1][0] < SAME_ANGLE:
            groups[-1][1].append((index, up))
        else:
            groups.append((angle, [(index, up)]))
    if len(groups) > 1 and groups[0][0] + TAU - groups[-1][0] < SAME_ANGLE:
        groups[0][1].extend(groups.pop()[1])
    return groups, lambda d: math.atan2(d.dot(w), d.dot(u)) % TAU


def side_up(face):
    """Phía của mặt nhìn về hướng góc tăng."""
    return 2 * face[0] + (not face[1])


def side_down(face):
    return 2 * face[0] + face[1]


def is_same_spot(a, b, corners):
    """2 mặt áp lưng, trùng khít từng góc (tường 2 lớp)."""
    return a.normal.dot(b.normal) < -0.99 and set(corners[a.index]) == set(corners[b.index])


def build_cells(bm, around, co, corners):
    """Trả về (khoang của từng phía, các khoang còn hở ra ngoài qua mép rời)."""
    sides = _Sets(2 * len(bm.faces))
    rims = []
    for key, uses in around.items():
        if len(uses) == 2 and uses[0][1] != uses[1][1] and not is_same_spot(uses[0][0], uses[1][0], corners):
            a, b = uses[0][0].index, uses[1][0].index               # 2 mặt liền nhau, normal cùng phía
            sides.join(2 * a, 2 * b)
            sides.join(2 * a + 1, 2 * b + 1)
            continue
        groups, _angle = radial_groups(key, uses, co)
        for n, (_a, faces) in enumerate(groups):
            for face in faces[1:]:                                  # chồng khít: coi như 1 tấm
                sides.join(side_up(face), side_up(faces[0]))
                sides.join(side_down(face), side_down(faces[0]))
            if len(groups) > 1:
                sides.join(side_up(faces[0]), side_down(groups[(n + 1) % len(groups)][1][0]))
        if len(groups) == 1:
            rims.append(groups[0][1][0])
    cell = sides.roots()
    opened = set()
    for face in rims:
        a, b = cell[side_up(face)], cell[side_down(face)]
        if a != b:
            opened.update((a, b))
    return cell, opened


def seen_cells(bm, around, co, cell):
    """Với mỗi cụm mặt dính nhau: các khoang nhìn thấy được khi đứng từ xa ở 6 hướng. Trả về (cụm của từng mặt, {cụm: {khoang}})."""
    joined = _Sets(len(bm.faces))
    for uses in around.values():
        first = uses[0][0].index
        for f, _sign in uses[1:]:
            joined.join(f.index, first)
    group = joined.roots()
    far = {}                                    # (cụm, trục, chiều) → điểm xa nhất
    for key, uses in around.items():
        g = group[uses[0][0].index]
        for p in key:
            for axis, value in enumerate(co[p]):
                for sign in (1, -1):
                    best = far.get((g, axis, sign))
                    if best is None or value * sign > best[0]:
                        far[g, axis, sign] = value * sign, p
    wanted = {}
    for (g, axis, sign), (_value, p) in far.items():
        wanted.setdefault((g, p), []).append((axis, sign))
    edges = {}
    for key, uses in around.items():
        g = group[uses[0][0].index]
        for p in key:
            if (g, p) in wanted:
                edges.setdefault((g, p), []).append(key)
    seen = {}
    for (g, p), directions in wanted.items():
        for axis, sign in directions:
            # cạnh thoải nhất ở điểm xa nhất: phía trên nó chắc chắn không còn mặt nào che
            def slope(key):
                d = co[key[1] if key[0] == p else key[0]] - co[p]
                return d[axis] * sign / d.length
            key = max((k for k in edges[g, p] if (co[k[0]] - co[k[1]]).length > 0), key=slope, default=None)
            if key is None or slope(key) < -0.9999:
                continue
            groups, angle_of = radial_groups(key, around[key], co)
            if not groups:
                continue
            look = Vector((0, 0, 0))
            look[axis] = sign
            angle = angle_of(look)
            before = max((item for item in groups if item[0] <= angle), key=lambda item: item[0], default=groups[-1])[1][0]
            if len(groups) == 1 and cell[side_up(before)] != cell[side_down(before)]:
                continue                        # nhìn đúng vào mép hở, không biết phía nào
            seen.setdefault(g, set()).add(cell[side_up(before)])
    return group, seen


class _Space:
    """Các khoang quanh mesh, với cách gộp đỉnh cho trước (corners: vị trí từng góc của mỗi mặt)."""

    def __init__(self, bm, corners, co, crowded, dist):
        self.corners = corners
        self.around = around = edges_by_place(bm, corners)
        split_long_edges(around, co, crowded, dist)
        self.hidden = []                        # mặt có cả 2 phía đều khuất
        self.hull = set()                       # index mặt vỏ của khối kín: 1 phía thấy được, 1 phía trong lòng khối
        if not any(len(uses) > 2 for uses in around.values()):
            return
        self.cell, self.opened = cell, opened = build_cells(bm, around, co, corners)
        group, seen = seen_cells(bm, around, co, cell)
        area = [f.calc_area() for f in bm.faces]

        def facing(cells, only=None):
            """{khoang: tỉ lệ diện tích mặt quay normal vào nó, trừ mặt quay lưng}. only: chỉ tính mặt có phía kia thuộc only."""
            front, total = dict.fromkeys(cells, 0.0), dict.fromkeys(cells, 0.0)
            for i, size in enumerate(area):
                for here, there, value in ((cell[2 * i], cell[2 * i + 1], size), (cell[2 * i + 1], cell[2 * i], -size)):
                    if here in front and here != there and (only is None or there in only):
                        front[here] += value
                        total[here] += size
            return {c: value / (total[c] or 1.0) for c, value in front.items()}

        far = set().union(*seen.values())
        # mesh hở: nhìn vào mặt lưng của tấm hở không tính là thấy
        visible = (far - opened) | {c for c, value in facing(far & opened).items() if value > -1e-4}
        # phòng nhìn từ trong (normal quay vào): đồ trong phòng không khuất
        visible |= {c for c, value in facing(set(cell) - far, visible).items() if value > 1e-4}
        known = {g for g, cells in seen.items() if cells & visible}
        for f in bm.faces:
            i = f.index
            if group[i] not in known or not area[i]:
                continue
            sides = {cell[2 * i], cell[2 * i + 1]}
            shown = len(sides & visible)
            if not shown:
                self.hidden.append(f)
            elif shown == 1 and len(sides) == 2 and opened.isdisjoint(sides):
                self.hull.add(i)


def find_interior_faces(bm, overlap, dist):
    if not overlap.groups and not overlap.pairs and not any(len(e.link_faces) > 2 for e in bm.edges):
        return []
    place, weld = join_positions(bm, overlap)
    corners = [[place[v.index] for v in f.verts] for f in bm.faces]
    count = {}
    for p in place:
        count[p] = count.get(p, 0) + 1
    crowded = {p for p, n in count.items() if n > 1}
    space = _Space(bm, corners, {p: bm.verts[p].co for p in count}, crowded, dist)
    found = space.hidden
    if not found:
        return []
    # khoang còn hở ra ngoài (nhà không đáy...): chỉ lấy mảng có mọi mép dính vào vỏ
    if space.opened:
        patches = face_patches(found, space)
        found = [f for f in found if space.opened.isdisjoint((space.cell[2 * f.index], space.cell[2 * f.index + 1])) or patches[f]]
    # 2 khối riêng đứng sát nhau: thành tiếp giáp tuy khuất nhưng là vỏ của từng khối → giữ.
    # Xét khối theo liên kết thật trước, rồi theo liên kết sau khi weld (khối đang rời từng mặt)
    for joined in ([v.index for v in bm.verts], weld) if overlap.groups else (weld,):
        if not found:
            break
        block, solid = split_blocks(bm, joined)
        if len(set(block)) < 2:
            continue
        ids, own = {}, []
        for f in bm.faces:
            own.append([ids.setdefault((p, block[f.index]), len(ids)) for p in corners[f.index]])
        co = {n: bm.verts[p].co for (p, _b), n in ids.items()}
        hull = _Space(bm, own, co, {n for (p, _b), n in ids.items() if p in crowded}, dist).hull
        found = [f for f in found if f.index not in hull and block[f.index] not in solid]
    return found


def face_keys(ids):
    return [(a, b) if a < b else (b, a) for a, b in zip(ids, ids[1:] + ids[:1]) if a != b]


def face_patches(faces, space):
    """{mặt: True nếu mảnh liền nhau chứa nó có mọi mép dính vào >= 2 mặt khác}"""
    result = {}
    for start in faces:
        if start in result:
            continue
        patch, attached = [start], True
        result[start] = True
        for f in patch:
            for key in face_keys(space.corners[f.index]):
                uses = space.around.get(key)
                if uses is None or len(uses) > 2:                   # None: cạnh dài đã chia theo vỏ
                    continue
                attached &= len(uses) == 2
                for g, _sign in uses:
                    if g not in result:
                        result[g] = True
                        patch.append(g)
        for f in patch:
            result[f] = attached
    return result


def split_blocks(bm, weld):
    """Chia mặt theo khối liền nhau qua cạnh (sau khi weld đúng khối). Trả về (khối của từng mặt, các khối kín không có mặt thừa)."""
    joined = _Sets(len(bm.faces))
    around = edges_by_place(bm, [[weld[v.index] for v in f.verts] for f in bm.faces])
    for uses in around.values():
        for f, _sign in uses[1:]:
            joined.join(f.index, uses[0][0].index)
    block = joined.roots()
    broken = {block[uses[0][0].index] for uses in around.values() if len(uses) != 2}
    origin, volume, size = {}, {}, {}
    for f in bm.faces:
        b, area = block[f.index], f.calc_area()
        co = f.verts[0].co
        volume[b] = volume.get(b, 0.0) + area * f.normal.dot(co - origin.setdefault(b, co)) / 3
        size[b] = size.get(b, 0.0) + area
    # 2 mặt chồng nhau weld kín mép: thể tích = 0, không phải khối
    return block, {b for b in size if b not in broken and abs(volume[b]) > 1e-5 * size[b] ** 1.5}


def calc_uv_signed_area(face, uv_layer):
    """Tính diện tích có hướng (Signed Area) của mặt trên không gian 2D UV."""
    loops = face.loops
    n = len(loops)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        uv1 = loops[i][uv_layer].uv
        uv2 = loops[(i + 1) % n][uv_layer].uv
        area += uv1.x * uv2.y - uv2.x * uv1.y
    return 0.5 * area


def calc_face_uv_stretch(face, uv_layer):
    """
    Tính độ biến dạng (Stretch) của mặt giữa 3D và 2D UV (thang đo 0.0 -> 1.0):
    Kết hợp cả độ lệch góc nội (Angle Stretch) và độ lệch tỷ lệ cạnh (Edge Ratio Stretch).
    """
    loops = face.loops
    n = len(loops)
    if n < 3:
        return 0.0

    pts_3d = [l.vert.co for l in loops]
    pts_uv = [l[uv_layer].uv.copy() for l in loops]

    len_3d = []
    len_uv = []
    for i in range(n):
        l3 = (pts_3d[(i + 1) % n] - pts_3d[i]).length
        lu = (pts_uv[(i + 1) % n] - pts_uv[i]).length
        len_3d.append(l3)
        len_uv.append(lu)

    perim_3d = sum(len_3d)
    perim_uv = sum(len_uv)

    if perim_3d <= 1e-7:
        return 0.0
    if perim_uv <= 1e-7:
        return 1.0

    # 1. Độ lệch tỷ lệ cạnh (Edge Ratio Distortion)
    max_edge_dev = 0.0
    for i in range(n):
        r3 = len_3d[i] / perim_3d
        ru = len_uv[i] / perim_uv
        dev = abs(r3 - ru) * (n / 2.0)
        if dev > max_edge_dev:
            max_edge_dev = dev

    # 2. Độ lệch góc nội (Angle Distortion)
    max_angle_dev = 0.0
    for i in range(n):
        v3_prev = pts_3d[i - 1] - pts_3d[i]
        v3_next = pts_3d[(i + 1) % n] - pts_3d[i]
        uv_prev = pts_uv[i - 1] - pts_uv[i]
        uv_next = pts_uv[(i + 1) % n] - pts_uv[i]

        if v3_prev.length <= 1e-7 or v3_next.length <= 1e-7:
            continue
        if uv_prev.length <= 1e-7 or uv_next.length <= 1e-7:
            return 1.0

        ang_3d = v3_prev.angle(v3_next, 0.0)
        ang_uv = uv_prev.angle(uv_next, 0.0)
        ang_dev = abs(ang_3d - ang_uv) / math.pi
        if ang_dev > max_angle_dev:
            max_angle_dev = ang_dev

    return min(1.0, max(max_edge_dev, max_angle_dev))


def find_compressed_uv_faces(bm, uv_layer, compress_limit):
    """
    Tìm các mặt có tỷ lệ diện tích UV / diện tích 3D bị bóp nhỏ hơn ngưỡng compress_limit
    so với mật độ trung bình của toàn bộ Mesh (hoặc có diện tích UV ~ 0).
    """
    total_3d_area = 0.0
    total_uv_area = 0.0
    face_ratios = []

    for f in bm.faces:
        a3d = f.calc_area()
        if a3d <= 1e-7:
            continue
        auv = abs(calc_uv_signed_area(f, uv_layer))
        total_3d_area += a3d
        total_uv_area += auv
        face_ratios.append((f, a3d, auv))

    if total_3d_area <= 1e-7:
        return []

    # Nếu toàn bộ mesh chưa có UV (tổng diện tích UV = 0), mọi mặt đều bị coi là nén về 0
    if total_uv_area <= 1e-9:
        return [f for f, _, _ in face_ratios]

    avg_density = total_uv_area / total_3d_area
    compressed_faces = []

    for f, a3d, auv in face_ratios:
        if auv <= 1e-8:
            compressed_faces.append(f)
        else:
            rel_density = (auv / a3d) / avg_density
            if rel_density < compress_limit:
                compressed_faces.append(f)

    return compressed_faces

# -------------------------------------------------------------------
# TÌM LỖI THEO TỪNG LOẠI
# -------------------------------------------------------------------
def find_issue(work, check_type, props):
    """Trả về (đỉnh, cạnh, mặt) bị lỗi của 1 mesh, dạng index."""
    bm = work.bm
    verts, edges, faces = [], [], []
    if check_type == "UNWELD":
        return sorted(get_overlap(work, props).group_of), [], []
    if check_type == "UNWELD_BLOCK":
        return sorted({i for pair in get_overlap(work, props).pairs for i in pair}), [], []
    if check_type == "MAYA_NON_MANIFOLD":
        verts, edges = find_maya_non_manifold(bm)
    elif check_type == "LAMINA":
        faces = [f for group in find_lamina_faces(bm) for f in group]
    elif check_type == "NON_MANIFOLD":
        verts, edges = find_open(bm)
    elif check_type == "LOOSE":
        verts = [v for v in bm.verts if not v.link_edges]
        edges = [e for e in bm.edges if not e.link_faces]
    elif check_type == "INTERIOR":
        faces = find_interior_faces(bm, get_overlap(work, props), props.merge_dist)
    elif check_type == "NGONS":
        faces = [f for f in bm.faces if len(f.verts) > 4]
    elif check_type == "CONCAVE":
        faces = [f for f in bm.faces if is_face_concave(f)]
    elif check_type == "ZERO_FACE":
        faces = [f for f in bm.faces if is_face_flat(f, props.zero_threshold)]
    elif check_type == "ZERO_EDGE":
        edges = [e for e in bm.edges if e.calc_length() <= props.zero_threshold]
    elif check_type in UV_TYPES:
        uv_layer = bm.loops.layers.uv.active
        if not uv_layer:
            faces = bm.faces                    # chưa có UV Map: mọi mặt đều lỗi
        elif check_type == "UV_COMPRESS":
            faces = find_compressed_uv_faces(bm, uv_layer, props.uv_compress_limit)
        elif check_type == "UV_STRETCH":
            faces = [f for f in bm.faces if not is_face_flat(f, props.zero_threshold)
                     and calc_face_uv_stretch(f, uv_layer) > props.uv_stretch_limit]
        else:
            faces = [f for f in bm.faces if not is_face_flat(f, props.zero_threshold)
                     and calc_uv_signed_area(f, uv_layer) < -1e-8]
    return [v.index for v in verts], [e.index for e in edges], [f.index for f in faces]


def needs_smart_merge(check_type):
    return check_type in {"UNWELD", "UNWELD_BLOCK", "NON_MANIFOLD"}


def select_by_check_type(context, check_type, objs):
    """Chọn phần lỗi trên mọi object đang Edit Mode. Trả về (số lỗi, số object có lỗi)."""
    props = context.scene.mesh_doctor
    found = []
    for obj in objs:
        with _Work(obj) as work:
            found.append((obj, find_issue(work, check_type, props)))
    has_verts = any(r[0] for _o, r in found)
    has_edges = any(r[1] for _o, r in found)
    has_faces = any(r[2] for _o, r in found)
    if has_verts or has_edges:
        mode = has_verts, has_edges, False
    elif has_faces:
        mode = False, False, True
    else:
        mode = tuple(context.tool_settings.mesh_select_mode)
    context.tool_settings.mesh_select_mode = mode
    if check_type in UV_TYPES:
        context.tool_settings.use_uv_select_sync = True
    bpy.ops.mesh.select_all(action='DESELECT')
    names = {name for name, on in zip(('VERT', 'EDGE', 'FACE'), mode) if on}
    for obj, result in found:
        bm = bmesh.from_edit_mesh(obj.data)
        bm.select_mode = names
        for seq, indices in zip((bm.verts, bm.edges, bm.faces), result):
            seq.ensure_lookup_table()
            for i in indices:
                reveal(seq[i])
                seq[i].select_set(True)
        bm.select_history.clear()
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    total = sum(len(part) for _o, r in found for part in r)
    setattr(props, f"count_{check_type}", total)
    return total, sum(any(r) for _o, r in found)


def reveal(element):
    """Phần lỗi đang ẩn thì hiện ra, không thì không chọn / sửa được."""
    if element.hide:
        element.hide = False
    if isinstance(element, bmesh.types.BMVert):
        return
    for part in (*element.verts, *getattr(element, "edges", ())):
        if part.hide:
            part.hide = False


def count_issue(context, check_type, objs):
    props = context.scene.mesh_doctor
    total = 0
    for obj in objs:
        with _Work(obj) as work:
            total += sum(len(part) for part in find_issue(work, check_type, props))
    setattr(props, f"count_{check_type}", total)
    return total


# -------------------------------------------------------------------
# SỬA: WELD THEO KHỐI & NHÍCH ĐIỂM TRÙNG
# -------------------------------------------------------------------
def weld_blocks(context, objs, near=None):
    """Weld đúng từng khối bằng lõi Smart Merge: 2 khối kín chạm nhau không bị dính. near: {object: [vị trí]} chỉ weld quanh đó."""
    sm = smart_merge()
    props = context.scene.mesh_doctor
    jobs = []
    for obj in objs:
        with _Work(obj) as work:
            groups = get_overlap(work, props).groups
            if near is not None:
                spots = KDTree(len(near[obj]))
                for n, co in enumerate(near[obj]):
                    spots.insert(co, n)
                spots.balance()
                groups = [g for g in groups if any((spots.find(work.bm.verts[i].co)[2] or 0) <= props.merge_dist for i in g)]
        if not groups:
            continue
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        for group in groups:
            for i in group:
                for part in (bm.verts[i], *bm.verts[i].link_edges, *bm.verts[i].link_faces):
                    reveal(part)
        jobs.append(sm._MeshJob(obj.data, bm, groups))
    if jobs:
        sm.weld_jobs(jobs)


def nudge_blocks(context, objs):
    """Điểm trùng của 2 khối: khối lớn đứng yên, điểm của khối còn lại lùi vào trong chính nó."""
    props = context.scene.mesh_doctor
    dist = max(props.nudge_dist, props.merge_dist * 1.5)
    for obj in objs:
        with _Work(obj) as work:
            moves = plan_nudge(work.bm, get_overlap(work, props), dist)
        if moves:
            bm = bmesh.from_edit_mesh(obj.data)
            bm.verts.ensure_lookup_table()
            for i, offset in moves.items():
                bm.verts[i].co += offset
            bm.normal_update()
            bmesh.update_edit_mesh(obj.data)
    return dist


def plan_nudge(bm, overlap, dist):
    """{index đỉnh: khoảng dịch}."""
    if not overlap.pairs:
        return {}
    region, members = face_regions(bm)
    inside_out = {}                 # khối kín có normal quay vào trong → lùi theo hướng ngược lại

    def direction(unit):
        """Hướng lùi vào trong khối của 1 cụm đỉnh."""
        faces = {f for v in unit for f in v.link_faces}
        if not faces:
            return Vector((0.0, 0.0, 1.0))
        center = sum((v.co for v in unit), Vector()) / len(unit)
        tangent = sum(((f.calc_center_median() - center).normalized() for f in faces), Vector())
        if len(unit) == 1 and any(e.is_boundary for e in unit[0].link_edges):
            if tangent.length > 1e-3:
                return tangent.normalized()         # mép hở: trượt trong mặt, tấm phẳng vẫn phẳng
        normal = Vector()
        for v in unit:
            for loop in v.link_loops:
                normal -= loop.face.normal * loop.calc_angle()
        if normal.length > 1e-3:
            idx = region[next(iter(unit[0].link_faces)).index]
            if idx not in inside_out:
                closed = all(len(e.link_faces) == 2 for f in members[idx] for e in f.edges)
                volume = sum(f.calc_center_median().dot(f.normal) * f.calc_area() for f in members[idx]) if closed else 0.0
                inside_out[idx] = volume < 0.0
            return -normal.normalized() if inside_out[idx] else normal.normalized()
        return tangent.normalized() if tangent.length > 1e-3 else Vector((0.0, 0.0, 1.0))

    def order(unit):
        """Khối nhiều mặt hơn đứng yên."""
        faces = [region[f.index] for v in unit for f in v.link_faces]
        idx = max(faces, key=lambda r: (len(members[r]), -r), default=-1)
        return -len(members[idx]) if faces else 0, idx, unit[0].index

    # gom các điểm trùng thành cụm; trong cụm, các đỉnh sắp được weld với nhau đi chung
    parent = {}

    def find(i):
        while parent.setdefault(i, i) != i:
            parent[i] = i = parent[parent[i]]
        return i

    for i, j in overlap.pairs:
        for k in (i, j):
            group = overlap.group_of.get(k)
            for other in overlap.groups[group] if group is not None else ():
                parent[find(other)] = find(k)
        parent[find(i)] = find(j)
    clusters = {}
    for i in parent:
        clusters.setdefault(find(i), []).append(i)

    moves = {}
    for cluster in clusters.values():
        units = {}
        for i in sorted(cluster):
            units.setdefault(overlap.group_of.get(i, -1 - i), []).append(bm.verts[i])
        placed = []
        for unit in sorted(units.values(), key=order):
            co = unit[0].co
            if placed:
                way = direction(unit)
                step = 1
                while any((co + way * dist * step - p).length < dist * 0.999 for p in placed) and step < 100:
                    step += 1
                offset = way * dist * step
                moves.update((v.index, offset) for v in unit)
                co = co + offset
            placed.append(co.copy())
    return moves


# -------------------------------------------------------------------
# SỬA: NON-MANIFOLD
# -------------------------------------------------------------------
def split_non_manifold(bm):
    """Tách các khối / vây / vách dính chung cạnh hoặc chung đỉnh. Mỗi khối vẫn liền, không bị thủng."""
    # 2 mặt chồng khít trên cạnh lỗi: chỉ giữ 1
    doubled = [f for faces in find_lamina_faces(bm) for f in faces[1:] if any(len(e.link_faces) > 2 for e in f.edges)]
    if doubled:
        bmesh.ops.delete(bm, geom=doubled, context='FACES')
    for _ in range(4):
        bm.normal_update()
        for seq in (bm.verts, bm.edges, bm.faces):
            seq.ensure_lookup_table()
            seq.index_update()
        multi = [e for e in bm.edges if len(e.link_faces) > 2]
        region, opened, cache = None, set(), {}
        if multi:
            region, members = face_regions(bm)
            opened = {r for r, faces in enumerate(members) if any(e.is_boundary for f in faces for e in f.edges)}

        def linked(edge):
            if edge not in cache:
                cache[edge] = pair_faces(edge, region, opened)
            return cache[edge]

        suspects = {v for e in multi for v in e.verts}
        suspects.update(v for v in bm.verts if v not in suspects and is_bowtie(v))
        fans = {v: vertex_fans(v, linked) for v in suspects}
        fans = {v: parts for v, parts in fans.items() if len(parts) > 1}
        # cạnh mà cả 2 đầu đều không tách được (khối tự chạm chính nó): thêm 1 đỉnh giữa cạnh rồi tách ở đó
        stuck = [e for e in multi if not any(v in fans for v in e.verts)]
        if fans:
            detach_fans(bm, fans)
        for e in stuck:
            if e.is_valid and len(e.link_faces) > 2:
                bmesh.utils.edge_split(e, e.verts[0], 0.5)
        if not fans and not stuck:
            break


def detach_fans(bm, fans):
    """Cụm mặt đầu tiên giữ đỉnh cũ, mỗi cụm khác dựng lại trên đỉnh mới (giữ nguyên UV, material, seam...)."""
    swap = {}                       # mặt → {đỉnh cũ: đỉnh mới}
    for v, parts in fans.items():
        parts.sort(key=len, reverse=True)
        for faces in parts[1:]:
            new = bm.verts.new(v.co, v)
            new.normal = v.normal
            for f in faces:
                swap.setdefault(f, {})[v] = new
    was_wire = {e for e in bm.edges if not e.link_faces}
    old_edges = {e for f in swap for e in f.edges}
    new_edges, loops, dead = {}, [], []
    for f, table in swap.items():
        verts = [table.get(v, v) for v in f.verts]
        try:
            new = bm.faces.new(verts, f)
        except ValueError:
            continue
        new.normal = f.normal
        for old_loop, new_loop in zip(f.loops, new.loops):
            loops.append((new_loop, old_loop))
            if new_loop.edge != old_loop.edge:
                new_edges[new_loop.edge] = old_loop.edge
        dead.append(f)
    # chép sau cùng: copy_from làm biến Python trỏ tới phần tử đích hết dùng được
    for new, old in (*loops, *new_edges.items()):
        new.copy_from(old)
    bmesh.ops.delete(bm, geom=dead, context='FACES_ONLY')
    unused = [e for e in old_edges if e.is_valid and not e.link_faces and e not in was_wire]
    for e in unused:
        bm.edges.remove(e)
    for v in fans:
        if v.is_valid and not v.link_edges:
            bm.verts.remove(v)


def unify_normals(bm):
    """Chỉ quay lại normal của những mảnh đang có mặt ngược nhau, mảnh đúng giữ nguyên."""
    for attempt in range(2):
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        bad = [e for e in bm.edges if is_flipped_edge(e)]
        if not bad:
            return
        if attempt:                 # dải Mobius: không có hướng đúng, phải cắt
            bmesh.ops.split_edges(bm, edges=bad)
            bm.faces.ensure_lookup_table()
            bm.faces.index_update()
            return
        region, members = face_regions(bm)
        for idx in {region[e.link_faces[0].index] for e in bad}:
            bmesh.ops.recalc_face_normals(bm, faces=members[idx])
        bm.normal_update()


def fix_maya_non_manifold(objs):
    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        verts, edges = find_maya_non_manifold(bm)
        if not verts and not edges:
            continue
        split_non_manifold(bm)
        unify_normals(bm)
        bm.normal_update()
        bmesh.update_edit_mesh(obj.data)


def fix_open(context, objs):
    """Weld theo khối → tách chỗ dính → xóa phần rời → bịt lỗ. Tấm phẳng không phải khối nên không bịt."""
    weld_blocks(context, objs)
    fix_maya_non_manifold(objs)
    delete_loose(objs)
    bpy.ops.mesh.select_all(action='DESELECT')
    context.tool_settings.mesh_select_mode = False, True, False
    holes = False
    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        bm.select_mode = {'EDGE'}
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
        _region, members = face_regions(bm)
        for faces in members:
            border = [e for f in faces for e in f.edges if e.is_boundary]
            if border and not is_flat_sheet(faces):
                holes = True
                for e in border:
                    reveal(e)
                    e.select_set(True)
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    if holes:
        try:
            bpy.ops.mesh.fill_holes(sides=0)
        except RuntimeError:
            pass
    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        unify_normals(bm)
        bmesh.update_edit_mesh(obj.data)


def is_flat_sheet(faces):
    verts = {v for f in faces for v in f.verts}
    origin = next(iter(verts)).co
    normal = max(faces, key=lambda f: f.calc_area()).normal
    size = max((v.co - origin).length for v in verts)
    return all(abs((v.co - origin).dot(normal)) <= size * 1e-4 for v in verts)


def delete_loose(objs):
    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        edges = [e for e in bm.edges if not e.link_faces]
        verts = [v for v in bm.verts if not v.link_faces]
        for e in edges:
            bm.edges.remove(e)
        for v in verts:
            bm.verts.remove(v)
        if edges or verts:
            bmesh.update_edit_mesh(obj.data)


def fix_interior(context, objs):
    """Xóa mặt khuất (đang chọn), rồi weld lại các góc vỏ trước đó bị nó giữ rời."""
    near = {}
    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        faces = [f for f in bm.faces if f.select]
        if faces:
            near[obj] = [v.co.copy() for v in {v for f in faces for v in f.verts}]
            bmesh.ops.delete(bm, geom=faces, context='FACES')
            bmesh.update_edit_mesh(obj.data)
    if near and smart_merge():
        weld_blocks(context, list(near), near)


def fix_lamina_faces(objs):
    for obj in objs:
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.index_update()
        extra = [f for faces in find_lamina_faces(bm) for f in faces[1:]]
        if extra:
            bmesh.ops.delete(bm, geom=extra, context='FACES')
            bmesh.update_edit_mesh(obj.data)


def fix_concave(context, objs):
    bpy.ops.mesh.vert_connect_concave()
    for obj in objs:                    # mặt tự cắt hoặc vênh mạnh: chia tam giác
        bm = bmesh.from_edit_mesh(obj.data)
        bm.normal_update()
        left = [f for f in bm.faces if is_face_concave(f)]
        if left:
            bmesh.ops.triangulate(bm, faces=left)
            bmesh.update_edit_mesh(obj.data)


def fix_zero(context, objs, check_type):
    props = context.scene.mesh_doctor
    bpy.ops.mesh.dissolve_degenerate(threshold=props.zero_threshold)
    if check_type != "ZERO_FACE":
        return
    for obj in objs:                    # mặt dẹt còn sót không nối với gì: xóa
        bm = bmesh.from_edit_mesh(obj.data)
        left = [f for f in bm.faces if is_face_flat(f, props.zero_threshold) and all(e.is_boundary for e in f.edges)]
        if left:
            bmesh.ops.delete(bm, geom=left, context='FACES')
            bmesh.update_edit_mesh(obj.data)


# -------------------------------------------------------------------
# SỬA: UV
# -------------------------------------------------------------------
def uv_groups(faces, uv_layer):
    """Chia các mặt thành từng mảnh liền nhau trên UV."""
    left = set(faces)
    groups = []
    while left:
        group = [left.pop()]
        for f in group:
            for loop in f.loops:
                a, b = loop[uv_layer].uv, loop.link_loop_next[uv_layer].uv
                for other in loop.link_loops:
                    if other.face not in left:
                        continue
                    c, d = other[uv_layer].uv, other.link_loop_next[uv_layer].uv
                    if other.vert == loop.vert:
                        c, d = d, c
                    if (a - d).length < 1e-5 and (b - c).length < 1e-5:
                        left.discard(other.face)
                        group.append(other.face)
        groups.append(group)
    return groups


def match_selected_uv_density(me):
    """Phóng / thu từng mảnh UV đang chọn quanh tâm của nó cho khớp mật độ trung bình của phần còn lại."""
    bm = bmesh.from_edit_mesh(me)
    uv_layer = bm.loops.layers.uv.active
    if not uv_layer:
        return
    rest_3d = rest_uv = 0.0
    chosen = []
    for f in bm.faces:
        if f.select:
            chosen.append(f)
        else:
            rest_3d += f.calc_area()
            rest_uv += abs(calc_uv_signed_area(f, uv_layer))
    # mật độ mục tiêu lấy từ phần mesh bình thường; chọn toàn bộ mesh thì giữ mức chuẩn 0.25
    target = rest_uv / rest_3d if rest_3d > 1e-12 and rest_uv > 1e-8 else 0.25
    for group in uv_groups(chosen, uv_layer):
        area_3d = sum(f.calc_area() for f in group)
        area_uv = sum(abs(calc_uv_signed_area(f, uv_layer)) for f in group)
        if area_3d <= 1e-12 or area_uv <= 1e-12:
            continue
        scale = math.sqrt(target * area_3d / area_uv)
        loops = [l for f in group for l in f.loops]
        center = sum((l[uv_layer].uv for l in loops), Vector((0.0, 0.0))) / len(loops)
        for l in loops:
            l[uv_layer].uv = center + (l[uv_layer].uv - center) * scale
    bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)


def fix_uv_issue(objs, check_type):
    """Sửa nhanh UV của các mặt đang chọn."""
    meshes = [obj.data for obj in objs]
    for me in meshes:
        if not me.uv_layers.active:
            me.uv_layers.new(name="UVMap")

    if check_type == "UV_STRETCH":
        bpy.ops.uv.unwrap(method='CONFORMAL', margin=0.002)
    elif check_type == "UV_COMPRESS":
        for me in meshes:
            bm = bmesh.from_edit_mesh(me)
            uv_layer = bm.loops.layers.uv.active
            if any(f.select and abs(calc_uv_signed_area(f, uv_layer)) <= 1e-8 for f in bm.faces):
                bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=0.002)       # có mặt UV bị chập về 0
                break
    if check_type != "UV_FLIPPED":
        for me in meshes:
            match_selected_uv_density(me)
        return

    for me in meshes:
        bm = bmesh.from_edit_mesh(me)
        uv_layer = bm.loops.layers.uv.active
        flipped = [f for f in bm.faces if f.select and calc_uv_signed_area(f, uv_layer) < -1e-8]
        for group in uv_groups(flipped, uv_layer):          # lật từng mảnh quanh tâm của chính nó
            loops = [l for f in group for l in f.loops]
            xs = [l[uv_layer].uv.x for l in loops]
            middle = min(xs) + max(xs)
            for l, x in zip(loops, xs):
                l[uv_layer].uv.x = middle - x
        if flipped:
            bmesh.update_edit_mesh(me, loop_triangles=False, destructive=False)


# -------------------------------------------------------------------
# OPERATORS: QUÉT, CHỌN & SỬA LỖI
# -------------------------------------------------------------------
NO_MESH = "Hãy chọn ít nhất 1 đối tượng Mesh!"
NO_SMART_MERGE = "Thiếu file smart_merge.py (addon Smart Merge) nên chưa phân biệt được khối"


class MESHDOCTOR_OT_ScanAll(bpy.types.Operator):
    bl_idname = "mesh_doctor.scan_all"
    bl_label = "Scan Toàn Bộ Mesh & UV"
    bl_description = "Quét mọi object đang chọn (hoặc đang Edit Mode) và đếm tất cả lỗi. Không đổi mode, vùng chọn hay mesh"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        objs = target_objects(context)
        if not objs:
            self.report({'WARNING'}, NO_MESH)
            return {'CANCELLED'}
        props = context.scene.mesh_doctor
        checks = [c for c in CHECK_TYPES if smart_merge() or c[0] not in {"UNWELD", "UNWELD_BLOCK"}]
        totals = {c[0]: 0 for c in checks}
        bad = 0
        wm = context.window_manager
        wm.progress_begin(0, len(objs))
        for n, obj in enumerate(objs):
            wm.progress_update(n)
            errors = 0
            with _Work(obj) as work:
                # các mục cần dò điểm trùng làm sau cùng vì nó đổi vùng chọn của bản sao
                for check_id, *_rest, level in sorted(checks, key=lambda c: c[0] in {"UNWELD", "UNWELD_BLOCK", "INTERIOR"}):
                    count = sum(len(part) for part in find_issue(work, check_id, props))
                    totals[check_id] += count
                    errors += count if level == 'ERROR' else 0
            bad += errors > 0
        wm.progress_end()
        for check_id, *_rest in CHECK_TYPES:
            setattr(props, f"count_{check_id}", totals.get(check_id, -1))
        props.scan_objects, props.scan_bad = len(objs), bad
        if len(checks) < len(CHECK_TYPES):
            self.report({'WARNING'}, NO_SMART_MERGE)
        else:
            self.report({'INFO'}, f"Đã quét {len(objs)} object, {bad} object có lỗi")
        return {'FINISHED'}


class MESHDOCTOR_OT_SelectIssue(bpy.types.Operator):
    bl_idname = "mesh_doctor.select_issue"
    bl_label = "Chọn thành phần lỗi"
    bl_description = "Vào Edit Mode mọi object đang chọn và chọn các Vertex/Edge/Face bị lỗi này"
    bl_options = {'REGISTER', 'UNDO'}

    check_type: bpy.props.StringProperty()

    def execute(self, context):
        if self.check_type.startswith("UNWELD") and not smart_merge():
            self.report({'ERROR'}, NO_SMART_MERGE)
            return {'CANCELLED'}
        objs = enter_edit_mode(context)
        if not objs:
            self.report({'WARNING'}, NO_MESH)
            return {'CANCELLED'}
        count, owners = select_by_check_type(context, self.check_type, objs)
        self.report({'INFO'}, f"Đã chọn {count} lỗi trên {owners}/{len(objs)} object ({self.check_type})")
        return {'FINISHED'}


class MESHDOCTOR_OT_FixIssue(bpy.types.Operator):
    bl_idname = "mesh_doctor.fix_issue"
    bl_label = "Sửa nhanh lỗi"
    bl_description = "Tự động sửa nhanh lỗi này trên mọi object đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    check_type: bpy.props.StringProperty()

    @classmethod
    def description(cls, _context, properties):
        return {
            "UNWELD": "Weld lại đúng từng khối (như Smart Merge): 2 khối kín chạm nhau không bị dính",
            "UNWELD_BLOCK": "Không weld. Dịch nhẹ điểm trùng của khối nhỏ hơn lùi vào trong nó theo Khoảng nhích",
            "MAYA_NON_MANIFOLD": "Tách khối / vây / vách đang dính chung cạnh hoặc đỉnh, khối chính vẫn kín. Quay lại mặt ngược normal. "
                                 "Đang có Interior Faces thì nên Fix mục đó trước",
            "INTERIOR": "Xóa mặt khuất trong lòng khối, rồi weld lại góc vỏ bị nó giữ rời (theo khối, như Smart Merge)",
            "NON_MANIFOLD": "Weld theo khối, tách chỗ dính, xóa phần rời, bịt lỗ. Tấm phẳng thì không bịt",
        }.get(properties.check_type, cls.bl_description)

    def execute(self, context):
        check_type = self.check_type
        if needs_smart_merge(check_type) and not smart_merge():
            self.report({'ERROR'}, NO_SMART_MERGE)
            return {'CANCELLED'}
        objs = enter_edit_mode(context)
        if not objs:
            self.report({'WARNING'}, NO_MESH)
            return {'CANCELLED'}
        before, _owners = select_by_check_type(context, check_type, objs)
        if not before:
            self.report({'INFO'}, "Không có lỗi nào cần sửa ở mục này!")
            return {'FINISHED'}

        note = ""
        if check_type == "UNWELD":
            weld_blocks(context, objs)
        elif check_type == "UNWELD_BLOCK":
            note = f", đã nhích {nudge_blocks(context, objs):.5f}"
        elif check_type == "MAYA_NON_MANIFOLD":
            fix_maya_non_manifold(objs)
        elif check_type == "LAMINA":
            fix_lamina_faces(objs)
        elif check_type == "NON_MANIFOLD":
            fix_open(context, objs)
        elif check_type == "LOOSE":
            delete_loose(objs)
        elif check_type == "INTERIOR":
            fix_interior(context, objs)
        elif check_type == "NGONS":
            bpy.ops.mesh.quads_convert_to_tris(quad_method='BEAUTY', ngon_method='BEAUTY')
            bpy.ops.mesh.tris_convert_to_quads()
        elif check_type == "CONCAVE":
            fix_concave(context, objs)
        elif check_type in {"ZERO_FACE", "ZERO_EDGE"}:
            fix_zero(context, objs, check_type)
        elif check_type in UV_TYPES:
            fix_uv_issue(objs, check_type)

        after, _owners = select_by_check_type(context, check_type, objs)
        for other in {"UNWELD", "UNWELD_BLOCK"} - {check_type}:        # weld / tách làm đổi 2 mục này
            if getattr(context.scene.mesh_doctor, f"count_{other}") >= 0 and smart_merge():
                count_issue(context, other, objs)
        left = f", còn {after}" if after else ""
        self.report({'INFO'} if not after else {'WARNING'}, f"Đã sửa {max(before - after, 0)} lỗi{left}{note}")
        return {'FINISHED'}


class MESHDOCTOR_OT_RecalcNormals(bpy.types.Operator):
    bl_idname = "mesh_doctor.recalc_normals"
    bl_label = "Recalculate Normals (Fix Ngược Mặt)"
    bl_description = "Tính lại hướng pháp tuyến (Normals) ra ngoài cho mọi object đang chọn"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        objs = enter_edit_mode(context)
        if not objs:
            self.report({'WARNING'}, NO_MESH)
            return {'CANCELLED'}
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.mesh.select_all(action='DESELECT')
        self.report({'INFO'}, f"Đã đồng bộ hướng Normals ra ngoài cho {len(objs)} object!")
        return {'FINISHED'}


# -------------------------------------------------------------------
# GIAO DIỆN N-PANEL (SIDEBAR)
# -------------------------------------------------------------------
def warn_icon():
    """Ô màu vàng (Blender không cho đổi màu chữ sang vàng). Tên icon đổi từ 4.4."""
    names = bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items
    return next((n for n in ("STRIP_COLOR_03", "SEQUENCE_COLOR_03", "COLLECTION_COLOR_03") if n in names), 'INFO')


class MESHDOCTOR_PT_MainPanel(bpy.types.Panel):
    bl_label = "Mesh Doctor - Check & Fix"
    bl_idname = "MESHDOCTOR_PT_MainPanel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Mesh Doctor'

    def draw(self, context):
        layout = self.layout
        objs = target_objects(context)
        if not objs:
            layout.label(text=NO_MESH, icon='INFO')
            return
        props = context.scene.mesh_doctor

        # Cài đặt thông số
        box_settings = layout.box()
        box_settings.label(text="Thông số kiểm tra:", icon='PREFERENCES')
        box_settings.prop(props, "merge_dist")
        box_settings.prop(props, "nudge_dist")
        box_settings.prop(props, "zero_threshold")
        box_settings.prop(props, "uv_stretch_limit", slider=True)
        box_settings.prop(props, "uv_compress_limit", slider=True)

        # Nút Scan Tổng & Sửa Normals
        row_top = layout.row(align=True)
        row_top.scale_y = 1.4
        row_top.operator("mesh_doctor.scan_all", icon='VIEWZOOM', text=f"Scan Mesh & UV ({len(objs)} object)")

        layout.operator("mesh_doctor.recalc_normals", icon='NORMALS_FACE')
        layout.separator()

        # Danh sách các lỗi
        box_list = layout.box()
        box_list.label(text="Danh sách lỗi Topology & UV:", icon='MESH_DATA')
        if props.scan_objects:
            box_list.label(text=f"Lần quét gần nhất: {props.scan_bad}/{props.scan_objects} object có lỗi")

        for check_id, label, _desc, icon, level in CHECK_TYPES:
            count = getattr(props, f"count_{check_id}")
            badge = "[ ? ]" if count < 0 else "[ OK ]" if count == 0 else f"[ {count} ]"
            warn = level == 'WARN'
            split = box_list.split(factor=0.62, align=True)

            # Cột 1: Tên lỗi + Số lượng
            sub_label = split.row(align=True)
            sub_label.alert = count > 0 and not warn
            sub_label.label(text=f"{label} {badge}", icon=warn_icon() if warn and count > 0 else icon)

            # Cột 2: Nút Chọn (Select)
            row = split.row(align=True)
            op_sel = row.operator("mesh_doctor.select_issue", text="", icon='RESTRICT_SELECT_OFF')
            op_sel.check_type = check_id

            # Cột 3: Nút Fix Nhanh
            sub_fix = row.row(align=True)
            sub_fix.enabled = (count != 0)
            op_fix = sub_fix.operator("mesh_doctor.fix_issue", text="Nhích ra" if warn else "Fix", icon='TOOL_SETTINGS')
            op_fix.check_type = check_id


# -------------------------------------------------------------------
# ĐĂNG KÝ ADD-ON
# -------------------------------------------------------------------
classes = (
    MESHDOCTOR_Properties,
    MESHDOCTOR_OT_ScanAll,
    MESHDOCTOR_OT_SelectIssue,
    MESHDOCTOR_OT_FixIssue,
    MESHDOCTOR_OT_RecalcNormals,
    MESHDOCTOR_PT_MainPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mesh_doctor = bpy.props.PointerProperty(type=MESHDOCTOR_Properties)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.mesh_doctor


if __name__ == "__main__":
    register()
