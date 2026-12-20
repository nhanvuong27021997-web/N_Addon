"""Nhóm lệnh chọn: theo miếng, theo mặt, theo cạnh, cô lập miếng."""

import math

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntVectorProperty

from . import core, geom, keep, overlap
from .core import EditBase
from .texel import per_world, shell_areas, usable

HOW = (
    ('SET', "Mới", "Bỏ vùng chọn cũ", 'SELECT_SET', 0),
    ('ADD', "Thêm", "Cộng vào vùng đang chọn", 'SELECT_EXTEND', 1),
    ('SUB', "Bớt", "Trừ khỏi vùng đang chọn", 'SELECT_SUBTRACT', 2),
)
ISOLATED = ".uvsk_isolated"     # mặt do lệnh Cô lập ẩn đi


class _Select(EditBase):
    """Phần chung: cách gộp vùng chọn, hộp F9 chỉ hiện thông số đang dùng."""
    uses = {}
    panel = {"how": "how"}

    def draw(self, context):
        col = self.layout.column()
        col.use_property_split = True
        col.prop(self, "kind")
        for name in self.uses.get(self.kind, ()):
            col.prop(self, name)
        col.row().prop(self, "how", expand=True)


# =====================================================================
# THEO MIẾNG
# =====================================================================
SHELL_KINDS = (
    ('LINKED', "Trọn miếng", "Mở rộng vùng đang chọn ra cả miếng"),
    ('OVERLAP', "Chồng nhau", "Miếng đè lên miếng khác"),
    ('FLIPPED', "Bị ngược", "Miếng đang soi gương (chữ trên texture sẽ bị ngược)"),
    ('SIMILAR', "Giống miếng đang chọn", "Miếng có cùng hình với miếng đang chọn"),
    ('TILE', "Trong ô UV", "Miếng nằm trong 1 ô UV"),
    ('OUTSIDE', "Ra ngoài ô 0-1", "Miếng có phần nằm ngoài vùng 0-1"),
    ('TD', "Lệch texel density", "Miếng có TD khác TD đích"),
    ('SMALL', "Quá nhỏ trên map", "Miếng có cạnh ngắn dưới số pixel này"),
    ('HOLED', "Có lỗ", "Miếng có từ 2 đường viền trở lên"),
    ('QUADS', "Toàn tứ giác", "Miếng Quadrify được trọn vẹn"),
    ('PINNED', "Có ghim", "Miếng có ít nhất 1 điểm ghim"),
    ('HORIZONTAL', "Nằm ngang", "Miếng dài theo U"),
    ('VERTICAL', "Nằm dọc", "Miếng dài theo V"),
    ('TILTED', "Nằm nghiêng", "Miếng không thẳng theo U / V"),
    ('ROUND', "Tròn / vuông", "Miếng có chiều dài và rộng gần bằng nhau"),
)


class UVSK_OT_select_shells(_Select, bpy.types.Operator):
    bl_idname = "uv.uvsk_select_shells"
    bl_label = "Chọn miếng UV"
    bl_description = "Chọn các miếng UV theo điều kiện"
    uses = {'OVERLAP': ("leave_one",), 'SIMILAR': ("like", "tolerance"), 'TILE': ("tile",), 'TD': ("side", "tolerance"), 'SMALL': ("pixels",),
            'HORIZONTAL': ("angle",), 'VERTICAL': ("angle",), 'TILTED': ("angle",), 'ROUND': ("tolerance",)}

    kind: EnumProperty(name="Miếng", items=SHELL_KINDS, default='LINKED')
    how: EnumProperty(name="Cách chọn", items=HOW, default='SET')
    leave_one: BoolProperty(name="Chừa 1 miếng mỗi chồng", default=False, description="Không chọn miếng to nhất của mỗi chồng")
    like: EnumProperty(name="Giống về", default='SHAPE', items=(
        ('SHAPE', "Hình 3D", "Cùng số mặt, số điểm, diện tích và chu vi ngoài 3D"),
        ('TOPO', "Lưới", "Chỉ cần cùng số mặt và số điểm"),
        ('SIZE', "Cỡ trên map", "Cùng dài và rộng trên UV")))
    tolerance: FloatProperty(name="Sai lệch", default=5.0, min=0.0, max=100.0, subtype='PERCENTAGE')
    side: EnumProperty(name="Lệch", default='BOTH', items=(
        ('BOTH', "Cả 2 phía", ""), ('LOW', "Thấp hơn", "Texture bị mờ"), ('HIGH', "Cao hơn", "Tốn chỗ trên map"), ('EQUAL', "Đúng TD đích", "")))
    tile: IntVectorProperty(name="Ô (U, V)", size=2, default=(0, 0))
    pixels: FloatProperty(name="Dưới (pixel)", default=4.0, min=0.0, soft_max=256.0)
    angle: FloatProperty(name="Sai lệch góc", subtype='ANGLE', default=math.radians(2), min=0.0, max=math.radians(45))

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        hits = getattr(self, "find_" + self.kind.lower())(context, shots)
        if hits is None:
            return {'CANCELLED'}
        count = sum(int(h.sum()) for h in hits)
        core.select_faces(context, shots, [np.append(h, False)[d.shell] for d, h in zip(shots, hits)], self.how)
        name = next(k[1] for k in SHELL_KINDS if k[0] == self.kind)
        self.report({'INFO'}, f"{name}: {count} miếng" if count else f"{name}: không có miếng nào")
        return {'FINISHED'}

    # ---- mỗi hàm trả về mask shell của từng object ----
    def find_linked(self, _context, shots):
        hits = [core.shells_of(d, fallback=False) for d in shots]
        if not any(h.any() for h in hits):
            self.report({'WARNING'}, "Chưa chọn gì để mở rộng")
            return None
        return hits

    def find_overlap(self, _context, shots):
        a, b, off, total = overlap.shell_overlaps(shots)
        hit = np.zeros(total, bool)
        hit[a] = hit[b] = True
        if self.leave_one and len(a):
            lab = core.labels(total, a, b)
            area = np.concatenate([np.abs(core.shell_sum(d, core.face_uv_area(d))) for d in shots])
            order = np.lexsort((np.arange(total), -np.round(area, 9), lab))
            hit[order[np.append(True, lab[order][1:] != lab[order][:-1])]] = False
        return [hit[o:o + d.ns] for d, o in zip(shots, off)]

    def find_flipped(self, _context, shots):
        return [core.shell_sum(d, core.face_uv_area(d)) < -1e-12 for d in shots]

    def find_similar(self, _context, shots):
        picked = [core.shells_of(d, fallback=False) for d in shots]
        rows = [self.traits(d) for d in shots]
        mine = np.concatenate([r[p] for r, p in zip(rows, picked)]) if any(p.any() for p in picked) else []
        if not len(mine):
            self.report({'WARNING'}, "Chọn 1 miếng làm mẫu trước")
            return None
        exact = {'SHAPE': 2, 'TOPO': 2, 'SIZE': 0}[self.like]       # số cột đầu phải bằng đúng
        out = []
        for r in rows:
            hit = np.zeros(len(r), bool)
            for m in np.unique(np.round(mine, 9), axis=0):
                near = np.abs(r - m) <= np.maximum(np.abs(m), 1e-12) * self.tolerance / 100.0 + 1e-9
                near[:, :exact] = np.abs(r[:, :exact] - m[:exact]) < 0.5
                hit |= near.all(1)
            out.append(hit)
        return out

    def traits(self, d):
        if self.like == 'SIZE':
            lo, hi = geom.shell_bounds(d)
            return np.sort((hi - lo) * d.map, axis=1)
        ok = d.shell >= 0
        shell_of_pt = np.full(d.np, -1)
        shell_of_pt[d.pt] = d.cshell
        faces = np.bincount(d.shell[ok], minlength=d.ns)
        points = np.bincount(shell_of_pt[shell_of_pt >= 0], minlength=d.ns)
        if self.like == 'TOPO':
            return np.stack((faces, points), 1).astype(float)
        rim = geom.rims(d, d.vis)
        around = np.bincount(d.cshell[rim], core.edge_len3(d)[rim], d.ns)
        return np.stack((faces, points, core.shell_sum(d, core.face_area3(d)), around), 1)

    def find_tile(self, _context, shots):
        out = []
        for d in shots:
            lo, hi = geom.shell_bounds(d)
            t = np.array(self.tile, float)
            out.append(((lo >= t - 1e-5) & (hi <= t + 1 + 1e-5)).all(1))
        return out

    def find_outside(self, _context, shots):
        return [~((b[0] >= -1e-5) & (b[1] <= 1 + 1e-5)).all(1) for b in map(geom.shell_bounds, shots)]

    def find_td(self, context, shots):
        goal, out = context.scene.uvsk.td * per_world(context), []
        for d in shots:
            uv, real = shell_areas(d)
            ok = usable(uv, real)
            r = np.where(ok, np.sqrt(np.where(ok, uv, 1.0) / np.where(ok, real, 1.0)) / goal, 0.0)
            t = self.tolerance / 100.0 + 1e-4
            low, high = r < 1 - t, r > 1 + t
            out.append({'LOW': low, 'HIGH': high, 'BOTH': low | high, 'EQUAL': ~(low | high)}[self.side])
        return out

    def find_small(self, _context, shots):
        out = []
        for d in shots:
            lo, hi = geom.shell_bounds(d)
            out.append(((hi - lo) * d.map).min(1) < self.pixels)
        return out

    def find_holed(self, _context, shots):
        out = []
        for d in shots:
            rim = np.nonzero(geom.rims(d, d.vis))[0]
            lab = core.labels(d.np, d.pt[rim], d.pt[d.nxt[rim]])
            _u, first = np.unique(lab[d.pt[rim]], return_index=True)
            out.append(np.bincount(d.cshell[rim][first], minlength=d.ns) > 1)
        return out

    def find_quads(self, _context, shots):
        return [core.shell_sum(d, (d.total != 4).astype(float)) == 0 for d in shots]

    def find_pinned(self, _context, shots):
        out = []
        for d in shots:
            hit = np.zeros(d.ns + 1, bool)
            hit[d.cshell[d.pin]] = True
            out.append(hit[:d.ns])
        return out

    def rects(self, d):
        """Khung nghiêng của từng shell: (góc cạnh dài, dài, rộng) trong không gian map."""
        p = core.to_map(d)
        order = np.argsort(d.cshell, kind='stable')
        cut = np.searchsorted(d.cshell[order], np.arange(d.ns + 1))
        return np.array([geom.tight_rect(p[order[cut[s]:cut[s + 1]]]) for s in range(d.ns)]).reshape(-1, 3)

    def find_horizontal(self, _context, shots):
        return [(np.abs(r[:, 0]) <= self.angle + 1e-6) & (r[:, 1] > r[:, 2] * 1.01) for r in map(self.rects, shots)]

    def find_vertical(self, _context, shots):
        return [(np.abs(np.abs(r[:, 0]) - math.pi / 2) <= self.angle + 1e-6) & (r[:, 1] > r[:, 2] * 1.01) for r in map(self.rects, shots)]

    def find_tilted(self, _context, shots):
        q = math.pi / 2
        return [np.abs(r[:, 0] - np.round(r[:, 0] / q) * q) > self.angle + 1e-6 for r in map(self.rects, shots)]

    def find_round(self, _context, shots):
        return [r[:, 1] <= r[:, 2] * (1 + self.tolerance / 100.0 + 1e-5) for r in map(self.rects, shots)]


class UVSK_OT_pick_linked(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_pick_linked"
    bl_label = "Select Linked theo đường Break"
    bl_description = ("Như phím L của Blender nhưng không lấy luôn miếng đã Break đang nằm sát bên. "
                      "Không có miếng nào như vậy thì nhường cho phím L gốc")

    pick: BoolProperty(name="Dưới con trỏ", default=True, options={'HIDDEN'})
    deselect: BoolProperty(name="Bỏ chọn", default=False)
    location: FloatVectorProperty(size=2, options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        near = any(keep.stuck_edges(ob.data, True) for ob in context.objects_in_mode_unique_data if ob.type == 'MESH')
        if not near or context.region.type != 'WINDOW':
            return {'PASS_THROUGH'}
        self.location = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
        return {'PASS_THROUGH'} if self.execute(context) == {'CANCELLED'} else {'FINISHED'}

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        hits = self.under(shots, np.array(self.location)) if self.pick else [core.shells_of(d, fallback=False) for d in shots]
        if not any(h.any() for h in hits):
            return {'CANCELLED'}
        core.select_faces(context, shots, [np.append(h, False)[d.shell] for d, h in zip(shots, hits)], 'SUB' if self.deselect else 'ADD')
        return {'FINISHED'}

    def under(self, shots, at):
        """Miếng chứa điểm `at`. Nhiều miếng chồng nhau thì lấy miếng chưa chọn (Shift: đang chọn) trước."""
        hits = [np.zeros(d.ns, bool) for d in shots]
        best = None
        for i, d in enumerate(shots):
            tris = np.nonzero(d.shell[d.tface] >= 0)[0]
            q = d.uv[d.tri[tris]] - at
            side = np.stack([core.cross(q[:, k], q[:, (k + 1) % 3]) for k in range(3)], 1)
            inside = (side >= 0).all(1) | (side <= 0).all(1)
            for f in d.tface[tris[inside]].tolist():
                if best is None or (d.sel_f[f] == self.deselect and not best[2]):
                    best = (i, d.shell[f], d.sel_f[f] == self.deselect)
        if best:
            hits[best[0]][best[1]] = True
        return hits


# =====================================================================
# THEO MẶT
# =====================================================================
FACE_KINDS = (
    ('STRETCH', "Bị méo", "Mặt có hình trên UV khác hình ngoài 3D"),
    ('FLIPPED', "Bị ngược", "Mặt đang lật so với map"),
    ('FOLDED', "Đè trong cùng miếng", "Các mặt của 1 miếng tự đè lên nhau"),
    ('ZERO', "Diện tích UV bằng 0", "Mặt bị dẹp trên UV, bake sẽ lỗi"),
    ('SMALL', "Nhỏ hơn số pixel", "Mặt chiếm quá ít pixel trên map"),
    ('NGON', "Không phải tứ giác", "Tam giác và n-gon"),
    ('NORMAL', "Theo hướng 3D", "Mặt có normal quay về 1 hướng"),
)


class UVSK_OT_select_faces(_Select, bpy.types.Operator):
    bl_idname = "uv.uvsk_select_faces"
    bl_label = "Chọn mặt UV"
    bl_description = "Chọn các mặt theo điều kiện"
    uses = {'STRETCH': ("tolerance",), 'SMALL': ("pixels",), 'NORMAL': ("direction", "angle")}

    kind: EnumProperty(name="Mặt", items=FACE_KINDS, default='STRETCH')
    how: EnumProperty(name="Cách chọn", items=HOW, default='SET')
    tolerance: FloatProperty(name="Méo trên", default=20.0, min=0.1, soft_max=200.0, subtype='PERCENTAGE')
    pixels: FloatProperty(name="Dưới (pixel²)", default=1.0, min=0.0, soft_max=1024.0)
    direction: EnumProperty(name="Hướng", default='Z+', items=tuple(
        (a + s, ('' if s == '+' else '-') + a, f"Trục {a}{s} của thế giới") for a in 'XYZ' for s in '+-'))
    angle: FloatProperty(name="Trong góc", subtype='ANGLE', default=math.radians(30), min=0.0, max=math.pi)

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        masks = [getattr(self, "find_" + self.kind.lower())(d) for d in shots]
        count = core.select_faces(context, shots, masks, self.how)
        name = next(k[1] for k in FACE_KINDS if k[0] == self.kind)
        self.report({'INFO'}, f"{name}: {count} mặt" if count else f"{name}: không có mặt nào")
        return {'FINISHED'}

    def find_stretch(self, d):
        return face_stretch(d) > 1 + self.tolerance / 100.0

    def find_flipped(self, d):
        return core.face_uv_area(d) * d.map.prod(1)[np.maximum(d.shell, 0)] < -1e-4

    def find_zero(self, d):
        area = np.abs(core.face_uv_area(d)) * d.map.prod(1)[np.maximum(d.shell, 0)]
        return (area < 1e-4) & (core.face_area3(d) > 1e-14)

    def find_small(self, d):
        return np.abs(core.face_uv_area(d)) * d.map.prod(1)[np.maximum(d.shell, 0)] < self.pixels

    def find_ngon(self, d):
        return d.total != 4

    def find_normal(self, d):
        q = d.co[d.cv[d.tri]]
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        n = np.stack([np.bincount(d.tface, n[:, k], d.nf) for k in range(3)], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        way = n[:, 'XYZ'.index(self.direction[0])] * (1 if self.direction[1] == '+' else -1)
        return way >= math.cos(self.angle) - 1e-6

    def find_folded(self, d):
        ok = d.shell[d.tface] >= 0
        out = np.zeros(d.nf, bool)
        if ok.any():
            out[overlap.folded_faces(d.uv[d.tri[ok]], d.shell[d.tface[ok]], d.pt[d.tri[ok]], d.tface[ok], d.ns, 0.25 / d.map.max())] = True
        return out


def face_stretch(d):
    """Độ méo của từng mặt so với tỉ lệ chung của shell: 1 = đúng hình, 1.2 = có hướng bị kéo / nén 20%."""
    tris = np.nonzero(d.shell[d.tface] >= 0)[0]
    k, area = geom.gradients(d, tris)
    a = np.maximum(area, 1e-30)
    s = k / a[:, None, None]
    half, det = (s ** 2).sum((1, 2)) * 0.5, np.abs(s[:, 0, 0] * s[:, 1, 1] - s[:, 0, 1] * s[:, 1, 0])
    root = np.sqrt(np.maximum(half ** 2 - det ** 2, 0.0))
    big, small = np.sqrt(half + root), np.sqrt(np.maximum(half - root, 0.0))
    common = np.abs(geom.shell_size(d, geom.point_pos(d)))[d.shell[d.tface[tris]]]
    worst = np.maximum(big / np.maximum(common, 1e-30), common / np.maximum(small, common * 1e-6 + 1e-30))
    total = np.maximum(np.bincount(d.tface[tris], a, d.nf), 1e-30)
    return np.bincount(d.tface[tris], worst * a, d.nf) / total


# =====================================================================
# THEO CẠNH
# =====================================================================
EDGE_KINDS = (
    ('BORDER', "Viền miếng", "Cạnh nằm trên viền của miếng UV"),
    ('SEAM', "Seam", "Cạnh đang đánh seam"),
    ('SHARP', "Sharp", "Cạnh đang đánh Sharp"),
    ('SPLIT', "Đường cắt trong miếng", "Cạnh bị cắt mà 2 bên vẫn là cùng 1 miếng (vd đường nối của ống)"),
    ('OPEN', "Mép hở của mesh", "Cạnh chỉ có 1 mặt"),
    ('MATERIAL', "Ranh giới material", "2 bên khác material"),
    ('ANGLE', "Gấp trên góc", "2 mặt gấp nhau quá góc này"),
    ('U', "Nằm ngang (U)", "Cạnh chạy theo U"),
    ('V', "Nằm dọc (V)", "Cạnh chạy theo V"),
)
LOGIC = (
    ('NONE', "Chỉ điều kiện 1", ""), ('AND', "Cả 2", "Thỏa điều kiện 1 và 2"), ('OR', "1 trong 2", "Thỏa ít nhất 1 điều kiện"),
    ('NOT', "1 mà không 2", "Vd: viền miếng mà chưa đánh seam"), ('XOR', "Chỉ đúng 1 cái", "Thỏa 1 điều kiện nhưng không thỏa cả 2"),
)


def picked_shells(d):
    """Miếng đang được chọn. Sync bật thì cạnh viền là của chung 2 miếng kề nhau: miếng có đủ cả viền mới là miếng user chọn."""
    hit = core.shells_of(d, fallback=False)
    if not d.shared or d.sel_f.any() or not d.sel_e.any():
        return hit
    rim = geom.rims(d, d.vis)
    full = np.ones(d.ns + 1, bool)
    full[d.cshell[rim & ~d.sel_e]] = full[-1] = False
    full[:-1] &= hit
    taken = np.zeros(d.ne, bool)
    taken[d.ce[rim & full[d.cshell]]] = True
    out = full[:-1].copy()
    left = d.sel_e & ~taken[d.ce] & (d.cshell >= 0)
    out[d.cshell[left]] = True
    return out


class UVSK_OT_select_edges(_Select, bpy.types.Operator):
    bl_idname = "uv.uvsk_select_edges"
    bl_label = "Chọn cạnh UV"
    bl_description = "Chọn cạnh theo điều kiện, chỉ trong các miếng đang chọn. Không chọn miếng nào thì tìm trên tất cả"

    kind: EnumProperty(name="Điều kiện 1", items=EDGE_KINDS, default='BORDER')
    logic: EnumProperty(name="Kết hợp", items=LOGIC, default='NONE')
    kind2: EnumProperty(name="Điều kiện 2", items=EDGE_KINDS, default='SEAM')
    inside: BoolProperty(name="Chỉ trong miếng đang chọn", default=True, description="Tắt: tìm trên mọi miếng")
    bend: FloatProperty(name="Góc gấp", subtype='ANGLE', default=math.radians(30), min=0.0, max=math.pi)
    slack: FloatProperty(name="Lệch hướng tối đa", subtype='ANGLE', default=math.radians(5), min=0.0, max=math.radians(45))
    how: EnumProperty(name="Cách chọn", items=HOW, default='SET')

    def draw(self, context):
        col = self.layout.column()
        col.use_property_split = True
        col.prop(self, "kind")
        col.prop(self, "logic")
        used = {self.kind}
        if self.logic != 'NONE':
            col.prop(self, "kind2")
            used.add(self.kind2)
        if 'ANGLE' in used:
            col.prop(self, "bend")
        if used & {'U', 'V'}:
            col.prop(self, "slack")
        col.prop(self, "inside")
        col.row().prop(self, "how", expand=True)

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        masks = []
        picked = [picked_shells(d) for d in shots]
        inside = self.inside and any(p.any() for p in picked)
        for d, mine in zip(shots, picked):
            m = self.find(d, self.kind)
            if self.logic != 'NONE':
                o = self.find(d, self.kind2)
                m = {'AND': m & o, 'OR': m | o, 'NOT': m & ~o, 'XOR': m ^ o}[self.logic]
            if inside:
                m = m & np.append(mine, False)[d.cshell]
            masks.append(m & d.vis[d.face])
        core.select_edges(context, shots, masks, self.how)
        count = sum(len(np.unique(d.ce[m])) for d, m in zip(shots, masks))
        self.report({'INFO'}, f"Đã tìm thấy {count} cạnh" if count else "Không có cạnh nào thỏa điều kiện")
        return {'FINISHED'}

    def find(self, d, kind):
        a, b = d.pairs
        out = np.zeros(d.n, bool)
        if kind == 'BORDER':
            return geom.rims(d, d.vis)
        if kind == 'SEAM':
            return d.seam[d.ce]
        if kind == 'SHARP':
            return d.sharp[d.ce]
        if kind == 'OPEN':
            return np.bincount(d.ce, minlength=d.ne)[d.ce] == 1
        if kind in {'SPLIT', 'MATERIAL', 'ANGLE'}:
            fa, fb = d.face[a], d.face[b]
            if kind == 'SPLIT':
                m = ~d.joined & (d.shell[fa] == d.shell[fb]) & (d.shell[fa] >= 0)
            elif kind == 'MATERIAL':
                m = d.mat[fa] != d.mat[fb]
            else:
                q = d.co[d.cv[d.tri]]
                n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
                n = np.stack([np.bincount(d.tface, n[:, k], d.nf) for k in range(3)], 1)
                n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
                m = np.einsum('ij,ij->i', n[fa], n[fb]) * np.where(d.same_dir, -1, 1) < math.cos(self.bend) - 1e-6
            out[a[m]] = out[b[m]] = True
            return out
        p = core.to_map(d)
        v = np.abs(p[d.nxt] - p)
        long, short = (v[:, 0], v[:, 1]) if kind == 'U' else (v[:, 1], v[:, 0])
        return (long > 1e-9) & (short <= long * math.tan(self.slack) + 1e-9)


# =====================================================================
# CÔ LẬP
# =====================================================================
class UVSK_OT_select_run(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_select_run"
    bl_label = "Chọn Loop / Ring"
    bl_description = "Từ 1 hoặc vài cạnh đang chọn, chọn nối tiếp cả hàng cạnh (Loop) hoặc cả dãy cạnh song song (Ring)"

    kind: EnumProperty(name="Chọn", default='LOOP', items=(
        ('LOOP', "Loop", "Các cạnh nối đuôi nhau thành 1 hàng"), ('RING', "Ring", "Các cạnh song song nằm cạnh nhau")))

    def execute(self, context):
        if not core.in_uv_editor(context):              # 3D View: theo lưới của mesh, không dừng ở seam
            if not context.scene.tool_settings.mesh_select_mode[1]:
                self.report({'WARNING'}, "Hãy dùng kiểu chọn cạnh và chọn ít nhất 1 cạnh")
                return {'CANCELLED'}
            if "loop_multi_select" not in dir(bpy.ops.mesh):                    # 5.x tách thành 2 lệnh
                return (bpy.ops.mesh.select_edge_ring_multi if self.kind == 'RING' else bpy.ops.mesh.select_edge_loop_multi)()
            return bpy.ops.mesh.loop_multi_select(ring=self.kind == 'RING')
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        masks, before = [], 0
        for d in shots:
            use = d.sel_e & d.vis[d.face] if d.mode != 'FACE' else np.zeros(d.n, bool)
            before += int(use.sum())
            masks.append(run_edges(d, np.nonzero(use)[0], self.kind == 'RING') if use.any() else use)
        if not before:
            self.report({'WARNING'}, "Hãy dùng kiểu chọn cạnh và chọn ít nhất 1 cạnh UV")
            return {'CANCELLED'}
        core.select_edges(context, shots, masks)
        return {'FINISHED'}


def run_edges(d, corners, ring):
    """Nối dài các cạnh UV ở corners thành loop / ring → mask theo góc mặt."""
    link = np.full(d.n, -1)
    a, b = d.pairs
    link[a[d.joined]], link[b[d.joined]] = b[d.joined], a[d.joined]
    count = np.bincount(d.pt, minlength=d.np)           # số mặt quanh mỗi điểm UV
    rim = link < 0
    edge_of = {}                                        # điểm → các cạnh viền đi qua
    for c in np.nonzero(rim & d.vis[d.face])[0].tolist():
        for p in (int(d.pt[c]), int(d.pt[d.nxt[c]])):
            edge_of.setdefault(p, []).append(c)
    pos = geom.point_pos(d)
    pt, nxt, prv, total, start, face = (x.tolist() for x in (d.pt, d.nxt, d.prv, d.total, d.start, d.face))
    link, count = link.tolist(), count.tolist()
    out = np.zeros(d.n, bool)

    def mark(c):
        out[c] = True
        if link[c] >= 0:
            out[link[c]] = True

    def across(c, p):
        """Cạnh còn lại của mặt chứa c tại điểm p."""
        return prv[c] if pt[c] == p else nxt[c]

    def ahead(c, p):
        """Cạnh đi tiếp sau cạnh c khi tới điểm p, -1 nếu hết."""
        if link[c] >= 0:
            if p in edge_of or count[p] != 4:
                return -1
            y = link[across(c, p)]
            return across(y, p)
        near = [x for x in edge_of.get(p, ()) if x != c]
        if len(near) != 1:
            return -1
        if count[p] != 2:                               # góc của miếng: chỉ đi tiếp khi viền gần như thẳng
            u, v = (pos[p] - pos[pt[nxt[x]] if pt[x] == p else pt[x]] for x in (c, near[0]))
            if -float(u @ v) < 0.7 * float(np.hypot(*u) * np.hypot(*v)):
                return -1
        return near[0]
    for c in corners.tolist():
        if ring:
            mark(c)
            for x in (c, link[c]):
                while x >= 0 and total[face[x]] == 4:
                    s = start[face[x]]
                    x = s + (x - s + 2) % 4
                    if out[x] and x not in (c, link[c]):
                        break
                    mark(x)
                    if x in (c, link[c]):
                        break
                    x = link[x]
            continue
        mark(c)
        for p in (pt[c], pt[nxt[c]]):
            x, q = c, p
            while True:
                x = ahead(x, q)
                if x < 0 or x in (c, link[c]):
                    break
                mark(x)
                q = pt[nxt[x]] if pt[x] == q else pt[x]
    return out


class UVSK_OT_isolate(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_isolate"
    bl_label = "Cô lập miếng"
    bl_description = "Ẩn mọi miếng không được chọn để làm riêng miếng đang chọn. Bấm lần nữa để hiện lại (mặt user tự ẩn trước đó vẫn ẩn)"

    def execute(self, context):
        obs = [ob for ob in context.objects_in_mode_unique_data if ob.type == 'MESH']
        back = 0
        for ob in obs:
            bm = bmesh.from_edit_mesh(ob.data)
            layer = bm.faces.layers.bool.get(ISOLATED)
            if layer is None:
                continue
            for f in bm.faces:
                if f[layer]:
                    f[layer] = False
                    if f.hide:
                        f.hide_set(False)
                        back += 1
                        if not core.use_sync(context):
                            f.select_set(True)          # Sync tắt: mặt phải được chọn bên 3D mới hiện trong UV Editor
            bmesh.update_edit_mesh(ob.data, loop_triangles=False, destructive=False)
        if back:
            self.report({'INFO'}, f"Đã hiện lại {back} mặt")
            return {'FINISHED'}
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        hits = [core.shells_of(d, fallback=False) for d in shots]
        if not any(h.any() for h in hits):
            self.report({'WARNING'}, "Chọn miếng cần giữ lại trước")
            return {'CANCELLED'}
        if not any((d.vis & ~np.append(h, False)[d.shell]).any() for d, h in zip(shots, hits)):
            self.report({'INFO'}, "Không còn miếng nào khác để ẩn")
            return {'CANCELLED'}
        gone = 0
        seen = {d.me.name_full for d in shots}
        for d, h in zip(shots, hits):
            bm = bmesh.from_edit_mesh(d.me)
            layer = bm.faces.layers.bool.get(ISOLATED) or bm.faces.layers.bool.new(ISOLATED)
            bm.faces.ensure_lookup_table()
            for f in np.nonzero(d.vis & ~np.append(h, False)[d.shell])[0].tolist():
                bm.faces[f][layer] = True
                bm.faces[f].hide_set(True)
                gone += 1
            bm.select_flush_mode()                      # ẩn mặt làm mất chọn cả cạnh chung của miếng giữ lại
            bmesh.update_edit_mesh(d.me, loop_triangles=False, destructive=False)
        self.report({'INFO'}, f"Đã ẩn {gone} mặt trên {len(seen)} object, bấm lại để hiện")
        return {'FINISHED'}


classes = (
    UVSK_OT_select_shells,
    UVSK_OT_pick_linked,
    UVSK_OT_select_faces,
    UVSK_OT_select_edges,
    UVSK_OT_select_run,
    UVSK_OT_isolate,
)
