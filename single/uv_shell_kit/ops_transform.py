"""Nhóm lệnh dời / xoay / lật / căn / ngẫu nhiên / World Orient và Break (tách miếng)."""

import math

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, IntVectorProperty

from . import core, geom, overlap
from .core import Base, EditBase

PIVOTS = (
    ('SHELL', "Từng miếng", "Mỗi miếng quanh tâm của chính nó"),
    ('COMMON', "Tâm chung", "Cả nhóm quanh tâm của khung bao chung"),
    ('CURSOR', "Con trỏ 2D", "Quanh con trỏ 2D của UV Editor"),
)


def add_shells(d, delta):
    """Dời từng shell: delta (d.ns, 2) theo UV."""
    d.uv = d.uv + np.append(np.where(d.pick[:, None], delta, 0.0), [[0.0, 0.0]], 0)[d.cshell]


def common_bounds(shots):
    """Khung bao chung của mọi shell đang xử lý."""
    lo = np.min([d.uv[d.cpick].min(0) for d in shots if d.cpick.any()], 0)
    hi = np.max([d.uv[d.cpick].max(0) for d in shots if d.cpick.any()], 0)
    return lo, hi


def pivots(context, shots, kind):
    """Tâm biến đổi của từng shell, tọa độ UV: [mảng (ns, 2)]. None nếu không có con trỏ 2D."""
    if kind == 'SHELL':
        out = []
        for d in shots:
            lo, hi = geom.shell_bounds(d)
            out.append((lo + hi) * 0.5)
        return out
    point = core.cursor_uv(context) if kind == 'CURSOR' else np.mean(common_bounds(shots), 0)
    return None if point is None else [np.tile(point, (d.ns, 1)) for d in shots]


def spin_shells(d, angle, pivot):
    """Xoay các shell đang xử lý trong không gian map. angle: (ns,), pivot: (ns, 2) tọa độ UV."""
    c = np.nonzero(d.cpick)[0]
    s = d.cshell[c]
    scale = d.scale[s]
    d.uv[c] = geom.spin(d.uv[c] * scale, angle[s], pivot[s] * scale) / scale


class UVSK_OT_rotate(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_rotate"
    bl_label = "Xoay miếng UV"
    bl_description = "Xoay các miếng đang chọn. Map không vuông vẫn giữ đúng hình, không bị méo"
    panel = {"angle": "angle", "pivot": "pivot"}

    angle: FloatProperty(name="Góc", subtype='ANGLE', default=math.pi / 2, soft_min=-math.pi, soft_max=math.pi)
    clockwise: BoolProperty(name="Theo kim đồng hồ", default=False)
    pivot: EnumProperty(name="Quanh", items=PIVOTS, default='SHELL')

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, count, _ = got
        centers = pivots(context, shots, self.pivot)
        if centers is None:
            self.report({'WARNING'}, "Không có UV Editor nào đang mở nên không có con trỏ 2D")
            return {'CANCELLED'}
        angle = -self.angle if self.clockwise else self.angle
        for d, c in zip(shots, centers):
            spin_shells(d, np.full(d.ns, angle), c)
        return self.finish(context, shots, f"Đã xoay {count} miếng {math.degrees(angle):g}°")


class UVSK_OT_flip(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_flip"
    bl_label = "Lật miếng UV"
    bl_description = "Lật gương các miếng đang chọn theo U hoặc V"
    panel = {"pivot": "pivot"}

    axis: EnumProperty(name="Trục", items=(('U', "Lật ngang (U)", "Trái thành phải"), ('V', "Lật dọc (V)", "Trên thành dưới")))
    pivot: EnumProperty(name="Quanh", items=PIVOTS, default='SHELL')
    only_flipped: BoolProperty(name="Chỉ miếng đang bị ngược", default=False,
                               description="Chỉ lật lại những miếng đang soi gương, miếng đúng chiều để yên")

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, count, _ = got
        if self.only_flipped:
            count = 0
            for d in shots:
                d.pick &= core.shell_sum(d, core.face_uv_area(d)) < 0
                d.cpick = np.append(d.pick, False)[d.cshell]
                count += int(d.pick.sum())
            if not count:
                self.report({'INFO'}, "Không có miếng nào bị ngược")
                return {'FINISHED'}
        centers = pivots(context, shots, self.pivot)
        if centers is None:
            self.report({'WARNING'}, "Không có UV Editor nào đang mở nên không có con trỏ 2D")
            return {'CANCELLED'}
        k = 'UV'.index(self.axis)
        for d, c in zip(shots, centers):
            m = d.cpick
            d.uv[m, k] = 2.0 * c[d.cshell[m], k] - d.uv[m, k]
        return self.finish(context, shots, f"Đã lật {count} miếng theo {self.axis}")


class UVSK_OT_move(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_move"
    bl_label = "Dời miếng UV"
    bl_description = "Dời các miếng đang chọn đúng 1 bước (1 = sang ô UV kế bên)"
    panel = {"step": "step"}

    direction: FloatVectorProperty(name="Hướng", size=2, default=(1.0, 0.0), options={'HIDDEN'})
    step: FloatProperty(name="Bước", default=1.0, min=0.0, soft_max=10.0, precision=4, description="1 = đúng 1 ô UV")

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, count, _ = got
        delta = np.array(self.direction, np.float64) * self.step
        for d in shots:
            add_shells(d, np.tile(delta, (d.ns, 1)))
        return self.finish(context, shots, f"Đã dời {count} miếng ({delta[0]:+g}, {delta[1]:+g})")


class UVSK_OT_to_tile(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_to_tile"
    bl_label = "Đưa miếng UV vào ô"
    bl_description = "Đưa các miếng đang chọn vào 1 ô UV, giữ nguyên vị trí trong ô. Ô (0, 0) là vùng 0-1"

    tile: IntVectorProperty(name="Ô (U, V)", size=2, default=(0, 0))
    group: BoolProperty(name="Đi cả nhóm", default=False, description="Coi các miếng đang chọn là 1 khối, giữ nguyên khoảng cách giữa chúng")

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, count, _ = got
        goal = np.array(self.tile, np.float64)
        mid = np.mean(common_bounds(shots), 0)
        for d in shots:
            if not self.group:
                lo, hi = geom.shell_bounds(d)
                mid = (lo + hi) * 0.5
            add_shells(d, np.broadcast_to(goal - np.floor(mid), (d.ns, 2)))
        return self.finish(context, shots, f"Đã đưa {count} miếng vào ô ({self.tile[0]}, {self.tile[1]})")


class UVSK_OT_shift_overlap(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_shift_overlap"
    bl_label = "Dời miếng chồng sang ô khác"
    bl_description = ("Trong mỗi chồng giữ lại miếng to nhất, các miếng còn lại dời sang ô UV kế bên "
                      "(texture vẫn khớp vì ảnh lặp lại, bake thì không đè nhau)")

    direction: EnumProperty(name="Sang", items=(
        ('U+', "Phải (U+)", ""), ('U-', "Trái (U-)", ""), ('V+', "Trên (V+)", ""), ('V-', "Dưới (V-)", "")))
    spread: BoolProperty(name="Mỗi lớp 1 ô riêng", default=False,
                         description="Lớp thứ 2 sang ô 1, lớp thứ 3 sang ô 2... để không miếng nào còn chồng nhau. Tắt: dồn hết vào 1 ô")
    skip_pinned: BoolProperty(name="Bỏ qua miếng có ghim", default=True)

    def execute(self, context):
        got = self.begin(context, self.skip_pinned)
        if not got:
            return {'CANCELLED'}
        shots, _count, skipped = got
        a, b, off, total = overlap.shell_overlaps(shots, [d.pick for d in shots])
        if not len(a):
            self.report({'INFO'}, "Không có miếng nào chồng nhau")
            return {'FINISHED'}
        area = np.concatenate([np.abs(core.shell_sum(d, core.face_uv_area(d))) for d in shots])
        near = {}
        for x, y in zip(a.tolist(), b.tolist()):
            near.setdefault(x, []).append(y)
            near.setdefault(y, []).append(x)
        layer = {}
        for x in sorted(near, key=lambda i: (-round(area[i], 9), i)):
            used = {layer[y] for y in near[x] if y in layer}
            k = 0
            while k in used:
                k += 1
            layer[x] = k
        step = np.zeros(2)
        step['UV'.index(self.direction[0])] = 1.0 if self.direction[1] == '+' else -1.0
        tiles = np.zeros(total)
        for x, k in layer.items():
            tiles[x] = k if self.spread else min(k, 1)
        for d, o in zip(shots, off):
            add_shells(d, tiles[o:o + d.ns, None] * step)
        return self.finish(context, shots, f"Đã dời {int((tiles > 0).sum())} miếng chồng sang ô khác", skipped)


# =====================================================================
# CĂN
# =====================================================================
ALIGN = (
    ('LT', "Góc trên trái", ""), ('T', "Mép trên", ""), ('RT', "Góc trên phải", ""),
    ('L', "Mép trái", ""), ('C', "Chính giữa", ""), ('R', "Mép phải", ""),
    ('LB', "Góc dưới trái", ""), ('B', "Mép dưới", ""), ('RB', "Góc dưới phải", ""),
    ('CU', "Giữa theo U", "Các miếng thẳng hàng trên 1 đường dọc"), ('CV', "Giữa theo V", "Các miếng thẳng hàng trên 1 đường ngang"),
)
TARGETS = (
    ('SELECTION', "Khung chung", "Căn theo khung bao của mọi miếng đang chọn"),
    ('TILE', "Ô UV", "Căn vào mép ô UV mà miếng đang nằm"),
    ('CURSOR', "Con trỏ 2D", "Căn vào con trỏ 2D"),
    ('ACTIVE', "Miếng active", "Căn theo miếng chứa mặt active (mặt chọn sau cùng)"),
)


def align_shift(where, lo, hi, tlo, thi):
    """Độ dời để khung (lo, hi) khớp khung đích (tlo, thi) theo kiểu căn."""
    out = np.zeros_like(lo)
    mid, tmid = (lo + hi) * 0.5, (tlo + thi) * 0.5
    if 'L' in where:
        out[..., 0] = tlo[..., 0] - lo[..., 0]
    elif 'R' in where:
        out[..., 0] = thi[..., 0] - hi[..., 0]
    elif where in {'C', 'CU'}:
        out[..., 0] = tmid[..., 0] - mid[..., 0]
    if 'T' in where:
        out[..., 1] = thi[..., 1] - hi[..., 1]
    elif 'B' in where:
        out[..., 1] = tlo[..., 1] - lo[..., 1]
    elif where in {'C', 'CV'}:
        out[..., 1] = tmid[..., 1] - mid[..., 1]
    return out


class UVSK_OT_align(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_align"
    bl_label = "Căn miếng / điểm UV"
    bl_description = "Căn miếng UV theo mép, góc hoặc tâm. Đang chọn điểm / cạnh lẻ thì căn thẳng các điểm đó"
    panel = {"target": "align_to", "group": "align_group"}

    where: EnumProperty(name="Căn", items=ALIGN, default='L')
    target: EnumProperty(name="Theo", items=TARGETS, default='SELECTION')
    mode: EnumProperty(name="Đối tượng", default='AUTO', items=(
        ('AUTO', "Tự động", "Kiểu chọn mặt: căn miếng. Kiểu chọn điểm / cạnh: căn các điểm đang chọn"),
        ('SHELL', "Miếng", "Luôn dời nguyên miếng"),
        ('POINT', "Điểm", "Dời các điểm UV đang chọn về cùng 1 đường")))
    group: BoolProperty(name="Đi cả nhóm", default=False, description="Dời tất cả như 1 khối, không đổi vị trí so với nhau")

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, count, _ = got
        points = self.mode == 'POINT' or (self.mode == 'AUTO' and shots[0].edit and shots[0].mode != 'FACE' and any(
            (d.sel_v & ~d.sel_f[d.face]).any() for d in shots))
        box = self.goal(context, shots, points)
        if box is None:
            return {'CANCELLED'}
        if points:
            return self.align_points(context, shots, box)
        if self.group:
            lo, hi = common_bounds(shots)
            tile = np.floor((lo + hi) * 0.5)
            tlo, thi = box or (tile, tile + 1.0)
            for d in shots:
                add_shells(d, np.tile(align_shift(self.where, lo, hi, tlo, thi), (d.ns, 1)))
        else:
            for d in shots:
                lo, hi = geom.shell_bounds(d)
                tile = np.floor((lo + hi) * 0.5)
                tlo, thi = box or (tile, tile + 1.0)
                add_shells(d, align_shift(self.where, lo, hi, np.broadcast_to(tlo, lo.shape), np.broadcast_to(thi, lo.shape)))
        return self.finish(context, shots, f"Đã căn {count} miếng")

    def goal(self, context, shots, points):
        """Khung đích (lo, hi); () = theo ô UV của từng miếng; None = không có đích."""
        if self.target == 'TILE':
            return ()
        if self.target == 'CURSOR':
            c = core.cursor_uv(context)
            if c is None:
                self.report({'WARNING'}, "Không có UV Editor nào đang mở nên không có con trỏ 2D")
                return None
            return c, c
        if self.target == 'ACTIVE':
            for d in shots:
                if d.ob == context.active_object and d.active >= 0 and d.shell[d.active] >= 0:
                    m = d.cshell == d.shell[d.active]
                    return d.uv[m].min(0), d.uv[m].max(0)
            self.report({'WARNING'}, "Không có mặt active: bấm chọn 1 mặt của miếng làm mốc sau cùng")
            return None
        if points:
            sel = [d.uv[d.sel_v] for d in shots if d.sel_v.any()]
            return (np.min([p.min(0) for p in sel], 0), np.max([p.max(0) for p in sel], 0)) if sel else ()
        return common_bounds(shots)

    def align_points(self, context, shots, box):
        n = 0
        for d in shots:
            m = np.nonzero(d.sel_v)[0]
            if not len(m):
                continue
            lo = hi = d.uv[m]
            tile = np.floor(lo)
            tlo, thi = box or (tile, tile + 1.0)
            d.uv[m] = lo + align_shift(self.where, lo, hi, np.broadcast_to(tlo, lo.shape), np.broadcast_to(thi, lo.shape))
            n += int(d.sel_p.sum())
        if not n:
            self.report({'WARNING'}, "Chưa chọn điểm UV nào")
            return {'CANCELLED'}
        return self.finish(context, shots, f"Đã căn {n} điểm UV")


class UVSK_OT_straighten(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_straighten"
    bl_label = "Xoay miếng cho thẳng"
    bl_description = "Xoay nguyên miếng để cạnh đang chọn nằm ngang / dọc. Không chọn cạnh nào thì dựa vào viền của miếng"

    axis: EnumProperty(name="Nằm", items=(
        ('AUTO', "Trục gần nhất", "Xoay ít nhất có thể"), ('U', "Ngang", "Cạnh mẫu nằm ngang"), ('V', "Dọc", "Cạnh mẫu nằm dọc")))

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, _count, _ = got
        turned = 0
        for d in shots:
            p = core.to_map(d)
            vec = p[d.nxt] - p
            use = d.sel_e & ~d.sel_f[d.face] & d.cpick if d.edit else np.zeros(d.n, bool)
            has = np.zeros(d.ns, bool)
            has[d.cshell[use]] = True
            use |= geom.rims(d, d.vis) & d.cpick & ~np.append(has, False)[d.cshell]
            lab, v = d.cshell[use], vec[use]
            if self.axis == 'AUTO':
                ang = geom.straight_angles(lab, v, d.ns, 0.05)
            else:                                       # hướng chung của các cạnh mẫu (không phân biệt chiều)
                a, w = np.arctan2(v[:, 1], v[:, 0]) * 2.0, np.hypot(v[:, 0], v[:, 1])
                s, c = np.bincount(lab, w * np.sin(a), d.ns), np.bincount(lab, w * np.cos(a), d.ns)
                ang = -np.arctan2(s, c) * 0.5 + (math.pi / 2 if self.axis == 'V' else 0.0)
                ang = (ang + math.pi / 2) % math.pi - math.pi / 2
            ang = np.where(d.pick & np.isfinite(ang) & (np.abs(ang) > 1e-7), ang, 0.0)
            turned += int((ang != 0).sum())
            lo, hi = geom.shell_bounds(d)
            spin_shells(d, ang, (lo + hi) * 0.5)
        if not turned:
            self.report({'INFO'}, "Các miếng đã thẳng sẵn (hoặc viền tròn, không có cạnh nào để dựa vào)")
            return {'FINISHED'}
        return self.finish(context, shots, f"Đã xoay thẳng {turned} miếng")


# =====================================================================
# NGẪU NHIÊN
# =====================================================================
class UVSK_OT_random(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_random"
    bl_label = "Ngẫu nhiên hóa miếng UV"
    bl_description = "Dời / xoay / phóng / lật ngẫu nhiên từng miếng, để texture lặp không bị lộ"

    move: FloatVectorProperty(name="Dời tối đa", size=2, default=(0.5, 0.5), min=0.0, soft_max=1.0, precision=3,
                              description="Mỗi miếng dời ngẫu nhiên trong khoảng ± giá trị này")
    turn: FloatProperty(name="Xoay tối đa", subtype='ANGLE', default=0.0, min=0.0, max=math.pi)
    turn_step: FloatProperty(name="Nấc xoay", subtype='ANGLE', default=0.0, min=0.0, max=math.pi,
                             description="Vd 90°: chỉ xoay 0 / 90 / 180 / 270. 0 = xoay tự do")
    scale: FloatVectorProperty(name="Phóng (nhỏ - lớn)", size=2, default=(1.0, 1.0), min=0.01, soft_max=4.0, precision=3)
    flip_u: FloatProperty(name="Lật U", subtype='FACTOR', default=0.0, min=0.0, max=1.0, description="Xác suất lật ngang")
    flip_v: FloatProperty(name="Lật V", subtype='FACTOR', default=0.0, min=0.0, max=1.0, description="Xác suất lật dọc")
    inside: BoolProperty(name="Không ra khỏi ô UV", default=False, description="Giữ miếng nằm trong ô UV hiện tại của nó")
    stack: BoolProperty(name="Miếng chồng nhau đi chung", default=False, description="Các miếng đang chồng lên nhau vẫn nằm chồng như cũ")
    skip_pinned: BoolProperty(name="Bỏ qua miếng có ghim", default=True)
    seed: IntProperty(name="Seed", default=0, min=0)

    def execute(self, context):
        got = self.begin(context, self.skip_pinned)
        if not got:
            return {'CANCELLED'}
        shots, count, skipped = got
        off = np.cumsum([0] + [d.ns for d in shots])
        total = int(off[-1])
        unit = np.arange(total)
        if self.stack:
            a, b, _off, _total = overlap.shell_overlaps(shots, [d.pick for d in shots])
            unit = core.labels(total, a, b)
        rows = [np.nonzero(d.cpick)[0] for d in shots]
        group = [unit[o + d.cshell[c]] for d, o, c in zip(shots, off, rows)]
        lab = np.concatenate(group)

        def box():
            return core.bounds_by(lab, np.concatenate([d.uv[c] for d, c in zip(shots, rows)]), total)
        lo, hi = box()
        mid = np.zeros((total, 2))
        used = np.unique(lab)
        mid[used] = (lo[used] + hi[used]) * 0.5

        # rút đủ số cho mọi miếng: đổi 1 thông số không làm xáo trộn các thông số khác
        r = np.random.default_rng(self.seed).random((total, 6))
        turn = (r[:, 2] * 2.0 - 1.0) * self.turn
        if self.turn_step > 1e-6:
            n = int(self.turn / self.turn_step + 1e-6)
            full = 2 * n * self.turn_step > math.tau - 1e-6     # +180° và -180° là 1
            turn = (np.floor(r[:, 2] * (2 * n + (not full))) - n) * self.turn_step
        low, high = min(self.scale), max(self.scale)
        size = low * (high / low) ** r[:, 3]
        sign = np.where(r[:, 4:6] < (self.flip_u, self.flip_v), -1.0, 1.0)
        delta = (r[:, :2] * 2.0 - 1.0) * np.array(self.move)
        for d, c, g in zip(shots, rows, group):
            s = d.scale[d.cshell[c]]
            p = (d.uv[c] - mid[g]) * s * size[g, None] * sign[g]
            d.uv[c] = geom.spin(p, turn[g], np.zeros(2)) / s + mid[g] + delta[g]
        if self.inside:
            lo, hi = box()
            tile = np.floor(mid[used])
            lo, hi = lo[used], hi[used]
            back = np.zeros((total, 2))
            back[used] = np.where(hi - lo > 1.0, tile + 0.5 - (lo + hi) * 0.5,
                                  np.maximum(tile - lo, 0.0) + np.minimum(tile + 1.0 - hi, 0.0))
            for d, c, g in zip(shots, rows, group):
                d.uv[c] += back[g]
        return self.finish(context, shots, f"Đã ngẫu nhiên hóa {count} miếng", skipped)


# =====================================================================
# WORLD ORIENT
# =====================================================================
def world_angles(d, local=False, flat=math.radians(10)):
    """Góc cần xoay để hướng lên (trục Z, mặt nằm ngang thì trục Y) của từng shell chỉ lên trên trong map.
    Shell không có hướng rõ (cầu, ống trải tròn) trả về nan."""
    keep = np.nonzero(d.shell[d.tface] >= 0)[0]
    tri, sh = d.tri[keep], d.shell[d.tface[keep]]
    q = (d.local if local else d.co)[d.cv[tri]]
    p = core.to_map(d)[tri]
    e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    f1, f2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    nor = np.cross(e1, e2)
    n2 = np.maximum(np.einsum('ij,ij->i', nor, nor), 1e-30)
    area = np.sqrt(n2)
    unit = nor / area[:, None]
    total = np.maximum(np.bincount(sh, area, d.ns), 1e-30)

    def toward(up):
        """Hướng trong map mà đi theo đó thì lên cao nhanh nhất, và độ đồng thuận giữa các mặt (0..1)."""
        t = up - unit * (unit @ up)[:, None]
        a = np.einsum('ij,ij->i', np.cross(t, e2), nor) / n2
        b = np.einsum('ij,ij->i', np.cross(e1, t), nor) / n2
        v = a[:, None] * f1 + b[:, None] * f2
        size = np.hypot(v[:, 0], v[:, 1])
        w = area * np.linalg.norm(t, axis=1)
        v *= np.where(size > 1e-12, w / np.maximum(size, 1e-12), 0.0)[:, None]
        s = core.sum_by(sh, v, d.ns)
        return s, np.hypot(s[:, 0], s[:, 1]) / np.maximum(np.bincount(sh, w, d.ns), 1e-30)
    tilt = np.bincount(sh, area * (1.0 - unit[:, 2] ** 2), d.ns) / total
    z, sure_z = toward(np.array((0.0, 0.0, 1.0)))
    y, sure_y = toward(np.array((0.0, 1.0, 0.0)))
    use_y = (tilt < math.sin(flat) ** 2) | ((sure_z < 0.2) & (sure_y > sure_z))
    v, sure = np.where(use_y[:, None], y, z), np.where(use_y, sure_y, sure_z)
    return np.where(sure > 0.05, math.pi / 2 - np.arctan2(v[:, 1], v[:, 0]), np.nan)


class UVSK_OT_world_orient(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_world_orient"
    bl_label = "World Orient"
    bl_description = ("Xoay từng miếng để phía trên của mặt ngoài 3D cũng là phía trên của map (vân gỗ, vết chảy đúng hướng). "
                      "Mặt nằm ngang thì lấy trục Y làm phía trên")

    space: EnumProperty(name="Trục của", items=(('WORLD', "Scene", "Theo trục thế giới"), ('LOCAL', "Object", "Theo trục riêng của object")))
    snap: FloatProperty(name="Bắt thẳng cạnh", subtype='ANGLE', default=math.radians(5), min=0.0, max=math.radians(45),
                        description="Viền miếng lệch so với ngang / dọc dưới mức này thì ưu tiên cho viền thẳng hẳn")
    steps: BoolProperty(name="Chỉ xoay theo nấc 90°", default=False, description="Giữ nguyên độ nghiêng hiện tại của miếng")
    skip_pinned: BoolProperty(name="Bỏ qua miếng có ghim", default=True)

    def execute(self, context):
        got = self.begin(context, self.skip_pinned)
        if not got:
            return {'CANCELLED'}
        shots, count, skipped = got
        lost, quarter = 0, math.pi / 2
        for d in shots:
            ang = world_angles(d, self.space == 'LOCAL')
            lost += int((d.pick & np.isnan(ang)).sum())
            if self.steps:
                ang = np.round(ang / quarter) * quarter
            elif self.snap > 0:
                p = core.to_map(d)
                use = geom.rims(d, d.vis) & d.cpick
                s = geom.straight_angles(d.cshell[use], (p[d.nxt] - p)[use], d.ns)
                near = s + np.round((ang - s) / quarter) * quarter
                ang = np.where(np.abs(near - ang) <= self.snap, near, ang)
            ang = np.where(np.isfinite(ang), ang, 0.0)
            ang = (ang + math.pi) % math.tau - math.pi
            lo, hi = geom.shell_bounds(d)
            spin_shells(d, np.where(np.abs(ang) < 1e-7, 0.0, ang), (lo + hi) * 0.5)
        text = f"World Orient {count - lost} miếng"
        if lost:
            text += f", {lost} miếng không có hướng rõ nên để yên"
        return self.finish(context, shots, text, skipped)


# =====================================================================
# BREAK
# =====================================================================
def island_mode(context):
    """UV Editor đang ở kiểu chọn Island: Blender gộp shell lệch dưới 0.0001 nên phải chừa rộng hơn."""
    ts = context.scene.tool_settings
    if hasattr(ts, "use_uv_select_island"):
        return ts.use_uv_select_island
    return ts.uv_select_mode == 'ISLAND' and not ts.use_uv_select_sync


def break_faces(d, sel, seam=True, wide=False):
    """Tách các mặt trong mask sel ra khỏi phần còn lại. Trả về số cạnh đã cắt."""
    a, b = d.pairs
    fa, fb = d.face[a], d.face[b]
    border = np.nonzero(d.touch & (sel[fa] != sel[fb]))[0]
    if not len(border):
        return 0
    edges = np.unique(d.ce[a[border]])
    wall = np.zeros(d.ne, bool)
    wall[edges] = True
    core.write_edges(d, d.seam | wall if seam else None, d.cut | wall)
    core.build_shells(d, wall)

    # góc của phần vừa tách đang trùng chỗ với phần còn lại: 2 đầu cạnh cắt, và chỗ chỉ chạm nhau ở 1 điểm
    own = sel[fa[border]]
    ends = (np.where(own, a[border], d.b0[border]), np.where(own, d.nxt[a[border]], d.b1[border]))
    rim = np.zeros(d.nv, bool)
    rim[d.cv[ends[0]]] = rim[d.cv[ends[1]]] = True
    near = np.nonzero(rim[d.cv])[0]
    key = np.concatenate((d.cv[near, None].astype(np.int64), d.uv0[near].view(np.int32).astype(np.int64)), 1)
    _u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    in_sel = sel[d.face[near]]
    both = (np.bincount(inv, in_sel) > 0) & (np.bincount(inv, ~in_sel) > 0)
    core.nudge(d, np.unique(np.concatenate((*ends, near[both[inv] & in_sel]))),
               core.WIDE if wide else None if seam else core.LOOSE)
    return len(edges)


def select_piece(context, shots, masks):
    """Chỉ còn phần vừa tách được chọn, góc của miếng kề không dính theo."""
    sync = core.use_sync(context)
    if sync and not (core.V5 and core.in_uv_editor(context)):
        core.select_faces(context, shots, masks)
        return
    for d, m in zip(shots, masks):
        bm = bmesh.from_edit_mesh(d.me)
        c = m[d.face]
        if sync:                                        # 5.x: giữ kiểu chọn điểm / cạnh, cờ riêng cho từng góc mặt
            bm.uv_select_sync_valid = True
        core.set_loop_flags(d, bm, c, c, m)
        bmesh.update_edit_mesh(d.me, loop_triangles=False, destructive=False)


class UVSK_OT_break(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_break"
    bl_label = "Break (tách miếng UV)"
    bl_description = "Tách các mặt UV đang chọn thành miếng riêng. Dời đi, dời về, đặt chồng lên miếng cũ đều không bị dính lại"

    seam: BoolProperty(name="Đánh seam ở đường cắt", default=True,
                       description="Seam giúp mọi lệnh UV (cả addon khác) hiểu đây là 2 miếng. Tắt: chỉ tách UV, lệch 0.00002")

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        if not any(d.sel_f.any() for d in shots):
            self.report({'WARNING'}, "Chọn trọn các mặt UV cần tách rồi bấm Break")
            return {'CANCELLED'}
        cut = faces = 0
        wide = island_mode(context)
        for d in shots:
            n = break_faces(d, d.sel_f, self.seam, wide)
            if n:
                cut += n
                faces += int(d.sel_f.sum())
                core.write_uv(d, apart=False)
                core.update(d, context)
        select_piece(context, shots, [d.sel_f for d in shots])
        self.report({'INFO'}, f"Đã tách {faces} mặt, cắt {cut} cạnh" if cut else "Các mặt này vốn đã là miếng riêng")
        return {'FINISHED'}


class UVSK_OT_break_move(bpy.types.Macro):
    """Tách các mặt UV đang chọn rồi kéo đi luôn (Ctrl+Z 1 lần là về như cũ)"""
    bl_idname = "uv.uvsk_break_move"
    bl_label = "Break rồi kéo"
    bl_options = {'REGISTER', 'UNDO'}


def define_macro():
    """Gọi sau khi register class."""
    UVSK_OT_break_move.define("UV_OT_uvsk_break")
    UVSK_OT_break_move.define("TRANSFORM_OT_translate")


classes = (
    UVSK_OT_rotate,
    UVSK_OT_flip,
    UVSK_OT_move,
    UVSK_OT_to_tile,
    UVSK_OT_shift_overlap,
    UVSK_OT_align,
    UVSK_OT_straighten,
    UVSK_OT_random,
    UVSK_OT_world_orient,
    UVSK_OT_break,
    UVSK_OT_break_move,
)
