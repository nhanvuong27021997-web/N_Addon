"""Texel Density (đo, lấy mẫu, đặt, nhân / chia) và Normalize (đưa các miếng về cùng mật độ).

TD = căn(diện tích trên map tính bằng pixel / diện tích thật ngoài 3D). Diện tích thật đã nhân scale của object (kể cả scale lệch)
và đơn vị của scene; diện tích trên map lấy theo cỡ ảnh thật nên map không vuông vẫn ra đúng.
"""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty

from . import core, geom, overlap
from .core import Base
from .ops_transform import PIVOTS, pivots

UNITS = (
    ('M', "px/m", "Pixel trên 1 mét"), ('CM', "px/cm", "Pixel trên 1 cm"), ('MM', "px/mm", "Pixel trên 1 mm"),
    ('IN', "px/inch", "Pixel trên 1 inch"), ('FT', "px/ft", "Pixel trên 1 foot"),
)
METERS = {'M': 1.0, 'CM': 0.01, 'MM': 0.001, 'IN': 0.0254, 'FT': 0.3048}
LABEL = {u[0]: u[1] for u in UNITS}


def per_world(context, unit=None):
    """1 (pixel / đơn vị đang chọn) bằng bao nhiêu pixel / đơn vị Blender."""
    return context.scene.unit_settings.scale_length / METERS[unit or context.scene.uvsk.td_unit]


def target_density(context):
    """TD đích trong bảng, tính ra pixel / đơn vị Blender."""
    return context.scene.uvsk.td * per_world(context)


def shell_areas(d):
    """(diện tích trên map tính bằng pixel², diện tích thật) của từng shell."""
    uv = core.shell_sum(d, np.abs(core.face_uv_area(d))) * d.map.prod(1)
    return uv, core.shell_sum(d, core.face_area3(d))


def usable(uv, real):
    """Shell có diện tích đủ để đo TD."""
    return (real > 1e-14) & (uv > 1e-6) & np.isfinite(uv)


def measure(context, shots):
    """Đo phần đang chọn (mặt; không có mặt nào thì cả shell; không chọn gì thì tất cả).
    Trả về (trung bình, thấp nhất, cao nhất theo từng miếng [px / đơn vị Blender], phần map bị phủ 0..1) hoặc None."""
    from .ops_unwrap import chosen_faces
    uv_sum = real_sum = cover = 0.0
    low, high = math.inf, 0.0
    for d, m in zip(shots, chosen_faces(shots)):
        if not m.any():
            continue
        flat, real = np.abs(core.face_uv_area(d)), core.face_area3(d)
        sh = d.shell[m]
        uv = np.bincount(sh, flat[m], d.ns) * d.map.prod(1)
        re = np.bincount(sh, real[m], d.ns)
        cover += float(flat[m].sum())
        uv_sum, real_sum = uv_sum + float(uv.sum()), real_sum + float(re.sum())
        ok = usable(uv, re)
        if ok.any():
            td = np.sqrt(uv[ok] / re[ok])
            low, high = min(low, float(td.min())), max(high, float(td.max()))
    if real_sum <= 1e-14 or uv_sum <= 1e-6:
        return None
    return math.sqrt(uv_sum / real_sum), low, high, cover


class UVSK_OT_td_get(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_td_get"
    bl_label = "Đo texel density"
    bl_description = "Đo TD của phần đang chọn (không chọn gì thì đo tất cả)"
    bl_options = {'REGISTER'}

    pick: BoolProperty(name="Lấy làm TD đích", default=False, options={'SKIP_SAVE'})

    @classmethod
    def description(cls, _context, props):
        return "Đo rồi lấy luôn số đó làm TD đích, để đặt cho miếng khác" if props.pick else cls.bl_description

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        got = measure(context, shots)
        if got is None:
            self.report({'WARNING'}, "UV hoặc mặt 3D ở đây có diện tích bằng 0, không đo được")
            return {'CANCELLED'}
        s = context.scene.uvsk
        k = per_world(context)
        mean, low, high, cover = got[0] / k, got[1] / k, got[2] / k, got[3]
        spread = f" (thấp {low:.4g}, cao {high:.4g})" if high > low * 1.001 else ""
        s.td_info = f"{mean:.4g} {LABEL[s.td_unit]}{spread}"
        s.td_cover = f"{cover * 100:.1f}% ô UV"
        if self.pick:
            s.td = mean
        self.report({'INFO'}, f"TD {s.td_info}, phủ {s.td_cover}")
        for area in (context.screen.areas if context.screen else ()):
            area.tag_redraw()
        return {'FINISHED'}


def scale_shells(d, factor, center):
    """Phóng các shell đang xử lý: factor (ns,) hoặc (ns, 2), center (ns, 2) tọa độ UV."""
    c = np.nonzero(d.cpick)[0]
    s = d.cshell[c]
    f = np.broadcast_to(factor[:, None] if factor.ndim == 1 else factor, (d.ns, 2))
    d.uv[c] = (d.uv[c] - center[s]) * f[s] + center[s]


class _TD(Base):
    """Phần chung của các lệnh đổi TD."""

    def apply(self, context, shots, factors, what, skipped, empty=0):
        centers = pivots(context, shots, self.pivot)
        if centers is None:
            self.report({'WARNING'}, "Không có UV Editor nào đang mở nên không có con trỏ 2D")
            return {'CANCELLED'}
        for d, f, c in zip(shots, factors, centers):
            scale_shells(d, np.where(np.abs(f - 1.0) < 1e-7, 1.0, f), c)
        if empty:
            what += f", {empty} miếng không có diện tích nên để yên"
        done = self.finish(context, shots, what, skipped)
        got = measure(context, shots)
        if got:
            k, s = per_world(context), context.scene.uvsk
            spread = f" (thấp {got[1] / k:.4g}, cao {got[2] / k:.4g})" if got[2] > got[1] * 1.001 else ""
            s.td_info, s.td_cover = f"{got[0] / k:.4g} {LABEL[s.td_unit]}{spread}", f"{got[3] * 100:.1f}% ô UV"
        return done


class UVSK_OT_td_set(_TD, bpy.types.Operator):
    bl_idname = "uv.uvsk_td_set"
    bl_label = "Đặt texel density"
    bl_description = "Phóng các miếng đang chọn cho đúng TD đích"
    panel = {"density": "td", "each": "td_each", "pivot": "pivot"}

    density: FloatProperty(name="TD", default=1024.0, min=1e-4, soft_max=1e5, precision=4, description="Theo đơn vị đang chọn trong bảng")
    each: BoolProperty(name="Từng miếng", default=True,
                       description="Bật: miếng nào cũng đúng TD đích. Tắt: cả nhóm phóng chung 1 hệ số, trung bình đúng TD đích")
    pivot: EnumProperty(name="Quanh", items=PIVOTS, default='SHELL')
    skip_pinned: BoolProperty(name="Bỏ qua miếng có ghim", default=True)

    def execute(self, context):
        got = self.begin(context, self.skip_pinned)
        if not got:
            return {'CANCELLED'}
        shots, count, skipped = got
        goal = self.density * per_world(context)
        areas = [shell_areas(d) for d in shots]
        ok = [usable(uv, real) & d.pick for d, (uv, real) in zip(shots, areas)]
        empty = count - sum(int(m.sum()) for m in ok)
        if empty == count:
            self.report({'WARNING'}, "Các miếng này có diện tích UV hoặc 3D bằng 0: bấm Unwrap trước")
            return {'CANCELLED'}
        if self.each:
            factors = [np.where(m, goal / np.sqrt(np.where(m, uv, 1.0) / np.where(m, real, 1.0)), 1.0) for m, (uv, real) in zip(ok, areas)]
        else:
            mean = math.sqrt(sum(uv[m].sum() for m, (uv, _r) in zip(ok, areas)) / sum(real[m].sum() for m, (_u, real) in zip(ok, areas)))
            factors = [np.where(m, goal / mean, 1.0) for m in ok]
        unit = LABEL[context.scene.uvsk.td_unit]
        return self.apply(context, shots, factors, f"Đã đặt {count - empty} miếng về {self.density:.4g} {unit}", skipped, empty)


class UVSK_OT_td_scale(_TD, bpy.types.Operator):
    bl_idname = "uv.uvsk_td_scale"
    bl_label = "Nhân texel density"
    bl_description = "Nhân TD của các miếng đang chọn với 1 hệ số"
    panel = {"pivot": "pivot"}

    factor: FloatProperty(name="Hệ số", default=2.0, min=1e-3, soft_max=16.0)
    pivot: EnumProperty(name="Quanh", items=PIVOTS, default='SHELL')

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, count, _ = got
        return self.apply(context, shots, [np.full(d.ns, self.factor) for d in shots], f"TD của {count} miếng x {self.factor:g}", 0)


class UVSK_OT_td_preset(bpy.types.Operator):
    bl_idname = "uv.uvsk_td_preset"
    bl_label = "TD có sẵn"
    bl_description = "Điền số này vào ô TD đích"
    bl_options = {'INTERNAL'}

    value: FloatProperty()

    def execute(self, context):
        context.scene.uvsk.td = self.value
        return {'FINISHED'}


# =====================================================================
# NORMALIZE
# =====================================================================
def shear_fix(d, kind):
    """Ma trận (ns, 2, 2) bỏ độ giãn trung bình của từng shell trong không gian map (định thức 1).
    kind: 'AXIS' phóng riêng U và V, 'FULL' theo hướng bất kỳ."""
    fix = np.tile(np.eye(2), (d.ns, 1, 1))
    tris = np.nonzero(d.shell[d.tface] >= 0)[0]
    k, _area = geom.gradients(d, tris)
    lab = d.shell[d.tface[tris]]
    if kind == 'AXIS':
        row = np.hypot(k[:, :, 0], k[:, :, 1])
        size = core.sum_by(lab, row, d.ns)
        ok = (size > 1e-12).all(1) & (size.max(1) < size.min(1) * 1000)
        ratio = np.where(ok, np.sqrt(size[:, 1] / np.where(ok, size[:, 0], 1.0)), 1.0)
        ratio = np.where(np.abs(ratio - 1.0) < 1e-4, 1.0, ratio)
        fix[:, 0, 0], fix[:, 1, 1] = ratio, 1.0 / ratio
        return fix, ok
    ok = np.ones(d.ns, bool)
    for _round in range(6):
        m = fix[lab] @ k
        norm = np.maximum(np.sqrt((m ** 2).sum((1, 2))), 1e-30)
        h = np.einsum('nij,nkj->nik', m, m) / norm[:, None, None]
        H = np.stack([np.bincount(lab, h[:, i, j], d.ns) for i in (0, 1) for j in (0, 1)], 1).reshape(-1, 2, 2)
        val, vec = np.linalg.eigh(H)
        ok &= val[:, 0] > val[:, 1] * 1e-6
        val = np.where(ok[:, None], np.maximum(val, 1e-300), 1.0)
        root = np.sqrt(np.sqrt(val.prod(1))[:, None] / val)
        step = np.einsum('nij,nj,nkj->nik', vec, root, vec)
        fix = step @ fix
        if np.abs(step - np.eye(2)).max() < 1e-6:
            break
    fix[np.abs(fix - np.eye(2)).max((1, 2)) < 1e-4] = np.eye(2)
    return fix, ok


def weighted_median(val, weight):
    order = np.argsort(val)
    run = np.cumsum(weight[order])
    return float(val[order[np.searchsorted(run, run[-1] * 0.5)]])


class UVSK_OT_normalize(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_normalize"
    bl_label = "Normalize (đều tỉ lệ)"
    bl_description = ("Phóng từng miếng để mọi miếng có cùng texel density, và bỏ phần bị kéo giãn theo U / V. "
                      "Miếng vẫn ở chỗ cũ, không xoay")

    goal: EnumProperty(name="Theo", default='AVERAGE', items=(
        ('AVERAGE', "Trung bình", "Tổng diện tích trên map không đổi"),
        ('MEDIAN', "Số đông", "TD mà phần lớn bề mặt đang dùng, không bị vài miếng quá to / quá nhỏ kéo lệch"),
        ('ACTIVE', "Miếng active", "Miếng chứa mặt active đứng yên, các miếng khác theo nó"),
        ('TARGET', "TD đích", "Số trong ô Texel Density của bảng")))
    stretch: EnumProperty(name="Sửa giãn", default='AXIS', items=(
        ('NONE', "Không", "Chỉ phóng đều, giữ nguyên hình miếng"),
        ('AXIS', "Theo U và V", "Phóng riêng chiều ngang và chiều dọc"),
        ('FULL', "Mọi hướng", "Sửa cả miếng bị kéo xiên")))
    stack: BoolProperty(name="Miếng chồng nhau đi chung", default=False,
                        description="Các miếng đang chồng lên nhau dùng chung 1 hệ số và vẫn nằm chồng")
    skip_pinned: BoolProperty(name="Bỏ qua miếng có ghim", default=True)

    def execute(self, context):
        got = self.begin(context, self.skip_pinned)
        if not got:
            return {'CANCELLED'}
        shots, count, skipped = got
        areas = [shell_areas(d) for d in shots]
        uv, real = np.concatenate([a[0] for a in areas]), np.concatenate([a[1] for a in areas])
        pick = np.concatenate([d.pick for d in shots])
        off = np.cumsum([0] + [d.ns for d in shots])
        ok = usable(uv, real) & pick
        fixes = np.tile(np.eye(2), (off[-1], 1, 1))
        if self.stretch != 'NONE':
            for d, o in zip(shots, off):
                m, good = shear_fix(d, self.stretch)
                fixes[o:o + d.ns] = m
                ok[o:o + d.ns] &= good                  # UV dẹp thành 1 đường: không có tỉ lệ nào đúng
        empty = count - int(ok.sum())
        if empty == count:
            self.report({'WARNING'}, "Các miếng này có UV bị dẹp hoặc diện tích bằng 0: bấm Unwrap trước")
            return {'CANCELLED'}

        goal = self.density(context, shots, off, uv, real, ok)
        if goal is None:
            return {'CANCELLED'}
        unit = np.arange(off[-1])
        if self.stack:
            a, b, _o, _t = overlap.shell_overlaps(shots, [d.pick for d in shots])
            unit = core.labels(off[-1], a, b)
            uv = np.bincount(unit, np.where(ok, uv, 0.0), off[-1])[unit]
            real = np.bincount(unit, np.where(ok, real, 0.0), off[-1])[unit]
            lead = np.arange(off[-1])                   # cả chồng sửa giãn theo 1 miếng, để hình vẫn khít nhau
            lead[unit[::-1]] = np.arange(off[-1])[::-1]
            fixes = fixes[lead[unit]]
        scale = np.where(ok, goal / np.sqrt(np.where(ok, uv, 1.0) / np.where(ok, real, 1.0)), 1.0)
        box = [geom.shell_bounds(d) for d in shots]
        lo = core.bounds_by(unit, np.concatenate([b[0] for b in box]), off[-1])[0]
        hi = core.bounds_by(unit, np.concatenate([b[1] for b in box]), off[-1])[1]
        has = np.isfinite(lo)
        mid = ((np.where(has, lo, 0.0) + np.where(has, hi, 0.0)) * 0.5)[unit]
        for d, o in zip(shots, off):
            c = np.nonzero(np.append(ok[o:o + d.ns], False)[d.cshell])[0]
            s = d.cshell[c]
            g = s + o
            q = (d.uv[c] - mid[g]) * d.scale[s]
            d.uv[c] = np.einsum('nij,nj->ni', fixes[g], q) * scale[g, None] / d.scale[s] + mid[g]
        k = per_world(context)
        text = f"Đã đưa {count - empty} miếng về {goal / k:.4g} {LABEL[context.scene.uvsk.td_unit]}"
        if empty:
            text += f", {empty} miếng UV bị dẹp / không có diện tích nên để yên"
        return self.finish(context, shots, text, skipped)

    def density(self, context, shots, off, uv, real, ok):
        """TD đích, pixel / đơn vị Blender."""
        if self.goal == 'TARGET':
            return target_density(context)
        if self.goal == 'ACTIVE':
            for d, o in zip(shots, off):
                if d.ob == context.active_object and d.active >= 0 and d.shell[d.active] >= 0:
                    s = o + d.shell[d.active]
                    if usable(uv[s:s + 1], real[s:s + 1])[0]:
                        return math.sqrt(uv[s] / real[s])
            self.report({'WARNING'}, "Không có mặt active dùng được: bấm chọn 1 mặt của miếng làm mốc sau cùng")
            return None
        if self.goal == 'MEDIAN':
            return weighted_median(np.sqrt(uv[ok] / real[ok]), real[ok])
        return math.sqrt(uv[ok].sum() / real[ok].sum())


classes = (
    UVSK_OT_td_get,
    UVSK_OT_td_set,
    UVSK_OT_td_scale,
    UVSK_OT_td_preset,
    UVSK_OT_normalize,
)
