"""Unwrap tại chỗ, Relax, Stitch (nối miếng), Seam theo viền."""

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty

from . import core, geom
from .core import Base, EditBase


def chosen_faces(shots):
    """Mask mặt cần xử lý của từng object: mặt đang chọn; chỉ chọn cạnh / điểm thì lấy cả shell; không chọn gì thì lấy hết."""
    everything = core.nothing_selected(shots)
    out = []
    for d in shots:
        if d.edit and d.sel_f.any():
            out.append(d.sel_f.copy())
        else:
            out.append(np.append(core.shells_of(d, fallback=everything), False)[d.shell])
    return out


# =====================================================================
# UNWRAP
# =====================================================================
class UVSK_OT_unwrap(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_unwrap"
    bl_label = "Unwrap tại chỗ"
    bl_description = ("Trải lại các mặt đang chọn mà miếng vẫn ở chỗ cũ, đúng hướng cũ và giữ texel density. "
                      "Chỉ chọn 1 phần của miếng thì phần còn lại đứng yên")

    method: EnumProperty(name="Cách trải", default='ANGLE_BASED', items=(
        ('ANGLE_BASED', "Theo góc (ABF)", "Hợp với đa số hình hardsurface"),
        ('CONFORMAL', "Conformal (LSCM)", "Nhanh, giữ góc tốt, hợp với mesh đơn giản"),
        ('MINIMUM_STRETCH', "Ít giãn nhất (SLIM)", "Hợp với hình cong / hữu cơ")))
    cuts: EnumProperty(name="Cắt theo", default='AUTO', items=(
        ('AUTO', "Tự động", "Bấm trong UV Editor: giữ nguyên các miếng đang có. Bấm ở 3D View: chỉ theo seam"),
        ('SEAM', "Chỉ theo seam", "Miếng đang tách mà không có seam sẽ nhập lại"),
        ('SHELL', "Seam + miếng đang có", "Giữ nguyên các miếng đang tách, kể cả khi chưa đánh seam")))
    keep_place: BoolProperty(name="Giữ chỗ, hướng và cỡ cũ", default=True, description="Tắt: để kết quả xếp vào ô 0-1 như lệnh Unwrap của Blender")
    blend: FloatProperty(name="Mức áp dụng", subtype='FACTOR', default=1.0, min=0.0, max=1.0, description="0 = UV cũ, 1 = UV mới")

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        masks = chosen_faces(shots)
        keep_cuts = self.cuts == 'SHELL' or (self.cuts == 'AUTO' and core.in_uv_editor(context))
        jobs = [Job(d, m, keep_cuts) for d, m in zip(shots, masks) if m.any()]
        if not jobs:
            self.report({'WARNING'}, "Chưa chọn mặt nào")
            return {'CANCELLED'}
        try:
            run_native(context, shots, jobs, self.method)
        except RuntimeError as ex:
            self.report({'WARNING'}, "Blender không trải được: " + str(ex).strip().splitlines()[-1])
            return {'CANCELLED'}
        count = sum(job.place(self.keep_place, self.blend) for job in jobs)
        return self.finish(context, shots, f"Đã trải lại {count} miếng")


class Job:
    """1 object đang được trải: giữ lại trạng thái cũ để đặt kết quả về đúng chỗ."""

    def __init__(self, d, faces, keep_cuts):
        self.d = d
        # miếng chỉ chọn 1 phần: đưa cả miếng vào, ghim tạm mọi điểm dính tới mặt không chọn
        hit = np.zeros(d.ns + 1, bool)
        hit[d.shell[faces]] = True
        self.faces = whole = hit[d.shell] & (d.shell >= 0)
        rest = whole & ~faces
        hold = np.zeros(d.np, bool)
        hold[d.pt[rest[d.face]]] = True
        self.pin = (d.pin | hold[d.pt]) & whole[d.face]
        self.seam = d.seam.copy()
        if keep_cuts:
            a, _b = d.pairs
            self.seam[d.ce[a[~d.joined]]] = True
        self.old = core.to_map(d)

    def place(self, keep_place, blend):
        """Đặt kết quả (tọa độ map, do Blender trả về) vào d.uv. Trả về số miếng."""
        d, new = self.d, self.new
        a, b = d.pairs
        ok = self.faces[d.face[a]] & self.faces[d.face[b]] & ~self.seam[d.ce[a]]
        piece = core.labels(d.nf, d.face[a[ok]], d.face[b[ok]])
        piece[~self.faces] = -1
        lab, n = core.compact(piece)
        if (piece < 0).any():
            lab, n = lab - 1, n - 1
        cl = lab[d.face]
        use = np.nonzero(cl >= 0)[0]
        area_old, area_new = core.face_uv_area(d, self.old), core.face_uv_area(d, new)
        f = np.nonzero(lab >= 0)[0]
        size_old = np.bincount(lab[f], np.abs(area_old[f]), n)
        size_new = np.bincount(lab[f], np.abs(area_new[f]), n)
        turn_old, turn_new = np.bincount(lab[f], area_old[f], n), np.bincount(lab[f], area_new[f], n)
        real = np.bincount(lab[f], core.face_area3(d)[f], n)
        pins = np.bincount(cl[use], self.pin[use], n)
        good = size_old > np.maximum(real, 1e-12) * 1e-9 + 1e-14    # miếng có UV cũ dùng được
        density = size_old[good].sum() / max(real[good].sum(), 1e-30) if good.any() else 0.0
        order = use[np.argsort(cl[use], kind='stable')]
        weight = np.abs(area_new)[d.face] + 1e-18
        out = new.copy()
        for k, c in enumerate(np.split(order, np.cumsum(np.bincount(cl[use], minlength=n))[:-1])):
            if size_new[k] <= 1e-20:                    # Blender không trải được miếng này: giữ nguyên
                out[c] = self.old[c]
                continue
            fixed = self.pin[c]
            if pins[k] and np.ptp(self.old[c[fixed]], axis=0).max() > 1e-9:
                continue                                # có từ 2 điểm ghim: kết quả đã nằm đúng chỗ
            if not keep_place and not pins[k]:
                continue
            p = new[c]
            if not good[k]:
                if density > 0:
                    mid = (p.min(0) + p.max(0)) * 0.5
                    out[c] = (p - mid) * np.sqrt(density * real[k] / size_new[k]) + mid
                continue
            if turn_old[k] * turn_new[k] < 0:
                p = p * (-1.0, 1.0)
            z, _t = geom.fit(p, self.old[c], weight[c], scale=False)
            p = geom.apply_fit(p, z * np.sqrt(size_old[k] / size_new[k]), 0)
            if pins[k]:
                p += (self.old[c] - p)[fixed].mean(0)
            else:
                p += np.average(self.old[c] - p, axis=0, weights=weight[c])
            out[c] = p
        if blend < 1.0:
            out[use] = self.old[use] * (1.0 - blend) + out[use] * blend
        d.uv[use] = core.from_map(d, out)[use]
        return n


def run_native(context, shots, jobs, method):
    """Gọi uv.unwrap của Blender trên đúng các mặt cần trải, trong không gian map; xong trả seam / ghim / vùng chọn về như cũ."""
    ts = context.scene.tool_settings
    saved = ts.use_uv_select_sync, tuple(ts.mesh_select_mode)
    seams, pins = [job.d.seam for job in jobs], [job.d.pin for job in jobs]
    ts.use_uv_select_sync = True
    try:
        todo = {id(job.d): job for job in jobs}
        masks = [todo[id(d)].faces if id(d) in todo else np.zeros(d.nf, bool) for d in shots]
        core.select_faces(context, shots, masks)
        for job in jobs:
            d = job.d
            core.write_edges(d, job.seam)
            core.write_pins(d, job.pin)
            core.poke_uv(d, job.old, job.faces)
            bmesh.update_edit_mesh(d.me, loop_triangles=False, destructive=False)
        bpy.ops.uv.unwrap(method=method, fill_holes=True, correct_aspect=False, margin=0.002)
        for job in jobs:
            job.new = core.peek_uv(job.d, job.faces, job.old)
    finally:
        for job, seam, pin in zip(jobs, seams, pins):
            core.poke_uv(job.d, job.d.uv0, job.faces)
            core.write_edges(job.d, seam)
            core.write_pins(job.d, pin)
        ts.use_uv_select_sync, ts.mesh_select_mode = saved
        for d in shots:
            core.restore_selection(d)
            bmesh.update_edit_mesh(d.me, loop_triangles=False, destructive=False)


# =====================================================================
# RELAX
# =====================================================================
class UVSK_OT_relax(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_relax"
    bl_label = "Relax (giãn đều UV)"
    bl_description = ("Giãn UV cho giống hình 3D nhất, giữ chỗ và cỡ của miếng. Chọn 1 phần thì chỉ phần đó dời, "
                      "điểm ghim luôn đứng yên")

    iterations: IntProperty(name="Số vòng", default=30, min=1, max=500, soft_max=200)
    border: BoolProperty(name="Giữ nguyên viền", default=False, description="Viền của miếng đứng yên, chỉ giãn bên trong")
    blend: FloatProperty(name="Mức áp dụng", subtype='FACTOR', default=1.0, min=0.0, max=1.0)

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, _count, _ = got
        everything, done, flat = core.nothing_selected(shots), 0, 0
        for d in shots:
            size = core.shell_sum(d, np.abs(core.face_uv_area(d)))
            real = core.shell_sum(d, core.face_area3(d))
            bad = size <= np.maximum(real, 1e-12) * 1e-9 + 1e-14
            flat += int((bad & d.pick).sum())
            d.pick &= ~bad
            on = np.append(d.pick, False)[d.cshell]
            free = np.zeros(d.np, bool)
            free[d.pt[on if everything or not d.edit else on & d.sel_v]] = True
            free[d.pt[d.pin]] = False
            if self.border:
                r = geom.rims(d, d.vis)
                free[d.pt[r]] = free[d.pt[d.nxt[r]]] = False
            if not free.any():
                continue
            old = geom.point_pos(d)
            new = geom.relax(d, old, free, self.iterations)
            if self.blend < 1.0:
                new = old + (new - old) * self.blend
            c = np.nonzero(free[d.pt])[0]
            d.uv[c] = core.from_map(d, new[d.pt])[c]
            done += len(np.unique(d.cshell[c]))
        if not done:
            self.report({'WARNING'}, f"{flat} miếng có UV dồn về 1 chỗ: bấm Unwrap trước" if flat
                        else "Không có điểm nào được phép dời (bị ghim, hoặc nằm hết trên viền đang giữ)")
            return {'CANCELLED'}
        return self.finish(context, shots, f"Đã giãn {done} miếng" + (f", bỏ qua {flat} miếng UV bị dồn" if flat else ""))


# =====================================================================
# STITCH
# =====================================================================
class UVSK_OT_stitch(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_stitch"
    bl_label = "Stitch (nối miếng)"
    bl_description = ("Nối 2 miếng theo các cạnh đang chọn: miếng kia tự xoay, phóng và dời tới cho khớp. "
                      "Miếng chứa cạnh đang chọn đứng yên; chọn cả 2 bên thì miếng to đứng yên")

    resize: BoolProperty(name="Phóng cho khớp cạnh", default=True, description="Tắt: giữ nguyên texel density của miếng dời tới")
    whole: BoolProperty(name="Nối hết đường chung", default=False, description="Chỉ cần chọn 1 cạnh, nối luôn các cạnh chung còn lại giữa 2 miếng")
    clear: BoolProperty(name="Xóa seam ở chỗ nối", default=True)

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        joined = held = lonely = 0
        for d in shots:
            x, y, z = stitch(d, self.resize, self.whole, self.clear)
            joined, held, lonely = joined + x, held + y, lonely + z
        if not joined:
            why = (f"{held} miếng cần dời đang bị ghim" if held else
                   "2 bên cạnh đang chọn là cùng 1 miếng, không có gì để nối" if lonely else
                   "Chọn cạnh UV nằm ở viền chung của 2 miếng rồi bấm Stitch")
            self.report({'WARNING'}, why)
            return {'CANCELLED'}
        return self.finish(context, shots, f"Đã nối {joined} miếng" + (f", {held} miếng bị ghim nên để yên" if held else ""), apart=False)


def stitch(d, resize=True, whole=False, clear=True):
    """Trả về (số miếng đã nối, số miếng không dời được vì ghim, số cạnh có 2 bên cùng 1 miếng)."""
    a, b = d.pairs
    b0, b1 = d.b0, d.b1
    split = ~d.joined & d.vis[d.face[a]] & d.vis[d.face[b]]
    on = split & (d.sel_e[a] | d.sel_e[b])
    if not on.any():
        return 0, 0, 0
    sa, sb = d.cshell[a], d.cshell[b]
    lonely = int((on & (sa == sb)).sum())
    key = np.minimum(sa, sb) * d.ns + np.maximum(sa, sb)
    if whole:
        on = split & np.isin(key, key[on])
    e = np.nonzero(on & (sa != sb))[0]
    a, sa, sb, key = a[e], sa[e], sb[e], key[e]
    ends = np.stack((a, d.nxt[a]), 1), np.stack((b0[e], b1[e]), 1)      # góc 2 đầu cạnh, bên a và bên b
    p = core.to_map(d)
    length = np.hypot(*(p[ends[0][:, 1]] - p[ends[0][:, 0]]).T)

    area = core.shell_sum(d, core.face_uv_area(d, p))
    pinned = np.zeros(d.ns, bool)
    pinned[d.cshell[d.pin & (d.cshell >= 0)]] = True
    only = np.zeros(d.ns)                               # tổng cạnh chỉ chọn ở bên miếng này
    lone = d.sel_e[a] != d.sel_e[d.pairs[1][e]]
    np.add.at(only, np.where(d.sel_e[a], sa, sb)[lone], 1.0)
    active = d.shell[d.active] if d.active >= 0 else -1
    rank = sorted(np.unique(np.concatenate((sa, sb))).tolist(),
                  key=lambda s: (not pinned[s], -only[s], s != active, -round(abs(area[s]), 9), s))
    links = {}
    for k in np.unique(key).tolist():
        m = np.nonzero(key == k)[0]
        x, y = k // d.ns, k % d.ns
        links.setdefault(x, {})[y] = links.setdefault(y, {})[x] = m
    rows = np.argsort(d.cshell, kind='stable')
    first = np.searchsorted(d.cshell[rows], np.arange(d.ns + 1))
    placed, held, count = set(), 0, 0
    weld = np.zeros(len(a), bool)

    def sides(m, parent):
        """Góc 2 đầu cạnh của bên đứng yên và bên dời."""
        mine = (sa[m] == parent)[:, None]
        return np.where(mine, ends[0][m], ends[1][m]).ravel(), np.where(mine, ends[1][m], ends[0][m]).ravel()

    for root in rank:
        if root in placed:
            continue
        placed.add(root)
        front = [root]
        while front:
            best = max(((float(length[m].sum()), -y, x, y, m) for x in front for y, m in links[x].items() if y not in placed),
                       default=None, key=lambda t: t[:2])
            if best is None:
                break
            _w, _n, x, y, m = best
            placed.add(y)
            if pinned[y]:
                held += 1
                continue
            keep, go = sides(m, x)
            c = rows[first[y]:first[y + 1]]
            q = p[c]
            if area[x] * area[y] < 0:                   # 1 bên đang soi gương: lật lại cho nằm đúng phía
                q = q * (-1.0, 1.0)
                p[c] = q
                area[y] = -area[y]
            w = np.repeat(length[m], 2) + 1e-12
            z, t = geom.fit(p[go], p[keep], w, scale=resize)
            p[c] = geom.apply_fit(q, z, t)
            front.append(y)
            weld[m] = True
            count += 1
    # cạnh đã chọn giữa 2 miếng vừa tình cờ khớp nhau (vòng kín) cũng nối luôn
    size = max(float(np.median(length)), 1e-9) if len(length) else 1.0
    near = np.hypot(*(p[ends[0]] - p[ends[1]]).reshape(-1, 2).T).reshape(-1, 2).max(1) < size * 1e-3
    weld |= near
    if count:
        # gộp điểm: mọi điểm chung theo về vị trí của miếng xếp trước
        order = {s: i for i, s in enumerate(rank)}
        pos = geom.point_pos(d, p)
        pa, pb = d.pt[ends[0][weld]].ravel(), d.pt[ends[1][weld]].ravel()
        lab = core.labels(d.np, pa, pb)
        pts = np.unique(np.concatenate((pa, pb)))
        shell = np.zeros(d.np, np.int64)
        shell[d.pt] = d.cshell
        pr = np.array([order[s] for s in shell[pts].tolist()])
        o = np.lexsort((pr, lab[pts]))
        head = np.append(True, lab[pts][o][1:] != lab[pts][o][:-1])
        lead = np.zeros(d.np, np.int64)
        lead[lab[pts][o][head]] = pts[o][head]
        pos[pts] = pos[lead[lab[pts]]]
        touched = np.zeros(d.np, bool)
        touched[pts] = True
        c = touched[d.pt]
        p[c] = pos[d.pt[c]]
        moved = np.isin(d.cshell, [s for s in placed])
        d.uv[moved] = core.from_map(d, p)[moved]
        edges = np.unique(d.ce[a[weld]])
        seam, cut = d.seam.copy(), d.cut.copy()
        cut[edges] = False
        if clear:
            seam[edges] = False
        core.write_edges(d, seam, cut)
    return count, held, lonely


# =====================================================================
# SEAM THEO VIỀN
# =====================================================================
class UVSK_OT_seam_border(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_seam_border"
    bl_label = "Seam theo viền"
    bl_description = "Đánh seam ở viền của các miếng UV đang có (dùng cho model import vào chưa có seam)"

    source: EnumProperty(name="Viền của", default='SHELL', items=(
        ('SHELL', "Miếng UV", "Chỗ UV đang tách nhau"),
        ('SELECT', "Vùng mặt đang chọn", "Viền quanh các mặt đang chọn"),
        ('MATERIAL', "Material", "Chỗ 2 mặt khác material"),
        ('SHARP', "Cạnh Sharp", "Các cạnh đang đánh dấu Sharp")))
    add: BoolProperty(name="Giữ seam cũ", default=True, description="Tắt: seam cũ không nằm trên viền sẽ bị xóa")
    channels: BoolProperty(name="Mọi UV Map", default=False, description="Tính viền của tất cả UV Map, không chỉ map đang dùng")

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        if self.source == 'SELECT' and not any(d.sel_f.any() for d in shots):
            self.report({'WARNING'}, "Chưa chọn mặt nào")
            return {'CANCELLED'}
        masks = chosen_faces(shots) if self.source != 'SELECT' else [d.vis for d in shots]
        added = removed = 0
        for d, m in zip(shots, masks):
            a, b = d.pairs
            fa, fb = d.face[a], d.face[b]
            scope = m[fa] | m[fb]
            if self.source == 'SHELL':
                rim = ~d.touch | d.cut[d.ce[a]]
                if self.channels:
                    for uv in core.other_layers(d):
                        rim |= np.maximum(core.top(np.abs(uv[a] - uv[d.b0])), core.top(np.abs(uv[d.nxt[a]] - uv[d.b1]))) > core.JOIN
            elif self.source == 'SELECT':
                rim = d.sel_f[fa] != d.sel_f[fb]
            elif self.source == 'MATERIAL':
                rim = d.mat[fa] != d.mat[fb]
            else:
                rim = d.sharp[d.ce[a]]
            seam = d.seam.copy()
            if not self.add:
                seam[d.ce[a[scope]]] = False
            seam[d.ce[a[scope & rim]]] = True
            added += int((seam & ~d.seam).sum())
            removed += int((d.seam & ~seam).sum())
            if core.write_edges(d, seam):
                core.update(d, context)
        self.report({'INFO'}, f"Seam: thêm {added} cạnh" + (f", xóa {removed} cạnh" if removed else "") if added or removed
                    else "Seam đã khớp viền sẵn")
        return {'FINISHED'}


classes = (
    UVSK_OT_unwrap,
    UVSK_OT_relax,
    UVSK_OT_stitch,
    UVSK_OT_seam_border,
)
