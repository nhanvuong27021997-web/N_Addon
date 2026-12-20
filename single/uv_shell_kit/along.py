"""Along U / Along V: trải UV theo đúng 1 chiều như Unfold Along U / V của Maya, chiều kia khóa cứng.

Chiều đang khóa cho biết hướng và cỡ: trên mỗi tam giác, chiều được trải phải vuông góc với nó ngoài 3D và có cùng mật độ.
Giải 1 hệ phương trình cho cả miếng nên kết quả không phụ thuộc vị trí cũ, UV đang dồn cục hay gập lại vẫn bung ra được.
"""

import bpy
import numpy as np
from bpy.props import EnumProperty

from . import core, geom
from .core import Base


def gradient(v, tp, flat):
    """Đạo hàm của 1 giá trị theo điểm trên mặt phẳng từng tam giác."""
    f1, f2 = v[tp[:, 1]] - v[tp[:, 0]], v[tp[:, 2]] - v[tp[:, 0]]
    x1, x2, y2 = flat[:, 1, 0], flat[:, 2, 0], flat[:, 2, 1]
    det = x1 * y2
    det = np.where(np.abs(det) > 1e-30, det, np.inf)
    return np.stack((f1 * y2 / det, (f2 * x1 - f1 * x2) / det), 1)


def density(d, tris, grad, area):
    """Cỡ đích của từng miếng: mật độ của chiều đang khóa (trung vị theo diện tích). Chiều khóa dẹp hẳn thì theo diện tích UV cũ."""
    size = np.hypot(grad[:, 0], grad[:, 1])
    lab = d.shell[d.tface[tris]]
    order = np.lexsort((size, lab))
    w = np.cumsum(area[order])
    first = np.searchsorted(lab[order], np.arange(d.ns))
    last = np.searchsorted(lab[order], np.arange(d.ns), side='right')
    base = np.append(0.0, w)
    mid = np.searchsorted(w, (base[first] + base[last]) * 0.5)
    out = np.zeros(d.ns)
    has = last > first
    out[has] = size[order][np.minimum(mid[has], last[has] - 1)]
    old = np.abs(geom.shell_size(d, geom.point_pos(d)))
    span = np.ptp(core.to_map(d), axis=0).max() if d.n else 1.0
    real = np.sqrt(np.maximum(core.shell_sum(d, core.face_area3(d)), 1e-30))
    fallback = np.where(old * real > span * 1e-6, old, max(span, 0.1) / real.max())
    return np.where(out * real > span * 1e-5, out, fallback)


def unfold_along(d, free, axis, rounds=12):
    """Trải chiều axis (0 = U, 1 = V) của các điểm free. Trả về vị trí map mới của mọi điểm UV (chiều kia giữ nguyên)."""
    pos = geom.point_pos(d)
    tris = np.nonzero(d.shell[d.tface] >= 0)[0]
    tp = d.pt[d.tri[tris]]
    use = free[tp].any(axis=1)
    tris, tp = tris[use], tp[use]
    if not len(tris):
        return pos
    flat = geom.flat_triangles(d, tris)
    area = flat[:, 1, 0] * flat[:, 2, 1] * 0.5
    sign = np.where(geom.shell_size(d, pos) < 0, -1.0, 1.0)[d.shell[d.tface[tris]]]
    flat[:, :, 1] *= sign[:, None]                      # miếng đang soi gương thì vẫn soi gương
    lock = gradient(pos[:, 1 - axis], tp, flat)
    size = density(d, tris, lock, area)[d.shell[d.tface[tris]]]
    i, j, w, edge = geom.cot_edges(flat, tp)
    used, inv = np.unique(np.concatenate((i, j)), return_inverse=True)
    inv = inv.reshape(-1)
    i, j = inv[:len(i)], inv[len(i):]
    n = len(used)
    net = geom.Laplace(n, i, j, w)
    move = free[used]
    x = pos[used, axis].copy()
    home = x.copy()
    group = core.labels(n, i, j)
    held = np.zeros(n, bool)
    held[group[~move]] = True
    loose = ~held[group]

    def lay(goal, tol, steps):
        """Tìm x có đạo hàm gần goal nhất."""
        want = w * np.einsum('ij,ij->i', np.tile(goal, (3, 1)), edge)
        net.solve(x, np.bincount(j, want, n) - np.bincount(i, want, n), move, steps, tol)
    # bước 1: vuông góc với chiều đang khóa, cùng mật độ. axis U: đạo hàm U là đạo hàm V xoay -90°
    long = np.hypot(lock[:, 0], lock[:, 1])
    clear = long > size * 0.05
    side = np.stack((lock[:, 1], -lock[:, 0]), 1) if axis == 0 else np.stack((-lock[:, 1], lock[:, 0]), 1)
    lay(np.where(clear[:, None], side / np.maximum(long, 1e-30)[:, None] * size[:, None], 0.0), 1e-7, 4000)
    # bước 2: cho từng tam giác xoay nhẹ để chia đều phần méo không tránh được
    full = np.zeros(int(used.max()) + 1)
    for _step in range(rounds):
        full[used] = x
        g = gradient(full, tp, flat)
        u, v = (g, lock) if axis == 0 else (lock, g)
        c, s = u[:, 0] + v[:, 1], u[:, 1] - v[:, 0]     # phép xoay gần nhất với (u, v)
        r = np.maximum(np.hypot(c, s), 1e-30)
        goal = np.stack((c, s) if axis == 0 else (-s, c), 1) / r[:, None] * size[:, None]
        before = x.copy()
        lay(goal, 1e-4, 200)
        if float(np.abs(x - before).max()) < 2e-6:
            break
    if loose.any():                                     # không có điểm nào giữ lại: đứng yên theo tâm cũ
        g = np.unique(group[loose], return_inverse=True)[1].reshape(-1)
        m = net.diag[loose]
        x[loose] += (np.bincount(g, (home - x)[loose] * m) / np.bincount(g, m))[g]
    out = pos.copy()
    out[used[move], axis] = x[move]
    return out


class UVSK_OT_along(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_along"
    bl_label = "Along U / V"
    bl_description = ("Trải UV theo đúng 1 chiều như Unfold Along U / V của Maya, chiều kia khóa cứng. "
                      "Chọn vài điểm thì chỉ các điểm đó dời; điểm ghim đứng yên")

    axis: EnumProperty(name="Trải theo", items=(('U', "U (ngang)", "Chỉ đổi U, V giữ nguyên"), ('V', "V (dọc)", "Chỉ đổi V, U giữ nguyên")))

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, count, _ = got
        k = 'UV'.index(self.axis)
        for d in shots:
            free = np.zeros(d.np, bool)
            part = np.zeros(d.ns + 1, bool)             # miếng chỉ chọn 1 phần
            if d.edit and d.sel_v.any():
                free[d.pt[d.sel_v]] = True
                part[d.cshell[~d.sel_v]] = True
            whole = d.cpick & ~part[d.cshell]
            free[d.pt[whole]] = True
            free[d.pt[~d.cpick]] = False
            free[d.pt[d.pin]] = False
            pos = unfold_along(d, free, k)
            m = free[d.pt] & d.cpick
            d.uv[m, k] = core.from_map(d, pos[d.pt])[m, k]
        return self.finish(context, shots, f"Đã trải {count} miếng theo {self.axis}")


classes = (UVSK_OT_along,)
