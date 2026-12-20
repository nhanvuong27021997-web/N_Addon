"""Offset viền miếng UV: mọi đoạn viền dời ra / vào cùng 1 khoảng (pixel trên map), không phải phóng to / thu nhỏ.

Chọn cạnh viền: chỉ các điểm viền đó dời. Chọn nguyên miếng: cả viền dời, phần bên trong giãn theo.
Co / dãn quá tay thì chỗ nào hết đường chỗ đó dừng, không mặt nào bị lật.
"""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty

from . import core, geom
from .core import Base

TURN = math.cos(math.radians(10.0))     # gập nhiều hơn 10°: là góc, phải dời đúng theo cả 2 cạnh
MITER = 4.0                             # góc nhọn: đỉnh đi xa tối đa từng này lần offset
FLOOR = 0.05                            # tam giác chỉ được ép còn 5% diện tích
STEPS = 12


def _unit(v):
    size = np.hypot(v[:, 0], v[:, 1])
    return v / np.maximum(size, 1e-30)[:, None], size


class Push:
    """Viền đang chọn của 1 mesh, tính sẵn để thử nhiều mức offset (kéo chuột)."""

    def __init__(self, d, every=False):
        """every: lấy mọi miếng, khỏi xét vùng chọn."""
        self.d, self.base = d, d.uv.copy()
        self.pos = geom.point_pos(d)
        rim = geom.rims(d, d.vis)
        # mặt kế bên đang ẩn nhưng UV vẫn nối liền: không phải viền thật, dời là rách
        a, b = d.pairs
        if len(a):
            fa, fb = d.face[a], d.face[b]
            torn = d.touch & (d.vis[fa] != d.vis[fb]) & ~d.seam[d.ce[a]] & ~d.cut[d.ce[a]]
            torn = np.concatenate((a[torn], b[torn]))
            rim[torn] = False
        else:
            torn = a
        self.lock = np.zeros(d.np, bool)
        self.lock[d.pt[d.pin]] = True
        self.lock[d.pt[torn]] = self.lock[d.pt[d.nxt[torn]]] = True
        self._choose(rim, every)
        self.owner = np.zeros(d.np, np.int64)           # điểm → miếng
        self.owner[d.pt] = np.maximum(d.cshell, 0)
        self.count = len(np.unique(self.owner[self.first | self.last]))
        if self.count:
            self._triangles()
            self._inside()
            self.way = self._ways(self.pos)

    def _choose(self, rim, every):
        """Cạnh viền nào được dời, miếng nào được chọn trọn."""
        d = self.d
        on, whole = core.chosen_edges(d)
        self.whole = whole = np.append(whole | every, False)
        on = rim & (on | whole[d.cshell])
        c = np.nonzero(rim)[0]
        self.c, self.p, self.q = c, d.pt[c], d.pt[d.nxt[c]]
        none = len(c)
        self.into, self.out = np.full(d.np, none), np.full(d.np, none)  # điểm → cạnh viền đi vào / đi ra
        self.into[self.q] = self.out[self.p] = np.arange(none)
        on = np.append(on[c], False)
        self.first, self.last = on[self.into], on[self.out]
        if d.mode == 'VERT':                            # điểm viền chọn lẻ: coi như góc của 2 cạnh kế bên
            lone = d.sel_p & ~self.first & ~self.last & (self.into < none) & (self.out < none)
            if d.shared:                                # chung đỉnh với miếng đã chọn trọn thì không phải user chọn
                taken = np.zeros(d.nv, bool)
                taken[d.cv[whole[d.cshell]]] = True
                lone[d.pt[taken[d.cv]]] = False
            self.first, self.last = self.first | lone, self.last | lone
        area = core.face_uv_area(d, core.to_map(d))
        ok = d.shell >= 0
        shell = np.bincount(d.shell[ok], area[ok], d.ns + 1)[d.cshell[c]]
        mine = area[d.face[c]]
        span = np.ptp(self.pos, axis=0).max() if d.np else 0.0
        self.sign = np.where(np.abs(mine) > span * span * 1e-12, mine, shell) < 0

    def _triangles(self):
        """Tam giác có điểm sẽ dời: dùng để chặn lật mặt."""
        d = self.d
        live = np.zeros(d.ns + 1, bool)
        live[self.owner[self.first | self.last]] = True
        tris = np.nonzero(live[d.shell[d.tface]])[0]
        tp = d.pt[d.tri[tris]]
        q = self.pos[tp]
        area = core.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        long = np.max([np.einsum('ij,ij->i', q[:, i] - q[:, j], q[:, i] - q[:, j]) for i, j in ((0, 1), (1, 2), (2, 0))], axis=0)
        face = core.face_uv_area(d, core.to_map(d))[d.tface[tris]]
        use = (np.abs(area) > long * 1e-5) & (area * face > 0)
        self.tp, self.area, self.tshell = tp[use], area[use], d.shell[d.tface[tris[use]]]

    def _inside(self):
        """Hệ phương trình để phần trong của các miếng chọn trọn đi theo viền."""
        d = self.d
        self.net = None
        tris = np.nonzero(self.whole[d.shell[d.tface]])[0]
        if not len(tris):
            return
        tp = d.pt[d.tri[tris]]
        i, j, w, _edge = geom.cot_edges(self.pos[tp], tp)
        self.used, inv = np.unique(np.concatenate((i, j)), return_inverse=True)
        inv = inv.reshape(-1)
        self.net = geom.Laplace(len(self.used), inv[:len(i)], inv[len(i):], w)
        self.guess = None

    def _ways(self, pos):
        """Mỗi điểm dời đi đâu khi offset = 1: mọi đoạn viền đang chọn dời đúng 1 đơn vị theo phương vuông góc với nó."""
        d = self.d
        none = len(self.c)
        along, size = _unit(pos[self.q] - pos[self.p])
        normal = np.stack((along[:, 1], -along[:, 0]), 1)
        normal[self.sign] *= -1.0
        flat = size < max(float(size.max()) * 1e-5, 1e-9) if none else np.empty(0, bool)
        back = self.into[self.p] if none else np.empty(0, np.int64)
        for _ in range(32):                             # cạnh dài 0: lấy hướng của cạnh đứng trước
            if not flat.any():
                break
            take = flat & (back < none)
            take[take] = ~flat[back[take]]
            if not take.any():
                break
            normal[take], along[take] = normal[back[take]], along[back[take]]
            flat = flat & ~take
        normal, along = np.vstack((normal, (0.0, 0.0))), np.vstack((along, (0.0, 0.0)))
        n1, n2 = normal[self.into], normal[self.out]
        way = np.zeros((d.np, 2))
        both = self.first & self.last
        s = n1 + n2
        den = 1.0 + np.einsum('ij,ij->i', n1, n2)
        blunt = den > 2.0 / MITER ** 2
        sharp = both & ~blunt
        way[both & blunt] = s[both & blunt] / den[both & blunt][:, None]
        way[sharp] = _unit(s[sharp])[0] * MITER
        way[sharp & (np.hypot(s[:, 0], s[:, 1]) < 1e-6)] = 0.0
        # đầu đoạn đang chọn: trượt theo cạnh kế bên để cạnh đó không đổi hướng, gần thẳng hàng thì đi vuông góc
        for mine, n, side in ((self.first & ~self.last, n1, along[self.out]), (self.last & ~self.first, n2, along[self.into])):
            rise = np.einsum('ij,ij->i', side, n)
            slide = np.abs(rise) > 0.5
            m = mine & slide
            way[m] = side[m] / rise[m][:, None]
            way[mine & ~slide] = n[mine & ~slide]
        way[self.lock] = 0.0
        if self.net is None:
            return way
        # cả miếng: góc dời cố định, điểm trên viền trơn được trượt dọc viền, điểm trong tự do → giãn đều
        u = self.used
        rim = (self.into < none) | (self.out < none)
        smooth = (both & (den - 1.0 > TURN) & ~self.lock)[u]
        free = (~rim & ~self.lock)[u]
        slide = np.where(smooth, 1j * geom.as_complex(_unit(s[u])[0]), 0.0)
        x = geom.as_complex(way[u])
        if self.guess is not None:                      # lần trước: điểm trong lấy nguyên, điểm viền lấy phần trượt
            x = np.where(free, self.guess, x + slide * (np.conj(slide) * self.guess).real)

        def keep(v):
            return np.where(free, v, slide * (np.conj(slide) * v).real)
        if self.guess is None:
            self.least = self.net.solve(x, np.zeros_like(x), keep, 3000, 1e-4) * 1e-2
        else:                                           # bước nhỏ: gần đúng là đủ, bước sau tính lại
            self.net.solve(x, np.zeros_like(x), keep, 300, 1e-2, self.least)
        self.guess = x
        way[u] = geom.as_plane(x)
        return way

    def _room(self, pos, step, pick=slice(None)):
        """Đi được mấy phần của bước này thì có tam giác bị ép quá mức (inf: đi thoải mái)."""
        tp = self.tp[pick]
        sign = np.sign(self.area[pick])
        q, r = pos[tp], step[tp]
        e1, e2, f1, f2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0], r[:, 1] - r[:, 0], r[:, 2] - r[:, 0]
        a = core.cross(f1, f2) * sign
        b = (core.cross(e1, f2) + core.cross(f1, e2)) * sign
        c = core.cross(e1, e2) * sign - np.abs(self.area[pick]) * FLOOR
        root = np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))
        h = -0.5 * (b + np.where(b < 0, -root, root))
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.stack((h / a, c / h))
        t = np.where((t > 0) & np.isfinite(t), t, np.inf).min(0)
        t = np.where(b * b < 4.0 * a * c, np.inf, t)
        return np.where(c <= 0, np.where(b < 0, 0.0, np.inf), t)

    def move(self, px):
        """Ghi vào d.uv kết quả offset px điểm ảnh (âm = co vào). Trả về số miếng phải dừng sớm ở vài chỗ."""
        d = self.d
        d.uv = self.base.copy()
        if not self.count or not px:
            return 0
        far = px / d.map.min(1)[self.owner][:, None]    # pixel → không gian map
        pos = self.pos + self.way * far
        stuck = np.zeros(d.ns + 1, bool)
        stuck[self.tshell[self._room(self.pos, self.way * far) < 1.0]] = True
        if stuck.any():
            pos = np.where(stuck[self.owner][:, None], self._march(far, stuck), pos)
        shift = pos - self.pos
        m = (shift != 0).any(axis=1)[d.pt]
        d.uv[m] += core.from_map(d, shift[d.pt])[m]
        return int(stuck.sum())

    def _march(self, far, shells):
        """Offset từng bước nhỏ cho các miếng không đi thẳng tới đích được; chỗ nào sắp lật thì dừng, chỗ khác đi tiếp."""
        pick = np.nonzero(shells[self.tshell])[0]
        tp = self.tp[pick]
        mine = shells[self.owner]
        pos, guess = self.pos.copy(), getattr(self, "guess", None)
        goal = np.hypot(*(self.way * far).T)            # không điểm viền nào đi xa hơn đường thẳng tới đích của nó
        goal[~(self.first | self.last)] = np.inf
        for k in range(STEPS):
            step = (self.way if k == 0 else self._ways(pos)) * far / STEPS
            step[~mine] = 0.0
            way, gone = _unit(pos + step - self.pos)
            over = gone > goal
            step[over] = self.pos[over] + way[over] * goal[over][:, None] - pos[over]
            slow = np.ones(len(pos))
            np.minimum.at(slow, tp, np.minimum(1.0, self._room(pos, step, pick) * 0.5)[:, None])
            step *= slow[:, None]
            look = pick
            while len(look):                            # chỗ vướng thì đứng lại, rồi xét tiếp các tam giác sát nó
                hit = np.zeros(len(pos), bool)
                hit[self.tp[look[self._room(pos, step, look) < 1.0]]] = True
                hit &= step.any(axis=1)
                step[hit] = 0.0
                look = pick[hit[tp].any(axis=1)] if hit.any() else pick[:0]
            if np.abs(step).max() < 1e-6:               # không còn chỗ nào nhúc nhích
                break
            pos += step
        self.guess = guess
        return pos


class UVSK_OT_offset(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_offset"
    bl_label = "Offset viền"
    bl_description = ("Dời viền miếng UV ra / vào đúng 1 khoảng ở mọi phía, không phải scale. Chọn cạnh viền: chỉ phần viền đó dời. "
                      "Chọn nguyên miếng: cả miếng co / dãn theo. Làm nhiều miếng cùng lúc được, điểm ghim đứng yên")
    bl_options = {'REGISTER', 'UNDO', 'GRAB_CURSOR', 'BLOCKING'}
    panel = {"amount": "offset"}

    amount: FloatProperty(name="Offset", default=4.0, soft_min=-256.0, soft_max=256.0, step=50, precision=1, subtype='PIXEL',
                          description="Khoảng dời tính bằng pixel của map. Dương: dãn ra, âm: co vào")
    inward: BoolProperty(name="Co vào", description="Đổi chiều: co vào thay vì dãn ra")
    drag: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def description(cls, _context, props):
        return "Kéo chuột trái / phải để co / dãn, xem trước ngay trên UV. " + cls.bl_description if props.drag else cls.bl_description

    def prepare(self, context):
        shots = self.shots(context)
        if not shots:
            return None
        every = core.nothing_selected(shots)
        pushes = [p for p in (Push(d, every) for d in shots) if p.count]
        if not pushes:
            self.report({'WARNING'}, "Hãy chọn cạnh viền của miếng UV, hoặc chọn nguyên miếng")
        return pushes

    def execute(self, context):
        pushes = self.prepare(context)
        if not pushes:
            return {'CANCELLED'}
        px = -self.amount if self.inward else self.amount
        stuck = sum(p.move(px) for p in pushes)
        text = f"{'Co' if px < 0 else 'Dãn'} {abs(px):.4g} px trên {sum(p.count for p in pushes)} miếng"
        if stuck:
            text += f" ({stuck} miếng có chỗ dừng sớm để không lật mặt)"
        return self.finish(context, [p.d for p in pushes], text)

    # ------------------------------------------------------------ kéo chuột
    def go(self, context, event):
        if not self.drag:
            return self.execute(context)
        self.pushes = self.prepare(context)
        if not self.pushes:
            return {'CANCELLED'}
        self.inward, self.amount = False, 0.0
        self.raw, self.typed, self.x, self.stuck = 0.0, "", event.mouse_x, 0
        self.rate = self._rate(context)
        context.window.cursor_modal_set('SCROLL_X')
        context.window_manager.modal_handler_add(self)
        self._show(context)
        return {'RUNNING_MODAL'}

    def _rate(self, context):
        """1 pixel màn hình = mấy pixel map: trong UV Editor viền đi đúng bằng con chuột."""
        area = context.area
        if core.in_uv_editor(context):
            view = next(r for r in area.regions if r.type == 'WINDOW').view2d
            p = self.pushes[0]
            wide = p.d.map[p.owner[p.first | p.last][0], 0]
            return (view.region_to_view(100, 0)[0] - view.region_to_view(0, 0)[0]) / 100 * wide
        return 0.25

    def _show(self, context):
        if context.area:
            stuck = f"  ({self.stuck} miếng có chỗ hết đường)" if self.stuck else ""
            context.area.header_text_set(f"Offset: {self.typed + '|' if self.typed else format(self.amount, '+.1f')} px{stuck}     "
                                         "Kéo chuột hoặc gõ số  ·  Shift: chậm  ·  Ctrl: tròn pixel  ·  Click / Enter: xong  ·  Esc: hủy")

    def _write(self, context, px):
        self.stuck = 0
        for p in self.pushes:
            self.stuck += p.move(px)
            core.write_uv(p.d, apart=False)
            core.update(p.d, context)

    def _restore(self, context):
        for p in self.pushes:
            p.d.uv0 = np.full_like(p.d.uv0, np.nan)     # ghi lại hết, không chừa góc nào
        self._write(context, 0.0)
        context.window.cursor_modal_restore()
        if context.area:
            context.area.header_text_set(None)

    def modal(self, context, event):
        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            return {'PASS_THROUGH'}                     # vẫn zoom / dời khung nhìn được
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self._restore(context)
            return {'CANCELLED'}
        if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            self._restore(context)
            return self.execute(context) if self.amount else {'CANCELLED'}
        old = self.amount
        if event.type == 'MOUSEMOVE':
            self.raw += (event.mouse_x - self.x) * self.rate * (0.1 if event.shift else 1.0)
            self.x = event.mouse_x
        elif event.value == 'PRESS':
            if event.type == 'BACK_SPACE':
                self.typed = self.typed[:-1]
            elif event.ascii in {'-', '+'}:
                self.typed = self.typed[1:] if self.typed.startswith('-') else '-' * (event.ascii == '-') + self.typed
            elif event.ascii.isdigit() or event.ascii == '.' and '.' not in self.typed:
                self.typed += event.ascii
        if self.typed:
            try:
                self.amount = float(self.typed)
            except ValueError:                          # mới gõ "-" hoặc "."
                self.amount = 0.0
        else:
            self.amount = round(self.raw) if event.ctrl else round(self.raw, 1)
        if self.amount != old:
            self._write(context, self.amount)
        self._show(context)
        return {'RUNNING_MODAL'}


classes = (UVSK_OT_offset,)
