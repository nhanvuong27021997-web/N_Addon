"""Nắn viền / chuỗi cạnh UV: Circular (thành hình tròn) và Reshape (duỗi thẳng, thành chữ nhật, thành góc vuông)."""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty

from . import core, geom
from .core import Base

SPACING = (
    ('GEO', "Theo hình 3D", "Khoảng cách các điểm tỉ lệ với cạnh ngoài 3D"),
    ('UV', "Theo UV cũ", "Giữ tỉ lệ khoảng cách đang có"),
    ('EVEN', "Đều nhau", "Các điểm cách đều nhau"),
)


# =====================================================================
# LẤY CHUỖI CẠNH
# =====================================================================
class Lines:
    """Chuỗi cạnh UV cần nắn của 1 object, vị trí tính theo điểm UV trong không gian map."""

    def __init__(self, d):
        self.d = d
        self.pos = geom.point_pos(d)
        self.shell = np.zeros(d.np, np.int64)
        self.shell[d.pt] = d.cshell
        self.pinned = np.zeros(d.np, bool)
        self.pinned[d.pt[d.pin]] = True
        size = geom.shell_size(d, self.pos)
        self.scale, self.sign = np.abs(size), np.sign(size)                     # 1 đơn vị 3D dài bao nhiêu trên map
        self.size = np.append(size, 1.0)[d.shell]
        self.len3 = {}
        self.ahead = {}

    def selected(self):
        """Cạnh đang chọn (không tính cạnh nằm trong mặt được chọn trọn) → chuỗi điểm."""
        d = self.d
        if not d.edit or d.mode == 'FACE':
            return []
        c = np.nonzero(d.sel_e & d.cpick)[0]
        whole = np.zeros(d.ns + 1, bool)
        whole[d.shell[d.sel_f]] = True
        part = np.add.reduceat(d.sel_e.astype(np.int64), d.start) == d.total
        count = np.bincount(d.shell[d.vis], minlength=d.ns)
        full = np.bincount(d.shell[d.vis & part], minlength=d.ns) == count      # chọn cả miếng = chưa chỉ định chuỗi nào
        c = c[~np.append(full, False)[d.cshell[c]]]
        return self.join(c)

    def borders(self, shells):
        """Viền của các miếng trong mask shells → chuỗi điểm."""
        d = self.d
        return self.join(np.nonzero(geom.rims(d, d.vis) & np.append(shells, False)[d.cshell])[0])

    def join(self, corners):
        d = self.d
        a, b = d.pt[corners], d.pt[d.nxt[corners]]
        length = core.edge_len3(d)[corners]
        for x, y, v in zip(a.tolist(), b.tolist(), length.tolist()):
            self.len3[x, y] = self.len3[y, x] = v
            self.ahead[x] = y
        return through_chains(a, b, self.pos)

    def steps(self, path, closed, spacing):
        """Chiều dài từng đoạn trên map theo kiểu chia."""
        p = self.pos[path]
        q = np.roll(p, -1, 0) if closed else p[1:]
        uv = np.hypot(*(q - (p if closed else p[:-1])).T)
        s = self.scale[self.shell[path[0]]]
        nxt = path[1:] + path[:1] if closed else path[1:]
        geo = np.array([self.len3[x, y] for x, y in zip(path, nxt)]) * s
        if geo.sum() <= 1e-12 or s <= 1e-9:
            geo = uv.copy()
        if spacing == 'UV':
            return uv if uv.sum() > 1e-12 else geo
        if spacing == 'EVEN':
            return np.full(len(geo), geo.mean())
        return geo


def through_chains(a, b, pos):
    """Nối cạnh thành chuỗi; ở chỗ 2 chuỗi cắt nhau thì đi thẳng qua thay vì dừng lại."""
    link, seen = {}, set()
    for x, y in zip(a.tolist(), b.tolist()):
        if x != y and (min(x, y), max(x, y)) not in seen:
            seen.add((min(x, y), max(x, y)))
            link.setdefault(x, []).append(y)
            link.setdefault(y, []).append(x)
    mate = {}                                           # (điểm, từ đâu tới) → đi tiếp tới đâu
    for p, near in link.items():
        if len(near) == 2:
            mate[p, near[0]], mate[p, near[1]] = near[1], near[0]
        elif len(near) > 2:
            v = pos[near] - pos[p]
            v = v / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-30)[:, None]
            cos = v @ v.T
            pairs = sorted((cos[i, j], i, j) for i in range(len(near)) for j in range(i))
            done = set()
            for c, i, j in pairs:
                if c < -0.7 and i not in done and j not in done:
                    done |= {i, j}
                    mate[p, near[i]], mate[p, near[j]] = near[j], near[i]
    out, used = [], set()

    def walk(p, q):
        path = [p, q]
        used.add((min(p, q), max(p, q)))
        while (q, p) in mate:
            p, q = q, mate[q, p]
            if (min(p, q), max(p, q)) in used:
                break
            used.add((min(p, q), max(p, q)))
            path.append(q)
        return path
    for only_ends in (True, False):
        for p, near in link.items():
            for q in near:
                if (min(p, q), max(p, q)) in used or (only_ends and (p, q) in mate):
                    continue
                path = walk(p, q)
                closed = len(path) > 3 and path[0] == path[-1]
                out.append((path[:-1], True) if closed else (path, False))
    return out


def settle(d, lines, pos, moved, pinned, rest, harmonic, rounds=40):
    """Ghi vị trí mới vào d.uv; rest: giãn phần còn lại của các miếng theo các điểm vừa nắn."""
    if rest:
        hit = np.zeros(d.ns + 1, bool)
        hit[d.cshell[moved[d.pt]]] = True
        hit[d.ns] = False
        free = np.zeros(d.np, bool)
        free[d.pt[hit[d.cshell]]] = True
        free &= ~moved & ~pinned
        if free.any():
            pos = geom.relax(d, pos, free, rounds, lines.size, harmonic)
            moved = moved | free
    c = moved[d.pt]
    d.uv[c] = core.from_map(d, pos[d.pt])[c]


# =====================================================================
# CIRCULAR
# =====================================================================
def circle_of(p):
    """Đường tròn khớp các điểm nhất (tâm, bán kính)."""
    mid = p.mean(0)
    q = p - mid
    A = np.c_[2 * q, np.ones(len(q))]
    sol = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
    return sol[:2] + mid, math.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0))


def polygon(p):
    """(diện tích có dấu, trọng tâm) của đa giác."""
    q = np.roll(p, -1, 0)
    o = p[0]
    cr = core.cross(p - o, q - o)
    area = cr.sum() * 0.5
    if abs(area) < 1e-18:
        return 0.0, p.mean(0)
    return float(area), o + ((p - o + q - o) * cr[:, None]).sum(0) / (6.0 * area)


class UVSK_OT_circular(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_circular"
    bl_label = "Circular (nắn tròn)"
    bl_description = ("Nắn viền miếng (hoặc chuỗi cạnh đang chọn) thành hình tròn đúng trên map, bên trong giãn theo. "
                      "Chuỗi hở thành cung tròn")

    spacing: EnumProperty(name="Chia điểm", items=SPACING, default='GEO')
    radius: EnumProperty(name="Bán kính", default='AUTO', items=(
        ('AUTO', "Tự động", "Giữ diện tích cũ"), ('PX', "Nhập pixel", "Bán kính tính bằng pixel của map")))
    size: FloatProperty(name="Pixel", default=256.0, min=0.5, soft_max=4096.0, precision=1)
    concentric: BoolProperty(name="Các vòng đồng tâm", default=True, description="Viền ngoài và lỗ gần như cùng tâm thì cho trùng tâm hẳn")
    rest: BoolProperty(name="Giãn phần còn lại", default=True)
    blend: FloatProperty(name="Mức áp dụng", subtype='FACTOR', default=1.0, min=0.0, max=1.0)

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, _count, _ = got
        done = straight = 0
        for d in shots:
            lines = Lines(d)
            chains = lines.selected()
            if not chains:
                chains = [c for c in lines.borders(d.pick) if c[1]]
            pos, moved = lines.pos.copy(), np.zeros(d.np, bool)
            loops = [(path, *polygon(lines.pos[path])) for path, closed in chains if closed and len(path) > 2]
            biggest = {}
            for path, area, mid in loops:
                s = int(lines.shell[path[0]])
                if s not in biggest or abs(area) > biggest[s][0]:
                    biggest[s] = (abs(area), mid)
            for path, area, mid in loops:
                s = int(lines.shell[path[0]])
                r = math.sqrt(abs(area) / math.pi)
                if r < 1e-9:
                    r = lines.steps(path, True, 'GEO').sum() / math.tau
                big, center = biggest[s]
                if self.concentric and np.hypot(*(center - mid)) < 0.15 * math.sqrt(big / math.pi):
                    mid = center
                if self.radius == 'PX':                 # vòng ngoài đúng số nhập, lỗ giữ tỉ lệ với vòng ngoài
                    r = self.size / d.map[s].min() * (r / math.sqrt(big / math.pi) if big > 1e-18 else 1.0)
                step = lines.steps(path, True, self.spacing)
                if step.sum() <= 1e-12:
                    continue
                t = np.concatenate(([0.0], np.cumsum(step)[:-1])) / step.sum() * math.tau * (1.0 if area >= 0 else -1.0)
                q = lines.pos[path] - mid
                off = np.arctan2(q[:, 1], q[:, 0]) - t
                t = t + math.atan2(np.sin(off).sum(), np.cos(off).sum())
                pos[path] = mid + r * np.stack((np.cos(t), np.sin(t)), 1)
                moved[path] = True
                done += 1
            for path, closed in chains:
                if closed or len(path) < 3:
                    continue
                p = lines.pos[path]
                mid, r = circle_of(p)
                if not 1e-9 < r < 50 * np.hypot(*np.ptp(p, axis=0)):
                    straight += 1
                    continue
                a = np.unwrap(np.arctan2(p[:, 1] - mid[1], p[:, 0] - mid[0]))
                step = lines.steps(path, False, self.spacing)
                t = a[0] + (a[-1] - a[0]) * np.concatenate(([0.0], np.cumsum(step))) / step.sum()
                pos[path] = mid + r * np.stack((np.cos(t), np.sin(t)), 1)
                moved[path] = True
                done += 1
            moved &= ~lines.pinned
            pos[lines.pinned] = lines.pos[lines.pinned]
            if moved.any():
                old = d.uv.copy()
                settle(d, lines, pos, moved, lines.pinned, self.rest, False)
                if self.blend < 1.0:
                    d.uv = old + (d.uv - old) * self.blend
        if not done:
            self.report({'WARNING'}, "Chuỗi cạnh đang chọn gần như thẳng, không có vòng tròn nào khớp" if straight
                        else "Không có viền kín hay chuỗi cạnh nào để nắn")
            return {'CANCELLED'}
        return self.finish(context, shots, f"Đã nắn tròn {done} vòng")


# =====================================================================
# RESHAPE
# =====================================================================
def inner_angles(d):
    """Góc trong ngoài 3D tại từng điểm UV (tổng các góc mặt)."""
    q = d.co[d.cv]
    u, v = q[d.nxt] - q, q[d.prv] - q
    cos = np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-30)
    return np.bincount(d.pt, np.arccos(np.clip(cos, -1.0, 1.0)), d.np)


def box_path(lines, path, spacing, angles, kind, by_pin):
    """Viền kín → đa giác chỉ có cạnh ngang / dọc. Trả về (vị trí mới từng điểm, số góc) hoặc None."""
    if lines.ahead.get(path[0]) != path[1]:
        path.reverse()                                  # đi theo chiều của mặt: lòng miếng nằm bên trái
    n = len(path)
    step = lines.steps(path, True, spacing)
    sign = lines.sign[lines.shell[path[0]]]
    turn = None
    if by_pin:
        at = [i for i in range(n) if lines.pinned[path[i]]]
        if len(at) == 4:
            turn = {i: 1 for i in at}
    elif kind != 'RECT':
        k = np.round((math.pi - angles[path]) / (math.pi / 2)).astype(int)
        if k.sum() == 4 and np.abs(k).max() == 1:
            turn = {i: int(k[i]) for i in np.nonzero(k)[0]}
    if turn is None:                                    # chữ nhật: 4 góc rõ nhất ngoài 3D, không rõ thì 4 điểm xa nhất theo đường chéo
        k = np.round((math.pi - angles[path]) / (math.pi / 2)).astype(int)
        at = np.nonzero(k == 1)[0].tolist()
        if len(at) != 4:
            p = lines.pos[path] * (sign, 1.0)
            ang, _w, _h = geom.tight_rect(p)
            q = p @ geom.rotation(-ang).T
            q = (q - q.min(0)) / np.maximum(np.ptp(q, axis=0), 1e-12)
            at = sorted({int((q @ v).argmax()) for v in np.array(((-1, -1), (1, -1), (1, 1), (-1, 1)), float)})
        if len(at) != 4:
            return None
        turn = {i: 1 for i in at}
    at = sorted(turn)
    # từng cạnh của đa giác: hướng và chiều dài; chỉnh để khép kín
    way, sides, side = [], [], 0
    for i, j in zip(at, at[1:] + [at[0] + n]):
        way.append(side % 4)
        ids = np.arange(i, j) % n
        sides.append((ids, step[ids]))
        side += turn[j % n]
    size = np.array([s[1].sum() for s in sides])
    way = np.array(way)
    for ax in (0, 1):
        plus, minus = size[way == ax].sum(), size[way == ax + 2].sum()
        if plus <= 0 or minus <= 0:
            return None
        half = (plus + minus) * 0.5
        size[way == ax] *= half / plus
        size[way == ax + 2] *= half / minus
    out = np.zeros((n, 2))
    p = np.zeros(2)
    ways = np.array(((1, 0), (0, 1), (-1, 0), (0, -1)), float)
    for (ids, s), w, total in zip(sides, way, size):
        t = np.concatenate(([0.0], np.cumsum(s)[:-1])) / max(s.sum(), 1e-30) * total
        out[ids] = p + t[:, None] * ways[w]
        p = p + total * ways[w]
    out[:, 0] *= sign
    return out, len(at)


def place_like(new, old, weight, snap):
    """Xoay + dời new cho khớp old; snap: góc tròn 90°."""
    z, _t = geom.fit(new, old, weight, scale=False)
    ang = math.atan2(z.imag, z.real)
    if snap:
        ang = round(ang / (math.pi / 2)) * (math.pi / 2)
    q = geom.spin(new, ang, np.zeros(2))
    return q + np.average(old - q, axis=0, weights=weight)


def chain_ways(points, parts):
    """Hướng ngang / dọc cho từng đoạn. Đoạn gặp nhau thì giữ đúng kiểu gặp (nối tiếp hay vuông góc), dù miếng đang bị uốn cong."""
    size = [float(np.hypot(*np.diff(p, axis=0).T).sum()) for p in points]
    owner = {}
    for k, path in enumerate(parts):
        for i, x in enumerate(path):
            owner.setdefault(x, []).append((k, i))

    def tangent(k, i):
        p = points[k]
        v = p[min(i + 1, len(p) - 1)] - p[max(i - 1, 0)]
        return math.atan2(v[1], v[0])
    quarter, turn = math.pi / 2, {}
    for k in sorted(range(len(parts)), key=lambda k: -size[k]):
        if k in turn:
            continue
        v = points[k][-1] - points[k][0]
        turn[k] = round(math.atan2(v[1], v[0]) / quarter)
        front = [k]
        while front:
            a = front.pop(0)
            for i, x in enumerate(parts[a]):
                for b, j in owner[x]:
                    if b not in turn:
                        bend = (tangent(b, j) - tangent(a, i) + math.pi) % math.tau - math.pi
                        turn[b] = turn[a] + round(bend / quarter)
                        front.append(b)
    ways = np.array(((1, 0), (0, 1), (-1, 0), (0, -1)), float)
    return {k: ways[t % 4].copy() for k, t in turn.items()}


class UVSK_OT_reshape(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_reshape"
    bl_label = "Reshape (nắn miếng)"
    bl_description = ("Đang chọn cạnh: duỗi thẳng các chuỗi cạnh đó. Đang chọn cả miếng: nắn viền thành hình toàn góc vuông. "
                      "Phần còn lại của miếng giãn theo")

    kind: EnumProperty(name="Kiểu", default='AUTO', items=(
        ('AUTO', "Tự động", "Có chọn cạnh thì duỗi cạnh, không thì nắn viền theo góc vuông"),
        ('LINE', "Duỗi cạnh đang chọn", "Mỗi chuỗi cạnh thành 1 đường thẳng"),
        ('ORTHO', "Viền toàn góc vuông", "Giữ mọi góc lồi / lõm của viền (hình chữ L, chữ U...)"),
        ('RECT', "Viền thành chữ nhật", "Chỉ giữ 4 góc")))
    axis: EnumProperty(name="Hướng", default='AUTO', items=(
        ('AUTO', "Trục gần nhất", "Ngang hoặc dọc, tùy chuỗi đang nghiêng về đâu"),
        ('U', "Ngang", "Duỗi nằm ngang"), ('V', "Dọc", "Duỗi dựng đứng"),
        ('KEEP', "Giữ góc cũ", "Thẳng nhưng vẫn nghiêng như cũ")))
    spacing: EnumProperty(name="Chia điểm", items=SPACING, default='GEO')
    anchor: EnumProperty(name="Giữ chỗ", default='MID', items=(
        ('MID', "Ở giữa", "Giữa chuỗi đứng yên"), ('START', "Đầu trái / dưới", ""), ('END', "Đầu phải / trên", "")))
    corner: FloatProperty(name="Gãy ở góc trên", subtype='ANGLE', default=math.radians(60), min=math.radians(10), max=math.pi,
                          description="Chuỗi cạnh gấp khúc quá góc này thì tách thành 2 đoạn thẳng. 180° = không tách")
    by_pin: BoolProperty(name="Góc là điểm ghim", default=False, description="Nắn viền: dùng đúng 4 điểm đang ghim làm 4 góc")
    rest: BoolProperty(name="Giãn phần còn lại", default=True)
    rounds: IntProperty(name="Số vòng giãn", default=40, min=1, max=500)

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, _count, _ = got
        lines_done = shells_done = failed = 0
        for d in shots:
            lines = Lines(d)
            chains = lines.selected() if self.kind in {'AUTO', 'LINE'} else []
            pos, moved = lines.pos.copy(), np.zeros(d.np, bool)
            if chains:
                lines_done += self.straighten(lines, chains, pos, moved)
                busy = np.zeros(d.ns, bool)
                busy[lines.shell[moved]] = True
                moved &= ~lines.pinned
                pos[lines.pinned] = lines.pos[lines.pinned]
                settle(d, lines, pos, moved, lines.pinned, self.rest, False, self.rounds)
                continue
            if self.kind == 'LINE':
                continue
            angles = inner_angles(d)
            outer = {}
            for path, closed in lines.borders(d.pick):
                if closed and len(path) > 3:
                    s = int(lines.shell[path[0]])
                    size = np.hypot(*np.ptp(lines.pos[path], axis=0)) + 1e-6 * sum(lines.steps(path, True, 'GEO'))
                    if s not in outer or size > outer[s][0]:
                        outer[s] = (size, path)
            pins = np.zeros(d.np, bool) if self.by_pin else lines.pinned
            for s, (_size, path) in outer.items():
                got = box_path(lines, path, self.spacing, angles, self.kind, self.by_pin)
                if got is None:
                    failed += 1
                    continue
                old = lines.pos[path]
                step = lines.steps(path, True, 'GEO')
                pos[path] = place_like(got[0], old, step + np.roll(step, 1) + 1e-15, self.axis != 'KEEP')
                if self.axis in {'U', 'V'}:
                    box = np.ptp(pos[path], axis=0)
                    if (box[0] >= box[1]) != (self.axis == 'U'):
                        pos[path] = geom.spin(pos[path], math.pi / 2, pos[path].mean(0))
                moved[path] = True
                shells_done += 1
            moved &= ~pins
            pos[pins] = lines.pos[pins]
            if moved.any():
                settle(d, lines, pos, moved, pins, self.rest, True, self.rounds)
        if not lines_done and not shells_done:
            self.report({'WARNING'}, "Viền miếng không đủ 4 góc để nắn" if failed else
                        "Chọn chuỗi cạnh (kiểu chọn cạnh) hoặc chọn cả miếng rồi bấm lại")
            return {'CANCELLED'}
        text = " và ".join(t for t in (f"duỗi {lines_done} chuỗi cạnh" if lines_done else "",
                                       f"nắn viền {shells_done} miếng" if shells_done else "") if t)
        return self.finish(context, shots, "Đã " + text + (f", {failed} miếng không đủ góc nên để yên" if failed else ""))

    def straighten(self, lines, chains, pos, moved):
        """Duỗi từng chuỗi; điểm chung của 1 đường ngang và 1 đường dọc lấy U của đường dọc, V của đường ngang."""
        parts = []
        for path, closed in chains:
            p = lines.pos[path]
            m = len(path)
            if closed:
                path, p = path + path[:1], np.concatenate((p, p[:1]))
            e = np.diff(p, axis=0)
            e /= np.maximum(np.hypot(e[:, 0], e[:, 1]), 1e-30)[:, None]
            turn = np.abs(np.arctan2(core.cross(e[:-1], e[1:]), (e[:-1] * e[1:]).sum(1)))
            cuts = [i + 1 for i in np.nonzero(turn > self.corner)[0].tolist()]
            if closed:
                wrap = abs(math.atan2(core.cross(e[-1], e[0]), float((e[-1] * e[0]).sum())))
                if wrap <= self.corner and cuts:        # bắt đầu lại từ 1 góc thật
                    k = cuts[0]
                    path = path[k:m] + path[:k + 1]
                    cuts = [c - k for c in cuts[1:]]
                elif not cuts:
                    continue                            # vòng trơn không có góc: không duỗi được
            for i, j in zip([0] + cuts, cuts + [len(path) - 1]):
                if j > i:
                    parts.append(path[i:j + 1])
        laid = []
        ways = chain_ways([lines.pos[path] for path in parts], parts) if self.axis == 'AUTO' else {}
        for k, path in enumerate(parts):
            p = lines.pos[path]
            step = lines.steps(path, False, self.spacing)
            t = np.concatenate(([0.0], np.cumsum(step)))
            way = p[-1] - p[0]
            if np.hypot(*way) < 0.1 * t[-1]:
                q = p - p.mean(0)
                way = np.linalg.svd(q, full_matrices=False)[2][0]
                way = way * (1.0 if ((q @ way) * (t - t.mean())).sum() >= 0 else -1.0)
            way = way / max(np.hypot(*way), 1e-30)
            ax = None
            if self.axis == 'AUTO':
                way = ways[k]
                ax = int(way[0] == 0)
            elif self.axis != 'KEEP':
                ax = 'UV'.index(self.axis)
                s = np.sign(way[ax]) or 1.0
                way = np.zeros(2)
                way[ax] = s
            if self.anchor == 'MID':
                base = p.mean(0) - way * t.mean()
            else:
                first = (way.sum() > 0) == (self.anchor == 'START')
                base = p[0] if first else p[-1] - way * t[-1]
            pins = np.nonzero(lines.pinned[path])[0]
            if len(pins):
                base = p[pins[0]] - way * t[pins[0]]
            laid.append((path, base + t[:, None] * way, ax, way))
        owner = {}
        for k, (path, q, ax, _w) in enumerate(laid):
            for i, x in enumerate(path):
                owner.setdefault(x, []).append((k, i))
        fixed = {}
        for x, rows in owner.items():
            if len(rows) < 2:
                continue
            level = [laid[k][1][i] for k, i in rows if laid[k][2] == 0]
            plumb = [laid[k][1][i] for k, i in rows if laid[k][2] == 1]
            mean = np.mean([laid[k][1][i] for k, i in rows], 0)
            fixed[x] = np.array((np.mean([v[0] for v in plumb]) if plumb else mean[0], np.mean([v[1] for v in level]) if level else mean[1]))
        for path, q, _ax, way in laid:
            at = [i for i, x in enumerate(path) if x in fixed]
            if at:                                      # các điểm giữa 2 giao điểm chia lại theo đúng tỉ lệ
                t = (q - q[0]) @ way
                goal = np.array([fixed[path[i]] for i in at])
                if len(at) == 1:
                    q = q + goal[0] - q[at[0]]
                else:
                    o = np.argsort(t[at])
                    ts = t[at][o]
                    q = np.stack([np.interp(t, ts, goal[o, k]) for k in (0, 1)], 1)
                    low, high = t < ts[0], t > ts[-1]
                    q[low] = goal[o[0]] + (t[low] - ts[0])[:, None] * way
                    q[high] = goal[o[-1]] + (t[high] - ts[-1])[:, None] * way
            pos[path] = q
            moved[path] = True
        return len(laid)


# =====================================================================
# CĂN TỪNG CHUỖI CẠNH
# =====================================================================
def lying(q):
    """Các điểm q nằm: 0 ngang, 1 dọc, -1 chéo hoặc gập góc."""
    size = np.ptp(q, axis=0)
    return -1 if size.min() > 0.35 * size.max() else int(size[1] > size[0])


def straight_parts(p, path):
    """Cắt chuỗi điểm ở các góc gập → [(1 nếu dựng đứng, kích thước 2 chiều, các điểm)]."""
    pts = p[path]

    def split(i, j):
        q = pts[i:j + 1]
        if j - i > 1:
            step = np.abs(np.diff(q, axis=0))
            flat = (step[:, 1] <= 0.7 * step[:, 0]).all() or (step[:, 0] <= 0.7 * step[:, 1]).all()
            # quay đầu: viền kín, chữ U
            back = np.hypot(step[:, 0], step[:, 1]).sum() > 1.3 * np.hypot(*np.ptp(q, axis=0))
            if back or not flat:
                way, away = q[-1] - q[0], q - q[0]
                dist = np.abs(core.cross(away, way)) if np.hypot(*way) > 1e-9 else np.hypot(away[:, 0], away[:, 1])
                k = i + int(dist[1:-1].argmax()) + 1
                parts = split(i, k) + split(k, j)
                if back or len({x for x in (lying(pts[m:n + 1]) for m, n in parts) if x >= 0}) > 1:
                    return parts
        return [(i, j)]
    out = []
    for i, j in split(0, len(path) - 1):
        size = np.ptp(pts[i:j + 1], axis=0)
        out.append((int(size[1] > size[0]), size, path[i:j + 1]))
    return out


def middle(lab, v, n):
    """Trung vị của từng nhóm: vài điểm lệch không kéo cả hàng đi theo."""
    order = np.lexsort((v, lab))
    count = np.bincount(lab, minlength=n)
    first = np.cumsum(count) - count
    v = v[order]
    return (v[first + (count - 1) // 2] + v[first + count // 2]) * 0.5


class UVSK_OT_align_edges(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_align_edges"
    bl_label = "Căn thẳng từng chuỗi cạnh"
    bl_description = ("Mỗi chuỗi cạnh đang chọn được ép thẳng tại chỗ của chính nó, không gộp các chuỗi vào 1 đường. "
                      "Tự động: chuỗi nằm ngang thì ép ngang, chuỗi dựng đứng thì ép dọc")

    axis: EnumProperty(name="Căn", default='AUTO', items=(
        ('AUTO', "Tự động", "Xét từng chuỗi (cắt ở góc gập) xem gần với ngang hay dọc"),
        ('U', "Cùng U (dọc)", "Các điểm của chuỗi có cùng số U, chuỗi dựng đứng"),
        ('V', "Cùng V (ngang)", "Các điểm của chuỗi có cùng số V, chuỗi nằm ngang")))

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots = got[0]
        done = skipped = 0
        for d in shots:
            if not d.edit or d.mode == 'FACE':
                continue
            lines = Lines(d)
            links = ([], [])                            # theo U (chuỗi dọc), theo V (chuỗi ngang)
            for path, closed in lines.join(np.nonzero(core.chosen_edges(d)[0])[0]):
                for upright, size, part in straight_parts(lines.pos, path + path[:1] if closed else path):
                    if self.axis != 'AUTO':
                        want = int(self.axis == 'U')
                        if size[want] < 0.25 * size[1 - want]:       # ép nữa thì cả chuỗi dồn vào 1 điểm
                            skipped += 1
                            continue
                        upright = want
                    links[1 - upright].append(part)
            for k, parts in enumerate(links):
                if not parts:
                    continue
                a = np.concatenate([x[:-1] for x in parts])
                b = np.concatenate([x[1:] for x in parts])
                pts = np.unique(np.append(a, b))
                lab, n = core.compact(core.labels(d.np, a, b)[pts])
                value = np.zeros(d.np)
                value[d.pt] = d.uv[:, k]
                pin = lines.pinned[pts]
                goal = middle(lab, value[pts], n)
                held = np.unique(lab[pin])
                if len(held):                           # chuỗi có ghim: căn theo điểm ghim
                    goal[held] = middle(np.searchsorted(held, lab[pin]), value[pts][pin], len(held))
                value[pts[~pin]] = goal[lab[~pin]]
                move = np.zeros(d.np, bool)
                move[pts[~pin]] = True
                m = move[d.pt]
                d.uv[m, k] = value[d.pt[m]]
                done += n
        if not done:
            self.report({'WARNING'}, "Các chuỗi đang chọn vuông góc với hướng căn, căn sẽ dồn thành 1 điểm" if skipped
                        else "Hãy dùng kiểu chọn điểm / cạnh và chọn ít nhất 1 cạnh")
            return {'CANCELLED'}
        return self.finish(context, shots, f"Đã căn thẳng {done} chuỗi cạnh" + (f" (bỏ qua {skipped} chuỗi vuông góc)" if skipped else ""))


classes = (
    UVSK_OT_align_edges,
    UVSK_OT_circular,
    UVSK_OT_reshape,
)
