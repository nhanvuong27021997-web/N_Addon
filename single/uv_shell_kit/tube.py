"""Quad theo cạnh: khối dạng ống (dây điện, ống nước, trụ) trải thành dải chữ nhật, đường cắt đi theo cạnh đang chọn.

Từ 1 cạnh: đi vòng quanh ống lấy 1 vành mặt tứ giác, rồi nới từng vành ra 2 phía tới khi gặp nắp (tam giác, n-gon, lưới nắp, mép hở,
chỗ khép miệng). Seam cũ trên thân ống được gỡ, seam mới chạy dọc theo cạnh đã chọn và quanh 2 miệng; 2 nắp trải thành miếng riêng.
"""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty

from . import core, geom
from .core import EditBase
from .quadrify import quadrify

STEEP = 0.6                                             # bán kính đổi nhanh hơn mức này (khoảng 37°) là đang khép miệng, tính là nắp
GROW = 1.5                                              # to / nhỏ đột ngột quá mức này là sang khối khác


class Walker:
    """Đi trên lưới 3D của 1 object, không phụ thuộc UV."""

    def __init__(self, d):
        a, b = d.pairs
        other = np.full(d.n, -1)
        ok = (np.bincount(d.ce, minlength=d.ne) == 2)[d.ce[a]]
        other[a[ok]], other[b[ok]] = b[ok], a[ok]
        good = (d.total == 4) & d.vis
        self.d = d
        self.other, self.vert, self.edge = other.tolist(), d.cv.tolist(), d.ce.tolist()
        self.face, self.start, self.quad = d.face.tolist(), d.start.tolist(), good.tolist()

    def step(self, c, k):
        """Góc mặt cách c đúng k bước trong cùng mặt tứ giác."""
        s = self.start[self.face[c]]
        return s + (c - s + k) % 4

    def ring(self, x):
        """Vành mặt đi vòng quanh ống, bắt đầu từ cạnh dọc x. Trả về [(góc của cạnh vành phía dưới, đầu cạnh là bên phải?)] hoặc None."""
        out, seen, y, v = [], set(), x, self.vert[x]
        while True:
            f = self.face[y]
            if not self.quad[f] or f in seen:
                return None
            seen.add(f)
            right = self.vert[y] == v                   # cạnh dọc đi từ dưới lên: cạnh dưới là cạnh liền trước, chạy từ phải về
            low = self.step(y, 3 if right else 1)
            v = self.vert[low] if right else self.vert[self.step(low, 1)]
            out.append((low, right))
            y = self.other[self.step(y, 2)]
            if y < 0:
                return None
            if y == x or (self.face[y] == self.face[x] and self.edge[y] == self.edge[x]):
                return out if v == self.vert[x] else None

    def sides(self, low, right):
        """(cạnh dọc bên trái, bên phải) của 1 cột."""
        a, b = self.edge[self.step(low, 1)], self.edge[self.step(low, 3)]
        return (a, b) if right else (b, a)

    def grow(self, ring, up, used):
        """Vành kế tiếp phía trên / dưới. Trả về (vành, lý do dừng): END hết ống, LOOP khép kín."""
        out, faces = [], set()
        for low, right in ring:
            near = self.step(low, 2) if up else low
            y = self.other[near]
            if y < 0:
                return None, 'END'
            f = self.face[y]
            if f in used:
                return None, 'LOOP'
            if not self.quad[f] or f in faces:
                return None, 'END'
            faces.add(f)
            # đỉnh bên trái của cạnh chung
            first = self.vert[near]
            left = first if (right if up else not right) else self.vert[self.step(near, 1)]
            starts_left = self.vert[y] == left
            out.append((y, not starts_left) if up else (self.step(y, 2), starts_left))
        edges = [self.sides(*c) for c in out]
        if any(edges[i][1] != edges[(i + 1) % len(edges)][0] for i in range(len(edges))):
            return None, 'END'
        used |= faces
        return out, ''


class Tube:
    """Thân ống: low[j, k] = góc mặt của cạnh vành phía dưới ở vành j cột k."""

    def __init__(self, walk, bands, closed, first):
        d = self.d = walk.d
        low = np.array([[c[0] for c in band] for band in bands])
        right = np.array([[c[1] for c in band] for band in bands])
        self.closed, self.first = closed, first
        self._set(low, right)
        # bán kính từng miệng và chiều cao từng vành → vành nào đang khép miệng
        v = d.co[d.cv[np.concatenate((np.where(right, d.nxt[low], low), np.where(right, self.top, d.nxt[self.top])[-1:]))]]
        radius = np.linalg.norm(v - v.mean(1, keepdims=True), axis=2).mean(1)
        self.steep = np.abs(np.diff(radius)) > STEEP * np.maximum(self.height, 1e-12)
        self.radius = radius

    def _set(self, low, right):
        d = self.d
        self.low, self.right = low, right
        s = d.start[d.face[low]]
        self.next, self.top, self.prev = (s + (low - s + k) % 4 for k in (1, 2, 3))
        size = core.edge_len3(d)
        self.height = (size[self.next] + size[self.prev]).mean(1) * 0.5
        self.width = (size[low] + size[self.top]).mean(0) * 0.5

    def part(self, rows):
        """Đoạn ống gồm các vành rows."""
        out = object.__new__(Tube)
        out.d, out.closed, out.radius = self.d, False, self.radius[rows]
        out._set(self.low[rows], self.right[rows])
        return out

    def pieces(self):
        """Cắt thành các đoạn thân ống. Trả về [(đoạn, có nắp ở 2 đầu không)]."""
        flat = np.nonzero(~self.steep)[0]
        if not len(flat) or (self.closed and not self.steep.any()):
            return [(self, not self.closed)]
        if not self.closed:
            here = int(flat[np.abs(flat - self.first).argmin()])
            return [(self.part(np.arange(self._stop(here, -1) + 1, self._stop(here, 1))), True)]
        # ống dày 2 lớp (trong + ngoài): mỗi lớp 1 dải, vành miệng 1 dải
        m = len(self.steep)
        order = np.roll(np.arange(m), -int(np.nonzero(self.steep & ~np.roll(self.steep, 1))[0][0]))
        turn = np.nonzero(np.diff(self.steep[order].astype(int)))[0] + 1
        return [(self.part(rows), False) for rows in np.split(order, turn)]

    def _stop(self, j, way):
        """Đi từ vành j tới chỗ khép miệng, hoặc chỗ ống đổi cỡ hẳn (cắm vào khối khác). Gờ nhỏ thì đi qua luôn."""
        m = len(self.steep)
        while 0 <= j < m:
            if self.steep[j]:
                end = j
                while 0 <= end < m and self.steep[end]:
                    end += way
                a, b = (self.radius[j], self.radius[end]) if way > 0 else (self.radius[j + 1], self.radius[end + 1])
                if not 0 <= end < m or not 1 / GROW < b / max(a, 1e-12) < GROW:
                    return j
                j = end
            else:
                j += way
        return j

    def faces(self):
        return self.d.face[self.low].ravel()

    def column(self):
        """Cạnh mesh nằm trên đường cắt dọc."""
        d = self.d
        return d.ce[np.where(self.right[:, 0], self.next[:, 0], self.prev[:, 0])]

    def lay(self, shape):
        """Vị trí từng góc mặt trên dải chữ nhật (x quanh ống, y dọc ống), đơn vị 3D: (góc mặt, tọa độ, rộng, dài)."""
        m, n = self.low.shape
        w, h = np.maximum(self.width, 1e-9), np.maximum(self.height, 1e-9)
        if shape == 'EVEN':
            w, h = np.full(n, w.mean()), np.full(m, h.mean())
        x, y = np.append(0.0, np.cumsum(w)), np.append(0.0, np.cumsum(h))
        col, row = np.arange(n)[None], np.arange(m)[:, None]
        start, end = x[col + self.right], x[col + ~self.right]
        corners = np.stack((self.low, self.next, self.top, self.prev), 2)
        px = np.stack((start, end, end, start), 2)
        py = np.broadcast_to(np.stack((y[row], y[row], y[row + 1], y[row + 1]), 2), px.shape)
        pos = np.stack((px, py), 3)
        # mặt nhìn từ ngoài phải ngược chiều kim đồng hồ
        if np.sign(core.cross(pos[:, :, 1] - pos[:, :, 0], pos[:, :, 3] - pos[:, :, 0])).sum() < 0:
            pos = pos.copy()
            pos[..., 0] = x[-1] - pos[..., 0]
        return corners.reshape(-1), pos.reshape(-1, 2), float(x[-1]), float(y[-1])


class Cap:
    """Phần mặt bên ngoài 1 miệng ống."""

    def __init__(self, tube, walk, end, taken):
        d = self.d = tube.d
        self.tube, self.end = tube, end
        rim = (tube.top if end else tube.low)[-1 if end else 0]
        self.out = np.array([walk.other[c] for c in rim.tolist()])
        self.ok = False
        if (self.out < 0).any():
            return
        area3 = core.face_area3(d)
        limit = 6.0 * math.pi * float(tube.radius[-1 if end else 0]) ** 2
        region, todo, total = set(), list(dict.fromkeys(d.face[self.out].tolist())), 0.0
        region.update(todo)
        count = d.total.tolist()
        while todo:
            f = todo.pop()
            total += area3[f]
            if taken[f] or not d.vis[f] or total > limit:      # không phải nắp mà là cả khối khác nối vào: để yên
                return
            s = walk.start[f]
            for c in range(s, s + count[f]):
                y = walk.other[c]
                if y >= 0 and walk.face[y] not in region and not taken[walk.face[y]]:
                    region.add(walk.face[y])
                    todo.append(walk.face[y])
        self.faces = np.zeros(d.nf, bool)
        self.faces[list(region)] = True
        self.ok = True

    def flatten(self):
        """Chiếu phẳng theo hướng nắp, đơn vị 3D: (góc mặt, tọa độ, nắp có phẳng không)."""
        d = self.d
        c = np.nonzero(self.faces[d.face])[0]
        t = d.tri[self.faces[d.tface]]
        q = d.co[d.cv[t]]
        normal = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        size = np.linalg.norm(normal, axis=1)
        n = normal.sum(0)
        long = float(np.linalg.norm(n))
        flat = long > 0.9999 * float(size.sum())
        n = n / long if long > 1e-12 else np.array((0.0, 0.0, 1.0))
        u = np.cross((1.0, 0, 0) if abs(n[0]) < 0.7 else (0, 1.0, 0), n)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        p = d.co[d.cv[c]]
        pos = np.stack((p @ u, p @ v), 1)
        if not flat:                                    # nắp tròn: miệng thành hình tròn, phần trong giãn sau
            pos[:] = 0.0
            rim, spot = self.circle()
            at = np.full((d.nv, 2), np.nan)
            at[rim] = spot
            hit = ~np.isnan(at[d.cv[c], 0])
            pos[hit] = at[d.cv[c][hit]]
        return c, pos, flat

    def circle(self):
        """Đỉnh quanh miệng xếp thành hình tròn theo chiều dài thật."""
        d = self.d
        size = core.edge_len3(d)[self.out]
        a = np.append(0.0, np.cumsum(size))[:-1] / size.sum() * math.tau
        # chiều đi của cạnh quanh miệng tính theo mặt của nắp: miệng phải ngược chiều kim đồng hồ
        start, end = d.cv[self.out], d.cv[d.nxt[self.out]]
        ahead = end[0] == start[1 % len(start)] or len(start) < 3
        verts = start if ahead else end
        a = a if ahead else -a
        return verts, np.stack((np.cos(a), np.sin(a)), 1) * size.sum() / math.tau

    def hinge(self, corners, pos, strip, strip_pos, gap):
        """Phép dời + xoay đặt nắp dính vào giữa đầu dải, hở ra gap."""
        d, t = self.d, self.tube
        k = t.low.shape[1] // 2
        own = t.top[-1, k] if self.end else t.low[0, k]
        y = int(self.out[k])
        at = {c: i for i, c in enumerate(corners.tolist())}
        st = {c: i for i, c in enumerate(strip.tolist())}
        dst = strip_pos[[st[int(own)], st[int(d.nxt[own])]]] + np.array((0.0, gap if self.end else -gap))
        src = pos[[at[y], at[int(d.nxt[y])]]]
        if d.cv[y] != d.cv[own]:
            src = src[::-1]
        z, off = geom.fit(src, dst, scale=False)
        return geom.apply_fit(pos, z, off)


def find(d, walk, corner, used):
    """Thân ống đi qua cạnh tại góc mặt corner. None nếu cạnh không nằm trên ống."""
    size = core.edge_len3(d)

    def around(x):
        """Vành quanh ống nếu x là cạnh dọc, kèm chu vi."""
        for c in (x, walk.other[x]):
            if c >= 0:
                ring = walk.ring(c)
                if ring:
                    return ring, float(sum(size[low] for low, _r in ring))
        return None, 0.0
    ring, length = around(corner)
    for c in (corner, walk.other[corner]):              # cạnh chọn nằm ngang quanh ống: lấy cạnh dọc ngay đầu nó
        if c < 0 or not walk.quad[walk.face[c]]:
            continue
        side, girth = around(walk.step(c, 1))
        if side and (ring is None or girth * 2.0 < length):
            ring, length = side, girth
        break
    if ring is None or len(ring) < 3:
        return None
    faces = {walk.face[c] for c, _r in ring}
    if any(used[f] for f in faces):
        return False
    seen, bands, closed, first = set(faces), [ring], False, 0
    for up in (True, False):
        while True:
            more, why = walk.grow(bands[-1] if up else bands[0], up, seen)
            if more is None:
                closed |= why == 'LOOP' and up
                break
            bands.insert(len(bands) if up else 0, more)
            first += not up
        if closed:
            break
    return Tube(walk, bands, closed, first)


def unroll(d, tubes, walk, shape, orient, density, caps, gap_px=4.0):
    """Trải các ống. Trả về số nắp đã trải."""
    seam, cut = d.seam.copy(), d.cut.copy()
    taken = np.zeros(d.nf, bool)
    jobs = []
    for tube in tubes:
        for piece, ends in tube.pieces():
            taken[piece.faces()] = True
            jobs.append((piece, ends))
    old = core.to_map(d)
    area_old, area3 = np.abs(core.face_uv_area(d, old)), core.face_area3(d)
    done = 0
    plans = []
    for piece, ends in jobs:
        inside = np.zeros(d.nf, bool)
        inside[piece.faces()] = True
        lids = [x for x in (Cap(piece, walk, end, taken) for end in (False, True)) if x.ok] if ends and caps else []
        if len(lids) == 2 and (lids[0].faces & lids[1].faces).any():
            lids = []                                   # 2 miệng thông với nhau qua phần còn lại của khối
        whole = inside.copy()
        for lid in lids:
            whole |= lid.faces
        edges = np.unique(d.ce[whole[d.face]])
        seam[edges] = cut[edges] = False
        for c in (piece.low[0], piece.top[-1]):
            seam[d.ce[c]] = True
        plans.append((piece, lids, whole))
        done += len(lids)
    for piece, _l, _w in plans:
        seam[piece.column()] = True
        for c in (piece.low[0], piece.top[-1]):
            seam[d.ce[c]] = True
    core.write_edges(d, seam, cut)

    common = np.sqrt(area_old.sum() / max(area3.sum(), 1e-30))
    round_lids = []
    for piece, lids, whole in plans:
        m = whole[d.face]
        scale = d.scale[np.maximum(d.cshell[piece.low[0, 0]], 0)]
        a_old, a_real = float(area_old[whole].sum()), float(area3[whole].sum())
        corners, pos, wide, long = piece.lay(shape)
        if density > 0:
            k = density / float(d.map[max(int(d.cshell[piece.low[0, 0]]), 0)].min())
        elif a_old > a_real * 1e-9 + 1e-14:
            k = math.sqrt(a_old / max(a_real, 1e-30))
        else:
            k = common if common > 1e-6 else 0.5 / max(wide, long)
        sides = np.append(piece.next, piece.prev)
        way = np.abs(old[d.nxt[sides]] - old[sides]).sum(0)
        lie = orient == 'U' or (orient == 'AUTO' and way[0] >= way[1] * 0.999)
        gap = max(gap_px / float(d.map[max(int(d.cshell[piece.low[0, 0]]), 0)].min()) / k, wide * 0.01)
        mid = np.array((wide, long)) * 0.5
        center = (old[m].min(0) + old[m].max(0)) * 0.5 if a_old > 1e-14 else np.array((0.5, 0.5)) * scale

        def place(p, mid=mid, k=k, center=center, lie=lie, scale=scale):
            p = (p - mid) * k
            return (np.stack((p[:, 1], -p[:, 0]), 1) if lie else p) / scale + center / scale
        for lid in lids:
            c, p, flat = lid.flatten()
            if flat:
                d.uv[c] = place(lid.hinge(c, p, corners, pos, gap))
            else:
                d.uv[c] = p * k / scale
                round_lids.append((lid, c, corners, pos, gap, place, k, scale))
        d.uv[corners] = place(pos)
    core.build_shells(d)
    if round_lids:
        size = np.ones(d.nf)
        inner, every = np.zeros(d.np, bool), np.zeros(d.np, bool)
        for lid, c, _s, _p, _g, _place, k, scale in round_lids:
            size[lid.faces] = k
            every[d.pt[c]] = True
            inner[d.pt[c]] = True
        for lid, *_ in round_lids:
            inner[d.pt[lid.out]] = inner[d.pt[d.nxt[lid.out]]] = False
        p = geom.point_pos(d)
        p = geom.relax(d, p, inner, 1, size, harmonic=True)
        p = geom.relax(d, p, every, 30, size)
        for lid, c, strip, strip_pos, gap, place, k, scale in round_lids:
            d.uv[c] = place(lid.hinge(c, p[d.pt[c]] / k, strip, strip_pos, gap))
        core.build_shells(d)
    return done


class UVSK_OT_quadrify_edge(EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_quadrify_edge"
    bl_label = "Quad theo cạnh (ống, dây điện)"
    bl_description = ("Chọn 1 cạnh bất kỳ trên ống / dây điện / khối trụ: tự đánh seam dọc theo cạnh đó, gỡ seam cũ trên thân ống, "
                      "trải thân thành dải chữ nhật và trải riêng 2 nắp. Chọn mỗi ống 1 cạnh để làm nhiều ống cùng lúc")

    shape: EnumProperty(name="Cỡ ô", default='AVERAGE', items=(
        ('AVERAGE', "Theo hình 3D", "Mỗi hàng / cột rộng bằng trung bình ngoài 3D, ít méo nhất"),
        ('EVEN', "Đều nhau", "Mọi hàng cao bằng nhau, mọi cột rộng bằng nhau")))
    orient: EnumProperty(name="Hướng", default='AUTO', items=(
        ('AUTO', "Theo hướng cũ", "Gần với hướng đang có trên UV"),
        ('U', "Nằm ngang", "Chiều dài ống nằm ngang"), ('V', "Dựng dọc", "Chiều dài ống dựng đứng")))
    caps: BoolProperty(name="Trải 2 nắp", default=True, description="Nắp 2 đầu thành miếng riêng, nằm ngay đầu dải")
    td: EnumProperty(name="Texel density", default='KEEP', items=(
        ('KEEP', "Giữ như cũ", "Diện tích UV không đổi"), ('TARGET', "Theo TD đích", "Dùng số trong ô Texel Density của bảng")))

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        density = 0.0
        if self.td == 'TARGET':
            from .texel import target_density
            density = target_density(context)
        tubes_done = caps = strips = edges = 0
        for d in shots:
            if d.mode == 'FACE':
                continue
            pick = np.nonzero(d.sel_e & d.vis[d.face])[0]
            _e, first = np.unique(d.ce[pick], return_index=True)
            pick = pick[np.sort(first)]
            edges += len(pick)
            if not len(pick):
                continue
            walk = Walker(d)
            used = np.zeros(d.nf, bool)
            tubes, missed = [], []
            for c in pick.tolist():
                if used[d.face[c]] and (walk.other[c] < 0 or used[d.face[walk.other[c]]]):
                    continue
                tube = find(d, walk, c, used)
                if tube:
                    used[tube.faces()] = True
                    tubes.append(tube)
                elif tube is None:
                    missed.append(c)
            missed = [c for c in missed if not used[d.face[c]]]
            if tubes:
                caps += unroll(d, tubes, walk, self.shape, self.orient, density, self.caps)
                tubes_done += len(tubes)
            elif missed:                                # dải hở (nửa ống, tấm cong): nắn cả miếng, được cắt ở cạnh đang chọn
                core.pick_shells([d])
                hit = np.zeros(d.ns, bool)
                hit[d.cshell[missed]] = True
                d.pick = hit
                walls = np.zeros(d.ne, bool)
                walls[d.ce[missed]] = True
                n = quadrify(d, np.append(hit, False)[d.shell], walls, self.shape, self.orient, density, True, False)[0]
                strips += n
        if not tubes_done and not strips:
            self.report({'WARNING'}, "Hãy dùng kiểu chọn cạnh và chọn 1 cạnh trên thân ống" if not edges
                        else "Cạnh đang chọn không nằm trên thân ống gồm các mặt tứ giác")
            return {'CANCELLED'}
        text = f"Đã trải {tubes_done} ống theo cạnh đang chọn, {caps} nắp" if tubes_done else ""
        if strips:
            text += (", " if text else "Đã ") + f"nắn {strips} miếng hở"
        return self.finish(context, shots, text)


classes = (UVSK_OT_quadrify_edge,)
