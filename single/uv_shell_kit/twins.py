"""Tìm miếng UV cùng cấu trúc lưới, kể cả miếng lật, và biết góc mặt nào ứng với góc mặt nào.

So bằng cấu trúc lưới (mặt nào kề mặt nào) chứ không so hình dạng UV, nên miếng đang méo, xoay hay bị lật vẫn nhận ra.
Có nhiều cách khớp (lưới đối xứng) thì lấy cách giống hình 3D nhất.
"""

import numpy as np

from . import core
from .overlap import _ranges

TRY = 4096                                              # số cách khớp tối đa đem thử cho 1 miếng
BATCH = 8_000_000                                       # số góc mặt so cùng lúc


class Net:
    """Cấu trúc lưới của mọi miếng trong 1 object."""

    def __init__(self, d):
        self.total, self.start, self.face, self.nxt, self.prv = d.total.astype(np.int64), d.start.astype(np.int64), d.face, d.nxt, d.prv
        self.shell, self.ns = d.shell, d.ns
        a, b = d.pairs
        j = d.joined
        self.link, self.same = np.full(d.n, -1), np.zeros(d.n, bool)
        self.link[a[j]], self.link[b[j]] = b[j], a[j]
        self.same[a[j]] = self.same[b[j]] = d.same_dir[j]
        self.uv, self.co, self.size = d.uv.copy(), d.co[d.cv], core.edge_len3(d)
        self.local_co = d.local[d.cv]
        self.color = self._colors(d)
        order = np.argsort(d.shell, kind='stable')
        cut = np.searchsorted(d.shell[order], np.arange(d.ns + 1))
        self.faces = [order[cut[s]:cut[s + 1]] for s in range(d.ns)]
        self.local = np.empty(d.nf, np.int64)           # thứ tự của mặt trong miếng của nó
        self.local[order] = np.arange(d.nf) - cut[np.maximum(d.shell[order], 0)]
        # chữ ký của miếng: khác chữ ký thì chắc chắn không khớp
        ok = d.shell >= 0
        mix = _mix(self.color)
        self.sign = np.zeros(d.ns, np.uint64)
        np.add.at(self.sign, d.shell[ok], mix[ok])

    def _colors(self, d):
        """Tô màu mặt theo hàng xóm vài vòng quanh nó; không phụ thuộc chiều đi nên miếng lật có cùng màu."""
        color = _mix(self.total.astype(np.uint64))
        inner = self.link >= 0
        for _round in range(6):
            side = np.where(inner, _mix(color[self.face[np.maximum(self.link, 0)]]), np.uint64(77))
            near = np.add.reduceat(_mix(side), self.start)
            around = np.add.reduceat(_mix(side) * (_mix(side[self.nxt]) + _mix(side[self.prv])), self.start)
            color = _mix(color * np.uint64(3) + near + around * np.uint64(7))
        return color


def _mix(x):
    """Băm số nguyên 64 bit (splitmix)."""
    with np.errstate(over='ignore'):
        x = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


class Walk:
    """Thứ tự đi qua các mặt của 1 miếng mẫu, dùng để dò lên nhiều miếng khác cùng lúc."""

    def __init__(self, net, s):
        self.net, self.faces = net, net.faces[s]
        self.sign = net.sign[s]
        color = net.color[self.faces]
        uniq, first, count = np.unique(color, return_index=True, return_counts=True)
        k = count.argmin()                              # bắt đầu ở loại mặt hiếm nhất thì ít cách khớp nhất
        self.seed, self.color = int(self.faces[first[k]]), uniq[k]
        total = net.total[self.faces]
        _o, self.corners = _ranges(net.start[self.faces], total)
        self.begin = np.cumsum(total) - total
        seen = np.zeros(len(self.faces), bool)
        seen[net.local[self.seed]] = True
        front, self.levels = np.array([self.seed]), []
        while len(front):
            _o, c = _ranges(net.start[front], net.total[front])
            c = c[net.link[c] >= 0]
            y = net.link[c]
            g = net.local[net.face[y]]
            m = ~seen[g]
            c, y, g = c[m], y[m], g[m]
            g, one = np.unique(g, return_index=True)
            seen[g] = True
            if len(g):
                self.levels.append((c[one], y[one]))
            front = self.faces[g]

    def row(self, c):
        """Vị trí của góc mặt c trong self.corners."""
        net = self.net
        f = net.face[c]
        return self.begin[net.local[f]] + c - net.start[f]

    def match(self, net, shells, flips=(1, -1)):
        """Mọi cách khớp với các miếng shells của net. Trả về (góc mặt tương ứng (số cách, số góc), chiều từng mặt, miếng của từng cách).

        Góc mặt ở đây là cạnh đi từ góc đó; chiều -1: cạnh tương ứng đi ngược lại.
        """
        mine, width = self.net, len(self.corners)
        deg = int(mine.total[self.seed])
        heads, turns, owner = [], [], []
        for s in shells:
            faces = net.faces[s]
            seeds = faces[net.color[faces] == self.color]
            if net.sign[s] != self.sign or len(faces) != len(self.faces) or (net.total[seeds] != deg).any():
                continue
            h = np.repeat((net.start[seeds][:, None] + np.arange(deg)).ravel(), len(flips))
            if len(h) > TRY:
                h = h[np.linspace(0, len(h) // len(flips) - 1, TRY // len(flips)).astype(int).repeat(len(flips)) * len(flips)]
            heads.append(h)
            turns.append(np.tile(flips, len(h) // len(flips)))
            owner.append(np.full(len(h), s))
        if not heads:
            return np.empty((0, width), np.int64), np.empty((0, len(self.faces)), np.int64), np.empty(0, np.int64)
        head, turn0, owner = np.concatenate(heads), np.concatenate(turns), np.concatenate(owner)
        step = max(1, BATCH // width)
        parts = [self._dress(net, head[i:i + step], turn0[i:i + step], owner[i:i + step]) for i in range(0, len(head), step)]
        return tuple(np.concatenate(x) for x in zip(*parts))

    def _dress(self, net, head, turn0, owner):
        mine = self.net
        size = mine.total[self.faces]
        maps = np.zeros((len(head), len(self.corners)), np.int64)
        turn = np.zeros((len(head), len(self.faces)), np.int64)

        def put(g, at, t, y):
            """Mặt g (cục bộ) của mẫu: góc thứ y của nó ứng với góc at của miếng kia, đi theo chiều t."""
            f = net.face[at]
            base, n = net.start[f], size[g]
            for k in range(int(n.max())):
                use = np.nonzero(n > k)[0]
                maps[:, self.begin[g[use]] + (y[use] + k) % n[use]] = (base + (at - base + t * k) % n)[:, use]
            turn[:, g] = t
        put(np.array([mine.local[self.seed]]), head[:, None], turn0[:, None], np.array([0]))
        for c, y in self.levels:
            t = turn[:, mine.local[mine.face[c]]]
            here = maps[:, self.row(c)]
            there = net.link[here]
            good = ((there >= 0) & (net.total[net.face[there]] == mine.total[mine.face[y]])).all(axis=1)
            if not good.all():
                maps, turn, owner, t, here, there = (x[good] for x in (maps, turn, owner, t, here, there))
                if not len(maps):
                    return maps, turn, owner
            put(mine.local[mine.face[y]], there, np.where(mine.same[c] == net.same[here], t, -t), y - mine.start[mine.face[y]])
        # kiểm lại mọi chỗ nối, kể cả những chỗ không đi qua
        link = mine.link[self.corners]
        inner = link >= 0
        want = np.full(maps.shape, -1)
        want[:, inner] = maps[:, self.row(link[inner])]
        good = (net.link[maps] == want).all(axis=1)
        return maps[good], turn[good], owner[good]

    def best(self, net, shells, flips=(1, -1)):
        """Với mỗi miếng khớp được: {miếng: Pair}, chọn cách khớp giống hình 3D nhất."""
        maps, turn, owner = self.match(net, shells, flips)
        if not len(maps):
            return {}
        mine = self.net
        a, b = mine.size[self.corners], net.size[maps]
        ratio = b.sum(1) / max(a.sum(), 1e-30)
        error = np.abs(b / np.maximum(ratio, 1e-30)[:, None] - a).sum(1) / max(a.sum(), 1e-30)
        low = np.full(net.ns, np.inf)
        np.minimum.at(low, owner, error)
        ok = np.nonzero(error <= low[owner] + 1e-4)[0]
        # cạnh đi ngược thì điểm UV tương ứng nằm ở đầu kia
        back = np.repeat(turn[ok], mine.total[self.faces], axis=1) < 0
        at = np.where(back, net.nxt[maps[ok]], maps[ok])
        # lưới đối xứng: lấy cách ít phải xoay ngoài 3D nhất, cho phép soi gương theo trục
        p = mine.co[self.corners]
        q = net.co[at]
        size = max(float(np.ptp(p, axis=0).max()), 1e-30)
        p, q = p - p.mean(0), q - q.mean(1, keepdims=True)
        bend = np.min([np.linalg.norm(q - p * m, axis=2).mean(1) / size + (1e-3 if min(m) < 0 else 0.0)
                       for m in ((1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))], axis=0)
        order = np.lexsort((np.arange(len(ok)), turn[ok][:, 0] < 0, np.round(bend, 5), owner[ok]))
        first = order[np.append(True, np.diff(owner[ok][order]) != 0)]
        far = np.linalg.norm(net.local_co[at[first]] - mine.local_co[self.corners], axis=2).mean(1)
        return {int(owner[ok[i]]): Pair(at[i], bool(turn[ok[i], 0] < 0), float(error[ok[i]]), float(ratio[ok[i]]), float(x))
                for i, x in zip(first, far)}


class Pair:
    """Kết quả khớp: at[i] là góc mặt ứng với góc thứ i của mẫu."""

    def __init__(self, at, mirrored, error, ratio, far):
        self.at, self.mirrored, self.error, self.ratio, self.far = at, mirrored, error, ratio, far
