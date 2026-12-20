"""Lõi Pack UV: xếp các khối (1 hoặc nhiều miếng đi chung) vào chỗ trống của 1 khung chữ nhật theo hình thật, kể cả trong lỗ và khe lõm.

Khung chia thành ô vuông, mỗi hàng ô là 1 chuỗi bit nên 1 phép tính thử được 56 vị trí. Miếng chạm vào ô nào là chiếm cả ô đó và
phần đệm quanh miếng cũng tính dư, nên khoảng cách thật không bao giờ nhỏ hơn padding. Khối chỉ được dời, xoay và phóng đều.
Mọi tọa độ ở đây tính bằng pixel của map.
"""

import math

import numpy as np

from .overlap import _ranges

EPS = 1e-4
BLOCK = 1 << 22                                         # số ô vẽ trong 1 lượt
ROOM = 1 << 28                                          # số ô giữ lại trong bộ nhớ
_BITS = [np.uint64(i) for i in range(8)]


# =====================================================================
# TAM GIÁC → Ô
# =====================================================================
def raster(tris, owner, rows, cols):
    """Ô nào bị tam giác chạm vào. tris (n, 3, 2) tính bằng ô, tam giác i vẽ lên tấm owner[i] cỡ rows x cols. Trả về [mảng bool]."""
    rows, cols = np.asarray(rows, np.int64), np.asarray(cols, np.int64)
    base = np.append(0, np.cumsum(rows * (cols + 1)))
    total = int(base[-1])
    x, y = tris[:, :, 0], tris[:, :, 1]
    lo, hi = y.min(1), y.max(1)
    first = np.floor(lo + EPS).astype(np.int64)
    last = np.maximum(np.ceil(hi - EPS).astype(np.int64) - 1, first)
    first, last = np.maximum(first, 0), np.minimum(last, rows[owner] - 1)
    t, j = _ranges(first, np.maximum(last - first + 1, 0))
    if not len(t):
        return [np.zeros((h, w), bool) for h, w in zip(rows, cols)]
    left, right = np.full(len(t), np.inf), np.full(len(t), -np.inf)
    for k in range(3):                                  # cắt từng cạnh vào dải [j, j + 1]
        xa, ya = x[t, k], y[t, k]
        dx, dy = x[t, (k + 1) % 3] - xa, y[t, (k + 1) % 3] - ya
        flat = np.abs(dy) < 1e-12
        step = np.where(flat, 1.0, dy)
        u, v = (j - ya) / step, (j + 1 - ya) / step
        u, v = np.minimum(u, v), np.maximum(u, v)
        inside = (ya >= j - EPS) & (ya <= j + 1 + EPS)
        u = np.where(flat, np.where(inside, 0.0, 2.0), np.maximum(u, 0.0))
        v = np.where(flat, np.where(inside, 1.0, -1.0), np.minimum(v, 1.0))
        ok = u <= v + 1e-12
        p, q = xa + dx * u, xa + dx * v
        left = np.where(ok, np.minimum(left, np.minimum(p, q)), left)
        right = np.where(ok, np.maximum(right, np.maximum(p, q)), right)
    ok = right >= left
    t, j, left, right = t[ok], j[ok], left[ok], right[ok]
    o = owner[t]
    a = np.floor(left + EPS).astype(np.int64)
    b = np.maximum(np.ceil(right - EPS).astype(np.int64) - 1, a)
    ok = (b >= 0) & (a < cols[o])
    o, j, a, b = o[ok], j[ok], np.maximum(a[ok], 0), b[ok]
    b = np.minimum(b, cols[o] - 1)
    row = base[o] + j * (cols[o] + 1)
    fill = np.cumsum(np.bincount(row + a, minlength=total + 1) - np.bincount(row + b + 1, minlength=total + 1)) > 0
    return [fill[base[i]:base[i + 1]].reshape(rows[i], cols[i] + 1)[:, :-1] for i in range(len(rows))]


def grow(mask, pad):
    """Nở mask ra pad ô theo hình tròn (tính từ mép ô nên luôn dư, không thiếu). Trả về (mask mới, số ô thêm mỗi phía)."""
    r = math.ceil(pad - 1e-9)
    if r <= 0:
        return mask, 0
    h, w = mask.shape
    run = np.zeros((h, w + 4 * r + 1), np.int32)
    run[:, 2 * r + 1:2 * r + 1 + w] = mask
    np.cumsum(run, axis=1, out=run)
    run[:, 2 * r + 1 + w:] = run[:, 2 * r + w:2 * r + w + 1]
    out = np.zeros((h + 2 * r, w + 2 * r), bool)
    for dy in range(r + 1):
        gap = max(dy - 1, 0)
        reach = min(math.ceil(math.sqrt(max(pad * pad - gap * gap, 0.0)) - 1e-9), r)
        wide = run[:, r + reach + 1:r + reach + 1 + w + 2 * r] > run[:, r - reach:r - reach + w + 2 * r]
        out[r + dy:r + dy + h] |= wide
        out[r - dy:r - dy + h] |= wide
    return out, r


def boxes(mask):
    """Chia mask thành các khung chữ nhật (cột, rộng, hàng, cao), khung to nhất đứng đầu."""
    h, w = mask.shape
    edge = np.zeros((h, w + 2), np.int8)
    edge[:, 1:-1] = mask
    step = np.diff(edge, axis=1)
    row, start = np.nonzero(step == 1)
    _row, stop = np.nonzero(step == -1)
    out, live, at = [], {}, 0
    runs = [[] for _ in range(h)]
    for j, a, b in zip(row.tolist(), start.tolist(), stop.tolist()):
        runs[j].append((a, b))
    for at in range(h + 1):
        now = runs[at] if at < h else ()
        fresh = {}
        for r in now:
            fresh[r] = live.pop(r, at)
        out += [(a, b - a, j, at - j) for (a, b), j in live.items()]
        live = fresh
    out.sort(key=lambda r: -r[1] * r[3])
    rest = sorted(out[1:], key=lambda r: r[2])          # còn lại thử rải đều: 2 khung sát nhau loại gần như cùng những vị trí
    at = np.argsort(np.arange(len(rest)) * 0.6180339887 % 1.0)
    return out[:1] + [rest[i] for i in np.argsort(at).tolist()]


# =====================================================================
# KHỐI VÀ BÀN XẾP
# =====================================================================
class Piece:
    """1 khối ở 1 góc xoay và 1 cỡ. off: điểm gốc (pixel) cộng vào sau khi xoay + phóng để khớp với ô (0, 0) của mask."""

    def __init__(self, mask, angle, off):
        self.mask, self.angle, self.off = mask, angle, off
        self.h, self.w = mask.shape
        self._boxes = self._wide = self._bits = None
        self.count = int(np.count_nonzero(mask))
        self.key = hash((mask.shape, mask.tobytes()))

    def quarter(self, g):
        """Xoay thêm 90° ngược chiều kim đồng hồ."""
        x, y = self.off
        return Piece(np.ascontiguousarray(self.mask.T[:, ::-1]), self.angle + math.pi / 2, (self.h * g - y, x))

    def turned(self):
        """Đổi hàng thành cột: chỉ để xếp từ trái sang thay vì từ dưới lên, miếng không bị lật."""
        return Piece(np.ascontiguousarray(self.mask.T), self.angle, self.off)

    @property
    def boxes(self):
        if self._boxes is None:
            self._boxes = boxes(self.mask)
        return self._boxes

    @property
    def bits(self):
        if self._bits is None:
            row = np.zeros((self.h, (self.w + 63) // 64 * 64), bool)
            row[:, :self.w] = self.mask
            self._bits = np.packbits(row, axis=1, bitorder='little').view(np.uint64)
        return self._bits

    def wide(self, pad):
        if self._wide is None:
            self._wide = grow(self.mask, pad)
        return self._wide


def _slide(x, n):
    """Dịch từng hàng bit đi n ô về đầu hàng."""
    q, r = divmod(n, 64)
    out = np.zeros_like(x)
    size = x.shape[1]
    if q < size:
        if r:
            out[:, :size - q] = x[:, q:] >> np.uint64(r)
            if q + 1 < size:
                out[:, :size - q - 1] |= x[:, q + 1:] << np.uint64(64 - r)
        else:
            out[:, :size - q] = x[:, q:]
    return out


class Board:
    """Khung h hàng x w ô. level[k]: bit x sáng nếu có ô đã chiếm trong [x, x + 2^k).

    Vị trí đang xét được chia mỗi nhóm 56 cột: đọc 8 byte từ chỗ lệch bất kỳ rồi dịch dưới 8 bit là đủ 56 cột, khỏi ghép 2 số."""

    def __init__(self, taken):
        self.h, self.w = taken.shape
        self.words = self.w // 64 + 3
        self.level = [np.zeros((self.h, self.words), np.uint64) for _ in range(max(self.w, 1).bit_length())]
        self._mark(taken, 0, 0)

    def copy(self):
        new = object.__new__(Board)
        new.h, new.w, new.words = self.h, self.w, self.words
        new.level = [x.copy() for x in self.level]
        return new

    def _mark(self, mask, x, y):
        a, b = max(y, 0), min(y + mask.shape[0], self.h)
        c, e = max(x, 0), min(x + mask.shape[1], self.w)
        if a >= b or c >= e:
            return
        row = np.zeros((b - a, self.words * 64), bool)
        row[:, c:e] = mask[a - y:b - y, c - x:e - x]
        new = np.packbits(row, axis=1, bitorder='little').view(np.uint64)
        for k, level in enumerate(self.level):
            level[a:b] |= new
            if k + 1 < len(self.level):
                new = new | _slide(new, 1 << k)

    def put(self, piece, x, y, pad):
        mask, r = piece.wide(pad)
        self._mark(mask, x - r, y - r)

    def find(self, piece, low, high):
        """Chỗ trống thấp nhất rồi sát trái nhất, hàng trong [low, high] → (hàng, cột) hoặc None."""
        room = self.w - piece.w
        high = min(high, self.h - piece.h)
        if room < 0 or low > high:
            return None
        ok = np.full(room // 56 + 1, (1 << 56) - 1, np.uint64)
        ok[-1] = (1 << room % 56 + 1) - 1
        band = 32
        while low <= high:
            n = min(band, high - low + 1)
            spot = self._scan(piece, low, n, ok)
            if spot is not None:
                return spot
            low += n
            band = min(band * 2, 256)
        return None

    def clear(self, piece, x, y):
        """Đặt piece ở cột x hàng y có trống không."""
        q, r = divmod(x, 64)
        bits = piece.bits
        rows, n = self.level[0][y:y + piece.h], bits.shape[1]
        if (rows[:, q:q + n] & (bits << np.uint64(r))).any():
            return False
        more = rows[:, q + 1:q + 1 + n]
        return not r or not (more & (bits[:, :more.shape[1]] >> np.uint64(64 - r))).any()

    def _scan(self, piece, low, n, ok):
        """Vị trí trống đầu tiên trong n hàng từ low. Mỗi khung con của miếng loại bớt vị trí cho cả dải 1 lúc;
        thỉnh thoảng thử thẳng vị trí thấp nhất còn lại, trống thật thì xong sớm."""
        free = np.repeat(ok[None], n, 0)
        step, size = self.words * 8, len(ok)

        def look(k, at, rows, x):
            return np.ndarray((rows, size), '<u8', self.level[k], at * step + (x >> 3), (step, 7)) >> _BITS[x & 7]
        for i, (a, w, j, h) in enumerate(piece.boxes):
            k = w.bit_length() - 1
            hit = look(k, low + j, n + h - 1, a)
            if w > 1 << k:
                hit |= look(k, low + j, n + h - 1, a + w - (1 << k))
            m = 1
            while 2 * m <= h:
                hit = hit[:-m] | hit[m:]
                m *= 2
            if m < h:
                hit = hit[:n] | hit[h - m:h - m + n]
            free &= ~hit[:n]
            if i % 3 and i + 1 < len(piece.boxes):
                continue
            live = free.any(1)
            r = int(live.argmax())
            if not live[r]:
                return None
            q = int((free[r] != 0).argmax())
            v = int(free[r, q])
            x = q * 56 + (v & -v).bit_length() - 1
            if i + 1 == len(piece.boxes) or self.clear(piece, x, low + r):
                return low + r, x
            free[r, q] = np.uint64(v & (v - 1))
        return None


# =====================================================================
# TÌM CÁCH XẾP
# =====================================================================
class Place:
    """Kết quả của 1 khối: điểm p (pixel) → phóng scale, xoay angle quanh gốc, rồi cộng off."""
    __slots__ = ("scale", "angle", "off")

    def __init__(self, scale, angle, off):
        self.scale, self.angle, self.off = scale, angle, off


class Shapes:
    """Các Piece (mỗi góc xoay 1 cái) của từng khối ở 1 cỡ. Tới lượt khối nào mới vẽ khối đó, vẽ từng lượt nhỏ:
    chèn cả nghìn miếng to bằng ô UV, hay 1 miếng to gấp trăm lần vùng pack, cũng không ngốn hết RAM."""

    def __init__(self, job, scale, g, w, h):
        self.job, self.g = job, g
        self.turns = [job.turned(k, scale) for k in range(job.angles.shape[1])]
        size = [np.maximum(np.ceil((hi - lo) / g - EPS), 1) for _p, lo, hi in self.turns]
        self.fits = [((c <= (w, h)).all(1) | (job.quarters > 1) & (c <= (h, w)).all(1)) for c in size]
        self.cells = [np.where(f[:, None], c, 0).astype(np.int64) for c, f in zip(size, self.fits)]
        self.load = sum(c.prod(1) for c in self.cells) * min(job.quarters, 2)
        # rất nhiều miếng: miếng nhỏ xoay 180° gần như không khít hơn, thử 2 hướng là đủ
        small = (job.span.max(1) * scale < job.size.max() / 24) & (job.count > 300)
        self.quarters = np.where(small, min(job.quarters, 2), job.quarters).tolist()
        # số ô khối chiếm, chưa vẽ thì lấy mức chắc chắn không thừa: tam giác to nhất của nó. Giữ lại cả khi đã bỏ Piece
        low = np.zeros(job.count)
        np.maximum.at(low, job.owner, np.abs(_cross(job.tris)) * 0.5 * (scale / g) ** 2)
        self.count = (low * 0.999 - 1).tolist()
        self.made, self.flip, self.held = {}, {}, 0

    def get(self, order, at, turned):
        u = order[at]
        if u not in self.made:
            if self.held > ROOM:
                self.made, self.flip, self.held = {}, {}, 0
            todo, total = [], 0
            for v in order[at:]:
                if v not in self.made:
                    total += int(self.load[v])
                    if todo and total > BLOCK:
                        break
                    todo.append(v)
            self._draw(todo)
            self.held += total
        if not turned:
            return self.made[u]
        if u not in self.flip:
            self.flip[u] = [p.turned() for p in self.made[u]]
        return self.flip[u]

    def _draw(self, units):
        job, g = self.job, self.g
        for u in units:
            self.made[u] = []
        for k, (p, lo, _hi) in enumerate(self.turns):
            live = [u for u in units if self.fits[k][u]]
            if not live:
                continue
            at = np.full(job.count, -1)
            at[live] = np.arange(len(live))
            mine = at[job.owner]
            pick = mine >= 0
            local = (p[pick] - lo[job.owner[pick]][:, None]) / g
            for u, mask in zip(live, raster(local, mine[pick], self.cells[k][live, 1], self.cells[k][live, 0])):
                q = Piece(mask, float(job.angles[u, k]), (-float(lo[u, 0]), -float(lo[u, 1])))
                keys, out = {x.key for x in self.made[u]}, self.made[u]
                self.count[u] = q.count if k == 0 else min(self.count[u], q.count)
                for i in range(self.quarters[u]):
                    if i:
                        q = q.quarter(g)
                    if q.key not in keys:
                        keys.add(q.key)
                        out.append(q)


class Packer:
    """tris (n, 3, 2): tam giác của các khối; owner: tam giác → khối; count: số khối; size: (rộng, cao) của khung.
    fixed (m, 3, 2): tam giác phải né, tọa độ tính từ góc dưới trái của khung. angles: góc xoay gốc của từng khối (count, k).
    Không khối nào bị phóng riêng: scale chung cho tất cả."""

    def __init__(self, tris, owner, count, size, fixed, pad, angles, quarters):
        self.tris, self.owner, self.count = tris, owner, count
        self.size, self.fixed, self.pad = np.asarray(size, float), fixed, pad
        self.angles, self.quarters = angles, quarters
        _xy, lo, hi = self.turned(0, 1.0)
        self.span = hi - lo
        self.boards = {}
        self._last = self._shapes = None

    def grid(self, cells, rough=False):
        """(cạnh 1 ô, đệm) tính bằng pixel. Đệm chẵn số ô thì ít phí chỗ nhất; rough: chỉ để ước lượng nên làm tròn đệm, giữ ô to."""
        g = max(float(self.size.max()) / cells, 0.25)
        if rough:
            return g, round(self.pad / g) * g
        even = self.pad / max(math.ceil(self.pad / g - 0.2), 1)
        return (even if even > g * 0.6 else g), self.pad                        # đệm quá nhỏ so với ô: thôi không chia chẵn

    def board(self, grid, turned):
        if (grid, turned) not in self.boards:
            g, pad = grid
            w, h = np.maximum(np.floor(self.size / g + 1e-6).astype(np.int64), 0)
            taken = np.zeros((h, w), bool)
            if len(self.fixed) and w and h:
                r = math.ceil(pad / g) + 1
                near = (self.fixed.max(1) > -pad - 2 * g).all(1) & (self.fixed.min(1) < self.size + pad + 2 * g).all(1)
                if near.any():
                    tris = self.fixed[near] / g + r
                    mask = raster(tris, np.zeros(len(tris), np.int64), [h + 2 * r], [w + 2 * r])[0]
                    mask, more = grow(mask, pad / g)
                    cut = r + more
                    taken = mask[cut:cut + h, cut:cut + w]
            self.boards[grid, False] = Board(taken) if w and h else None
            self.boards[grid, True] = Board(np.ascontiguousarray(taken.T)) if w and h else None
        return self.boards[grid, turned]

    def turned(self, k, scale):
        """Tam giác sau khi phóng và xoay theo góc thứ k, kèm khung bao của từng khối."""
        a, p = self.angles[:, k], self.tris * scale
        if a.any():
            c, s = np.cos(a)[self.owner][:, None], np.sin(a)[self.owner][:, None]
            p = np.stack((c * p[:, :, 0] - s * p[:, :, 1], s * p[:, :, 0] + c * p[:, :, 1]), 2)
        lo, hi = np.full((self.count, 2), np.inf), np.full((self.count, 2), -np.inf)
        for i in (0, 1):
            np.minimum.at(lo[:, i], self.owner, p[:, :, i].min(1))
            np.maximum.at(hi[:, i], self.owner, p[:, :, i].max(1))
        return p, lo, hi

    def free(self, grid):
        """Số ô còn trống của khung."""
        board = self.board(grid, False)
        return board.w * board.h - int(np.unpackbits(board.level[0].view(np.uint8), axis=1).sum())

    def lay(self, shapes, grid, plan, all_or_none):
        """Xếp lần lượt theo plan = (thứ tự, xếp từ trái sang, so theo mép trên). Trả về [(Piece, cột, hàng) hoặc None].
        all_or_none: thiếu chỗ cho 1 khối là thôi, trả về None."""
        order, turned, by_top = plan
        base = self.board(grid, turned)
        if base is None:
            return None
        board, pad = base.copy(), grid[1] / grid[0]
        out, start = [None] * self.count, {}
        free = self.free(grid)
        for i, u in enumerate(order):
            best = None
            # nhiều ô hơn số ô còn trống thì khỏi tìm
            for p in shapes.get(order, i, turned) if shapes.count[u] <= free else ():
                if p.count > free:
                    continue
                low = start.get(p.key, 0)
                high = board.h
                if best is not None:
                    high = best[0] - p.h - 1 if by_top else best[3] - 1
                spot = board.find(p, low, high)
                if spot is None:
                    start[p.key] = max(low, min(high, board.h) + 1)
                    continue
                start[p.key] = spot[0]
                best = (spot[0] + p.h, p, spot[1], spot[0])
            if best is None:
                if all_or_none:
                    return None
                continue
            _top, p, x, y = best
            board.put(p, x, y, pad)
            free -= p.count
            out[u] = (p, x, y)
        return out

    def orders(self, more):
        """Các kiểu xếp để thử, kiểu hay thắng đứng trước."""
        w, h = self.span[:, 0], self.span[:, 1]
        area = np.bincount(self.owner, np.abs(_cross(self.tris)) * 0.5, self.count)
        keys = [np.maximum(w, h), (w + self.pad) * (h + self.pad), w + h, area]
        sort = [np.argsort(-k, kind='stable').tolist() for k in keys]
        out = [(sort[0], False, True), (sort[1], False, True), (sort[0], True, True), (sort[2], False, True),
               (sort[1], True, True), (sort[0], False, False)]
        if more:
            rng = np.random.default_rng(7)
            out += [(sort[3], False, True), (sort[2], True, True), (sort[1], False, False), (sort[3], True, True)]
            for i in range(14):                         # xáo nhẹ thứ tự
                k = keys[i % 2] * rng.uniform(0.75, 1.3, self.count)
                out.append((np.argsort(-k, kind='stable').tolist(), i % 4 > 1, True))
        return out

    def result(self, got, g, turned, scale):
        out = []
        for hit in got:
            if hit is None:
                out.append(None)
                continue
            p, x, y = hit
            if turned:
                x, y = y, x
            out.append(Place(scale, p.angle, np.array((x * g + p.off[0], y * g + p.off[1]))))
        return out

    def attempt(self, scale, grid, plan, all_or_none=True):
        key = scale, grid
        board = self.board(grid, False)
        if board is None:
            return None
        if self._last != key:                           # hình chỉ phụ thuộc cỡ, dùng chung cho mọi thứ tự
            self._last, self._shapes = key, Shapes(self, scale, grid[0], board.w, board.h)
        return self.lay(self._shapes, grid, plan, all_or_none)

    # ------------------------------------------------------------ 2 kiểu gọi
    def keep_size(self, cells, more=False):
        """Giữ nguyên cỡ, xếp được bao nhiêu hay bấy nhiêu: [Place hoặc None]."""
        worth = np.maximum(self.span.prod(1), 1e-9)
        best = None
        rounds = [(cells, plan) for plan in self.orders(more)]
        while rounds:
            n, plan = rounds.pop(0)
            grid = self.grid(n)
            got = self.attempt(1.0, grid, plan, False)
            if got is None:
                return [None] * self.count
            value = sum(worth[u] for u, hit in enumerate(got) if hit)
            if best is None or value > best[0]:
                best = value, self.result(got, grid[0], plan[1], 1.0), plan, got
            if all(got):
                break
            if not rounds and n == cells:               # còn thiếu chỗ: thử lại với ô nhỏ hơn, trừ khi miếng thừa nào cũng to hơn chỗ trống
                count, hits = self._shapes.count, best[3]
                free = self.free(grid) - sum(hit[0].count for hit in hits if hit)
                if any(count[u] * 0.9 <= free for u, hit in enumerate(hits) if not hit):
                    rounds = [(cells * 2, best[2])]
        return best[1]

    def fill(self, cells, rough, more=False, limit=math.inf):
        """Tìm cỡ chung lớn nhất (không quá limit) mà mọi khối vẫn vừa: [Place]. None nếu không còn chỗ."""
        area = float(np.abs(_cross(self.tris)).sum()) * 0.5
        grid = self.grid(rough, True)
        board = self.board(grid, False)
        if board is None:
            return None
        free = self.free(grid) * grid[0] ** 2
        if free <= 0:
            return None
        plans = self.orders(more)
        if self.count > 600 and not more:
            plans = plans[:3]
        long = float(self.span.max())                   # khung phải chứa được cạnh dài nhất; toàn miếng dẹp thành 1 điểm thì khỏi phóng
        limit = min(limit, float(self.size.max()) * 1.5 / long if long > 1e-6 else 1.0)
        scale = min(math.sqrt(free / max(area, 1e-12)) * 0.8, limit)
        scale, best = self._climb(scale, grid, plans[0], 1.18, 4, limit)[0], plans[0]
        if scale is None:
            return None
        for plan in plans[1:]:                          # kiểu khác chỉ đáng thử nếu xếp được to hơn
            while scale * 1.012 <= limit and self.attempt(scale * 1.012, grid, plan):
                scale, best = scale * 1.012, plan
        grid = self.grid(cells)
        scale, got = self._climb(scale, grid, best, 1.03, 3 if more else 2, limit)
        return got and self.result(got, grid[0], best[1], scale)

    def _climb(self, scale, grid, plan, step, rounds, limit):
        """(cỡ lớn nhất còn xếp vừa, cách xếp của cỡ đó), dò từ scale. (None, None) nếu cỡ nào cũng không vừa."""
        low = high = None
        best = self.attempt(scale, grid, plan)
        if best:
            low = scale
            while high is None:
                if low >= limit:
                    return low, best
                up = min(low * step, limit)
                got = self.attempt(up, grid, plan)
                if got:
                    low, best = up, got
                else:
                    high = up
        else:
            high = scale
            for _ in range(60):
                scale /= step
                best = self.attempt(scale, grid, plan)
                if best:
                    low = scale
                    break
                high = scale
            if low is None:
                return None, None
        for _ in range(rounds):
            mid = math.sqrt(low * high)
            got = self.attempt(mid, grid, plan)
            if got:
                low, best = mid, got
            else:
                high = mid
        return low, best


def _cross(t):
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
