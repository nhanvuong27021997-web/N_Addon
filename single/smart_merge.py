bl_info = {
    "name": "Smart Merge (M)",
    "author": "Custom",
    "version": (1, 1, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Edit Mode > M  (hoặc Mesh > Merge)",
    "description": "Thay menu Merge gốc: mọi kiểu merge vẫn gôm điểm nhưng không dính 2 khối kín vào nhau, "
                   "phím trong menu chỉnh được (C = At Center)",
    "category": "Mesh",
}

import json
import math
import os

import bmesh
import bpy
import rna_keymap_ui
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty
from mathutils import Vector
from mathutils.kdtree import KDTree


# =====================================================================
# NHẬN DIỆN KHỐI — TÌM CẶP CẠNH HỞ THUỘC CÙNG MỘT KHỐI
#
# Merge gốc chỉ nhìn đỉnh nên 2 khối kín chạm nhau cũng bị dính. Luật ở đây:
#   - đỉnh kín (không nằm trên cạnh hở nào) chỉ weld với đỉnh cùng khối
#   - đỉnh hở (viền tấm phẳng, viền lỗ, cạnh rời) weld với nhau như bình thường
# Cạnh hở = cạnh chỉ có 1 mặt. 2 cạnh hở trùng nhau được ghép thành đường nối, mỗi cạnh
# chỉ ghép với đúng 1 cạnh khác; khối rời từng mặt mà ghép hết được cũng tính là khối kín.
# Khi nhiều khối cùng chung 1 cạnh thì xác định mặt nào của khối nào bằng:
#   1. bằng chứng khối: 2 mặt đã cùng khối qua các cạnh khác
#   2. hình học: góc khối đặc (phía sau pháp tuyến) giữa 2 mặt nhỏ nhất
# =====================================================================

TWO_PI = math.pi * 2.0
FOLD_EPS = math.radians(0.5)        # 2 mặt gập chồng lên nhau → không bao giờ ghép
CONVEX_MAX = math.radians(181.0)    # góc khối đặc lồi / phẳng
EXACT_MATCH_LIMIT = 8               # nhóm lớn hơn thì ghép tham lam
OPEN_EDGE_LIMIT = 60000             # mesh có nhiều cạnh hở hơn: chỉ xét cạnh chạm vùng chọn cho nhanh
STITCH_DIST = 0.0001                # khoảng cách coi 2 cạnh hở là trùng nhau khi merge không theo khoảng cách


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, i):
        parent = self.parent
        while True:
            p = parent.get(i, i)
            if p == i:
                return i
            parent[i] = i = parent.get(p, p)

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[b] = a


class _OpenEdge:
    """Cạnh hở: a → b theo chiều của mặt, inward = hướng từ cạnh vào trong mặt."""
    __slots__ = ("face", "a", "b", "co_a", "co_b", "mid", "normal", "inward")

    def __init__(self, edge):
        loop = edge.link_loops[0]
        self.face = loop.face
        self.a = loop.vert
        self.b = loop.link_loop_next.vert
        self.co_a = self.a.co.copy()
        self.co_b = self.b.co.copy()
        self.mid = (self.co_a + self.co_b) * 0.5
        self.normal = self.face.normal.copy()
        self.inward = self.normal.cross(self.co_b - self.co_a).normalized()


def _collect_open_edges(bm, dist, keep_all):
    edges = [e for e in bm.edges if e.is_boundary]
    touching = [e for e in edges if e.verts[0].select or e.verts[1].select]
    if not touching:
        return []
    if len(edges) > OPEN_EDGE_LIMIT and not keep_all:
        edges = touching
    return [_OpenEdge(e) for e in edges if e.calc_length() > dist]


def _solid_angle(h1, h2, consistent):
    """Góc giữa 2 mặt đo qua phía trong khối (sau lưng pháp tuyến). None = 2 mặt chồng lên nhau."""
    if h1.normal.length_squared < 0.5 or h2.normal.length_squared < 0.5:
        return math.pi                  # mặt diện tích 0: không xét được góc
    ang = math.atan2(-h1.normal.dot(h2.inward), h1.inward.dot(h2.inward))
    if ang < 0.0:
        ang += TWO_PI
    if ang < FOLD_EPS or ang > TWO_PI - FOLD_EPS:
        return None
    return ang if consistent else min(ang, TWO_PI - ang)


def _find_coincident(edges, dist):
    """adj[i] = {j: (consistent, góc)} — các cạnh hở trùng nhau và được phép ghép.
    folds = các cặp trùng nhau mà 2 mặt áp lưng vào nhau (không được ghép)."""
    adj = [{} for _ in edges]
    folds = []
    if len(edges) < 2:
        return adj, folds
    limit = dist * 1.0001
    kd = KDTree(len(edges))
    for i, h in enumerate(edges):
        kd.insert(h.mid, i)
    kd.balance()
    for i, h1 in enumerate(edges):
        for _co, j, _d in kd.find_range(h1.mid, limit):
            if j <= i:
                continue
            h2 = edges[j]
            if h1.face == h2.face:
                continue
            opposite = max((h1.co_a - h2.co_b).length, (h1.co_b - h2.co_a).length)
            same = max((h1.co_a - h2.co_a).length, (h1.co_b - h2.co_b).length)
            if min(opposite, same) > limit:
                continue
            # 2 mặt kề nhau có pháp tuyến cùng phía thì chạy ngược chiều nhau trên cạnh chung
            consistent = opposite <= same
            ang = _solid_angle(h1, h2, consistent)
            if ang is None:
                if consistent:
                    folds.append((i, j))
                continue
            adj[i][j] = adj[j][i] = (consistent, ang)
    return adj, folds


def _components(adj):
    seen = [False] * len(adj)
    for start in range(len(adj)):
        if seen[start] or not adj[start]:
            continue
        seen[start] = True
        comp = [start]
        for i in comp:
            for j in adj[i]:
                if not seen[j]:
                    seen[j] = True
                    comp.append(j)
        yield comp


def _neighbor_faces(face):
    """Mặt kề cùng khối. Cạnh có từ 4 mặt là chỗ 2 khối đã lỡ dính nhau → không đi qua."""
    for loop in face.loops:
        other = loop.link_loop_radial_next
        if other.link_loop_radial_next == loop:
            if other != loop:
                yield other.face
        elif len(loop.edge.link_faces) < 4:
            yield from loop.edge.link_faces


class _Blocks:
    """Union-find các khối. Lúc đầu mỗi mảnh liền nhau là 1 khối, ghép cạnh thì gộp khối."""

    def __init__(self, bm, edges):
        bm.faces.index_update()
        self.island = island = [-1] * len(bm.faces)
        self.parent = []
        self.area = []
        self.vec = []       # tổng (diện tích * pháp tuyến): gần 0 = mặt bao quanh gần kín
        self.mom = []       # tổng diện tích * (xx, yy, zz, xy, xz, yz) của pháp tuyến
        self.members = []
        self.unresolved = []    # số cạnh hở còn mơ hồ (nhiều khối chung cạnh, chưa biết ghép với ai)
        self.of_edge = []
        for i, h in enumerate(edges):
            if island[h.face.index] < 0:
                self._flood(h.face, island)
            block = island[h.face.index]
            self.of_edge.append(block)
            self.members[block].append(i)

    def _flood(self, face, island):
        idx = len(self.parent)
        island[face.index] = idx
        area = 0.0
        vec = Vector()
        mom = [0.0] * 6
        stack = [face]
        while stack:
            f = stack.pop()
            a = f.calc_area()
            n = f.normal
            area += a
            vec += n * a
            x, y, z = n
            mom[0] += a * x * x
            mom[1] += a * y * y
            mom[2] += a * z * z
            mom[3] += a * x * y
            mom[4] += a * x * z
            mom[5] += a * y * z
            for g in _neighbor_faces(f):
                if island[g.index] < 0:
                    island[g.index] = idx
                    stack.append(g)
        self.parent.append(idx)
        self.area.append(area)
        self.vec.append(vec)
        self.mom.append(mom)
        self.members.append([])
        self.unresolved.append(0)

    def find(self, i):
        parent = self.parent
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def root(self, edge_index):
        return self.find(self.of_edge[edge_index])

    def of_face(self, face):
        """Khối chứa mặt này, None nếu khối không có cạnh hở nào (chưa được quét)."""
        block = self.island[face.index]
        return None if block < 0 else self.find(block)

    def union(self, r1, r2):
        if r1 == r2:
            return
        if len(self.members[r1]) < len(self.members[r2]):
            r1, r2 = r2, r1
        self.parent[r2] = r1
        self.area[r1] += self.area[r2]
        self.vec[r1] = self.vec[r1] + self.vec[r2]
        self.mom[r1] = [p + q for p, q in zip(self.mom[r1], self.mom[r2])]
        self.members[r1].extend(self.members[r2])
        self.members[r2] = []
        self.unresolved[r1] += self.unresolved[r2]

    def is_volume(self, r):
        """Khối hộp / vỏ bao quanh (không phải tấm phẳng hay góc tường)."""
        area = self.area[r]
        if area <= 0.0 or self.vec[r].length / area > 0.4:
            return False
        xx, yy, zz, xy, xz, yz = (m / area for m in self.mom[r])
        return xx * xx + yy * yy + zz * zz + 2.0 * (xy * xy + xz * xz + yz * yz) < 0.8


class _Solver:
    def __init__(self, bm, dist, join_open=False, keep_all=False):
        self.bm = bm
        self.dist = dist
        self.join_open = join_open
        self.edges = _collect_open_edges(bm, dist, keep_all)
        self.adj, self.folds = _find_coincident(self.edges, dist)
        self.free = [True] * len(self.edges)
        self.pairs = []             # (i, j, consistent)
        self.blocks = None
        self.ambiguous = set()
        self._solve()
        self._mark_open()

    # ---- tiện ích ----

    def _accept(self, i, j):
        self.free[i] = self.free[j] = False
        self.pairs.append((i, j, self.adj[i][j][0]))
        blocks = self.blocks
        if blocks:
            for k in (i, j):
                if k in self.ambiguous:
                    blocks.unresolved[blocks.root(k)] -= 1
            blocks.union(blocks.root(i), blocks.root(j))

    def _is_hinge(self, i, j):
        """2 khối riêng (đều có thể tích) mà chỉ chạm nhau dọc 1 đường thẳng → coi là chạm nhau, không phải đường nối."""
        blocks = self.blocks
        r1, r2 = blocks.root(i), blocks.root(j)
        if self.join_open or r1 == r2:
            return False
        return blocks.is_volume(r1) and blocks.is_volume(r2) and self._contact_is_line(i, r1, r2)

    def _is_premature(self, i, j):
        """Chưa đủ bằng chứng để nối: 2 khối mới chỉ chạm dọc 1 đường và còn cạnh mơ hồ chưa giải xong."""
        blocks = self.blocks
        r1, r2 = blocks.root(i), blocks.root(j)
        if r1 == r2 or not (blocks.unresolved[r1] or blocks.unresolved[r2]):
            return False
        return self._contact_is_line(i, r1, r2)

    def _contact_is_line(self, i, r1, r2):
        blocks = self.blocks
        if len(blocks.members[r1]) > len(blocks.members[r2]):
            r1, r2 = r2, r1
        origin = self.edges[i].co_a
        axis = (self.edges[i].co_b - origin).normalized()
        tol = self.dist * 2.0 + 1e-5 * (self.edges[i].co_b - origin).length
        for k in blocks.members[r1]:
            if not self.free[k]:
                continue
            if not any(self.free[m] and blocks.root(m) == r2 for m in self.adj[k]):
                continue
            for co in (self.edges[k].co_a, self.edges[k].co_b):
                if (co - origin).cross(axis).length > tol:
                    return False
        return True

    def _best_matching(self, items):
        """Cách ghép tốt nhất trong 1 nhóm cạnh trùng nhau.
        Chi phí so theo thứ tự: (số cạnh bỏ lại, số cặp ngược pháp tuyến, số cặp khác khối, tổng góc khối đặc)."""
        options = {}
        for i in items:
            opts = []
            for j in items:
                info = self.adj[i].get(j)
                if info is None or self._is_hinge(i, j):
                    continue
                consistent, ang = info
                cross = self.blocks.root(i) != self.blocks.root(j)
                opts.append(((0, int(not consistent), int(cross), ang), j))
            opts.sort()
            options[i] = opts

        if len(items) > EXACT_MATCH_LIMIT:
            used = set()
            pairs = []
            flat = sorted((cost, i, j) for i, opts in options.items() for cost, j in opts if i < j)
            for _cost, i, j in flat:
                if i not in used and j not in used:
                    used.update((i, j))
                    pairs.append((i, j))
            return pairs

        best_cost = (len(items) + 1, 0, 0, 0.0)
        best_pairs = []

        def search(rest, cost, pairs):
            nonlocal best_cost, best_pairs
            if cost >= best_cost:
                return
            if not rest:
                best_cost, best_pairs = cost, list(pairs)
                return
            i = rest[0]
            for add, j in options[i]:
                if j in rest:
                    pairs.append((i, j))
                    search([k for k in rest if k != i and k != j],
                           tuple(p + q for p, q in zip(cost, add)), pairs)
                    pairs.pop()
            search(rest[1:], (cost[0] + 1,) + cost[1:], pairs)

        search(list(items), (0, 0, 0, 0.0), [])
        return best_pairs

    def _free_items(self, group):
        return [i for i in group if self.free[i]]

    def _match_by_block(self, group):
        """Ghép các cạnh trong nhóm đã chắc chắn cùng khối (kể cả khi có mặt bị lật pháp tuyến)."""
        by_block = {}
        for i in self._free_items(group):
            by_block.setdefault(self.blocks.root(i), []).append(i)
        for items in by_block.values():
            if len(items) % 2:
                continue
            pairs = self._best_matching(items)
            if len(pairs) * 2 == len(items):
                for i, j in pairs:
                    self._accept(i, j)

    def _match_groups(self, groups, max_angle=None, strict=True):
        for group in groups:
            self._match_by_block(group)
            items = self._free_items(group)
            if len(items) < 2:
                continue
            pairs = self._best_matching(items)
            if strict:
                if len(pairs) * 2 != len(items) or not all(self.adj[i][j][0] for i, j in pairs):
                    continue
                if max_angle is not None and any(self.adj[i][j][1] > max_angle for i, j in pairs):
                    continue
            for i, j in pairs:
                self._accept(i, j)

    def _match_deferred(self, pairs, final=False):
        """Nối các cặp cạnh không có đối thủ. Trả về những cặp chưa nối được."""
        while pairs:
            rest = []
            for i, j in pairs:
                if (not final and self._is_premature(i, j)) or self._is_hinge(i, j):
                    rest.append((i, j))
                else:
                    self._accept(i, j)
            if len(rest) == len(pairs):
                break
            pairs = rest
        return pairs

    # ---- giải ----

    def _fix_inward_normals(self, comps):
        """Mesh quay pháp tuyến vào trong (phòng, hang...): phần lớn góc chắc chắn bị lõm → đo góc khối ở phía ngược lại."""
        total = 0.0
        for comp in comps:
            if len(comp) == 2:
                consistent, ang = self.adj[comp[0]][comp[1]]
                if consistent:
                    total += (ang - math.pi) * (self.edges[comp[0]].co_a - self.edges[comp[0]].co_b).length
        if total > 1e-6:
            for links in self.adj:
                for j, (consistent, ang) in links.items():
                    if consistent:
                        links[j] = (consistent, TWO_PI - ang)

    def _solve(self):
        certain, concave, flipped, groups = [], [], [], []
        comps = list(_components(self.adj))
        for comp in comps:
            if len(comp) > 2:
                groups.append(comp)
                continue
            i, j = comp
            consistent, ang = self.adj[i][j]
            if not consistent:
                flipped.append((i, j))
            elif ang > CONVEX_MAX:
                concave.append((i, j))
            else:
                certain.append((i, j))

        if groups:
            self._fix_inward_normals(comps)
        if concave or flipped or groups:
            self.blocks = _Blocks(self.bm, self.edges)
            self.ambiguous = {i for group in groups for i in group}
            for i in self.ambiguous:
                self.blocks.unresolved[self.blocks.root(i)] += 1
        for i, j in certain:
            self._accept(i, j)
        if not self.blocks:
            return
        # Chắc chắn trước, mơ hồ sau: mỗi bước gộp khối lại làm bằng chứng cho bước kế
        deferred = self._match_deferred(concave + flipped)
        for max_angle in (CONVEX_MAX, None):
            self._match_groups(groups, max_angle)
            deferred = self._match_deferred(deferred)
        self._match_groups(groups, strict=False)
        self._match_deferred(deferred, final=True)

    # ---- kết quả ----

    def seams(self):
        """Các đường nối: 2 cặp đầu mút cần weld của mỗi cặp cạnh."""
        for i, j, consistent in self.pairs:
            h1, h2 = self.edges[i], self.edges[j]
            yield ((h1.a, h2.b), (h1.b, h2.a)) if consistent else ((h1.a, h2.a), (h1.b, h2.b))

    def _mark_open(self):
        self._stitched = _UnionFind()
        for ends in self.seams():
            for p, q in ends:
                self._stitched.union(p.index, q.index)
        self._open = {self._stitched.find(v.index)
                      for h, free in zip(self.edges, self.free) if free for v in (h.a, h.b)}

    def is_open(self, v):
        """Đỉnh còn nằm trên cạnh hở sau khi đã ghép hết các đường nối."""
        return self._stitched.find(v.index) in self._open

    def get_blocks(self):
        if self.blocks is None:
            self.blocks = _Blocks(self.bm, self.edges)
            for i, j, _consistent in self.pairs:
                self.blocks.union(self.blocks.root(i), self.blocks.root(j))
        return self.blocks

    def may_touch(self, v1, v2):
        """2 đỉnh hở trùng nhau nhưng không nằm trên đường nối nào: có được weld không."""
        if self.join_open or not v1.link_faces or not v2.link_faces:
            return True
        blocks = self.get_blocks()
        if isinstance(self.folds, list):
            self.folds = {frozenset((blocks.root(i), blocks.root(j))) for i, j in self.folds}
        r1, r2 = blocks.of_face(v1.link_faces[0]), blocks.of_face(v2.link_faces[0])
        if r1 is None or r2 is None or frozenset((r1, r2)) in self.folds:
            return False
        return r1 == r2 or not (blocks.is_volume(r1) and blocks.is_volume(r2))


# =====================================================================
# GOM NHÓM ĐỈNH
# =====================================================================

class _VertGroups(_UnionFind):
    """Nhóm đỉnh sẽ weld thành 1, có nhớ các mặt quanh nhóm."""

    def __init__(self):
        super().__init__()
        self.faces = {}

    def _faces(self, v):
        r = self.find(v.index)
        if r not in self.faces:
            self.parent.setdefault(r, r)
            self.faces[r] = {f.index for f in v.link_faces}
        return r, self.faces[r]

    def can_join(self, v1, v2):
        """Không gộp 2 đỉnh của cùng 1 mặt (mặt sẽ bị thắt lại)."""
        r1, faces1 = self._faces(v1)
        r2, faces2 = self._faces(v2)
        return r1 == r2 or faces1.isdisjoint(faces2)

    def join(self, v1, v2):
        r1, faces1 = self._faces(v1)
        r2, faces2 = self._faces(v2)
        if r1 != r2:
            self.parent[r2] = r1
            faces1 |= faces2
            del self.faces[r2]

    def groups(self):
        result = {}
        for i in list(self.parent):
            result.setdefault(self.find(i), []).append(i)
        return [sorted(g) for g in result.values() if len(g) > 1]


def _prepare(bm):
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    bm.faces.index_update()
    bm.normal_update()


def _join_short_edges(bm, vg, dist):
    """Cạnh ngắn hơn khoảng cách merge (2 đầu chắc chắn cùng khối) → gộp 2 đầu, giống By Distance."""
    for e in bm.edges:
        v1, v2 = e.verts
        if e.hide or not (v1.select and v2.select) or (v1.co - v2.co).length > dist:
            continue
        # đo từ đỉnh gốc của nhóm để chuỗi nhiều cạnh ngắn không co hết về 1 điểm
        a, b = bm.verts[vg.find(v1.index)], bm.verts[vg.find(v2.index)]
        if (a.co - b.co).length <= dist:
            vg.join(a, b)


def _join_open_verts(bm, vg, solver, dist, use_unselected, use_short):
    """Đỉnh hở và điểm / cạnh rời trùng nhau ngoài các đường nối (2 tấm chung 1 điểm, chữ T...): gộp như By Distance."""
    usable = [v for v in bm.verts if not v.hide and (v.select or use_unselected)]
    opened = [v for v in usable if not v.link_faces or solver.is_open(v)]
    if not opened:
        return
    kd = KDTree(len(opened))
    for i, v in enumerate(opened):
        kd.insert(v.co, i)
    kd.balance()
    claimed = set()
    for i, v in enumerate(opened):
        if i in claimed:
            continue
        for _co, j, _d in kd.find_range(v.co, dist):
            w = opened[j]
            if j == i or j in claimed or not (v.select or w.select) or vg.find(v.index) == vg.find(w.index):
                continue
            if not use_short and any(e.other_vert(v) == w for e in v.link_edges):
                continue
            if vg.can_join(v, w) and solver.may_touch(v, w):
                claimed.update((i, j))
                vg.join(v, w)

    # điểm rời trùng với đỉnh của khối kín → nhập vào khối
    points = [v for i, v in enumerate(opened) if i not in claimed and not v.link_edges]
    solid = [v for v in usable if v.link_faces] if points else []
    if not solid:
        return
    kd = KDTree(len(solid))
    for i, v in enumerate(solid):
        kd.insert(v.co, i)
    kd.balance()
    for v in points:
        _co, i, d = kd.find(v.co)
        if i is not None and d <= dist and (v.select or solid[i].select):
            vg.join(solid[i], v)


def find_weld_groups(bm, dist, use_unselected=False, join_open=False, use_short=True):
    """By Distance: các nhóm index đỉnh cần gộp."""
    _prepare(bm)
    vg = _VertGroups()
    if use_short:
        _join_short_edges(bm, vg, dist)
    solver = _Solver(bm, dist, join_open, keep_all=use_unselected)
    for ends in solver.seams():
        for p, q in ends:
            selected = (p.select or q.select) if use_unselected else (p.select and q.select)
            if selected and not p.hide and not q.hide and vg.can_join(p, q):
                vg.join(p, q)
    _join_open_verts(bm, vg, solver, dist, use_unselected, use_short)
    return vg.groups()


def _connected_blocks(verts):
    """Đỉnh nào cùng khối với đỉnh nào: loang mặt từ mọi đỉnh cùng lúc, dừng ngay khi đã đủ biết
    (khối nhỏ quét xong, hoặc các đỉnh gặp nhau) nên không phải quét hết mesh lớn."""
    uf = _UnionFind()
    owner = {}
    active = {}
    for k, v in enumerate(verts):
        mine = active[k] = []
        for f in v.link_faces:
            if f in owner:
                uf.union(owner[f], k)
            else:
                owner[f] = k
                mine.append(f)
    while True:
        merged = {}
        for k, faces in active.items():
            if faces:
                merged.setdefault(uf.find(k), []).extend(faces)
        if len(merged) < 2:
            return uf
        active = {}
        for k, faces in merged.items():
            mine = active[k] = []
            for f in faces:
                for g in _neighbor_faces(f):
                    if g in owner:
                        uf.union(owner[g], k)
                    else:
                        owner[g] = k
                        mine.append(g)


def find_merge_groups(bm, verts):
    """At Center / Cursor / First / Last: chia các đỉnh đang chọn thành nhóm được phép weld với nhau."""
    solid = [k for k, v in enumerate(verts) if v.link_faces]
    loose = [k for k, v in enumerate(verts) if not v.link_faces]
    uf = _connected_blocks(verts)
    if len({uf.find(k) for k in solid}) > 1:
        opened = [k for k in solid if any(e.is_boundary for e in verts[k].link_edges)]
        if len(opened) > 1:
            _prepare(bm)
            solver = _Solver(bm, STITCH_DIST)
            blocks = solver.get_blocks()
            first = {}
            for k in solid:
                for f in verts[k].link_faces:
                    block = blocks.of_face(f)
                    if block is not None:
                        uf.union(first.setdefault(block, k), k)
            opened = [k for k in opened if solver.is_open(verts[k])]
    else:
        opened = solid
    # điểm / cạnh rời không phải khối: đi theo nhóm đỉnh hở, không có thì theo khối đầu tiên
    together = opened + (solid[:1] if not opened else []) + loose
    for k in together[1:]:
        uf.union(together[0], k)
    groups = {}
    for k, v in enumerate(verts):
        groups.setdefault(uf.find(k), []).append(v)
    return list(groups.values())


# =====================================================================
# WELD THEO KHOẢNG CÁCH
# Gộp bằng chính mesh.remove_doubles của Blender để giữ custom normal, UV, shape key... như bản gốc.
# Mỗi lượt chỉ chọn những nhóm nằm xa nhau, nên 2 khối trùng vị trí không bao giờ dính.
# =====================================================================

SEL_LAYER = "_smart_merge_sel"


def _split_passes(bm, groups, radius):
    """Tô màu nhóm: 2 nhóm gần nhau phải nằm ở 2 lượt khác nhau. Mỗi nhóm đại diện bằng đỉnh đầu,
    các đỉnh còn lại cách đỉnh đầu <= radius nên dò 3 * radius là chắc chắn đủ."""
    kd = KDTree(len(groups))
    for gi, group in enumerate(groups):
        kd.insert(bm.verts[group[0]].co, gi)
    kd.balance()
    color = [-1] * len(groups)
    for gi, group in enumerate(groups):
        taken = {color[k] for _co, k, _d in kd.find_range(bm.verts[group[0]].co, radius * 3.0)}
        c = 0
        while c in taken:
            c += 1
        color[gi] = c
    return color


class _MeshJob:
    """1 mesh đang Edit: nhớ vùng chọn trước khi weld và trả lại sau khi weld."""

    def __init__(self, me, bm, groups):
        self.me = me
        self.bm = bm
        self.group_index = groups
        # mọi cặp đỉnh trong nhóm cách nhau không quá 2 lần khoảng cách xa nhất tới đỉnh đầu
        self.diameter = 0.0
        for group in groups:
            co = bm.verts[group[0]].co
            for i in group[1:]:
                self.diameter = max(self.diameter, 2.0 * (bm.verts[i].co - co).length)
        self.passes = []

    def store_selection(self):
        bm = self.bm
        bm.edges.index_update()
        history = [(type(el), el.index) for el in bm.select_history]
        # tạo layer làm hỏng tham chiếu BMVert cũ → mọi thứ phía trên đều giữ bằng index
        for seq in (bm.verts, bm.edges, bm.faces):
            layer = seq.layers.int.new(SEL_LAYER)
            for el in seq:
                el[layer] = int(el.select)
            seq.ensure_lookup_table()
        seqs = {bmesh.types.BMVert: bm.verts, bmesh.types.BMEdge: bm.edges, bmesh.types.BMFace: bm.faces}
        self.history = [seqs[kind][i] for kind, i in history]
        layer = bm.verts.layers.int[SEL_LAYER]
        self.groups = [[bm.verts[i] for i in g] for g in self.group_index]
        for group in self.groups:
            if any(v[layer] for v in group):
                for v in group:
                    v[layer] = 1

    def plan(self, radius):
        color = _split_passes(self.bm, self.group_index, radius)
        self.passes = [[] for _ in range(max(color) + 1)]
        for c, group in zip(color, self.groups):
            self.passes[c].append(group)

    def select_pass(self, number):
        if number < len(self.passes):
            for group in self.passes[number]:
                for v in group:
                    if v.is_valid:
                        v.select = True

    def restore_selection(self):
        bm = self.bm
        mode = bm.select_mode
        if 'VERT' in mode:
            seqs = (bm.verts, bm.edges, bm.faces)
        elif 'EDGE' in mode:
            seqs = (bm.edges, bm.faces)
        else:
            seqs = (bm.faces,)
        for seq in seqs:
            layer = seq.layers.int.get(SEL_LAYER)
            if layer:
                for el in seq:
                    if el[layer] and not el.hide:
                        el.select = True
        bm.select_flush_mode()
        bm.select_history.clear()
        for el in self.history:
            if el.is_valid and el.select:
                bm.select_history.add(el)
        for seq in (bm.verts, bm.edges, bm.faces):
            layer = seq.layers.int.get(SEL_LAYER)
            if layer:
                seq.layers.int.remove(layer)
        bmesh.update_edit_mesh(self.me, loop_triangles=True, destructive=True)


def _has_centroid():
    return "use_centroid" in bpy.ops.mesh.remove_doubles.get_rna_type().properties      # Blender 5.x


def weld_jobs(jobs, **options):
    radius = max(max(job.diameter for job in jobs) * 1.01, 1e-6)
    started = []
    try:
        for job in jobs:
            started.append(job)
            job.store_selection()
            job.plan(radius)
        for number in range(max(len(job.passes) for job in jobs)):
            bpy.ops.mesh.select_all(action='DESELECT')
            for job in jobs:
                job.select_pass(number)
            bpy.ops.mesh.remove_doubles(threshold=radius, **options)
    finally:
        bpy.ops.mesh.select_all(action='DESELECT')
        for job in started:
            job.restore_selection()


# =====================================================================
# GÔM VỀ 1 ĐIỂM (At Center / Cursor / First / Last)
# Mỗi khối được gộp riêng bằng chính mesh.merge của Blender, tất cả cùng về 1 vị trí.
# =====================================================================

class _MergeJob:
    def __init__(self, context, obj, merge_type):
        self.obj = obj
        self.bm = bm = bmesh.from_edit_mesh(obj.data)
        self.verts = [v for v in bm.verts if v.select]
        self.anchor = None
        self.target = None
        self.groups = []
        if not self.verts:
            return
        if merge_type == 'CENTER':
            self.target = sum((v.co for v in self.verts), Vector()) / len(self.verts)
        elif merge_type == 'CURSOR':
            self.target = obj.matrix_world.inverted_safe() @ context.scene.cursor.location
        else:
            history = list(bm.select_history)
            anchor = history[0 if merge_type == 'FIRST' else -1] if history else None
            if not isinstance(anchor, bmesh.types.BMVert):
                return
            self.anchor = anchor
            self.target = anchor.co.copy()
        self.groups = find_merge_groups(bm, self.verts)

    def run(self, context, uvs):
        for group in self.groups:
            if len(group) < 2:
                continue
            bpy.ops.mesh.select_all(action='DESELECT')
            for v in group:
                v.select = True
            if self.anchor in group:
                self.bm.select_history.clear()
                self.bm.select_history.add(self.anchor)
                bpy.ops.mesh.merge(type='FIRST', uvs=uvs)
            else:
                context.scene.cursor.location = self.obj.matrix_world @ self.target
                bpy.ops.mesh.merge(type='CURSOR', uvs=uvs)

    def finish(self):
        """Đưa mọi đỉnh về đúng 1 vị trí, chọn lại. Trả về số đỉnh còn lại (= số khối giữ tách)."""
        left = [v for v in self.verts if v.is_valid]
        if self.target is not None:
            for v in left:
                v.co = self.target
            # khối bị chọn hết sẽ co thành điểm rời: chỉ giữ 1 điểm
            points = [v for v in left if not v.link_edges]
            if len(points) == len(left):
                points = points[1:]
            if points:
                drop = set(points)
                left = [v for v in left if v not in drop]
                bmesh.ops.delete(self.bm, geom=points, context='VERTS')
        for v in left:
            v.select = True
        self.bm.select_flush_mode()
        bmesh.update_edit_mesh(self.obj.data, loop_triangles=True, destructive=True)
        return len(left) if self.target is not None else 0


def merge_jobs(context, jobs, uvs):
    cursor = context.scene.cursor
    saved = cursor.location.copy()
    try:
        for job in jobs:
            job.run(context, uvs)
    finally:
        cursor.location = saved
        bpy.ops.mesh.select_all(action='DESELECT')
        kept = [job.finish() for job in jobs]
    return max(kept)


# =====================================================================
# OPERATOR
# =====================================================================

KEEP_BLOCKS = dict(
    name="Giữ khối tách rời",
    description="Bật: khối kín không bao giờ bị dính vào khối khác. Tắt: merge y như Blender gốc",
    default=True, options={'SKIP_SAVE'})


def _edit_meshes(context):
    return [obj for obj in context.objects_in_mode_unique_data if obj.type == 'MESH']


def _count_verts(context):
    return sum(len(bmesh.from_edit_mesh(obj.data).verts) for obj in _edit_meshes(context))


class MESH_OT_smart_merge(bpy.types.Operator):
    bl_idname = "mesh.smart_merge"
    bl_label = "Merge"
    bl_description = "Gôm các đỉnh đang chọn về 1 điểm. Khối kín vẫn tách rời, không bị weld vào khối khác"
    bl_options = {'REGISTER', 'UNDO'}

    type: EnumProperty(name="Type", items=(
        ('CENTER', "At Center", "Gôm về giữa vùng chọn"),
        ('CURSOR', "At Cursor", "Gôm về 3D Cursor"),
        ('COLLAPSE', "Collapse", "Mỗi cụm cạnh đang chọn co về 1 điểm riêng"),
        ('FIRST', "At First", "Gôm về đỉnh chọn đầu tiên"),
        ('LAST', "At Last", "Gôm về đỉnh chọn cuối cùng"),
    ), default='CENTER')
    uvs: BoolProperty(name="UVs", description="Gộp cả UV", default=False)
    keep_blocks: BoolProperty(**KEEP_BLOCKS)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def execute(self, context):
        before = _count_verts(context)
        jobs = []
        # Collapse gốc chỉ gộp các đỉnh nối nhau bằng cạnh nên vốn không dính 2 khối
        if self.keep_blocks and self.type != 'COLLAPSE':
            jobs = [_MergeJob(context, obj, self.type) for obj in _edit_meshes(context)]
        kept = 1
        if any(len(job.groups) > 1 for job in jobs):
            kept = merge_jobs(context, jobs, self.uvs)
        else:
            try:
                bpy.ops.mesh.merge(type=self.type, uvs=self.uvs)
            except (RuntimeError, TypeError):
                self.report({'WARNING'}, "Không merge được kiểu này với vùng chọn hiện tại")
                return {'CANCELLED'}
        msg = f"Đã gộp {before - _count_verts(context)} đỉnh"
        if kept > 1:
            msg += f", giữ {kept} khối tách rời tại điểm gôm"
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class MESH_OT_smart_merge_by_distance(bpy.types.Operator):
    bl_idname = "mesh.smart_merge_by_distance"
    bl_label = "Merge by Distance"
    bl_description = ("Merge các đỉnh gần nhau, tự nhận diện mặt hở nào thuộc khối nào để weld đúng khối đó. "
                      "Khối kín không bị dính vào khối khác")
    bl_options = {'REGISTER', 'UNDO'}

    threshold: FloatProperty(
        name="Merge Distance", description="Khoảng cách tối đa để coi là trùng nhau",
        subtype='DISTANCE', default=0.0001, min=1e-6, max=50.0, soft_min=1e-5, soft_max=10.0, precision=5)
    use_centroid: BoolProperty(
        name="Centroid", description="Đặt đỉnh gộp vào giữa nhóm đỉnh trùng", default=True)
    use_unselected: BoolProperty(
        name="Unselected", description="Weld phần đang chọn vào cả phần không chọn", default=False)
    use_sharp_edge_from_normals: BoolProperty(
        name="Sharp Edges", description="Tạo cạnh sharp từ custom normal (nếu có)", default=False)
    keep_blocks: BoolProperty(**KEEP_BLOCKS)
    join_open: BoolProperty(
        name="Nối cả khối hở chạm nhau",
        description="2 khối hở (hộp mở nắp...) chỉ chạm nhau ở điểm / cạnh cũng được nối lại", default=False)
    use_short: BoolProperty(
        name="Gộp cạnh quá ngắn", description="Cạnh ngắn hơn khoảng cách merge bị gộp lại, giống Blender gốc",
        default=True)

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH'

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.prop(self, "threshold")
        if _has_centroid():
            layout.prop(self, "use_centroid")
        layout.prop(self, "use_unselected")
        layout.prop(self, "use_sharp_edge_from_normals")
        layout.prop(self, "keep_blocks")
        col = layout.column()
        col.active = self.keep_blocks
        col.prop(self, "join_open")
        col.prop(self, "use_short")

    def execute(self, context):
        before = _count_verts(context)
        options = {"use_sharp_edge_from_normals": self.use_sharp_edge_from_normals}
        if _has_centroid():
            options["use_centroid"] = self.use_centroid
        if self.keep_blocks:
            jobs = []
            for obj in _edit_meshes(context):
                bm = bmesh.from_edit_mesh(obj.data)
                groups = find_weld_groups(bm, self.threshold, self.use_unselected, self.join_open, self.use_short)
                if groups:
                    jobs.append(_MeshJob(obj.data, bm, groups))
            if jobs:
                weld_jobs(jobs, **options)
        else:
            bpy.ops.mesh.remove_doubles(threshold=self.threshold, use_unselected=self.use_unselected, **options)
        removed = before - _count_verts(context)
        self.report({'INFO'}, f"Đã gộp {removed} đỉnh" if removed or not self.keep_blocks
                    else "Không có đỉnh hở trùng nhau — khối kín được giữ nguyên")
        return {'FINISHED'}


# =====================================================================
# PHÍM TRONG MENU (chỉnh được, lưu JSON để chạy được cả khi nằm trong bộ N_Addons)
# =====================================================================

# (mục, phím mặc định, nhãn trong Preferences)
MENU_ITEMS = (
    ("CENTER", 'C', "At Center"),
    ("CURSOR", 'U', "At Cursor"),
    ("COLLAPSE", 'O', "Collapse"),
    ("FIRST", 'F', "At First"),
    ("LAST", 'L', "At Last"),
    ("DISTANCE", 'B', "By Distance"),
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LETTER_ITEMS = [(c, c, "", i) for i, c in enumerate(LETTERS)]

_keys = {}


def _settings_path():
    return os.environ.get("SMART_MERGE_SETTINGS") or os.path.join(
        bpy.utils.user_resource('CONFIG'), "smart_merge_keys.json")


def load_keys():
    _keys.clear()
    _keys.update({item: key for item, key, _label in MENU_ITEMS})
    try:
        with open(_settings_path(), encoding="utf-8") as f:
            data = json.load(f)
        for item in _keys:
            key = data.get(item)
            if isinstance(key, str) and len(key) == 1 and key in LETTERS:
                _keys[item] = key
    except (OSError, ValueError, AttributeError):
        pass


def save_keys():
    try:
        path = _settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_keys, f, indent=1)
    except OSError as ex:
        print("Smart Merge: không lưu được phím:", ex)


def _key_property(item, label):
    def get(self):
        return LETTERS.index(_keys.get(item, 'A'))

    def set_(self, value):
        _keys[item] = LETTERS[value]
        save_keys()

    return EnumProperty(
        name=label, description=f"Phím bấm trong menu M để chạy {label}", items=LETTER_ITEMS, get=get, set=set_)


class SMARTMERGE_PG_keys(bpy.types.PropertyGroup):
    # tên thuộc tính = tên mục trong MENU_ITEMS viết thường
    center: _key_property("CENTER", "At Center")
    cursor: _key_property("CURSOR", "At Cursor")
    collapse: _key_property("COLLAPSE", "Collapse")
    first: _key_property("FIRST", "At First")
    last: _key_property("LAST", "At Last")
    distance: _key_property("DISTANCE", "By Distance")


class SMARTMERGE_OT_reset_keys(bpy.types.Operator):
    """Trả các phím trong menu M về mặc định"""
    bl_idname = "wm.smart_merge_reset_keys"
    bl_label = "Phím mặc định"

    def execute(self, context):
        _keys.update({item: key for item, key, _label in MENU_ITEMS})
        save_keys()
        return {'FINISHED'}


# =====================================================================
# MENU MERGE
# Vẽ lại bằng chính hàm draw gốc của Blender, chỉ chen vào 2 mục mesh.merge / mesh.remove_doubles.
# (đổi sang operator giữ khối). Nhờ vậy asset "Mesh/Merge" và mục do addon khác thêm vào menu vẫn còn nguyên.
# =====================================================================

_original_draw = None


def _label(item, name):
    # Blender gán phím tắt menu theo chữ cái đầu của nhãn → đặt phím lên đầu là cách chỉ định phím
    return f"{_keys.get(item, '?')}   {bpy.app.translations.pgettext_iface(name)}"


def _first_last_available(context):
    """Giống Blender: At First / At Last chỉ có ở chế độ Vertex khi có thứ tự chọn đỉnh."""
    obj = context.edit_object
    if obj is None or obj.type != 'MESH':
        return False, False
    bm = bmesh.from_edit_mesh(obj.data)
    history = list(bm.select_history)
    if 'VERT' not in bm.select_mode or not history:
        return False, False
    return isinstance(history[0], bmesh.types.BMVert), isinstance(history[-1], bmesh.types.BMVert)


def _draw_merge_types(layout, context):
    first, last = _first_last_available(context)
    for enum in bpy.ops.mesh.merge.get_rna_type().properties["type"].enum_items:
        item = enum.identifier
        if (item == 'FIRST' and not first) or (item == 'LAST' and not last):
            continue
        if item in _keys:
            layout.operator(MESH_OT_smart_merge.bl_idname, text=_label(item, enum.name), translate=False).type = item
        else:                                       # kiểu merge mới của Blender sau này
            layout.operator("mesh.merge", text=enum.name).type = item


def _draw_by_distance(layout):
    return layout.operator(
        MESH_OT_smart_merge_by_distance.bl_idname, text=_label("DISTANCE", "By Distance"), translate=False)


class _MergeLayout:
    """Đứng giữa hàm draw gốc và layout thật."""

    def __init__(self, layout, context):
        object.__setattr__(self, "_layout", layout)
        object.__setattr__(self, "_context", context)

    def __getattr__(self, name):
        return getattr(self._layout, name)

    def __setattr__(self, name, value):
        setattr(self._layout, name, value)

    def operator_enum(self, operator, prop, **kwargs):
        if operator == "mesh.merge" and prop == "type":
            return _draw_merge_types(self._layout, self._context)
        return self._layout.operator_enum(operator, prop, **kwargs)

    def operator(self, operator, **kwargs):
        if operator == "mesh.remove_doubles":
            return _draw_by_distance(self._layout)
        return self._layout.operator(operator, **kwargs)


class _MenuProxy:
    def __init__(self, menu, layout):
        self._menu = menu
        self.layout = layout

    def __getattr__(self, name):
        return getattr(self._menu, name)


def _draw_merge_menu(self, context):
    _original_draw(_MenuProxy(self, _MergeLayout(self.layout, context)), context)


def _swap_draw(old, new):
    """Đổi đúng hàm draw gốc, kể cả khi menu đã có mục do addon khác append / prepend."""
    menu = bpy.types.VIEW3D_MT_edit_mesh_merge
    funcs = getattr(menu.draw, "_draw_funcs", None)
    if funcs is None:
        if old(menu.draw):
            found, menu.draw = menu.draw, new
            return found
    else:
        for i, func in enumerate(funcs):
            if old(func):
                funcs[i] = new
                return func
    return None


def _install_menu():
    global _original_draw
    _original_draw = _swap_draw(
        lambda f: getattr(f, "__qualname__", "") == "VIEW3D_MT_edit_mesh_merge.draw", _draw_merge_menu)
    if _original_draw is None:
        # Blender đổi cấu trúc menu: vẫn thêm được các mục giữ khối vào cuối
        bpy.types.VIEW3D_MT_edit_mesh_merge.append(_draw_extra_items)


def _uninstall_menu():
    global _original_draw
    if _original_draw is None:
        bpy.types.VIEW3D_MT_edit_mesh_merge.remove(_draw_extra_items)
    else:
        _swap_draw(lambda f: f is _draw_merge_menu, _original_draw)
        _original_draw = None


def _draw_extra_items(self, context):
    self.layout.separator()
    _draw_merge_types(self.layout, context)
    _draw_by_distance(self.layout)


# =====================================================================
# PREFERENCES & KEYMAP
# =====================================================================

addon_keymaps = []


def _is_direct_center(kmi):
    return kmi.idname == MESH_OT_smart_merge.bl_idname and kmi.properties.type == 'CENTER'


def draw_smart_merge_ui(layout, context):
    """Bảng chỉnh phím, dùng chung cho Preferences riêng và bộ N_Addons."""
    settings = context.window_manager.smart_merge_keys
    box = layout.box()
    row = box.row()
    row.label(text="Phím trong menu Merge (bấm M rồi bấm phím này):", icon='KEYINGSET')
    row.operator(SMARTMERGE_OT_reset_keys.bl_idname, text="", icon='LOOP_BACK')
    grid = box.grid_flow(row_major=True, columns=2, even_columns=True, align=False)
    used = list(_keys.values())
    for item, _key, label in MENU_ITEMS:
        row = grid.row(align=True)
        row.alert = used.count(_keys[item]) > 1
        split = row.split(factor=0.7, align=True)
        split.label(text=label)
        split.prop(settings, item.lower(), text="")
    if len(set(used)) != len(used):
        box.label(text="Có phím bị trùng (ô đỏ): mục nằm dưới sẽ bị Blender đổi sang phím khác", icon='ERROR')

    kc = context.window_manager.keyconfigs.user
    km = kc.keymaps.get('Mesh') if kc else None
    for kmi in (km.keymap_items if km else ()):
        if _is_direct_center(kmi):
            box = layout.box()
            box.label(text="Merge At Center bấm thẳng, không qua menu (bật lên sẽ đè Circle Select nếu để phím C):")
            col = box.column()
            col.context_pointer_set("keymap", km)
            rna_keymap_ui.draw_kmi([], kc, km, kmi, col, 0)
            break


class SMARTMERGE_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    def draw(self, context):
        draw_smart_merge_ui(self.layout, context)


classes = (
    MESH_OT_smart_merge,
    MESH_OT_smart_merge_by_distance,
    SMARTMERGE_PG_keys,
    SMARTMERGE_OT_reset_keys,
    SMARTMERGE_AddonPreferences,
)


def register():
    load_keys()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.smart_merge_keys = PointerProperty(type=SMARTMERGE_PG_keys)
    _install_menu()

    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name='Mesh', space_type='EMPTY')
        kmi = km.keymap_items.new(MESH_OT_smart_merge.bl_idname, type='C', value='PRESS')
        kmi.properties.type = 'CENTER'
        kmi.active = False
        addon_keymaps.append((km, kmi))


def unregister():
    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()

    _uninstall_menu()
    del bpy.types.WindowManager.smart_merge_keys
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
