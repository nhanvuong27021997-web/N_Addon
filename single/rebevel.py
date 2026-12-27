bl_info = {
    "name": "Interactive ReBevel (Unbevel & Re-Bevel)",
    "author": "Gemini",
    "version": (2, 1, 2),
    "blender": (3, 6, 0),
    "location": "View3D > Edit Mode > Alt + B / Edge Menu",
    "description": "ReBevel dải bevel có sẵn: đổi độ rộng từng đường cắt (rail), bevel biến thiên, "
                   "đổi số cạnh, unbevel về góc sắc, bo lại các cung đỉnh trên mặt phẳng. Giữ UV.",
    "category": "Mesh",
}

import math
import bpy
import bmesh
import blf
from mathutils import Vector, geometry
from bpy.props import IntProperty, FloatProperty, BoolProperty
from bpy_extras import view3d_utils

ADDON_KEYMAPS = []

# Ngưỡng góc
EPS_ANG = math.radians(1.0)            # nhỏ hơn -> coi như phẳng
EPS_BEND = math.radians(0.25)          # góc bẻ nhỏ nhất còn tính là mặt cắt bevel (bevel rất mịn)
SHARP_ANG = math.radians(88.0)         # lớn hơn -> góc sắc, không phải bevel
PERP_COS = 0.70                        # |cos| < 0.70 -> 2 cạnh coi như vuông góc (> ~45°)
LONG_PARALLEL_ANG = math.radians(30.0) # các cạnh dọc giữa 2 rail liền kề phải gần song song
FAN_TIP_ANG = math.radians(45.0)       # góc nhọn lớn nhất của 1 tam giác quạt (lưới tam giác đều là 60°)
MAX_TURN = math.radians(175.0)         # mặt cắt bẻ nhiều hơn thì 2 mặt ngoài song song, không có góc sắc
MAX_TWIST = math.radians(35.0)         # tổng góc bẻ lệch khỏi góc giữa 2 mặt ngoài quá mức -> nối nhầm
EXTEND_RATIO = 1.7                     # cạnh kế dài hơn hẳn -> đã ra mặt phẳng, ngừng mở rộng
CONNECTOR_RATIO = 3.0                  # cạnh dài gấp 3 cả 2 bên -> mặt phẳng nối giữa 2 bevel


# =====================================================================
# HÀM HỖ TRỢ TOPOLOGY
# =====================================================================

def other_vert(e, v):
    return e.verts[1] if e.verts[0] == v else e.verts[0]


def edge_between(a, b):
    for e in a.link_edges:
        if e.verts[0] == b or e.verts[1] == b:
            return e
    return None


def loop_of(face, v):
    for l in face.loops:
        if l.vert == v:
            return l
    return None


def edge_dihedral(e):
    fs = e.link_faces
    if len(fs) != 2:
        return 0.0
    n0 = fs[0].normal
    n1 = fs[1].normal
    if n0.length_squared < 1e-20 or n1.length_squared < 1e-20:
        return 0.0
    return n0.angle(n1, 0.0)


def is_bevel_angle(a):
    return EPS_ANG < a < SHARP_ANG


def edge_dir(e):
    d = e.verts[1].co - e.verts[0].co
    if d.length_squared < 1e-24:
        return None
    return d.normalized()


def is_perpendicular(e1, e2):
    d1 = edge_dir(e1)
    d2 = edge_dir(e2)
    if d1 is None or d2 is None:
        return False
    return abs(d1.dot(d2)) < PERP_COS


def side_edges(v, e):
    """Các cạnh tại v nằm chung mặt với cạnh e (không tính e)."""
    res = []
    for f in e.link_faces:
        l = loop_of(f, v)
        if l is None:
            continue
        for ce in (l.edge, l.link_loop_prev.edge):
            if ce != e and ce not in res:
                res.append(ce)
    return res


_CACHE = None       # đang phân tích 1 lưới (không đổi) -> nhớ kết quả các hàm hỏi đi hỏi lại cùng 1 chỗ


def cached(fn):
    """Nhớ kết quả hàm f(đỉnh, cạnh) trong lúc phân tích; ngoài lúc đó thì tính bình thường."""
    name = fn.__name__

    def call(v, e):
        if _CACHE is None:
            return fn(v, e)
        key = (name, v.index, e.index)
        if key not in _CACHE:
            _CACHE[key] = fn(v, e)
        return _CACHE[key]
    call.__doc__ = fn.__doc__
    return call


def face_across(e, inside):
    """Mặt bên kia cạnh e (không nằm trong tập inside). None = viền hở / nhiều hơn 2 mặt."""
    fs = e.link_faces
    if len(fs) != 2:
        return None
    if fs[0] in inside:
        return None if fs[1] in inside else fs[1]
    return fs[0]


@cached
def strip_fan(v, e):
    """Quạt tam giác ở đỉnh v của đường cắt chứa cạnh e: dải bevel bên cạnh nhiều cạnh hơn nên các đường dọc
    của nó dồn về v. Các tam giác đó vẫn thuộc dải bevel, không phải mặt phẳng ngoài.
    Trả về (tam giác quạt, [(cạnh viền dải, góc bẻ từ mặt kề e ra mặt ngoài, bên này có quạt?)], cạnh nằm ngoài dải)
    hoặc None."""
    if len(v.link_edges) < 4:
        return None
    strip = set(e.link_faces)
    fans = []
    rims = []
    for f0 in e.link_faces:
        l = loop_of(f0, v)
        s = l.link_loop_prev.edge if l.edge == e else l.edge
        x = other_vert(s, v)
        last = f0
        nf = face_across(s, strip)
        ref = 0.0
        if nf is not None and len(nf.verts) == 3:
            # ref: cạnh cắt ngang của dải bên cạnh, để biết tam giác kế còn cùng cỡ hay đã ra mặt phẳng lớn
            lv = s.calc_length()
            if len(f0.verts) == 3:
                ref = e.calc_length()
                if ref > min(lv, edge_between(x, other_vert(e, v)).calc_length()):
                    ref = 0.0           # e là đường dọc, không phải đường cắt ngang
            else:
                lx = loop_of(f0, x)
                ref = (lx.edge if lx.edge != s else lx.link_loop_prev.edge).calc_length()
        while ref > 0.0 and nf is not None and len(nf.verts) == 3:
            l = loop_of(nf, v)
            s2 = l.link_loop_prev.edge if l.edge == s else l.edge
            y = other_vert(s2, v)
            ln = (y.co - x.co).length
            lv2 = s2.calc_length()
            if ln >= min(lv, lv2):
                break
            tip = (x.co - v.co).angle(y.co - v.co, math.pi)
            if tip > FAN_TIP_ANG or (tip > LONG_PARALLEL_ANG and ln > CONNECTOR_RATIO * ref):
                break
            ang = edge_dihedral(s)
            if ang >= SHARP_ANG or not is_profile_turn(edge_dihedral(s2)):
                break
            if ang <= EPS_BEND and len(last.verts) != 3:
                break               # phẳng chỉ được khi đây là đường chéo của 1 ô đã tách thành 2 tam giác
            strip.add(nf)
            fans.append(nf)
            s, x, lv, ref, last = s2, y, lv2, max(ref, ln), nf
            nf = face_across(s, strip)
        rims.append((s, f0, last, nf))
    if not fans or all(f in strip for f in v.link_faces):
        return None                 # không có quạt, hoặc v là đỉnh nón / cực cầu
    out = []
    for s, f0, last, nf in rims:
        ang = 0.0
        if nf is not None and f0.normal.length_squared > 1e-20 and nf.normal.length_squared > 1e-20:
            ang = f0.normal.angle(nf.normal, 0.0)
        out.append((s, ang, last is not f0))
    rest = [c for c in v.link_edges if not any(f in strip for f in c.link_faces)]
    return fans, out, rest


def rail_sides(v, e):
    """Quanh đỉnh v của đường cắt chứa e: (viền dải 2 bên, các cạnh còn lại đi ra ngoài dải, quạt).
    quạt = [(góc bẻ ở viền, bên này có quạt?)] theo thứ tự viền, None = không có quạt."""
    fan = strip_fan(v, e)
    if fan is not None:
        return [r[0] for r in fan[1]], fan[2], [r[1:] for r in fan[1]]
    sides = side_edges(v, e)
    return sides, [c for c in v.link_edges if c != e and c not in sides], None


def outer_faces(v_end, v_in):
    """Các mặt ngoài (không thuộc dải bevel) ở đầu 1 đường cắt."""
    e = edge_between(v_end, v_in)
    fan = strip_fan(v_end, e) if e is not None else None
    skip = fan[0] if fan is not None else ()
    return [f for f in v_end.link_faces if v_in not in f.verts and f not in skip]


def turn_between(a, b, c):
    """(góc bẻ, trục bẻ) khi đi a -> b -> c."""
    u = b - a
    w = c - b
    if u.length_squared < 1e-24 or w.length_squared < 1e-24:
        return 0.0, None
    ax = u.cross(w)
    return u.angle(w, 0.0), (ax.normalized() if ax.length_squared > 1e-30 else None)


def turn_at(x, e_in, e_out):
    return turn_between(other_vert(e_in, x).co, x.co, other_vert(e_out, x).co)


def is_profile_turn(ang):
    return EPS_BEND < ang < SHARP_ANG


@cached
def straight_next(x, e_in):
    """Cạnh đi 'thẳng qua' đỉnh x khi đến từ cạnh e_in (giống Edge Loop)."""
    edges = x.link_edges
    if len(edges) == 2:
        return edges[0] if edges[1] == e_in else edges[1]
    sides, cands, fan = rail_sides(x, e_in)
    if len(cands) == 1:
        return cands[0]
    if cands:
        # Đỉnh nhiều nhánh: chỉ đi tiếp khi có 1 cạnh thẳng hàng hơn hẳn các cạnh còn lại
        scored = sorted(((turn_at(x, e_in, s)[0], i) for i, s in enumerate(cands)))
        if scored[0][0] < math.radians(50.0) and scored[1][0] - scored[0][0] > math.radians(30.0):
            return cands[scored[0][1]]
        if fan:
            # đầu đường cắt nằm trên 1 cạnh sắc, các cạnh kia chỉ là đường chéo tam giác hoá của mặt phẳng ngoài
            creases = [c for c in cands if edge_dihedral(c) > EPS_ANG]
            if len(creases) == 1 and turn_at(x, e_in, creases[0])[0] < SHARP_ANG:
                return creases[0]
        return None
    # Đỉnh bậc 3 nằm trên mặt hông N-gon (bevel không có lưới phụ):
    # chọn cạnh kề thẳng hàng nhất, chỉ khi nó rõ ràng thẳng hơn cạnh còn lại.
    if other_vert(e_in, x).co == x.co:
        return None
    scored = [(turn_at(x, e_in, s)[0], i) for i, s in enumerate(sides)
              if (other_vert(s, x).co - x.co).length_squared > 1e-24]
    if not scored:
        return None
    scored.sort()
    if scored[0][0] >= math.radians(80.0):
        return None
    if len(scored) > 1:
        if scored[1][0] - scored[0][0] < math.radians(20.0):
            return None
        # Nhìn ngược từ cạnh đó về cũng phải thấy e_in là cạnh thẳng nhất
        if turn_at(x, sides[scored[0][1]], sides[scored[1][1]])[0] - scored[0][0] < math.radians(20.0):
            return None
        # Góc vát chéo lệch (2 dải rộng khác nhau) cũng có 1 cạnh "thẳng hơn", nhưng cạnh đó là viền bevel:
        # khi ấy góc bẻ lớn hơn nhiều so với góc mặt ở cạnh kia.
        side = scored[1][1]
        if scored[0][0] > 2.5 * (fan[side][0] if fan else edge_dihedral(sides[side])) + math.radians(5.0):
            return None
    if fan and fan[scored[0][1]][1]:
        return None         # viền của quạt chắc chắn chạy dọc dải bevel, không phải phần nối tiếp của đường cắt
    return sides[scored[0][1]]


@cached
def end_turn(x, e_in):
    """Đi từ cạnh e_in tới đỉnh x: (góc bẻ, trục bẻ, cạnh đi tiếp). Góc 0 = x không nằm trên mặt cắt cong."""
    en = straight_next(x, e_in)
    if en is not None:
        ang, ax = turn_at(x, e_in, en)
        return ang, ax, en
    # Không có cạnh đi tiếp: góc vát chéo (2 dải bevel cùng kết thúc ở x) hoặc đỉnh cực
    sides, _, fan = rail_sides(x, e_in)
    angs = [a for a, _ in fan] if fan else [edge_dihedral(s) for s in sides]
    if len(sides) == 2:
        if all(is_profile_turn(a) for a in angs) and \
                all(math.radians(12.0) < turn_at(x, e_in, s)[0] < math.radians(168.0) for s in sides):
            return max(angs), None, None
    for s, a in zip(sides, angs):
        if is_perpendicular(s, e_in) and is_bevel_angle(a):
            return a, None, None
    return 0.0, None, None


def classify_edge(e):
    """Trả về (điểm 'cạnh cắt ngang', điểm 'cạnh chạy dọc') của 1 cạnh được chọn."""
    d = edge_dihedral(e)
    long_s = d if is_bevel_angle(d) else 0.0
    vals = []
    for v in e.verts:
        best = 0.0
        for s in side_edges(v, e):
            if not is_perpendicular(s, e):
                continue
            ds = edge_dihedral(s)
            if is_bevel_angle(ds) and ds > best:
                best = ds
        vals.append(best)
    return (vals[0] + vals[1]) * 0.5, long_s


def edge_is_flat(e):
    if edge_dihedral(e) >= EPS_ANG:
        return False
    for v in e.verts:
        for s in side_edges(v, e):
            if edge_dihedral(s) >= EPS_ANG:
                return False
    return True


def order_path(edges):
    """Sắp các cạnh thành chuỗi đỉnh. Trả về (path, closed) hoặc (None, False) nếu rẽ nhánh."""
    adj = {}
    for e in edges:
        a, b = e.verts
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if any(len(n) > 2 for n in adj.values()):
        return None, False
    ends = [v for v, n in adj.items() if len(n) == 1]
    closed = not ends
    start = ends[0] if ends else next(iter(adj))
    path = [start]
    prev = None
    cur = start
    while True:
        nxt = [n for n in adj[cur] if n != prev]
        if not nxt:
            break
        n = nxt[0]
        if n == start:
            break
        path.append(n)
        prev, cur = cur, n
    return path, closed


# =====================================================================
# NHẬN DẠNG RAIL (ĐƯỜNG CẮT NGANG CỦA BEVEL) & CHUỖI ĐỈNH PHẲNG
#
#  - Cạnh chọn được nối thành các chuỗi "đi thẳng qua lưới" (selected_chains).
#  - Mỗi chuỗi thử 2 cách hiểu: cắt ngang bevel (chain_runs) hoặc chạy dọc bevel (rail_through_vertex),
#    cách nào dựng được góc sắc chắc chắn hơn thì dùng. Không dựa vào góc 90° giữa 2 hướng, vì ở góc
#    vát chéo (2 dải bevel gặp nhau) đường cắt chỉ xiên 45° hoặc ít hơn.
#  - expand=False: chỉ lấy đúng các cạnh đã chọn. expand=True: mở rộng ra hết mặt cắt bevel.
# =====================================================================

def extend_arc(path):
    """Mở rộng 1 đoạn rail ra hết mặt cắt bevel ở 2 đầu."""
    rail = list(path)
    seen = set(rail)
    n_bend = 0
    s_bend = 0.0
    ref = None
    for i in range(1, len(rail) - 1):
        ang, ax = turn_between(rail[i - 1].co, rail[i].co, rail[i + 1].co)
        n_bend += 1
        s_bend += ang
        if ref is None:
            ref = ax
    total = s_bend
    for _side in range(2):
        rail.reverse()
        axis = -ref if ref is not None else None   # đổi chiều đi -> trục bẻ đảo dấu
        ref = axis
        x = rail[-1]
        e = edge_between(rail[-2], x)
        for _ in range(4096):
            ang, ax, en = end_turn(x, e)
            if en is None or not is_profile_turn(ang):
                break
            if axis is None:
                axis = ref = ax
            y = other_vert(en, x)
            if y in seen:
                break
            ang2, ax2, en2 = end_turn(y, en)
            if not is_profile_turn(ang2):
                break
            avg = s_bend / n_bend if n_bend else ang
            if ang2 < 0.06 * avg:
                break
            if en.calc_length() > EXTEND_RATIO * e.calc_length():
                break
            if total + ang + ang2 > MAX_TURN:
                break
            flip = ax2 is not None and axis is not None and axis.dot(ax2) < 0.0
            if flip:
                # Mặt cắt lõm: đỉnh cuối bẻ ngược chiều rồi vào mặt phẳng luôn
                z = other_vert(en2, y) if en2 is not None else None
                if z is None or is_profile_turn(end_turn(z, en2)[0]):
                    break
            rail.append(y)
            seen.add(y)
            total += ang
            s_bend += ang
            n_bend += 1
            if flip:
                break
            x, e = y, en
    return rail


def uniform_ring(e0):
    """Cạnh nằm trên 1 vòng tròn khép kín đều nhau (viền nắp trụ...) -> không phải mặt cắt bevel."""
    x = e0.verts[1]
    e = e0
    ln = e.calc_length()
    for _ in range(8192):
        en = straight_next(x, e)
        if en is None or not is_profile_turn(turn_at(x, e, en)[0]):
            return False
        l2 = en.calc_length()
        if ln < 1e-12 or not 0.8 <= l2 / ln <= 1.25:
            return False
        if en == e0:
            return True
        x = other_vert(en, x)
        e, ln = en, l2
    return False


def best_full_rail(path):
    """Mặt cắt đầy đủ quanh path + độ tin cậy. Không dựng được thì dùng chính path."""
    full = extend_arc(path)
    q = rail_quality(full)
    if q is None and len(full) > len(path):
        full = list(path)
        q = rail_quality(full)
    return full, q


def has_fan(rail):
    """Đầu đường cắt có quạt tam giác dồn về -> chắc chắn dải bevel chạy ngang qua nó."""
    return any(strip_fan(v, edge_between(v, w)) is not None for v, w in ((rail[0], rail[1]), (rail[-1], rail[-2])))


def rail_quality(rail):
    """1..3: số đầu có cạnh lưới ngoài nối tiếp / có quạt tam giác + có đỉnh giữa. None = không dựng được góc sắc,
    hoặc không có gì chứng tỏ đây là mặt cắt bevel (vd cạnh đáy lăng trụ)."""
    o0, ok, g = rail_geom(rail)
    if g is None:
        return None
    q = (o0 is not None) + (ok is not None) + (len(rail) >= 3)
    if q < 3 and has_fan(rail):
        q += 1
    return q or None


def rail_through_vertex(v, long_edges):
    """Rail cắt ngang qua đỉnh v của 1 vòng chạy dọc dải bevel. Trả về (rail, độ tin cậy) hoặc None."""
    best = None
    tried = set()
    for el in long_edges:
        for c in side_edges(v, el):
            if c in tried or c in long_edges:
                continue
            tried.add(c)
            c2 = straight_next(v, c)
            if c2 is not None and c2 in long_edges:
                continue
            pair = [c]
            if c2 is not None:
                tried.add(c2)
                pair.append(c2)
            seeds = []
            for ce in pair:
                y = other_vert(ce, v)
                if is_profile_turn(end_turn(v, ce)[0]) and is_profile_turn(end_turn(y, ce)[0]):
                    seeds.append((ce.calc_length(), ce, y))
            if not seeds:
                continue
            _, ce, y = min(seeds, key=lambda t: t[0])
            if uniform_ring(ce):
                continue
            full, q = best_full_rail([v, y])
            if q is not None and (best is None or q > best[1]):
                best = (full, q)
    return best


def selected_chains(comp, sel_set):
    """Nối các cạnh chọn thành chuỗi đi thẳng qua lưới. Trả về list (đỉnh, cạnh, khép kín)."""
    link = {}
    for e in comp:
        for v in e.verts:
            en = straight_next(v, e)
            if en is not None and en in sel_set:
                link.setdefault((e, v), en)
                link.setdefault((en, v), e)
    # chỉ giữ nối 2 chiều khớp nhau
    for (e, v), en in list(link.items()):
        if link.get((en, v)) != e:
            link.pop((e, v), None)
    # đỉnh nhiều nhánh (có quạt tam giác dồn về) không tự đoán được cạnh nào đi thẳng: user chỉ chọn
    # đúng 2 cạnh ở đó, không kề nhau, thì 2 cạnh ấy nối tiếp nhau
    at = {}
    for e in comp:
        for v in e.verts:
            at.setdefault(v, []).append(e)
    for v, es in at.items():
        if len(es) == 2 and len(v.link_edges) >= 5:
            a, b = es
            if (a, v) not in link and (b, v) not in link and b not in side_edges(v, a) \
                    and turn_at(v, a, b)[0] < SHARP_ANG:
                link[(a, v)] = b
                link[(b, v)] = a
    chains = []
    used = set()
    for e in comp:
        if e in used:
            continue
        # lùi về đầu chuỗi
        start_e, start_v = e, e.verts[0]
        closed = False
        while True:
            en = link.get((start_e, start_v))
            if en is None:
                break
            start_e, start_v = en, other_vert(en, start_v)
            if start_e == e:
                closed = True
                break
        verts = [start_v]
        edges = []
        cur, v = start_e, start_v
        while cur is not None and cur not in used:
            used.add(cur)
            edges.append(cur)
            v = other_vert(cur, v)
            verts.append(v)
            cur = link.get((cur, v))
        if closed:
            verts.pop()
        chains.append((verts, edges, closed))
    return chains


def _chain_turns(verts, edges, closed):
    """Góc bẻ + trục bẻ tại từng đỉnh của chuỗi."""
    n = len(verts)
    out = []
    for i in range(n):
        if closed:
            out.append(turn_at(verts[i], edges[i - 1], edges[i]))
        elif i == 0:
            ang, ax, _ = end_turn(verts[0], edges[0])
            out.append((ang, -ax if ax is not None else None))
        elif i == n - 1:
            ang, ax, _ = end_turn(verts[-1], edges[-1])
            out.append((ang, ax))
        else:
            out.append(turn_at(verts[i], edges[i - 1], edges[i]))
    return out


def spans_two_bevels(run):
    """Mặt cắt chứa đoạn run bẻ tổng cộng quá nhiều so với 1 góc -> đang nối qua 2 bevel."""
    limit = math.radians(100.0)
    total = 0.0
    for i in range(1, len(run) - 1):
        total += turn_between(run[i - 1].co, run[i].co, run[i + 1].co)[0]
    seen = set(run)
    nrm = points_normal([v.co for v in run])
    for x, w in ((run[0], run[1]), (run[-1], run[-2])):
        e = edge_between(w, x)
        for _ in range(4096):
            ang, _, en = end_turn(x, e)
            if not is_profile_turn(ang):
                break
            if en is None:
                # góc vát chéo: góc mặt lớn hơn góc bẻ thật của đường cắt
                p = other_vert(e, x)
                d = end_slide_dir(x, p, None, nrm)
                if d is not None and (x.co - p.co).length_squared > 1e-24:
                    ang = min(ang, (p.co - x.co).angle(d, 0.0))
            total += ang
            if total > limit:
                return True
            if en is None:
                break
            x = other_vert(en, x)
            if x in seen:
                break
            seen.add(x)
            e = en
    return total > limit


def _split_run(run):
    """Tách 1 đoạn cong thành các rail dựng được góc sắc (cắt ở cạnh phẳng dài nối giữa 2 bevel)."""
    k = len(run) - 1
    if k < 1:
        return []
    lens = [(run[i + 1].co - run[i].co).length for i in range(k)]
    if k == 1:
        e = edge_between(run[0], run[1])
        near = []
        for v in run:
            en = straight_next(v, e)
            if en is not None and is_profile_turn(turn_at(v, e, en)[0]):
                near.append(en.calc_length())
        if len(near) == 2 and lens[0] > CONNECTOR_RATIO * max(near) and spans_two_bevels(run):
            return []   # cạnh phẳng nằm giữa 2 bevel, không phải bevel
        return [run] if rail_quality(run) is not None else []
    cut = None
    for i in range(k):
        if lens[i] > CONNECTOR_RATIO * max(lens[j] for j in (i - 1, i + 1) if 0 <= j < k):
            if spans_two_bevels(run):
                cut = i
            break
    if cut is None:
        if rail_quality(run) is not None:
            return [run]
        i = max(range(k), key=lens.__getitem__)
        if lens[i] <= EXTEND_RATIO * sorted(lens)[k // 2]:
            return []
        cut = i
    return _split_run(run[:cut + 1]) + _split_run(run[cut + 1:])


def chain_runs(verts, edges, closed):
    """Các đoạn của chuỗi nằm trên mặt cắt bevel (bỏ phần phẳng ở 2 bên)."""
    turns = _chain_turns(verts, edges, closed)
    peak = max((a for a, _ in turns if a < SHARP_ANG), default=0.0)
    limit = max(EPS_BEND, 0.03 * peak)
    flag = [limit < a < SHARP_ANG for a, _ in turns]
    n = len(verts)
    m = len(edges)
    if closed and all(flag):
        # mọi đỉnh đều cong: bắt đầu từ sau cạnh dài nhất
        s = (max(range(m), key=lambda i: edges[i].calc_length()) + 1) % n
    elif closed:
        s = next(i for i in range(n) if not flag[i])
    else:
        s = 0
    if closed:
        idx = [(s + i) % n for i in range(n)]
        if not all(flag):
            idx.append(s)
    else:
        idx = list(range(n))

    if not closed:
        # Mặt cắt lõm (2 đầu bẻ 1 chiều, giữa bẻ chiều ngược lại) hoặc vát phẳng nhiều đoạn:
        # cả đoạn đã chọn là 1 rail.
        a = next((i for i in idx if flag[i]), None)
        b = next((i for i in reversed(idx) if flag[i]), None)
        if a is not None and b - a >= 2:
            ax_a, ax_b = turns[a][1], turns[b][1]
            inner = [turns[i] for i in range(a + 1, b)]
            same_ends = ax_a is None or ax_b is None or ax_a.dot(ax_b) > 0.0
            ref = ax_a if ax_a is not None else ax_b
            flat_mid = all(ang <= limit for ang, _ in inner)
            concave = ref is not None and all(
                ang < SHARP_ANG and (ang <= limit or (ax is not None and ax.dot(ref) < 0.0)) for ang, ax in inner)
            if same_ends and (flat_mid or concave):
                run = verts[a:b + 1]
                if rail_quality(run) is not None:
                    return [run]

    runs = []
    cur = []
    for i, j in zip(idx, idx[1:]):
        ax_i, ax_j = turns[i][1], turns[j][1]
        ok = flag[i] and flag[j] and not (ax_i is not None and ax_j is not None and ax_i.dot(ax_j) < 0.0)
        if ok:
            if not cur:
                cur = [verts[i]]
            cur.append(verts[j])
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    out = []
    for r in runs:
        out.extend(_split_run(r))
    return [r for r in out if not uniform_ring(edge_between(r[0], r[1]))]


def is_flat_component(comp):
    """Vùng chọn nằm trên hình phẳng (clip 3), kể cả khi bevel 3D quá mịn nên góc mặt gần 0."""
    if not all(edge_is_flat(e) for e in comp):
        return False
    in_plane = 0.0
    out_plane = 0.0
    for e in comp:
        for v in e.verts:
            en = straight_next(v, e)
            if en is None:
                continue
            ang, ax = turn_at(v, e, en)
            if ax is None or ang <= EPS_BEND:
                continue
            nrm = Vector((0.0, 0.0, 0.0))
            for f in v.link_faces:
                nrm += f.normal
            if nrm.length_squared < 1e-20:
                continue
            c = abs(ax.dot(nrm.normalized()))
            in_plane += ang * c
            out_plane += ang * (1.0 - c)
    return out_plane <= in_plane or out_plane < math.radians(0.5)


def detect_selection(bm, expand):
    """Phân tích vùng chọn -> (danh sách rail 3D, danh sách chuỗi đỉnh phẳng)."""
    sel_edges = [e for e in bm.edges if e.select and not e.hide]
    sel_set = set(sel_edges)
    chain_lists = []
    cross = []        # (ưu tiên, rail)
    long_hits = {}    # rail đầy đủ -> chỉ số các đỉnh bị vòng dọc đi qua
    visited = set()

    for e in sel_edges:
        if e in visited:
            continue
        comp = []
        stack = [e]
        visited.add(e)
        while stack:
            ce = stack.pop()
            comp.append(ce)
            for v in ce.verts:
                for ne in v.link_edges:
                    if ne in sel_set and ne not in visited:
                        visited.add(ne)
                        stack.append(ne)

        # Hình phẳng (clip "ReBevel vertices on planar geometry"): chuỗi chính là cung bo
        if is_flat_component(comp):
            path, closed = order_path(comp)
            if path is not None and not closed and len(path) >= 2:
                chain_lists.append(path)
            continue

        comp_cross = []
        comp_long = []
        chains = selected_chains(comp, sel_set)
        for verts, edges, closed in chains:
            runs = chain_runs(verts, edges, closed)
            q_c = 0
            fulls = []
            for r in runs:
                full, q = best_full_rail(r)
                q = q or 0
                if any(turn_between(r[i - 1].co, r[i].co, r[i + 1].co)[0] <= EPS_BEND for i in range(1, len(r) - 1)):
                    # giữa thẳng, 2 đầu bẻ: có thể là vát phẳng nhiều đoạn, cũng có thể là
                    # vòng dọc nối 2 góc bo -> chỉ nhận khi không hiểu theo vòng dọc được
                    q = min(q, 1)
                fulls.append(full)
                q_c = max(q_c, q)

            through = []
            for i, v in enumerate(verts):
                if closed:
                    le = [edges[i - 1], edges[i]]
                else:
                    le = ([edges[i - 1]] if i > 0 else []) + ([edges[i]] if i < len(edges) else [])
                through.append(rail_through_vertex(v, le))
            qs = [t[1] if t is not None else 0 for t in through]
            score_l = sum(min(qs[i], qs[(i + 1) % len(qs)]) for i in range(len(edges)))

            c = l = 0.0
            for ce in edges:
                sc, sl = classify_edge(ce)
                c += sc
                l += sl
            has_long = any(t is not None for t in through)
            if not runs:
                is_cross = False
            elif score_l == 0:
                is_cross = True
            elif len(chains) == 1 and sum(len(r) - 1 for r in runs) == len(edges) and \
                    (q_c >= 3 or any(has_fan(r) for r in runs)):
                is_cross = True   # user chọn đúng 1 đoạn cong: co chính đoạn đó
            elif q_c < 3:
                # vát 1 cạnh: mặt cắt là hướng ngắn hơn
                ln = max(sum((b.co - a.co).length for a, b in zip(r, r[1:])) for r in runs)
                is_cross = ln < min(sum((b.co - a.co).length for a, b in zip(t[0], t[0][1:]))
                                    for t in through if t is not None)
            else:
                # lưới cong 2 chiều (góc bo 3 cạnh, vành bo): hướng bẻ gắt hơn là mặt cắt
                is_cross = c > l
            if is_cross:
                for r, full in zip(runs, fulls):
                    comp_cross.append((c - l, full if expand else r))
            elif has_long:
                comp_long.append((verts, through))

        if comp_cross:
            cross.extend(comp_cross)
            continue
        for verts, through in comp_long:
            for v, t in zip(verts, through):
                if t is None:
                    continue
                full = t[0]
                rec = long_hits.setdefault(frozenset(full), (full, set()))
                if v in rec[0]:
                    rec[1].add(rec[0].index(v))

    rail_lists = []
    owner = {}   # đỉnh -> đang là đầu rail (True) hay đỉnh giữa (False)
    taken = set()

    def accept(r):
        """2 rail chỉ được chung nhau đỉnh đầu (góc của khối bo 3 cạnh), không được đè lên nhau."""
        key = frozenset(r)
        if key in taken or any(v in owner and not (owner[v] and v in (r[0], r[-1])) for v in r):
            return
        taken.add(key)
        for v in r:
            owner[v] = v in (r[0], r[-1])
        rail_lists.append(r)

    cross.sort(key=lambda t: -t[0])
    for _, r in cross:
        accept(r)
    for full, hits in long_hits.values():
        r = full
        if not expand and len(hits) >= 2:
            # chọn từ 2 vòng dọc trở lên -> chỉ lấy phần nằm giữa các vòng đó
            sub = full[min(hits):max(hits) + 1]
            if rail_quality(sub) is not None:
                r = sub
        accept(r)

    # Đỉnh lẻ được chọn trên hình phẳng (góc sắc) -> bevel đỉnh
    for v in bm.verts:
        if v.select and not any(e.select for e in v.link_edges):
            if len(v.link_edges) == 2 and all(edge_is_flat(e) for e in v.link_edges):
                chain_lists.append([v])

    return rail_lists, chain_lists


def points_normal(pts):
    """Pháp tuyến mặt phẳng chứa rail. None nếu rail gần như thẳng."""
    p0 = pts[0]
    n = Vector((0.0, 0.0, 0.0))
    size2 = 0.0
    for i in range(1, len(pts) - 1):
        n += (pts[i] - p0).cross(pts[i + 1] - p0)
    for p in pts[1:]:
        size2 = max(size2, (p - p0).length_squared)
    if n.length <= 2e-3 * size2:
        return None
    return n.normalized()


def rail_outer(rail):
    """Đỉnh ngoài (nằm trên mặt phẳng lớn) nối thẳng với 2 đầu rail."""
    rs = set(rail)
    ends = []
    for v, w in ((rail[0], rail[1]), (rail[-1], rail[-2])):
        o = None
        e = edge_between(v, w)
        en = straight_next(v, e) if e is not None else None
        if en is not None:
            o = other_vert(en, v)
            if o in rs:
                o = None
        # Đỉnh bậc 3: cạnh "gần thẳng nhất" có thể là viền chạy dọc bevel (góc vát chéo) -> phải kiểm lại
        weak = len(v.link_edges) == 3
        if o is not None and not weak:
            fan = strip_fan(v, e)
            weak = fan is not None and not fan[2]
        ends.append((v, w, o, weak))
    dirs = [_unit(v.co - o.co) if o is not None else None for v, _, o, _ in ends]
    if any(o is not None and weak for _, _, o, weak in ends):
        nrm = points_normal([v.co for v in rail])
        chord = rail[-1].co - rail[0].co
        if nrm is None:
            for (v, w, o, weak), d in sorted(zip(ends, dirs), key=lambda t: t[0][3]):
                if d is not None:
                    nrm = _unit(chord.cross(d), 1e-6 * chord.length)
                    if nrm is not None:
                        break
        res = []
        for (v, w, o, weak), d in zip(ends, dirs):
            if weak and d is not None and nrm is not None and abs(d.dot(nrm)) > 0.12:
                o = None
            res.append(o)
        return res[0], res[1]
    return ends[0][2], ends[1][2]


def _unit(d, eps=1e-12):
    ln = d.length
    return d / ln if ln > eps else None


def chain_outer(chain):
    cs = set(chain)

    def pick(v, inner):
        cands = [other_vert(e, v) for e in v.link_edges if other_vert(e, v) not in cs]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        bnd = [other_vert(e, v) for e in v.link_edges
               if other_vert(e, v) not in cs and len(e.link_faces) < 2]
        if len(bnd) == 1:
            return bnd[0]
        pool = bnd if bnd else cands
        ref = inner.co - v.co
        return max(pool, key=lambda x: (x.co - v.co).angle(ref, 0.0))

    if len(chain) == 1:
        v = chain[0]
        nb = [other_vert(e, v) for e in v.link_edges]
        if len(nb) != 2:
            return None, None
        return nb[0], nb[1]
    return pick(chain[0], chain[1]), pick(chain[-1], chain[-2])


def end_slide_dir(v_end, v_in, o, plane=None):
    """Hướng trượt của đầu rail (chỉ về phía góc sắc).
    plane: pháp tuyến mặt phẳng chứa rail, dùng khi đầu rail không có cạnh lưới ngoài nối thẳng."""
    if o is not None:
        d = v_end.co - o.co
        if d.length_squared > 1e-24:
            return d.normalized()
    if v_in is None:
        return None
    faces = outer_faces(v_end, v_in)
    if not faces:
        return None
    n = Vector((0.0, 0.0, 0.0))
    for f in faces:
        n += f.normal
    if n.length_squared < 1e-20:
        return None
    n.normalize()
    t = v_in.co - v_end.co
    if plane is not None:
        d = n.cross(plane)
        if d.length > 0.1:
            d.normalize()
            c = d.dot(t)
            if abs(c) > 0.05 * t.length:
                return d if c > 0.0 else -d
    t = t - n * t.dot(n)
    if t.length_squared < 1e-24:
        return None
    return t.normalized()


def end_limits(v_end, v_in, o, d):
    """Các đỉnh chặn đường khi đầu rail trượt ra xa góc sắc: list (chỉ số đỉnh, quãng đường tối đa)."""
    if o is not None:
        return [(o.index, max(0.0, (v_end.co - o.co).dot(d)))]
    out = []
    for f in outer_faces(v_end, v_in):
        for l in f.loops:
            if l.vert != v_end:
                continue
            for q in (l.link_loop_next.vert, l.link_loop_prev.vert):
                t = q.co - v_end.co
                ln = t.length
                if ln > 1e-12:
                    c = -t.dot(d) / ln
                    if c > 0.05:
                        out.append((q.index, ln / c))
    return out


def end_skew(v_end, v_in, o, d):
    """Quãng trượt / độ rộng bevel thật (đo vuông góc với cạnh sắc). Góc vát chéo 45° -> 1.414."""
    vals = []
    er = edge_between(v_end, v_in)
    fan = strip_fan(v_end, er) if er is not None else None
    for e in v_end.link_edges if fan is None else [r[0] for r in fan[1]]:
        q = other_vert(e, v_end)
        if q == v_in or q == o or not EPS_BEND < edge_dihedral(e) < SHARP_ANG:
            continue
        u = _unit(q.co - v_end.co)
        if u is not None:
            vals.append(u.cross(d).length)
    if not vals:
        return 1.0
    return 1.0 / max(0.2, sum(vals) / len(vals))


def rail_geom(rail):
    """(o0, ok, hình học) của 1 rail; hình học = None nếu không dựng được góc sắc."""
    o0, ok = rail_outer(rail)
    nrm = points_normal([v.co for v in rail])
    d0 = end_slide_dir(rail[0], rail[1], o0) if o0 is not None else None
    dk = end_slide_dir(rail[-1], rail[-2], ok) if ok is not None else None
    if nrm is None:
        known = d0 if d0 is not None else dk
        if known is not None:
            chord = rail[-1].co - rail[0].co
            nrm = _unit(chord.cross(known), 1e-6 * chord.length)
    if d0 is None:
        d0 = end_slide_dir(rail[0], rail[1], None, nrm)
    if dk is None:
        dk = end_slide_dir(rail[-1], rail[-2], None, nrm)
    if d0 is None or dk is None:
        return o0, ok, None

    # Tổng góc bẻ phải khớp góc giữa 2 mặt ngoài; lệch nhiều = đường xoắn / nối nhầm 2 bevel
    dirs = [d0] + [b.co - a.co for a, b in zip(rail, rail[1:])] + [-dk]
    total = 0.0
    net = Vector((0.0, 0.0, 0.0))
    steps = []
    for a, b in zip(dirs, dirs[1:]):
        if a.length_squared < 1e-24 or b.length_squared < 1e-24:
            return o0, ok, None
        ang = a.angle(b, 0.0)
        ax = a.cross(b)
        ax = ax.normalized() * ang if ax.length_squared > 1e-30 else Vector((0.0, 0.0, 0.0))
        steps.append(ax)
        net += ax
        total += ang
    span = d0.angle(-dk, 0.0)
    if net.length > MAX_TURN or net.length - span > MAX_TWIST:
        return o0, ok, None
    if total - net.length > MAX_TWIST:
        # chỉ chấp nhận mặt cắt lõm: 2 đầu bẻ cùng chiều, các đỉnh giữa bẻ ngược lại
        if len(steps) < 4 or steps[0].dot(steps[-1]) <= 0.0 or any(s.dot(steps[0]) > 0.0 for s in steps[1:-1]):
            return o0, ok, None

    g = make_geom(rail, o0, ok, d0, dk)
    if g is not None:
        g["lim0"] = end_limits(rail[0], rail[1], o0, d0)
        g["limk"] = end_limits(rail[-1], rail[-2], ok, dk)
        g["s0"] = end_skew(rail[0], rail[1], o0, d0)
        g["sk"] = end_skew(rail[-1], rail[-2], ok, dk)
    return o0, ok, g


def make_geom(verts, o0, ok, d0=None, dk=None):
    """Tính góc sắc C, hướng trượt d0/dk và độ rộng gốc w0/wk của 1 rail / chuỗi."""
    v0 = verts[0]
    vk = verts[-1]
    k = len(verts) - 1
    if k == 0:
        if o0 is None or ok is None:
            return None
        d0 = v0.co - o0.co
        dk = vk.co - ok.co
        if d0.length_squared < 1e-24 or dk.length_squared < 1e-24:
            return None
        d0.normalize()
        dk.normalize()
        if d0.cross(dk).length < 1e-3:
            return None
        C = v0.co.copy()
        p0 = pk = C
        w0 = wk = 0.0
    else:
        if d0 is None:
            d0 = end_slide_dir(v0, verts[1], o0)
        if dk is None:
            dk = end_slide_dir(vk, verts[-2], ok)
        if d0 is None or dk is None:
            return None
        if d0.cross(dk).length < 1e-3:
            return None
        res = geometry.intersect_line_line(v0.co, v0.co + d0, vk.co, vk.co + dk)
        if res is None:
            return None
        p0, pk = res
        C = (p0 + pk) * 0.5
        w0 = (C - v0.co).dot(d0)
        wk = (C - vk.co).dot(dk)
        if w0 <= 1e-7 or wk <= 1e-7:
            return None
        chord = (vk.co - v0.co).length
        if (p0 - pk).length > 0.75 * (w0 + wk) or max(w0, wk) > 50.0 * max(chord, 1e-9):
            return None
    return {
        "C": C, "d0": d0.copy(), "dk": dk.copy(),
        "w0": w0, "wk": wk,
        # C là điểm giữa 2 đường trượt; phần lệch được bù dần khi co về 0
        "r0": C - (v0.co + d0 * w0), "rk": C - (vk.co + dk * wk),
        "lim0": [] if o0 is None else [(o0.index, max(0.0, (v0.co - o0.co).dot(d0)))],
        "limk": [] if ok is None else [(ok.index, max(0.0, (vk.co - ok.co).dot(dk)))],
        "s0": 1.0, "sk": 1.0,
    }


# =====================================================================
# PROFILE SUPERELLIPSE (giống Bevel của Blender: 0.5 = tròn, 0.25 = vát phẳng, 1 = vuông)
# =====================================================================

def superellipse_r(p):
    p = min(max(p, 0.001), 0.999)
    return math.log(2.0) / (-0.5 * math.log(p))


def resample_polyline(pts, n):
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + (pts[i] - pts[i - 1]).length)
    total = cum[-1]
    if total < 1e-12:
        return [pts[0].lerp(pts[-1], i / n) for i in range(n + 1)]
    out = [pts[0].copy()]
    j = 0
    for i in range(1, n):
        target = total * i / n
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        seg = cum[j + 1] - cum[j]
        t = (target - cum[j]) / seg if seg > 1e-15 else 0.0
        out.append(pts[j].lerp(pts[j + 1], t))
    out.append(pts[-1].copy())
    return out


def profile_points(A, B, C, n, tension, dense=None):
    """(n+1) điểm mặt cắt từ A đến B, tiếp tuyến với 2 cạnh qua góc C."""
    if n <= 0:
        return [C.copy()]
    if n == 1:
        return [A.copy(), B.copy()]
    O = A + B - C
    u = A - O
    v = B - O
    r = min(max(superellipse_r(tension), 0.02), 500.0)
    ex = 2.0 / r
    M = dense if dense else max(64, 16 * n)
    pts = []
    for i in range(M + 1):
        th = (i / M) * (math.pi * 0.5)
        c = max(0.0, math.cos(th))
        s = max(0.0, math.sin(th))
        x = c ** ex if c > 0.0 else 0.0
        y = s ** ex if s > 0.0 else 0.0
        pts.append(O + u * x + v * y)
    pts[0] = A.copy()
    pts[-1] = B.copy()
    return resample_polyline(pts, n)


def estimate_tension(samples):
    """samples: list (danh sách toạ độ rail, C). Tìm tension khớp nhất với hình gốc."""
    cands = [i / 50.0 for i in range(1, 50)]
    errs = [0.0] * len(cands)
    used = 0
    for pos, C in samples[:24]:
        k = len(pos) - 1
        if k < 2:
            continue
        A = pos[0]
        B = pos[-1]
        scale2 = max((B - A).length_squared, 1e-18)
        for ci, p in enumerate(cands):
            pts = profile_points(A, B, C, k, p, dense=max(48, 4 * k))
            errs[ci] += sum((pts[i] - pos[i]).length_squared for i in range(1, k)) / scale2
        used += 1
    if not used:
        return 0.5
    return cands[min(range(len(cands)), key=errs.__getitem__)]


def lerp_at(vals, s):
    """Nội suy danh sách vector chia đều tại tham số s (0..1)."""
    x = s * (len(vals) - 1)
    i = min(int(x), len(vals) - 2)
    return vals[i].lerp(vals[i + 1], x - i)


def fit_shape(orig, C0, C, A, B, n, tension, tension0):
    """(n+1) điểm mặt cắt mới, GIỮ hình dạng gốc: chưa đổi gì thì trả về đúng toạ độ cũ.
    orig, C0: toạ độ rail + góc sắc gốc; A, B, C: 2 đầu + góc sắc mới; tension0: độ căng đo lúc đầu."""
    k = len(orig) - 1
    if n <= 0:
        return [C.copy()]
    if n == 1:
        return [A.copy(), B.copy()]
    same_t = abs(tension - tension0) < 1e-4
    if k < 1:
        return profile_points(A, B, C, n, tension)
    if n == k and same_t and (A - orig[0]).length_squared == 0.0 and (B - orig[-1]).length_squared == 0.0:
        return [p.copy() for p in orig]

    # Biến đổi affine hệ trục (C->A, C->B, pháp tuyến) gốc sang hệ trục mới
    a = orig[0] - C0
    b = orig[-1] - C0
    nrm = a.cross(b)
    mapped = None
    if nrm.length > 1e-6 * max(a.length_squared, b.length_squared):
        a2 = A - C
        b2 = B - C
        nrm.normalize()
        nrm2 = a2.cross(b2)
        nrm2 = nrm2.normalized() if nrm2.length_squared > 1e-30 else nrm
        if nrm2.dot(nrm) < 0.0:
            nrm2 = nrm
        sc = math.sqrt((a2.length * b2.length) / (a.length * b.length))
        aa, ab, bb = a.dot(a), a.dot(b), b.dot(b)
        den = aa * bb - ab * ab
        mapped = []
        for p in orig:
            q = p - C0
            h = q.dot(nrm)
            qa, qb = q.dot(a), q.dot(b)
            x = (bb * qa - ab * qb) / den
            y = (aa * qb - ab * qa) / den
            mapped.append(C + a2 * x + b2 * y + nrm2 * (h * sc))
        mapped[0] = A.copy()
        mapped[-1] = B.copy()
    if mapped is None:
        return profile_points(A, B, C, n, tension)
    if n == k:
        if same_t:
            return mapped
        old = profile_points(A, B, C, k, tension0)
        new = profile_points(A, B, C, k, tension)
        return [m + (q - p) for m, p, q in zip(mapped, old, new)]
    new = profile_points(A, B, C, n, tension)
    if k >= 2:
        old = profile_points(A, B, C, k, tension0)
        rest = [m - p for m, p in zip(mapped, old)]
        new = [p + lerp_at(rest, i / n) for i, p in enumerate(new)]
    return new


def arc_params(points):
    n = len(points) - 1
    if n <= 0:
        return [0.0]
    cum = [0.0]
    for i in range(1, len(points)):
        cum.append(cum[-1] + (points[i] - points[i - 1]).length)
    total = cum[-1]
    if total < 1e-12:
        return [i / n for i in range(n + 1)]
    return [c / total for c in cum]


def interp_uv(uvs, ts, s):
    if s <= ts[0]:
        return uvs[0].copy()
    for i in range(len(ts) - 1):
        if s <= ts[i + 1]:
            d = ts[i + 1] - ts[i]
            t = (s - ts[i]) / d if d > 1e-12 else 0.0
            return uvs[i].lerp(uvs[i + 1], t)
    return uvs[-1].copy()


# =====================================================================
# UV: NỘI/NGOẠI SUY AFFINE THEO MẶT GỐC
# =====================================================================

def pick_triangle(pts):
    n = len(pts)
    if n < 3:
        return None
    cen = sum(pts, Vector((0.0, 0.0, 0.0))) / n
    a = max(range(n), key=lambda i: (pts[i] - cen).length_squared)
    b = max(range(n), key=lambda i: (pts[i] - pts[a]).length_squared)
    ab = pts[b] - pts[a]
    if ab.length_squared < 1e-20:
        return None
    c = max(range(n), key=lambda i: ab.cross(pts[i] - pts[a]).length_squared)
    if ab.cross(pts[c] - pts[a]).length < 1e-6 * ab.length_squared:
        return None
    return a, b, c


def build_face_affine(face, uv_layers, avoid):
    loops = list(face.loops)
    pools = []
    fixed = [l for l in loops if l.vert not in avoid]
    if len(fixed) >= 3:
        pools.append(fixed)
    pools.append(loops)
    for pool in pools:
        tri = pick_triangle([l.vert.co for l in pool])
        if tri is None:
            continue
        la, lb, lc = pool[tri[0]], pool[tri[1]], pool[tri[2]]
        return (la.vert.co.copy(), lb.vert.co.copy(), lc.vert.co.copy(),
                [(la[u].uv.copy(), lb[u].uv.copy(), lc[u].uv.copy()) for u in uv_layers])
    return None


def affine_uv(aff, p, li):
    P0, P1, P2, uvs = aff
    e1 = P1 - P0
    e2 = P2 - P0
    q = p - P0
    d11 = e1.dot(e1)
    d12 = e1.dot(e2)
    d22 = e2.dot(e2)
    den = d11 * d22 - d12 * d12
    if abs(den) < 1e-30:
        return None
    q1 = q.dot(e1)
    q2 = q.dot(e2)
    a = (d22 * q1 - d12 * q2) / den
    b = (d11 * q2 - d12 * q1) / den
    u0, u1, u2 = uvs[li]
    return u0 + (u1 - u0) * a + (u2 - u0) * b


# =====================================================================
# DẢI BEVEL (STRIP): LAN TRUYỀN CÁC RAIL QUA LƯỚI QUAD
# =====================================================================

def next_rail_via_quads(rail, exclude):
    """Các rail kề bên (qua 1 hàng quad). Trả về list (rail_mới, faces)."""
    k = len(rail) - 1
    rs = set(rail)
    out = []
    e0 = edge_between(rail[0], rail[1])
    if e0 is None:
        return out
    for f0 in e0.link_faces:
        if len(f0.verts) != 4:
            continue
        others = [v for v in f0.verts if v not in rs]
        if len(others) != 2 or any(v in exclude for v in others):
            continue
        l = loop_of(f0, rail[0])
        n0 = l.link_loop_prev.vert if l.link_loop_next.vert == rail[1] else l.link_loop_next.vert
        l = loop_of(f0, rail[1])
        n1 = l.link_loop_prev.vert if l.link_loop_next.vert == rail[0] else l.link_loop_next.vert
        if n0 == n1:
            continue
        N = [n0, n1]
        faces = [f0]
        good = True
        for i in range(1, k):
            e = edge_between(rail[i], rail[i + 1])
            f = None
            if e is not None:
                for ff in e.link_faces:
                    if len(ff.verts) == 4 and ff not in faces and N[i] in ff.verts:
                        f = ff
                        break
            if f is None:
                good = False
                break
            li = loop_of(f, rail[i])
            if N[i] not in (li.link_loop_next.vert, li.link_loop_prev.vert):
                good = False
                break
            l = loop_of(f, rail[i + 1])
            nxt = l.link_loop_prev.vert if l.link_loop_next.vert == rail[i] else l.link_loop_next.vert
            if nxt in rs or nxt in exclude or nxt in N:
                good = False
                break
            N.append(nxt)
            faces.append(f)
        if good and len(N) == k + 1:
            out.append((N, faces))
    return out


def rails_parallel(R, N):
    ref = None
    for a, b in zip(R, N):
        d = b.co - a.co
        if d.length_squared < 1e-24:
            return False
        d.normalize()
        if ref is None:
            ref = d
        elif ref.angle(d, 0.0) > LONG_PARALLEL_ANG:
            return False
    return True


def rail_is_valid(N):
    return rail_geom(N)[2] is not None


def build_strip(seed):
    """Lan truyền 2 phía từ rail hạt giống -> (rails có thứ tự, bays, closed)."""
    seed_key = frozenset(seed)
    used_faces = set()
    first = [c for c in next_rail_via_quads(seed, set())
             if rails_parallel(seed, c[0]) and rail_is_valid(c[0])]
    sides = []
    closed = False
    closing_bay = None
    for N0, F0 in first[:2]:
        if closed:
            break
        if any(f in used_faces for f in F0):
            continue
        seq_r = []
        seq_b = []
        prev, cur, cur_f = seed, N0, F0
        for _ in range(1000000):
            if frozenset(cur) == seed_key:
                if list(cur) == list(seed):
                    closed = True
                    closing_bay = cur_f
                break
            if any(f in used_faces for f in cur_f):
                break
            used_faces.update(cur_f)
            seq_r.append(cur)
            seq_b.append(cur_f)
            nxt = [c for c in next_rail_via_quads(cur, set(prev))
                   if rails_parallel(cur, c[0]) and rail_is_valid(c[0])
                   and not any(f in used_faces for f in c[1])]
            if not nxt:
                break
            prev, cur, cur_f = cur, nxt[0][0], nxt[0][1]
        sides.append((seq_r, seq_b))

    if closed:
        seq_r, seq_b = sides[0]
        return [seed] + seq_r, seq_b + [closing_bay], True

    fr, fb = sides[0] if len(sides) > 0 else ([], [])
    br, bb = sides[1] if len(sides) > 1 else ([], [])
    rails = list(reversed(br)) + [seed] + fr
    bays = list(reversed(bb)) + fb
    return rails, bays, False


def face_rail_run(f, R):
    """Mặt f chứa 1 đoạn liên tiếp R[a..b] (b > a) của rail? Trả về (a, b) hoặc None."""
    L = [l.vert for l in f.loops]
    n = len(L)
    pos = {v: i for i, v in enumerate(L)}
    present = [i for i, v in enumerate(R) if v in pos]
    if len(present) < 2:
        return None
    a, b = present[0], present[-1]
    if present != list(range(a, b + 1)):
        return None
    if n - (b - a + 1) < 1:
        return None
    p = pos[R[a]]
    cnt = b - a + 1
    fwd = all(L[(p + t) % n] == R[a + t] for t in range(cnt))
    bwd = all(L[(p - t) % n] == R[a + t] for t in range(cnt))
    if not (fwd or bwd):
        return None
    return a, b


def strip_caps(rails, bays, closed):
    """Kiểm tra dải có dựng lại được (đổi số cạnh) không. Trả về (caps, lý do).
    Mặt hông (cap) ở 2 đầu dải có thể là 1 N-gon chứa cả rail hoặc nhiều ô lưới,
    mỗi ô chứa 1 đoạn liên tiếp của rail."""
    bay_faces = set(f for b in bays for f in b)
    caps = []
    m = len(rails)
    for j, R in enumerate(rails):
        others = set()
        for i in range(len(R) - 1):
            e = edge_between(R[i], R[i + 1])
            for f in e.link_faces:
                if f not in bay_faces:
                    others.add(f)
        is_end = (not closed) and (j == 0 or j == m - 1)
        if others and not is_end:
            return None, "Dải bevel bị rẽ nhánh giữa chừng"
        for f in others:
            if face_rail_run(f, R) is None:
                return None, "Đầu dải bevel nối vào góc bo phức tạp"
            if f not in caps:
                caps.append(f)
    allowed = bay_faces | set(caps)
    for R in rails:
        for v in R[1:-1]:
            for f in v.link_faces:
                if f not in allowed:
                    return None, "Đỉnh giữa dải bevel nối vào mặt lạ"
    return caps, ""


# =====================================================================
# GÓC KHỐI: NHIỀU RAIL CHUNG ĐỈNH ĐẦU, BAO QUANH 1 MIẾNG BO
# =====================================================================

def group_rails(R_list):
    """Gom các rail chung đỉnh nhau: list (tập đỉnh, chỉ số rail)."""
    group_of = {}
    groups = []
    for ri, R in enumerate(R_list):
        hit = sorted({group_of[v] for v in R if v in group_of})
        if hit:
            g = hit[0]
            for h in hit[1:]:
                groups[g][0].update(groups[h][0])
                groups[g][1].extend(groups[h][1])
                for v in groups[h][0]:
                    group_of[v] = g
                groups[h] = (set(), [])
        else:
            g = len(groups)
            groups.append((set(), []))
        groups[g][0].update(R)
        groups[g][1].append(ri)
        for v in R:
            group_of[v] = g
    return [g for g in groups if g[1]]


def group_corner(rails, geoms):
    """Điểm mà cả nhóm rail thu về khi độ rộng = 0 (góc khối), không phải góc sắc riêng của từng rail."""
    pulls = {}
    for R, g in zip(rails, geoms):
        for v, d, w in ((R[0], g["d0"], g["w0"]), (R[-1], g["dk"], g["wk"])):
            pulls.setdefault(v, []).append(d * w)
    pts = [v.co + sum_moves(ds) for v, ds in pulls.items() if len(ds) > 1]
    if not pts:
        pts = [g["C"] for g in geoms]
    return sum(pts, Vector((0.0, 0.0, 0.0))) / len(pts)


def enclosed_patch(group, all_v, radius, C):
    """Đỉnh nằm lọt giữa các rail của cùng 1 góc (khối bo góc 3 cạnh) -> thu về góc sắc cùng với rail."""
    inside = set()
    outside = set()
    for g in group:
        for e in g.link_edges:
            s = other_vert(e, g)
            if s in all_v or s in inside or s in outside:
                continue
            region = {s}
            stack = [s]
            ok = True
            while stack:
                v = stack.pop()
                if (v.co - C).length > radius or v in outside:
                    ok = False
                    break
                for e2 in v.link_edges:
                    w = other_vert(e2, v)
                    if w in region or w in group:
                        continue
                    if w in all_v:
                        ok = False
                        break
                    region.add(w)
                    stack.append(w)
                if not ok:
                    break
            if ok:
                inside |= region
            else:
                outside.add(s)
    return inside


# =====================================================================
# PHÂN TÍCH (1 lần) -> DỮ LIỆU THEO CHỈ SỐ
# =====================================================================

def _make_item(kind, verts, o0, ok, g, sel, strip):
    it = dict(g)
    it.update({
        "kind": kind,
        "verts": [v.index for v in verts],
        "o0": o0.index if o0 is not None else None,
        "ok": ok.index if ok is not None else None,
        "k": len(verts) - 1,
        "sel": sel,
        "strip": strip,
    })
    return it


def item_width(it):
    """Độ rộng bevel của 1 mặt cắt (trung bình 2 bên)."""
    return 0.5 * (it["w0"] / it["s0"] + it["wk"] / it["sk"])


def rail_fans(rail):
    """Các tam giác thuộc dải bevel quanh 1 đường cắt: quạt dồn về đỉnh của nó, hoặc quạt mà nó là cạnh đáy."""
    out = {}
    for a, b in zip(rail, rail[1:]):
        e = edge_between(a, b)
        if e is None:
            continue
        for v in (a, b):
            fan = strip_fan(v, e)
            if fan is not None:
                out.update(dict.fromkeys(fan[0]))
        ln = e.calc_length()
        for f in e.link_faces:
            if len(f.verts) == 3:
                longs = [c for c in f.edges if c != e]
                if all(c.calc_length() > ln and is_profile_turn(edge_dihedral(c)) for c in longs):
                    out[f] = None
    return list(out)


def corner_patches(bm, rails):
    """Các miếng bo ở góc khối nằm lọt giữa >= 3 rail đã chọn."""
    sel = [([bm.verts[i] for i in it["verts"]], it) for it in rails if it["sel"]]
    all_v = set(v for R, _ in sel for v in R)
    out = []
    for verts, ris in group_rails([R for R, _ in sel]):
        if len(ris) < 3:
            continue
        C = group_corner([sel[i][0] for i in ris], [sel[i][1] for i in ris])
        inner = enclosed_patch(verts, all_v, 2.0 * max((v.co - C).length for v in verts), C)
        if inner:
            out.append({"C": C, "rim": [v.index for v in verts], "inner": [v.index for v in inner]})
    return out


def analyze_rebevel(bm, expand=True):
    """Tìm các đường cắt + góc sắc từ vùng chọn. None = không có gì để rebevel."""
    global _CACHE
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    bm.normal_update()
    _CACHE = {}
    try:
        return _analyze(bm, expand)
    finally:
        _CACHE = None


def _analyze(bm, expand):
    rail_lists, chain_lists = detect_selection(bm, expand)

    sel_rails = []
    seen = set()
    for r in rail_lists:
        key = frozenset(r)
        if len(r) < 2 or key in seen:
            continue
        seen.add(key)
        o0, ok, g = rail_geom(r)
        if g is None:
            continue
        sel_rails.append((r, o0, ok, g))

    chains = []
    chain_seen = set()
    for c in chain_lists:
        key = frozenset(c)
        if key in chain_seen:
            continue
        chain_seen.add(key)
        o0, ok = chain_outer(c)
        if o0 is None or ok is None:
            continue
        g = make_geom(c, o0, ok)
        if g is None:
            continue
        chains.append(_make_item("CHAIN", c, o0, ok, g, True, None))

    if not sel_rails and not chains:
        return None

    sel_keys = set(frozenset(r) for r, _, _, _ in sel_rails)
    rails = []
    strips = []
    placed = {}      # rail -> chỉ số trong rails (mỗi rail chỉ có 1 mục)
    claimed = set()
    for r, o0, ok, g in sel_rails:
        key = frozenset(r)
        if key in placed:
            continue
        if any(v in claimed for v in r):
            placed[key] = len(rails)
            rails.append(_make_item("RAIL", r, o0, ok, g, True, None))
            continue
        st_rails, st_bays, st_closed = build_strip(r)
        sidx = len(strips)
        idxs = []
        for N in st_rails:
            nk = frozenset(N)
            old = placed.get(nk)
            if old is not None:
                if rails[old]["strip"] is None and rails[old]["verts"] == [v.index for v in N]:
                    rails[old]["strip"] = sidx
                    idxs.append(old)
                    claimed.update(N)
                continue
            if N is r:
                it = _make_item("RAIL", r, o0, ok, g, True, sidx)
            else:
                no0, nok, gn = rail_geom(N)
                if gn is None:
                    continue
                it = _make_item("RAIL", N, no0, nok, gn, nk in sel_keys, sidx)
            idxs.append(len(rails))
            placed[nk] = len(rails)
            rails.append(it)
            claimed.update(N)
        if len(idxs) != len(st_rails):
            caps, reason = None, "Dải bevel không đồng nhất"
        else:
            caps, reason = strip_caps(st_rails, st_bays, st_closed)
        strips.append({
            "rails": idxs,
            "bays": [[f.index for f in b] for b in st_bays],
            "closed": st_closed,
            "caps": None if caps is None else [f.index for f in caps],
            "reason": reason,
        })

    # Miếng bo ở góc khối: mọi rail quanh nó đều được chọn thì nó co / dãn theo
    bm.verts.ensure_lookup_table()
    patches = corner_patches(bm, rails)
    inside = set(i for pt in patches for i in pt["inner"])
    more = False
    full = [set(it["verts"]) for it in rails if it["sel"]]
    for it in rails:
        # đoạn con nằm trọn trong 1 đường cắt đã chọn: đường cắt đó đã lo các đỉnh này
        it["inside"] = not it["sel"] and any(vs.issuperset(it["verts"]) for vs in full)
        # user chọn đủ các cạnh của rail này (vd chọn hết cả khối) thì nó cũng là cạnh đã chọn
        if it["sel"] or it["inside"] or it["strip"] is None or any(i in inside for i in it["verts"]):
            continue
        R = [bm.verts[i] for i in it["verts"]]
        es = [edge_between(x, y) for x, y in zip(R, R[1:])]
        if all(e is not None and e.select for e in es):
            it["sel"] = more = True
    if more:
        patches = corner_patches(bm, rails)

    for it in rails:
        it["fans"] = [f.index for f in rail_fans([bm.verts[i] for i in it["verts"]])]

    sel_items = [it for it in rails + chains if it["sel"]]
    ks = [it["k"] for it in sel_items if it["k"] >= 1]
    segments = max(set(ks), key=ks.count) if ks else 2
    ws = [item_width(it) for it in sel_items if it["w0"] + it["wk"] > 1e-9]
    size = sum(ws) / len(ws) if ws else 0.0

    bm.verts.ensure_lookup_table()
    samples = []
    for it in sel_items:
        if it["k"] >= 2:
            samples.append(([bm.verts[i].co.copy() for i in it["verts"]], it["C"]))
    tension = estimate_tension(samples) if samples else 0.5

    center = Vector((0.0, 0.0, 0.0))
    for it in sel_items:
        center += it["C"]
    center /= max(len(sel_items), 1)

    return {
        "rails": rails,
        "strips": strips,
        "chains": chains,
        "patches": patches,
        "segments": segments,
        "size": size,
        "tension": tension,
        "center": center,
        "num_sel_rails": sum(1 for it in rails if it["sel"]),
        "num_chains": len(chains),
        "expand": expand,
        "sel_faces": any(f.select for f in bm.faces),
    }


# =====================================================================
# ÁP DỤNG REBEVEL
# =====================================================================

def rebuild_strip(bm, R_list, bays_f, caps_f, closed, new_pts, n, uv_layers, aff_maps, cap_ids, cap_now, cap_aff):
    """Dựng lại toàn dải với n cạnh mới (giữ bay quad, dựng lại mặt hông, nội suy UV).
    cap_ids: chỉ số gốc của caps_f; cap_now / cap_aff: chỉ số gốc -> mặt hông hiện tại / UV affine của nó
    (2 dải có thể chung 1 mặt hông, dải sau phải dựa trên mặt hông dải trước vừa dựng)."""
    k = len(R_list[0]) - 1
    m = len(R_list)

    bay_info = []
    for j, bay in enumerate(bays_f):
        Ra = R_list[j]
        Rb = R_list[(j + 1) % m]
        l = loop_of(bay[0], Ra[0])
        fwd = l is not None and l.link_loop_next.vert == Ra[1]
        uvA = []
        uvB = []
        for uvl in uv_layers:
            la = []
            lb = []
            for i in range(k + 1):
                f = bay[min(i, k - 1)]
                la.append(loop_of(f, Ra[i])[uvl].uv.copy())
                lb.append(loop_of(f, Rb[i])[uvl].uv.copy())
            uvA.append(la)
            uvB.append(lb)
        bay_info.append({
            "fwd": fwd, "uvA": uvA, "uvB": uvB,
            "tA": arc_params([v.co for v in Ra]), "tB": arc_params([v.co for v in Rb]),
            "mats": [f.material_index for f in bay], "smooth": [f.smooth for f in bay],
        })

    rail_pos = {}
    for j, R in enumerate(R_list):
        for i, v in enumerate(R):
            rail_pos[v] = (j, i)

    # Ánh xạ đỉnh rail cũ -> đỉnh rail mới gần nhất theo tham số chiều dài cung
    old_t = [arc_params([v.co for v in R]) for R in R_list]
    new_t = [arc_params(p) for p in new_pts]

    def map_idx(j, i):
        if i <= 0:
            return 0
        if i >= k:
            return n
        t = old_t[j][i]
        return min(range(n + 1), key=lambda x: abs(new_t[j][x] - t))

    def key_of(j, x):
        if x == 0:
            return ("O", R_list[j][0])
        if x == n:
            return ("O", R_list[j][-1])
        return ("N", j, x)

    cap_info = []
    for cf, cid in zip(caps_f, cap_ids):
        L = [l.vert for l in cf.loops]
        s = next((i for i, v in enumerate(L) if v not in rail_pos), None)
        if s is None:
            return None
        L = L[s:] + L[:s]
        keys = []
        i = 0
        while i < len(L):
            v = L[i]
            if v not in rail_pos:
                keys.append(("O", v))
                i += 1
                continue
            j, idx = rail_pos[v]
            R = R_list[j]
            run_f = 1
            while i + run_f < len(L) and idx + run_f <= k and L[i + run_f] == R[idx + run_f]:
                run_f += 1
            run_b = 1
            while i + run_b < len(L) and idx - run_b >= 0 and L[i + run_b] == R[idx - run_b]:
                run_b += 1
            if run_f >= 2 and run_f >= run_b:
                xa, xb = map_idx(j, idx), map_idx(j, idx + run_f - 1)
                keys.extend(key_of(j, x) for x in range(xa, xb + 1))
                i += run_f
            elif run_b >= 2:
                xa, xb = map_idx(j, idx - run_b + 1), map_idx(j, idx)
                keys.extend(key_of(j, x) for x in range(xb, xa - 1, -1))
                i += run_b
            elif idx in (0, k):
                keys.append(("O", v))
                i += 1
            else:
                return None
        # bỏ đỉnh trùng liên tiếp (khi nhiều đỉnh cũ dồn về cùng 1 đỉnh mới)
        clean = []
        for kk in keys:
            if not clean or clean[-1] != kk:
                clean.append(kk)
        while len(clean) > 1 and clean[0] == clean[-1]:
            clean.pop()
        if len(clean) < 3:
            clean = None   # ô bị thu thành 1 cạnh -> bỏ mặt suy biến
        elif len(set(clean)) != len(clean):
            return None
        cap_info.append({
            "keys": clean,
            "uv": [{l.vert: l[uvl].uv.copy() for l in cf.loops} for uvl in uv_layers],
            "mat": cf.material_index, "smooth": cf.smooth,
            "aff": aff_maps.get(cf) or cap_aff.get(cid),
            "id": cid,
        })

    del_faces = set(f for b in bays_f for f in b) | set(caps_f)
    for f in del_faces:
        aff_maps.pop(f, None)
    bmesh.ops.delete(bm, geom=list(del_faces), context='FACES_ONLY')
    for R in R_list:
        if k == 1:
            e = edge_between(R[0], R[1])
            if e is not None and not e.link_faces:
                bm.edges.remove(e)
        else:
            for v in R[1:-1]:
                if v.is_valid:
                    bm.verts.remove(v)

    new_R = []
    for j, R in enumerate(R_list):
        pts = new_pts[j]
        R[0].co = pts[0]
        R[-1].co = pts[-1]
        mids = [bm.verts.new(p) for p in pts[1:-1]]
        new_R.append([R[0]] + mids + [R[-1]])

    for j, info in enumerate(bay_info):
        Na = new_R[j]
        Nb = new_R[(j + 1) % m]
        sA = arc_params([v.co for v in Na])
        sB = arc_params([v.co for v in Nb])
        for i in range(n):
            if info["fwd"]:
                quad = [Na[i], Na[i + 1], Nb[i + 1], Nb[i]]
            else:
                quad = [Na[i], Nb[i], Nb[i + 1], Na[i + 1]]
            try:
                f = bm.faces.new(quad)
            except ValueError:
                continue
            src = min(k - 1, int((i + 0.5) * k / n))
            f.material_index = info["mats"][src]
            f.smooth = info["smooth"][src]
            if uv_layers:
                where = {Na[i]: ("A", i), Na[i + 1]: ("A", i + 1), Nb[i]: ("B", i), Nb[i + 1]: ("B", i + 1)}
                for l in f.loops:
                    side, idx = where[l.vert]
                    for li, uvl in enumerate(uv_layers):
                        if side == "A":
                            l[uvl].uv = interp_uv(info["uvA"][li], info["tA"], sA[idx])
                        else:
                            l[uvl].uv = interp_uv(info["uvB"][li], info["tB"], sB[idx])

    new_rail_verts = set(v for R in new_R for v in R)
    for ci in cap_info:
        cap_now[ci["id"]] = None
        if ci["keys"] is None:
            continue
        seq = [kk[1] if kk[0] == "O" else new_R[kk[1]][kk[2]] for kk in ci["keys"]]
        try:
            f = bm.faces.new(seq)
        except ValueError:
            continue
        f.material_index = ci["mat"]
        f.smooth = ci["smooth"]
        cap_now[ci["id"]] = f
        cap_aff[ci["id"]] = ci["aff"]
        for li, uvl in enumerate(uv_layers):
            for l in f.loops:
                uv = None
                if l.vert in new_rail_verts and ci["aff"] is not None:
                    uv = affine_uv(ci["aff"], l.vert.co, li)
                if uv is None:
                    uv = ci["uv"][li].get(l.vert)
                if uv is not None:
                    l[uvl].uv = uv
    return new_R


def unbevel_strips(bm, R_list, geoms, uv_layers, aff_maps):
    """Thu các rail về cạnh sắc (weld từng rail về góc C) và ngoại suy UV.
    Rail chung đỉnh nhau (góc khối) được gom về cùng 1 điểm. Trả về đỉnh còn lại của từng rail."""
    all_v = set(v for R in R_list for v in R)
    sig_map = {}
    for v in all_v:
        for f in v.link_faces:
            aff = aff_maps.get(f)
            if aff is None:
                continue
            sig = frozenset(x for x in f.verts if x not in all_v)
            if sig and sig not in sig_map:
                sig_map[sig] = aff

    targetmap = {}
    keep = {}
    for verts, ris in group_rails(R_list):
        C = group_corner([R_list[r] for r in ris], [geoms[r] for r in ris])
        if len(ris) > 1:
            radius = 2.0 * max((v.co - C).length for v in verts)
            verts |= enclosed_patch(verts, all_v, radius, C)
        target = R_list[ris[0]][0]
        for v in verts:
            v.co = C.copy()
            if v != target:
                targetmap[v] = target
        for r in ris:
            keep[r] = target
    if targetmap:
        bmesh.ops.weld_verts(bm, targetmap=targetmap)
    survivors = [keep[r] for r in range(len(R_list))]
    sset = set(survivors)
    if uv_layers:
        for v in sset:
            if not v.is_valid:
                continue
            for l in v.link_loops:
                aff = sig_map.get(frozenset(x for x in l.face.verts if x not in sset))
                if aff is None:
                    continue
                for li, uvl in enumerate(uv_layers):
                    uv = affine_uv(aff, v.co, li)
                    if uv is not None:
                        l[uvl].uv = uv
    return survivors


def is_zero_size(data, prm):
    """Độ rộng đã về 0 (từ 1 bevel có độ rộng) -> các đỉnh của mặt cắt nằm chồng lên nhau."""
    return data["size"] > 1e-9 and prm["size"] <= data["size"] * 1e-4


def collapsed_groups(paths, seeds, extra):
    """Các nhóm đỉnh đang chồng lên nhau tại 1 điểm: list (đỉnh, điểm).
    paths: [(đỉnh mặt cắt, độ rộng gốc)]; seeds: chỉ số mặt cắt được phép hàn; extra: các đỉnh khác vừa bị dời."""
    group_of = {}
    groups = []

    def add(run, C, tol):
        # kéo theo đỉnh vừa dời, nối liền và cũng nằm đúng điểm này (góc khối bo nhiều cạnh)
        verts = dict.fromkeys(run)
        stack = list(run)
        while stack:
            for e in stack.pop().link_edges:
                for w in e.verts:
                    if w not in verts and w in extra and (w.co - C).length <= tol:
                        verts[w] = None
                        stack.append(w)
        hit = sorted({group_of[v] for v in verts if v in group_of})
        g = hit[0] if hit else len(groups)
        if not hit:
            groups.append(({}, C))
        for h in hit[1:]:
            for v in groups[h][0]:
                group_of[v] = g
            groups[g][0].update(groups[h][0])
            groups[h] = ({}, C)
        groups[g][0].update(verts)
        for v in verts:
            group_of[v] = g

    for i in seeds:
        path, span = paths[i]
        if any(not v.is_valid for v in path):
            continue
        # cả mặt cắt thường về 1 điểm; dải khác nằm đè lên thì có thể chỉ 1 đoạn của nó chồng nhau
        j = 0
        while j < len(path):
            C = path[j].co.copy()
            tol = max(2e-4 * span, 1e-6 * max(map(abs, C)), 1e-7)
            k = j + 1
            while k < len(path) and (path[k].co - C).length <= tol:
                k += 1
            if k - j >= 2:
                add(path[j:k], C, tol)
            j = k
    return [(list(vs), C) for vs, C in groups if vs]


def average_weld_uv(group_of, uv_layers, fan_faces=()):
    """Trước khi hàn: các góc mặt sắp nhập làm 1 thì lấy UV trung bình, để quạt tam giác không bị rách trên UV."""
    faces = dict.fromkeys(f for v in group_of for f in v.link_faces)
    merging = {}    # mặt -> {nhóm: [loop]}
    fans = set()    # mặt 4 cạnh sắp thành tam giác + tam giác quạt có sẵn
    for f in faces:
        by = {}
        rest = 0
        for l in f.loops:
            g = group_of.get(l.vert)
            if g is None:
                rest += 1
            else:
                by.setdefault(g, []).append(l)
        if rest + len(by) < 3:
            continue        # mặt này mất hẳn
        old_fan = f in fan_faces
        by = {g: ls for g, ls in by.items() if len(ls) > 1 or old_fan}
        if by:
            merging[f] = by
            if rest == 2 and (len(f.verts) == 4 or old_fan):
                fans.add(f)
    for uvl in uv_layers:
        done = set()
        for f, by in merging.items():
            for g, ls in by.items():
                if (f, g) in done:
                    continue
                done.add((f, g))
                cluster = list(ls)
                stack = [f] if f in fans else []
                while stack:
                    cur = stack.pop()
                    for l in cur.loops:
                        a, b = l, l.link_loop_next
                        if (group_of.get(a.vert) == g) == (group_of.get(b.vert) == g):
                            continue
                        for m in l.edge.link_loops:
                            nf = m.face
                            if nf not in fans or (nf, g) in done or g not in merging[nf]:
                                continue
                            c, d = m, m.link_loop_next
                            if c.vert != a.vert:
                                c, d = d, c
                            if (c[uvl].uv - a[uvl].uv).length > 1e-5 or (d[uvl].uv - b[uvl].uv).length > 1e-5:
                                continue
                            done.add((nf, g))
                            cluster.extend(merging[nf][g])
                            stack.append(nf)
                uvs = [l[uvl].uv.copy() for l in cluster]
                mean = sum(uvs[1:], uvs[0]) / len(uvs)
                for l in cluster:
                    l[uvl].uv = mean


def new_between(R, new_rails):
    """Đỉnh mới mà các rail vừa dựng lại chèn vào giữa 2 đỉnh liền nhau của R: [(a, [đỉnh mới], b)]."""
    out = []
    pos = {v: i for i, v in enumerate(R)}
    for N in new_rails:
        a, b = N[0], N[-1]
        if len(N) > 2 and a in pos and b in pos and abs(pos[a] - pos[b]) == 1:
            out.append((a, N[1:-1], b) if pos[a] < pos[b] else (b, N[-2:0:-1], a))
    return out


def weld_groups(bm, groups, uv_layers, fan_faces=()):
    """Hàn mỗi nhóm đỉnh thành 1 đỉnh. fan_faces: các tam giác quạt có sẵn. Trả về {đỉnh cũ: đỉnh còn lại}."""
    group_of = {v: g for g, (vs, _) in enumerate(groups) for v in vs}
    if uv_layers:
        average_weld_uv(group_of, uv_layers, fan_faces)
    keep = {}
    targetmap = {}
    for vs, C in groups:
        vs[0].co = C
        for v in vs:
            keep[v] = vs[0]
            if v != vs[0]:
                targetmap[v] = vs[0]
    bmesh.ops.weld_verts(bm, targetmap=targetmap)
    return keep


def apply_chain(bm, chain, C, n, shape):
    """Bo lại 1 chuỗi đỉnh phẳng (cung tròn trên N-gon). shape(n) = toạ độ mặt cắt n cạnh.
    Trả về (chuỗi mới, cảnh báo)."""
    warn = ""
    ends = shape(1)
    if len(chain) == 1 and (ends[0] - C).length < 1e-7 and (ends[1] - C).length < 1e-7:
        n = 0       # góc sắc, độ rộng 0 -> để nguyên
    if n <= 0:
        if len(chain) == 1:
            chain[0].co = C.copy()
            return chain, warn
        keep = max(chain, key=lambda v: len(v.link_edges))
        for v in chain:
            if v == keep:
                continue
            if len(v.link_edges) != 2:
                return chain, "Có đỉnh của cung nối thêm cạnh khác, không thu về góc sắc được"
        for v in list(chain):
            if v == keep:
                continue
            bmesh.utils.vert_collapse_edge(v, v.link_edges[0])
        keep.co = C.copy()
        return [keep], warn

    if len(chain) == 1:
        v = chain[0]
        nbs = [other_vert(e, v) for e in v.link_edges]
        if len(nbs) != 2:
            return chain, "Đỉnh không nằm trên đường viền đơn"
        _, a = bmesh.utils.edge_split(edge_between(v, nbs[0]), v, 0.5)
        _, b = bmesh.utils.edge_split(edge_between(v, nbs[1]), v, 0.5)
        # Sắp lại theo hướng A -> B
        if (a.co - ends[0]).length_squared > (b.co - ends[0]).length_squared:
            a, b = b, a
        chain = [a, v, b]

    while len(chain) - 1 > n:
        mid = (len(chain) - 1) * 0.5
        cands = [i for i in range(1, len(chain) - 1) if len(chain[i].link_edges) == 2]
        if not cands:
            warn = "Cung có đỉnh nối thêm cạnh khác, không giảm số cạnh được"
            break
        i = min(cands, key=lambda c: abs(c - mid))
        v = chain[i]
        bmesh.utils.vert_collapse_edge(v, v.link_edges[0])
        chain.pop(i)

    j = 0
    while len(chain) - 1 < n:
        m = len(chain) - 1
        idx = j % m
        e = edge_between(chain[idx], chain[idx + 1])
        _, nv = bmesh.utils.edge_split(e, chain[idx], 0.5)
        chain.insert(idx + 1, nv)
        j += 2

    for v, p in zip(chain, shape(len(chain) - 1)):
        v.co = p
    return chain, warn


def target_segments(it, prm):
    if prm["use_segments"] or it["k"] == 0:
        return max(0, prm["segments"])
    return it["k"]


def changes_topology(data, prm):
    """Thông số này có làm thêm / bớt đỉnh không (False = chỉ dời đỉnh)."""
    for st in data["strips"]:
        if st["rails"]:
            it = data["rails"][st["rails"][0]]
            n = target_segments(it, prm)
            if n != it["k"] and (n == 0 or st["caps"] is not None):
                return True
    return any(target_segments(it, prm) != it["k"] for it in data["chains"])


def sum_moves(ds):
    """Cộng các quãng dời khác hướng; cùng hướng thì chỉ lấy quãng dài nhất."""
    acc = []
    for d in sorted(ds, key=lambda t: -t.length_squared):
        if d.length_squared == 0.0:
            continue
        if any(abs(d.normalized().dot(o.normalized())) > 0.9 for o in acc):
            continue
        acc.append(d)
    out = Vector((0.0, 0.0, 0.0))
    for d in acc:
        out += d
    return out


def end_positions(data, prm, refs):
    """Vị trí mới của 2 đầu + góc sắc của từng mặt cắt: list (A, B, C)."""
    items = data["rails"] + data["chains"]

    def affected(it):
        return it["sel"] or (prm["whole"] and it["kind"] == "RAIL" and it["strip"] is not None and not it["inside"])

    base = data["size"]
    size = max(0.0, prm["size"])
    movers = set()
    for it in items:
        if affected(it):
            movers.add(it["verts"][0])
            movers.add(it["verts"][-1])

    def room(limits):
        # đỉnh chặn đường cũng đang trượt tới thì mỗi bên chỉ được đi một nửa
        return min((gap * (0.49 if i in movers else 0.98) for i, gap in limits), default=float("inf"))

    moves = []
    shared = {}     # đỉnh đầu rail -> các quãng dời
    for it, R in zip(items, refs):
        if not affected(it):
            moves.append(None)
            continue
        w0, wk = it["w0"], it["wk"]
        if prm["relative"] and base > 1e-9 and w0 + wk > 1e-9:
            f = size / base
            nw0, nwk = w0 * f, wk * f
        else:
            nw0, nwk = size * it["s0"], size * it["sk"]
        if prm["clamp"]:
            nw0 = min(nw0, w0 + room(it["lim0"]))
            nwk = min(nwk, wk + room(it["limk"]))
        da = it["d0"] * (w0 - nw0)
        db = it["dk"] * (wk - nwk)
        if w0 > 1e-9 and nw0 < w0:
            da = da + it["r0"] * (1.0 - nw0 / w0)
        if wk > 1e-9 and nwk < wk:
            db = db + it["rk"] * (1.0 - nwk / wk)
        moves.append((da, db))
        if it["kind"] == "RAIL":
            shared.setdefault(it["verts"][0], []).append(da)
            shared.setdefault(it["verts"][-1], []).append(db)

    # 1 đỉnh là đầu của 2 rail (góc khối bo 3 cạnh): 2 quãng dời theo 2 viền khác nhau -> cộng lại
    total = {vi: sum_moves(ds) for vi, ds in shared.items()}

    zero = Vector((0.0, 0.0, 0.0))
    out = []
    for it, R, mv in zip(items, refs, moves):
        own_a, own_b = mv if mv is not None else (zero, zero)
        da, db = own_a, own_b
        if it["kind"] == "RAIL":
            da = total.get(it["verts"][0], zero)
            db = total.get(it["verts"][-1], zero)
        # phần dời do rail kia gây ra kéo theo cả góc sắc của rail này
        extra = ((da - own_a) + (db - own_b)) * 0.5
        out.append((R[0].co + da, R[-1].co + db, it["C"] + extra))
    return out, [affected(it) for it in items]


def apply_rebevel(bm, data, prm, log=None, weld=False):
    """
    prm: size, segments, use_segments, tension, whole, relative, clamp
    log: dict nhận toạ độ / UV cũ của những gì bị sửa khi chỉ dời đỉnh (xem revert_moves).
    weld: độ rộng = 0 thì hàn các đỉnh chồng nhau thành 1 (lúc đang kéo thì chưa, để còn kéo ngược ra).
    Trả về danh sách cảnh báo.
    """
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    V = bm.verts
    FS = bm.faces
    uv_layers = list(bm.loops.layers.uv.values())
    warnings = []

    rails = data["rails"]
    strips = data["strips"]
    chains = data["chains"]
    items = rails + chains
    weld = weld and is_zero_size(data, prm)
    topo = changes_topology(data, prm)

    # Toạ độ gốc & điểm mới (tính trước mọi thay đổi topology)
    refs = [[V[i] for i in it["verts"]] for it in items]
    orig = [[v.co.copy() for v in R] for R in refs]
    patch_refs = {id(pt): ([V[i] for i in pt["rim"]], [V[i] for i in pt["inner"]]) for pt in data["patches"]}
    ends, affected = end_positions(data, prm, refs)
    paths = [(R, it["w0"] + it["wk"]) for it, R in zip(items, refs)]    # mặt cắt sau khi áp dụng
    patch_moved = set()
    new_rails = []      # rail vừa dựng lại khi đổi số cạnh

    def pts_for(idx, n):
        A, B, C = ends[idx]
        t0 = data["tension"]
        return fit_shape(orig[idx], items[idx]["C"], C, A, B, n, prm["tension"] if affected[idx] else t0, t0)

    # Bản đồ UV affine của các mặt quanh vùng thay đổi
    aff_maps = {}
    old_co = {}
    if uv_layers:
        all_item_verts = set(v for idx, R in enumerate(refs) if topo or affected[idx] for v in R)
        for v in all_item_verts:
            old_co[v] = v.co.copy()
            for f in v.link_faces:
                if f not in aff_maps:
                    aff_maps[f] = build_face_affine(f, uv_layers, all_item_verts)

    moved = set()
    # tam giác quạt là 1 phần của dải bevel: UV đi theo dải như các ô 4 cạnh, không ngoại suy riêng từng tam giác
    fan_faces = set(FS[i] for idx, it in enumerate(rails) if affected[idx] for i in it["fans"])
    keep_uv_faces = set(fan_faces)
    sel_paths = []
    sharp_paths = []
    rail_done = set()

    # 1a) Unbevel (0 cạnh): thu mọi dải trong 1 lần
    flat = [st for st in strips if st["rails"] and target_segments(rails[st["rails"][0]], prm) == 0]
    if flat:
        ridx = [i for st in flat for i in st["rails"]]
        ridx += [i for i, it in enumerate(rails) if it["strip"] is None]
        keep = dict(zip(ridx, unbevel_strips(bm, [refs[i] for i in ridx], [rails[i] for i in ridx],
                                             uv_layers, aff_maps)))
        aff_maps = {f: m for f, m in aff_maps.items() if f.is_valid}
        rail_done.update(ridx)
        for st in flat:
            seq = [keep[i] for i in st["rails"] if keep[i].is_valid]
            if st["closed"] and seq:
                seq = seq + [seq[0]]
            sharp_paths.append(seq)

    # 1b) Các dải cần đổi số cạnh. Lấy tham chiếu mặt trước, vì dựng lại 1 dải là chỉ số mặt đổi hết.
    cap_now = {}
    cap_aff = {}
    jobs = []
    for st in strips:
        ridx = st["rails"]
        if not ridx:
            continue
        n = target_segments(rails[ridx[0]], prm)
        if n == rails[ridx[0]]["k"] or n == 0:
            continue
        if st["caps"] is None:
            warnings.append("Không đổi được số cạnh: " + (st["reason"] or "dải bevel phức tạp"))
            continue
        jobs.append((st, n, [[FS[fi] for fi in b] for b in st["bays"]]))
        cap_now.update((fi, FS[fi]) for fi in st["caps"])
    for st, n, bays_f in jobs:
        ridx = st["rails"]
        R_list = [refs[i] for i in ridx]
        cap_ids = [fi for fi in st["caps"] if cap_now[fi] is not None]
        cur_caps = [cap_now[fi] for fi in cap_ids]
        if any(not v.is_valid for R in R_list for v in R) or \
                any(not f.is_valid for b in bays_f for f in b) or any(not f.is_valid for f in cur_caps):
            warnings.append("Không đổi được số cạnh: 2 dải bevel nằm chồng lên nhau")
            continue
        new_pts = [pts_for(i, n) for i in ridx]
        new_R = rebuild_strip(bm, R_list, bays_f, cur_caps, st["closed"], new_pts, n, uv_layers,
                              aff_maps, cap_ids, cap_now, cap_aff)
        if new_R is None:
            warnings.append("Không đổi được số cạnh: mặt hông không hợp lệ")
            continue
        aff_maps = {f: m for f, m in aff_maps.items() if f.is_valid}
        for i, R in zip(ridx, new_R):
            paths[i] = (R, paths[i][1])
            new_rails.append(R)
            moved.add(R[0])
            moved.add(R[-1])
            if rails[i]["sel"]:
                sel_paths.append(R)
        rail_done.update(ridx)

    # 2) Rail chỉ di chuyển đỉnh (giữ topology)
    for idx, it in enumerate(rails):
        if idx in rail_done:
            continue
        R = refs[idx]
        if any(not v.is_valid for v in R):
            warnings.append("Có đường cắt nằm chồng lên dải khác, đã bỏ qua")
            continue
        n = target_segments(it, prm)
        if n != it["k"] and it["strip"] is None:
            warnings.append("Không đổi được số cạnh cho rail nằm chồng lên dải khác")
        extra_v = new_between(R, new_rails) if new_rails else []
        if affected[idx]:
            pts = pts_for(idx, it["k"])
            rset = set(R)
            for i in range(len(R) - 1):
                e = edge_between(R[i], R[i + 1])
                if e is None:
                    continue
                for f in e.link_faces:
                    if len(f.verts) == 4 and sum(1 for x in f.verts if x in rset) == 2:
                        keep_uv_faces.add(f)
            for v, p in zip(R, pts):
                if v.co == p:
                    continue
                if log is not None and not topo:
                    log["co"].setdefault(v.index, v.co.copy())
                v.co = p
                moved.add(v)
            for a, vs, c in extra_v:    # đỉnh dải kia vừa thêm vào giữa rail này thì đi theo rail này
                for j, v in enumerate(vs):
                    v.co = a.co.lerp(c.co, (j + 1) / (len(vs) + 1))
                    moved.add(v)
        if extra_v:
            ins = {a: vs for a, vs, _ in extra_v}
            R = [x for v in R for x in [v] + ins.get(v, [])]
            paths[idx] = (R, paths[idx][1])
        if it["sel"]:
            sel_paths.append(R)

    # 2b) Miếng bo ở góc khối co / dãn cùng tỉ lệ với viền của nó
    rail_start = {v: p for R, co in zip(refs, orig) for v, p in zip(R, co)}
    busy = set(v for idx, R in enumerate(refs) if affected[idx] for v in R)
    for pt in data["patches"] if not flat else ():
        rim = patch_refs[id(pt)][0]
        inner = patch_refs[id(pt)][1]
        C = pt["C"]
        if any(not v.is_valid for v in rim + inner) or any(v in busy for v in inner):
            continue
        pairs = [(v.co, rail_start[v]) for v in rim]
        if all(a == b for a, b in pairs):
            continue
        ratios = [(a - C).length / (b - C).length for a, b in pairs if (b - C).length > 1e-9]
        f = sum(ratios) / len(ratios)
        for v in inner:
            if log is not None and not topo:
                log["co"].setdefault(v.index, v.co.copy())
            v.co = C + (v.co - C) * f
            patch_moved.add(v)
            keep_uv_faces.update(v.link_faces)

    # 3) Chuỗi đỉnh phẳng
    base = len(rails)
    for ci, it in enumerate(chains):
        idx = base + ci
        chain = list(refs[idx])
        if any(not v.is_valid for v in chain):
            continue
        n = target_segments(it, prm)
        if log is not None and not topo:
            for v in chain:
                log["co"].setdefault(v.index, v.co.copy())
        new_chain, warn = apply_chain(bm, chain, it["C"], n, lambda m, i=idx: pts_for(i, m))
        if warn:
            warnings.append(warn)
        paths[idx] = (new_chain, paths[idx][1])
        for v in new_chain:
            moved.add(v)
        sel_paths.append(new_chain)

    # 4) UV cho các đỉnh đã di chuyển / tạo mới
    if uv_layers:
        for v in moved:
            if not v.is_valid:
                continue
            p_old = old_co.get(v)
            if p_old is not None and p_old == v.co:
                continue
            for l in v.link_loops:
                f = l.face
                if f in keep_uv_faces:
                    continue
                aff = aff_maps.get(f)
                if aff is None:
                    continue
                for li, uvl in enumerate(uv_layers):
                    uv = affine_uv(aff, v.co, li)
                    if uv is None:
                        continue
                    cur = l[uvl]
                    if log is not None and not topo:
                        log["uv"].append((f.index, list(f.loops).index(l), li, cur.uv.copy()))
                    if p_old is not None:
                        # dời theo đúng phần chênh lệch để UV không nhảy trên mặt có UV bị méo
                        uv0 = affine_uv(aff, p_old, li)
                        uv = cur.uv + (uv - uv0)
                    cur.uv = uv

    # 4b) Độ rộng = 0: hàn thật các đỉnh chồng nhau, chọn sẵn các cạnh sắc vừa có
    welded = False
    if weld:
        groups = collapsed_groups(paths, [i for i, a in enumerate(affected) if a], patch_moved | moved)
        if groups:
            welded = True
            keep = weld_groups(bm, groups, uv_layers, fan_faces)
            sel_paths = [list(dict.fromkeys(keep.get(v, v) for v in path)) for path in sel_paths]
            for st in strips:
                seq = [keep.get(paths[i][0][0]) for i in st["rails"]]
                if st["closed"] and seq:
                    seq.append(seq[0])
                sharp_paths.extend([a, b] for a, b in zip(seq, seq[1:]) if a is not None and b is not None and a != b)

    # 5) Chọn lại kết quả. Chỉ dời đỉnh và không mở rộng -> để nguyên vùng chọn của user.
    if topo or welded or data.get("expand"):
        for v in bm.verts:
            v.select = False
        for e in bm.edges:
            e.select = False
        for f in bm.faces:
            f.select = False
        for path in sel_paths + sharp_paths:
            path = [v for v in path if v.is_valid]
            for v in path:
                v.select = True
            for a, b in zip(path, path[1:]):
                e = edge_between(a, b)
                if e is not None:
                    e.select = True
        if data.get("sel_faces"):
            near = set(f for p in sel_paths for v in p if v.is_valid for f in v.link_faces)
            for f in near:
                if all(v.select for v in f.verts):
                    f.select = True
        bm.select_flush_mode()
    bm.normal_update()

    out = []
    for w in warnings:
        if w not in out:
            out.append(w)
    return out


def revert_moves(bm, log):
    """Trả lại toạ độ + UV đã ghi trong log (chỉ dùng khi topology chưa đổi)."""
    if log["co"]:
        bm.verts.ensure_lookup_table()
        for i, co in log["co"].items():
            bm.verts[i].co = co
    if log["uv"]:
        bm.faces.ensure_lookup_table()
        uv_layers = list(bm.loops.layers.uv.values())
        for fi, pos, li, uv in reversed(log["uv"]):
            bm.faces[fi].loops[pos][uv_layers[li]].uv = uv
    log["co"].clear()
    log["uv"].clear()


# =====================================================================
# HUD
# =====================================================================

def draw_rebevel_hud(op, _context):
    try:
        font_id = 0
        ui = bpy.context.preferences.system.ui_scale
        if bpy.app.version >= (4, 0, 0):
            blf.size(font_id, int(14 * ui))
        else:
            blf.size(font_id, int(14 * ui), 72)
        # Tránh thanh công cụ bên trái và chữ thống kê (View Length) ở góc dưới
        x = int(24 * ui)
        area = bpy.context.area
        if area is not None:
            x += max((r.width for r in area.regions if r.type == 'TOOLS' and r.width > 1), default=0)
        y = int(135 * ui)
        lh = int(22 * ui)

        lines = []
        for w in getattr(op, "_warnings", [])[:2]:
            lines.append(((1.0, 0.45, 0.35, 1.0), "(!) " + w))
        lines.append(((0.85, 0.85, 0.85, 1.0),
                      "[Kéo chuột] Độ rộng  [Shift] Chậm  [Lăn chuột / +-] Số cạnh  [P] Độ căng  "
                      "[U] Unbevel  [A] Hết mặt cắt  [S] Toàn dải  [V] Tương đối  [C] Chặn chồng  [R] Reset  [N] Bevel gốc"))
        seg_txt = (f"{op.segments}" if op.use_segments else "giữ nguyên")
        if op.use_segments and op.segments == 0:
            seg_txt = "0 (UNBEVEL)"
        zero = is_zero_size(op._data, op._params()) and not (op.use_segments and op.segments == 0)
        size_note = " (click = hàn thành 1 đỉnh)" if zero else (" (tương đối)" if op.relative else "")
        lines.append(((1.0, 0.85, 0.3, 1.0),
                      f"Độ rộng: {op.size:.4f}{size_note}   |   "
                      f"Số cạnh: {seg_txt}   |   Độ căng: {op.tension:.2f}{'  << đang chỉnh' if getattr(op, '_adjust', '') == 'TENSION' else ''}"))
        scope = "HẾT MẶT CẮT" if op.auto_expand else "CHỈ CẠNH ĐÃ CHỌN"
        if op.whole_strip:
            scope += " + TOÀN DẢI"
        nr = getattr(op, "_num_rails", 0)
        nc = getattr(op, "_num_chains", 0)
        lines.append(((0.35, 0.95, 0.65, 1.0),
                      f"ReBevel  |  {nr} đường cắt, {nc} cung phẳng  |  Phạm vi: {scope}  |  "
                      f"Chặn chồng: {'Bật' if op.clamp_overlap else 'Tắt'}"))

        blf.enable(font_id, blf.SHADOW)
        if bpy.app.version >= (4, 0, 0):
            blf.shadow(font_id, 3, 0.0, 0.0, 0.0, 0.85)
        for i, (col, txt) in enumerate(lines):
            blf.color(font_id, *col)
            blf.position(font_id, x, y + i * lh, 0)
            blf.draw(font_id, txt)
        blf.disable(font_id, blf.SHADOW)
    except Exception:
        pass


# =====================================================================
# OPERATOR
# =====================================================================

class MESH_OT_rebevel(bpy.types.Operator):
    bl_idname = "mesh.rebevel"
    bl_label = "Interactive ReBevel"
    bl_description = ("ReBevel dải bevel có sẵn (Alt + B): chọn đường cắt ngang / vòng dọc của bevel, "
                      "hoặc các đỉnh cung bo trên mặt phẳng rồi kéo chuột đổi độ rộng, lăn chuột đổi số cạnh")
    bl_options = {'REGISTER', 'UNDO'}

    size: FloatProperty(
        name="Độ rộng (Size)",
        description="Độ rộng bevel mới (khoảng cách từ góc sắc tới mép bevel)",
        default=0.05, min=0.0, soft_max=10.0, subtype='DISTANCE', unit='LENGTH',
    )
    use_segments: BoolProperty(
        name="Đổi số cạnh",
        description="Bật để đổi số cạnh của bevel (áp dụng cho cả dải chứa đường cắt đã chọn)",
        default=False,
    )
    segments: IntProperty(
        name="Số cạnh (Segments)",
        description="Số cạnh bevel (0 = unbevel về góc sắc)",
        default=2, min=0, max=64,
    )
    tension: FloatProperty(
        name="Độ căng (Tension)",
        description="Hình dạng mặt cắt: 0.5 = tròn, 0.25 = vát phẳng, 1 = vuông, 0 = lõm",
        default=0.5, min=0.0, max=1.0,
    )
    whole_strip: BoolProperty(
        name="Toàn dải bevel",
        description="Áp dụng độ rộng cho toàn bộ dải bevel thay vì chỉ các đường cắt đã chọn (Phím S)",
        default=False,
    )
    relative: BoolProperty(
        name="Tương đối (giữ tỉ lệ)",
        description="Giữ tỉ lệ độ rộng giữa các đường cắt (bevel biến thiên). Tắt = mọi đường cắt cùng độ rộng (Phím V)",
        default=True,
    )
    clamp_overlap: BoolProperty(
        name="Chặn chồng lấn",
        description="Không cho mép bevel trượt vượt qua đỉnh lưới kế bên (Phím C)",
        default=True,
    )
    auto_expand: BoolProperty(
        name="Tự mở rộng mặt cắt",
        description="Tắt: chỉ co / dãn đúng các cạnh đã chọn. Bật: tự mở rộng ra hết bề rộng bevel (Phím A)",
        default=False, options={'SKIP_SAVE'},
    )

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and context.mode == 'EDIT_MESH'

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.prop(self, "size")
        row = col.row(align=True)
        row.prop(self, "use_segments", text="")
        sub = row.row(align=True)
        sub.active = self.use_segments
        sub.prop(self, "segments")
        col.prop(self, "tension", slider=True)
        col = layout.column(align=True)
        col.prop(self, "whole_strip")
        col.prop(self, "relative")
        col.prop(self, "clamp_overlap")
        col.prop(self, "auto_expand")

    # ---------------------------------------------------------------
    def _params(self):
        return {
            "size": self.size,
            "segments": self.segments,
            "use_segments": self.use_segments,
            "tension": self.tension,
            "whole": self.whole_strip,
            "relative": self.relative,
            "clamp": self.clamp_overlap,
        }

    def execute(self, context):
        me = context.active_object.data
        bm = bmesh.from_edit_mesh(me)
        data = analyze_rebevel(bm, self.auto_expand)
        if data is None:
            self.report({'WARNING'}, "Không tìm thấy dải bevel / cung bo hợp lệ trong vùng chọn.")
            return {'CANCELLED'}
        try:
            warns = apply_rebevel(bm, data, self._params(), weld=True)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, f"ReBevel lỗi: {ex}")
            return {'CANCELLED'}
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
        if warns:
            self.report({'WARNING'}, warns[0])
        return {'FINISHED'}

    def _restore_bm(self, context):
        """Đưa lưới về lúc vừa bấm Alt+B. Chưa thêm / bớt đỉnh thì chỉ trả lại toạ độ + UV đã sửa."""
        obj = context.active_object
        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        if not self._topo_dirty:
            revert_moves(bm, self._log)
            return me, bm
        mode = set(bm.select_mode)
        bm.clear()
        if self._backup.shape_keys is not None:
            bm.from_mesh(self._backup, use_shape_key=True, shape_key_index=obj.active_shape_key_index)
        else:
            bm.from_mesh(self._backup)
        bm.select_mode = mode
        self._topo_dirty = False
        self._log = {"co": {}, "uv": []}
        return me, bm

    def _make_backup(self, context):
        """Bản sao lưới gốc (kèm shape key), chỉ cần khi đổi số cạnh."""
        if self._backup is None:
            obj = context.active_object
            obj.update_from_editmode()
            self._backup = obj.data.copy()
            self._backup.name = "_rebevel_backup"

    def _free_backup(self):
        if getattr(self, "_backup", None) is not None:
            key = self._backup.shape_keys
            bpy.data.meshes.remove(self._backup)
            self._backup = None
            try:
                if key is not None and key.users == 0:
                    bpy.data.batch_remove([key])
            except ReferenceError:
                pass

    def _update(self, context):
        was_dirty = self._topo_dirty
        me, bm = self._restore_bm(context)
        prm = self._params()
        topo = changes_topology(self._data, prm)
        if topo:
            self._make_backup(context)
            bm = bmesh.from_edit_mesh(me)
        self._topo_dirty = topo
        try:
            self._warnings = apply_rebevel(bm, self._data, prm, None if topo else self._log)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            me, bm = self._restore_bm(context)
            self._warnings = [f"Lỗi khi ReBevel ({ex}) - đã giữ nguyên lưới gốc"]
            topo = True
        rebuilt = topo or was_dirty
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=rebuilt)

    def _weld_zero(self, context):
        """Xác nhận lúc độ rộng = 0: làm lại từ lưới gốc và hàn các đỉnh chồng nhau thành 1."""
        prm = self._params()
        if not is_zero_size(self._data, prm) or (prm["use_segments"] and prm["segments"] == 0):
            return
        me, bm = self._restore_bm(context)
        n0 = len(bm.verts)
        self._topo_dirty = True
        failed = None
        try:
            # Hàn là bước cuối: có lỗi thì lưới vẫn y như đang thấy trên màn hình, chỉ là chưa hàn.
            # Không sao lưu mesh ở đây, vì thêm / xoá data-block làm Ctrl+Z phải nạp lại cả scene.
            apply_rebevel(bm, self._data, prm, weld=True)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            failed = ex
        n1 = len(bm.verts)
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)
        if failed is not None:
            self.report({'WARNING'}, f"Không hàn được các đỉnh chồng nhau: {failed}")
        elif n1 < n0:
            self.report({'INFO'}, f"ReBevel: độ rộng 0 -> đã hàn các đỉnh chồng nhau (bớt {n0 - n1} đỉnh)")

    def _reanalyze(self, context):
        me, bm = self._restore_bm(context)
        self._restore_selection(bm)
        data = analyze_rebevel(bm, self.auto_expand)
        if data is not None:
            self._data = data
            self._num_rails = data["num_sel_rails"]
            self._num_chains = data["num_chains"]
        return data is not None

    def _restore_selection(self, bm):
        """Trả lại vùng chọn của user (chế độ mở rộng có đổi vùng chọn để thấy rail nào bị ảnh hưởng)."""
        if not self._data.get("expand"):
            return
        # Bỏ chọn hết trước rồi mới chọn lại: bỏ chọn 1 mặt là Blender bỏ luôn cạnh của mặt đó
        seqs = (bm.verts, bm.edges, bm.faces)
        for seq in seqs:
            for x in seq:
                x.select = False
        for seq, keep in zip(seqs, self._sel):
            seq.ensure_lookup_table()
            for i in keep:
                seq[i].select = True
        bm.select_flush_mode()

    def _cancel_changes(self, context):
        me, bm = self._restore_bm(context)
        self._restore_selection(bm)
        bmesh.update_edit_mesh(me, loop_triangles=True, destructive=True)

    @staticmethod
    def _view(context):
        area = context.area
        if area is None or area.type != 'VIEW_3D':
            return None, None
        if context.region is not None and context.region.type == 'WINDOW' and context.region_data is not None:
            return context.region, context.region_data
        for r in area.regions:
            if r.type == 'WINDOW':
                return r, area.spaces.active.region_3d
        return None, None

    def _view_key(self, context):
        rv3d = self._view(context)[1]
        return None if rv3d is None else [x for row in rv3d.perspective_matrix for x in row]

    def _pixel_size(self, context):
        obj = context.active_object
        region, rv3d = self._view(context)
        if region is None or rv3d is None:
            return max(self.size, 0.01) * 0.005
        center = obj.matrix_world @ self._data["center"]
        mx = region.width * 0.5
        my = region.height * 0.5
        p1 = view3d_utils.region_2d_to_location_3d(region, rv3d, (mx, my), center)
        p2 = view3d_utils.region_2d_to_location_3d(region, rv3d, (mx + 1.0, my), center)
        sc = obj.matrix_world.to_scale()
        s = (abs(sc.x) + abs(sc.y) + abs(sc.z)) / 3.0 or 1.0
        return max((p2 - p1).length / s, 1e-7)

    def _rebase(self, event):
        """Lấy vị trí chuột hiện tại làm mốc mới (không đổi thông số -> lưới không nhảy)."""
        self._start_x = event.mouse_x
        self._base_size = self.size
        self._base_tension = self.tension

    def _cleanup(self, context):
        if getattr(self, "_draw_handle", None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self._draw_handle, 'WINDOW')
            self._draw_handle = None
        self._free_backup()
        if context.area:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    def invoke(self, context, event):
        self._draw_handle = None
        self._backup = None
        self._warnings = []
        self._adjust = 'SIZE'
        self._topo_dirty = False
        self._log = {"co": {}, "uv": []}
        self._view_changed = False

        me = context.active_object.data
        bm = bmesh.from_edit_mesh(me)
        data = analyze_rebevel(bm, self.auto_expand)
        if data is None:
            if any(e.select for e in bm.edges):
                self.report({'INFO'}, "Không phát hiện dải bevel có sẵn → chuyển sang Bevel gốc của Blender")
                if bpy.app.version >= (4, 0, 0):
                    bpy.ops.mesh.bevel('INVOKE_DEFAULT', affect='EDGES')
                else:
                    bpy.ops.mesh.bevel('INVOKE_DEFAULT', vertex_only=False)
                return {'CANCELLED'}
            self.report({'WARNING'}, "Hãy chọn đường cắt ngang / vòng dọc của dải bevel, hoặc các đỉnh cung bo trên mặt phẳng.")
            return {'CANCELLED'}

        self._sel = (set(v.index for v in bm.verts if v.select),
                     set(e.index for e in bm.edges if e.select),
                     set(f.index for f in bm.faces if f.select))
        self._data = data
        self._num_rails = data["num_sel_rails"]
        self._num_chains = data["num_chains"]

        all_sharp = all(it["k"] == 0 for it in data["chains"]) and not data["rails"]
        self.size = data["size"]
        self.segments = data["segments"]
        self.use_segments = False
        self.tension = data["tension"]
        self.whole_strip = False
        self._detected = (self.size, self.segments, self.tension)
        self._prev_segments = max(1, self.segments)
        if all_sharp:
            self.segments = max(1, self.segments)

        # Chưa kéo chuột thì chưa đụng tới lưới
        self._px = self._pixel_size(context)
        self._view_mat = self._view_key(context)
        self._rebase(event)

        self._draw_handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_rebevel_hud, (self, context), 'WINDOW', 'POST_PIXEL')
        context.window_manager.modal_handler_add(self)
        if context.area:
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if context.area:
            context.area.tag_redraw()
        et = event.type
        ev = event.value

        if et in {'MIDDLEMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM', 'MOUSEROTATE'} or et.startswith('NDOF'):
            self._view_changed = True
            return {'PASS_THROUGH'}

        if et in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'SPACE'} and ev == 'PRESS':
            self._weld_zero(context)
            self._cleanup(context)
            return {'FINISHED'}

        if et in {'RIGHTMOUSE', 'ESC'} and ev == 'PRESS':
            self._cancel_changes(context)
            self._cleanup(context)
            return {'CANCELLED'}

        if et in {'LEFT_SHIFT', 'RIGHT_SHIFT'} and ev in {'PRESS', 'RELEASE'}:
            self._rebase(event)
            return {'RUNNING_MODAL'}

        if et == 'MOUSEMOVE':
            # Vừa xoay / zoom view xong: chuột đã ở chỗ khác -> đặt lại mốc, không tính quãng đó là kéo
            view = self._view_key(context)
            if self._view_changed or view != self._view_mat:
                self._view_changed = False
                self._view_mat = view
                self._px = self._pixel_size(context)
                self._rebase(event)
                return {'RUNNING_MODAL'}
            dx = event.mouse_x - self._start_x
            fine = 0.1 if event.shift else 1.0
            if self._adjust == 'TENSION':
                self.tension = max(0.0, min(1.0, self._base_tension + dx * 0.0025 * fine))
            else:
                self.size = max(0.0, self._base_size + dx * self._px * fine)
            self._update(context)
            return {'RUNNING_MODAL'}

        if ev != 'PRESS':
            return {'RUNNING_MODAL'}

        changed = True
        if et in {'WHEELUPMOUSE', 'NUMPAD_PLUS', 'PAGE_UP', 'EQUAL'}:
            if not self.use_segments:
                self.use_segments = True
            self.segments = min(64, self.segments + 1)
        elif et in {'WHEELDOWNMOUSE', 'NUMPAD_MINUS', 'PAGE_DOWN', 'MINUS'}:
            if not self.use_segments:
                self.use_segments = True
            self.segments = max(0, self.segments - 1)
        elif et == 'U':
            self.use_segments = True
            if self.segments > 0:
                self._prev_segments = self.segments
                self.segments = 0
            else:
                self.segments = max(1, self._prev_segments)
        elif et == 'P':
            self._adjust = 'SIZE' if self._adjust == 'TENSION' else 'TENSION'
            self._rebase(event)
            changed = False
        elif et == 'S':
            self.whole_strip = not self.whole_strip
        elif et == 'V':
            self.relative = not self.relative
        elif et == 'C':
            self.clamp_overlap = not self.clamp_overlap
        elif et == 'A':
            # Đổi phạm vi thì độ rộng đo được cũng đổi -> giữ nguyên tỉ lệ đang co / dãn
            ratio = self.size / self._data["size"] if self._data["size"] > 1e-9 else 1.0
            segs, tens = self._data["segments"], self._data["tension"]
            self.auto_expand = not self.auto_expand
            if self._reanalyze(context):
                d = self._data
                self.size = d["size"] * ratio
                self.segments = max(0, min(64, self.segments + d["segments"] - segs)) if self.segments else 0
                self.tension = max(0.0, min(1.0, self.tension + d["tension"] - tens))
                self._detected = (d["size"], d["segments"], d["tension"])
                self._rebase(event)
            else:
                self.auto_expand = not self.auto_expand
                self._reanalyze(context)
        elif et == 'R':
            self.size, self.segments, self.tension = self._detected
            self.use_segments = False
            self._rebase(event)
        elif et == 'N':
            self._cancel_changes(context)
            self._cleanup(context)
            if bpy.app.version >= (4, 0, 0):
                bpy.ops.mesh.bevel('INVOKE_DEFAULT', affect='EDGES')
            else:
                bpy.ops.mesh.bevel('INVOKE_DEFAULT', vertex_only=False)
            return {'CANCELLED'}
        else:
            changed = False

        if changed:
            self._update(context)
        return {'RUNNING_MODAL'}


# =====================================================================
# PREFERENCES & KEYMAP
# =====================================================================

class REBEVEL_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    def draw(self, context):
        layout = self.layout
        box = layout.box()
        box.label(text="Tùy chỉnh phím tắt ReBevel (Mặc định: Alt + B):", icon='KEYINGSET')

        wm = context.window_manager
        kc = wm.keyconfigs.user
        if kc:
            km = kc.keymaps.get('Mesh')
            if km:
                for kmi in km.keymap_items:
                    if kmi.idname == MESH_OT_rebevel.bl_idname:
                        row = box.row(align=True)
                        row.prop(kmi, "active", text="")
                        row.prop(kmi, "type", text="Phím", full_event=True)
                        break


def menu_func_edges(self, context):
    self.layout.separator()
    self.layout.operator(MESH_OT_rebevel.bl_idname, text="Interactive ReBevel (Unbevel/Bevel)", icon='MOD_BEVEL')


classes = (
    MESH_OT_rebevel,
    REBEVEL_AddonPreferences,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.VIEW3D_MT_edit_mesh_edges.append(menu_func_edges)

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name='Mesh', space_type='EMPTY')
        kmi = km.keymap_items.new(
            MESH_OT_rebevel.bl_idname,
            type='B',
            value='PRESS',
            alt=True,
        )
        ADDON_KEYMAPS.append((km, kmi))


def unregister():
    for km, kmi in ADDON_KEYMAPS:
        km.keymap_items.remove(kmi)
    ADDON_KEYMAPS.clear()

    bpy.types.VIEW3D_MT_edit_mesh_edges.remove(menu_func_edges)

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
