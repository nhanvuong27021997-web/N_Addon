"""Giữ các miếng đã Break không dính lại.

Break đánh dấu cạnh cắt bằng thuộc tính ẩn `.uvsk_cut`. Sau mỗi lần dời bằng lệnh của Blender (G, snap...), nếu 2 bên đường cắt
lại trùng khít từng bit thì Blender và mọi addon khác sẽ coi chúng là 1 miếng. Ở đây cho 1 bên lệch đi vài bit float
(khoảng 0.002 pixel ở map 4K). Chống dính (keep_split) đang bật thì nhường hẳn cho nó.
"""

import time
import traceback

import bmesh
import bpy
from bpy.app.handlers import persistent

from . import core, keep_split, store
from .ops_transform import island_mode

TICK = 0.12
_WELD = ("weld", "stitch", "merge", "remove_doubles", "sew")       # lệnh cố ý hàn điểm: bỏ dấu Break chứ không tách lại


class _State:
    dirty = 0.0
    undone = False
    last_op = 0


def enabled():
    return store.get("guard", True) and not keep_split.is_on()


def stuck_edges(me, wide):
    """Cạnh đã Break mà UV 2 bên đang trùng nhau: [(số thứ tự cạnh, số đầu trùng)]."""
    bm = bmesh.from_edit_mesh(me)
    cut, uv = bm.edges.layers.bool.get(core.CUT), bm.loops.layers.uv.active
    if cut is None or uv is None:
        return []
    out = []
    for i, e in enumerate(bm.edges):
        if not e[cut]:
            continue
        loops = e.link_loops
        if len(loops) != 2:
            continue
        a, b = loops
        na, nb = a.link_loop_next, b.link_loop_next
        if a.vert is not b.vert:
            b, nb = nb, b
        n = 0
        for x, y in ((a[uv].uv, b[uv].uv), (na[uv].uv, nb[uv].uv)):
            lim = 1.05e-4 if wide else max(abs(x[0]), abs(x[1]), 0.25) * 1.79e-7
            n += abs(x[0] - y[0]) <= lim and abs(x[1] - y[1]) <= lim
        if n:
            out.append((i, n))
    return out


def check(context, ops=()):
    """1 lượt kiểm tra mọi mesh đang Edit. ops: tên các lệnh vừa chạy. Trả về số mesh đã sửa."""
    wide = island_mode(context)
    welded = any(w in op.lower() for op in ops for w in _WELD)
    fixed = 0
    for ob in list(context.objects_in_mode_unique_data):
        if ob.type != 'MESH':
            continue
        hit = stuck_edges(ob.data, wide)
        if not hit:
            continue
        if welded:
            bm = bmesh.from_edit_mesh(ob.data)
            bm.edges.ensure_lookup_table()
            cut = bm.edges.layers.bool.get(core.CUT)
            for i, n in hit:
                if n == 2:
                    bm.edges[i][cut] = False
            hit = []
        if hit:
            d = core.read(context, ob)
            if d is not None and core.part(d, wide):
                core.write_uv(d, apart=False)
                core.update(d)
                fixed += 1
    return fixed


def _new_ops(wm):
    names, newest = [], 0
    for op in reversed(list(wm.operators)[-10:]):
        ptr = op.as_pointer()
        newest = newest or ptr
        if ptr == _State.last_op:
            break
        names.append(op.bl_idname)
    _State.last_op = newest
    return names


def _auto():
    if not _State.dirty or not enabled():
        return
    wm = bpy.context.window_manager
    if wm is None or not len(wm.windows):
        return
    if any(len(getattr(win, "modal_operators", ())) for win in wm.windows) and time.perf_counter() - _State.dirty < 0.4:
        return                                          # đang kéo chuột thì chờ
    win = next((w for w in wm.windows if w.view_layer.objects.active and w.view_layer.objects.active.mode == 'EDIT'), None)
    _State.dirty = 0.0
    undone, _State.undone = _State.undone, False
    ops = _new_ops(wm)
    if win is None:
        return
    with bpy.context.temp_override(window=win):
        if check(bpy.context, () if undone else ops):
            for area in win.screen.areas:
                if area.type in {'IMAGE_EDITOR', 'VIEW_3D'}:
                    area.tag_redraw()


def _tick():
    try:
        _auto()
    except Exception:
        traceback.print_exc()
        _State.dirty = 0.0
        return 2.0
    return TICK


@persistent
def _on_depsgraph(_scene, depsgraph):
    for u in depsgraph.updates:
        if u.is_updated_geometry and isinstance(u.id, bpy.types.Mesh):
            _State.dirty = time.perf_counter()
            return


@persistent
def _on_undo(*_args):
    _State.undone = True
    _State.dirty = time.perf_counter()


_HANDLERS = (("depsgraph_update_post", _on_depsgraph), ("undo_post", _on_undo), ("redo_post", _on_undo))


def start():
    bpy.types.WindowManager.uvsk_guard = bpy.props.BoolProperty(
        name="Giữ Break không dính lại",
        description="Khi Chống dính đang tắt: sau khi dời, 2 miếng trùng khít nhau ở đường đã Break thì tự lệch vài phần nghìn pixel",
        get=lambda self: store.get("guard", True), set=lambda self, v: store.put("guard", v))
    for name, fn in _HANDLERS:
        getattr(bpy.app.handlers, name).append(fn)
    if not bpy.app.background:
        bpy.app.timers.register(_tick, first_interval=TICK, persistent=True)


def stop():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    for name, fn in _HANDLERS:
        handlers = getattr(bpy.app.handlers, name)
        if fn in handlers:
            handlers.remove(fn)
    del bpy.types.WindowManager.uvsk_guard
