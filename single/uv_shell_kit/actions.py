"""Danh sách mọi lệnh có thể gán phím tắt. Nút trên bảng, menu và phím đều lấy lệnh + tham số từ đây nên luôn chạy giống hệt nhau."""

from collections import namedtuple

# where: 'UV' = chỉ có nghĩa trong UV Editor, 'ALL' = cả 3D View, 'OBJECT' = cả 3D View lẫn Object Mode
Action = namedtuple("Action", "id tab text op props where")

ACTIONS, BY_ID = [], {}


def _add(tab, rows):
    for name, text, op, props, *where in rows:
        a = Action(name, tab, text, "uv.uvsk_" + op, props, where[0] if where else 'ALL')
        ACTIONS.append(a)
        BY_ID[name] = a


_add('MOVE', (
    ("break", "Break", "break", {}),
    ("break_move", "Break + kéo", "break_move", {}, 'UV'),
    ("stitch", "Stitch", "stitch", {}),
    ("seam_border", "Seam theo viền", "seam_border", {}),
    ("move_l", "Dời sang trái", "move", {"direction": (-1.0, 0.0)}),
    ("move_r", "Dời sang phải", "move", {"direction": (1.0, 0.0)}),
    ("move_u", "Dời lên", "move", {"direction": (0.0, 1.0)}),
    ("move_d", "Dời xuống", "move", {"direction": (0.0, -1.0)}),
    ("to_tile", "Về ô 0-1", "to_tile", {"tile": (0, 0)}),
    ("rotate_l", "Xoay trái", "rotate", {"clockwise": False}),
    ("rotate_r", "Xoay phải", "rotate", {"clockwise": True}),
    ("flip_u", "Lật U", "flip", {"axis": 'U', "only_flipped": False}),
    ("flip_v", "Lật V", "flip", {"axis": 'V', "only_flipped": False}),
    ("flip_fix", "Sửa ngược", "flip", {"axis": 'U', "only_flipped": True}),
    ("split", "Chống dính", "split_toggle", {}, 'UV'),
))
_add('ALIGN', (
    ("edges_u", "Cạnh: cùng U", "align_edges", {"axis": 'U'}),
    ("edges_v", "Cạnh: cùng V", "align_edges", {"axis": 'V'}),
    ("edges_auto", "Cạnh: tự động", "align_edges", {"axis": 'AUTO'}),
    ("align_l", "Căn trái", "align", {"where": 'L'}),
    ("align_r", "Căn phải", "align", {"where": 'R'}),
    ("align_t", "Căn trên", "align", {"where": 'T'}),
    ("align_b", "Căn dưới", "align", {"where": 'B'}),
    ("align_c", "Căn vào tâm", "align", {"where": 'C'}),
    ("align_cu", "Căn giữa U", "align", {"where": 'CU'}),
    ("align_cv", "Căn giữa V", "align", {"where": 'CV'}),
    ("align_lt", "Góc trên trái", "align", {"where": 'LT'}),
    ("align_rt", "Góc trên phải", "align", {"where": 'RT'}),
    ("align_lb", "Góc dưới trái", "align", {"where": 'LB'}),
    ("align_rb", "Góc dưới phải", "align", {"where": 'RB'}),
    ("straighten", "Xoay thẳng", "straighten", {}),
    ("world_orient", "World Orient", "world_orient", {}),
    ("random", "Ngẫu nhiên", "random", {}),
))
_add('SHAPE', (
    ("unwrap", "Unwrap", "unwrap", {}),
    ("relax", "Relax", "relax", {}),
    ("along_u", "Along U", "along", {"axis": 'U'}),
    ("along_v", "Along V", "along", {"axis": 'V'}),
    ("quadrify", "Quadrify", "quadrify", {}),
    ("quad_edge", "Quad ống theo cạnh", "quadrify_edge", {}),
    ("normalize", "Normalize", "normalize", {}),
    ("circular", "Circular", "circular", {}),
    ("reshape", "Reshape", "reshape", {}),
    ("offset", "Offset: kéo chuột", "offset", {"drag": True}),
    ("offset_in", "Offset: co vào", "offset", {"inward": True}),
    ("offset_out", "Offset: dãn ra", "offset", {"inward": False}),
))
_add('STACK', (
    ("copy", "Copy miếng UV", "copy", {}),
    ("paste", "Dán chồng lên", "paste", {"place": 'OVER'}),
    ("paste_stay", "Dán, giữ chỗ", "paste", {"place": 'STAY'}),
    ("stack_select", "Xem trước chồng", "stack_select", {}),
    ("stack", "Chồng", "stack", {}),
    ("shift_overlap", "Dời chồng sang ô", "shift_overlap", {}),
))
_add('TD', (
    ("td_get", "Đo TD", "td_get", {"pick": False}),
    ("td_pick", "Lấy mẫu TD", "td_get", {"pick": True}),
    ("td_set", "Đặt TD", "td_set", {}),
    ("td_half", "TD chia đôi", "td_scale", {"factor": 0.5}),
    ("td_double", "TD gấp đôi", "td_scale", {"factor": 2.0}),
    ("td_off", "Miếng lệch TD", "select_shells", {"kind": 'TD', "how": 'SET'}),
))
_add('PACK', (
    ("pack_insert", "Chèn vào chỗ trống", "pack", {"size": 'KEEP'}, 'OBJECT'),
    ("pack_fill", "Pack đầy vùng", "pack", {"size": 'FILL'}, 'OBJECT'),
    ("pack_box", "Vẽ / sửa khung pack", "pack_box", {"action": 'DRAW'}, 'UV'),
    ("pack_box_off", "Xóa khung pack", "pack_box", {"action": 'CLEAR'}, 'UV'),
    ("group_set", "Gộp group mới", "pack_group", {"action": 'SET'}),
    ("group_add", "Thêm vào group đang chọn", "pack_group", {"action": 'ADD'}),
    ("group_clear", "Bỏ ra", "pack_group", {"action": 'CLEAR'}),
    ("group_select", "Chọn group", "pack_group", {"action": 'SELECT'}),
    ("group_delete", "Xóa group đang chọn", "pack_group", {"action": 'DELETE'}),
    ("group_show", "Hiện / tắt màu group", "group_show", {}),
))
_add('SELECT', (
    ("loop", "Loop", "select_run", {"kind": 'LOOP'}),
    ("ring", "Ring", "select_run", {"kind": 'RING'}),
    ("linked", "Trọn miếng", "select_shells", {"kind": 'LINKED'}),
    ("similar", "Giống nhau", "select_shells", {"kind": 'SIMILAR'}),
    ("overlap", "Chồng nhau", "select_shells", {"kind": 'OVERLAP'}),
    ("flipped", "Bị ngược", "select_shells", {"kind": 'FLIPPED'}),
    ("stretch", "Mặt bị méo", "select_faces", {"kind": 'STRETCH'}),
    ("zero", "Mặt dẹp", "select_faces", {"kind": 'ZERO'}),
    ("border", "Viền miếng", "select_edges", {"kind": 'BORDER'}),
    ("seams", "Seam", "select_edges", {"kind": 'SEAM'}),
    ("isolate", "Cô lập / Hiện lại", "isolate", {}),
    ("pick", "Miếng dưới chuột", "pick_linked", {"pick": True, "deselect": False}, 'UV'),
    ("pick_off", "Bỏ miếng dưới chuột", "pick_linked", {"pick": True, "deselect": True}, 'UV'),
    ("pick_more", "Lan cả miếng", "pick_linked", {"pick": False, "deselect": False}, 'UV'),
    ("bake_preview", "Bake: xem trước", "bake_preview", {"pick": 'MOVE'}, 'OBJECT'),
    ("bake_move", "Bake: dời UV chồng", "bake_move", {}, 'OBJECT'),
    ("bake_restore", "Bake: trả về", "bake_restore", {"only_selected": False}, 'OBJECT'),
))
_add('TRIM', (
    ("trim_v", "Fit theo chiều cao", "trim_fit", {"axis": 'V'}),
    ("trim_u", "Fit theo chiều rộng", "trim_fit", {"axis": 'U'}),
    ("trim_save", "Lưu mẫu mới", "trim_save", {"replace": False}),
))
_add('CHANNEL', (
    ("channel_next", "Kênh UV kế tiếp", "channel_go", {"index": -1, "step": 1}, 'OBJECT'),
    ("channel_prev", "Kênh UV trước đó", "channel_go", {"index": -1, "step": -1}, 'OBJECT'),
    *((f"channel_{i + 1}", f"Kênh UV {i + 1}", "channel_go", {"index": i}, 'OBJECT') for i in range(4)),
))

# phím có sẵn; người dùng đổi / xóa được
DEFAULTS = {"break": {"type": 'Y'}, "pick": {"type": 'L'}, "pick_off": {"type": 'L', "shift": True}, "pick_more": {"type": 'L', "ctrl": True}}


def button(layout, name, text=None, icon='NONE', **more):
    """Nút chạy lệnh name; phần còn lại của tham số lấy theo cài đặt trên bảng lúc bấm."""
    a = BY_ID[name]
    op = layout.operator(a.op, text=a.text if text is None else text, icon=icon, **more)
    for k, v in a.props.items():
        setattr(op, k, v)
    return op
