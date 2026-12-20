"""UV Shell Kit: bộ công cụ UV theo miếng (shell) cho hardsurface / bake.

Tự viết lại theo hành vi của UniV, Zen UV và Mio3 UV (đều GPL-3.0-or-later), không dùng code của các addon đó.
Mọi tên đăng ký với Blender đều có tiền tố riêng `uvsk` nên cài chung với addon gốc và với N_Addons được.
"""

bl_info = {
    "name": "UV Shell Kit",
    "author": "Nhan",
    "version": (1, 4, 0),
    "blender": (4, 5, 0),
    "location": "UV Editor > Sidebar (N) > UV Shell Kit, 3D View > Sidebar (N) > UV Shell Kit",
    "description": "Break không dính, Unwrap, Along U/V, Align, Offset viền, Quadrify (cả ống dây theo cạnh), Pack vào chỗ trống, group có màu, "
                   "Copy / Chồng miếng lật, Texel Density, Select, Trim, kênh UV, dời UV chồng khi bake. Phím tắt đặt được cho từng lệnh",
    "category": "UV",
}

import bpy

from . import (along, channel, groups, keep, keep_split, keys, offset, ops_select, ops_stack, ops_transform, ops_unwrap, overlap_bake, pack, quadrify, reshape,
               store, texel, trim, tube, ui)
from .ui import draw_uv_shell_kit_ui       # gọi từ bộ tổng

_op_modules = (ops_transform, ops_unwrap, along, quadrify, tube, reshape, offset, groups, pack, texel, ops_stack, ops_select, overlap_bake, trim, channel, keep_split, keys)
_groups = (("uvsk", ui.UVSK_PG_settings), ("uvsk_bake", overlap_bake.UVSK_PG_bake), ("uvsk_trim", trim.UVSK_PG_trim),
           ("uvsk_channel", channel.UVSK_PG_channel), ("uvsk_pack", pack.UVSK_PG_pack), ("uvsk_groups", groups.UVSK_PG_groups))
classes = (ui.UVSK_PG_settings, *(c for m in _op_modules for c in m.classes), *ui.classes)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    ops_transform.define_macro()
    for name, cls in _groups:
        setattr(bpy.types.Scene, name, bpy.props.PointerProperty(type=cls))
    store.load()
    ui.fix_old_units()
    bpy.app.timers.register(ui.fix_old_units)           # lúc bật addon Blender chưa cho đụng vào scene: làm lại ngay sau đó
    bpy.app.handlers.load_post.append(ui.fix_old_units)
    ui.add_menus()
    keys.sync()
    keep.start()
    keep_split.start()
    groups.start()
    pack.start()


def unregister():
    pack.stop()
    groups.stop()
    keep_split.stop()
    keep.stop()
    keys.clear()
    ui.remove_menus()
    bpy.app.handlers.load_post.remove(ui.fix_old_units)
    if bpy.app.timers.is_registered(ui.fix_old_units):
        bpy.app.timers.unregister(ui.fix_old_units)
    for name, _cls in _groups:
        delattr(bpy.types.Scene, name)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
