"""Copy / Paste và Chồng miếng UV theo cấu trúc lưới, nhận cả miếng lật."""

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty

from . import core
from .core import Base, EditBase
from .twins import Net, Walk

_clip = []                                              # [Walk] các miếng đã copy, sống tới khi tắt Blender


def selected(d):
    return np.nonzero(d.pick)[0].tolist()


class UVSK_OT_copy(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_copy"
    bl_label = "Copy miếng UV"
    bl_description = "Nhớ UV của các miếng đang chọn để dán sang miếng khác cùng cấu trúc lưới, kể cả object khác hoặc file khác"
    bl_options = {'REGISTER'}

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        _clip.clear()
        for d in got[0]:
            net = Net(d)
            _clip.extend(Walk(net, s) for s in selected(d))
        self.report({'INFO'}, f"Đã copy {len(_clip)} miếng")
        return {'FINISHED'}


class UVSK_OT_paste(Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_paste"
    bl_label = "Paste miếng UV"
    bl_description = ("Dán UV đã copy vào các miếng đang chọn. Tự nhận cấu trúc lưới nên miếng đang xoay, méo hay bị lật vẫn dán khớp. "
                      "Nhiều miếng thì miếng nào dán vào đúng miếng giống nó nhất")

    place: EnumProperty(name="Đặt", default='OVER', items=(
        ('OVER', "Chồng đúng chỗ", "Nằm trùng khít lên miếng đã copy"),
        ('STAY', "Giữ chỗ cũ", "Chỉ lấy hình dạng, miếng vẫn ở chỗ đang đứng")))
    flipped: BoolProperty(name="Nhận cả miếng lật", default=True,
                          description="Miếng là bản soi gương của miếng đã copy cũng dán được (UV của nó sẽ ngược chiều)")

    def execute(self, context):
        if not _clip:
            self.report({'WARNING'}, "Chưa copy miếng nào")
            return {'CANCELLED'}
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots, count, _ = got
        done = mirrored = 0
        for d in shots:
            net, best = Net(d), {}
            shells = selected(d)
            for walk in _clip:
                for s, pair in walk.best(net, shells, (1, -1) if self.flipped else (1,)).items():
                    key = (round(pair.error, 3), pair.far)
                    if s not in best or key < best[s][0]:
                        best[s] = key, walk, pair
            for s, (_key, walk, pair) in best.items():
                uv = walk.net.uv[walk.corners]
                if self.place == 'STAY':
                    old = d.uv[pair.at]
                    uv = uv + (old.min(0) + old.max(0) - uv.min(0) - uv.max(0)) * 0.5
                d.uv[pair.at] = uv
                done += 1
                mirrored += pair.mirrored
        if not done:
            self.report({'WARNING'}, "Không miếng nào đang chọn có cùng cấu trúc lưới với miếng đã copy")
            return {'CANCELLED'}
        text = f"Đã dán {done} miếng" + (f" ({mirrored} miếng lật)" if mirrored else "")
        if done < count:
            text += f", bỏ qua {count - done} miếng khác cấu trúc lưới"
        return self.finish(context, shots, text)


class _Stack:
    """Phần chung của Xem trước và Chồng."""
    panel = {"flipped": "stack_flipped", "same_size": "stack_same_size", "shape": "stack_shape"}

    flipped: BoolProperty(name="Nhận cả miếng lật", default=True, description="Chồng cả miếng là bản soi gương của miếng mẫu")
    same_size: BoolProperty(name="Chỉ miếng cùng cỡ", default=True, description="Cỡ thật ngoài 3D lệch không quá 5%")
    shape: FloatProperty(name="Cho phép khác hình", default=0.05, min=0.0, max=1.0, subtype='FACTOR',
                         description="Chiều dài cạnh 3D được lệch tối đa bao nhiêu so với miếng mẫu")

    def pairs(self, context, shots, only_selected):
        """[(Walk của miếng mẫu, object mẫu, miếng mẫu, {(object, miếng): Pair})].
        Mẫu là miếng chứa mặt active, không có thì miếng đang chọn đầu tiên của mỗi loại."""
        nets = [Net(d) for d in shots]
        todo = []
        for i, d in enumerate(shots):
            own = int(d.shell[d.active]) if d.active >= 0 and d.ob == context.active_object else -1
            todo += [(s != own, i, s) for s in selected(d)]
        todo = [(i, s) for _o, i, s in sorted(todo)]
        taken, out = set(), []
        for key in todo:
            if key in taken:
                continue
            i, s = key
            taken.add(key)
            walk = Walk(nets[i], s)
            kind = [(j, x) for j, net in enumerate(nets) for x in np.nonzero(net.sign == walk.sign)[0].tolist()]
            rest = [k for k in kind if k not in taken]
            inside = [k for k in rest if shots[k[0]].pick[k[1]]]
            if only_selected and inside:                # đã chọn sẵn vài miếng cùng loại: chỉ chồng trong số đó
                rest = inside
            hit = {}
            for j, net in enumerate(nets):
                shells = [x for k, x in rest if k == j]
                if shells:
                    for x, pair in walk.best(net, shells, (1, -1) if self.flipped else (1,)).items():
                        if pair.error <= self.shape and (not self.same_size or abs(pair.ratio - 1.0) <= 0.05):
                            hit[j, x] = pair
            taken |= set(hit)
            out.append((walk, i, s, hit))
        return out


class UVSK_OT_stack_select(_Stack, EditBase, bpy.types.Operator):
    bl_idname = "uv.uvsk_stack_select"
    bl_label = "Xem miếng chồng được"
    bl_description = "Chọn 1 miếng làm mẫu rồi bấm: chọn luôn mọi miếng chồng được lên nó (kể cả miếng lật) để xem trước, chưa dời gì"

    def execute(self, context):
        shots = self.shots(context)
        if not shots:
            return {'CANCELLED'}
        if core.nothing_selected(shots) or not core.pick_shells(shots)[0]:
            self.report({'WARNING'}, "Hãy chọn 1 miếng làm mẫu")
            return {'CANCELLED'}
        groups = self.pairs(context, shots, False)
        masks = [np.append(d.pick, False)[d.shell] for d in shots]
        count = mirrored = 0
        for _walk, _i, _s, hit in groups:
            for (j, x), pair in hit.items():
                masks[j] |= shots[j].shell == x
                count += 1
                mirrored += pair.mirrored
        if len(groups) == 1:                            # nhớ miếng mẫu bằng mặt active để nút Chồng biết chồng lên đâu
            walk, i, _s, _hit = groups[0]
            bm = bmesh.from_edit_mesh(shots[i].me)
            bm.faces.ensure_lookup_table()
            bm.faces.active = bm.faces[walk.seed]
            if context.view_layer.objects.active != shots[i].ob:
                context.view_layer.objects.active = shots[i].ob
        core.select_faces(context, shots, masks)
        self.report({'INFO'}, f"Có {count} miếng chồng được" + (f", trong đó {mirrored} miếng lật" if mirrored else "") if count
                    else "Không có miếng nào khác giống miếng mẫu")
        return {'FINISHED'}


class UVSK_OT_stack(_Stack, Base, bpy.types.Operator):
    bl_idname = "uv.uvsk_stack"
    bl_label = "Chồng miếng giống nhau"
    bl_description = ("Chồng các miếng giống nhau lên miếng mẫu (miếng có mặt active). Chỉ chọn 1 miếng thì lấy mọi miếng giống nó, "
                      "chọn nhiều miếng thì chỉ chồng các miếng đang chọn. Nhận cả miếng lật")

    def execute(self, context):
        got = self.begin(context)
        if not got:
            return {'CANCELLED'}
        shots = got[0]
        count = mirrored = 0
        for walk, _i, _s, hit in self.pairs(context, shots, context.mode == 'EDIT_MESH'):
            for (j, _x), pair in hit.items():
                shots[j].uv[pair.at] = walk.net.uv[walk.corners]
                count += 1
                mirrored += pair.mirrored
        if not count:
            self.report({'WARNING'}, "Không có miếng nào khác giống miếng đang chọn")
            return {'CANCELLED'}
        return self.finish(context, shots, f"Đã chồng {count} miếng" + (f" ({mirrored} miếng lật)" if mirrored else ""))


classes = (UVSK_OT_copy, UVSK_OT_paste, UVSK_OT_stack_select, UVSK_OT_stack)
