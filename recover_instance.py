bl_info = {
    "name": "Recover Applied Instances (Khôi phục Instance)",
    "author": "Gemini AI",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar (N) > Instance Recover",
    "description": "Khôi phục Instance cho các Object đã Apply Transform và xoay nhiều góc, hỗ trợ kích thước mm",
    "category": "Object",
}

import bpy
import numpy as np
from mathutils import Matrix, Vector, kdtree
import time


# =====================================================================
# CÁC HÀM TOÁN HỌC 3D (KABSCH SVD & PCA + KDTREE ICP)
# =====================================================================

def get_world_vertices(obj):
    """Lấy tọa độ đỉnh trong không gian World bằng float64 để giữ độ chính xác cấp độ micromet."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    local_co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", local_co)
    local_verts = local_co.astype(np.float64).reshape((n_verts, 3))

    mw = np.array(obj.matrix_world, dtype=np.float64)
    rot_scale = mw[:3, :3]
    trans = mw[:3, 3]

    world_verts = local_verts @ rot_scale.T + trans
    return local_verts, world_verts


def compute_shape_signature(centered_verts):
    """
    Tính đặc trưng hình học bất biến với phép xoay (Rotation-Invariant):
    - Bán kính trung bình bình phương (RMS Radius)
    - Hệ số tỷ lệ 3 trục quán tính chuẩn hóa (Normalized Eigenvalues)
    """
    n = len(centered_verts)
    if n == 0:
        return 0.0, np.zeros(3, dtype=np.float64)

    rms = np.sqrt(np.mean(np.sum(centered_verts ** 2, axis=1)))
    if rms < 1e-12:
        return 0.0, np.zeros(3, dtype=np.float64)

    norm_v = centered_verts / rms
    cov = (norm_v.T @ norm_v) / n
    evals = np.linalg.eigvalsh(cov)  # Luôn trả về thứ tự tăng dần
    return rms, evals


def solve_kabsch_with_scale(X, Y, allow_scale=True, allow_non_uniform=True, allow_mirror=True):
    """
    Tìm ma trận xoay R (3x3) và vector Scale S (3,) sao cho:
    Y ≈ (X * S) @ R.T
    Trong đó X, Y đã được đưa tâm về (0,0,0).
    """
    n = len(X)
    rms_x = np.sqrt(np.mean(np.sum(X ** 2, axis=1)))
    rms_y = np.sqrt(np.mean(np.sum(Y ** 2, axis=1)))

    if rms_x < 1e-12 or rms_y < 1e-12:
        return np.eye(3), np.ones(3), float('inf')

    # Chuẩn hóa về bán kính = 1.0 để tránh sai số số học với vật thể vài mm
    Xn = X / rms_x
    Yn = Y / rms_y

    # 1. Tìm ma trận xoay ban đầu qua SVD
    H = Xn.T @ Yn
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    det_r = np.linalg.det(R)
    is_mirrored = False
    if det_r < 0:
        if allow_mirror:
            is_mirrored = True
        else:
            Vt[2, :] *= -1
            R = Vt.T @ U.T

    # 2. Tính Scale
    if not allow_scale:
        scale_vec = np.ones(3, dtype=np.float64)
    elif not allow_non_uniform:
        s = rms_y / rms_x
        scale_vec = np.array([s, s, s], dtype=np.float64)
    else:
        # Xoay Y về hệ quy chiếu của X để đo tỷ lệ từng trục
        Y_in_X = Y @ R
        denom = np.sum(X ** 2, axis=0)
        numer = np.sum(X * Y_in_X, axis=0)
        uniform_s = rms_y / rms_x

        scale_vec = np.where(
            denom > (1e-10 * rms_x ** 2 * n),
            numer / np.maximum(denom, 1e-30),
            uniform_s
        )
        scale_vec = np.abs(scale_vec)

        # Tinh chỉnh lại R sau khi có Non-Uniform Scale
        X_scaled = X * scale_vec
        H2 = X_scaled.T @ Y
        U2, _, Vt2 = np.linalg.svd(H2)
        R = Vt2.T @ U2.T
        if np.linalg.det(R) < 0 and not allow_mirror:
            Vt2[2, :] *= -1
            R = Vt2.T @ U2.T

    # Nếu có đối xứng (Mirror), chuyển dấu âm sang Scale và giữ R là ma trận xoay thuần túy (det = +1)
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
        scale_vec[2] *= -1

    # 3. Tính sai số khoảng cách lớn nhất (Max Vertex Deviation) trong không gian World
    Y_pred = (X * scale_vec) @ R.T
    dists = np.linalg.norm(Y_pred - Y, axis=1)
    max_err = float(np.max(dists))

    return R, scale_vec, max_err


def align_scrambled_vertices(X, Y, rms_x, rms_y, tol_world, allow_scale, allow_mirror):
    """
    Hàm dự phòng khi thứ tự Vertex bị đảo lộn hoặc số lượng Vertex chênh lệch nhẹ:
    Sử dụng trục chính PCA + KDTree ICP.
    """
    if rms_x < 1e-12 or rms_y < 1e-12:
        return None, None, float('inf')

    s_uni = (rms_y / rms_x) if allow_scale else 1.0
    Xs = X * s_uni

    # Tính vector riêng (Eigenvectors) của ma trận hiệp phương sai
    cov_x = (Xs.T @ Xs) / len(Xs)
    cov_y = (Y.T @ Y) / len(Y)
    evals_x, evecs_x = np.linalg.eigh(cov_x)
    evals_y, evecs_y = np.linalg.eigh(cov_y)

    # Xây dựng KDTree trên Y
    kd = kdtree.KDTree(len(Y))
    for i, pt in enumerate(Y):
        kd.insert(pt.tolist(), i)
    kd.balance()

    # Tạo danh sách các ma trận xoay ứng viên từ 4 hướng trục chính PCA (+ 4 hướng Mirror nếu bật)
    sign_combos = [
        (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1),
        (-1, -1, -1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)
    ]

    candidate_rotations = []
    for signs in sign_combos:
        D = np.diag(signs)
        R_cand = evecs_y @ D @ evecs_x.T
        det = np.linalg.det(R_cand)
        if det < 0 and not allow_mirror:
            continue
        candidate_rotations.append(R_cand)

    # Nếu vật thể có tính đối xứng trụ (2 trị riêng gần bằng nhau, ví dụ ốc vít, bu-lông),
    # bổ sung thêm các góc xoay quanh trục chính
    ratios = np.abs(evals_x[1:] - evals_x[:-1]) / (np.max(evals_x) + 1e-12)
    if np.any(ratios < 0.05):
        axis_idx = 2 if ratios[0] < ratios[1] else 0
        base_R = candidate_rotations[0]
        axis_vec = evecs_y[:, axis_idx]
        for angle_deg in range(30, 360, 30):
            rad = np.deg2rad(angle_deg)
            rot_mat = np.array(Matrix.Rotation(rad, 3, Vector(axis_vec.tolist())), dtype=np.float64)
            candidate_rotations.append(rot_mat @ base_R)

    # Lấy mẫu tối đa 250 điểm để test nhanh các ứng viên
    step = max(1, len(Xs) // 250)
    Xs_sample = Xs[::step]

    best_R = None
    best_sample_err = float('inf')

    for R_cand in candidate_rotations:
        rotated_sample = Xs_sample @ R_cand.T
        max_d = 0.0
        for pt in rotated_sample:
            _, _, dist = kd.find(pt.tolist())
            if dist > max_d:
                max_d = dist
                if max_d > best_sample_err:
                    break
        if max_d < best_sample_err:
            best_sample_err = max_d
            best_R = R_cand

    if best_R is None:
        return None, None, float('inf')

    # Chạy 3 vòng lặp ICP (Iterative Closest Point) trên toàn bộ đỉnh để khóa chính xác góc xoay
    R_curr = best_R
    for _ in range(3):
        X_rot = Xs @ R_curr.T
        matched_Y = np.empty_like(Xs)
        for i, pt in enumerate(X_rot):
            co, idx, _ = kd.find(pt.tolist())
            matched_Y[i] = Y[idx]

        H = Xs.T @ matched_Y
        U, _, Vt = np.linalg.svd(H)
        R_curr = Vt.T @ U.T
        if np.linalg.det(R_curr) < 0 and not allow_mirror:
            Vt[2, :] *= -1
            R_curr = Vt.T @ U.T

    scale_vec = np.array([s_uni, s_uni, s_uni], dtype=np.float64)
    if np.linalg.det(R_curr) < 0:
        R_curr[:, 2] *= -1
        scale_vec[2] *= -1

    # Kiểm tra sai số cuối cùng trên toàn bộ các đỉnh
    Y_final = (X * scale_vec) @ R_curr.T
    max_err = 0.0
    for pt in Y_final:
        _, _, dist = kd.find(pt.tolist())
        if dist > max_err:
            max_err = dist
            if max_err > tol_world * 1.5:
                return None, None, max_err

    return R_curr, scale_vec, max_err


def center_master_origin_keep_world(master_obj, local_verts):
    """
    Đưa Origin của Object gốc về đúng tâm hình học mà KHÔNG làm dịch chuyển
    bất kỳ đỉnh nào trong không gian World.
    """
    c_local = np.mean(local_verts, axis=0)
    if np.linalg.norm(c_local) < 1e-9:
        return local_verts, np.zeros(3, dtype=np.float64)

    mesh = master_obj.data
    new_local = local_verts - c_local
    mesh.vertices.foreach_set("co", new_local.astype(np.float32).ravel())
    mesh.update()

    offset_vec = Vector(c_local.tolist())
    # Cập nhật mọi object đang dùng chung mesh này để không object nào bị nhảy vị trí
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.data == mesh:
            obj.matrix_world = obj.matrix_world @ Matrix.Translation(offset_vec)

    return new_local, np.zeros(3, dtype=np.float64)


def build_world_matrix(R, scale_vec, c_ref_local, c_tar_world):
    """
    Tạo ma trận matrix_world 4x4 cho Object đích sao cho:
    W_tar_new @ v_ref_local == v_tar_world
    """
    M3 = R @ np.diag(scale_vec)
    t = c_tar_world - M3 @ c_ref_local

    mat = Matrix.Identity(4)
    for r in range(3):
        for c in range(3):
            mat[r][c] = float(M3[r, c])
        mat[r][3] = float(t[r])
    return mat


# =====================================================================
# OPERATOR CHÍNH
# =====================================================================

class OBJECT_OT_recover_applied_instances(bpy.types.Operator):
    bl_idname = "object.recover_applied_instances"
    bl_label = "Khôi phục Instance"
    bl_description = "Tìm các Object giống nhau đã Apply Transform/Rotation và gộp lại thành Instance"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.recover_instance_props
        t_start = time.time()

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        selected_objs = [o for o in context.selected_objects if o.type == 'MESH' and len(o.data.vertices) > 0]
        if len(selected_objs) < 2:
            self.report({'WARNING'}, "Hãy chọn ít nhất 2 Mesh Object!")
            return {'CANCELLED'}

        # Đưa Active Object lên đầu danh sách để ưu tiên làm Object gốc (Master)
        active_obj = context.view_layer.objects.active
        if props.prefer_active and active_obj in selected_objs:
            selected_objs.remove(active_obj)
            selected_objs.insert(0, active_obj)

        # Hệ số quy đổi milimet sang đơn vị Blender hiện tại
        unit_scale = context.scene.unit_settings.scale_length
        if unit_scale <= 0:
            unit_scale = 1.0
        abs_tol_bu = (props.tolerance_mm * 0.001) / unit_scale

        # Tiền xử lý dữ liệu hình học của từng Object
        obj_records = []
        for obj in selected_objs:
            local_v, world_v = get_world_vertices(obj)
            c_world = np.mean(world_v, axis=0)
            Y_centered = world_v - c_world
            rms_world, evals = compute_shape_signature(Y_centered)
            if rms_world < 1e-12:
                continue

            c_local = np.mean(local_v, axis=0)
            X_centered = local_v - c_local

            obj_records.append({
                "obj": obj,
                "n_verts": len(local_v),
                "n_polys": len(obj.data.polygons),
                "local_v": local_v,
                "c_local": c_local,
                "X_centered": X_centered,
                "c_world": c_world,
                "Y_centered": Y_centered,
                "rms_world": rms_world,
                "evals": evals,
                "matched": False
            })

        groups_count = 0
        instances_count = 0
        orphan_meshes = set()

        # Phân nhóm và khôi phục Instance
        for i, ref in enumerate(obj_records):
            if ref["matched"]:
                continue

            ref["matched"] = True
            master_obj = ref["obj"]
            master_centered_origin = False

            for j in range(i + 1, len(obj_records)):
                tar = obj_records[j]
                if tar["matched"]:
                    continue

                # Nếu đã là instance của nhau sẵn thì bỏ qua
                if tar["obj"].data == master_obj.data:
                    tar["matched"] = True
                    continue

                # 1. Lọc nhanh theo số lượng đỉnh
                vert_diff = abs(ref["n_verts"] - tar["n_verts"])
                if vert_diff > props.vertex_count_tol:
                    continue

                # 2. Tính ngưỡng sai số cho phép trong không gian World
                if props.tolerance_mode == 'RELATIVE':
                    tol_world = ref["rms_world"] * (props.tolerance_percent / 100.0)
                else:
                    tol_world = abs_tol_bu

                # 3. Lọc nhanh theo kích thước (nếu không cho phép khác Scale)
                if not props.allow_scale:
                    if abs(ref["rms_world"] - tar["rms_world"]) > tol_world:
                        continue

                # 4. Lọc nhanh theo tỷ lệ trục quán tính (Eigenvalues - bất biến với góc xoay)
                if not (props.allow_scale and props.allow_non_uniform):
                    eval_diff = np.max(np.abs(ref["evals"] - tar["evals"]))
                    rel_tol = max(0.05, (tol_world / max(ref["rms_world"], 1e-12)) * 2.5)
                    if eval_diff > rel_tol:
                        continue

                # Đưa Origin của Master về tâm nếu được bật (chỉ làm 1 lần khi bắt đầu khớp)
                if props.center_origin and not master_centered_origin:
                    new_local, new_c_local = center_master_origin_keep_world(master_obj, ref["local_v"])
                    ref["local_v"] = new_local
                    ref["c_local"] = new_c_local
                    ref["X_centered"] = new_local
                    master_centered_origin = True

                # 5. Giải tìm Ma trận Xoay (R) và Scale (S)
                R_mat, scale_vec, err = None, None, float('inf')

                # Nhánh A: Cùng số lượng đỉnh -> Thử khớp trực tiếp bằng Kabsch SVD (Siêu nhanh)
                if vert_diff == 0:
                    R_mat, scale_vec, err = solve_kabsch_with_scale(
                        ref["X_centered"],
                        tar["Y_centered"],
                        allow_scale=props.allow_scale,
                        allow_non_uniform=props.allow_non_uniform,
                        allow_mirror=props.allow_mirror
                    )

                # Nhánh B: Nếu thứ tự đỉnh bị đảo hoặc khác số lượng đỉnh -> Dùng PCA + KDTree ICP
                if err > tol_world and props.use_deep_search:
                    R_mat, scale_vec, err = align_scrambled_vertices(
                        ref["X_centered"],
                        tar["Y_centered"],
                        np.sqrt(np.mean(np.sum(ref["X_centered"] ** 2, axis=1))),
                        tar["rms_world"],
                        tol_world,
                        allow_scale=props.allow_scale,
                        allow_mirror=props.allow_mirror
                    )

                # 6. Nếu sai số nằm trong ngưỡng cho phép -> Chuyển thành Instance!
                if R_mat is not None and err <= tol_world:
                    tar_obj = tar["obj"]
                    old_mesh = tar_obj.data

                    # Lưu lại Material nếu người dùng muốn giữ Material riêng trên từng Object
                    saved_mats = [slot.material for slot in tar_obj.material_slots] if props.keep_materials else []

                    # Gán Mesh gốc và cập nhật ma trận World mới
                    new_mw = build_world_matrix(R_mat, scale_vec, ref["c_local"], tar["c_world"])
                    tar_obj.data = master_obj.data
                    tar_obj.matrix_world = new_mw

                    if props.keep_materials and saved_mats:
                        for idx, mat in enumerate(saved_mats):
                            if idx < len(tar_obj.material_slots):
                                tar_obj.material_slots[idx].link = 'OBJECT'
                                tar_obj.material_slots[idx].material = mat

                    if old_mesh != master_obj.data:
                        orphan_meshes.add(old_mesh)

                    tar["matched"] = True
                    instances_count += 1

            if master_centered_origin or instances_count > 0:
                groups_count += 1

        # Dọn dẹp các Mesh thừa không còn Object nào sử dụng
        purged_count = 0
        if props.purge_orphans:
            for m in orphan_meshes:
                if m.users == 0:
                    bpy.data.meshes.remove(m)
                    purged_count += 1

        elapsed = (time.time() - t_start) * 1000.0
        self.report(
            {'INFO'},
            f"Đã gộp {instances_count} Instance ({ Elapsed_str(elapsed) } | Xóa {purged_count} Mesh thừa)"
        )
        return {'FINISHED'}


def Elapsed_str(ms):
    return f"{ms:.0f}ms" if ms < 1000 else f"{ms/1000:.2f}s"


# =====================================================================
# PROPERTIES & GIAO DIỆN N-PANEL
# =====================================================================

class RecoverInstanceProperties(bpy.types.PropertyGroup):
    tolerance_mode: bpy.props.EnumProperty(
        name="Chế độ sai số",
        items=[
            ('ABSOLUTE', "Tuyệt đối (mm)", "Tính sai số theo milimet ngoài đời thực"),
            ('RELATIVE', "Tương đối (%)", "Tính sai số theo % kích thước của từng Object"),
        ],
        default='ABSOLUTE'
    )
    tolerance_mm: bpy.props.FloatProperty(
        name="Sai số (mm)",
        description="Khoảng cách lệch tối đa cho phép của đỉnh (tính bằng milimet). Rất hữu ích cho chi tiết nhỏ vài mm",
        default=0.1,
        min=0.0001,
        max=1000.0,
        step=1,
        precision=4
    )
    tolerance_percent: bpy.props.FloatProperty(
        name="Sai số (%)",
        description="Sai số tương đối tính theo % bán kính của Object",
        default=1.0,
        min=0.001,
        max=50.0,
        precision=3,
        subtype='PERCENTAGE'
    )
    vertex_count_tol: bpy.props.IntProperty(
        name="Sai số số đỉnh",
        description="Cho phép chênh lệch số lượng Vertex (để 0 nếu các Object có cùng số đỉnh)",
        default=0,
        min=0,
        max=500
    )
    center_origin: bpy.props.BoolProperty(
        name="Đưa Pivot về tâm Object",
        description="Tự động đưa Origin về tâm hình học của từng Object mà không làm xê dịch vị trí",
        default=True
    )
    allow_scale: bpy.props.BoolProperty(
        name="Cho phép khác Scale",
        description="Nhận diện cả các Object đã bị phóng to/thu nhỏ trước khi Apply Transform",
        default=True
    )
    allow_non_uniform: bpy.props.BoolProperty(
        name="Cho phép Scale không đều (X, Y, Z)",
        description="Nhận diện cả các Object bị kéo dãn khác nhau trên từng trục X, Y, Z",
        default=False
    )
    allow_mirror: bpy.props.BoolProperty(
        name="Cho phép đối xứng (Mirror)",
        description="Nhận diện cả các Object đã bị lật đối xứng (Scale âm)",
        default=True
    )
    use_deep_search: bpy.props.BoolProperty(
        name="Dò sâu khi khác thứ tự Đỉnh",
        description="Sử dụng PCA + KDTree để khớp ngay cả khi thứ tự Vertex Index bị đảo lộn",
        default=True
    )
    prefer_active: bpy.props.BoolProperty(
        name="Ưu tiên Active Object làm gốc",
        description="Sử dụng Object đang chọn sáng (Active) làm Mesh gốc cho nhóm của nó",
        default=True
    )
    keep_materials: bpy.props.BoolProperty(
        name="Giữ Material riêng từng Object",
        description="Giữ nguyên Material khác nhau trên từng Instance (chuyển liên kết Material sang Object)",
        default=False
    )
    purge_orphans: bpy.props.BoolProperty(
        name="Xóa Mesh thừa sau khi gộp",
        description="Tự động xóa các Mesh Data cũ không còn dùng tới để nhẹ file",
        default=True
    )


class VIEW3D_PT_recover_applied_instances(bpy.types.Panel):
    bl_label = "Recover Applied Instances"
    bl_idname = "VIEW3D_PT_recover_applied_instances"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Instance Recover"

    def draw(self, context):
        layout = self.layout
        props = context.scene.recover_instance_props

        box = layout.box()
        box.label(text="Thiết lập Sai số (Tolerance):", icon='DRIVER_DISTANCE')
        box.prop(props, "tolerance_mode", expand=True)
        if props.tolerance_mode == 'ABSOLUTE':
            box.prop(props, "tolerance_mm")
        else:
            box.prop(props, "tolerance_percent")
        box.prop(props, "vertex_count_tol")

        box2 = layout.box()
        box2.label(text="Tùy chọn Biến đổi:", icon='ORIENTATION_GIMBAL')
        box2.prop(props, "center_origin")
        box2.prop(props, "allow_scale")
        if props.allow_scale:
            row = box2.row()
            row.separator()
            row.prop(props, "allow_non_uniform")
        box2.prop(props, "allow_mirror")
        box2.prop(props, "use_deep_search")

        box3 = layout.box()
        box3.label(text="Quản lý Dữ liệu:", icon='MESH_DATA')
        box3.prop(props, "prefer_active")
        box3.prop(props, "keep_materials")
        box3.prop(props, "purge_orphans")

        layout.separator()
        col = layout.column(align=True)
        col.scale_y = 1.6
        col.operator("object.recover_applied_instances", icon='LINKED')


classes = (
    RecoverInstanceProperties,
    OBJECT_OT_recover_applied_instances,
    VIEW3D_PT_recover_applied_instances,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.recover_instance_props = bpy.props.PointerProperty(type=RecoverInstanceProperties)


def unregister():
    del bpy.types.Scene.recover_instance_props
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()