"""X-Ray Mirror mode: native OpenCV + MediaPipe + NumPy 3D anatomical mirror (zero browser/WebView)."""

import json, math, os, time
from typing import Any, Dict, List, Optional, Tuple
import cv2, mediapipe as mp, numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ui_helpers import ACCENT_CYAN, ACCENT_GREEN, ACCENT_ORANGE, ACCENT_PURPLE, Button, FONT_SMALL, TEXT_MUTED, TEXT_PRIMARY, draw_pointer, glass_panel
from vision import ROOT_DIR, WIN_H, WIN_W

FACE_MODEL_PATH = os.path.join(ROOT_DIR, "assets", "face_landmarker.task")
MESHES_PATH = os.path.join(ROOT_DIR, "assets", "xray_meshes.npz")
RW, RH = 640, 360
REVEAL_MODES = ("whole", "left", "right", "top", "bottom", "lens")
BONE_PAIRS = ((1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20))
XRAY_BGR = {"skin": (255, 182, 111), "muscles": (94, 107, 255), "cranium": (255, 227, 191), "jaw": (255, 227, 191),
            "eyes": (168, 243, 255), "cerebrum": (192, 159, 255), "hindbrain": (122, 195, 255), "hands": (255, 240, 217)}
SOLID_BGR = {"muscles": (60, 69, 181), "cranium": (207, 226, 233), "jaw": (207, 226, 233),
             "eyes": (238, 244, 244), "cerebrum": (157, 163, 226), "hindbrain": (132, 173, 214), "hands": (207, 226, 233)}
XRAY_GAIN = {"skin": 0.42, "muscles": 0.24, "cerebrum": 0.26, "hindbrain": 0.40, "eyes": 0.72, "cranium": 0.46, "jaw": 0.46}
LABEL_BGR = {"skull": (255, 240, 217), "brain": (214, 194, 255), "muscles": (170, 179, 255), "eyes": (168, 243, 255), "hands": (255, 240, 217)}
_XRAY_LUT = {
    col: np.clip(np.arange(256, dtype=np.float32)[:, None] * (np.array(col, dtype=np.float32)[None, :] / 255.0), 0, 255).astype(np.uint8)
    for col in set(XRAY_BGR.values())
}


def _persp(fov_deg: float = 63.0, aspect: float = RW / RH, near: float = 1.0, far: float = 10000.0) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1, 0]], dtype=np.float32)


def _rot_yxz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return Ry @ Rx @ Rz


class XRayMirrorMode:
    """Mode 4: Native OpenCV + MediaPipe + NumPy 3D anatomical X-Ray Mirror inside the Studio window."""

    name = "X-Ray Mirror"

    def __init__(self):
        self._meshes: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._meta: Dict[str, Any] = {}
        self._face_det = None
        self._face_ts_ms, self.load_error = 0, ""
        self._base_proj = _persp()
        self._last_face_at, self.last_face_ms, self.avg_face_ms = 0.0, 0.0, 0.0
        self._head_m, self._jaw_m = np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)
        self._fit_s, self._fit_x, self._fit_y, self._jaw = 1.0, 0.0, 0.0, 0.0
        self.head_found, self.paused, self.demo_mode, self.panel_open = False, False, False, True
        self._face_pts: Optional[np.ndarray] = None
        self._hand_smooth: List[Optional[np.ndarray]] = [None, None]
        self._veil_mask = np.zeros((RH, RW), dtype=np.uint8)
        self._glow_acc = np.zeros((RH, RW, 3), dtype=np.uint8)
        self._solid_buf = np.zeros((RH, RW, 3), dtype=np.uint8)
        self._solid_mask = np.zeros((RH, RW), dtype=np.uint8)
        self._mesh_u8_buf = np.zeros((RH, RW), dtype=np.uint8)
        self._layer_u8_buf = np.zeros((RH, RW), dtype=np.uint8)
        self._last_face_seq = -1
        self.reset()
        self._build_ui()

    def _build_ui(self):
        px = 984
        self.btn_presets = [(k, Button(px + i * 67, 94, 62, 30, lbl)) for i, (k, lbl) in enumerate((("skull", "Skull"), ("brain", "Brain"), ("muscles", "Muscle"), ("all", "All")))]
        self.btn_layers = [(k, Button(px + (i % 2) * 134, 134 + (i // 2) * 34, 128, 28, lbl)) for i, (k, lbl) in enumerate((("skull", "Skull"), ("brain", "Brain"), ("muscles", "Muscles"), ("eyes", "Eyes"), ("outline", "Outline"), ("hands", "Hands")))]
        self.btn_xray, self.btn_solid = Button(px, 248, 128, 30, "X-Ray [X]"), Button(px + 134, 248, 128, 30, "Solid [X]")
        self.btn_labels, self.btn_data = Button(px, 286, 128, 30, "Labels [L]"), Button(px + 134, 286, 128, 30, "Track [T]")
        self.btn_demo, self.btn_panel = Button(px, 324, 128, 30, "Demo [D]"), Button(WIN_W - 116, 16, 100, 36, "Panel [U]")
        self.btn_reveal = Button(px + 134, 324, 128, 30, "Whole [R]")
        self.sliders = [
            ("real", "Real Me", 0.10, 0.0, 1.0, Button(px + 170, 370, 36, 28, "-"), Button(px + 226, 370, 36, 28, "+")),
            ("bright", "Bright", 0.20, 0.4, 2.0, Button(px + 170, 406, 36, 28, "-"), Button(px + 226, 406, 36, 28, "+")),
            ("cut", "Cut/Lens", 0.10, 0.05, 0.95, Button(px + 170, 442, 36, 28, "-"), Button(px + 226, 442, 36, 28, "+")),
            ("scale", "Head Fit", 0.05, 0.70, 1.40, Button(px + 170, 478, 36, 28, "-"), Button(px + 226, 478, 36, 28, "+")),
        ]
        self.btn_reset = Button(px, 518, 262, 30, "Reset Fit & View")

    def reset(self):
        self.layers = {"skull": True, "brain": False, "muscles": False, "eyes": True, "outline": True, "hands": True}
        self.style, self.reveal = "xray", "whole"
        self.real, self.bright, self.cut, self.scale = 0.12, 1.0, 0.50, 1.0
        self.show_labels, self.show_data, self.paused, self.demo_mode = False, False, False, False
        self.head_found, self._face_pts = False, None
        self._hand_smooth = [None, None]

    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        return self.paused

    def _ensure_assets(self):
        if not self._meshes and os.path.isfile(MESHES_PATH):
            data = np.load(MESHES_PATH, allow_pickle=False)
            self._meta = json.loads(str(data["meta_json"].item()))
            for k in data.files:
                if k.endswith("_v"):
                    nm = k[:-2]
                    self._meshes[nm] = (data[f"{nm}_v"].astype(np.float32), data[f"{nm}_t"].astype(np.int32), data[f"{nm}_n"].astype(np.float32))
            self._fit_ids = [int(k) for k in self._meta["fit"].keys()]
            self._fit_pts = np.array([self._meta["fit"][str(k)] for k in self._fit_ids], dtype=np.float32)
            self._jaw_pivot = np.array(self._meta["jawPivot"], dtype=np.float32)
        if self._face_det is None:
            if not os.path.isfile(FACE_MODEL_PATH):
                self.load_error = f"Missing face model: {FACE_MODEL_PATH}"
                return
            try:
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
                    running_mode=mp_vision.RunningMode.VIDEO, num_faces=1,
                    output_facial_transformation_matrixes=True, output_face_blendshapes=True,
                )
                self._face_det = mp_vision.FaceLandmarker.create_from_options(opts)
                self.load_error = ""
            except Exception as exc:
                self._face_det, self.load_error = None, f"FaceLandmarker init failed: {exc}"

    def activate(self, headless: bool = False):
        self._face_ts_ms = 0
        self._last_face_at = 0.0
        self.head_found = False
        if not headless:
            self._ensure_assets()

    def deactivate(self):
        if self._face_det is not None:
            det, self._face_det = self._face_det, None
            try:
                det.close()
            except Exception:
                pass
        self.head_found, self._face_pts = False, None
        self._hand_smooth = [None, None]

    def _update_head(self, mat_raw: np.ndarray, lms_arr: np.ndarray, jaw_open: float):
        M = np.array(mat_raw, dtype=np.float32).reshape(4, 4)
        if np.abs(M[:3, 3]).sum() < 1e-6 and np.abs(M[3, :3]).sum() > 1e-3:
            M = M.T
        if not self.head_found:
            self._head_m, self._jaw = M.copy(), float(jaw_open)
        else:
            self._head_m = self._head_m * 0.42 + M * 0.58
            # Re-orthonormalize rotation columns after linear blend
            u, _, vt = np.linalg.svd(self._head_m[:3, :3])
            self._head_m[:3, :3] = u @ vt
            self._jaw += (float(jaw_open) - self._jaw) * 0.55

        f4 = np.ones((len(self._fit_pts), 4), dtype=np.float32)
        f4[:, :3] = self._fit_pts
        proj = f4 @ (self._base_proj @ self._head_m).T
        invw = 1.0 / np.maximum(proj[:, 3], 1e-4)
        P2 = proj[:, :2] * invw[:, None]
        Q2 = np.column_stack([lms_arr[self._fit_ids, 0] * 2.0 - 1.0, 1.0 - lms_arr[self._fit_ids, 1] * 2.0])
        pm, qm = P2.mean(axis=0), Q2.mean(axis=0)
        dP, dQ = P2 - pm, Q2 - qm
        den = float((dP * dP).sum())
        s = float(np.clip((dP * dQ).sum() / den if den > 1e-9 else 1.0, 0.6, 1.6))
        if not self.head_found:
            self._fit_s, self._fit_x, self._fit_y = s, float(qm[0] - s * pm[0]), float(qm[1] - s * pm[1])
        else:
            self._fit_s += (s - self._fit_s) * 0.5
            self._fit_x += ((qm[0] - self._fit_s * pm[0]) - self._fit_x) * 0.7
            self._fit_y += ((qm[1] - self._fit_s * pm[1]) - self._fit_y) * 0.7
        self.head_found = True

    def _clip_spec(self) -> Tuple[bool, np.ndarray, float]:
        if self.reveal == "left": return True, np.array([1.0, 0.0, 0.0], np.float32), (self.cut - 0.5) * 16.0
        if self.reveal == "right": return True, np.array([-1.0, 0.0, 0.0], np.float32), (self.cut - 0.5) * 16.0
        if self.reveal == "top": return True, np.array([0.0, 1.0, 0.0], np.float32), -9.0 + (1.0 - self.cut) * 22.0
        if self.reveal == "bottom": return True, np.array([0.0, -1.0, 0.0], np.float32), 9.0 - self.cut * 22.0
        return False, np.zeros(3, np.float32), 0.0

    def _proj_matrix(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        corr = np.array([[self._fit_s, 0, 0, self._fit_x], [0, self._fit_s, 0, self._fit_y], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
        S = np.diag([self.scale, self.scale, self.scale, 1.0]).astype(np.float32)
        MV = self._head_m @ S
        P = corr @ self._base_proj
        return P @ MV, MV, P

    def _head_tri_transform(self, name: str, verts: np.ndarray, tris: np.ndarray, tnorm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if name != "jaw":
            return verts, tris, tnorm, verts
        ang = float(np.clip(self._jaw, 0.0, 1.0)) * 0.36
        R = _rot_yxz(ang, 0.0, 0.0)
        vh = (verts - self._jaw_pivot) @ R.T + self._jaw_pivot
        nh = tnorm @ R.T
        return vh, tris, nh, vh

    def _apply_clip(self, vh: np.ndarray, tris: np.ndarray, nh: np.ndarray, clip_on: bool, cvec: np.ndarray, cw: float):
        if not clip_on:
            return tris, nh
        tri_c = (vh[tris[:, 0]] + vh[tris[:, 1]] + vh[tris[:, 2]]) * (1.0 / 3.0)
        keep = (tri_c @ cvec) >= cw
        return tris[keep], nh[keep]

    def _project_pts(self, verts: np.ndarray, tris: np.ndarray, MVP: np.ndarray) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
        v4 = np.ones((len(verts), 4), dtype=np.float32)
        v4[:, :3] = verts
        clip = v4 @ MVP.T
        w = clip[:, 3]
        ok_v = w > 0.5
        invw = 1.0 / np.maximum(w, 0.5)
        sx = np.clip((clip[:, 0] * invw + 1.0) * 0.5 * RW, -32, RW + 32).astype(np.int32)
        sy = np.clip((1.0 - clip[:, 1] * invw) * 0.5 * RH, -32, RH + 32).astype(np.int32)
        t0, t1, t2 = tris[:, 0], tris[:, 1], tris[:, 2]
        ok_t = ok_v[t0] & ok_v[t1] & ok_v[t2]
        if not np.any(ok_t):
            return None, ok_t, invw
        t_sel = tris[ok_t]
        pts = np.empty((len(t_sel), 3, 2), dtype=np.int32)
        pts[:, 0, 0], pts[:, 0, 1] = sx[t_sel[:, 0]], sy[t_sel[:, 0]]
        pts[:, 1, 0], pts[:, 1, 1] = sx[t_sel[:, 1]], sy[t_sel[:, 1]]
        pts[:, 2, 0], pts[:, 2, 1] = sx[t_sel[:, 2]], sy[t_sel[:, 2]]
        return pts, ok_t, w

    def _draw_xray_mesh(self, verts: np.ndarray, tris: np.ndarray, tnorm: np.ndarray, MVP: np.ndarray, rot3: np.ndarray, col_bgr: Tuple[int, int, int], gain: float, ortho: bool = False, fade: bool = False):
        if not len(tris):
            return
        if ortho:
            sx = np.clip(verts[:, 0], -32, RW + 32).astype(np.int32)
            sy = np.clip(RH - verts[:, 1], -32, RH + 32).astype(np.int32)
            pts = np.empty((len(tris), 3, 2), dtype=np.int32)
            pts[:, 0, 0], pts[:, 0, 1] = sx[tris[:, 0]], sy[tris[:, 0]]
            pts[:, 1, 0], pts[:, 1, 1] = sx[tris[:, 1]], sy[tris[:, 1]]
            pts[:, 2, 0], pts[:, 2, 1] = sx[tris[:, 2]], sy[tris[:, 2]]
            ok_t = np.ones(len(tris), dtype=bool)
        else:
            pts, ok_t, _ = self._project_pts(verts, tris, MVP)
            if pts is None:
                return

        vn = tnorm[ok_t] @ rot3.T
        rim = np.power(np.clip(1.0 - np.abs(vn[:, 2]), 0.0, 1.0), 2.1)
        alpha = np.clip((0.025 + 0.92 * rim) * gain, 0.0, 0.92)
        if fade:
            t_sel = tris[ok_t]
            ym = (verts[t_sel[:, 0], 1] + verts[t_sel[:, 1], 1] + verts[t_sel[:, 2], 1]) * (1.0 / 3.0)
            ft = np.clip((ym + 12.4) / 3.2, 0.0, 1.0)
            alpha *= ft * ft * (3.0 - 2.0 * ft)

        vis = alpha >= 0.04
        if not np.any(vis):
            return
        pts = pts[vis]
        alpha = alpha[vis]

        x0, x1 = max(0, int(pts[:, :, 0].min())), min(RW, int(pts[:, :, 0].max()) + 1)
        y0, y1 = max(0, int(pts[:, :, 1].min())), min(RH, int(pts[:, :, 1].max()) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        pts_loc = pts - np.array([x0, y0], dtype=np.int32)
        bins = np.clip((alpha * 4.0).astype(np.int32), 0, 3)
        rw, rh = x1 - x0, y1 - y0
        mesh_u8 = self._mesh_u8_buf[:rh, :rw]
        layer = self._layer_u8_buf[:rh, :rw]
        mesh_u8.fill(0)
        for b in range(4):
            sel = np.flatnonzero(bins == b)
            if len(sel):
                layer.fill(0)
                cv2.fillPoly(layer, pts_loc[sel], int((b + 0.5) * 60))
                cv2.add(mesh_u8, layer, dst=mesh_u8)
        lut = _XRAY_LUT.get(col_bgr)
        tinted = lut[mesh_u8] if lut is not None else cv2.merge([
            cv2.multiply(mesh_u8, col_bgr[0] / 255.0),
            cv2.multiply(mesh_u8, col_bgr[1] / 255.0),
            cv2.multiply(mesh_u8, col_bgr[2] / 255.0),
        ])
        roi = self._glow_acc[y0:y1, x0:x1]
        cv2.add(roi, tinted, dst=roi)
        return x0, y0, x1, y1

    def _hand_world_meshes(self, lms: np.ndarray, is_right: bool, idx_slot: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if "hand_palm" not in self._meshes:
            return None
        cur = np.column_stack([lms[:, 0] * RW, (1.0 - lms[:, 1]) * RH, -lms[:, 2] * RW]).astype(np.float32)
        prev = self._hand_smooth[idx_slot]
        P = cur if prev is None else (prev * 0.35 + cur * 0.65)
        self._hand_smooth[idx_slot] = P
        sign = 1.0 if is_right else -1.0
        e1, e2 = P[5] - P[0], P[17] - P[0]
        e3n = np.cross(e1, e2)
        e3 = e3n / max(1e-6, float(np.linalg.norm(e3n))) * (sign * math.sqrt(max(1.0, float(np.linalg.norm(e1) * np.linalg.norm(e2)))))
        R_palm = np.column_stack([e1, e2, e3]).astype(np.float32)
        Rn_palm = R_palm / max(1e-3, float(np.linalg.norm(e1)))
        pv, pt, pn = self._meshes["hand_palm"]
        v_list, t_list, n_list = [pv @ R_palm.T + P[0]], [pt], [pn @ Rn_palm.T]
        v_off = len(pv)
        vc = P[17] - P[5]
        vc /= max(1e-6, float(np.linalg.norm(vc)))
        for a, b in BONE_PAIRS:
            nm = f"hand_b_{a}_{b}"
            if nm not in self._meshes:
                continue
            va = P[b] - P[a]
            blen = max(1e-4, float(np.linalg.norm(va)))
            va = va / blen
            vb = vc - va * float(np.dot(vc, va))
            vbn = float(np.linalg.norm(vb))
            vb = np.array([1.0, 0.0, 0.0], np.float32) if vbn < 1e-4 else vb / vbn
            be3 = np.cross(va, vb) * sign
            L = blen * (0.8 if b % 4 == 0 else 1.0)
            Rb = np.column_stack([va * L, vb * L, be3 * L]).astype(np.float32)
            Rbn = np.column_stack([va, vb, be3]).astype(np.float32)
            bv, bt, bn = self._meshes[nm]
            v_list.append(bv @ Rb.T + P[a])
            t_list.append(bt + v_off)
            n_list.append(bn @ Rbn.T)
            v_off += len(bv)
        return np.concatenate(v_list, axis=0), np.concatenate(t_list, axis=0), np.concatenate(n_list, axis=0)

    def _draw_solid_pass(self, items: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int], bool]], gain: float):
        pts_all, cols_all, z_all = [], [], []
        light = np.array([0.35, 0.55, 0.76], dtype=np.float32)
        for verts, tris, tnorm, proj_or_rot, col_bgr, is_ortho in items:
            if not len(tris):
                continue
            if is_ortho:
                sx = np.clip(verts[:, 0], -32, RW + 32).astype(np.int32)
                sy = np.clip(RH - verts[:, 1], -32, RH + 32).astype(np.int32)
                pts = np.stack([np.stack([sx[tris[:, 0]], sy[tris[:, 0]]], -1),
                                np.stack([sx[tris[:, 1]], sy[tris[:, 1]]], -1),
                                np.stack([sx[tris[:, 2]], sy[tris[:, 2]]], -1)], axis=1)
                z_tri = (verts[tris[:, 0], 2] + verts[tris[:, 1], 2] + verts[tris[:, 2], 2]) * (1.0 / 3.0) - 80.0
                vn = tnorm @ proj_or_rot.T
            else:
                pts, ok_t, w = self._project_pts(verts, tris, proj_or_rot[0])
                if pts is None:
                    continue
                t_sel = tris[ok_t]
                z_tri = -((w[t_sel[:, 0]] + w[t_sel[:, 1]] + w[t_sel[:, 2]]) * (1.0 / 3.0))
                vn = tnorm[ok_t] @ proj_or_rot[1].T
            ndv = vn[:, 2]
            fn = np.where(ndv[:, None] < 0.0, -vn, vn)
            d = np.clip(fn @ light, 0.0, 1.0)
            rim = np.power(np.clip(1.0 - np.abs(ndv), 0.0, 1.0), 2.5)
            base = np.array(col_bgr, dtype=np.float32)[None, :] * (0.28 + 0.78 * d[:, None]) * min(1.25, 0.6 + 0.4 * gain) + 64.0 * rim[:, None]
            pts_all.append(pts)
            cols_all.append(np.clip(base, 0, 255).astype(np.uint8))
            z_all.append(z_tri)
        if not pts_all:
            return
        P_cat = np.concatenate(pts_all, axis=0)
        C_cat = np.concatenate(cols_all, axis=0)
        order = np.argsort(np.concatenate(z_all))
        for idx in order:
            c = (int(C_cat[idx, 0]), int(C_cat[idx, 1]), int(C_cat[idx, 2]))
            cv2.fillConvexPoly(self._solid_buf, P_cat[idx], c)
            cv2.fillConvexPoly(self._solid_mask, P_cat[idx], 255)

    def _draw_labels(self, frame: np.ndarray, P_mat: np.ndarray, MV: np.ndarray, hands: List[Tuple[str, np.ndarray]], lens_xy_r: Optional[Tuple[int, int, int]]):
        items: List[Tuple[str, Tuple[int, int, int], int, int]] = []
        solid = self.style == "solid"
        clip_on, cvec, cw = self._clip_spec()
        if self.head_found and self._meta:
            PMV = P_mat @ MV
            for lbl in self._meta["labels"]:
                ly = lbl["layer"]
                if not self.layers.get(ly, False): continue
                if solid and self.layers["muscles"] and ly in ("skull", "brain"): continue
                if solid and self.layers["skull"] and ly == "brain": continue
                best = None
                for pt in lbl["pts"]:
                    lp = np.array(pt, dtype=np.float32)
                    if lbl.get("jaw"):
                        ang = float(np.clip(self._jaw, 0.0, 1.0)) * 0.36
                        lp = (lp - self._jaw_pivot) @ _rot_yxz(ang, 0.0, 0.0).T + self._jaw_pivot
                    if clip_on and float(np.dot(cvec, lp)) < cw:
                        continue
                    v4 = np.array([lp[0], lp[1], lp[2], 1.0], dtype=np.float32)
                    cp = PMV @ v4
                    if cp[3] <= 0.5: continue
                    sx, sy = int((cp[0] / cp[3] + 1.0) * 0.5 * WIN_W), int((1.0 - cp[1] / cp[3]) * 0.5 * WIN_H)
                    if lens_xy_r and math.hypot(sx - lens_xy_r[0], sy - lens_xy_r[1]) > lens_xy_r[2]: continue
                    wp = (MV @ v4)[:3]
                    facing = -float(wp[2])
                    if best is None or facing > best[0]:
                        best = (facing, sx, sy)
                if best:
                    items.append((lbl["t"], LABEL_BGR.get(ly, TEXT_PRIMARY), best[1], best[2]))
        if self.layers["hands"]:
            for _, h_lms in hands[:2]:
                for txt, a, b, k in (("Distal phalanx", 11, 12, 0.5), ("Middle phalanx", 10, 11, 0.5), ("Proximal phalanx", 9, 10, 0.5), ("Metacarpal", 0, 9, 0.62), ("Carpal (wrist)", 0, 9, 0.1)):
                    sx = int((h_lms[a, 0] + (h_lms[b, 0] - h_lms[a, 0]) * k) * WIN_W)
                    sy = int((h_lms[a, 1] + (h_lms[b, 1] - h_lms[a, 1]) * k) * WIN_H)
                    if not lens_xy_r or math.hypot(sx - lens_xy_r[0], sy - lens_xy_r[1]) <= lens_xy_r[2]:
                        items.append((txt, LABEL_BGR["hands"], sx, sy))
        if not items:
            return
        max_x = 960 if self.panel_open else WIN_W - 12
        cx = int(np.median([it[2] for it in items]))
        for side, col_items in ((-1, [it for it in items if it[2] < cx]), (1, [it for it in items if it[2] >= cx])):
            col_items.sort(key=lambda x: x[3])
            prev_y = -999
            for txt, col, ax, ay in col_items[:16]:
                ty = max(72, min(WIN_H - 56, max(ay, prev_y + 19)))
                prev_y = ty
                tx = max(16, min(max_x - 165, (ax - 170) if side < 0 else (ax + 115)))
                cv2.line(frame, (ax, ay), (tx + (95 if side < 0 else -6), ty - 4), col, 1, cv2.LINE_AA)
                cv2.circle(frame, (ax, ay), 3, col, -1, cv2.LINE_AA)
                cv2.putText(frame, txt, (tx, ty), FONT_SMALL, 0.42, (6, 9, 16), 3, cv2.LINE_AA)
                cv2.putText(frame, txt, (tx, ty), FONT_SMALL, 0.42, col, 1, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray, hand: Any, mouse: Any, key: int, active_hands: List[Tuple[str, np.ndarray]]):
        if key in (ord("1"), ord("2"), ord("3"), ord("4")):
            pk = ("skull", "brain", "muscles", "all")[key - ord("1")]
            self._apply_preset(pk)
        elif key == ord("x"): self.style = "solid" if self.style == "xray" else "xray"
        elif key == ord("l"): self.show_labels = not self.show_labels
        elif key == ord("t"): self.show_data = not self.show_data
        elif key == ord("d"): self.demo_mode = not self.demo_mode
        elif key == ord("r"): self.reveal = REVEAL_MODES[(REVEAL_MODES.index(self.reveal) + 1) % len(REVEAL_MODES)]
        elif key == ord("u") or key == 9: self.panel_open = not self.panel_open
        elif key == ord(" "): self.paused = not self.paused

        ptr = (hand.pinch_center if hand.is_pinching else hand.index_tip) if getattr(hand, "detected", False) else mouse.pos
        clicked = hand.pinch_started if getattr(hand, "detected", False) else mouse.just_released

        self.btn_panel.label = "Hide [U]" if self.panel_open else "Panel [U]"
        self.btn_panel.draw(frame, hovered=self.btn_panel.contains(ptr), accent=ACCENT_PURPLE)
        if clicked and self.btn_panel.contains(ptr):
            self.panel_open = not self.panel_open; clicked = False

        if self.panel_open:
            px = 972
            glass_panel(frame, px, 64, 294, 500, alpha=0.84, border_color=ACCENT_PURPLE)
            cv2.putText(frame, "X-Ray Layers & Look", (px + 14, 86), FONT_SMALL, 0.47, ACCENT_CYAN, 1, cv2.LINE_AA)
            for pk, btn in self.btn_presets:
                btn.draw(frame, hovered=btn.contains(ptr), accent=ACCENT_CYAN)
                if clicked and btn.contains(ptr): self._apply_preset(pk)
            for lk, btn in self.btn_layers:
                btn.active = self.layers[lk]
                btn.draw(frame, hovered=btn.contains(ptr), accent=ACCENT_GREEN)
                if clicked and btn.contains(ptr): self.layers[lk] = not self.layers[lk]
            self.btn_xray.active, self.btn_solid.active = self.style == "xray", self.style == "solid"
            self.btn_xray.draw(frame, hovered=self.btn_xray.contains(ptr), accent=ACCENT_CYAN)
            self.btn_solid.draw(frame, hovered=self.btn_solid.contains(ptr), accent=ACCENT_ORANGE)
            if clicked and self.btn_xray.contains(ptr): self.style = "xray"
            elif clicked and self.btn_solid.contains(ptr): self.style = "solid"

            for btn, attr, acc in ((self.btn_labels, "show_labels", ACCENT_CYAN), (self.btn_data, "show_data", ACCENT_GREEN), (self.btn_demo, "demo_mode", ACCENT_PURPLE)):
                btn.active = getattr(self, attr)
                btn.draw(frame, hovered=btn.contains(ptr), accent=acc)
                if clicked and btn.contains(ptr): setattr(self, attr, not getattr(self, attr))
            self.btn_reveal.label = f"{self.reveal.title()} [R]"
            self.btn_reveal.active = self.reveal != "whole"
            self.btn_reveal.draw(frame, hovered=self.btn_reveal.contains(ptr), accent=ACCENT_ORANGE)
            if clicked and self.btn_reveal.contains(ptr):
                self.reveal = REVEAL_MODES[(REVEAL_MODES.index(self.reveal) + 1) % len(REVEAL_MODES)]

            for attr, lbl, step, lo, hi, b_dn, b_up in self.sliders:
                val = getattr(self, attr)
                txt = f"{int(val * 100)}%" if attr in ("real", "scale", "cut") else f"{val:.1f}x"
                cv2.putText(frame, f"{lbl}: {txt}", (px + 14, b_dn.y + 19), FONT_SMALL, 0.45, TEXT_PRIMARY, 1, cv2.LINE_AA)
                b_dn.draw(frame, hovered=b_dn.contains(ptr))
                b_up.draw(frame, hovered=b_up.contains(ptr))
                if clicked and b_dn.contains(ptr): setattr(self, attr, round(float(np.clip(val - step, lo, hi)), 2))
                elif clicked and b_up.contains(ptr): setattr(self, attr, round(float(np.clip(val + step, lo, hi)), 2))

            self.btn_reset.draw(frame, hovered=self.btn_reset.contains(ptr), accent=ACCENT_ORANGE)
            if clicked and self.btn_reset.contains(ptr): self.reset()

        if self.show_data:
            glass_panel(frame, 16, 68, 290, 134, alpha=0.80, border_color=ACCENT_GREEN)
            lines = (
                f"Face: {'Demo' if self.demo_mode else ('Tracked 468pts' if self.head_found else 'Searching')}",
                f"Face Track: {self.avg_face_ms:.1f} ms | Jaw: {self._jaw:.2f}",
                f"Hands: {len(active_hands)} ({', '.join(h[0] for h in active_hands) or 'none'})",
                f"Style: {self.style.upper()} | Reveal: {self.reveal}",
                f"Fit Scale: {self.scale:.2f} | Real: {int(self.real * 100)}%",
            )
            for i, ln in enumerate(lines):
                cv2.putText(frame, ln, (28, 92 + i * 23), FONT_SMALL, 0.43, ACCENT_GREEN if i == 0 and self.head_found else TEXT_PRIMARY, 1, cv2.LINE_AA)

        msg = (self.load_error or ("PAUSED [Space / Open Palm]" if self.paused else (
            "Demo 3D Anatomy [D]" if self.demo_mode else (
                f"Tracking Face ({self.avg_face_ms:.1f}ms) + {len(active_hands)} Hand(s)" if self.head_found
                else "Face the camera in good light (or press D for Demo Scene)"
            ))))
        glass_panel(frame, 16, WIN_H - 44, 650, 32, alpha=0.72, border_color=ACCENT_CYAN)
        cv2.putText(frame, f"{msg}  |  Keys: 1-4 X L T R D U M", (26, WIN_H - 22), FONT_SMALL, 0.42, TEXT_PRIMARY if self.head_found or self.demo_mode else TEXT_MUTED, 1, cv2.LINE_AA)
        draw_pointer(frame, ptr, pinching=getattr(hand, "is_pinching", False))

    def _apply_preset(self, pk: str):
        self.layers["skull"] = pk in ("skull", "all")
        self.layers["brain"] = pk in ("brain", "all")
        self.layers["muscles"] = pk in ("muscles", "all")
        self.layers["eyes"] = pk != "brain"
        self.layers["outline"] = True

    def update_and_render(self, frame: np.ndarray, hand: Any, mouse: Any, key: int, frame_seq: int = 0) -> np.ndarray:
        self._ensure_assets()
        now = time.perf_counter()
        active_hands: List[Tuple[str, np.ndarray]] = list(getattr(hand, "hands_list", []) or (list(hand.hands_by_label.items()) if getattr(hand, "hands_by_label", None) else []))

        if self.demo_mode:
            t = now
            self._head_m[:3, :3] = _rot_yxz(-0.06 + 0.05 * math.sin(t * 0.7), 0.42 * math.sin(t * 0.5 + 0.9), 0.04)
            self._head_m[:3, 3] = (-5.5 + 2.0 * math.sin(t * 0.4), 1.4, -44.0)
            self._fit_s, self._fit_x, self._fit_y = 1.0, 0.0, 0.0
            self._jaw, self.head_found, self._face_pts = 0.45 + 0.45 * math.sin(t * 1.4), True, None
            base = np.array(self._meta["demoHand"], dtype=np.float32)
            c, k = base[9], 0.0021 * RH / RW * (4.0 / 3.0)
            dh = np.column_stack([0.22 - (base[:, 0] - c[0]) * k, 0.56 + (base[:, 2] - c[2]) * k * (RW / RH), (base[:, 1] - c[1]) * k]).astype(np.float32)
            active_hands = [("Right", dh)]
        elif not self.paused and self._face_det is not None and (frame_seq <= 0 or frame_seq != self._last_face_seq):
            t0 = time.perf_counter()
            small = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            self._face_ts_ms = max(self._face_ts_ms + 1, int(t0 * 1000))
            res = self._face_det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._face_ts_ms)
            self.last_face_ms = (time.perf_counter() - t0) * 1000.0
            self.avg_face_ms = self.last_face_ms if self.avg_face_ms == 0.0 else (0.85 * self.avg_face_ms + 0.15 * self.last_face_ms)
            self._last_face_seq = frame_seq
            if res.face_landmarks and res.facial_transformation_matrixes:
                lms_arr = np.array([(p.x, p.y, p.z) for p in res.face_landmarks[0]], dtype=np.float32)
                jaw = 0.0
                if res.face_blendshapes:
                    for c in res.face_blendshapes[0]:
                        if c.category_name == "jawOpen":
                            jaw = float(c.score); break
                self._update_head(res.facial_transformation_matrixes[0], lms_arr, jaw)
                self._face_pts, self._last_face_at = lms_arr, now
            elif now - self._last_face_at > 0.25:
                self.head_found, self._face_pts = False, None

        raw_rigs = [self._hand_world_meshes(lms, lbl == "Right", idx) for idx, (lbl, lms) in enumerate(active_hands[:2])] if self.layers["hands"] else []
        hand_rigs = [r for r in raw_rigs if r is not None]
        if self._meshes and (self.head_found or hand_rigs):
            orig_frame = frame.copy() if self.reveal == "lens" else None
            self._veil_mask.fill(0)
            MVP, MV, P_mat = self._proj_matrix()
            clip_on, cvec, cw = self._clip_spec()

            if self.head_found and "skin" in self._meshes:
                sv, st, _ = self._meshes["skin"]
                st_c, _ = self._apply_clip(sv, st, np.zeros((len(st), 3), np.float32), clip_on, cvec, cw)
                pts, ok_t, _ = self._project_pts(sv, st_c, MVP)
                if pts is not None:
                    t_sel = st_c[ok_t]
                    ym = (sv[t_sel[:, 0], 1] + sv[t_sel[:, 1], 1] + sv[t_sel[:, 2], 1]) * (1.0 / 3.0)
                    keep = ym > -11.5
                    if np.any(keep):
                        cv2.fillPoly(self._veil_mask, pts[keep], 255)
            for _, h_lms in (active_hands[:2] if self.layers["hands"] else ()):
                hp = np.column_stack([h_lms[:, 0] * RW, h_lms[:, 1] * RH]).astype(np.int32)
                dw = max(6, int(math.hypot(hp[5, 0] - hp[17, 0], hp[5, 1] - hp[17, 1]) * 0.36))
                cv2.fillPoly(self._veil_mask, [hp[[0, 1, 2, 5, 9, 13, 17]]], 255)
                for chain in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
                    cv2.polylines(self._veil_mask, [hp[list(chain)]], False, 255, dw, cv2.LINE_AA)

            veil_strength = max(0.0, 1.0 - self.real) * 0.90
            if veil_strength > 0.02:
                vx, vy, vw, vh = cv2.boundingRect(self._veil_mask)
                if vw > 0 and vh > 0:
                    vx0, vy0 = max(0, vx - 8), max(0, vy - 8)
                    vx1, vy1 = min(RW, vx + vw + 8), min(RH, vy + vh + 8)
                    fx0, fy0, fx1, fy1 = vx0 * 2, vy0 * 2, min(WIN_W, vx1 * 2), min(WIN_H, vy1 * 2)
                    blur_roi = cv2.GaussianBlur(self._veil_mask[vy0:vy1, vx0:vx1], (15, 15), 0)
                    vm_roi = cv2.resize(blur_roi, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR)
                    a_u16 = np.clip(np.rint(vm_roi.astype(np.float32) * (veil_strength * (256.0 / 255.0))), 0, 256).astype(np.uint16)[..., None]
                    inv_u16 = 256 - a_u16
                    roi_f = frame[fy0:fy1, fx0:fx1]
                    veil_tint = np.array([4, 7, 13], dtype=np.uint16) * a_u16
                    frame[fy0:fy1, fx0:fx1] = ((roi_f.astype(np.uint16) * inv_u16 + veil_tint) >> 8).astype(np.uint8)

            rot3 = MV[:3, :3]
            heavy = int(self.layers["skull"]) + int(self.layers["brain"]) + int(self.layers["muscles"])
            share = 1.0 / (0.4 + 0.6 * max(1, heavy))
            eye3 = np.eye(3, dtype=np.float32)

            if self.style == "xray":
                gx0, gy0, gx1, gy1 = RW, RH, 0, 0
                if self.head_found:
                    for nm, ly, is_fade in (("skin", "outline", True), ("muscles", "muscles", False), ("cranium", "skull", False),
                                            ("jaw", "skull", False), ("eyes", "eyes", False), ("cerebrum", "brain", False), ("hindbrain", "brain", False)):
                        if not self.layers[ly] or nm not in self._meshes: continue
                        v, t, tn = self._meshes[nm]
                        vh, th, nh, _ = self._head_tri_transform(nm, v, t, tn)
                        th, nh = self._apply_clip(vh, th, nh, clip_on, cvec, cw)
                        g = self.bright * XRAY_GAIN[nm] * (1.0 if ly == "outline" else share)
                        bb = self._draw_xray_mesh(vh, th, nh, MVP, rot3, XRAY_BGR[nm], g, ortho=False, fade=is_fade)
                        if bb is not None:
                            gx0, gy0 = min(gx0, bb[0]), min(gy0, bb[1])
                            gx1, gy1 = max(gx1, bb[2]), max(gy1, bb[3])
                for hv, ht, hn in hand_rigs:
                    bb = self._draw_xray_mesh(hv, ht, hn, MVP, eye3, XRAY_BGR["hands"], self.bright * 1.15, ortho=True)
                    if bb is not None:
                        gx0, gy0 = min(gx0, bb[0]), min(gy0, bb[1])
                        gx1, gy1 = max(gx1, bb[2]), max(gy1, bb[3])
                if gx1 > gx0 and gy1 > gy0:
                    gx0, gy0 = max(0, gx0 - 2), max(0, gy0 - 2)
                    gx1, gy1 = min(RW, gx1 + 2), min(RH, gy1 + 2)
                    fx0, fy0, fx1, fy1 = gx0 * 2, gy0 * 2, min(WIN_W, gx1 * 2), min(WIN_H, gy1 * 2)
                    glow_sub = self._glow_acc[gy0:gy1, gx0:gx1]
                    glow_roi = cv2.GaussianBlur(glow_sub, (3, 3), 0)
                    up_glow = cv2.resize(glow_roi, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR)
                    f_roi = frame[fy0:fy1, fx0:fx1]
                    cv2.add(f_roi, up_glow, dst=f_roi)
                    glow_sub.fill(0)
            else:
                self._solid_buf.fill(0); self._solid_mask.fill(0)
                solid_items = []
                if self.head_found:
                    for nm, ly in (("muscles", "muscles"), ("cranium", "skull"), ("jaw", "skull"), ("eyes", "eyes"), ("cerebrum", "brain"), ("hindbrain", "brain")):
                        if not self.layers[ly] or nm not in self._meshes: continue
                        v, t, tn = self._meshes[nm]
                        vh, th, nh, _ = self._head_tri_transform(nm, v, t, tn)
                        th, nh = self._apply_clip(vh, th, nh, clip_on, cvec, cw)
                        solid_items.append((vh, th, nh, (MVP, rot3), SOLID_BGR[nm], False))
                for hv, ht, hn in hand_rigs:
                    solid_items.append((hv, ht, hn, eye3, SOLID_BGR["hands"], True))
                self._draw_solid_pass(solid_items, self.bright)
                sx, sy, sw, sh = cv2.boundingRect(self._solid_mask)
                if sw > 0 and sh > 0:
                    fx0, fy0, fx1, fy1 = sx * 2, sy * 2, min(WIN_W, (sx + sw) * 2), min(WIN_H, (sy + sh) * 2)
                    sb_up = cv2.resize(self._solid_buf[sy:sy + sh, sx:sx + sw], (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR)
                    sm_up = cv2.resize(self._solid_mask[sy:sy + sh, sx:sx + sw], (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR)
                    op = max(0.25, 1.0 - self.real * 0.65)
                    a_u16 = np.clip(np.rint(sm_up.astype(np.float32) * (op * (256.0 / 255.0))), 0, 256).astype(np.uint16)[..., None]
                    inv_u16 = 256 - a_u16
                    roi_f = frame[fy0:fy1, fx0:fx1]
                    frame[fy0:fy1, fx0:fx1] = ((roi_f.astype(np.uint16) * inv_u16 + sb_up.astype(np.uint16) * a_u16) >> 8).astype(np.uint8)

            lens_xy_r: Optional[Tuple[int, int, int]] = None
            if orig_frame is not None:
                rad = int((0.08 + 0.30 * self.cut) * WIN_W)
                if active_hands: cx, cy = int(active_hands[0][1][8, 0] * WIN_W), int(active_hands[0][1][8, 1] * WIN_H)
                elif self._face_pts is not None: cx, cy = int(self._face_pts[1, 0] * WIN_W), int(self._face_pts[1, 1] * WIN_H)
                elif mouse.pos != (0, 0): cx, cy = mouse.pos
                else: cx, cy = WIN_W // 2, WIN_H // 2
                pad = rad + 18
                lx0, ly0, lx1, ly1 = max(0, cx - pad), max(0, cy - pad), min(WIN_W, cx + pad), min(WIN_H, cy + pad)
                if lx1 > lx0 and ly1 > ly0:
                    patch_m = np.zeros((ly1 - ly0, lx1 - lx0), dtype=np.uint8)
                    cv2.circle(patch_m, (cx - lx0, cy - ly0), rad, 255, -1, cv2.LINE_AA)
                    patch_blur = cv2.GaussianBlur(patch_m, (31, 31), 0)
                    a_u16 = (patch_blur.astype(np.uint16) * 256 // 255)[..., None]
                    inv_u16 = 256 - a_u16
                    blended = (orig_frame[ly0:ly1, lx0:lx1].astype(np.uint16) * inv_u16 + frame[ly0:ly1, lx0:lx1].astype(np.uint16) * a_u16) >> 8
                    orig_frame[ly0:ly1, lx0:lx1] = blended.astype(np.uint8)
                    np.copyto(frame, orig_frame)
                cv2.circle(frame, (cx, cy), rad, ACCENT_CYAN, 2, cv2.LINE_AA)
                lens_xy_r = (cx, cy, rad)

            if self.show_labels:
                self._draw_labels(frame, P_mat, MV, active_hands, lens_xy_r)

            if self.show_data and self._face_pts is not None:
                for fx, fy in self._face_pts[::3, :2]:
                    cv2.circle(frame, (int(fx * WIN_W), int(fy * WIN_H)), 1, ACCENT_GREEN, -1)
                for _, h_lms in active_hands[:2]:
                    hp = [(int(p[0] * WIN_W), int(p[1] * WIN_H)) for p in h_lms]
                    for a, b in BONE_PAIRS + ((0, 1), (0, 5), (0, 17), (5, 9), (9, 13), (13, 17)):
                        cv2.line(frame, hp[a], hp[b], ACCENT_ORANGE, 1, cv2.LINE_AA)

        self._draw_hud(frame, hand, mouse, key, active_hands)
        return frame
