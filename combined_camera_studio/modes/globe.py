"""3D Globe mode integrated from chrisoh-zip/3d-globe."""

import os
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ui_helpers import ACCENT_CYAN, ACCENT_GREEN, Button, TEXT_PRIMARY, glass_panel
from vision import HAND_CONNECTIONS, HandData, ROOT_DIR, WIN_H, WIN_W

EARTH_TEX_PATH = os.path.join(ROOT_DIR, "assets", "earth.jpg")
SPIN_DRAG, SPIN_FRICTION, SWIPE_GAIN, MAX_SPIN_SPEED, DEFAULT_SPIN_SPEED, POSE_GRACE = 0.45, 0.18, 4.0, 9.0, -1.2, 0.2


def palm_size(points: np.ndarray) -> float:
    return float(max(np.linalg.norm(points[0] - points[9]), 0.025))


def detect_pinches(hands: Dict[str, np.ndarray], aspect: float, pinching: Dict[str, bool]):
    active, current = {}, {}
    for label, points in hands.items():
        p = np.asarray(points)[:, :2]
        metric = p * [aspect, 1.0]
        gap = float(np.linalg.norm(metric[4] - metric[8])) / palm_size(metric)
        current[label] = gap < (0.50 if pinching.get(label, False) else 0.35)
        if current[label]:
            active[label] = (p[4] + p[8]) * 0.5
    return active, current


def two_fingers_up(points: np.ndarray, aspect: float) -> bool:
    p = np.asarray(points)[:, :2] * [aspect, 1.0]
    palm = palm_size(p)
    return all(np.linalg.norm(p[t] - p[0]) > 1.08 * np.linalg.norm(p[j] - p[0]) and p[t, 1] < p[j, 1] - 0.03 * palm
               for t, j in ((8, 6), (12, 10)))


class Controls:
    """Two-hand pinch summon, resize/move, and two-finger spin physics from 3d-globe."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.visible, self.armed, self.yaw, self.pitch = False, False, 0.0, 0.12
        self.center = np.array([0.5, 0.5], dtype=np.float64)
        self.diameter, self.spin_speed = 0.25, 0.0
        self.pinching: Dict[str, bool] = {}
        self.last_time: Optional[float] = None
        self.swipe_anchor, self.last_pose_time, self.pose_pincher = None, -float("inf"), None

    @property
    def spinning(self) -> bool:
        return self.spin_speed < 0

    def update(self, hands: Dict[str, np.ndarray], aspect: float = 16 / 9, now: Optional[float] = None):
        now = time.perf_counter() if now is None else now
        dt = 0.0 if self.last_time is None else max(0.0, now - self.last_time)
        self.last_time = now
        active, self.pinching = detect_pinches(hands, aspect, self.pinching)
        if len(active) == 2:
            self._update_globe(active, aspect); return
        self.armed = False
        self._update_spin(hands, active, aspect, now, dt)

    def _update_globe(self, active: Dict[str, np.ndarray], aspect: float):
        self.spin_speed, self.last_pose_time, self.pose_pincher, self.swipe_anchor = 0.0, -float("inf"), None, None
        a, b = active.values()
        dist = float(np.linalg.norm((a - b) * [aspect, 1.0]))
        if not self.visible:
            if dist < 0.18: self.armed = True
            if self.armed and dist > 0.25:
                self.visible, self.center, self.diameter = True, (a + b) / 2.0, float(np.clip(dist * 0.85, 0.14, 0.88))
        else:
            self.center += ((a + b) / 2.0 - self.center) * 0.35
            self.diameter = float(np.clip(self.diameter + (dist * 0.85 - self.diameter) * 0.35, 0.14, 0.88))

    def coast(self, dt: float):
        speed = abs(self.spin_speed)
        if speed == 0.0 or dt <= 0.0:
            return
        offset = SPIN_FRICTION / SPIN_DRAG
        stop_t = float(np.log1p(speed / offset) / SPIN_DRAG)
        elapsed = min(dt, stop_t)
        decay = float(np.exp(-SPIN_DRAG * elapsed))
        self.yaw -= (speed + offset) * (1.0 - decay) / SPIN_DRAG - offset * elapsed
        self.spin_speed = 0.0 if dt >= stop_t else -((speed + offset) * decay - offset)

    def _update_spin(self, hands: Dict[str, np.ndarray], active: Dict[str, np.ndarray], aspect: float, now: float, dt: float):
        ptr = next((lbl for lbl, p in hands.items() if lbl not in active and two_fingers_up(p, aspect)), None)
        swipe_spd, valid = None, (self.visible and len(active) == 1 and ptr is not None)
        if valid:
            self.last_pose_time, self.pose_pincher = now, next(iter(active))
            x = float(np.asarray(hands[ptr])[[8, 12], 0].mean()) * aspect
            if self.swipe_anchor is not None and self.swipe_anchor[0] == ptr:
                dx = x - self.swipe_anchor[1]
                if 0.0 < dt <= 0.15 and -0.15 < dx < 0.0 and (dx / dt) < -0.08:
                    swipe_spd = max(-MAX_SPIN_SPEED, SWIPE_GAIN * (dx / dt))
            self.swipe_anchor = (ptr, x)
        else:
            self.swipe_anchor = None

        if self.visible:
            if valid or (len(active) == 1 and self.pose_pincher in active and now - self.last_pose_time <= POSE_GRACE):
                self.spin_speed = swipe_spd if swipe_spd is not None else (DEFAULT_SPIN_SPEED if abs(self.spin_speed) < 0.08 else self.spin_speed)
                self.yaw += self.spin_speed * min(dt, 0.15)
            else:
                self.coast(dt)


class Earth:
    """Textured shaded 3D sphere renderer adapted from chrisoh-zip/3d-globe."""

    def __init__(self, tex_path: str = EARTH_TEX_PATH, mesh_res: int = 320):
        self.texture = cv2.imread(tex_path)
        if self.texture is None:
            raise RuntimeError(f"Missing Earth texture: {tex_path}")
        self._default_res = int(mesh_res)
        self._luts: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._patch_cache: Optional[Tuple[float, float, int, np.ndarray, np.ndarray]] = None
        self._build_lut(self._default_res)

    def _build_lut(self, res: int):
        if res in self._luts:
            return self._luts[res]
        axis = np.linspace(-1.0, 1.0, res, dtype=np.float32)
        x, y = np.meshgrid(axis, axis)
        r2 = x * x + y * y
        mask = (r2 <= 1.0).astype(np.float32)
        z = np.sqrt(np.maximum(0.0, 1.0 - r2))
        normals = np.stack([x, -y, z], axis=-1)
        light = np.array([-0.6, 0.35, 0.72], dtype=np.float32)
        light /= np.linalg.norm(light)
        shade = (0.14 + 0.86 * np.clip(normals @ light, 0.0, 1.0))[..., None]
        rim_rgb = ((1.0 - z) ** 3)[..., None] * np.array([65.0, 27.0, 5.0], dtype=np.float32)
        lut = (normals, mask, shade, rim_rgb)
        self._luts[res] = lut
        return lut

    def _render_patch(self, yaw: float, pitch: float, size: int) -> Tuple[np.ndarray, np.ndarray]:
        y_q, p_q = round(float(yaw), 4), round(float(pitch), 4)
        c = self._patch_cache
        if c is not None and c[0] == y_q and c[1] == p_q and c[2] == size:
            return c[3], c[4]

        res = max(self._default_res, 480) if size > 400 else self._default_res
        normals, mask, shade, rim_rgb = self._build_lut(res)
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        rot = np.array([[cy, sy * sp, sy * cp], [0.0, cp, -sp], [-sy, cy * sp, cy * cp]], dtype=np.float32)
        n = normals @ rot
        th, tw = self.texture.shape[:2]
        u = ((np.arctan2(n[:, :, 0], n[:, :, 2]) / (2.0 * np.pi) + 0.5) * (tw - 1)).astype(np.float32)
        v = ((0.5 - np.arcsin(np.clip(n[:, :, 1], -1.0, 1.0)) / np.pi) * (th - 1)).astype(np.float32)
        tex_sample = cv2.remap(self.texture, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
        tex_sample *= shade
        tex_sample += rim_rgb
        np.clip(tex_sample, 0.0, 255.0, out=tex_sample)
        surface = tex_sample.astype(np.uint8)
        interp = cv2.INTER_AREA if size < res else cv2.INTER_LINEAR
        globe = cv2.resize(surface, (size, size), interpolation=interp) if size != res else surface
        alpha_f = cv2.resize(mask, (size, size), interpolation=interp) if size != res else mask
        alpha_u16 = np.clip(np.rint(alpha_f * 256.0), 0, 256).astype(np.uint16)[..., None]
        inv_u16 = (256 - alpha_u16)
        premult_u16 = globe.astype(np.uint16) * alpha_u16
        self._patch_cache = (y_q, p_q, size, premult_u16, inv_u16)
        return premult_u16, inv_u16

    def render_onto(self, frame: np.ndarray, yaw: float, pitch: float, center: np.ndarray, diameter: float):
        h, w = frame.shape[:2]
        size = max(2, round(h * diameter))
        premult_u16, inv_u16 = self._render_patch(yaw, pitch, size)
        cx, cy = round(float(center[0]) * w), round(float(center[1]) * h)
        left, top = cx - size // 2, cy - size // 2
        x0, y0, x1, y1 = max(0, left), max(0, top), min(w, left + size), min(h, top + size)
        if x1 <= x0 or y1 <= y0:
            return
        sl = np.s_[y0 - top:y1 - top, x0 - left:x1 - left]
        roi = frame[y0:y1, x0:x1]
        blended = (roi.astype(np.uint16) * inv_u16[sl] + premult_u16[sl]) >> 8
        frame[y0:y1, x0:x1] = blended.astype(np.uint8)


def compose(renderer: Earth, control: Controls, background: np.ndarray, hands=None) -> np.ndarray:
    frame = background.copy()
    if control.visible:
        renderer.render_onto(frame, control.yaw, control.pitch, control.center, control.diameter)
    if hands:
        draw_globe_hands(frame, hands, control.pinching)
    return frame


def draw_globe_hands(frame: np.ndarray, hands: Dict[str, np.ndarray], pinching: Dict[str, bool]):
    h, w = frame.shape[:2]
    for label, points in hands.items():
        xy = np.rint(np.asarray(points)[:, :2] * [w - 1, h - 1]).astype(np.int32)
        col = (185, 255, 65) if label == "Left" else (255, 160, 210)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, tuple(xy[a]), tuple(xy[b]), (28, 24, 20), 5, cv2.LINE_AA)
            cv2.line(frame, tuple(xy[a]), tuple(xy[b]), col, 2, cv2.LINE_AA)
        for pt in xy:
            cv2.circle(frame, tuple(pt), 4, (28, 24, 20), -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(pt), 2, col, -1, cv2.LINE_AA)
        if pinching.get(label, False):
            cv2.circle(frame, tuple(np.rint((xy[4] + xy[8]) * 0.5).astype(int)), 12, (245, 250, 255), 2, cv2.LINE_AA)


class GlobeMode:
    name = "3D Globe"

    def __init__(self):
        self.earth, self.control = Earth(), Controls()
        self.btn_freeze = Button(WIN_W - 465, 16, 140, 36, "Freeze [Space]")
        self.btn_summon = Button(WIN_W - 315, 16, 145, 36, "Summon [C]")
        self.btn_reset = Button(WIN_W - 160, 16, 135, 36, "Reset [R]")
        self.reset()

    def reset(self, visible: bool = True):
        self.control.reset()
        self.control.visible, self.control.diameter = visible, (0.42 if visible else 0.25)
        self.frozen, self._mouse_last, self._hand_drag_last = False, None, None

    def toggle_pause(self) -> bool:
        self.frozen = not self.frozen
        if self.frozen: self.control.spin_speed = 0.0
        return self.frozen

    def update_and_render(self, frame: np.ndarray, hand: HandData, mouse, key: int) -> Optional[str]:
        if key == ord(" "): self.toggle_pause()
        elif key == ord("r"): self.reset(visible=True)
        elif key == ord("c"): self.reset(visible=False)
        elif key in (ord("+"), ord("=")): self.control.diameter = float(np.clip(self.control.diameter + 0.04, 0.14, 0.88))
        elif key in (ord("-"), ord("_")): self.control.diameter = float(np.clip(self.control.diameter - 0.04, 0.14, 0.88))

        for ptr, clicked in ((mouse.pos, mouse.just_released), (hand.pinch_center, hand.pinch_started)):
            if clicked and ptr is not None:
                if self.btn_freeze.contains(ptr): self.toggle_pause()
                elif self.btn_summon.contains(ptr): self.reset(visible=False)
                elif self.btn_reset.contains(ptr): self.reset(visible=True)

        hands = hand.hands_by_label
        if hands and (len(hands) >= 2 or not self.control.visible):
            self._hand_drag_last = None
            if not self.frozen:
                self.control.update(hands, WIN_W / WIN_H)
        else:
            now = time.perf_counter()
            dt = 0.0 if self.control.last_time is None else max(0.0, now - self.control.last_time)
            self.control.last_time = now
            if hands:
                _, self.control.pinching = detect_pinches(hands, WIN_W / WIN_H, self.control.pinching)
            else:
                self.control.pinching = {}
            if not self.frozen:
                self.control.coast(dt)
            if hands and hand.is_pinching and hand.pinch_center is not None:
                if self._hand_drag_last is not None:
                    self.control.yaw += (hand.pinch_center[0] - self._hand_drag_last[0]) * 0.008
                    self.control.pitch = float(np.clip(self.control.pitch + (hand.pinch_center[1] - self._hand_drag_last[1]) * 0.006, -1.2, 1.2))
                self._hand_drag_last = hand.pinch_center
            else:
                self._hand_drag_last = None

        over_hud = any(b.contains(mouse.pos) for b in (self.btn_freeze, self.btn_summon, self.btn_reset))
        if mouse.down and not over_hud and self.control.visible:
            if self._mouse_last is not None:
                self.control.yaw += (mouse.pos[0] - self._mouse_last[0]) * 0.008
                self.control.pitch = float(np.clip(self.control.pitch + (mouse.pos[1] - self._mouse_last[1]) * 0.006, -1.2, 1.2))
            self._mouse_last = mouse.pos
        else:
            self._mouse_last = None
        if mouse.wheel != 0:
            self.control.diameter = float(np.clip(self.control.diameter + mouse.wheel * 0.04, 0.14, 0.88))

        if self.control.visible:
            self.earth.render_onto(frame, self.control.yaw, self.control.pitch, self.control.center, self.control.diameter)
        if hands:
            draw_globe_hands(frame, hands, self.control.pinching)

        self.btn_freeze.active, self.btn_summon.active = self.frozen, not self.control.visible
        for b, acc in ((self.btn_freeze, ACCENT_CYAN), (self.btn_summon, ACCENT_GREEN), (self.btn_reset, ACCENT_CYAN)):
            b.draw(frame, hovered=b.contains(mouse.pos) or b.contains(hand.pinch_center), accent=acc)

        hint = ("Summon: pinch BOTH hands together (<0.18), then pull apart (or click Reset [R])" if not self.control.visible
                else ("PAUSED: Pinch-drag or mouse drag to inspect | Space/Open-Palm resume" if self.frozen
                      else "2 hands: both pinch=move/resize | 1 pinch + 2 fingers up=spin | 1 hand/mouse: drag"))
        glass_panel(frame, 20, WIN_H - 46, WIN_W - 40, 34, alpha=0.62, border_color=ACCENT_CYAN)
        cv2.putText(frame, f"{hint}  |  Size:{self.control.diameter:.2f}", (34, WIN_H - 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_PRIMARY, 1, cv2.LINE_AA)
        return None
