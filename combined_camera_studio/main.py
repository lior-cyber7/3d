"""Combined Camera Studio -- Single-window, single-camera interactive desktop app."""

import argparse, textwrap, threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import cv2, numpy as np
from modes import AirDrawingMode, GlobeMode, SelfiePuzzleMode, XRayMirrorMode
from object_detector import YoloObjectDetector
from ui_helpers import ACCENT_CYAN, ACCENT_GREEN, ACCENT_ORANGE, ACCENT_PURPLE, ACCENT_RED, Button, FONT, FONT_SMALL, FPSCounter, FingertipFX, TEXT_MUTED, TEXT_PRIMARY, ToastQueue, draw_ar_hand_hud, draw_pointer, glass_panel
from vision import CALIBRATION_PATH, CALIBRATION_PRESETS, CameraSource, DEFAULT_CALIBRATION, HandData, HandTracker, WIN_H, WIN_W, clamp_calibration, detect_available_cameras, load_calibration, normalize_camera_input, save_calibration

WIN_NAME = "Combined Camera Studio"
MODE_MENU, MODE_SETTINGS, MODE_CALIBRATE = "MENU", "SETTINGS", "CALIBRATE"
MODE_GLOBE, MODE_DRAW, MODE_PUZZLE, MODE_XRAY = "3D_GLOBE", "AIR_DRAWING", "SELFIE_PUZZLE", "XRAY_MIRROR"
_MENU_BG = np.full((WIN_H, WIN_W, 3), (14, 16, 26), dtype=np.uint8)


@dataclass
class MouseState:
    pos: Tuple[int, int] = (0, 0)
    down: bool = False
    just_pressed: bool = False
    just_released: bool = False
    wheel: int = 0

    def end_frame(self):
        self.just_pressed = self.just_released = False
        self.wheel = 0


class StudioApp:
    """Coordinates shared camera, hand tracking, calibration, gestures, AR HUD, and 4 modes."""

    def __init__(self, camera_source: Optional[str] = None, flip: bool = True, headless: bool = False, calibration_path: str = CALIBRATION_PATH):
        self.calibration_path = calibration_path
        self.cfg: Dict[str, Any] = load_calibration(self.calibration_path)
        init_src = str(camera_source) if camera_source is not None else (self.cfg.get("camera_source") or "0")
        self.camera = CameraSource(init_src, WIN_W, WIN_H)
        self.tracker = HandTracker(cfg=self.cfg)
        self.fps, self.fx = FPSCounter(), FingertipFX(enabled=self.cfg["fx_enabled"])
        self.ar_hud_enabled = self.cfg["ar_hud_enabled"]
        self.toasts, self.mouse = ToastQueue(), MouseState()
        self.flip, self.headless = flip, headless
        self.screen = self.prev_screen = MODE_MENU
        self.running, self.help_open, self.last_app_fps = True, False, 0.0
        self.modes = {MODE_GLOBE: GlobeMode(), MODE_DRAW: AirDrawingMode(), MODE_PUZZLE: SelfiePuzzleMode(), MODE_XRAY: XRayMirrorMode()}
        self.yolo = YoloObjectDetector(
            weights_path=self.cfg["yolo_model"],
            confidence=self.cfg["yolo_confidence"],
            enabled=self.cfg["yolo_enabled"],
            imgsz=self.cfg["yolo_imgsz"],
            iou=self.cfg["yolo_iou"],
        )
        self.camera_input, self.editing_camera = init_src, False
        self.camera_preset = "droidcam_wifi" if "://" in init_src else "builtin"
        self.detected_cameras: List[Dict[str, Any]] = []
        self.scanning_cameras = False

        self.cards = [
            (MODE_GLOBE, Button(48, 205, 278, 345, ""), "3D Globe",
             "Interactive textured Earth over live video. Pinch both hands to move, resize, or spin.", "2-Hand Pinch / Spin", ACCENT_CYAN),
            (MODE_DRAW, Button(350, 205, 278, 345, ""), "Air Drawing",
             "Draw glowing neon strokes in mid-air with particles, eraser, undo, and PNG save.", "Index=Draw | Fist=Stop", ACCENT_GREEN),
            (MODE_PUZZLE, Button(652, 205, 278, 345, ""), "Selfie Puzzle",
             "Pinch-drag a live selfie region, shuffle into 9 tiles, and solve by hand or mouse.", "Pinch & Drag Tiles", ACCENT_ORANGE),
            (MODE_XRAY, Button(954, 205, 278, 345, ""), "X-Ray Mirror",
             "Native 3D skull, brain, muscles & hand bones over live shared camera.", "Face + 2 Hands (Native)", ACCENT_PURPLE),
        ]
        self.btn_cal = Button(WIN_W - 445, 42, 138, 38, "Calibrate [K]")
        self.btn_settings = Button(WIN_W - 297, 42, 127, 38, "Settings [S]")
        self.btn_quit = Button(WIN_W - 160, 42, 105, 38, "Quit [Q]")
        self.btn_yolo_menu = Button(WIN_W - 535, WIN_H - 46, 130, 32, "")
        self.btn_ar = Button(WIN_W - 395, WIN_H - 46, 120, 32, "")
        self.btn_fx = Button(WIN_W - 265, WIN_H - 46, 115, 32, "")
        self.btn_help = Button(WIN_W - 140, WIN_H - 46, 100, 32, "Help [H]")
        self.btn_menu = Button(16, 16, 98, 36, "Menu [M]")
        self.btn_yolo_bar = Button(478, 16, 94, 36, "")
        self.btn_yolo_dn, self.btn_yolo_up = Button(574, 16, 24, 36, "-"), Button(600, 16, 24, 36, "+")
        self.btn_yolo_res = Button(626, 16, 48, 36, "640p")

        self.btn_mode_builtin = Button(92, 116, 224, 38, "Built-in / USB Cam")
        self.btn_mode_dc_usb = Button(328, 116, 210, 38, "DroidCam (USB)")
        self.btn_mode_dc_wifi = Button(550, 116, 210, 38, "DroidCam (Wi-Fi)")
        self.btn_cam_scan = Button(774, 116, 176, 38, "Detect Cameras")
        self.btn_cam_slots = [Button(92 + (i % 2) * 345, 198 + (i // 2) * 46, 335, 38, "") for i in range(4)]
        self.btn_cam_box, self.btn_cam_apply = Button(92, 334, 515, 42, ""), Button(619, 334, 165, 42, "Connect / Apply")
        self.btn_mirror = Button(92, 428, 210, 38, "")
        self.btn_conf_dn, self.btn_conf_up = Button(490, 428, 44, 38, "-"), Button(618, 428, 44, 38, "+")
        self.btn_set_cal, self.btn_set_back = Button(92, 588, 190, 44, "Calibrate [K]"), Button(298, 588, 190, 44, "Back [Esc]")

        self.cal_presets = {k: Button(756 + i * 102, 118, 94, 34, k) for i, k in enumerate(["Low", "Balanced", "High"])}
        self.btn_cal_reset = Button(1062, 118, 162, 34, "Reset Default")
        self.cal_rows = [
            ("sensitivity", "Pointer Sens", 0.10, Button(960, 176, 44, 30, "-"), Button(1110, 176, 44, 30, "+")),
            ("usable_area", "Usable Area", 0.05, Button(960, 218, 44, 30, "-"), Button(1110, 218, 44, 30, "+")),
            ("pinch_threshold", "Pinch Thresh", 0.005, Button(960, 260, 44, 30, "-"), Button(1110, 260, 44, 30, "+")),
            ("stability_frames", "Stability", 1, Button(960, 302, 44, 30, "-"), Button(1110, 302, 44, 30, "+")),
            ("smoothing", "Smoothing", 0.05, Button(960, 344, 44, 30, "-"), Button(1110, 344, 44, 30, "+")),
        ]
        self.btn_cal_fx, self.btn_cal_ar = Button(756, 408, 224, 34, ""), Button(996, 408, 228, 34, "")
        self.btn_cal_pause, self.btn_cal_thumbs = Button(756, 452, 224, 34, ""), Button(996, 452, 228, 34, "")
        self.btn_cal_peace, self.btn_cal_save = Button(756, 496, 224, 34, ""), Button(890, 588, 210, 42, "Save & Back [Esc]")

    def start(self): self.camera.open(self.camera_input)

    def refresh_detected_cameras(self, probe_fn=None, friendly_names=None):
        self.detected_cameras = detect_available_cameras(5, self.camera, probe_fn=probe_fn, friendly_names=friendly_names)
        self.scanning_cameras = False
        return self.detected_cameras

    def scan_cameras_async(self):
        if self.scanning_cameras: return
        self.scanning_cameras = True
        def _run():
            try: self.refresh_detected_cameras()
            finally: self.scanning_cameras = False
        threading.Thread(target=_run, daemon=True).start()

    def connect_camera(self, raw_source: str, friendly_label: str = "") -> bool:
        norm, err = normalize_camera_input(raw_source, droidcam_wifi=(self.camera_preset == "droidcam_wifi"))
        if err:
            self.camera.last_error = err; self.toasts.push("Invalid camera address"); return False
        self.camera_input = norm
        ok = self.camera.open(norm, friendly_label=friendly_label)
        if ok:
            self.cfg["camera_source"] = self.camera.source_str
            if "://" in self.camera.source_str: self.cfg["last_droidcam_url"] = self.camera.source_str
            save_calibration(self.cfg, self.calibration_path)
            self.toasts.push(f"Connected: {self.camera.source_kind}")
        else:
            self.toasts.push("Camera connection failed")
        return ok

    def _apply_cfg(self, persist: bool = True):
        self.cfg = clamp_calibration(self.cfg)
        self.tracker.apply_calibration(self.cfg)
        self.fx.set_enabled(self.cfg["fx_enabled"])
        self.ar_hud_enabled = self.cfg["ar_hud_enabled"]
        self.yolo.set_model(self.cfg["yolo_model"])
        self.yolo.set_confidence(self.cfg["yolo_confidence"])
        self.yolo.set_iou(self.cfg["yolo_iou"])
        self.yolo.set_imgsz(self.cfg["yolo_imgsz"])
        if self.yolo.enabled != self.cfg["yolo_enabled"]:
            self.yolo.set_enabled(self.cfg["yolo_enabled"])
        if persist:
            save_calibration(self.cfg, self.calibration_path)

    def apply_preset(self, name: str):
        if name in CALIBRATION_PRESETS:
            self.cfg.update(CALIBRATION_PRESETS[name]); self.cfg["preset"] = name; self._apply_cfg(True)

    def reset_calibration(self):
        cam_src, dc_url = self.cfg.get("camera_source", ""), self.cfg.get("last_droidcam_url", "")
        self.cfg = dict(DEFAULT_CALIBRATION)
        self.cfg["camera_source"], self.cfg["last_droidcam_url"] = cam_src, dc_url
        self._apply_cfg(True)

    def switch_mode(self, target: str):
        if self.screen == MODE_XRAY and target != MODE_XRAY:
            self.modes[MODE_XRAY].deactivate()
        if target in self.modes and target != self.screen:
            self.modes[target].reset()
            if target == MODE_XRAY:
                self.modes[MODE_XRAY].activate()
        if target in (MODE_SETTINGS, MODE_CALIBRATE) and self.screen not in (MODE_SETTINGS, MODE_CALIBRATE):
            self.prev_screen = self.screen
        self.editing_camera, self.help_open, self.screen = (target == MODE_SETTINGS and self.camera_preset == "droidcam_wifi"), False, target
        if target == MODE_SETTINGS and not self.headless and not self.detected_cameras:
            self.scan_cameras_async()
        self.tracker.set_num_hands(2 if target in (MODE_GLOBE, MODE_XRAY) else 1)
        self.tracker.debouncer.reset(); self.tracker.gesture_debouncer.reset()

    def _pointer(self, hand: HandData) -> Tuple[Optional[Tuple[int, int]], bool]:
        return ((hand.pinch_center if hand.is_pinching else hand.index_tip), hand.pinch_started) if hand.detected else (self.mouse.pos, self.mouse.just_released)

    def _handle_custom_gesture(self, hand: HandData):
        act = hand.action_gesture
        if not act:
            return
        if act == "PEACE" and self.cfg["gesture_peace"]:
            if self.screen != MODE_MENU:
                self.switch_mode(MODE_MENU)
            self.toasts.push("Peace sign: Main Menu")
        elif act == "THUMBS_UP" and self.cfg["gesture_thumbs"]:
            self.toasts.push(self.cfg["thumbs_phrase"])
        elif act == "OPEN_PALM" and self.cfg["gesture_pause"]:
            if self.screen in self.modes:
                self.toasts.push("Paused (Open Palm)" if self.modes[self.screen].toggle_pause() else "Resumed")
            else:
                self.toasts.push("Open Palm: Pause/Resume active in modes")

    def _toggle_yolo(self):
        en = self.yolo.toggle()
        self.cfg["yolo_enabled"] = en
        save_calibration(self.cfg, self.calibration_path)
        self.toasts.push(f"{self.yolo.model_name} ({self.yolo.device_label}) {'ON' if en else 'OFF'}")

    def _adjust_yolo_conf(self, delta: float):
        conf = self.yolo.set_confidence(self.yolo.confidence + delta)
        self.cfg["yolo_confidence"] = conf
        save_calibration(self.cfg, self.calibration_path)
        self.toasts.push(f"YOLO Confidence: {conf:.2f}")

    def _cycle_yolo_imgsz(self):
        sz = self.yolo.cycle_imgsz()
        self.cfg["yolo_imgsz"] = sz
        save_calibration(self.cfg, self.calibration_path)
        self.toasts.push(f"YOLO Inference Size: {sz}x{sz}")

    def _draw_overlays(self, frame: np.ndarray, hand: HandData):
        if self.ar_hud_enabled:
            draw_ar_hand_hud(frame, hand)
        self.fx.update_and_draw(frame, hand.index_tip, hand.is_pinching, bool(hand.pinch_started or hand.action_gesture))

    def _draw_help_overlay(self, frame: np.ndarray):
        if not self.help_open:
            return
        glass_panel(frame, WIN_W // 2 - 295, WIN_H // 2 - 190, 590, 380, alpha=0.90, border_color=ACCENT_CYAN)
        cv2.putText(frame, "Gestures & Shortcuts Guide", (WIN_W // 2 - 265, WIN_H // 2 - 150), FONT, 0.72, ACCENT_CYAN, 1, cv2.LINE_AA)
        for idx, (k, d) in enumerate([
            ("Pinch (Thumb+Index)", "Select menu cards, buttons & drag tiles"),
            ("Peace Sign", "Return to Main Menu (when enabled)"),
            ("Thumbs-Up", "Show confirmation toast (when enabled)"),
            ("Open Palm", "Pause / Resume in active modes"),
            ("3D Globe (2 Hands)", "Both pinch: summon/move/resize | Pinch+2 fingers: spin"),
            ("X-Ray Mirror [4]", "Native 3D anatomy & hands inside Studio (M returns)"),
            ("Keys: K / S / A / V / O / I", "Calibrate / Settings / AR / FX / YOLO / Res"),
            ("Keys: 1-4 / , . / H / M / Q", "Open Mode / YOLO Conf -+ / Help / Menu / Quit"),
        ]):
            ry = WIN_H // 2 - 106 + idx * 34
            cv2.putText(frame, k, (WIN_W // 2 - 265, ry), FONT_SMALL, 0.45, TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(frame, d, (WIN_W // 2 - 35, ry), FONT_SMALL, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

    def _render_menu(self, frame: np.ndarray, hand: HandData, key: int):
        cv2.addWeighted(frame, 0.35, _MENU_BG, 0.65, 0, dst=frame)
        glass_panel(frame, 40, 22, WIN_W - 80, 120, alpha=0.72, border_color=ACCENT_CYAN)
        cv2.putText(frame, "Combined Camera Studio", (70, 72), FONT, 1.12, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(frame, "Point with index finger and PINCH a card (or mouse / keys 1-4)", (72, 110), FONT_SMALL, 0.54, TEXT_MUTED, 1, cv2.LINE_AA)

        ptr, clicked = self._pointer(hand)
        for b, acc in ((self.btn_cal, ACCENT_PURPLE), (self.btn_settings, ACCENT_CYAN), (self.btn_quit, ACCENT_RED)):
            b.draw(frame, hovered=b.contains(ptr) or b.contains(self.mouse.pos), accent=acc)
        if not self.camera.is_live:
            glass_panel(frame, 48, 152, WIN_W - 96, 44, alpha=0.85, border_color=ACCENT_RED)
            cv2.putText(frame, f"Camera Error: {self.camera.last_error[:112]}", (68, 180), FONT_SMALL, 0.48, (140, 150, 255), 1, cv2.LINE_AA)

        for idx, (mode_id, box, title, desc, hint, accent) in enumerate(self.cards):
            hov = box.contains(ptr) or box.contains(self.mouse.pos)
            glass_panel(frame, box.x, box.y, box.w, box.h, 0.84, accent if hov else (75, 85, 115), (32, 38, 58) if hov else (20, 24, 38), 3 if hov else 1)
            cv2.putText(frame, f"[{idx + 1}]", (box.x + 20, box.y + 38), FONT_SMALL, 0.55, accent, 1, cv2.LINE_AA)
            cv2.putText(frame, title, (box.x + 20, box.y + 82), FONT, 0.84, TEXT_PRIMARY, 2, cv2.LINE_AA)
            cv2.line(frame, (box.x + 20, box.y + 102), (box.x + box.w - 20, box.y + 102), accent, 1)
            for li, line in enumerate(textwrap.wrap(desc, width=24)):
                cv2.putText(frame, line, (box.x + 20, box.y + 138 + li * 26), FONT_SMALL, 0.47, TEXT_MUTED, 1, cv2.LINE_AA)
            glass_panel(frame, box.x + 16, box.y + box.h - 66, box.w - 32, 44, alpha=0.75, border_color=accent)
            cv2.putText(frame, hint, (box.x + 26, box.y + box.h - 38), FONT_SMALL, 0.44, TEXT_PRIMARY, 1, cv2.LINE_AA)
            if clicked and box.contains(ptr):
                self.switch_mode(mode_id); return

        self.btn_yolo_menu.label, self.btn_yolo_menu.active = f"YOLO [O]: {'ON' if self.yolo.enabled else 'OFF'}", self.yolo.enabled
        self.btn_ar.label, self.btn_ar.active = f"AR [A]: {'ON' if self.ar_hud_enabled else 'OFF'}", self.ar_hud_enabled
        self.btn_fx.label, self.btn_fx.active = f"FX [V]: {'ON' if self.fx.enabled else 'OFF'}", self.fx.enabled
        self.btn_help.active = self.help_open
        for b, acc in ((self.btn_yolo_menu, ACCENT_GREEN), (self.btn_ar, ACCENT_CYAN), (self.btn_fx, ACCENT_PURPLE), (self.btn_help, ACCENT_CYAN)):
            b.draw(frame, hovered=b.contains(ptr) or b.contains(self.mouse.pos), accent=acc)

        for pt, trig in ((self.mouse.pos, self.mouse.just_released), (hand.pinch_center, hand.pinch_started)):
            if trig and pt:
                if self.btn_cal.contains(pt): self.switch_mode(MODE_CALIBRATE); return
                if self.btn_settings.contains(pt): self.switch_mode(MODE_SETTINGS); return
                if self.btn_quit.contains(pt): self.running = False; return
                if self.btn_yolo_menu.contains(pt): self._toggle_yolo()
                elif self.btn_ar.contains(pt): self.cfg["ar_hud_enabled"] = not self.cfg["ar_hud_enabled"]; self._apply_cfg(True)
                elif self.btn_fx.contains(pt): self.cfg["fx_enabled"] = not self.cfg["fx_enabled"]; self._apply_cfg(True)
                elif self.btn_help.contains(pt): self.help_open = not self.help_open

        if key in (ord("1"), ord("2"), ord("3"), ord("4")): self.switch_mode((MODE_GLOBE, MODE_DRAW, MODE_PUZZLE, MODE_XRAY)[key - ord("1")])
        elif key == ord("s"): self.switch_mode(MODE_SETTINGS)
        elif key == ord("k"): self.switch_mode(MODE_CALIBRATE)

        if self.yolo.enabled:
            self.yolo.draw_overlay(frame, draw_boxes=False, panel_pos=(48, 560))

        cw, ch = self.camera.capture_width or WIN_W, self.camera.capture_height or WIN_H
        ys = self.yolo.get_snapshot()
        yinfo = (
            f"{ys.model_name} {ys.device_label} {ys.infer_ms:.0f}ms {ys.imgsz}p c{self.yolo.confidence:.2f}"
            if self.yolo.enabled
            else f"OFF ({self.yolo.model_name} {self.yolo.device_label})"
        )
        status = (f"FPS:{self.last_app_fps:4.1f} | Cam:{self.camera.stream_fps:4.0f}fps ({cw}x{ch}) | "
                  f"MP:{self.tracker.avg_track_ms:4.1f}ms | {yinfo}")
        cv2.putText(frame, status[:94], (52, WIN_H - 24), FONT_SMALL, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
        HandTracker.draw_skeleton(frame, hand)
        self._draw_overlays(frame, hand)
        draw_pointer(frame, ptr, pinching=hand.is_pinching, label=hand.pose if hand.pose != "NONE" else ("PINCH" if hand.is_pinching else ""))

    def _render_calibration(self, frame: np.ndarray, hand: HandData, key: int):
        cam_view = frame.copy()
        frame[:] = (15, 17, 26)
        glass_panel(frame, 28, 20, WIN_W - 56, WIN_H - 40, alpha=0.92, border_color=ACCENT_PURPLE)
        cv2.putText(frame, "Hand & Gesture Calibration", (52, 60), FONT, 0.88, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(frame, f"App FPS: {self.last_app_fps:4.1f}  |  Track: {self.tracker.avg_track_ms:4.1f} ms  |  Preset: {self.cfg['preset']}",
                    (480, 58), FONT_SMALL, 0.48, ACCENT_CYAN, 1, cv2.LINE_AA)

        px, py, pw, ph = 52, 82, 672, 378
        HandTracker.draw_skeleton(cam_view, hand)
        if self.ar_hud_enabled:
            draw_ar_hand_hud(cam_view, hand)
        small_cam = cv2.resize(cam_view, (pw, ph))
        u = self.cfg["usable_area"]
        mx, my = int(pw * (1.0 - u) * 0.5), int(ph * (1.0 - u) * 0.5)
        cv2.rectangle(small_cam, (mx, my), (pw - mx - 1, ph - my - 1), ACCENT_GREEN, 2, cv2.LINE_AA)
        cv2.putText(small_cam, f"Usable Camera Area ({int(u*100)}%)", (mx + 8, max(20, my + 22)), FONT_SMALL, 0.46, ACCENT_GREEN, 1, cv2.LINE_AA)
        if hand.detected and hand.index_tip is not None:
            cv2.circle(small_cam, (int(hand.index_tip[0] * pw / WIN_W), int(hand.index_tip[1] * ph / WIN_H)), 8, ACCENT_CYAN, -1, cv2.LINE_AA)
        frame[py:py + ph, px:px + pw] = small_cam
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), ACCENT_CYAN if hand.detected else ACCENT_ORANGE, 2)

        glass_panel(frame, px, 474, pw, 156, alpha=0.75, border_color=(70, 82, 110))
        cv2.putText(frame, f"Pinch Meter: {hand.pinch_dist_norm:.3f}  (Threshold < {self.cfg['pinch_threshold']:.3f})   |   Pose: {hand.pose}",
                    (px + 16, 504), FONT_SMALL, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)
        bx, bw = px + 16, pw - 32
        cv2.rectangle(frame, (bx, 520), (bx + bw, 540), (38, 42, 60), -1)
        cv2.rectangle(frame, (bx, 520), (bx + (int(bw * min(1.0, hand.pinch_dist_norm / 0.14)) if hand.detected else 0), 540), ACCENT_GREEN if hand.is_pinching else ACCENT_CYAN, -1)
        th_x = bx + int(bw * min(1.0, self.cfg["pinch_threshold"] / 0.14))
        cv2.line(frame, (th_x, 514), (th_x, 546), ACCENT_RED, 2)
        msg1 = "Hand detected! Test pointer range & pinch inside green box." if hand.detected else "No hand detected: hold 1 hand palm-forward 40-80 cm from camera."
        msg2 = "Smoothing: lower = snappier, higher = steadier with slight delay." if hand.detected else "Check bright front lighting or Mirror Flip in Settings."
        cv2.putText(frame, msg1, (px + 16, 578), FONT_SMALL, 0.46, ACCENT_GREEN if hand.detected else ACCENT_ORANGE, 1, cv2.LINE_AA)
        cv2.putText(frame, msg2, (px + 16, 606), FONT_SMALL, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)

        ptr, clicked = self._pointer(hand)
        cv2.putText(frame, "Sensitivity Presets:", (756, 102), FONT_SMALL, 0.50, TEXT_PRIMARY, 1, cv2.LINE_AA)
        for name, btn in self.cal_presets.items():
            btn.active = self.cfg["preset"] == name
            btn.draw(frame, hovered=btn.contains(ptr) or btn.contains(self.mouse.pos), accent=ACCENT_PURPLE)
            if clicked and btn.contains(ptr):
                self.apply_preset(name); self.toasts.push(f"Preset: {name}")
        self.btn_cal_reset.draw(frame, hovered=self.btn_cal_reset.contains(ptr) or self.btn_cal_reset.contains(self.mouse.pos), accent=ACCENT_ORANGE)
        if clicked and self.btn_cal_reset.contains(ptr):
            self.reset_calibration(); self.toasts.push("Calibration reset")

        for field_k, label, step, b_dn, b_up in self.cal_rows:
            cy, val = b_dn.y + 21, self.cfg[field_k]
            txt = f"{val:.3f}" if field_k == "pinch_threshold" else (f"{val}f" if field_k == "stability_frames" else f"{val:.2f}")
            cv2.putText(frame, f"{label}:", (756, cy), FONT_SMALL, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(frame, txt, (1026, cy), FONT_SMALL, 0.50, ACCENT_CYAN, 1, cv2.LINE_AA)
            b_dn.draw(frame, hovered=b_dn.contains(ptr) or b_dn.contains(self.mouse.pos))
            b_up.draw(frame, hovered=b_up.contains(ptr) or b_up.contains(self.mouse.pos))
            if clicked and (b_dn.contains(ptr) or b_up.contains(ptr)):
                self.cfg[field_k] = val - step if b_dn.contains(ptr) else val + step
                self.cfg["preset"] = "Custom"; self._apply_cfg(True)

        cv2.putText(frame, "One-Euro Smoothing: higher = less jitter, slight delay", (756, 392), FONT_SMALL, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
        for btn, key_name, lbl in (
            (self.btn_cal_fx, "fx_enabled", "Fingertip FX"), (self.btn_cal_ar, "ar_hud_enabled", "AR Hand HUD"),
            (self.btn_cal_pause, "gesture_pause", "Open Palm Pause"), (self.btn_cal_thumbs, "gesture_thumbs", "Thumbs-Up Msg"),
            (self.btn_cal_peace, "gesture_peace", "Peace -> Menu"),
        ):
            btn.label, btn.active = f"{lbl}: {'ON' if self.cfg[key_name] else 'OFF'}", self.cfg[key_name]
            btn.draw(frame, hovered=btn.contains(ptr) or btn.contains(self.mouse.pos), accent=ACCENT_GREEN)
            if clicked and btn.contains(ptr):
                self.cfg[key_name] = not self.cfg[key_name]; self._apply_cfg(True)

        self.btn_cal_save.draw(frame, hovered=self.btn_cal_save.contains(ptr) or self.btn_cal_save.contains(self.mouse.pos), accent=ACCENT_CYAN)
        if (clicked and self.btn_cal_save.contains(ptr)) or key == 27:
            self._apply_cfg(True); self.toasts.push("Calibration saved"); self.switch_mode(self.prev_screen); return
        self.fx.update_and_draw(frame, hand.index_tip, hand.is_pinching, bool(hand.pinch_started))
        draw_pointer(frame, ptr, pinching=hand.is_pinching)

    def _render_settings(self, frame: np.ndarray, hand: HandData, key: int):
        cam_preview = frame.copy() if self.camera.is_live else None
        frame[:] = (16, 18, 28)
        glass_panel(frame, 60, 42, WIN_W - 120, WIN_H - 84, alpha=0.92, border_color=ACCENT_CYAN)
        cv2.putText(frame, "Camera & Tracking Settings", (92, 86), FONT, 0.90, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Active: {self.camera.source_kind}", (815, 84), FONT_SMALL, 0.52, ACCENT_GREEN if self.camera.is_live else ACCENT_ORANGE, 1, cv2.LINE_AA)

        if self.editing_camera and key != -1:
            if key in (8, 127): self.camera_input = self.camera_input[:-1]
            elif key == 13: self.connect_camera(self.camera_input)
            elif 32 <= key <= 126 and len(self.camera_input) < 100: self.camera_input += chr(key)

        self.btn_mode_builtin.active = self.camera_preset == "builtin"
        self.btn_mode_dc_usb.active = self.camera_preset == "droidcam_usb"
        self.btn_mode_dc_wifi.active = self.camera_preset == "droidcam_wifi"
        for b, acc in ((self.btn_mode_builtin, ACCENT_CYAN), (self.btn_mode_dc_usb, ACCENT_GREEN),
                       (self.btn_mode_dc_wifi, ACCENT_PURPLE), (self.btn_cam_scan, ACCENT_ORANGE)):
            b.draw(frame, hovered=b.contains(self.mouse.pos), accent=acc)

        cams = list(self.detected_cameras[:4])
        lbl_scan = "Scanning local cameras..." if self.scanning_cameras else "Available Local Cameras (Built-in / USB / DroidCam USB):"
        cv2.putText(frame, lbl_scan, (92, 184), FONT_SMALL, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)
        if not cams and not self.scanning_cameras:
            cv2.putText(frame, "No local indices found (press Detect Cameras or connect via DroidCam Wi-Fi below).", (92, 232), FONT_SMALL, 0.45, TEXT_MUTED, 1, cv2.LINE_AA)
        for i, cam_info in enumerate(cams):
            btn = self.btn_cam_slots[i]
            btn.label = f"{cam_info['label'][:22]} ({cam_info['res']})"
            btn.active = self.camera.is_live and str(self.camera.source_str) == cam_info["source"]
            btn.draw(frame, hovered=btn.contains(self.mouse.pos), accent=ACCENT_GREEN if "DroidCam" in cam_info["kind"] else ACCENT_CYAN)

        cv2.putText(frame, "Manual Camera Index or DroidCam Wi-Fi URL:", (92, 320), FONT_SMALL, 0.48, TEXT_PRIMARY, 1, cv2.LINE_AA)
        box = self.btn_cam_box
        glass_panel(frame, box.x, box.y, box.w, box.h, 0.95, ACCENT_GREEN if self.editing_camera else ACCENT_CYAN, (10, 12, 20), 2)
        cursor_ch = "_" if (self.editing_camera and int(cv2.getTickCount() / cv2.getTickFrequency() * 2) % 2 == 0) else ""
        shown_txt = (self.camera_input + cursor_ch)[-44:] if (self.camera_input or cursor_ch) else "192.168.x.x:4747 or http://<phone-ip>:4747/video"
        cv2.putText(frame, shown_txt, (box.x + 14, box.y + 27), FONT_SMALL, 0.52, TEXT_PRIMARY if self.camera_input else TEXT_MUTED, 1, cv2.LINE_AA)
        self.btn_cam_apply.draw(frame, hovered=self.btn_cam_apply.contains(self.mouse.pos), accent=ACCENT_GREEN)
        tips = {"droidcam_wifi": "DroidCam Wi-Fi: enter phone IP:4747 + Apply (auto tries /video & /mjpegfeed)",
                "droidcam_usb": "DroidCam USB: open DroidCam PC Client, click Detect Cameras, or enter index (1)",
                "builtin": "Built-in / USB: pick a detected camera above or type index (0, 1) / stream URL"}
        cv2.putText(frame, tips[self.camera_preset], (92, 398), FONT_SMALL, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)

        self.btn_mirror.label, self.btn_mirror.active = f"Mirror Flip: {'ON' if self.flip else 'OFF'}", self.flip
        self.btn_mirror.draw(frame, hovered=self.btn_mirror.contains(self.mouse.pos))
        cv2.putText(frame, "Hand Confidence:", (330, 453), FONT_SMALL, 0.50, TEXT_PRIMARY, 1, cv2.LINE_AA)
        self.btn_conf_dn.draw(frame, hovered=self.btn_conf_dn.contains(self.mouse.pos))
        cv2.putText(frame, f"{self.cfg['confidence']:.2f}", (554, 453), FONT_SMALL, 0.54, ACCENT_CYAN, 1, cv2.LINE_AA)
        self.btn_conf_up.draw(frame, hovered=self.btn_conf_up.contains(self.mouse.pos))

        cv2.putText(frame, f"Backend Info: {self.camera.buffer_prop_note}", (92, 498), FONT_SMALL, 0.44, TEXT_MUTED, 1, cv2.LINE_AA)
        status_msg = f"Connected: {self.camera.source_str}  ({self.camera.stream_fps:.1f} FPS)" if self.camera.is_live else self.camera.last_error
        cv2.putText(frame, status_msg[:76], (92, 534), FONT_SMALL, 0.48, ACCENT_GREEN if self.camera.is_live else ACCENT_RED, 1, cv2.LINE_AA)
        self.btn_set_cal.draw(frame, hovered=self.btn_set_cal.contains(self.mouse.pos), accent=ACCENT_PURPLE)
        self.btn_set_back.draw(frame, hovered=self.btn_set_back.contains(self.mouse.pos))

        px, py, pw, ph = 815, 174, 365, 206
        glass_panel(frame, px - 8, py - 8, pw + 16, ph + 188, alpha=0.72, border_color=(70, 82, 110))
        if cam_preview is not None:
            frame[py:py + ph, px:px + pw] = cv2.resize(cam_preview, (pw, ph))
        else:
            cv2.rectangle(frame, (px, py), (px + pw, py + ph), (22, 26, 40), -1)
            cv2.putText(frame, "Camera Offline", (px + 108, py + 110), FONT_SMALL, 0.60, ACCENT_RED, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), ACCENT_GREEN if self.camera.is_live else ACCENT_RED, 2)
        guide = ("Phone Setup (DroidCam):", "1. Wi-Fi: Enter phone IP:4747 above", "2. USB: Open DroidCam PC Client,", "   then pick 'DroidCam' or click Detect", "Applies cleanly to all 4 studio modes.")
        for gi, gtxt in enumerate(guide):
            cv2.putText(frame, gtxt, (px + 4, py + ph + 30 + gi * 28), FONT_SMALL, 0.43, ACCENT_CYAN if gi == 0 else TEXT_MUTED, 1, cv2.LINE_AA)

        ptr, clicked = self._pointer(hand)
        if clicked and ptr:
            if self.btn_mode_builtin.contains(ptr):
                self.camera_preset, self.editing_camera = "builtin", False
                loc = next((c for c in self.detected_cameras if "DroidCam" not in c["kind"]), None)
                self.connect_camera(loc["source"] if loc else "0", loc["label"] if loc else "")
            elif self.btn_mode_dc_usb.contains(ptr):
                self.camera_preset, self.editing_camera = "droidcam_usb", False
                if not self.detected_cameras and not self.headless: self.refresh_detected_cameras()
                dc = next((c for c in self.detected_cameras if "DroidCam" in c["kind"]), None)
                if dc: self.connect_camera(dc["source"], dc["label"])
                else: self.camera_input = "1"; self.toasts.push("Pick DroidCam index or click Detect")
            elif self.btn_mode_dc_wifi.contains(ptr):
                self.camera_preset, self.editing_camera = "droidcam_wifi", True
                if not self.camera_input or self.camera_input.isdigit():
                    self.camera_input = self.cfg.get("last_droidcam_url", "")
            elif self.btn_cam_scan.contains(ptr):
                self.scan_cameras_async(); self.toasts.push("Scanning cameras...")
            elif any(btn.contains(ptr) for btn in self.btn_cam_slots[:len(cams)]):
                for i, cam_info in enumerate(cams):
                    if self.btn_cam_slots[i].contains(ptr):
                        self.editing_camera = False
                        self.camera_preset = "droidcam_usb" if "DroidCam" in cam_info["kind"] else "builtin"
                        self.connect_camera(cam_info["source"], cam_info["label"]); break
            elif self.btn_cam_box.contains(ptr): self.editing_camera = True
            elif self.btn_cam_apply.contains(ptr): self.connect_camera(self.camera_input)
            elif self.btn_mirror.contains(ptr): self.flip = not self.flip
            elif self.btn_conf_dn.contains(ptr) or self.btn_conf_up.contains(ptr):
                self.cfg["confidence"] += -0.05 if self.btn_conf_dn.contains(ptr) else 0.05; self._apply_cfg(True)
            elif self.btn_set_cal.contains(ptr): self.switch_mode(MODE_CALIBRATE); return
            elif self.btn_set_back.contains(ptr): self.switch_mode(self.prev_screen); return
        if key == 27: self.switch_mode(self.prev_screen)
        draw_pointer(frame, ptr, pinching=hand.is_pinching)

    def step(self, frame_override: Optional[np.ndarray] = None, key: int = -1) -> np.ndarray:
        self.last_app_fps = self.fps.tick()
        if frame_override is not None:
            cam_ok, frame_seq = True, 0
            frame = cv2.resize(frame_override, (WIN_W, WIN_H), interpolation=cv2.INTER_AREA if frame_override.shape[1] > WIN_W else cv2.INTER_CUBIC) if frame_override.shape[:2] != (WIN_H, WIN_W) else frame_override.copy()
        else:
            ok, cam_frame, frame_seq = self.camera.read_frame_with_seq(flip=self.flip)
            cam_ok = bool(ok and cam_frame is not None)
            frame = cam_frame if cam_ok else np.full((WIN_H, WIN_W, 3), (18, 20, 30), dtype=np.uint8)

        if not (self.screen == MODE_SETTINGS and self.editing_camera):
            if key == ord("q") or (key == 27 and self.screen == MODE_MENU):
                self.running = False; self.mouse.end_frame(); return frame
            if self.screen in self.modes and key in (ord("m"), 27):
                self.switch_mode(MODE_MENU); self.mouse.end_frame(); return frame
            if key in (ord("o"), ord("O")):
                self._toggle_yolo()
            elif key in (ord("i"), ord("I")) and self.screen in (MODE_MENU, MODE_GLOBE, MODE_DRAW, MODE_PUZZLE, MODE_XRAY):
                self._cycle_yolo_imgsz()
            elif key in (ord(","), ord("<")):
                self._adjust_yolo_conf(-0.05)
            elif key in (ord("."), ord(">")):
                self._adjust_yolo_conf(0.05)
            elif key == ord("v"):
                self.cfg["fx_enabled"] = not self.cfg["fx_enabled"]; self._apply_cfg(True)
                self.toasts.push(f"Fingertip FX {'ON' if self.cfg['fx_enabled'] else 'OFF'}")
            elif key == ord("a"):
                self.cfg["ar_hud_enabled"] = not self.cfg["ar_hud_enabled"]; self._apply_cfg(True)
                self.toasts.push(f"AR Hand HUD {'ON' if self.cfg['ar_hud_enabled'] else 'OFF'}")
            elif key == ord("h") and self.screen != MODE_DRAW:
                self.help_open = not self.help_open

        if self.screen not in (MODE_SETTINGS, MODE_CALIBRATE):
            self.yolo.submit_frame(frame, camera_live=cam_ok, frame_seq=frame_seq)

        hand = self.tracker.process(frame, frame_seq=frame_seq) if (self.camera.is_live or frame_override is not None) else HandData()
        if self.screen not in (MODE_SETTINGS, MODE_CALIBRATE):
            self._handle_custom_gesture(hand)

        if self.screen == MODE_MENU:
            self._render_menu(frame, hand, key)
        elif self.screen == MODE_SETTINGS:
            self._render_settings(frame, hand, key)
        elif self.screen == MODE_CALIBRATE:
            self._render_calibration(frame, hand, key)
        else:
            mode = self.modes[self.screen]
            if self.screen == MODE_XRAY:
                mode.update_and_render(frame, hand, self.mouse, key, frame_seq=frame_seq)
            else:
                mode.update_and_render(frame, hand, self.mouse, key)
            if self.yolo.enabled:
                puz_play = self.screen == MODE_PUZZLE and getattr(mode, "phase", "") == "PLAY"
                ppos = ((16, 132) if self.screen == MODE_DRAW else
                        ((16, 210) if (self.screen == MODE_XRAY and getattr(mode, "show_data", False)) else
                         ((732, 600) if puz_play else (16, 62))))
                self.yolo.draw_overlay(frame, draw_boxes=not puz_play, panel_pos=ppos)
            self._draw_overlays(frame, hand)
            self.btn_menu.draw(frame, hovered=self.btn_menu.contains(self.mouse.pos) or self.btn_menu.contains(hand.pinch_center))
            glass_panel(frame, 118, 16, 126, 36, alpha=0.68)
            cv2.putText(frame, mode.name, (126, 40), FONT_SMALL, 0.45, ACCENT_CYAN, 1, cv2.LINE_AA)
            glass_panel(frame, 248, 16, 226, 36, alpha=0.68, border_color=(75, 95, 130))
            mp_ms = self.tracker.avg_track_ms + (getattr(mode, "avg_face_ms", 0.0) if self.screen == MODE_XRAY else 0.0)
            cv2.putText(frame, f"FPS:{self.last_app_fps:4.1f}|C:{self.camera.stream_fps:4.0f}|MP:{mp_ms:4.1f}ms", (256, 40), FONT_SMALL, 0.41, TEXT_PRIMARY, 1, cv2.LINE_AA)
            puz_cap = self.screen == MODE_PUZZLE and getattr(mode, "phase", "") == "CAPTURE"
            by = WIN_H - 50 if puz_cap else 16
            bx = 16 if puz_cap else 478
            self.btn_yolo_bar.x, self.btn_yolo_bar.y = bx, by
            self.btn_yolo_bar.label, self.btn_yolo_bar.active = f"YOLO: {'ON' if self.yolo.enabled else 'OFF'}", self.yolo.enabled
            self.btn_yolo_bar.draw(frame, hovered=self.btn_yolo_bar.contains(self.mouse.pos) or self.btn_yolo_bar.contains(hand.pinch_center), accent=ACCENT_GREEN)
            if self.yolo.enabled:
                self.btn_yolo_dn.x, self.btn_yolo_dn.y = bx + 96, by
                self.btn_yolo_up.x, self.btn_yolo_up.y = bx + 122, by
                self.btn_yolo_res.x, self.btn_yolo_res.y = bx + 148, by
                self.btn_yolo_res.label = f"{self.yolo.imgsz}p"
                self.btn_yolo_dn.draw(frame, hovered=self.btn_yolo_dn.contains(self.mouse.pos) or self.btn_yolo_dn.contains(hand.pinch_center))
                self.btn_yolo_up.draw(frame, hovered=self.btn_yolo_up.contains(self.mouse.pos) or self.btn_yolo_up.contains(hand.pinch_center))
                self.btn_yolo_res.draw(frame, hovered=self.btn_yolo_res.contains(self.mouse.pos) or self.btn_yolo_res.contains(hand.pinch_center), accent=ACCENT_CYAN)
            for ptr, clicked in ((self.mouse.pos, self.mouse.just_released), (hand.pinch_center, hand.pinch_started)):
                if clicked and ptr:
                    if self.btn_menu.contains(ptr):
                        self.switch_mode(MODE_MENU); break
                    if self.btn_yolo_bar.contains(ptr):
                        self._toggle_yolo(); break
                    if self.yolo.enabled and self.btn_yolo_dn.contains(ptr):
                        self._adjust_yolo_conf(-0.05); break
                    if self.yolo.enabled and self.btn_yolo_up.contains(ptr):
                        self._adjust_yolo_conf(0.05); break
                    if self.yolo.enabled and self.btn_yolo_res.contains(ptr):
                        self._cycle_yolo_imgsz(); break

        self._draw_help_overlay(frame)
        self.toasts.draw(frame, start_y=152 if self.screen == MODE_MENU else (646 if self.screen in (MODE_CALIBRATE, MODE_SETTINGS) else 72))
        self.mouse.end_frame()
        return frame

    def _on_mouse(self, event, x, y, flags, _param):
        self.mouse.pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse.down = self.mouse.just_pressed = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.mouse.down, self.mouse.just_released = False, True
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.mouse.wheel = 1 if flags > 0 else -1

    def run(self):
        self.start()
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_NAME, WIN_W, WIN_H)
        cv2.setMouseCallback(WIN_NAME, self._on_mouse)
        try:
            while self.running:
                raw_k = cv2.waitKey(1) & 0xFF
                cv2.imshow(WIN_NAME, self.step(key=-1 if raw_k == 255 else raw_k))
                if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.shutdown()

    def shutdown(self):
        self.yolo.close()
        self.modes[MODE_XRAY].deactivate()
        self.tracker.close()
        self.camera.release()
        if not self.headless:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(description="Combined Camera Studio")
    parser.add_argument("--camera", default=None, help="Camera index (e.g. 0), DroidCam URL, or video path")
    parser.add_argument("--no-flip", action="store_true", help="Disable horizontal mirror flip")
    args = parser.parse_args()
    StudioApp(camera_source=args.camera, flip=not args.no_flip).run()


if __name__ == "__main__":
    main()
