"""Focused tests for Combined Camera Studio: debouncing, calibration, gestures, FX, modes, and shutdown."""

import os
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

STUDIO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if STUDIO_ROOT not in sys.path:
    sys.path.insert(0, STUDIO_ROOT)

from main import MODE_CALIBRATE, MODE_DRAW, MODE_GLOBE, MODE_MENU, MODE_PUZZLE, MODE_SETTINGS, MODE_XRAY, StudioApp
import modes.air_drawing as air_mod
from modes.globe import Controls, Earth, compose, two_fingers_up
from modes.selfie_puzzle import BOARD_X, BOARD_Y, PIECE_PX, Puzzle, TILE_GAP
from object_detector import YoloObjectDetector, probe_compute_backend, select_yolo_device
from ui_helpers import FingertipFX, draw_ar_hand_hud
from vision import (
    CameraSource, GestureDebouncer, HandData, HandTracker, PinchDebouncer, WIN_H, WIN_W,
    _OneEuro2D, classify_camera_source, classify_hand_pose, detect_available_cameras,
    load_calibration, normalize_camera_input, parse_camera_source, save_calibration,
)


def _make_test_video(path: str, frames: int = 12):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (640, 480))
    for i in range(frames):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(img, (40 + i * 15, 80), (220 + i * 15, 300), (40, 180, 240), -1)
        cv2.circle(img, (450, 240), 60, (200, 90, 255), -1)
        writer.write(img)
    writer.release()


def _synthetic_pose_pts(pose: str):
    """Build 21 synthetic (x, y) landmarks representing PEACE, THUMBS_UP, or OPEN_PALM."""
    pts = [(400, 500)] * 21
    pts[1], pts[2], pts[3], pts[4] = (360, 470), (340, 440), (325, 420), (315, 405)
    pts[5], pts[6], pts[7], pts[8] = (370, 390), (370, 355), (370, 385), (370, 420)
    pts[9], pts[10], pts[11], pts[12] = (400, 385), (400, 350), (400, 380), (400, 415)
    pts[13], pts[14], pts[15], pts[16] = (430, 390), (430, 355), (430, 385), (430, 420)
    pts[17], pts[18], pts[19], pts[20] = (460, 400), (460, 365), (460, 390), (460, 425)
    if pose == "THUMBS_UP":
        pts[2], pts[3], pts[4] = (350, 410), (350, 360), (350, 310)
    elif pose == "PEACE":
        pts[6], pts[7], pts[8] = (365, 340), (360, 290), (355, 250)
        pts[10], pts[11], pts[12] = (410, 340), (420, 290), (430, 250)
    elif pose == "OPEN_PALM":
        pts[2], pts[3], pts[4] = (330, 440), (300, 400), (280, 365)
        for mcp, pip, dip, tip, x in ((5, 6, 7, 8, 365), (9, 10, 11, 12, 400), (13, 14, 15, 16, 435), (17, 18, 19, 20, 470)):
            pts[pip], pts[dip], pts[tip] = (x, 330), (x, 285), (x, 245)
    return pts


class TestStudioCore(unittest.TestCase):
    def test_parse_camera_source(self):
        self.assertEqual(parse_camera_source("0"), 0)
        self.assertEqual(parse_camera_source(" 2 "), 2)
        self.assertEqual(parse_camera_source(""), 0)
        self.assertEqual(parse_camera_source("http://192.168.1.50:8080/video"), "http://192.168.1.50:8080/video")
        self.assertEqual(parse_camera_source("rtsp://user:pass@host/stream"), "rtsp://user:pass@host/stream")

    def test_pinch_debouncer_rising_edge_and_cooldown(self):
        deb = PinchDebouncer(cooldown_frames=3, stability_frames=1)
        self.assertTrue(deb.update(True))
        self.assertFalse(deb.update(True))
        self.assertFalse(deb.update(False))
        self.assertFalse(deb.update(True))
        self.assertFalse(deb.update(False))
        self.assertTrue(deb.update(True))

    def test_custom_gestures_and_cooldown(self):
        self.assertEqual(classify_hand_pose(_synthetic_pose_pts("PEACE"), 110.0, False), "PEACE")
        self.assertEqual(classify_hand_pose(_synthetic_pose_pts("THUMBS_UP"), 110.0, False), "THUMBS_UP")
        self.assertEqual(classify_hand_pose(_synthetic_pose_pts("OPEN_PALM"), 110.0, False), "OPEN_PALM")

        gd = GestureDebouncer(hold_frames=3, cooldown_sec=1.5)
        self.assertIsNone(gd.update("THUMBS_UP", now=1.0))
        self.assertIsNone(gd.update("THUMBS_UP", now=1.05))
        self.assertEqual(gd.update("THUMBS_UP", now=1.10), "THUMBS_UP")
        # Holding same pose triggers only once
        self.assertIsNone(gd.update("THUMBS_UP", now=1.15))
        # Releasing and retrying inside 1.5s cooldown stays blocked
        self.assertIsNone(gd.update("NONE", now=1.20))
        for dt in (1.30, 1.35, 1.40):
            self.assertIsNone(gd.update("THUMBS_UP", now=dt))
        # After cooldown elapses, fires once again
        self.assertIsNone(gd.update("NONE", now=2.70))
        self.assertIsNone(gd.update("THUMBS_UP", now=2.75))
        self.assertIsNone(gd.update("THUMBS_UP", now=2.80))
        self.assertEqual(gd.update("THUMBS_UP", now=2.85), "THUMBS_UP")

    def test_calibration_save_reload_presets_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "cal.json")
            vid_path = os.path.join(tmp, "v.avi")
            _make_test_video(vid_path, frames=4)

            app = StudioApp(camera_source=vid_path, headless=True, calibration_path=cfg_path)
            app.apply_preset("High")
            self.assertEqual(app.cfg["preset"], "High")
            self.assertAlmostEqual(app.tracker.usable_area, 0.72)
            app.shutdown()

            reloaded = load_calibration(cfg_path)
            self.assertEqual(reloaded["preset"], "High")
            self.assertAlmostEqual(reloaded["smoothing"], 0.22)

            app2 = StudioApp(camera_source=vid_path, headless=True, calibration_path=cfg_path)
            self.assertEqual(app2.cfg["preset"], "High")
            app2.reset_calibration()
            self.assertEqual(app2.cfg["preset"], "Balanced")
            self.assertAlmostEqual(app2.tracker.smoothing, 0.45)
            save_calibration(app2.cfg, cfg_path)
            self.assertEqual(load_calibration(cfg_path)["preset"], "Balanced")
            app2.shutdown()

    def test_fingertip_fx_toggle(self):
        fx = FingertipFX(enabled=True)
        canvas = np.zeros((200, 200, 3), dtype=np.uint8)
        fx.update_and_draw(canvas, (100, 100), pinching=True, action_pulse=True)
        self.assertGreater(len(fx.particles), 0)
        self.assertGreater(len(fx.ripples), 0)
        self.assertGreater(int(canvas.sum()), 0)

        fx.set_enabled(False)
        self.assertEqual(len(fx.particles), 0)
        self.assertEqual(len(fx.ripples), 0)
        blank = np.zeros((200, 200, 3), dtype=np.uint8)
        fx.update_and_draw(blank, (110, 110), pinching=True, action_pulse=True)
        self.assertEqual(int(blank.sum()), 0)

    def test_one_euro_ar_hud_and_idempotent_close(self):
        euro = _OneEuro2D()
        self.assertEqual(euro.filter((100, 100), 0.50, now=1.00), (100, 100))
        jx, _ = euro.filter((120, 100), 0.70, now=1.033)
        self.assertGreater(jx, 100)
        self.assertLess(jx, 120)
        self.assertEqual(euro.filter((140, 100), 0.0, now=1.066), (140, 100))

        hud_canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        pts = _synthetic_pose_pts("OPEN_PALM")
        draw_ar_hand_hud(hud_canvas, HandData(detected=True, landmarks_px=pts, is_open_hand=True, pose="OPEN_PALM", pinch_dist_norm=0.08))
        self.assertGreater(int(hud_canvas.sum()), 0)

        tracker = HandTracker()
        tracker.close()
        tracker.close()  # Idempotent close must not raise ValueError

    def test_camera_error_and_video_file_lifecycle(self):
        cam = CameraSource("99")
        self.assertFalse(cam.open())
        self.assertFalse(cam.is_live)
        self.assertIn("Could not open camera", cam.last_error)

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = os.path.join(tmp, "sample.avi")
            _make_test_video(vid_path, frames=6)
            cam = CameraSource(vid_path)
            self.assertTrue(cam.open())
            self.assertTrue(cam.is_live)
            for _ in range(10):
                ok, frame = cam.read_frame(flip=True)
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (WIN_H, WIN_W, 3))
            cam.release()
            self.assertFalse(cam.is_live)

    def test_globe_controls_and_earth_rendering(self):
        def mk_hand(x, y=0.5, pinch=True):
            p = np.zeros((21, 3), dtype=np.float32)
            p[:, :2] = [x, y]
            p[0, 1], p[9, 1] = y + 0.12, y - 0.04
            p[4, :2], p[8, :2] = [x - 0.01, y], [x + (0.01 if pinch else 0.15), y]
            return p

        def mk_two_fingers(x=0.7):
            p = mk_hand(x, pinch=False)
            p[4, :2] = [x - 0.1, 0.5]
            p[6, :2], p[8, :2] = [x, 0.40], [x, 0.25]
            p[10, :2], p[12, :2] = [x + 0.03, 0.40], [x + 0.03, 0.23]
            return p

        def pair(dist):
            return {"Left": mk_hand(0.5 - dist / 2), "Right": mk_hand(0.5 + dist / 2)}

        c = Controls()
        c.update(pair(0.40), 1.0, now=0.0)
        self.assertFalse(c.visible)
        c.update(pair(0.06), 1.0, now=0.1)
        self.assertFalse(c.visible)
        c.update(pair(0.40), 1.0, now=0.2)
        self.assertTrue(c.visible)

        sz = c.diameter
        c.update(pair(0.70), 1.0, now=0.3)
        self.assertGreater(c.diameter, sz)
        c.update(pair(0.20), 1.0, now=0.4)
        self.assertLess(c.diameter, sz)

        self.assertTrue(two_fingers_up(mk_two_fingers(), 1.0))
        start = c.last_time + 0.1
        for i in range(13):
            c.update({"Left": mk_hand(0.3), "Right": mk_two_fingers(0.8 - 0.3 * i / 12)}, 1.0, now=start + i / 30.0)
        self.assertLess(c.yaw, 0.0)
        self.assertLess(c.spin_speed, 0.0)
        yaw_before, spd_before = c.yaw, abs(c.spin_speed)
        c.update({}, 1.0, now=c.last_time + 0.1)
        self.assertLess(c.yaw, yaw_before)
        self.assertLess(abs(c.spin_speed), spd_before)

        earth = Earth()
        bg = np.full((360, 640, 3), 80, dtype=np.uint8)
        hidden = Controls()
        np.testing.assert_array_equal(compose(earth, hidden, bg), bg)
        rendered = compose(earth, c, bg)
        self.assertFalse(np.array_equal(rendered, bg))

    def test_puzzle_logic(self):
        puz = Puzzle()
        img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        puz.create_from_image(img, piece_size=100)
        puz.shuffle()
        self.assertFalse(puz.is_solved())
        puz.arrangement = list(range(9))
        puz.swap_pieces(0, 1)
        self.assertEqual(puz.correct_count(), 7)
        puz.swap_pieces(0, 1)
        self.assertTrue(puz.is_solved())

    def test_app_mode_switching_interactions_and_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = os.path.join(tmp, "feed.avi")
            cfg_path = os.path.join(tmp, "cal.json")
            _make_test_video(vid_path, frames=8)
            orig_save_dir = air_mod.SAVE_DIR
            air_mod.SAVE_DIR = tmp
            try:
                app = StudioApp(camera_source=vid_path, headless=True, calibration_path=cfg_path)
                app.start()
                self.assertTrue(app.camera.is_live)
                self.assertEqual(app.screen, MODE_MENU)
                self.assertEqual(app.step().shape, (WIN_H, WIN_W, 3))

                # Calibration screen & FX toggle
                app.step(key=ord("k"))
                self.assertEqual(app.screen, MODE_CALIBRATE)
                app.step()
                app.step(key=27)
                self.assertEqual(app.screen, MODE_MENU)
                app.step(key=ord("v"))
                self.assertFalse(app.fx.enabled)
                app.step(key=ord("v"))
                self.assertTrue(app.fx.enabled)
                app.step(key=ord("a"))
                self.assertFalse(app.ar_hud_enabled)
                app.step(key=ord("a"))
                self.assertTrue(app.ar_hud_enabled)

                # 1. 3D Globe (switches tracker dynamically to 2 hands and back to 1)
                app.mouse.pos, app.mouse.just_released = (200, 350), True
                app.step()
                self.assertEqual(app.screen, MODE_GLOBE)
                self.assertEqual(app.tracker.num_hands, 2)
                globe_mode = app.modes[MODE_GLOBE]
                self.assertTrue(globe_mode.control.visible)
                yaw0 = globe_mode.control.yaw
                app.mouse.pos, app.mouse.down, app.mouse.just_pressed = (640, 360), True, True
                app.step()
                app.mouse.pos = (700, 360)
                app.step()
                app.mouse.down, app.mouse.just_released = False, True
                app.step()
                self.assertGreater(globe_mode.control.yaw, yaw0)
                app.step(key=ord(" "))
                self.assertTrue(globe_mode.frozen)
                app.step(key=ord("c"))
                self.assertFalse(globe_mode.control.visible)
                app.step(key=ord("r"))
                self.assertTrue(globe_mode.control.visible)
                self.assertFalse(globe_mode.frozen)
                app.step(key=ord("m"))
                self.assertEqual(app.screen, MODE_MENU)
                self.assertEqual(app.tracker.num_hands, 1)

                # 2. Air Drawing + Open Palm pause + Peace return
                app.step(key=ord("2"))
                self.assertEqual(app.screen, MODE_DRAW)
                draw_mode = app.modes[MODE_DRAW]
                app.mouse.pos, app.mouse.down, app.mouse.just_pressed = (400, 300), True, True
                app.step()
                app.mouse.pos = (480, 340)
                app.step()
                app.mouse.down, app.mouse.just_released = False, True
                app.step()
                self.assertGreater(int(draw_mode.strokes.sum()), 0)
                app._handle_custom_gesture(HandData(detected=True, action_gesture="OPEN_PALM"))
                self.assertTrue(draw_mode.paused)
                app._handle_custom_gesture(HandData(detected=True, action_gesture="OPEN_PALM"))
                self.assertFalse(draw_mode.paused)
                app.step(key=ord("s"))
                self.assertTrue(any(f.endswith(".png") for f in os.listdir(tmp)))
                app.step(key=ord("e"))
                self.assertTrue(draw_mode.eraser)
                app.step(key=ord("u"))
                self.assertEqual(int(draw_mode.strokes.sum()), 0)
                app._handle_custom_gesture(HandData(detected=True, action_gesture="PEACE"))
                self.assertEqual(app.screen, MODE_MENU)

                # 3. Selfie Puzzle
                app.step(key=ord("3"))
                self.assertEqual(app.screen, MODE_PUZZLE)
                puz_mode = app.modes[MODE_PUZZLE]
                app.mouse.pos, app.mouse.down, app.mouse.just_pressed = (300, 150), True, True
                app.step()
                app.mouse.pos = (620, 470)
                app.step()
                app.mouse.down, app.mouse.just_released = False, True
                app.step()
                self.assertEqual(puz_mode.cap_state, "locked")
                app.step(key=13)
                self.assertEqual(puz_mode.phase, "PLAY")

                t0 = (BOARD_X + PIECE_PX // 2, BOARD_Y + PIECE_PX // 2)
                t1 = (BOARD_X + PIECE_PX + TILE_GAP + PIECE_PX // 2, BOARD_Y + PIECE_PX // 2)
                app.mouse.pos, app.mouse.down, app.mouse.just_pressed = t0, True, True
                app.step()
                app.mouse.pos, app.mouse.down, app.mouse.just_released = t1, False, True
                app.step()
                self.assertEqual(puz_mode.move_count, 1)
                app.step(key=ord("p"))
                self.assertTrue(puz_mode.show_preview)
                app.step(key=ord("m"))
                self.assertEqual(app.screen, MODE_MENU)

                # 4. Native Python X-Ray Mirror (same window, 0 HTTP servers/browsers, face+hand tracking)
                self.assertNotIn("http.server", sys.modules)
                self.assertNotIn("webbrowser", sys.modules)
                self.assertNotIn("webview", sys.modules)
                app.step(key=ord("4"))
                self.assertEqual(app.screen, MODE_XRAY)
                self.assertEqual(app.tracker.num_hands, 2)
                xray_mode = app.modes[MODE_XRAY]
                self.assertIsNotNone(xray_mode._face_det)
                self.assertIn("cranium", xray_mode._meshes)
                self.assertEqual(app.step().shape, (WIN_H, WIN_W, 3))

                # Synthetic face transformation + 478 landmarks + jawOpen + 3D hand bones
                face_lms = np.zeros((478, 3), dtype=np.float32)
                face_lms[:, :2] = 0.5
                for lid, xyz in xray_mode._meta["fit"].items():
                    face_lms[int(lid)] = [0.5 + xyz[0] * 0.015, 0.5 - xyz[1] * 0.015, 0.0]
                mat = np.eye(4, dtype=np.float32)
                mat[:3, 3] = [0.0, 0.0, -45.0]
                xray_mode._update_head(mat, face_lms, 0.85)
                self.assertTrue(xray_mode.head_found)
                self.assertGreater(xray_mode._jaw, 0.5)

                app.step(key=ord("d"))  # Demo pose (skull + jaw + 3D hand bones)
                self.assertTrue(xray_mode.demo_mode)
                frame_xr = app.step()
                app.step(key=ord("x"))  # Solid look
                self.assertEqual(xray_mode.style, "solid")
                frame_sol = app.step()
                self.assertFalse(np.array_equal(frame_xr, frame_sol))
                app.step(key=ord("l"))  # Labels
                app.step(key=ord("t"))  # Tracking telemetry
                app.step(key=ord("r"))  # Cycle reveal: left
                self.assertEqual(xray_mode.reveal, "left")
                app.step(key=ord("u"))  # Collapse right panel
                self.assertFalse(xray_mode.panel_open)
                frame_clean = app.step()
                self.assertEqual(frame_clean.shape, (WIN_H, WIN_W, 3))

                app.step(key=ord("m"))
                self.assertEqual(app.screen, MODE_MENU)
                self.assertIsNone(xray_mode._face_det)
                self.assertEqual(app.tracker.num_hands, 1)

                # Settings & clean exit
                app.step(key=ord("s"))
                self.assertEqual(app.screen, MODE_SETTINGS)
                app.step(key=27)
                self.assertEqual(app.screen, MODE_MENU)
                app.step(key=ord("q"))
                self.assertFalse(app.running)
                app.shutdown()
                self.assertFalse(app.camera.is_live)
                self.assertIsNone(app.tracker._detector)
            finally:
                air_mod.SAVE_DIR = orig_save_dir

    def test_camera_normalization_classification_and_detection(self):
        self.assertEqual(normalize_camera_input("0"), ("0", None))
        self.assertEqual(normalize_camera_input("192.168.1.50", droidcam_wifi=True), ("http://192.168.1.50:4747/video", None))
        self.assertEqual(normalize_camera_input("192.168.1.50:4747"), ("http://192.168.1.50:4747/video", None))
        self.assertEqual(normalize_camera_input("http://10.0.0.5:4747", droidcam_wifi=True), ("http://10.0.0.5:4747/video", None))
        self.assertEqual(normalize_camera_input("rtsp://cam.local/live"), ("rtsp://cam.local/live", None))
        bad_url, bad_err = normalize_camera_input("file:///etc/passwd")
        self.assertEqual(bad_url, "")
        self.assertIn("Unsupported URL scheme", bad_err)
        empty_dc, empty_err = normalize_camera_input("", droidcam_wifi=True)
        self.assertEqual(empty_dc, "")
        self.assertIn("phone IP", empty_err)

        self.assertEqual(classify_camera_source("0", "Integrated Camera"), "Built-in / USB Webcam")
        self.assertEqual(classify_camera_source("1", "[1] DroidCam Source 2"), "DroidCam (USB / Client)")
        self.assertEqual(classify_camera_source("http://192.168.1.50:4747/video"), "DroidCam Wi-Fi")
        self.assertEqual(classify_camera_source("rtsp://cam.local/stream"), "Network IP Stream")

        class _ActiveStub:
            is_live, is_file, source_str, width, height = True, False, "0", 1280, 720
            _lock = __import__("threading").Lock()
            _latest_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        probed = []
        def _probe(idx):
            probed.append(idx)
            return (1280, 720) if idx in (0, 2) else None

        found = detect_available_cameras(3, active_cam=_ActiveStub(), probe_fn=_probe, friendly_names=["Integrated Webcam", "DroidCam Source 2"])
        self.assertNotIn(0, probed)  # Must never reopen currently active camera index
        self.assertEqual([c["source"] for c in found], ["0", "2"])
        self.assertEqual(found[0]["kind"], "Built-in / USB Webcam")
        self.assertEqual(found[1]["kind"], "DroidCam (USB / Client)")

    def test_settings_camera_switch_across_all_four_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid1 = os.path.join(tmp, "cam1.avi")
            vid2 = os.path.join(tmp, "cam2.avi")
            cfg_path = os.path.join(tmp, "cal.json")
            _make_test_video(vid1, frames=6)
            # Distinct blue-tinted video for second camera source
            w = cv2.VideoWriter(vid2, cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (640, 480))
            for _ in range(6):
                img = np.zeros((480, 640, 3), dtype=np.uint8)
                img[:, :] = (210, 40, 20)
                w.write(img)
            w.release()

            app = StudioApp(camera_source=vid1, headless=True, calibration_path=cfg_path)
            app.start()
            app.refresh_detected_cameras(
                probe_fn=lambda i: (640, 480) if i in (0, 1) else None,
                friendly_names=["Built-in HD Webcam", "DroidCam Source 2"],
            )
            self.assertEqual(len(app.detected_cameras), 2)

            # Switch camera via Settings connect_camera + confirm persistence across calibration reset & restart
            app.step(key=ord("s"))
            self.assertEqual(app.screen, MODE_SETTINGS)
            self.assertTrue(app.connect_camera(vid2, "Second Camera"))
            self.assertEqual(app.cfg["camera_source"], vid2)
            app.reset_calibration()
            self.assertEqual(app.cfg["camera_source"], vid2)
            app.step(key=27)
            self.assertEqual(app.screen, MODE_MENU)

            # Verify all 4 modes run cleanly on the newly switched camera source
            for mode_key, mode_id in ((ord("1"), MODE_GLOBE), (ord("2"), MODE_DRAW), (ord("3"), MODE_PUZZLE)):
                app.step(key=mode_key)
                self.assertEqual(app.screen, mode_id)
                out = app.step()
                self.assertEqual(out.shape, (WIN_H, WIN_W, 3))
                app.step(key=ord("m"))
                self.assertEqual(app.screen, MODE_MENU)

            app.step(key=ord("4"))
            self.assertEqual(app.screen, MODE_XRAY)
            xray = app.modes[MODE_XRAY]
            xray.reveal = "whole"
            xray.demo_mode = False
            hand_pts = np.column_stack([np.linspace(0.2, 0.4, 21), np.linspace(0.3, 0.7, 21), np.zeros(21)]).astype(np.float32)
            out_xr = xray.update_and_render(
                np.full((WIN_H, WIN_W, 3), (200, 40, 20), dtype=np.uint8),
                HandData(detected=True, hands_by_label={"Right": hand_pts}, hands_list=[("Right", hand_pts)]),
                app.mouse, -1,
            )
            self.assertEqual(out_xr.shape, (WIN_H, WIN_W, 3))
            self.assertGreater(int(out_xr[:, :, 0].mean()), int(out_xr[:, :, 2].mean()))  # Blue-tinted cam2 feed preserved
            app.step(key=ord("m"))
            self.assertIsNone(xray._face_det)
            app.shutdown()

            # Restarting without CLI --camera restores persisted camera source
            app2 = StudioApp(headless=True, calibration_path=cfg_path)
            app2.start()
            self.assertEqual(app2.camera.source_str, vid2)
            self.assertTrue(app2.camera.is_live)
            app2.shutdown()

    def test_yolo_device_selection_and_error_handling(self):
        fake_cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
        fake_cpu = SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
        with mock.patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=fake_cuda)}):
            self.assertEqual(select_yolo_device(), "cuda:0")
        with mock.patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=fake_cpu)}):
            self.assertEqual(select_yolo_device(), "cpu")

        with tempfile.TemporaryDirectory() as tmp:
            missing_pt = os.path.join(tmp, "missing_yolov8n.pt")
            det_missing = YoloObjectDetector(weights_path=missing_pt, enabled=True)
            snap_m = det_missing.detect_once(np.zeros((240, 320, 3), dtype=np.uint8))
            self.assertEqual(snap_m.status, "Error")
            self.assertIn("Missing YOLOv8 weights", snap_m.error)
            det_missing.close()

        def _missing_pkg(_w):
            raise ImportError("No module named 'ultralytics'")

        det_imp = YoloObjectDetector(enabled=True, model_factory=_missing_pkg)
        snap_i = det_imp.detect_once(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertEqual(snap_i.status, "Error")
        self.assertIn("Ultralytics not installed", snap_i.error)
        det_imp.close()

        # Runtime CUDA failure falls back cleanly to CPU without crashing
        class _CudaFallbackModel:
            names = {0: "person"}
            def predict(self, source, conf, device, imgsz, verbose):
                if device != "cpu":
                    raise RuntimeError("CUDA out of memory")
                boxes = SimpleNamespace(
                    xyxy=np.array([[10.0, 20.0, 110.0, 200.0]], dtype=np.float32),
                    conf=np.array([0.88], dtype=np.float32),
                    cls=np.array([0], dtype=np.float32),
                    __len__=lambda self: 1,
                )
                return [SimpleNamespace(names=self.names, boxes=boxes)]

        det_fb = YoloObjectDetector(enabled=True, model_factory=lambda _w: _CudaFallbackModel())
        det_fb.device = "cuda:0"
        snap_fb = det_fb.detect_once(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertEqual(snap_fb.status, "Active")
        self.assertEqual(det_fb.device, "cpu")
        self.assertEqual(snap_fb.total_count, 1)
        det_fb.close()

        # Empty frame handling
        self.assertEqual(det_fb.detect_once(None).status, "No Frame")

    def test_yolo_single_load_filtering_counts_and_rendering(self):
        load_calls = {"n": 0}
        class _FakeBoxes:
            def __init__(self, xyxy, conf, cls):
                self.xyxy = xyxy
                self.conf = conf
                self.cls = cls
            def __len__(self):
                return len(self.conf)

        class _FakeYoloModel:
            names = {0: "person", 41: "cup", 67: "cell phone"}
            def __init__(self):
                self.empty_next = False
            def predict(self, source, conf, device, imgsz, verbose):
                if self.empty_next:
                    return [SimpleNamespace(names=self.names, boxes=_FakeBoxes(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,))))]
                return [SimpleNamespace(
                    names=self.names,
                    boxes=_FakeBoxes(
                        np.array([[40, 50, 200, 320], [220, 120, 310, 250], [340, 60, 480, 300], [500, 180, 560, 280]], dtype=np.float32),
                        np.array([0.85, 0.72, 0.61, 0.25], dtype=np.float32),
                        np.array([0, 67, 0, 41], dtype=np.float32),
                    ),
                )]

        fake_model = _FakeYoloModel()
        def _factory(_w):
            load_calls["n"] += 1
            return fake_model

        det = YoloObjectDetector(confidence=0.45, enabled=False, min_interval_sec=0.0, model_factory=_factory)
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        det.submit_frame(blank, camera_live=True)
        self.assertEqual(load_calls["n"], 0)  # Disabled => zero model load
        det.draw_overlay(blank)
        self.assertEqual(int(blank.sum()), 0)

        det.set_enabled(True)
        snap1 = det.detect_once(blank)
        self.assertEqual(load_calls["n"], 1)
        self.assertEqual(snap1.total_count, 3)
        self.assertEqual(snap1.counts, {"person": 2, "cell phone": 1})

        # Toggling OFF/ON reuses single loaded model
        det.set_enabled(False)
        det.set_enabled(True)
        det.set_confidence(0.75)
        snap2 = det.detect_once(blank)
        self.assertEqual(load_calls["n"], 1)
        self.assertEqual(snap2.total_count, 1)
        self.assertEqual(snap2.counts, {"person": 1})

        canvas = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
        det.draw_overlay(canvas, draw_boxes=True, panel_pos=(16, 62))
        self.assertGreater(int(canvas.sum()), 0)

        # 0-object frame renders cleanly without errors
        fake_model.empty_next = True
        snap_empty = det.detect_once(blank)
        self.assertEqual(snap_empty.total_count, 0)
        self.assertEqual(snap_empty.status, "Active")
        canvas_empty = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
        det.draw_overlay(canvas_empty, draw_boxes=True, panel_pos=(16, 62))
        self.assertGreater(int(canvas_empty.sum()), 0)

        # Asynchronous background worker + camera offline status
        fake_model.empty_next = False
        det.submit_frame(blank, camera_live=True)
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline and det.get_snapshot().total_count == 0:
            time.sleep(0.02)
        self.assertGreaterEqual(det.get_snapshot().total_count, 1)
        det.submit_frame(None, camera_live=False)
        self.assertEqual(det.get_snapshot().status, "Camera Offline")
        det.close()

    def test_yolo_real_weights_and_studio_app_concurrent_mediapipe(self):
        for real_pt, expected_name in (("/tmp/yolov8m.pt", "YOLOv8m"), ("/tmp/yolov8n.pt", "YOLOv8n")):
            if os.path.isfile(real_pt):
                real_det = YoloObjectDetector(weights_path=real_pt, confidence=0.45, iou=0.45, enabled=True)
                real_snap = real_det.detect_once(np.zeros((480, 640, 3), dtype=np.uint8))
                self.assertEqual(real_snap.status, "Active")
                self.assertEqual(real_snap.model_name, expected_name)
                self.assertEqual(real_snap.error, "")
                self.assertIn("person", real_det._model.names.values())
                real_det.close()

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = os.path.join(tmp, "feed.avi")
            cfg_path = os.path.join(tmp, "cal.json")
            _make_test_video(vid_path, frames=6)
            app = StudioApp(camera_source=vid_path, headless=True, calibration_path=cfg_path)
            app.start()

            fake_box = SimpleNamespace(
                xyxy=np.array([[100, 100, 300, 420]], dtype=np.float32),
                conf=np.array([0.82], dtype=np.float32),
                cls=np.array([63], dtype=np.float32),
                __len__=lambda self: 1,
            )
            app.yolo._model_factory = lambda _w: SimpleNamespace(
                names={63: "laptop"},
                predict=lambda **kw: [SimpleNamespace(names={63: "laptop"}, boxes=fake_box)],
            )
            app.yolo.min_interval_sec = 0.0

            self.assertFalse(app.yolo.enabled)
            self.assertEqual(app.yolo.model_name, "YOLOv8m")
            app.step(key=ord("o"))
            self.assertTrue(app.yolo.enabled)
            self.assertTrue(load_calibration(cfg_path)["yolo_enabled"])

            app.step(key=ord("."))
            self.assertAlmostEqual(app.yolo.confidence, 0.50)
            app.step(key=ord(","))
            self.assertAlmostEqual(app.yolo.confidence, 0.45)

            # Verify Menu + all 4 modes render concurrently with MediaPipe + shared camera
            self.assertEqual(app.step().shape, (WIN_H, WIN_W, 3))
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline and app.yolo.get_snapshot().total_count == 0:
                app.step()
                time.sleep(0.02)
            self.assertEqual(app.yolo.get_snapshot().counts, {"laptop": 1})
            for mk, mid in ((ord("1"), MODE_GLOBE), (ord("2"), MODE_DRAW), (ord("3"), MODE_PUZZLE), (ord("4"), MODE_XRAY)):
                app.step(key=mk)
                self.assertEqual(app.screen, mid)
                out = app.step()
                self.assertEqual(out.shape, (WIN_H, WIN_W, 3))
                self.assertTrue(app.camera.is_live)
                self.assertIsNotNone(app.tracker._detector)
                app.step(key=ord("m"))

            app.reset_calibration()
            self.assertFalse(app.yolo.enabled)
            app.shutdown()
            self.assertFalse(app.camera.is_live)
            self.assertIsNone(app.yolo._thread)

    def test_gpu_fp16_probe_fallback_chain_and_imgsz_cycle(self):
        fake_rtx4050 = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda _i: "NVIDIA GeForce RTX 4050 Laptop GPU",
            get_device_capability=lambda _i: (8, 9),
        )
        fake_torch_gpu = SimpleNamespace(
            cuda=fake_rtx4050,
            version=SimpleNamespace(cuda="12.4"),
            inference_mode=mock.MagicMock,
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch_gpu}):
            info = probe_compute_backend()
            self.assertEqual(info["device"], "cuda:0")
            self.assertTrue(info["cuda_available"])
            self.assertTrue(info["fp16_supported"])
            self.assertEqual(info["device_label"], "GPU:RTX 4050 Laptop FP16")

        fake_no_cuda_build = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
            version=SimpleNamespace(cuda=None),
        )
        with mock.patch.dict(sys.modules, {"torch": fake_no_cuda_build}):
            info_cpu = probe_compute_backend()
            self.assertEqual(info_cpu["device"], "cpu")
            self.assertEqual(info_cpu["device_label"], "CPU (no CUDA PyTorch)")

        # Verify FP16 error falls back first to CUDA FP32 before CPU
        class _HalfOnlyFailsModel:
            names = {0: "person"}
            calls = []
            def predict(self, source, conf, device, imgsz, verbose, half=False):
                self.calls.append((device, half, imgsz))
                if half:
                    raise RuntimeError("Half precision not supported")
                boxes = SimpleNamespace(
                    xyxy=np.array([[10.0, 20.0, 80.0, 120.0]], dtype=np.float32),
                    conf=np.array([0.90], dtype=np.float32),
                    cls=np.array([0], dtype=np.float32),
                )
                return [SimpleNamespace(names=self.names, boxes=boxes)]

        fake_m = _HalfOnlyFailsModel()
        det = YoloObjectDetector(enabled=True, model_factory=lambda _w: fake_m)
        det.device = "cuda:0"
        det.use_fp16 = True
        det.device_label = "GPU:RTX 4050 Laptop FP16"
        snap = det.detect_once(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertEqual(snap.status, "Active")
        self.assertEqual(det.device, "cuda:0")
        self.assertFalse(det.use_fp16)
        self.assertIn("FP32", det.device_label)
        self.assertIn(("cuda:0", True, 640), fake_m.calls)
        self.assertIn(("cuda:0", False, 640), fake_m.calls)
        det.close()

        # Verify StudioApp I-key cycles YOLOv8m inference resolution 640 -> 768 -> 416 -> 640
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = os.path.join(tmp, "feed.avi")
            cfg_path = os.path.join(tmp, "cal.json")
            _make_test_video(vid_path, frames=4)
            app = StudioApp(camera_source=vid_path, headless=True, calibration_path=cfg_path)
            self.assertEqual(app.yolo.imgsz, 640)
            app.step(key=ord("i"))
            self.assertEqual(app.yolo.imgsz, 768)
            self.assertEqual(load_calibration(cfg_path)["yolo_imgsz"], 768)
            app.step(key=ord("i"))
            self.assertEqual(app.yolo.imgsz, 416)
            app.step(key=ord("i"))
            self.assertEqual(app.yolo.imgsz, 640)
            app.shutdown()

    def test_yolov8m_defaults_iou_model_switching_and_cache(self):
        from object_detector import DEFAULT_WEIGHTS
        self.assertEqual(DEFAULT_WEIGHTS, "yolov8m.pt")
        seen_kwargs = []
        load_weights = []

        class _KwargsModel:
            names = {0: "person", 67: "cell phone"}

            def predict(self, **kwargs):
                seen_kwargs.append(dict(kwargs))
                boxes = SimpleNamespace(
                    xyxy=np.array([[20.0, 20.0, 120.0, 220.0], [150.0, 60.0, 240.0, 190.0]], dtype=np.float32),
                    conf=np.array([0.92, 0.30], dtype=np.float32),
                    cls=np.array([0, 67], dtype=np.float32),
                )
                return [SimpleNamespace(names=self.names, boxes=boxes)]

        def _factory(w):
            load_weights.append(w)
            return _KwargsModel()

        det = YoloObjectDetector(enabled=True, model_factory=_factory)
        self.assertEqual(det.configured_weights, "yolov8m.pt")
        self.assertEqual(det.model_name, "YOLOv8m")
        self.assertEqual(det.imgsz, 640)
        self.assertAlmostEqual(det.iou, 0.45)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        snap = det.detect_once(frame)
        self.assertEqual(snap.model_name, "YOLOv8m")
        self.assertAlmostEqual(snap.iou, 0.45)
        self.assertEqual(snap.counts, {"person": 1})
        self.assertEqual(load_weights, ["yolov8m.pt"])
        self.assertAlmostEqual(seen_kwargs[-1]["iou"], 0.45)
        self.assertEqual(seen_kwargs[-1]["max_det"], 50)

        # Calling set_model with same weights or updating IoU reuses the already-loaded model
        det.set_model("yolov8m.pt")
        det.set_iou(0.55)
        snap2 = det.detect_once(frame)
        self.assertEqual(len(load_weights), 1)
        self.assertAlmostEqual(snap2.iou, 0.55)
        self.assertAlmostEqual(seen_kwargs[-1]["iou"], 0.55)

        # Switching to an alternate model reloads once and updates model_name
        det.set_model("yolov8s.pt")
        snap3 = det.detect_once(frame)
        self.assertEqual(load_weights, ["yolov8m.pt", "yolov8s.pt"])
        self.assertEqual(snap3.model_name, "YOLOv8s")
        det.close()

        # Verify calibration persistence of yolo_model and yolo_iou across StudioApp restart
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = os.path.join(tmp, "feed.avi")
            cfg_path = os.path.join(tmp, "cal.json")
            _make_test_video(vid_path, frames=4)
            save_calibration({
                "yolo_model": "yolov8m.pt",
                "yolo_iou": 0.50,
                "yolo_imgsz": 768,
            }, cfg_path)
            app = StudioApp(camera_source=vid_path, headless=True, calibration_path=cfg_path)
            self.assertEqual(app.yolo.model_name, "YOLOv8m")
            self.assertAlmostEqual(app.yolo.iou, 0.50)
            self.assertEqual(app.yolo.imgsz, 768)
            app.shutdown()

    def test_camera_aspect_ratio_tracker_cache_seq_dedup_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid_43 = os.path.join(tmp, "v43.avi")
            _make_test_video(vid_43, frames=6)
            cam = CameraSource(vid_43)
            self.assertTrue(cam.open())
            self.assertEqual((cam.capture_width, cam.capture_height), (640, 480))
            ok, frame, seq1 = cam.read_frame_with_seq(flip=True)
            self.assertTrue(ok)
            self.assertEqual(frame.shape, (WIN_H, WIN_W, 3))
            self.assertGreater(seq1, 0)
            # 4:3 content in 16:9 canvas is letterboxed at x=[160..1120], pillars remain black
            self.assertEqual(int(frame[:, :150].sum()), 0)
            self.assertEqual(int(frame[:, 1130:].sum()), 0)
            self.assertGreater(int(frame[:, 160:1120].sum()), 0)
            ok2, _f2, seq2 = cam.read_frame_with_seq(flip=True)
            self.assertTrue(ok2)
            self.assertGreater(seq2, seq1)
            cam.release()

        # HandTracker detector caching (1 hand vs 2 hands) & frame_seq dedup
        tracker = HandTracker()
        tracker.set_num_hands(2)
        det2 = tracker._detectors[2]
        tracker.set_num_hands(1)
        det1 = tracker._detectors[1]
        tracker.set_num_hands(2)
        self.assertIs(tracker._detectors[2], det2)
        self.assertIs(tracker._detectors[1], det1)
        sample = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
        tracker._detector = mock.MagicMock(wraps=tracker._detector)
        tracker.process(sample, frame_seq=42)
        calls_after_first = tracker._detector.detect_for_video.call_count
        tracker.process(sample, frame_seq=42)
        self.assertEqual(tracker._detector.detect_for_video.call_count, calls_after_first)
        tracker.close()

        # Earth patch cache + AirDrawing glow cache
        earth = Earth()
        c = Controls()
        c.visible = True
        p1 = earth._render_patch(0.25, 0.1, 240)
        p2 = earth._render_patch(0.25, 0.1, 240)
        self.assertIs(p1[0], p2[0])
        self.assertIs(p1[1], p2[1])

        draw_mode = air_mod.AirDrawingMode()
        draw_mode._begin_stroke((100, 100))
        draw_mode._extend_stroke((200, 200))
        draw_mode._end_stroke()
        draw_mode.update_and_render(sample.copy(), HandData(), mock.MagicMock(down=False, just_released=False, pos=(0, 0)), -1)
        self.assertFalse(draw_mode._glow_dirty)
        self.assertGreater(int(draw_mode._glow_cache.sum()), 0)
        with mock.patch("modes.air_drawing.cv2.GaussianBlur", side_effect=AssertionError("Should hit cache")):
            draw_mode.update_and_render(sample.copy(), HandData(), mock.MagicMock(down=False, just_released=False, pos=(0, 0)), -1)

        # Bounded memory over repeated frames with YOLO enabled + X-Ray Mirror
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = os.path.join(tmp, "feed.avi")
            cfg_path = os.path.join(tmp, "cal.json")
            _make_test_video(vid_path, frames=8)
            app = StudioApp(camera_source=vid_path, headless=True, calibration_path=cfg_path)
            app.start()
            real_pt = "/tmp/yolov8n.pt"
            if os.path.isfile(real_pt):
                app.yolo.weights_path = real_pt
                app.step(key=ord("o"))
                deadline = time.perf_counter() + 10.0
                while time.perf_counter() < deadline and app.yolo.get_snapshot().status != "Active":
                    app.step()
                    time.sleep(0.03)
            app.step(key=ord("4"))
            app.step(key=ord("d"))
            for _ in range(10):
                app.step()
            tracemalloc.start()
            snap_a = tracemalloc.take_snapshot()
            for _ in range(30):
                app.step()
            snap_b = tracemalloc.take_snapshot()
            tracemalloc.stop()
            diff_kb = sum(s.size_diff for s in snap_b.compare_to(snap_a, "lineno")) / 1024.0
            self.assertLess(diff_kb, 1024.0)
            app.shutdown()

    def test_yolo_concurrent_frame_immutability_and_param_sync(self):
        """Regression test: concurrent submit_frame overwrites must never mutate active inference frame or tear params."""
        infer_started = threading.Event()
        allow_finish = threading.Event()
        recorded = []
        frame_flags_ro = []
        mutated_mid_infer = []

        class _BarrierYoloModel:
            names = {0: "person"}

            def predict(self, source, conf, device, imgsz, verbose):
                val0 = int(source[0, 0, 0])
                # Skip initial zero warmup dummy frame
                if val0 == 0:
                    return [SimpleNamespace(names=self.names, boxes=None)]
                frame_flags_ro.append(not source.flags.writeable)
                if val0 == 11:
                    before = source.copy()
                    infer_started.set()
                    self.assert_ok = allow_finish.wait(timeout=3.0)
                    mutated_mid_infer.append(not np.array_equal(source, before))
                recorded.append((val0, round(float(conf), 2), int(imgsz)))
                return [SimpleNamespace(names=self.names, boxes=None)]

        det = YoloObjectDetector(
            confidence=0.45, imgsz=416, enabled=True, min_interval_sec=0.0,
            model_factory=lambda _w: _BarrierYoloModel(),
        )
        try:
            f1 = np.full((240, 320, 3), 11, dtype=np.uint8)
            det.submit_frame(f1, camera_live=True, frame_seq=1)
            self.assertTrue(infer_started.wait(timeout=3.0))

            # While worker is blocked inside predict() on frame 11:
            # 1) Rapidly overwrite newer frames (22, 33, 44, 55) from the UI thread without blocking.
            # 2) Update confidence and imgsz concurrently mid-inference.
            t_start = time.perf_counter()
            for seq, fill_val in ((2, 22), (3, 33), (4, 44), (5, 55)):
                det.submit_frame(np.full((240, 320, 3), fill_val, dtype=np.uint8), camera_live=True, frame_seq=seq)
            det.set_confidence(0.75)
            det.set_imgsz(640)
            submit_elapsed = time.perf_counter() - t_start
            self.assertLess(submit_elapsed, 0.2)

            # Release blocked inference and wait until latest queued frame (55) completes
            allow_finish.set()
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline and len(recorded) < 2:
                time.sleep(0.01)

            # Exactly frame 11 (at original 0.45/416) and latest frame 55 (at updated 0.75/640) ran;
            # stale frames 22, 33, 44 were overwritten without accumulating buffers.
            self.assertEqual(recorded, [(11, 0.45, 416), (55, 0.75, 640)])
            self.assertEqual(mutated_mid_infer, [False])
            self.assertTrue(all(frame_flags_ro))
            self.assertEqual(len(det._buffers), 2)

            # Updating confidence/imgsz *after* frame 55 triggers re-run even on same frame_seq=5
            det.set_confidence(0.60)
            det.submit_frame(np.full((240, 320, 3), 55, dtype=np.uint8), camera_live=True, frame_seq=5)
            deadline = time.perf_counter() + 3.0
            while time.perf_counter() < deadline and len(recorded) < 3:
                time.sleep(0.01)
            self.assertEqual(recorded[-1], (55, 0.60, 640))
        finally:
            allow_finish.set()
            det.close()


if __name__ == "__main__":
    unittest.main()
