"""Focused tests for Combined Camera Studio: debouncing, calibration, gestures, FX, modes, and shutdown."""

import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import cv2
import numpy as np

STUDIO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if STUDIO_ROOT not in sys.path:
    sys.path.insert(0, STUDIO_ROOT)

from main import MODE_CALIBRATE, MODE_DRAW, MODE_GLOBE, MODE_MENU, MODE_PUZZLE, MODE_SETTINGS, MODE_XRAY, StudioApp
import modes.air_drawing as air_mod
from modes.globe import Controls, Earth, compose, two_fingers_up
from modes.selfie_puzzle import BOARD_X, BOARD_Y, PIECE_PX, Puzzle, TILE_GAP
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

                # 4. X-Ray Mirror bridge + mode exit
                app.step(key=ord("4"))
                self.assertEqual(app.screen, MODE_XRAY)
                xray_mode = app.modes[MODE_XRAY]
                self.assertIsNotNone(xray_mode.bridge)
                port = xray_mode.bridge.port
                base = f"http://127.0.0.1:{port}"

                with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertEqual(r.status, 200)
                    self.assertIn('id="meshdata"', html)
                    self.assertIn("BodyParts3D", html)

                with urllib.request.urlopen(f"{base}/vendor/three.module.js", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    self.assertGreater(len(r.read()), 100000)

                with urllib.request.urlopen(f"{base}/assets/face_landmarker.task", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    self.assertGreater(len(r.read()), 1000000)

                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/vendor/..%2F..%2Fmain.py", timeout=5)
                self.assertEqual(ctx.exception.code, 404)

                with urllib.request.urlopen(f"{base}/frame.jpg?after=0", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    seq1 = int(r.headers["X-Frame-Seq"])
                    self.assertGreaterEqual(seq1, 1)
                    jpg = r.read()
                    arr = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(arr)
                    self.assertEqual(arr.shape[:2], (480, 640))

                with urllib.request.urlopen(f"{base}/frame.jpg?after={seq1}", timeout=5) as r2:
                    self.assertEqual(r2.status, 200)
                    seq2 = int(r2.headers["X-Frame-Seq"])
                    self.assertGreater(seq2, seq1)

                with urllib.request.urlopen(f"{base}/api/status", timeout=5) as r:
                    st = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(st["camera_live"])
                    self.assertEqual(st["frames_served"], 2)

                app.step()
                req = urllib.request.Request(f"{base}/api/close", method="POST", data=b"{}")
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                self.assertTrue(xray_mode.exit_requested)
                app.step()
                self.assertEqual(app.screen, MODE_MENU)
                self.assertIsNone(xray_mode.bridge)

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
            base = f"http://127.0.0.1:{xray.bridge.port}"
            with urllib.request.urlopen(f"{base}/frame.jpg?after=0", timeout=5) as r:
                arr = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(arr)
                self.assertGreater(int(arr[:, :, 0].mean()), int(arr[:, :, 2].mean()))  # Blue-tinted cam2 frame
            with urllib.request.urlopen(f"{base}/api/status", timeout=5) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st["camera_kind"], "Video File")
            app.step(key=ord("m"))
            app.shutdown()

            # Restarting without CLI --camera restores persisted camera source
            app2 = StudioApp(headless=True, calibration_path=cfg_path)
            app2.start()
            self.assertEqual(app2.camera.source_str, vid2)
            self.assertTrue(app2.camera.is_live)
            app2.shutdown()


if __name__ == "__main__":
    unittest.main()
