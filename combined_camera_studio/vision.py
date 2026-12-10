"""Shared camera, MediaPipe hand tracking, One-Euro smoothing, calibration, and gestures."""

from dataclasses import dataclass, field
import json, math, os, re, subprocess, sys, threading, time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse
import cv2, mediapipe as mp, numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

WIN_W, WIN_H = 1280, 720
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(ROOT_DIR, "assets", "hand_landmarker.task")
CALIBRATION_PATH = os.path.join(ROOT_DIR, "calibration.json")

CALIBRATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "Low": {"sensitivity": 0.80, "usable_area": 0.95, "pinch_threshold": 0.045, "stability_frames": 3, "smoothing": 0.68},
    "Balanced": {"sensitivity": 1.00, "usable_area": 0.85, "pinch_threshold": 0.055, "stability_frames": 2, "smoothing": 0.45},
    "High": {"sensitivity": 1.25, "usable_area": 0.72, "pinch_threshold": 0.068, "stability_frames": 1, "smoothing": 0.22},
}
DEFAULT_CALIBRATION: Dict[str, Any] = {
    "preset": "Balanced", "sensitivity": 1.00, "usable_area": 0.85,
    "pinch_threshold": 0.055, "stability_frames": 2, "smoothing": 0.45,
    "confidence": 0.65, "fx_enabled": True, "ar_hud_enabled": True,
    "track_w": 480, "track_h": 270,
    "gesture_pause": True, "gesture_thumbs": True, "gesture_peace": True,
    "thumbs_phrase": "Great! Action confirmed!",
    "camera_source": "", "last_droidcam_url": "",
    "yolo_enabled": False, "yolo_model": "yolov8m.pt",
    "yolo_confidence": 0.45, "yolo_iou": 0.45, "yolo_imgsz": 640,
}
_NUM_BOUNDS = {
    "sensitivity": (0.70, 1.60, 2), "usable_area": (0.60, 1.00, 2),
    "pinch_threshold": (0.030, 0.095, 3), "smoothing": (0.00, 0.85, 2),
    "confidence": (0.40, 0.90, 2), "yolo_confidence": (0.15, 0.90, 2),
    "yolo_iou": (0.20, 0.85, 2),
}


def clamp_calibration(raw: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CALIBRATION)
    if isinstance(raw, dict):
        cfg.update(raw)
    for k, (lo, hi, dec) in _NUM_BOUNDS.items():
        cfg[k] = round(float(np.clip(cfg[k], lo, hi)), dec)
    cfg["stability_frames"] = int(np.clip(int(cfg["stability_frames"]), 1, 5))
    try:
        cfg["yolo_imgsz"] = min((416, 640, 768), key=lambda v: abs(v - int(cfg.get("yolo_imgsz", 640))))
    except Exception:
        cfg["yolo_imgsz"] = 640
    for k in ("fx_enabled", "ar_hud_enabled", "gesture_pause", "gesture_thumbs", "gesture_peace", "yolo_enabled"):
        cfg[k] = bool(cfg[k])
    cfg["yolo_model"] = str(cfg.get("yolo_model") or "yolov8m.pt").strip()[:120] or "yolov8m.pt"
    cfg["thumbs_phrase"] = str(cfg.get("thumbs_phrase") or DEFAULT_CALIBRATION["thumbs_phrase"])[:48]
    cfg["camera_source"] = str(cfg.get("camera_source") or "")[:120]
    cfg["last_droidcam_url"] = str(cfg.get("last_droidcam_url") or "")[:120]
    return cfg


def load_calibration(path: str = CALIBRATION_PATH) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return clamp_calibration(json.load(f))
    except Exception:
        return dict(DEFAULT_CALIBRATION)


def save_calibration(cfg: Dict[str, Any], path: str = CALIBRATION_PATH) -> bool:
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(clamp_calibration(cfg), f, indent=2)
        return True
    except Exception:
        return False


def parse_camera_source(raw: str) -> Union[int, str]:
    text = (raw or "").strip()
    return 0 if not text else (int(text) if text.isdigit() else text)


def normalize_camera_input(raw: str, droidcam_wifi: bool = False) -> Tuple[str, Optional[str]]:
    """Normalize local index, DroidCam Wi-Fi IP/URL, or stream URL; return (normalized, error)."""
    text = (raw or "").strip()
    if not text:
        return ("", "Enter a phone IP / DroidCam URL (e.g. 192.168.1.50:4747)") if droidcam_wifi else ("0", None)
    if text.isdigit():
        return text, None
    if os.path.isfile(text):
        return text, None
    if "://" in text:
        u = urlparse(text)
        if u.scheme.lower() not in ("http", "https", "rtsp"):
            return "", f"Unsupported URL scheme '{u.scheme}'. Use http://, https://, or rtsp://."
        if droidcam_wifi and u.scheme.lower() in ("http", "https") and u.path in ("", "/"):
            netloc = u.netloc if u.port else f"{u.hostname}:4747"
            return f"{u.scheme.lower()}://{netloc}/video", None
        return text, None
    if re.match(r"^[A-Za-z0-9.\-]+(:\d{1,5})?(/.*)?$", text) and (droidcam_wifi or ":" in text or text.count(".") == 3):
        host_port, _, rest = text.partition("/")
        host, has_port, port = host_port.partition(":")
        port_s = f":{port}" if has_port else (":4747" if droidcam_wifi else "")
        path_s = f"/{rest}" if rest else ("/video" if (droidcam_wifi or ":4747" in port_s) else "")
        return f"http://{host}{port_s}{path_s}", None
    return text, None


def classify_camera_source(raw: str, friendly_label: str = "") -> str:
    text = (raw or "").strip()
    if os.path.isfile(text): return "Video File"
    if "://" in text:
        low = text.lower()
        return "DroidCam Wi-Fi" if (":4747" in low or "mjpegfeed" in low or "droidcam" in low) else "Network IP Stream"
    if "droidcam" in friendly_label.lower(): return "DroidCam (USB / Client)"
    return "Built-in / USB Webcam"


def _list_friendly_camera_names() -> List[str]:
    try:
        if sys.platform.startswith("win"):
            cmd = ["powershell", "-NoProfile", "-Command",
                   "Get-CimInstance Win32_PnPEntity | Where-Object {$_.PNPClass -in 'Camera','Image'} | Select-Object -ExpandProperty Name"]
            out = subprocess.check_output(cmd, timeout=1.5, stderr=subprocess.DEVNULL, text=True)
            return [ln.strip() for ln in out.splitlines() if ln.strip()]
        if sys.platform.startswith("linux") and os.path.isdir("/sys/class/video4linux"):
            names = []
            for dev in sorted(os.listdir("/sys/class/video4linux")):
                p = os.path.join("/sys/class/video4linux", dev, "name")
                if os.path.isfile(p):
                    with open(p, "r", encoding="utf-8", errors="ignore") as f:
                        names.append(f.read().strip())
            return names
    except Exception:
        pass
    return []


def detect_available_cameras(max_index: int = 5, active_cam: Optional["CameraSource"] = None,
                             probe_fn: Optional[Callable[[int], Optional[Tuple[int, int]]]] = None,
                             friendly_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Detect local/USB/DroidCam-Client webcam indices without breaking an active stream."""
    names = _list_friendly_camera_names() if friendly_names is None else friendly_names
    active_idx = None
    if active_cam is not None and active_cam.is_live and not active_cam.is_file:
        p = parse_camera_source(active_cam.source_str)
        if isinstance(p, int): active_idx = p

    def _default_probe(idx: int) -> Optional[Tuple[int, int]]:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform.startswith("win") else cv2.VideoCapture(idx)
        try:
            if not cap.isOpened(): return None
            ok, frm = cap.read()
            if not ok or frm is None or frm.size == 0: return None
            return int(frm.shape[1]), int(frm.shape[0])
        finally:
            cap.release()

    probe = probe_fn or _default_probe
    found: List[Dict[str, Any]] = []
    for idx in range(max(0, int(max_index)) + 1):
        dims: Optional[Tuple[int, int]] = None
        if idx == active_idx and active_cam is not None:
            with active_cam._lock:
                lf = active_cam._latest_frame
                dims = (int(lf.shape[1]), int(lf.shape[0])) if lf is not None else (active_cam.width, active_cam.height)
        else:
            dims = probe(idx)
        if dims is not None:
            hint = names[len(found)] if len(found) < len(names) else ("Default Built-in / USB" if idx == 0 else "USB / Virtual Cam")
            label = f"[{idx}] {hint}"
            found.append({"index": idx, "source": str(idx), "label": label,
                          "kind": classify_camera_source(str(idx), hint), "res": f"{dims[0]}x{dims[1]}"})
    return found


class _OneEuro2D:
    """Casiez et al. One-Euro filter for 2D pointer jitter reduction (adapted from Hand-AR, MIT)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._x, self._dx, self._t = None, (0.0, 0.0), None

    def filter(self, pt: Tuple[int, int], smoothing: float, now: Optional[float] = None) -> Tuple[int, int]:
        if smoothing <= 0.02 or self._x is None or self._t is None:
            self._x, self._t = (float(pt[0]), float(pt[1])), (time.perf_counter() if now is None else now)
            return pt
        t = time.perf_counter() if now is None else now
        freq = 1.0 / max(1e-3, t - self._t)
        self._t = t
        # Higher smoothing -> lower min_cutoff & beta (steadier at rest, slight trail lag)
        min_cutoff = 4.5 - 3.9 * (smoothing / 0.85)
        beta = 0.25 * (1.0 - smoothing) + 0.01
        ad = 1.0 / (1.0 + freq / (2.0 * math.pi * 1.0))
        dx0 = (pt[0] - self._x[0]) * freq
        dx1 = (pt[1] - self._x[1]) * freq
        edx0 = ad * dx0 + (1.0 - ad) * self._dx[0]
        edx1 = ad * dx1 + (1.0 - ad) * self._dx[1]
        self._dx = (edx0, edx1)
        ax = 1.0 / (1.0 + freq / max(0.2, 2.0 * math.pi * (min_cutoff + beta * abs(edx0))))
        ay = 1.0 / (1.0 + freq / max(0.2, 2.0 * math.pi * (min_cutoff + beta * abs(edx1))))
        sx = ax * pt[0] + (1.0 - ax) * self._x[0]
        sy = ay * pt[1] + (1.0 - ay) * self._x[1]
        self._x = (sx, sy)
        return int(sx), int(sy)


class CameraSource:
    """Shared VideoCapture using a latest-frame capture thread and aspect-preserving high-quality scaling."""

    def __init__(self, source: str = "0", width: int = WIN_W, height: int = WIN_H):
        self.source_str = str(source).strip() or "0"
        self.source_kind = classify_camera_source(self.source_str)
        self.width, self.height = width, height
        self.capture_width, self.capture_height, self.capture_fourcc = 0, 0, ""
        self.cap: Optional[cv2.VideoCapture] = None
        self.last_error, self.is_live, self.is_file = "", False, False
        self.stream_fps, self.buffer_prop_supported = 0.0, False
        self.buffer_prop_note = "Not opened"
        self._lock, self._stop_evt = threading.Lock(), threading.Event()
        self._frame_cond = threading.Condition(self._lock)
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._cam_stamps: List[float] = []
        self._fit_buf: Optional[np.ndarray] = None

    def _open_capture(self, parsed: Union[int, str]) -> Optional[cv2.VideoCapture]:
        if isinstance(parsed, int) and sys.platform.startswith("win"):
            for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
                cand = cv2.VideoCapture(parsed, backend)
                if cand.isOpened(): return cand
                cand.release()
            return None
        if isinstance(parsed, str) and not self.is_file and hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MS"):
            try:
                cand = cv2.VideoCapture(parsed, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MS, 4000, cv2.CAP_PROP_READ_TIMEOUT_MS, 4000])
                if cand.isOpened(): return cand
                cand.release()
            except Exception:
                pass
        cand = cv2.VideoCapture(parsed)
        if cand.isOpened(): return cand
        cand.release()
        return None

    def open(self, source: Optional[str] = None, friendly_label: str = "") -> bool:
        if source is not None:
            self.source_str = str(source).strip() or "0"
        self.release()
        self.last_error = ""
        if "://" in self.source_str and urlparse(self.source_str).scheme.lower() not in ("http", "https", "rtsp"):
            self.last_error = "Unsupported stream URL scheme. Use http://, https://, or rtsp://."; return False
        parsed = parse_camera_source(self.source_str)
        self.is_file = isinstance(parsed, str) and os.path.isfile(parsed)
        self.source_kind = classify_camera_source(self.source_str, friendly_label)
        cap = self._open_capture(parsed)
        if (cap is None or not cap.isOpened()) and isinstance(parsed, str) and not self.is_file and parsed.lower().endswith(":4747/video"):
            alt = parsed[:-6] + "/mjpegfeed"
            cap = self._open_capture(alt)
            if cap is not None and cap.isOpened(): self.source_str = alt
        if cap is None or not cap.isOpened():
            self.last_error = f"Could not open camera '{self.source_str}'. Enter index (0, 1) or full stream URL."
            return False

        fc_str = ""
        if isinstance(parsed, int):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, 30.0)
            if hasattr(cv2, "CAP_PROP_CONVERT_RGB"):
                cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
            fc = int(cap.get(cv2.CAP_PROP_FOURCC))
            fc_str = "".join(chr((fc >> (8 * i)) & 0xFF) for i in range(4)).strip() or "?"

        set_ok = bool(cap.set(cv2.CAP_PROP_BUFFERSIZE, 1))
        buf_val = cap.get(cv2.CAP_PROP_BUFFERSIZE)
        self.buffer_prop_supported = bool(set_ok and abs(buf_val - 1.0) < 0.01)

        ok, test_frame = cap.read()
        if not ok or test_frame is None or test_frame.size == 0:
            cap.release(); self.last_error = f"Connected to '{self.source_str}' but received no frames."; return False

        self.capture_height, self.capture_width = int(test_frame.shape[0]), int(test_frame.shape[1])
        self.capture_fourcc = fc_str
        res_note = f"{self.capture_width}x{self.capture_height}{(' ' + fc_str) if fc_str else ''} | "
        self.buffer_prop_note = (f"{res_note}CAP_PROP_BUFFERSIZE=1 active" if self.buffer_prop_supported
                                 else f"{res_note}BUFFERSIZE unsupported (val={buf_val:.0f}); latest-frame drop active")

        with self._frame_cond:
            self.cap, self.is_live, self._latest_frame = cap, True, test_frame
            self._frame_seq += 1
            self._cam_stamps = [time.perf_counter()]
            self._frame_cond.notify_all()
        self.stream_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if self.is_file else 0.0
        if not self.is_file:
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
        return True

    def _capture_loop(self):
        misses = 0
        while not self._stop_evt.is_set() and self.cap is not None:
            ok, frame = self.cap.read()
            if ok and frame is not None and frame.size > 0:
                misses, now = 0, time.perf_counter()
                with self._frame_cond:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._cam_stamps = (self._cam_stamps + [now])[-20:]
                    if len(self._cam_stamps) >= 2:
                        dt = self._cam_stamps[-1] - self._cam_stamps[0]
                        self.stream_fps = (len(self._cam_stamps) - 1) / dt if dt > 0 else 0.0
                    self._frame_cond.notify_all()
            else:
                misses += 1
                if misses > 45:
                    with self._frame_cond:
                        self.last_error, self.is_live = f"Stream '{self.source_str}' stopped sending frames.", False
                        self._frame_cond.notify_all()
                    break
                time.sleep(0.005)

    def _read_file_raw(self) -> Tuple[bool, Optional[np.ndarray]]:
        with self._lock:
            if self.cap is None or not self.is_live:
                return False, None
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok or frame is None or frame.size == 0:
                return False, None
            self._frame_seq += 1
            return True, frame

    def wait_next_raw(self, after_seq: int = 0, timeout: float = 0.12) -> Tuple[int, Optional[np.ndarray]]:
        if self.cap is None or not self.is_live:
            return after_seq, None
        if self.is_file:
            ok, frame = self._read_file_raw()
            return (self._frame_seq, frame) if ok else (after_seq, None)
        with self._frame_cond:
            if self._frame_seq <= after_seq and self.is_live:
                self._frame_cond.wait_for(lambda: (self._frame_seq > after_seq) or (not self.is_live), timeout=timeout)
            if not self.is_live or self._latest_frame is None or self._frame_seq <= after_seq:
                return self._frame_seq, None
            return self._frame_seq, self._latest_frame

    def _fit_to_display(self, frame: np.ndarray, already_owned: bool) -> np.ndarray:
        fh, fw = frame.shape[:2]
        if fw == self.width and fh == self.height:
            return frame if already_owned else frame.copy()
        interp = cv2.INTER_AREA if (fw > self.width or fh > self.height) else cv2.INTER_CUBIC
        cam_aspect = fw / max(1, fh)
        win_aspect = self.width / max(1, self.height)
        if abs(cam_aspect - win_aspect) <= 0.03:
            return cv2.resize(frame, (self.width, self.height), interpolation=interp)
        scale = min(self.width / fw, self.height / fh)
        nw, nh = max(2, int(round(fw * scale))), max(2, int(round(fh * scale)))
        resized = cv2.resize(frame, (nw, nh), interpolation=interp)
        if self._fit_buf is None or self._fit_buf.shape != (self.height, self.width, 3):
            self._fit_buf = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        else:
            self._fit_buf.fill(0)
        ox, oy = (self.width - nw) // 2, (self.height - nh) // 2
        self._fit_buf[oy:oy + nh, ox:ox + nw] = resized
        return self._fit_buf.copy()

    def read_frame_with_seq(self, flip: bool = True) -> Tuple[bool, Optional[np.ndarray], int]:
        if self.cap is None or not self.is_live:
            return False, None, 0
        if self.is_file:
            ok, frame = self._read_file_raw()
            if not ok or frame is None:
                return False, None, 0
            seq = self._frame_seq
            owned = True
        else:
            with self._lock:
                frame = self._latest_frame
                seq = self._frame_seq
            if frame is None:
                return False, None, 0
            owned = False
        if flip:
            frame = cv2.flip(frame, 1)
            owned = True
        return True, self._fit_to_display(frame, owned), seq

    def read_frame(self, flip: bool = True) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame, _ = self.read_frame_with_seq(flip=flip)
        return ok, frame

    def release(self):
        self._stop_evt.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
        if self.cap is not None:
            try:
                if self.cap.isOpened(): self.cap.release()
            finally:
                self.cap = None
        with self._frame_cond:
            self._latest_frame, self.is_live, self.stream_fps = None, False, 0.0
            self.capture_width, self.capture_height, self.capture_fourcc = 0, 0, ""
            self._frame_cond.notify_all()


class PinchDebouncer:
    def __init__(self, cooldown_frames: int = 10, stability_frames: int = 1):
        self.cooldown_frames = max(1, int(cooldown_frames))
        self.stability_frames = max(1, int(stability_frames))
        self._was_latched, self._held_count, self._cooldown = False, 0, 0

    def update(self, is_pinching: bool) -> bool:
        ready = self._cooldown == 0
        if self._cooldown > 0:
            self._cooldown -= 1
        if not is_pinching:
            self._held_count, self._was_latched = 0, False
            return False
        self._held_count += 1
        if not self._was_latched and self._held_count >= self.stability_frames:
            self._was_latched = True
            if ready:
                self._cooldown = self.cooldown_frames
                return True
        return False

    def reset(self):
        self._was_latched, self._held_count, self._cooldown = False, 0, 0


def classify_hand_pose(pts: List[Tuple[int, int]], palm_px: float, is_pinch: bool) -> str:
    if len(pts) < 21 or palm_px < 12.0 or is_pinch:
        return "NONE"
    _d = lambda a, b: math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])
    ext = [pts[t][1] < pts[p][1] - 5 and _d(t, 0) > _d(p, 0) * 1.12 for t, p in ((8, 6), (12, 10), (16, 14), (20, 18))]
    curled = [_d(t, 0) < _d(p, 0) * 1.08 for t, p in ((8, 6), (12, 10), (16, 14), (20, 18))]
    thumb_up = pts[4][1] < pts[3][1] - 4 and pts[4][1] < pts[2][1] - 8 and pts[4][1] < pts[5][1] - 6
    if ext[0] and ext[1] and curled[2] and curled[3] and _d(8, 12) > palm_px * 0.18:
        return "PEACE"
    if thumb_up and all(curled):
        return "THUMBS_UP"
    if all(ext) and _d(4, 5) > palm_px * 0.25:
        return "OPEN_PALM"
    return "NONE"


class GestureDebouncer:
    def __init__(self, hold_frames: int = 4, cooldown_sec: float = 1.5):
        self.hold_frames, self.cooldown_sec = max(1, int(hold_frames)), max(0.1, float(cooldown_sec))
        self._cur_pose, self._count, self._latched, self._last_fire = "NONE", 0, "NONE", {}

    def update(self, pose: str, now: Optional[float] = None) -> Optional[str]:
        t = time.perf_counter() if now is None else now
        if pose == "NONE":
            self._cur_pose, self._count, self._latched = "NONE", 0, "NONE"
            return None
        self._count = (self._count + 1) if pose == self._cur_pose else 1
        self._cur_pose = pose
        if self._count >= self.hold_frames and self._latched != pose and (t - self._last_fire.get(pose, -1e9) >= self.cooldown_sec):
            self._latched, self._last_fire[pose] = pose, t
            return pose
        return None

    def reset(self):
        self._cur_pose, self._count, self._latched = "NONE", 0, "NONE"


@dataclass
class HandData:
    detected: bool = False
    landmarks: list = field(default_factory=list)
    landmarks_px: List[Tuple[int, int]] = field(default_factory=list)
    index_tip: Optional[Tuple[int, int]] = None
    pinch_center: Optional[Tuple[int, int]] = None
    pinch_dist_norm: float = 1.0
    pinch_px: float = 0.0
    is_pinching: bool = False
    pinch_started: bool = False
    is_open_hand: bool = False
    draw_gesture: str = "NO_HAND"
    pose: str = "NONE"
    action_gesture: Optional[str] = None
    hands_by_label: Dict[str, np.ndarray] = field(default_factory=dict)
    hands_list: List[Tuple[str, np.ndarray]] = field(default_factory=list)


class HandTracker:
    """Single MediaPipe HandLandmarker (16:9 VIDEO mode), cached 1/2-hand instances, One-Euro filter, and gestures."""

    def __init__(self, model_path: str = DEFAULT_MODEL_PATH, cfg: Optional[Dict[str, Any]] = None, num_hands: int = 1):
        self.model_path, self.num_hands = model_path, int(np.clip(num_hands, 1, 2))
        c = clamp_calibration(cfg or DEFAULT_CALIBRATION)
        self.detection_confidence, self.pinch_threshold = c["confidence"], c["pinch_threshold"]
        self.sensitivity, self.usable_area, self.smoothing = c["sensitivity"], c["usable_area"], c["smoothing"]
        self.track_size = (int(c["track_w"]), int(c["track_h"]))
        self.debouncer = PinchDebouncer(10, c["stability_frames"])
        self.gesture_debouncer = GestureDebouncer(4, 1.5)
        self._euro = _OneEuro2D()
        self._detectors: Dict[int, Any] = {}
        self._det_ts_ms: Dict[int, int] = {1: 0, 2: 0}
        self._detector, self._last_ts_ms, self._pinch_held = None, 0, False
        self._last_frame_seq: int = -1
        self._cached_hand: Optional[HandData] = None
        self.last_track_ms = self.avg_track_ms = 0.0
        self.load_error = ""
        self._build_detector()

    def apply_calibration(self, cfg: Dict[str, Any]):
        c = clamp_calibration(cfg)
        self.pinch_threshold, self.sensitivity, self.usable_area, self.smoothing = c["pinch_threshold"], c["sensitivity"], c["usable_area"], c["smoothing"]
        self.debouncer.stability_frames = c["stability_frames"]
        self.set_confidence(c["confidence"])

    def _create_detector(self, nh: int):
        if not os.path.isfile(self.model_path):
            self.load_error = f"Missing MediaPipe model: {self.model_path}"
            return None
        try:
            opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
                running_mode=mp_vision.RunningMode.VIDEO, num_hands=nh,
                min_hand_detection_confidence=self.detection_confidence,
                min_hand_presence_confidence=self.detection_confidence,
                min_tracking_confidence=max(0.40, self.detection_confidence - 0.10),
            )
            det = mp_vision.HandLandmarker.create_from_options(opts)
            self.load_error = ""
            return det
        except Exception as exc:
            self.load_error = f"Hand tracker init failed: {exc}"
            return None

    def _build_detector(self):
        self.close()
        self._det_ts_ms = {1: 0, 2: 0}
        self._last_ts_ms = 0
        self._last_frame_seq = -1
        self._cached_hand = None
        det = self._create_detector(self.num_hands)
        if det is not None:
            self._detectors[self.num_hands] = det
        self._detector = det

    def set_num_hands(self, num_hands: int):
        target = int(np.clip(num_hands, 1, 2))
        if target != self.num_hands:
            self.num_hands = target
            self._last_frame_seq = -1
            self._cached_hand = None
            det = self._detectors.get(target)
            if det is None:
                det = self._create_detector(target)
                if det is not None:
                    self._detectors[target] = det
                    self._det_ts_ms[target] = 0
            self._detector = det
            self._last_ts_ms = self._det_ts_ms.get(target, 0)

    def set_confidence(self, confidence: float):
        clamped = float(np.clip(confidence, 0.40, 0.90))
        if abs(clamped - self.detection_confidence) >= 0.04:
            self.detection_confidence = clamped
            self._build_detector()

    def _map_cursor(self, nx: float, ny: float, w: int, h: int) -> Tuple[int, int]:
        u = max(0.45, self.usable_area)
        return (int(np.clip(0.5 + ((nx - 0.5) / u) * self.sensitivity, 0.0, 1.0) * (w - 1)),
                int(np.clip(0.5 + ((ny - 0.5) / u) * self.sensitivity, 0.0, 1.0) * (h - 1)))

    def process(self, frame_bgr: np.ndarray, frame_seq: int = 0) -> HandData:
        if self._detector is None or frame_bgr is None:
            self.debouncer.update(False); self.gesture_debouncer.update("NONE"); self._euro.reset(); self._pinch_held = False
            self._last_frame_seq = -1; self._cached_hand = None
            return HandData()
        if frame_seq > 0 and frame_seq == self._last_frame_seq and self._cached_hand is not None:
            ch = self._cached_hand
            return HandData(
                ch.detected, ch.landmarks, ch.landmarks_px, ch.index_tip, ch.pinch_center,
                ch.pinch_dist_norm, ch.pinch_px, ch.is_pinching, False,
                ch.is_open_hand, ch.draw_gesture, ch.pose, None, ch.hands_by_label, ch.hands_list,
            )

        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        tw, th = self.track_size
        small = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_LINEAR) if (w != tw or h != th) else frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        ts_ms = max(self._det_ts_ms.get(self.num_hands, 0) + 1, int(time.perf_counter() * 1000))
        self._det_ts_ms[self.num_hands] = self._last_ts_ms = ts_ms
        result = self._detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_track_ms = dt_ms
        self.avg_track_ms = dt_ms if self.avg_track_ms == 0.0 else (0.85 * self.avg_track_ms + 0.15 * dt_ms)
        self._last_frame_seq = frame_seq

        if not result.hand_landmarks:
            self.debouncer.update(False); self.gesture_debouncer.update("NONE"); self._euro.reset(); self._pinch_held = False
            self._cached_hand = HandData()
            return self._cached_hand

        lm = result.hand_landmarks[0]
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
        thumb, index = lm[4], lm[8]
        palm_norm = math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y)
        pinch_norm = math.hypot(thumb.x - index.x, thumb.y - index.y) * (0.16 / max(0.06, palm_norm))
        pinch_px = math.hypot((thumb.x - index.x) * w, (thumb.y - index.y) * h)
        is_pinch = pinch_norm < (self.pinch_threshold * 1.28 if self._pinch_held else self.pinch_threshold)
        self._pinch_held = is_pinch
        pinch_started = self.debouncer.update(is_pinch)

        tip = self._euro.filter(self._map_cursor(index.x, index.y, w, h), self.smoothing)
        p_ctr = self._map_cursor((thumb.x + index.x) * 0.5, (thumb.y + index.y) * 0.5, w, h)

        wx, wy, wz = lm[0].x, lm[0].y, lm[0].z
        sx, sy, sz = lm[17].x - wx, lm[17].y - wy, lm[17].z - wz
        scale = math.sqrt(sx * sx + sy * sy + sz * sz) + 1e-6
        d_sum = 0.0
        for ti in (4, 8, 12, 16, 20):
            dx, dy, dz = lm[ti].x - wx, lm[ti].y - wy, lm[ti].z - wz
            d_sum += math.sqrt(dx * dx + dy * dy + dz * dz)
        open_hand = (d_sum / (5.0 * scale)) > 0.28
        draw_gesture = "DRAW" if (pts[8][1] < pts[6][1] and pts[12][1] >= pts[10][1] and pts[16][1] >= pts[14][1] and pts[20][1] >= pts[18][1]) else "STOP"

        palm_px = math.hypot(pts[17][0] - pts[0][0], pts[17][1] - pts[0][1]) + 1.0
        pose = classify_hand_pose(pts, palm_px, is_pinch)
        hands_map: Dict[str, np.ndarray] = {}
        hands_all: List[Tuple[str, np.ndarray]] = []
        handed = getattr(result, "handedness", None) or []
        for idx_h, h_lm in enumerate(result.hand_landmarks):
            lbl = handed[idx_h][0].category_name if idx_h < len(handed) and handed[idx_h] else f"Hand{idx_h}"
            arr = np.array([(p.x, p.y, p.z) for p in h_lm], dtype=np.float32)
            hands_all.append((lbl, arr))
            if lbl not in hands_map:
                hands_map[lbl] = arr
        hand_out = HandData(True, lm, pts, tip, p_ctr, pinch_norm, pinch_px, is_pinch, pinch_started, open_hand, draw_gesture, pose, self.gesture_debouncer.update(pose), hands_map, hands_all)
        self._cached_hand = hand_out
        return hand_out

    @staticmethod
    def draw_skeleton(frame: np.ndarray, hand: HandData, bone_color=(255, 220, 40), dot_color=(245, 245, 255)):
        if not hand.detected:
            return
        pts = hand.landmarks_px
        for s, e in HAND_CONNECTIONS:
            cv2.line(frame, pts[s], pts[e], bone_color, 2, cv2.LINE_AA)
        for px, py in pts:
            cv2.circle(frame, (px, py), 4, dot_color, -1, cv2.LINE_AA)

    def close(self):
        self._detector = None
        self._last_frame_seq = -1
        self._cached_hand = None
        for det in list(self._detectors.values()):
            try:
                det.close()
            except Exception:
                pass
        self._detectors.clear()
