"""Optimized additive YOLOv8n (Nano) detector with CUDA FP16 auto-selection, warmup, and non-blocking latest-frame worker."""

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ui_helpers import (
    ACCENT_CYAN, ACCENT_GREEN, ACCENT_RED, FONT_SMALL, TEXT_MUTED, TEXT_PRIMARY, glass_panel,
)
from vision import ROOT_DIR

DEFAULT_WEIGHTS = "yolov8n.pt"
ASSETS_WEIGHTS = os.path.join(ROOT_DIR, "assets", "yolov8n.pt")
VALID_IMGSZ = (320, 416, 640)
_CLASS_PALETTE = (
    (255, 220, 40), (90, 230, 120), (60, 165, 255),
    (240, 110, 220), (140, 235, 255), (255, 160, 90),
)
_TEXT_SIZE_CACHE: Dict[str, Tuple[int, int]] = {}


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    box: Tuple[int, int, int, int]


@dataclass
class YoloSnapshot:
    detections: List[Detection] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    total_count: int = 0
    infer_ms: float = 0.0
    device: str = "cpu"
    device_label: str = "CPU"
    fp16: bool = False
    imgsz: int = 416
    status: str = "Disabled"
    error: str = ""


def _short_gpu_name(raw_name: str) -> str:
    name = (raw_name or "CUDA GPU").replace("NVIDIA ", "").replace("GeForce ", "").strip()
    return name[:18]


def probe_compute_backend() -> Dict[str, Any]:
    """Detect NVIDIA CUDA availability, PyTorch CUDA build status, and FP16 capability."""
    info: Dict[str, Any] = {
        "device": "cpu",
        "device_label": "CPU",
        "gpu_name": "",
        "cuda_built": False,
        "cuda_available": False,
        "fp16_supported": False,
    }
    try:
        import torch
        cuda_mod = getattr(torch, "cuda", None)
        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
        info["cuda_built"] = bool(cuda_ver)
        if cuda_mod is not None and cuda_mod.is_available() and cuda_mod.device_count() > 0:
            gpu_name = "CUDA GPU"
            fp16 = False
            try:
                if hasattr(cuda_mod, "get_device_name"):
                    gpu_name = str(cuda_mod.get_device_name(0))
                if hasattr(cuda_mod, "get_device_capability"):
                    major, minor = cuda_mod.get_device_capability(0)
                    fp16 = (major, minor) >= (7, 0)  # Turing (GTX 1660 Super SM 7.5) and newer support native FP16
            except Exception:
                pass
            info.update({
                "device": "cuda:0",
                "gpu_name": gpu_name,
                "cuda_available": True,
                "fp16_supported": fp16,
                "device_label": f"GPU:{_short_gpu_name(gpu_name)}{' FP16' if fp16 else ''}",
            })
        elif not cuda_ver:
            info["device_label"] = "CPU (no CUDA PyTorch)"
    except Exception:
        pass
    return info


def select_yolo_device() -> str:
    """Select NVIDIA CUDA safely when PyTorch CUDA is available; otherwise CPU."""
    return str(probe_compute_backend()["device"])


def _resolve_weights_path(weights_path: Optional[str]) -> str:
    if weights_path:
        return weights_path
    return ASSETS_WEIGHTS if os.path.isfile(ASSETS_WEIGHTS) else DEFAULT_WEIGHTS


def _norm_imgsz(sz: int) -> int:
    try:
        val = int(sz)
    except Exception:
        return 416
    return min(VALID_IMGSZ, key=lambda v: abs(v - val))


class YoloObjectDetector:
    """Lazy, single-load, warmed-up, non-blocking YOLOv8n detector reusing Studio frames."""

    def __init__(
        self,
        weights_path: Optional[str] = None,
        confidence: float = 0.45,
        enabled: bool = False,
        min_interval_sec: Optional[float] = None,
        imgsz: int = 416,
        model_factory: Optional[Callable[[str], Any]] = None,
    ):
        self.weights_path = _resolve_weights_path(weights_path)
        self.confidence = float(np.clip(confidence, 0.15, 0.90))
        self.imgsz = _norm_imgsz(imgsz)
        self._model_factory = model_factory

        backend = probe_compute_backend()
        self.device: str = backend["device"]
        self.device_label: str = backend["device_label"]
        self.use_fp16: bool = bool(backend["fp16_supported"]) and (self.device != "cpu")
        if min_interval_sec is None:
            self.min_interval_sec = 0.0 if self.device != "cpu" else 0.025
        else:
            self.min_interval_sec = max(0.0, float(min_interval_sec))

        self.enabled = bool(enabled)
        self._model = None
        self._load_attempted = False
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._buffers: List[Optional[np.ndarray]] = [None, None]
        self._pending_slot: Optional[int] = None
        self._active_slot: Optional[int] = None
        self._pending_seq: int = 0
        self._last_submit_at = 0.0
        self._last_inferred_seq = -1
        self._params_dirty = False
        self._session_id = 0
        self._avg_infer_ms = 0.0
        self._snapshot = YoloSnapshot(
            device=self.device,
            device_label=self.device_label,
            fp16=self.use_fp16,
            imgsz=self.imgsz,
            status="Enabled" if self.enabled else "Disabled",
        )

    def set_confidence(self, conf: float) -> float:
        new_conf = round(float(np.clip(conf, 0.15, 0.90)), 2)
        with self._cond:
            if new_conf != self.confidence:
                self.confidence = new_conf
                self._params_dirty = True
                self._cond.notify_all()
            return self.confidence

    def set_imgsz(self, imgsz: int) -> int:
        new_sz = _norm_imgsz(imgsz)
        with self._cond:
            if new_sz != self.imgsz:
                self.imgsz = new_sz
                self._params_dirty = True
                self._snapshot.imgsz = new_sz
                self._cond.notify_all()
            return self.imgsz

    def cycle_imgsz(self) -> int:
        with self._cond:
            idx = VALID_IMGSZ.index(self.imgsz) if self.imgsz in VALID_IMGSZ else 1
            new_sz = VALID_IMGSZ[(idx + 1) % len(VALID_IMGSZ)]
            self.imgsz = new_sz
            self._params_dirty = True
            self._snapshot.imgsz = new_sz
            self._cond.notify_all()
            return self.imgsz

    def _ensure_worker_locked(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def _ensure_worker(self):
        with self._cond:
            self._ensure_worker_locked()

    def set_enabled(self, enabled: bool) -> bool:
        target = bool(enabled)
        with self._cond:
            self.enabled = target
            self._session_id += 1
            if target:
                self._ensure_worker_locked()
                self._params_dirty = True
                if self._snapshot.status == "Disabled":
                    self._snapshot.status = "Loading..." if self._model is None else "Ready"
                self._cond.notify_all()
            else:
                self._pending_slot = None
                self._last_inferred_seq = -1
                self._params_dirty = False
                if self._model is None:
                    self._load_attempted = False
                self._snapshot = YoloSnapshot(
                    device=self.device,
                    device_label=self.device_label,
                    fp16=self.use_fp16,
                    imgsz=self.imgsz,
                    status="Disabled",
                )
            return self.enabled

    def toggle(self) -> bool:
        with self._cond:
            target = not self.enabled
        return self.set_enabled(target)

    def _verify_and_warmup(self):
        """Warm up loaded model on the active backend so first live frame incurs no stall."""
        if self._model is None:
            return
        if self.device != "cpu":
            try:
                if hasattr(self._model, "to"):
                    self._model.to(self.device)
            except Exception:
                pass
        with self._lock:
            conf, imgsz = self.confidence, self.imgsz
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        dummy.setflags(write=False)
        self._predict_with_fallback(dummy, conf=conf, imgsz=imgsz)
        # Re-read runtime device info if model exposes it
        try:
            m_dev = str(getattr(self._model, "device", "")).lower()
            if self.device != "cpu" and "cpu" in m_dev:
                self.device = "cpu"
                self.use_fp16 = False
                self.device_label = "CPU"
        except Exception:
            pass

    def _load_model_once(self) -> bool:
        if self._model is not None:
            return True
        if self._load_attempted and self.get_snapshot().error:
            return False
        self._load_attempted = True

        if os.path.isabs(self.weights_path) or os.sep in self.weights_path or "/" in self.weights_path:
            if not os.path.isfile(self.weights_path):
                with self._lock:
                    self._snapshot = YoloSnapshot(
                        device=self.device, device_label=self.device_label,
                        fp16=self.use_fp16, imgsz=self.imgsz, status="Error",
                        error=f"Missing YOLOv8 weights: {self.weights_path}",
                    )
                return False

        try:
            if self._model_factory is not None:
                model = self._model_factory(self.weights_path)
            else:
                from ultralytics import YOLO
                model = YOLO(self.weights_path)
            self._model = model
            self._verify_and_warmup()
            with self._lock:
                self._snapshot.error = ""
                self._snapshot.device = self.device
                self._snapshot.device_label = self.device_label
                self._snapshot.fp16 = self.use_fp16
                self._snapshot.imgsz = self.imgsz
                self._snapshot.status = "Ready" if self.enabled else "Disabled"
            return True
        except ImportError:
            msg = "Ultralytics not installed. Run: python -m pip install ultralytics"
        except FileNotFoundError:
            msg = f"Missing YOLOv8 weights: {self.weights_path}"
        except Exception as exc:
            msg = f"YOLOv8n init failed: {exc}"

        with self._lock:
            self._snapshot = YoloSnapshot(
                device=self.device, device_label=self.device_label,
                fp16=self.use_fp16, imgsz=self.imgsz, status="Error", error=msg,
            )
        return False

    def _predict_with_fallback(
        self, frame_bgr: np.ndarray, conf: Optional[float] = None, imgsz: Optional[int] = None,
    ) -> Tuple[Any, Optional[str]]:
        if conf is None or imgsz is None:
            with self._lock:
                use_conf = self.confidence if conf is None else conf
                use_imgsz = self.imgsz if imgsz is None else imgsz
        else:
            use_conf, use_imgsz = conf, imgsz

        def _call(dev: str, half_flag: bool):
            kwargs: Dict[str, Any] = {
                "source": frame_bgr,
                "conf": use_conf,
                "device": dev,
                "imgsz": use_imgsz,
                "verbose": False,
            }
            if dev != "cpu" and half_flag:
                kwargs["half"] = True
            try:
                import torch
                with torch.inference_mode():
                    try:
                        return self._model.predict(**kwargs)
                    except TypeError:
                        kwargs.pop("half", None)
                        return self._model.predict(**kwargs)
            except ImportError:
                kwargs.pop("half", None)
                return self._model.predict(**kwargs)

        try:
            return _call(self.device, self.use_fp16), None
        except Exception as exc:
            if self.device != "cpu" and self.use_fp16:
                self.use_fp16 = False
                self.device_label = self.device_label.replace(" FP16", "") + " FP32"
                try:
                    return _call(self.device, False), None
                except Exception:
                    pass
            if self.device != "cpu":
                self.device = "cpu"
                self.use_fp16 = False
                self.device_label = "CPU (CUDA fallback)"
                try:
                    return _call("cpu", False), None
                except Exception as exc2:
                    return None, f"Inference error: {exc2}"
            return None, f"Inference error: {exc}"

    def _run_predict(
        self, frame_bgr: np.ndarray, conf: Optional[float] = None, imgsz: Optional[int] = None,
    ) -> YoloSnapshot:
        if conf is None or imgsz is None:
            with self._lock:
                use_conf = self.confidence if conf is None else conf
                use_imgsz = self.imgsz if imgsz is None else imgsz
        else:
            use_conf, use_imgsz = conf, imgsz

        t0 = time.perf_counter()
        results, err = self._predict_with_fallback(frame_bgr, conf=use_conf, imgsz=use_imgsz)
        if err is not None:
            return YoloSnapshot(
                device=self.device, device_label=self.device_label,
                fp16=self.use_fp16, imgsz=use_imgsz, status="Error", error=err,
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._avg_infer_ms = dt_ms if self._avg_infer_ms == 0.0 else (0.8 * self._avg_infer_ms + 0.2 * dt_ms)
        detections: List[Detection] = []
        counts: Dict[str, int] = {}

        if results:
            res = results[0]
            names = getattr(res, "names", None) or getattr(self._model, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is not None and getattr(boxes, "xyxy", None) is not None:
                xyxy_arr = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
                conf_arr = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
                cls_arr = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)
                for coords, conf_val, cls_val in zip(xyxy_arr, conf_arr, cls_arr):
                    cid = int(cls_val)
                    cscore = float(conf_val)
                    if cscore < use_conf:
                        continue
                    lbl = str(names.get(cid, f"class_{cid}") if isinstance(names, dict) else names[cid])
                    x1, y1, x2, y2 = (int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3]))
                    detections.append(Detection(cid, lbl, cscore, (x1, y1, x2, y2)))
                    counts[lbl] = counts.get(lbl, 0) + 1

        return YoloSnapshot(
            detections=detections, counts=counts, total_count=len(detections),
            infer_ms=self._avg_infer_ms, device=self.device,
            device_label=self.device_label, fp16=self.use_fp16,
            imgsz=use_imgsz, status="Active", error="",
        )

    def detect_once(self, frame_bgr: Optional[np.ndarray]) -> YoloSnapshot:
        """Synchronous single-frame detection helper (also used by tests)."""
        if frame_bgr is None or frame_bgr.size == 0:
            with self._lock:
                imgsz = self.imgsz
            return YoloSnapshot(
                device=self.device, device_label=self.device_label,
                fp16=self.use_fp16, imgsz=imgsz, status="No Frame", error="Camera frame unavailable",
            )
        if not self._load_model_once():
            return self.get_snapshot()
        with self._lock:
            conf, imgsz = self.confidence, self.imgsz
        frame_ro = np.ascontiguousarray(frame_bgr).view()
        frame_ro.setflags(write=False)
        snap = self._run_predict(frame_ro, conf=conf, imgsz=imgsz)
        with self._lock:
            self._snapshot = snap
        return snap

    def _worker_loop(self):
        while not self._stop_evt.is_set():
            with self._cond:
                self._cond.wait_for(
                    lambda: self._stop_evt.is_set() or (self.enabled and self._pending_slot is not None),
                    timeout=0.25,
                )
                if self._stop_evt.is_set():
                    break
                if not self.enabled or self._pending_slot is None:
                    continue
                slot = self._pending_slot
                seq = self._pending_seq
                conf = self.confidence
                imgsz = self.imgsz
                sess = self._session_id
                buf = self._buffers[slot]
                self._pending_slot = None
                if buf is None:
                    continue
                self._active_slot = slot
                self._params_dirty = False
                frame_ro = buf.view()
                frame_ro.setflags(write=False)

            snap: Optional[YoloSnapshot] = None
            try:
                if self._load_model_once():
                    snap = self._run_predict(frame_ro, conf=conf, imgsz=imgsz)
            finally:
                with self._cond:
                    self._active_slot = None
                    if not self._stop_evt.is_set() and self.enabled and self._session_id == sess:
                        self._last_inferred_seq = seq
                        if snap is not None:
                            self._snapshot = snap

    def submit_frame(self, frame_bgr: Optional[np.ndarray], camera_live: bool = True, frame_seq: int = 0):
        """Queue newest camera frame into a non-active ping-pong slot without blocking UI."""
        with self._cond:
            if not self.enabled:
                return
            if not camera_live or frame_bgr is None or frame_bgr.size == 0:
                self._pending_slot = None
                if not self._snapshot.error:
                    self._snapshot = YoloSnapshot(
                        device=self.device, device_label=self.device_label,
                        fp16=self.use_fp16, imgsz=self.imgsz, status="Camera Offline",
                    )
                return
            if frame_seq > 0 and frame_seq == self._last_inferred_seq and not self._params_dirty:
                return
            now = time.perf_counter()
            if (now - self._last_submit_at) < self.min_interval_sec:
                return
            # Ping-pong slot guarantees submit_frame never overwrites _active_slot during worker inference.
            write_slot = 1 if self._active_slot == 0 else 0
            buf = self._buffers[write_slot]
            if buf is None or buf.shape != frame_bgr.shape or buf.dtype != frame_bgr.dtype:
                buf = np.empty_like(frame_bgr)
                self._buffers[write_slot] = buf
            np.copyto(buf, frame_bgr)
            self._pending_slot = write_slot
            self._pending_seq = frame_seq
            self._last_submit_at = now
            self._ensure_worker_locked()
            self._cond.notify_all()

    def get_snapshot(self) -> YoloSnapshot:
        with self._lock:
            return self._snapshot

    def draw_overlay(self, frame: np.ndarray, draw_boxes: bool = True, panel_pos: Tuple[int, int] = (16, 132)):
        """Render detections and an organized summary box visually consistent with Studio HUD."""
        with self._lock:
            if not self.enabled:
                return
            snap = self._snapshot
            cur_conf = self.confidence
            cur_imgsz = self.imgsz
        fh, fw = frame.shape[:2]

        if draw_boxes and snap.detections:
            for det in snap.detections:
                x1 = max(0, min(fw - 1, det.box[0]))
                y1 = max(0, min(fh - 1, det.box[1]))
                x2 = max(0, min(fw - 1, det.box[2]))
                y2 = max(0, min(fw - 1, det.box[3]))
                if x2 <= x1 or y2 <= y1:
                    continue
                col = _CLASS_PALETTE[det.class_id % len(_CLASS_PALETTE)]
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2, cv2.LINE_8)
                tag = f"{det.label} {int(round(det.confidence * 100))}%"
                sz = _TEXT_SIZE_CACHE.get(tag)
                if sz is None:
                    if len(_TEXT_SIZE_CACHE) > 256:
                        _TEXT_SIZE_CACHE.clear()
                    sz, _ = cv2.getTextSize(tag, FONT_SMALL, 0.46, 1)
                    _TEXT_SIZE_CACHE[tag] = sz
                tw, th = sz
                ly = max(th + 8, y1)
                cv2.rectangle(frame, (x1, ly - th - 8), (min(fw - 1, x1 + tw + 10), ly), col, -1)
                cv2.putText(frame, tag, (x1 + 5, ly - 5), FONT_SMALL, 0.46, (14, 16, 26), 1, cv2.LINE_AA)

        px, py = panel_pos
        top_items = sorted(snap.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        rows = max(1, len(top_items)) if not snap.error else 1
        ph = 48 + rows * 18
        pw = 266
        glass_panel(frame, px, py, pw, ph, alpha=0.76, border_color=ACCENT_RED if snap.error else ACCENT_CYAN)
        hdr = f"YOLOv8n ({snap.device_label[:16]}) {cur_imgsz}p"
        cv2.putText(frame, hdr, (px + 10, py + 18), FONT_SMALL, 0.41, ACCENT_CYAN, 1, cv2.LINE_AA)
        if snap.error:
            cv2.putText(frame, snap.error[:35], (px + 10, py + 40), FONT_SMALL, 0.39, ACCENT_RED, 1, cv2.LINE_AA)
            return
        stat = (
            f"Objs: {snap.total_count} | {snap.infer_ms:.1f}ms | Conf {cur_conf:.2f}"
            if snap.status == "Active"
            else f"Status: {snap.status} | Conf {cur_conf:.2f}"
        )
        cv2.putText(frame, stat[:38], (px + 10, py + 38), FONT_SMALL, 0.40, TEXT_PRIMARY if snap.total_count else TEXT_MUTED, 1, cv2.LINE_AA)
        if top_items:
            for idx, (lbl, cnt) in enumerate(top_items):
                cv2.putText(frame, f"- {lbl}: {cnt}", (px + 12, py + 58 + idx * 18), FONT_SMALL, 0.42, ACCENT_GREEN, 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, "No objects detected", (px + 12, py + 58), FONT_SMALL, 0.41, TEXT_MUTED, 1, cv2.LINE_AA)

    def close(self):
        self._stop_evt.set()
        with self._cond:
            self._pending_slot = None
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.8)
        with self._cond:
            self._thread = None
            self._active_slot = None
            self._buffers = [None, None]
