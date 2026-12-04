"""X-Ray Mirror mode: local HTTP/1.1 camera bridge + Edge WebView2 / browser launcher."""

import importlib.util, json, os, subprocess, sys, threading, time, webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional
from urllib.parse import parse_qs, urlparse
import cv2, numpy as np
from ui_helpers import ACCENT_CYAN, ACCENT_GREEN, ACCENT_ORANGE, ACCENT_PURPLE, Button, FONT, FONT_SMALL, TEXT_MUTED, TEXT_PRIMARY, glass_panel
from vision import WIN_W

_HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(_HERE, "xray_mirror_web")
VENDOR_DIR = os.path.join(WEB_DIR, "vendor")
ASSETS_DIR = os.path.join(os.path.dirname(_HERE), "assets")
_MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
         ".mjs": "application/javascript; charset=utf-8", ".wasm": "application/wasm", ".json": "application/json"}


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads, allow_reuse_address = True, True


class XRayBridgeServer:
    """Serves X-Ray Mirror web assets, local MediaPipe models, and cached on-demand JPEGs."""

    def __init__(self, camera: Any, mirror_getter: Callable[[], bool], on_close: Callable[[], None]):
        self.camera, self.mirror_getter, self.on_close = camera, mirror_getter, on_close
        self._enc_lock, self._cached_seq, self._cached_jpg, self._cached_ms = threading.Lock(), -1, b"", 0.0
        self._stamps: deque = deque(maxlen=30)
        self.frames_served, self.last_encode_ms, self.bridge_fps, self.runtime_label = 0, 0.0, 0.0, "starting"
        self._httpd, self._thread, self.port = None, None, 0

    def _encode_seq(self, seq: int, frame: np.ndarray) -> tuple[bytes, float]:
        with self._enc_lock:
            if seq == self._cached_seq and self._cached_jpg:
                return self._cached_jpg, self._cached_ms
            t0 = time.perf_counter()
            h, w = frame.shape[:2]
            src = cv2.resize(frame, (960, max(2, int(round(h * 960.0 / w)))), interpolation=cv2.INTER_LINEAR) if w > 960 else frame
            ok, buf = cv2.imencode(".jpg", src, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            ms = (time.perf_counter() - t0) * 1000.0
            jpg = buf.tobytes() if ok else b""
            if jpg:
                self._cached_seq, self._cached_jpg, self._cached_ms = seq, jpg, ms
                self.last_encode_ms, self.frames_served = ms, self.frames_served + 1
                now = time.perf_counter(); self._stamps.append(now)
                if len(self._stamps) >= 2 and now > self._stamps[0]:
                    self.bridge_fps = (len(self._stamps) - 1) / (now - self._stamps[0])
            return jpg, ms

    def status_dict(self) -> Dict[str, Any]:
        return {
            "camera_live": bool(self.camera and self.camera.is_live), "camera_source": str(getattr(self.camera, "source_str", "")),
            "camera_kind": str(getattr(self.camera, "source_kind", "")),
            "camera_fps": round(float(getattr(self.camera, "stream_fps", 0.0)), 1), "mirror": bool(self.mirror_getter()),
            "bridge_fps": round(self.bridge_fps, 1), "encode_ms": round(self.last_encode_ms, 2),
            "frames_served": self.frames_served, "runtime": self.runtime_label,
        }

    def start(self) -> int:
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *_a): return

            def _send(self, code: int, body: bytes, ctype: str, headers: Optional[Dict[str, str]] = None):
                try:
                    self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
                    for k, v in (headers or {}).items(): self.send_header(k, v)
                    self.end_headers()
                    if body: self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError): pass

            def _serve(self, base_dir: str, rel: str, cache_hdr: str):
                base_real = os.path.realpath(base_dir)
                target = os.path.realpath(os.path.join(base_real, rel.lstrip("/")))
                if not target.startswith(base_real + os.sep) or not os.path.isfile(target):
                    self._send(404, b"Not found", "text/plain"); return
                with open(target, "rb") as f: self._send(200, f.read(), _MIME.get(os.path.splitext(target)[1].lower(), "application/octet-stream"), {"Cache-Control": cache_hdr})

            def do_GET(self):
                u = urlparse(self.path)
                if u.path in ("/", "/index.html"): self._serve(WEB_DIR, "index.html", "no-store")
                elif u.path.startswith("/vendor/"): self._serve(VENDOR_DIR, u.path[8:], "public, max-age=86400")
                elif u.path.startswith("/assets/") and u.path.endswith(".task"): self._serve(ASSETS_DIR, os.path.basename(u.path), "public, max-age=86400")
                elif u.path == "/frame.jpg":
                    try: after = int(parse_qs(u.query).get("after", ["0"])[0])
                    except ValueError: after = 0
                    seq, frame = bridge.camera.wait_next_raw(after, timeout=0.12) if bridge.camera else (after, None)
                    live = "1" if (bridge.camera and bridge.camera.is_live) else "0"
                    if frame is None:
                        self._send(204, b"", "image/jpeg", {"Cache-Control": "no-store", "X-Frame-Seq": str(seq), "X-Camera-Live": live}); return
                    jpg, ms = bridge._encode_seq(seq, frame)
                    if not jpg: self._send(204, b"", "image/jpeg", {"Cache-Control": "no-store"}); return
                    self._send(200, jpg, "image/jpeg", {
                        "Cache-Control": "no-store", "X-Frame-Seq": str(seq), "X-Encode-Ms": f"{ms:.2f}",
                        "X-Camera-FPS": f"{bridge.camera.stream_fps:.1f}", "X-Mirror": "1" if bridge.mirror_getter() else "0", "X-Camera-Live": "1",
                    })
                elif u.path == "/api/status": self._send(200, json.dumps(bridge.status_dict()).encode(), "application/json", {"Cache-Control": "no-store"})
                elif u.path == "/api/close": bridge.on_close(); self._send(200, b'{"ok":true}', "application/json", {"Cache-Control": "no-store"})
                else: self._send(404, b"Not found", "text/plain")

            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0") or "0")
                if ln > 0: self.rfile.read(ln)
                if urlparse(self.path).path == "/api/close": bridge.on_close(); self._send(200, b'{"ok":true}', "application/json", {"Cache-Control": "no-store"})
                else: self._send(404, b"Not found", "text/plain")

        self._httpd = _QuietHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.port

    def stop(self):
        if self._httpd is not None:
            srv, self._httpd = self._httpd, None
            try: srv.shutdown(); srv.server_close()
            except Exception: pass
        if self._thread is not None and self._thread.is_alive(): self._thread.join(timeout=1.0)
        self._thread = None


class XRayMirrorMode:
    """Mode 4: launches local X-Ray Mirror WebView/browser session backed by Studio CameraSource."""

    name = "X-Ray Mirror"

    def __init__(self):
        self.bridge, self._proc = None, None
        self.url, self.demo_url, self.runtime_mode, self.exit_requested, self.paused = "", "", "inactive", False, False
        self.btn_reopen, self.btn_demo, self.btn_exit = Button(80, 445, 220, 42, "Re-open X-Ray [O]"), Button(320, 445, 220, 42, "Open Demo Scene [D]"), Button(560, 445, 220, 42, "Back to Menu [M]")

    def reset(self): self.paused = False
    def toggle_pause(self) -> bool: self.paused = not self.paused; return self.paused

    def activate(self, camera: Any, mirror_getter: Callable[[], bool], launch_ui: bool = True):
        self.deactivate(); self.exit_requested = False
        self.bridge = XRayBridgeServer(camera, mirror_getter, lambda: setattr(self, "exit_requested", True))
        port = self.bridge.start()
        self.url, self.demo_url = f"http://127.0.0.1:{port}/?studio=1", f"http://127.0.0.1:{port}/#demo"
        if launch_ui: self._launch(self.url)
        else: self.runtime_mode = self.bridge.runtime_label = "headless-bridge"

    def _launch(self, target_url: str):
        if self._proc is not None:
            try: self._proc.terminate(); self._proc.wait(timeout=1.0)
            except Exception: pass
            self._proc = None
        if importlib.util.find_spec("webview") is not None:
            try:
                self._proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--webview", target_url])
                time.sleep(0.25)
                if self._proc.poll() is None:
                    self.runtime_mode = "pywebview (Edge WebView2)"
                    if self.bridge: self.bridge.runtime_label = self.runtime_mode
                    return
                self._proc = None
            except Exception: self._proc = None
        self.runtime_mode = "browser-fallback"
        if self.bridge: self.bridge.runtime_label = self.runtime_mode
        try: webbrowser.open(target_url)
        except Exception: pass

    def deactivate(self):
        self.exit_requested = False
        if self._proc is not None:
            p, self._proc = self._proc, None
            try: p.terminate(); p.wait(timeout=1.5)
            except Exception:
                try: p.kill()
                except Exception: pass
        if self.bridge is not None:
            b, self.bridge = self.bridge, None; b.stop()
        self.runtime_mode = "inactive"

    def update_and_render(self, frame: np.ndarray, _hand: Any, mouse: Any, key: int) -> np.ndarray:
        if self._proc is not None and (rc := self._proc.poll()) is not None:
            self._proc = None
            if rc == 0: self.exit_requested = True; return frame
            self.runtime_mode = "browser-fallback"
            try: webbrowser.open(self.url)
            except Exception: pass
        if key == ord("o") and self.url: self._launch(self.url)
        elif key == ord("d") and self.demo_url: self._launch(self.demo_url)
        elif key in (ord("m"), 27): self.exit_requested = True
        st = self.bridge.status_dict() if self.bridge else {}
        glass_panel(frame, 60, 82, WIN_W - 120, 440, alpha=0.92, border_color=ACCENT_PURPLE)
        cv2.putText(frame, "X-Ray Mirror Active (Three.js + Face & Hand Landmarkers)", (80, 134), FONT, 0.86, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Runtime: {self.runtime_mode}   |   Local Camera Bridge: {self.url}", (80, 174), FONT_SMALL, 0.50, ACCENT_CYAN, 1, cv2.LINE_AA)
        lines = (
            f"Shared Camera: {st.get('camera_source', '?')} [{st.get('camera_kind', '')}] ({'LIVE' if st.get('camera_live') else 'NOT LIVE'}) | Mirror: {'ON' if st.get('mirror', True) else 'OFF'}",
            f"Bridge Served FPS: {st.get('bridge_fps', 0.0):.1f}   |   JPEG Encode: {st.get('encode_ms', 0.0):.2f} ms   |   Cam Rate: {st.get('camera_fps', 0.0):.1f} FPS",
            f"Frames Delivered: {st.get('frames_served', 0)}   (DirectShow single-camera lock avoided via 127.0.0.1 bridge)",
            "Click 'Back to Menu' inside X-Ray Mirror, close its window, or press M here to release bridge.",
        )
        for i, txt in enumerate(lines):
            cv2.putText(frame, txt, (80, 224 + i * 44), FONT_SMALL, 0.50, ACCENT_GREEN if i == 0 and st.get("camera_live") else (TEXT_PRIMARY if i < 2 else TEXT_MUTED), 1, cv2.LINE_AA)
        for btn, acc in ((self.btn_reopen, ACCENT_CYAN), (self.btn_demo, ACCENT_PURPLE), (self.btn_exit, ACCENT_ORANGE)):
            btn.draw(frame, hovered=btn.contains(mouse.pos), accent=acc)
        if mouse.just_released:
            if self.btn_reopen.contains(mouse.pos) and self.url: self._launch(self.url)
            elif self.btn_demo.contains(mouse.pos) and self.demo_url: self._launch(self.demo_url)
            elif self.btn_exit.contains(mouse.pos): self.exit_requested = True
        return frame

if __name__ == "__main__" and len(sys.argv) >= 3 and sys.argv[1] == "--webview":
    import webview
    webview.create_window("Combined Camera Studio - X-Ray Mirror", sys.argv[2], width=1280, height=820, min_size=(960, 620)); webview.start()
