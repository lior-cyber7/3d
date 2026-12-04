# Combined Camera Studio

A unified **Windows desktop Python application** combining **3D Globe**, **Air Drawing**, **Selfie Puzzle**, and **X-Ray Mirror** into a single studio workflow powered by one shared camera pipeline, MediaPipe hand & face tracking, interactive calibration, custom gesture actions, and optional AR hand effects.

---

## Folder Contents

```text
combined_camera_studio/
├── main.py                        # App entry point, 4-card Main Menu, Calibration [K], Settings [S]
├── vision.py                      # Threaded camera capture + sequence bridge, HandTracker, One-Euro filter
├── ui_helpers.py                  # Glass HUD panels, buttons, toasts, AR Hand HUD [A], Fingertip FX [V]
├── modes/
│   ├── globe.py                   # Mode 1: Textured 3D Globe & 2-hand/1-hand gesture physics (3d-globe)
│   ├── air_drawing.py             # Mode 2: Neon mid-air drawing canvas + PNG export
│   ├── selfie_puzzle.py           # Mode 3: 3x3 webcam selfie tile puzzle + live PIP
│   ├── xray_mirror.py             # Mode 4: Local 127.0.0.1 HTTP/1.1 camera bridge + WebView2/browser host
│   └── xray_mirror_web/           # Three.js + BodyParts3D shaders UI & locally bundled vendor/ JS/WASM
├── assets/
│   ├── earth.jpg                  # Earth texture (from 3d-globe / Three.js examples)
│   ├── face_landmarker.task       # Bundled MediaPipe Face Landmarker model
│   └── hand_landmarker.task       # Bundled MediaPipe Hand Landmarker model
├── tests/
│   └── test_studio.py             # Automated unit & integration tests
├── backup_originals/              # Unmodified copies of all 4 integrated source repos
├── requirements.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

---

## Setup (Windows PowerShell)

Recommended: **Python 3.11** (or 3.10) on Windows 10/11 (with Edge WebView2 Runtime for native Mode 4 windowing; falls back to the system browser automatically if `pywebview`/WebView2 is unavailable).

```powershell
Expand-Archive -Path .\combined_camera_studio.zip -DestinationPath .\
cd .\combined_camera_studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### Camera Options (Built-in / USB Webcam & DroidCam)

Open **Settings (`S`)** from the Main Menu to switch cameras without restarting—the active selection is saved in `calibration.json` and shared by all four modes:

1. **Built-in / USB Webcam**: Automatically detected local camera slots (laptop webcam or external USB webcam) appear as clickable buttons—click a slot or click **Detect Cameras**.
2. **DroidCam (USB)**: Start the **DroidCam PC Client** connected to your phone over USB, open **Settings (`S`)** -> **DroidCam (USB)** (or **Detect Cameras**), and click the detected `DroidCam` slot.
3. **DroidCam (Wi-Fi)**: Start DroidCam on your phone, click **DroidCam (Wi-Fi)** in **Settings (`S`)**, type your phone IP (e.g. `192.168.x.x:4747`), and press `Enter` or **Connect / Apply** (automatically checks `/video` and `/mjpegfeed`).

You can also pass `--camera` directly on startup:

```powershell
python main.py --camera 0
python main.py --camera "http://<phone-ip>:4747/video"
```

---

## Modes & Controls

| Mode | Tracking & Gestures | Controls / Window Architecture |
| --- | --- | --- |
| **1. 3D Globe (`1`)** | 2 hands pinch to move & resize; join & pull apart after `Summon [C]` to spawn; 1 pinch + 2 fingers up to spin; 1-hand pinch-drag rotates | Mouse drag rotates; Wheel / `+` `-` resize; `Space` freeze; `C` hide for summon; `R` reset |
| **2. Air Drawing (`2`)** | Index finger extended draws; Closed fist stops; Pinch HUD buttons & swatches | Mouse drag draws/erases; `1`–`8` colors; `E` eraser; `+`/`-` size; `[`/`]` glow; `U` undo; `C` clear; `S` save PNG |
| **3. Selfie Puzzle (`3`)** | Pinch-drag capture region, pinch inside to snap; Pinch-drag tiles to swap | Mouse drag crop & tile swap; `F` quick selfie; `P` preview; `R` restart; `N` new selfie |
| **4. X-Ray Mirror (`4`)** | 1-face 468 landmarks (`jawOpen` + head pose pinning) + 2-hand 3D bone rig + fingertip X-ray lens | Streams shared `CameraSource` over `127.0.0.1` HTTP/1.1 Keep-Alive to WebView2 (`pywebview`) or browser fallback. Preserves X-ray/Solid shaders, layers, labels, mixed-reality veil/cut, fit sliders & `#demo`; click `Back to Menu` or press `M` to release bridge cleanly |

Global shortcuts: `K` Calibrate · `S` Camera Settings · `A` AR Hand HUD · `V` Fingertip FX · `H` Help · `M` / `Esc` Main Menu · `Q` Quit.

---

## Offline vs. Internet Dependencies (X-Ray Mirror Mode 4)

- **100% Bundled Offline**: `three.module.js` (r160), `vision_bundle.mjs` (`@mediapipe/tasks-vision@0.10.14`), `wasm/vision_wasm_internal.{js,wasm}`, `assets/face_landmarker.task`, `assets/hand_landmarker.task`, and all embedded BodyParts3D anatomical meshes inside `modes/xray_mirror_web/index.html`.
- **Internet Fallback Only**: External CDN URLs (`cdn.jsdelivr.net`, `storage.googleapis.com`) are only contacted if local `vendor/` or `assets/*.task` files are removed, or if an older CPU without WASM SIMD requires MediaPipe's non-SIMD WASM fallback.

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

*(Note: Live physical Windows Built-in webcam capture, DroidCam USB / Wi-Fi smartphone streaming, and Edge `pywebview`/WebView2 rendering have not yet been verified on physical Windows hardware; automated verification (`12/12` tests) runs headless on Linux using synthetic video, mocked camera probes, local HTTP bridge tests, and headless Chromium WebGL checks.)*

---

## Attribution & License

See [`LICENSE`](./LICENSE) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for MIT License and Dataset attribution covering `chrisoh-zip/3d-globe`, `Gesture-Canvas`, `selfie-puzzle-game`, `Hashem-Al-Ghaili/xray-mirror` (**MIT**), **BodyParts3D** (`© The Database Center for Life Science`, **CC Attribution-Share Alike 2.1 Japan**), `Hand-AR`, and `Hand-Tracking-AR-UI`.
