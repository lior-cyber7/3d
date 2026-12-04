# Combined Camera Studio

A unified **Windows Desktop Python Application** that integrates four interactive camera projects — **3D Globe**, **Air Drawing**, **Selfie Puzzle**, and **X-Ray Mirror** — into one launcher powered by one shared `CameraSource`, MediaPipe tracking, interactive calibration, custom gestures, and optional AR HUD effects.

---

## Interactive Modes

| Mode / Screen | Description | Controls / Gestures | Fallback & Notes |
| --- | --- | --- | --- |
| **1. 3D Globe (`1`)** | Shaded textured Earth rendered live over webcam with rim lighting & momentum coasting | 2 hands pinch to move/resize; join & pull apart after `C` to summon; 1 pinch + 2 fingers up spins; 1-hand pinch-drag rotates | Mouse drag, Wheel / `+` `-`, `Space` freeze, `C` summon mode, `R` reset |
| **2. Air Drawing (`2`)** | Persistent neon canvas over live video with stroke smoothing, 8 colors, eraser, glow, undo & PNG save | Index finger up draws, Closed fist lifts brush, Pinch HUD buttons & swatches | Mouse drag, `1`–`8` colors, `E` eraser, `U` undo, `C` clear, `S` save |
| **3. Selfie Puzzle (`3`)** | Capture a live camera crop into a 3×3 shuffled puzzle with live webcam PIP, timer, moves & confetti | Pinch-drag box & pinch inside to capture, Pinch-drag tiles to swap | Mouse crop/swap, `F` quick selfie, `P` preview, `R` restart, `N` new |
| **4. X-Ray Mirror (`4`)** | Three.js WebGL anatomical X-ray & solid skull, jaw, brain, muscles, eyes & 2-hand bone rig aligned via local HTTP/1.1 camera bridge (no second webcam lock) | 468-point Face Landmarker (`jawOpen` + head pinning) + 2-hand skeleton + X-ray fingertip lens | Hosted in `pywebview` (Edge WebView2) with system browser fallback; `Back to Menu` or `M` stops HTTP bridge & window cleanly |
| **Calibrate (`K`)** | Live camera ROI box, pinch meter, One-Euro cursor smoothing, Low / Balanced / High presets | Pinch sliders, toggles & preset buttons | Mouse click + `Esc` to save & return |
| **Settings (`S`)** | Auto-detect Built-in/USB webcams & DroidCam (USB Client), or enter DroidCam Wi-Fi (`IP:4747`) / RTSP URL, Mirror Flip & Hand Confidence | Pinch or mouse click presets & slots | Saves choice cleanly across all 4 modes; `Esc` back |

---

## Repository Structure

```text
.
├── README.md                              # Repository overview & setup guide
├── combined_camera_studio/                # Main Python desktop application
│   ├── main.py                            # 4-card Main Menu, Calibration [K], Settings [S]
│   ├── vision.py                          # Threaded camera capture + frame-seq wait, HandTracker, One-Euro filter
│   ├── ui_helpers.py                      # Glass panels, buttons, toasts, AR Hand HUD, Fingertip FX
│   ├── modes/
│   │   ├── globe.py                       # Mode 1: 3D Globe renderer & gesture controls
│   │   ├── air_drawing.py                 # Mode 2: Neon Air Drawing canvas & PNG export
│   │   ├── selfie_puzzle.py               # Mode 3: 3x3 Selfie Puzzle game
│   │   ├── xray_mirror.py                 # Mode 4: HTTP/1.1 camera bridge + WebView2/browser host
│   │   └── xray_mirror_web/               # Three.js + BodyParts3D HTML/shaders + bundled vendor JS/WASM
│   ├── assets/
│   │   ├── earth.jpg                      # Earth globe texture
│   │   ├── face_landmarker.task           # Bundled MediaPipe Face Landmarker model
│   │   └── hand_landmarker.task           # Bundled MediaPipe Hand Landmarker model
│   ├── tests/
│   │   └── test_studio.py                 # Automated unit & integration tests (12/12 passing)
│   ├── backup_originals/                  # Preserved copies of integrated source repos
│   ├── requirements.txt                   # opencv-python, mediapipe, numpy, pywebview
│   ├── LICENSE
│   └── THIRD_PARTY_NOTICES.md
├── combined_camera_studio.zip             # Ready-to-extract Windows package
└── src/                                   # Web portal for download & documentation
```

---

## Quick Start (Windows PowerShell — Python 3.11 / 3.10)

```powershell
Expand-Archive -Path .\combined_camera_studio.zip -DestinationPath .\
cd .\combined_camera_studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

Launch directly with a camera index or DroidCam Wi-Fi stream URL, or switch sources anytime in **Settings (`S`)** (supports **Built-in / USB Webcam**, **DroidCam USB**, and **DroidCam Wi-Fi** across all 4 modes):

```powershell
python main.py --camera 0
python main.py --camera "http://<phone-ip>:4747/video"
```

---

## Offline vs. Internet Fallback & Verification Notes

- **Bundled Locally**: Mode 4 bundles `three.module.js` (r160), `@mediapipe/tasks-vision@0.10.14` (`vision_bundle.mjs` + `vision_wasm_internal.{js,wasm}`), `face_landmarker.task`, `hand_landmarker.task`, and embedded BodyParts3D meshes so standard SIMD-capable Windows PCs run offline. CDN fallback is used only if local `vendor/` or `.task` files are removed or on CPUs needing `nosimd` WASM.
- **Verification Scope**: Automated unit tests (`12/12`), camera auto-detection/normalization tests, bridge JPEG throughput benchmarks, and headless Chromium WebGL/`#demo`/`/?studio=1` checks passed on Linux; live Windows DirectShow webcam capture, DroidCam USB/Wi-Fi phone hardware, and Edge WebView2 (`pywebview`) hardware UI have **not** yet been verified on physical Windows hardware.

---

## Credits & License

See [`combined_camera_studio/LICENSE`](./combined_camera_studio/LICENSE) and [`combined_camera_studio/THIRD_PARTY_NOTICES.md`](./combined_camera_studio/THIRD_PARTY_NOTICES.md):

- [3d-globe](https://github.com/chrisoh-zip/3d-globe) — chrisoh-zip (Earth texture from Three.js examples, MIT)
- [Gesture-Canvas](https://github.com/RutujaKhule/Gesture-Canvas) — RutujaKhule / GestureCanvas Contributors (MIT)
- [selfie-puzzle-game](https://github.com/krishaagor-source/selfie-puzzle-game) — Krisha Gor (MIT)
- [xray-mirror](https://github.com/Hashem-Al-Ghaili/xray-mirror) — Hashem Al-Ghaili (MIT) & **BodyParts3D** (`© The Database Center for Life Science`, CC Attribution-Share Alike 2.1 Japan)
- [Hand-AR](https://github.com/CoshkaX/Hand-AR) — Mehmet Akif Çoşkun (MIT reference)
- [Hand-Tracking-AR-UI](https://github.com/tubakhxn/Hand-Tracking-AR-UI) — Tuba Khan (MIT visual reference)
