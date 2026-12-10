# Combined Camera Studio

A unified **Windows Desktop Python Application** that integrates four interactive camera projects — **3D Globe**, **Air Drawing**, **Selfie Puzzle**, and **X-Ray Mirror** — into one launcher powered by one shared `CameraSource`, MediaPipe tracking, interactive calibration, custom gestures, and optional AR HUD effects.

---

## Interactive Modes

| Mode / Screen | Description | Controls / Gestures | Fallback & Notes |
| --- | --- | --- | --- |
| **1. 3D Globe (`1`)** | Shaded textured Earth rendered live over webcam with rim lighting & momentum coasting | 2 hands pinch to move/resize; join & pull apart after `C` to summon; 1 pinch + 2 fingers up spins; 1-hand pinch-drag rotates | Mouse drag, Wheel / `+` `-`, `Space` freeze, `C` summon mode, `R` reset |
| **2. Air Drawing (`2`)** | Persistent neon canvas over live video with stroke smoothing, 8 colors, eraser, glow, undo & PNG save | Index finger up draws, Closed fist lifts brush, Pinch HUD buttons & swatches | Mouse drag, `1`–`8` colors, `E` eraser, `U` undo, `C` clear, `S` save |
| **3. Selfie Puzzle (`3`)** | Capture a live camera crop into a 3×3 shuffled puzzle with live webcam PIP, timer, moves & confetti | Pinch-drag box & pinch inside to capture, Pinch-drag tiles to swap | Mouse crop/swap, `F` quick selfie, `P` preview, `R` restart, `N` new |
| **4. X-Ray Mirror (`4`)** | Native Python (`OpenCV` + `NumPy`) 3D X-Ray Fresnel & Solid anatomical skull, jaw, brain, muscles, eyes & 2-hand bone rig rendered inside the main Studio window | 478-point Face Landmarker (`jawOpen` + head pinning) + shared 2-hand skeleton + fingertip X-ray lens | 100% native (zero browser/WebView); Layers, Labels (`L`), Shader (`X`), Lens/Cut (`T`/`B`), Fit sliders, Demo (`D`), HUD (`U`), and `M`/`Esc` Menu |
| **Calibrate (`K`)** | Live camera ROI box, pinch meter, One-Euro cursor smoothing, Low / Balanced / High presets | Pinch sliders, toggles & preset buttons | Mouse click + `Esc` to save & return |
| **Settings (`S`)** | Auto-detect Built-in/USB webcams & DroidCam (USB Client), or enter DroidCam Wi-Fi (`IP:4747`) / RTSP URL, Mirror Flip & Hand Confidence | Pinch or mouse click presets & slots | Saves choice cleanly across all 4 modes; `Esc` back |
| **YOLOv8m Detection (`O`)** | Optional async COCO object detection overlay (80 classes, boxes, `%` confidence, per-class counts, IoU NMS `0.45`, `CUDA FP16` / `CPU` status & `infer_ms`) | `O` / `YOLO [O]` toggles; `I` cycles `416p`/`640p`/`768p`; `,` `.` confidence (`0.15`–`0.90`) | Lazy single-load & warmup (`yolov8m.pt` default) on shared camera frame with sequence dedup |

---

## Repository Structure

```text
.
├── README.md                              # Repository overview & setup guide
├── combined_camera_studio/                # Main Python desktop application
│   ├── main.py                            # 4-card Main Menu, Calibration [K], Settings [S]
│   ├── object_detector.py                 # Optional async YOLOv8m object detector overlay [O]
│   ├── vision.py                          # Threaded camera capture, HandTracker, One-Euro filter
│   ├── ui_helpers.py                      # Glass panels, buttons, toasts, AR Hand HUD, Fingertip FX
│   ├── modes/
│   │   ├── globe.py                       # Mode 1: 3D Globe renderer & gesture controls
│   │   ├── air_drawing.py                 # Mode 2: Neon Air Drawing canvas & PNG export
│   │   ├── selfie_puzzle.py               # Mode 3: 3x3 Selfie Puzzle game
│   │   └── xray_mirror.py                 # Mode 4: Native OpenCV/NumPy 3D X-Ray Mirror
│   ├── assets/
│   │   ├── earth.jpg                      # Earth globe texture
│   │   ├── face_landmarker.task           # Bundled MediaPipe Face Landmarker model
│   │   ├── hand_landmarker.task           # Bundled MediaPipe Hand Landmarker model
│   │   └── xray_meshes.npz                # Packed BodyParts3D 3D anatomical meshes & metadata
│   ├── tests/
│   │   └── test_studio.py                 # Automated unit & integration tests (19/19 passing)
│   ├── requirements.txt                   # opencv-python, mediapipe, numpy, ultralytics
│   ├── LICENSE
│   └── THIRD_PARTY_NOTICES.md
├── public/
│   └── combined_camera_studio.zip         # Distributable Windows desktop package (10.0 MB)
└── src/                                   # Web portal for download & documentation
```

---

## Quick Start (Windows PowerShell — Python 3.11 / 3.10)

Install CUDA 12.4 PyTorch (`cu124`) first so Windows GPUs such as **NVIDIA GeForce RTX 4050 Laptop GPU** run YOLOv8m on CUDA (`FP16`) instead of CPU:

```powershell
Expand-Archive -Path .\combined_camera_studio.zip -DestinationPath .\
cd .\combined_camera_studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python main.py
```

Optional one-time model pre-fetch (`~49.7 MB` download, auto-cached by Ultralytics):

```powershell
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

Launch directly with a camera index or DroidCam Wi-Fi stream URL, or switch sources anytime in **Settings (`S`)** (supports **Built-in / USB Webcam**, **DroidCam USB**, and **DroidCam Wi-Fi** across all 4 modes):

```powershell
python main.py --camera 0
python main.py --camera "http://<phone-ip>:4747/video"
```

---

## Offline Execution & Verification Notes

- **100% Native & Offline Core**: All 3D textures, BodyParts3D geometry (`assets/xray_meshes.npz`), and MediaPipe `.task` models are bundled locally and rendered directly in Python/OpenCV—no browser, Edge WebView2, `pywebview`, Three.js, or internet connection required. When enabling optional **YOLOv8m Object Detection (`O`)**, `ultralytics` loads cached `yolov8m.pt` (from `assets/yolov8m.pt`, working dir, or Ultralytics cache; auto-downloaded once on first use if absent) at `640p` default inference resolution (`I` cycles `416p` / `640p` / `768p`).
- **Verification Scope**: Automated unit & integration tests (`19/19`), real `yolov8m.pt` & `yolov8n.pt` COCO inference benchmarks, concurrent StudioApp + MediaPipe checks, aspect-ratio-preserving camera scaling, and bounded-memory stability checks passed on Linux CPU; live Windows DirectShow webcam capture, physical NVIDIA RTX 4050 Laptop GPU CUDA hardware execution, and DroidCam USB/Wi-Fi phone hardware have **not** yet been verified on physical Windows hardware.

---

## Credits & License

See [`combined_camera_studio/LICENSE`](./combined_camera_studio/LICENSE) and [`combined_camera_studio/THIRD_PARTY_NOTICES.md`](./combined_camera_studio/THIRD_PARTY_NOTICES.md):

- [3d-globe](https://github.com/chrisoh-zip/3d-globe) — chrisoh-zip (Earth texture from Three.js examples, MIT)
- [Gesture-Canvas](https://github.com/RutujaKhule/Gesture-Canvas) — RutujaKhule / GestureCanvas Contributors (MIT)
- [selfie-puzzle-game](https://github.com/krishaagor-source/selfie-puzzle-game) — Krisha Gor (MIT)
- [xray-mirror](https://github.com/Hashem-Al-Ghaili/xray-mirror) — Hashem Al-Ghaili (MIT) & **BodyParts3D** (`© The Database Center for Life Science`, CC Attribution-Share Alike 2.1 Japan)
- [Hand-AR](https://github.com/CoshkaX/Hand-AR) — Mehmet Akif Çoşkun (MIT reference)
- [Hand-Tracking-AR-UI](https://github.com/tubakhxn/Hand-Tracking-AR-UI) — Tuba Khan (MIT visual reference)
