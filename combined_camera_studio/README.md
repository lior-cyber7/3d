# Combined Camera Studio

A unified **Windows desktop Python application** combining **3D Globe**, **Air Drawing**, **Selfie Puzzle**, and **X-Ray Mirror** into a single studio workflow powered by one shared camera pipeline, MediaPipe hand & face tracking, interactive calibration, custom gesture actions, and optional AR hand effects.

---

## Folder Contents

```text
combined_camera_studio/
├── main.py                        # App entry point, 4-card Main Menu, Calibration [K], Settings [S]
├── object_detector.py             # Additive YOLOv8m async object detector overlay [O] / [I] / [,] [.]
├── vision.py                      # Threaded camera capture + sequence bridge, HandTracker, One-Euro filter
├── ui_helpers.py                  # Glass HUD panels, buttons, toasts, AR Hand HUD [A], Fingertip FX [V]
├── modes/
│   ├── globe.py                   # Mode 1: Textured 3D Globe & 2-hand/1-hand gesture physics (3d-globe)
│   ├── air_drawing.py             # Mode 2: Neon mid-air drawing canvas + PNG export
│   ├── selfie_puzzle.py           # Mode 3: 3x3 webcam selfie tile puzzle + live PIP
│   ├── xray_mirror.py             # Mode 4: Native Python/OpenCV/NumPy 3D X-Ray Mirror (Face + 2-Hand rig)
├── assets/
│   ├── earth.jpg                  # Earth texture (from 3d-globe / Three.js examples)
│   ├── face_landmarker.task       # Bundled MediaPipe Face Landmarker model
│   ├── hand_landmarker.task       # Bundled MediaPipe Hand Landmarker model
│   └── xray_meshes.npz            # Packed BodyParts3D 3D anatomical meshes & landmarks metadata
├── tests/
│   └── test_studio.py             # Automated unit & integration tests (19/19 passing)
├── requirements.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

---

## Setup (Windows PowerShell)

Recommended: **Python 3.11** (or 3.10) on Windows 10/11. All four modes run natively inside the single OpenCV application window with no browser, WebView2, or local HTTP server dependencies.

To enable **NVIDIA GPU (GeForce RTX 4050 Laptop GPU / Ada `SM 8.9` / Turing+ CUDA FP16)** acceleration for **YOLOv8m**, install CUDA-enabled PyTorch **before** `requirements.txt` (standard PyPI `torch` installs CPU-only on Windows):

```powershell
Expand-Archive -Path .\combined_camera_studio.zip -DestinationPath .\
cd .\combined_camera_studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python main.py
```

Optional: pre-download and cache the `yolov8m.pt` weights (`~49.7 MB` download / `52.1 MB` on disk) once before launching (otherwise Ultralytics auto-downloads it on first `O` toggle):

```powershell
python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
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

| Mode | Tracking & Gestures | Controls / Architecture |
| --- | --- | --- |
| **1. 3D Globe (`1`)** | 2 hands pinch to move & resize; join & pull apart after `Summon [C]` to spawn; 1 pinch + 2 fingers up to spin; 1-hand pinch-drag rotates | Mouse drag rotates; Wheel / `+` `-` resize; `Space` freeze; `C` hide for summon; `R` reset |
| **2. Air Drawing (`2`)** | Index finger extended draws; Closed fist stops; Pinch HUD buttons & swatches | Mouse drag draws/erases; `1`–`8` colors; `E` eraser; `+`/`-` size; `[`/`]` glow; `U` undo; `C` clear; `S` save PNG |
| **3. Selfie Puzzle (`3`)** | Pinch-drag capture region, pinch inside to snap; Pinch-drag tiles to swap | Mouse drag crop & tile swap; `F` quick selfie; `P` preview; `R` restart; `N` new selfie |
| **4. X-Ray Mirror (`4`)** | 1-face 478 landmarks (`jawOpen` + 13-landmark head pose pinning) + shared 2-hand 3D bone rig + fingertip X-ray lens | 100% native Python (`OpenCV` + `NumPy` + `MediaPipe`) inside the main Studio window. Toggle Skull, Brain, Muscles, Eyes, Head Outline, Hand Bones, Labels (`L`), X-Ray vs Solid shaders (`X`), Reveal modes (`Whole`/`Left`/`Right`/`Top`/`Bottom`/`Lens`), Fit sliders, Demo (`D`), Pause (`Space`), HUD (`U`), and Menu (`M`/`Esc`) |

Global shortcuts: `K` Calibrate · `S` Camera Settings · `O` YOLOv8m Object Detection (`I` `416p`/`640p`/`768p` inference size, `,`/`.` confidence `-`/`+`; IoU & alternate `yolo_model` persisted in `calibration.json`) · `A` AR Hand HUD · `V` Fingertip FX · `H` Help · `M` / `Esc` Main Menu · `Q` Quit.

---

## Offline Execution, GPU Acceleration & YOLOv8m Weights

Everything required by the four interactive modes — `assets/earth.jpg`, `assets/face_landmarker.task`, `assets/hand_landmarker.task`, and `assets/xray_meshes.npz` (BodyParts3D meshes) — is bundled locally inside `combined_camera_studio/` with no browser, Edge WebView2, or local HTTP server needed.

The optional **YOLOv8m Object Detection (`O`)** feature is disabled at startup (`yolo_enabled: false`) so there is zero launch overhead until enabled; pressing `O` (or clicking `YOLO: OFF`) lazily loads `yolov8m.pt` once (or another configured `yolo_model` in `calibration.json`; auto-downloaded & cached on first run by `ultralytics` if not already in `assets/` or working directory) at `640x640` default inference resolution (press `I` or click `640p` to cycle `416p` / `640p` / `768p`) with configurable confidence (`0.45`) and IoU NMS (`0.45`, `max_det=50`). When CUDA PyTorch is installed on an NVIDIA **RTX 4050 Laptop GPU** (`SM 8.9`), YOLO automatically warms up on `cuda:0` with `FP16` (`half=True`), falling back cleanly to `CUDA FP32` or `CPU` only if needed, releasing CUDA cache on close, and displaying the active model, compute backend, `infer_ms`, confidence, and IoU in the HUD.

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

*(Note: Live physical Windows Built-in webcam capture, physical NVIDIA RTX 4050 Laptop GPU CUDA hardware execution, and DroidCam USB / Wi-Fi smartphone streaming have not yet been verified on physical Windows hardware; automated verification (`19/19` tests, including mocked RTX 4050 Laptop GPU `SM 8.9` FP16 probe/fallback, `iou` + `yolo_model` switching/reuse, YOLO double-buffer immutability regression, `416/640/768` `imgsz` cycling, aspect-ratio-preserving resize, detector caching, real `yolov8m.pt` & `yolov8n.pt` COCO weights load/inference, and bounded-memory stability checks) runs headless on Linux CPU.)*

---

## Attribution & License

See [`LICENSE`](./LICENSE) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for MIT License and Dataset attribution covering `chrisoh-zip/3d-globe`, `Gesture-Canvas`, `selfie-puzzle-game`, `Hashem-Al-Ghaili/xray-mirror` (**MIT**), **BodyParts3D** (`© The Database Center for Life Science`, **CC Attribution-Share Alike 2.1 Japan**), `Hand-AR`, and `Hand-Tracking-AR-UI`.
