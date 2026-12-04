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
│   ├── xray_mirror.py             # Mode 4: Native Python/OpenCV/NumPy 3D X-Ray Mirror (Face + 2-Hand rig)
├── assets/
│   ├── earth.jpg                  # Earth texture (from 3d-globe / Three.js examples)
│   ├── face_landmarker.task       # Bundled MediaPipe Face Landmarker model
│   ├── hand_landmarker.task       # Bundled MediaPipe Hand Landmarker model
│   └── xray_meshes.npz            # Packed BodyParts3D 3D anatomical meshes & landmarks metadata
├── tests/
│   └── test_studio.py             # Automated unit & integration tests
├── backup_originals/              # Unmodified copies of all 4 integrated source repos
├── requirements.txt
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

---

## Setup (Windows PowerShell)

Recommended: **Python 3.11** (or 3.10) on Windows 10/11. All four modes run natively inside the single OpenCV application window with no browser, WebView2, or local HTTP server dependencies.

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

| Mode | Tracking & Gestures | Controls / Architecture |
| --- | --- | --- |
| **1. 3D Globe (`1`)** | 2 hands pinch to move & resize; join & pull apart after `Summon [C]` to spawn; 1 pinch + 2 fingers up to spin; 1-hand pinch-drag rotates | Mouse drag rotates; Wheel / `+` `-` resize; `Space` freeze; `C` hide for summon; `R` reset |
| **2. Air Drawing (`2`)** | Index finger extended draws; Closed fist stops; Pinch HUD buttons & swatches | Mouse drag draws/erases; `1`–`8` colors; `E` eraser; `+`/`-` size; `[`/`]` glow; `U` undo; `C` clear; `S` save PNG |
| **3. Selfie Puzzle (`3`)** | Pinch-drag capture region, pinch inside to snap; Pinch-drag tiles to swap | Mouse drag crop & tile swap; `F` quick selfie; `P` preview; `R` restart; `N` new selfie |
| **4. X-Ray Mirror (`4`)** | 1-face 478 landmarks (`jawOpen` + 13-landmark head pose pinning) + shared 2-hand 3D bone rig + fingertip X-ray lens | 100% native Python (`OpenCV` + `NumPy` + `MediaPipe`) inside the main Studio window. Toggle Skull, Brain, Muscles, Eyes, Head Outline, Hand Bones, Labels (`L`), X-Ray vs Solid shaders (`X`), Reveal modes (`Whole`/`Left`/`Right`/`Top`/`Bottom`/`Lens`), Fit sliders, Demo (`D`), Pause (`Space`), HUD (`U`), and Menu (`M`/`Esc`) |

Global shortcuts: `K` Calibrate · `S` Camera Settings · `A` AR Hand HUD · `V` Fingertip FX · `H` Help · `M` / `Esc` Main Menu · `Q` Quit.

---

## Offline Execution (100% Local)

Everything required by all four modes — `assets/earth.jpg`, `assets/face_landmarker.task`, `assets/hand_landmarker.task`, and `assets/xray_meshes.npz` (BodyParts3D meshes) — is bundled locally inside `combined_camera_studio/`. After installing `requirements.txt` (`opencv-python`, `mediapipe`, `numpy`), no internet connection, browser, or WebView runtime is required at runtime.

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```

*(Note: Live physical Windows Built-in webcam capture and DroidCam USB / Wi-Fi smartphone streaming have not yet been verified on physical Windows hardware; automated verification (`12/12` tests) runs headless on Linux using synthetic 1280×720 video, mocked camera probes, MediaPipe synthetic-face/hand checks, and pixel-output render tests.)*

---

## Attribution & License

See [`LICENSE`](./LICENSE) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for MIT License and Dataset attribution covering `chrisoh-zip/3d-globe`, `Gesture-Canvas`, `selfie-puzzle-game`, `Hashem-Al-Ghaili/xray-mirror` (**MIT**), **BodyParts3D** (`© The Database Center for Life Science`, **CC Attribution-Share Alike 2.1 Japan**), `Hand-AR`, and `Hand-Tracking-AR-UI`.
