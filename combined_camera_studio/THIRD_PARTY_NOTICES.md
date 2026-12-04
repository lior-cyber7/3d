# Third-Party Notices and Attribution

Combined Camera Studio integrates **3D Globe**, **Gesture-Canvas**, **selfie-puzzle-game**, and **X-Ray Mirror**, using `Hand-AR` and `Hand-Tracking-AR-UI` as references (with an archived copy of `3D-Liquid-Cube-Simulation` kept in `backup_originals/`):

---

## 1. 3D Globe (Active Mode 1)
- Source: https://github.com/chrisoh-zip/3d-globe
- Author: chrisoh-zip
- License Notice: No separate LICENSE file is declared in the upstream `chrisoh-zip/3d-globe` repository (integrated directly at user request). Included `assets/earth.jpg` (`earth_atmos_2048.jpg`) originates from Three.js examples (MIT License).

---

## 1b. 3D-Liquid-Cube-Simulation (Replaced in Active App; Retained in `backup_originals/`)
- Source: https://github.com/Subham503/3D-Liquid-Cube-Simulation
- Author: Subham (Subham503)
- License: MIT License
- Original Notice:
  MIT License
  Copyright (c) 2026 Parth Ravi Deshmukh

---

## 2. Gesture-Canvas
- Source: https://github.com/RutujaKhule/Gesture-Canvas
- Author: RutujaKhule / GestureCanvas Contributors
- License: MIT License
- Original Notice:
  MIT License
  Copyright (c) 2026 GestureCanvas Contributors

---

## 3. selfie-puzzle-game
- Source: https://github.com/krishaagor-source/selfie-puzzle-game
- Author: Krisha Gor (krishaagor-source)
- License: MIT License
- Original Notice:
  "This project is licensed under the MIT License." (from README.md)

---

## 4. Hand-AR (Reference Techniques)
- Source: https://github.com/CoshkaX/Hand-AR
- Author: Mehmet Akif Çoşkun (CoshkaX)
- License: MIT License
- Usage: Reference only for One-Euro pointer jitter filtering and threaded latest-frame / MJPG capability probing patterns.
- Original Notice:
  MIT License
  Copyright (c) 2026 Mehmet Akif Çoşkun

---

## 5. Hand-Tracking-AR-UI (Visual HUD Reference)
- Source: https://github.com/tubakhxn/Hand-Tracking-AR-UI
- Author: Tuba Khan (tubakhxn)
- License: MIT License
- Usage: Visual reference only for lightweight radial AR palm reticle & fingertip feedback (`draw_ar_hand_hud`).
- Original Notice:
  MIT License
  Copyright (c) 2025 Tuba Khan

---

## 6. X-Ray Mirror (Active Mode 4)
- Source: https://github.com/Hashem-Al-Ghaili/xray-mirror
- Author: Hashem Al-Ghaili
- License: MIT License
- Original Notice:
  MIT License
  Copyright (c) 2026 Hashem Al-Ghaili

- **Anatomical Dataset Attribution (Preserved)**:
  Anatomy models: BodyParts3D, © The Database Center for Life Science, licensed under **CC Attribution-Share Alike 2.1 Japan** (CC BY-SA 2.1 JP). Models were simplified and re-aligned.

- **Bundled Native Assets**:
  - `assets/xray_meshes.npz` — Pre-packed BodyParts3D anatomical mesh vertices, normals, triangles, and metadata extracted for native Python NumPy/OpenCV 3D rendering (no Three.js or browser runtime required).
  - `assets/face_landmarker.task` & `assets/hand_landmarker.task` — Official MediaPipe Task models (Apache License 2.0) executed natively via Python `mediapipe`.

---

All referenced and integrated MIT-licensed projects retain their full MIT License terms:

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
