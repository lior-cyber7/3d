import { useState } from 'react';
import { Check, Copy, Download, Terminal } from 'lucide-react';

interface ModeSpec {
  id: 'globe' | 'drawing' | 'puzzle' | 'xray';
  index: string;
  title: string;
  origin: string;
  summary: string;
  gestures: string[];
  fallback: string[];
}

const MODES: ModeSpec[] = [
  {
    id: 'globe',
    index: '01',
    title: '3D Globe',
    origin: 'chrisoh-zip/3d-globe',
    summary:
      'Interactive textured 3D Earth rendered live over your camera feed with rim lighting, two-hand pinch move/resize/summon, two-finger swipe momentum spin, and one-hand or mouse drag.',
    gestures: [
      'Two hands pinched: move Earth center and resize diameter dynamically',
      'Summon [C] then join both pinches together & pull apart to spawn Earth',
      'One hand pinched + other hand two fingers up (swipe left): spin with friction coasting (or 1-hand pinch-drag)',
    ],
    fallback: [
      'Mouse drag to rotate yaw/pitch, mouse wheel or + / - to resize',
      'Space (or Open Palm) freezes spin, C enters Summon view, R resets centered',
      'M or Esc (or Menu button) to return to the Main Menu',
    ],
  },
  {
    id: 'drawing',
    index: '02',
    title: 'Air Drawing',
    origin: 'RutujaKhule/Gesture-Canvas',
    summary:
      'Persistent neon canvas rendered over the live camera feed with exponential stroke smoothing, bloom glow, anti-gravity sparks, and ambient particles.',
    gestures: [
      'Index finger extended up: draw glowing neon strokes',
      'Closed fist or relaxed hand: pause drawing without leaving trails',
      'Pinch on HUD buttons/swatches: pick colors, toggle Eraser, adjust Brush/Glow, Undo, Clear, Save PNG',
    ],
    fallback: [
      'Mouse drag draws or erases directly on the canvas',
      '1-8 selects neon palette colors, E toggles Eraser, + / - brush, [ / ] glow',
      'U undo, C clear, S save PNG to screenshots/, H help overlay, M or Esc Menu',
    ],
  },
  {
    id: 'puzzle',
    index: '03',
    title: 'Selfie Puzzle',
    origin: 'krishaagor-source/selfie-puzzle-game',
    summary:
      'Capture a live webcam region into a 3x3 shuffled puzzle inside the same window, featuring a live webcam PIP, timer, move counter, preview, and confetti victory.',
    gestures: [
      'Capture phase: pinch-and-drag to draw a box, release to lock, pinch inside to capture',
      'Play phase: pinch-and-hold a tile to lift it, move over target tile, release to swap',
      'Pinch Preview, Restart, New Selfie, or Menu buttons in the side panel',
    ],
    fallback: [
      'Mouse drag to select region (or press F / Quick Selfie for instant center crop)',
      'Mouse drag-and-drop to swap puzzle tiles',
      'P preview, R restart, N new selfie, M or Esc Menu',
    ],
  },
  {
    id: 'xray',
    index: '04',
    title: 'X-Ray Mirror',
    origin: 'Hashem-Al-Ghaili/xray-mirror (MIT) & BodyParts3D (CC BY-SA 2.1 JP)',
    summary:
      '100% native Python (OpenCV + NumPy + MediaPipe) 3D skull, jaw, brain, muscles, eyes, and articulated 2-hand bone rig rendered inside the main Studio window with zero browser, WebView2, or local server dependencies.',
    gestures: [
      'Face Landmarker (478 points + jawOpen blendshape): tracks head turn, nod, tilt & articulated mandible hinge live',
      'Shared Two-Hand Tracker: renders batched 3D palm & finger bones with hand dark-veil masking',
      'Fingertip X-Ray Lens mode: circular live lens reveal tracks your index fingertip (or mouse cursor)',
    ],
    fallback: [
      'Toggle Skull/Brain/Muscles/Eyes/Outline/Hands layers, Callout Labels (L), X-Ray Fresnel vs Solid look (X), Reveal cuts (T/B), Demo (D) & Fit sliders',
      'Runs completely offline using bundled assets/xray_meshes.npz + MediaPipe .task models',
      'Pinch HUD toggles, toggle panel with U/Tab, Pause with Space/Open Palm, or press M / Esc for Menu',
    ],
  },
];

const POWERSHELL_COMMANDS = `Expand-Archive -Path .\\combined_camera_studio.zip -DestinationPath .\\
cd .\\combined_camera_studio
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python main.py`;

const LINE_COUNTS = [
  { project: 'Originals combined total (before integration)', physical: '3,248', code: '2,450' },
  { project: 'combined_camera_studio v4 (3 modes: Globe, Drawing, Puzzle)', physical: '1,740', code: '1,490' },
  { project: 'combined_camera_studio v6 (Native Python X-Ray Mirror, prod)', physical: '2,586', code: '2,271' },
  { project: 'combined_camera_studio + YOLOv8n (CUDA FP16 pass, prod)', physical: '3,354', code: '2,974' },
  { project: 'combined_camera_studio + YOLOv8m (RTX 4050 FP16 + IoU NMS, prod)', physical: '3,564', code: '3,173', strong: true },
  { project: 'Automated tests (tests/test_studio.py, excluded from prod)', physical: '987', code: '844' },
];

const BENCHMARKS = [
  { screen: '3D_GLOBE (2-hand mode)', before: '21.33 FPS (46.88 ms)', after: '38.15 FPS (26.21 ms)', note: '+79% via patch cache & uint16 blend' },
  { screen: 'AIR_DRAWING (Ink + Glow)', before: '36.41 FPS (27.46 ms)', after: '41.86 FPS (23.89 ms)', note: '+15% via dirty glow cache & in-place sparks' },
  { screen: 'SELFIE_PUZZLE (Play Board)', before: '26.48 FPS (37.77 ms)', after: '35.61 FPS (28.08 ms)', note: '+34% via cached play background' },
  { screen: 'XRAY_MIRROR (Demo Rig)', before: '15.06 FPS (66.38 ms)', after: '18.55 FPS (53.90 ms)', note: '+23% via tight ROI veil & 4-bin LUT' },
  { screen: 'YOLO Weights CPU @640p', before: 'YOLOv8n: 66.3 ms', after: 'YOLOv8m: 449.9 ms CPU', note: 'RTX 4050 Laptop targets CUDA FP16 in real time' },
];

export default function App() {
  const [selectedMode, setSelectedMode] = useState<ModeSpec['id']>('globe');
  const [copied, setCopied] = useState(false);

  const activeMode = MODES.find((m) => m.id === selectedMode) ?? MODES[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(POWERSHELL_COMMANDS);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-8 px-6 py-4">
          <a href="#top" className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0">
            Combined Camera Studio
          </a>
          <nav aria-label="Primary" className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a href="#modes" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Modes
            </a>
            <a href="#setup" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Windows Setup
            </a>
            <a href="#camera" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Webcam &amp; DroidCam
            </a>
            <a href="#verification" className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0">
              Verification
            </a>
          </nav>
          <a
            href="/combined_camera_studio.zip"
            download="combined_camera_studio.zip"
            className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="h-4 w-4" aria-hidden="true" />
            <span>Download ZIP</span>
          </a>
        </div>
      </header>

      <main id="top" className="mx-auto max-w-6xl px-6 py-14 space-y-16">
        <section className="grid grid-cols-1 gap-10 lg:grid-cols-12 items-start">
          <div className="lg:col-span-7 space-y-6">
            <div className="flex flex-wrap items-center gap-2 text-sm text-slate-500">
              <span>Windows Desktop Python Application</span>
              <span aria-hidden="true">·</span>
              <span>Single OpenCV Window</span>
              <span aria-hidden="true">·</span>
              <span>MIT Licensed</span>
            </div>
            <h1 className="text-4xl font-bold tracking-tight text-slate-900 sm:text-5xl text-balance">
              Four gesture &amp; face-tracked camera apps in one studio.
            </h1>
            <p className="max-w-2xl text-base leading-relaxed text-slate-600">
              Combined Camera Studio unifies 3D Globe, Air Drawing, Selfie Puzzle, and X-Ray Mirror into one shared
              camera stream without opening duplicate webcam locks. Choose any mode from the gesture-controlled menu or
              with keyboard and mouse fallbacks.
            </p>
            <div className="flex flex-wrap items-center gap-4 pt-2">
              <a
                href="/combined_camera_studio.zip"
                download="combined_camera_studio.zip"
                className="inline-flex items-center gap-2.5 rounded-lg bg-blue-700 px-5 py-3 text-sm font-semibold text-white hover:bg-blue-800 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="h-4 w-4" aria-hidden="true" />
                <span>Download combined_camera_studio.zip (10.0 MB)</span>
              </a>
              <a
                href="#setup"
                className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-3 text-sm font-semibold text-slate-800 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
              >
                <Terminal className="h-4 w-4 text-slate-600" aria-hidden="true" />
                <span>PowerShell Commands</span>
              </a>
            </div>
            <p className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-4 py-3">
              Verification notice: Automated unit tests, camera source detection/switching tests, and native Python
              Mode 4 synthetic-face/hand render checks passed on Linux, while live physical Windows webcam capture and
              DroidCam USB/Wi-Fi smartphone streaming have not yet been verified on physical Windows hardware.
            </p>
          </div>

          <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-6 space-y-5">
            <h2 className="text-base font-semibold text-slate-900">Package Contents</h2>
            <dl className="divide-y divide-slate-200 text-sm">
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Entry Point</dt>
                <dd className="font-mono text-slate-900">main.py</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Shared Vision &amp; UI</dt>
                <dd className="font-mono text-slate-900">vision.py, ui_helpers.py</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">YOLOv8m Object Overlay</dt>
                <dd className="font-mono text-slate-900">object_detector.py ([O] [I] [,] [.])</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">4 Native Studio Modes</dt>
                <dd className="font-mono text-slate-900">modes/*.py (Single Window)</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Offline Bundled Assets</dt>
                <dd className="font-mono text-slate-900">xray_meshes.npz, hand + face .task</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Calibration, AR HUD &amp; FX</dt>
                <dd className="font-mono text-slate-900">calibration.json / [K] [A] [V]</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Python Runtime Dependencies</dt>
                <dd className="font-mono text-slate-900">opencv, mediapipe, numpy, ultralytics</dd>
              </div>
              <div className="flex justify-between py-2.5">
                <dt className="text-slate-500">Licenses &amp; Notices</dt>
                <dd className="font-mono text-slate-900">LICENSE, THIRD_PARTY_NOTICES.md</dd>
              </div>
            </dl>
          </div>
        </section>

        <section id="modes" className="border-t border-slate-200 pt-12 space-y-6">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <h2 className="text-2xl font-bold tracking-tight text-slate-900">Interactive Modes &amp; Controls</h2>
              <p className="mt-1 text-sm text-slate-600">
                Select a mode below to inspect its gesture controls and keyboard/mouse fallbacks.
              </p>
            </div>
            <div role="tablist" aria-label="Application modes" className="inline-flex rounded-lg bg-slate-200/70 p-1">
              {MODES.map((m) => {
                const active = m.id === selectedMode;
                return (
                  <button
                    key={m.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setSelectedMode(m.id)}
                    className={`rounded-md px-3.5 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                      active ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {m.index}. {m.title}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-8 space-y-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 pb-4">
              <h3 className="text-xl font-bold text-slate-900">
                {activeMode.index}. {activeMode.title}
              </h3>
              <span className="text-xs font-mono text-slate-500">Adapted from {activeMode.origin}</span>
            </div>
            <p className="text-sm leading-relaxed text-slate-600">{activeMode.summary}</p>
            <div className="grid grid-cols-1 gap-8 md:grid-cols-2">
              <div className="space-y-3">
                <h4 className="text-sm font-semibold text-slate-900">Hand Gesture Controls</h4>
                <ul className="space-y-2 text-sm text-slate-600 list-disc pl-5">
                  {activeMode.gestures.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
              <div className="space-y-3">
                <h4 className="text-sm font-semibold text-slate-900">Mouse &amp; Keyboard Fallback</h4>
                <ul className="space-y-2 text-sm text-slate-600 list-disc pl-5">
                  {activeMode.fallback.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </section>

        <section id="setup" className="grid grid-cols-1 gap-10 border-t border-slate-200 pt-12 lg:grid-cols-12">
          <div className="lg:col-span-7 space-y-4">
            <div className="flex items-center justify-between gap-4">
              <h2 className="text-2xl font-bold tracking-tight text-slate-900">Windows PowerShell Setup &amp; Run</h2>
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" aria-hidden="true" /> : <Copy className="h-3.5 w-3.5" aria-hidden="true" />}
                <span>{copied ? 'Copied' : 'Copy Commands'}</span>
              </button>
            </div>
            <p className="text-sm text-slate-600">
              After downloading <code className="text-slate-900">combined_camera_studio.zip</code>, run these commands in
              Windows PowerShell (Python 3.11 or 3.10 recommended):
            </p>
            <pre className="overflow-x-auto rounded-xl border border-slate-200 bg-slate-900 p-5 text-xs leading-6 text-slate-100">
              <code>{POWERSHELL_COMMANDS}</code>
            </pre>
          </div>

          <div id="camera" className="lg:col-span-5 space-y-4">
            <h2 className="text-2xl font-bold tracking-tight text-slate-900">Camera Options (Webcam &amp; DroidCam)</h2>
            <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-4 text-sm text-slate-600">
              <p>
                Open <strong className="font-semibold text-slate-900">Settings (S)</strong> from the Main Menu or pass{' '}
                <code className="text-slate-900">--camera</code> on startup. Your selected camera stays active across all
                four modes and is saved in <code className="text-slate-900">calibration.json</code>.
              </p>
              <ul className="space-y-2 list-disc pl-5">
                <li>
                  <strong className="font-semibold text-slate-900">Built-in / USB Webcam:</strong> auto-detected local
                  cameras appear as clickable buttons (or click <strong className="text-slate-900">Detect Cameras</strong>{' '}
                  / enter index <code className="text-slate-900">0</code> or <code className="text-slate-900">1</code>).
                </li>
                <li>
                  <strong className="font-semibold text-slate-900">DroidCam (USB):</strong> start DroidCam PC Client
                  over USB, pick <strong className="text-slate-900">DroidCam (USB)</strong>, or click the detected
                  virtual <code className="text-slate-900">DroidCam</code> camera slot.
                </li>
                <li>
                  <strong className="font-semibold text-slate-900">DroidCam (Wi-Fi):</strong> pick{' '}
                  <strong className="text-slate-900">DroidCam (Wi-Fi)</strong>, enter your phone IP (e.g.,{' '}
                  <code className="text-slate-900">192.168.x.x:4747</code>), and press{' '}
                  <strong className="text-slate-900">Connect / Apply</strong> (auto-tries{' '}
                  <code className="text-slate-900">/video</code> and <code className="text-slate-900">/mjpegfeed</code>).
                </li>
              </ul>
              <p className="text-xs text-slate-500">
                No IP address is hardcoded. If a camera fails to open, the window stays open with an error banner so you
                can pick another source in Settings without restarting.
              </p>
            </div>
          </div>
        </section>

        <section id="verification" className="border-t border-slate-200 pt-12 space-y-6">
          <div>
            <h2 className="text-2xl font-bold tracking-tight text-slate-900">Line Counts, Performance &amp; Verification</h2>
            <p className="mt-1 text-sm text-slate-600">
              Measured across production <code className="text-slate-900">.py</code> files excluding{' '}
              <code className="text-slate-900">tests/</code>, assets, and caches. Custom gestures (<strong className="text-slate-800">Open Palm</strong> Pause/Resume,{' '}
              <strong className="text-slate-800">Thumbs-Up</strong> Confirmation,{' '}
              <strong className="text-slate-800">Peace Sign</strong> Menu,{' '}
              <strong className="text-slate-800">Pinch</strong> Select),{' '}
              <strong className="text-slate-800">AR Hand HUD (A)</strong>,{' '}
              <strong className="text-slate-800">Fingertip FX (V)</strong>, and{' '}
              <strong className="text-slate-800">One-Euro Smoothing</strong> can be tuned via{' '}
              <strong className="text-slate-800">Calibrate [K]</strong>.
            </p>
          </div>
          <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-5 py-3 font-semibold">Codebase</th>
                  <th className="px-5 py-3 font-semibold text-right">Physical Lines</th>
                  <th className="px-5 py-3 font-semibold text-right">Non-Empty / Non-Comment</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {LINE_COUNTS.map((row) => (
                  <tr key={row.project} className={row.strong ? 'bg-slate-50 font-semibold text-slate-900' : 'text-slate-700'}>
                    <td className="px-5 py-3">{row.project}</td>
                    <td className="px-5 py-3 text-right font-mono tabular-nums">{row.physical}</td>
                    <td className="px-5 py-3 text-right font-mono tabular-nums">{row.code}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-5 py-3 font-semibold">Benchmark (1280×720 Synthetic AVI, Linux CPU)</th>
                  <th className="px-5 py-3 font-semibold text-right">Before Pass</th>
                  <th className="px-5 py-3 font-semibold text-right">After Pass</th>
                  <th className="px-5 py-3 font-semibold">Optimization Note</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {BENCHMARKS.map((row) => (
                  <tr key={row.screen} className="text-slate-700">
                    <td className="px-5 py-3 font-medium text-slate-900">{row.screen}</td>
                    <td className="px-5 py-3 text-right font-mono tabular-nums">{row.before}</td>
                    <td className="px-5 py-3 text-right font-mono tabular-nums font-semibold text-slate-900">{row.after}</td>
                    <td className="px-5 py-3 text-xs text-slate-500">{row.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-6 py-6 text-xs text-slate-500">
          <span>Combined Camera Studio · MIT License · Attribution preserved in THIRD_PARTY_NOTICES.md</span>
          <span>19/19 automated unit &amp; integration tests passed (Linux CPU + real yolov8m.pt &amp; yolov8n.pt checks)</span>
        </div>
      </footer>
    </div>
  );
}
