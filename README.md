# Akaza Pose Lab

A browser-only tracking lab for the held **Destructive Death: Blue Silver Chaotic Afterglow** stance from the reference clip.

This is **Stage 01**: camera/video tracking, skeleton visualisation, inference telemetry, and an explainable geometric baseline. The full anime effect is intentionally not here yet. A heuristic match only shows a gold tracking lock and a `MATCHED` state so we can evaluate the baseline first.

## What works

- Webcam input via `getUserMedia`
- Optional test-video input (use the reference `.mov` in the repository root)
- MediaPipe Pose Landmarker, 33 landmarks, GPU with CPU fallback
- Mirrored, aspect-correct skeleton overlay with optional landmark labels and joint angles
- Live heuristic pose score with per-rule pass/fail feedback
- Hold timer and cooldown-free baseline lock
- Live telemetry:
  - render FPS
  - inference FPS
  - latest / average / p95 inference latency
  - average landmark visibility
  - pose rate and full-body rate
- Session logging in memory, with CSV frame logs and a JSON summary
- Everything runs locally; no frames or logs leave the browser

## Quick start

Requirements: Node.js `>= 20`, npm, a modern browser, and a camera for live testing. The Python part of the repository is managed with `uv`, but the browser app does not use Python at runtime.

```bash
cd web
npm install
npm run setup:assets   # copies wasm, downloads the 5.5 MB pose model
npm run dev
```

Open <http://127.0.0.1:5173>. Camera access is only available on `localhost` or HTTPS.

### Test without a camera

Click **Test video** and select [`97bd9605992369326a8d9adf1513092d.mov`](97bd9605992369326a8d9adf1513092d.mov). The first few seconds contain the clean pose; the later section also tests tracking through the baked-in effect. Video mode loops by default.

## How the baseline works

The first baseline is deliberate feature engineering, not a trained model.

1. MediaPipe returns 33 normalised body landmarks.
2. Visible critical joints are converted to aspect-correct pixel coordinates.
3. The pose is described by torso-relative ratios and angles:
   - torso lean
   - frontality
   - knee and hip bend
   - ankle stance width relative to shoulders
   - raised-wrist height relative to the torso
   - raised-elbow angle
   - low-wrist height near the waist
   - knee separation
4. Each rule gets a continuous 0–1 score.
5. A weighted sum produces the 0–100 heuristic score.
6. A match requires a full-body track and the score to stay above `70` for `450 ms`.

The score does **not** trigger the final special effect yet. The gold border and `MATCHED` label are the Stage 01 output.

### Adjusting the baseline

Thresholds and rule targets live in:

- [`web/src/core/pose-heuristics.ts`](web/src/core/pose-heuristics.ts)
- [`web/src/core/geometry.ts`](web/src/core/geometry.ts)

The rule definitions are plain data, so tuning does not require changing the UI.

## Telemetry and logs

The sidebar reports live tracker state. The **Session log** panel exposes:

- **Export CSV** — one row per inference with latency, FPS, visibility, score, hold time, match state, raised side, and rule flags.
- **Summary JSON** — session metadata, aggregate stats, runtime information, and browser details.
- **Reset** — clears the current log and rolling stats without restarting the source.

The CSV is the intended input for later offline evaluation of thresholds, feature importance, and the kNN baseline.

## Project layout

```text
.
├── pyproject.toml              # uv project metadata (Python research tooling)
├── web/
│   ├── index.html              # dashboard markup
│   ├── scripts/setup-assets.mjs
│   ├── src/
│   │   ├── core/
│   │   │   ├── geometry.ts     # angles, distances, landmark helpers
│   │   │   ├── media-source.ts # camera / video lifecycle
│   │   │   ├── pose-engine.ts  # MediaPipe wrapper
│   │   │   ├── pose-heuristics.ts
│   │   │   ├── rolling-stats.ts
│   │   │   ├── session-log.ts
│   │   │   └── types.ts
│   │   ├── ui/
│   │   │   ├── dashboard.ts
│   │   │   ├── latency-chart.ts
│   │   │   └── overlay-renderer.ts
│   │   ├── main.ts
│   │   └── styles.css
│   └── tests/
└── 97bd...mov                 # local reference clip (ignored by git)
```

## Model assets

`web/public/models/*.task` and `web/public/wasm/*` are generated and ignored by git. Run `npm run setup:assets` after `npm install`, or whenever the MediaPipe dependency changes.

The model is downloaded from Google's MediaPipe model bucket; the wasm runtime is copied from the installed `@mediapipe/tasks-vision` package.

## Commands

```bash
cd web
npm run dev        # Vite dev server
npm run build      # type-check and production build
npm test           # heuristic unit tests
npm run preview    # preview the production build
```

## Known limitations / next steps

- Baseline is geometric and sensitive to camera angle, clothing, and occlusion.
- One person only; background people are ignored after MediaPipe selects one pose.
- It recognises a held pose, not the full dynamic attack sequence.
- No audio, no effect renderer, and no learned classifier yet.
- Next: run multiple sessions, export CSVs, tune the rules, then collect feature clips and replace the heuristic with kNN.
- After the baseline is trusted: add the Blue Silver Chaotic Afterglow effect layer.

## Privacy

Frames are processed in-browser by WebAssembly/WebGL. No server is involved and no camera data is uploaded. The only network request is the one-time model download performed by `setup:assets`.
