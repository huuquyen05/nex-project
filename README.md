# Pose Tracker

A browser-only webcam app that tracks a full-body pose with MediaPipe, shows a 33-point skeleton with 13 live engineered features, and triggers the Blue Silver Chaotic Afterglow effect when the target pose is held.

## Run

You need a webcam and Node.js. Camera access requires `localhost` or HTTPS.

```bash
cd web
npm install
npm run setup:assets
npm run dev
```

`setup:assets` copies the MediaPipe WASM files and downloads the **Pose Landmarker Full** model (~9 MB).

Open <http://127.0.0.1:5173> and click **Start camera**.

## Current behaviour

- Mirrored webcam preview with a toggleable skeleton overlay.
- 13 scale-normalised 2D features shown live.
- Feature guide tab with one geometry diagram, target window, and example frame per feature.
- Each feature is marked green when it falls inside its target window.
- `POSE MATCH` is shown when the full body is visible and all 13 features are in range.
- Target windows are calibrated on the stable part of the reference clip.
- Pose tracking uses the **Pose Landmarker Full** model for better landmark and mask accuracy.
- Automatic **Blue Silver Chaotic Afterglow** effect after a full match is held for 450ms.
- Manual **Test FX** button in the header for previewing the effect.
- **Pose on/off** toggle for the skeleton overlay, including the frozen effect frame.
- The effect runs for 3.6s, followed by a 1.2s cooldown. Pose inference pauses while the effect renders.
- Processing is local to the browser; camera frames are never uploaded.

### Effect layers

- Blue wash over the frozen scene
- White floor sigil with two rotating passes, drawn once before the cutouts
- Opaque red cutout afterimages of the actual person
- Expanding floor shockwaves and vertical light streaks
- Spark and diamond particles
- Japanese title treatment, impact flash, and screen shake
- Optional skeleton overlay for tracking inspection

The effect freezes the trigger frame so the mask, afterimages, and sigil stay aligned. A background plate has the human removed first; the complete sigil is then drawn on that plate. The red afterimages and natural-color human cutout are composited over it with `source-over`, so they overwrite the circle instead of blending through it. The mask comes from the existing Pose Landmarker Full model, so no extra segmentation model is loaded.

Relevant code:

- [`web/src/config/features.ts`](web/src/config/features.ts) — feature keys, labels, target windows, match thresholds
- [`web/src/features.ts`](web/src/features.ts) — feature extraction, matching, formatting
- [`web/src/pose/landmarks.ts`](web/src/pose/landmarks.ts) — named pose landmark indices and side maps
- [`web/src/lib/geometry.ts`](web/src/lib/geometry.ts) — shared 2D geometry helpers
- [`web/src/feature-panel.ts`](web/src/feature-panel.ts) — live readout UI
- [`web/src/feature-guide.ts`](web/src/feature-guide.ts) — feature guide tab and diagrams
- [`web/src/main.ts`](web/src/main.ts) — camera, pose loop, skeleton overlay, trigger
- [`web/src/effect/effect-controller.ts`](web/src/effect/effect-controller.ts) — effect lifecycle: trigger gating, timeline, cooldown
- [`web/src/effect/scene.ts`](web/src/effect/scene.ts) — pose anchors and the seeded beams, glitch bars, and particles for one trigger
- [`web/src/effect/layers.ts`](web/src/effect/layers.ts) — the composited draw layers, in order, with their fade windows
- [`web/src/effect/cutout.ts`](web/src/effect/cutout.ts) — mask cutout, red silhouettes, erased background plate
- [`web/src/effect/sigil.ts`](web/src/effect/sigil.ts) — procedural white sigil texture
- [`web/src/effect/utils.ts`](web/src/effect/utils.ts) — easing, fade envelope, and seeded PRNG helpers

## Application flow

![Pose Tracker application flow](docs/application-flow.png)

The app loads only the **Pose Landmarker Full** model (`/models/pose_landmarker_full.task`). Lite and Heavy are research comparison variants and are not used by the web app. Pose inference pauses while the 3.6s effect is active.

The flow source is [`docs/application-flow.dot`](docs/application-flow.dot); there is also an [SVG version](docs/application-flow.svg).

## Research

Run these commands from the repository root. Python dependencies are managed by `uv`; run `uv sync` once. The scripts default to the reference clip `97bd9605992369326a8d9adf1513092d.mov` at the repository root and accept `--video <path>` to override it. The clip is not committed. The single-model scripts use the Full model downloaded by `npm run setup:assets`.

### Feature validation on the reference clip

The features were measured with the same **Pose Landmarker Full** model used by the app:

```bash
uv run python research/test_features.py
```

The script samples the reference clip at 10fps and writes:

- `research/video_features.csv` — per-sample feature values (ignored by git)
- `research/video_features.json` — target-window summary
- `research/target_landmarks.json` — raw landmark fixture for the TypeScript test
- `research/annotated_target.jpg` — annotated still (ignored by git)

The stable held-pose section is **4.4–6.4s**.

Results against the current windows:

- Stable pose window: **20/20 frames matched**
- Standing approach, 2.5–3.2s: **0/7 frames matched**
- Leaving the pose, 6.5–8.0s: **1/15 frames matched**
- All 33 landmarks were detected across the stable section, including the section with the baked-in effect.

The initial feature assumptions were corrected by this test:

| Initial assumption | Measured target |
|---|---|
| Raised wrist clearly above shoulder | **Wrist around shoulder height** (−0.04 to 0.00 TU); palm/fingers extend above |
| Low hand near hip level | **Low wrist above the hip** by 0.39–0.47 torso units |
| Hips at/below knees | Hips slightly **above** knees in this camera view: hip depth −0.14 to −0.09 |
| Shoulder tilt measured directly | Negative x-direction flipped the angle; normalized to an acute **5–9°** value |

Target windows in [`web/src/config/features.ts`](web/src/config/features.ts) are wider than the single-clip measurements to allow for body and camera variation.

`research/target_landmarks.json` is copied to `web/tests/fixtures/target_landmarks.json`. It is a real Full-model frame extracted by the Python pipeline; the TypeScript extractor is tested against the Python values on that fixture.

### Annotated video

Build an annotated MP4 and keyframe showing the skeleton, all 13 feature values, target windows, pass/fail markers, and the stable target section. The script uses the app's Full model by default:

```bash
uv run python research/visualize_features.py
```

Outputs:

- `research/feature_validation.mp4` — 1920×1080, 24fps, 2.5–7.2s section
- `research/feature_validation_keyframe.jpg` — still at 5.22s

Both are generated artifacts and are ignored by git.

### Tracking-model comparison

The same clip and feature extractor are run through three MediaPipe Pose Landmarker variants: **Lite**, **Full**, and **Heavy**. This is the only research script that intentionally runs all three; the app uses Full.

Full is installed by `npm run setup:assets`. For the comparison, also fetch the Lite and Heavy task files into `web/public/models/`:

```bash
curl -L -o web/public/models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
curl -L -o web/public/models/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
```

Then run:

```bash
uv run python research/compare_models.py
```

Outputs:

- `research/model_comparison.mp4` — three-column skeleton + feature comparison
- `research/model_comparison_keyframe.jpg` — still at 5.22s
- `research/model_comparison.json` — aggregate rates, inference times, and landmark disagreement

The MP4 and keyframe are generated artifacts and are ignored by git. The model timings are native Python CPU timings, not browser WebAssembly timings. Heavy is used as a visual reference for disagreement, not as ground truth.

### Segmentation study

Compare three human-mask approaches on every source frame. The Pose baseline uses the same **Full** model as the app:

```bash
uv run python research/segmentation_compare.py
```

The run produces:

- `research/segmentation/segmentation_comparison.mp4` — 1920×1080, 49.077 fps, 492 frames
- `research/segmentation/segmentation_keyframe.jpg`
- `research/segmentation/segmentation_latency_chart.png`
- `research/segmentation/segmentation_latencies.csv` — one latency row per frame
- `research/segmentation/segmentation_summary.json`

Models compared:

1. Pose Landmarker Full optional segmentation mask
2. MediaPipe Image Segmenter with the selfie model
3. Robust Video Matting MobileNetV3 via ONNX Runtime

All timings are native Python CPU timings and exclude video decoding/compositing. See the summary JSON for mask resolution details and caveats. The comparison video, keyframe stills, and latency chart are generated artifacts and ignored by git.

## Tests

```bash
cd web
npm test
npm run build
```

The effect pipeline has a recorded-frame test. [`web/tests/effect.test.ts`](web/tests/effect.test.ts) replays a synthetic trigger and compares the exact canvas call sequence against [`web/tests/fixtures/effect-golden.json`](web/tests/fixtures/effect-golden.json), so structural refactors cannot silently change what is drawn. To re-record after an intentional visual change, set `RECORD` to `true` in that file, run `npx vitest run tests/effect.test.ts`, copy the logged `GOLDEN` line into the fixture, and set `RECORD` back to `false`.

## Documentation images

The diagrams in `docs/` are generated, not hand-drawn. Run these from the repository root; each writes its image deterministically.

| Image | Generator | Needs |
|---|---|---|
| [`docs/effect-layers.png`](docs/effect-layers.png) | [`research/annotate_effect.py`](research/annotate_effect.py) | `research/effect_keyframe.jpg` |
| [`docs/effect-cutout.png`](docs/effect-cutout.png) | [`research/cutout_demo.py`](research/cutout_demo.py) | the reference clip and the Full model |
| [`docs/effect-draw-steps.png`](docs/effect-draw-steps.png) | [`research/visualize_effect_layers.py`](research/visualize_effect_layers.py) | the reference clip and the Full model |
| [`docs/pose-model-comparison.png`](docs/pose-model-comparison.png) | [`research/visualize_model_comparison.py`](research/visualize_model_comparison.py) | `research/model_comparison.json` and the three task files |
| [`docs/application-flow.png`](docs/application-flow.png) | `dot -Tpng docs/application-flow.dot` | Graphviz |

```bash
uv run python research/annotate_effect.py
uv run python research/cutout_demo.py
uv run python research/visualize_effect_layers.py
uv run python research/visualize_model_comparison.py
```

The three effect figures replay the canvas pipeline in Python rather than in a browser, so gradient interpolation and blur are approximations; the structure, ordering, and timing match [`web/src/effect/layers.ts`](web/src/effect/layers.ts).

## Notes and limitations

- MediaPipe runs with the CPU delegate. Browser-side inference and effect FPS have not been benchmarked across devices.
- The heuristic requires all 13 features to be in range for 450ms. It has no temporal smoothing or hysteresis beyond that hold.
- The target windows come from one person and one camera setup. They need data from more sessions before this is a reliable pose detector.
- 2D angles are perspective-sensitive. A near-frontal, full-body camera view is required.
- One person is tracked at a time.
- The effect freezes the camera frame for its 3.6s duration. Cutout quality follows the segmentation mask, so soft edges can leave a small plate fringe.
- No audio is implemented.

The web app runs entirely in the browser. No camera frames are uploaded.
