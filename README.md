# Pose Tracker

A minimal browser-only webcam app that tracks a full-body pose with MediaPipe and shows the 33-point skeleton plus a live readout of the engineered pose features.

## Run

```bash
cd web
npm install
npm run setup:assets
npm run dev
```

Open <http://127.0.0.1:5173> and click **Start camera**.

## Current behaviour

- Mirrored webcam preview with skeleton overlay.
- 14 scale-normalised 2D features shown live.
- Each feature is marked green when it falls inside its target window.
- `POSE MATCH` is shown when the full body is visible and all 14 features are in range.
- Target windows are initial values calibrated on the stable part of the reference clip.
- Pose tracking uses the larger **Pose Landmarker Full** model for better landmark and mask accuracy.
- Automatic **Blue Silver Chaotic Afterglow** effect after a full match is held for 450ms.
- Manual **Test FX** button in the header for previewing the effect.
- **Pose on/off** toggle for the skeleton overlay, including the frozen effect frame.
- The effect runs for 3.6s, followed by a 1.2s cooldown. Pose inference pauses while the effect renders.

### Effect layers

- Impact flash and screen shake
- Red cutout afterimages of the actual person from the Pose Landmarker segmentation mask
- White floor sigil with two rotating rings, drawn once on a blue-washed background
- Expanding floor shockwaves and vertical light streaks
- Spark and diamond particles
- Japanese title treatment and colour grade

The effect freezes the trigger frame so the masked person cutout, red afterimages, and magic circle stay pixel-aligned. The full sigil is drawn on the blue-washed background first; the afterimages and human are then composited over it, so they occlude the circle. The mask comes from the existing Pose Landmarker, so no extra segmentation model is loaded.

Relevant code:

- [`web/src/features.ts`](web/src/features.ts) — feature definitions, target windows, extraction
- [`web/src/feature-panel.ts`](web/src/feature-panel.ts) — live readout UI
- [`web/src/main.ts`](web/src/main.ts) — camera, pose loop, skeleton overlay, trigger
- [`web/src/effect/`](web/src/effect/) — sigil, afterimages, particles, and effect controller

## Feature validation on the reference clip

The features were measured before being ported to the browser:

```bash
uv run python research/test_features.py
```

The script samples the reference clip, writes `research/video_features.csv`, and produces `research/video_features.json`. The stable held-pose section is **4.4–6.4s**.

Results against the current windows:

- Stable pose window: **20/20 frames matched**
- Standing approach, 2.5–3.2s: **0/7 frames matched**
- Leaving the pose, 6.5–8.0s: **1/15 frames matched**
- All 33 landmarks were detected across the stable section, including the section with the baked-in effect.

The initial feature assumptions were corrected by this test:

| Initial assumption | Measured target |
|---|---|
| Raised elbow 40–145° | **31–52°** (much more bent) |
| Raised wrist clearly above shoulder | **Wrist near shoulder height**; palm/fingers extend above |
| Low hand near hip level | **Low wrist above the hip** by 0.32–0.62 torso units |
| Hips at/below knees | Hips slightly **above** knees in this camera view: hip depth −0.11 to −0.04 |
| Shoulder tilt measured directly | Negative x-direction flipped the angle; normalized to an **acute 0–90°** value |

Target windows in `features.ts` are wider than the single-clip measurements to allow for body and camera variation.

The raw landmark fixture in `web/tests/fixtures/target_landmarks.json` is a real frame extracted by the Python pipeline. The TypeScript extractor is tested against the Python values on that fixture.

## Annotated video

Build an annotated MP4 and keyframe showing the skeleton, all 14 feature values, target windows, pass/fail markers, and the stable target section:

```bash
uv run python research/visualize_features.py
```

Outputs:

- `research/feature_validation.mp4` — 1920×1080, 24fps, 2.5–7.2s section
- `research/feature_validation_keyframe.jpg` — still at 5.22s

Both are generated artifacts and are ignored by git.

## Tracking-model comparison

The same clip and feature extractor are run through three MediaPipe Pose Landmarker variants: **Lite**, **Full**, and **Heavy**.

```bash
uv run python research/compare_models.py
```

Outputs:

- `research/model_comparison.mp4` — three-column skeleton + feature comparison
- `research/model_comparison_keyframe.jpg` — still at 5.22s
- `research/model_comparison.json` — aggregate rates, inference times, and landmark disagreement

The model timings are native Python CPU timings, not browser WebAssembly timings. Heavy is used as a visual reference for disagreement, not as ground truth.

## Segmentation study

Compare three human-mask approaches on every source frame:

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

1. Pose Landmarker optional segmentation mask
2. MediaPipe Image Segmenter with the selfie model
3. Robust Video Matting MobileNetV3 via ONNX Runtime

All timings are native Python CPU timings and exclude video decoding/compositing. See the summary JSON for mask resolution details and caveats.

## Tests

```bash
cd web
npm test
npm run build
```

## Notes and limitations

- MediaPipe runs with the CPU delegate in this draft; GPU acceleration can be added after profiling.
- The heuristic is a simple all-features-in-range check. It does not have temporal smoothing, hysteresis, or a hold timer yet.
- The target windows come from one person and one camera setup. They need data from more sessions before this is a reliable pose detector.
- 2D angles are perspective-sensitive. A near-frontal, full-body camera view is required.
- One person is tracked at a time.

Everything runs in the browser. No camera frames are uploaded.
