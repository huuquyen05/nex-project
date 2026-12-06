"""Render a three-model tracking comparison for the reference clip.

Models: MediaPipe Pose Landmarker Lite, Full, and Heavy.
All models see the same frames and use the same feature extraction. Heavy is
used as the visual reference for landmark disagreement, not as ground truth.

Run:
    uv run python research/compare_models.py
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw
from mediapipe.tasks.python import vision

from test_features import CONNECTIONS, measure, visibility
from visualize_features import COLORS, SPECS, fmt_target, fmt_value, font, in_range

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = ROOT / "97bd9605992369326a8d9adf1513092d.mov"

WIDTH, HEIGHT = 1920, 1080
HEADER_H = 64
COL_W = 640
VIDEO_H = 360
INFO_Y = HEADER_H + VIDEO_H
ROW_TOP = 520
ROW_H = 34
CRITICAL = tuple(range(11, 29))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    task_file: Path
    color: tuple[int, int, int]


@dataclass
class ModelState:
    spec: ModelSpec
    latencies: list[float] = field(default_factory=list)
    poses: int = 0
    full_bodies: int = 0
    matches: int = 0
    target_full_bodies: int = 0
    target_matches: int = 0
    target_frames: int = 0
    disagreements: list[float] = field(default_factory=list)
    target_disagreements: list[float] = field(default_factory=list)


MODELS = [
    ModelSpec(
        "lite",
        "LITE",
        ROOT / "web" / "public" / "models" / "pose_landmarker_lite.task",
        (105, 231, 246),
    ),
    ModelSpec(
        "full",
        "FULL",
        ROOT / "web" / "public" / "models" / "pose_landmarker_full.task",
        (255, 211, 107),
    ),
    ModelSpec(
        "heavy",
        "HEAVY",
        ROOT / "web" / "public" / "models" / "pose_landmarker_heavy.task",
        (184, 156, 255),
    ),
]

FONTS = {
    "title": font("DejaVuSans-Bold.ttf", 20),
    "subtitle": font("DejaVuSans.ttf", 9),
    "time": font("DejaVuSansMono.ttf", 16),
    "model": font("DejaVuSans-Bold.ttf", 20),
    "status": font("DejaVuSans-Bold.ttf", 13),
    "label": font("DejaVuSans.ttf", 12),
    "target": font("DejaVuSans.ttf", 9),
    "value": font("DejaVuSansMono.ttf", 13),
    "tiny": font("DejaVuSans.ttf", 9),
    "tiny_mono": font("DejaVuSansMono.ttf", 9),
    "column": font("DejaVuSans-Bold.ttf", 18),
}


def fit_column(frame: np.ndarray, width: int, height: int):
    source_h, source_w = frame.shape[:2]
    scale = max(width / source_w, height / source_h)
    resized_w = int(round(source_w * scale))
    resized_h = int(round(source_h * scale))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    x0 = (resized_w - width) // 2
    y0 = (resized_h - height) // 2
    crop = resized[y0 : y0 + height, x0 : x0 + width]
    return crop, scale, x0, y0


def draw_skeleton(
    draw: ImageDraw.ImageDraw,
    landmarks,
    source_width: int,
    source_height: int,
    scale: float,
    x0: int,
    y0: int,
    color: tuple[int, int, int],
) -> None:
    points = [
        (
            (lm.x * source_width) * scale - x0,
            (lm.y * source_height) * scale - y0,
        )
        for lm in landmarks
    ]
    for a, b in CONNECTIONS:
        if visibility(landmarks[a]) < 0.3 or visibility(landmarks[b]) < 0.3:
            continue
        draw.line([points[a], points[b]], fill=(1, 6, 10), width=6)
        draw.line([points[a], points[b]], fill=color, width=2)
    for index, landmark in enumerate(landmarks):
        if index < 11 or visibility(landmark) < 0.3:
            continue
        x, y = points[index]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(1, 6, 10))
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(240, 250, 253))


def torso_length(landmarks, source_width: int, source_height: int) -> float:
    shoulder_mid = np.array(
        [
            (landmarks[11].x + landmarks[12].x) / 2 * source_width,
            (landmarks[11].y + landmarks[12].y) / 2 * source_height,
        ]
    )
    hip_mid = np.array(
        [
            (landmarks[23].x + landmarks[24].x) / 2 * source_width,
            (landmarks[23].y + landmarks[24].y) / 2 * source_height,
        ]
    )
    return float(np.linalg.norm(shoulder_mid - hip_mid))


def landmark_disagreement(
    landmarks,
    reference,
    source_width: int,
    source_height: int,
) -> float:
    if landmarks is None or reference is None:
        return math.nan
    scale = torso_length(reference, source_width, source_height)
    if scale <= 1e-6:
        return math.nan
    distances = []
    for index in CRITICAL:
        dx = (landmarks[index].x - reference[index].x) * source_width
        dy = (landmarks[index].y - reference[index].y) * source_height
        distances.append(math.hypot(dx, dy))
    return float(np.mean(distances) / scale)


def feature_count(features: dict[str, object] | None) -> int:
    if features is None:
        return 0
    return sum(
        1
        for key, _label, (lo, hi), _decimals, _unit, _signed in SPECS
        if in_range(float(features.get(key, math.nan)), lo, hi)
    )


def frame_status(features: dict[str, object] | None, count: int) -> tuple[str, tuple[int, int, int]]:
    if features is None:
        return "NO POSE", COLORS["rose"]
    if not bool(features.get("full_body")):
        return "FULL BODY MISSING", COLORS["rose"]
    if count == len(SPECS):
        return "POSE MATCH", COLORS["green"]
    return f"{count} / {len(SPECS)} IN RANGE", COLORS["text"]


def draw_header(draw: ImageDraw.ImageDraw, timestamp: float, target_start: float, target_end: float) -> None:
    draw.rectangle((0, 0, WIDTH, HEADER_H), fill=(4, 9, 15))
    draw.line((0, HEADER_H - 1, WIDTH, HEADER_H - 1), fill=(35, 62, 74), width=1)
    draw.text((24, 13), "POSE LANDMARKER / TRACKING COMPARISON", font=FONTS["title"], fill=COLORS["text"])
    draw.text(
        (24, 39),
        "Same clip · same engineered features · MediaPipe Pose Landmarker Lite / Full / Heavy · CPU inference",
        font=FONTS["subtitle"],
        fill=COLORS["muted"],
    )
    draw.text(
        (WIDTH - 24, 12),
        f"{timestamp:05.2f}s",
        font=FONTS["time"],
        fill=COLORS["cyan"],
        anchor="ra",
    )
    draw.text(
        (WIDTH - 24, 35),
        f"TARGET WINDOW {target_start:.1f}–{target_end:.1f}s",
        font=FONTS["tiny_mono"],
        fill=COLORS["gold"],
        anchor="ra",
    )


def draw_timeline(
    draw: ImageDraw.ImageDraw,
    timestamp: float,
    clip_start: float,
    clip_end: float,
    target_start: float,
    target_end: float,
) -> None:
    draw.rectangle((0, 1024, WIDTH, HEIGHT), fill=(4, 9, 15))
    draw.line((0, 1024, WIDTH, 1024), fill=(35, 62, 74), width=1)
    draw.text(
        (24, 1033),
        f"TEST SECTION {clip_start:.1f}–{clip_end:.1f}s · TARGET {target_start:.1f}–{target_end:.1f}s",
        font=FONTS["tiny"],
        fill=COLORS["muted"],
    )
    x0, x1, y = 24, WIDTH - 24, 1060
    draw.rounded_rectangle((x0, y - 1, x1, y + 1), radius=1, fill=(40, 61, 71))
    span = clip_end - clip_start
    target_a = x0 + (target_start - clip_start) / span * (x1 - x0)
    target_b = x0 + (target_end - clip_start) / span * (x1 - x0)
    draw.rounded_rectangle((target_a, y - 1, target_b, y + 1), radius=1, fill=COLORS["gold"])
    progress = x0 + (min(max(timestamp, clip_start), clip_end) - clip_start) / span * (x1 - x0)
    draw.rounded_rectangle((x0, y, progress, y + 1), radius=1, fill=COLORS["cyan"])
    draw.ellipse((progress - 5, y - 5, progress + 5, y + 5), fill=COLORS["cyan"])


def draw_column(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: int,
    frame: np.ndarray,
    state: ModelState,
    landmarks,
    features: dict[str, object] | None,
    timestamp: float,
    target_start: float,
    target_end: float,
) -> None:
    spec = state.spec
    y = HEADER_H
    background, scale, x0, y0 = fit_column(frame, COL_W, VIDEO_H)
    column = Image.fromarray(cv2.cvtColor(background, cv2.COLOR_BGR2RGB)).convert("RGB")

    if landmarks:
        draw_skeleton(
            ImageDraw.Draw(column),
            landmarks,
            frame.shape[1],
            frame.shape[0],
            scale,
            x0,
            y0,
            spec.color,
        )

    canvas.paste(column, (x, y))
    draw.rectangle((x, y, x + COL_W - 1, y + VIDEO_H), outline=(35, 62, 74), width=1)

    count = feature_count(features)
    status_text, status_color = frame_status(features, count)
    draw.rounded_rectangle((x + 12, y + 12, x + 104, y + 34), radius=4, fill=(3, 8, 13))
    draw.text((x + 20, y + 16), spec.label, font=FONTS["status"], fill=spec.color)
    draw.rounded_rectangle((x + COL_W - 190, y + 12, x + COL_W - 12, y + 34), radius=4, fill=(3, 8, 13))
    draw.text(
        (x + COL_W - 20, y + 16),
        status_text,
        font=FONTS["status"],
        fill=status_color,
        anchor="ra",
    )

    draw.rectangle((x, INFO_Y, x + COL_W - 1, 1024), fill=(5, 11, 18))
    draw.line((x, INFO_Y, x + COL_W, INFO_Y), fill=(35, 62, 74), width=1)

    draw.text((x + 16, INFO_Y + 14), spec.label, font=FONTS["model"], fill=spec.color)
    draw.text(
        (x + COL_W - 16, INFO_Y + 20),
        f"{count} / {len(SPECS)}",
        font=FONTS["status"],
        fill=status_color,
        anchor="ra",
    )

    frames = len(state.latencies)
    pose_rate = state.poses / frames * 100 if frames else 0
    body_rate = state.full_bodies / frames * 100 if frames else 0
    avg_ms = float(np.mean(state.latencies)) if state.latencies else math.nan
    draw.text(
        (x + 16, INFO_Y + 44),
        f"pose {pose_rate:5.1f}% · full body {body_rate:5.1f}% · {avg_ms:5.1f} ms avg",
        font=FONTS["tiny_mono"],
        fill=COLORS["muted"],
    )

    draw.text((x + 16, 500), "FEATURE", font=FONTS["tiny"], fill=COLORS["dim"])
    draw.text((x + 240, 500), "TARGET", font=FONTS["tiny"], fill=COLORS["dim"])
    draw.text((x + COL_W - 54, 500), "LIVE", font=FONTS["tiny"], fill=COLORS["dim"], anchor="ra")
    draw.line((x + 16, 512, x + COL_W - 16, 512), fill=(25, 45, 55), width=1)

    for index, (key, label, (lo, hi), decimals, unit, signed) in enumerate(SPECS):
        row_y = ROW_TOP + index * ROW_H
        value = float(features.get(key, math.nan)) if features else math.nan
        passed = in_range(value, lo, hi)
        draw.text(
            (x + 16, row_y + 3),
            label,
            font=FONTS["label"],
            fill=COLORS["text"] if passed else COLORS["muted"],
        )
        draw.text(
            (x + 240, row_y + 5),
            fmt_target(lo, hi, decimals, unit),
            font=FONTS["target"],
            fill=COLORS["dim"],
        )
        draw.text(
            (x + COL_W - 54, row_y + 3),
            fmt_value(value, decimals, unit, signed),
            font=FONTS["value"],
            fill=COLORS["green"] if passed else COLORS["rose"],
            anchor="ra",
        )
        draw.ellipse(
            (x + COL_W - 28, row_y + 11, x + COL_W - 20, row_y + 19),
            fill=COLORS["green"] if passed else COLORS["rose"],
        )
        draw.line(
            (x + 16, row_y + 29, x + COL_W - 16, row_y + 29),
            fill=(20, 36, 44),
            width=1,
        )


def build_options(task_file: Path) -> vision.PoseLandmarkerOptions:
    return vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(task_file)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--start", type=float, default=2.5)
    parser.add_argument("--end", type=float, default=7.2)
    parser.add_argument("--target-start", type=float, default=4.4)
    parser.add_argument("--target-end", type=float, default=6.4)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--output", type=Path, default=Path("research/model_comparison.mp4"))
    parser.add_argument("--still", type=Path, default=Path("research/model_comparison_keyframe.jpg"))
    parser.add_argument("--still-at", type=float, default=5.2)
    parser.add_argument("--still-only", action="store_true")
    parser.add_argument("--summary", type=Path, default=Path("research/model_comparison.json"))
    args = parser.parse_args()

    for model in MODELS:
        if not model.task_file.exists():
            raise SystemExit(f"Missing model: {model.task_file}")

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.video}")

    video_fps = capture.get(cv2.CAP_PROP_FPS)
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_times = []
    current = args.start
    while current <= args.end + 1e-9:
        output_times.append(current)
        current += 1.0 / args.fps

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    process = None
    if not args.still_only:
        process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
                "-r", str(args.fps), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_path),
            ],
            stdin=subprocess.PIPE,
        )

    states = {model.name: ModelState(spec=model) for model in MODELS}
    landmarkers = {
        model.name: vision.PoseLandmarker.create_from_options(build_options(model.task_file))
        for model in MODELS
    }

    output_index = 0
    frame_index = 0
    saved_still = False
    print(f"source: {source_width}x{source_height}, {video_fps:.2f} fps")
    print(f"output: {len(output_times)} frames at {args.fps} fps")
    print("models: " + ", ".join(model.name for model in MODELS))

    try:
        while True:
            ok, frame = capture.read()
            if not ok or output_index >= len(output_times):
                break
            timestamp = frame_index / video_fps
            frame_index += 1
            target_time = output_times[output_index]
            if timestamp + 0.5 / video_fps < target_time:
                continue

            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            detections = {}
            for model in MODELS:
                model_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                )
                start = time.perf_counter()
                result = landmarkers[model.name].detect_for_video(
                    model_image, int(round(timestamp * 1000))
                )
                latency = (time.perf_counter() - start) * 1000
                state = states[model.name]
                state.latencies.append(latency)
                landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
                features = None
                if landmarks:
                    features = dict(measure(landmarks, source_width, source_height))
                    state.poses += 1
                    if bool(features.get("full_body")):
                        state.full_bodies += 1
                    count = feature_count(features)
                    if count == len(SPECS):
                        state.matches += 1
                    if args.target_start <= timestamp <= args.target_end:
                        state.target_frames += 1
                        if bool(features.get("full_body")):
                            state.target_full_bodies += 1
                        if count == len(SPECS):
                            state.target_matches += 1
                detections[model.name] = {
                    "landmarks": landmarks,
                    "features": features,
                }

            heavy_landmarks = detections["heavy"]["landmarks"]
            for model in MODELS:
                state = states[model.name]
                disagreement = landmark_disagreement(
                    detections[model.name]["landmarks"],
                    heavy_landmarks,
                    source_width,
                    source_height,
                )
                if math.isfinite(disagreement):
                    state.disagreements.append(disagreement)
                    if args.target_start <= timestamp <= args.target_end:
                        state.target_disagreements.append(disagreement)

            canvas = Image.new("RGB", (WIDTH, HEIGHT), (4, 8, 13))
            draw = ImageDraw.Draw(canvas)
            draw_header(draw, timestamp, args.target_start, args.target_end)

            for index, model in enumerate(MODELS):
                state = states[model.name]
                detection = detections[model.name]
                draw_column(
                    canvas,
                    draw,
                    index * COL_W,
                    frame,
                    state,
                    detection["landmarks"],
                    detection["features"],
                    timestamp,
                    args.target_start,
                    args.target_end,
                )

            draw_timeline(
                draw,
                timestamp,
                args.start,
                args.end,
                args.target_start,
                args.target_end,
            )

            rgb = np.asarray(canvas, dtype=np.uint8)
            if not args.still_only and process and process.stdin:
                process.stdin.write(rgb.tobytes())

            if not saved_still and timestamp >= args.still_at:
                args.still.parent.mkdir(parents=True, exist_ok=True)
                canvas.save(args.still, quality=92)
                saved_still = True
                print(f"saved keyframe: {args.still} at {timestamp:.3f}s")

            output_index += 1
            if output_index % 10 == 0:
                print(f"rendered {output_index}/{len(output_times)}")

            if args.still_only and saved_still:
                break
    finally:
        capture.release()
        for landmarker in landmarkers.values():
            landmarker.close()
        if process and process.stdin:
            process.stdin.close()
            process.wait()

    if process:
        print(f"wrote video: {output_path} ({output_path.stat().st_size / 1024 / 1024:.1f} MB)")

    try:
        source = str(args.video.resolve().relative_to(ROOT))
    except ValueError:
        source = str(args.video.resolve())

    summary = {
        "clip": {
            "start_s": args.start,
            "end_s": args.end,
            "target_window_s": [args.target_start, args.target_end],
            "source": source,
        },
        "models": {},
    }
    for model in MODELS:
        state = states[model.name]
        frames = max(1, len(state.latencies))
        summary["models"][model.name] = {
            "frames": frames,
            "pose_rate": round(state.poses / frames, 4),
            "full_body_rate": round(state.full_bodies / frames, 4),
            "match_rate": round(state.matches / frames, 4),
            "target_full_body_rate": round(
                state.target_full_bodies / state.target_frames, 4
            )
            if state.target_frames
            else None,
            "target_match_rate": round(state.target_matches / state.target_frames, 4)
            if state.target_frames
            else None,
            "average_inference_ms": round(float(np.mean(state.latencies)), 2)
            if state.latencies
            else None,
            "p95_inference_ms": round(float(np.percentile(state.latencies, 95)), 2)
            if state.latencies
            else None,
            "mean_landmark_difference_vs_heavy_torso": round(
                float(np.mean(state.disagreements)), 4
            )
            if state.disagreements
            else None,
            "target_landmark_difference_vs_heavy_torso": round(
                float(np.mean(state.target_disagreements)), 4
            )
            if state.target_disagreements
            else None,
        }

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["models"], indent=2))
    print(f"wrote summary: {args.summary}")


if __name__ == "__main__":
    main()
