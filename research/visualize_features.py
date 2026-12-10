"""Render an annotated reference clip with pose and feature telemetry.

Run from the repository root:
    uv run python research/visualize_features.py

Outputs a 1920x1080 MP4 plus a keyframe JPEG. Uses the same Pose Landmarker
Full model as the web app by default; pass --model to override it.
"""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks.python import vision

from test_features import CONNECTIONS, measure, visibility

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = ROOT / "97bd9605992369326a8d9adf1513092d.mov"
DEFAULT_MODEL = ROOT / "web" / "public" / "models" / "pose_landmarker_full.task"

WIDTH, HEIGHT = 1920, 1080
PANEL = (1330, 70, 1870, 990)

# Keep these in sync with web/src/features.ts.
SPECS = [
    ("torso_lean_deg", "Torso lean", (0, 15), 1, "°", False),
    ("shoulder_tilt_deg", "Shoulder tilt", (0, 15), 1, "°", False),
    ("frontality", "Frontality", (0.55, 1.15), 2, "×", False),
    ("hip_depth", "Hip depth", (-0.45, 0.30), 2, "TU", True),
    ("knee_flex_avg_deg", "Knee flexion", (65, 120), 0, "°", False),
    ("hip_flex_avg_deg", "Hip flexion", (65, 125), 0, "°", False),
    ("stance_width", "Stance width", (1.45, 2.60), 2, "×", False),
    ("knee_spread", "Knee spread", (1.45, 2.60), 2, "×", False),
    ("knee_asym_deg", "Knee asymmetry", (0, 20), 1, "°", False),
    ("raised_wrist_lift", "Raised wrist lift", (-0.15, 0.90), 2, "TU", True),
    ("raised_wrist_elbow_gap", "Raised wrist–elbow gap", (0.00, 0.50), 2, "TU", True),
    ("low_wrist_offset", "Low wrist offset", (-0.90, 0.00), 2, "TU", True),
    ("wrist_height_gap", "Wrist height gap", (0.25, 1.20), 2, "TU", False),
    ("raised_wrist_lateral", "Raised wrist lateral", (0.35, 1.10), 2, "×", False),
]

COLORS = {
    "bg": (4, 8, 13),
    "panel": (5, 12, 19, 224),
    "panel_edge": (105, 231, 246, 55),
    "text": (234, 248, 251),
    "muted": (126, 150, 160),
    "dim": (76, 98, 108),
    "cyan": (105, 231, 246),
    "gold": (255, 211, 107),
    "green": (122, 240, 193),
    "rose": (255, 118, 148),
    "track": (24, 43, 54, 210),
}

FONT_DIR = Path(__file__).resolve().parent.parent / ".fonts"
try:
    import matplotlib

    FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
except Exception:
    pass


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / name
    if path.exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


FONTS = {
    "small": font("DejaVuSans.ttf", 14),
    "label": font("DejaVuSans.ttf", 17),
    "target": font("DejaVuSans.ttf", 11),
    "value": font("DejaVuSansMono.ttf", 18),
    "title": font("DejaVuSans-Bold.ttf", 28),
    "heading": font("DejaVuSans-Bold.ttf", 22),
    "status": font("DejaVuSans-Bold.ttf", 31),
    "count": font("DejaVuSansMono.ttf", 21),
    "time": font("DejaVuSansMono.ttf", 17),
}


def cover_frame(frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    source_h, source_w = frame.shape[:2]
    scale = max(WIDTH / source_w, HEIGHT / source_h)
    resized_w = int(round(source_w * scale))
    resized_h = int(round(source_h * scale))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    x0 = (resized_w - WIDTH) // 2
    y0 = (resized_h - HEIGHT) // 2
    return resized[y0 : y0 + HEIGHT, x0 : x0 + WIDTH], scale, x0, y0


def project(landmark, source_width: int, source_height: int, scale: float, x0: int, y0: int):
    return (
        (landmark.x * source_width) * scale - x0,
        (landmark.y * source_height) * scale - y0,
    )


def draw_skeleton(
    draw: ImageDraw.ImageDraw,
    landmarks,
    source_width: int,
    source_height: int,
    scale: float,
    x0: int,
    y0: int,
    raised_side: str | None,
) -> None:
    points = [project(lm, source_width, source_height, scale, x0, y0) for lm in landmarks]
    raised = set()
    if raised_side == "left":
        raised = {11, 13, 15}
    elif raised_side == "right":
        raised = {12, 14, 16}

    def segment_is_raised(a: int, b: int) -> bool:
        return bool({a, b} & raised)

    for a, b in CONNECTIONS:
        if visibility(landmarks[a]) < 0.3 or visibility(landmarks[b]) < 0.3:
            continue
        color = COLORS["gold"] if segment_is_raised(a, b) else COLORS["cyan"]
        draw.line([points[a], points[b]], fill=(1, 5, 9), width=8)
        draw.line([points[a], points[b]], fill=color, width=3)

    for index, landmark in enumerate(landmarks):
        if index < 11 or visibility(landmark) < 0.3:
            continue
        x, y = points[index]
        color = COLORS["gold"] if index in raised else COLORS["text"]
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=(1, 5, 9))
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)


def fmt_value(value: float, decimals: int, unit: str, signed: bool) -> str:
    if not math.isfinite(value):
        return "—"
    sign = "+" if signed and value > 0 else ""
    suffix = " TU" if unit == "TU" else unit
    return f"{sign}{value:.{decimals}f}{suffix}"


def fmt_target(lo: float, hi: float, decimals: int, unit: str) -> str:
    suffix = " TU" if unit == "TU" else unit
    return f"{lo:.{decimals}f} to {hi:.{decimals}f}{suffix}"


def in_range(value: float, lo: float, hi: float) -> bool:
    return math.isfinite(value) and lo <= value <= hi


def render_frame(
    frame: np.ndarray,
    features: dict[str, object] | None,
    timestamp: float,
    clip_start: float,
    clip_end: float,
    target_start: float,
    target_end: float,
) -> Image.Image:
    background, scale, x0, y0 = cover_frame(frame)
    image = Image.fromarray(cv2.cvtColor(background, cv2.COLOR_BGR2RGB)).convert("RGBA")

    if features is not None and features.get("raised_side"):
        draw_skeleton(
            ImageDraw.Draw(image),
            features["_landmarks"],
            features["_source_width"],
            features["_source_height"],
            scale,
            x0,
            y0,
            str(features["raised_side"]),
        )

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)

    # Right telemetry panel.
    overlay_draw.rounded_rectangle(PANEL, radius=24, fill=COLORS["panel"], outline=COLORS["panel_edge"], width=1)
    # Top-left title card.
    overlay_draw.rounded_rectangle((44, 44, 760, 156), radius=12, fill=(3, 8, 14, 190))
    # Bottom timeline card.
    overlay_draw.rounded_rectangle((44, 972, 1240, 1036), radius=9, fill=(3, 8, 14, 200))
    image = Image.alpha_composite(image, overlay)

    draw = ImageDraw.Draw(image)
    draw.text((62, 61), "REFERENCE CLIP / POSE + FEATURE VALIDATION", font=FONTS["small"], fill=COLORS["muted"])
    draw.text((62, 82), "Akaza pose — engineered features", font=FONTS["title"], fill=COLORS["text"])
    draw.text((62, 122), f"{timestamp:05.2f}s / 10.00s", font=FONTS["time"], fill=COLORS["cyan"])

    values = []
    count = 0
    full_body = bool(features and features.get("full_body"))
    if features:
        for key, _label, (lo, hi), _decimals, _unit, _signed in SPECS:
            value = float(features.get(key, math.nan))
            if in_range(value, lo, hi):
                count += 1
            values.append(value)
        matched = full_body and count == len(SPECS)
    else:
        values = [math.nan] * len(SPECS)
        matched = False

    if not features:
        state, state_color = "NO POSE", COLORS["rose"]
    elif not full_body:
        state, state_color = "SHOW FULL BODY", COLORS["rose"]
    elif matched:
        state, state_color = "POSE MATCH", COLORS["gold"]
    else:
        state, state_color = "FEATURE SEARCH", COLORS["cyan"]

    px0, py0, px1, py1 = PANEL
    draw.text((px0 + 26, py0 + 22), "FEATURE TELEMETRY", font=FONTS["heading"], fill=COLORS["text"])
    draw.text(
        (px0 + 26, py0 + 54),
        "torso-normalised · 2D landmarks · red = out of range",
        font=FONTS["target"],
        fill=COLORS["dim"],
    )
    draw.text((px0 + 26, py0 + 92), state, font=FONTS["status"], fill=state_color)
    draw.text(
        (px0 + 26, py0 + 131),
        f"{count} / {len(SPECS)} features in range",
        font=FONTS["count"],
        fill=COLORS["muted"],
    )
    draw.line((px0 + 26, py0 + 166, px1 - 26, py0 + 166), fill=(105, 231, 246, 38), width=1)

    row_top = py0 + 182
    row_height = 45
    for index, (key, label, (lo, hi), decimals, unit, signed) in enumerate(SPECS):
        value = values[index]
        pass_check = in_range(value, lo, hi)
        y = row_top + index * row_height
        draw.text((px0 + 26, y + 1), label, font=FONTS["label"], fill=COLORS["text"] if pass_check else COLORS["muted"])
        draw.text(
            (px0 + 26, y + 22),
            fmt_target(lo, hi, decimals, unit),
            font=FONTS["target"],
            fill=COLORS["dim"],
        )
        draw.text(
            (px1 - 58, y + 5),
            fmt_value(value, decimals, unit, signed),
            font=FONTS["value"],
            fill=COLORS["green"] if pass_check else COLORS["rose"],
            anchor="ra",
        )
        dot_color = COLORS["green"] if pass_check else COLORS["rose"]
        dot_x, dot_y = px1 - 28, y + 15
        draw.ellipse((dot_x - 4, dot_y - 4, dot_x + 4, dot_y + 4), fill=dot_color)
        draw.line((px0 + 26, y + row_height - 8, px1 - 26, y + row_height - 8), fill=(30, 50, 61), width=1)

    footer_y = py1 - 72
    draw.line((px0 + 26, footer_y - 20, px1 - 26, footer_y - 20), fill=(105, 231, 246, 28), width=1)
    draw.text(
        (px0 + 26, footer_y),
        "TU = torso unit · target windows from stable 4.4–6.4s section",
        font=FONTS["target"],
        fill=COLORS["dim"],
    )
    draw.text(
        (px0 + 26, footer_y + 24),
        "green = inside target window",
        font=FONTS["target"],
        fill=COLORS["muted"],
    )

    # Timeline.
    line_y = 1009
    draw.text((62, 985), f"CLIP {clip_start:.1f}–{clip_end:.1f}s", font=FONTS["small"], fill=COLORS["muted"])
    draw.text((270, 985), f"TARGET {target_start:.1f}–{target_end:.1f}s", font=FONTS["small"], fill=COLORS["gold"])
    if target_start <= timestamp <= target_end:
        draw.text((530, 985), "STABLE POSE WINDOW", font=FONTS["small"], fill=COLORS["gold"])
    track_x0, track_x1 = 62, 1180
    draw.rounded_rectangle((track_x0, line_y - 2, track_x1, line_y + 2), radius=2, fill=(255, 255, 255, 38))
    span = clip_end - clip_start
    target_a = track_x0 + (target_start - clip_start) / span * (track_x1 - track_x0)
    target_b = track_x0 + (target_end - clip_start) / span * (track_x1 - track_x0)
    draw.rounded_rectangle((target_a, line_y - 2, target_b, line_y + 2), radius=2, fill=COLORS["gold"])
    progress = track_x0 + (min(max(timestamp, clip_start), clip_end) - clip_start) / span * (track_x1 - track_x0)
    draw.rounded_rectangle((track_x0, line_y - 1, progress, line_y + 1), radius=2, fill=COLORS["cyan"])
    draw.ellipse((progress - 6, line_y - 6, progress + 6, line_y + 6), fill=COLORS["cyan"])

    return image.convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--start", type=float, default=2.5)
    parser.add_argument("--end", type=float, default=7.2)
    parser.add_argument("--target-start", type=float, default=4.4)
    parser.add_argument("--target-end", type=float, default=6.4)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--output", type=Path, default=Path("research/feature_validation.mp4"))
    parser.add_argument("--still", type=Path, default=Path("research/feature_validation_keyframe.jpg"))
    parser.add_argument("--still-at", type=float, default=5.2)
    parser.add_argument("--still-only", action="store_true")
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.video}")

    video_fps = capture.get(cv2.CAP_PROP_FPS)
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    output_times = []
    current = args.start
    while current <= args.end + 1e-9:
        output_times.append(current)
        current += 1.0 / args.fps

    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    process = None
    if not args.still_only:
        process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
                "-r", str(args.fps), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE,
        )

    output_index = 0
    frame_index = 0
    saved_still = False
    print(f"source: {source_width}x{source_height}, {video_fps:.2f} fps")
    print(f"output: {len(output_times)} frames at {args.fps} fps")

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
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
            result = landmarker.detect_for_video(image, int(round(timestamp * 1000)))
            features = None
            if result.pose_landmarks:
                features = measure(result.pose_landmarks[0], source_width, source_height)
                features = dict(features)
                features["_landmarks"] = result.pose_landmarks[0]
                features["_source_width"] = source_width
                features["_source_height"] = source_height

            rendered = render_frame(
                frame,
                features,
                timestamp,
                args.start,
                args.end,
                args.target_start,
                args.target_end,
            )
            rgb = np.asarray(rendered, dtype=np.uint8)

            if not args.still_only and process and process.stdin:
                process.stdin.write(rgb.tobytes())

            if not saved_still and timestamp >= args.still_at:
                args.still.parent.mkdir(parents=True, exist_ok=True)
                rendered.save(args.still, quality=92)
                saved_still = True
                print(f"saved keyframe: {args.still} at {timestamp:.3f}s")

            output_index += 1
            if output_index % 20 == 0:
                print(f"rendered {output_index}/{len(output_times)}")

            if args.still_only and saved_still:
                break

    capture.release()
    if process and process.stdin:
        process.stdin.close()
        process.wait()
        print(f"wrote video: {path} ({path.stat().st_size / 1024 / 1024:.1f} MB)")
    if args.still_only:
        print("still-only complete")


if __name__ == "__main__":
    main()
