"""Measure the Stage 1 geometric features on the reference clip.

The browser app uses the same definitions and Pose Landmarker Full model, so
this script is the ground-truth probe for the target ranges. Pass --model to
compare against a different pose model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = ROOT / "97bd9605992369326a8d9adf1513092d.mov"
DEFAULT_MODEL = ROOT / "web" / "public" / "models" / "pose_landmarker_full.task"

CRITICAL = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
MIN_VISIBILITY = 0.35

CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (27, 31),
    (28, 30), (30, 32), (28, 32),
)

SIDE_INDICES = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28},
}

FEATURE_ORDER = [
    "torso_lean_deg",
    "shoulder_tilt_deg",
    "frontality",
    "hip_depth",
    "knee_flex_avg_deg",
    "hip_flex_avg_deg",
    "stance_width",
    "knee_spread",
    "knee_asym_deg",
    "raised_wrist_lift",
    "raised_elbow_angle_deg",
    "low_wrist_offset",
    "wrist_height_gap",
    "raised_wrist_lateral",
]


def point(landmarks, index: int, width: int, height: int) -> np.ndarray:
    landmark = landmarks[index]
    return np.array([landmark.x * width, landmark.y * height], dtype=float)


def midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2.0


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ab = a - b
    cb = c - b
    denominator = np.linalg.norm(ab) * np.linalg.norm(cb)
    if denominator == 0:
        return math.nan
    cosine = float(np.clip(np.dot(ab, cb) / denominator, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 1e-6 else math.nan


def shoulder_tilt_degrees(left: np.ndarray, right: np.ndarray) -> float:
    """Acute angle of the shoulder line relative to horizontal."""
    angle = abs(math.degrees(math.atan2(right[1] - left[1], right[0] - left[0])))
    return 180.0 - angle if angle > 90.0 else angle


def visibility(landmark) -> float:
    value = getattr(landmark, "visibility", 0.0)
    return float(value) if value is not None else 0.0


def measure(landmarks, width: int, height: int) -> dict[str, object]:
    p = {index: point(landmarks, index, width, height) for index in range(33)}
    min_visibility = min(visibility(landmarks[index]) for index in CRITICAL)
    full_body = min_visibility >= MIN_VISIBILITY

    shoulder_mid = midpoint(p[11], p[12])
    hip_mid = midpoint(p[23], p[24])
    knee_mid = midpoint(p[25], p[26])

    torso = distance(hip_mid, shoulder_mid)
    shoulder_width = distance(p[11], p[12])
    ankle_width = distance(p[27], p[28])
    knee_width = distance(p[25], p[26])

    knee_left = angle_deg(p[23], p[25], p[27])
    knee_right = angle_deg(p[24], p[26], p[28])
    hip_left = angle_deg(p[11], p[23], p[25])
    hip_right = angle_deg(p[12], p[24], p[26])

    left_visible = visibility(landmarks[15]) >= MIN_VISIBILITY
    right_visible = visibility(landmarks[16]) >= MIN_VISIBILITY
    if left_visible and right_visible:
        raised_side = "left" if p[15][1] <= p[16][1] else "right"
    elif left_visible:
        raised_side = "left"
    elif right_visible:
        raised_side = "right"
    else:
        raised_side = None

    features = {
        "full_body": full_body,
        "min_visibility": round(min_visibility, 4),
        "raised_side": raised_side,
        "torso_lean_deg": math.degrees(
            abs(math.atan2(shoulder_mid[0] - hip_mid[0], hip_mid[1] - shoulder_mid[1]))
        ),
        "shoulder_tilt_deg": shoulder_tilt_degrees(p[11], p[12]),
        "frontality": ratio(shoulder_width, torso),
        "hip_depth": ratio(hip_mid[1] - knee_mid[1], torso),
        "knee_flex_avg_deg": float(np.nanmean([knee_left, knee_right])),
        "hip_flex_avg_deg": float(np.nanmean([hip_left, hip_right])),
        "stance_width": ratio(ankle_width, shoulder_width),
        "knee_spread": ratio(knee_width, shoulder_width),
        "knee_asym_deg": abs(knee_left - knee_right),
        "raised_wrist_lift": math.nan,
        "raised_elbow_angle_deg": math.nan,
        "low_wrist_offset": math.nan,
        "wrist_height_gap": math.nan,
        "raised_wrist_lateral": math.nan,
    }

    if raised_side is None:
        return features

    raised = SIDE_INDICES[raised_side]
    low = SIDE_INDICES["right" if raised_side == "left" else "left"]

    raised_wrist = p[raised["wrist"]]
    low_wrist = p[low["wrist"]]
    features["raised_wrist_lift"] = ratio(shoulder_mid[1] - raised_wrist[1], torso)
    features["raised_elbow_angle_deg"] = angle_deg(
        p[raised["shoulder"]], p[raised["elbow"]], raised_wrist
    )
    features["low_wrist_offset"] = ratio(low_wrist[1] - hip_mid[1], torso)
    features["wrist_height_gap"] = ratio(low_wrist[1] - raised_wrist[1], torso)
    features["raised_wrist_lateral"] = ratio(abs(raised_wrist[0] - shoulder_mid[0]), torso)

    return features


def json_value(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def draw_landmarks(frame, landmarks) -> None:
    height, width = frame.shape[:2]
    p = {index: point(landmarks, index, width, height).astype(int) for index in range(33)}
    for start, end in CONNECTIONS:
        if visibility(landmarks[start]) < 0.3 or visibility(landmarks[end]) < 0.3:
            continue
        cv2.line(frame, tuple(p[start]), tuple(p[end]), (230, 255, 105), 2, cv2.LINE_AA)
    for index in CRITICAL:
        if visibility(landmarks[index]) >= 0.3:
            cv2.circle(frame, tuple(p[index]), 5, (255, 255, 255), -1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--start", type=float, default=2.5, help="sample start (seconds)")
    parser.add_argument("--end", type=float, default=8.0, help="sample end (seconds)")
    parser.add_argument("--target-start", type=float, default=4.4, help="stable pose start (seconds)")
    parser.add_argument("--target-end", type=float, default=6.4, help="stable pose end (seconds)")
    parser.add_argument("--fps", type=float, default=10.0, help="sampling rate")
    parser.add_argument("--output", type=Path, default=Path("research/video_features.csv"))
    parser.add_argument("--annotated", type=Path, default=Path("research/annotated_target.jpg"))
    parser.add_argument(
        "--landmarks-out",
        type=Path,
        default=Path("research/target_landmarks.json"),
        help="raw landmark fixture for cross-checking the TypeScript extractor",
    )
    args = parser.parse_args()

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.video}")

    video_fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"video: {width}x{height}, {video_fps:.2f} fps, {frame_count} frames")

    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    rows: list[dict[str, object]] = []
    annotated_saved = False
    fixture_saved = False
    next_sample = args.start
    frame_index = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = frame_index / video_fps
            if timestamp + 1e-9 < next_sample:
                frame_index += 1
                continue
            if timestamp > args.end:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(round(timestamp * 1000)))
            row: dict[str, object] = {"time_s": round(timestamp, 3)}
            if result.pose_landmarks:
                row.update(measure(result.pose_landmarks[0], width, height))
                if not annotated_saved and timestamp >= args.target_start + 0.6:
                    annotated = frame.copy()
                    draw_landmarks(annotated, result.pose_landmarks[0])
                    args.annotated.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.annotated), annotated)
                    annotated_saved = True

                if not fixture_saved and timestamp >= 5.2:
                    fixture_saved = True
                    fixture = {
                        "time_s": round(timestamp, 3),
                        "image_width": width,
                        "image_height": height,
                        "landmarks": [
                            {
                                "x": float(landmark.x),
                                "y": float(landmark.y),
                                "z": float(landmark.z),
                                "visibility": visibility(landmark),
                            }
                            for landmark in result.pose_landmarks[0]
                        ],
                        "features": {
                            key: json_value(value)
                            for key, value in measure(
                                result.pose_landmarks[0], width, height
                            ).items()
                        },
                    }
                    args.landmarks_out.parent.mkdir(parents=True, exist_ok=True)
                    args.landmarks_out.write_text(json.dumps(fixture, indent=2) + "\n")
            else:
                row["full_body"] = False
                row["min_visibility"] = 0.0
                row["raised_side"] = None
                for name in FEATURE_ORDER:
                    row[name] = math.nan
            rows.append(row)
            next_sample += 1.0 / args.fps
            frame_index += 1

    capture.release()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["time_s", "full_body", "min_visibility", "raised_side", *FEATURE_ORDER]
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    target_rows = [
        row
        for row in rows
        if args.target_start <= float(row["time_s"]) <= args.target_end
        and bool(row.get("full_body"))
        and row.get("raised_side") is not None
    ]
    summary = {}
    for name in FEATURE_ORDER:
        values = [float(row[name]) for row in target_rows if math.isfinite(float(row[name]))]
        if values:
            summary[name] = {
                "min": round(min(values), 3),
                "median": round(float(np.median(values)), 3),
                "max": round(max(values), 3),
            }

    report = {
        "model": args.model.name,
        "target_window_s": [args.target_start, args.target_end],
        "target_frames": len(target_rows),
        "feature_summary": summary,
        "rows": len(rows),
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"wrote {args.output} ({len(rows)} samples)")
    print(f"wrote {report_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
