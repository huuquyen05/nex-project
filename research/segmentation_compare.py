"""Segment the reference clip with three different human-mask approaches.

Methods
-------
1. MediaPipe Pose Landmarker Full optional segmentation mask (same model as the app).
2. MediaPipe Image Segmenter with the selfie (foreground/background) model.
3. Robust Video Matting (MobileNetV3) via ONNX Runtime.

Every source frame is processed. Outputs:
- segmentation_comparison.mp4: source + three cutouts, with per-frame latency
- segmentation_latencies.csv: frame timings and mask statistics
- segmentation_summary.json: aggregate latency / coverage / IoU
- segmentation_keyframe.jpg: still at ~5.2s

Latency is measured around mask production only: inference, mask export, and
(for RVM) mask upscaling to source resolution. Video decode and compositing are
excluded. All inference is CPU.

Run:
    uv run python research/segmentation_compare.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = ROOT / "97bd9605992369326a8d9adf1513092d.mov"
POSE_MODEL = ROOT / "web" / "public" / "models" / "pose_landmarker_full.task"
SEGMENTATION_DIR = ROOT / "research" / "models" / "segmentation"
SELFIE_MODEL = SEGMENTATION_DIR / "selfie_segmenter.tflite"
RVM_MODEL = SEGMENTATION_DIR / "rvm_mobilenetv3_fp32.onnx"

MODEL_URLS = {
    POSE_MODEL: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
    SELFIE_MODEL: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite",
    RVM_MODEL: "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
}

CANVAS_W, CANVAS_H = 1920, 1080
PANEL_W, PANEL_H = 960, 540

METHODS = [
    ("pose", "POSE LANDMARKER MASK · FULL", (105, 231, 246)),
    ("segmenter", "IMAGE SEGMENTER · SELFIE", (255, 211, 107)),
    ("rvm", "RVM · MOBILENETV3", (185, 156, 255)),
]

COLORS = {
    "bg": (4, 8, 13),
    "text": (234, 248, 251),
    "muted": (126, 153, 166),
    "dim": (70, 92, 102),
    "panel": (7, 13, 21),
}


@dataclass
class FrameRecord:
    frame: int
    time_s: float
    pose_ms: float
    segmenter_ms: float
    rvm_ms: float
    pose_coverage: float
    segmenter_coverage: float
    rvm_coverage: float
    pose_iou_rvm: float
    segmenter_iou_rvm: float


class PoseMask:
    def __init__(self) -> None:
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=True,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

    def segment(self, image: mp.Image, timestamp_ms: int, width: int, height: int) -> np.ndarray:
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.segmentation_masks:
            return np.zeros((height, width), dtype=np.float32)
        mask = result.segmentation_masks[0].numpy_view().squeeze()
        return np.asarray(mask, dtype=np.float32)

    def close(self) -> None:
        self.landmarker.close()


class ImageSegmenterMask:
    def __init__(self) -> None:
        options = vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(SELFIE_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self.segmenter = vision.ImageSegmenter.create_from_options(options)

    def segment(self, image: mp.Image, timestamp_ms: int, width: int, height: int) -> np.ndarray:
        result = self.segmenter.segment_for_video(image, timestamp_ms)
        if not result.confidence_masks:
            return np.zeros((height, width), dtype=np.float32)
        mask = result.confidence_masks[0].numpy_view().squeeze()
        return np.asarray(mask, dtype=np.float32)

    def close(self) -> None:
        self.segmenter.close()


class RvmMask:
    def __init__(self) -> None:
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(RVM_MODEL),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_names = [item.name for item in self.session.get_outputs()]
        self.rec = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]
        self.width = 640
        self.height = 360
        self.downsample_ratio = np.array([0.5], dtype=np.float32)

    def segment(self, bgr: np.ndarray) -> np.ndarray:
        source_h, source_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        src = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))[None]
        feed = {
            "src": src,
            "r1i": self.rec[0],
            "r2i": self.rec[1],
            "r3i": self.rec[2],
            "r4i": self.rec[3],
            "downsample_ratio": self.downsample_ratio,
        }
        outputs = self.session.run(self.output_names, feed)
        result = dict(zip(self.output_names, outputs))
        alpha = result["pha"][0, 0]
        self.rec = [result["r1o"], result["r2o"], result["r3o"], result["r4o"]]
        return cv2.resize(alpha, (source_w, source_h), interpolation=cv2.INTER_LINEAR)

    def close(self) -> None:
        self.session = None


def load_fonts():
    try:
        import matplotlib

        font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    except Exception:
        font_dir = Path("/usr/share/fonts/truetype/dejavu")
    return {
        "label": ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 24),
        "small": ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 14),
        "mono": ImageFont.truetype(str(font_dir / "DejaVuSansMono.ttf"), 22),
        "mono_small": ImageFont.truetype(str(font_dir / "DejaVuSansMono.ttf"), 14),
    }


def make_checkerboard(width: int, height: int) -> np.ndarray:
    block = 36
    yy, xx = np.indices((height, width))
    cells = ((yy // block) + (xx // block)) % 2
    board = np.zeros((height, width, 3), dtype=np.uint8)
    board[:, :] = (10, 16, 24)
    board[cells == 1] = (13, 21, 31)
    return board


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
    return np.clip(resized, 0.0, 1.0)


def coverage(mask: np.ndarray) -> float:
    return float((mask > 0.5).mean())


def small_binary(mask: np.ndarray) -> np.ndarray:
    return cv2.resize(mask, (256, 145), interpolation=cv2.INTER_AREA) > 0.5


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    if union == 0:
        return math.nan
    return float(np.logical_and(a, b).sum() / union)


def label_chip(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font, fill, color):
    x, y = xy
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0] + 24
    height = box[3] - box[1] + 14
    draw.rounded_rectangle((x, y, x + width, y + height), radius=5, fill=fill)
    draw.text((x + 12, y + 6), text, font=font, fill=color)


def make_panel(
    frame_small: np.ndarray,
    mask_small: np.ndarray | None,
    checker: np.ndarray,
    accent: tuple[int, int, int],
    label: str,
    metrics: str,
    timestamp: str,
    fonts,
) -> Image.Image:
    if mask_small is None:
        panel = frame_small.copy()
    else:
        alpha = mask_small[..., None]
        panel = (frame_small.astype(np.float32) * alpha + checker.astype(np.float32) * (1 - alpha)).astype(np.uint8)

    image = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    label_chip(draw, (14, 14), label, fonts["label"], (3, 8, 14), accent)
    label_chip(draw, (PANEL_W - 185, 14), metrics, fonts["mono"], (3, 8, 14), COLORS["text"])
    draw.rectangle((0, 0, PANEL_W - 1, PANEL_H - 1), outline=accent, width=2)
    draw.text((16, PANEL_H - 29), timestamp, font=fonts["mono_small"], fill=COLORS["muted"])
    return image


def render_frame(
    frame: np.ndarray,
    masks: dict[str, np.ndarray],
    latencies: dict[str, float],
    coverages: dict[str, float],
    ious: dict[str, float],
    frame_index: int,
    total_frames: int,
    time_s: float,
    fonts,
    checker: np.ndarray,
) -> Image.Image:
    full = cv2.resize(frame, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), COLORS["bg"])
    source = Image.fromarray(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))
    sd = ImageDraw.Draw(source)
    label_chip(sd, (14, 14), "SOURCE FRAME", fonts["label"], (3, 8, 14), COLORS["text"])
    label_chip(sd, (PANEL_W - 185, 14), f"t={time_s:05.2f}s", fonts["mono"], (3, 8, 14), COLORS["text"])
    sd.text(
        (16, PANEL_H - 29),
        f"frame {frame_index + 1} / {total_frames}",
        font=fonts["mono_small"],
        fill=COLORS["muted"],
    )
    sd.rectangle((0, 0, PANEL_W - 1, PANEL_H - 1), outline=(70, 93, 103), width=2)
    canvas.paste(source, (0, 0))

    positions = [(1, 0), (0, 1), (1, 1)]
    for index, (key, label, accent) in enumerate(METHODS):
        x = positions[index][0] * PANEL_W
        y = positions[index][1] * PANEL_H
        mask_small = resize_mask(masks[key], PANEL_W, PANEL_H)
        metric_text = f"{latencies[key]:.1f} ms"
        panel = make_panel(
            full,
            mask_small,
            checker,
            accent,
            label,
            metric_text,
            f"coverage {coverages[key] * 100:4.1f}%  ·  IoU vs RVM {ious[key]:.2f}"
            if key != "rvm"
            else f"coverage {coverages[key] * 100:4.1f}%  ·  reference",
            fonts,
        )
        canvas.paste(panel, (x, y))

    return canvas


def ensure_models() -> None:
    for path, url in MODEL_URLS.items():
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {path.name}...")
        urllib.request.urlretrieve(url, path)


def write_latency_chart(records: list[FrameRecord], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = np.array([record.time_s for record in records])
    series = [
        ("Pose Landmarker mask", [record.pose_ms for record in records], (0.412, 0.906, 0.965)),
        ("Image Segmenter (selfie)", [record.segmenter_ms for record in records], (1.0, 0.827, 0.42)),
        ("RVM MobileNetV3", [record.rvm_ms for record in records], (0.725, 0.612, 1.0)),
    ]
    background = "#05080d"
    panel = "#0b1520"
    text = "#eaf8fb"
    muted = "#8299a5"
    figure = plt.figure(figsize=(19.2, 7.2), dpi=100, facecolor=background)
    axes = plt.axes()
    axes.set_facecolor(panel)
    for label, values, color in series:
        data = np.asarray(values)
        axes.plot(
            times,
            data,
            color=color,
            linewidth=1.5,
            label=f"{label}  ·  mean {data.mean():.1f} ms  ·  p95 {np.percentile(data, 95):.1f} ms",
        )
    axes.axvspan(4.4, 6.4, color=(1.0, 0.827, 0.42), alpha=0.055)
    axes.text(
        4.47,
        axes.get_ylim()[1] * 0.93,
        "STABLE POSE WINDOW",
        color=(1.0, 0.827, 0.42),
        fontsize=9,
        family="monospace",
    )
    axes.set_xlim(0, times.max())
    axes.set_xlabel("video time (seconds)", color=muted, fontsize=10)
    axes.set_ylabel("mask latency per frame (ms)", color=muted, fontsize=10)
    axes.set_title(
        f"Human segmentation / per-frame latency · {len(records)} frames · CPU",
        color=text,
        fontsize=18,
        loc="left",
        pad=18,
    )
    axes.tick_params(colors=muted, labelsize=9)
    for spine in axes.spines.values():
        spine.set_color("#233b47")
    axes.grid(color="#152732", linewidth=0.7, alpha=0.8)
    legend = axes.legend(
        loc="upper left",
        frameon=True,
        facecolor="#07111a",
        edgecolor="#203a48",
        fontsize=10,
    )
    for label in legend.get_texts():
        label.set_color(text)
    figure.tight_layout()
    figure.savefig(path, facecolor=background)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--limit", type=int, default=0, help="optional frame limit for a quick test")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "research" / "segmentation")
    parser.add_argument("--keyframe-time", type=float, default=5.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fonts = load_fonts()
    checker = make_checkerboard(PANEL_W, PANEL_H)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_source = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = total_source if args.limit <= 0 else min(total_source, args.limit)
    print(f"source {source_width}x{source_height}, {source_fps:.3f} fps, {total_frames} frames")

    ensure_models()
    print("loading models...")
    load_start = time.perf_counter()
    pose_model = PoseMask()
    segmenter_model = ImageSegmenterMask()
    rvm_model = RvmMask()
    load_seconds = time.perf_counter() - load_start
    print(f"models loaded in {load_seconds:.2f}s")

    video_path = args.out_dir / "segmentation_comparison.mp4"
    process = None
    if not args.no_video:
        process = subprocess.Popen(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{CANVAS_W}x{CANVAS_H}",
                "-framerate", f"{source_fps:.3f}", "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video_path),
            ],
            stdin=subprocess.PIPE,
        )

    records: list[FrameRecord] = []
    keyframe_saved = False
    started = time.perf_counter()

    try:
        for frame_index in range(total_frames):
            ok, frame = capture.read()
            if not ok:
                break
            time_s = frame_index / source_fps
            timestamp_ms = int(round(time_s * 1000))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            media_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            t0 = time.perf_counter()
            pose_mask = pose_model.segment(media_image, timestamp_ms, source_width, source_height)
            pose_ms = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            segmenter_mask = segmenter_model.segment(
                media_image, timestamp_ms, source_width, source_height
            )
            segmenter_ms = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            rvm_mask = rvm_model.segment(frame)
            rvm_ms = (time.perf_counter() - t0) * 1000

            pose_cov = coverage(pose_mask)
            segmenter_cov = coverage(segmenter_mask)
            rvm_cov = coverage(rvm_mask)
            pose_bin = small_binary(pose_mask)
            segmenter_bin = small_binary(segmenter_mask)
            rvm_bin = small_binary(rvm_mask)
            pose_iou = iou(pose_bin, rvm_bin)
            segmenter_iou = iou(segmenter_bin, rvm_bin)

            record = FrameRecord(
                frame_index,
                time_s,
                pose_ms,
                segmenter_ms,
                rvm_ms,
                pose_cov,
                segmenter_cov,
                rvm_cov,
                pose_iou,
                segmenter_iou,
            )
            records.append(record)

            if not keyframe_saved and time_s >= args.keyframe_time:
                canvas = render_frame(
                    frame,
                    {"pose": pose_mask, "segmenter": segmenter_mask, "rvm": rvm_mask},
                    {"pose": pose_ms, "segmenter": segmenter_ms, "rvm": rvm_ms},
                    {"pose": pose_cov, "segmenter": segmenter_cov, "rvm": rvm_cov},
                    {"pose": pose_iou, "segmenter": segmenter_iou, "rvm": 0.0},
                    frame_index,
                    total_frames,
                    time_s,
                    fonts,
                    checker,
                )
                canvas.save(args.out_dir / "segmentation_keyframe.jpg", quality=92)
                keyframe_saved = True
                print(f"keyframe saved at {time_s:.2f}s")

            if process and process.stdin:
                canvas = render_frame(
                    frame,
                    {"pose": pose_mask, "segmenter": segmenter_mask, "rvm": rvm_mask},
                    {"pose": pose_ms, "segmenter": segmenter_ms, "rvm": rvm_ms},
                    {"pose": pose_cov, "segmenter": segmenter_cov, "rvm": rvm_cov},
                    {"pose": pose_iou, "segmenter": segmenter_iou, "rvm": 0.0},
                    frame_index,
                    total_frames,
                    time_s,
                    fonts,
                    checker,
                )
                process.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())

            if (frame_index + 1) % 20 == 0:
                print(
                    f"frame {frame_index + 1}/{total_frames} · "
                    f"pose {pose_ms:.1f} ms · segmenter {segmenter_ms:.1f} ms · rvm {rvm_ms:.1f} ms"
                )
    finally:
        capture.release()
        pose_model.close()
        segmenter_model.close()
        rvm_model.close()
        if process and process.stdin:
            process.stdin.close()
            process.wait()

    elapsed = time.perf_counter() - started
    if process:
        print(f"wrote {video_path} ({video_path.stat().st_size / 1024 / 1024:.1f} MB)")

    csv_path = args.out_dir / "segmentation_latencies.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "frame", "time_s", "pose_ms", "segmenter_ms", "rvm_ms",
                "pose_coverage", "segmenter_coverage", "rvm_coverage",
                "pose_iou_rvm", "segmenter_iou_rvm",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.frame, f"{r.time_s:.4f}", f"{r.pose_ms:.3f}", f"{r.segmenter_ms:.3f}",
                    f"{r.rvm_ms:.3f}", f"{r.pose_coverage:.5f}", f"{r.segmenter_coverage:.5f}",
                    f"{r.rvm_coverage:.5f}", f"{r.pose_iou_rvm:.5f}" if math.isfinite(r.pose_iou_rvm) else "",
                    f"{r.segmenter_iou_rvm:.5f}" if math.isfinite(r.segmenter_iou_rvm) else "",
                ]
            )
    print(f"wrote {csv_path}")

    stats = {}
    for key, name, _ in METHODS:
        values = np.array([getattr(r, f"{key}_ms") for r in records], dtype=float)
        coverage_values = np.array([getattr(r, f"{key}_coverage") for r in records], dtype=float)
        if key == "rvm":
            mean_iou = 1.0
        else:
            iou_values = np.array(
                [
                    getattr(r, f"{key}_iou_rvm")
                    for r in records
                    if math.isfinite(getattr(r, f"{key}_iou_rvm"))
                ],
                dtype=float,
            )
            mean_iou = round(float(np.mean(iou_values)), 4) if iou_values.size else None
        stats[key] = {
            "label": name,
            "frames": len(values),
            "mean_ms": round(float(np.mean(values)), 3),
            "median_ms": round(float(np.median(values)), 3),
            "p95_ms": round(float(np.percentile(values, 95)), 3),
            "p99_ms": round(float(np.percentile(values, 99)), 3),
            "max_ms": round(float(np.max(values)), 3),
            "mean_coverage": round(float(np.mean(coverage_values)), 5),
            "mean_iou_vs_rvm": mean_iou,
        }

    try:
        source_name = str(args.video.resolve().relative_to(ROOT))
    except ValueError:
        source_name = str(args.video)
    summary = {
        "source": source_name,
        "source_width": source_width,
        "source_height": source_height,
        "source_fps": round(source_fps, 3),
        "frames": len(records),
        "model_load_s": round(load_seconds, 2),
        "wall_time_s": round(elapsed, 2),
        "mask_latency_definition": (
            "inference + mask export; RVM includes upscaling to source resolution; "
            "excludes video decode and visualization"
        ),
        "notes": [
            "IoU is measured against the RVM mask, not against hand-labeled ground truth.",
            "The clip contains a baked-in visual effect, which can confuse the segmentation models.",
            "The selfie Image Segmenter is optimized for close-up selfie framing but is applied here to full-body video.",
        ],
        "method_details": {
            "pose": {
                "model": POSE_MODEL.name,
                "input": f"{source_width}x{source_height}",
                "mode": "VIDEO",
                "backend": "CPU",
            },
            "segmenter": {
                "model": "selfie_segmenter.tflite",
                "input": f"{source_width}x{source_height}",
                "mode": "VIDEO",
                "backend": "CPU",
            },
            "rvm": {
                "model": "rvm_mobilenetv3_fp32.onnx",
                "input": "640x360",
                "downsample_ratio": 0.5,
                "backend": "onnxruntime CPUExecutionProvider",
            },
        },
        "methods": stats,
    }
    summary_path = args.out_dir / "segmentation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
    print(f"wrote {summary_path}")

    chart_path = args.out_dir / "segmentation_latency_chart.png"
    write_latency_chart(records, chart_path)
    print(f"wrote {chart_path}")


if __name__ == "__main__":
    main()
