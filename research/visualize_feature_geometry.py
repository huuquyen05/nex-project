"""Render one explanatory geometry diagram per engineered feature.

Each panel picks a representative frame from the test clip, draws the joints and
guides that make the measurement visible, and shows the live value, target
window, and a plain-language definition.

Run from the repository root:
    uv run python research/visualize_feature_geometry.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw

from test_features import (
    CONNECTIONS,
    SIDE_INDICES,
    angle_deg,
    distance,
    measure,
    midpoint,
    visibility,
)
from visualize_features import SPECS, fmt_target, fmt_value, font, in_range

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO = ROOT / "test_video.mov"
DEFAULT_MODEL = ROOT / "web" / "public" / "models" / "pose_landmarker_full.task"
DEFAULT_OUT = ROOT / "research" / "feature_geometry"

SPEC_BY_KEY = {spec[0]: spec for spec in SPECS}

# Chosen from a 2 fps pass over test_video.mov. Frames are picked to make the
# geometry legible: 35.5s for the upright/slightly-bent leg pose, 27.5s for the
# raised, bent arm, and 30.0s for the widest stance and knee asymmetry.
VIEW_TIMES = {
    "torso_lean_deg": 35.504,
    "shoulder_tilt_deg": 27.003,
    "frontality": 35.504,
    "hip_depth": 35.504,
    "knee_flex_avg_deg": 35.504,
    "hip_flex_avg_deg": 35.504,
    "stance_width": 27.503,
    "knee_spread": 30.003,
    "knee_asym_deg": 30.003,
    "raised_wrist_lift": 27.503,
    "raised_wrist_elbow_gap": 27.503,
    "low_wrist_offset": 27.503,
    "wrist_height_gap": 27.503,
    "raised_wrist_lateral": 30.003,
}

FORMULAS = {
    "torso_lean_deg": "angle(vertical, hip midpoint → shoulder midpoint)",
    "shoulder_tilt_deg": "acute angle(horizontal, shoulder line)",
    "frontality": "shoulder width ÷ torso length",
    "hip_depth": "(hip midpoint y − knee midpoint y) ÷ torso length",
    "knee_flex_avg_deg": "mean(knee angle left, knee angle right)",
    "hip_flex_avg_deg": "mean(hip angle left, hip angle right)",
    "stance_width": "ankle distance ÷ shoulder width",
    "knee_spread": "knee distance ÷ shoulder width",
    "knee_asym_deg": "|left knee angle − right knee angle|",
    "raised_wrist_lift": "(shoulder midpoint y − raised wrist y) ÷ torso length",
    "raised_wrist_elbow_gap": "(raised elbow y − raised wrist y) ÷ torso length",
    "low_wrist_offset": "(low wrist y − hip midpoint y) ÷ torso length",
    "wrist_height_gap": "(low wrist y − raised wrist y) ÷ torso length",
    "raised_wrist_lateral": "|raised wrist x − shoulder midpoint x| ÷ torso length",
}

EXPLANATIONS = {
    "torso_lean_deg": "How far the torso line leans away from vertical.",
    "shoulder_tilt_deg": "How much the shoulder line tilts away from horizontal.",
    "frontality": "Shoulder width compared with torso length; higher means more face-on.",
    "hip_depth": "Whether the hips sit above or below the knee line, in torso units.",
    "knee_flex_avg_deg": "Average bend at the knees; 180° is a straight leg.",
    "hip_flex_avg_deg": "Average bend at the hips; 180° is a straight hip.",
    "stance_width": "How wide the ankles are compared with the shoulders.",
    "knee_spread": "How wide the knees are compared with the shoulders.",
    "knee_asym_deg": "Left/right knee bend difference; 0° is symmetric.",
    "raised_wrist_lift": "How high the raised wrist is above the shoulder midpoint.",
    "raised_wrist_elbow_gap": "Vertical gap from the raised elbow to the raised wrist; positive means the wrist is above the elbow.",
    "low_wrist_offset": "How far the lower wrist sits from the hip midpoint.",
    "wrist_height_gap": "Vertical distance between the two wrists.",
    "raised_wrist_lateral": "How far the raised wrist is to the side of the shoulder midline.",
}

# Geometry palette.
TEXT = (234, 248, 251)
MUTED = (145, 170, 181)
DIM = (74, 104, 118)
CARD = (3, 8, 14)
CARD_EDGE = (55, 105, 120)
GUIDE = (192, 224, 238)
CYAN = (105, 231, 246)
GOLD = (255, 211, 107)
ROSE = (255, 118, 148)
GREEN = (122, 240, 193)

CANVAS_W, CANVAS_H = 1920, 1080
SCENE_W = 1400
PANEL_X0, PANEL_X1 = 1430, 1890
PANEL_Y0, PANEL_Y1 = 30, 1050

FONT_TITLE = font("DejaVuSans-Bold.ttf", 30)
FONT_PANEL_TITLE = font("DejaVuSans-Bold.ttf", 24)
FONT_LABEL = font("DejaVuSans-Bold.ttf", 19)
FONT_VALUE = font("DejaVuSansMono.ttf", 38)
FONT_BODY = font("DejaVuSans.ttf", 16)
FONT_SMALL = font("DejaVuSans.ttf", 14)
FONT_ANGLE = font("DejaVuSans-Bold.ttf", 17)
FONT_TINY = font("DejaVuSans.ttf", 12)


def pt(p) -> tuple[float, float]:
    return float(p[0]), float(p[1])


def mid(a, b) -> tuple[float, float]:
    return (float(a[0]) + float(b[0])) / 2, (float(a[1]) + float(b[1])) / 2


def angle_at(a, b, c) -> float:
    return angle_deg(np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(c, dtype=float))


def shifted(p, dx: float, dy: float) -> tuple[float, float]:
    return float(p[0]) + dx, float(p[1]) + dy


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def dashed_line(
    draw: ImageDraw.ImageDraw,
    a,
    b,
    fill,
    width: int = 2,
    dash: int = 13,
    gap: int = 9,
) -> None:
    x1, y1 = pt(a)
    x2, y2 = pt(b)
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 1e-6:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    position = 0.0
    while position < length:
        end = min(position + dash, length)
        draw.line(
            [(x1 + ux * position, y1 + uy * position),
             (x1 + ux * end, y1 + uy * end)],
            fill=fill,
            width=width,
        )
        position = end + gap


def arrow_line(draw: ImageDraw.ImageDraw, a, b, fill, width: int = 3, head: int = 13) -> None:
    (x1, y1), (x2, y2) = pt(a), pt(b)
    draw.line([(x1, y1), (x2, y2)], fill=fill, width=width)
    for tip, base in (((x1, y1), (x2, y2)), ((x2, y2), (x1, y1))):
        angle = math.atan2(base[1] - tip[1], base[0] - tip[0])
        left = (
            tip[0] + head * math.cos(angle + 0.42),
            tip[1] + head * math.sin(angle + 0.42),
        )
        right = (
            tip[0] + head * math.cos(angle - 0.42),
            tip[1] + head * math.sin(angle - 0.42),
        )
        draw.polygon([tip, left, right], fill=fill)


def callout(
    draw: ImageDraw.ImageDraw,
    xy,
    text: str,
    fnt,
    fill=TEXT,
    bg=CARD,
    pad: int = 7,
    anchor: str = "mm",
    edge=CARD_EDGE,
) -> None:
    x, y = clamp(float(xy[0]), 8, 1630), clamp(float(xy[1]), 8, 1070)
    bbox = draw.textbbox((x, y), text, font=fnt, anchor=anchor)
    draw.rounded_rectangle(
        (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
        radius=6,
        fill=bg,
        outline=edge,
        width=1,
    )
    draw.text((x, y), text, font=fnt, fill=fill, anchor=anchor)


def angle_arc(
    draw: ImageDraw.ImageDraw,
    center,
    p1,
    p2,
    radius: float,
    color,
    label: str | None = None,
    label_font=FONT_ANGLE,
) -> None:
    cx, cy = pt(center)
    a1 = math.atan2(pt(p1)[1] - cy, pt(p1)[0] - cx)
    a2 = math.atan2(pt(p2)[1] - cy, pt(p2)[0] - cx)
    delta = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
    steps = max(8, int(abs(delta) / (math.pi / 36)))
    arc = [
        (cx + math.cos(a1 + delta * i / steps) * radius,
         cy + math.sin(a1 + delta * i / steps) * radius)
        for i in range(steps + 1)
    ]
    draw.line(arc, fill=color, width=3, joint="curve")
    if label:
        angle = a1 + delta / 2
        callout(
            draw,
            (cx + math.cos(angle) * (radius + 36), cy + math.sin(angle) * (radius + 36)),
            label,
            label_font,
            fill=color,
            anchor="mm",
        )


def horizontal_guide(draw, y: float, x0: float, x1: float, color=GUIDE) -> None:
    dashed_line(draw, (x0, y), (x1, y), color, 2)


def vertical_guide(draw, x: float, y0: float, y1: float, color=GUIDE) -> None:
    dashed_line(draw, (x, y0), (x, y1), color, 2)


def draw_skeleton(draw: ImageDraw.ImageDraw, landmarks, points) -> None:
    for start, end in CONNECTIONS:
        if visibility(landmarks[start]) < 0.3 or visibility(landmarks[end]) < 0.3:
            continue
        draw.line([points[start], points[end]], fill=DIM, width=2)
    for index in range(11, 33):
        if visibility(landmarks[index]) < 0.3:
            continue
        x, y = points[index]
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(218, 240, 248))


def raised_points(features):
    side = features.get("raised_side")
    if side not in SIDE_INDICES:
        raise ValueError("This frame has no raised side; choose a frame with one wrist visible.")
    return SIDE_INDICES[side], SIDE_INDICES["right" if side == "left" else "left"], side


def render_torso_lean(draw, P, features, width, height) -> None:
    hip = mid(P[23], P[24])
    shoulder = mid(P[11], P[12])
    top = (hip[0], max(20.0, hip[1] - 300))
    dashed_line(draw, hip, top, GUIDE, 2)
    draw.line([hip, shoulder], fill=GOLD, width=6)
    draw.ellipse((hip[0] - 5, hip[1] - 5, hip[0] + 5, hip[1] + 5), fill=GOLD)
    angle_arc(draw, hip, top, shoulder, 80, CYAN, f"{features['torso_lean_deg']:.2f}°")
    callout(draw, (top[0] + 28, top[1] + 22), "vertical", FONT_SMALL, fill=MUTED)


def render_shoulder_tilt(draw, P, features, width, height) -> None:
    first, second = P[11], P[12]
    if first[0] > second[0]:
        first, second = second, first
    horizontal = (first[0] + 250, first[1])
    dashed_line(draw, (first[0] - 80, first[1]), (second[0] + 80, first[1]), GUIDE, 2)
    draw.line([first, second], fill=GOLD, width=6)
    angle_arc(draw, first, horizontal, second, 70, CYAN, f"{features['shoulder_tilt_deg']:.2f}°")
    callout(draw, (first[0] + 180, first[1] + 42), "horizontal", FONT_SMALL, fill=MUTED)


def render_frontality(draw, P, features, width, height) -> None:
    left, right = P[11], P[12]
    shoulder = mid(left, right)
    hip = mid(P[23], P[24])
    draw.line([left, right], fill=GOLD, width=6)
    draw.line([shoulder, hip], fill=CYAN, width=6)
    callout(draw, shifted(mid(left, right), 0, -34), "shoulder width", FONT_SMALL, fill=GOLD)
    callout(draw, shifted(mid(shoulder, hip), 46, 0), "torso length", FONT_SMALL, fill=CYAN)
    callout(
        draw,
        shifted(shoulder, 0, 44),
        f"{features['frontality']:.2f}×",
        FONT_LABEL,
        fill=GREEN if in_range(features["frontality"], *SPEC_BY_KEY["frontality"][2]) else ROSE,
    )


def render_hip_depth(draw, P, features, width, height) -> None:
    hip = mid(P[23], P[24])
    knee = mid(P[25], P[26])
    x0 = min(hip[0], knee[0]) - 220
    x1 = max(hip[0], knee[0]) + 220
    horizontal_guide(draw, hip[1], x0, x1, GOLD)
    horizontal_guide(draw, knee[1], x0, x1, CYAN)
    x = min(width - 240, max(hip[0], knee[0]) + 220)
    arrow_line(draw, (x, hip[1]), (x, knee[1]), ROSE, 3)
    spec = SPEC_BY_KEY["hip_depth"]
    value = float(features["hip_depth"])
    callout(
        draw,
        (x + 18, (hip[1] + knee[1]) / 2),
        fmt_value(value, spec[3], spec[4], spec[5]),
        FONT_LABEL,
        fill=GREEN if in_range(value, *spec[2]) else ROSE,
    )
    callout(draw, (x0 + 20, hip[1] - 20), "hip midpoint", FONT_SMALL, fill=GOLD, anchor="lm")
    callout(draw, (x1 - 20, knee[1] + 20), "knee midpoint", FONT_SMALL, fill=CYAN, anchor="rm")


def render_knee_flex(draw, P, features, width, height) -> None:
    for side, color in (("left", CYAN), ("right", GOLD)):
        hip = P[SIDE_INDICES[side]["hip"]]
        knee = P[SIDE_INDICES[side]["knee"]]
        ankle = P[SIDE_INDICES[side]["ankle"]]
        draw.line([hip, knee], fill=color, width=3)
        draw.line([knee, ankle], fill=color, width=3)
        alpha = angle_at(hip, knee, ankle)
        angle_arc(draw, knee, hip, ankle, 48, color, f"{side[0].upper()} {alpha:.0f}°", FONT_SMALL)


def render_hip_flex(draw, P, features, width, height) -> None:
    for side, color in (("left", CYAN), ("right", GOLD)):
        shoulder = P[SIDE_INDICES[side]["shoulder"]]
        hip = P[SIDE_INDICES[side]["hip"]]
        knee = P[SIDE_INDICES[side]["knee"]]
        draw.line([shoulder, hip], fill=color, width=3)
        draw.line([hip, knee], fill=color, width=3)
        alpha = angle_at(shoulder, hip, knee)
        angle_arc(draw, hip, shoulder, knee, 48, color, f"{side[0].upper()} {alpha:.0f}°", FONT_SMALL)


def render_stance_width(draw, P, features, width, height) -> None:
    left, right = P[27], P[28]
    shoulder_left, shoulder_right = P[11], P[12]
    draw.line([left, right], fill=GOLD, width=6)
    draw.line([shoulder_left, shoulder_right], fill=CYAN, width=4)
    callout(draw, shifted(mid(left, right), 0, 34), "ankle span", FONT_SMALL, fill=GOLD)
    callout(draw, shifted(mid(shoulder_left, shoulder_right), 0, -28), "shoulder span", FONT_SMALL, fill=CYAN)
    callout(
        draw,
        shifted(mid(left, right), 0, -32),
        f"{features['stance_width']:.2f}×",
        FONT_LABEL,
        fill=GREEN if in_range(features["stance_width"], *SPEC_BY_KEY["stance_width"][2]) else ROSE,
    )


def render_knee_spread(draw, P, features, width, height) -> None:
    left, right = P[25], P[26]
    shoulder_left, shoulder_right = P[11], P[12]
    draw.line([left, right], fill=GOLD, width=6)
    draw.line([shoulder_left, shoulder_right], fill=CYAN, width=4)
    callout(draw, shifted(mid(left, right), 0, 34), "knee span", FONT_SMALL, fill=GOLD)
    callout(draw, shifted(mid(shoulder_left, shoulder_right), 0, -28), "shoulder span", FONT_SMALL, fill=CYAN)
    callout(
        draw,
        shifted(mid(left, right), 0, -32),
        f"{features['knee_spread']:.2f}×",
        FONT_LABEL,
        fill=GREEN if in_range(features["knee_spread"], *SPEC_BY_KEY["knee_spread"][2]) else ROSE,
    )


def render_knee_asym(draw, P, features, width, height) -> None:
    angles = {}
    for side, color in (("left", CYAN), ("right", GOLD)):
        hip = P[SIDE_INDICES[side]["hip"]]
        knee = P[SIDE_INDICES[side]["knee"]]
        ankle = P[SIDE_INDICES[side]["ankle"]]
        draw.line([hip, knee], fill=color, width=3)
        draw.line([knee, ankle], fill=color, width=3)
        angles[side] = angle_at(hip, knee, ankle)
        angle_arc(draw, knee, hip, ankle, 48, color, f"{angles[side]:.0f}°", FONT_SMALL)
    center = mid(P[25], P[26])
    callout(
        draw,
        shifted(center, 0, -106),
        f"Δ {abs(angles['left'] - angles['right']):.1f}°",
        FONT_LABEL,
        fill=GREEN if in_range(features["knee_asym_deg"], *SPEC_BY_KEY["knee_asym_deg"][2]) else ROSE,
    )


def render_raised_wrist_lift(draw, P, features, width, height) -> None:
    raised, _low, _side = raised_points(features)
    shoulder = mid(P[11], P[12])
    wrist = P[raised["wrist"]]
    x0 = min(shoulder[0], wrist[0]) - 180
    x1 = max(shoulder[0], wrist[0]) + 180
    horizontal_guide(draw, shoulder[1], x0, x1, CYAN)
    horizontal_guide(draw, wrist[1], x0, x1, GOLD)
    x = min(width - 240, max(shoulder[0], wrist[0]) + 170)
    arrow_line(draw, (x, shoulder[1]), (x, wrist[1]), ROSE, 3)
    spec = SPEC_BY_KEY["raised_wrist_lift"]
    value = float(features["raised_wrist_lift"])
    callout(
        draw,
        (x + 18, (shoulder[1] + wrist[1]) / 2),
        fmt_value(value, spec[3], spec[4], spec[5]),
        FONT_LABEL,
        fill=GREEN if in_range(value, *spec[2]) else ROSE,
    )
    callout(draw, shifted(wrist, 10, -24), "raised wrist", FONT_SMALL, fill=GOLD)
    callout(draw, shifted(shoulder, 10, 20), "shoulder midpoint", FONT_SMALL, fill=CYAN)


def render_raised_wrist_elbow_gap(draw, P, features, width, height) -> None:
    raised, _low, _side = raised_points(features)
    elbow = P[raised["elbow"]]
    wrist = P[raised["wrist"]]
    x0 = min(elbow[0], wrist[0]) - 180
    x1 = max(elbow[0], wrist[0]) + 180
    horizontal_guide(draw, elbow[1], x0, x1, CYAN)
    horizontal_guide(draw, wrist[1], x0, x1, GOLD)
    x = min(width - 240, max(elbow[0], wrist[0]) + 170)
    arrow_line(draw, (x, elbow[1]), (x, wrist[1]), ROSE, 3)
    spec = SPEC_BY_KEY["raised_wrist_elbow_gap"]
    value = float(features["raised_wrist_elbow_gap"])
    callout(
        draw,
        (x + 18, (elbow[1] + wrist[1]) / 2),
        fmt_value(value, spec[3], spec[4], spec[5]),
        FONT_LABEL,
        fill=GREEN if in_range(value, *spec[2]) else ROSE,
    )
    callout(draw, shifted(elbow, 10, -24), "raised elbow", FONT_SMALL, fill=CYAN)
    callout(draw, shifted(wrist, 10, 20), "raised wrist", FONT_SMALL, fill=GOLD)


def render_low_wrist_offset(draw, P, features, width, height) -> None:
    _raised, low, _side = raised_points(features)
    hip = mid(P[23], P[24])
    wrist = P[low["wrist"]]
    x0 = min(hip[0], wrist[0]) - 180
    x1 = max(hip[0], wrist[0]) + 180
    horizontal_guide(draw, hip[1], x0, x1, CYAN)
    horizontal_guide(draw, wrist[1], x0, x1, GOLD)
    x = min(width - 240, max(hip[0], wrist[0]) + 170)
    arrow_line(draw, (x, hip[1]), (x, wrist[1]), ROSE, 3)
    spec = SPEC_BY_KEY["low_wrist_offset"]
    value = float(features["low_wrist_offset"])
    callout(
        draw,
        (x + 18, (hip[1] + wrist[1]) / 2),
        fmt_value(value, spec[3], spec[4], spec[5]),
        FONT_LABEL,
        fill=GREEN if in_range(value, *spec[2]) else ROSE,
    )
    callout(draw, shifted(wrist, 10, -24), "low wrist", FONT_SMALL, fill=GOLD)
    callout(draw, shifted(hip, 10, 20), "hip midpoint", FONT_SMALL, fill=CYAN)


def render_wrist_gap(draw, P, features, width, height) -> None:
    raised, low, _side = raised_points(features)
    raised_wrist = P[raised["wrist"]]
    low_wrist = P[low["wrist"]]
    x0 = min(raised_wrist[0], low_wrist[0]) - 180
    x1 = max(raised_wrist[0], low_wrist[0]) + 180
    horizontal_guide(draw, raised_wrist[1], x0, x1, GOLD)
    horizontal_guide(draw, low_wrist[1], x0, x1, CYAN)
    x = min(width - 240, max(raised_wrist[0], low_wrist[0]) + 170)
    arrow_line(draw, (x, raised_wrist[1]), (x, low_wrist[1]), ROSE, 3)
    spec = SPEC_BY_KEY["wrist_height_gap"]
    value = float(features["wrist_height_gap"])
    callout(
        draw,
        (x + 18, (raised_wrist[1] + low_wrist[1]) / 2),
        fmt_value(value, spec[3], spec[4], spec[5]),
        FONT_LABEL,
        fill=GREEN if in_range(value, *spec[2]) else ROSE,
    )
    callout(draw, shifted(raised_wrist, 10, -24), "raised wrist", FONT_SMALL, fill=GOLD)
    callout(draw, shifted(low_wrist, 10, 20), "low wrist", FONT_SMALL, fill=CYAN)


def render_raised_wrist_lateral(draw, P, features, width, height) -> None:
    raised, _low, _side = raised_points(features)
    shoulder = mid(P[11], P[12])
    wrist = P[raised["wrist"]]
    vertical_guide(draw, shoulder[0], min(shoulder[1], wrist[1]) - 80, max(shoulder[1], wrist[1]) + 80, GUIDE)
    horizontal_guide(draw, wrist[1], min(shoulder[0], wrist[0]) - 40, max(shoulder[0], wrist[0]) + 40, GOLD)
    arrow_line(draw, (shoulder[0], wrist[1]), (wrist[0], wrist[1]), ROSE, 3)
    spec = SPEC_BY_KEY["raised_wrist_lateral"]
    value = float(features["raised_wrist_lateral"])
    callout(
        draw,
        (mid((shoulder[0], wrist[1]), wrist)[0], wrist[1] + 26),
        fmt_value(value, spec[3], spec[4], spec[5]),
        FONT_LABEL,
        fill=GREEN if in_range(value, *spec[2]) else ROSE,
    )
    callout(draw, shifted(shoulder, 12, -50), "shoulder midline", FONT_SMALL, fill=CYAN)


RENDERERS = {
    "torso_lean_deg": render_torso_lean,
    "shoulder_tilt_deg": render_shoulder_tilt,
    "frontality": render_frontality,
    "hip_depth": render_hip_depth,
    "knee_flex_avg_deg": render_knee_flex,
    "hip_flex_avg_deg": render_hip_flex,
    "stance_width": render_stance_width,
    "knee_spread": render_knee_spread,
    "knee_asym_deg": render_knee_asym,
    "raised_wrist_lift": render_raised_wrist_lift,
    "raised_wrist_elbow_gap": render_raised_wrist_elbow_gap,
    "low_wrist_offset": render_low_wrist_offset,
    "wrist_height_gap": render_wrist_gap,
    "raised_wrist_lateral": render_raised_wrist_lateral,
}


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and draw.textlength(candidate, font=fnt) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def draw_cards(image: Image.Image, key: str, features: dict, time_s: float, index: int) -> None:
    draw = ImageDraw.Draw(image)
    spec = SPEC_BY_KEY[key]
    label = spec[1]
    low, high = spec[2]
    value = float(features[key])
    passed = in_range(value, low, high)
    accent = GREEN if passed else ROSE
    value_text = fmt_value(value, spec[3], spec[4], spec[5])
    target_text = fmt_target(low, high, spec[3], spec[4])

    draw.rounded_rectangle(
        (PANEL_X0, PANEL_Y0, PANEL_X1, PANEL_Y1),
        radius=16,
        fill=CARD,
        outline=CARD_EDGE,
        width=1,
    )
    x = PANEL_X0 + 26
    right = PANEL_X1 - 26
    draw.text((x, PANEL_Y0 + 22), f"FEATURE {index:02d} / {len(SPECS)}", font=FONT_SMALL, fill=MUTED)
    draw.text(
        (right, PANEL_Y0 + 22),
        "IN RANGE" if passed else "OUT OF RANGE",
        font=FONT_TINY,
        fill=accent,
        anchor="ra",
    )
    draw.text((x, PANEL_Y0 + 44), label.upper(), font=FONT_PANEL_TITLE, fill=TEXT)
    draw.text((x, PANEL_Y0 + 92), value_text, font=FONT_VALUE, fill=accent)
    draw.text((x, PANEL_Y0 + 144), f"target {target_text}", font=FONT_SMALL, fill=MUTED)
    draw.line((x, PANEL_Y0 + 172, right, PANEL_Y0 + 172), fill=CARD_EDGE, width=1)

    y = PANEL_Y0 + 192
    draw.text((x, y), "WHAT IT MEASURES", font=FONT_TINY, fill=CYAN)
    y += 22
    for line in wrap_text(draw, EXPLANATIONS[key], FONT_BODY, right - x):
        draw.text((x, y), line, font=FONT_BODY, fill=TEXT)
        y += 20

    y += 20
    draw.text((x, y), "FORMULA", font=FONT_TINY, fill=CYAN)
    y += 22
    for line in wrap_text(draw, FORMULAS[key], FONT_TINY, right - x):
        draw.text((x, y), line, font=FONT_TINY, fill=MUTED)
        y += 16

    y += 24
    draw.text((x, y), "HOW TO READ", font=FONT_TINY, fill=CYAN)
    y += 22
    for line in (
        "Gold: measured geometry",
        "Cyan: comparison segment / angle",
        "Dashed: horizontal or vertical guide",
        "TU = torso unit",
        "Target windows: app reference pose",
    ):
        draw.text((x, y), line, font=FONT_TINY, fill=MUTED)
        y += 17

    bar_y = PANEL_Y1 - 176
    draw.text((x, bar_y - 22), "TARGET POSITION", font=FONT_TINY, fill=CYAN)
    draw.rounded_rectangle((x, bar_y, right, bar_y + 9), radius=4, fill=(21, 38, 47))
    position = clamp((value - low) / (high - low), 0.0, 1.0) if high != low else 0.5
    marker_x = x + (right - x) * position
    draw.ellipse((marker_x - 6, bar_y - 3, marker_x + 6, bar_y + 12), fill=accent)
    draw.text((x, bar_y + 18), f"{low:g}", font=FONT_TINY, fill=MUTED)
    draw.text((right, bar_y + 18), f"{high:g}", font=FONT_TINY, fill=MUTED, anchor="ra")

    draw.text((x, PANEL_Y1 - 42), f"test_video.mov · {time_s:.2f}s", font=FONT_TINY, fill=MUTED)
    draw.text(
        (x, PANEL_Y1 - 24),
        "Frame is letterboxed to keep the full body visible.",
        font=FONT_TINY,
        fill=MUTED,
    )


def render_feature(frame_bgr, landmarks, features, key: str, time_s: float, index: int) -> Image.Image:
    source = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    scale = min(SCENE_W / source.width, (CANVAS_H - 48) / source.height)
    scene_w = int(round(source.width * scale))
    scene_h = int(round(source.height * scale))
    scene = source.resize((scene_w, scene_h), Image.Resampling.LANCZOS)

    image = Image.new("RGB", (CANVAS_W, CANVAS_H), CARD)
    scene_y = (CANVAS_H - scene_h) // 2
    image.paste(scene, (0, scene_y))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, scene_y, scene_w - 1, scene_y + scene_h - 1), outline=CARD_EDGE, width=1)

    points = {
        i: (
            float(landmark.x) * source.width * scale,
            scene_y + float(landmark.y) * source.height * scale,
        )
        for i, landmark in enumerate(landmarks)
    }
    draw_skeleton(draw, landmarks, points)
    RENDERERS[key](draw, points, features, scene_w, scene_h)
    draw_cards(image, key, features, time_s, index)
    return image


def build_pose_options(model_path: Path) -> vision.PoseLandmarkerOptions:
    return vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def capture_frames(video: Path, targets: list[float], model_path: Path):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"Could not open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"video: {width}x{height}, {fps:.2f} fps, targets: {targets}")

    found = {}
    target_index = 0
    frame_index = 0
    with vision.PoseLandmarker.create_from_options(build_pose_options(model_path)) as landmarker:
        while target_index < len(targets):
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = frame_index / fps
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            # Feed every frame so the VIDEO-mode tracker is warm when a
            # representative frame is reached; only keep the target frames.
            result = landmarker.detect_for_video(image, int(round(timestamp * 1000)))
            if result.pose_landmarks and timestamp + 1e-9 >= targets[target_index]:
                landmarks = result.pose_landmarks[0]
                features = measure(landmarks, width, height)
                while (
                    target_index < len(targets)
                    and targets[target_index] <= timestamp + 1e-9
                ):
                    found[targets[target_index]] = (
                        frame.copy(),
                        landmarks,
                        features,
                        timestamp,
                    )
                    target_index += 1
            frame_index += 1
    capture.release()

    missing = [time for time in targets if time not in found]
    if missing:
        raise SystemExit(f"No pose detected at: {missing}")
    return width, height, found


def write_atlas(images: list[tuple[Image.Image, str]], out_path: Path) -> None:
    thumb_w, thumb_h = 640, 360
    cols, rows = 3, 5
    header = 96
    sheet = Image.new("RGB", (cols * thumb_w, header + rows * thumb_h), CARD)
    draw = ImageDraw.Draw(sheet)
    draw.text((26, 22), "FEATURE GEOMETRY ATLAS", font=FONT_TITLE, fill=TEXT)
    draw.text(
        (26, 66),
        "test_video.mov · one explanatory frame per engineered feature · gold = measured geometry",
        font=FONT_SMALL,
        fill=MUTED,
    )
    for index, (image, key) in enumerate(images):
        column, row = index % cols, index // cols
        thumb = image.copy()
        thumb.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        x = column * thumb_w + (thumb_w - thumb.width) // 2
        y = header + row * thumb_h + (thumb_h - thumb.height) // 2
        sheet.paste(thumb, (x, y))
        draw.rectangle(
            (column * thumb_w, header + row * thumb_h,
             (column + 1) * thumb_w - 1, header + (row + 1) * thumb_h - 1),
            outline=CARD_EDGE,
            width=1,
        )
    legend_x = 2 * thumb_w + 30
    legend_y = header + 4 * thumb_h + 58
    draw.text((legend_x, legend_y), "HOW TO READ", font=FONT_LABEL, fill=CYAN)
    draw.text((legend_x, legend_y + 30), "Gold: the measured geometry.", font=FONT_SMALL, fill=TEXT)
    draw.text((legend_x, legend_y + 54), "Cyan: the comparison segment or angle.", font=FONT_SMALL, fill=TEXT)
    draw.text((legend_x, legend_y + 78), "Dashed: horizontal/vertical guides.", font=FONT_SMALL, fill=TEXT)
    draw.text((legend_x, legend_y + 102), "Green/red: inside/outside target window.", font=FONT_SMALL, fill=TEXT)
    sheet.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    missing_times = [spec[0] for spec in SPECS if spec[0] not in VIEW_TIMES]
    if missing_times:
        raise SystemExit(f"Missing representative times for: {missing_times}")

    targets = sorted(set(VIEW_TIMES.values()))
    _width, _height, frames = capture_frames(args.video, targets, args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    images: list[tuple[Image.Image, str]] = []
    rows = []
    for index, spec in enumerate(SPECS, 1):
        key = spec[0]
        target = VIEW_TIMES[key]
        frame, landmarks, features, timestamp = frames[target]
        if not bool(features.get("full_body")):
            print(f"warning: {key} frame at {timestamp:.2f}s has no full body")
        image = render_feature(frame, landmarks, features, key, timestamp, index)
        path = args.out_dir / f"{index:02d}_{key}.jpg"
        image.save(path, quality=94)
        images.append((image, key))
        rows.append((spec[1], timestamp, features[key], path.name))

    atlas_path = args.out_dir / "feature_atlas.jpg"
    write_atlas(images, atlas_path)

    print(f"wrote {len(images)} feature diagrams to {args.out_dir}")
    print(f"wrote {atlas_path}")
    for label, timestamp, value, name in rows:
        print(f"  {name:38s} {timestamp:6.2f}s  {label}: {value:.3f}")


if __name__ == "__main__":
    main()
