"""Render the four sprites that cutout.ts builds from one frozen frame.

Freezes a frame from the reference clip, runs Pose Landmarker Full for the
segmentation mask, then replicates the canvas compositing of
web/src/effect/cutout.ts: person, red afterimage, glow, and the human-erased
plate. Writes a labelled panel to docs/effect-cutout.png.

Run from the repository root:
    uv run python research/cutout_demo.py
"""

from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parent.parent

VIDEO = ROOT / "97bd9605992369326a8d9adf1513092d.mov"
MODEL = ROOT / "web" / "public" / "models" / "pose_landmarker_full.task"
OUT = ROOT / "docs" / "effect-cutout.png"
CW, CH = 1280, 720
T = 3.1

# ---- 1. freeze the frame, as the canvas sees it ----
cap = cv2.VideoCapture(str(VIDEO))
cap.set(cv2.CAP_PROP_POS_FRAMES, int(T * cap.get(cv2.CAP_PROP_FPS)))
ok, bgr = cap.read(); cap.release()
assert ok
rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

opts = vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
    running_mode=vision.RunningMode.VIDEO, num_poses=1, output_segmentation_masks=True)
with vision.PoseLandmarker.create_from_options(opts) as lm:
    res = lm.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_full), int(T * 1000))
mask_full = np.squeeze(res.segmentation_masks[0].numpy_view()).astype(np.float32)

# cover-fit + mirror, exactly like getViewTransform()/drawVideoTo()
h, w = rgb_full.shape[:2]
scale = max(CW / w, CH / h)
sw, sh = int(round(w * scale)), int(round(h * scale))
frame = cv2.resize(rgb_full, (sw, sh), interpolation=cv2.INTER_AREA)
mask  = cv2.resize(mask_full, (sw, sh), interpolation=cv2.INTER_LINEAR)
x0, y0 = (sw - CW) // 2, (sh - CH) // 2
frame = frame[y0:y0+CH, x0:x0+CW][:, ::-1]
mask  = mask[y0:y0+CH, x0:x0+CW][:, ::-1]

m = mask[..., None].astype(np.float32)
f = frame.astype(np.float32)

# ---- 2. person: destination-in ----
person_rgb, person_a = f, m

# ---- 3. red: source-atop with a vertical gradient ----
ys = np.linspace(0, 1, CH, dtype=np.float32)[:, None]        # (CH, 1)
stops = [(0.0, (255, 58, 100), 0.90), (0.4, (212, 8, 56), 0.94), (1.0, (93, 0, 25), 0.96)]
tint = np.zeros((CH, 3), np.float32); ta = np.zeros((CH, 1), np.float32)
for (p0, c0, a0), (p1, c1, a1) in zip(stops, stops[1:]):
    seg = (ys >= p0) & (ys <= p1)
    t = np.clip((ys - p0) / (p1 - p0), 0, 1)
    tint = np.where(seg, np.array(c0, np.float32) * (1 - t) + np.array(c1, np.float32) * t, tint)
    ta   = np.where(seg, a0 * (1 - t) + a1 * t, ta)
tint = tint[:, None, :]; ta = ta[:, None, :]                  # (CH, 1, 3) / (CH, 1, 1)
red_rgb = tint * ta + f * (1 - ta)
red_a = m

# ---- 4. glow: blur(13px) of red, then source-atop rgba(255,20,65,.35) ----
def blur_rgba(rgb, a, r):
    pre = rgb * a
    p = Image.fromarray(np.dstack([pre, a[..., 0] * 255]).astype(np.uint8), 'RGBA')
    p = p.filter(ImageFilter.GaussianBlur(r))
    arr = np.asarray(p).astype(np.float32)
    ba = arr[..., 3:4] / 255.0
    brgb = np.divide(arr[..., :3], np.maximum(ba, 1e-4))
    return np.clip(brgb, 0, 255), np.clip(ba, 0, 1)

b_rgb, b_a = blur_rgba(red_rgb, red_a, 13)
glow_rgb = np.array([255, 20, 65], np.float32) * 0.35 + b_rgb * 0.65
glow_a = b_a

# ---- 5. plate: destination-out mask, then destination-over #061a44 ----
fill = np.array([6, 26, 68], np.float32)
plate_rgb = f * (1 - m) + fill * m
plate = np.clip(plate_rgb, 0, 255).astype(np.uint8)

# ---------------- compose ----------------
BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
REG  = '/System/Library/Fonts/Supplemental/Arial.ttf'
def bold(n): return ImageFont.truetype(BOLD, n)
def reg(n):  return ImageFont.truetype(REG, n)

TW, TH = 600, 338
def checker(w, h, s=22):
    yy, xx = np.mgrid[0:h, 0:w]
    c = ((yy // s + xx // s) % 2).astype(bool)
    out = np.where(c[..., None], np.array([30, 36, 44], np.uint8), np.array([22, 27, 33], np.uint8))
    return out

CHK = checker(CW, CH).astype(np.float32)
def over(rgb, a):
    return np.clip(rgb * a + CHK * (1 - a), 0, 255).astype(np.uint8)

tiles = [
    (frame, '1 · frozen frame', 'the canvas frame at the trigger instant'),
    (np.repeat((mask[..., None] * 255).astype(np.uint8), 3, axis=2), '2 · segmentation mask', 'Pose Landmarker Full · 0–1 alpha'),
    (over(person_rgb, person_a), '3 · person', 'frame × mask — destination-in'),
    (over(red_rgb, red_a), '4 · red', 'person + red gradient — source-atop'),
    (over(glow_rgb, glow_a), '5 · glow', 'blur(13 px) of red — lighter'),
    (plate, '6 · plate', 'frame - person + #061a44 — destination-out'),
]

MARGIN, GAP, CAPH, ROWGAP = 40, 28, 46, 40
W = MARGIN * 2 + TW * 3 + GAP * 2
HEAD = 118
H = HEAD + (TH + CAPH) * 2 + ROWGAP + 92
canvas = Image.new('RGB', (W, H), (5, 8, 13))
d = ImageDraw.Draw(canvas)
CYAN, WHITE, MUTED = (105, 231, 246), (242, 251, 255), (150, 178, 188)

d.text((MARGIN, 30), 'EFFECT CUTOUT — one frozen frame becomes four sprites', font=bold(31), fill=CYAN)
d.text((MARGIN, 74), 'Replicates web/src/effect/cutout.ts · Pose Landmarker Full · 1280×720 canvas · t = 3.1 s, before the effect triggers',
       font=reg(20), fill=MUTED)

for i, (img, label, desc) in enumerate(tiles):
    col, row = i % 3, i // 3
    x = MARGIN + col * (TW + GAP)
    y = HEAD + row * (TH + CAPH + ROWGAP)
    tile = Image.fromarray(img).resize((TW, TH), Image.LANCZOS)
    canvas.paste(tile, (x, y))
    d.rectangle([x, y, x + TW, y + TH], outline=(30, 56, 68), width=2)
    d.text((x, y + TH + 8), label, font=bold(21), fill=WHITE)
    d.text((x, y + TH + 30), desc, font=reg(17), fill=MUTED)

d.text((MARGIN, H - 74),
       'The plate erases the human so the white sigil can be drawn behind them;',
       font=reg(19), fill=(170, 195, 205))
d.text((MARGIN, H - 48),
       'the person, red copies and glow are then composited back on top.',
       font=reg(19), fill=(170, 195, 205))

canvas.save(OUT, optimize=True)
print('saved', OUT, canvas.size, 'mask coverage', round(float(m.mean()), 4))