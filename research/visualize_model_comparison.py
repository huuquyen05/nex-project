"""Render the Lite/Full/Heavy pose model comparison as a table image.

Reads research/model_comparison.json plus the downloaded task files and writes
docs/pose-model-comparison.png.

Run from the repository root:
    uv run python research/visualize_model_comparison.py
"""

from pathlib import Path

import json
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

data = json.load(open(f'{ROOT}/research/model_comparison.json'))['models']

BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
REG  = '/System/Library/Fonts/Supplemental/Arial.ttf'
MONO = '/System/Library/Fonts/SFNSMono.ttf'
def bold(n): return ImageFont.truetype(BOLD, n)
def reg(n):  return ImageFont.truetype(REG, n)
def mono(n): return ImageFont.truetype(MONO, n)

BG, PANEL = (5, 8, 13), (11, 21, 32)
CYAN, WHITE, MUTED, DIM = (105, 231, 246), (242, 251, 255), (154, 180, 189), (108, 131, 141)
PINK = (255, 107, 138)
LINE = (22, 40, 50)

def mb(path):
    return f'{os.path.getsize(path)/1048576:.1f} MB'
sizes = {k: mb(f'{ROOT}/web/public/models/pose_landmarker_{k}.task') for k in ('lite','full','heavy')}

L, F, H = data['lite'], data['full'], data['heavy']
base = L['average_inference_ms']
pct = lambda v: '100%' if abs(v - 1) < 1e-9 else f'{v*100:.2f}%'
ms  = lambda v: f'{v:.2f} ms'
cost = lambda v: f'{v/base:.2f}\u00d7'

ROWS = [
    ('Model file',                 sizes['lite'], sizes['full'], sizes['heavy']),
    ('Role',                       'research variant', 'app default', 'research reference'),
    ('Frames evaluated',           str(L['frames']), str(F['frames']), str(H['frames'])),
    ('Pose detected',              pct(L['pose_rate']), pct(F['pose_rate']), pct(H['pose_rate'])),
    ('Full body in view',          pct(L['full_body_rate']), pct(F['full_body_rate']), pct(H['full_body_rate'])),
    ('Pose match \u00b7 whole clip (2.5\u20137.2 s)',      pct(L['match_rate']), pct(F['match_rate']), pct(H['match_rate'])),
    ('Pose match \u00b7 stable window (4.4\u20136.4 s)',   pct(L['target_match_rate']), pct(F['target_match_rate']), pct(H['target_match_rate'])),
    ('Mean inference',             ms(L['average_inference_ms']), ms(F['average_inference_ms']), ms(H['average_inference_ms'])),
    ('p95 inference',              ms(L['p95_inference_ms']), ms(F['p95_inference_ms']), ms(H['p95_inference_ms'])),
    ('Cost vs Lite',               cost(L['average_inference_ms']), cost(F['average_inference_ms']), cost(H['average_inference_ms'])),
    ('Landmark disagreement vs Heavy \u00b7 whole clip',   f"{L['mean_landmark_difference_vs_heavy_torso']:.4f}", f"{F['mean_landmark_difference_vs_heavy_torso']:.4f}", f"{H['mean_landmark_difference_vs_heavy_torso']:.4f}"),
    ('Landmark disagreement vs Heavy \u00b7 stable window', f"{L['target_landmark_difference_vs_heavy_torso']:.4f}", f"{F['target_landmark_difference_vs_heavy_torso']:.4f}", f"{H['target_landmark_difference_vs_heavy_torso']:.4f}"),
]

W = 1700
MARGIN = 64
COL_METRIC = MARGIN
C_LITE, C_FULL, C_HEAVY = 990, 1252, 1514
FULL_BAND = (1122, 1382)

HEAD_TOP = 176
HEAD_H = 78
ROW_H = 48
TABLE_BOTTOM = HEAD_TOP + HEAD_H + ROW_H * len(ROWS)
FOOT_TOP = TABLE_BOTTOM + 34
H = FOOT_TOP + 96

img = Image.new('RGB', (W, H), BG)
d = ImageDraw.Draw(img)

d.text((MARGIN, 42), 'POSE MODEL COMPARISON', font=bold(36), fill=CYAN)
d.text((MARGIN, 92), 'Lite \u00b7 Full \u00b7 Heavy \u2014 same clip, same feature extractor, 113 frames',
       font=reg(20), fill=MUTED)
d.text((W - MARGIN, 100), 'research/model_comparison.json \u00b7 native Python CPU',
       font=reg(16), fill=DIM, anchor='rs')

# --- pass 1: zebra rows, dividers ---
for i in range(len(ROWS)):
    y = HEAD_TOP + HEAD_H + i * ROW_H
    if i % 2 == 1:
        d.rectangle([MARGIN, y, W - MARGIN, y + ROW_H], fill=(8, 15, 22))
    if i in (2, 5, 7, 10):
        d.line([(MARGIN, y), (W - MARGIN, y)], fill=(17, 31, 40), width=1)

# --- pass 2: highlighted FULL column ---
d.rectangle([FULL_BAND[0], HEAD_TOP - 10, FULL_BAND[1], TABLE_BOTTOM], fill=(13, 27, 38))
d.rectangle([FULL_BAND[0], HEAD_TOP - 10, FULL_BAND[0] + 3, TABLE_BOTTOM], fill=CYAN)

# --- pass 3: header ---
d.text((COL_METRIC, HEAD_TOP + 24), 'METRIC', font=bold(18), fill=DIM, anchor='lm')
d.text((C_LITE, HEAD_TOP + 26), 'LITE', font=bold(22), fill=MUTED, anchor='mm')
d.text((C_FULL, HEAD_TOP + 26), 'FULL', font=bold(22), fill=CYAN, anchor='mm')
d.text((C_HEAVY, HEAD_TOP + 26), 'HEAVY', font=bold(22), fill=MUTED, anchor='mm')

chip_w, chip_h = 108, 22
d.rounded_rectangle([C_FULL - chip_w / 2, HEAD_TOP + 48, C_FULL + chip_w / 2, HEAD_TOP + 48 + chip_h],
                    radius=11, fill=(18, 48, 60), outline=CYAN, width=1)
d.text((C_FULL, HEAD_TOP + 48 + chip_h / 2), 'APP DEFAULT', font=bold(11), fill=CYAN, anchor='mm')

d.line([(MARGIN, HEAD_TOP - 10), (W - MARGIN, HEAD_TOP - 10)], fill=LINE, width=2)
d.line([(MARGIN, HEAD_TOP + HEAD_H), (W - MARGIN, HEAD_TOP + HEAD_H)], fill=LINE, width=2)

# --- pass 4: rows ---
for i, (label, l, f, h) in enumerate(ROWS):
    y = HEAD_TOP + HEAD_H + i * ROW_H
    mid = y + ROW_H / 2
    value_font = reg(19) if label == 'Role' else mono(19)
    d.text((COL_METRIC, mid), label, font=reg(20), fill=(226, 238, 244), anchor='lm')
    d.text((C_LITE, mid), l, font=value_font, fill=(196, 212, 219), anchor='mm')
    d.text((C_FULL, mid), f, font=value_font, fill=WHITE, anchor='mm')
    d.text((C_HEAVY, mid), h, font=value_font, fill=(196, 212, 219), anchor='mm')

d.line([(MARGIN, TABLE_BOTTOM), (W - MARGIN, TABLE_BOTTOM)], fill=LINE, width=2)

d.text((MARGIN, FOOT_TOP), 'All three models match 100% of the stable window \u2014 the choice is cost versus landmark fidelity, not accuracy.',
       font=reg(18), fill=(176, 197, 206))
d.text((MARGIN, FOOT_TOP + 30), 'Heavy is the disagreement reference, not ground truth. Timings are native Python CPU, not browser WebAssembly.',
       font=reg(16), fill=DIM)

out = f'{ROOT}/docs/pose-model-comparison.png'
img.save(out, optimize=True)
print('saved', out, img.size)