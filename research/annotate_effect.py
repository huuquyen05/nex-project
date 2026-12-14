"""Annotate an effect keyframe with the layers it is built from.

Draws numbered callouts over a still taken mid-effect and appends a legend band
mapping each callout to its layer in web/src/effect/layers.ts.

Run from the repository root:
    uv run python research/annotate_effect.py

Reads research/effect_keyframe.jpg (a generated still) and writes
docs/effect-layers.png.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent

SRC = ROOT / "research" / "effect_keyframe.jpg"
OUT = ROOT / "docs" / "effect-layers.png"
S = 2  # upscale factor

BG      = (5, 8, 13)
CYAN    = (105, 231, 246)
PINK    = (255, 107, 138)
WHITE   = (242, 251, 255)
MUTED   = (154, 180, 189)

BOLD  = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
REG   = '/System/Library/Fonts/Supplemental/Arial.ttf'
def bold(n): return ImageFont.truetype(BOLD, n)
def reg(n):  return ImageFont.truetype(REG, n)

im = Image.open(SRC).convert('RGB')
im = im.resize((im.width * S, im.height * S), Image.LANCZOS)
W, H = im.size

# (number, target, badge, label_dy, label, align)
CALLOUTS = [
    (1, (92, 152),  (92, 96),   22, 'wash + grade',  'center'),
    (2, (742, 84),  (806, 60),  26, 'title (DOM)',   'center'),
    (3, (232, 296), (150, 300), 24, 'beams ×18',     'center'),
    (4, (348, 262), (296, 196), 24, 'red afterimages','center'),
    (5, (508, 292), (404, 180), 24, 'person cutout', 'center'),
    (6, (611, 272), (694, 330), 24, 'particles',     'center'),
    (7, (622, 548), (800, 508), 24, 'sigil + rings', 'center'),
]

draw = ImageDraw.Draw(im)
R = 17
LABEL_FONT = bold(23)

for num, (tx, ty), (bx, by), dy, label, align in CALLOUTS:
    tx, ty, bx, by = tx * S, ty * S, bx * S, by * S
    # leader line from badge edge toward the target
    dx, dyy = tx - bx, ty - by
    dist = max((dx * dx + dyy * dyy) ** 0.5, 1)
    ux, uy = dx / dist, dyy / dist
    draw.line([(bx + ux * R, by + uy * R), (tx - ux * 9, ty - uy * 9)],
              fill=(255, 255, 255, 200), width=2)
    # hairline halo so the line reads on bright pixels
    draw.line([(bx + ux * R, by + uy * R), (tx - ux * 9, ty - uy * 9)],
              fill=(5, 8, 13), width=5)
    draw.line([(bx + ux * R, by + uy * R), (tx - ux * 9, ty - uy * 9)],
              fill=(255, 255, 255), width=2)
    # target dot
    draw.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], fill=CYAN, outline=(5, 8, 13), width=2)
    # badge
    draw.ellipse([bx - R, by - R, bx + R, by + R], fill=CYAN, outline=(5, 8, 13), width=3)
    nf = bold(20)
    tw = draw.textlength(str(num), font=nf)
    draw.text((bx - tw / 2, by - 13), str(num), font=nf, fill=(6, 18, 26))
    # label
    ly = by + R + 6
    tw = draw.textlength(label, font=LABEL_FONT)
    lx = bx - tw / 2 if align == 'center' else bx
    draw.text((lx, ly), label, font=LABEL_FONT, fill=WHITE,
              stroke_width=4, stroke_fill=(4, 9, 14))

# ---------------- legend band ----------------
PANEL = 404
out = Image.new('RGB', (W, H + PANEL), BG)
out.paste(im, (0, 0))
d = ImageDraw.Draw(out)

y0 = H
d.line([(0, y0), (W, y0)], fill=(28, 52, 64), width=2)
d.text((52, y0 + 34), 'EFFECT COMPOSITING — LAYER CALLOUTS',
       font=bold(30), fill=CYAN)
d.text((52, y0 + 76),
       'Mid-effect frame of the 3.6 s timeline · canvas layers drawn back to front · 1280×720 render',
       font=reg(21), fill=MUTED)

ENTRIES = [
    (1, 'Blue wash + grade', 'full-frame colour grade, radial glow and vignette'),
    (2, 'Title treatment', 'title card — DOM overlay, not canvas'),
    (3, 'Beams', '18 additive vertical light columns, 0.8–3.2 px wide'),
    (4, 'Red afterimages', 'two tinted cutouts at ±0.86 body widths, flickering'),
    (5, 'Person cutout', 'frozen frame masked over a human-erased plate'),
    (6, 'Particles', '130 sparks/motes + 28 falling shards, seeded'),
    (7, 'Floor sigil + rings', 'two counter-rotating sigil passes, stroked rings'),
]

COL_X = [52, 1096]
ROW_H = 58
TOP = y0 + 128
for i, (num, head, desc) in enumerate(ENTRIES):
    col, row = divmod(i, 4)
    x = COL_X[col]
    y = TOP + row * ROW_H
    d.ellipse([x, y, x + 30, y + 30], fill=CYAN)
    tw = d.textlength(str(num), font=bold(18))
    d.text((x + 15 - tw / 2, y + 5), str(num), font=bold(18), fill=(6, 18, 26))
    d.text((x + 44, y + 2), head, font=bold(22), fill=WHITE)
    hw = d.textlength(head, font=bold(22))
    d.text((x + 44 + hw + 12, y + 4), f'— {desc}', font=reg(19), fill=MUTED)

d.text((52, y0 + 360),
       'Not visible in this still: impact flash (0–0.16 s), glitch bars (0–0.34 s), skeleton overlay (Pose toggle off).',
       font=reg(19), fill=(120, 145, 154))

out.save(OUT, optimize=True)
print('saved', OUT, out.size)