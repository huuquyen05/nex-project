"""Replay the effect pipeline one draw pass at a time.

Reimplements the ten layers of web/src/effect/layers.ts on a frozen frame and
writes a contact sheet showing the composite after each pass, so every layer's
contribution is visible against the one beneath it.

Run from the repository root:
    uv run python research/visualize_effect_layers.py

Reads the reference clip and web/public/models/pose_landmarker_full.task and
writes docs/effect-draw-steps.png.
"""

from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent

W, H = 1280, 720
T = 0.28                      # elapsed seconds, so the impact step is still live
SEED = 1000

# ---------- rng ----------
def imul32(a, b): return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) & 0xFFFFFFFF
def mulberry32(seed):
    v = seed & 0xFFFFFFFF
    def nxt():
        nonlocal v
        v = (v + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul32(v ^ (v >> 15), v | 1)
        t = (t ^ ((t + imul32(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return nxt

def clamp01(x): return max(0.0, min(1.0, x))
def smoothstep(e0, e1, x):
    if e0 == e1: return 0.0 if x < e0 else 1.0
    t = clamp01((x - e0) / (e1 - e0)); return t * t * (3 - 2 * t)
def envelope(t, a, b, c, d): return smoothstep(a, b, t) * (1 - smoothstep(c, d, t))
def ease_out_cubic(x): return 1 - (1 - clamp01(x)) ** 3
def dist(a, b): return float(np.hypot(a[0]-b[0], a[1]-b[1]))
def mid(a, b): return ((a[0]+b[0])/2, (a[1]+b[1])/2)

# ---------- source frame ----------
cap = cv2.VideoCapture(f'{ROOT}/97bd9605992369326a8d9adf1513092d.mov')
cap.set(cv2.CAP_PROP_POS_FRAMES, int(3.1 * cap.get(cv2.CAP_PROP_FPS)))
ok, bgr = cap.read(); cap.release(); assert ok
rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

opts = vision.PoseLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=f'{ROOT}/web/public/models/pose_landmarker_full.task'),
    running_mode=vision.RunningMode.VIDEO, num_poses=1, output_segmentation_masks=True)
with vision.PoseLandmarker.create_from_options(opts) as lm:
    res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_full), 3100)
lms = res.pose_landmarks[0]
mask_full = np.squeeze(res.segmentation_masks[0].numpy_view()).astype(np.float32)

h, w = rgb_full.shape[:2]
scale = max(W / w, H / h)
sw, sh = int(round(w * scale)), int(round(h * scale))
frame = cv2.resize(rgb_full, (sw, sh), interpolation=cv2.INTER_AREA)
mask = cv2.resize(mask_full, (sw, sh), interpolation=cv2.INTER_LINEAR)
x0, y0 = (sw - W) // 2, (sh - H) // 2
frame = frame[y0:y0+H, x0:x0+W][:, ::-1]
mask = mask[y0:y0+H, x0:x0+W][:, ::-1]

# view transform (mirrored), for landmarks
view_dx, view_dy = (W - sw) / 2, (H - sh) / 2
P = [(W - (view_dx + l.x * sw), view_dy + l.y * sh) for l in lms]
m = mask[..., None]
f = frame.astype(np.float32)

# ---------- blending ----------
def blend(canvas, layer, mode='over', opacity=1.0):
    a = np.asarray(layer, np.float32)
    rgb, alpha = a[..., :3], (a[..., 3:4] / 255.0) * opacity
    if mode == 'over':
        return np.clip(rgb * alpha + canvas * (1 - alpha), 0, 255)
    return np.clip(canvas + rgb * alpha, 0, 255)

def blank(): return Image.new('RGBA', (W, H), (0, 0, 0, 0))
def flat(color, alpha):
    return Image.new('RGBA', (W, H), (*color, int(round(clamp01(alpha) * 255))))

def radial(cx, cy, r0, r1, stops, squash=1.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + ((yy - cy) / squash) ** 2)
    t = np.clip((d - r0) / max(r1 - r0, 1e-6), 0, 1)
    rgb = np.zeros((H, W, 3), np.float32); al = np.zeros((H, W), np.float32)
    for (o0, c0, a0), (o1, c1, a1) in zip(stops, stops[1:]):
        sel = (t >= o0) & (t <= o1)
        fsel = np.clip((t - o0) / max(o1 - o0, 1e-6), 0, 1)[..., None]
        rgb[sel] = np.array(c0, np.float32) * (1 - fsel[sel]) + np.array(c1, np.float32) * fsel[sel]
        al[sel] = a0 * (1 - fsel[sel, 0]) + a1 * fsel[sel, 0]
    out = np.dstack([rgb, al * 255]).astype(np.uint8)
    return Image.fromarray(out, 'RGBA')

# ---------- sprites ----------
person = Image.fromarray(np.dstack([f, m[..., 0] * 255]).astype(np.uint8), 'RGBA')

ys = np.linspace(0, 1, H, dtype=np.float32)[:, None]
tint = np.zeros((H, 3), np.float32); ta = np.zeros((H, 1), np.float32)
for (p0, c0, a0), (p1, c1, a1) in zip(
        [(0.0, (255, 58, 100), 0.90), (0.4, (212, 8, 56), 0.94), (1.0, (93, 0, 25), 0.96)],
        [(0.4, (212, 8, 56), 0.94), (1.0, (93, 0, 25), 0.96)]):
    sel = (ys >= p0) & (ys <= p1)
    k = np.clip((ys - p0) / (p1 - p0), 0, 1)
    tint = np.where(sel, np.array(c0, np.float32) * (1 - k) + np.array(c1, np.float32) * k, tint)
    ta = np.where(sel, a0 * (1 - k) + a1 * k, ta)
tint = tint[:, None, :]; ta = ta[:, None, :]
red_rgb = tint * ta + f * (1 - ta)
red = Image.fromarray(np.dstack([red_rgb, m[..., 0] * 255]).astype(np.uint8), 'RGBA')

pre = (red_rgb * m) 
gp = Image.fromarray(np.dstack([pre, m[..., 0] * 255]).astype(np.uint8), 'RGBA').filter(ImageFilter.GaussianBlur(13))
garr = np.asarray(gp, np.float32)
ga = garr[..., 3:4] / 255.0
grgb = np.clip(np.divide(garr[..., :3], np.maximum(ga, 1e-4)), 0, 255)
glow_rgb = np.array([255, 20, 65], np.float32) * 0.35 + grgb * 0.65
glow = Image.fromarray(np.dstack([glow_rgb, np.clip(ga[..., 0], 0, 1) * 255]).astype(np.uint8), 'RGBA')

fillc = np.array([6, 26, 68], np.float32)
plate_rgb = f * (1 - m) + fillc * m
plate = np.clip(plate_rgb, 0, 255).astype(np.float32)

# ---------- anchor ----------
LS, RS = P[11], P[12]; LH, RH = P[23], P[24]
LA, RA = P[27], P[28]
shoulder_mid, hip_mid = mid(LS, RS), mid(LH, RH)
torso = dist(shoulder_mid, hip_mid)
stance = dist(LA, RA)
feet = [P[29], P[30], P[31], P[32]]
toe_span = dist(P[31], P[32])
center = (sum(p[0] for p in feet) / 4, sum(p[1] for p in feet) / 4)
radius = toe_span * 1.5
body_width = stance * 1.12
body_center = mid(shoulder_mid, hip_mid)
raised_wrist = P[15]

# ---------- seeded field ----------
rnd = mulberry32(SEED)
beams = []
for i in range(18):
    beams.append(dict(offset=(rnd()-0.5)*stance*2.9 + (-1 if i % 2 == 0 else 1)*18,
                      width=0.8+rnd()*2.4, phase=rnd()*720, speed=50+rnd()*170,
                      color=(115,240,255) if rnd() < 0.7 else (255,115,151)))
bars = []
for _ in range(7):
    bars.append(dict(y=rnd()*H, height=2+rnd()*18, offset=(rnd()-0.5)*24,
                     color=(105,231,246) if rnd() < 0.55 else (255,118,148)))

prnd = mulberry32(SEED)
anchors = [raised_wrist, LA, RA, hip_mid, shoulder_mid]
particles = []
for _ in range(130):
    anc = anchors[int(prnd()*len(anchors))]
    ang = prnd()*np.pi*2; spd = 20+prnd()*150
    kind = 'spark' if prnd() < 0.68 else 'mote'
    particles.append(dict(x=anc[0]+(prnd()-0.5)*48, y=anc[1]+(prnd()-0.5)*36,
                          vx=np.cos(ang)*spd, vy=np.sin(ang)*spd-42,
                          size=1.2+prnd()*2.8, life=0.45+prnd()*1.3, delay=prnd()*1.9,
                          angle=prnd()*np.pi*2, spin=(prnd()-0.5)*7,
                          kind=kind,
                          color=[(201,251,255),(105,231,246),(255,255,255),(255,140,164),(255,211,107)][int(prnd()*5)]))
for _ in range(28):
    px = W*(0.25+prnd()*0.5)
    particles.append(dict(x=px, y=-20-prnd()*H*0.4, vx=(prnd()-0.5)*10, vy=90+prnd()*90,
                          size=1+prnd()*2.2, life=1.4+prnd()*1.4, delay=0.2+prnd()*1.8,
                          angle=prnd()*np.pi, spin=(prnd()-0.5)*2, kind='shard',
                          color=(183,248,255) if prnd() < 0.55 else (255,158,180)))

# ---------- sigil texture ----------
def sigil_texture():
    S, C = 1024, 512
    img = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(img)
    for r, w, a in [(478, 6.5, 0.95), (390, 3.4, 0.8), (258, 2.6, 0.68), (148, 2.2, 0.58)]:
        d.ellipse([C-r-w/2, C-r-w/2, C+r+w/2, C+r+w/2], outline=(255,255,255,int(a*255)), width=max(1, round(w)))
    for i in range(24):
        ang = i/24*2*np.pi; inner = 430 if i % 2 == 0 else 446; a = 0.54 if i % 2 == 0 else 0.32
        d.line([(C+np.cos(ang)*inner, C+np.sin(ang)*inner), (C+np.cos(ang)*466, C+np.sin(ang)*466)],
               fill=(255,255,255,int(a*255)), width=2)
    hexa = [(C+np.cos(-np.pi/2+i/6*2*np.pi)*322, C+np.sin(-np.pi/2+i/6*2*np.pi)*322) for i in range(6)]
    d.line(hexa+[hexa[0]], fill=(255,255,255,int(0.62*255)), width=2)
    for i in range(12):
        ang = i/12*2*np.pi
        d.line([(C+np.cos(ang)*154, C+np.sin(ang)*154), (C+np.cos(ang)*252, C+np.sin(ang)*252)],
               fill=(255,255,255,int(0.62*255)), width=2)
    d.ellipse([C-36, C-36, C+36, C+36], outline=(255,255,255,int(0.78*255)), width=2)
    d.line([(C-19, C), (C+19, C)], fill=(255,255,255,int(0.78*255)), width=2)
    return img

SIGIL = sigil_texture()

def draw_sigil(c, cx, cy, r, rot, alpha):
    tex = SIGIL.rotate(-np.degrees(rot), resample=Image.BICUBIC, center=(512, 512))
    sq = tex.resize((max(1, int(2*r)), max(1, int(2*r*0.3))), Image.LANCZOS)
    layer = blank(); layer.paste(sq, (int(cx-r), int(cy-r*0.3)), sq)
    return blend(c, layer, 'over', alpha)

def shifted(img, dx):
    out = blank(); out.paste(img, (int(dx), 0)); return out

# ---------- layers ----------
def draw_grade(c, t):
    s = envelope(t, 0, 0.2, 3.15, 3.6)
    c = blend(c, flat((2,4,12), 0.46*s), 'over')
    c = blend(c, radial(body_center[0], body_center[1], 0, W*0.5,
                        [(0,(71,238,255),0.08*s),(0.45,(255,23,69),0.05*s),(1,(1,3,10),0)]), 'over')
    c = blend(c, radial(body_center[0], H*0.44, H*0.18, W*0.72,
                        [(0,(0,0,0),0),(1,(1,1,7),0.65*s)]), 'over')
    return c

def draw_wash(c, t):
    return blend(c, flat((8,43,154), 0.62*envelope(t, 0.02, 0.18, 3.1, 3.55)), 'over')

def draw_floor(c, t):
    s = envelope(t, 0.08, 0.34, 2.95, 3.55)
    grow = 0.72 + 0.28*ease_out_cubic(t/0.5); r = radius*grow
    c = blend(c, radial(center[0], center[1], 0, r*1.35,
                        [(0,(210,232,255),0.1*s),(0.56,(210,232,255),0.035*s),(1,(0,0,0),0)], squash=0.3), 'lighter')
    c = draw_sigil(c, center[0], center[1], r, 0.2 + t*0.26, 0.92*s)
    c = draw_sigil(c, center[0], center[1], r*0.7, -0.4 - t*0.44, 0.64*s)
    lyr = blank(); d = ImageDraw.Draw(lyr)
    d.ellipse([center[0]-r, center[1]-r*0.3, center[0]+r, center[1]+r*0.3],
              outline=(245,250,255,255), width=3)
    d.arc([center[0]-r*1.13, center[1]-r*1.13*0.3, center[0]+r*1.13, center[1]+r*1.13*0.3],
          np.degrees(t*0.4), np.degrees(t*0.4 + np.pi*1.25), fill=(245,250,255,int(0.42/0.9*255)), width=2)
    c = blend(c, lyr, 'over', s*0.9)
    return c

def draw_afterimages(c, t):
    spread = ease_out_cubic(t/0.65)
    flicker = 0.82 + 0.1*np.sin(t*61) + 0.06*np.sin(t*133)
    a = envelope(t, 0.06, 0.28, 2.7, 3.4)*flicker
    off = body_width*0.86*spread; sway = np.sin(t*3.7)*4
    for direction in (-1, 1):
        x = direction*off + sway
        c = blend(c, shifted(glow, x), 'lighter', a*0.34)
        c = blend(c, shifted(red, x), 'over', min(1, a*1.1))
    return blend(c, glow, 'lighter', a*0.08)

def draw_person(c, t):
    return blend(c, person, 'over')

def draw_shockwaves(c, t):
    lyr = blank(); d = ImageDraw.Draw(lyr)
    for i, delay in enumerate([0, 0.2, 0.4]):
        age = t - delay
        if age < 0 or age > 1.25: continue
        p = age/1.25; rr = radius*(0.42 + p*2.15); a = (1-p)**2*(0.42 - i*0.08)
        if a <= 0: continue
        col = (255,140,164) if i == 1 else (170,250,255)
        d.ellipse([center[0]-rr, center[1]-rr*0.3, center[0]+rr, center[1]+rr*0.3],
                  outline=(*col, int(min(1, a)*255)), width=max(1, round(1.4+(1-p)*2.2)))
    ap = clamp01(t/1.1)
    if t < 1.1:
        rr = 60 + ap*260
        d.ellipse([body_center[0]-rr, body_center[1]-rr, body_center[0]+rr, body_center[1]+rr],
                  outline=(205,251,255,int((1-ap)*0.22*255)), width=2)
    return blend(c, lyr, 'lighter')

def draw_beams(c, t):
    fade = envelope(t, 0.12, 0.3, 2.7, 3.4)
    if fade <= 0: return c
    for b in beams:
        x = body_center[0] + b['offset']
        a = fade*(0.15 + 0.2*abs(np.sin(t*1.8 + b['phase'])))
        col = np.array(b['color'], np.float32)
        colimg = np.zeros((H, 1, 4), np.float32)
        ys_ = np.linspace(0, 1, H)
        al = np.interp(ys_, [0, 0.22, 0.64, 1], [0, a, a*0.4, 0])
        colimg[:, 0, :3] = col; colimg[:, 0, 3] = al * 255
        strip = Image.fromarray(np.repeat(colimg.astype(np.uint8), max(1, int(round(b['width']))), axis=1), 'RGBA')
        lyr = blank(); lyr.paste(strip, (int(x), 0))
        c = blend(c, lyr, 'lighter')
    return c

def draw_particle_field(c, t):
    lyr = blank(); d = ImageDraw.Draw(lyr)
    for p in particles:
        age = t - p['delay']
        if age <= 0 or age >= p['life']: continue
        prog = age/p['life']
        x = p['x'] + p['vx']*age; y = p['y'] + p['vy']*age + 58*age*age
        a = np.sin(prog*np.pi)*0.8
        if a <= 0: continue
        col = (*p['color'], int(a*255))
        if p['kind'] == 'spark':
            d.line([(x, y), (x - p['vx']*0.035, y - p['vy']*0.035)], fill=col, width=max(1, int(p['size']*0.75)))
        elif p['kind'] == 'mote':
            ang = p['angle'] + age*p['spin']; s = p['size']
            ca, sa = np.cos(ang), np.sin(ang)
            pts = [(x + ca*dx - sa*dy, y + sa*dx + ca*dy)
                   for dx, dy in [(-s, -s*0.35), (s, -s*0.35), (s, s*0.35), (-s, s*0.35)]]
            d.polygon(pts, fill=col)
        else:
            d.line([(x, y), (x + 1, y + p['size']*5)], fill=col, width=max(1, int(p['size']*0.55)))
    return blend(c, lyr, 'lighter')

def draw_impact(c, t, reduced=False):
    if t < 0.16:
        c = blend(c, flat((235,254,255), ((1-t/0.16)**2)*(0.12 if reduced else 0.46)), 'over')
    if t < 0.34 and not reduced:
        lyr = blank(); d = ImageDraw.Draw(lyr); a = 1 - t/0.34
        for b in bars:
            d.rectangle([b['offset'], b['y'], b['offset']+W, b['y']+b['height']],
                        fill=(*b['color'], int(min(1, a*0.26)*255)))
        c = blend(c, lyr, 'lighter')
    if t < 0.45:
        lyr = blank(); d = ImageDraw.Draw(lyr); burst = 1 - t/0.45
        for i in range(20):
            ang = i/20*2*np.pi + t*2
            inner = 24 + t*110; outer = inner + 55 + (i % 3)*34
            d.line([(body_center[0]+np.cos(ang)*inner, body_center[1]+np.sin(ang)*inner),
                    (body_center[0]+np.cos(ang)*outer, body_center[1]+np.sin(ang)*outer)],
                   fill=(190,252,255,int(min(1, burst*0.5)*255)), width=2)
        c = blend(c, lyr, 'lighter')
    return c

CONNECTIONS = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),
               (25,27),(24,26),(26,28),(27,29),(29,31),(27,31),(28,30),(30,32),(28,32)]
def draw_overlay(c, t):
    lyr = blank(); d = ImageDraw.Draw(lyr)
    for col, w in [((2,8,12,191), 6), ((105,231,246,229), 2)]:
        for a_, b_ in CONNECTIONS:
            d.line([P[a_], P[b_]], fill=col, width=w)
    for i in range(11, 33):
        x, y = P[i]
        d.ellipse([x-3.2, y-3.2, x+3.2, y+3.2], fill=(242,251,255,255), outline=(2,8,12,204), width=2)
    return blend(c, lyr, 'over')

STEPS = [
    ('drawGrade', 'colour grade · radial glow · vignette', draw_grade),
    ('drawBackgroundWash', 'blue flood over the whole frame', draw_wash),
    ('drawFloor', 'sigil ×2 · floor glow · stroked rings', draw_floor),
    ('drawAfterimages', 'red copies ±0.86 body widths', draw_afterimages),
    ('drawPerson', 'the masked human, over the sigil', draw_person),
    ('drawShockwaves', 'three expanding floor rings + air ring', draw_shockwaves),
    ('drawBeams', '18 additive light columns', draw_beams),
    ('drawParticleField', '130 sparks/motes + 28 shards', draw_particle_field),
    ('drawImpact', 'flash · glitch bars · burst rays', None),
    ('drawPoseOverlay', 'optional skeleton', None),
]



def apply(name, c, t):
    if name == 'drawImpact': return draw_impact(c, t)
    if name == 'drawPoseOverlay': return draw_overlay(c, t)
    return {n: fn for n, _, fn in STEPS}[name](c, t)

# cumulative: every tile keeps everything drawn before it
TILES = [('00 \u00b7 plate', 'human-erased base, drawn once by renderEffect', Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8)))]
cum = plate.copy()
for i, (name, desc, _) in enumerate(STEPS):
    t_layer = 0.06 if name == 'drawImpact' else 0.5
    cum = apply(name, cum, t_layer)
    note = '   \u00b7 impact shown at its peak, t = 0.06 s' if name == 'drawImpact' else ''
    TILES.append((f'{i+1:02d} \u00b7 {name}', desc + note,
                  Image.fromarray(np.clip(cum, 0, 255).astype(np.uint8))))
TILES[-1][2].save('/tmp/demo/final.png')

# ---------- contact sheet ----------
from PIL import ImageFont
BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
REG  = '/System/Library/Fonts/Supplemental/Arial.ttf'
def bold(n): return ImageFont.truetype(BOLD, n)
def reg(n):  return ImageFont.truetype(REG, n)

TW, TH = 600, 338
COLS, ROWS = 4, 3
GAP, PAD = 22, 28
HEAD, CAP = 152, 62
SHEET_W = PAD*2 + COLS*TW + (COLS-1)*GAP
SHEET_H = HEAD + ROWS*(TH + CAP) + (ROWS-1)*GAP + 78

sheet = Image.new('RGB', (SHEET_W, SHEET_H), (5, 8, 13))
d = ImageDraw.Draw(sheet)
CYAN, WHITE, MUTED, DIM = (105, 231, 246), (242, 251, 255), (154, 180, 189), (108, 131, 141)

d.text((PAD, 30), 'EFFECT PIPELINE \u2014 drawn step by step', font=bold(34), fill=CYAN)
d.text((PAD, 78), 'Each tile adds one more layer on top of the previous one, at t = 0.5 s unless noted',
       font=reg(19), fill=MUTED)
d.text((SHEET_W - PAD, 84), 'web/src/effect/layers.ts', font=reg(16), fill=DIM, anchor='rs')

for i, (label, desc, img) in enumerate(TILES):
    col, row = i % COLS, i // COLS
    x = PAD + col*(TW + GAP)
    y = HEAD + row*(TH + CAP + GAP)
    sheet.paste(img.resize((TW, TH), Image.LANCZOS), (x, y))
    d.rectangle([x, y, x+TW, y+TH], outline=(30, 56, 68), width=2)
    d.text((x, y+TH+9), label, font=bold(19), fill=CYAN if label.startswith('00') else WHITE)
    d.text((x, y+TH+33), desc, font=reg(15), fill=MUTED)

nx = PAD + 3*(TW + GAP)
ny = HEAD + 2*(TH + CAP + GAP)
d.rounded_rectangle([nx, ny, nx + TW, ny + TH], radius=8, fill=(9, 17, 25), outline=(30, 56, 68), width=2)
d.text((nx + 26, ny + 22), 'HOW TO READ THIS', font=bold(17), fill=CYAN)
notes = [
    ('source-over', 'paints over what is beneath'),
    ('lighter', 'adds light, so overlaps glow'),
    ('envelope(t, in0, in1, out0, out1)', 'each layer\u2019s fade window'),
    ('plate', 'the human-erased frame, drawn once before 01'),
    ('EFFECT_LAYERS order', 'the compositing contract'),
]
for i, (k, v) in enumerate(notes):
    yy = ny + 60 + i*46
    d.text((nx + 26, yy), k, font=bold(15), fill=WHITE)
    d.text((nx + 26, yy + 19), v, font=reg(14), fill=MUTED)

d.text((PAD, SHEET_H - 46),
       'Segmentation and landmarks from the Full model \u00b7 the skeleton is optional (Pose on/off) \u00b7 values are the real pipeline maths, replayed outside the browser',
       font=reg(16), fill=DIM)

out = f'{ROOT}/docs/effect-draw-steps.png'
sheet.save(out, optimize=True)
print('saved', out, sheet.size)