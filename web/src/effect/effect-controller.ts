import { createCutoutSprite, type CutoutSprite } from './cutout';
import { ParticleField } from './particles';
import { createSigil } from './sigil';
import type { EffectCallbacks, EffectTriggerInput, ScreenPoint } from './types';

const DURATION_S = 3.6;
const COOLDOWN_S = 1.2;
const TAU = Math.PI * 2;

interface Beam {
  offset: number;
  width: number;
  phase: number;
  speed: number;
  color: string;
}

interface GlitchBar {
  y: number;
  height: number;
  offset: number;
  color: string;
}

interface FloorAnchor {
  center: ScreenPoint;
  radius: number;
  bodyWidth: number;
  bodyCenter: ScreenPoint;
  raisedWrist: ScreenPoint;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function smoothstep(edge0: number, edge1: number, value: number): number {
  if (edge0 === edge1) return value < edge0 ? 0 : 1;
  const x = clamp((value - edge0) / (edge1 - edge0), 0, 1);
  return x * x * (3 - 2 * x);
}

function easeOutCubic(value: number): number {
  return 1 - (1 - clamp(value, 0, 1)) ** 3;
}

function midpoint(a: ScreenPoint, b: ScreenPoint): ScreenPoint {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

function distance(a: ScreenPoint, b: ScreenPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function mulberry32(seed: number): () => number {
  let value = seed;
  return () => {
    value |= 0;
    value = (value + 0x6d2b79f5) | 0;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class EffectController {
  private readonly sigil = createSigil();
  private readonly particles = new ParticleField();
  private active = false;
  private startedAt = 0;
  private cooldownUntil = 0;
  private anchor: FloorAnchor | null = null;
  private snapshot: CanvasImageSource | null = null;
  private cutout: CutoutSprite | null = null;
  private posePoints: ScreenPoint[] | null = null;
  private poseOverlay = true;
  private beams: Beam[] = [];
  private glitchBars: GlitchBar[] = [];
  private readonly reducedMotion = window.matchMedia(
    '(prefers-reduced-motion: reduce)',
  ).matches;

  constructor(
    private ctx: CanvasRenderingContext2D,
    private readonly callbacks: EffectCallbacks = {},
  ) {}

  get isActive(): boolean {
    return this.active;
  }

  setPoseOverlay(enabled: boolean): void {
    this.poseOverlay = enabled;
  }

  get durationMs(): number {
    return DURATION_S * 1000;
  }

  cooldownRemaining(now = performance.now()): number {
    return Math.max(0, this.cooldownUntil - now);
  }

  canTrigger(now = performance.now()): boolean {
    return !this.active && now >= this.cooldownUntil;
  }

  trigger(input: EffectTriggerInput): boolean {
    if (!this.canTrigger(input.now) || input.points.length < 33) return false;

    const points = input.points;
    const shoulderMid = midpoint(points[11], points[12]);
    const hipMid = midpoint(points[23], points[24]);
    const torso = distance(shoulderMid, hipMid);
    const stance = distance(points[27], points[28]);
    if (torso < 20 || stance < 10) return false;

    const raisedWrist =
      input.raisedSide === 'right' ? points[16] : points[15];

    // The two heels and two toe tips define the grounded footprint. The sigil
    // is centred on their average and its diameter is three toe spans.
    const footPoints = [29, 30, 31, 32].map((index) => points[index]);
    const toeSpan = distance(points[31], points[32]);
    const radius = toeSpan * 1.5;
    const floorCenter = {
      x: footPoints.reduce((sum, point) => sum + point.x, 0) / footPoints.length,
      y: footPoints.reduce((sum, point) => sum + point.y, 0) / footPoints.length,
    };

    const cutout = createCutoutSprite(
      input.snapshot,
      input.mask,
      this.ctx.canvas.width,
      this.ctx.canvas.height,
    );
    if (!cutout) return false;

    this.anchor = {
      center: floorCenter,
      radius,
      bodyWidth: stance * 1.12,
      bodyCenter: midpoint(shoulderMid, hipMid),
      raisedWrist,
    };
    this.snapshot = input.snapshot;
    this.cutout = cutout;
    this.posePoints = points;

    const seed = Math.floor(input.now) % 100000;
    const random = mulberry32(seed);
    this.particles.build(
      [raisedWrist, points[27], points[28], hipMid, shoulderMid],
      this.ctx.canvas.width,
      this.ctx.canvas.height,
      seed,
    );
    this.beams = Array.from({ length: 18 }, (_, index) => ({
      offset: (random() - 0.5) * stance * 2.9 + (index % 2 === 0 ? -1 : 1) * 18,
      width: 0.8 + random() * 2.4,
      phase: random() * 720,
      speed: 50 + random() * 170,
      color: random() < 0.7 ? 'rgba(115, 240, 255, ALPHA)' : 'rgba(255, 115, 151, ALPHA)',
    }));
    this.glitchBars = Array.from({ length: 7 }, () => ({
      y: random() * this.ctx.canvas.height,
      height: 2 + random() * 18,
      offset: (random() - 0.5) * 24,
      color: random() < 0.55 ? 'rgba(105, 231, 246, ALPHA)' : 'rgba(255, 118, 148, ALPHA)',
    }));

    this.startedAt = input.now;
    this.cooldownUntil = input.now + DURATION_S * 1000 + COOLDOWN_S * 1000;
    this.active = true;
    this.callbacks.onStart?.();
    return true;
  }

  render(now: number): void {
    if (!this.active) return;
    const elapsed = (now - this.startedAt) / 1000;
    if (elapsed >= DURATION_S) {
      this.active = false;
      this.callbacks.onEnd?.();
      return;
    }

    this.ctx.save();
    const zoom = 1 + 0.018 * easeOutCubic(clamp(elapsed / DURATION_S, 0, 1));
    const center = this.anchor?.bodyCenter ?? {
      x: this.ctx.canvas.width / 2,
      y: this.ctx.canvas.height / 2,
    };
    this.ctx.translate(center.x, center.y);
    this.ctx.scale(zoom, zoom);
    this.ctx.translate(-center.x, -center.y);

    const background = this.cutout?.plate ?? this.snapshot;
    if (background) {
      this.ctx.drawImage(background, 0, 0, this.ctx.canvas.width, this.ctx.canvas.height);
    }
    this.drawGrade(elapsed);
    this.drawBackgroundWash(elapsed);
    this.drawFloorHalf(elapsed, 'back');
    this.drawFloorHalf(elapsed, 'front');
    this.drawAfterimages(elapsed);
    this.drawPerson();
    this.drawFrontCircleOnPerson(elapsed);
    this.drawShockwaves(elapsed);
    this.drawBeams(elapsed);
    this.particles.draw(this.ctx, elapsed);
    this.drawImpact(elapsed);
    this.drawPoseOverlay();
    this.ctx.restore();
  }

  private drawPoseOverlay(): void {
    if (!this.poseOverlay || !this.posePoints) return;
    const points = this.posePoints;
    const connections: Array<[number, number]> = [
      [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
      [11, 23], [12, 24], [23, 24], [23, 25], [25, 27],
      [24, 26], [26, 28], [27, 29], [29, 31], [27, 31],
      [28, 30], [30, 32], [28, 32],
    ];
    const ctx = this.ctx;
    ctx.save();
    ctx.globalCompositeOperation = 'source-over';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(2, 8, 12, 0.75)';
    ctx.lineWidth = 6;
    for (const [start, end] of connections) {
      ctx.beginPath();
      ctx.moveTo(points[start].x, points[start].y);
      ctx.lineTo(points[end].x, points[end].y);
      ctx.stroke();
    }
    ctx.strokeStyle = 'rgba(105, 231, 246, 0.9)';
    ctx.lineWidth = 2;
    for (const [start, end] of connections) {
      ctx.beginPath();
      ctx.moveTo(points[start].x, points[start].y);
      ctx.lineTo(points[end].x, points[end].y);
      ctx.stroke();
    }
    for (let index = 11; index < points.length; index += 1) {
      ctx.fillStyle = '#f2fbff';
      ctx.strokeStyle = 'rgba(2, 8, 12, 0.8)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(points[index].x, points[index].y, 3.2, 0, TAU);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawGrade(elapsed: number): void {
    const ctx = this.ctx;
    const strength = smoothstep(0, 0.2, elapsed) * (1 - smoothstep(3.15, 3.6, elapsed));

    ctx.fillStyle = `rgba(2, 4, 12, ${0.46 * strength})`;
    ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);

    const body = this.anchor?.bodyCenter ?? {
      x: ctx.canvas.width / 2,
      y: ctx.canvas.height / 2,
    };
    const glow = ctx.createRadialGradient(
      body.x,
      body.y,
      0,
      body.x,
      body.y,
      ctx.canvas.width * 0.5,
    );
    glow.addColorStop(0, `rgba(71, 238, 255, ${0.08 * strength})`);
    glow.addColorStop(0.45, `rgba(255, 23, 69, ${0.05 * strength})`);
    glow.addColorStop(1, 'rgba(1, 3, 10, 0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);

    const vignette = ctx.createRadialGradient(
      body.x,
      ctx.canvas.height * 0.44,
      ctx.canvas.height * 0.18,
      body.x,
      ctx.canvas.height * 0.44,
      ctx.canvas.width * 0.72,
    );
    vignette.addColorStop(0, 'rgba(0, 0, 0, 0)');
    vignette.addColorStop(1, `rgba(1, 1, 7, ${0.65 * strength})`);
    ctx.fillStyle = vignette;
    ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  }

  private drawBackgroundWash(elapsed: number): void {
    const strength =
      smoothstep(0.02, 0.18, elapsed) * (1 - smoothstep(3.1, 3.55, elapsed));
    const ctx = this.ctx;
    ctx.save();
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = `rgba(8, 43, 154, ${0.62 * strength})`;
    ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.restore();
  }

  private drawFloorHalf(elapsed: number, half: 'back' | 'front'): void {
    if (!this.anchor) return;
    const ctx = this.ctx;
    const splitY = this.anchor.center.y;
    ctx.save();
    ctx.beginPath();
    if (half === 'back') {
      ctx.rect(0, 0, ctx.canvas.width, splitY);
    } else {
      ctx.rect(0, splitY, ctx.canvas.width, ctx.canvas.height - splitY);
    }
    ctx.clip();
    this.drawFloor(elapsed);
    ctx.restore();
  }

  private drawFloor(elapsed: number): void {
    if (!this.anchor) return;
    const ctx = this.ctx;
    const anchor = this.anchor;
    const appear = smoothstep(0.08, 0.34, elapsed);
    const fade = 1 - smoothstep(2.95, 3.55, elapsed);
    const strength = appear * fade;
    const grow = 0.72 + 0.28 * easeOutCubic(elapsed / 0.5);
    const radius = anchor.radius * grow;

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';

    ctx.save();
    ctx.translate(anchor.center.x, anchor.center.y);
    ctx.scale(1, 0.3);
    const floorGlow = ctx.createRadialGradient(0, 0, 0, 0, 0, radius * 1.35);
    floorGlow.addColorStop(0, `rgba(210, 232, 255, ${0.1 * strength})`);
    floorGlow.addColorStop(0.56, `rgba(210, 232, 255, ${0.035 * strength})`);
    floorGlow.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = floorGlow;
    ctx.beginPath();
    ctx.arc(0, 0, radius * 1.35, 0, TAU);
    ctx.fill();
    ctx.restore();

    this.drawSigil(anchor.center, radius, 0.2 + elapsed * 0.26, 0.92 * strength);
    this.drawSigil(anchor.center, radius * 0.7, -0.4 - elapsed * 0.44, 0.64 * strength);

    ctx.save();
    ctx.translate(anchor.center.x, anchor.center.y);
    ctx.scale(1, 0.3);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = strength * 0.9;
    ctx.strokeStyle = 'rgba(245, 250, 255, 0.95)';
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, TAU);
    ctx.stroke();
    ctx.globalAlpha = strength * 0.42;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(0, 0, radius * 1.13, elapsed * 0.4, elapsed * 0.4 + Math.PI * 1.25);
    ctx.stroke();
    ctx.restore();

    ctx.restore();
  }

  private drawSigil(
    center: ScreenPoint,
    radius: number,
    rotation: number,
    alpha: number,
  ): void {
    const ctx = this.ctx;
    const scale = radius / 512;
    ctx.save();
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = alpha;
    ctx.translate(center.x, center.y);
    ctx.scale(scale, scale * 0.3);
    ctx.rotate(rotation);
    ctx.drawImage(this.sigil, -512, -512);
    ctx.restore();
  }

  private drawPerson(): void {
    if (this.cutout) this.ctx.drawImage(this.cutout.person, 0, 0);
  }

  private drawFrontCircleOnPerson(elapsed: number): void {
    if (!this.anchor || !this.cutout) return;
    const mainCtx = this.ctx;
    const overlay = document.createElement('canvas');
    overlay.width = mainCtx.canvas.width;
    overlay.height = mainCtx.canvas.height;
    const overlayCtx = overlay.getContext('2d');
    if (!overlayCtx) return;

    this.ctx = overlayCtx;
    try {
      this.drawFloorHalf(elapsed, 'front');
    } finally {
      this.ctx = mainCtx;
    }

    overlayCtx.globalCompositeOperation = 'destination-in';
    overlayCtx.drawImage(this.cutout.person, 0, 0);
    mainCtx.drawImage(overlay, 0, 0);
  }

  private drawAfterimages(elapsed: number): void {
    if (!this.cutout || !this.anchor) return;
    const ctx = this.ctx;
    const fadeIn = smoothstep(0.06, 0.28, elapsed);
    const fadeOut = 1 - smoothstep(2.7, 3.4, elapsed);
    const spread = easeOutCubic(clamp(elapsed / 0.65, 0, 1));
    const flicker = 0.82 + 0.1 * Math.sin(elapsed * 61) + 0.06 * Math.sin(elapsed * 133);
    const alpha = fadeIn * fadeOut * flicker;
    const offset = this.anchor.bodyWidth * 0.86 * spread;
    const sway = Math.sin(elapsed * 3.7) * 4;

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';

    for (const direction of [-1, 1]) {
      const x = direction * offset + sway;
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = alpha * 0.34;
      ctx.drawImage(this.cutout.glow, x, 0);
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = Math.min(1, alpha * 1.1);
      ctx.drawImage(this.cutout.red, x, 0);
    }
    ctx.globalCompositeOperation = 'lighter';

    ctx.globalAlpha = alpha * 0.08;
    ctx.drawImage(this.cutout.glow, 0, 0);
    ctx.restore();
  }

  private drawShockwaves(elapsed: number): void {
    if (!this.anchor) return;
    const ctx = this.ctx;
    const anchor = this.anchor;
    const delays = [0, 0.2, 0.4];

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (let index = 0; index < delays.length; index += 1) {
      const age = elapsed - delays[index];
      if (age < 0 || age > 1.25) continue;
      const progress = age / 1.25;
      const radius = anchor.radius * (0.42 + progress * 2.15);
      const alpha = (1 - progress) ** 2 * (0.42 - index * 0.08);
      if (alpha <= 0) continue;

      ctx.save();
      ctx.translate(anchor.center.x, anchor.center.y);
      ctx.scale(1, 0.3);
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = index === 1 ? 'rgba(255, 140, 164, 0.9)' : 'rgba(170, 250, 255, 0.9)';
      ctx.lineWidth = 1.4 + (1 - progress) * 2.2;
      ctx.beginPath();
      ctx.arc(0, 0, radius, 0, TAU);
      ctx.stroke();
      ctx.restore();
    }

    const airProgress = clamp(elapsed / 1.1, 0, 1);
    if (elapsed < 1.1) {
      ctx.globalAlpha = (1 - airProgress) * 0.22;
      ctx.strokeStyle = 'rgba(205, 251, 255, 0.9)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(anchor.bodyCenter.x, anchor.bodyCenter.y, 60 + airProgress * 260, 0, TAU);
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawBeams(elapsed: number): void {
    if (!this.anchor) return;
    const ctx = this.ctx;
    const fade = smoothstep(0.12, 0.3, elapsed) * (1 - smoothstep(2.7, 3.4, elapsed));
    if (fade <= 0) return;

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (const beam of this.beams) {
      const x = this.anchor.bodyCenter.x + beam.offset;
      const alpha = fade * (0.15 + 0.2 * Math.abs(Math.sin(elapsed * 1.8 + beam.phase)));
      const gradient = ctx.createLinearGradient(0, 0, 0, ctx.canvas.height);
      gradient.addColorStop(0, beam.color.replace('ALPHA', '0'));
      gradient.addColorStop(0.22, beam.color.replace('ALPHA', String(alpha)));
      gradient.addColorStop(0.64, beam.color.replace('ALPHA', String(alpha * 0.4)));
      gradient.addColorStop(1, beam.color.replace('ALPHA', '0'));
      ctx.fillStyle = gradient;
      ctx.fillRect(x, 0, beam.width, ctx.canvas.height);
    }
    ctx.restore();
  }

  private drawImpact(elapsed: number): void {
    const ctx = this.ctx;
    if (elapsed < 0.16) {
      const flash = this.reducedMotion ? 0.12 : 0.46;
      const alpha = (1 - elapsed / 0.16) ** 2;
      ctx.fillStyle = `rgba(235, 254, 255, ${alpha * flash})`;
      ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    }

    if (elapsed < 0.34 && !this.reducedMotion) {
      const alpha = 1 - elapsed / 0.34;
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      for (const bar of this.glitchBars) {
        ctx.fillStyle = bar.color.replace('ALPHA', String(alpha * 0.26));
        ctx.fillRect(bar.offset, bar.y, ctx.canvas.width, bar.height);
      }
      ctx.restore();
    }

    if (elapsed < 0.45 && this.anchor) {
      const center = this.anchor.bodyCenter;
      const burst = 1 - elapsed / 0.45;
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = burst * 0.5;
      ctx.strokeStyle = 'rgba(190, 252, 255, 0.9)';
      ctx.lineWidth = 1.2;
      for (let index = 0; index < 20; index += 1) {
        const angle = (index / 20) * TAU + elapsed * 2;
        const inner = 24 + elapsed * 110;
        const outer = inner + 55 + (index % 3) * 34;
        ctx.beginPath();
        ctx.moveTo(center.x + Math.cos(angle) * inner, center.y + Math.sin(angle) * inner);
        ctx.lineTo(center.x + Math.cos(angle) * outer, center.y + Math.sin(angle) * outer);
        ctx.stroke();
      }
      ctx.restore();
    }
  }
}
