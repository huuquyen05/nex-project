import { BODY_CONNECTIONS, POSE_LANDMARK } from '../pose/landmarks';
import { drawParticles } from './particles';
import { EFFECT_DURATION_S } from './types';
import type { EffectFrame, EffectLayer, ScreenPoint } from './types';
import { TAU, clamp, easeOutCubic, envelope, rgba } from './utils';

const POSE_STROKES = [
  { color: 'rgba(2, 8, 12, 0.75)', width: 6 },
  { color: 'rgba(105, 231, 246, 0.9)', width: 2 },
] as const;

function drawGrade({ ctx, scene, elapsed }: EffectFrame): void {
  const strength = envelope(elapsed, 0, 0.2, 3.15, 3.6);
  const body = scene.anchor.bodyCenter;

  ctx.fillStyle = `rgba(2, 4, 12, ${0.46 * strength})`;
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);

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

function drawBackgroundWash({ ctx, elapsed }: EffectFrame): void {
  const strength = envelope(elapsed, 0.02, 0.18, 3.1, 3.55);
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.fillStyle = `rgba(8, 43, 154, ${0.62 * strength})`;
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.restore();
}

function drawFloor({ ctx, scene, elapsed }: EffectFrame): void {
  const anchor = scene.anchor;
  const strength = envelope(elapsed, 0.08, 0.34, 2.95, 3.55);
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

  drawSigil(ctx, scene.sigil, anchor.center, radius, 0.2 + elapsed * 0.26, 0.92 * strength);
  drawSigil(ctx, scene.sigil, anchor.center, radius * 0.7, -0.4 - elapsed * 0.44, 0.64 * strength);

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

function drawSigil(
  ctx: CanvasRenderingContext2D,
  sigil: CanvasImageSource,
  center: ScreenPoint,
  radius: number,
  rotation: number,
  alpha: number,
): void {
  const scale = radius / 512;
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = alpha;
  ctx.translate(center.x, center.y);
  ctx.scale(scale, scale * 0.3);
  ctx.rotate(rotation);
  ctx.drawImage(sigil, -512, -512);
  ctx.restore();
}

function drawPerson({ ctx, scene }: EffectFrame): void {
  ctx.drawImage(scene.cutout.person, 0, 0);
}

function drawAfterimages({ ctx, scene, elapsed }: EffectFrame): void {
  const anchor = scene.anchor;
  const cutout = scene.cutout;
  const spread = easeOutCubic(clamp(elapsed / 0.65, 0, 1));
  const flicker = 0.82 + 0.1 * Math.sin(elapsed * 61) + 0.06 * Math.sin(elapsed * 133);
  const alpha = envelope(elapsed, 0.06, 0.28, 2.7, 3.4) * flicker;
  const offset = anchor.bodyWidth * 0.86 * spread;
  const sway = Math.sin(elapsed * 3.7) * 4;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';

  for (const direction of [-1, 1]) {
    const x = direction * offset + sway;
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = alpha * 0.34;
    ctx.drawImage(cutout.glow, x, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = Math.min(1, alpha * 1.1);
    ctx.drawImage(cutout.red, x, 0);
  }
  ctx.globalCompositeOperation = 'lighter';

  ctx.globalAlpha = alpha * 0.08;
  ctx.drawImage(cutout.glow, 0, 0);
  ctx.restore();
}

function drawShockwaves({ ctx, scene, elapsed }: EffectFrame): void {
  const anchor = scene.anchor;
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

function drawBeams({ ctx, scene, elapsed }: EffectFrame): void {
  const fade = envelope(elapsed, 0.12, 0.3, 2.7, 3.4);
  if (fade <= 0) return;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  for (const beam of scene.beams) {
    const x = scene.anchor.bodyCenter.x + beam.offset;
    const alpha = fade * (0.15 + 0.2 * Math.abs(Math.sin(elapsed * 1.8 + beam.phase)));
    const gradient = ctx.createLinearGradient(0, 0, 0, ctx.canvas.height);
    gradient.addColorStop(0, rgba(beam.color, 0));
    gradient.addColorStop(0.22, rgba(beam.color, alpha));
    gradient.addColorStop(0.64, rgba(beam.color, alpha * 0.4));
    gradient.addColorStop(1, rgba(beam.color, 0));
    ctx.fillStyle = gradient;
    ctx.fillRect(x, 0, beam.width, ctx.canvas.height);
  }
  ctx.restore();
}

function drawParticleField({ ctx, scene, elapsed }: EffectFrame): void {
  drawParticles(ctx, scene.particles, elapsed);
}

function drawImpact({ ctx, scene, elapsed, reducedMotion }: EffectFrame): void {
  if (elapsed < 0.16) {
    const flash = reducedMotion ? 0.12 : 0.46;
    const alpha = (1 - elapsed / 0.16) ** 2;
    ctx.fillStyle = `rgba(235, 254, 255, ${alpha * flash})`;
    ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  }

  if (elapsed < 0.34 && !reducedMotion) {
    const alpha = 1 - elapsed / 0.34;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    for (const bar of scene.glitchBars) {
      ctx.fillStyle = rgba(bar.color, alpha * 0.26);
      ctx.fillRect(bar.offset, bar.y, ctx.canvas.width, bar.height);
    }
    ctx.restore();
  }

  if (elapsed < 0.45) {
    const center = scene.anchor.bodyCenter;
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

function drawPoseOverlay({ ctx, scene, poseOverlay }: EffectFrame): void {
  if (!poseOverlay) return;

  const points = scene.posePoints;
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  for (const stroke of POSE_STROKES) {
    ctx.strokeStyle = stroke.color;
    ctx.lineWidth = stroke.width;
    for (const [start, end] of BODY_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(points[start].x, points[start].y);
      ctx.lineTo(points[end].x, points[end].y);
      ctx.stroke();
    }
  }

  for (let index = POSE_LANDMARK.LEFT_SHOULDER; index < points.length; index += 1) {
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

/** Back to front. Order is the compositing contract of the effect. */
export const EFFECT_LAYERS: readonly EffectLayer[] = [
  drawGrade,
  drawBackgroundWash,
  drawFloor,
  drawAfterimages,
  drawPerson,
  drawShockwaves,
  drawBeams,
  drawParticleField,
  drawImpact,
  drawPoseOverlay,
];

export function renderEffect(frame: EffectFrame): void {
  const { ctx, scene } = frame;

  ctx.save();
  const zoom = 1 + 0.018 * easeOutCubic(clamp(frame.elapsed / EFFECT_DURATION_S, 0, 1));
  const center = scene.anchor.bodyCenter;
  ctx.translate(center.x, center.y);
  ctx.scale(zoom, zoom);
  ctx.translate(-center.x, -center.y);

  ctx.drawImage(scene.cutout.plate, 0, 0, ctx.canvas.width, ctx.canvas.height);
  for (const layer of EFFECT_LAYERS) layer(frame);
  ctx.restore();
}
