import type { ScreenPoint } from './types';

export interface AfterimageSprite {
  core: HTMLCanvasElement;
  glow: HTMLCanvasElement;
}

function midpoint(a: ScreenPoint, b: ScreenPoint): ScreenPoint {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

function distance(a: ScreenPoint, b: ScreenPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function createCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

/**
 * Approximate the body with capsules, use that mask to cut the person out of
 * the frozen camera frame, then tint the cutout red. This avoids depending on
 * a second segmentation model while still producing a human-shaped echo.
 */
export function createAfterimageSprite(
  points: ScreenPoint[],
  width: number,
  height: number,
): AfterimageSprite | null {
  if (points.length < 33) return null;

  const shoulderMid = midpoint(points[11], points[12]);
  const hipMid = midpoint(points[23], points[24]);
  const torso = distance(shoulderMid, hipMid);
  if (torso < 20) return null;

  const mask = createCanvas(width, height);
  const maskCtx = mask.getContext('2d');
  if (!maskCtx) return null;

  maskCtx.fillStyle = '#ffffff';
  maskCtx.strokeStyle = '#ffffff';
  maskCtx.lineCap = 'round';
  maskCtx.lineJoin = 'round';
  maskCtx.shadowColor = '#ffffff';
  maskCtx.shadowBlur = Math.max(4, torso * 0.045);

  const armWidth = torso * 0.17;
  const legWidth = torso * 0.24;
  const torsoWidth = torso * 0.46;
  const neck = midpoint(points[11], points[12]);

  const limb = (a: ScreenPoint, b: ScreenPoint, thickness: number) => {
    maskCtx.lineWidth = thickness;
    maskCtx.beginPath();
    maskCtx.moveTo(a.x, a.y);
    maskCtx.lineTo(b.x, b.y);
    maskCtx.stroke();
  };

  // Legs and feet.
  limb(points[23], points[25], legWidth);
  limb(points[25], points[27], legWidth * 0.82);
  limb(points[24], points[26], legWidth);
  limb(points[26], points[28], legWidth * 0.82);
  limb(points[27], points[31], torso * 0.13);
  limb(points[28], points[32], torso * 0.13);

  // Torso and arms.
  limb(neck, hipMid, torsoWidth);
  limb(points[11], points[12], torso * 0.3);
  limb(points[23], points[24], torso * 0.34);
  limb(points[11], points[13], armWidth);
  limb(points[13], points[15], armWidth * 0.82);
  limb(points[12], points[14], armWidth);
  limb(points[14], points[16], armWidth * 0.82);

  // Head and hands.
  maskCtx.beginPath();
  maskCtx.ellipse(
    points[0].x,
    points[0].y - torso * 0.08,
    torso * 0.16,
    torso * 0.22,
    0,
    0,
    Math.PI * 2,
  );
  maskCtx.fill();
  for (const index of [15, 16, 27, 28]) {
    maskCtx.beginPath();
    maskCtx.arc(points[index].x, points[index].y, torso * 0.075, 0, Math.PI * 2);
    maskCtx.fill();
  }

  const core = createCanvas(width, height);
  const coreCtx = core.getContext('2d');
  if (!coreCtx) return null;

  const tint = coreCtx.createLinearGradient(0, 0, 0, height);
  tint.addColorStop(0, 'rgba(255, 72, 112, 0.9)');
  tint.addColorStop(0.42, 'rgba(216, 12, 60, 0.96)');
  tint.addColorStop(1, 'rgba(96, 0, 25, 0.98)');
  coreCtx.fillStyle = tint;
  coreCtx.fillRect(0, 0, width, height);
  coreCtx.globalCompositeOperation = 'destination-in';
  coreCtx.drawImage(mask, 0, 0);
  coreCtx.globalCompositeOperation = 'source-over';

  const glow = createCanvas(width, height);
  const glowCtx = glow.getContext('2d');
  if (!glowCtx) return null;
  glowCtx.filter = 'blur(10px)';
  glowCtx.drawImage(core, 0, 0);
  glowCtx.filter = 'none';
  glowCtx.globalCompositeOperation = 'source-atop';
  glowCtx.fillStyle = 'rgba(255, 22, 68, 0.3)';
  glowCtx.fillRect(0, 0, width, height);

  return { core, glow };
}
