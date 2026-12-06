const SIZE = 1024;
const CENTER = SIZE / 2;

export function createSigil(): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not create the sigil canvas.');

  ctx.translate(CENTER, CENTER);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.98)';
  ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
  ctx.shadowColor = 'rgba(190, 220, 255, 0.9)';
  ctx.shadowBlur = 14;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Three simple rings.
  for (const [radius, width, alpha] of [
    [478, 6.5, 0.95],
    [390, 3.4, 0.8],
    [258, 2.6, 0.68],
    [148, 2.2, 0.58],
  ] as const) {
    ctx.globalAlpha = alpha;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Sparse outer ticks.
  ctx.lineWidth = 1.8;
  for (let index = 0; index < 24; index += 1) {
    const angle = (index / 24) * Math.PI * 2;
    const inner = index % 2 === 0 ? 430 : 446;
    ctx.globalAlpha = index % 2 === 0 ? 0.54 : 0.32;
    ctx.beginPath();
    ctx.moveTo(Math.cos(angle) * inner, Math.sin(angle) * inner);
    ctx.lineTo(Math.cos(angle) * 466, Math.sin(angle) * 466);
    ctx.stroke();
  }

  // A single hexagon and twelve radial spokes.
  drawPolygon(ctx, 6, 322, -Math.PI / 2, 0.62);
  ctx.globalAlpha = 0.62;
  ctx.lineWidth = 1.8;
  for (let index = 0; index < 12; index += 1) {
    const angle = (index / 12) * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(Math.cos(angle) * 154, Math.sin(angle) * 154);
    ctx.lineTo(Math.cos(angle) * 252, Math.sin(angle) * 252);
    ctx.stroke();
  }

  // Quiet center seal.
  ctx.globalAlpha = 0.78;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.arc(0, 0, 36, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(-19, 0);
  ctx.lineTo(19, 0);
  ctx.stroke();

  ctx.globalAlpha = 1;
  ctx.shadowBlur = 0;
  return canvas;
}

function drawPolygon(
  ctx: CanvasRenderingContext2D,
  sides: number,
  radius: number,
  rotation: number,
  alpha: number,
): void {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let index = 0; index < sides; index += 1) {
    const angle = rotation + (index / sides) * Math.PI * 2;
    const x = Math.cos(angle) * radius;
    const y = Math.sin(angle) * radius;
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.stroke();
  ctx.restore();
}
