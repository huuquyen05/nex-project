const SIZE = 1024;
const CENTER = SIZE / 2;

export function createSigil(): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not create the sigil canvas.');

  ctx.translate(CENTER, CENTER);
  ctx.strokeStyle = 'rgba(166, 250, 255, 0.92)';
  ctx.fillStyle = 'rgba(166, 250, 255, 0.72)';
  ctx.shadowColor = 'rgba(105, 231, 246, 0.9)';
  ctx.shadowBlur = 10;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const outer = 478;
  const rings = [outer, 447, 398, 300, 218, 148, 72];
  for (const radius of rings) {
    ctx.lineWidth = radius === outer ? 3 : 1.2;
    ctx.beginPath();
    ctx.arc(0, 0, radius, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Radial tick ring.
  ctx.lineWidth = 1;
  for (let index = 0; index < 72; index += 1) {
    const angle = (index / 72) * Math.PI * 2;
    const inner = index % 6 === 0 ? 414 : 430;
    ctx.globalAlpha = index % 6 === 0 ? 0.85 : 0.42;
    ctx.beginPath();
    ctx.moveTo(Math.cos(angle) * inner, Math.sin(angle) * inner);
    ctx.lineTo(Math.cos(angle) * 448, Math.sin(angle) * 448);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // Interlocking geometry.
  drawPolygon(ctx, 7, 392, -Math.PI / 2 + 0.13, 2);
  drawPolygon(ctx, 7, 392, Math.PI / 2 + 0.13, 1.1);
  drawPolygon(ctx, 4, 330, Math.PI / 4, 1.4);
  drawPolygon(ctx, 4, 330, 0, 0.8);
  drawPolygon(ctx, 3, 286, -Math.PI / 2, 2.2);
  drawPolygon(ctx, 3, 286, Math.PI / 2, 2.2);

  // Long spokes and inner petals.
  ctx.lineWidth = 0.8;
  for (let index = 0; index < 12; index += 1) {
    const angle = (index / 12) * Math.PI * 2;
    ctx.beginPath();
    ctx.moveTo(Math.cos(angle) * 154, Math.sin(angle) * 154);
    ctx.lineTo(Math.cos(angle) * 292, Math.sin(angle) * 292);
    ctx.stroke();
  }

  for (let index = 0; index < 24; index += 1) {
    const angle = (index / 24) * Math.PI * 2;
    const radius = index % 2 === 0 ? 188 : 176;
    ctx.beginPath();
    ctx.arc(0, 0, radius, angle - 0.07, angle + 0.07);
    ctx.stroke();
  }

  // Small rune-like marks between the inner rings.
  for (let index = 0; index < 16; index += 1) {
    const angle = (index / 16) * Math.PI * 2;
    const radius = 352;
    const x = Math.cos(angle) * radius;
    const y = Math.sin(angle) * radius;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(-10, -8);
    ctx.lineTo(7, -8);
    ctx.lineTo(1, 0);
    ctx.lineTo(9, 8);
    ctx.moveTo(-8, 8);
    ctx.lineTo(-2, 2);
    ctx.stroke();
    ctx.restore();
  }

  // Sparkle points.
  ctx.shadowBlur = 0;
  for (let index = 0; index < 36; index += 1) {
    const angle = (index / 36) * Math.PI * 2 + 0.05;
    const radius = index % 3 === 0 ? 466 : 409;
    ctx.globalAlpha = index % 3 === 0 ? 0.8 : 0.4;
    ctx.beginPath();
    ctx.arc(Math.cos(angle) * radius, Math.sin(angle) * radius, 2.2, 0, Math.PI * 2);
    ctx.fill();
  }

  // Center seal.
  ctx.globalAlpha = 0.9;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(0, 0, 26, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(-11, 14);
  ctx.lineTo(0, -16);
  ctx.lineTo(11, 14);
  ctx.moveTo(-7, 1);
  ctx.lineTo(7, 1);
  ctx.stroke();

  // Faint annotation marks around the outer ring.
  ctx.shadowBlur = 0;
  ctx.fillStyle = 'rgba(220, 252, 255, 0.65)';
  ctx.font = '500 22px "Hiragino Mincho ProN", "Yu Mincho", serif';
  ctx.textAlign = 'center';
  const marks = ['破', '壊', '殺', '終', '式'];
  for (let index = 0; index < marks.length; index += 1) {
    const angle = -Math.PI / 2 + (index / marks.length) * Math.PI * 2;
    ctx.save();
    ctx.rotate(angle);
    ctx.fillText(marks[index], 0, -372);
    ctx.restore();
  }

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
  ctx.lineWidth = 1.4;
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

