export interface CutoutSprite {
  person: HTMLCanvasElement;
  red: HTMLCanvasElement;
  glow: HTMLCanvasElement;
  plate: HTMLCanvasElement;
}

function canvas(width: number, height: number): HTMLCanvasElement {
  const element = document.createElement('canvas');
  element.width = width;
  element.height = height;
  return element;
}

/**
 * Cut the actual person out of the frozen camera frame using the Pose
 * Landmarker segmentation mask. The natural cutout is used to put the person
 * back above the floor sigil; the red copies become the afterimages.
 */
export function createCutoutSprite(
  snapshot: CanvasImageSource,
  mask: CanvasImageSource,
  width: number,
  height: number,
): CutoutSprite | null {
  const person = canvas(width, height);
  const personCtx = person.getContext('2d');
  if (!personCtx) return null;

  personCtx.drawImage(snapshot, 0, 0, width, height);
  personCtx.globalCompositeOperation = 'destination-in';
  personCtx.drawImage(mask, 0, 0, width, height);
  personCtx.globalCompositeOperation = 'source-over';

  const red = canvas(width, height);
  const redCtx = red.getContext('2d');
  if (!redCtx) return null;
  redCtx.drawImage(person, 0, 0);
  redCtx.globalCompositeOperation = 'source-atop';
  const tint = redCtx.createLinearGradient(0, 0, 0, height);
  tint.addColorStop(0, 'rgba(255, 58, 100, 0.9)');
  tint.addColorStop(0.4, 'rgba(212, 8, 56, 0.94)');
  tint.addColorStop(1, 'rgba(93, 0, 25, 0.96)');
  redCtx.fillStyle = tint;
  redCtx.fillRect(0, 0, width, height);
  redCtx.globalCompositeOperation = 'source-over';

  const glow = canvas(width, height);
  const glowCtx = glow.getContext('2d');
  if (!glowCtx) return null;
  glowCtx.filter = 'blur(13px)';
  glowCtx.drawImage(red, 0, 0);
  glowCtx.filter = 'none';
  glowCtx.globalCompositeOperation = 'source-atop';
  glowCtx.fillStyle = 'rgba(255, 20, 65, 0.35)';
  glowCtx.fillRect(0, 0, width, height);

  // Background plate with the human erased. This prevents the original person
  // from showing through at soft mask edges when they are re-composited.
  const plate = canvas(width, height);
  const plateCtx = plate.getContext('2d');
  if (!plateCtx) return null;
  plateCtx.drawImage(snapshot, 0, 0, width, height);
  plateCtx.globalCompositeOperation = 'destination-out';
  plateCtx.drawImage(mask, 0, 0, width, height);
  plateCtx.globalCompositeOperation = 'destination-over';
  plateCtx.fillStyle = '#061a44';
  plateCtx.fillRect(0, 0, width, height);

  return { person, red, glow, plate };
}

