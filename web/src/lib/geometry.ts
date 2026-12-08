export interface Point {
  x: number;
  y: number;
}

export function midpoint(a: Point, b: Point): Point {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

export function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function ratio(numerator: number, denominator: number): number {
  return denominator > 1e-6 ? numerator / denominator : Number.NaN;
}

export function angleDegrees(a: Point, b: Point, c: Point): number {
  const abX = a.x - b.x;
  const abY = a.y - b.y;
  const cbX = c.x - b.x;
  const cbY = c.y - b.y;
  const denominator = Math.hypot(abX, abY) * Math.hypot(cbX, cbY);
  if (denominator === 0) return Number.NaN;

  const cosine = Math.min(1, Math.max(-1, (abX * cbX + abY * cbY) / denominator));
  return (Math.acos(cosine) * 180) / Math.PI;
}
