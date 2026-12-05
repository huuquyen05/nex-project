import type { Point, PoseLandmark } from './types';

export const LANDMARK = {
  NOSE: 0,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
  LEFT_HEEL: 29,
  RIGHT_HEEL: 30,
  LEFT_FOOT_INDEX: 31,
  RIGHT_FOOT_INDEX: 32,
} as const;

export const CRITICAL_LANDMARKS = [
  LANDMARK.LEFT_SHOULDER,
  LANDMARK.RIGHT_SHOULDER,
  LANDMARK.LEFT_ELBOW,
  LANDMARK.RIGHT_ELBOW,
  LANDMARK.LEFT_WRIST,
  LANDMARK.RIGHT_WRIST,
  LANDMARK.LEFT_HIP,
  LANDMARK.RIGHT_HIP,
  LANDMARK.LEFT_KNEE,
  LANDMARK.RIGHT_KNEE,
  LANDMARK.LEFT_ANKLE,
  LANDMARK.RIGHT_ANKLE,
] as const;

export const BODY_CONNECTIONS = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [24, 26],
  [26, 28],
  [27, 29],
  [29, 31],
  [27, 31],
  [28, 30],
  [30, 32],
  [28, 32],
] as const;

export const LANDMARK_LABELS: Partial<Record<number, string>> = {
  [LANDMARK.NOSE]: 'nose',
  [LANDMARK.LEFT_SHOULDER]: 'L shoulder',
  [LANDMARK.RIGHT_SHOULDER]: 'R shoulder',
  [LANDMARK.LEFT_ELBOW]: 'L elbow',
  [LANDMARK.RIGHT_ELBOW]: 'R elbow',
  [LANDMARK.LEFT_WRIST]: 'L wrist',
  [LANDMARK.RIGHT_WRIST]: 'R wrist',
  [LANDMARK.LEFT_HIP]: 'L hip',
  [LANDMARK.RIGHT_HIP]: 'R hip',
  [LANDMARK.LEFT_KNEE]: 'L knee',
  [LANDMARK.RIGHT_KNEE]: 'R knee',
  [LANDMARK.LEFT_ANKLE]: 'L ankle',
  [LANDMARK.RIGHT_ANKLE]: 'R ankle',
};

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

export function midpoint(a: Point, b: Point): Point {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

export function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function angleDegrees(a: Point, b: Point, c: Point): number {
  const abX = a.x - b.x;
  const abY = a.y - b.y;
  const cbX = c.x - b.x;
  const cbY = c.y - b.y;
  const denominator = Math.hypot(abX, abY) * Math.hypot(cbX, cbY);

  if (denominator === 0) return Number.NaN;

  const cosine = clamp((abX * cbX + abY * cbY) / denominator, -1, 1);
  return (Math.acos(cosine) * 180) / Math.PI;
}

/** Lean of a torso segment relative to screen vertical, in degrees. */
export function torsoLeanDegrees(hipMid: Point, shoulderMid: Point): number {
  const deltaX = shoulderMid.x - hipMid.x;
  const upwardY = hipMid.y - shoulderMid.y;
  return Math.abs((Math.atan2(deltaX, upwardY) * 180) / Math.PI);
}

export function toPixels(landmark: PoseLandmark, width: number, height: number): Point {
  return { x: landmark.x * width, y: landmark.y * height };
}

export function average(values: number[]): number {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return Number.NaN;
  return finite.reduce((sum, value) => sum + value, 0) / finite.length;
}

/**
 * 0 below `start`, rising linearly to 1 at `full`.
 */
export function risingScore(value: number, start: number, full: number): number {
  if (!Number.isFinite(value) || full === start) return 0;
  return clamp01((value - start) / (full - start));
}

/**
 * 1 at or below `full`, falling linearly to 0 at `zero`.
 */
export function fallingScore(value: number, full: number, zero: number): number {
  if (!Number.isFinite(value) || zero === full) return 0;
  return clamp01((zero - value) / (zero - full));
}

/**
 * 1 inside the full band, tapering to 0 at the outer bounds.
 */
export function bandScore(
  value: number,
  fullMin: number,
  fullMax: number,
  zeroMin: number,
  zeroMax: number,
): number {
  if (!Number.isFinite(value)) return 0;
  if (value >= fullMin && value <= fullMax) return 1;
  if (value < fullMin) return risingScore(value, zeroMin, fullMin);
  return fallingScore(value, fullMax, zeroMax);
}

export function formatNumber(value: number, digits = 1, suffix = ''): string {
  if (!Number.isFinite(value)) return '—';
  return `${value.toFixed(digits)}${suffix}`;
}
