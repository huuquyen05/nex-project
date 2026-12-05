export interface Landmark {
  x: number;
  y: number;
  visibility?: number;
}

export type FeatureKey =
  | 'torsoLean'
  | 'shoulderTilt'
  | 'frontality'
  | 'hipDepth'
  | 'kneeFlex'
  | 'hipFlex'
  | 'stanceWidth'
  | 'kneeSpread'
  | 'kneeAsym'
  | 'raisedWristLift'
  | 'raisedElbow'
  | 'lowWristOffset'
  | 'wristGap'
  | 'raisedWristLateral';

export interface FeatureSpec {
  key: FeatureKey;
  label: string;
  min: number;
  max: number;
  decimals: number;
  unit: '' | '°' | '×' | 'TU';
  signed?: boolean;
}

export interface FeatureVector {
  torsoLean: number;
  shoulderTilt: number;
  frontality: number;
  hipDepth: number;
  kneeFlex: number;
  hipFlex: number;
  stanceWidth: number;
  kneeSpread: number;
  kneeAsym: number;
  raisedWristLift: number;
  raisedElbow: number;
  lowWristOffset: number;
  wristGap: number;
  raisedWristLateral: number;
}

export interface FeatureResult {
  values: FeatureVector;
  fullBody: boolean;
  minVisibility: number;
  raisedSide: 'left' | 'right' | null;
  inRangeCount: number;
  matched: boolean;
}

/**
 * Target windows are calibrated from the stable section of the reference clip
 * (4.4–6.4s), then widened slightly for body/camera variation.
 */
export const FEATURE_SPECS: readonly FeatureSpec[] = [
  { key: 'torsoLean', label: 'Torso lean', min: 0, max: 15, decimals: 1, unit: '°' },
  { key: 'shoulderTilt', label: 'Shoulder tilt', min: 0, max: 15, decimals: 1, unit: '°' },
  { key: 'frontality', label: 'Frontality', min: 0.55, max: 1.15, decimals: 2, unit: '×' },
  {
    key: 'hipDepth',
    label: 'Hip depth',
    min: -0.45,
    max: 0.3,
    decimals: 2,
    unit: 'TU',
    signed: true,
  },
  { key: 'kneeFlex', label: 'Knee flexion', min: 65, max: 120, decimals: 0, unit: '°' },
  { key: 'hipFlex', label: 'Hip flexion', min: 65, max: 125, decimals: 0, unit: '°' },
  { key: 'stanceWidth', label: 'Stance width', min: 1.45, max: 2.6, decimals: 2, unit: '×' },
  { key: 'kneeSpread', label: 'Knee spread', min: 1.45, max: 2.6, decimals: 2, unit: '×' },
  { key: 'kneeAsym', label: 'Knee asymmetry', min: 0, max: 20, decimals: 1, unit: '°' },
  {
    key: 'raisedWristLift',
    label: 'Raised wrist lift',
    min: -0.15,
    max: 0.9,
    decimals: 2,
    unit: 'TU',
    signed: true,
  },
  { key: 'raisedElbow', label: 'Raised elbow angle', min: 15, max: 110, decimals: 0, unit: '°' },
  {
    key: 'lowWristOffset',
    label: 'Low wrist offset',
    min: -0.9,
    max: 0,
    decimals: 2,
    unit: 'TU',
    signed: true,
  },
  { key: 'wristGap', label: 'Wrist height gap', min: 0.25, max: 1.2, decimals: 2, unit: 'TU' },
  {
    key: 'raisedWristLateral',
    label: 'Raised wrist lateral',
    min: 0.35,
    max: 1.1,
    decimals: 2,
    unit: '×',
  },
];

const MIN_VISIBILITY = 0.35;
const CRITICAL = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28] as const;

const SIDE = {
  left: { shoulder: 11, elbow: 13, wrist: 15, hip: 23, knee: 25, ankle: 27 },
  right: { shoulder: 12, elbow: 14, wrist: 16, hip: 24, knee: 26, ankle: 28 },
} as const;

interface Point {
  x: number;
  y: number;
}

function point(landmarks: Landmark[], index: number, width: number, height: number): Point {
  return {
    x: landmarks[index].x * width,
    y: landmarks[index].y * height,
  };
}

function midpoint(a: Point, b: Point): Point {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

function distance(a: Point, b: Point): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function ratio(numerator: number, denominator: number): number {
  return denominator > 1e-6 ? numerator / denominator : Number.NaN;
}

function angleDegrees(a: Point, b: Point, c: Point): number {
  const abX = a.x - b.x;
  const abY = a.y - b.y;
  const cbX = c.x - b.x;
  const cbY = c.y - b.y;
  const denominator = Math.hypot(abX, abY) * Math.hypot(cbX, cbY);
  if (denominator === 0) return Number.NaN;

  const cosine = Math.min(1, Math.max(-1, (abX * cbX + abY * cbY) / denominator));
  return (Math.acos(cosine) * 180) / Math.PI;
}

function shoulderTiltDegrees(left: Point, right: Point): number {
  const raw = Math.abs(
    (Math.atan2(right.y - left.y, right.x - left.x) * 180) / Math.PI,
  );
  return raw > 90 ? 180 - raw : raw;
}

function emptyVector(): FeatureVector {
  return {
    torsoLean: Number.NaN,
    shoulderTilt: Number.NaN,
    frontality: Number.NaN,
    hipDepth: Number.NaN,
    kneeFlex: Number.NaN,
    hipFlex: Number.NaN,
    stanceWidth: Number.NaN,
    kneeSpread: Number.NaN,
    kneeAsym: Number.NaN,
    raisedWristLift: Number.NaN,
    raisedElbow: Number.NaN,
    lowWristOffset: Number.NaN,
    wristGap: Number.NaN,
    raisedWristLateral: Number.NaN,
  };
}

/**
 * Extracts scale-normalised 2D features from a single 33-point pose.
 * Angles are measured in aspect-correct pixel space, not normalised space.
 */
export function extractFeatures(
  landmarks: Landmark[],
  imageWidth: number,
  imageHeight: number,
): FeatureResult | null {
  if (landmarks.length < 33 || imageWidth <= 0 || imageHeight <= 0) return null;

  const p = Array.from({ length: 33 }, (_, index) =>
    point(landmarks, index, imageWidth, imageHeight),
  );
  const visibility = (index: number) => landmarks[index].visibility ?? 0;
  const minVisibility = Math.min(...CRITICAL.map(visibility));
  const fullBody = CRITICAL.every((index) => visibility(index) >= MIN_VISIBILITY);

  const shoulderMid = midpoint(p[11], p[12]);
  const hipMid = midpoint(p[23], p[24]);
  const kneeMid = midpoint(p[25], p[26]);
  const torsoLength = distance(shoulderMid, hipMid);
  if (torsoLength <= 1e-6) return null;

  const shoulderWidth = distance(p[11], p[12]);
  const kneeLeft = angleDegrees(p[23], p[25], p[27]);
  const kneeRight = angleDegrees(p[24], p[26], p[28]);
  const hipLeft = angleDegrees(p[11], p[23], p[25]);
  const hipRight = angleDegrees(p[12], p[24], p[26]);

  const leftWristVisible = visibility(15) >= MIN_VISIBILITY;
  const rightWristVisible = visibility(16) >= MIN_VISIBILITY;
  let raisedSide: 'left' | 'right' | null = null;
  if (leftWristVisible && rightWristVisible) {
    raisedSide = p[15].y <= p[16].y ? 'left' : 'right';
  } else if (leftWristVisible) {
    raisedSide = 'left';
  } else if (rightWristVisible) {
    raisedSide = 'right';
  }

  const values = emptyVector();
  values.torsoLean = Math.abs(
    (Math.atan2(shoulderMid.x - hipMid.x, hipMid.y - shoulderMid.y) * 180) / Math.PI,
  );
  values.shoulderTilt = shoulderTiltDegrees(p[11], p[12]);
  values.frontality = ratio(shoulderWidth, torsoLength);
  values.hipDepth = ratio(hipMid.y - kneeMid.y, torsoLength);
  values.kneeFlex = (kneeLeft + kneeRight) / 2;
  values.hipFlex = (hipLeft + hipRight) / 2;
  values.stanceWidth = ratio(distance(p[27], p[28]), shoulderWidth);
  values.kneeSpread = ratio(distance(p[25], p[26]), shoulderWidth);
  values.kneeAsym = Math.abs(kneeLeft - kneeRight);

  if (raisedSide) {
    const raised = SIDE[raisedSide];
    const low = SIDE[raisedSide === 'left' ? 'right' : 'left'];
    const raisedWrist = p[raised.wrist];
    const lowWrist = p[low.wrist];

    values.raisedWristLift = ratio(shoulderMid.y - raisedWrist.y, torsoLength);
    values.raisedElbow = angleDegrees(
      p[raised.shoulder],
      p[raised.elbow],
      raisedWrist,
    );
    values.lowWristOffset = ratio(lowWrist.y - hipMid.y, torsoLength);
    values.wristGap = ratio(lowWrist.y - raisedWrist.y, torsoLength);
    values.raisedWristLateral = ratio(
      Math.abs(raisedWrist.x - shoulderMid.x),
      torsoLength,
    );
  }

  const inRangeCount = FEATURE_SPECS.filter((spec) =>
    isFeatureInRange(spec, values[spec.key]),
  ).length;
  const matched =
    fullBody && raisedSide !== null && inRangeCount === FEATURE_SPECS.length;

  return { values, fullBody, minVisibility, raisedSide, inRangeCount, matched };
}

export function isFeatureInRange(spec: FeatureSpec, value: number): boolean {
  return Number.isFinite(value) && value >= spec.min && value <= spec.max;
}

export function formatFeatureValue(spec: FeatureSpec, value: number): string {
  if (!Number.isFinite(value)) return '—';
  const sign = spec.signed && value > 0 ? '+' : '';
  const suffix = spec.unit === 'TU' ? ' TU' : spec.unit;
  return `${sign}${value.toFixed(spec.decimals)}${suffix}`;
}

export function formatFeatureRange(spec: FeatureSpec): string {
  const suffix = spec.unit === 'TU' ? ' TU' : spec.unit;
  return `${spec.min.toFixed(spec.decimals)} to ${spec.max.toFixed(spec.decimals)}${suffix}`;
}
