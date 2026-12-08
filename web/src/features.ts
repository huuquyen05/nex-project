import {
  FEATURE_MATCH,
  FEATURE_SPECS,
  type FeatureKey,
  type FeatureSpec,
} from './config/features';
import {
  CRITICAL_LANDMARKS,
  POSE_LANDMARK,
  POSE_LANDMARK_COUNT,
  SIDE_LANDMARKS,
} from './pose/landmarks';
import {
  angleDegrees,
  distance,
  midpoint,
  ratio,
  type Point,
} from './lib/geometry';

export {
  FEATURE_KEYS,
  FEATURE_MATCH,
  FEATURE_SPECS,
  type FeatureKey,
  type FeatureSpec,
} from './config/features';

export interface Landmark {
  x: number;
  y: number;
  visibility?: number;
}

export type FeatureVector = Record<FeatureKey, number>;

export interface FeatureResult {
  values: FeatureVector;
  fullBody: boolean;
  minVisibility: number;
  raisedSide: 'left' | 'right' | null;
  inRangeCount: number;
  matched: boolean;
}

function point(landmarks: Landmark[], index: number, width: number, height: number): Point {
  return {
    x: landmarks[index].x * width,
    y: landmarks[index].y * height,
  };
}

function shoulderTiltDegrees(left: Point, right: Point): number {
  const raw = Math.abs(
    (Math.atan2(right.y - left.y, right.x - left.x) * 180) / Math.PI,
  );
  return raw > 90 ? 180 - raw : raw;
}

function emptyVector(): FeatureVector {
  return Object.fromEntries(
    FEATURE_SPECS.map((spec) => [spec.key, Number.NaN]),
  ) as FeatureVector;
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
  if (landmarks.length < POSE_LANDMARK_COUNT || imageWidth <= 0 || imageHeight <= 0) {
    return null;
  }

  const p = Array.from({ length: POSE_LANDMARK_COUNT }, (_, index) =>
    point(landmarks, index, imageWidth, imageHeight),
  );
  const leftShoulder = p[POSE_LANDMARK.LEFT_SHOULDER];
  const rightShoulder = p[POSE_LANDMARK.RIGHT_SHOULDER];
  const leftWrist = p[POSE_LANDMARK.LEFT_WRIST];
  const rightWrist = p[POSE_LANDMARK.RIGHT_WRIST];
  const leftHip = p[POSE_LANDMARK.LEFT_HIP];
  const rightHip = p[POSE_LANDMARK.RIGHT_HIP];
  const leftKnee = p[POSE_LANDMARK.LEFT_KNEE];
  const rightKnee = p[POSE_LANDMARK.RIGHT_KNEE];
  const leftAnkle = p[POSE_LANDMARK.LEFT_ANKLE];
  const rightAnkle = p[POSE_LANDMARK.RIGHT_ANKLE];

  const visibility = (index: number) => landmarks[index].visibility ?? 0;
  const minVisibility = Math.min(...CRITICAL_LANDMARKS.map(visibility));
  const fullBody = CRITICAL_LANDMARKS.every(
    (index) => visibility(index) >= FEATURE_MATCH.minVisibility,
  );

  const shoulderMid = midpoint(leftShoulder, rightShoulder);
  const hipMid = midpoint(leftHip, rightHip);
  const kneeMid = midpoint(leftKnee, rightKnee);
  const torsoLength = distance(shoulderMid, hipMid);
  if (torsoLength <= 1e-6) return null;

  const shoulderWidth = distance(leftShoulder, rightShoulder);
  const kneeLeft = angleDegrees(leftHip, leftKnee, leftAnkle);
  const kneeRight = angleDegrees(rightHip, rightKnee, rightAnkle);
  const hipLeft = angleDegrees(leftShoulder, leftHip, leftKnee);
  const hipRight = angleDegrees(rightShoulder, rightHip, rightKnee);

  const leftWristVisible = visibility(POSE_LANDMARK.LEFT_WRIST) >= FEATURE_MATCH.minVisibility;
  const rightWristVisible = visibility(POSE_LANDMARK.RIGHT_WRIST) >= FEATURE_MATCH.minVisibility;
  let raisedSide: 'left' | 'right' | null = null;
  if (leftWristVisible && rightWristVisible) {
    raisedSide = leftWrist.y <= rightWrist.y ? 'left' : 'right';
  } else if (leftWristVisible) {
    raisedSide = 'left';
  } else if (rightWristVisible) {
    raisedSide = 'right';
  }

  const values = emptyVector();
  values.torsoLean = Math.abs(
    (Math.atan2(shoulderMid.x - hipMid.x, hipMid.y - shoulderMid.y) * 180) / Math.PI,
  );
  values.shoulderTilt = shoulderTiltDegrees(leftShoulder, rightShoulder);
  values.frontality = ratio(shoulderWidth, torsoLength);
  values.hipDepth = ratio(hipMid.y - kneeMid.y, torsoLength);
  values.kneeFlex = (kneeLeft + kneeRight) / 2;
  values.hipFlex = (hipLeft + hipRight) / 2;
  values.stanceWidth = ratio(distance(leftAnkle, rightAnkle), shoulderWidth);
  values.kneeSpread = ratio(distance(leftKnee, rightKnee), shoulderWidth);
  values.kneeAsym = Math.abs(kneeLeft - kneeRight);

  if (raisedSide) {
    const raised = SIDE_LANDMARKS[raisedSide];
    const low = SIDE_LANDMARKS[raisedSide === 'left' ? 'right' : 'left'];
    const raisedWristPoint = p[raised.wrist];
    const lowWristPoint = p[low.wrist];

    values.raisedWristLift = ratio(shoulderMid.y - raisedWristPoint.y, torsoLength);
    values.raisedElbow = angleDegrees(
      p[raised.shoulder],
      p[raised.elbow],
      raisedWristPoint,
    );
    values.lowWristOffset = ratio(lowWristPoint.y - hipMid.y, torsoLength);
    values.wristGap = ratio(lowWristPoint.y - raisedWristPoint.y, torsoLength);
    values.raisedWristLateral = ratio(
      Math.abs(raisedWristPoint.x - shoulderMid.x),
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
