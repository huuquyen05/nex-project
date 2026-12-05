import {
  CRITICAL_LANDMARKS,
  LANDMARK,
  angleDegrees,
  average,
  bandScore,
  clamp01,
  distance,
  fallingScore,
  midpoint,
  risingScore,
  toPixels,
  torsoLeanDegrees,
} from './geometry';
import type {
  PoseEvaluation,
  PoseLandmark,
  PoseMetrics,
  PoseSide,
  RuleDefinition,
  RuleId,
  RuleResult,
} from './types';

export const MIN_VISIBILITY = 0.35;
export const RULE_PASS_SCORE = 0.55;

export const HEURISTIC_DEFAULTS = {
  matchScore: 70,
  holdMs: 450,
} as const;

export const RULE_DEFINITIONS: RuleDefinition[] = [
  {
    id: 'visibility',
    label: 'Full body visible',
    target: 'all critical joints ≥ 35%',
    weight: 0,
  },
  {
    id: 'facing',
    label: 'Facing camera',
    target: 'shoulders 0.50–1.20× torso',
    weight: 0.06,
  },
  {
    id: 'upright',
    label: 'Torso upright',
    target: 'lean ≤ 20°',
    weight: 0.12,
  },
  {
    id: 'squat',
    label: 'Deep squat',
    target: 'knees bent, hips at knee level',
    weight: 0.2,
  },
  {
    id: 'stance',
    label: 'Wide stance',
    target: 'ankles ≥ 1.6× shoulders',
    weight: 0.18,
  },
  {
    id: 'raisedArm',
    label: 'One hand raised',
    target: 'wrist above shoulder',
    weight: 0.16,
  },
  {
    id: 'elbow',
    label: 'Raised elbow bent',
    target: 'elbow 40–145°',
    weight: 0.08,
  },
  {
    id: 'lowHand',
    label: 'Other hand low',
    target: 'wrist near waist',
    weight: 0.1,
  },
  {
    id: 'kneesOut',
    label: 'Knees open',
    target: 'knees ≥ 1.4× shoulders',
    weight: 0.1,
  },
];

const SIDE = {
  left: {
    shoulder: LANDMARK.LEFT_SHOULDER,
    elbow: LANDMARK.LEFT_ELBOW,
    wrist: LANDMARK.LEFT_WRIST,
    hip: LANDMARK.LEFT_HIP,
    knee: LANDMARK.LEFT_KNEE,
    ankle: LANDMARK.LEFT_ANKLE,
  },
  right: {
    shoulder: LANDMARK.RIGHT_SHOULDER,
    elbow: LANDMARK.RIGHT_ELBOW,
    wrist: LANDMARK.RIGHT_WRIST,
    hip: LANDMARK.RIGHT_HIP,
    knee: LANDMARK.RIGHT_KNEE,
    ankle: LANDMARK.RIGHT_ANKLE,
  },
} as const;

function ratio(numerator: number, denominator: number): number {
  return denominator > 1e-6 ? numerator / denominator : Number.NaN;
}

function valueText(value: number, digits: number, suffix: string): string {
  return Number.isFinite(value) ? `${value.toFixed(digits)}${suffix}` : '—';
}

function result(
  definition: RuleDefinition,
  score: number,
  passed: boolean,
  value: string,
): RuleResult {
  return { ...definition, score: clamp01(score), passed, value };
}

/**
 * Stage 1 baseline: hand-authored geometric checks for the held Akaza pose.
 * This is intentionally not a learned model yet.
 */
export function evaluatePoseHeuristics(
  landmarks: PoseLandmark[],
  imageWidth: number,
  imageHeight: number,
): PoseEvaluation {
  const points = landmarks.map((landmark) =>
    toPixels(landmark, imageWidth, imageHeight),
  );
  const minVisibility = CRITICAL_LANDMARKS.reduce((minimum, index) => {
    return Math.min(minimum, landmarks[index]?.visibility ?? 0);
  }, 1);

  const allPresent = CRITICAL_LANDMARKS.every((index) => Boolean(landmarks[index]));
  const fullBody = allPresent && minVisibility >= MIN_VISIBILITY;

  const leftShoulder = points[LANDMARK.LEFT_SHOULDER];
  const rightShoulder = points[LANDMARK.RIGHT_SHOULDER];
  const leftWrist = points[LANDMARK.LEFT_WRIST];
  const rightWrist = points[LANDMARK.RIGHT_WRIST];
  const leftHip = points[LANDMARK.LEFT_HIP];
  const rightHip = points[LANDMARK.RIGHT_HIP];
  const leftKnee = points[LANDMARK.LEFT_KNEE];
  const rightKnee = points[LANDMARK.RIGHT_KNEE];
  const leftAnkle = points[LANDMARK.LEFT_ANKLE];
  const rightAnkle = points[LANDMARK.RIGHT_ANKLE];

  const shoulderMid = midpoint(leftShoulder, rightShoulder);
  const hipMid = midpoint(leftHip, rightHip);
  const kneeMid = midpoint(leftKnee, rightKnee);

  const torsoLength = distance(hipMid, shoulderMid);
  const shoulderWidth = distance(leftShoulder, rightShoulder);
  const ankleWidth = distance(leftAnkle, rightAnkle);
  const kneeWidth = distance(leftKnee, rightKnee);

  const frontality = ratio(shoulderWidth, torsoLength);
  const stanceRatio = ratio(ankleWidth, shoulderWidth);
  const kneeRatio = ratio(kneeWidth, shoulderWidth);
  const torsoAngle = torsoLeanDegrees(hipMid, shoulderMid);
  const hipDepth = ratio(hipMid.y - kneeMid.y, torsoLength);

  const kneeAngleLeft = angleDegrees(leftHip, leftKnee, leftAnkle);
  const kneeAngleRight = angleDegrees(rightHip, rightKnee, rightAnkle);
  const kneeAngleAvg = average([kneeAngleLeft, kneeAngleRight]);

  const hipAngleLeft = angleDegrees(leftShoulder, leftHip, leftKnee);
  const hipAngleRight = angleDegrees(rightShoulder, rightHip, rightKnee);
  const hipAngleAvg = average([hipAngleLeft, hipAngleRight]);

  const leftVisible = landmarks[LANDMARK.LEFT_WRIST]?.visibility >= MIN_VISIBILITY;
  const rightVisible = landmarks[LANDMARK.RIGHT_WRIST]?.visibility >= MIN_VISIBILITY;

  let raisedSide: PoseSide | null = null;
  if (leftVisible && rightVisible) {
    raisedSide = leftWrist.y <= rightWrist.y ? 'left' : 'right';
  } else if (leftVisible) {
    raisedSide = 'left';
  } else if (rightVisible) {
    raisedSide = 'right';
  }

  const raised = raisedSide ? SIDE[raisedSide] : null;
  const lowSide: PoseSide | null =
    raisedSide === 'left' ? 'right' : raisedSide === 'right' ? 'left' : null;
  const lowWristIndex = lowSide === 'left'
    ? LANDMARK.LEFT_WRIST
    : lowSide === 'right'
      ? LANDMARK.RIGHT_WRIST
      : -1;

  const raisedWristLift = raised
    ? ratio(shoulderMid.y - points[raised.wrist].y, torsoLength)
    : Number.NaN;
  const lowWrist = lowWristIndex >= 0 ? points[lowWristIndex] : null;
  const lowWristVisible =
    lowWristIndex >= 0
      ? (landmarks[lowWristIndex]?.visibility ?? 0) >= MIN_VISIBILITY
      : false;
  const lowWristOffset =
    lowWrist && lowWristVisible
      ? ratio(lowWrist.y - hipMid.y, torsoLength)
      : Number.NaN;
  const wristGap =
    lowWrist && lowWristVisible && raised
      ? ratio(lowWrist.y - points[raised.wrist].y, torsoLength)
      : Number.NaN;

  const raisedElbowAngle = raised
    ? angleDegrees(
        points[raised.shoulder],
        points[raised.elbow],
        points[raised.wrist],
      )
    : Number.NaN;

  const kneeBendScore = fallingScore(kneeAngleAvg, 115, 155);
  const hipFlexScore = fallingScore(hipAngleAvg, 110, 155);
  const hipDepthScore = risingScore(hipDepth, -0.25, 0.05);
  const squatScore =
    kneeBendScore * 0.5 + hipDepthScore * 0.3 + hipFlexScore * 0.2;

  const definitions = Object.fromEntries(
    RULE_DEFINITIONS.map((definition) => [definition.id, definition]),
  ) as Record<RuleId, RuleDefinition>;

  const rules: RuleResult[] = [
    result(
      definitions.visibility,
      fullBody ? 1 : clamp01(minVisibility / MIN_VISIBILITY),
      fullBody,
      `${(minVisibility * 100).toFixed(0)}% min`,
    ),
    result(
      definitions.facing,
      bandScore(frontality, 0.5, 1.2, 0.25, 1.55),
      bandScore(frontality, 0.5, 1.2, 0.25, 1.55) >= RULE_PASS_SCORE,
      valueText(frontality, 2, '×'),
    ),
    result(
      definitions.upright,
      fallingScore(torsoAngle, 12, 32),
      fallingScore(torsoAngle, 12, 32) >= RULE_PASS_SCORE,
      valueText(torsoAngle, 0, '° lean'),
    ),
    result(
      definitions.squat,
      squatScore,
      squatScore >= RULE_PASS_SCORE,
      valueText(kneeAngleAvg, 0, '° knees'),
    ),
    result(
      definitions.stance,
      risingScore(stanceRatio, 1.25, 1.95),
      risingScore(stanceRatio, 1.25, 1.95) >= RULE_PASS_SCORE,
      valueText(stanceRatio, 2, '× shoulders'),
    ),
    result(
      definitions.raisedArm,
      risingScore(raisedWristLift, 0.05, 0.4),
      risingScore(raisedWristLift, 0.05, 0.4) >= RULE_PASS_SCORE,
      Number.isFinite(raisedWristLift)
        ? `${raisedWristLift >= 0 ? '+' : ''}${raisedWristLift.toFixed(2)} torso`
        : '—',
    ),
    result(
      definitions.elbow,
      bandScore(raisedElbowAngle, 40, 145, 15, 170),
      bandScore(raisedElbowAngle, 40, 145, 15, 170) >= RULE_PASS_SCORE,
      valueText(raisedElbowAngle, 0, '°'),
    ),
    result(
      definitions.lowHand,
      bandScore(lowWristOffset, -0.15, 0.55, -0.6, 1.1),
      bandScore(lowWristOffset, -0.15, 0.55, -0.6, 1.1) >= RULE_PASS_SCORE,
      valueText(lowWristOffset, 2, ' torso'),
    ),
    result(
      definitions.kneesOut,
      risingScore(kneeRatio, 1.2, 1.8),
      risingScore(kneeRatio, 1.2, 1.8) >= RULE_PASS_SCORE,
      valueText(kneeRatio, 2, '× shoulders'),
    ),
  ];

  const scoreRules = rules.filter((rule) => rule.weight > 0);
  const totalWeight = scoreRules.reduce((sum, rule) => sum + rule.weight, 0);
  const weightedScore =
    totalWeight > 0
      ? scoreRules.reduce((sum, rule) => sum + rule.score * rule.weight, 0) /
        totalWeight
      : 0;

  const metrics: PoseMetrics = {
    minVisibility,
    torsoAngle,
    frontality,
    kneeAngleAvg,
    hipAngleAvg,
    raisedElbowAngle,
    stanceRatio,
    kneeRatio,
    wristGap,
    raisedWristLift,
    lowWristOffset,
    hipDepth,
  };

  return {
    score: fullBody ? Math.round(clamp01(weightedScore) * 100) : 0,
    fullBody,
    rules,
    metrics,
    raisedSide,
  };
}
