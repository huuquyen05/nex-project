export type PoseSide = 'left' | 'right';

export type RuleId =
  | 'visibility'
  | 'facing'
  | 'upright'
  | 'squat'
  | 'stance'
  | 'raisedArm'
  | 'elbow'
  | 'lowHand'
  | 'kneesOut';

export interface Point {
  x: number;
  y: number;
}

export interface PoseLandmark extends Point {
  z: number;
  visibility: number;
}

export interface RuleDefinition {
  id: RuleId;
  label: string;
  target: string;
  weight: number;
}

export interface RuleResult extends RuleDefinition {
  score: number;
  passed: boolean;
  value: string;
}

export interface PoseMetrics {
  minVisibility: number;
  torsoAngle: number;
  frontality: number;
  kneeAngleAvg: number;
  hipAngleAvg: number;
  raisedElbowAngle: number;
  stanceRatio: number;
  kneeRatio: number;
  wristGap: number;
  raisedWristLift: number;
  lowWristOffset: number;
  hipDepth: number;
}

export interface PoseEvaluation {
  /** Weighted 0–100 heuristic score. Zero when the body is not fully visible. */
  score: number;
  fullBody: boolean;
  rules: RuleResult[];
  metrics: PoseMetrics;
  raisedSide: PoseSide | null;
}

export interface PoseInference {
  landmarks: PoseLandmark[] | null;
  inferenceMs: number;
  poseCount: number;
}
