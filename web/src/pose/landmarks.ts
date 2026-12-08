/**
 * Named MediaPipe pose landmark indices. The numeric values are the order of
 * the 33-point pose model; never use raw indexes in feature code.
 */
export const POSE_LANDMARK = {
  NOSE: 0,
  LEFT_EYE_INNER: 1,
  LEFT_EYE: 2,
  LEFT_EYE_OUTER: 3,
  RIGHT_EYE_INNER: 4,
  RIGHT_EYE: 5,
  RIGHT_EYE_OUTER: 6,
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  MOUTH_LEFT: 9,
  MOUTH_RIGHT: 10,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_PINKY: 17,
  RIGHT_PINKY: 18,
  LEFT_INDEX: 19,
  RIGHT_INDEX: 20,
  LEFT_THUMB: 21,
  RIGHT_THUMB: 22,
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

export type PoseLandmarkIndex = (typeof POSE_LANDMARK)[keyof typeof POSE_LANDMARK];

export const POSE_LANDMARK_COUNT = 33;

export type PoseSide = 'left' | 'right';

export interface SideLandmarks {
  shoulder: PoseLandmarkIndex;
  elbow: PoseLandmarkIndex;
  wrist: PoseLandmarkIndex;
  hip: PoseLandmarkIndex;
  knee: PoseLandmarkIndex;
  ankle: PoseLandmarkIndex;
}

/** Joints that must be visible before the full-body match can succeed. */
export const CRITICAL_LANDMARKS: readonly PoseLandmarkIndex[] = [
  POSE_LANDMARK.LEFT_SHOULDER,
  POSE_LANDMARK.RIGHT_SHOULDER,
  POSE_LANDMARK.LEFT_ELBOW,
  POSE_LANDMARK.RIGHT_ELBOW,
  POSE_LANDMARK.LEFT_WRIST,
  POSE_LANDMARK.RIGHT_WRIST,
  POSE_LANDMARK.LEFT_HIP,
  POSE_LANDMARK.RIGHT_HIP,
  POSE_LANDMARK.LEFT_KNEE,
  POSE_LANDMARK.RIGHT_KNEE,
  POSE_LANDMARK.LEFT_ANKLE,
  POSE_LANDMARK.RIGHT_ANKLE,
];

export const SIDE_LANDMARKS: Record<PoseSide, SideLandmarks> = {
  left: {
    shoulder: POSE_LANDMARK.LEFT_SHOULDER,
    elbow: POSE_LANDMARK.LEFT_ELBOW,
    wrist: POSE_LANDMARK.LEFT_WRIST,
    hip: POSE_LANDMARK.LEFT_HIP,
    knee: POSE_LANDMARK.LEFT_KNEE,
    ankle: POSE_LANDMARK.LEFT_ANKLE,
  },
  right: {
    shoulder: POSE_LANDMARK.RIGHT_SHOULDER,
    elbow: POSE_LANDMARK.RIGHT_ELBOW,
    wrist: POSE_LANDMARK.RIGHT_WRIST,
    hip: POSE_LANDMARK.RIGHT_HIP,
    knee: POSE_LANDMARK.RIGHT_KNEE,
    ankle: POSE_LANDMARK.RIGHT_ANKLE,
  },
};
