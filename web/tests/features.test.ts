import { describe, expect, it } from 'vitest';
import {
  FEATURE_SPECS,
  extractFeatures,
  type FeatureKey,
  type Landmark,
} from '../src/features';
import fixture from './fixtures/target_landmarks.json';

const PYTHON_KEYS: Record<FeatureKey, string> = {
  torsoLean: 'torso_lean_deg',
  shoulderTilt: 'shoulder_tilt_deg',
  frontality: 'frontality',
  hipDepth: 'hip_depth',
  kneeFlex: 'knee_flex_avg_deg',
  hipFlex: 'hip_flex_avg_deg',
  stanceWidth: 'stance_width',
  kneeSpread: 'knee_spread',
  kneeAsym: 'knee_asym_deg',
  raisedWristLift: 'raised_wrist_lift',
  raisedElbow: 'raised_elbow_angle_deg',
  lowWristOffset: 'low_wrist_offset',
  wristGap: 'wrist_height_gap',
  raisedWristLateral: 'raised_wrist_lateral',
};

function blankPose(): Landmark[] {
  return Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.5, visibility: 0 }));
}

function setPoint(
  pose: Landmark[],
  index: number,
  x: number,
  y: number,
  visibility = 0.95,
): void {
  pose[index] = { x: x / 1000, y: y / 1000, visibility };
}

function standingPose(): Landmark[] {
  const pose = blankPose();
  setPoint(pose, 11, 450, 300);
  setPoint(pose, 12, 550, 300);
  setPoint(pose, 13, 440, 410);
  setPoint(pose, 14, 560, 410);
  setPoint(pose, 15, 430, 520);
  setPoint(pose, 16, 570, 520);
  setPoint(pose, 23, 470, 450);
  setPoint(pose, 24, 530, 450);
  setPoint(pose, 25, 455, 600);
  setPoint(pose, 26, 545, 600);
  setPoint(pose, 27, 445, 760);
  setPoint(pose, 28, 555, 760);
  return pose;
}

describe('extractFeatures', () => {
  it('matches the Python feature extraction on a real reference frame', () => {
    const result = extractFeatures(
      fixture.landmarks,
      fixture.image_width,
      fixture.image_height,
    );

    expect(result).not.toBeNull();
    expect(result?.fullBody).toBe(true);
    expect(result?.raisedSide).toBe('left');
    expect(result?.inRangeCount).toBe(FEATURE_SPECS.length);
    expect(result?.matched).toBe(true);

    for (const spec of FEATURE_SPECS) {
      const expected = (fixture.features as Record<string, unknown>)[
        PYTHON_KEYS[spec.key]
      ];
      expect(typeof expected, spec.key).toBe('number');
      expect(result?.values[spec.key], spec.key).toBeCloseTo(expected as number, 6);
    }
  });

  it('rejects a standing pose and does not call it a match', () => {
    const result = extractFeatures(standingPose(), 1000, 1000);

    expect(result).not.toBeNull();
    expect(result?.fullBody).toBe(true);
    expect(result?.matched).toBe(false);
    expect(result!.inRangeCount).toBeLessThan(FEATURE_SPECS.length);
  });

  it('requires every critical joint to be visible', () => {
    const pose = standingPose();
    pose[27] = { ...pose[27], visibility: 0.1 };

    const result = extractFeatures(pose, 1000, 1000);

    expect(result?.fullBody).toBe(false);
    expect(result?.matched).toBe(false);
  });

  it('normalizes the shoulder line to an acute angle', () => {
    const pose = fixture.landmarks.map((landmark) => ({ ...landmark }));
    [pose[11].x, pose[12].x] = [pose[12].x, pose[11].x];

    const result = extractFeatures(pose, fixture.image_width, fixture.image_height);

    expect(result?.values.shoulderTilt).toBeGreaterThan(0);
    expect(result?.values.shoulderTilt).toBeLessThan(90);
  });

  it('returns null for malformed landmarks', () => {
    expect(extractFeatures([], 1000, 1000)).toBeNull();
  });
});
