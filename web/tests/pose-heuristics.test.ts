import { describe, expect, it } from 'vitest';
import { angleDegrees } from '../src/core/geometry';
import { evaluatePoseHeuristics } from '../src/core/pose-heuristics';
import type { PoseLandmark } from '../src/core/types';

const WIDTH = 1000;
const HEIGHT = 1000;

function blankLandmarks(): PoseLandmark[] {
  return Array.from({ length: 33 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
    visibility: 0,
  }));
}

function setPoint(
  landmarks: PoseLandmark[],
  index: number,
  x: number,
  y: number,
  visibility = 0.95,
): void {
  landmarks[index] = {
    x: x / WIDTH,
    y: y / HEIGHT,
    z: 0,
    visibility,
  };
}

function targetPose(): PoseLandmark[] {
  const landmarks = blankLandmarks();
  setPoint(landmarks, 11, 450, 300);
  setPoint(landmarks, 12, 550, 300);
  setPoint(landmarks, 13, 400, 210);
  setPoint(landmarks, 14, 560, 360);
  setPoint(landmarks, 15, 480, 130);
  setPoint(landmarks, 16, 520, 450);
  setPoint(landmarks, 23, 470, 450);
  setPoint(landmarks, 24, 530, 450);
  setPoint(landmarks, 25, 350, 460);
  setPoint(landmarks, 26, 650, 460);
  setPoint(landmarks, 27, 300, 640);
  setPoint(landmarks, 28, 700, 640);
  return landmarks;
}

function standingPose(): PoseLandmark[] {
  const landmarks = blankLandmarks();
  setPoint(landmarks, 11, 450, 300);
  setPoint(landmarks, 12, 550, 300);
  setPoint(landmarks, 13, 440, 410);
  setPoint(landmarks, 14, 560, 410);
  setPoint(landmarks, 15, 430, 520);
  setPoint(landmarks, 16, 570, 520);
  setPoint(landmarks, 23, 470, 450);
  setPoint(landmarks, 24, 530, 450);
  setPoint(landmarks, 25, 455, 600);
  setPoint(landmarks, 26, 545, 600);
  setPoint(landmarks, 27, 445, 760);
  setPoint(landmarks, 28, 555, 760);
  return landmarks;
}

describe('angleDegrees', () => {
  it('measures a right angle', () => {
    const angle = angleDegrees({ x: 0, y: 10 }, { x: 0, y: 0 }, { x: 10, y: 0 });
    expect(angle).toBeCloseTo(90, 4);
  });

  it('returns NaN for a zero-length segment', () => {
    expect(
      angleDegrees({ x: 0, y: 0 }, { x: 0, y: 0 }, { x: 10, y: 0 }),
    ).toBeNaN();
  });
});

describe('evaluatePoseHeuristics', () => {
  it('scores a synthetic target pose highly and matches the expected side', () => {
    const evaluation = evaluatePoseHeuristics(targetPose(), WIDTH, HEIGHT);

    expect(evaluation.fullBody).toBe(true);
    expect(evaluation.raisedSide).toBe('left');
    expect(evaluation.score).toBeGreaterThanOrEqual(85);
    expect(evaluation.rules.find((rule) => rule.id === 'stance')?.passed).toBe(true);
    expect(evaluation.rules.find((rule) => rule.id === 'raisedArm')?.passed).toBe(true);
    expect(evaluation.rules.find((rule) => rule.id === 'squat')?.passed).toBe(true);
  });

  it('does not match a standing pose', () => {
    const evaluation = evaluatePoseHeuristics(standingPose(), WIDTH, HEIGHT);

    expect(evaluation.fullBody).toBe(true);
    expect(evaluation.score).toBeLessThan(50);
  });

  it('mirrors the score and changes the raised side', () => {
    const mirrored = targetPose().map((landmark) => ({
      ...landmark,
      x: 1 - landmark.x,
    }));
    const pairs = [
      [11, 12],
      [13, 14],
      [15, 16],
      [23, 24],
      [25, 26],
      [27, 28],
    ];
    for (const [left, right] of pairs) {
      [mirrored[left], mirrored[right]] = [mirrored[right], mirrored[left]];
    }

    const evaluation = evaluatePoseHeuristics(mirrored, WIDTH, HEIGHT);

    expect(evaluation.fullBody).toBe(true);
    expect(evaluation.raisedSide).toBe('right');
    expect(evaluation.score).toBeGreaterThanOrEqual(85);
  });

  it('rejects incomplete bodies', () => {
    const incomplete = targetPose();
    incomplete[27] = { ...incomplete[27], visibility: 0.1 };

    const evaluation = evaluatePoseHeuristics(incomplete, WIDTH, HEIGHT);

    expect(evaluation.fullBody).toBe(false);
    expect(evaluation.score).toBe(0);
    expect(evaluation.rules.find((rule) => rule.id === 'visibility')?.passed).toBe(false);
  });
});
