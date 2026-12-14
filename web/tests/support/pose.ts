import type { ScreenPoint } from '../../src/effect/types';

/** A synthetic full-body pose in 1280x720 canvas space, left wrist raised. */
export function makePose(): ScreenPoint[] {
  const points: ScreenPoint[] = Array.from({ length: 33 }, () => ({ x: 640, y: 360 }));
  const set = (index: number, x: number, y: number): void => {
    points[index] = { x, y };
  };

  set(11, 540, 200); // left shoulder
  set(12, 740, 200); // right shoulder
  set(13, 530, 330); // left elbow
  set(14, 750, 330); // right elbow
  set(15, 500, 150); // left wrist (raised)
  set(16, 780, 520); // right wrist (low)
  set(23, 570, 380); // left hip
  set(24, 710, 380); // right hip
  set(25, 560, 520); // left knee
  set(26, 720, 520); // right knee
  set(27, 520, 660); // left ankle
  set(28, 760, 660); // right ankle
  set(29, 505, 690); // left heel
  set(30, 775, 690); // right heel
  set(31, 540, 700); // left foot index
  set(32, 740, 700); // right foot index
  return points;
}
