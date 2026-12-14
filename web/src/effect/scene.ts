import { distance, midpoint } from '../lib/geometry';
import { POSE_LANDMARK } from '../pose/landmarks';
import { createCutoutSprite } from './cutout';
import { createParticles } from './particles';
import { mulberry32 } from './utils';
import type { Beam, EffectScene, FloorAnchor, GlitchBar, RaisedSide, Rgb, ScreenPoint } from './types';

const SIGIL_RADIUS_PER_TOE_SPAN = 1.5;
const BODY_WIDTH_PER_STANCE = 1.12;
const MIN_TORSO_PX = 20;
const MIN_STANCE_PX = 10;
const BEAM_COUNT = 18;
const GLITCH_BAR_COUNT = 7;

const BEAM_COLORS: readonly Rgb[] = [
  { r: 115, g: 240, b: 255 },
  { r: 255, g: 115, b: 151 },
];
const GLITCH_COLORS: readonly Rgb[] = [
  { r: 105, g: 231, b: 246 },
  { r: 255, g: 118, b: 148 },
];

export interface PoseAnchors {
  anchor: FloorAnchor;
  stance: number;
  /** Points the particle field spawns around. */
  particleAnchors: ScreenPoint[];
}

/**
 * Derives the ground footprint and body centre from a frozen pose.
 * Returns null when the pose is too small on screen to anchor an effect.
 */
export function computeAnchor(
  points: ScreenPoint[],
  raisedSide: RaisedSide,
): PoseAnchors | null {
  const shoulderMid = midpoint(
    points[POSE_LANDMARK.LEFT_SHOULDER],
    points[POSE_LANDMARK.RIGHT_SHOULDER],
  );
  const hipMid = midpoint(points[POSE_LANDMARK.LEFT_HIP], points[POSE_LANDMARK.RIGHT_HIP]);
  const torso = distance(shoulderMid, hipMid);
  const stance = distance(points[POSE_LANDMARK.LEFT_ANKLE], points[POSE_LANDMARK.RIGHT_ANKLE]);
  if (torso < MIN_TORSO_PX || stance < MIN_STANCE_PX) return null;

  const raisedWrist =
    raisedSide === 'right'
      ? points[POSE_LANDMARK.RIGHT_WRIST]
      : points[POSE_LANDMARK.LEFT_WRIST];

  // The two heels and two toe tips define the grounded footprint. The sigil is
  // centred on their average and its diameter is three toe spans.
  const footPoints = [
    POSE_LANDMARK.LEFT_HEEL,
    POSE_LANDMARK.RIGHT_HEEL,
    POSE_LANDMARK.LEFT_FOOT_INDEX,
    POSE_LANDMARK.RIGHT_FOOT_INDEX,
  ].map((index) => points[index]);
  const toeSpan = distance(
    points[POSE_LANDMARK.LEFT_FOOT_INDEX],
    points[POSE_LANDMARK.RIGHT_FOOT_INDEX],
  );

  return {
    anchor: {
      center: {
        x: footPoints.reduce((sum, point) => sum + point.x, 0) / footPoints.length,
        y: footPoints.reduce((sum, point) => sum + point.y, 0) / footPoints.length,
      },
      radius: toeSpan * SIGIL_RADIUS_PER_TOE_SPAN,
      bodyWidth: stance * BODY_WIDTH_PER_STANCE,
      bodyCenter: midpoint(shoulderMid, hipMid),
    },
    stance,
    particleAnchors: [
      raisedWrist,
      points[POSE_LANDMARK.LEFT_ANKLE],
      points[POSE_LANDMARK.RIGHT_ANKLE],
      hipMid,
      shoulderMid,
    ],
  };
}

/**
 * Beams and glitch bars share one seeded stream; keep the draw order stable or
 * every downstream value changes.
 */
export function createRandomField(
  stance: number,
  height: number,
  seed: number,
): { beams: Beam[]; glitchBars: GlitchBar[] } {
  const random = mulberry32(seed);

  const beams = Array.from({ length: BEAM_COUNT }, (_, index) => ({
    offset: (random() - 0.5) * stance * 2.9 + (index % 2 === 0 ? -1 : 1) * 18,
    width: 0.8 + random() * 2.4,
    phase: random() * 720,
    speed: 50 + random() * 170,
    color: random() < 0.7 ? BEAM_COLORS[0] : BEAM_COLORS[1],
  }));

  const glitchBars = Array.from({ length: GLITCH_BAR_COUNT }, () => ({
    y: random() * height,
    height: 2 + random() * 18,
    offset: (random() - 0.5) * 24,
    color: random() < 0.55 ? GLITCH_COLORS[0] : GLITCH_COLORS[1],
  }));

  return { beams, glitchBars };
}

export interface SceneInput {
  snapshot: CanvasImageSource;
  mask: CanvasImageSource;
  points: ScreenPoint[];
  raisedSide: RaisedSide;
  sigil: CanvasImageSource;
  width: number;
  height: number;
  seed: number;
}

/** Freezes one trigger frame into everything the layers need to draw. */
export function createScene(input: SceneInput): EffectScene | null {
  const anchors = computeAnchor(input.points, input.raisedSide);
  if (!anchors) return null;

  const cutout = createCutoutSprite(input.snapshot, input.mask, input.width, input.height);
  if (!cutout) return null;

  const { beams, glitchBars } = createRandomField(anchors.stance, input.height, input.seed);

  return {
    anchor: anchors.anchor,
    cutout,
    sigil: input.sigil,
    posePoints: input.points,
    beams,
    glitchBars,
    particles: createParticles(anchors.particleAnchors, input.width, input.height, input.seed),
  };
}
