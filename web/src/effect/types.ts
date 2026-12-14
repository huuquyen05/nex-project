import type { CutoutSprite } from './cutout';

export interface ScreenPoint {
  x: number;
  y: number;
}

export type RaisedSide = 'left' | 'right' | null;

export interface EffectTriggerInput {
  snapshot: CanvasImageSource;
  mask: CanvasImageSource;
  points: ScreenPoint[];
  raisedSide: RaisedSide;
  now: number;
}

export interface EffectCallbacks {
  onStart?: () => void;
  onEnd?: () => void;
}

/** How long the effect renders, and how long the trigger stays locked out afterwards. */
export const EFFECT_DURATION_S = 3.6;
export const EFFECT_COOLDOWN_S = 1.2;

export interface Rgb {
  r: number;
  g: number;
  b: number;
}

export interface Beam {
  offset: number;
  width: number;
  phase: number;
  /**
   * Reserved: part of the seeded sequence, but the beam animation does not read
   * it. Removing it shifts every later random draw and changes the effect.
   */
  speed: number;
  color: Rgb;
}

export interface GlitchBar {
  y: number;
  height: number;
  offset: number;
  color: Rgb;
}

/** Grounded footprint the floor sigil and the shockwaves are built from. */
export interface FloorAnchor {
  center: ScreenPoint;
  radius: number;
  bodyWidth: number;
  bodyCenter: ScreenPoint;
}

export type ParticleKind = 'spark' | 'mote' | 'shard';

export interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  life: number;
  delay: number;
  angle: number;
  spin: number;
  color: string;
  kind: ParticleKind;
}

/** Everything derived from the frozen trigger frame. Rebuilt on every trigger. */
export interface EffectScene {
  anchor: FloorAnchor;
  cutout: CutoutSprite;
  sigil: CanvasImageSource;
  posePoints: ScreenPoint[];
  beams: Beam[];
  glitchBars: GlitchBar[];
  particles: Particle[];
}

/** Per-frame drawing context handed to each layer. */
export interface EffectFrame {
  ctx: CanvasRenderingContext2D;
  scene: EffectScene;
  elapsed: number;
  poseOverlay: boolean;
  reducedMotion: boolean;
}

export type EffectLayer = (frame: EffectFrame) => void;
