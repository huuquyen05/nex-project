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
