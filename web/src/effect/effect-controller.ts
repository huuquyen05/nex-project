import { POSE_LANDMARK_COUNT } from '../pose/landmarks';
import { renderEffect } from './layers';
import { createScene } from './scene';
import { createSigil } from './sigil';
import { EFFECT_COOLDOWN_S, EFFECT_DURATION_S } from './types';
import type { EffectCallbacks, EffectScene, EffectTriggerInput } from './types';

/**
 * Owns the effect's lifecycle: when it may start, how long it runs, and what it
 * renders. Everything derived from the trigger frame lives in an EffectScene;
 * everything drawn lives in the layer pipeline.
 */
export class EffectController {
  private readonly sigil = createSigil();
  private scene: EffectScene | null = null;
  private active = false;
  private startedAt = 0;
  private cooldownUntil = 0;
  private poseOverlay = true;
  private readonly reducedMotion = window.matchMedia(
    '(prefers-reduced-motion: reduce)',
  ).matches;

  constructor(
    private readonly ctx: CanvasRenderingContext2D,
    private readonly callbacks: EffectCallbacks = {},
  ) {}

  get isActive(): boolean {
    return this.active;
  }

  setPoseOverlay(enabled: boolean): void {
    this.poseOverlay = enabled;
  }

  cooldownRemaining(now = performance.now()): number {
    return Math.max(0, this.cooldownUntil - now);
  }

  canTrigger(now = performance.now()): boolean {
    return !this.active && now >= this.cooldownUntil;
  }

  trigger(input: EffectTriggerInput): boolean {
    if (!this.canTrigger(input.now) || input.points.length < POSE_LANDMARK_COUNT) return false;

    const scene = createScene({
      snapshot: input.snapshot,
      mask: input.mask,
      points: input.points,
      raisedSide: input.raisedSide,
      sigil: this.sigil,
      width: this.ctx.canvas.width,
      height: this.ctx.canvas.height,
      seed: Math.floor(input.now) % 100000,
    });
    if (!scene) return false;

    this.scene = scene;
    this.startedAt = input.now;
    this.cooldownUntil = input.now + EFFECT_DURATION_S * 1000 + EFFECT_COOLDOWN_S * 1000;
    this.active = true;
    this.callbacks.onStart?.();
    return true;
  }

  render(now: number): void {
    if (!this.active || !this.scene) return;

    const elapsed = (now - this.startedAt) / 1000;
    if (elapsed >= EFFECT_DURATION_S) {
      this.active = false;
      this.callbacks.onEnd?.();
      return;
    }

    renderEffect({
      ctx: this.ctx,
      scene: this.scene,
      elapsed,
      poseOverlay: this.poseOverlay,
      reducedMotion: this.reducedMotion,
    });
  }
}
