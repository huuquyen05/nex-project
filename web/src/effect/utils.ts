/** Numeric helpers shared by the effect pipeline: easing, clamping, and seeded randomness. */

import type { Rgb } from './types';

export const TAU = Math.PI * 2;

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function smoothstep(edge0: number, edge1: number, value: number): number {
  if (edge0 === edge1) return value < edge0 ? 0 : 1;
  const x = clamp((value - edge0) / (edge1 - edge0), 0, 1);
  return x * x * (3 - 2 * x);
}

/**
 * Fade-in/fade-out window for one effect layer: 0 before `inStart`, 1 between
 * `inEnd` and `outStart`, and 0 again after `outEnd`.
 */
export function envelope(
  time: number,
  inStart: number,
  inEnd: number,
  outStart: number,
  outEnd: number,
): number {
  return smoothstep(inStart, inEnd, time) * (1 - smoothstep(outStart, outEnd, time));
}

export function easeOutCubic(value: number): number {
  return 1 - (1 - clamp(value, 0, 1)) ** 3;
}

export function rgba(color: Rgb, alpha: number): string {
  return `rgba(${color.r}, ${color.g}, ${color.b}, ${alpha})`;
}

/** Deterministic PRNG so every effect run is reproducible from its trigger time. */
export function mulberry32(seed: number): () => number {
  let value = seed;
  return () => {
    value |= 0;
    value = (value + 0x6d2b79f5) | 0;
    let t = value;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
