import { describe, expect, it } from 'vitest';
import { createParticles } from '../src/effect/particles';
import { computeAnchor, createRandomField } from '../src/effect/scene';
import { envelope } from '../src/effect/utils';
import { makePose } from './support/pose';

describe('envelope', () => {
  const fade = (time: number) => envelope(time, 0, 0.2, 3.15, 3.6);

  it('is zero before the window, one on the plateau, and zero after', () => {
    expect(fade(0)).toBe(0);
    expect(fade(0.1)).toBeGreaterThan(0);
    expect(fade(0.1)).toBeLessThan(1);
    expect(fade(1)).toBe(1);
    expect(fade(2)).toBe(1);
    expect(fade(3.3)).toBeGreaterThan(0);
    expect(fade(3.3)).toBeLessThan(1);
    expect(fade(3.6)).toBe(0);
  });

  it('stays finite for a degenerate window', () => {
    expect(Number.isFinite(envelope(0.5, 1, 1, 1, 1))).toBe(true);
  });
});

describe('computeAnchor', () => {
  it('centres the sigil on the heels and toe tips', () => {
    const result = computeAnchor(makePose(), 'left');

    expect(result).not.toBeNull();
    // Heels (505, 690) & (775, 690) and toe tips (540, 700) & (740, 700).
    expect(result?.anchor.center).toEqual({ x: 640, y: 695 });
    // Toe span is 200px, and the sigil diameter is three spans.
    expect(result?.anchor.radius).toBeCloseTo(300, 6);
    // Stance is 240px; body width is 1.12 stances.
    expect(result?.anchor.bodyWidth).toBeCloseTo(268.8, 6);
    expect(result?.anchor.bodyCenter).toEqual({ x: 640, y: 290 });
  });

  it('spawns particles around the raised wrist', () => {
    expect(computeAnchor(makePose(), 'left')?.particleAnchors[0]).toEqual({ x: 500, y: 150 });
    expect(computeAnchor(makePose(), 'right')?.particleAnchors[0]).toEqual({ x: 780, y: 520 });
  });

  it('rejects a pose too small to anchor an effect', () => {
    const pose = makePose();
    pose[23] = { x: 640, y: 205 };
    pose[24] = { x: 641, y: 205 };

    expect(computeAnchor(pose, 'left')).toBeNull();
  });
});

describe('createRandomField', () => {
  it('is deterministic for a seed and differs across seeds', () => {
    const first = createRandomField(240, 720, 0);
    const repeat = createRandomField(240, 720, 0);
    const other = createRandomField(240, 720, 1);

    expect(repeat).toEqual(first);
    expect(other.beams).not.toEqual(first.beams);
    expect(first.beams).toHaveLength(18);
    expect(first.glitchBars).toHaveLength(7);
  });
});

describe('createParticles', () => {
  it('is deterministic for a seed', () => {
    const anchors = [{ x: 500, y: 150 }];

    expect(createParticles(anchors, 1280, 720, 0)).toEqual(createParticles(anchors, 1280, 720, 0));
    expect(createParticles(anchors, 1280, 720, 0)).toHaveLength(158);
  });
});
