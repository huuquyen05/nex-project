import { describe, expect, it } from 'vitest';
import baseline from './fixtures/effect-golden.json';
import { FakeCanvas, type RecordedOp, installFakeDom } from './support/fake-canvas';
import { makePose } from './support/pose';

/**
 * Pins the exact drawing sequence of the effect pipeline.
 *
 * The effect is a 3.6s timeline of canvas operations, so this test records every
 * operation the controller performs and compares a normalised signature against
 * the committed baseline. It drives only the public API, so it stays valid
 * across internal refactors.
 *
 * To re-record after an intentional visual change: set RECORD to true, run
 * `npx vitest run tests/effect.test.ts`, copy the logged GOLDEN line into
 * tests/fixtures/effect-golden.json, then set RECORD back to false.
 */

const RECORD = false;

const FRAME_WIDTH = 1280;
const FRAME_HEIGHT = 720;
const TRIGGER_NOW = 1_000_000;
const SAMPLE_TIMES = [0.1, 1.0, 3.0];


function fnv1a(input: string): string {
  let hash = 0xcbf29ce484222325n;
  const prime = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (let index = 0; index < input.length; index += 1) {
    hash ^= BigInt(input.charCodeAt(index));
    hash = (hash * prime) & mask;
  }
  return hash.toString(16).padStart(16, '0');
}

function signature(ops: RecordedOp[]) {
  const counts: Record<string, number> = {};
  for (const op of ops) counts[op.op] = (counts[op.op] ?? 0) + 1;
  return { ops: ops.length, counts, hash: fnv1a(JSON.stringify(ops)) };
}

describe('effect rendering', () => {
  it('matches the recorded drawing sequence', async () => {
    installFakeDom();
    const { EffectController } = await import('../src/effect/effect-controller');

    const canvas = new FakeCanvas(FRAME_WIDTH, FRAME_HEIGHT);
    const recorder = canvas.getContext();
    const controller = new EffectController(recorder as unknown as CanvasRenderingContext2D);

    const started = controller.trigger({
      snapshot: new FakeCanvas(640, 360) as unknown as CanvasImageSource,
      mask: new FakeCanvas(256, 256) as unknown as CanvasImageSource,
      points: makePose(),
      raisedSide: 'left',
      now: TRIGGER_NOW,
    });
    expect(started).toBe(true);
    expect(controller.isActive).toBe(true);

    const frames = SAMPLE_TIMES.map((seconds) => {
      recorder.ops.length = 0;
      controller.render(TRIGGER_NOW + seconds * 1000);
      return { seconds, ...signature(recorder.ops) };
    });

    if (RECORD) {
      console.log(`GOLDEN ${JSON.stringify({ frames })}`);
      return;
    }

    expect(frames).toEqual(baseline.frames);
  });
});
