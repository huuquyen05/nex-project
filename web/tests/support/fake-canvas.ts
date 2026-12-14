/**
 * A recording 2D canvas implementation for tests.
 *
 * The effect pipeline is pure canvas drawing, so the only way to pin its
 * behaviour without a browser is to record every operation it performs. The
 * recorded log is normalised (colours become numeric tuples, images become
 * stable handles) so that refactors which keep the same drawing sequence
 * produce the same log.
 */

type StyleState = {
  fillStyle: unknown;
  strokeStyle: unknown;
  globalAlpha: number;
  globalCompositeOperation: string;
  lineWidth: number;
  lineCap: string;
  lineJoin: string;
  shadowColor: string;
  shadowBlur: number;
  filter: string;
};

export interface RecordedOp {
  op: string;
  args: unknown[];
  state?: Record<string, unknown>;
}

const ROUND = 1_000_000;

function round(value: number): number {
  return Math.round(value * ROUND) / ROUND;
}

function normalizeColor(value: unknown): unknown {
  if (typeof value !== 'string') return value;

  const rgba = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*(?:,\s*([\d.]+)\s*)?\)$/.exec(
    value,
  );
  if (rgba) {
    return [
      round(Number(rgba[1])),
      round(Number(rgba[2])),
      round(Number(rgba[3])),
      rgba[4] === undefined ? 1 : round(Number(rgba[4])),
    ];
  }

  const hex = /^#([0-9a-f]{6})$/i.exec(value);
  if (hex) {
    const packed = Number.parseInt(hex[1], 16);
    return [(packed >> 16) & 255, (packed >> 8) & 255, packed & 255, 1];
  }

  return value.toLowerCase();
}

function normalizeStyle(value: unknown): unknown {
  if (value instanceof FakeGradient) {
    return {
      kind: value.kind,
      stops: value.stops.map(([offset, color]) => [round(offset), normalizeColor(color)]),
    };
  }
  return normalizeColor(value);
}

let nextCanvasId = 0;

export class FakeGradient {
  readonly stops: Array<[number, unknown]> = [];

  constructor(readonly kind: 'linear' | 'radial') {}

  addColorStop(offset: number, color: string): void {
    this.stops.push([offset, color]);
  }
}

export class FakeCanvas {
  readonly id: number;
  width: number;
  height: number;
  readonly contexts: FakeContext[] = [];

  constructor(width = 960, height = 540) {
    this.id = nextCanvasId++;
    this.width = width;
    this.height = height;
  }

  getContext(): FakeContext {
    const context = new FakeContext(this);
    this.contexts.push(context);
    return context;
  }
}

function imageHandle(value: unknown): unknown {
  if (value instanceof FakeCanvas) return `canvas#${value.id}`;
  return 'image';
}

export class FakeContext {
  readonly ops: RecordedOp[] = [];

  fillStyle: unknown = '#000000';
  strokeStyle: unknown = '#000000';
  globalAlpha = 1;
  globalCompositeOperation = 'source-over';
  lineWidth = 1;
  lineCap = 'butt';
  lineJoin = 'miter';
  shadowColor = 'rgba(0, 0, 0, 0)';
  shadowBlur = 0;
  filter = 'none';

  private readonly stack: StyleState[] = [];

  constructor(readonly canvas: FakeCanvas) {}

  save(): void {
    this.stack.push(this.snapshot());
    this.ops.push({ op: 'save', args: [] });
  }

  restore(): void {
    const state = this.stack.pop();
    if (state) this.apply(state);
    this.ops.push({ op: 'restore', args: [] });
  }

  translate(x: number, y: number): void {
    this.ops.push({ op: 'translate', args: [x, y] });
  }

  scale(x: number, y: number): void {
    this.ops.push({ op: 'scale', args: [x, y] });
  }

  rotate(angle: number): void {
    this.ops.push({ op: 'rotate', args: [angle] });
  }

  beginPath(): void {
    this.ops.push({ op: 'beginPath', args: [] });
  }

  closePath(): void {
    this.ops.push({ op: 'closePath', args: [] });
  }

  moveTo(x: number, y: number): void {
    this.ops.push({ op: 'moveTo', args: [x, y] });
  }

  lineTo(x: number, y: number): void {
    this.ops.push({ op: 'lineTo', args: [x, y] });
  }

  arc(x: number, y: number, radius: number, start: number, end: number): void {
    this.ops.push({ op: 'arc', args: [x, y, radius, start, end] });
  }

  fill(): void {
    this.ops.push({ op: 'fill', args: [], state: this.state() });
  }

  stroke(): void {
    this.ops.push({ op: 'stroke', args: [], state: this.state() });
  }

  fillRect(x: number, y: number, width: number, height: number): void {
    this.ops.push({ op: 'fillRect', args: [x, y, width, height], state: this.state() });
  }

  drawImage(image: unknown, ...args: number[]): void {
    this.ops.push({ op: 'drawImage', args: [imageHandle(image), ...args], state: this.state() });
  }

  createLinearGradient(...args: number[]): FakeGradient {
    this.ops.push({ op: 'createLinearGradient', args });
    return new FakeGradient('linear');
  }

  createRadialGradient(...args: number[]): FakeGradient {
    this.ops.push({ op: 'createRadialGradient', args });
    return new FakeGradient('radial');
  }

  private snapshot(): StyleState {
    return {
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      shadowColor: this.shadowColor,
      shadowBlur: this.shadowBlur,
      filter: this.filter,
    };
  }

  private apply(state: StyleState): void {
    this.fillStyle = state.fillStyle;
    this.strokeStyle = state.strokeStyle;
    this.globalAlpha = state.globalAlpha;
    this.globalCompositeOperation = state.globalCompositeOperation;
    this.lineWidth = state.lineWidth;
    this.lineCap = state.lineCap;
    this.lineJoin = state.lineJoin;
    this.shadowColor = state.shadowColor;
    this.shadowBlur = state.shadowBlur;
    this.filter = state.filter;
  }

  private state(): Record<string, unknown> {
    return {
      fillStyle: normalizeStyle(this.fillStyle),
      strokeStyle: normalizeStyle(this.strokeStyle),
      globalAlpha: round(this.globalAlpha),
      globalCompositeOperation: this.globalCompositeOperation,
      lineWidth: round(this.lineWidth),
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      shadowColor: normalizeColor(this.shadowColor),
      shadowBlur: round(this.shadowBlur),
      filter: this.filter,
    };
  }
}

/** Installs the minimal `document`/`window` surface the effect modules touch. */
export function installFakeDom(): void {
  const scope = globalThis as Record<string, unknown>;
  scope.document = {
    createElement(tag: string): FakeCanvas {
      if (tag !== 'canvas') throw new Error(`Unsupported element <${tag}> in effect tests.`);
      return new FakeCanvas();
    },
  };
  scope.window = {
    matchMedia: () => ({ matches: false }),
  };
}
