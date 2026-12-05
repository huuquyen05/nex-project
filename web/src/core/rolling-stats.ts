export function percentile(values: number[], percentileValue: number): number {
  if (values.length === 0) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const position = Math.min(
    sorted.length - 1,
    Math.max(0, (percentileValue / 100) * (sorted.length - 1)),
  );
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const weight = position - lower;
  return sorted[lower] * (1 - weight) + sorted[upper] * weight;
}

export class RollingWindow {
  private readonly values: number[] = [];

  constructor(private readonly capacity: number) {}

  push(value: number): void {
    if (!Number.isFinite(value)) return;
    this.values.push(value);
    if (this.values.length > this.capacity) this.values.shift();
  }

  get length(): number {
    return this.values.length;
  }

  get latest(): number {
    return this.values.at(-1) ?? Number.NaN;
  }

  get mean(): number {
    if (this.values.length === 0) return Number.NaN;
    return this.values.reduce((sum, value) => sum + value, 0) / this.values.length;
  }

  valueAtPercentile(percentileValue: number): number {
    return percentile(this.values, percentileValue);
  }

  snapshot(limit = this.capacity): number[] {
    return this.values.slice(-limit);
  }

  clear(): void {
    this.values.length = 0;
  }
}

/** Counts marks inside a trailing one-second window. */
export class RateMeter {
  private timestamps: number[] = [];

  mark(now: number): void {
    this.timestamps.push(now);
    this.prune(now);
  }

  get perSecond(): number {
    return this.timestamps.length;
  }

  private prune(now: number): void {
    const cutoff = now - 1000;
    while (this.timestamps.length > 0 && this.timestamps[0] < cutoff) {
      this.timestamps.shift();
    }
  }

  clear(): void {
    this.timestamps = [];
  }
}
