import { percentile } from './rolling-stats';
import type { PoseSide } from './types';

export interface SessionMeta {
  source: string;
  model: string;
  delegate: string;
  mirror: boolean;
  sourceWidth: number;
  sourceHeight: number;
}

export interface FrameRecord {
  elapsedMs: number;
  sourceTime: number;
  inferenceMs: number;
  renderFps: number;
  inferenceFps: number;
  poseFound: boolean;
  fullBody: boolean;
  minVisibility: number;
  score: number;
  smoothedScore: number;
  holdMs: number;
  matched: boolean;
  raisedSide: PoseSide | null;
  rulesPassed: number;
  rulesTotal: number;
  rules: Record<string, boolean>;
}

export interface LiveSessionSummary {
  durationMs: number;
  inferenceFrames: number;
  poseFrames: number;
  fullBodyFrames: number;
  matchedFrames: number;
  averageInferenceMs: number;
  averageMinVisibility: number;
}

export interface SessionSummary extends LiveSessionSummary {
  p95InferenceMs: number;
}

const MAX_RECORDS = 18_000;

const CSV_COLUMNS = [
  'elapsed_ms',
  'source_time_s',
  'inference_ms',
  'render_fps',
  'inference_fps',
  'pose_found',
  'full_body',
  'min_visibility',
  'raw_score',
  'smoothed_score',
  'hold_ms',
  'matched',
  'raised_side',
  'rules_passed',
  'rules_total',
  'rules',
] as const;

function csvCell(value: string | number | boolean): string {
  const text = String(value);
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

export class SessionLog {
  private meta: SessionMeta | null = null;
  private startedAt = 0;
  private records: FrameRecord[] = [];
  private droppedRecords = 0;
  private totalFrames = 0;
  private totalInferenceMs = 0;
  private poseFrames = 0;
  private fullBodyFrames = 0;
  private matchedFrames = 0;
  private visibilitySum = 0;
  private visibilityCount = 0;

  start(meta: SessionMeta): void {
    this.meta = meta;
    this.startedAt = performance.now();
    this.records = [];
    this.droppedRecords = 0;
    this.totalFrames = 0;
    this.totalInferenceMs = 0;
    this.poseFrames = 0;
    this.fullBodyFrames = 0;
    this.matchedFrames = 0;
    this.visibilitySum = 0;
    this.visibilityCount = 0;
  }

  get length(): number {
    return this.records.length;
  }

  add(record: FrameRecord): void {
    if (this.records.length >= MAX_RECORDS) {
      this.records.shift();
      this.droppedRecords += 1;
    }
    this.records.push(record);
    this.totalFrames += 1;
    this.totalInferenceMs += record.inferenceMs;
    if (record.poseFound) {
      this.poseFrames += 1;
      this.visibilitySum += record.minVisibility;
      this.visibilityCount += 1;
    }
    if (record.fullBody) this.fullBodyFrames += 1;
    if (record.matched) this.matchedFrames += 1;
  }

  liveSummary(): LiveSessionSummary {
    return {
      durationMs: this.startedAt === 0 ? 0 : performance.now() - this.startedAt,
      inferenceFrames: this.totalFrames,
      poseFrames: this.poseFrames,
      fullBodyFrames: this.fullBodyFrames,
      matchedFrames: this.matchedFrames,
      averageInferenceMs:
        this.totalFrames > 0 ? this.totalInferenceMs / this.totalFrames : Number.NaN,
      averageMinVisibility:
        this.visibilityCount > 0
          ? this.visibilitySum / this.visibilityCount
          : Number.NaN,
    };
  }

  summary(): SessionSummary {
    const inferenceMs = this.records.map((record) => record.inferenceMs);
    return {
      ...this.liveSummary(),
      p95InferenceMs: percentile(inferenceMs, 95),
    };
  }

  toCsv(): string {
    const rows: string[] = [CSV_COLUMNS.join(',')];
    for (const record of this.records) {
      const ruleText = Object.entries(record.rules)
        .map(([id, passed]) => `${id}=${passed ? 1 : 0}`)
        .join(';');

      rows.push(
        [
          record.elapsedMs.toFixed(1),
          record.sourceTime.toFixed(3),
          record.inferenceMs.toFixed(2),
          record.renderFps,
          record.inferenceFps,
          record.poseFound ? 1 : 0,
          record.fullBody ? 1 : 0,
          record.minVisibility.toFixed(4),
          record.score,
          record.smoothedScore.toFixed(1),
          record.holdMs.toFixed(0),
          record.matched ? 1 : 0,
          record.raisedSide ?? '',
          record.rulesPassed,
          record.rulesTotal,
          ruleText,
        ]
          .map(csvCell)
          .join(','),
      );
    }
    return rows.join('\n');
  }

  toSummaryJson(extra: Record<string, unknown> = {}): string {
    return JSON.stringify(
      {
        exportedAt: new Date().toISOString(),
        meta: this.meta,
        droppedRecords: this.droppedRecords,
        summary: this.summary(),
        ...extra,
      },
      null,
      2,
    );
  }

  clear(): void {
    this.records = [];
    this.droppedRecords = 0;
    this.totalFrames = 0;
    this.totalInferenceMs = 0;
    this.poseFrames = 0;
    this.fullBodyFrames = 0;
    this.matchedFrames = 0;
    this.visibilitySum = 0;
    this.visibilityCount = 0;
    this.startedAt = performance.now();
  }
}
