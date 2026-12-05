import { HEURISTIC_DEFAULTS, RULE_DEFINITIONS } from '../core/pose-heuristics';
import type { LiveSessionSummary } from '../core/session-log';
import type { PoseEvaluation, RuleId } from '../core/types';
import { LatencyChart } from './latency-chart';

export interface DashboardFrame {
  evaluation: PoseEvaluation | null;
  poseFound: boolean;
  fullBody: boolean;
  score: number;
  matched: boolean;
  holdMs: number;
  sourceLabel: string;
  backend: string;
  latestInferenceMs: number;
  averageInferenceMs: number;
  p95InferenceMs: number;
  inferenceFps: number;
  renderFps: number;
  latencySeries: number[];
  session: LiveSessionSummary;
}

export interface DashboardControls {
  camera: HTMLButtonElement;
  video: HTMLButtonElement;
  mirror: HTMLButtonElement;
  videoInput: HTMLInputElement;
  startCamera: HTMLButtonElement;
  startVideo: HTMLButtonElement;
  exportCsv: HTMLButtonElement;
  exportJson: HTMLButtonElement;
  resetSession: HTMLButtonElement;
  toggles: {
    skeleton: HTMLInputElement;
    angles: HTMLInputElement;
    labels: HTMLInputElement;
    regions: HTMLInputElement;
  };
}

interface MetricDefinition {
  id: string;
  label: string;
  value: (evaluation: PoseEvaluation) => string;
  accent?: boolean;
}

interface StatDefinition {
  id: string;
  label: string;
}

const METRICS: MetricDefinition[] = [
  {
    id: 'torso',
    label: 'Torso lean',
    value: (evaluation) => degrees(evaluation.metrics.torsoAngle),
  },
  {
    id: 'knees',
    label: 'Knee bend',
    value: (evaluation) => degrees(evaluation.metrics.kneeAngleAvg),
  },
  {
    id: 'stance',
    label: 'Stance',
    value: (evaluation) => ratio(evaluation.metrics.stanceRatio),
    accent: true,
  },
  {
    id: 'frontality',
    label: 'Frontality',
    value: (evaluation) => ratio(evaluation.metrics.frontality),
  },
  {
    id: 'raised-wrist',
    label: 'Raised wrist',
    value: (evaluation) => signed(evaluation.metrics.raisedWristLift, ' torso'),
    accent: true,
  },
  {
    id: 'low-hand',
    label: 'Low hand',
    value: (evaluation) => signed(evaluation.metrics.lowWristOffset, ' torso'),
  },
  {
    id: 'elbow',
    label: 'Raised elbow',
    value: (evaluation) => degrees(evaluation.metrics.raisedElbowAngle),
  },
  {
    id: 'wrist-gap',
    label: 'Wrist gap',
    value: (evaluation) => signed(evaluation.metrics.wristGap, ' torso'),
  },
];

const STATS: StatDefinition[] = [
  { id: 'latest', label: 'Latest infer' },
  { id: 'average', label: 'Avg infer' },
  { id: 'p95', label: 'P95 infer' },
  { id: 'infer-fps', label: 'Infer FPS' },
  { id: 'render-fps', label: 'Render FPS' },
  { id: 'visibility', label: 'Avg visibility' },
];

function query<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing #${id} in the dashboard markup.`);
  return node as T;
}

function finite(value: number): boolean {
  return Number.isFinite(value);
}

function degrees(value: number): string {
  return finite(value) ? `${value.toFixed(0)}°` : '—';
}

function ratio(value: number): string {
  return finite(value) ? `${value.toFixed(2)}×` : '—';
}

function signed(value: number, suffix = ''): string {
  if (!finite(value)) return '—';
  return `${value >= 0 ? '+' : ''}${value.toFixed(2)}${suffix}`;
}

function milliseconds(value: number): string {
  return finite(value) ? `${value.toFixed(1)} ms` : '—';
}

function percent(value: number): string {
  return finite(value) ? `${Math.round(value * 100)}%` : '—';
}

function duration(millisecondsValue: number): string {
  const totalSeconds = Math.max(0, Math.floor(millisecondsValue / 1000));
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
}

function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  return node;
}

export class Dashboard {
  readonly controls: DashboardControls;

  private readonly modelStatus = query<HTMLSpanElement>('model-status');
  private readonly modelStatusText = query<HTMLSpanElement>('model-status-text');
  private readonly sourceBadge = query<HTMLSpanElement>('source-badge');
  private readonly trackingBadge = query<HTMLSpanElement>('tracking-badge');
  private readonly stageEmpty = query<HTMLDivElement>('stage-empty');
  private readonly errorBanner = query<HTMLDivElement>('error-banner');
  private readonly toast = query<HTMLDivElement>('toast');

  private readonly scoreOrbit = query<HTMLDivElement>('score-orbit');
  private readonly scoreValue = query<HTMLSpanElement>('score-value');
  private readonly poseState = query<HTMLElement>('pose-state');
  private readonly poseNote = query<HTMLParagraphElement>('pose-note');
  private readonly raisedSide = query<HTMLSpanElement>('raised-side');
  private readonly holdLabel = query<HTMLSpanElement>('hold-label');
  private readonly holdFill = query<HTMLDivElement>('hold-fill');
  private readonly rulesPass = query<HTMLSpanElement>('rules-pass');
  private readonly ruleList = query<HTMLDivElement>('rule-list');
  private readonly metricGrid = query<HTMLDivElement>('metric-grid');
  private readonly statGrid = query<HTMLDivElement>('stat-grid');
  private readonly backendBadge = query<HTMLSpanElement>('backend-badge');
  private readonly latencyLatest = query<HTMLSpanElement>('chart-latest');
  private readonly latencyChart = new LatencyChart(query<HTMLCanvasElement>('latency-chart'));

  private readonly sessionDuration = query<HTMLSpanElement>('session-duration');
  private readonly sessionFrames = query<HTMLElement>('session-frames');
  private readonly sessionPoseRate = query<HTMLElement>('session-pose-rate');
  private readonly sessionFullBodyRate = query<HTMLElement>('session-fullbody-rate');
  private readonly sessionAverageInfer = query<HTMLElement>('session-avg-infer');
  private readonly sessionMatches = query<HTMLElement>('session-matches');
  private readonly sessionSource = query<HTMLElement>('session-source');

  private readonly ruleRows = new Map<
    RuleId,
    { root: HTMLDivElement; value: HTMLSpanElement }
  >();
  private readonly metricValues = new Map<string, HTMLElement>();
  private readonly statValues = new Map<string, HTMLElement>();
  private toastTimer: number | undefined;
  private modelReady = false;
  private starting = false;

  constructor() {
    this.controls = {
      camera: query<HTMLButtonElement>('camera-button'),
      video: query<HTMLButtonElement>('video-button'),
      mirror: query<HTMLButtonElement>('mirror-button'),
      videoInput: query<HTMLInputElement>('video-input'),
      startCamera: query<HTMLButtonElement>('start-camera'),
      startVideo: query<HTMLButtonElement>('start-video'),
      exportCsv: query<HTMLButtonElement>('download-csv'),
      exportJson: query<HTMLButtonElement>('download-json'),
      resetSession: query<HTMLButtonElement>('reset-session'),
      toggles: {
        skeleton: query<HTMLInputElement>('show-skeleton'),
        angles: query<HTMLInputElement>('show-angles'),
        labels: query<HTMLInputElement>('show-labels'),
        regions: query<HTMLInputElement>('show-regions'),
      },
    };

    this.buildRuleRows();
    this.buildMetricCells();
    this.buildStatCells();
    this.setModelState('loading', 'LOADING MODEL');
    this.setMirror(true);
    this.setSessionActionsEnabled(false);
  }

  get isModelReady(): boolean {
    return this.modelReady;
  }

  setModelState(state: 'loading' | 'ready' | 'error', text: string): void {
    this.modelStatus.className = `status-pill is-${state}`;
    this.modelStatusText.textContent = text;
  }

  setModelReady(ready: boolean): void {
    this.modelReady = ready;
    this.syncButtonAvailability();
  }

  setStarting(starting: boolean): void {
    this.starting = starting;
    this.syncButtonAvailability();
  }

  setBackend(delegate: string): void {
    this.backendBadge.textContent = delegate;
    this.backendBadge.className = delegate === 'GPU' ? 'tag tag--live' : 'tag tag--warn';
  }

  setMirror(mirror: boolean): void {
    this.controls.mirror.textContent = `Mirror ${mirror ? 'on' : 'off'}`;
    this.controls.mirror.setAttribute('aria-pressed', String(mirror));
  }

  setSource(label: string, kind: 'camera' | 'video' | null): void {
    this.sourceBadge.textContent = label;
    this.sourceBadge.className = kind ? 'tag tag--live' : 'tag';
  }

  setEmptyVisible(visible: boolean): void {
    this.stageEmpty.classList.toggle('is-hidden', !visible);
  }

  setError(message: string | null): void {
    if (!message) {
      this.errorBanner.hidden = true;
      this.errorBanner.textContent = '';
      return;
    }
    this.errorBanner.hidden = false;
    this.errorBanner.textContent = message;
  }

  showToast(message: string, timeoutMs = 2800): void {
    window.clearTimeout(this.toastTimer);
    this.toast.textContent = message;
    this.toast.hidden = false;
    this.toastTimer = window.setTimeout(() => {
      this.toast.hidden = true;
    }, timeoutMs);
  }

  update(frame: DashboardFrame): void {
    const evaluation = frame.evaluation;
    const hasPose = Boolean(evaluation) && frame.poseFound;
    const score = hasPose ? Math.round(frame.score) : 0;
    const holdRatio = Math.min(1, frame.holdMs / HEURISTIC_DEFAULTS.holdMs);

    this.scoreOrbit.style.setProperty('--score-angle', `${score * 3.6}deg`);
    this.scoreOrbit.classList.toggle('is-matched', frame.matched);
    this.scoreValue.textContent = String(score);
    this.poseState.classList.toggle('is-matched', frame.matched);
    this.holdFill.classList.toggle('is-matched', frame.matched);
    this.holdFill.style.width = `${holdRatio * 100}%`;
    this.holdLabel.textContent = `${Math.round(frame.holdMs)} / ${HEURISTIC_DEFAULTS.holdMs} ms`;

    this.poseState.textContent = this.stateLabel(frame, hasPose);
    this.poseNote.textContent = this.stateNote(frame, hasPose);
    this.raisedSide.textContent = evaluation?.raisedSide
      ? `${evaluation.raisedSide.toUpperCase()} ARM UP`
      : '—';
    this.raisedSide.className = evaluation?.raisedSide ? 'tag tag--warn' : 'tag tag--muted';

    this.updateRules(evaluation);
    this.updateMetrics(evaluation);
    this.updateStats(frame);

    this.latencyLatest.textContent = milliseconds(frame.latestInferenceMs);
    this.latencyChart.draw(frame.latencySeries);

    this.updateTrackingBadge(frame, hasPose);
    this.updateSession(frame);
    this.sourceBadge.title = frame.sourceLabel;
  }

  private buildRuleRows(): void {
    for (const definition of RULE_DEFINITIONS) {
      const root = element('div', 'rule-row');
      root.title = `${definition.label}: ${definition.target}`;
      const dot = element('span', 'rule-dot');
      const label = element('span', 'rule-label');
      const value = element('span', 'rule-value');
      label.textContent = definition.label;
      value.textContent = '—';
      root.append(dot, label, value);
      this.ruleList.append(root);
      this.ruleRows.set(definition.id, { root, value });
    }
  }

  private buildMetricCells(): void {
    for (const definition of METRICS) {
      const cell = element('div', `metric-cell${definition.accent ? ' is-accent' : ''}`);
      const label = element('span', '');
      const value = element('strong', '');
      label.textContent = definition.label;
      value.textContent = '—';
      cell.append(label, value);
      this.metricGrid.append(cell);
      this.metricValues.set(definition.id, value);
    }
  }

  private buildStatCells(): void {
    for (const definition of STATS) {
      const cell = element('div', 'stat-cell');
      const label = element('span', '');
      const value = element('strong', '');
      label.textContent = definition.label;
      value.textContent = '—';
      cell.append(label, value);
      this.statGrid.append(cell);
      this.statValues.set(definition.id, value);
    }
  }

  private updateRules(evaluation: PoseEvaluation | null): void {
    let passed = 0;
    for (const definition of RULE_DEFINITIONS) {
      const row = this.ruleRows.get(definition.id);
      const rule = evaluation?.rules.find((candidate) => candidate.id === definition.id);
      if (!row) continue;

      const isPassed = Boolean(rule?.passed);
      if (isPassed) passed += 1;
      row.root.classList.toggle('is-pass', isPassed);
      row.value.textContent = rule?.value ?? '—';
    }
    this.rulesPass.textContent = `${passed} / ${RULE_DEFINITIONS.length}`;
  }

  private updateMetrics(evaluation: PoseEvaluation | null): void {
    for (const definition of METRICS) {
      this.metricValues.get(definition.id)!.textContent =
        evaluation ? definition.value(evaluation) : '—';
    }
  }

  private updateStats(frame: DashboardFrame): void {
    this.statValues.get('latest')!.textContent = milliseconds(frame.latestInferenceMs);
    this.statValues.get('average')!.textContent = milliseconds(frame.averageInferenceMs);
    this.statValues.get('p95')!.textContent = milliseconds(frame.p95InferenceMs);
    this.statValues.get('infer-fps')!.textContent = `${Math.round(frame.inferenceFps)} fps`;
    this.statValues.get('render-fps')!.textContent = `${Math.round(frame.renderFps)} fps`;
    this.statValues.get('visibility')!.textContent = percent(
      frame.session.averageMinVisibility,
    );
  }

  private updateTrackingBadge(frame: DashboardFrame, hasPose: boolean): void {
    if (!hasPose) {
      this.trackingBadge.textContent = 'NO POSE';
      this.trackingBadge.className = 'tag tag--muted';
    } else if (frame.fullBody) {
      this.trackingBadge.textContent = 'TRACKING LOCK';
      this.trackingBadge.className = 'tag tag--live';
    } else {
      this.trackingBadge.textContent = 'BODY CROPPED';
      this.trackingBadge.className = 'tag tag--warn';
    }
  }

  private updateSession(frame: DashboardFrame): void {
    const summary = frame.session;
    this.sessionDuration.textContent = duration(summary.durationMs);
    this.sessionFrames.textContent = String(summary.inferenceFrames);
    this.sessionPoseRate.textContent = summary.inferenceFrames
      ? percent(summary.poseFrames / summary.inferenceFrames)
      : '—';
    this.sessionFullBodyRate.textContent = summary.inferenceFrames
      ? percent(summary.fullBodyFrames / summary.inferenceFrames)
      : '—';
    this.sessionAverageInfer.textContent = milliseconds(summary.averageInferenceMs);
    this.sessionMatches.textContent = String(summary.matchedFrames);
    this.sessionSource.textContent = frame.sourceLabel;
    this.sessionSource.title = frame.sourceLabel;
    this.setSessionActionsEnabled(summary.inferenceFrames > 0);
  }

  private stateLabel(frame: DashboardFrame, hasPose: boolean): string {
    if (!hasPose) return 'STANDBY';
    if (!frame.fullBody) return 'FRAMING';
    if (frame.matched) return 'MATCHED';
    if (frame.holdMs > 0) return 'HOLDING';
    if (frame.score >= HEURISTIC_DEFAULTS.matchScore - 15) return 'ALMOST';
    return 'SEARCHING';
  }

  private stateNote(frame: DashboardFrame, hasPose: boolean): string {
    if (!hasPose) return 'Waiting for a full-body pose.';
    if (!frame.fullBody) {
      return 'Step back until both hands, hips, knees and ankles are visible.';
    }
    if (frame.matched) {
      return 'Baseline fired. Keep the stance stable to hold the lock.';
    }
    if (frame.holdMs > 0) {
      const remaining = Math.max(0, HEURISTIC_DEFAULTS.holdMs - frame.holdMs);
      return `Hold still — ${Math.ceil(remaining)} ms until the heuristic matches.`;
    }

    const nextRule = frame.evaluation?.rules.find(
      (rule) => rule.id !== 'visibility' && !rule.passed,
    );
    return nextRule
      ? `Adjust: ${nextRule.label.toLowerCase()} — ${nextRule.target}.`
      : 'All checks are close. Settle into the stance.';
  }

  private syncButtonAvailability(): void {
    const enabled = this.modelReady && !this.starting;
    this.controls.camera.disabled = !enabled;
    this.controls.video.disabled = !enabled;
    this.controls.startCamera.disabled = !enabled;
    this.controls.startVideo.disabled = !enabled;
  }

  private setSessionActionsEnabled(enabled: boolean): void {
    this.controls.exportCsv.disabled = !enabled;
    this.controls.exportJson.disabled = !enabled;
    this.controls.resetSession.disabled = !enabled;
  }
}
