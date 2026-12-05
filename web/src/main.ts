import './styles.css';
import {
  HEURISTIC_DEFAULTS,
  evaluatePoseHeuristics,
} from './core/pose-heuristics';
import { MediaSource, type SourceInfo } from './core/media-source';
import { PoseEngine, type PoseEngineInfo } from './core/pose-engine';
import { RateMeter, RollingWindow } from './core/rolling-stats';
import { SessionLog } from './core/session-log';
import type { PoseEvaluation, PoseLandmark } from './core/types';
import { Dashboard } from './ui/dashboard';
import { OverlayRenderer, type OverlayOptions } from './ui/overlay-renderer';

const INFERENCE_INTERVAL_MS = 1000 / 30;

interface AppState {
  modelInfo: PoseEngineInfo | null;
  starting: boolean;
  running: boolean;
  rafId: number;
  mirror: boolean;
  mode: 'none' | 'camera' | 'video';
  sourceLabel: string;
  sessionStartedAt: number;
  lastInferenceAt: number;
  lastVideoTime: number;
  lastTimestamp: number;
  lastPoseFoundAt: number;
  lastDashboardUpdate: number;
  landmarks: PoseLandmark[] | null;
  evaluation: PoseEvaluation | null;
  poseFound: boolean;
  score: number;
  holdStartedAt: number;
  holdMs: number;
  matched: boolean;
}

function requireElement<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing #${id} in the page.`);
  return node as T;
}

const video = requireElement<HTMLVideoElement>('source-video');
const canvas = requireElement<HTMLCanvasElement>('tracking-canvas');

const engine = new PoseEngine();
const source = new MediaSource(video);
const overlay = new OverlayRenderer(canvas);
const dashboard = new Dashboard();
const session = new SessionLog();
const inferenceWindow = new RollingWindow(180);
const inferenceRate = new RateMeter();
const renderRate = new RateMeter();

const state: AppState = {
  modelInfo: null,
  starting: false,
  running: false,
  rafId: 0,
  mirror: true,
  mode: 'none',
  sourceLabel: 'No source',
  sessionStartedAt: 0,
  lastInferenceAt: 0,
  lastVideoTime: -1,
  lastTimestamp: 0,
  lastPoseFoundAt: 0,
  lastDashboardUpdate: 0,
  landmarks: null,
  evaluation: null,
  poseFound: false,
  score: 0,
  holdStartedAt: 0,
  holdMs: 0,
  matched: false,
};

function resetTracking(): void {
  state.landmarks = null;
  state.evaluation = null;
  state.poseFound = false;
  state.score = 0;
  state.holdStartedAt = 0;
  state.holdMs = 0;
  state.matched = false;
  state.lastInferenceAt = 0;
  state.lastVideoTime = -1;
  state.lastTimestamp = 0;
  state.lastPoseFoundAt = 0;
  inferenceWindow.clear();
  inferenceRate.clear();
  renderRate.clear();
}

function haltLoop(): void {
  state.running = false;
  window.cancelAnimationFrame(state.rafId);
}

function beginSession(info: SourceInfo): void {
  state.mode = info.mode;
  state.sourceLabel = info.label;
  state.sessionStartedAt = performance.now();
  state.lastDashboardUpdate = 0;
  resetTracking();

  session.start({
    source: info.label,
    model: state.modelInfo?.model ?? 'unknown',
    delegate: state.modelInfo?.delegate ?? 'unknown',
    mirror: state.mirror,
    sourceWidth: info.width,
    sourceHeight: info.height,
  });

  dashboard.setEmptyVisible(false);
  dashboard.setError(null);
  dashboard.setSource(info.mode === 'camera' ? 'CAMERA' : 'TEST VIDEO', info.mode);
  startLoop();
  updateDashboard(performance.now());
}

function startLoop(): void {
  haltLoop();
  state.running = true;

  const tick = (now: number) => {
    if (!state.running) return;

    const hasFrame =
      video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0;
    if (hasFrame) {
      const sourceTime = video.currentTime;
      const hasNewFrame = sourceTime !== state.lastVideoTime;
      const inferenceDue = now - state.lastInferenceAt >= INFERENCE_INTERVAL_MS;
      if (hasNewFrame && inferenceDue) {
        runInference(now, sourceTime);
      }
    }

    renderRate.mark(now);
    overlay.render({
      video,
      mirror: state.mirror,
      landmarks: state.landmarks,
      evaluation: state.evaluation,
      smoothedScore: state.score,
      matched: state.matched,
      fullBody: state.evaluation?.fullBody ?? false,
    });

    if (now - state.lastDashboardUpdate >= 100) {
      updateDashboard(now);
    }

    state.rafId = window.requestAnimationFrame(tick);
  };

  state.rafId = window.requestAnimationFrame(tick);
}

function runInference(now: number, sourceTime: number): void {
  const timestamp = Math.max(performance.now(), state.lastTimestamp + 1);
  state.lastTimestamp = timestamp;
  state.lastInferenceAt = now;

  try {
    const result = engine.detect(video, timestamp);
    state.lastVideoTime = sourceTime;
    inferenceWindow.push(result.inferenceMs);
    inferenceRate.mark(now);

    if (!result.landmarks) {
      state.landmarks = null;
      state.evaluation = null;
      state.poseFound = false;
      state.score = 0;
      state.holdStartedAt = 0;
      state.holdMs = 0;
      state.matched = false;
      addLogRecord(now, sourceTime, result.inferenceMs, null);
      return;
    }

    const evaluation = evaluatePoseHeuristics(
      result.landmarks,
      video.videoWidth,
      video.videoHeight,
    );
    const recentlyTracking = state.poseFound && now - state.lastPoseFoundAt < 300;
    const smoothing = 0.38;
    state.landmarks = result.landmarks;
    state.evaluation = evaluation;
    state.poseFound = true;
    state.lastPoseFoundAt = now;
    state.score = recentlyTracking
      ? state.score + (evaluation.score - state.score) * smoothing
      : evaluation.score;

    updateHold(evaluation, now);
    addLogRecord(now, sourceTime, result.inferenceMs, evaluation);
  } catch (error) {
    console.error('Pose inference failed.', error);
    haltLoop();
    const message = error instanceof Error ? error.message : String(error);
    dashboard.setError(`Pose tracking stopped: ${message}`);
    dashboard.showToast('Pose tracking stopped. Start the source again.');
  }
}

function updateHold(evaluation: PoseEvaluation, now: number): void {
  if (evaluation.fullBody && state.score >= HEURISTIC_DEFAULTS.matchScore) {
    if (state.holdStartedAt === 0) state.holdStartedAt = now;
    state.holdMs = now - state.holdStartedAt;
    state.matched = state.holdMs >= HEURISTIC_DEFAULTS.holdMs;
  } else {
    state.holdStartedAt = 0;
    state.holdMs = 0;
    state.matched = false;
  }
}

function addLogRecord(
  now: number,
  sourceTime: number,
  inferenceMs: number,
  evaluation: PoseEvaluation | null,
): void {
  const rules = Object.fromEntries(
    evaluation?.rules.map((rule) => [rule.id, rule.passed]) ?? [],
  );
  const rulesPassed = evaluation?.rules.filter((rule) => rule.passed).length ?? 0;

  session.add({
    elapsedMs: now - state.sessionStartedAt,
    sourceTime,
    inferenceMs,
    renderFps: renderRate.perSecond,
    inferenceFps: inferenceRate.perSecond,
    poseFound: Boolean(evaluation),
    fullBody: evaluation?.fullBody ?? false,
    minVisibility: evaluation?.metrics.minVisibility ?? 0,
    score: evaluation?.score ?? 0,
    smoothedScore: state.score,
    holdMs: state.holdMs,
    matched: state.matched,
    raisedSide: evaluation?.raisedSide ?? null,
    rulesPassed,
    rulesTotal: evaluation?.rules.length ?? 0,
    rules,
  });
}

function updateDashboard(now: number): void {
  dashboard.update({
    evaluation: state.evaluation,
    poseFound: state.poseFound,
    fullBody: state.evaluation?.fullBody ?? false,
    score: state.score,
    matched: state.matched,
    holdMs: state.holdMs,
    sourceLabel: state.sourceLabel,
    backend: state.modelInfo?.delegate ?? '—',
    latestInferenceMs: inferenceWindow.latest,
    averageInferenceMs: inferenceWindow.mean,
    p95InferenceMs: inferenceWindow.valueAtPercentile(95),
    inferenceFps: inferenceRate.perSecond,
    renderFps: renderRate.perSecond,
    latencySeries: inferenceWindow.snapshot(120),
    session: session.liveSummary(),
  });
  state.lastDashboardUpdate = now;
}

async function startCamera(): Promise<void> {
  if (!dashboard.isModelReady || state.starting) return;

  state.starting = true;
  dashboard.setStarting(true);
  dashboard.setError(null);
  haltLoop();
  source.stop();
  dashboard.setEmptyVisible(true);
  dashboard.setSource('NO SOURCE', null);

  try {
    state.mirror = true;
    dashboard.setMirror(true);
    const info = await source.startCamera();
    beginSession(info);
  } catch (error) {
    handleSourceError(error);
  } finally {
    state.starting = false;
    dashboard.setStarting(false);
  }
}

async function startTestVideo(file: File): Promise<void> {
  if (!dashboard.isModelReady || state.starting) return;

  state.starting = true;
  dashboard.setStarting(true);
  dashboard.setError(null);
  haltLoop();
  source.stop();
  dashboard.setEmptyVisible(true);
  dashboard.setSource('NO SOURCE', null);

  try {
    state.mirror = false;
    dashboard.setMirror(false);
    const info = await source.startVideoFile(file);
    beginSession(info);
    dashboard.showToast('Tip: the reference clip contains the baked-in effect.', 3200);
  } catch (error) {
    handleSourceError(error);
  } finally {
    state.starting = false;
    dashboard.setStarting(false);
  }
}

function handleSourceError(error: unknown): void {
  const message = describeError(error);
  console.error('Could not start the video source.', error);
  dashboard.setError(message);
  dashboard.showToast(message, 4200);
  dashboard.setEmptyVisible(true);
  dashboard.setSource('NO SOURCE', null);
}

function describeError(error: unknown): string {
  if (error instanceof DOMException) {
    switch (error.name) {
      case 'NotAllowedError':
        return 'Camera permission was denied. Allow camera access in the browser site settings and try again.';
      case 'NotFoundError':
        return 'No camera was found. Connect a camera or load a test video instead.';
      case 'NotReadableError':
        return 'The camera is already in use by another app. Close it and try again.';
      case 'OverconstrainedError':
        return 'This camera cannot provide a suitable video mode. Try another camera or browser.';
      default:
        return error.message || 'The camera could not be started.';
    }
  }
  if (error instanceof Error) return error.message;
  return 'The video source could not be started.';
}

function resetSession(): void {
  if (!state.running) return;
  session.clear();
  state.sessionStartedAt = performance.now();
  state.lastDashboardUpdate = 0;
  resetTracking();
  updateDashboard(performance.now());
  dashboard.showToast('Session log cleared.');
}

function downloadText(content: string, filename: string, type: string): void {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function fileStamp(): string {
  return new Date().toISOString().replaceAll(':', '-').replace(/\.\d+Z$/, 'Z');
}

function exportCsv(): void {
  if (session.length === 0) {
    dashboard.showToast('No inference frames have been recorded yet.');
    return;
  }
  downloadText(
    session.toCsv(),
    `akaza-pose-log-${fileStamp()}.csv`,
    'text/csv;charset=utf-8',
  );
  dashboard.showToast(`Exported ${session.length} inference frames.`);
}

function exportSummary(): void {
  if (session.length === 0) {
    dashboard.showToast('No inference frames have been recorded yet.');
    return;
  }
  const summary = session.toSummaryJson({
    runtime: {
      source: state.sourceLabel,
      mirror: state.mirror,
      mode: state.mode,
      latestInferenceMs: inferenceWindow.latest,
      recentAverageInferenceMs: inferenceWindow.mean,
      recentP95InferenceMs: inferenceWindow.valueAtPercentile(95),
      inferenceFps: inferenceRate.perSecond,
      renderFps: renderRate.perSecond,
      backend: state.modelInfo?.delegate ?? 'unknown',
      model: state.modelInfo?.model ?? 'unknown',
      viewport: { width: video.videoWidth, height: video.videoHeight },
      userAgent: navigator.userAgent,
    },
  });
  downloadText(
    summary,
    `akaza-pose-summary-${fileStamp()}.json`,
    'application/json;charset=utf-8',
  );
  dashboard.showToast('Session summary exported.');
}

function readOverlayOptions(): OverlayOptions {
  const { toggles } = dashboard.controls;
  return {
    showSkeleton: toggles.skeleton.checked,
    showAngles: toggles.angles.checked,
    showLabels: toggles.labels.checked,
    showRegions: toggles.regions.checked,
  };
}

function bindEvents(): void {
  const { controls } = dashboard;

  controls.camera.addEventListener('click', () => void startCamera());
  controls.startCamera.addEventListener('click', () => void startCamera());
  controls.video.addEventListener('click', () => controls.videoInput.click());
  controls.startVideo.addEventListener('click', () => controls.videoInput.click());
  controls.videoInput.addEventListener('change', () => {
    const file = controls.videoInput.files?.[0];
    controls.videoInput.value = '';
    if (file) void startTestVideo(file);
  });

  controls.mirror.addEventListener('click', () => {
    state.mirror = !state.mirror;
    dashboard.setMirror(state.mirror);
  });

  controls.exportCsv.addEventListener('click', exportCsv);
  controls.exportJson.addEventListener('click', exportSummary);
  controls.resetSession.addEventListener('click', resetSession);

  for (const toggle of Object.values(controls.toggles)) {
    toggle.addEventListener('change', () => overlay.setOptions(readOverlayOptions()));
  }

  window.addEventListener('beforeunload', () => {
    haltLoop();
    source.stop();
    engine.close();
  });
}

async function bootstrap(): Promise<void> {
  bindEvents();
  overlay.setOptions(readOverlayOptions());
  dashboard.setModelState('loading', 'LOADING MODEL');

  try {
    const info = await engine.init();
    state.modelInfo = info;
    dashboard.setModelState('ready', `${info.delegate} READY`);
    dashboard.setBackend(info.delegate);
    dashboard.setModelReady(true);
    dashboard.showToast('Pose model ready. Enable the camera or load a test clip.', 3200);
  } catch (error) {
    console.error('Could not initialize the pose model.', error);
    const detail = error instanceof Error ? error.message : String(error);
    dashboard.setModelState('error', 'MODEL ERROR');
    dashboard.setModelReady(false);
    dashboard.setError(
      `Could not load the MediaPipe model. Check that public/models and public/wasm exist. ${detail}`,
    );
  }
}

void bootstrap();
