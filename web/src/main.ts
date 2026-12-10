import {
  FilesetResolver,
  PoseLandmarker,
  type MPMask,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import { EffectController } from './effect/effect-controller';
import { extractFeatures, type FeatureResult } from './features';
import { FeatureGuide, setupFeatureTabs } from './feature-guide';
import { FeaturePanel } from './feature-panel';
import './style.css';

const CANVAS_WIDTH = 1280;
const CANVAS_HEIGHT = 720;
const INFERENCE_INTERVAL_MS = 1000 / 30;
const MATCH_HOLD_MS = 450;
const POSE_MODEL_PATH = '/models/pose_landmarker_full.task';

const BODY_CONNECTIONS = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [24, 26],
  [26, 28],
  [27, 29],
  [29, 31],
  [27, 31],
  [28, 30],
  [30, 32],
  [28, 32],
] as const;

function requireElement<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing #${id} in the page.`);
  return element as T;
}

const video = requireElement<HTMLVideoElement>('video');
const canvas = requireElement<HTMLCanvasElement>('canvas');
const status = requireElement<HTMLSpanElement>('status');
const startPanel = requireElement<HTMLDivElement>('start-panel');
const startButton = requireElement<HTMLButtonElement>('start-button');
const errorMessage = requireElement<HTMLParagraphElement>('error');
const stage = requireElement<HTMLElement>('stage');
const effectButton = requireElement<HTMLButtonElement>('effect-button');
const poseToggle = requireElement<HTMLButtonElement>('pose-toggle');
const featurePanel = new FeaturePanel();
setupFeatureTabs();
new FeatureGuide();

const context = getCanvasContext();

function getCanvasContext(): CanvasRenderingContext2D {
  const value = canvas.getContext('2d', { alpha: false });
  if (!value) throw new Error('The browser could not create a 2D canvas.');
  return value;
}

let landmarker: PoseLandmarker | null = null;
let stream: MediaStream | null = null;
let running = false;
let lastInferenceAt = 0;
let lastVideoTime = -1;
let lastTimestamp = 0;
let landmarks: NormalizedLandmark[] | null = null;
let latestMask: MPMask | null = null;
let features: FeatureResult | null = null;
let lastFeaturePanelUpdate = 0;
let matchStartedAt = 0;
let showPoseOverlay = true;

const effect = new EffectController(context, {
  onStart: startEffectUi,
  onEnd: endEffectUi,
});

function setPoseOverlay(enabled: boolean): void {
  showPoseOverlay = enabled;
  poseToggle.textContent = enabled ? 'Pose on' : 'Pose off';
  poseToggle.setAttribute('aria-pressed', String(enabled));
  effect.setPoseOverlay(enabled);
}

function startEffectUi(): void {
  stage.classList.remove('effect-active');
  void stage.offsetWidth;
  stage.classList.add('effect-active');
  setStatus('Casting');
}

function endEffectUi(): void {
  stage.classList.remove('effect-active');
  if (running) setStatus('Tracking');
}

function setStatus(text: string, kind: '' | 'ready' | 'error' = ''): void {
  status.textContent = text;
  status.className = `status ${kind}`.trim();
}

function showError(message: string): void {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

async function loadModel(): Promise<void> {
  try {
    const fileset = await FilesetResolver.forVisionTasks('/wasm');
    landmarker = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: POSE_MODEL_PATH,
        delegate: 'CPU',
      },
      runningMode: 'VIDEO',
      numPoses: 1,
      outputSegmentationMasks: true,
    });

    setStatus('Full model ready', 'ready');
    startButton.disabled = false;
  } catch (error) {
    console.error(error);
    setStatus('Model error', 'error');
    showError('Could not load the pose model. Run npm run setup:assets and try again.');
  }
}

async function startCamera(): Promise<void> {
  startButton.disabled = true;
  startButton.textContent = 'Starting…';
  errorMessage.hidden = true;

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('This browser does not support camera access.');
    }

    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: 'user',
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 60 },
      },
    });

    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    await waitForVideo();

    startPanel.classList.add('hidden');
    setStatus('Tracking');
    features = null;
    latestMask = null;
    matchStartedAt = 0;
    featurePanel.update(null);
    startLoop();
  } catch (error) {
    console.error(error);
    stream?.getTracks().forEach((track) => track.stop());
    stream = null;
    video.srcObject = null;
    effectButton.disabled = true;
    startButton.disabled = false;
    startButton.textContent = 'Try again';
    setStatus('Camera error', 'error');
    showError(describeCameraError(error));
  }
}

function waitForVideo(): Promise<void> {
  if (video.readyState >= HTMLMediaElement.HAVE_METADATA && video.videoWidth > 0) {
    return Promise.resolve();
  }

  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      cleanup();
      reject(new Error('The camera did not start in time.'));
    }, 8000);

    const onReady = () => {
      if (video.videoWidth === 0) return;
      cleanup();
      resolve();
    };

    const cleanup = () => {
      window.clearTimeout(timer);
      video.removeEventListener('loadedmetadata', onReady);
      video.removeEventListener('playing', onReady);
    };

    video.addEventListener('loadedmetadata', onReady);
    video.addEventListener('playing', onReady);
  });
}

function startLoop(): void {
  if (running) return;
  running = true;

  const tick = (now: number) => {
    if (!running) return;

    const hasFrame =
      video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0;
    const inferenceDue = now - lastInferenceAt >= INFERENCE_INTERVAL_MS;

    if (hasFrame && !effect.isActive && video.currentTime !== lastVideoTime && inferenceDue) {
      const sourceTime = video.currentTime;
      const timestamp = Math.max(performance.now(), lastTimestamp + 1);
      lastTimestamp = timestamp;
      lastInferenceAt = now;
      lastVideoTime = sourceTime;

      try {
        const result = landmarker?.detectForVideo(video, timestamp);
        landmarks = result?.landmarks[0] ?? null;
        latestMask = result?.segmentationMasks?.[0] ?? null;
        features = landmarks
          ? extractFeatures(landmarks, video.videoWidth, video.videoHeight)
          : null;

        if (features?.matched) {
          if (matchStartedAt === 0) matchStartedAt = now;
          if (now - matchStartedAt >= MATCH_HOLD_MS) {
            fireEffect(now);
          }
        } else {
          matchStartedAt = 0;
        }
      } catch (error) {
        console.error(error);
        running = false;
        setStatus('Tracking error', 'error');
        showError('Pose tracking stopped. Reload the page and try again.');
        return;
      }
    }

    draw(now);

    if (now - lastFeaturePanelUpdate >= 100) {
      featurePanel.update(features);
      updateEffectButton(now);
      lastFeaturePanelUpdate = now;
    }

    window.requestAnimationFrame(tick);
  };

  window.requestAnimationFrame(tick);
}

function draw(now: number): void {
  context.fillStyle = '#04080d';
  context.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);

  const hasVideo =
    video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0;
  if (!hasVideo) {
    drawMessage('Waiting for camera…');
    return;
  }

  const view = getViewTransform();
  drawVideo(view);

  if (effect.isActive) {
    effect.render(now);
    return;
  }

  if (!landmarks) {
    drawMessage('No pose detected');
    return;
  }

  if (!showPoseOverlay) return;
  const points = landmarks.map((landmark) => mapPoint(landmark, view));
  drawSkeleton(landmarks, points);
}

function fireEffect(now = performance.now()): boolean {
  if (
    !running ||
    !landmarks ||
    !latestMask ||
    !features?.fullBody ||
    !effect.canTrigger(now)
  ) {
    return false;
  }

  const view = getViewTransform();
  const points = landmarks.map((landmark) => mapPoint(landmark, view));
  const snapshot = captureScene(view);
  const maskCanvas = alignMask(latestMask, view);
  const started = effect.trigger({
    snapshot,
    mask: maskCanvas,
    points,
    raisedSide: features.raisedSide,
    now,
  });

  if (started) matchStartedAt = 0;
  updateEffectButton(now);
  return started;
}

function captureScene(view: ReturnType<typeof getViewTransform>): HTMLCanvasElement {
  const snapshot = document.createElement('canvas');
  snapshot.width = CANVAS_WIDTH;
  snapshot.height = CANVAS_HEIGHT;
  const snapshotContext = snapshot.getContext('2d', { alpha: false });
  if (!snapshotContext) throw new Error('Could not capture the effect frame.');
  drawVideoTo(snapshotContext, view);
  return snapshot;
}

function alignMask(
  mask: MPMask,
  view: ReturnType<typeof getViewTransform>,
): HTMLCanvasElement {
  const source = document.createElement('canvas');
  source.width = mask.width;
  source.height = mask.height;
  const sourceContext = source.getContext('2d');
  if (!sourceContext) throw new Error('Could not create the segmentation mask canvas.');

  const values = mask.getAsFloat32Array();
  const image = sourceContext.createImageData(mask.width, mask.height);
  for (let index = 0; index < mask.width * mask.height; index += 1) {
    const offset = index * 4;
    const alpha = Math.max(0, Math.min(1, values[index] ?? 0));
    image.data[offset] = 255;
    image.data[offset + 1] = 255;
    image.data[offset + 2] = 255;
    image.data[offset + 3] = Math.round(alpha * 255);
  }
  sourceContext.putImageData(image, 0, 0);

  const aligned = document.createElement('canvas');
  aligned.width = CANVAS_WIDTH;
  aligned.height = CANVAS_HEIGHT;
  const alignedContext = aligned.getContext('2d');
  if (!alignedContext) throw new Error('Could not align the segmentation mask.');

  alignedContext.save();
  alignedContext.translate(CANVAS_WIDTH, 0);
  alignedContext.scale(-1, 1);
  alignedContext.drawImage(source, view.dx, view.dy, view.width, view.height);
  alignedContext.restore();
  return aligned;
}

function updateEffectButton(now: number): void {
  const cooldown = effect.cooldownRemaining(now);
  const available =
    running &&
    Boolean(landmarks) &&
    Boolean(latestMask) &&
    Boolean(features?.fullBody) &&
    effect.canTrigger(now);

  effectButton.disabled = !available;
  effectButton.textContent = effect.isActive
    ? 'Casting'
    : cooldown > 0
      ? 'Cooldown'
      : 'Test FX';
}

function getViewTransform() {
  const videoWidth = video.videoWidth;
  const videoHeight = video.videoHeight;
  const scale = Math.max(CANVAS_WIDTH / videoWidth, CANVAS_HEIGHT / videoHeight);
  const width = videoWidth * scale;
  const height = videoHeight * scale;

  return {
    dx: (CANVAS_WIDTH - width) / 2,
    dy: (CANVAS_HEIGHT - height) / 2,
    width,
    height,
  };
}

function drawVideo(view: ReturnType<typeof getViewTransform>): void {
  drawVideoTo(context, view);

  const shade = context.createLinearGradient(0, 0, 0, CANVAS_HEIGHT);
  shade.addColorStop(0, 'rgba(0, 0, 0, 0.05)');
  shade.addColorStop(1, 'rgba(0, 6, 12, 0.3)');
  context.fillStyle = shade;
  context.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
}

function drawVideoTo(
  target: CanvasRenderingContext2D,
  view: ReturnType<typeof getViewTransform>,
): void {
  target.save();
  target.translate(CANVAS_WIDTH, 0);
  target.scale(-1, 1);
  target.drawImage(video, view.dx, view.dy, view.width, view.height);
  target.restore();
}

function mapPoint(
  landmark: NormalizedLandmark,
  view: ReturnType<typeof getViewTransform>,
): { x: number; y: number } {
  return {
    x: CANVAS_WIDTH - (view.dx + landmark.x * view.width),
    y: view.dy + landmark.y * view.height,
  };
}

function drawSkeleton(
  source: NormalizedLandmark[],
  points: Array<{ x: number; y: number }>,
): void {
  context.save();
  context.lineCap = 'round';
  context.lineJoin = 'round';
  context.strokeStyle = '#69e7f6';
  context.shadowColor = '#69e7f6';
  context.shadowBlur = 12;

  for (const [start, end] of BODY_CONNECTIONS) {
    const a = source[start];
    const b = source[end];
    if (!a || !b || a.visibility < 0.3 || b.visibility < 0.3) continue;

    context.globalAlpha = Math.min(a.visibility, b.visibility);
    context.lineWidth = 4;
    context.beginPath();
    context.moveTo(points[start].x, points[start].y);
    context.lineTo(points[end].x, points[end].y);
    context.stroke();
  }

  context.shadowBlur = 0;
  for (let index = 0; index < source.length; index += 1) {
    const landmark = source[index];
    if (!landmark || landmark.visibility < 0.3) continue;

    context.globalAlpha = landmark.visibility;
    context.fillStyle = '#f2fbff';
    context.beginPath();
    context.arc(points[index].x, points[index].y, 5, 0, Math.PI * 2);
    context.fill();
  }

  context.restore();
}

function drawMessage(message: string): void {
  context.save();
  context.fillStyle = 'rgba(242, 251, 255, 0.65)';
  context.font = '500 18px ui-monospace, SFMono-Regular, Menlo, monospace';
  context.textAlign = 'center';
  context.fillText(message, CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2);
  context.restore();
}

function describeCameraError(error: unknown): string {
  if (error instanceof DOMException && error.name === 'NotAllowedError') {
    return 'Camera access was denied. Allow it in your browser settings and try again.';
  }
  if (error instanceof DOMException && error.name === 'NotFoundError') {
    return 'No camera was found.';
  }
  if (error instanceof Error) return error.message;
  return 'The camera could not be started.';
}

startButton.addEventListener('click', () => void startCamera());
effectButton.addEventListener('click', () => {
  fireEffect();
});
poseToggle.addEventListener('click', () => {
  setPoseOverlay(!showPoseOverlay);
});

window.addEventListener('beforeunload', () => {
  running = false;
  stream?.getTracks().forEach((track) => track.stop());
  landmarker?.close();
});

void loadModel();
