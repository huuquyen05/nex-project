import {
  BODY_CONNECTIONS,
  LANDMARK,
  LANDMARK_LABELS,
  angleDegrees,
  clamp01,
  midpoint,
} from '../core/geometry';
import type { Point, PoseEvaluation, PoseLandmark } from '../core/types';

const CANVAS_WIDTH = 1280;
const CANVAS_HEIGHT = 720;

const COLORS = {
  cyan: '#6ee7f5',
  cyanSoft: 'rgba(110, 231, 245, 0.65)',
  white: '#f2fbff',
  gold: '#ffd36b',
  rose: '#ff7694',
  dim: 'rgba(200, 240, 255, 0.32)',
  panel: 'rgba(3, 8, 16, 0.78)',
  grid: 'rgba(110, 231, 245, 0.08)',
} as const;

export interface OverlayOptions {
  showSkeleton: boolean;
  showAngles: boolean;
  showLabels: boolean;
  showRegions: boolean;
}

export interface OverlayFrame {
  video: HTMLVideoElement;
  mirror: boolean;
  landmarks: PoseLandmark[] | null;
  evaluation: PoseEvaluation | null;
  smoothedScore: number;
  matched: boolean;
  fullBody: boolean;
}

interface Viewport {
  dx: number;
  dy: number;
  dw: number;
  dh: number;
  mirror: boolean;
}

interface ViewTransform extends Viewport {
  canvasWidth: number;
}

function coverViewport(
  videoWidth: number,
  videoHeight: number,
  canvasWidth: number,
  canvasHeight: number,
  mirror: boolean,
): Viewport {
  const scale = Math.max(canvasWidth / videoWidth, canvasHeight / videoHeight);
  const dw = videoWidth * scale;
  const dh = videoHeight * scale;
  return {
    dx: (canvasWidth - dw) / 2,
    dy: (canvasHeight - dh) / 2,
    dw,
    dh,
    mirror,
  };
}

function mapLandmark(landmark: PoseLandmark, view: ViewTransform): Point {
  const rawX = view.dx + landmark.x * view.dw;
  return {
    x: view.mirror ? view.canvasWidth - rawX : rawX,
    y: view.dy + landmark.y * view.dh,
  };
}

function drawChip(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  color: string = COLORS.cyan,
): void {
  ctx.save();
  ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, monospace';
  const width = ctx.measureText(text).width + 14;
  const height = 22;
  ctx.fillStyle = COLORS.panel;
  ctx.fillRect(x, y - height, width, height);
  ctx.fillStyle = color;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + 7, y - height / 2 + 0.5);
  ctx.restore();
}

export class OverlayRenderer {
  private readonly ctx: CanvasRenderingContext2D;
  private options: OverlayOptions = {
    showSkeleton: true,
    showAngles: true,
    showLabels: false,
    showRegions: true,
  };

  constructor(canvas: HTMLCanvasElement) {
    const context = canvas.getContext('2d', { alpha: false });
    if (!context) throw new Error('Could not create a 2D canvas context.');
    this.ctx = context;
  }

  setOptions(options: Partial<OverlayOptions>): void {
    this.options = { ...this.options, ...options };
  }

  render(frame: OverlayFrame): void {
    const ctx = this.ctx;
    const hasVideo = frame.video.readyState >= 2 && frame.video.videoWidth > 0;
    ctx.clearRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);

    if (!hasVideo) {
      this.drawPlaceholder();
      return;
    }

    const view: ViewTransform = {
      ...coverViewport(
        frame.video.videoWidth,
        frame.video.videoHeight,
        CANVAS_WIDTH,
        CANVAS_HEIGHT,
        frame.mirror,
      ),
      canvasWidth: CANVAS_WIDTH,
    };

    this.drawVideo(frame.video, view);
    this.drawCameraGrade();
    this.drawFrameGuides(frame.evaluation, frame.fullBody);

    if (!frame.landmarks || frame.landmarks.length < 33) {
      this.drawNoPose();
      return;
    }

    const points = frame.landmarks.map((landmark) => mapLandmark(landmark, view));

    if (this.options.showRegions && frame.evaluation) {
      this.drawRegionGuides(points, frame.evaluation);
    }
    if (this.options.showSkeleton) {
      this.drawSkeleton(frame.landmarks, points, frame.matched);
    }
    if (this.options.showAngles) {
      this.drawJointAngles(frame.landmarks, points);
    }
    if (this.options.showLabels) {
      this.drawLabels(frame.landmarks, points);
    }
    if (frame.evaluation && !frame.fullBody) {
      this.drawCenteredNotice('BODY CROPPED — SHOW FULL BODY');
    }
    if (frame.matched) {
      this.drawMatchedBorder();
    }
  }

  private drawPlaceholder(): void {
    const ctx = this.ctx;
    ctx.fillStyle = '#05080d';
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);

    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    for (let x = 0; x <= CANVAS_WIDTH; x += 64) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, CANVAS_HEIGHT);
      ctx.stroke();
    }
    for (let y = 0; y <= CANVAS_HEIGHT; y += 64) {
      ctx.beginPath();
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(CANVAS_WIDTH, y + 0.5);
      ctx.stroke();
    }

    ctx.fillStyle = 'rgba(110, 231, 245, 0.25)';
    ctx.font = '500 13px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('WAITING FOR VIDEO SOURCE', CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2);
  }

  private drawVideo(video: HTMLVideoElement, view: ViewTransform): void {
    const ctx = this.ctx;
    ctx.save();
    if (view.mirror) {
      ctx.translate(CANVAS_WIDTH, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, view.dx, view.dy, view.dw, view.dh);
    ctx.restore();
  }

  private drawCameraGrade(): void {
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(2, 7, 14, 0.16)';
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);

    const vignette = ctx.createRadialGradient(
      CANVAS_WIDTH / 2,
      CANVAS_HEIGHT * 0.46,
      CANVAS_HEIGHT * 0.2,
      CANVAS_WIDTH / 2,
      CANVAS_HEIGHT * 0.46,
      CANVAS_WIDTH * 0.7,
    );
    vignette.addColorStop(0, 'rgba(0, 0, 0, 0)');
    vignette.addColorStop(1, 'rgba(0, 3, 10, 0.56)');
    ctx.fillStyle = vignette;
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
  }

  private drawFrameGuides(evaluation: PoseEvaluation | null, fullBody: boolean): void {
    const ctx = this.ctx;
    const inset = 28;
    const length = 42;
    const color = fullBody ? 'rgba(110, 231, 245, 0.6)' : 'rgba(255, 118, 148, 0.5)';

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(inset, inset + length);
    ctx.lineTo(inset, inset);
    ctx.lineTo(inset + length, inset);
    ctx.moveTo(CANVAS_WIDTH - inset - length, inset);
    ctx.lineTo(CANVAS_WIDTH - inset, inset);
    ctx.lineTo(CANVAS_WIDTH - inset, inset + length);
    ctx.moveTo(inset, CANVAS_HEIGHT - inset - length);
    ctx.lineTo(inset, CANVAS_HEIGHT - inset);
    ctx.lineTo(inset + length, CANVAS_HEIGHT - inset);
    ctx.moveTo(CANVAS_WIDTH - inset - length, CANVAS_HEIGHT - inset);
    ctx.lineTo(CANVAS_WIDTH - inset, CANVAS_HEIGHT - inset);
    ctx.lineTo(CANVAS_WIDTH - inset, CANVAS_HEIGHT - inset - length);
    ctx.stroke();

    if (this.options.showRegions) {
      ctx.setLineDash([8, 10]);
      ctx.strokeStyle = 'rgba(110, 231, 245, 0.14)';
      ctx.beginPath();
      ctx.moveTo(CANVAS_WIDTH / 2, 72);
      ctx.lineTo(CANVAS_WIDTH / 2, CANVAS_HEIGHT - 24);
      ctx.stroke();
      ctx.beginPath();
      ctx.ellipse(
        CANVAS_WIDTH / 2,
        CANVAS_HEIGHT - 62,
        CANVAS_WIDTH * 0.3,
        34,
        0,
        0,
        Math.PI * 2,
      );
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (evaluation) {
      const label = evaluation.fullBody ? 'TRACKING LOCK' : 'FRAMING';
      drawChip(ctx, label, inset + 12, inset + 28, fullBody ? COLORS.cyan : COLORS.rose);
    }
    ctx.restore();
  }

  private drawNoPose(): void {
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(2, 5, 10, 0.38)';
    ctx.fillRect(0, 0, CANVAS_WIDTH, CANVAS_HEIGHT);
    this.drawCenteredNotice('NO POSE DETECTED — STEP INTO FRAME');
  }

  private drawCenteredNotice(text: string): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.font = '600 13px ui-monospace, SFMono-Regular, Menlo, monospace';
    const width = ctx.measureText(text).width + 28;
    ctx.fillStyle = COLORS.panel;
    ctx.fillRect(CANVAS_WIDTH / 2 - width / 2, CANVAS_HEIGHT / 2 - 16, width, 32);
    ctx.fillStyle = COLORS.rose;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2);
    ctx.restore();
  }

  private drawRegionGuides(
    points: Point[],
    evaluation: PoseEvaluation,
  ): void {
    const ctx = this.ctx;
    const leftAnkle = points[LANDMARK.LEFT_ANKLE];
    const rightAnkle = points[LANDMARK.RIGHT_ANKLE];
    const leftShoulder = points[LANDMARK.LEFT_SHOULDER];
    const rightShoulder = points[LANDMARK.RIGHT_SHOULDER];
    const leftHip = points[LANDMARK.LEFT_HIP];
    const rightHip = points[LANDMARK.RIGHT_HIP];
    const raisedWristIndex =
      evaluation.raisedSide === 'left' ? LANDMARK.LEFT_WRIST : LANDMARK.RIGHT_WRIST;
    const raisedWrist = points[raisedWristIndex];
    const raisedShoulder =
      evaluation.raisedSide === 'left'
        ? points[LANDMARK.LEFT_SHOULDER]
        : points[LANDMARK.RIGHT_SHOULDER];
    const shoulderMid = midpoint(leftShoulder, rightShoulder);
    const hipMid = midpoint(leftHip, rightHip);

    if (evaluation.fullBody) {
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 211, 107, 0.45)';
      ctx.lineWidth = 1;
      ctx.setLineDash([5, 8]);
      ctx.beginPath();
      ctx.moveTo(leftAnkle.x, leftAnkle.y);
      ctx.lineTo(rightAnkle.x, rightAnkle.y);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
      ctx.beginPath();
      ctx.moveTo(leftShoulder.x, leftShoulder.y);
      ctx.lineTo(rightShoulder.x, rightShoulder.y);
      ctx.moveTo(leftHip.x, leftHip.y);
      ctx.lineTo(rightHip.x, rightHip.y);
      ctx.stroke();
      ctx.setLineDash([]);

      if (evaluation.raisedSide) {
        ctx.strokeStyle = 'rgba(255, 118, 148, 0.55)';
        ctx.setLineDash([4, 7]);
        ctx.beginPath();
        ctx.moveTo(raisedShoulder.x, raisedShoulder.y);
        ctx.lineTo(raisedWrist.x, raisedWrist.y);
        ctx.stroke();
      }
      ctx.restore();

      const stanceX = (leftAnkle.x + rightAnkle.x) / 2;
      const stanceY = Math.max(leftAnkle.y, rightAnkle.y) + 26;
      drawChip(
        ctx,
        `${evaluation.metrics.stanceRatio.toFixed(2)}× SHOULDER STANCE`,
        stanceX - 96,
        stanceY,
        COLORS.gold,
      );

      const liftY = Math.min(raisedWrist.y, raisedShoulder.y) - 20;
      drawChip(
        ctx,
        `RAISED ${Math.round(evaluation.metrics.raisedWristLift * 100)}% TORSO`,
        raisedWrist.x - 42,
        liftY,
        COLORS.rose,
      );
    }

    const torsoAngle = evaluation.metrics.torsoAngle;
    if (Number.isFinite(torsoAngle)) {
      const labelY = Math.min(shoulderMid.y, hipMid.y) - 18;
      drawChip(
        ctx,
        `TORSO ${torsoAngle.toFixed(0)}°`,
        (shoulderMid.x + hipMid.x) / 2 - 48,
        labelY,
        COLORS.cyan,
      );
    }

  }

  private drawSkeleton(
    landmarks: PoseLandmark[],
    points: Point[],
    matched: boolean,
  ): void {
    const ctx = this.ctx;
    const primary = matched ? COLORS.gold : COLORS.cyan;

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    for (const [start, end] of BODY_CONNECTIONS) {
      const a = landmarks[start];
      const b = landmarks[end];
      if (!a || !b || a.visibility < 0.15 || b.visibility < 0.15) continue;

      ctx.globalAlpha = clamp01(Math.min(a.visibility, b.visibility) * 0.9 + 0.1);
      ctx.strokeStyle = primary;
      ctx.lineWidth = 4;
      ctx.shadowColor = primary;
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.moveTo(points[start].x, points[start].y);
      ctx.lineTo(points[end].x, points[end].y);
      ctx.stroke();
    }

    ctx.shadowBlur = 0;
    for (let index = 0; index < landmarks.length; index += 1) {
      const landmark = landmarks[index];
      if (!landmark || landmark.visibility < 0.15) continue;
      const point = points[index];
      const keyPoint = LANDMARK_LABELS[index] !== undefined;
      const radius = keyPoint ? 5.2 : 2.6;

      ctx.globalAlpha = clamp01(landmark.visibility);
      ctx.fillStyle = keyPoint ? COLORS.white : COLORS.cyanSoft;
      ctx.beginPath();
      ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
      ctx.fill();

      if (keyPoint) {
        ctx.strokeStyle = primary;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(point.x, point.y, radius + 3, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    if (matched) {
      ctx.globalAlpha = 1;
      ctx.fillStyle = 'rgba(255, 211, 107, 0.9)';
      ctx.font = '700 12px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'left';
      ctx.fillText('HEURISTIC MATCH', 44, 76);
    }
    ctx.restore();
  }

  private drawJointAngles(landmarks: PoseLandmark[], points: Point[]): void {
    const ctx = this.ctx;
    const joints = [
      { a: LANDMARK.LEFT_HIP, b: LANDMARK.LEFT_KNEE, c: LANDMARK.LEFT_ANKLE, label: 'knee L' },
      { a: LANDMARK.RIGHT_HIP, b: LANDMARK.RIGHT_KNEE, c: LANDMARK.RIGHT_ANKLE, label: 'knee R' },
      { a: LANDMARK.LEFT_SHOULDER, b: LANDMARK.LEFT_ELBOW, c: LANDMARK.LEFT_WRIST, label: 'elbow L' },
      { a: LANDMARK.RIGHT_SHOULDER, b: LANDMARK.RIGHT_ELBOW, c: LANDMARK.RIGHT_WRIST, label: 'elbow R' },
    ];

    for (const joint of joints) {
      if (
        landmarks[joint.a].visibility < 0.4 ||
        landmarks[joint.b].visibility < 0.4 ||
        landmarks[joint.c].visibility < 0.4
      ) {
        continue;
      }

      const a = points[joint.a];
      const b = points[joint.b];
      const c = points[joint.c];
      const startAngle = Math.atan2(a.y - b.y, a.x - b.x);
      let delta = Math.atan2(c.y - b.y, c.x - b.x) - startAngle;
      while (delta > Math.PI) delta -= Math.PI * 2;
      while (delta < -Math.PI) delta += Math.PI * 2;

      const radius = 27;
      ctx.save();
      ctx.strokeStyle = 'rgba(255, 211, 107, 0.7)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(b.x, b.y, radius, startAngle, startAngle + delta, delta < 0);
      ctx.stroke();

      const degrees = angleDegrees(a, b, c);
      const middleAngle = startAngle + delta / 2;
      const labelX = b.x + Math.cos(middleAngle) * (radius + 25);
      const labelY = b.y + Math.sin(middleAngle) * (radius + 25);
      drawChip(ctx, `${degrees.toFixed(0)}°`, labelX - 19, labelY + 11, COLORS.gold);
      ctx.restore();
    }
  }

  private drawLabels(landmarks: PoseLandmark[], points: Point[]): void {
    for (const [indexText, label] of Object.entries(LANDMARK_LABELS)) {
      const index = Number(indexText);
      const landmark = landmarks[index];
      if (!landmark || landmark.visibility < 0.35) continue;
      const point = points[index];
      drawChip(
        this.ctx,
        `${index} ${label}`,
        point.x + 9,
        point.y - 9,
        COLORS.cyan,
      );
    }
  }

  private drawMatchedBorder(): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 211, 107, 0.9)';
    ctx.lineWidth = 3;
    ctx.shadowColor = COLORS.gold;
    ctx.shadowBlur = 24;
    ctx.strokeRect(10, 10, CANVAS_WIDTH - 20, CANVAS_HEIGHT - 20);
    ctx.restore();
  }
}

