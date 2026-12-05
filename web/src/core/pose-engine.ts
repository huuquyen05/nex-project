import {
  FilesetResolver,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import type { PoseInference, PoseLandmark } from './types';

export type PoseDelegate = 'GPU' | 'CPU';

export interface PoseEngineInfo {
  delegate: PoseDelegate;
  model: string;
}

export class PoseEngine {
  private landmarker: PoseLandmarker | null = null;
  private delegate: PoseDelegate | null = null;

  async init(): Promise<PoseEngineInfo> {
    const base = import.meta.env.BASE_URL.endsWith('/')
      ? import.meta.env.BASE_URL
      : `${import.meta.env.BASE_URL}/`;
    const fileset = await FilesetResolver.forVisionTasks(`${base}wasm`);

    let landmarker: PoseLandmarker;
    try {
      landmarker = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: `${base}models/pose_landmarker_lite.task`,
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputSegmentationMasks: false,
      });
      this.delegate = 'GPU';
    } catch (gpuError) {
      console.warn('GPU delegate unavailable, falling back to CPU.', gpuError);
      landmarker = await PoseLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: `${base}models/pose_landmarker_lite.task`,
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputSegmentationMasks: false,
      });
      this.delegate = 'CPU';
    }

    this.landmarker = landmarker;

    return {
      delegate: this.delegate,
      model: 'pose_landmarker_lite.task',
    };
  }

  get isReady(): boolean {
    return this.landmarker !== null;
  }

  detect(video: HTMLVideoElement, timestampMs: number): PoseInference {
    if (!this.landmarker) throw new Error('Pose engine has not been initialized.');

    const startedAt = performance.now();
    const result = this.landmarker.detectForVideo(video, timestampMs);
    const inferenceMs = performance.now() - startedAt;

    return {
      landmarks: result.landmarks[0]?.map(toPoseLandmark) ?? null,
      inferenceMs,
      poseCount: result.landmarks.length,
    };
  }

  close(): void {
    this.landmarker?.close();
    this.landmarker = null;
    this.delegate = null;
  }
}

function toPoseLandmark(landmark: NormalizedLandmark): PoseLandmark {
  return {
    x: landmark.x,
    y: landmark.y,
    z: landmark.z,
    visibility: landmark.visibility ?? 0,
  };
}
