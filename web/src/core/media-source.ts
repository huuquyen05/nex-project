export type SourceMode = 'none' | 'camera' | 'video';

export interface SourceInfo {
  mode: Exclude<SourceMode, 'none'>;
  label: string;
  width: number;
  height: number;
}

function waitForMetadata(video: HTMLVideoElement, timeoutMs = 8_000): Promise<void> {
  if (video.readyState >= HTMLMediaElement.HAVE_METADATA && video.videoWidth > 0) {
    return Promise.resolve();
  }

  return new Promise((resolve, reject) => {
    const timeout = window.setTimeout(() => {
      cleanup();
      reject(new Error('The video source did not become ready in time.'));
    }, timeoutMs);

    const onReady = () => {
      if (video.videoWidth === 0) return;
      cleanup();
      resolve();
    };

    const cleanup = () => {
      window.clearTimeout(timeout);
      video.removeEventListener('loadedmetadata', onReady);
      video.removeEventListener('playing', onReady);
    };

    video.addEventListener('loadedmetadata', onReady);
    video.addEventListener('playing', onReady);
  });
}

export class MediaSource {
  private stream: MediaStream | null = null;
  private objectUrl: string | null = null;
  private mode: SourceMode = 'none';

  constructor(readonly video: HTMLVideoElement) {}

  get currentMode(): SourceMode {
    return this.mode;
  }

  async startCamera(): Promise<SourceInfo> {
    this.stop();
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('This browser does not expose a camera API. Use a modern browser on HTTPS or localhost.');
    }

    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30, max: 60 },
        },
      });

      this.stream = stream;
      this.mode = 'camera';
      this.video.srcObject = stream;
      this.video.loop = false;
      this.video.muted = true;
      this.video.playsInline = true;
      await this.video.play();
      await waitForMetadata(this.video);

      return {
        mode: 'camera',
        label: `CAMERA · ${this.video.videoWidth}×${this.video.videoHeight}`,
        width: this.video.videoWidth,
        height: this.video.videoHeight,
      };
    } catch (error) {
      stream?.getTracks().forEach((track) => track.stop());
      this.stop();
      throw error;
    }
  }

  async startVideoFile(file: File): Promise<SourceInfo> {
    this.stop();
    this.objectUrl = URL.createObjectURL(file);
    this.mode = 'video';

    try {
      this.video.srcObject = null;
      this.video.src = this.objectUrl;
      this.video.loop = true;
      this.video.muted = true;
      this.video.playsInline = true;
      await this.video.play();
      await waitForMetadata(this.video);

      return {
        mode: 'video',
        label: `VIDEO · ${file.name}`,
        width: this.video.videoWidth,
        height: this.video.videoHeight,
      };
    } catch (error) {
      this.stop();
      throw error;
    }
  }

  stop(): void {
    this.video.pause();
    this.video.srcObject = null;
    this.video.removeAttribute('src');
    this.video.load();

    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;

    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl);
      this.objectUrl = null;
    }

    this.mode = 'none';
  }
}
