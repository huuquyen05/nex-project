# Pose Tracker

A minimal browser-only webcam app that tracks a full-body pose with MediaPipe and draws the 33-point skeleton over the mirrored camera feed.

## Run

```bash
cd web
npm install
npm run setup:assets
npm run dev
```

Open <http://127.0.0.1:5173> and click **Start camera**.

The pose model is cached locally under `web/public/models`; the MediaPipe WASM runtime is copied from the installed package by `setup:assets`.

## Stack

- Vite + TypeScript
- `@mediapipe/tasks-vision` Pose Landmarker (Lite)
- Canvas 2D

Everything runs in the browser. No frames are uploaded.
