import { access, copyFile, mkdir, readdir, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const publicDir = join(webRoot, 'public');
const wasmTarget = join(publicDir, 'wasm');
const modelTarget = join(publicDir, 'models', 'pose_landmarker_lite.task');
const modelUrl =
  process.env.POSE_MODEL_URL ??
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

async function copyWasm() {
  const source = join(webRoot, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
  if (!(await exists(source))) {
    throw new Error('MediaPipe wasm directory is missing. Run npm install first.');
  }

  await mkdir(wasmTarget, { recursive: true });
  const files = await readdir(source);
  await Promise.all(
    files.map((file) => copyFile(join(source, file), join(wasmTarget, file))),
  );
  console.log(`Copied ${files.length} MediaPipe wasm files.`);
}

async function downloadModel() {
  await mkdir(dirname(modelTarget), { recursive: true });
  if (await exists(modelTarget)) {
    console.log('Pose model already present.');
    return;
  }

  console.log('Downloading Pose Landmarker Lite model...');
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(`Model download failed: ${response.status} ${response.statusText}`);
  }

  const bytes = new Uint8Array(await response.arrayBuffer());
  await writeFile(modelTarget, bytes);
  console.log(`Saved ${(bytes.byteLength / 1024 / 1024).toFixed(1)} MB model.`);
}

await copyWasm();
await downloadModel();
