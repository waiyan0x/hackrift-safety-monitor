import { createHash } from 'node:crypto';
import { cp, mkdir, readFile, writeFile } from 'node:fs/promises';

const models = [
  {
    name: 'efficientdet_lite0.tflite',
    url: 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite',
    sha256: '4b59100025bea1235a84c1038879a6cccc9f6c49f5e41144e91e74d99e780993',
  },
  {
    name: 'pose_landmarker_lite.task',
    url: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
    sha256: '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a',
  },
];

const publicDir = new URL('../public/', import.meta.url);
const modelDir = new URL('models/', publicDir);
const wasmSource = new URL('../node_modules/@mediapipe/tasks-vision/wasm/', import.meta.url);
const ortSource = new URL('../node_modules/onnxruntime-web/dist/', import.meta.url);
const ortDir = new URL('ort/', publicDir);
const ortFiles = ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];

function sha256(data) {
  return createHash('sha256').update(data).digest('hex');
}

async function prepareModel(model) {
  const path = new URL(model.name, modelDir);
  const cached = await readFile(path).catch((error) => {
    if (error.code !== 'ENOENT') throw error;
    return null;
  });
  if (cached && sha256(cached) === model.sha256) return;

  console.log(`Downloading ${model.name}…`);
  const response = await fetch(model.url, { signal: AbortSignal.timeout(120_000) });
  if (!response.ok) throw new Error(`Download failed for ${model.name} (${response.status})`);

  const bytes = Buffer.from(await response.arrayBuffer());
  if (sha256(bytes) !== model.sha256) throw new Error(`Checksum mismatch for ${model.name}`);
  await writeFile(path, bytes);
}

await Promise.all([modelDir, ortDir].map((directory) => mkdir(directory, { recursive: true })));
await Promise.all([
  cp(wasmSource, new URL('wasm/', publicDir), { recursive: true }),
  ...ortFiles.map((name) => cp(new URL(name, ortSource), new URL(name, ortDir))),
  ...models.map(prepareModel),
]);
