import modelPath from '../ml/hazard-model-v2.onnx?url';
import { TRAFFIC_CONE_MIN_SCORE } from './detection.js';

const INPUT_EDGE = 320;
const CHANNEL_SIZE = INPUT_EDGE * INPUT_EDGE;
const canvas = document.createElement('canvas');
canvas.width = INPUT_EDGE;
canvas.height = INPUT_EDGE;
const context = canvas.getContext('2d', { willReadFrequently: true });
context.globalCompositeOperation = 'copy';
let model;

async function createModel() {
  const ort = await import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL(`${import.meta.env.BASE_URL}ort/`, location.href).href;
  const session = await ort.InferenceSession.create(modelPath, { executionProviders: ['wasm'] });
  return { session, Tensor: ort.Tensor };
}

export function loadConeDetector() {
  if (!model) {
    const loading = createModel();
    model = loading;
    loading.catch(() => {
      if (model === loading) model = undefined;
    });
  }
  return model;
}

export async function detectTrafficCones(source) {
  context.drawImage(source, 0, 0, INPUT_EDGE, INPUT_EDGE);
  const { data } = context.getImageData(0, 0, INPUT_EDGE, INPUT_EDGE);
  const pixels = new Float32Array(3 * CHANNEL_SIZE);
  for (let index = 0; index < CHANNEL_SIZE; index++) {
    const offset = index * 4;
    pixels[index] = data[offset];
    pixels[index + CHANNEL_SIZE] = data[offset + 1];
    pixels[index + 2 * CHANNEL_SIZE] = data[offset + 2];
  }

  const { session, Tensor } = await loadConeDetector();
  const { scores, boxes } = await session.run({ pixels: new Tensor('float32', pixels, [1, 3, INPUT_EDGE, INPUT_EDGE]) });
  const score = scores.data[0];
  if (!Number.isFinite(score) || score < TRAFFIC_CONE_MIN_SCORE) return [];

  const [x, y, right, bottom] = Array.from(boxes.data, (coordinate) => Math.max(0, Math.min(1, coordinate)));
  if (!(right > x && bottom > y)) return [];
  return [{ label: 'traffic cone', score, x, y, width: right - x, height: bottom - y }];
}
