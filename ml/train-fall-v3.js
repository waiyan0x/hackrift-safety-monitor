import { readFile, writeFile } from 'node:fs/promises';
import { FALL_TEMPORAL_FEATURE_NAMES } from './fall-temporal.js';
import { temporalWindows } from './fall-v3-clips.js';

const GMD_TRAIN_SUBJECTS = [1, 2, 3];
const EDF_TRAIN_SUBJECTS = [1, 2, 3, 4];
const EDF_CLIP_WEIGHT = 0.5;
const REGULARIZATION = 0.1;
const ITERATIONS = 550;
const LEARNING_RATE = 0.14;

function makeRows(clips) {
  const clipWindows = clips.map(({ clip, weight }) => ({ clip, weight, windows: temporalWindows(clip) }));
  return [0, 1].flatMap((label) => {
    const groups = clipWindows.map(({ clip, weight, windows }) => ({
      weight,
      features: windows.filter(({ features, timestampMs }) => features && (label === 0
        ? clip.class === 'ADL' || timestampMs <= clip.onsetMs - 275
        : clip.class === 'Fall' && timestampMs >= clip.onsetMs + 525 && timestampMs <= Math.min(clip.endMs, clip.onsetMs + 2550)))
        .map(({ features }) => features),
    })).filter(({ features }) => features.length > 0);
    const totalWeight = groups.reduce((total, { weight }) => total + weight, 0);
    if (!totalWeight) throw new Error(`No usable training windows for label ${label}`);
    return groups.flatMap(({ features, weight }) => features.map((window) => ({
      features: window, label, weight: weight * 0.5 / totalWeight / features.length,
    })));
  });
}

function fit(rows) {
  const means = FALL_TEMPORAL_FEATURE_NAMES.map((_, index) => rows.reduce((sum, { weight, features }) => sum + weight * features[index], 0));
  const scales = means.map((mean, index) => Math.max(0.12, Math.sqrt(rows.reduce((sum, { weight, features }) => (
    sum + weight * (features[index] - mean) ** 2
  ), 0))));
  const normalized = rows.map((row) => ({
    ...row, features: row.features.map((feature, index) => (feature - means[index]) / scales[index]),
  }));
  const weights = FALL_TEMPORAL_FEATURE_NAMES.map(() => 0);
  let intercept = 0;

  for (let iteration = 0; iteration < ITERATIONS; iteration++) {
    const gradients = weights.map((weight) => weight * REGULARIZATION);
    let interceptGradient = 0;
    for (const { features, weight, label } of normalized) {
      const logit = features.reduce((sum, feature, index) => sum + weights[index] * feature, intercept);
      const score = 1 / (1 + Math.exp(-logit));
      const error = (score - label) * weight;
      features.forEach((feature, index) => { gradients[index] += error * feature; });
      interceptGradient += error;
    }
    weights.forEach((_, index) => { weights[index] -= LEARNING_RATE * gradients[index]; });
    intercept -= LEARNING_RATE * interceptGradient;
  }
  return { weights, means, scales, intercept };
}

const [gmdPath, edfPath, output = 'ml/fall-model-v3.json'] = process.argv.slice(2);
if (!gmdPath || !edfPath) throw new Error('Usage: node ml/train-fall-v3.js <expanded GMD poses> <EDF development poses> [output]');
const [gmd, edf] = await Promise.all([gmdPath, edfPath].map((path) => readFile(path, 'utf8').then(JSON.parse)));
if (edf.clips.some(({ subject }) => !EDF_TRAIN_SUBJECTS.includes(subject))) {
  throw new Error('EDF development data must contain only subjects 1–4');
}
const clips = [
  ...gmd.clips.filter(({ subject }) => GMD_TRAIN_SUBJECTS.includes(subject)).map((clip) => ({ clip, weight: 1 })),
  ...edf.clips.map((clip) => ({ clip, weight: EDF_CLIP_WEIGHT })),
];
const rows = makeRows(clips);
// This policy was selected on whole-subject validation folds before evaluating held-out actors.
const model = {
  format: 'hackrift-fall-temporal-v3',
  featureNames: FALL_TEMPORAL_FEATURE_NAMES,
  ...fit(rows),
  threshold: 0.61,
  requiredMatches: 2,
};
await writeFile(output, `${JSON.stringify(model, null, 2)}\n`);
console.log(`Fit V3 on ${rows.length} windows from ${clips.length} development clips`);
