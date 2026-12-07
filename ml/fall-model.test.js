import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { FALL_FEATURE_NAMES, predictFallFeatures, predictFallWindow, summarizeFallWindow } from '../src/fall-model.js';
import { FALL_TEMPORAL_FEATURE_NAMES, predictTemporalFeatures } from './fall-temporal.js';
import { temporalWindows } from './fall-v3-clips.js';

function frames(down) {
  return Array.from({ length: 17 }, (_, index) => {
    const low = down && index >= 8;
    const landmarks = [];
    for (const [slot, x, y] of [
      [11, low ? 0.28 : 0.48, low ? 0.82 : 0.25], [12, low ? 0.32 : 0.52, low ? 0.82 : 0.25],
      [23, 0.48, low ? 0.84 : 0.49], [24, 0.52, low ? 0.84 : 0.49],
      [27, low ? 0.68 : 0.48, 0.86], [28, low ? 0.72 : 0.52, 0.86],
    ]) landmarks[slot] = { x, y, visibility: 0.95 };
    return { timestampMs: index * 125, pose: landmarks, aspectRatio: 16 / 9 };
  });
}

test('pose window features capture a hip and shoulder drop and change in torso angle', () => {
  const upright = summarizeFallWindow(frames(false));
  const fallen = summarizeFallWindow(frames(true));
  assert.equal(fallen.length, FALL_FEATURE_NAMES.length);
  for (const feature of ['hipDrop', 'shoulderDrop', 'lateTorsoHorizontal']) {
    const index = FALL_FEATURE_NAMES.indexOf(feature);
    assert.ok(fallen[index] > upright[index]);
  }
});

test('a short history or missing recent landmarks abstains', () => {
  assert.equal(summarizeFallWindow(frames(false).slice(0, 4)), null);
  const stale = frames(true).map((sample, index) => index > 11 ? { ...sample, pose: null } : sample);
  assert.equal(summarizeFallWindow(stale), null);
});

test('inference applies the stored normalization before learned coefficients', () => {
  const zeros = Array(FALL_FEATURE_NAMES.length).fill(0);
  const ones = zeros.map(() => 1);
  const model = { featureNames: FALL_FEATURE_NAMES, means: ones, scales: ones, coefficients: ones, intercept: 0 };
  assert.equal(predictFallFeatures(ones, model), 0.5);
  assert.ok(predictFallFeatures(zeros, model) < 0.5);
});

test('the checked-in weights match the running feature pipeline', async () => {
  const trained = JSON.parse(await readFile(new URL('./fall-model.json', import.meta.url), 'utf8'));
  const uprightScore = predictFallWindow(frames(false), trained);
  const fallScore = predictFallWindow(frames(true), trained);
  assert.ok(uprightScore > 0 && fallScore < 1 && fallScore > uprightScore);
  assert.equal(predictFallWindow([], trained), null);
});

test('v2 uses the same window interface and its recorded validation threshold', async () => {
  const [trained, evaluation] = await Promise.all([
    readFile(new URL('./fall-model-v2.json', import.meta.url), 'utf8').then(JSON.parse),
    readFile(new URL('./fall-evaluation-v2.json', import.meta.url), 'utf8').then(JSON.parse),
  ]);
  assert.ok(predictFallWindow(frames(true), trained) > predictFallWindow(frames(false), trained));
  assert.equal(trained.threshold, evaluation.validation.selected.threshold);
  assert.equal(evaluation.benchmarks.originalGmdcsa24.clipCount, 20);
});

test('v3 report matches the fitted weights and trajectory feature order', async () => {
  const [source, report] = await Promise.all([
    readFile(new URL('./fall-model-v3.json', import.meta.url), 'utf8'),
    readFile(new URL('./fall-evaluation-v3.json', import.meta.url), 'utf8').then(JSON.parse),
  ]);
  const model = JSON.parse(source);
  assert.equal(report.candidateModelSha256, createHash('sha256').update(source).digest('hex'));
  assert.deepEqual(model.featureNames, FALL_TEMPORAL_FEATURE_NAMES);

  const featuresAtEnd = (down) => temporalWindows({
    aspectRatio: 16 / 9,
    samples: frames(down).map(({ timestampMs, pose }) => [
      timestampMs, [11, 12, 23, 24, 27, 28].map((index) => {
        const { x, y, visibility } = pose[index];
        return [x, y, visibility];
      }),
    ]),
  }).at(-1).features;
  const standing = featuresAtEnd(false);
  const fallen = featuresAtEnd(true);
  assert.equal(fallen.length, model.featureNames.length);
  assert.ok(predictTemporalFeatures(fallen, model) > predictTemporalFeatures(standing, model));
});
