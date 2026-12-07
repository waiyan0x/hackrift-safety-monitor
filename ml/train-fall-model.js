import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createSafetyMonitor } from '../src/detection.js';
import { FALL_FEATURE_NAMES, predictFallFeatures, summarizeFallWindow } from '../src/fall-model.js';

const POSE_INDICES = [11, 12, 23, 24, 27, 28];
const TRAIN_SUBJECTS = [1, 2, 3];
const TEST_SUBJECT = 4;
const SCORE_THRESHOLD = 0.5;
const WINDOW_STRIDE_SAMPLES = 2;
const FEATURE_COUNT = FALL_FEATURE_NAMES.length;

export function toSample([timestampMs, points], aspectRatio) {
  if (!points) return { timestampMs, pose: null, aspectRatio };
  const pose = [];
  points.forEach(([x, y, visibility], index) => {
    pose[POSE_INDICES[index]] = { x, y, visibility };
  });
  return { timestampMs, pose, aspectRatio };
}

export function clipWindows(clip) {
  const samples = clip.samples.map((frame) => toSample(frame, clip.aspectRatio));
  const windows = [];
  for (let index = 0; index < samples.length; index += WINDOW_STRIDE_SAMPLES) {
    // At 8 fps, at most 20 earlier samples can overlap the causal two-second window.
    const features = summarizeFallWindow(samples.slice(Math.max(0, index - 20), index + 1));
    windows.push({ timestampMs: samples[index].timestampMs, features });
  }
  return windows;
}

export function labeledWindows(clip, windows) {
  const positive = [];
  const negative = [];
  for (const { features, timestampMs } of windows) {
    if (!features) continue;
    if (clip.class === 'ADL' || timestampMs <= clip.onsetMs - 250) negative.push(features);
    else if (timestampMs >= clip.onsetMs + 650 && timestampMs <= Math.min(clip.endMs, clip.onsetMs + 2500)) positive.push(features);
  }
  return [negative, positive];
}

export function trainingRows(clips, hardNegativeModel = null) {
  const rows = [];
  for (const label of [0, 1]) {
    const groups = clips.map(({ trainingWindows }) => trainingWindows[label]).filter((group) => group.length > 0);
    if (groups.length < 3) throw Error(`Too few separate training clips with label ${label}`);
    for (const group of groups) {
      if (label === 0 && hardNegativeModel) {
        const importance = group.map((features) => 1 + 4 * predictFallFeatures(features, hardNegativeModel) ** 3);
        const sum = importance.reduce((total, value) => total + value, 0);
        group.forEach((features, index) => rows.push({ features, label, weight: 0.5 * importance[index] / (groups.length * sum) }));
        continue;
      }
      const weight = 0.5 / (groups.length * group.length);
      for (const features of group) rows.push({ features, label, weight });
    }
  }
  return rows;
}

export function train(rows, sourceCommit, regularization = 0.035) {
  const means = FALL_FEATURE_NAMES.map((_, index) => rows.reduce((sum, { weight, features }) => sum + weight * features[index], 0));
  const scales = means.map((mean, index) => Math.max(0.1, Math.sqrt(rows.reduce((sum, { weight, features }) => (
    sum + weight * (features[index] - mean) ** 2
  ), 0))));
  const normalized = rows.map(({ features, ...row }) => ({ ...row, features: features.map((feature, index) => (feature - means[index]) / scales[index]) }));
  const coefficients = Array(FEATURE_COUNT).fill(0);
  let intercept = 0;
  const iterations = 900;
  const learningRate = 0.17;
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    const gradient = coefficients.map((coefficient) => coefficient * regularization);
    let interceptGradient = 0;
    for (const { features, label, weight } of normalized) {
      const linear = features.reduce((sum, feature, index) => sum + coefficients[index] * feature, intercept);
      const residual = (1 / (1 + Math.exp(-linear)) - label) * weight;
      interceptGradient += residual;
      for (let index = 0; index < FEATURE_COUNT; index += 1) gradient[index] += residual * features[index];
    }
    intercept -= learningRate * interceptGradient;
    for (let index = 0; index < FEATURE_COUNT; index += 1) coefficients[index] -= learningRate * gradient[index];
  }

  return {
    format: 'hackrift-fall-logistic-v1',
    sourceCommit,
    featureNames: FALL_FEATURE_NAMES,
    means,
    scales,
    coefficients,
    intercept,
    threshold: SCORE_THRESHOLD,
  };
}

export function outcomeForAlert(clip, firstAlert, scored) {
  if (clip.class === 'Fall') {
    const alertedDuringFall = firstAlert !== null && (clip.onsetMs === null || (
      firstAlert >= clip.onsetMs - 125 && firstAlert <= Math.min(clip.endMs + 250, clip.onsetMs + 4000)
    ));
    return alertedDuringFall ? 'truePositive' : scored ? 'missedFall' : 'unscorableFall';
  }
  if (firstAlert !== null) return 'falsePositive';
  return scored ? 'trueNegative' : 'unscorableAdl';
}

export function evaluate(clip, windows, model) {
  let highInARow = 0;
  let firstAlert = null;
  let scored = 0;
  for (const { timestampMs, features } of windows) {
    const score = features ? predictFallFeatures(features, model) : null;
    if (score !== null) scored += 1;
    highInARow = score !== null && score >= model.threshold ? highInARow + 1 : 0;
    if (firstAlert === null && highInARow >= 2) firstAlert = timestampMs;
  }

  return { path: clip.path, class: clip.class, outcome: outcomeForAlert(clip, firstAlert, scored), firstAlertMs: firstAlert, onsetMs: clip.onsetMs, scoredWindows: scored };
}

export function compareHeuristic(clip) {
  const monitor = createSafetyMonitor();
  const sample = clip.samples.find((frame) => {
    const { pose, timestampMs, aspectRatio } = toSample(frame, clip.aspectRatio);
    return monitor.update({ objects: [], pose }, timestampMs, aspectRatio).some(({ type }) => type === 'fall');
  });
  const firstAlertMs = sample?.[0] ?? null;
  return { path: clip.path, outcome: outcomeForAlert(clip, firstAlertMs, clip.samples.some(([, pose]) => pose)), firstAlertMs };
}

export function countOutcomes(outcomes) {
  return Object.fromEntries(['truePositive', 'missedFall', 'unscorableFall', 'trueNegative', 'falsePositive', 'unscorableAdl']
    .map((key) => [key, outcomes.filter(({ outcome }) => key === outcome).length]));
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) await runV1();

async function runV1() {
  const [sourceFile, destination = 'ml'] = process.argv.slice(2);
  if (!sourceFile) throw Error('Usage: node ml/train-fall-model.js /path/to/poses.json [output-directory]');
  const extraction = JSON.parse(await readFile(sourceFile, 'utf8'));
  const training = extraction.clips.filter(({ subject }) => TRAIN_SUBJECTS.includes(subject)).map((clip) => ({
    clip,
    trainingWindows: labeledWindows(clip, clipWindows(clip)),
  }));
  const heldOut = extraction.clips.filter(({ subject }) => subject === TEST_SUBJECT);
  if (heldOut.filter((clip) => clip.class === 'Fall').length < 5 || heldOut.filter((clip) => clip.class === 'ADL').length < 5) {
    throw Error('At least five held-out clips are required in each class');
  }

  const rows = trainingRows(training);
  const model = train(rows, extraction.sourceCommit);
  const outcomes = heldOut.map((clip) => evaluate(clip, clipWindows(clip), model));
  const counts = countOutcomes(outcomes);
  const heuristic = heldOut.map(compareHeuristic);
  const heuristicSource = await readFile(new URL('../src/detection.js', import.meta.url));
  const report = {
    dataset: { name: 'GMDCSA24 v2.1', doi: '10.5281/zenodo.13354453', license: 'CC BY 4.0', sourceCommit: extraction.sourceCommit },
    trainSubjects: TRAIN_SUBJECTS,
    testSubject: TEST_SUBJECT,
    extractedFrames: extraction.clips.reduce((sum, clip) => sum + clip.samples.length, 0),
    trainingWindows: { fall: rows.filter(({ label }) => label === 1).length, nonFall: rows.filter(({ label }) => label === 0).length },
    evaluatedClips: heldOut.length,
    counts,
    fallRecallIncludingUnscorable: counts.truePositive / (counts.truePositive + counts.missedFall + counts.unscorableFall),
    adlFalseAlertRateOnScoredClips: counts.trueNegative + counts.falsePositive > 0 ? counts.falsePositive / (counts.trueNegative + counts.falsePositive) : null,
    heuristic: { sourceSha256: createHash('sha256').update(heuristicSource).digest('hex'), counts: countOutcomes(heuristic), heldOutResults: heuristic },
    trainingManifest: training.map(({ clip, trainingWindows }) => ({
      path: clip.path,
      onsetMs: clip.onsetMs,
      scoredWindows: { fall: trainingWindows[1].length, nonFall: trainingWindows[0].length },
    })),
    heldOutResults: outcomes,
  };

  await writeFile(join(destination, 'fall-model.json'), `${JSON.stringify(model, null, 2)}\n`);
  await writeFile(join(destination, 'fall-evaluation.json'), `${JSON.stringify(report, null, 2)}\n`);
  console.log(JSON.stringify({ counts, trainingWindows: report.trainingWindows, evaluatedClips: report.evaluatedClips, heuristic: report.heuristic.counts }, null, 2));
}
