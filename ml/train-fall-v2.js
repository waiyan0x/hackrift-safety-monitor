import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { clipWindows, compareHeuristic, countOutcomes, evaluate, labeledWindows, train, trainingRows } from './train-fall-model.js';

const TRAIN_SUBJECTS = [1, 2, 3];
const TEST_SUBJECT = 4;
const MAX_VALIDATION_FALSE_ALERT_RATE = 0.2;
const THRESHOLDS = Array.from({ length: 19 }, (_, index) => (35 + index * 2.5) / 100);
const RECIPES = [
  { name: 'expanded logistic', regularization: 0.035, hardNegatives: false },
  { name: 'hard-negative logistic', regularization: 0.035, hardNegatives: true },
  { name: 'regularized hard-negative logistic', regularization: 0.12, hardNegatives: true },
];

function withWindows(clip) {
  const windows = clipWindows(clip);
  return { clip, windows, trainingWindows: labeledWindows(clip, windows) };
}

function fit(clips, commit, recipe) {
  const ordinary = trainingRows(clips);
  const initial = train(ordinary, commit, recipe.regularization);
  const rows = recipe.hardNegatives ? trainingRows(clips, initial) : ordinary;
  const model = recipe.hardNegatives ? train(rows, commit, recipe.regularization) : initial;
  return { model, windows: { fall: rows.filter(({ label }) => label === 1).length, nonFall: rows.filter(({ label }) => label === 0).length } };
}

function rates(counts) {
  const fallCount = counts.truePositive + counts.missedFall + counts.unscorableFall;
  const adlCount = counts.trueNegative + counts.falsePositive + counts.unscorableAdl;
  const scoredAdl = adlCount - counts.unscorableAdl;
  return {
    recall: fallCount ? counts.truePositive / fallCount : null,
    falseAlertRate: scoredAdl ? counts.falsePositive / scoredAdl : null,
  };
}

function betterPolicy(a, b) {
  const withinLimit = (policy) => policy.falseAlertRate <= MAX_VALIDATION_FALSE_ALERT_RATE;
  const limitPreference = Number(withinLimit(b)) - Number(withinLimit(a));
  if (limitPreference) return limitPreference;
  if (!withinLimit(a)) return a.falseAlertRate - b.falseAlertRate || b.recall - a.recall;
  return b.recall - a.recall || a.falseAlertRate - b.falseAlertRate || b.threshold - a.threshold;
}

function calibrate(training, commit) {
  const candidates = RECIPES.map((recipe) => {
    const folds = TRAIN_SUBJECTS.map((subject) => {
      const fitting = training.filter(({ clip }) => clip.subject !== subject);
      const validation = training.filter(({ clip }) => clip.subject === subject);
      return { model: fit(fitting, commit, recipe).model, validation };
    });
    const policies = THRESHOLDS.map((threshold) => {
      const outcomes = folds.flatMap(({ model, validation }) => validation.map(({ clip, windows }) => (
        evaluate(clip, windows, { ...model, threshold })
      )));
      const counts = countOutcomes(outcomes);
      return { threshold, counts, ...rates(counts) };
    });
    return { recipe, ...policies.sort(betterPolicy)[0] };
  });
  return candidates.sort(betterPolicy);
}

function modelResults(outcomes) {
  const counts = countOutcomes(outcomes);
  return { counts, ...rates(counts), outcomes };
}

function benchmark(clips, v1, v2, dataset, subjects, temporalAnnotations) {
  const windows = clips.map((clip) => ({ clip, windows: clipWindows(clip) }));
  return {
    dataset,
    subjects,
    clipCount: clips.length,
    temporalAnnotations,
    models: {
      v1: modelResults(windows.map(({ clip, windows: frames }) => evaluate(clip, frames, v1))),
      v2: modelResults(windows.map(({ clip, windows: frames }) => evaluate(clip, frames, v2))),
      rule: modelResults(clips.map(compareHeuristic)),
    },
  };
}

const [expandedSource, originalSource, externalSource, out = 'ml'] = process.argv.slice(2);
if (!expandedSource || !originalSource) {
  throw Error('Usage: node ml/train-fall-v2.js <expanded-poses.json> <original-poses.json> [external-poses.json or -] [output-directory]');
}

const [expanded, original, v1] = await Promise.all([
  readFile(expandedSource, 'utf8').then(JSON.parse),
  readFile(originalSource, 'utf8').then(JSON.parse),
  readFile(new URL('./fall-model.json', import.meta.url), 'utf8').then(JSON.parse),
]);
const training = expanded.clips.filter(({ subject }) => TRAIN_SUBJECTS.includes(subject)).map(withWindows);
const validation = calibrate(training, expanded.sourceCommit);
const selected = validation[0];
const fitted = fit(training, expanded.sourceCommit, selected.recipe);
const v2 = {
  ...fitted.model,
  format: 'hackrift-fall-logistic-v2',
  threshold: selected.threshold,
};
const oldHeldOut = original.clips.filter(({ subject }) => subject === TEST_SUBJECT);
const expandedHeldOut = expanded.clips.filter(({ subject }) => subject === TEST_SUBJECT);
if (oldHeldOut.length !== 20 || expandedHeldOut.length <= oldHeldOut.length) {
  throw Error('Expected the original 20 held-out clips and a larger eligible Subject 4 set');
}

const dataset = { name: 'GMDCSA24 v2.1', doi: '10.5281/zenodo.13354453', license: 'CC BY 4.0', sourceCommit: expanded.sourceCommit };
const benchmarks = {
  originalGmdcsa24: benchmark(oldHeldOut, v1, v2, dataset, [TEST_SUBJECT], true),
  expandedGmdcsa24: benchmark(expandedHeldOut, v1, v2, dataset, [TEST_SUBJECT], true),
};

if (externalSource && externalSource !== '-') {
  const external = JSON.parse(await readFile(externalSource, 'utf8'));
  const subjects = [...new Set(external.clips.map(({ subject }) => subject).filter(Number.isInteger))].sort((a, b) => a - b);
  const hasAnnotations = external.clips.some(({ onsetMs }) => onsetMs !== null);
  benchmarks.external = benchmark(external.clips, v1, v2, {
    name: external.dataset, doi: external.doi, license: external.license,
  }, subjects, hasAnnotations);
}

const report = {
  trainSubjects: TRAIN_SUBJECTS,
  trainClips: training.length,
  trainingWindows: fitted.windows,
  datasetFrames: expanded.clips.reduce((sum, { samples }) => sum + samples.length, 0),
  validation: { method: 'Leave one development subject out', maximumFalseAlertRate: MAX_VALIDATION_FALSE_ALERT_RATE, selected, candidates: validation },
  heuristicSourceSha256: createHash('sha256').update(await readFile(new URL('../src/detection.js', import.meta.url))).digest('hex'),
  benchmarks,
};

await Promise.all([
  writeFile(join(out, 'fall-model-v2.json'), `${JSON.stringify(v2, null, 2)}\n`),
  writeFile(join(out, 'fall-evaluation-v2.json'), `${JSON.stringify(report, null, 2)}\n`),
]);
console.log(JSON.stringify({ selected, trainClips: training.length, trainingWindows: fitted.windows, benchmarks: Object.fromEntries(
  Object.entries(benchmarks).map(([key, { models }]) => [key, Object.fromEntries(Object.entries(models).map(([name, { counts }]) => [name, counts]))]),
) }, null, 2));
