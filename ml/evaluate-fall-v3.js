import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { evaluateTemporalClip, temporalWindows } from './fall-v3-clips.js';
import { clipWindows, compareHeuristic, countOutcomes, evaluate } from './train-fall-model.js';

const [expandedPath, originalPath, urPath, newUrPath, edfPath, output = 'ml/fall-evaluation-v3.json'] = process.argv.slice(2);
if (!edfPath) {
  throw new Error('Usage: node ml/evaluate-fall-v3.js <expanded GMD> <original GMD> <original UR> <additional UR> <EDF holdout> [output]');
}

const readJson = (path) => readFile(path, 'utf8').then(JSON.parse);
const [v1, v2, v3Source, previous] = await Promise.all([
  readJson(new URL('./fall-model.json', import.meta.url)),
  readJson(new URL('./fall-model-v2.json', import.meta.url)),
  readFile(new URL('./fall-model-v3.json', import.meta.url), 'utf8'),
  readJson(new URL('./fall-evaluation-v2.json', import.meta.url)),
]);
const v3 = JSON.parse(v3Source);
const [expanded, original, ur, fresh, edf] = await Promise.all(
  [expandedPath, originalPath, urPath, newUrPath, edfPath].map(readJson),
);

const urOriginalPaths = new Set(ur.clips.map(({ path }) => path));
if (fresh.clips.some(({ path }) => urOriginalPaths.has(path)) || edf.clips.some(({ subject }) => subject !== 5)) {
  throw new Error('Expected disjoint UR sets and EDF subject 5 only');
}

function benchmark(clips, dataset, subjects) {
  const outcomes = { v1: [], v2: [], v3: [], rule: [] };
  for (const clip of clips) {
    const windows = clipWindows(clip);
    outcomes.v1.push(evaluate(clip, windows, v1));
    outcomes.v2.push(evaluate(clip, windows, v2));
    outcomes.v3.push(evaluateTemporalClip(clip, temporalWindows(clip), v3));
    outcomes.rule.push(compareHeuristic(clip));
  }

  return {
    clipCount: clips.length,
    dataset,
    subjects,
    temporalAnnotations: true,
    models: Object.fromEntries(Object.entries(outcomes).map(([name, results]) => [name, { counts: countOutcomes(results) }])),
  };
}

const gmdDataset = previous.benchmarks.expandedGmdcsa24.dataset;
const urDataset = previous.benchmarks.external.dataset;
const benchmarks = {
  expandedGmdcsa24: benchmark(expanded.clips.filter(({ subject }) => subject === 4), gmdDataset, [4]),
  originalGmdcsa24: benchmark(original.clips.filter(({ subject }) => subject === 4), gmdDataset, [4]),
  external: benchmark(ur.clips, urDataset, []),
  externalFresh: benchmark(fresh.clips, urDataset, []),
  edfHeldOut: benchmark(edf.clips, { name: 'EDF', doi: '10.5281/zenodo.15494102' }, [5]),
};
const report = {
  videoModel: 'v1',
  candidateModelSha256: createHash('sha256').update(v3Source).digest('hex'),
  benchmarks,
};
await writeFile(output, `${JSON.stringify(report, null, 2)}\n`);
