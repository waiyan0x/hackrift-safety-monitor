import './styles.css';
import './accuracy.css';
import fallEvaluation from '../ml/fall-evaluation-v3.json' with { type: 'json' };
import coneEvaluation from '../ml/hazard-evaluation-v2.json' with { type: 'json' };

const fallSets = {
  expandedGmdcsa24: ['GMDCSA24 expanded set', 'from one held-out participant'],
  originalGmdcsa24: ['GMDCSA24 original set', 'from the same held-out participant'],
  external: ['UR Fall external set', 'from a separate staged dataset'],
  externalFresh: ['UR Fall fresh clips', 'from the additional staged test split'],
  edfHeldOut: ['EDF held-out participant', 'from one held-out EDF participant'],
};

const fallLabels = {
  rule: ['Current fall rule', 'Camera and speaker alerts'],
  v2: ['Trained model V2', 'Offline evaluation'],
};

const coneLabels = {
  browserCandidate: ['Fine-tuned model in Chrome', 'Camera, Video, and Photo'],
  candidate: ['Fine-tuned reference', 'Offline evaluation'],
  baseline: ['Model trained from scratch', 'Offline baseline'],
};

const cardTemplate = document.getElementById('evaluation-card');
const fallSelect = document.getElementById('fall-test-set');
const fallResults = document.getElementById('fall-metrics');
const fallCoverage = document.getElementById('fall-coverage');
const percentFormat = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 });
const changeFormat = new Intl.NumberFormat('en', { signDisplay: 'exceptZero' });

function formatMetric(label, count, total) {
  return { label, count, total, rate: total > 0 ? count / total : null };
}

function fallMetrics(counts) {
  const falls = counts.truePositive + counts.missedFall + counts.unscorableFall;
  const activities = counts.trueNegative + counts.falsePositive + counts.unscorableAdl;
  return [
    formatMetric('Falls detected', counts.truePositive, falls),
    formatMetric('False alerts on daily activities', counts.falsePositive, activities),
    formatMetric('Clips classified correctly', counts.truePositive + counts.trueNegative, falls + activities),
  ];
}

function renderCard(title, role, metrics) {
  const card = cardTemplate.content.cloneNode(true);
  card.querySelector('h3').textContent = title;
  card.querySelector('.evaluation-role').textContent = role;
  const list = card.querySelector('dl');

  for (const metric of metrics) {
    const row = document.createElement('div');
    row.className = 'evaluation-metric';
    const label = document.createElement('dt');
    label.textContent = metric.label;
    const value = document.createElement('dd');
    value.textContent = metric.rate === null
      ? 'Unavailable'
      : `${metric.count}/${metric.total} · ${percentFormat.format(metric.rate)}`;
    row.append(label, value);
    if (metric.rate !== null) {
      const meter = document.createElement('meter');
      meter.value = metric.rate;
      meter.setAttribute('aria-hidden', 'true');
      row.append(meter);
    }
    list.append(row);
  }
  return card;
}

function renderFallUpgrade(before, after) {
  const beforeMetrics = fallMetrics(before);
  const afterMetrics = fallMetrics(after);
  const rows = beforeMetrics.slice(0, 2).map((beforeMetric, index) => {
    const afterMetric = afterMetrics[index];
    const row = document.createElement('tr');
    const label = document.createElement('th');
    label.scope = 'row';
    label.textContent = beforeMetric.label;
    row.append(label);

    for (const metric of [beforeMetric, afterMetric]) {
      const cell = row.insertCell();
      if (metric.rate === null) {
        cell.textContent = '—';
        cell.setAttribute('aria-label', 'No clips for this metric');
        continue;
      }
      cell.textContent = `${metric.count}/${metric.total}`;
      const rate = document.createElement('span');
      rate.className = 'fall-rate';
      rate.textContent = percentFormat.format(metric.rate);
      cell.append(rate);
    }
    const change = row.insertCell();
    change.textContent = beforeMetric.total > 0 && beforeMetric.total === afterMetric.total
      ? changeFormat.format(afterMetric.count - beforeMetric.count)
      : '—';
    return row;
  });
  document.getElementById('fall-comparison-rows').replaceChildren(...rows);

  const missingBefore = before.unscorableFall + before.unscorableAdl;
  const missingAfter = after.unscorableFall + after.unscorableAdl;
  fallCoverage.hidden = missingBefore === 0 && missingAfter === 0;
  fallCoverage.textContent = `Clips with insufficient pose evidence · V1 ${missingBefore}, V3 ${missingAfter}.`;
}

function renderFallSelection() {
  const set = fallEvaluation.benchmarks[fallSelect.value];
  const [, description] = fallSets[fallSelect.value];
  document.getElementById('fall-test-description').textContent = `${set.clipCount} staged clips ${description}`;
  document.getElementById('fall-method').textContent = set.temporalAnnotations
    ? 'First alerts are checked against the timing of staged falls. Performance on campus cameras is still unmeasured.'
    : 'Results are scored per staged clip. Performance on campus cameras is still unmeasured.';
  renderFallUpgrade(set.models.v1.counts, set.models.v3.counts);
  const cards = Object.entries(fallLabels).map(([key, [title, role]]) => (
    renderCard(title, role, fallMetrics(set.models[key].counts))
  ));
  fallResults.replaceChildren(...cards);
}

function renderFallOverview() {
  const highlights = [
    ['externalFresh', 'the additional UR Fall clips'],
    ['expandedGmdcsa24', 'the expanded GMDCSA24 set'],
  ].flatMap(([key, name]) => {
    const set = fallEvaluation.benchmarks[key];
    if (!set) return [];
    const change = set.models.v3.counts.truePositive - set.models.v1.counts.truePositive;
    if (change === 0) return [];
    const count = Math.abs(change);
    return [`${count} ${change > 0 ? 'more' : 'fewer'} ${count === 1 ? 'fall' : 'falls'} on ${name}`];
  });
  const overview = document.getElementById('fall-overview');
  overview.hidden = highlights.length === 0;
  if (highlights.length) overview.textContent = `V3 detected ${highlights.join(' and ')}.`;
  document.getElementById('fall-runtime').textContent = fallEvaluation.videoModel === 'v3'
    ? 'Video playback uses V3. The current rule controls camera and speaker alerts.'
    : 'V3 results are from offline tests. Video playback uses V1. The current rule controls camera and speaker alerts.';
}

function renderConeMetrics() {
  document.getElementById('hazard-test-description').textContent = `${coneEvaluation.testedImages} held-out photos, including ${coneEvaluation.positiveImages} with a labelled cone`;
  const cards = Object.entries(coneLabels).map(([key, [title, role]]) => {
    const { correct, falsePredictions, missed } = coneEvaluation[key];
    return renderCard(title, role, [
      formatMetric('Correct cone predictions', correct, correct + falsePredictions),
      formatMetric('Labelled cones found', correct, correct + missed),
    ]);
  });
  document.getElementById('hazard-metrics').replaceChildren(...cards);
}

for (const [key, [name]] of Object.entries(fallSets)) {
  if (fallEvaluation.benchmarks[key]) fallSelect.add(new Option(name, key));
}
fallSelect.addEventListener('change', renderFallSelection);
renderFallSelection();
renderFallOverview();
renderConeMetrics();
