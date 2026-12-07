import './styles.css';
import './accuracy.css';
import fallEvaluation from '../ml/fall-evaluation-v2.json';
import coneEvaluation from '../ml/hazard-evaluation-v2.json' with { type: 'json' };

const fallSets = {
  expandedGmdcsa24: ['GMDCSA24 expanded set', 'from one held-out participant'],
  originalGmdcsa24: ['GMDCSA24 original set', 'from the same held-out participant'],
  external: ['UR Fall external set', 'from a separate staged dataset'],
};

const fallLabels = {
  rule: ['Current fall rule', 'Camera and speaker alerts'],
  v1: ['Trained model V1', 'Video comparison'],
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
const percentFormat = new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 });

function formatMetric(label, count, total) {
  return { label, count, total, rate: total > 0 ? count / total : null };
}

function fallMetrics(counts) {
  const falls = counts.truePositive + counts.missedFall + counts.unscorableFall;
  const scoredActivities = counts.trueNegative + counts.falsePositive;
  return [
    formatMetric('Falls detected', counts.truePositive, falls),
    formatMetric('False alerts on daily activities', counts.falsePositive, scoredActivities),
    formatMetric('Clips classified correctly', counts.truePositive + counts.trueNegative, falls + scoredActivities + counts.unscorableAdl),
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

function renderFallSelection() {
  const set = fallEvaluation.benchmarks[fallSelect.value];
  const [, description] = fallSets[fallSelect.value];
  document.getElementById('fall-test-description').textContent = `${set.clipCount} staged clips ${description}`;
  const cards = Object.entries(fallLabels).map(([key, [title, role]]) => (
    renderCard(title, role, fallMetrics(set.models[key].counts))
  ));
  fallResults.replaceChildren(...cards);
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
renderConeMetrics();
