export const FALL_WINDOW_MS = 2000;
export const FALL_FEATURE_NAMES = Object.freeze([
  'hipDrop', 'shoulderDrop', 'lateTorsoHorizontal', 'torsoTiltChange',
  'lateHipToAnkle', 'lateTorsoHeight', 'peakHipDropSpeed',
]);

const MIN_VISIBILITY = 0.55;
const MIN_HISTORY_MS = 875;
const END_GROUP_MS = 450;
const MAX_CURRENT_POSE_AGE_MS = 300;

function visible(point) {
  return point && Number.isFinite(point.x) && Number.isFinite(point.y) && point.visibility >= MIN_VISIBILITY;
}

function midpoint(left, right) {
  if (!visible(left) || !visible(right)) return null;
  return { x: (left.x + right.x) / 2, y: (left.y + right.y) / 2 };
}

function describePose({ pose, aspectRatio = 1, timestampMs }) {
  if (!pose) return null;
  const shoulders = midpoint(pose[11], pose[12]);
  const hips = midpoint(pose[23], pose[24]);
  if (!shoulders || !hips) return null;

  const ankle = midpoint(pose[27], pose[28]) ?? [pose[27], pose[28]].find(visible);
  const ratio = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 1;
  const torsoRun = Math.abs(hips.x - shoulders.x) * ratio;
  const torsoRise = hips.y - shoulders.y;
  const torsoLength = Math.hypot(torsoRun, torsoRise);
  if (torsoLength < 0.035) return null;

  return {
    timestampMs,
    shoulderY: shoulders.y,
    hipY: hips.y,
    ankleY: ankle?.y,
    torsoRise,
    torsoLength,
    torsoHorizontal: torsoRun / torsoLength,
  };
}

function median(values) {
  const sorted = values.toSorted((a, b) => a - b);
  return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
}

function peakDescent(samples, scale) {
  let peak = 0;
  for (let index = 1; index < samples.length; index += 1) {
    const previous = samples[index - 1];
    const current = samples[index];
    const elapsed = current.timestampMs - previous.timestampMs;
    if (elapsed >= 65 && elapsed <= 360) peak = Math.max(peak, (current.hipY - previous.hipY) * 1000 / (scale * elapsed));
  }
  return Math.min(peak, 6);
}

export function summarizeFallWindow(samples) {
  const now = samples.at(-1)?.timestampMs;
  if (!Number.isFinite(now)) return null;

  const observed = samples.filter(({ timestampMs }) => timestampMs >= now - FALL_WINDOW_MS && timestampMs <= now)
    .map(describePose).filter(Boolean);
  const first = observed[0];
  const last = observed.at(-1);
  if (!first || now - first.timestampMs < MIN_HISTORY_MS || now - last.timestampMs > MAX_CURRENT_POSE_AGE_MS) return null;

  const early = observed.filter(({ timestampMs }) => timestampMs <= Math.min(first.timestampMs + END_GROUP_MS, now - 550));
  const late = observed.filter(({ timestampMs }) => timestampMs >= now - END_GROUP_MS);
  if (early.length < 2 || late.length < 2) return null;

  const scale = median(early.map(({ torsoLength }) => torsoLength));
  const lateAngles = median(late.map(({ torsoHorizontal }) => torsoHorizontal));
  const lateAnkleGaps = late.filter(({ ankleY }) => Number.isFinite(ankleY)).map(({ ankleY, hipY }) => ankleY - hipY);
  const earlyAnkles = early.flatMap(({ ankleY }) => Number.isFinite(ankleY) ? [ankleY] : []);
  const lateHipY = median(late.map(({ hipY }) => hipY));
  const estimatedAnkleY = earlyAnkles.length > 0 ? median(earlyAnkles) : median(early.map(({ hipY }) => hipY)) + 1.2 * scale;
  const ankleGap = lateAnkleGaps.length > 0 ? median(lateAnkleGaps) : estimatedAnkleY - lateHipY;
  const limited = (value) => Math.max(-4, Math.min(4, value));

  return [
    limited((lateHipY - median(early.map(({ hipY }) => hipY))) / scale),
    limited((median(late.map(({ shoulderY }) => shoulderY)) - median(early.map(({ shoulderY }) => shoulderY))) / scale),
    lateAngles,
    lateAngles - median(early.map(({ torsoHorizontal }) => torsoHorizontal)),
    limited(ankleGap / scale),
    limited(median(late.map(({ torsoRise }) => Math.abs(torsoRise))) / scale),
    peakDescent(observed, scale),
  ];
}

export function predictFallFeatures(features, model) {
  if (features.length !== FALL_FEATURE_NAMES.length || model.featureNames.length !== FALL_FEATURE_NAMES.length ||
      model.featureNames.some((name, index) => name !== FALL_FEATURE_NAMES[index])) {
    throw new Error('Fall model feature schema does not match the pose window');
  }

  const logit = features.reduce((sum, feature, index) => (
    sum + model.coefficients[index] * (feature - model.means[index]) / model.scales[index]
  ), model.intercept);
  return 1 / (1 + Math.exp(-logit));
}

export function predictFallWindow(samples, model) {
  const features = summarizeFallWindow(samples);
  return features ? predictFallFeatures(features, model) : null;
}
