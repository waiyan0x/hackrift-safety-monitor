export const FALL_TEMPORAL_WINDOW_MS = 2400;
export const FALL_TEMPORAL_FEATURE_NAMES = Object.freeze([
  'hipDrop', 'shoulderDrop', 'lateHorizontal', 'tiltChange', 'hipAnkleGap', 'lateTorsoHeight',
  'peakJointDescent', 'peakShoulderDescent', 'earlyVertical', 'lateHorizontalDwell',
  'droppedTorsoDwell', 'verticalRecovery', 'sidewaysHipShift', 'lateHipMovement',
  'burstWithTilt', 'dropWithTilt', 'preDropCoherence',
]);

function median(values) {
  const sorted = values.toSorted((a, b) => a - b);
  const center = sorted.length >> 1;
  return sorted.length % 2 ? sorted[center] : (sorted[center - 1] + sorted[center]) / 2;
}

const visible = (point) => point && point[2] >= 0.55 && Number.isFinite(point[0]) && Number.isFinite(point[1]);
const average = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const limited = (value, magnitude = 5) => Math.min(magnitude, Math.max(-magnitude, value));

export function describeFallPose(frame, aspectRatio) {
  const [timestampMs, points] = frame;
  if (!(points?.length >= 4 && points.slice(0, 4).every(visible))) return null;
  const shoulders = average(points[0], points[1]);
  const hips = average(points[2], points[3]);
  const ankles = points.slice(4).filter(visible);
  const ankleY = ankles.length ? median(ankles.map((point) => point[1])) : null;
  const rise = hips[1] - shoulders[1];
  const ratio = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 1;
  const run = ratio * Math.abs(hips[0] - shoulders[0]);
  const torsoLength = Math.hypot(rise, run);
  if (torsoLength < 0.038) return null;
  return { timestampMs, shoulderY: shoulders[1], hipY: hips[1], hipX: ratio * hips[0], ankleY, rise, torsoLength, angle: run / torsoLength };
}

export function summarizeFallTrajectory(window, now) {
  const observed = window.filter(Boolean);
  const first = observed[0];
  const latest = observed.at(-1);
  if (!first || now - first.timestampMs < 875 || now - latest.timestampMs > 280) return null;
  const early = observed.filter(({ timestampMs }) => timestampMs <= Math.min(first.timestampMs + 500, now - 570));
  const late = observed.filter(({ timestampMs }) => timestampMs >= now - 525);
  if (early.length < 2 || late.length < 2) return null;

  const scale = median(early.map(({ torsoLength }) => torsoLength));
  const earlyHip = median(early.map(({ hipY }) => hipY));
  const earlyShoulder = median(early.map(({ shoulderY }) => shoulderY));
  const earlyAngle = median(early.map(({ angle }) => angle));
  const endHip = median(late.map(({ hipY }) => hipY));
  const endShoulder = median(late.map(({ shoulderY }) => shoulderY));
  const endAngle = median(late.map(({ angle }) => angle));
  const earlyAnkles = early.filter(({ ankleY }) => ankleY !== null).map(({ ankleY }) => ankleY);
  const lateAnkles = late.filter(({ ankleY }) => ankleY !== null).map(({ ankleY, hipY }) => ankleY - hipY);
  const estimatedAnkleY = earlyAnkles.length ? median(earlyAnkles) : earlyHip + 1.2 * scale;
  const ankleGap = lateAnkles.length ? median(lateAnkles) : estimatedAnkleY - endHip;
  const hipDrop = (endHip - earlyHip) / scale;
  const shoulderDrop = (endShoulder - earlyShoulder) / scale;

  let peakJoint = 0;
  let peakShoulder = 0;
  let coherence = 0;
  for (let currentIndex = 1; currentIndex < observed.length; currentIndex++) {
    const current = observed[currentIndex];
    for (let previousIndex = currentIndex - 1; previousIndex >= 0; previousIndex--) {
      const previous = observed[previousIndex];
      const elapsed = current.timestampMs - previous.timestampMs;
      if (elapsed > 650) break;
      if (elapsed < 235) continue;
      const hip = (current.hipY - previous.hipY) / scale;
      const shoulder = (current.shoulderY - previous.shoulderY) / scale;
      const joint = Math.min(hip, shoulder);
      peakShoulder = Math.max(peakShoulder, shoulder);
      if (joint > peakJoint) {
        peakJoint = joint;
        coherence = joint / Math.max(hip, shoulder);
      }
    }
  }

  const lateHorizontal = late.filter(({ angle }) => angle >= 0.60).length / late.length;
  const earlyVertical = early.filter(({ rise, torsoLength }) => rise >= 0.72 * torsoLength).length / early.length;
  const droppedDwell = late.filter(({ shoulderY, hipY }) => shoulderY - earlyShoulder > 0.65 * scale && hipY - earlyHip > 0.40 * scale).length / late.length;
  const recovery = (Math.max(...observed.map(({ hipY }) => hipY)) - endHip) / scale;
  const lateMotion = Math.hypot(late.at(-1).hipX - late[0].hipX, late.at(-1).hipY - late[0].hipY) / scale;
  const sideShift = Math.abs(median(late.map(({ hipX }) => hipX)) - median(early.map(({ hipX }) => hipX))) / scale;
  return [limited(hipDrop), limited(shoulderDrop), endAngle, endAngle - earlyAngle, limited(ankleGap / scale),
    limited(median(late.map(({ rise }) => Math.abs(rise))) / scale), limited(peakJoint), limited(peakShoulder), earlyVertical,
    lateHorizontal, droppedDwell, limited(recovery), limited(sideShift), limited(lateMotion), limited(peakJoint * endAngle),
    limited(Math.max(0, hipDrop) * endAngle), coherence];
}

export function predictTemporalFeatures(features, model) {
  const logit = features.reduce((score, feature, index) => (
    score + model.weights[index] * (feature - model.means[index]) / model.scales[index]
  ), model.intercept);
  return 1 / (1 + Math.exp(-logit));
}
