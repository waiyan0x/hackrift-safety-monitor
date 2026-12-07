import evaluation from '../ml/hazard-evaluation-v2.json' with { type: 'json' };

const HAZARD_LABELS = new Set(['chair', 'suitcase', 'backpack', 'bicycle', 'car', 'truck', 'bus', 'motorcycle', 'traffic cone']);
const MIN_OBJECT_CONFIDENCE = 0.55;
export const TRAFFIC_CONE_MIN_SCORE = evaluation.browserCandidate.threshold;
const HAZARD_DWELL_MS = 500;
const HAZARD_CLEAR_MS = 900;
const HAZARD_COOLDOWN_MS = 2000;
const MAX_CONTACT_SHIFT = 0.15;

const MIN_LANDMARK_VISIBILITY = 0.65;
const MIN_UPRIGHT_MS = 120;
const MAX_DROP_TIME_MS = 1200;
const DOWN_DWELL_MS = 650;
const FALL_REARM_UPRIGHT_MS = 700;
const FALL_COOLDOWN_MS = 2200;
const MAX_OBSERVATION_GAP_MS = 750;
const MAX_BRIEF_POSE_GAP_MS = 300;

function findHazard(objects, previous) {
  let best = null;
  let closestMatch = null;
  let closestDistance = MAX_CONTACT_SHIFT;

  for (const box of objects) {
    const minimum = box.label === 'traffic cone' ? TRAFFIC_CONE_MIN_SCORE : MIN_OBJECT_CONFIDENCE;
    if (!HAZARD_LABELS.has(box.label) || !Number.isFinite(box.score) || box.score < minimum) continue;
    if (box.width <= 0 || box.height <= 0) continue;

    // The bottom center helps match the same object across consecutive frames.
    const x = box.x + box.width / 2;
    const y = box.y + box.height;
    if (!Number.isFinite(x) || !Number.isFinite(y) || x < 0 || x > 1 || y < 0 || y > 1) continue;

    const contact = { label: box.label, score: box.score, x, y };
    if (best === null || box.score > best.score) best = contact;
    if (previous?.label === contact.label) {
      const distance = Math.hypot(x - previous.x, y - previous.y);
      if (distance < closestDistance) {
        closestMatch = contact;
        closestDistance = distance;
      }
    }
  }

  if (closestMatch) return { ...closestMatch, since: previous.since };
  return best;
}

function visiblePoint(point) {
  return point && Number.isFinite(point.x) && Number.isFinite(point.y) && point.visibility >= MIN_LANDMARK_VISIBILITY;
}

function midpoint(left, right) {
  if (!visiblePoint(left) || !visiblePoint(right)) return null;
  return { x: (left.x + right.x) / 2, y: (left.y + right.y) / 2 };
}

function measurePose(pose, aspectRatio) {
  if (!pose) return null;
  const shoulders = midpoint(pose[11], pose[12]);
  const hips = midpoint(pose[23], pose[24]);
  // From the side, one leg can cover the other. One visible ankle still gives a height reference.
  const ankles = midpoint(pose[27], pose[28]) ?? [pose[27], pose[28]].find(visiblePoint);
  if (!shoulders || !hips || !ankles) return null;

  return {
    shoulderY: shoulders.y,
    hipY: hips.y,
    ankleY: ankles.y,
    torsoRise: hips.y - shoulders.y,
    torsoRun: Math.abs(hips.x - shoulders.x) * aspectRatio,
  };
}

function isUpright(pose) {
  return pose.torsoRise >= 0.07 && pose.torsoRise >= pose.torsoRun * 1.2 &&
    pose.ankleY - pose.hipY >= pose.torsoRise * 0.9;
}

export function inspectFrame({ objects, pose }, aspectRatio = 1) {
  const candidate = findHazard(objects, null);
  const geometry = measurePose(pose, aspectRatio);
  let posture = pose ? 'unclear' : 'unavailable';
  if (geometry && isUpright(geometry)) posture = 'upright';
  else if (geometry && geometry.torsoRun >= 0.07 &&
      Math.abs(geometry.torsoRise) <= geometry.torsoRun * 0.8 &&
      Math.abs(geometry.ankleY - geometry.hipY) <= 0.08) posture = 'low';
  return { obstruction: candidate?.label ?? null, posture };
}

function isDownFrom(pose, upright) {
  // Both hip and shoulder centers must drop relative to the same upright reference.
  // A low, nearly horizontal torso close to ankle height helps suppress normal bending and sitting.
  return Math.abs(pose.torsoRise) <= pose.torsoRun * 0.8 &&
    pose.hipY - upright.hipY >= Math.max(0.06, upright.torsoRise * 0.7) &&
    pose.shoulderY - upright.shoulderY >= Math.max(0.09, upright.torsoRise) &&
    Math.abs(pose.ankleY - pose.hipY) <= Math.max(0.06, upright.torsoRise * 0.55);
}

export function createSafetyMonitor() {
  let lastSampleAt = null;
  let hazardCandidate = null;
  let hazardClearSince = null;
  let hazardLatched = false;
  let lastHazardAlertAt = -Infinity;
  let uprightSince = null;
  let uprightReference = null;
  let poseMissingSince = null;
  let downSince = null;
  let fallLatched = false;
  let lastFallAlertAt = -Infinity;

  function clearFallEvidence() {
    uprightSince = null;
    uprightReference = null;
    poseMissingSince = null;
    downSince = null;
  }

  function clearObservationEvidence() {
    hazardCandidate = null;
    hazardClearSince = null;
    clearFallEvidence();
  }

  function checkHazard(objects, time) {
    const contact = findHazard(objects, hazardCandidate);
    if (!contact) {
      hazardCandidate = null;
      hazardClearSince ??= time;
      if (time - hazardClearSince >= HAZARD_CLEAR_MS) hazardLatched = false;
      return null;
    }

    hazardClearSince = null;
    hazardCandidate = { ...contact, since: contact.since ?? time };
    if (hazardLatched || time - lastHazardAlertAt < HAZARD_COOLDOWN_MS || time - hazardCandidate.since < HAZARD_DWELL_MS) return null;

    hazardLatched = true;
    lastHazardAlertAt = time;
    return { type: 'hazard', title: 'Possible obstruction', detail: `Detected ${contact.label} in the frame.` };
  }

  function checkFall(landmarks, time, aspectRatio) {
    const pose = measurePose(landmarks, aspectRatio);
    if (!pose) {
      uprightSince = null;
      poseMissingSince ??= time;
      // A brief dropout during movement can retain the starting posture. It cannot prove time spent down.
      if (downSince !== null || time - poseMissingSince >= MAX_BRIEF_POSE_GAP_MS) clearFallEvidence();
      return null;
    }

    if (poseMissingSince !== null && time - poseMissingSince >= MAX_BRIEF_POSE_GAP_MS) clearFallEvidence();
    poseMissingSince = null;

    if (isUpright(pose)) {
      downSince = null;
      uprightSince ??= time;
      if (time - uprightSince >= MIN_UPRIGHT_MS) uprightReference = { ...pose, time };
      if (time - uprightSince >= FALL_REARM_UPRIGHT_MS) fallLatched = false;
      return null;
    }

    uprightSince = null;
    if (!uprightReference || !isDownFrom(pose, uprightReference)) {
      downSince = null;
      return null;
    }
    if (downSince === null && time - uprightReference.time > MAX_DROP_TIME_MS) return null;

    downSince ??= time;
    if (fallLatched || time - lastFallAlertAt < FALL_COOLDOWN_MS || time - downSince < DOWN_DWELL_MS) return null;

    fallLatched = true;
    lastFallAlertAt = time;
    return { type: 'fall', title: 'Possible fall', detail: 'A rapid posture change was followed by a sustained low posture.' };
  }

  return {
    update({ objects = [], pose = null }, timestampMs, aspectRatio = 1) {
      if (!Number.isFinite(timestampMs) || (lastSampleAt !== null && timestampMs < lastSampleAt)) return [];
      // Time without samples cannot count toward a sustained alert or recovery.
      if (lastSampleAt !== null && timestampMs - lastSampleAt > MAX_OBSERVATION_GAP_MS) clearObservationEvidence();
      lastSampleAt = timestampMs;

      const ratio = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 1;
      const hazard = checkHazard(objects, timestampMs);
      const fall = checkFall(pose, timestampMs, ratio);
      return [hazard, fall].filter(Boolean);
    },

    reset() {
      clearObservationEvidence();
      lastSampleAt = null;
      hazardLatched = false;
      lastHazardAlertAt = -Infinity;
      fallLatched = false;
      lastFallAlertAt = -Infinity;
    },
  };
}
