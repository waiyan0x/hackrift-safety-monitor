import model from '../ml/fall-model-v3.json' with { type: 'json' };
import {
  describeFallPose,
  FALL_TEMPORAL_WINDOW_MS,
  predictTemporalFeatures,
  summarizeFallTrajectory,
} from '../ml/fall-temporal.js';
import { inspectFrame } from './detection.js';

const POSE_INDICES = [11, 12, 23, 24, 27, 28];
const POSE_INTERVAL_MS = 125;
const SCORE_INTERVAL_MS = 250;
const OBSERVATION_GAP_MS = 500;
const UPRIGHT_RECOVERY_MS = 700;
const ALERT_COOLDOWN_MS = 2200;

export function createFallMonitor() {
  let history = [];
  let startTime = null;
  let lastUpdateAt = null;
  let lastPoseAt = null;
  let lastPoseSlot = -1;
  let lastScoreSlot = -1;
  let matches = 0;
  let hasScored = false;
  let latched = false;
  let uprightSince = null;
  let lastAlertAt = -Infinity;

  function clearEvidence() {
    history = [];
    lastPoseAt = null;
    uprightSince = null;
    matches = 0;
  }

  function reset() {
    clearEvidence();
    startTime = null;
    lastUpdateAt = null;
    lastPoseSlot = -1;
    lastScoreSlot = -1;
    hasScored = false;
    latched = false;
    lastAlertAt = -Infinity;
  }

  function update({ pose, timestampMs, aspectRatio = 1 }) {
    if (!Number.isFinite(timestampMs) || timestampMs === lastUpdateAt) return null;
    if (lastUpdateAt !== null && timestampMs < lastUpdateAt) reset();
    if (lastUpdateAt !== null && timestampMs - lastUpdateAt > OBSERVATION_GAP_MS) clearEvidence();
    lastUpdateAt = timestampMs;
    startTime ??= timestampMs;

    // Sample against the source clock rather than waiting a full interval after each observed frame.
    const elapsed = timestampMs - startTime;
    const poseSlot = Math.floor(elapsed / POSE_INTERVAL_MS);
    if (poseSlot === lastPoseSlot) return null;
    lastPoseSlot = poseSlot;

    const points = pose && POSE_INDICES.map((index) => {
      const point = pose[index];
      return point ? [point.x, point.y, point.visibility] : null;
    });
    const observation = describeFallPose([timestampMs, points], aspectRatio);
    if (lastPoseAt !== null && timestampMs - lastPoseAt > OBSERVATION_GAP_MS) clearEvidence();
    if (observation) {
      history.push(observation);
      lastPoseAt = timestampMs;
    }
    history = history.filter((frame) => timestampMs - frame.timestampMs <= FALL_TEMPORAL_WINDOW_MS);

    if (latched) {
      const upright = observation && inspectFrame({ objects: [], pose }, aspectRatio).posture === 'upright';
      if (!upright) uprightSince = null;
      else uprightSince ??= timestampMs;
      if (uprightSince === null || timestampMs - uprightSince < UPRIGHT_RECOVERY_MS) return null;

      // Keep the newly observed upright baseline and discard evidence from the prior incident.
      history = history.filter((frame) => frame.timestampMs >= uprightSince);
      uprightSince = null;
      latched = false;
    }

    const scoreSlot = Math.floor(elapsed / SCORE_INTERVAL_MS);
    if (scoreSlot === lastScoreSlot) return null;
    if (scoreSlot > lastScoreSlot + 1) matches = 0;
    lastScoreSlot = scoreSlot;

    const features = summarizeFallTrajectory(history, timestampMs);
    if (features) hasScored = true;
    const match = features && predictTemporalFeatures(features, model) >= model.threshold;
    matches = match ? matches + 1 : 0;
    if (matches < model.requiredMatches || timestampMs - lastAlertAt < ALERT_COOLDOWN_MS) return null;

    latched = true;
    lastAlertAt = timestampMs;
    matches = 0;
    return { type: 'fall', title: 'Possible fall', detail: 'The trained fall model flagged this movement for review.' };
  }

  return {
    update,
    reset,
    get hasScored() {
      return hasScored;
    },
  };
}
