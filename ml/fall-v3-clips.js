import {
  describeFallPose, FALL_TEMPORAL_WINDOW_MS, predictTemporalFeatures, summarizeFallTrajectory,
} from './fall-temporal.js';
import { outcomeForAlert } from './train-fall-model.js';

export function temporalWindows(clip) {
  const descriptors = clip.samples.map((frame) => describeFallPose(frame, clip.aspectRatio));
  const windows = [];
  let start = 0;
  // The extractor samples at 8 Hz. Score the same nominal 250 ms steps as V1.
  for (let index = 0; index < clip.samples.length; index += 2) {
    const [timestampMs] = clip.samples[index];
    while (clip.samples[start][0] < timestampMs - FALL_TEMPORAL_WINDOW_MS) start++;
    const features = summarizeFallTrajectory(descriptors.slice(start, index + 1), timestampMs);
    windows.push({ timestampMs, features });
  }
  return windows;
}

export function evaluateTemporalClip(clip, windows, model) {
  let firstAlertMs = null;
  let matches = 0;
  let scoredWindows = 0;
  for (const { timestampMs, features } of windows) {
    const score = features ? predictTemporalFeatures(features, model) : null;
    if (score !== null) scoredWindows++;
    matches = score !== null && score >= model.threshold ? matches + 1 : 0;
    if (firstAlertMs === null && matches >= model.requiredMatches) firstAlertMs = timestampMs;
  }
  return {
    path: clip.path, class: clip.class, onsetMs: clip.onsetMs, firstAlertMs, scoredWindows,
    outcome: outcomeForAlert(clip, firstAlertMs, scoredWindows),
  };
}
