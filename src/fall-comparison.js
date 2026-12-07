import { FALL_WINDOW_MS, predictFallWindow } from './fall-model.js';

const SCORE_INTERVAL_MS = 250;
const MAX_SCORE_GAP_MS = 500;
const REQUIRED_MATCHES = 2;

export function createFallComparison(model) {
  const history = [];
  let lastScoreAt = -Infinity;
  let consecutiveMatches = 0;
  let scoredWindows = 0;
  let matchTime = null;

  return {
    update(sample) {
      if (matchTime !== null) return { matchTime, scoredWindows };
      const now = sample.timestampMs;
      history.push(sample);
      while (history[0].timestampMs < now - FALL_WINDOW_MS) history.shift();
      if (now - lastScoreAt < SCORE_INTERVAL_MS) return { matchTime, scoredWindows };

      if (now - lastScoreAt > MAX_SCORE_GAP_MS) consecutiveMatches = 0;
      lastScoreAt = now;
      const score = predictFallWindow(history, model);
      if (score !== null) scoredWindows++;
      consecutiveMatches = score !== null && score >= model.threshold ? consecutiveMatches + 1 : 0;
      if (consecutiveMatches >= REQUIRED_MATCHES) matchTime = now;
      return { matchTime, scoredWindows };
    },
  };
}
