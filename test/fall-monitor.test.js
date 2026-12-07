import assert from 'node:assert/strict';
import test from 'node:test';
import { createFallMonitor } from '../src/fall-monitor.js';

const standing = [[.5, .24], [.5, .48], [.5, .86]];
const down = [[.29, .84], [.52, .86], [.74, .89]];
const seated = [[.5, .44], [.5, .68], [.57, .86]];

function poseBetween(start, end, progress) {
  const pose = Array(33).fill(null);
  [[11, 12], [23, 24], [27, 28]].forEach(([left, right], index) => {
    const [x, y] = start[index].map((value, axis) => (
      value + (end[index][axis] - value) * progress
    ));
    pose[left] = { x: x - .02, y, visibility: 1 };
    pose[right] = { x: x + .02, y, visibility: 1 };
  });
  return pose;
}

function fallPose(elapsed) {
  const progress = Math.max(0, Math.min(1, (elapsed - 1500) / 350));
  return poseBetween(standing, down, progress);
}

function collectAlerts(monitor, { start = 0, end = 3500, interval = 125, poseAt = fallPose, repeat = false } = {}) {
  const alerts = [];
  for (let timestampMs = start; timestampMs <= end; timestampMs += interval) {
    const input = { timestampMs, pose: poseAt(timestampMs), aspectRatio: 1 };
    const alert = monitor.update(input);
    if (alert) alerts.push({ timestampMs, alert });
    if (repeat) assert.equal(monitor.update(input), null);
  }
  return alerts;
}

test('the saved V3 weights flag a quick fall and leave a gradual sit unflagged', () => {
  const monitor = createFallMonitor();
  assert.equal(monitor.hasScored, false);
  const alerts = collectAlerts(monitor);
  assert.equal(alerts.length, 1);
  assert.ok(alerts[0].timestampMs >= 2000);
  assert.equal(alerts[0].alert.type, 'fall');
  assert.equal(monitor.hasScored, true);

  monitor.reset();
  assert.equal(monitor.hasScored, false);
  const normal = collectAlerts(monitor, {
    poseAt: (elapsed) => poseBetween(standing, seated, Math.max(0, Math.min(1, (elapsed - 1200) / 1000))),
  });
  assert.deepEqual(normal, []);
});

test('jitter and duplicate timestamps still produce one alert at the anchored cadence', () => {
  const alerts = collectAlerts(createFallMonitor(), { interval: 105, repeat: true, end: 6000 });
  assert.equal(alerts.length, 1);
  assert.ok(alerts[0].timestampMs >= 2000 && alerts[0].timestampMs < 2750);
});

test('a new alert requires sustained standing after the prior incident', () => {
  const monitor = createFallMonitor();
  assert.equal(collectAlerts(monitor).length, 1);
  assert.deepEqual(collectAlerts(monitor, {
    start: 3625,
    end: 4125,
    poseAt: () => poseBetween(standing, standing, 0),
  }), []);
  assert.deepEqual(collectAlerts(monitor, { start: 4250, end: 6500, poseAt: () => fallPose(3000) }), []);
  const second = collectAlerts(monitor, { start: 6625, end: 10125, poseAt: (time) => fallPose(time - 6625) });
  assert.equal(second.length, 1);
});

test('camera gaps and absent pose observations discard partial evidence', () => {
  const monitor = createFallMonitor();
  assert.deepEqual(collectAlerts(monitor, { end: 1750 }), []);
  assert.deepEqual(collectAlerts(monitor, { start: 2500, end: 5000 }), []);

  monitor.reset();
  assert.deepEqual(collectAlerts(monitor, { end: 1625 }), []);
  assert.deepEqual(collectAlerts(monitor, { start: 1750, end: 2500, poseAt: () => null }), []);
  assert.deepEqual(collectAlerts(monitor, { start: 2625, end: 5000 }), []);
});

test('a brief tracking lapse uses the learned feature window\'s recent pose evidence', () => {
  const monitor = createFallMonitor();
  const alerts = collectAlerts(monitor, {
    poseAt: (timestampMs) => timestampMs === 2000 ? null : fallPose(timestampMs),
  });
  assert.equal(alerts[0]?.timestampMs, 2000);
});

test('a rewind and a reset start independent timelines', () => {
  const monitor = createFallMonitor();
  assert.equal(collectAlerts(monitor).length, 1);
  assert.equal(collectAlerts(monitor).length, 1);
  monitor.reset();
  assert.equal(collectAlerts(monitor, { start: 4000, end: 7500, poseAt: (time) => fallPose(time - 4000) }).length, 1);
});
