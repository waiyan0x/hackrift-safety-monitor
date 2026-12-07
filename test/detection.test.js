import assert from 'node:assert/strict';
import test from 'node:test';
import { createSafetyMonitor, inspectFrame } from '../src/detection.js';

const chair = { label: 'chair', score: 0.92, x: 0.43, y: 0.60, width: 0.15, height: 0.21 };

function poseFrom({ shoulders, hips, ankles }, visibility = 0.95) {
  const pose = Array(33).fill(null);
  for (const [indices, [x, y]] of [
    [[11, 12], shoulders],
    [[23, 24], hips],
    [[27, 28], ankles],
  ]) {
    pose[indices[0]] = { x: x - 0.02, y, visibility };
    pose[indices[1]] = { x: x + 0.02, y, visibility };
  }
  return pose;
}

const upright = poseFrom({ shoulders: [0.50, 0.27], hips: [0.50, 0.49], ankles: [0.50, 0.86] });
const down = poseFrom({ shoulders: [0.31, 0.83], hips: [0.47, 0.85], ankles: [0.67, 0.86] });
const sitting = poseFrom({ shoulders: [0.44, 0.52], hips: [0.46, 0.71], ankles: [0.64, 0.86] });
const bent = poseFrom({ shoulders: [0.38, 0.67], hips: [0.50, 0.53], ankles: [0.51, 0.86] });

test('still image checks the entire frame and describes posture without a fall event', () => {
  const topLeftChair = { ...chair, x: 0.02, y: 0.03 };
  assert.deepEqual(inspectFrame({ objects: [topLeftChair], pose: down }, 16 / 9), { obstruction: 'chair', posture: 'low' });
  assert.deepEqual(inspectFrame({ objects: [], pose: down }, 16 / 9), { obstruction: null, posture: 'low' });
});

function objectFrames(monitor, times, objects = [chair]) {
  return times.flatMap((time) => monitor.update({ objects, pose: null }, time));
}

function poseFrames(monitor, times, pose) {
  return times.flatMap((time) => monitor.update({ objects: [], pose }, time, 16 / 9));
}

test('a sustained obstruction near either edge of the full frame emits one hazard', () => {
  for (const position of [{ x: 0, y: 0 }, { x: 0.85, y: 0.79 }]) {
    const monitor = createSafetyMonitor();
    const objects = [{ ...chair, ...position }];
    assert.deepEqual(objectFrames(monitor, [0, 250], objects), []);
    const events = objectFrames(monitor, [550], objects);
    assert.deepEqual(events.map(({ type }) => type), ['hazard']);
    assert.match(events[0].detail, /chair/i);
    assert.deepEqual(objectFrames(monitor, [800, 1300, 1800, 2300, 2800, 3300], objects), []);
  }
});

test('invalid geometry, weak detections, and unlisted classes do not trigger hazards', () => {
  const monitor = createSafetyMonitor();
  const outsideFrame = { ...chair, x: 1.15 };
  const emptyBox = { ...chair, height: 0 };
  const weakDetection = { ...chair, score: 0.25 };
  const unrelatedClass = { ...chair, label: 'cup' };
  assert.deepEqual(objectFrames(monitor, [0, 300, 600, 900], [outsideFrame, emptyBox, weakDetection, unrelatedClass]), []);
});

test('cones use their calibrated cutoff in both photos and sustained hazards', () => {
  const cone = { ...chair, label: 'traffic cone', score: 0.42 };
  assert.equal(inspectFrame({ objects: [cone] }).obstruction, 'traffic cone');
  assert.equal(inspectFrame({ objects: [{ ...cone, score: 0.39 }] }).obstruction, null);
  const [alert] = objectFrames(createSafetyMonitor(), [0, 250, 500], [cone]);
  assert.equal(alert.detail, 'Detected traffic cone in the frame.');
});

test('hazard monitor rearms after sustained clear frames', () => {
  const monitor = createSafetyMonitor();
  assert.deepEqual(objectFrames(monitor, [0, 250, 550]).map(({ type }) => type), ['hazard']);
  assert.deepEqual(objectFrames(monitor, [750], []), []);
  assert.deepEqual(objectFrames(monitor, [1000, 1500, 2000]), []);
  assert.deepEqual(objectFrames(monitor, [2250, 2750, 3250], []), []);
  assert.deepEqual(objectFrames(monitor, [3500, 3800, 4100]).map(({ type }) => type), ['hazard']);
});

test('a second obstruction that appears during cooldown can alert after cooldown ends', () => {
  const monitor = createSafetyMonitor();
  assert.deepEqual(objectFrames(monitor, [0, 250, 550]).map(({ type }) => type), ['hazard']);
  assert.deepEqual(objectFrames(monitor, [700, 1100, 1600], []), []);
  assert.deepEqual(objectFrames(monitor, [1800, 2200, 2450]), []);
  assert.deepEqual(objectFrames(monitor, [2600]).map(({ type }) => type), ['hazard']);
});

test('hazard dwell does not bridge a model gap or two unrelated objects', () => {
  const monitor = createSafetyMonitor();
  assert.deepEqual(objectFrames(monitor, [0, 1250]), []);
  assert.deepEqual(objectFrames(monitor, [1550, 1810], [{ ...chair, label: 'backpack' }]), []);
  assert.deepEqual(objectFrames(monitor, [2150], [{ ...chair, label: 'bicycle' }]), []);
});

test('a quick upright-to-low transition, followed by remaining down, emits one possible fall', () => {
  const monitor = createSafetyMonitor();
  assert.deepEqual(poseFrames(monitor, [0, 180], upright), []);
  assert.deepEqual(poseFrames(monitor, [370, 620, 920], down), []);
  const events = poseFrames(monitor, [1080], down);
  assert.deepEqual(events.map(({ type }) => type), ['fall']);
  assert.match(events[0].title, /fall/i);
  assert.deepEqual(poseFrames(monitor, [1500, 1950, 2450, 2950, 3450, 3950], down), []);
});

test('a person who starts down, sits, bends, or lowers slowly does not trigger a fall', () => {
  const alreadyDown = createSafetyMonitor();
  assert.deepEqual(poseFrames(alreadyDown, [0, 250, 500, 750, 1000, 1250], down), []);

  const noFall = createSafetyMonitor();
  assert.deepEqual(poseFrames(noFall, [0, 180], upright), []);
  assert.deepEqual(poseFrames(noFall, [350, 600], bent), []);
  assert.deepEqual(poseFrames(noFall, [850, 1100, 1350], sitting), []);
  assert.deepEqual(poseFrames(noFall, [1500, 1750, 2000, 2250], down), []);
});

test('a side-on fall can use one visible ankle after the body finishes lowering', () => {
  const monitor = createSafetyMonitor();
  const oneVisibleAnkle = down.map((point, index) => (index === 28 ? { ...point, visibility: 0.1 } : point));
  assert.deepEqual(poseFrames(monitor, [0, 180], upright), []);
  assert.deepEqual(poseFrames(monitor, [360, 610, 860], bent), []);
  assert.deepEqual(poseFrames(monitor, [1140, 1400, 1660, 1800], oneVisibleAnkle).map(({ type }) => type), ['fall']);
});

test('a low-visibility checkpoint or missing pose breaks the fall sequence', () => {
  for (const lapse of [null, down.map((point, index) => (index === 23 ? { ...point, visibility: 0.1 } : point))]) {
    const monitor = createSafetyMonitor();
    assert.deepEqual(poseFrames(monitor, [0, 180], upright), []);
    assert.deepEqual(poseFrames(monitor, [370, 620], down), []);
    assert.deepEqual(poseFrames(monitor, [750], lapse), []);
    assert.deepEqual(poseFrames(monitor, [920, 1080, 1350, 1600, 1800], down), []);
  }
});

test('a brief pose dropout before landing preserves the reference but a sustained dropout clears it', () => {
  const quickDropout = createSafetyMonitor();
  poseFrames(quickDropout, [0, 180], upright);
  poseFrames(quickDropout, [330], null);
  assert.deepEqual(poseFrames(quickDropout, [460, 690, 930, 1130], down).map(({ type }) => type), ['fall']);

  const prolongedDropout = createSafetyMonitor();
  poseFrames(prolongedDropout, [0, 180], upright);
  poseFrames(prolongedDropout, [330], null);
  assert.deepEqual(poseFrames(prolongedDropout, [690, 930, 1130, 1380], down), []);
});

test('a sustained return to standing rearms for a new fall', () => {
  const monitor = createSafetyMonitor();
  assert.deepEqual(poseFrames(monitor, [0, 180], upright), []);
  assert.deepEqual(poseFrames(monitor, [370, 620, 920, 1080], down).map(({ type }) => type), ['fall']);
  assert.deepEqual(poseFrames(monitor, [1480, 1950, 2450, 2950, 3450], upright), []);
  assert.deepEqual(poseFrames(monitor, [3650, 3900, 4200, 4380], down).map(({ type }) => type), ['fall']);
});

test('a second fall after recovery can alert when cooldown ends', () => {
  const monitor = createSafetyMonitor();
  assert.deepEqual(poseFrames(monitor, [0, 180], upright), []);
  assert.deepEqual(poseFrames(monitor, [370, 620, 920, 1080], down).map(({ type }) => type), ['fall']);
  assert.deepEqual(poseFrames(monitor, [1320, 1650, 2050], upright), []);
  assert.deepEqual(poseFrames(monitor, [2250, 2550, 2950, 3150], down), []);
  assert.deepEqual(poseFrames(monitor, [3350], down).map(({ type }) => type), ['fall']);
});

test('reset clears previous evidence and permits a new session clock', () => {
  const monitor = createSafetyMonitor();
  assert.deepEqual(objectFrames(monitor, [10000, 10300, 10600]).map(({ type }) => type), ['hazard']);
  monitor.reset();
  assert.deepEqual(objectFrames(monitor, [0, 250, 550]).map(({ type }) => type), ['hazard']);
});
