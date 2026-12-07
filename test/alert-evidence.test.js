import assert from 'node:assert/strict';
import test from 'node:test';
import { buildAlertCsv } from '../src/alert-evidence.js';

test('alert export preserves clip time and review state while skipping sample rows', () => {
  const example = {
    type: 'hazard', source: 'file', recordedAt: '2026-12-08T05:00:00.000Z', location: 'Walkway A',
    clipTimeSeconds: 1.25, reviewed: true, title: 'Possible obstruction', detail: 'Object labelled "chair", in zone.',
  };
  const csv = buildAlertCsv([example, { ...example, source: 'sample' }]);
  assert.equal(csv.trim().split('\r\n').length, 2);
  assert.match(csv, /"Walkway A","1\.250","true"/);
  assert.match(csv, /"Object labelled ""chair"", in zone\."/);
});
