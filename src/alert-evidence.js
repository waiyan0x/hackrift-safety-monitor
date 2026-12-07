const COLUMNS = ['type', 'source', 'recorded_at', 'location', 'clip_time_seconds', 'reviewed', 'title', 'detail'];

function csvCell(value) {
  const text = String(value ?? '');
  const safeText = /^[=+@\-\t\r]/.test(text) ? `'${text}` : text;
  return `"${safeText.replaceAll('"', '""')}"`;
}

export function buildAlertCsv(records) {
  const rows = records.filter((record) => record.source !== 'sample').map((record) => [
    record.type, record.source, record.recordedAt, record.location,
    record.clipTimeSeconds?.toFixed(3), record.reviewed, record.title, record.detail,
  ].map(csvCell).join(','));
  return [COLUMNS.join(','), ...rows, ''].join('\r\n');
}
