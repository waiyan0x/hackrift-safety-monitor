import './styles.css';
import { createSafetyMonitor, DEFAULT_ZONE } from './detection.js';
import { initializeImageTest } from './image-inspection.js';
import { buildAlertCsv } from './alert-evidence.js';
import { createFallComparison } from './fall-comparison.js';
import fallModel from '../ml/fall-model.json';
import { drawOverlay } from './overlay.js';

const element = (id) => document.getElementById(id);
const video = element('video');
const canvas = element('overlay');
const fileInput = element('video-file');
const referenceImage = element('reference-image');
const startCamera = element('start-camera');
const stopMonitor = element('stop-monitor');
const alertList = element('alert-list');
const speakerButton = element('speaker-button');
const speaker = new Audio();
const dateFormat = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit', second: '2-digit' });
const zoneInputs = Object.fromEntries(Object.keys(DEFAULT_ZONE).map((key) => [key, element(`zone-${key}`)]));

const alertTypes = { hazard: 'Hazard', fall: 'Possible fall' };
const sampleAlerts = [
  { type: 'hazard', title: 'Obstacle in walkway', detail: 'A chair is inside the marked pedestrian zone.' },
  { type: 'fall', title: 'Possible fall', detail: 'A person dropped rapidly and remained near the ground.' },
];

let zone = { ...DEFAULT_ZONE };
let detection = createSafetyMonitor({ zone });
let lastFrame = null;
let visionPromise;
let session = null;
let speakerEnabled = false;
let alertCount = 0;
const alertRecords = [];
const redrawImageTest = initializeImageTest(() => zone);

function renderOverlay() {
  const width = video.hidden ? referenceImage.naturalWidth : video.videoWidth;
  const height = video.hidden ? referenceImage.naturalHeight : video.videoHeight;
  drawOverlay(canvas, zone, lastFrame, width || 1600, height || 900);
}

function renderZoneInputs() {
  zoneInputs.x.max = Math.round((1 - zone.width) * 100);
  zoneInputs.y.max = Math.round((1 - zone.height) * 100);
  zoneInputs.width.max = Math.round((1 - zone.x) * 100);
  zoneInputs.height.max = Math.round((1 - zone.y) * 100);

  for (const [key, input] of Object.entries(zoneInputs)) {
    input.value = Math.round(zone[key] * 100);
    element(`zone-${key}-value`).value = `${input.value}%`;
  }
}

function updateZone(nextZone) {
  zone = nextZone;
  detection = createSafetyMonitor({ zone });
  renderZoneInputs();
  renderOverlay();
  redrawImageTest();
}

function setStatus(phase, label, explanation = '') {
  const status = element('monitor-status');
  status.dataset.phase = phase;
  status.textContent = label;
  const message = element('monitor-message');
  message.hidden = !explanation;
  message.textContent = explanation;
}

function changeFeedLabel(label) {
  element('feed-label').textContent = label;
}

function stopSession(completed = false) {
  const previous = session;
  session = null;
  if (previous) {
    if (previous.comparison) finishComparison(previous, completed);
    cancelAnimationFrame(previous.frame);
    previous.stream?.getTracks().forEach((track) => track.stop());
    if (previous.url) URL.revokeObjectURL(previous.url);
  }

  video.pause();
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  video.hidden = true;
  referenceImage.hidden = false;
  startCamera.hidden = false;
  stopMonitor.hidden = true;
  changeFeedLabel('Reference image');
  detection.reset();
  lastFrame = null;
  renderOverlay();
  setStatus('idle', 'Standby');
}

function loadVision() {
  if (!visionPromise) {
    const loading = import('./vision.js').then(({ createVisionEngine }) => createVisionEngine());
    visionPromise = loading;
    loading.catch(() => {
      if (visionPromise === loading) visionPromise = null;
    });
  }
  return visionPromise;
}

function releaseVision() {
  const loaded = visionPromise;
  visionPromise = null;
  loaded?.then((vision) => vision.close()).catch(() => {});
}

function explainInputError(error, kind) {
  if (error.name === 'NotAllowedError') return 'Allow camera access in your browser settings or choose a video file.';
  if (kind === 'camera' && error.name === 'NotFoundError') return 'Connect a camera or choose a local video file.';
  if (error.name === 'NotSupportedError') return 'Choose a video format your browser supports, such as MP4 or WebM.';
  return 'The video source could not be opened. Check the camera or try a different file.';
}

async function startSession(kind, file) {
  stopSession();
  const current = { kind, frame: 0, stream: null, url: null, comparison: null };
  session = current;
  element('fall-comparison').hidden = true;
  startCamera.hidden = true;
  stopMonitor.hidden = false;
  setStatus('loading', kind === 'camera' ? 'Opening camera' : 'Opening video');

  try {
    if (kind === 'camera') {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new DOMException('Camera unavailable', 'NotFoundError');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: 'environment' },
        audio: false,
      });
      if (session !== current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      current.stream = stream;
      stream.getVideoTracks().forEach((track) => track.addEventListener('ended', () => {
        if (session !== current) return;
        stopSession();
        setStatus('error', 'Camera ended', 'Reconnect the camera or choose a video file.');
      }, { once: true }));
      video.srcObject = stream;
    } else {
      current.url = URL.createObjectURL(file);
      video.src = current.url;
    }
    video.controls = kind === 'file';
    await video.play();
  } catch (error) {
    if (session !== current) return;
    stopSession();
    setStatus('error', 'Source unavailable', explainInputError(error, kind));
    return;
  }

  if (session !== current) return;
  if (kind === 'file') video.pause();
  video.hidden = false;
  referenceImage.hidden = true;
  changeFeedLabel(kind === 'camera' ? 'Live camera' : 'Local video');
  setStatus('loading', 'Loading models');
  renderOverlay();

  try {
    const vision = await loadVision();
    if (session !== current) return;
    if (kind === 'file') await video.play();
    if (session !== current) return;
    current.ready = true;
    if (kind === 'file') {
      startComparison(current);
      element('fall-comparison').hidden = false;
    }
    setStatus('running', 'Analysing');
    analyzeFrames(current, vision);
  } catch (error) {
    if (session !== current) return;
    console.error(error);
    stopSession();
    setStatus('error', 'Analysis unavailable', 'The vision models did not start. Reload the app or restart the local server and try again.');
  }
}

function analyzeFrames(current, vision) {
  let lastAnalysis = 0;
  let lastVideoTime = -1;

  function nextFrame(timestamp) {
    if (session !== current) return;
    if (!video.paused && !video.seeking && video.readyState >= 2 &&
        video.currentTime !== lastVideoTime && timestamp - lastAnalysis >= 105) {
      lastAnalysis = timestamp;
      lastVideoTime = video.currentTime;

      try {
        lastFrame = vision.analyze(video, timestamp);
        const eventTime = current.kind === 'file' ? lastVideoTime * 1000 : timestamp;
        const aspectRatio = video.videoWidth / video.videoHeight;
        const events = detection.update(lastFrame, eventTime, aspectRatio);
        if (current.comparison) compareVideoFalls(current, events, lastFrame.pose, eventTime, aspectRatio);
        renderOverlay();
        for (const event of events) recordAlert(event, current.kind, eventTime);
      } catch (error) {
        console.error(error);
        stopSession();
        releaseVision();
        setStatus('error', 'Analysis stopped', 'The model could not analyse this source. Try starting it again.');
        return;
      }
    }
    current.frame = requestAnimationFrame(nextFrame);
  }

  current.frame = requestAnimationFrame(nextFrame);
}

function startComparison(current) {
  current.comparison = createFallComparison(fallModel);
  current.ruleFallAt = null;
  current.modelFallAt = null;
  current.scoredWindows = 0;
  element('fall-current-rule').textContent = 'Checking video…';
  element('fall-trained-model').textContent = 'Checking video…';
}

function compareVideoFalls(current, events, pose, timestampMs, aspectRatio) {
  if (current.ruleFallAt === null && events.some((event) => event.type === 'fall')) {
    current.ruleFallAt = timestampMs;
    element('fall-current-rule').textContent = `Alert at ${(timestampMs / 1000).toFixed(2)} s`;
  }

  if (current.modelFallAt !== null) return;
  const result = current.comparison.update({ pose, timestampMs, aspectRatio });
  current.scoredWindows = result.scoredWindows;
  if (result.matchTime !== null) {
    current.modelFallAt = result.matchTime;
    element('fall-trained-model').textContent = `Match at ${(result.matchTime / 1000).toFixed(2)} s`;
  }
}

function finishComparison(current, completed) {
  if (current.ruleFallAt === null) element('fall-current-rule').textContent = completed ? 'No fall alert' : 'Video test interrupted';
  if (current.modelFallAt === null) {
    const result = current.scoredWindows ? 'No model match' : 'Insufficient pose evidence';
    element('fall-trained-model').textContent = completed ? result : 'Video test interrupted';
  }
}

function appendText(parent, tagName, text, className) {
  const node = document.createElement(tagName);
  node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function captureSnapshot() {
  const snapshot = document.createElement('canvas');
  snapshot.width = Math.min(video.videoWidth, 480);
  snapshot.height = Math.round(snapshot.width * video.videoHeight / video.videoWidth);
  const context = snapshot.getContext('2d');
  context.drawImage(video, 0, 0, snapshot.width, snapshot.height);
  context.drawImage(canvas, 0, 0, snapshot.width, snapshot.height);
  return snapshot.toDataURL('image/jpeg', 0.76);
}

function recordAlert(alert, source, eventTime) {
  const item = document.createElement('li');
  item.className = 'alert-item';
  const meta = appendText(item, 'div', '', 'alert-meta');
  const tag = appendText(meta, 'span', alertTypes[alert.type], 'alert-tag');
  tag.dataset.type = alert.type;
  appendText(meta, 'span', source === 'sample' ? 'Sample' : 'Walkway A');
  if (source === 'file') appendText(meta, 'span', `Video · ${(eventTime / 1000).toFixed(2)} s`);
  const time = new Date();
  appendText(meta, 'time', dateFormat.format(time)).dateTime = time.toISOString();
  const record = {
    ...alert,
    source,
    recordedAt: time.toISOString(),
    location: 'Walkway A',
    clipTimeSeconds: source === 'file' ? eventTime / 1000 : null,
    reviewed: false,
  };
  if (source !== 'sample') {
    alertRecords.push(record);
    element('alert-export').hidden = false;
  }
  appendText(item, 'h3', alert.title);
  appendText(item, 'p', alert.detail);

  if (alert.type === 'hazard' && source !== 'sample' && video.videoWidth) {
    const image = document.createElement('img');
    image.src = captureSnapshot();
    image.alt = 'Camera snapshot at the time of the hazard alert';
    item.append(image);
  }

  const review = appendText(item, 'button', 'Mark reviewed', 'text-button');
  review.type = 'button';
  review.addEventListener('click', () => {
    record.reviewed = true;
    review.textContent = 'Reviewed';
    review.disabled = true;
  });

  alertList.prepend(item);
  if (alertList.children.length > 30) alertList.lastElementChild.remove();
  alertList.hidden = false;
  element('alert-empty').hidden = true;
  alertCount++;
  element('alert-count').textContent = `${alertCount} ${alertCount === 1 ? 'alert' : 'alerts'} this session`;
  element('announcement').textContent = `${source === 'sample' ? 'Sample alert. ' : ''}${alert.title}. ${alert.detail}`;

  if (alert.type === 'fall' && source === 'camera' && speakerEnabled) {
    playSpeaker('fall-alert.mp3').catch(() => setSpeaker(false, 'Sound was blocked. Enable and test again.'));
  }
}

function downloadAlertEvidence() {
  const csv = buildAlertCsv(alertRecords);
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  const download = document.createElement('a');
  download.href = url;
  download.download = 'safety-monitor-alerts.csv';
  download.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function playSpeaker(filename) {
  const source = `${import.meta.env.BASE_URL}${filename}`;
  if (speaker.getAttribute('src') === source) speaker.currentTime = 0;
  else speaker.src = source;
  return speaker.play();
}

function setSpeaker(enabled, message) {
  speakerEnabled = enabled;
  speakerButton.textContent = enabled ? 'Disable' : 'Enable & test';
  element('speaker-status').textContent = message;
}

speakerButton.addEventListener('click', async () => {
  if (speakerEnabled) {
    speaker.pause();
    speaker.currentTime = 0;
    setSpeaker(false, 'Voice alerts are off.');
    return;
  }

  speakerButton.disabled = true;
  try {
    await playSpeaker('speaker-test.mp3');
    setSpeaker(true, 'Voice alerts are on for the live camera.');
  } catch {
    setSpeaker(false, 'Sound could not play. Check this tab’s audio settings.');
  } finally {
    speakerButton.disabled = false;
  }
});

for (const [key, input] of Object.entries(zoneInputs)) {
  input.addEventListener('input', () => updateZone({ ...zone, [key]: Number(input.value) / 100 }));
}
element('reset-zone').addEventListener('click', () => updateZone({ ...DEFAULT_ZONE }));
element('sample-alerts').addEventListener('click', (event) => {
  for (const alert of sampleAlerts) recordAlert(alert, 'sample');
  event.currentTarget.disabled = true;
});
element('export-alerts').addEventListener('click', downloadAlertEvidence);
startCamera.addEventListener('click', () => startSession('camera'));
stopMonitor.addEventListener('click', () => stopSession());
element('open-video').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  if (file) startSession('file', file);
  fileInput.value = '';
});
video.addEventListener('seeking', () => {
  detection.reset();
  if (session?.comparison) startComparison(session);
});
video.addEventListener('pause', () => {
  if (session?.kind === 'file' && session.ready) setStatus('idle', 'Paused');
});
video.addEventListener('playing', () => {
  if (session?.kind === 'file' && session.ready) setStatus('running', 'Analysing');
});
video.addEventListener('error', () => {
  if (session?.kind !== 'file' || !video.error) return;
  const error = video.error;
  stopSession();
  setStatus('error', 'Source unavailable', explainInputError(error, 'file'));
});
video.addEventListener('ended', () => {
  if (session?.kind !== 'file') return;
  stopSession(true);
  setStatus('idle', 'Video finished');
});
referenceImage.addEventListener('load', renderOverlay);
window.addEventListener('pagehide', () => {
  stopSession();
  releaseVision();
});

renderZoneInputs();
renderOverlay();
