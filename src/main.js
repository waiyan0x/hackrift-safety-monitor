import './styles.css';
import { detectTrafficCones, loadConeDetector } from './cone-vision.js';
import { createSafetyMonitor } from './detection.js';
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
const openVideo = element('open-video');
const stopMonitor = element('stop-monitor');
const sourceModeButtons = document.querySelectorAll('[data-source-mode]');
const fallComparison = element('fall-comparison');
const alertList = element('alert-list');
const speakerButton = element('speaker-button');
const speaker = new Audio();
const dateFormat = new Intl.DateTimeFormat(undefined, { hour: 'numeric', minute: '2-digit', second: '2-digit' });

const alertTypes = { hazard: 'Hazard', fall: 'Possible fall' };
const CONE_SAMPLE_INTERVAL_MS = 250;
const MAX_CONE_RESULT_AGE_MS = 500;

const detection = createSafetyMonitor();
let lastFrame = null;
let visionPromise;
let session = null;
let sourceMode = 'camera';
let hasVideoComparison = false;
let speakerEnabled = false;
const alertRecords = [];
initializeImageTest();

function renderOverlay() {
  const width = video.hidden ? referenceImage.naturalWidth : video.videoWidth;
  const height = video.hidden ? referenceImage.naturalHeight : video.videoHeight;
  const observation = session?.cones;
  const cones = observation && session.eventTime - observation.resultAt <= MAX_CONE_RESULT_AGE_MS
    ? observation.objects
    : [];
  const frame = lastFrame && cones.length
    ? { ...lastFrame, objects: [...cones, ...lastFrame.objects] }
    : lastFrame;
  drawOverlay(canvas, frame, width || 1600, height || 900);
}

function setStatus(phase, label, explanation = '') {
  const status = element('monitor-status');
  status.dataset.phase = phase;
  status.textContent = label;
  const message = element('monitor-message');
  message.hidden = !explanation;
  message.textContent = explanation;
}

function renderSourceMode() {
  const cameraMode = sourceMode === 'camera';
  const videoMode = sourceMode === 'file';
  const active = Boolean(session && !session.completed);
  const hasPreview = !video.hidden;

  for (const button of sourceModeButtons) {
    button.setAttribute('aria-pressed', String(button.dataset.sourceMode === sourceMode));
  }

  element('monitor-layout').hidden = !cameraMode && !videoMode;
  element('photo-panel').hidden = sourceMode !== 'photo';
  element('camera-title').textContent = cameraMode ? 'Camera view' : 'Video test';
  element('camera-subtitle').hidden = !cameraMode;

  startCamera.hidden = !cameraMode || active;
  openVideo.hidden = !videoMode || active;
  stopMonitor.hidden = !active;
  stopMonitor.textContent = cameraMode ? 'Stop camera' : 'Stop video';

  referenceImage.hidden = !cameraMode || hasPreview;
  canvas.hidden = !cameraMode && !hasPreview;
  const emptyFeed = element('feed-empty');
  emptyFeed.hidden = !videoMode || hasPreview;
  emptyFeed.textContent = active ? 'Opening video…' : 'Choose a video to check for hazards and falls.';
  const feedLabel = element('feed-label');
  feedLabel.hidden = !cameraMode && !hasPreview;
  feedLabel.textContent = hasPreview ? (cameraMode ? 'Live camera' : 'Local video') : 'Reference image';

  element('speaker-settings').hidden = !cameraMode;
  fallComparison.hidden = !videoMode || !hasVideoComparison;
}

function changeSourceMode(mode) {
  if (mode === sourceMode) return;
  if (sourceMode === 'camera') speaker.pause();
  sourceMode = mode;
  stopSession();
}

function stopSession() {
  const previous = session;
  session = null;
  if (previous) {
    if (previous.comparison) finishComparison(previous, previous.completed);
    cancelAnimationFrame(previous.frame);
    previous.stream?.getTracks().forEach((track) => track.stop());
    if (previous.url) URL.revokeObjectURL(previous.url);
  }

  video.pause();
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  video.hidden = true;
  detection.reset();
  lastFrame = null;
  renderSourceMode();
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
  if (sourceMode !== kind) return;
  stopSession();
  const current = { kind, frame: 0, stream: null, url: null, comparison: null, cones: createConeObservation() };
  session = current;
  if (kind === 'file') hasVideoComparison = false;
  renderSourceMode();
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
  renderSourceMode();
  setStatus('loading', 'Loading models');
  renderOverlay();

  try {
    const conesReady = loadConeDetector().catch((error) => markConesUnavailable(current, error));
    const vision = await loadVision();
    if (kind === 'file') await conesReady;
    if (session !== current) return;
    if (kind === 'file') await video.play();
    if (session !== current) return;
    current.ready = true;
    current.vision = vision;
    if (kind === 'file') {
      startComparison(current);
      hasVideoComparison = true;
      renderSourceMode();
    }
    showAnalysing(current);
    analyzeFrames(current, vision);
  } catch (error) {
    if (session !== current) return;
    console.error(error);
    stopSession();
    setStatus('error', 'Analysis unavailable', 'The vision models did not start. Reload the app or restart the local server and try again.');
  }
}

function createConeObservation() {
  return { detector: createSafetyMonitor(), objects: [], sampledAt: -Infinity, resultAt: -Infinity, pending: false };
}

function showAnalysing(current) {
  setStatus('running', 'Analysing', current.conesUnavailable ? 'Traffic cone detection is unavailable.' : '');
}

function markConesUnavailable(current, error) {
  if (session !== current || current.conesUnavailable) return;
  current.conesUnavailable = true;
  current.cones.objects = [];
  console.warn('Traffic cone detector unavailable', error);
  if (current.ready && !video.paused) showAnalysing(current);
}

async function observeCones(current, eventTime) {
  const observation = current.cones;
  if (current.conesUnavailable || observation.pending || eventTime - observation.sampledAt < CONE_SAMPLE_INTERVAL_MS) return;
  observation.sampledAt = eventTime;
  observation.pending = true;

  try {
    const objects = await detectTrafficCones(video);
    if (session !== current || current.completed || current.cones !== observation ||
        current.eventTime - eventTime > MAX_CONE_RESULT_AGE_MS) return;
    observation.objects = objects;
    observation.resultAt = eventTime;
    const alerts = observation.detector.update({ objects }, eventTime);
    renderOverlay();
    for (const alert of alerts) recordAlert(alert, current.kind, eventTime);
  } catch (error) {
    markConesUnavailable(current, error);
  } finally {
    observation.pending = false;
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
        current.eventTime = eventTime;
        const aspectRatio = video.videoWidth / video.videoHeight;
        const events = detection.update(lastFrame, eventTime, aspectRatio);
        if (current.comparison) compareVideoFalls(current, events, lastFrame.pose, eventTime, aspectRatio);
        renderOverlay();
        for (const event of events) recordAlert(event, current.kind, eventTime);
        void observeCones(current, eventTime);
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
  appendText(meta, 'span', 'Walkway A');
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
  alertRecords.push(record);
  element('alert-export').hidden = false;
  appendText(item, 'h3', alert.title);
  appendText(item, 'p', alert.detail);

  if (alert.type === 'hazard' && video.videoWidth) {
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
  const alertCount = alertRecords.length;
  element('alert-count').textContent = `${alertCount} ${alertCount === 1 ? 'alert' : 'alerts'} this session`;
  element('announcement').textContent = `${alert.title}. ${alert.detail}`;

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
    setSpeaker(false, 'Voice alerts off');
    return;
  }

  speakerButton.disabled = true;
  try {
    await playSpeaker('speaker-test.mp3');
    setSpeaker(true, 'Voice alerts on');
  } catch {
    setSpeaker(false, 'Sound could not play. Check this tab’s audio settings.');
  } finally {
    speakerButton.disabled = false;
  }
});

element('export-alerts').addEventListener('click', downloadAlertEvidence);
for (const button of sourceModeButtons) {
  button.addEventListener('click', () => changeSourceMode(button.dataset.sourceMode));
}
startCamera.addEventListener('click', () => startSession('camera'));
stopMonitor.addEventListener('click', () => {
  stopSession();
  const start = sourceMode === 'camera' ? startCamera : openVideo;
  start.focus();
});
openVideo.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  if (file) startSession('file', file);
  fileInput.value = '';
});
video.addEventListener('seeking', () => {
  detection.reset();
  if (session) {
    session.cones = createConeObservation();
    lastFrame = null;
    renderOverlay();
  }
  if (session?.comparison) startComparison(session);
});
video.addEventListener('pause', () => {
  if (session?.kind === 'file' && session.ready && !video.ended && !session.completed) setStatus('idle', 'Paused');
});
video.addEventListener('playing', () => {
  if (session?.kind !== 'file' || !session.ready) return;
  if (session.completed) {
    session.completed = false;
    detection.reset();
    session.cones = createConeObservation();
    startComparison(session);
    renderSourceMode();
    analyzeFrames(session, session.vision);
  }
  showAnalysing(session);
});
video.addEventListener('error', () => {
  if (session?.kind !== 'file' || !video.error) return;
  const error = video.error;
  stopSession();
  setStatus('error', 'Source unavailable', explainInputError(error, 'file'));
});
video.addEventListener('ended', () => {
  if (session?.kind !== 'file') return;
  session.completed = true;
  cancelAnimationFrame(session.frame);
  finishComparison(session, true);
  renderSourceMode();
  setStatus('idle', 'Video finished');
});
referenceImage.addEventListener('load', renderOverlay);
window.addEventListener('pagehide', () => {
  stopSession();
  releaseVision();
});

renderSourceMode();
renderOverlay();
