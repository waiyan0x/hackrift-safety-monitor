import { inspectFrame } from './detection.js';
import { drawPose, drawWalkwayZone } from './overlay.js';

const MAX_IMAGE_EDGE = 1280;
const postureMessages = {
  unavailable: 'No body pose detected.',
  unclear: 'Body landmarks detected. The posture is unclear.',
  upright: 'Upright posture detected.',
  low: 'Low or horizontal posture detected.',
};

async function loadLocalImage(file) {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    return image;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function drawObjects(context, objects) {
  const { width, height } = context.canvas;
  const fontSize = Math.max(15, Math.round(width * 0.026));
  const padding = Math.round(fontSize / 3);
  context.font = `600 ${fontSize}px system-ui, sans-serif`;
  context.textBaseline = 'middle';

  for (const object of objects) {
    const x = object.x * width;
    const y = object.y * height;
    const boxWidth = object.width * width;
    const boxHeight = object.height * height;
    context.strokeStyle = '#111';
    context.lineWidth = Math.max(4, fontSize / 4);
    context.strokeRect(x, y, boxWidth, boxHeight);
    context.strokeStyle = '#fff';
    context.lineWidth = Math.max(2, fontSize / 9);
    context.strokeRect(x, y, boxWidth, boxHeight);

    const tag = `${object.label} ${Math.round(object.score * 100)}%`;
    const tagHeight = fontSize + 2 * padding;
    const tagWidth = Math.min(width, Math.ceil(context.measureText(tag).width) + 2 * padding);
    const tagX = Math.min(x, width - tagWidth);
    const tagY = Math.min(Math.max(0, y - tagHeight), height - tagHeight);
    context.fillStyle = '#111';
    context.fillRect(tagX, tagY, tagWidth, tagHeight);
    context.fillStyle = '#fff';
    context.fillText(tag, tagX + padding, tagY + tagHeight / 2, tagWidth - 2 * padding);
  }
}

export function initializeImageTest(getZone) {
  const element = (id) => document.getElementById(`image-test-${id}`);
  const fileInput = element('file');
  const drop = element('drop');
  const prompt = element('prompt');
  const preview = element('preview');
  const context = preview.getContext('2d');
  const status = element('status');
  const results = element('results');
  const objectList = element('objects');
  let imageEngine;
  let request = 0;
  let lastTest = null;

  function showStatus(message) {
    status.textContent = message;
    status.hidden = !message;
  }

  function redrawResult() {
    if (!lastTest) return;
    const { image, frame } = lastTest;
    const zone = getZone();
    context.drawImage(image, 0, 0, preview.width, preview.height);
    drawWalkwayZone(context, zone);
    drawPose(context, frame.pose);
    drawObjects(context, frame.objects);
    const result = inspectFrame(frame, zone, preview.width / preview.height);
    element('walkway').textContent = result.obstruction
      ? `Possible obstruction in the zone: ${result.obstruction}.`
      : 'No recognised obstruction in the zone.';
    element('posture').textContent = postureMessages[result.posture];
  }

  async function testImage(file) {
    if (!file) return;
    const current = ++request;
    lastTest = null;
    preview.hidden = true;
    prompt.hidden = false;
    results.hidden = true;
    objectList.replaceChildren();
    if (file.type && !file.type.startsWith('image/')) {
      showStatus('Choose an image file, such as JPEG, PNG or WebP.');
      return;
    }

    showStatus('Opening image…');
    let image;
    try {
      image = await loadLocalImage(file);
    } catch {
      if (current === request) showStatus('This file could not be opened as an image. Try JPEG, PNG or WebP.');
      return;
    }
    if (current !== request) return;

    const scale = Math.min(1, MAX_IMAGE_EDGE / Math.max(image.naturalWidth, image.naturalHeight));
    preview.width = Math.max(1, Math.round(image.naturalWidth * scale));
    preview.height = Math.max(1, Math.round(image.naturalHeight * scale));
    context.drawImage(image, 0, 0, preview.width, preview.height);
    preview.hidden = false;
    prompt.hidden = true;
    showStatus('Analysing image…');

    try {
      imageEngine ??= import('./vision.js').then(({ createVisionEngine }) => createVisionEngine('IMAGE'));
      const engine = await imageEngine;
      if (current !== request) return;
      const frame = engine.analyze(preview);
      frame.objects = frame.objects.slice(0, 8);
      lastTest = { image, frame };
      redrawResult();

      for (const { label, score } of frame.objects) {
        const item = document.createElement('li');
        item.textContent = `${label} ${Math.round(score * 100)}%`;
        objectList.append(item);
      }
      element('name').textContent = file.name;
      element('object-message').hidden = frame.objects.length > 0;
      results.hidden = false;
      showStatus('Image analysis complete.');
    } catch (error) {
      if (current !== request) return;
      closeEngine();
      console.error(error);
      showStatus('Image analysis could not start. Choose the image again to retry.');
    }
  }

  function closeEngine() {
    const loaded = imageEngine;
    imageEngine = undefined;
    loaded?.then((engine) => engine.close()).catch(() => {});
  }

  element('choose').addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    void testImage(fileInput.files[0]);
    fileInput.value = '';
  });
  drop.addEventListener('dragover', (event) => {
    event.preventDefault();
    drop.classList.add('is-dragging');
  });
  drop.addEventListener('dragleave', (event) => {
    if (!drop.contains(event.relatedTarget)) drop.classList.remove('is-dragging');
  });
  drop.addEventListener('drop', (event) => {
    event.preventDefault();
    drop.classList.remove('is-dragging');
    void testImage(event.dataTransfer.files[0]);
  });
  window.addEventListener('pagehide', () => {
    request++;
    closeEngine();
  });
  return redrawResult;
}
