const POSE_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28],
];

export function drawOverlay(canvas, frame, width = 1600, height = 900) {
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;

  const ctx = canvas.getContext('2d');
  const scale = width / 800;
  ctx.clearRect(0, 0, width, height);
  if (!frame) return;
  ctx.lineWidth = 1.5 * scale;
  ctx.strokeStyle = '#fff';
  for (const object of frame.objects.slice(0, 8)) {
    if (object.label === 'person') continue;
    ctx.strokeRect(object.x * width, object.y * height, object.width * width, object.height * height);
  }
  drawPose(ctx, frame.pose);
}

export function drawPose(ctx, pose) {
  if (!pose) return;
  const { width, height } = ctx.canvas;
  ctx.save();
  ctx.beginPath();
  for (const [a, b] of POSE_CONNECTIONS) {
    const start = pose[a];
    const end = pose[b];
    if (!start || !end || start.visibility < 0.55 || end.visibility < 0.55) continue;
    ctx.moveTo(start.x * width, start.y * height);
    ctx.lineTo(end.x * width, end.y * height);
  }
  ctx.strokeStyle = '#111';
  ctx.lineWidth = 4 * width / 800;
  ctx.stroke();
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 1.5 * width / 800;
  ctx.stroke();
  ctx.restore();
}
