import { FilesetResolver, ObjectDetector, PoseLandmarker } from "@mediapipe/tasks-vision";

const assetRoot = import.meta.env.BASE_URL;

function clampToFrame(value) {
  return Math.max(0, Math.min(1, value));
}

function normalizeDetections(detections, frameWidth, frameHeight) {
  const objects = [];

  for (const { boundingBox, categories } of detections) {
    const category = categories[0];
    if (!boundingBox || !category?.categoryName) continue;

    const { originX, originY, width, height } = boundingBox;
    const x = clampToFrame(originX / frameWidth);
    const y = clampToFrame(originY / frameHeight);
    const right = clampToFrame((originX + width) / frameWidth);
    const bottom = clampToFrame((originY + height) / frameHeight);
    if (right <= x || bottom <= y) continue;

    objects.push({
      label: category.categoryName,
      score: category.score,
      x,
      y,
      width: right - x,
      height: bottom - y,
    });
  }

  return objects;
}

export async function createVisionEngine() {
  const fileset = await FilesetResolver.forVisionTasks(`${assetRoot}wasm`);
  const objectDetector = await ObjectDetector.createFromOptions(fileset, {
    baseOptions: {
      delegate: "CPU",
      modelAssetPath: `${assetRoot}models/efficientdet_lite0.tflite`,
    },
    runningMode: "VIDEO",
    scoreThreshold: 0.35,
    maxResults: 15,
  });

  let poseLandmarker;
  try {
    poseLandmarker = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: {
        delegate: "CPU",
        modelAssetPath: `${assetRoot}models/pose_landmarker_lite.task`,
      },
      runningMode: "VIDEO",
      numPoses: 1,
      outputSegmentationMasks: false,
    });
  } catch (error) {
    try {
      objectDetector.close();
    } catch (cleanupError) {
      throw new AggregateError([error, cleanupError], "Vision initialization failed during cleanup.");
    }
    throw error;
  }

  let closed = false;
  let previousTimestamp = -1;

  return {
    analyze(video, timestampMs) {
      if (closed || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
        return { objects: [], pose: null };
      }

      if (!Number.isFinite(timestampMs)) {
        throw new TypeError("A finite video frame timestamp is required.");
      }

      // A video task requires increasing timestamps within the same session.
      const timestamp = Math.max(Math.floor(timestampMs), previousTimestamp + 1);
      previousTimestamp = timestamp;

      const { detections } = objectDetector.detectForVideo(video, timestamp);
      const { landmarks } = poseLandmarker.detectForVideo(video, timestamp);
      return {
        objects: normalizeDetections(detections, video.videoWidth, video.videoHeight),
        pose: landmarks[0]?.map(({ x, y, visibility }) => ({ x, y, visibility })) ?? null,
      };
    },

    close() {
      if (closed) return;
      closed = true;
      try {
        poseLandmarker.close();
      } finally {
        objectDetector.close();
      }
    },
  };
}
