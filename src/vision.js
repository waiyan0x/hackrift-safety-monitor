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

export async function createVisionEngine(runningMode = "VIDEO") {
  const fileset = await FilesetResolver.forVisionTasks(`${assetRoot}wasm`);
  const objectDetector = await ObjectDetector.createFromOptions(fileset, {
    baseOptions: {
      delegate: "CPU",
      modelAssetPath: `${assetRoot}models/efficientdet_lite0.tflite`,
    },
    runningMode,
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
      runningMode,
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
    analyze(frame, timestampMs) {
      if (closed) return { objects: [], pose: null };
      if (runningMode === "IMAGE") {
        return formatResult(
          objectDetector.detect(frame), poseLandmarker.detect(frame), frame.width, frame.height,
        );
      }

      const { videoWidth, videoHeight } = frame;
      if (frame.readyState < 2 || !videoWidth || !videoHeight) return { objects: [], pose: null };

      if (!Number.isFinite(timestampMs)) {
        throw new TypeError("A finite video frame timestamp is required.");
      }

      // A video task requires increasing timestamps within the same session.
      const timestamp = Math.max(Math.floor(timestampMs), previousTimestamp + 1);
      previousTimestamp = timestamp;

      return formatResult(
        objectDetector.detectForVideo(frame, timestamp), poseLandmarker.detectForVideo(frame, timestamp),
        videoWidth, videoHeight,
      );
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

function formatResult({ detections }, { landmarks }, width, height) {
  return {
    objects: normalizeDetections(detections, width, height),
    pose: landmarks[0]?.map(({ x, y, visibility }) => ({ x, y, visibility })) ?? null,
  };
}
