"""Download a fixed GMDCSA24 sample and extract pose landmarks locally."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from io import StringIO
import json
from pathlib import Path
import re
import shutil
from urllib.parse import quote
from urllib.request import urlopen


COMMIT = "5abac7693229900cf80f722e878fbb119211fc1c"
REPOSITORY = "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos"
RAW_ROOT = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/"
FALL_INTERVAL = re.compile(r"\bfall(?:ing)?\b[^;\[]*\[\s*(\d+(?:\.\d+)?)\s*(?:to\s*)?(\d+(?:\.\d+)?)", re.I)
POSE_INDICES = (11, 12, 23, 24, 27, 28)
SAMPLE_INTERVAL_MS = 125


def subset(rows, count):
    if len(rows) <= count:
        return rows
    if count == 1:
        return rows[:1]
    return [rows[round(index * (len(rows) - 1) / (count - 1))] for index in range(count)]


def make_manifest(per_class):
    manifest = []
    for subject in (1, 2, 3, 4):
        for category in ("Fall", "ADL"):
            prefix = quote(f"Subject {subject}/")
            with urlopen(f"{RAW_ROOT}{prefix}{category}.csv", timeout=30) as source:
                metadata = source.read().decode("utf-8-sig")

            candidates = []
            for row in csv.reader(StringIO(metadata)):
                if not row or not re.fullmatch(r"\d+\.mp4", row[0]):
                    continue

                start = end = None
                if category == "Fall":
                    interval = FALL_INTERVAL.search(row[-1])
                    if not interval:
                        continue
                    start, end = (round(float(seconds) * 1000) for seconds in interval.groups())
                    if start < 250 or end - start < 1100:
                        continue

                candidates.append({
                    "subject": subject,
                    "class": category,
                    "filename": row[0],
                    "path": f"Subject {subject}/{category}/{row[0]}",
                    "onsetMs": start,
                    "endMs": end,
                })

            manifest.extend(subset(sorted(candidates, key=lambda clip: clip["filename"]), per_class))
    return manifest


def download_clip(task):
    work_dir, clip = task
    destination = work_dir / "videos" / clip["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(".part")
        with urlopen(f"{RAW_ROOT}{quote(clip['path'])}", timeout=45) as source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output)
        temporary.replace(destination)
    return clip, destination


def extract_clip(task):
    import cv2
    import mediapipe as mp

    model, clip, video_path = task
    cv2.setNumThreads(1)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    capture = cv2.VideoCapture(str(video_path))
    samples = []
    aspect_ratio = None
    next_sample = index = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise ValueError(f"Cannot open video {clip['path']}")
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while capture.grab():
                timestamp = round(index * 1000 / fps)
                index += 1
                if timestamp < next_sample:
                    continue
                next_sample += SAMPLE_INTERVAL_MS
                okay, frame = capture.retrieve()
                if not okay:
                    continue

                if clip.get("cropRightHalf"):
                    frame = frame[:, frame.shape[1] // 2:]
                height, width = frame.shape[:2]
                aspect_ratio = width / height
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if max(width, height) > 640:
                    scale = 640 / max(width, height)
                    rgb = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, timestamp)
                points = result.pose_landmarks[0] if result.pose_landmarks else None
                pose = [[round(points[i].x, 5), round(points[i].y, 5), round(points[i].visibility, 5)] for i in POSE_INDICES] if points else None
                samples.append([timestamp, pose])
    finally:
        capture.release()

    if not samples or aspect_ratio is None:
        raise ValueError(f"No readable frames in {clip['path']}")
    return {**clip, "aspectRatio": aspect_ratio, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path, help="Scratch directory for source videos and pose data")
    parser.add_argument("--model", type=Path, default=Path("public/models/pose_landmarker_lite.task"))
    parser.add_argument("--per-class", type=int, default=10, help="Maximum clips per subject and class")
    parser.add_argument("--workers", type=int, default=3)
    arguments = parser.parse_args()
    if arguments.per_class < 1 or arguments.workers < 1:
        parser.error("--per-class and --workers must be positive")
    if not arguments.model.is_file():
        parser.error("--model must point to the MediaPipe pose landmarker model file")

    manifest = make_manifest(arguments.per_class)
    print(f"Fetching {len(manifest)} source videos", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        downloaded = list(pool.map(download_clip, [(arguments.work_dir, clip) for clip in manifest]))

    print("Extracting MediaPipe poses", flush=True)
    tasks = [(arguments.model.resolve(), clip, path) for clip, path in downloaded]
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        poses = list(pool.map(extract_clip, tasks))

    destination = arguments.work_dir / "poses.json"
    destination.write_text(json.dumps({"sourceCommit": COMMIT, "sampleIntervalMs": SAMPLE_INTERVAL_MS, "clips": poses}))
    print(f"Extracted {sum(len(clip['samples']) for clip in poses)} samples from {len(poses)} clips into {destination}")


if __name__ == "__main__":
    main()
