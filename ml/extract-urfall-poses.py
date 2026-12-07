"""Prepare UR Fall Detection samples for offline external evaluation only."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from io import StringIO
import importlib.util
import json
from pathlib import Path
import subprocess


ROOT = "https://fenix.ur.edu.pl/~mkepski/ds/data/"
FALLS = (1, 6, 11, 16, 21, 26)
ACTIVITIES = (1, 8, 15, 22, 29, 36)
SPEC = importlib.util.spec_from_file_location("fall_pose_extractor", Path(__file__).with_name("extract-fall-poses.py"))
POSE_EXTRACTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POSE_EXTRACTOR)


def download(filename, *options):
    return subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "25", "--retry", "1", *options, ROOT + filename,
    ])


def download_clip(task):
    work_dir, model, clip_id, labels = task
    filename = f"{clip_id}-cam0.mp4"
    destination = work_dir / "urfall-videos" / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(".part")
        download(filename, "--output", str(temporary))
        temporary.replace(destination)

    # Each public preview places the color video to the right of the depth view.
    # The public annotations index 30 Hz frames starting at 1.
    onset = round((labels[0] - 1) * 1000 / 30) if labels else None
    end = round((labels[-1] - 1) * 1000 / 30) if labels else None
    clip = {"subject": None, "class": "Fall" if labels else "ADL", "path": filename,
            "onsetMs": onset, "endMs": end, "cropRightHalf": True}
    return model, clip, destination


def extract_clip(task):
    return POSE_EXTRACTOR.extract_clip(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--model", type=Path, default=Path("public/models/pose_landmarker_lite.task"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--subset", choices=("original", "untouched"), default="original",
                        help="Use the original 12 clips or the remaining 58 official clips")
    args = parser.parse_args()
    if not args.model.is_file() or args.workers < 1:
        parser.error("a MediaPipe model file and at least one worker are required")

    labels = {}
    for row in csv.reader(StringIO(download("urfall-cam0-falls.csv").decode("utf8"))):
        if len(row) >= 3 and row[2] in ("0", "1"):
            labels.setdefault(row[0], []).append(int(row[1]))
    untouched = args.subset == "untouched"
    fall_ids = tuple(number for number in range(1, 31) if number not in FALLS) if untouched else FALLS
    activity_ids = tuple(number for number in range(1, 41) if number not in ACTIVITIES) if untouched else ACTIVITIES
    clips = [(f"fall-{number:02}", labels[f"fall-{number:02}"]) for number in fall_ids]
    clips.extend((f"adl-{number:02}", None) for number in activity_ids)
    print(f"Fetching {len(clips)} external benchmark clips", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        downloaded = list(pool.map(download_clip, [(args.work_dir, args.model.resolve(), clip_id, frames) for clip_id, frames in clips]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        poses = list(pool.map(extract_clip, downloaded))
    output = {"dataset": "UR Fall Detection", "doi": "10.1016/j.cmpb.2014.09.005", "license": "CC BY-NC-SA 4.0"}
    if untouched:
        output["excludedPriorClipIds"] = sorted([f"fall-{number:02}" for number in FALLS]
                                                + [f"adl-{number:02}" for number in ACTIVITIES])
        output["sampleIntervalMs"] = POSE_EXTRACTOR.SAMPLE_INTERVAL_MS
    output["clips"] = poses
    filename = "urfall-untouched-poses.json" if untouched else "urfall-poses.json"
    (args.work_dir / filename).write_text(json.dumps(output))
    print(f"Sampled {sum(len(clip['samples']) for clip in poses)} RGB frames across {len(poses)} external clips")


if __name__ == "__main__":
    main()
