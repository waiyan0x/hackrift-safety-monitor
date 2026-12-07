"""Extract and split EDF RGB pose clips for local development and held-out evaluation."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
import json
from pathlib import Path
import shutil
from zipfile import ZipFile


SUBJECTS = {1: "jianjun", 2: "jinhui", 3: "peter", 4: "songsong", 5: "zhong"}
FALL_ANNOTATIONS = "EDF/edf5_startendframes_fallprocess.txt"
NEGATIVE_LABELS = {3: "sit down", 4: "sit", 5: "lie down", 6: "lie", 7: "stand up", 0: "walk", 8: "stand"}
CONTEXT_MS = 2000
MINIMUM_CONTEXT_MS = 900
SPEC = importlib.util.spec_from_file_location("edf_pose_extractor", Path(__file__).with_name("extract-fall-poses.py"))
POSE_EXTRACTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POSE_EXTRACTOR)
SAMPLE_INTERVAL_MS = POSE_EXTRACTOR.SAMPLE_INTERVAL_MS


def extract_clip(task):
    return POSE_EXTRACTOR.extract_clip(task)


def prepare_recordings(work_dir, source, model, subjects, view):
    tasks = []
    with ZipFile(source) as archive:
        raw_annotations = archive.read(FALL_ANNOTATIONS)
        (work_dir / "authors-fall-frame-intervals.txt").write_bytes(raw_annotations)
        for number in subjects:
            subject = SUBJECTS[number]
            stem = f"{subject}_view{view}_rgb"
            member = f"EDF/EDF/{subject}/{subject}/view{view}/rgb/{stem}.mp4"
            destination = work_dir / f"edf-subject-{number}-view{view}.mp4"
            if not destination.exists():
                temporary = destination.with_suffix(".part")
                with archive.open(member) as video, temporary.open("wb") as output:
                    shutil.copyfileobj(video, output)
                temporary.replace(destination)
            metadata = {"subject": number, "class": "continuous", "path": destination.name, "sourceStem": subject}
            tasks.append((model, metadata, destination))

    subject_by_name = {name: number for number, name in SUBJECTS.items()}
    fall_frames = defaultdict(list)
    for line in raw_annotations.decode("utf-8").splitlines():
        name, start, end, _ = line.split()
        if name.endswith(f"_view{view}"):
            subject = subject_by_name[name.removesuffix(f"_view{view}")]
            fall_frames[subject].append([int(start), int(end)])
    return tasks, fall_frames


def read_actions(path, view):
    actions = defaultdict(list)
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["dataset"] == "edf" and int(row["cam"]) == view:
                action = (int(row["label"]), round(float(row["start"]) * 1000), round(float(row["end"]) * 1000))
                actions[int(row["subject"])].append(action)
    return actions


def align_fall_intervals(recording, video):
    import cv2

    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if fps <= 0:
        raise ValueError(f"Could not read the EDF RGB frame rate for {video}")
    author_intervals = sorted((round((first - 1) * 1000 / fps), round((last - 1) * 1000 / fps))
                              for first, last in recording["officialFallIntervalsFrames"])
    fall_annotations = [(start, end) for label, start, end in recording["omnifallActionsMs"] if label == 1]
    if not author_intervals or not fall_annotations:
        raise ValueError(f"Missing EDF annotation source for subject {recording['subject']}")
    matched = [min(fall_annotations, key=lambda interval: abs(start - interval[0])) for start, _ in author_intervals]
    max_start_difference = max(abs(first[0] - second[0]) for first, second in zip(author_intervals, matched))
    if len(set(matched)) != len(author_intervals) or max_start_difference >= 3000:
        raise ValueError(f"EDF annotations disagree for subject {recording['subject']}")
    return list(zip(author_intervals, matched))


def make_clip(recording, view, kind, number, start, end, activity, onset=None, finish=None):
    samples = [(timestamp, pose) for timestamp, pose in recording["samples"] if start <= timestamp <= end]
    if len(samples) < 3:
        raise ValueError(f"Insufficient samples in EDF subject {recording['subject']} at {start} ms")
    origin = samples[0][0]
    return {
        "subject": recording["subject"],
        "class": kind,
        "path": f"EDF subject {recording['subject']:02}/view {view}/{kind.lower()}-{number:02}",
        "activity": activity,
        "onsetMs": onset - origin if onset is not None else None,
        "endMs": finish - origin if finish is not None else None,
        "sourceStartMs": origin,
        "sourceEndMs": samples[-1][0],
        "aspectRatio": recording["aspectRatio"],
        "samples": [[timestamp - origin, pose] for timestamp, pose in samples],
    }


def positive_clips(recording, view, envelopes, timings):
    lower = recording["samples"][0][0]
    upper = recording["samples"][-1][0]
    for index, (onset, finish) in enumerate(envelopes):
        previous_end = envelopes[index - 1][1] + SAMPLE_INTERVAL_MS if index else lower
        next_start = envelopes[index + 1][0] - SAMPLE_INTERVAL_MS if index + 1 < len(envelopes) else upper
        start = max(lower, previous_end, onset - CONTEXT_MS)
        end = min(upper, next_start, finish + CONTEXT_MS)
        clip = make_clip(recording, view, "Fall", index + 1, start, end, "staged fall", onset, finish)
        tail = clip["samples"][-1][0] - clip["endMs"]
        if min(clip["onsetMs"], tail) < MINIMUM_CONTEXT_MS:
            raise ValueError(f"Insufficient context for {clip['path']}")
        author, omnifall = timings[index]
        clip["authorOnsetMs"], clip["authorEndMs"] = (time - clip["sourceStartMs"] for time in author)
        clip["omnifallOnsetMs"], clip["omnifallEndMs"] = (time - clip["sourceStartMs"] for time in omnifall)
        yield clip


def adl_clips(recording, view, envelopes):
    lower = recording["samples"][0][0]
    upper = recording["samples"][-1][0]
    actions = recording["omnifallActionsMs"]
    blocked = list(envelopes) + [(start, end) for label, start, end in actions if label in (1, 2)]
    priority = {label: index for index, label in enumerate(NEGATIVE_LABELS)}
    candidates = sorted((action for action in actions if action[0] in NEGATIVE_LABELS),
                        key=lambda action: (priority[action[0]], action[1]))
    chosen = []
    for label, start, end in candidates:
        center = (start + end) // 2
        left, right = max(lower, center - CONTEXT_MS), min(upper, center + CONTEXT_MS)
        for block_start, block_end in blocked:
            if block_start <= center <= block_end:
                left = right
                break
            if block_end < center:
                left = max(left, block_end + SAMPLE_INTERVAL_MS)
            else:
                right = min(right, block_start - SAMPLE_INTERVAL_MS)
        if right - left < CONTEXT_MS:
            continue
        if not any(left < previous_end and right > previous_start for previous_start, previous_end, _ in chosen):
            chosen.append((left, right, label))
    for number, (start, end, label) in enumerate(sorted(chosen), 1):
        yield make_clip(recording, view, "ADL", number, start, end, NEGATIVE_LABELS[label])


def write_result(work_dir, name, data):
    (work_dir / name).write_text(json.dumps(data) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path, help="Scratch directory for RGB videos and pose data")
    parser.add_argument("edf_zip", type=Path, help="Official EDF.zip or a local archive with the same RGB member paths")
    parser.add_argument("omnifall_csv", type=Path, help="OmniFall labels/edf.csv")
    parser.add_argument("--development-subjects", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--heldout-subjects", nargs="+", type=int, default=[5])
    parser.add_argument("--view", type=int, choices=(1, 2), default=1)
    parser.add_argument("--model", type=Path, default=Path("public/models/pose_landmarker_lite.task"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    development = set(args.development_subjects)
    held_out = set(args.heldout_subjects)
    subjects = development | held_out
    if development & held_out or not subjects <= SUBJECTS.keys():
        parser.error("Choose disjoint development and held-out subjects from identifiers 1 through 5")
    if args.workers < 1 or not all(path.is_file() for path in (args.edf_zip, args.omnifall_csv, args.model)):
        parser.error("The EDF ZIP, OmniFall CSV, model file and at least one worker are required")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    tasks, frame_annotations = prepare_recordings(args.work_dir, args.edf_zip, args.model.resolve(), sorted(subjects), args.view)
    action_annotations = read_actions(args.omnifall_csv, args.view)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        recordings = list(pool.map(extract_clip, tasks))
    metadata = {"dataset": "EDF", "doi": "10.5281/zenodo.15494102", "license": "CC BY 4.0",
                "sampleIntervalMs": SAMPLE_INTERVAL_MS,
                "annotationSource": "Authors’ EDF ZIP (frame indices) and OmniFall labels/edf.csv (milliseconds)"}
    splits = {"development": [], "heldout": []}
    for recording, (_, _, video) in zip(recordings, tasks):
        subject = recording["subject"]
        recording["officialFallIntervalsFrames"] = frame_annotations[subject]
        recording["omnifallActionsMs"] = action_annotations[subject]
        timings = align_fall_intervals(recording, video)
        envelopes = [(min(author[0], omni[0]), max(author[1], omni[1])) for author, omni in timings]
        group = "heldout" if subject in held_out else "development"
        splits[group].extend(positive_clips(recording, args.view, envelopes, timings))
        splits[group].extend(adl_clips(recording, args.view, envelopes))
    write_result(args.work_dir, f"edf-view{args.view}-poses.json", {**metadata, "recordings": recordings})
    for group, clips in splits.items():
        filename = f"edf-{group}-poses.json"
        write_result(args.work_dir, filename, {
            **metadata,
            "view": args.view,
            "split": group,
            "subjects": sorted({clip["subject"] for clip in clips}),
            "fallTiming": (f"The envelope of the matched official EDF view{args.view} frame annotation "
                           "(indexed from frame 1 at the RGB video FPS) and OmniFall temporal label; "
                           "both intervals also provided separately"),
            "nonfallTiming": f"OmniFall EDF view{args.view} labels, nonoverlap with both fall and fallen annotation spans",
            "clips": clips,
        })
        print(f"{filename}: {dict(Counter(clip['class'] for clip in clips))}")


if __name__ == "__main__":
    main()
