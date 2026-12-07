# Local fall classifier experiment

The classifier uses a two-second history of MediaPipe landmarks. Seven features capture torso angle, starting and ending posture, and the speed and amount of vertical movement. A regularized logistic regression learns how to weight those features. Its score is suitable for comparison on prerecorded clips and does not represent a calibrated probability of injury or a reliable emergency alert.

## Data and attribution

GMDCSA24 v2.1 was created by Ekram Alam, Abu Sufian, Paramartha Dutta, Marco Leo and Ismail A. Hameed. The dataset contains staged falls and activities of daily living. The source videos are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the [Zenodo 2.1 release](https://zenodo.org/records/13354453). We read the videos and annotations from the [corresponding pinned GitHub commit](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/tree/5abac7693229900cf80f722e878fbb119211fc1c). The [dataset paper](https://doi.org/10.1016/j.dib.2024.110892) describes the recording conditions and annotations.

The extractor samples up to ten clips per class per subject at evenly spaced indices in filename order. A fall needs a usable onset annotation, at least 250 ms before the onset, and at least 1.1 seconds in its annotated interval. All source video and derived per-frame landmark data are kept in the scratch directory. This repository contains the learned coefficients, clip paths, and aggregate evaluation outcomes.

## Held-out results

The extractor sampled 4,982 video frames for pose estimation across 80 clips. Training used 60 clips from subjects 1–3 and fitted the model on 188 fall windows and 1,098 non-fall windows. The classes carry equal total weight, and clips contribute evenly within each class. Subject 4 was held out in full, with ten staged falls and ten daily activities.

- The learned classifier alerted on **8 of 10 staged falls** and **3 of 10 daily activities**. The remaining two falls were missed.
- The existing posture rule alerted on **1 of 10 staged falls** and **0 of 10 daily activities** on the same extracted poses.

The classifier evaluation used two consecutive eligible windows above or equal to a score of 0.5, sampled approximately 250 ms apart. A fall alert counts as detected if its first alert falls between 125 ms before the annotation onset and the earlier of 250 ms after the annotation ends or four seconds after onset. `fall-evaluation.json` records the per-clip results and the source hash of the heuristic used for comparison. Results on one actor in staged household recordings are sensitive to framing, lighting, body visibility, and the mix of chosen activities. The comparison provides no workplace or live-camera validation.

## Reproduce locally

From the project root, run `npm install` and `npm run predev` to prepare the MediaPipe model file. Set up a scratch environment with Python 3.12 and [`uv`](https://docs.astral.sh/uv/). The training run used MediaPipe 0.10.32 and OpenCV 4.13.0. This downloads approximately 0.5 GB of video data without uploading footage or credentials.

```sh
fall_work_dir=$(mktemp -d)
uv venv --python 3.12 "$fall_work_dir/.venv"
uv pip install --python "$fall_work_dir/.venv/bin/python" \
  mediapipe==0.10.32 opencv-python-headless==4.13.0.92
"$fall_work_dir/.venv/bin/python" ml/extract-fall-poses.py "$fall_work_dir"
node ml/train-fall-model.js "$fall_work_dir/poses.json"
node --test ml/fall-model.test.js
```

`src/fall-model.js` exports `FALL_WINDOW_MS` and `predictFallWindow(samples, model)`. Pass samples in chronological order as `{ timestampMs, pose, aspectRatio }`, where `pose` contains one person's MediaPipe landmarks or `null`. The result is a score between 0 and 1, or `null` when the window lacks enough recent evidence.
