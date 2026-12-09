# Local fall detection models

The V1 classifier uses a two-second history of MediaPipe landmarks. Seven features capture torso angle, starting and ending posture, and the speed and amount of vertical movement. A regularized logistic regression learns how to weight those features. Scores are model outputs for detecting possible falls. Their relationship to injury or emergency risk has not been calibrated.

## Data and attribution

GMDCSA24 v2.1 was created by Ekram Alam, Abu Sufian, Paramartha Dutta, Marco Leo and Ismail A. Hameed. The dataset contains staged falls and activities of daily living. The source videos are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) in the [Zenodo 2.1 release](https://zenodo.org/records/13354453). We read the videos and annotations from the [corresponding pinned GitHub commit](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/tree/5abac7693229900cf80f722e878fbb119211fc1c). The [dataset paper](https://doi.org/10.1016/j.dib.2024.110892) describes the recording conditions and annotations.

The extractor samples up to ten clips per class per subject at evenly spaced indices in filename order. A fall needs a usable onset annotation, at least 250 ms before the onset, and at least 1.1 seconds in its annotated interval. The extractor keeps source video and derived per-frame landmark data in the scratch directory. The repository includes three credited [video test fixtures](../samples/videos/), learned coefficients, clip paths, and aggregate evaluation outcomes.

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

## V2 comparator

V2 uses the same inference interface and retains the original model weights. We expanded GMDCSA24 extraction to 154 eligible clips and sampled 10,086 frames. Subjects 1–3 supplied all 119 training and validation clips (384 fall windows and 2,342 non-fall windows in the final fit). Each validation fold withheld an entire subject. We compared regularized logistic regression with variants that give more weight to difficult negative windows. The selected recipe used an alert threshold of 0.75. Selection prioritized fall recall with at most 20% false alerts on daily activities in validation. The selected policy detected 57 of 58 staged falls and falsely alerted on 10 of 61 daily activities across the three validation folds.

On the **original 20 Subject 4 clips**, V1 detected 8 of 10 falls with 3 false alerts in 10 daily-activity clips. V2 detected 5 of 10 with 2 false alerts. The rule detected 1 of 10 with no false alerts. On the **expanded 35 Subject 4 clips**, V1 detected 12 of 15 falls with 6 false alerts in 20 daily-activity clips. V2 detected 9 of 15 with 4 false alerts. The rule detected 1 of 15 with no false alerts. Subject 4 supplied no training examples or threshold measurements. This is the same actor used to evaluate V1.

The **external UR Fall sample** used 12 separately sourced clips. V1 and V2 each detected 5 of 6 annotated falls. V2 reduced the false alerts on six everyday-activity clips from three to one. The existing rule detected none of the six falls, with zero false alerts on the everyday clips. All evaluated clips had enough pose evidence to score. None of the UR Fall clips informed model fitting or threshold selection.

The UR Fall Detection Dataset is by Bogdan Kwolek and Michał Kępski and was used for local noncommercial research evaluation. We took the RGB half of each original side-view preview and applied the source’s per-frame fall labels. The dataset is licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and its recordings stay outside the repository. [Source dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) · [Dataset paper](https://doi.org/10.1016/j.cmpb.2014.09.005)

The external sample favours V2 on specificity at the same recall. The Subject 4 sample shows a cost in recall. V2 remains a historical comparator. Field performance is still unmeasured.

After reproducing V1 above, keep its scratch landmarks and extract the expanded and external sets into a second scratch directory.

```sh
fall_v2_dir=$(mktemp -d)
PYTHONDONTWRITEBYTECODE=1 "$fall_work_dir/.venv/bin/python" \
  ml/extract-fall-poses.py "$fall_v2_dir" --per-class 100
PYTHONDONTWRITEBYTECODE=1 "$fall_work_dir/.venv/bin/python" \
  ml/extract-urfall-poses.py "$fall_v2_dir"
node ml/train-fall-v2.js "$fall_v2_dir/poses.json" \
  "$fall_work_dir/poses.json" "$fall_v2_dir/urfall-poses.json"
```

`fall-model-v2.json` contains the selected model. `fall-evaluation-v2.json` records the validation comparison, the live rule's source hash, and all three held-out comparisons with individual outcomes.

## V3 temporal model

V3 learns from a 2.4-second sequence of pose landmarks. Its features describe coordinated hip and shoulder descent, how long the person stays low, and whether they recover. Training uses 3,878 windows from 233 clips across GMDCSA24 subjects 1–3 and EDF subjects 1–4. Each validation fold withholds an entire participant. The selected logistic model requires two consecutive scores of at least 0.61. In subject-separated validation, it detected 57 of 58 GMDCSA24 falls with 14 false alerts on 61 daily activities, and 25 of 32 EDF falls with 19 false alerts on 82 activities.

On the 58 additional UR Fall clips, V1 caught **16 of 24 falls** with **24 false alerts on 34 activities**. V3 caught **17 of 24 falls** with **23 false alerts**. On expanded GMDCSA24, V3 reduced false alerts from 6 to 4 and detected 9 of 15 falls, down from 12. On the reserved EDF participant, both versions detected 6 of 8 falls with 4 false alerts on 23 activities. The Model accuracy page also includes the original, overlapping GMDCSA24 subset and the disjoint 12-clip UR Fall set. The test clips were held out of fitting and threshold calibration. These results come from staged falls.

Camera and Video use V3 to log possible falls. Camera can also play a prompt to check the scene if the speaker is enabled. The app clears temporal evidence after a tracking gap longer than 500 ms. The Model accuracy page replays the staged pose sequences through this alert logic. It reports 8 of 15 falls and 4 false alerts on 20 daily activities for expanded GMDCSA24, and 16 of 24 falls and 22 false alerts on 34 daily activities for the additional UR clips. The report retains the original feature-only scores alongside these replay counts. Live campus performance is still unmeasured.

EDF view 1 recordings and original fall times are from Zhong Zhang, Christopher Conly and Vassilis Athitsos. We used activity timing from the OmniFall annotations to segment the recordings. The V3 weights are shared for noncommercial research under CC BY-NC-SA 4.0. The UR Fall clips were used for local evaluation. [EDF data and CC BY 4.0 license](https://zenodo.org/records/15494102) · [EDF paper](https://doi.org/10.1007/978-3-319-14364-4_19) · [OmniFall annotations and license](https://huggingface.co/datasets/simplexsigil2/omnifall)

To reproduce V3, use the original and expanded GMDCSA24 pose files from the earlier instructions. Download the official EDF ZIP and OmniFall `labels/edf.csv`, then run the following commands. The EDF extractor keeps subjects 1–4 and the reserved subject 5 in separate files.

```sh
edf_work_dir=$(mktemp -d)
"$fall_work_dir/.venv/bin/python" ml/extract-edf-poses.py \
  "$edf_work_dir" /path/to/EDF.zip /path/to/edf.csv \
  --view 1 --development-subjects 1 2 3 4 --heldout-subjects 5
"$fall_work_dir/.venv/bin/python" ml/extract-urfall-poses.py "$fall_v2_dir" --subset untouched
node ml/train-fall-v3.js "$fall_v2_dir/poses.json" "$edf_work_dir/edf-development-poses.json"
node ml/evaluate-fall-v3.js \
  "$fall_v2_dir/poses.json" "$fall_work_dir/poses.json" \
  "$fall_v2_dir/urfall-poses.json" "$fall_v2_dir/urfall-untouched-poses.json" \
  "$edf_work_dir/edf-heldout-poses.json"
```
