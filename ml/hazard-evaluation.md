# Traffic cone detector experiment

The monitor’s pretrained detector has no traffic cone class. This experiment trained a small one-class convolutional network to locate a cone in a still image. A detected cone would still need a separate check against the marked walkway.

## Data and splits

The [ROD paper](https://arxiv.org/abs/2611.00681) describes the authors’ field captures and the licenses of the separately sourced collections. This experiment uses only field captures matched from the [authors’ MIT-licensed annotation repository](https://github.com/Real-time-Obstacle-Detector/ROD-Dataset/tree/026da6f8b82d252f7c6131af92714b852e904cc2) to the [published image release](https://huggingface.co/datasets/Abtinz/Obstacle-Detection-Dataset-YOLO/tree/103b38ccb6c80be269e5c7288e63b828d6f54e0b). The images remain with the publisher. The matching script records each source annotation and its release image URL.

All 209 original cone images matched uniquely. Negative examples are 405 author-captured images of street furniture with no cone annotated in the corresponding release row. Nearby sequential capture filenames stay in one split because adjacent frames from a burst can be highly similar. The split has 299 training, 129 validation and 186 test images. The 186 test images include 45 cone-positive images. The naming-based groups approximate capture sequences and do not establish site independence.

## Results

Each model emits at most one box per image. A prediction counts as correct at an intersection over union of at least 0.50 with an annotated cone. The model checkpoint and confidence threshold are selected on validation F1. Both experiments report against the same test split.

- The initial model located 31 of 45 cone-positive images and emitted 106 false predictions. Test precision was 22.6%, recall was 68.9% and F1 was 34.1%.
- Penalizing the three strongest false responses in each training image located 17 of 45 cone-positive images and emitted 20 false predictions. Test precision was 45.9%, recall was 37.8% and F1 was 41.5%.

The hard-negative penalty reduced false predictions at the cost of missed cones. The photographed routes and viewpoints differ from a fixed Singapore campus camera. The experiment stays outside the monitor’s alert path.

## Reproduce

Use Python with NumPy, Requests, Pillow and PyTorch installed. Both runs used Apple MPS. Pass `--device cpu` for a CPU-only run.

```sh
git clone --filter=blob:none --sparse https://github.com/Real-time-Obstacle-Detector/ROD-Dataset.git /tmp/rod-hazard-source
git -C /tmp/rod-hazard-source sparse-checkout set annotations
git -C /tmp/rod-hazard-source checkout 026da6f8b82d252f7c6131af92714b852e904cc2
python3 ml/hazard-data.py /tmp/rod-hazard-source/annotations /tmp/hackrift-cone-data
python3 ml/hazard-train.py /tmp/hackrift-cone-data /tmp/hackrift-cone-data/initial.json --device mps --epochs 35
python3 ml/hazard-train.py /tmp/hackrift-cone-data /tmp/hackrift-cone-data/hard-negatives.json --device mps --epochs 50 --hard-negatives
```
