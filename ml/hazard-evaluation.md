# Traffic cone detector experiment

The monitor’s pretrained detector has no traffic cone class. We first trained a small one-class convolutional network to locate a cone in a still image, then fine-tuned SSDLite for use in the monitor. The benchmark measures cone boxes in photos. The monitor reports a visible cone as a possible obstruction.

## Data and splits

The [ROD paper](https://arxiv.org/abs/2611.00681) describes the authors’ field captures and the licenses of the separately sourced collections. This experiment uses only field captures matched from the [authors’ MIT-licensed annotation repository](https://github.com/Real-time-Obstacle-Detector/ROD-Dataset/tree/026da6f8b82d252f7c6131af92714b852e904cc2) to the [published image release](https://huggingface.co/datasets/Abtinz/Obstacle-Detection-Dataset-YOLO/tree/103b38ccb6c80be269e5c7288e63b828d6f54e0b). The full image release remains with the publisher. One credited field image is available in the [photo test fixtures](../samples/photos/). The matching script records each source annotation and its release image URL.

All 209 original cone images matched uniquely. Negative examples are 405 author-captured images of street furniture with no cone annotated in the corresponding release row. Nearby sequential capture filenames stay in one split because adjacent frames from a burst can be highly similar. The split has 299 training, 129 validation and 186 test images. The 186 test images include 45 cone-positive images. The naming-based groups approximate capture sequences and do not establish site independence.

## Results

Each model emits at most one box per image. A prediction counts as correct at an intersection over union of at least 0.50 with an annotated cone. The model checkpoint and confidence threshold are selected on validation F1. Both experiments report against the same test split.

- The initial model located 31 of 45 cone-positive images and emitted 106 false predictions. Test precision was 22.6%, recall was 68.9% and F1 was 34.1%.
- Penalizing the three strongest false responses in each training image located 17 of 45 cone-positive images and emitted 20 false predictions. Test precision was 45.9%, recall was 37.8% and F1 was 41.5%.

The hard-negative penalty reduced false predictions at the cost of missed cones. The photographed routes and viewpoints differ from a fixed Singapore campus camera. The experiment stays outside the monitor’s alert path.

## Fine-tuned SSDLite

The follow-up fine-tuned a [TorchVision SSDLite detector with a MobileNetV3 Large backbone](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) from the official COCO checkpoint. It retained pretrained localization, replaced the class head with cone and background classes, and included difficult negative anchors in training. The checkpoint and confidence threshold were selected on the same validation split. The earlier compact CNN’s threshold was selected again on the same confidence grid so both models used their best validation F1.

- The compact CNN localized 23 of 45 cone-positive images with 35 false predictions. Test precision was 39.7% and recall was 51.1% at a 0.10 confidence threshold.
- Fine-tuned SSDLite localized 42 of 45 cone-positive images with 4 false predictions. Test precision was 91.3% and recall was 93.3% at a 0.40 confidence threshold.

The exported ONNX graph takes a batch of one 320 × 320 stretched RGB photo in planar float32 format with values from 0 to 255. It returns one cone score and one normalized `x1, y1, x2, y2` box. ONNX Runtime output matched PyTorch for the checked holdout photo. In headless Chrome on the development Mac, local single-threaded ONNX Runtime Web 1.31.1 initialization took 227 ms and ten warm inferences had a 31.35 ms median and 32.5 ms p90. The model graph is 8,910,757 bytes. These timings exclude MediaPipe and do not measure simultaneous camera inference.

The browser evaluation used the same 186 images and the same 0.40 confidence threshold with default Canvas 2D smoothing. It localized 39 of 45 cone-positive images with 4 false predictions, giving 90.7% precision and 86.7% recall. The controlled training comparison above uses Pillow bilinear downsampling for both models.

See [hazard-evaluation-v2.json](hazard-evaluation-v2.json) for the comparison counts. The photos, environments, and test results do not establish accuracy on a fixed campus camera.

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

Install torchvision, onnx and onnxruntime for the second experiment and export.

```sh
curl -fL https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth -o /tmp/hackrift-cone-data/ssdlite-coco.pth
python3 ml/hazard-transfer.py /tmp/hackrift-cone-data /tmp/hackrift-cone-data/ssdlite-coco.pth /tmp/hackrift-cone-data/transfer --baseline /tmp/hackrift-cone-data/hard-negatives.json --epochs 20
python3 ml/hazard-export.py /tmp/hackrift-cone-data/ssdlite-coco.pth /tmp/hackrift-cone-data/transfer.pt /tmp/hackrift-cone-data/hazard-model.onnx
```

For the browser check, serve the ONNX graph and `onnxruntime-web@1.31.1` assets on localhost. Create a WASM session with one thread. For each `test` record in `field-images.json`, draw the source photo to a 320 × 320 Canvas 2D context, read its RGB channels into the `pixels` tensor, and run the graph. Apply the 0.40 confidence threshold and evaluate its `boxes` output against the record’s annotations with the same 0.50 minimum intersection over union.
