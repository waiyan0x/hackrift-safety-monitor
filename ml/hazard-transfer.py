"""Fine-tune and compare a pretrained SSDLite detector on ROD field photos."""

import argparse
import copy
import hashlib
import json
import runpy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import box_iou


BASELINE = runpy.run_path(str(Path(__file__).with_name('hazard-train.py')))
SIZE = 320
SEED = BASELINE['SEED']
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
COCO_SHA256 = 'a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2'


def create_model(checkpoint):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != COCO_SHA256:
        raise ValueError('The official TorchVision SSDLite COCO checkpoint checksum did not match.')
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.backbone.features[0].requires_grad_(False)
    head = model.head.classification_head
    anchor_counts = model.anchor_generator.num_anchors_per_location()
    for block, anchor_count in zip(head.module_list, anchor_counts):
        original = block[-1]
        detector = nn.Conv2d(original.in_channels, anchor_count * 2, kernel_size=1)
        with torch.no_grad():
            detector.weight.normal_(0, 0.01)
            detector.bias.zero_()
            detector.bias[1::2].fill_(-2.0)
        block[-1] = detector
    head.num_columns = 2
    return model.eval()


@torch.inference_mode()
def make_anchors(model):
    pixels = torch.zeros(1, 3, SIZE, SIZE)
    features = list(model.backbone(pixels).values())
    return model.anchor_generator(ImageList(pixels, [(SIZE, SIZE)]), features)[0].clone()


def encode_boxes(model, anchors, rows, *, flipped=False):
    classes = torch.zeros((len(rows), len(anchors)), dtype=torch.long)
    offsets = torch.zeros((len(rows), len(anchors), 4))
    for index, row in enumerate(rows):
        if not row['boxes']:
            continue
        boxes = []
        for x, y, width, height in row['boxes']:
            x = 1 - x if flipped else x
            boxes.append((x - width / 2, y - height / 2, x + width / 2, y + height / 2))
        boxes = torch.tensor(boxes).clamp(0, 1) * SIZE
        matches = model.proposal_matcher(box_iou(boxes, anchors))
        positive = matches >= 0
        classes[index, positive] = 1
        offsets[index, positive] = model.box_coder.encode_single(boxes[matches[positive]], anchors[positive])
    return classes, offsets


def predict(model, pixels):
    return model.head(list(model.backbone(pixels).values()))


def train_epoch(model, optimizer, images, labels, flipped_labels, device, batch_size):
    # The field set is small, so retain the pretrained batch-normalization statistics.
    model.eval()
    total = 0.0
    for batch in torch.randperm(len(images)).split(batch_size):
        pixels = images[batch].to(device=device, dtype=torch.float32) / 127.5 - 1
        flip = torch.rand(len(batch), 1, 1, device=device) > 0.5
        pixels = torch.where(flip.unsqueeze(-1), pixels.flip(-1), pixels)
        classes = torch.where(flip.squeeze(-1), flipped_labels[0][batch], labels[0][batch])
        offsets = torch.where(flip, flipped_labels[1][batch], labels[1][batch])
        gain = torch.rand(len(batch), 1, 1, 1, device=device) * 0.40 + 0.80
        output = predict(model, (pixels * gain).clamp(-1, 1))
        positive = classes == 1
        class_loss = F.cross_entropy(output['cls_logits'].transpose(1, 2), classes, reduction='none')
        negatives = class_loss.masked_fill(positive, 0).topk(48, dim=1).values
        neg_count = (3 * positive.sum(dim=1, keepdim=True)).clamp(12, 48)
        selected = torch.arange(48, device=device).unsqueeze(0) < neg_count
        box_loss = F.smooth_l1_loss(output['bbox_regression'], offsets, reduction='none').sum(dim=-1)
        normalization = positive.sum().clamp(min=len(batch) * 3)
        loss = (((class_loss + box_loss) * positive).sum() + (negatives * selected).sum()) / normalization
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.detach().item() * len(batch)
    return total / len(images)


class BestCone(nn.Module):
    """Returns one score and one normalized x1/y1/x2/y2 box per RGB input."""

    def __init__(self, detector, anchors):
        super().__init__()
        self.detector = detector
        self.register_buffer('anchors', anchors)

    def forward(self, pixels):
        output = predict(self.detector, pixels / 127.5 - 1)
        probabilities = output['cls_logits'].softmax(dim=-1)[..., 1]
        scores, best = probabilities.max(dim=1)
        chosen = best[:, None, None].expand(-1, 1, 4)
        offsets = output['bbox_regression'].gather(1, chosen).squeeze(1)
        boxes = self.detector.box_coder.decode_single(offsets, self.anchors[best])
        return scores, (boxes / SIZE).clamp(0, 1)


@torch.inference_mode()
def evaluate(detector, images, rows, device):
    scores = []
    for start in range(0, len(images), 16):
        pixels = images[start:start + 16].to(device=device, dtype=torch.float32)
        predictions, boxes = detector(pixels)
        for score, box, row in zip(predictions.cpu().tolist(), boxes.cpu().tolist(), rows[start:start + 16]):
            left, top, right, bottom = box
            xywh = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
            matches = any(BASELINE['overlap'](xywh, truth) >= 0.5 for truth in row['boxes'])
            scores.append((score, matches, bool(row['boxes'])))
    return scores


def operating_points(scores):
    results = [(threshold, BASELINE['metrics'](scores, threshold)) for threshold in THRESHOLDS]
    return {
        'best_validation_f1': max(results, key=lambda item: item[1]['f1']),
        'at_least_80pct_validation_precision': max(
            (item for item in results if item[1]['precision'] >= 0.8),
            key=lambda item: (item[1]['recall'], item[1]['precision']), default=None,
        ),
    }


def summarize(validation, test):
    return {
        name: {'threshold': point[0], 'validation': point[1], 'test': BASELINE['metrics'](test, point[0])}
        for name, point in operating_points(validation).items() if point is not None
    }


def compare_baseline(weights, cache):
    model = BASELINE['create_model']().eval()
    arrays = json.loads(weights.read_text())['layers']
    for layer, array in zip((mod for mod in model if isinstance(mod, nn.Conv2d)), arrays):
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(array['weights']).reshape_as(layer.weight))
            layer.bias.copy_(torch.tensor(array['bias']))
    sets = BASELINE['load_samples'](cache)
    return summarize(*(BASELINE['validate'](model, *sets[name], torch.device('cpu')) for name in ('valid', 'test')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('coco_checkpoint', type=Path)
    parser.add_argument('output', type=Path, help='Prefix for the fine-tuned checkpoint and metrics')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = create_model(args.coco_checkpoint)
    anchors = make_anchors(model)
    sets = BASELINE['load_samples'](args.cache, SIZE, uint8=True)
    images, rows = sets['train']
    labels = tuple(target.to(device) for target in encode_boxes(model, anchors, rows))
    flipped = tuple(target.to(device) for target in encode_boxes(model, anchors, rows, flipped=True))
    model.to(device)
    runner = BestCone(model, anchors.to(device)).eval()
    optimizer = torch.optim.AdamW([
        {'params': list(model.backbone.parameters()) + list(model.head.regression_head.parameters()), 'lr': 0.00025},
        {'params': model.head.classification_head.parameters(), 'lr': 0.001},
    ])
    best_f1 = -1
    for epoch in range(args.epochs):
        loss = train_epoch(model, optimizer, images, labels, flipped, device, args.batch_size)
        if (epoch + 1) % 2 != 0 and epoch + 1 != args.epochs:
            continue
        scores = evaluate(runner, *sets['valid'], device)
        threshold, info = operating_points(scores)['best_validation_f1']
        print(f'epoch {epoch + 1} loss {loss:.4f} validation @{threshold:.2f} {info}', flush=True)
        if info['f1'] > best_f1:
            best_f1 = info['f1']
            best_epoch = epoch + 1
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_validation = copy.deepcopy(scores)

    model.load_state_dict(best)
    test = evaluate(runner, *sets['test'], device)
    results = {'best_epoch': best_epoch, 'ssdlite': summarize(best_validation, test)}
    if args.baseline:
        results['baseline'] = compare_baseline(args.baseline, args.cache)
    torch.save(best, args.output.with_suffix('.pt'))
    args.output.with_suffix('.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
