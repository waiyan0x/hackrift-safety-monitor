"""Train and evaluate a compact one-class detector on field-captured ROD images."""

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


SIZE = 128
GRID = 16
SEED = 2746
THRESHOLDS = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


def create_model():
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(20, 24, 3, padding=1), nn.ReLU(),
        nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
        nn.Conv2d(24, 5, 1),
    )


def encode_targets(rows, *, flipped=False):
    output = np.zeros((len(rows), 5, GRID, GRID), dtype=np.float32)
    for index, row in enumerate(rows):
        for x, y, width, height in row['boxes']:
            grid_x = (1 - x if flipped else x) * GRID
            grid_y = y * GRID
            column, line = min(GRID - 1, int(grid_x)), min(GRID - 1, int(grid_y))
            output[index, :, line, column] = (1, grid_x - column, grid_y - line, width, height)
    return torch.from_numpy(output)


def load_samples(cache, size=SIZE, *, uint8=False):
    grouped = defaultdict(list)
    seen = set()
    rows = json.loads((cache / 'field-images.json').read_text())
    order = {'test': 0, 'valid': 1, 'train': 2}
    for row in sorted(rows, key=lambda item: order[item['split']]):
        with Image.open(cache / row['image']) as picture:
            rgb = picture.convert('RGB')
            digest = hashlib.sha256(rgb.tobytes()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            pixels = np.array(rgb.resize((size, size), Image.Resampling.BILINEAR))
        grouped[row['split']].append((pixels, row))

    data = {}
    for split, examples in grouped.items():
        pixels, labels = zip(*examples)
        images = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2)
        if not uint8:
            images = images.float() / 255
        data[split] = (images, labels)
    return data


def train_epoch(model, optimizer, images, rows, device, hard_negatives):
    targets = encode_targets(rows).to(device)
    flipped_targets = encode_targets(rows, flipped=True).to(device)
    total = 0.0
    for batch in torch.randperm(len(images)).split(24):
        pixels = images[batch].to(device)
        flip = torch.rand(len(batch), 1, 1, 1, device=device) > 0.5
        pixels = torch.where(flip, pixels.flip(-1), pixels)
        labels = torch.where(flip, flipped_targets[batch], targets[batch])
        gain = torch.rand(len(batch), 1, 1, 1, device=device) * 0.55 + 0.75
        pixels = ((pixels - 0.5) * gain + 0.5).clamp(0, 1)
        logits = model(pixels)
        objectness = labels[:, :1]
        binary_loss = F.binary_cross_entropy_with_logits(logits[:, :1], objectness, reduction='none')
        focal_loss = ((1 - (-binary_loss).exp()).square() * binary_loss * (1 + 12 * objectness)).mean()
        box_loss = F.smooth_l1_loss(logits[:, 1:].sigmoid(), labels[:, 1:], reduction='none')
        loss = focal_loss + 2 * (box_loss * objectness).sum() / objectness.sum().clamp(min=1)
        if hard_negatives:
            false_scores = (binary_loss * (1 - objectness)).flatten(1)
            loss = loss + 0.2 * false_scores.topk(3).values.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.detach().item() * len(batch)
    return total / len(images)


def overlap(box, label):
    x, y, width, height = box
    target_x, target_y, target_width, target_height = label
    left = max(x - width / 2, target_x - target_width / 2)
    top = max(y - height / 2, target_y - target_height / 2)
    right = min(x + width / 2, target_x + target_width / 2)
    bottom = min(y + height / 2, target_y + target_height / 2)
    intersection = max(0, right - left) * max(0, bottom - top)
    return intersection / (width * height + target_width * target_height - intersection)


@torch.inference_mode()
def validate(model, images, rows, device):
    outputs = torch.cat([model(batch.to(device)).sigmoid().cpu() for batch in images.split(24)]).numpy()
    scores = []
    for output, row in zip(outputs, rows):
        grid_y, grid_x = np.unravel_index(output[0].argmax(), (GRID, GRID))
        score, x, y, width, height = output[:, grid_y, grid_x]
        box = ((grid_x + x) / GRID, (grid_y + y) / GRID, width, height)
        matching = any(overlap(box, target) >= 0.5 for target in row['boxes'])
        scores.append((float(score), matching, bool(row['boxes'])))
    return scores


def metrics(scores, threshold):
    true_positives = sum(score >= threshold and match for score, match, positive in scores)
    false_positives = sum(score >= threshold and not match for score, match, positive in scores)
    positives = sum(positive for score, match, positive in scores)
    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, positives)
    return {
        'images': len(scores), 'positive_images': positives,
        'true_positives': true_positives, 'false_positives': false_positives,
        'precision': round(precision, 4), 'recall': round(recall, 4),
        'f1': round(2 * precision * recall / max(1e-12, precision + recall), 4),
    }


def write_weights(model, output, threshold, metrics_by_split):
    layers = []
    for layer in model:
        if isinstance(layer, nn.Conv2d):
            layers.append({
                'inputs': layer.in_channels, 'outputs': layer.out_channels,
                'kernel': layer.kernel_size[0], 'stride': layer.stride[0],
                'weights': layer.weight.detach().cpu().flatten().numpy().round(6).tolist(),
                'bias': layer.bias.detach().cpu().numpy().round(6).tolist(),
            })
    output.write_text(json.dumps({
        'size': SIZE, 'label': 'traffic cone', 'threshold': threshold, 'layers': layers,
        'evaluation': metrics_by_split,
    }, separators=(',', ':')) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--hard-negatives', action='store_true')
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    sets = load_samples(args.cache)
    model = create_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best_f1 = -1
    for epoch in range(args.epochs):
        loss = train_epoch(model, optimizer, *sets['train'], device, args.hard_negatives)
        if (epoch + 1) % 5 != 0 and epoch + 1 != args.epochs:
            continue
        scores = validate(model, *sets['valid'], device)
        threshold, result = max(((t, metrics(scores, t)) for t in THRESHOLDS), key=lambda item: item[1]['f1'])
        print(f'epoch {epoch + 1} loss {loss:.4f} validation @{threshold:.2f} {result}', flush=True)
        if result['f1'] > best_f1:
            best_f1 = result['f1']
            best_state = copy.deepcopy(model.state_dict())
            best_threshold = threshold
            best_validation = result

    model.load_state_dict(best_state)
    test_result = metrics(validate(model, *sets['test'], device), best_threshold)
    print(f'final test @{best_threshold:.2f} {test_result}', flush=True)
    write_weights(model, args.output, best_threshold, {'validation': best_validation, 'test': test_result})


if __name__ == '__main__':
    main()
