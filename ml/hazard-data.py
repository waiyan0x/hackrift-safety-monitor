"""Match field-captured ROD annotations to images for a cone detector experiment."""

import argparse
import csv
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

import numpy as np
import requests


IMAGE_ROOT = (
    'https://huggingface.co/datasets/Abtinz/Obstacle-Detection-Dataset-YOLO/'
    'resolve/103b38ccb6c80be269e5c7288e63b828d6f54e0b/'
)
CLASSES = {'bench': 17, 'dustbin': 9, 'fire_hydrant': 19, 'manhole': 11, 'pole': 6, 'traffic_cone': 18}
GEOMETRY = ('x_center', 'y_center', 'width', 'height')


def load_release(cache):
    by_class = defaultdict(list)
    records = {}
    for split in ('train', 'valid', 'test'):
        path = cache / f'{split}.csv'
        fetch(f'{IMAGE_ROOT}{split}/metadata.csv', path)
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                image = f'{split}/{row["file_name"]}'
                boxes = json.loads(row['bboxes_yolo'])
                records[image] = [tuple(box[key] for key in GEOMETRY) for box in boxes if box['class_id'] == 18]
                for box in boxes:
                    by_class[box['class_id']].append((image, tuple(box[key] for key in GEOMETRY)))
    return by_class, records


def match_field_images(annotations, by_class, records):
    for category, class_id in CLASSES.items():
        source = by_class[class_id]
        geometry = np.array([box for _, box in source])
        used = set()
        previous_number = -100
        capture_group = 0
        image_names = sorted((annotations / category).rglob('*.txt'))
        for path in sorted(image_names, key=lambda item: item.name):
            image_numbers = re.fullmatch(r'IMG_E?(\d+)', path.stem)
            if not image_numbers:
                continue
            number = int(image_numbers[1])
            if number < previous_number or number - previous_number > 3:
                capture_group += 1
            previous_number = number

            matches = set()
            for line in path.read_text().splitlines():
                fields = line.split()
                if len(fields) != 5:
                    continue
                original = np.array(list(map(float, fields[1:])))
                nearby = np.flatnonzero(np.max(np.abs(geometry - original), axis=1) < 0.0008)
                if len(nearby) == 1:
                    matches.add(source[nearby[0]][0])

            if len(matches) != 1:
                continue
            image, = matches
            if image in used or (category != 'traffic_cone' and records[image]):
                continue
            used.add(image)
            yield {
                'image': image,
                'image_url': f'{IMAGE_ROOT}{image}',
                'source_annotation': path.relative_to(annotations).as_posix(),
                'group': f'{category}-{capture_group}',
                'boxes': records[image],
            }


def split_captures(rows):
    groups = defaultdict(list)
    for row in rows:
        category = row['group'].rsplit('-', 1)[0]
        if row['group'] not in groups[category]:
            groups[category].append(row['group'])

    test = {group for category in groups for group in groups[category][1::5]}
    validation = {group for category in groups for group in groups[category][3::5]}
    for row in rows:
        row['split'] = 'test' if row['group'] in test else 'valid' if row['group'] in validation else 'train'


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                response = requests.get(url, timeout=25)
                response.raise_for_status()
                path.write_bytes(response.content)
                return
            except requests.RequestException:
                if attempt == 2:
                    raise
                sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path, help='The source ROD GitHub annotations directory')
    parser.add_argument('cache', type=Path, help='Local working directory for manifests and image pixels')
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    by_class, labels = load_release(args.cache)
    rows = list(match_field_images(args.annotations, by_class, labels))
    split_captures(rows)
    (args.cache / 'field-images.json').write_text(json.dumps(rows, indent=2) + '\n')

    for split in ('train', 'valid', 'test'):
        entries = [row for row in rows if row['split'] == split]
        positive = sum(bool(row['boxes']) for row in entries)
        print(f'{split}: {positive} cone-positive / {len(entries) - positive} negative scenes', flush=True)

    if not args.metadata_only:
        with ThreadPoolExecutor(max_workers=12) as pool:
            list(pool.map(lambda row: fetch(row['image_url'], args.cache / row['image']), rows))


if __name__ == '__main__':
    main()
