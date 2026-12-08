"""Create a reproducible real-image pilot split without copying source data."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random

import yaml

from .runtime import PROJECT_ROOT


def select_groups(groups, count, seed):
    """Select whole source groups, approximately proportional to each dataset."""
    if count < 0 or count > sum(map(len, groups.values())):
        raise ValueError('Requested image count exceeds available images')
    if count == 0:
        return set()

    def pick(keys, target):
        reachable = {0: None}
        for key in keys:
            size = len(groups[key])
            for total in sorted(list(reachable), reverse=True):
                new = total + size
                if new <= target and new not in reachable:
                    reachable[new] = (total, key)
            if target in reachable:
                break
        total = max(reachable)
        chosen = set()
        cursor = total
        while cursor:
            cursor, key = reachable[cursor]
            chosen.add(key)
        return chosen, total

    by_dataset = defaultdict(list)
    for key in sorted(groups):
        # Canonical groups can contain multiple datasets; keep them indivisible.
        family = tuple(sorted({r['dataset'] for r in groups[key]}))
        by_dataset[family].append(key)
    total = sum(map(len, groups.values()))
    selected = set()
    used = 0
    for family, keys in sorted(by_dataset.items()):
        random.Random(f'{seed}:{family}').shuffle(keys)
        quota = count * sum(len(groups[k]) for k in keys) // total
        chosen, size = pick(keys, quota)
        selected.update(chosen)
        used += size
    remaining = sorted(set(groups) - selected)
    random.Random(seed).shuffle(remaining)
    chosen, size = pick(remaining, count - used)
    if used + size != count:
        raise ValueError(f'Cannot select exactly {count} images while preserving whole source groups')
    return selected | chosen


def build_subset(rows, train_count=1000, val_count=1000, seed=42):
    real = [r for r in rows if r['combined'] == 'True' and r['synthetic'] == 'False']
    groups = defaultdict(list)
    for row in real:
        groups[row['group']].append(row)
    for group in groups.values():
        if len({r['split'] for r in group}) != 1:
            raise ValueError('Source manifest already has a group crossing splits')
    train_groups = {k: v for k, v in groups.items() if v[0]['split'] == 'train'}
    original_val = {k: v for k, v in groups.items() if v[0]['split'] == 'val'}
    original_test = {k: v for k, v in groups.items() if v[0]['split'] == 'test'}
    original_val_count = sum(map(len, original_val.values()))
    if val_count >= original_val_count:
        added = select_groups(train_groups, val_count - original_val_count, seed)
        val_keys = set(original_val) | added
    else:
        added = set()
        val_keys = select_groups(original_val, val_count, seed)
    train_keys = select_groups({k: v for k, v in train_groups.items() if k not in added}, train_count, seed + 1)
    keys = {'train': train_keys, 'val': val_keys, 'test': set(original_test)}
    result = {split: [r for key in sorted(chosen) for r in groups[key]] for split, chosen in keys.items()}
    for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if keys[left] & keys[right]:
            raise ValueError(f'Source group overlap: {left}/{right}')
        if {r['image_sha256'] for r in result[left]} & {r['image_sha256'] for r in result[right]}:
            raise ValueError(f'Duplicate image content: {left}/{right}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('D:/dataset/rail/yolo'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--train', type=int, default=1000)
    parser.add_argument('--val', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    root = args.root.resolve()
    destination = (args.output or root / f'subsets/real_{args.train}train_{args.val}val').resolve()
    with (root / 'manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    chosen = build_subset(rows, args.train, args.val, args.seed)
    for split_rows in chosen.values():
        for row in split_rows:
            if not Path(row['image']).is_file() or not Path(row['label']).is_file():
                raise FileNotFoundError(row['image'])
    destination.mkdir(parents=True, exist_ok=True)
    for split, split_rows in chosen.items():
        (destination / f'{split}.txt').write_bytes(''.join(r['image'] + '\n' for r in split_rows).encode('utf-8'))
    source = yaml.safe_load((root / 'data_real.yaml').read_text('utf-8'))
    data_path = destination / 'data.yaml'
    data_path.write_text(yaml.safe_dump({'path': destination.as_posix(), 'train': 'train.txt', 'val': 'val.txt',
                                       'test': 'test.txt', 'names': source['names']}, sort_keys=False), 'utf-8')
    with (destination / 'selection.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['subset_split', *rows[0]])
        writer.writeheader()
        for split, split_rows in chosen.items():
            writer.writerows(dict(row, subset_split=split) for row in split_rows)
    report = {'seed': args.seed, 'real_images_only': True, 'source_manifest': str(root / 'manifest.csv'),
              'counts': {k: len(v) for k, v in chosen.items()},
              'by_dataset': {k: dict(Counter(r['dataset'] for r in v)) for k, v in chosen.items()},
              'group_overlap': 0, 'cross_split_duplicate_images': 0,
              'test_preserved': True,
              'requires_fresh_training': 'Validation includes former training images. Start from official pretrained weights; do not resume the old run.'}
    (destination / 'report.json').write_text(json.dumps(report, indent=2), 'utf-8')
    config = yaml.safe_load((PROJECT_ROOT / 'configs/train.yaml').read_text('utf-8'))
    config.update(data=data_path.as_posix(), name=f'yolo26n_real_{args.train}train_{args.val}val')
    config_path = PROJECT_ROOT / 'configs' / f'train_{args.train}_{args.val}.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), 'utf-8')
    print(json.dumps({'data': str(data_path), 'config': str(config_path), **report}, indent=2))


if __name__ == '__main__':
    main()
