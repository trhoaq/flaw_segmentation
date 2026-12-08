import pytest

from railflaw_seg.subset import build_subset, select_groups


def test_selection_keeps_whole_groups_and_exact_count():
    groups = {str(i): [{'dataset': 'A' if i % 2 else 'B'}] * (i % 4 + 1) for i in range(30)}
    selected = select_groups(groups, 23, 42)
    assert sum(len(groups[k]) for k in selected) == 23
    assert selected == select_groups(dict(reversed(list(groups.items()))), 23, 42)
    with pytest.raises(ValueError):
        select_groups({'one': [{'dataset': 'A'}] * 3}, 2, 42)


def test_pilot_extends_validation_without_touching_test():
    rows = [dict(dataset='A', group=str(i), split='train' if i < 20 else 'val' if i < 24 else 'test',
                 image_sha256=str(i), combined='True', synthetic='False') for i in range(30)]
    result = build_subset(rows, train_count=10, val_count=8)
    assert {k: len(v) for k, v in result.items()} == {'train': 10, 'val': 8, 'test': 6}
    assert {str(i) for i in range(20, 24)} <= {r['group'] for r in result['val']}
    assert result['test'] == sorted(rows[24:], key=lambda r: r['group'])
    assert not ({r['group'] for r in result['train']} & {r['group'] for r in result['val']})


def test_duplicate_content_across_splits_is_rejected():
    rows = [dict(dataset='A', group=str(i), split=split, image_sha256='duplicate',
                 combined='True', synthetic='False') for i, split in enumerate(['train', 'val', 'test'])]
    with pytest.raises(ValueError, match='Duplicate image'):
        build_subset(rows, 1, 1)
