import csv
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from railflaw_seg.areas import write_prediction_areas


def prediction(masks):
    data = Mock()
    data.cpu.return_value.numpy.return_value = np.asarray(masks, dtype=np.uint8)
    return SimpleNamespace(path='defects.png', orig_shape=(2, 2), masks=SimpleNamespace(data=data),
                           boxes=SimpleNamespace(conf=np.array([0.75, 0.5])))


@pytest.mark.parametrize(('scale', 'physical_areas'), [(None, ['', '', '', '']), (0.5, ['0.75', '0.5', '0.5', '0.0'])])
def test_prediction_areas_keep_instances_and_count_overlap_once(tmp_path, scale, physical_areas):
    overlapping = prediction([[[1, 1], [0, 0]], [[0, 1], [1, 0]]])
    empty = SimpleNamespace(path='empty.png', masks=None)
    output = tmp_path / 'areas.csv'

    write_prediction_areas(iter([overlapping, empty]), output, scale)

    with output.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    assert [row['image_index'] for row in rows] == ['1', '1', '1', '2']
    assert [row['row_type'] for row in rows] == ['image', 'region', 'region', 'image']
    assert [row['region_id'] for row in rows] == ['', '1', '2', '']
    assert [row['confidence'] for row in rows] == ['', '0.75', '0.5', '']
    assert [row['area_px2'] for row in rows] == ['3', '2', '2', '0']
    assert [row['area_mm2'] for row in rows] == physical_areas


def test_area_export_preserves_existing_csv_when_mask_size_is_wrong(tmp_path):
    output = tmp_path / 'areas.csv'
    output.write_text('existing export', encoding='utf-8')
    wrong_size = prediction([[[1]], [[0]]])

    with pytest.raises(ValueError, match='original image size'):
        write_prediction_areas(iter([wrong_size]), output, None)

    assert output.read_text(encoding='utf-8') == 'existing export'
    assert list(tmp_path.iterdir()) == [output]
