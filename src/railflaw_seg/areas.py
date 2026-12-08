import csv
import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def measure_result(result):
    """Return each mask's pixel count and the count of their union."""
    if result.masks is None:
        return [], 0
    masks = result.masks.data.cpu().numpy()
    if masks.ndim != 3 or masks.shape[1:] != result.orig_shape:
        raise ValueError(f'Expected masks at the original image size for {result.path}; use retina_masks=True')

    union = np.zeros(result.orig_shape, dtype=bool)
    areas = []
    for mask in masks:
        foreground = mask != 0
        areas.append(int(np.count_nonzero(foreground)))
        union |= foreground
    return areas, int(np.count_nonzero(union))


@contextmanager
def open_area_csv(output: Path, fields):
    """Publish the CSV only after all inputs have been processed."""
    output.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='', dir=output.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            writer = csv.writer(file)
            writer.writerow(fields)
            yield writer
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def write_prediction_areas(results, output: Path, mm_per_pixel: float | None):
    area_per_pixel = None
    if mm_per_pixel is not None:
        area_per_pixel = mm_per_pixel * mm_per_pixel
        if mm_per_pixel <= 0 or not math.isfinite(area_per_pixel) or area_per_pixel == 0:
            raise ValueError('The scale must produce a finite, positive area per pixel')

    fields = ('image_index', 'image', 'row_type', 'region_id', 'confidence', 'area_px2', 'area_mm2')
    with open_area_csv(output, fields) as writer:
        for index, result in enumerate(results, 1):
            areas, total = measure_result(result)
            prefix = (index, result.path)
            total_mm2 = None if area_per_pixel is None else total * area_per_pixel
            if total_mm2 is not None and not math.isfinite(total_mm2):
                raise ValueError(f'Physical area exceeds the numeric range for {result.path}')
            writer.writerow((*prefix, 'image', None, None, total, total_mm2))
            if areas:
                for region, (area, confidence) in enumerate(zip(areas, result.boxes.conf.tolist(), strict=True), 1):
                    writer.writerow((*prefix, 'region', region, confidence, area,
                                     None if area_per_pixel is None else area * area_per_pixel))
