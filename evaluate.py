import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import yaml
from _bootstrap import bootstrap
bootstrap()
from railflaw_seg.areas import measure_result, open_area_csv
from railflaw_seg.runtime import PROJECT_ROOT, configure_runtime, resolve_device


def evaluate_areas(model, args, device):
    data_path = Path(args.data).resolve()
    config = yaml.safe_load(data_path.read_text(encoding='utf-8'))
    split = config.get(args.split)
    if not isinstance(split, str) or Path(split).suffix.lower() != '.txt':
        raise ValueError(f'Area evaluation needs a .txt image list for {args.split} in {data_path}')
    image_list = data_path.parent / config.get('path', '') / split
    images = [Path(path.strip()) for path in image_list.read_text(encoding='utf-8').splitlines() if path.strip()]
    expected = {(image_list.parent / image).resolve() for image in images}
    if not expected or len(expected) != len(images):
        raise ValueError(f'Expected a nonempty list of unique images in {image_list}')

    with args.manifest.open(encoding='utf-8-sig', newline='') as file:
        references = {Path(row['image']): int(row['foreground_pixels']) for row in csv.DictReader(file)}
    missing = expected - references.keys()
    if missing:
        raise ValueError(f'{len(missing)} images are missing from the manifest, e.g. {min(missing)}')

    results = model.predict(source=str(image_list), device=device, conf=args.conf, imgsz=args.imgsz,
                            retina_masks=True, stream=True, save=False, verbose=False)
    fields = ('image', 'reference_area_px2', 'predicted_area_px2',
              'absolute_error_px2', 'absolute_percentage_error')
    errors, percentages = [], []
    missed, false_positives = 0, 0
    with open_area_csv(args.area_csv, fields) as writer:
        for result in results:
            image = Path(result.path).resolve()
            if image not in expected:
                raise ValueError(f'Unexpected or repeated prediction: {image}')
            expected.remove(image)
            reference = references[image]
            _, predicted = measure_result(result)
            error = abs(predicted - reference)
            percentage = 100 * error / reference if reference else None
            errors.append(error)
            if percentage is not None:
                percentages.append(percentage)
            missed += reference > 0 and predicted == 0
            false_positives += reference == 0 and predicted > 0
            writer.writerow((image, reference, predicted, error, percentage))
        if expected:
            raise ValueError(f'{len(expected)} images were not predicted, e.g. {min(expected)}')

    print(json.dumps({'images': len(errors), 'images_with_defects': len(percentages),
                      'missed_defect_images': missed, 'false_positive_images': false_positives,
                      'mean_absolute_error_px2': mean(errors),
                      'mean_absolute_percentage_error': mean(percentages) if percentages else None,
                      'confidence_threshold': args.conf, 'imgsz': args.imgsz,
                      'area_csv': str(args.area_csv)}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--data', default='D:/dataset/rail/yolo/data.yaml')
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--device', default='auto')
    p.add_argument('--area-csv', type=Path, help='Evaluate predicted area against source masks instead of reporting mAP')
    p.add_argument('--manifest', type=Path, default=Path('D:/dataset/rail/yolo/manifest.csv'))
    p.add_argument('--conf', type=float, default=.25, help='Prediction threshold for area evaluation')
    p.add_argument('--imgsz', type=int, default=640, help='Inference size for area evaluation')
    args = p.parse_args()
    if args.area_csv:
        if args.area_csv.suffix.lower() != '.csv':
            p.error('--area-csv must point to a .csv file')
        if args.area_csv.resolve() == args.manifest.resolve():
            p.error('--area-csv must be different from the reference manifest')
    configure_runtime()
    from ultralytics import YOLO
    model = YOLO(str(args.weights), task='segment')
    if model.task != 'segment':
        raise ValueError('Expected segmentation checkpoint')
    device = resolve_device(args.device)
    if args.area_csv:
        evaluate_areas(model, args, device)
    else:
        model.val(data=args.data, split=args.split, device=device, workers=0,
                  project=str(PROJECT_ROOT / 'runs/evaluate'))


if __name__ == '__main__':
    main()
