import argparse
import math
from pathlib import Path
from _bootstrap import bootstrap
bootstrap()
from railflaw_seg.runtime import PROJECT_ROOT, configure_runtime, resolve_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--imgsz', type=int)
    p.add_argument('--area-csv', type=Path, help='Write image and region areas to this CSV')
    p.add_argument('--mm-per-pixel', type=float, help='Scale for calibrated images of the rail surface')
    args = p.parse_args()
    if args.mm_per_pixel is not None:
        if args.area_csv is None:
            p.error('--mm-per-pixel requires --area-csv')
        if not math.isfinite(args.mm_per_pixel) or args.mm_per_pixel <= 0:
            p.error('--mm-per-pixel must be finite and positive')
    if args.area_csv:
        if args.area_csv.suffix.lower() != '.csv':
            p.error('--area-csv must point to a .csv file')
        source = Path(args.source)
        if source.suffix.lower() == '.csv' and source.resolve() == args.area_csv.resolve():
            p.error('--area-csv must be different from the source list')
    configure_runtime()
    from railflaw_seg.areas import write_prediction_areas
    from ultralytics import YOLO
    model = YOLO(str(args.weights), task='segment')
    if model.task != 'segment':
        raise ValueError('Expected segmentation checkpoint')
    options = {} if args.imgsz is None else {'imgsz': args.imgsz}
    results = model.predict(source=args.source, device=resolve_device(args.device), conf=args.conf,
                            retina_masks=True, save=True, project=str(PROJECT_ROOT / 'runs/predict'),
                            stream=args.area_csv is not None, **options)
    if args.area_csv:
        write_prediction_areas(results, args.area_csv, args.mm_per_pixel)
        print(f'Area CSV written to {args.area_csv}')


if __name__ == '__main__':
    main()
