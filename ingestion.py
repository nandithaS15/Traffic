import argparse
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import datastorage as ds

FILENAME_PATTERN = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})(\d{2})")
IMAGE_TYPES = {".png", ".gif", ".jpg", ".jpeg"}


def parse_time(path):
    """'2025-03-04_0830.png' -> datetime(2025, 3, 4, 8, 30)"""
    match = FILENAME_PATTERN.search(path.stem)
    if not match:
        return None
    year, month, day, hour, minute = (int(g) for g in match.groups())
    return datetime(year, month, day, hour, minute)


def parse_crop(text):
    if not text:
        return None
    left, top, right, bottom = (int(v) for v in text.split(","))
    return (left, top, right, bottom)


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_TYPES)


def calibrate(folder, crop, min_hits):
    """Find which pixels are roads, using many images."""
    paths = list_images(folder)
    if not paths:
        raise SystemExit(f"No images found in {folder}")

    print(f"Reading {len(paths)} calibration images...")
    grids = (ds.classify_image(p, crop) for p in paths)
    ys, xs, shape = ds.build_road_index(grids, min_hits=min_hits)
    print(f"Map size: {shape[1]} x {shape[0]} pixels")
    print(f"Road pixels found: {len(ys)}")
    print(f"Saved: {ds.ROAD_INDEX_FILE}")


def preview(image_path, crop, output):
    """Redraw an image using only the classified colors, to check the reading."""
    grid = ds.classify_image(image_path, crop)
    picture = np.zeros((*grid.shape, 3), dtype=np.uint8)
    for class_id, (_, rgb, _) in ds.SPEED_CLASSES.items():
        picture[grid == class_id] = rgb
    Image.fromarray(picture).save(output)

    print("Pixels read per speed class:")
    for class_id, (label, _, _) in ds.SPEED_CLASSES.items():
        print(f"  {label:>13}: {int((grid == class_id).sum())}")
    print(f"Saved preview: {output}  (compare it with the original image)")


def process(folder, crop):
    """Convert images into one compressed file per day."""
    ys, xs, shape = ds.load_road_index()

    by_day = defaultdict(list)
    for path in list_images(folder):
        when = parse_time(path)
        if when is None:
            print(f"Skipping (name has no date/time): {path.name}")
            continue
        by_day[when.strftime("%Y-%m-%d")].append((when, path))

    days = sorted(by_day)
    print(f"{len(days)} days of images found.")

    for number, day in enumerate(days, start=1):
        if ds.day_exists(day):
            continue                      # already done; lets you stop and resume

        times, rows = [], []
        for when, path in sorted(by_day[day]):
            grid = ds.classify_image(path, crop)
            if grid.shape != shape:
                raise SystemExit(
                    f"{path.name} is {grid.shape[1]}x{grid.shape[0]} pixels but the road "
                    f"index is {shape[1]}x{shape[0]}. The map size or --crop changed; "
                    f"re-run calibrate or fix --crop."
                )
            times.append(when)
            rows.append(grid[ys, xs])

        ds.save_day(day, times, np.stack(rows))
        print(f"[{number}/{len(days)}] {day}: {len(times)} snapshots saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("folder")
    p_cal.add_argument("--crop")
    p_cal.add_argument("--min-hits", type=int, default=1)

    p_pre = sub.add_parser("preview")
    p_pre.add_argument("image")
    p_pre.add_argument("--crop")
    p_pre.add_argument("--output", default="preview.png")

    p_proc = sub.add_parser("process")
    p_proc.add_argument("folder")
    p_proc.add_argument("--crop")

    args = parser.parse_args()
    crop = parse_crop(args.crop)

    if args.command == "calibrate":
        calibrate(args.folder, crop, args.min_hits)
    elif args.command == "preview":
        preview(args.image, crop, args.output)
    elif args.command == "process":
        process(args.folder, crop)
