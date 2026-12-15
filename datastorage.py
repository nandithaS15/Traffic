from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DATA_DIR = Path("data")
ROAD_INDEX_FILE = DATA_DIR / "road_index.npz"
DAYS_DIR = DATA_DIR / "days"

# ---------------------------------------------------------------------------
# Speed classes, taken from the colors in the map legend.
# Class 0 is reserved for "not a road pixel".
#   id: (label, legend color (R, G, B), midpoint mph used when a number is needed)
# The map only shows 5 speed buckets, so the midpoints are estimates.
# 12 and 60 are guesses for the open-ended buckets; tune them later.
# ---------------------------------------------------------------------------
SPEED_CLASSES = {
    1: ("under 20 mph", (255, 0, 0), 12.0),
    2: ("20-29 mph", (255, 156, 8), 25.0),
    3: ("30-39 mph", (255, 255, 0), 35.0),
    4: ("40-49 mph", (0, 0, 255), 45.0),
    5: ("50+ mph", (0, 132, 0), 60.0),
    6: ("no data", (132, 132, 132), np.nan),
}

# index 0 -> nan (not road), 1..6 -> class midpoints
MIDPOINT_MPH = np.array(
    [np.nan] + [SPEED_CLASSES[i][2] for i in range(1, 7)], dtype=np.float32
)

TOLERANCE = 24        # how far a pixel's color may be from a legend color
GRAY_TOLERANCE = 10   # gray is stricter, so map labels and borders don't match
CELL_PX = 4           # size of one model cell in map pixels (4 px is roughly 0.5 km)


# ---------------------------------------------------------------------------
# Reading images
# ---------------------------------------------------------------------------
def classify_image(source, crop=None):
    """
    Turn a speed-map image into a 2D grid of speed classes (0 to 6).

    source: a file path or a PIL image
    crop:   (left, top, right, bottom) of the map inside the image, or None
            if the image is already just the map.
    """
    img = source if isinstance(source, Image.Image) else Image.open(source)
    img = img.convert("RGB")
    if crop:
        img = img.crop(crop)

    pixels = np.asarray(img).astype(np.int16)
    grid = np.zeros(pixels.shape[:2], dtype=np.uint8)

    for class_id, (_, rgb, _) in SPEED_CLASSES.items():
        distance = np.abs(pixels - np.array(rgb, dtype=np.int16)).max(axis=2)
        tol = GRAY_TOLERANCE if class_id == 6 else TOLERANCE
        grid[distance <= tol] = class_id

    return grid


# ---------------------------------------------------------------------------
# The road index: which pixels are roads
# ---------------------------------------------------------------------------
def build_road_index(class_grids, min_hits=1):
    """
    Find the road pixels. A pixel counts as a road if it showed one of the five
    real speed colors (classes 1 to 5) in at least `min_hits` of the images.

    "No data" gray is deliberately NOT used here: map labels and borders also
    contain gray and never move, so they would be mistaken for roads.

    Use many calibration images from different times of day, so a road that
    was gray in one image still shows a speed color in another.
    """
    hits = None
    for grid in class_grids:
        is_road = ((grid >= 1) & (grid <= 5)).astype(np.int32)
        hits = is_road if hits is None else hits + is_road

    if hits is None:
        raise ValueError("No calibration images were given.")

    ys, xs = np.nonzero(hits >= min_hits)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        ROAD_INDEX_FILE,
        ys=ys.astype(np.int16),
        xs=xs.astype(np.int16),
        shape=np.array(hits.shape),
    )
    return ys, xs, hits.shape


def load_road_index():
    """Returns (ys, xs, (height, width))."""
    data = np.load(ROAD_INDEX_FILE)
    return data["ys"].astype(np.int32), data["xs"].astype(np.int32), tuple(data["shape"])


def extract_snapshot(source, ys, xs, crop=None):
    """One image -> one vector of speed classes, in road-index order."""
    grid = classify_image(source, crop)
    return grid[ys, xs]


# ---------------------------------------------------------------------------
# Daily files
# ---------------------------------------------------------------------------
def save_day(day, times, classes):
    """
    day:     'YYYY-MM-DD'
    times:   list of datetimes, one per snapshot
    classes: array of shape (num_snapshots, num_road_pixels), dtype uint8
    """
    DAYS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DAYS_DIR / f"{day}.npz",
        times=np.array(times, dtype="datetime64[m]"),
        classes=np.asarray(classes, dtype=np.uint8),
    )


def day_exists(day):
    return (DAYS_DIR / f"{day}.npz").exists()


def iter_days(start=None, end=None):
    """
    Yield (times, classes) for each stored day, in date order.
    start / end are 'YYYY-MM-DD' strings (inclusive), or None for no limit.
    One day at a time keeps memory small even for three years of data.
    """
    for path in sorted(DAYS_DIR.glob("*.npz")):
        day = path.stem
        if start and day < start:
            continue
        if end and day > end:
            continue
        data = np.load(path)
        yield data["times"], data["classes"]


# ---------------------------------------------------------------------------
# Cells: groups of road pixels used for training
# ---------------------------------------------------------------------------
def make_cells(ys, xs, cell_px=CELL_PX):
    """
    Group road pixels into square cells.

    Returns:
      cell_of_pixel : for each road pixel, the id of its cell
      cells         : DataFrame with one row per cell (cell_id, y, x = pixel
                      center of the cell's road pixels)
    """
    key = (ys // cell_px) * 100000 + (xs // cell_px)
    unique_keys, cell_of_pixel = np.unique(key, return_inverse=True)

    frame = pd.DataFrame({"cell_id": cell_of_pixel, "y": ys, "x": xs})
    cells = frame.groupby("cell_id").agg(y=("y", "mean"), x=("x", "mean")).reset_index()
    return cell_of_pixel, cells


def aggregate_to_cells(classes, cell_of_pixel):
    """
    (snapshots, road pixels) of classes -> (snapshots, cells) of mph.

    Each cell's speed is the average of its road pixels' midpoint speeds,
    ignoring pixels with no data. A cell with no data at all is NaN.
    """
    speeds = MIDPOINT_MPH[classes]                      # (T, P)
    frame = pd.DataFrame(speeds.T)                      # (P, T)
    per_cell = frame.groupby(cell_of_pixel).mean()      # (C, T)
    return per_cell.to_numpy().T.astype(np.float32)     # (T, C)
