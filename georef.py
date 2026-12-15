import json

import numpy as np

import datastorage as ds

GEOREF_FILE = ds.DATA_DIR / "georef.json"

# (x, y, lat, lon)   <-- FILL THESE IN with your own measurements
CONTROL_POINTS = [
    # (120.0, 80.0, 29.9000, -95.6000),
]


def fit(points):
    """Fit lat = a*x + b*y + c  and  lon = d*x + e*y + f  (a flat-map fit)."""
    if len(points) < 3:
        raise SystemExit("Need at least 3 control points (6 or more is better).")

    pts = np.array(points, dtype=float)
    x, y, lat, lon = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    design = np.column_stack([x, y, np.ones(len(pts))])

    lat_coef, *_ = np.linalg.lstsq(design, lat, rcond=None)
    lon_coef, *_ = np.linalg.lstsq(design, lon, rcond=None)

    # How wrong is the fit at each landmark, in meters?
    lat_err = (design @ lat_coef - lat) * 111_000
    lon_err = (design @ lon_coef - lon) * 111_000 * np.cos(np.radians(lat.mean()))
    errors = np.hypot(lat_err, lon_err)

    return lat_coef, lon_coef, errors


def save(lat_coef, lon_coef):
    ds.DATA_DIR.mkdir(parents=True, exist_ok=True)
    GEOREF_FILE.write_text(json.dumps({"lat": lat_coef.tolist(), "lon": lon_coef.tolist()}))


def load():
    data = json.loads(GEOREF_FILE.read_text())
    return np.array(data["lat"]), np.array(data["lon"])


def pixel_to_latlon(x, y, lat_coef=None, lon_coef=None):
    """Convert map pixel positions (numbers or arrays) to latitude/longitude."""
    if lat_coef is None:
        lat_coef, lon_coef = load()
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return lat_coef[0] * x + lat_coef[1] * y + lat_coef[2], lon_coef[0] * x + lon_coef[1] * y + lon_coef[2]


def write_cells_table():
    """Write data/cells.csv: every cell with its pixel and lat/lon position."""
    ys, xs, _ = ds.load_road_index()
    _, cells = ds.make_cells(ys, xs)
    cells["lat"], cells["lon"] = pixel_to_latlon(cells["x"], cells["y"])
    path = ds.DATA_DIR / "cells.csv"
    cells.to_csv(path, index=False)
    print(f"Wrote {len(cells)} cells to {path}")


if __name__ == "__main__":
    lat_coef, lon_coef, errors = fit(CONTROL_POINTS)
    save(lat_coef, lon_coef)

    print("Landmark errors (meters):", np.round(errors, 0))
    print(f"Average error: {errors.mean():.0f} m   Worst: {errors.max():.0f} m")
    print("Rule of thumb: under about 300 m is good for a map this size.")
    write_cells_table()
