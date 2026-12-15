import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import datastorage as ds

MODEL_FILE = "traffic_model.joblib"
FEATURES = ["y", "x", "hour", "minute", "weekday", "month"]

# Three years of maps has hundreds of millions of (snapshot, cell) readings.
# We train on a random sample so it fits in memory. Raise it if you have the
# RAM and patience: 0.02 means 2% of readings.
SAMPLE_FRACTION = 0.02
TEST_FRACTION = 0.2        # the most recent 20% of days are held back for testing
MIN_DAYS = 14

rng = np.random.default_rng(0)


def read_days(days, cell_of_pixel, n_cells):
    """
    Read the given days once and return:
      rows  - a random sample of cell readings, used to train the model
      avg   - the historical average speed for every (weekday, hour, cell),
              built from ALL readings, used as the yardstick
    """
    parts = []
    total = np.zeros((7, 24, n_cells))
    count = np.zeros((7, 24, n_cells))

    for times, classes in days:
        speeds = ds.aggregate_to_cells(classes, cell_of_pixel)      # (snapshots, cells)
        when = pd.DatetimeIndex(times)

        known = np.isfinite(speeds)
        filled = np.where(known, speeds, 0.0)
        for t in range(len(when)):
            total[when.weekday[t], when.hour[t]] += filled[t]
            count[when.weekday[t], when.hour[t]] += known[t]

        keep = (rng.random(speeds.shape) < SAMPLE_FRACTION) & known
        t_idx, c_idx = np.nonzero(keep)
        parts.append(pd.DataFrame({
            "cell": c_idx.astype(np.int32),
            "time": times[t_idx],
            "speed": speeds[t_idx, c_idx],
        }))

    avg = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return pd.concat(parts, ignore_index=True), avg


def sample_rows(days, cell_of_pixel, n_cells):
    """Same random sample as read_days, without the average (used for test days)."""
    rows, _ = read_days(days, cell_of_pixel, n_cells)
    return rows


def add_features(rows, cells):
    when = pd.DatetimeIndex(rows["time"])
    rows["hour"] = when.hour
    rows["minute"] = when.minute
    rows["weekday"] = when.weekday
    rows["month"] = when.month
    rows["y"] = cells["y"].to_numpy()[rows["cell"].to_numpy()]
    rows["x"] = cells["x"].to_numpy()[rows["cell"].to_numpy()]
    return rows


def main():
    ys, xs, _ = ds.load_road_index()
    cell_of_pixel, cells = ds.make_cells(ys, xs)

    day_names = sorted(p.stem for p in ds.DAYS_DIR.glob("*.npz"))
    if len(day_names) < MIN_DAYS:
        raise SystemExit(
            f"Only {len(day_names)} days of data found; need at least {MIN_DAYS}. "
            "Run ingestion.py process on more images first."
        )

    # Split by TIME: train on earlier days, test on the latest days.
    n_train = int(round(len(day_names) * (1 - TEST_FRACTION)))
    train_days, test_days = day_names[:n_train], day_names[n_train:]
    print(f"{len(day_names)} days: training on {len(train_days)}, testing on {len(test_days)}")

    train_rows, avg = read_days(
        ds.iter_days(train_days[0], train_days[-1]), cell_of_pixel, len(cells))
    train = add_features(train_rows, cells)
    test = add_features(sample_rows(
        ds.iter_days(test_days[0], test_days[-1]), cell_of_pixel, len(cells)), cells)
    print(f"Training rows: {len(train):,}   Test rows: {len(test):,}")

    # The yardstick: the plain historical average for the same cell, weekday and hour,
    # built from all the training data. If the model can't beat this, it isn't
    # earning its place.
    baseline = avg[test["weekday"].to_numpy(), test["hour"].to_numpy(), test["cell"].to_numpy()]
    baseline = np.where(np.isfinite(baseline), baseline, np.nanmean(avg))

    model = HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=63, random_state=0)
    model.fit(train[FEATURES], train["speed"])
    predicted = model.predict(test[FEATURES])

    model_error = np.abs(predicted - test["speed"].to_numpy()).mean()
    average_error = np.abs(baseline - test["speed"].to_numpy()).mean()
    print(f"Average error, historical average: {average_error:.2f} mph")
    print(f"Average error, trained model:      {model_error:.2f} mph")

    joblib.dump({"model": model, "features": FEATURES}, MODEL_FILE)
    print(f"Saved {MODEL_FILE}")


if __name__ == "__main__":
    main()
