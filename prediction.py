from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.neighbors import KDTree

import datastorage as ds

OSRM_URL = "http://localhost:5000/route/v1/driving"
MODEL_FILE = "traffic_model.joblib"
CELLS_FILE = ds.DATA_DIR / "cells.csv"

MAX_MATCH_M = 400       # a route point must be within this distance of a map cell
FREE_FLOW_MPH = 55      # at or above this, trust the normal (no-traffic) estimate
MPS_PER_MPH = 0.44704


def ask_user():
    origin = input("Where are you leaving from? ")
    destination = input("Where are you going? ")
    date_text = input("What day? (YYYY-MM-DD) ")
    time_text = input("What time are you leaving? (HH:MM, 24-hour) ")
    when = datetime.strptime(f"{date_text} {time_text}", "%Y-%m-%d %H:%M")
    return origin, destination, when


def geocode(place):
    """Place name -> (latitude, longitude)."""
    from geopy.geocoders import Nominatim     # imported here so the rest works without it

    result = Nominatim(user_agent="houston-traffic-project").geocode(f"{place}, Houston, TX")
    if result is None:
        raise ValueError(f"Couldn't find '{place}'. Try adding a street or zip code.")
    return result.latitude, result.longitude


def get_route(start, end):
    """Ask OSRM for the driving route, cut into many small pieces."""
    url = f"{OSRM_URL}/{start[1]},{start[0]};{end[1]},{end[0]}"
    params = {"overview": "full", "geometries": "geojson", "annotations": "true"}
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    route = response.json()["routes"][0]
    annotation = route["legs"][0]["annotation"]
    return route["geometry"]["coordinates"], annotation["distance"], annotation["duration"]



def to_meters(lat, lon, lat0):
    """Flat-earth conversion; accurate enough across one city."""
    return np.column_stack([np.asarray(lat) * 110_540.0,
                            np.asarray(lon) * 111_320.0 * np.cos(np.radians(lat0))])


def match_cells(mid_lat, mid_lon, cells):
    """For each route piece, the nearest map cell, and whether it's close enough."""
    lat0 = cells["lat"].mean()
    tree = KDTree(to_meters(cells["lat"].to_numpy(), cells["lon"].to_numpy(), lat0))
    distance, index = tree.query(to_meters(mid_lat, mid_lon, lat0), k=1)
    return index[:, 0], distance[:, 0] <= MAX_MATCH_M


def predict_trip(coords, distances, durations, when, bundle, cells):
    """
    Returns (predicted_seconds, free_flow_seconds, share_of_route_with_traffic_data).

    The clock advances along the trip, so a piece of road 40 minutes into the
    drive is predicted for the time you'll actually be there.
    """
    model, features = bundle["model"], bundle["features"]

    coords = np.asarray(coords, dtype=float)                  # columns: lon, lat
    n = min(len(coords) - 1, len(distances), len(durations))
    dist_m = np.asarray(distances[:n], dtype=float)
    free_s = np.asarray(durations[:n], dtype=float)

    mid_lon = (coords[:n, 0] + coords[1:n + 1, 0]) / 2
    mid_lat = (coords[:n, 1] + coords[1:n + 1, 1]) / 2
    index, matched = match_cells(mid_lat, mid_lon, cells)
    cell_y = cells["y"].to_numpy()[index]
    cell_x = cells["x"].to_numpy()[index]

    piece_s = free_s.copy()
    for _ in range(2):      # pass 1 guesses the clock; pass 2 refines it
        elapsed = np.concatenate([[0.0], np.cumsum(piece_s)[:-1]])
        clock = pd.DatetimeIndex(pd.Timestamp(when) + pd.to_timedelta(elapsed, unit="s"))
        table = pd.DataFrame({
            "y": cell_y,
            "x": cell_x,
            "hour": np.asarray(clock.hour),
            "minute": np.asarray(clock.minute) // 15 * 15,    # maps are every 15 minutes
            "weekday": np.asarray(clock.weekday),
            "month": np.asarray(clock.month),
        })
        speed_mph = np.maximum(model.predict(table[features]), 3.0)
        slow_s = dist_m / (speed_mph * MPS_PER_MPH)
        # Traffic can only slow you down compared with the normal estimate,
        # and fast predictions (50+ mph bucket) keep the normal estimate.
        piece_s = np.where(matched & (speed_mph < FREE_FLOW_MPH),
                           np.maximum(slow_s, free_s), free_s)

    coverage = dist_m[matched].sum() / dist_m.sum() if dist_m.sum() else 0.0
    return piece_s.sum(), free_s.sum(), coverage


def main():
    bundle = joblib.load(MODEL_FILE)
    cells = pd.read_csv(CELLS_FILE)

    origin, destination, when = ask_user()
    coords, distances, durations = get_route(geocode(origin), geocode(destination))
    predicted, free_flow, coverage = predict_trip(coords, distances, durations, when, bundle, cells)

    print(f"\nTrip: {origin} -> {destination}")
    print(f"Leaving: {when.strftime('%A, %B %d at %I:%M %p')}")
    print(f"Predicted travel time: {predicted / 60:.0f} minutes")
    print(f"With no traffic it would be: {free_flow / 60:.0f} minutes")
    print(f"Expected arrival: {(when + timedelta(seconds=predicted)).strftime('%I:%M %p')}")
    print(f"Traffic data covered {coverage:.0%} of the route; the rest uses normal estimates.")


if __name__ == "__main__":
    main()
