"""Estimate physical distance per pixel around the site using lat/lon grid.

It computes local km-per-pixel in x (columns/east-west) and y (rows/north-south)
near the nearest pixel to the given site.

Usage:
  python pixel_size.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

LAT_SITE = -23.762361
LON_SITE = 133.875389


def normalize_lon(lon: np.ndarray, target_lon: float) -> float:
    lon_min = np.nanmin(lon)
    lon_max = np.nanmax(lon)
    t = target_lon
    if lon_min >= 0 and lon_max > 180 and t < 0:
        t = t % 360
    elif lon_min < 0 and lon_max <= 180 and t > 180:
        t = ((t + 180) % 360) - 180
    return t


def find_nearest_pixel(lat2d: np.ndarray, lon2d: np.ndarray, lat0: float, lon0: float) -> tuple[int, int]:
    lon0 = normalize_lon(lon2d, lon0)
    lat0r = np.deg2rad(lat0)
    dlat = lat2d - lat0
    dlon = (lon2d - lon0) * np.cos(lat0r)
    dist2 = dlat * dlat + dlon * dlon
    idx = np.nanargmin(dist2)
    r, c = np.unravel_index(idx, dist2.shape)
    return int(r), int(c)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in km."""
    R = 6371.0
    lat1 = np.deg2rad(lat1)
    lon1 = np.deg2rad(lon1)
    lat2 = np.deg2rad(lat2)
    lon2 = np.deg2rad(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return float(R * c)


def main() -> None:
    data_dir = Path("data") / "CMSK"
    first = sorted(data_dir.glob("*.nc"))[0]

    with xr.open_dataset(first) as ds:
        lat = ds["Latitude"].values
        lon = ds["Longitude"].values

    r0, c0 = find_nearest_pixel(lat, lon, LAT_SITE, LON_SITE)

    # Use central differences where possible, otherwise one-sided.
    r_prev = max(r0 - 1, 0)
    r_next = min(r0 + 1, lat.shape[0] - 1)
    c_prev = max(c0 - 1, 0)
    c_next = min(c0 + 1, lat.shape[1] - 1)

    # East-west (x): compare (r0, c_prev) and (r0, c_next)
    dx_km_2px = haversine_km(lat[r0, c_prev], lon[r0, c_prev], lat[r0, c_next], lon[r0, c_next])
    # North-south (y): compare (r_prev, c0) and (r_next, c0)
    dy_km_2px = haversine_km(lat[r_prev, c0], lon[r_prev, c0], lat[r_next, c0], lon[r_next, c0])

    # Convert to ~per pixel. If we managed to use +/-1, then 2px apart; otherwise 1px.
    dx_div = float(c_next - c_prev) if c_next != c_prev else 1.0
    dy_div = float(r_next - r_prev) if r_next != r_prev else 1.0
    dx_km_per_px = dx_km_2px / dx_div
    dy_km_per_px = dy_km_2px / dy_div

    print(f"Nearest pixel to site: row={r0}, col={c0}")
    print(f"Approx pixel size near site:")
    print(f"  dx (east-west)  ≈ {dx_km_per_px:.3f} km/px")
    print(f"  dy (north-south)≈ {dy_km_per_px:.3f} km/px")
    print(f"  area            ≈ {dx_km_per_px * dy_km_per_px:.3f} km^2/px")


if __name__ == "__main__":
    main()

