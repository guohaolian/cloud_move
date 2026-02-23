"""Cloud mask demo: site cloud fraction + optical-flow nowcast.

Inputs
- NetCDF files under ./data with variables:
  - CloudMaskBinary (Rows, Columns) float {0,1} with NaNs
  - Latitude, Longitude (Rows, Columns)

Optional inputs
- Matching cloud-top height NetCDF files (same timestamps) with variable:
  - CldTopHght (Rows, Columns) float (meters), with NaNs or fill values

Outputs (under ./outputs)
- cloud_fraction_timeseries.csv
- cloud_fraction_timeseries.png
- optical_flow_example.png

Usage
  python demo.py

You can tweak parameters at the top of main().
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

# OpenCV is used for optical flow + warping
import cv2


LAT_SITE = -23.762361
LON_SITE = 133.875389


@dataclass(frozen=True)
class DemoConfig:
    data_dir: Path
    out_dir: Path
    # Optional CHGT directory. If provided (and files can be matched), we compute cloud-top height stats.
    chgt_dir: Optional[Path] = None
    chgt_var: str = "CldTopHght"
    window_radius_px: int = 50  # window size = (2r+1)^2
    flow_method: str = "farneback"  # only farneback is used (robust, no contrib)
    forecast_steps: tuple[int, ...] = (1, 2, 3)  # 10/20/30min
    assume_minutes_per_frame: int = 10
    use_dense_flow_on: str = "window"  # "window" or "full" (full is heavier)
    seed_frame_for_example: int = 3
    # Nowcast mode:
    # - "scaled_flow": one flow (t-1->t) scaled by k for k-step
    # - "recursive": step-by-step advection; each step re-computes flow from the latest two states
    nowcast_mode: str = "recursive"


_TIME_RE = re.compile(r"_s(\d{14,15})")


def parse_start_time_from_filename(path: Path) -> Optional[datetime]:
    m = _TIME_RE.search(path.name)
    if not m:
        return None
    s = m.group(1)
    # Most products use 14 digits (YYYYmmddHHMMSS). AHI filenames here have 15 digits
    # (extra 0.1s digit at the end). We drop sub-second precision for matching.
    if len(s) >= 14:
        s14 = s[:14]
    else:
        return None
    dt = datetime.strptime(s14, "%Y%m%d%H%M%S")
    return dt.replace(tzinfo=timezone.utc)


def list_nc_files_sorted(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("*.nc"))
    # Sort by parsed time if possible; fallback to name
    files_with_time = []
    files_without_time = []
    for f in files:
        t = parse_start_time_from_filename(f)
        if t is None:
            files_without_time.append(f)
        else:
            files_with_time.append((t, f))
    files_with_time.sort(key=lambda x: x[0])
    return [f for _, f in files_with_time] + sorted(files_without_time)


def build_time_index(files: list[Path]) -> dict[datetime, Path]:
    """Index files by parsed start time (UTC). Files without a timestamp are skipped."""
    out: dict[datetime, Path] = {}
    for f in files:
        t = parse_start_time_from_filename(f)
        if t is None:
            continue
        out[t] = f
    return out


def normalize_lon(lon: np.ndarray, target_lon: float) -> tuple[np.ndarray, float]:
    """Handle 0..360 vs -180..180 representations.

    If dataset lon seems like 0..360 and target is negative, shift target.
    If dataset lon seems like -180..180 and target is > 180, shift target.
    """
    lon_min = np.nanmin(lon)
    lon_max = np.nanmax(lon)
    t = target_lon
    if lon_min >= 0 and lon_max > 180 and t < 0:
        t = t % 360
    elif lon_min < 0 and lon_max <= 180 and t > 180:
        t = ((t + 180) % 360) - 180
    return lon, t


def find_nearest_pixel(lat2d: np.ndarray, lon2d: np.ndarray, lat0: float, lon0: float) -> tuple[int, int]:
    lon2d, lon0 = normalize_lon(lon2d, lon0)
    # Equirectangular distance proxy; enough for nearest pixel selection
    lat0r = np.deg2rad(lat0)
    dlat = lat2d - lat0
    dlon = (lon2d - lon0) * np.cos(lat0r)
    dist2 = dlat * dlat + dlon * dlon
    idx = np.nanargmin(dist2)
    r, c = np.unravel_index(idx, dist2.shape)
    return int(r), int(c)


def crop_window(arr2d: np.ndarray, r0: int, c0: int, radius: int) -> tuple[np.ndarray, tuple[slice, slice]]:
    r1 = max(0, r0 - radius)
    r2 = min(arr2d.shape[0], r0 + radius + 1)
    c1 = max(0, c0 - radius)
    c2 = min(arr2d.shape[1], c0 + radius + 1)
    rs = slice(r1, r2)
    cs = slice(c1, c2)
    return arr2d[rs, cs], (rs, cs)


def cloud_fraction(mask: np.ndarray) -> float:
    """Compute cloud fraction in a window.

    mask: float array with values 0/1 and NaNs.
    """
    valid = np.isfinite(mask)
    denom = int(valid.sum())
    if denom == 0:
        return float("nan")
    return float(np.nansum(mask) / denom)


def cloud_height_stats(chgt_m: np.ndarray, cm_binary01: np.ndarray) -> dict[str, float]:
    """Compute cloud-top height stats (meters) over *cloudy* pixels (cm==1) within a window."""
    # Use CloudMaskBinary to select cloudy pixels; ignore NaNs and out-of-range.
    cloudy = np.isfinite(cm_binary01) & (cm_binary01 >= 0.5)
    h = np.array(chgt_m, dtype=np.float32)
    # Apply valid range from metadata (-300..20000) loosely: keep 0..25000
    h = np.where((h >= 0.0) & (h <= 25000.0), h, np.nan)
    h_cloud = h[cloudy]
    if h_cloud.size == 0:
        return {
            "cloud_top_height_mean_m": float("nan"),
            "cloud_top_height_median_m": float("nan"),
            "cloud_top_height_p90_m": float("nan"),
        }
    return {
        "cloud_top_height_mean_m": float(np.nanmean(h_cloud)),
        "cloud_top_height_median_m": float(np.nanmedian(h_cloud)),
        "cloud_top_height_p90_m": float(np.nanpercentile(h_cloud, 90)),
    }


def cloud_height_stats_from_mask(chgt_m: np.ndarray, cloudy_mask01: np.ndarray) -> dict[str, float]:
    """Compute cloud-top height stats (meters) over pixels where cloudy_mask01==1."""
    cloudy = np.isfinite(cloudy_mask01) & (cloudy_mask01 >= 0.5)
    h = np.array(chgt_m, dtype=np.float32)
    h = np.where((h >= 0.0) & (h <= 25000.0), h, np.nan)
    h_cloud = h[cloudy]
    if h_cloud.size == 0:
        return {
            "mean_m": float("nan"),
            "median_m": float("nan"),
            "p90_m": float("nan"),
        }
    return {
        "mean_m": float(np.nanmean(h_cloud)),
        "median_m": float(np.nanmedian(h_cloud)),
        "p90_m": float(np.nanpercentile(h_cloud, 90)),
    }


def to_cv8u(binary_float: np.ndarray) -> np.ndarray:
    """Convert {0,1} float with NaNs to uint8 0..255 for OpenCV."""
    x = np.nan_to_num(binary_float, nan=0.0)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def farneback_flow(prev_u8: np.ndarray, next_u8: np.ndarray) -> np.ndarray:
    # Parameters tuned for binary-ish masks; adjust if needed
    flow = cv2.calcOpticalFlowFarneback(
        prev_u8,
        next_u8,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=25,
        iterations=3,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )
    return flow  # (H, W, 2) float32, dx, dy


def warp_with_flow(prev_float01: np.ndarray, flow: np.ndarray, steps: int = 1) -> np.ndarray:
    """Advect image forward by `steps`.

    OpenCV flow gives displacement from prev -> next: (dx, dy).
    To approximate k-step forecast, we scale flow by k and warp prev away.
    """
    h, w = prev_float01.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dx = flow[..., 0] * float(steps)
    dy = flow[..., 1] * float(steps)
    map_x = grid_x + dx
    map_y = grid_y + dy

    src = np.nan_to_num(prev_float01, nan=0.0).astype(np.float32)
    warped = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped


def warp_scalar_with_flow(src: np.ndarray, flow: np.ndarray, steps: int = 1) -> np.ndarray:
    """Warp a scalar field forward by flow (same mapping as warp_with_flow)."""
    h, w = src.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dx = flow[..., 0] * float(steps)
    dy = flow[..., 1] * float(steps)
    map_x = grid_x + dx
    map_y = grid_y + dy

    src32 = np.array(src, dtype=np.float32)
    # For heights we prefer linear interpolation; NaNs are treated as 0 then we re-mask later.
    warped = cv2.remap(
        np.nan_to_num(src32, nan=0.0),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Reapply NaN mask using a warped validity mask to avoid turning missing values into 0.
    valid = np.isfinite(src32).astype(np.float32)
    valid_warp = cv2.remap(valid, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped = np.where(valid_warp > 0.5, warped, np.nan).astype(np.float32)
    return warped


def apply_cloud_mask_to_height(height_m: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    """Apply cloud mask to a height field.

    - Only keep heights where mask==1.
    - Everywhere else set NaN ("empty").

    This makes the height-field advection behave like "move cloud heights only within clouds".
    """
    cloudy = np.isfinite(mask01) & (mask01 >= 0.5)
    out = np.array(height_m, dtype=np.float32)
    out[~cloudy] = np.nan
    return out


def load_frame(file_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (cloudmask_binary, lat2d, lon2d) as numpy arrays."""
    with xr.open_dataset(file_path) as ds:
        cm = ds["CloudMaskBinary"].values.astype(np.float32)
        lat = ds["Latitude"].values.astype(np.float32)
        lon = ds["Longitude"].values.astype(np.float32)
    return cm, lat, lon


def load_chgt(file_path: Path, var_name: str = "CldTopHght") -> np.ndarray:
    """Return cloud-top height (meters) as numpy array."""
    with xr.open_dataset(file_path) as ds:
        if var_name not in ds:
            raise KeyError(f"{file_path.name} missing variable {var_name!r}")
        h = ds[var_name].values.astype(np.float32)
    return h


def ensure_out_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)


def make_timeseries(config: DemoConfig) -> pd.DataFrame:
    files = list_nc_files_sorted(config.data_dir)
    if not files:
        raise FileNotFoundError(f"No .nc files under {config.data_dir}")

    chgt_by_time: dict[datetime, Path] = {}
    if config.chgt_dir is not None and config.chgt_dir.exists():
        chgt_files = list_nc_files_sorted(config.chgt_dir)
        chgt_by_time = build_time_index(chgt_files)

    # Load first frame to locate site pixel
    cm0, lat2d, lon2d = load_frame(files[0])
    r0, c0 = find_nearest_pixel(lat2d, lon2d, LAT_SITE, LON_SITE)

    rows = []
    prev_win = None
    prev_time = None
    prev_h_win = None

    for i, f in enumerate(files):
        cm, _, _ = load_frame(f)
        t = parse_start_time_from_filename(f)
        if t is None:
            # fallback: relative index time
            t = datetime(1970, 1, 1, tzinfo=timezone.utc) + pd.Timedelta(minutes=i * config.assume_minutes_per_frame)

        win, _ = crop_window(cm, r0, c0, config.window_radius_px)
        obs_cf = cloud_fraction(win)

        row: dict[str, object] = {
            "index": i,
            "time": t,
            "file": f.name,
            "obs_cloud_fraction": obs_cf,
        }

        # Load CHGT window if available
        h_win = None
        chgt_path = chgt_by_time.get(t)
        if chgt_path is not None:
            h2d = load_chgt(chgt_path, var_name=config.chgt_var)
            h_win = crop_window(h2d, r0, c0, config.window_radius_px)[0]
            # Ensure heights outside observed cloud are NaN
            h_win = apply_cloud_mask_to_height(h_win, win)
            row["chgt_file"] = chgt_path.name
            row.update(cloud_height_stats(h_win, win))
        else:
            row["chgt_file"] = None
            row.update(
                {
                    "cloud_top_height_mean_m": float("nan"),
                    "cloud_top_height_median_m": float("nan"),
                    "cloud_top_height_p90_m": float("nan"),
                }
            )

        # Forecast
        if prev_win is not None:
            prev_u8 = to_cv8u(prev_win)
            cur_u8 = to_cv8u(win)
            flow = farneback_flow(prev_u8, cur_u8)

            cur_float = np.nan_to_num(win, nan=0.0).astype(np.float32)

            if config.nowcast_mode == "scaled_flow":
                for step in config.forecast_steps:
                    fcst_mask = warp_with_flow(cur_float, flow, steps=step)
                    row[f"fcst_t+{step * config.assume_minutes_per_frame}min"] = cloud_fraction(fcst_mask)

                    if h_win is not None and prev_h_win is not None:
                        # height forecast with its own (single) flow on heights
                        def norm_u8(a: np.ndarray) -> np.ndarray:
                            finite = np.isfinite(a)
                            if not finite.any():
                                return np.zeros_like(a, dtype=np.uint8)
                            vmin = float(np.nanpercentile(a[finite], 5))
                            vmax = float(np.nanpercentile(a[finite], 95))
                            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                                return np.zeros_like(a, dtype=np.uint8)
                            x = (np.clip(a, vmin, vmax) - vmin) / (vmax - vmin)
                            x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
                            return (x * 255.0).astype(np.uint8)

                        flow_h = farneback_flow(norm_u8(prev_h_win), norm_u8(h_win))
                        fcst_h = warp_scalar_with_flow(h_win, flow_h, steps=step)
                        fcst_h = apply_cloud_mask_to_height(fcst_h, (fcst_mask >= 0.5).astype(np.float32))
                        st = cloud_height_stats_from_mask(fcst_h, fcst_mask)
                        mins = step * config.assume_minutes_per_frame
                        row[f"fcst_cth_mean_t+{mins}min_m"] = st["mean_m"]
                        row[f"fcst_cth_median_t+{mins}min_m"] = st["median_m"]
                        row[f"fcst_cth_p90_t+{mins}min_m"] = st["p90_m"]
                    else:
                        mins = step * config.assume_minutes_per_frame
                        row[f"fcst_cth_mean_t+{mins}min_m"] = float("nan")
                        row[f"fcst_cth_median_t+{mins}min_m"] = float("nan")
                        row[f"fcst_cth_p90_t+{mins}min_m"] = float("nan")

            elif config.nowcast_mode == "recursive":
                base_m_prev = np.nan_to_num(prev_win, nan=0.0).astype(np.float32)
                base_m_cur = np.nan_to_num(win, nan=0.0).astype(np.float32)

                base_h_cur = h_win
                base_h_prev = prev_h_win

                max_step = int(max(config.forecast_steps))
                m_prev = base_m_prev
                m_cur = base_m_cur
                h_prev = base_h_prev
                h_cur = base_h_cur

                mask_fcst_by_step: dict[int, np.ndarray] = {}
                h_fcst_by_step: dict[int, Optional[np.ndarray]] = {}

                for k in range(1, max_step + 1):
                    flow_m = farneback_flow(to_cv8u(m_prev), to_cv8u(m_cur))
                    m_next = warp_with_flow(m_cur, flow_m, steps=1)
                    m_next = (m_next >= 0.5).astype(np.float32)
                    mask_fcst_by_step[k] = m_next

                    if h_cur is not None and h_prev is not None:
                        def norm_u8(a: np.ndarray) -> np.ndarray:
                            finite = np.isfinite(a)
                            if not finite.any():
                                return np.zeros_like(a, dtype=np.uint8)
                            vmin = float(np.nanpercentile(a[finite], 5))
                            vmax = float(np.nanpercentile(a[finite], 95))
                            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                                return np.zeros_like(a, dtype=np.uint8)
                            x = (np.clip(a, vmin, vmax) - vmin) / (vmax - vmin)
                            x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
                            return (x * 255.0).astype(np.uint8)

                        flow_h = farneback_flow(norm_u8(h_prev), norm_u8(h_cur))
                        h_next = warp_scalar_with_flow(h_cur, flow_h, steps=1)
                        h_next = apply_cloud_mask_to_height(h_next, m_next)
                        h_fcst_by_step[k] = h_next
                    else:
                        h_fcst_by_step[k] = None

                    m_prev, m_cur = m_cur, m_next
                    if h_cur is not None and h_prev is not None:
                        h_prev, h_cur = h_cur, h_fcst_by_step[k]

                for step in config.forecast_steps:
                    mins = step * config.assume_minutes_per_frame
                    fcst_mask = mask_fcst_by_step.get(step)
                    if fcst_mask is None:
                        row[f"fcst_rec_t+{mins}min"] = float("nan")
                    else:
                        row[f"fcst_rec_t+{mins}min"] = cloud_fraction(fcst_mask)

                    fcst_h = h_fcst_by_step.get(step)
                    if fcst_mask is not None and fcst_h is not None:
                        st = cloud_height_stats_from_mask(fcst_h, fcst_mask)
                        row[f"fcst_rec_cth_mean_t+{mins}min_m"] = st["mean_m"]
                        row[f"fcst_rec_cth_median_t+{mins}min_m"] = st["median_m"]
                        row[f"fcst_rec_cth_p90_t+{mins}min_m"] = st["p90_m"]
                    else:
                        row[f"fcst_rec_cth_mean_t+{mins}min_m"] = float("nan")
                        row[f"fcst_rec_cth_median_t+{mins}min_m"] = float("nan")
                        row[f"fcst_rec_cth_p90_t+{mins}min_m"] = float("nan")

            else:
                raise ValueError(f"Unknown nowcast_mode={config.nowcast_mode!r}")

        else:
            # First frame: populate only the selected mode columns
            for step in config.forecast_steps:
                mins = step * config.assume_minutes_per_frame
                if config.nowcast_mode == "scaled_flow":
                    row[f"fcst_t+{mins}min"] = float("nan")
                    row[f"fcst_cth_mean_t+{mins}min_m"] = float("nan")
                    row[f"fcst_cth_median_t+{mins}min_m"] = float("nan")
                    row[f"fcst_cth_p90_t+{mins}min_m"] = float("nan")
                elif config.nowcast_mode == "recursive":
                    row[f"fcst_rec_t+{mins}min"] = float("nan")
                    row[f"fcst_rec_cth_mean_t+{mins}min_m"] = float("nan")
                    row[f"fcst_rec_cth_median_t+{mins}min_m"] = float("nan")
                    row[f"fcst_rec_cth_p90_t+{mins}min_m"] = float("nan")
                else:
                    raise ValueError(f"Unknown nowcast_mode={config.nowcast_mode!r}")

        rows.append(row)
        prev_win = win
        prev_h_win = h_win
        prev_time = t

    df = pd.DataFrame(rows)
    df = df.sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def plot_timeseries(df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Decide which forecast columns to draw.
    # NOTE: Both scaled and recursive columns can exist (because we pre-create NaN columns for the other mode).
    # So we pick the set that actually has *finite* values.

    def has_finite_prefix(prefix: str) -> bool:
        cols = [c for c in df.columns if c.startswith(prefix)]
        return bool(cols) and any(np.isfinite(df[c]).any() for c in cols)

    scaled_cf_ok = has_finite_prefix("fcst_t+")
    scaled_cth_ok = has_finite_prefix("fcst_cth_mean_t+")
    rec_cf_ok = has_finite_prefix("fcst_rec_t+")
    rec_cth_ok = has_finite_prefix("fcst_rec_cth_mean_t+")

    if scaled_cf_ok or scaled_cth_ok:
        cf_prefix = "fcst_t+"
        cth_prefix = "fcst_cth_mean_t+"
        strip_prefix = "fcst_"
    elif rec_cf_ok or rec_cth_ok:
        cf_prefix = "fcst_rec_t+"
        cth_prefix = "fcst_rec_cth_mean_t+"
        strip_prefix = ""
    else:
        cf_prefix = ""
        cth_prefix = ""
        strip_prefix = ""

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})

    ax0 = axes[0]
    ax0.plot(df["time"], df["obs_cloud_fraction"], label="obs (window)", linewidth=2)
    if cf_prefix:
        for col in df.columns:
            if col.startswith(cf_prefix):
                lab = col.replace(strip_prefix, "")
                ax0.plot(df["time"], df[col], label=lab, linestyle="--")
    ax0.set_ylim(-0.05, 1.05)
    ax0.grid(True, alpha=0.3)
    ax0.legend(ncol=4, fontsize=9)
    ax0.set_title("Site cloud fraction: observed + optical-flow extrapolation")

    ax1 = axes[1]
    if "cloud_top_height_mean_m" in df.columns and np.isfinite(df["cloud_top_height_mean_m"]).any():
        ax1.plot(df["time"], df["cloud_top_height_mean_m"] / 1000.0, label="CTH obs mean (km)")
        ax1.plot(df["time"], df["cloud_top_height_median_m"] / 1000.0, label="CTH obs median (km)")
        ax1.plot(df["time"], df["cloud_top_height_p90_m"] / 1000.0, label="CTH obs p90 (km)")
        ax1.set_ylabel("km")
        ax1.grid(True, alpha=0.3)
        ax1.legend(ncol=3, fontsize=9)
    else:
        ax1.axis("off")

    ax2 = axes[2]
    if cth_prefix:
        fcst_cth_cols = [c for c in df.columns if c.startswith(cth_prefix)]
    else:
        fcst_cth_cols = []
    has_fcst = fcst_cth_cols and any(np.isfinite(df[c]).any() for c in fcst_cth_cols)

    if has_fcst:
        if "cloud_top_height_mean_m" in df.columns and np.isfinite(df["cloud_top_height_mean_m"]).any():
            ax2.plot(df["time"], df["cloud_top_height_mean_m"] / 1000.0, color="black", linewidth=2, label="CTH obs mean")

        for c in sorted(fcst_cth_cols, key=lambda s: int(re.search(r"t\+(\d+)min", s).group(1))):
            mins = int(re.search(r"t\+(\d+)min", c).group(1))
            ax2.plot(df["time"], df[c] / 1000.0, linestyle="--", label=f"CTH fcst mean +{mins}min")

        ax2.set_ylabel("km")
        ax2.grid(True, alpha=0.3)
        ax2.legend(ncol=4, fontsize=9)
        ax2.set_title("Cloud-top height nowcast (mean over forecast cloudy pixels)")
    else:
        ax2.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_optical_flow_example(config: DemoConfig, out_path: Path) -> None:
    files = list_nc_files_sorted(config.data_dir)
    if len(files) < 2:
        return

    cm0, lat2d, lon2d = load_frame(files[0])
    r0, c0 = find_nearest_pixel(lat2d, lon2d, LAT_SITE, LON_SITE)

    i = min(config.seed_frame_for_example, len(files) - 2)
    cm_a, _, _ = load_frame(files[i])
    cm_b, _, _ = load_frame(files[i + 1])

    win_a, _ = crop_window(cm_a, r0, c0, config.window_radius_px)
    win_b, _ = crop_window(cm_b, r0, c0, config.window_radius_px)

    a_u8 = to_cv8u(win_a)
    b_u8 = to_cv8u(win_b)
    flow = farneback_flow(a_u8, b_u8)

    # Create a quiver-like visualization by sampling the flow
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = a_u8.shape
    step = max(5, min(h, w) // 20)
    y, x = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    fx = flow[y, x, 0]
    fy = flow[y, x, 1]

    fcst1 = warp_with_flow(np.nan_to_num(win_b, nan=0.0).astype(np.float32), flow, steps=1)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    axes[0].imshow(a_u8, cmap="gray")
    axes[0].set_title("t")
    axes[1].imshow(b_u8, cmap="gray")
    axes[1].set_title("t+10min")
    axes[2].imshow(b_u8, cmap="gray")
    axes[2].quiver(x, y, fx, fy, color="red", angles="xy", scale_units="xy", scale=1.0, width=0.003)
    axes[2].set_title("flow")
    axes[3].imshow((fcst1 * 255).astype(np.uint8), cmap="gray")
    axes[3].set_title("forecast +10min")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_chgt_optical_flow_example(config: DemoConfig, out_path: Path) -> None:
    """Visualize cloud-top height motion and a 1-step height nowcast.

    Panels:
      1) CHGT at t (masked by cloud)
      2) CHGT at t+10min (masked by cloud)
      3) Height-flow vectors over CHGT(t+10)
      4) CHGT forecast +10min (warp CHGT(t+10) by height-flow) vs next obs

    This is meant to be similar to optical_flow_example.png, but for heights.
    """
    if config.chgt_dir is None or not config.chgt_dir.exists():
        return

    files = list_nc_files_sorted(config.data_dir)
    if len(files) < 3:
        return

    chgt_files = list_nc_files_sorted(config.chgt_dir)
    chgt_by_time = build_time_index(chgt_files)

    cm0, lat2d, lon2d = load_frame(files[0])
    r0, c0 = find_nearest_pixel(lat2d, lon2d, LAT_SITE, LON_SITE)

    i = min(config.seed_frame_for_example, len(files) - 3)
    f_t = files[i]
    f_t1 = files[i + 1]
    f_t2 = files[i + 2]

    t = parse_start_time_from_filename(f_t)
    t1 = parse_start_time_from_filename(f_t1)
    t2 = parse_start_time_from_filename(f_t2)
    if t is None or t1 is None:
        return

    # Load masks
    cm_t, _, _ = load_frame(f_t)
    cm_t1, _, _ = load_frame(f_t1)
    cm_t2 = None
    if t2 is not None:
        cm_t2, _, _ = load_frame(f_t2)

    win_m_t = crop_window(cm_t, r0, c0, config.window_radius_px)[0]
    win_m_t1 = crop_window(cm_t1, r0, c0, config.window_radius_px)[0]
    win_m_t2 = crop_window(cm_t2, r0, c0, config.window_radius_px)[0] if cm_t2 is not None else None

    p_t = chgt_by_time.get(t)
    p_t1 = chgt_by_time.get(t1)
    p_t2 = chgt_by_time.get(t2) if t2 is not None else None
    if p_t is None or p_t1 is None:
        return

    h_t = load_chgt(p_t, var_name=config.chgt_var)
    h_t1 = load_chgt(p_t1, var_name=config.chgt_var)
    h_t2 = load_chgt(p_t2, var_name=config.chgt_var) if p_t2 is not None else None

    win_h_t = crop_window(h_t, r0, c0, config.window_radius_px)[0]
    win_h_t1 = crop_window(h_t1, r0, c0, config.window_radius_px)[0]
    win_h_t2 = crop_window(h_t2, r0, c0, config.window_radius_px)[0] if h_t2 is not None else None

    # Mask heights by cloud masks to keep non-cloud empty
    win_h_t = apply_cloud_mask_to_height(win_h_t, win_m_t)
    win_h_t1 = apply_cloud_mask_to_height(win_h_t1, win_m_t1)
    if win_h_t2 is not None and win_m_t2 is not None:
        win_h_t2 = apply_cloud_mask_to_height(win_h_t2, win_m_t2)

    def norm_u8(a: np.ndarray) -> np.ndarray:
        finite = np.isfinite(a)
        if not finite.any():
            return np.zeros_like(a, dtype=np.uint8)
        vmin = float(np.nanpercentile(a[finite], 5))
        vmax = float(np.nanpercentile(a[finite], 95))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            return np.zeros_like(a, dtype=np.uint8)
        x = (np.clip(a, vmin, vmax) - vmin) / (vmax - vmin)
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        return (x * 255.0).astype(np.uint8)

    # Height-flow from t -> t+10
    flow_h = farneback_flow(norm_u8(win_h_t), norm_u8(win_h_t1))

    # Forecast CHGT(+10) from current CHGT(t+10) by moving it forward one step
    h_fcst = warp_scalar_with_flow(win_h_t1, flow_h, steps=1)
    # Use mask-forecast as "move cloud heights only in cloud" approximation:
    # here we simply apply next observed mask if available, else keep t+10 mask.
    mask_for_apply = win_m_t2 if win_m_t2 is not None else win_m_t1
    h_fcst = apply_cloud_mask_to_height(h_fcst, mask_for_apply)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def imshow_chgt(ax, h_m, title: str):
        im = ax.imshow(h_m / 1000.0, cmap="turbo", vmin=0, vmax=16)
        ax.set_title(title)
        ax.axis("off")
        return im

    fig, axes = plt.subplots(1, 4, figsize=(14, 3), constrained_layout=True)

    im0 = imshow_chgt(axes[0], win_h_t, "CHGT obs t (km)")
    im1 = imshow_chgt(axes[1], win_h_t1, "CHGT obs t+10 (km)")

    # flow quiver overlay
    axes[2].imshow(win_h_t1 / 1000.0, cmap="turbo", vmin=0, vmax=16)
    axes[2].set_title("height flow (t->t+10)")
    axes[2].axis("off")
    h, w = win_h_t1.shape
    stride = max(6, min(h, w) // 15)
    yy, xx = np.mgrid[stride // 2 : h : stride, stride // 2 : w : stride]
    fx = flow_h[yy, xx, 0]
    fy = flow_h[yy, xx, 1]
    axes[2].quiver(xx, yy, fx, fy, color="black", angles="xy", scale_units="xy", scale=1.0, width=0.003)

    if win_h_t2 is not None:
        # show forecast and next obs as diff overlay
        diff = h_fcst - win_h_t2
        axes[3].imshow(diff / 1000.0, cmap="RdBu_r", vmin=-4, vmax=4)
        axes[3].set_title("fcst(t+20) - obs(t+20) (km)")
        axes[3].axis("off")
    else:
        imshow_chgt(axes[3], h_fcst, "CHGT fcst +10 from t+10 (km)")

    # Add a colorbar for the first two panels
    cbar = fig.colorbar(im0, ax=axes[:2], fraction=0.046, pad=0.02)
    cbar.set_label("km")

    # constrained_layout already handled spacing; no tight_layout to avoid warnings
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    base_out = Path("outputs")

    config = DemoConfig(
        data_dir=Path("data") / "CMSK",
        chgt_dir=Path("data") / "CHGT",
        out_dir=base_out,  # will be overridden below
        window_radius_px=60,
        forecast_steps=(1, 2, 3),
        assume_minutes_per_frame=10,
        seed_frame_for_example=3,
    )

    # Put artifacts under outputs/<mode>/
    mode_name = "recursive" if config.nowcast_mode == "recursive" else "scaled_flow"
    config = DemoConfig(
        data_dir=config.data_dir,
        chgt_dir=config.chgt_dir,
        out_dir=base_out / mode_name,
        window_radius_px=config.window_radius_px,
        forecast_steps=config.forecast_steps,
        assume_minutes_per_frame=config.assume_minutes_per_frame,
        seed_frame_for_example=config.seed_frame_for_example,
        nowcast_mode=config.nowcast_mode,
    )

    ensure_out_dir(config.out_dir)

    df = make_timeseries(config)
    csv_path = config.out_dir / "cloud_fraction_timeseries.csv"
    df.to_csv(csv_path, index=False)

    plot_timeseries(df, config.out_dir / "cloud_fraction_timeseries.png")
    plot_optical_flow_example(config, config.out_dir / "optical_flow_example.png")
    plot_chgt_optical_flow_example(config, config.out_dir / "chgt_optical_flow_example.png")

    print(f"Wrote {csv_path}")
    print(f"Wrote {config.out_dir / 'cloud_fraction_timeseries.png'}")
    print(f"Wrote {config.out_dir / 'optical_flow_example.png'}")
    print(f"Wrote {config.out_dir / 'chgt_optical_flow_example.png'}")


if __name__ == "__main__":
    main()
