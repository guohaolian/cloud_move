"""Generate an animated GIF for an intuitive nowcasting demo.

The GIF shows, for each timestamp:
- Observed cloud mask window around the site
- Optical flow (estimated from previous -> current)
- 1–3 step extrapolated forecasts from current window

Output: outputs/cloud_nowcast.gif

Usage:
  python gif_demo.py

Notes:
- Requires pillow + matplotlib.
- Uses the same logic as demo.py (Farneback flow + warp/remap).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

LAT_SITE = -23.762361
LON_SITE = 133.875389


@dataclass(frozen=True)
class GifConfig:
    data_dir: Path = Path("data") / "CMSK"
    out_path: Path = Path("outputs/scaled_flow/cloud_nowcast.gif")
    window_radius_px: int = 60
    assume_minutes_per_frame: int = 10
    forecast_steps: tuple[int, ...] = (1, 2, 3)
    fps: int = 2  # frames per second in gif
    quiver_stride: int = 10
    max_frames: Optional[int] = None  # e.g. 12
    # "scaled_flow" (k*flow) or "recursive" (recompute flow each step)
    nowcast_mode: str = "scaled_flow"


_TIME_RE = re.compile(r"_s(\d{14})")


def parse_start_time_from_filename(path: Path) -> Optional[datetime]:
    m = _TIME_RE.search(path.name)
    if not m:
        return None
    dt = datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
    return dt.replace(tzinfo=timezone.utc)


def list_nc_files_sorted(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.glob("*.nc"))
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


def crop_window(arr2d: np.ndarray, r0: int, c0: int, radius: int) -> np.ndarray:
    r1 = max(0, r0 - radius)
    r2 = min(arr2d.shape[0], r0 + radius + 1)
    c1 = max(0, c0 - radius)
    c2 = min(arr2d.shape[1], c0 + radius + 1)
    return arr2d[r1:r2, c1:c2]


def to_cv8u(binary_float: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(binary_float, nan=0.0)
    x = np.clip(x, 0.0, 1.0)
    return (x * 255.0).astype(np.uint8)


def farneback_flow(prev_u8: np.ndarray, next_u8: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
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


def warp_with_flow(img_float01: np.ndarray, flow: np.ndarray, steps: int = 1) -> np.ndarray:
    h, w = img_float01.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0] * float(steps)
    map_y = grid_y + flow[..., 1] * float(steps)
    src = np.nan_to_num(img_float01, nan=0.0).astype(np.float32)
    return cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def load_frame(file_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with xr.open_dataset(file_path) as ds:
        cm = ds["CloudMaskBinary"].values.astype(np.float32)
        lat = ds["Latitude"].values.astype(np.float32)
        lon = ds["Longitude"].values.astype(np.float32)
    return cm, lat, lon


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    """Convert a Matplotlib figure to a PIL image."""
    fig.canvas.draw()
    # Try the RGBA buffer first (works reliably on Agg); fallback to tostring_rgb.
    try:
        buf = np.asarray(fig.canvas.buffer_rgba())  # (H, W, 4)
        rgb = buf[..., :3].copy()
    except Exception:
        w, h = fig.canvas.get_width_height()
        rgb = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
    return Image.fromarray(rgb)


def to_display_u8(mask_float: np.ndarray) -> np.ndarray:
    """Convert {0,1,NaN} to uint8 for display.

    - cloud=255 (white)
    - clear=0 (black)
    - NaN=127 (mid-gray)
    """
    disp = np.full(mask_float.shape, 127, dtype=np.uint8)
    valid = np.isfinite(mask_float)
    x = np.clip(mask_float[valid], 0.0, 1.0)
    disp[valid] = (x * 255.0).astype(np.uint8)
    return disp


def cloud_fraction(mask: np.ndarray) -> float:
    valid = np.isfinite(mask)
    denom = int(valid.sum())
    if denom == 0:
        return float('nan')
    return float(np.nansum(mask) / denom)


def recursive_mask_forecasts(cur_mask01: np.ndarray, flow_prev_cur: np.ndarray, steps: tuple[int, ...]) -> dict[int, np.ndarray]:
    """Recursive multi-step forecast for a binary-ish mask.

    Seed step-1 using provided flow (prev->cur), then for subsequent steps
    recompute flow using the last two predicted states.
    """
    if not steps:
        return {}
    max_step = int(max(steps))

    m_prev = np.nan_to_num(cur_mask01, nan=0.0).astype(np.float32)
    # first step uses the provided flow as the best estimate of current motion
    m_cur = warp_with_flow(m_prev, flow_prev_cur, steps=1)
    m_cur = (m_cur >= 0.5).astype(np.float32)

    out: dict[int, np.ndarray] = {1: m_cur}

    for k in range(2, max_step + 1):
        flow_k = farneback_flow(to_cv8u(m_prev), to_cv8u(m_cur))
        m_next = warp_with_flow(m_cur, flow_k, steps=1)
        m_next = (m_next >= 0.5).astype(np.float32)
        out[k] = m_next
        m_prev, m_cur = m_cur, m_next

    return {s: out[s] for s in steps}


def make_gif(cfg: GifConfig) -> Path:
    files = list_nc_files_sorted(cfg.data_dir)
    if cfg.max_frames is not None:
        files = files[: cfg.max_frames]
    if len(files) < 2:
        raise RuntimeError("Need at least 2 frames to estimate optical flow")

    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)

    cm0, lat2d, lon2d = load_frame(files[0])
    r0, c0 = find_nearest_pixel(lat2d, lon2d, LAT_SITE, LON_SITE)

    prev_win = None
    frames: list[Image.Image] = []

    for i, f in enumerate(files):
        cm, _, _ = load_frame(f)
        t = parse_start_time_from_filename(f)
        title_time = t.strftime('%Y-%m-%d %H:%M:%S UTC') if t else f"idx={i}"

        win = crop_window(cm, r0, c0, cfg.window_radius_px)

        # Also load the next observed frame for visual comparison (if exists)
        next_win = None
        if i + 1 < len(files):
            cm_next, _, _ = load_frame(files[i + 1])
            next_win = crop_window(cm_next, r0, c0, cfg.window_radius_px)

        # Keep both float01 and display versions
        win_disp = to_display_u8(win)

        flow = None
        prev_warp_to_obs = None
        if prev_win is not None:
            prev_u8 = to_cv8u(prev_win)
            cur_u8 = to_cv8u(win)
            flow = farneback_flow(prev_u8, cur_u8)
            # One-step reconstruction: warp previous window to current (helps sanity-check)
            prev_warp_to_obs = warp_with_flow(np.nan_to_num(prev_win, nan=0.0).astype(np.float32), flow, steps=1)

        # Forecasts
        forecasts = []
        if flow is not None:
            cur_float = np.nan_to_num(win, nan=0.0).astype(np.float32)
            if cfg.nowcast_mode == "scaled_flow":
                for step in cfg.forecast_steps:
                    forecasts.append(warp_with_flow(cur_float, flow, steps=step))
            elif cfg.nowcast_mode == "recursive":
                fcst_by_step = recursive_mask_forecasts(cur_float, flow, cfg.forecast_steps)
                for step in cfg.forecast_steps:
                    forecasts.append(fcst_by_step[step])
            else:
                raise ValueError(f"Unknown nowcast_mode={cfg.nowcast_mode!r}")
        else:
            for _ in cfg.forecast_steps:
                forecasts.append(np.zeros_like(win, dtype=np.float32))

        # Plot: 2 rows x 3 cols
        # Top row: prev/obs/next; Bottom row: fcst +10/+20/+30
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        fig.suptitle(f"Cloud mask nowcast (site window) | {title_time} | mode={cfg.nowcast_mode}")

        def draw_cross(ax, h, w):
            ax.plot([w / 2], [h / 2], marker='+', markersize=12, markeredgewidth=2, color='red')

        h, w = win.shape

        # Row 0: prev / obs / next (observed)
        if prev_win is not None:
            axes[0, 0].imshow(to_display_u8(prev_win), cmap='gray', vmin=0, vmax=255)
            axes[0, 0].set_title(f"prev obs\nCF={cloud_fraction(prev_win):.2f}")
        else:
            axes[0, 0].imshow(np.zeros_like(win_disp), cmap='gray', vmin=0, vmax=255)
            axes[0, 0].set_title("prev obs\nCF=nan")
        draw_cross(axes[0, 0], h, w)

        axes[0, 1].imshow(win_disp, cmap='gray', vmin=0, vmax=255)
        axes[0, 1].set_title(f"obs\nCF={cloud_fraction(win):.2f}")
        draw_cross(axes[0, 1], h, w)

        if next_win is not None:
            axes[0, 2].imshow(to_display_u8(next_win), cmap='gray', vmin=0, vmax=255)
            axes[0, 2].set_title(f"next obs (+{cfg.assume_minutes_per_frame}min)\nCF={cloud_fraction(next_win):.2f}")
        else:
            axes[0, 2].imshow(np.zeros_like(win_disp), cmap='gray', vmin=0, vmax=255)
            axes[0, 2].set_title("next obs\nCF=nan")
        draw_cross(axes[0, 2], h, w)

        # Row 1: forecasts
        for j, step in enumerate(cfg.forecast_steps[:3]):
            ax = axes[1, j]
            ax.imshow((forecasts[j] * 255).astype(np.uint8), cmap='gray', vmin=0, vmax=255)
            ax.set_title(f"fcst +{step*cfg.assume_minutes_per_frame}min\nCF={cloud_fraction(forecasts[j]):.2f}")
            draw_cross(ax, h, w)

        for ax in axes.ravel():
            ax.axis('off')

        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        frames.append(fig_to_pil(fig))
        plt.close(fig)

        prev_win = win

    duration_ms = int(1000 / max(1, cfg.fps))
    frames[0].save(
        cfg.out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
        optimize=False,
    )
    return cfg.out_path


def apply_cloud_mask_to_height(height_m: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    cloudy = np.isfinite(mask01) & (mask01 >= 0.5)
    out = np.array(height_m, dtype=np.float32)
    out[~cloudy] = np.nan
    return out


def warp_scalar_with_flow(src: np.ndarray, flow: np.ndarray, steps: int = 1) -> np.ndarray:
    """Warp a scalar field forward by flow."""
    h, w = src.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0] * float(steps)
    map_y = grid_y + flow[..., 1] * float(steps)

    src32 = np.array(src, dtype=np.float32)
    warped = cv2.remap(
        np.nan_to_num(src32, nan=0.0),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid = np.isfinite(src32).astype(np.float32)
    valid_warp = cv2.remap(valid, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    warped = np.where(valid_warp > 0.5, warped, np.nan).astype(np.float32)
    return warped


def norm_u8_from_height(a: np.ndarray) -> np.ndarray:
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


def load_chgt(file_path: Path, var_name: str = "CldTopHght") -> np.ndarray:
    with xr.open_dataset(file_path) as ds:
        if var_name not in ds:
            raise KeyError(f"{file_path.name} missing variable {var_name!r}")
        h = ds[var_name].values.astype(np.float32)
    return h


def make_chgt_gif(
    *,
    data_dir: Path = Path("data") / "CMSK",
    chgt_dir: Path = Path("data") / "CHGT",
    out_path: Path = Path("outputs/recursive/chgt_nowcast.gif"),
    window_radius_px: int = 60,
    assume_minutes_per_frame: int = 10,
    fps: int = 2,
    max_frames: Optional[int] = None,
    forecast_steps: tuple[int, ...] = (1, 2, 3),
    nowcast_mode: str = "recursive",  # "scaled_flow" or "recursive"
) -> Path:
    """Generate a CHGT nowcast GIF.

    Top row:
      - CHGT obs at t (masked)
      - CHGT obs at t+10 (masked)
      - height flow (t->t+10)

    Bottom row:
      - CHGT forecast +10
      - CHGT forecast +20
      - CHGT forecast +30

    Notes
    - Uses height optical flow (computed on CHGT)
    - In recursive mode, the height flow is re-estimated each step (t+k -> t+k+1).
    - Heights are kept only in cloud regions; non-cloud pixels remain NaN.
    """
    if not chgt_dir.exists():
        raise FileNotFoundError(chgt_dir)

    if not forecast_steps:
        raise ValueError("forecast_steps must be non-empty")

    files = list_nc_files_sorted(data_dir)
    if max_frames is not None:
        files = files[:max_frames]
    if len(files) < 3:
        raise RuntimeError("Need at least 3 CMSK frames")

    chgt_files = list_nc_files_sorted(chgt_dir)
    by_time = {parse_start_time_from_filename(p): p for p in chgt_files if parse_start_time_from_filename(p) is not None}

    cm0, lat2d, lon2d = load_frame(files[0])
    r0, c0 = find_nearest_pixel(lat2d, lon2d, LAT_SITE, LON_SITE)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[Image.Image] = []

    max_step = int(max(forecast_steps))

    for i in range(len(files) - 2):
        f_t, f_t1 = files[i], files[i + 1]
        t = parse_start_time_from_filename(f_t)
        t1 = parse_start_time_from_filename(f_t1)
        if t is None or t1 is None:
            continue

        p_t = by_time.get(t)
        p_t1 = by_time.get(t1)
        if p_t is None or p_t1 is None:
            continue

        # Load masks and heights for t and t+10
        cm_t, _, _ = load_frame(f_t)
        cm_t1, _, _ = load_frame(f_t1)

        m_t = crop_window(cm_t, r0, c0, window_radius_px)
        m_t1 = crop_window(cm_t1, r0, c0, window_radius_px)

        h_t = crop_window(load_chgt(p_t), r0, c0, window_radius_px)
        h_t1 = crop_window(load_chgt(p_t1), r0, c0, window_radius_px)

        h_t = apply_cloud_mask_to_height(h_t, m_t)
        h_t1 = apply_cloud_mask_to_height(h_t1, m_t1)

        # Initial height flow from t -> t+10
        flow_h_01 = farneback_flow(norm_u8_from_height(h_t), norm_u8_from_height(h_t1))

        # Prepare mask sequence for applying NaNs (prefer observed masks when available)
        masks_future: dict[int, np.ndarray] = {0: m_t, 1: m_t1}
        for k in range(2, max_step + 1):
            if i + k < len(files):
                cm_k, _, _ = load_frame(files[i + k])
                masks_future[k] = crop_window(cm_k, r0, c0, window_radius_px)

        # Forecast heights
        h_fcst_by_step: dict[int, np.ndarray] = {}

        if nowcast_mode == "scaled_flow":
            # One flow, scaled
            for step in forecast_steps:
                h_fcst = warp_scalar_with_flow(h_t1, flow_h_01, steps=step)
                m_apply = masks_future.get(step, masks_future[1])
                h_fcst_by_step[step] = apply_cloud_mask_to_height(h_fcst, m_apply)

        elif nowcast_mode == "recursive":
            # Step-by-step; recompute flow each step using last two height states
            h_prev = h_t
            h_cur = h_t1
            h_fcst_by_step[1] = h_cur

            for k in range(1, max_step + 1):
                if k == 1:
                    flow_k = flow_h_01
                else:
                    flow_k = farneback_flow(norm_u8_from_height(h_prev), norm_u8_from_height(h_cur))

                h_next = warp_scalar_with_flow(h_cur, flow_k, steps=1)
                m_apply = masks_future.get(k + 1, masks_future.get(1))
                h_next = apply_cloud_mask_to_height(h_next, m_apply)

                if (k + 1) in forecast_steps:
                    h_fcst_by_step[k + 1] = h_next

                h_prev, h_cur = h_cur, h_next

            # Ensure step=1 is included if requested
            if 1 in forecast_steps:
                h_fcst_by_step[1] = apply_cloud_mask_to_height(h_t1, masks_future.get(1))

        else:
            raise ValueError(f"Unknown nowcast_mode={nowcast_mode!r}")

        title_time = t1.strftime('%Y-%m-%d %H:%M:%S UTC')

        fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
        fig.suptitle(f"CHGT nowcast (site window) | {title_time} | mode={nowcast_mode}")

        def show(ax, img_km, title, cmap, vmin, vmax):
            im = ax.imshow(img_km, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title)
            ax.axis('off')
            return im

        # Top row
        im0 = show(axes[0, 0], h_t / 1000.0, 'CHGT obs t (km)', 'turbo', 0, 16)
        show(axes[0, 1], h_t1 / 1000.0, f'CHGT obs t+{assume_minutes_per_frame} (km)', 'turbo', 0, 16)

        axes[0, 2].imshow(h_t1 / 1000.0, cmap='turbo', vmin=0, vmax=16)
        axes[0, 2].set_title('height flow (t->t+10)')
        axes[0, 2].axis('off')
        hh, ww = h_t1.shape
        stride = max(6, min(hh, ww) // 15)
        yy, xx = np.mgrid[stride // 2 : hh : stride, stride // 2 : ww : stride]
        fx = flow_h_01[yy, xx, 0]
        fy = flow_h_01[yy, xx, 1]
        axes[0, 2].quiver(xx, yy, fx, fy, color='black', angles='xy', scale_units='xy', scale=1.0, width=0.003)

        # Bottom row: +10/+20/+30
        steps_to_show = list(forecast_steps)[:3]
        while len(steps_to_show) < 3:
            steps_to_show.append(steps_to_show[-1])

        for j, step in enumerate(steps_to_show):
            h_fcst = h_fcst_by_step.get(step)
            if h_fcst is None:
                axes[1, j].imshow(np.zeros_like(h_t1, dtype=np.float32), cmap='gray')
                axes[1, j].set_title(f'fcst +{step*assume_minutes_per_frame}min (missing)')
                axes[1, j].axis('off')
            else:
                show(
                    axes[1, j],
                    h_fcst / 1000.0,
                    f'CHGT fcst +{step*assume_minutes_per_frame}min (km)',
                    'turbo',
                    0,
                    16,
                )

        fig.colorbar(im0, ax=[axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[1, 2]], fraction=0.046, pad=0.02, label='km')

        frames.append(fig_to_pil(fig))
        plt.close(fig)

    if not frames:
        raise RuntimeError('No frames generated for CHGT GIF')

    duration_ms = int(1000 / max(1, fps))
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
        optimize=False,
    )
    return out_path


def main() -> None:
    # Write GIF to the mode-specific folder
    for mode in ("scaled_flow", "recursive"):
        mode_dir = Path("outputs") / ("recursive" if mode == "recursive" else "scaled_flow")
        out_mask = make_gif(GifConfig(nowcast_mode=mode, out_path=mode_dir / "cloud_nowcast.gif"))
        print(f"Wrote {out_mask}")

        # Cloud-top height nowcast GIF
        out_chgt = make_chgt_gif(
            out_path=mode_dir / "chgt_nowcast.gif",
            nowcast_mode=mode,
            forecast_steps=(1, 2, 3),
        )
        print(f"Wrote {out_chgt}")


if __name__ == "__main__":
    main()

