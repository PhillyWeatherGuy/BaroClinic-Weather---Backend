import os
import shutil
import datetime
import glob
import json
import math
import sys
import re
import time
import threading
import contextlib
import functools
import concurrent.futures
import numpy as np
import xarray as xr
import cv2
from ecmwf.opendata import Client
import rioxarray
from rasterio.enums import Resampling
import boto3
import contourpy
import gzip
import struct
import diagnostics as diag

os.environ["GDAL_NUM_THREADS"] = "ALL_CPUS"
os.environ.setdefault("TQDM_DISABLE", "1")   # silence download progress bars (best effort)
sys.stdout.reconfigure(line_buffering=True)  # so log timestamps match reality

# ECMWF open data (0p25 IFS):
# 00z/12z: 3-hourly to 144h, then 6-hourly to 360h.
# 06z/18z: 3-hourly to 144h only.
FORECAST_STEPS = list(range(0, 145, 3)) + list(range(150, 361, 6))
FORECAST_STEPS_06_18 = list(range(0, 145, 3))

# Wait up to 10 minutes per missing forecast hour while a run is still disseminating.
STEP_WAIT_TIMEOUT_SEC = int(os.environ.get("STEP_WAIT_TIMEOUT_SEC", "600"))
STEP_POLL_INTERVAL_SEC = int(os.environ.get("STEP_POLL_INTERVAL_SEC", "15"))

MAX_TEXTURE_SIZE = 4096

# Downloads are latency-bound (~0.4-1.0s each), so more threads than cores helps.
# Override without a code change via the MAX_WORKERS env var if Azure ever throttles.
MAX_CONCURRENT_WORKERS = int(os.environ.get("MAX_WORKERS", "12"))


def get_forecast_steps(run_hour):
    if str(run_hour).zfill(2) in ("06", "18"):
        return list(FORECAST_STEPS_06_18)
    return list(FORECAST_STEPS)


def _is_step_unavailable_error(exc):
    """Returns True when the forecast-hour file is not published yet (HTTP 404)."""
    resp = getattr(exc, "response", None)
    if getattr(resp, "status_code", None) == 404:
        return True
    msg = str(exc).lower()
    return (
        "404" in msg
        or "not found" in msg
        or "blobnotfound" in msg
        or "does not exist" in msg
    )

# Volume gzip: level 6 is far faster than 9 for nearly the same size; chunks are
# compressed in parallel (zlib releases the GIL).
GZIP_LEVEL = 6
GZIP_THREADS = 4

MAX_CONCURRENT_PARAMS = 2

# ===========================================================================
# 🌟 PRIORITY ORDER BOX — Pick which parameter PAIRS run & go live first!
# Any parameters in config/parameters.json not listed here run right after.
# ===========================================================================
PRIORITY_PARAM_PAIRS = [
    ["2t", "prate"],
    ["pva", "z500_anom"],
    ["asnow", "tp"],
    ["w250", "w500"],
    ["t925", "t850"],
    ["pwat", "t50_anom"],
    # Add or reorder any pairs you want prioritized first!
]

CLIM_HF_REPO = "PhillyWeatherGuy/baroclinic-climatology"
CLIM_CACHE_DIR = os.path.join("/tmp", "baroclinic_clim_cache")
_CLIM_LOCK = threading.Lock()

CONFIG_FILE_PATH = os.path.join("config", "parameters.json")

CONTOUR_COORD_SCALE = 1000          # stored as integer thousandths of a degree
CONTOUR_FORMAT = "CTV2"
INT16_MAX = 32767

CLIMATOLOGY_CACHE = {}

# ---------------------------------------------------------------------------
# Timing instrumentation (no behavior change)
# ---------------------------------------------------------------------------
TIMINGS = {}
_T_LOCK = threading.Lock()


@contextlib.contextmanager
def tm(key):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        with _T_LOCK:
            t = TIMINGS.setdefault(key, [0.0, 0])
            t[0] += dt
            t[1] += 1


def timed(key):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            with tm(key):
                return fn(*a, **k)
        return wrapper
    return deco


def _gzip_to_file(path, raw_bytes):
    with open(path, "wb") as f:
        f.write(gzip.compress(raw_bytes, compresslevel=GZIP_LEVEL))


def _print_timing(pid, phases, total):
    ph = " | ".join(f"{k} {v:.1f}s" for k, v in phases.items())
    work = " | ".join(f"{k} {v[0]:.1f}s/{v[1]}x" for k, v in sorted(TIMINGS.items()))
    print(f"⏱️ [{pid}] total {total:.1f}s || phases: {ph} || thread-summed: {work}", flush=True)


def load_parameter_config(param_key="2t"):
    """
    Loads parameter configuration from config/parameters.json
    """
    if os.path.exists(CONFIG_FILE_PATH):
        with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            params = data.get("parameters", {})
            if param_key in params:
                return params[param_key]
    raise FileNotFoundError(f"Parameter '{param_key}' not found in {CONFIG_FILE_PATH}")


# ---------------------------------------------------------------------------
# Contours: vectorized extraction + CTV2 binary packing
#
# Per level the payload is (all little-endian):
#   uint32  n_lines
#   uint32  lens[n_lines]        points per line
#   int32   start_x[n_lines]     absolute first vertex of each line (x1000)
#   int32   start_y[n_lines]
#   int16   dx[sum(lens)-n]      per-vertex deltas, all X first ...
#   int16   dy[sum(lens)-n]      ... then all Y
# Every block is a multiple of 4 bytes, so typed arrays stay aligned in JS.
# ---------------------------------------------------------------------------

def _pack_level(cont_gen, level):
    """Contour one level and return packed bytes, or None if nothing to draw."""
    pts_list, off_list = cont_gen.lines(level)
    pts, off = pts_list[0], off_list[0]
    if pts is None or off is None or len(off) < 2:
        return None

    off = off.astype(np.intp)
    lens = np.diff(off)
    starts = off[:-1]

    # Clamp the wrap-around column to 180, then drop lines lying entirely on a seam.
    x = np.minimum(pts[:, 0], 180.0)
    seam = (np.maximum.reduceat(x, starts) < -179.99) | (np.minimum.reduceat(x, starts) > 179.99)

    q = np.empty((len(pts), 2), dtype=np.int32)
    q[:, 0] = np.rint(x * CONTOUR_COORD_SCALE)
    q[:, 1] = np.rint(pts[:, 1] * CONTOUR_COORD_SCALE)

    keep_line = ~seam
    if not keep_line.all():
        q = q[np.repeat(keep_line, lens)]
        lens = lens[keep_line]
    if len(lens) == 0:
        return None

    n = len(q)
    is_start = np.zeros(n, dtype=bool)
    is_start[np.cumsum(lens) - lens] = True

    # Safety net: if two neighbouring vertices are too far apart for int16,
    # start a new line there instead of overflowing.
    if n > 1:
        is_start[1:] |= (np.abs(np.diff(q, axis=0)) > INT16_MAX).any(axis=1)

    seg_starts = np.flatnonzero(is_start)
    seg_lens = np.diff(np.append(seg_starts, n))

    keep_seg = seg_lens >= 2
    if not keep_seg.all():
        q = q[np.repeat(keep_seg, seg_lens)]
        seg_lens = seg_lens[keep_seg]
        seg_starts = np.cumsum(seg_lens) - seg_lens
        if len(seg_lens) == 0:
            return None
        is_start = np.zeros(len(q), dtype=bool)
        is_start[seg_starts] = True

    deltas = np.diff(q, axis=0)
    inner = ~is_start[1:]
    dx = deltas[inner, 0].astype("<i2")
    dy = deltas[inner, 1].astype("<i2")

    return b"".join((
        struct.pack("<I", len(seg_lens)),
        seg_lens.astype("<u4").tobytes(),
        q[seg_starts, 0].astype("<i4").tobytes(),
        q[seg_starts, 1].astype("<i4").tobytes(),
        dx.tobytes(),
        dy.tobytes(),
    ))


def _level_style(level, contours_config):
    """Name/color/width/opacity for a level (same rules as before, computed once per level)."""
    name = str(level)
    unit = None
    for c_def in contours_config:
        # Formats integers cleanly for dam, mb, and hPa
        if c_def.get("dynamic") and c_def.get("unit") in {"dam", "mb", "hPa"}:
            unit = c_def.get("unit")
            name = str(int(level)) if float(level).is_integer() else str(level)
            break

    match = next(
        (c for c in contours_config if c.get("dynamic") or c.get("target") == level),
        {},
    )
    return {
        "name": name,
        "unit": unit or match.get("unit", ""),
        "color": match.get("color", "#000000"),
        "width": match.get("width", 1.6),
        "opacity": match.get("opacity", 0.9),
    }


@timed("contour_math")
def extract_contour_levels(raw_arr_k, contours_config=None, contour_settings=None):
    """
    Returns a list of {"props": {...}, "payload": bytes}, one per contour level that has lines.
    No GeoJSON and no per-point Python loops.
    """
    if not contours_config:
        return []

    try:
        contour_settings = contour_settings or {}
        coarsen_stride = max(1, int(contour_settings.get("coarsen_stride", 1)))
        blur_kernel = tuple(contour_settings.get("blur_kernel", (5, 5)))
        blur_sigma = float(contour_settings.get("blur_sigma", 1.2))

        working_arr = raw_arr_k.astype(np.float32)
        if coarsen_stride > 1:
            working_arr = cv2.resize(
                working_arr,
                (max(1, working_arr.shape[1] // coarsen_stride), max(1, working_arr.shape[0] // coarsen_stride)),
                interpolation=cv2.INTER_AREA,
            )

        frame_h, frame_w = working_arr.shape
        smoothed = cv2.GaussianBlur(working_arr, blur_kernel, blur_sigma)
        smoothed_flipped = np.flipud(smoothed)
        smoothed_cyclic = np.hstack([smoothed_flipped, smoothed_flipped[:, :1]])

        lon_step = 360.0 / frame_w
        lons = np.linspace(-180.0, 180.0 + lon_step, frame_w + 1)
        lats = np.linspace(-90.0, 90.0, frame_h)
        cont_gen = contourpy.contour_generator(
            x=lons, y=lats, z=smoothed_cyclic,
            line_type=contourpy.LineType.ChunkCombinedOffset,
        )

        interval = 6.0
        explicit_levels = []

        for c_def in contours_config:
            if c_def.get("dynamic"):
                interval = float(c_def.get("interval", 6.0))
                valid_mask = np.isfinite(working_arr) & (working_arr > 0)
                if not np.any(valid_mask):
                    explicit_levels = []
                    break

                valid_values = working_arr[valid_mask]
                data_min = float(np.nanmin(valid_values))
                data_max = float(np.nanmax(valid_values))
                if np.isfinite(data_min) and np.isfinite(data_max) and data_max > data_min:
                    if "start" in c_def:
                        min_start = float(c_def["start"])
                        if data_max >= min_start:
                            end = math.floor(data_max / interval) * interval + (interval * 0.5)
                            explicit_levels = [float(v) for v in np.arange(min_start, end, interval) if v <= data_max]
                    else:
                        start = math.ceil(data_min / interval) * interval
                        end = math.floor(data_max / interval) * interval
                        explicit_levels = [float(v) for v in np.arange(start, end + (interval * 0.5), interval)]
                break
            if "target" in c_def:
                explicit_levels.append(float(c_def["target"]))

        if not explicit_levels:
            return []

        levels = []
        for target_val in sorted(set(explicit_levels)):
            payload = _pack_level(cont_gen, target_val)
            if payload is not None:
                levels.append({"props": _level_style(target_val, contours_config), "payload": payload})

        if not levels:
            print("  ⚠️ Note: 0 contour feature sets generated.")
        else:
            print(f"  ✨ Generated {len(levels)} contour feature set(s)")
        return levels
    except Exception as e:
        print(f"  ❌ Contour extraction exception: {e}")
        return []


@timed("pack")
def pack_step(levels):
    """Concatenate one step's level payloads (runs inside the worker thread)."""
    return {
        "blob": b"".join(l["payload"] for l in levels),
        "props": [l["props"] for l in levels],
    }


def assemble_contour_file(steps):
    """steps: {step_int: {"blob": bytes, "props": [...]}} -> full CTV2 file bytes."""
    parts = [CONTOUR_FORMAT.encode("ascii"), struct.pack("<I", len(steps))]
    for step in sorted(steps):
        entry = steps[step]
        parts.append(struct.pack("<III", int(step), len(entry["props"]), len(entry["blob"])))
        parts.append(entry["blob"])
    return b"".join(parts)

def compute_apparent_temperature_k(t_k, d_k, u_ms, v_ms):
    """
    Computes 2m Apparent Temperature (Wind Chill when cold & windy,
    NOAA Rothfusz Heat Index when warm & humid, otherwise raw 2m temp).
    Returns values in Kelvin.
    """
    t_f = (t_k - 273.15) * 1.8 + 32.0
    d_c = d_k - 273.15
    t_c = t_k - 273.15

    # Vapor pressure & Relative Humidity
    e = 6.112 * np.exp((17.67 * d_c) / np.maximum(1e-4, d_c + 243.5))
    es = 6.112 * np.exp((17.67 * t_c) / np.maximum(1e-4, t_c + 243.5))
    rh = np.clip(100.0 * (e / np.maximum(1e-4, es)), 0.0, 100.0)

    wind_mph = np.hypot(u_ms, v_ms) * 2.236936

    # 1. Base Apparent Temp = Air Temp
    app_f = t_f.copy()

    # 2. Wind Chill (T <= 50°F and Wind >= 3 mph)
    wc_mask = (t_f <= 50.0) & (wind_mph >= 3.0)
    if np.any(wc_mask):
        w_pow = np.power(np.maximum(0.1, wind_mph[wc_mask]), 0.16)
        app_f[wc_mask] = (
            35.74
            + 0.6215 * t_f[wc_mask]
            - 35.75 * w_pow
            + 0.4275 * t_f[wc_mask] * w_pow
        )

    # 3. NOAA Rothfusz Heat Index (T >= 80°F)
    hi_mask = (t_f >= 80.0)
    if np.any(hi_mask):
        t_m = t_f[hi_mask]
        r_m = rh[hi_mask]
        hi = (
            -42.379
            + 2.04901523 * t_m
            + 10.14333127 * r_m
            - 0.22475541 * t_m * r_m
            - 0.00683783 * (t_m ** 2)
            - 0.05481717 * (r_m ** 2)
            + 0.00122874 * (t_m ** 2) * r_m
            + 0.00085282 * t_m * (r_m ** 2)
            - 0.00000199 * (t_m ** 2) * (r_m ** 2)
        )
        app_f[hi_mask] = np.maximum(t_m, hi)

    return (app_f - 32.0) / 1.8 + 273.15

def normalize_array(raw_arr, param_config):
    """
    🌟 DYNAMIC UNIVERSAL NORMALIZER
    Dynamically scales raw GRIB values into 8-bit image bytes based on parameters.json
    """
    scaling = param_config.get("scaling", {})
    mode = scaling.get("mode", "linear")

    # 🌟 Fully dynamic piecewise breakpoint interpolation via NumPy C-core
    if mode == "piecewise" and "val_points" in scaling and "byte_points" in scaling:
        multiplier = scaling.get("unit_multiplier", 1.0)
        v = np.nan_to_num(raw_arr, nan=0.0) * multiplier
        val_pts = scaling["val_points"]
        byte_pts = scaling["byte_points"]

        return np.interp(v, val_pts, byte_pts).astype(np.uint8)

    else:
        # Standard Linear Scaling (Temperature, Wind, Pressure, Anomaly, etc.)
        min_v = scaling.get("min_val", param_config.get("min_val", 0.0))
        max_v = scaling.get("max_val", param_config.get("max_val", 255.0))
        multiplier = scaling.get("unit_multiplier", 1.0)

        arr = np.array(raw_arr, dtype=np.float32, copy=True)
        if multiplier != 1.0:
            arr *= multiplier
        np.nan_to_num(arr, copy=False, nan=min_v)
        np.clip(arr, min_v, max_v, out=arr)
        arr -= min_v
        arr /= (max_v - min_v)
        arr *= 255.0
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _load_clim_month_npz(clim_key, month):
    cache_key = f"npz_{clim_key}_{month:02d}"
    with _CLIM_LOCK:
        if cache_key in CLIMATOLOGY_CACHE:
            return CLIMATOLOGY_CACHE[cache_key]

        os.makedirs(CLIM_CACHE_DIR, exist_ok=True)
        fname = f"era5_{clim_key}_clim_{month:02d}.npz"
        local_path = os.path.join(CLIM_CACHE_DIR, fname)

        if not os.path.exists(local_path):
            from huggingface_hub import hf_hub_download
            local_path = hf_hub_download(
                repo_id=CLIM_HF_REPO,
                filename=fname,
                repo_type="dataset",
                local_dir=CLIM_CACHE_DIR
            )

        with np.load(local_path) as zf:
         arr_data = zf["data"].astype(np.float32)
         if arr_data.ndim == 4 and arr_data.shape[0] <= 8 and arr_data.shape[1] >= 28:
             arr_data = np.transpose(arr_data, (1, 0, 2, 3))
         entry = {
             "data": arr_data,
             "doys": zf["doys"].astype(np.int32),
             "hours": zf["hours"].astype(np.int32)
         }
        CLIMATOLOGY_CACHE[cache_key] = entry
        print(f"  📖 Loaded HF climatology: {fname}")
        return entry


def _sample_clim_at_dt(clim_key, dt_utc, target_shape=(721, 1440)):
    leap_doy = datetime.date(2020, dt_utc.month, dt_utc.day).timetuple().tm_yday
    entry = _load_clim_month_npz(clim_key, dt_utc.month)
    data = entry["data"]
    doys = entry["doys"]
    hours = entry["hours"]

    d_matches = np.where(doys == leap_doy)[0]
    d_idx = int(d_matches[0]) if len(d_matches) > 0 else 0

    if data.ndim == 3:
        grid = data[d_idx]
    elif data.ndim == 4 and len(hours) <= 1:
        grid = data[d_idx, (dt_utc.hour // 6) % data.shape[1]]
    else:
        hr = dt_utc.hour
        h_idx = int(np.argmin(np.abs(hours - hr)))
        if hours[h_idx] == hr:
            grid = data[d_idx, h_idx]
        else:
            # Blend neighboring 6-hour slices for 03Z, 09Z, 15Z, 21Z
            h0 = (hr // 6) * 6
            h1_dt = dt_utc + datetime.timedelta(hours=(h0 + 6 - hr))
            h0_idx = int(np.where(hours == h0)[0][0])
            g0 = data[d_idx, h0_idx]

            next_doy = datetime.date(2020, h1_dt.month, h1_dt.day).timetuple().tm_yday
            next_entry = _load_clim_month_npz(clim_key, h1_dt.month)
            nd_matches = np.where(next_entry["doys"] == next_doy)[0]
            nd_idx = int(nd_matches[0]) if len(nd_matches) > 0 else 0
            h1_idx = int(np.where(next_entry["hours"] == h1_dt.hour)[0][0])
            g1 = next_entry["data"][nd_idx, h1_idx]

            w = (hr - h0) / 6.0
            grid = (1.0 - w) * g0 + w * g1

    if grid.shape != target_shape:
        grid = cv2.resize(grid, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return grid.astype(np.float32)


def get_climatology_grid(clim_key, target_date=None, chosen_run=0, step=0, target_shape=(721, 1440)):
    if target_date and len(str(target_date)) >= 8:
        td = str(target_date)
        init_dt = datetime.datetime(int(td[:4]), int(td[4:6]), int(td[6:8]), int(chosen_run), 0, tzinfo=datetime.timezone.utc)
    else:
        init_dt = datetime.datetime.now(datetime.timezone.utc).replace(minute=0, second=0, microsecond=0)

    valid_dt = init_dt + datetime.timedelta(hours=int(step))
    return _sample_clim_at_dt(clim_key, valid_dt, target_shape=target_shape)


@timed("decode_all")
def process_thickness_grib(grib_path, contour_config):
    """
    🌟 Computes 1000-500mb thickness in decameters (dam): (Z500 - Z1000) / 98.0665
    """
    ds = xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={'errors': 'ignore'})

    if 'lon' in ds.coords:
        ds = ds.rename({'lon': 'longitude'})
    if 'lat' in ds.coords:
        ds = ds.rename({'lat': 'latitude'})

    ds = ds.sortby('latitude', ascending=False)
    if ds.longitude.max() > 180:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby('longitude')

    target_var = "z" if "z" in ds else list(ds.data_vars)[0]
    da = ds[target_var]

    # Find the pressure level coordinate (typically 'isobaricInhPa')
    level_coord = next((c for c in da.coords if 'isobaric' in c.lower() or 'level' in c.lower()), None)

    if level_coord:
        z500 = da.sel({level_coord: 500}).values.squeeze()
        z1000 = da.sel({level_coord: 1000}).values.squeeze()
    else:
        raw_vals = da.values
        z500, z1000 = raw_vals[0].squeeze(), raw_vals[1].squeeze()

    ds.close()

    thickness_dam = (z500 - z1000) / 98.0665

    return extract_contour_levels(
        thickness_dam,
        contour_config.get("contours", []),
        contour_config.get("contours_settings")
    )


@timed("decode_all")
def process_grib_to_array(grib_path, param_config, want_raster=True, target_date=None, chosen_run=0, step=0, want_raw=False):
    ds = xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={'errors': 'ignore'})

    if 'lon' in ds.coords:
        ds = ds.rename({'lon': 'longitude'})
    if 'lat' in ds.coords:
        ds = ds.rename({'lat': 'latitude'})

    ds = ds.sortby('latitude', ascending=False)

    if ds.longitude.max() > 180:
        ds = ds.assign_coords(
            longitude=(((ds.longitude + 180) % 360) - 180)
        ).sortby('longitude')

    # 🌟 Lapse Rate (700-500mb) or Wind Speed or Standard Scalar
    grib_var = param_config["grib_param"]
    pid = param_config.get("id", "").lower()

    if pid.startswith("lr700_500") and "t" in ds and "z" in ds:
        level_coord = next((c for c in ds["t"].coords if "isobaric" in c.lower() or "level" in c.lower()), "isobaricInhPa")
        t7 = np.squeeze(ds["t"].sel({level_coord: 700}).values)
        t5 = np.squeeze(ds["t"].sel({level_coord: 500}).values)
        z7 = np.squeeze(ds["z"].sel({level_coord: 700}).values) / 9.80665
        z5 = np.squeeze(ds["z"].sel({level_coord: 500}).values) / 9.80665
        dz_km = np.maximum(0.5, (z5 - z7) / 1000.0)
        raw_arr_k = -(t5 - t7) / dz_km
    elif "u" in ds and "v" in ds:
        raw_arr_k = np.hypot(np.squeeze(ds["u"].values), np.squeeze(ds["v"].values))
    elif ("10u" in ds and "10v" in ds) or ("u10" in ds and "v10" in ds):
        u_k = "10u" if "10u" in ds else "u10"
        v_k = "10v" if "10v" in ds else "v10"
        raw_arr_k = np.hypot(np.squeeze(ds[u_k].values), np.squeeze(ds[v_k].values))
    else:
        target_var = grib_var if (isinstance(grib_var, str) and grib_var in ds) else list(ds.data_vars)[0]
        raw_arr_k = np.squeeze(ds[target_var].values)
        if raw_arr_k.ndim == 3 and pid.startswith("omega"):
            # Multi-level vertical velocity layer mean (e.g. 850-700mb or 700-500mb)
            raw_arr_k = np.mean(raw_arr_k, axis=0)

    ds.close()

    if param_config.get("category_mode"):
        return np.nan_to_num(raw_arr_k, nan=0.0).clip(0, 255).astype(np.uint8), []

    # 🌟 Universal Valid-Time Anomaly Subtraction (All 19 HF ERA5 Baselines)
    if param_config.get("is_anomaly") or pid.endswith("_anom"):
        clim_key = param_config.get("clim_key")
        anom_kind = param_config.get("anom_kind", "height")

        if anom_kind == "precip_window":
            # Raw precip returned in mm for interval differencing inside run_master_pipeline
            raw_arr_k = np.nan_to_num(raw_arr_k, nan=0.0).astype(np.float32) * 1000.0
        elif clim_key:
            clim = get_climatology_grid(clim_key, target_date, chosen_run, step, raw_arr_k.shape)
            if anom_kind == "height":
                val = raw_arr_k / 9.80665  # m^2/s^2 -> meters
                raw_arr_k = val - clim
            elif anom_kind == "mslp":
                val = raw_arr_k / 100.0    # Pa -> hPa
                raw_arr_k = val - clim
            elif anom_kind == "pwat":
                raw_arr_k = (raw_arr_k - clim) * 0.0393701  # mm -> inches
            elif anom_kind == "wind":
                raw_arr_k = (raw_arr_k - clim) * 1.943844   # m/s -> kts
            else:
                # Temperature (K - K = ΔK/ΔC) & Lapse Rate (°C/km)
                raw_arr_k = raw_arr_k - clim

    # 🌟 Unit Conversions for Contouring
    elif param_config.get("unit") == "dam" or str(param_config.get("grib_param", "")).lower() in {"z", "gh", "hgt"}:
        raw_arr_k = raw_arr_k / 98.0665
    elif param_config.get("unit") in {"mb", "hPa"} or str(param_config.get("grib_param", "")).lower() in {"msl", "mslp"}:
        raw_arr_k = raw_arr_k / 100.0

    contour_levels = extract_contour_levels(
        raw_arr_k,
        param_config.get("contours", []),
        param_config.get("contours_settings")
    )

    if want_raw:
        return np.nan_to_num(raw_arr_k, nan=0.0).astype(np.float32), contour_levels

    # Contour-only GRIBs (e.g. z500 or msl isobars) skip 8-bit image conversion
    arr_8bit = normalize_array(raw_arr_k, param_config) if want_raster else None

    return arr_8bit, contour_levels

def _open_sorted_pl_dict(grib_path, var_hint, levels):
    with xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={"errors": "ignore"}) as ds:
        if "lon" in ds.coords:
            ds = ds.rename({"lon": "longitude"})
        if "lat" in ds.coords:
            ds = ds.rename({"lat": "latitude"})
        ds = ds.sortby("latitude", ascending=False)
        if ds.longitude.max() > 180:
            ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")

        lats = ds.latitude.values.astype(np.float32)
        lons = ds.longitude.values.astype(np.float32)
        vname = var_hint if var_hint in ds else list(ds.data_vars)[0]
        da = ds[vname]
        lvl_coord = next((c for c in da.coords if "isobaric" in c.lower() or "level" in c.lower()), None)

        out = {}
        if lvl_coord and da[lvl_coord].ndim >= 1 and da[lvl_coord].size > 1:
            for l in levels:
                out[int(l)] = np.squeeze(da.sel({lvl_coord: int(l)}).values).astype(np.float32)
        else:
            out[int(levels[0])] = np.squeeze(da.values).astype(np.float32)
        return out, lats, lons


def _retrieve_pl_dict(client, target_date, chosen_run, step, param_name, levels, tmp_path):
    lvls = [int(l) for l in (levels if isinstance(levels, list) else [levels])]
    try:
        with tm("download"):
            client.retrieve(
                date=target_date,
                time=int(chosen_run),
                step=step,
                type="fc",
                levtype="pl",
                levelist=lvls[0] if len(lvls) == 1 else lvls,
                param=[param_name],
                target=tmp_path
            )
        if os.path.exists(tmp_path):
            return _open_sorted_pl_dict(tmp_path, param_name, lvls)
    finally:
        if os.path.exists(tmp_path):
            try: os.remove(tmp_path)
            except Exception: pass
    return None, None, None


def _retrieve_sfc_arr(client, target_date, chosen_run, step, param_name, tmp_path, category_mode=False):
    try:
        with tm("download"):
            client.retrieve(
                date=target_date,
                time=int(chosen_run),
                step=step,
                type="fc",
                levtype="sfc",
                param=[param_name],
                target=tmp_path
            )
        if os.path.exists(tmp_path):
            with xr.open_dataset(tmp_path, engine="cfgrib", backend_kwargs={"errors": "ignore"}) as ds:
                if "lon" in ds.coords:
                    ds = ds.rename({"lon": "longitude"})
                if "lat" in ds.coords:
                    ds = ds.rename({"lat": "latitude"})
                ds = ds.sortby("latitude", ascending=False)
                if ds.longitude.max() > 180:
                    ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")
                vname = param_name if param_name in ds else list(ds.data_vars)[0]
                arr = np.squeeze(ds[vname].values)
                if category_mode:
                    return np.nan_to_num(arr, nan=0.0).clip(0, 255).astype(np.uint8)
                return np.nan_to_num(arr, nan=0.0).astype(np.float32)
    finally:
        if os.path.exists(tmp_path):
            try: os.remove(tmp_path)
            except Exception: pass
    return None


def fetch_and_process_derived_step(client, target_date, chosen_run, step, param_config, model_name, quiet_404=False):
    pid = param_config["id"]
    kind = param_config["derived"]
    levels = param_config.get("levelist", [])
    pref = f"{model_name}_{pid}_{step:03d}"

    try:
        if kind == "temp_adv_fronto":
            lvl = int(levels[0] if isinstance(levels, list) else levels)
            t_d, lats, lons = _retrieve_pl_dict(client, target_date, chosen_run, step, "t", [lvl], f"{pref}_t.grib2")
            u_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "u", [lvl], f"{pref}_u.grib2")
            v_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "v", [lvl], f"{pref}_v.grib2")
            adv, fronto = diag.compute_temp_advection_and_frontogenesis(t_d[lvl], u_d[lvl], v_d[lvl], lats, lons)
            frame_arr = normalize_array(adv, param_config)
            c_levels = extract_contour_levels(fronto, param_config.get("contours", []), param_config.get("contours_settings"))
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, frame_arr, pack_step(c_levels), None, "ok"

        elif kind == "q_vector":
            lvl = int(levels[0] if isinstance(levels, list) else levels)
            t_d, lats, lons = _retrieve_pl_dict(client, target_date, chosen_run, step, "t", [lvl], f"{pref}_t.grib2")
            z_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "z", [lvl], f"{pref}_z.grib2")
            q_mag, _ = diag.compute_q_vector(t_d[lvl], z_d[lvl], lvl, lats, lons)
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, normalize_array(q_mag, param_config), pack_step([]), None, "ok"

        elif kind == "q_div_layer":
            t_d, lats, lons = _retrieve_pl_dict(client, target_date, chosen_run, step, "t", levels, f"{pref}_t.grib2")
            z_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "z", levels, f"{pref}_z.grib2")
            divs = [diag.compute_q_vector(t_d[int(l)], z_d[int(l)], int(l), lats, lons)[1] for l in levels]
            mean_div = np.mean(np.stack(divs, axis=0), axis=0)
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, normalize_array(mean_div, param_config), pack_step([]), None, "ok"

        elif kind in ("ivt", "moisture_transport"):
            q_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "q", levels, f"{pref}_q.grib2")
            u_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "u", levels, f"{pref}_u.grib2")
            v_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "v", levels, f"{pref}_v.grib2")
            val = diag.compute_ivt_or_layer_transport(q_d, u_d, v_d, levels, as_mean_gkg_ms=False)
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, normalize_array(val, param_config), pack_step([]), None, "ok"

        elif kind == "sepv_layer":
            p_bot, p_top = max(levels), min(levels)
            t_d, lats, lons = _retrieve_pl_dict(client, target_date, chosen_run, step, "t", [p_bot, p_top], f"{pref}_t.grib2")
            u_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "u", [p_bot, p_top], f"{pref}_u.grib2")
            v_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "v", [p_bot, p_top], f"{pref}_v.grib2")
            sepv = diag.compute_layer_sepv(t_d[p_bot], u_d[p_bot], v_d[p_bot], p_bot, t_d[p_top], u_d[p_top], v_d[p_top], p_top, lats, lons)
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, normalize_array(sepv, param_config), pack_step([]), None, "ok"

        elif kind == "theta_2pvu":
            t_d, lats, lons = _retrieve_pl_dict(client, target_date, chosen_run, step, "t", levels, f"{pref}_t.grib2")
            u_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "u", levels, f"{pref}_u.grib2")
            v_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "v", levels, f"{pref}_v.grib2")
            th = diag.compute_2pvu_theta(t_d, u_d, v_d, levels, lats, lons, target_pvu=2.0)
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, normalize_array(th, param_config), pack_step([]), None, "ok"

        elif kind == "kuchera_snow":
            sf_m = _retrieve_sfc_arr(client, target_date, chosen_run, step, "sf", f"{pref}_sf.grib2")
            t_d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, "t", [1000, 925, 850, 700, 600, 500], f"{pref}_t.grib2")
            if sf_m is None or not t_d:
                return step, None, None, None, "error"
            slr = diag.compute_kuchera_slr(t_d)
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, {"sf_in": sf_m * 39.3701, "slr": slr}, pack_step([]), None, "ok"

        elif kind == "snow_depth":
            sd_m = _retrieve_sfc_arr(client, target_date, chosen_run, step, "sd", f"{pref}_sd.grib2")
            rsn = _retrieve_sfc_arr(client, target_date, chosen_run, step, "rsn", f"{pref}_rsn.grib2")
            if sd_m is None:
                return step, None, None, None, "error"
            if rsn is None:
                rsn = np.full_like(sd_m, 150.0)
            depth_in = diag.compute_snow_depth_inches(sd_m, rsn)
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, depth_in, pack_step([]), None, "ok"

        elif kind == "fzra":
            tp_m = _retrieve_sfc_arr(client, target_date, chosen_run, step, "tp", f"{pref}_tp.grib2")
            ptype = _retrieve_sfc_arr(client, target_date, chosen_run, step, "ptype", f"{pref}_pt.grib2", category_mode=True)
            if tp_m is None or ptype is None:
                return step, None, None, None, "error"
            is_fzra = np.isin(ptype, [3, 4, 12]).astype(np.uint8)
            print(f"  ⚡ [{pid}] Processed F{step:03d}")
            return step, {"tp_in": tp_m * 39.3701, "is_fzra": is_fzra}, pack_step([]), None, "ok"

    except Exception as e:
        if _is_step_unavailable_error(e):
            if not quiet_404:
                print(f"  ⏳ [{pid}] F{step:03d} not available yet")
            return step, None, None, None, "not_available"
        print(f"  ❌ [{pid}] Derived error F{step:03d}: {e}")
    return step, None, None, None, "error"

def fetch_and_process_step(client, target_date, chosen_run, step, param_config, model_name, quiet_404=False):
    patterns = param_config["filename_patterns"]
    grib_file = patterns["grib"].format(model=model_name, param=param_config["id"], step=step)

    grib_p = param_config["grib_param"]
    retrieve_kwargs = {
        "date": target_date,
        "time": int(chosen_run),
        "step": step,
        "type": param_config.get("type", "fc"),
        "levtype": param_config.get("levtype", "sfc"),
        "param": grib_p if isinstance(grib_p, list) else [grib_p],
        "target": grib_file
    }

    if "levelist" in param_config:
        retrieve_kwargs["levelist"] = param_config["levelist"]

    if param_config.get("derived"):
        return fetch_and_process_derived_step(client, target_date, chosen_run, step, param_config, model_name, quiet_404=quiet_404)

    pid = param_config.get("id", "")

    # Specialized retrieval for 2m Apparent Temperature (requires 2t, 2d, 10u, 10v)
    if pid == "feels_like":
        grib_t = f"{model_name}_feels_t_{step:03d}.grib2"
        grib_w = f"{model_name}_feels_w_{step:03d}.grib2"
        try:
            with tm("download"):
                client.retrieve(date=target_date, time=int(chosen_run), step=step, type="fc", levtype="sfc", param=["2t", "2d"], target=grib_t)
                client.retrieve(date=target_date, time=int(chosen_run), step=step, type="fc", levtype="sfc", param=["10u", "10v"], target=grib_w)

            with xr.open_dataset(grib_t, engine="cfgrib", backend_kwargs={"errors": "ignore"}) as ds_t:
                var_t = "2t" if "2t" in ds_t else ("t2m" if "t2m" in ds_t else list(ds_t.data_vars)[0])
                var_d = "2d" if "2d" in ds_t else ("d2m" if "d2m" in ds_t else list(ds_t.data_vars)[1])
                t_k = np.squeeze(ds_t[var_t].values)
                d_k = np.squeeze(ds_t[var_d].values)

            with xr.open_dataset(grib_w, engine="cfgrib", backend_kwargs={"errors": "ignore"}) as ds_w:
                u_k = "10u" if "10u" in ds_w else ("u10" if "u10" in ds_w else list(ds_w.data_vars)[0])
                v_k = "10v" if "10v" in ds_w else ("v10" if "v10" in ds_w else list(ds_w.data_vars)[1])
                u_ms = np.squeeze(ds_w[u_k].values)
                v_ms = np.squeeze(ds_w[v_k].values)

            app_k = compute_apparent_temperature_k(t_k, d_k, u_ms, v_ms)
            frame_arr = normalize_array(app_k, param_config)
            packed = pack_step([])
            return step, frame_arr, packed, None, "ok"
        except Exception as e:
            if _is_step_unavailable_error(e):
                if not quiet_404:
                    print(f"  ⏳ [{pid}] F{step:03d} not available yet")
                return step, None, None, None, "not_available"
            print(f"  ❌ [{pid}] Error calculating feels_like F{step:03d}: {e}")
            return step, None, None, None, "error"
        finally:
            for gf in (grib_t, grib_w):
                if os.path.exists(gf):
                    try: os.remove(gf)
                    except Exception: pass

    try:
        with tm("download"):
            client.retrieve(**retrieve_kwargs)
        if os.path.exists(grib_file):
            contour_sources = param_config.get("contour_sources")
            if not contour_sources and param_config.get("contour_source"):
                contour_sources = [param_config["contour_source"]]

            has_contours = bool(contour_sources)
            raster_config = {**param_config, "contours": []} if has_contours else param_config
            is_interval = bool(param_config.get("interval_hours") or re.search(r'[-_]?(6|24|48)h(?:r)?$', pid.lower()))
            want_raw = is_interval or bool(param_config.get("is_max_accum"))
            frame_arr, contour_levels = process_grib_to_array(
                grib_file, raster_config, target_date=target_date, chosen_run=chosen_run, step=step, want_raw=want_raw
            )
            contour_levels = list(contour_levels)
            ptype_arr = None

            try: os.remove(grib_file)
            except Exception: pass

            ptype_source = param_config.get("ptype_source")
            if ptype_source:
                ptype_file = f"{model_name}_{param_config['id']}_ptype_{step:03d}.grib2"
                ptype_retrieve_kwargs = dict(retrieve_kwargs)
                ptype_retrieve_kwargs.update({
                    "param": [ptype_source["grib_param"]],
                    "levtype": ptype_source.get("levtype", "sfc"),
                    "type": ptype_source.get("type", param_config.get("type", "fc")),
                    "target": ptype_file,
                })
                try:
                    with tm("download_ptype"):
                        client.retrieve(**ptype_retrieve_kwargs)
                    if os.path.exists(ptype_file):
                        ptype_config = {**ptype_source, "category_mode": True}
                        ptype_arr, _ = process_grib_to_array(ptype_file, ptype_config)
                except Exception as e:
                    print(f"  ⚠️ [{param_config['id']}] Precipitation type unavailable F{step:03d}: {e}")
                finally:
                    if os.path.exists(ptype_file):
                        try: os.remove(ptype_file)
                        except Exception: pass

            # Retrieve and extract all contour sources (e.g. MSLP + 1000-500mb Thickness)
            if contour_sources:
                for c_src in contour_sources:
                    c_id = c_src.get("id", c_src.get("grib_param", "contour"))
                    c_grib_file = patterns["grib"].format(
                        model=model_name,
                        param=f"{param_config['id']}_{c_id}",
                        step=step
                    )
                    c_kwargs = dict(retrieve_kwargs)
                    c_kwargs.update({
                        "param": [c_src["grib_param"]],
                        "levtype": c_src.get("levtype", "sfc"),
                        "target": c_grib_file
                    })
                    if "levelist" in c_src:
                        c_kwargs["levelist"] = c_src["levelist"]
                    elif "levelist" in c_kwargs:
                        del c_kwargs["levelist"]

                    try:
                        with tm("download_contour"):
                            client.retrieve(**c_kwargs)
                        if os.path.exists(c_grib_file):
                            if c_src.get("type") == "thickness":
                                levels = process_thickness_grib(c_grib_file, c_src)
                            else:
                                c_cfg = {**param_config, **c_src, "id": c_id, "is_anomaly": False}
                                _, levels = process_grib_to_array(
                                    c_grib_file, c_cfg, want_raster=False, target_date=target_date
                                )
                            contour_levels.extend(levels)
                    except Exception as e:
                        if _is_step_unavailable_error(e):
                            raise
                        print(f"  ❌ [{param_config['id']}] Contour error ({c_id}) F{step:03d}: {e}")
                    finally:
                        if os.path.exists(c_grib_file):
                            try: os.remove(c_grib_file)
                            except Exception: pass

            # Pack contour bytes here, in the worker thread, so the end of the pipeline
            # only has to concatenate.
            packed = pack_step(contour_levels)

            print(f"  ⚡ [{param_config['id']}] Processed F{step:03d}")
            return step, frame_arr, packed, ptype_arr, "ok"
    except Exception as e:
        if os.path.exists(grib_file):
            try: os.remove(grib_file)
            except Exception: pass
        if _is_step_unavailable_error(e):
            if not quiet_404:
                print(f"  ⏳ [{param_config['id']}] F{step:03d} not available yet")
            return step, None, None, None, "not_available"
        print(f"  ❌ [{param_config['id']}] Error processing F{step:03d}: {e}")
    return step, None, None, None, "error"


@timed("stack")
def build_volume_chunks(frame_arrays, steps_written, model_name, param_config, target_date, chosen_run, ptype_arrays=None):
    """
    🌟 Builds contiguous 3D binary time-volume chunks [T, H, W]
    Preserves native resolution without 2D sprite edge bleeding.
    """
    if not frame_arrays:
        return [], 0, 0

    frame_h, frame_w = frame_arrays[0].shape
    frames_per_volume = 10  # 10 time frames per binary chunk

    chunks = []
    patterns = param_config["filename_patterns"]
    pattern_key = "volume" if "volume" in patterns else "spritesheet"

    for chunk_idx, i in enumerate(range(0, len(frame_arrays), frames_per_volume)):
        chunk_frames = frame_arrays[i:i + frames_per_volume]
        chunk_steps = steps_written[i:i + frames_per_volume]
        chunk_ptype = ptype_arrays[i:i + frames_per_volume] if ptype_arrays else None

        # Contiguous 3D stack of frames [T, H, W]
        volume_arr = np.stack(chunk_frames, axis=0).astype(np.uint8)

        volume_filename = patterns[pattern_key].format(
            model=model_name,
            param=param_config["id"],
            date=target_date,
            run=chosen_run,
            chunk_idx=chunk_idx
        )

        chunk_manifest = {
            "file": volume_filename,
            "forecast_steps": chunk_steps,
            "frame_count": len(chunk_frames)
        }
        chunk_entry = {
            "array": volume_arr,
            "manifest_data": chunk_manifest
        }
        if chunk_ptype and all(frame is not None for frame in chunk_ptype):
            ptype_filename = volume_filename.replace("_volume_", "_ptype_volume_")
            chunk_entry["ptype_array"] = np.stack(chunk_ptype, axis=0).astype(np.uint8)
            chunk_manifest["ptype_file"] = ptype_filename
        chunks.append(chunk_entry)

    return chunks, frame_w, frame_h


def upload_single_file(s3_client, bucket_name, filepath, filename):
    # 🌟 Guard against uploading empty or corrupt files (< 100 bytes)
    if os.path.getsize(filepath) < 100:
        print(f"  ⚠️ Skipping empty file (< 100 bytes): {filename}")
        return

    if filename.endswith(".json"):
        content_type = "application/json"
    elif filename.endswith(".gz"):
        content_type = "application/gzip"
    elif filename.endswith(".bin"):
        content_type = "application/octet-stream"
    else:
        content_type = "image/png"
    try:
        with open(filepath, 'rb') as f:
            s3_client.put_object(
                Bucket=bucket_name,
                Key=filename,
                Body=f,
                ContentType=content_type
            )
        print(f"  ✅ Uploaded to B2: {filename}")
    except Exception as e:
        print(f"  ❌ Failed to upload {filename}: {e}")


def upload_to_b2_parallel(folder_path, bucket_name="baroclinic-weather-data"):
    endpoint = os.environ.get("B2_ENDPOINT")
    key_id = os.environ.get("B2_KEY_ID")
    app_key = os.environ.get("B2_APPLICATION_KEY")

    if not all([endpoint, key_id, app_key]):
        print("⚠️ B2 Credentials not set in environment. Skipping cloud upload.")
        return

    print(f"\n☁️ Uploading {folder_path} assets to Backblaze B2 concurrently...")

    s3_client = boto3.client(
        service_name='s3',
        endpoint_url=f"https://{endpoint}",
        aws_access_key_id=key_id,
        aws_secret_access_key=app_key
    )

    all_files = [
        fname for fname in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, fname))
    ]

    # Binaries first, then every .json (manifests and the "latest" contour pointer),
    # so a pointer never goes live before the file it references.
    asset_files = [f for f in all_files if not f.endswith('.json')]
    json_files = [f for f in all_files if f.endswith('.json')]

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_WORKERS) as executor:
        futures = [
            executor.submit(upload_single_file, s3_client, bucket_name, os.path.join(folder_path, fname), fname)
            for fname in asset_files
        ]
        concurrent.futures.wait(futures)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(upload_single_file, s3_client, bucket_name, os.path.join(folder_path, fname), fname)
            for fname in json_files
        ]
        concurrent.futures.wait(futures)


def upload_to_huggingface(folder_path, repo_id="PhillyWeatherGuy/baroclinic-model-data"):
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("⚠️ HF_TOKEN not set in environment. Skipping Hugging Face upload.")
        return

    all_files = [
        fname for fname in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, fname))
    ]
    if not all_files:
        return

    # Upload binaries first, then JSON manifests/pointers so pointers never go live early
    asset_tuples = [(os.path.join(folder_path, f), f) for f in all_files if not f.endswith(".json")]
    json_tuples = [(os.path.join(folder_path, f), f) for f in all_files if f.endswith(".json")]

    print(f"\n🤗 Uploading {folder_path} ({len(all_files)} files) to Hugging Face Bucket ({repo_id})...")
    try:
        from huggingface_hub import batch_bucket_files
        if asset_tuples:
            batch_bucket_files(bucket_id=repo_id, add=asset_tuples, token=hf_token)
        if json_tuples:
            batch_bucket_files(bucket_id=repo_id, add=json_tuples, token=hf_token)
        print(f"  ✅ Uploaded to Hugging Face Bucket: {folder_path}")
    except Exception as e:
        print(f"  ❌ Failed to upload to Hugging Face Bucket: {e}")


def prune_old_huggingface_runs(repo_id="PhillyWeatherGuy/baroclinic-model-data", days_to_keep=3):
    """
    🌟 Automatically prunes dated files older than `days_to_keep` days from Hugging Face Bucket.
    Leaves un-dated master pointers (manifest.json, latest contours) completely intact.
    """
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        return

    cutoff_date = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_to_keep)
    cutoff_int = int(cutoff_date.strftime("%Y%m%d"))

    print(f"\n🧹 Checking for Hugging Face Bucket runs older than {cutoff_date.strftime('%Y-%m-%d')} (>{days_to_keep} days)...")

    try:
        from huggingface_hub import list_bucket_tree, delete_bucket_files
        all_files = [
            item.path
            for item in list_bucket_tree(bucket_id=repo_id, token=hf_token)
            if getattr(item, "type", "file") == "file"
        ]
        files_to_delete = []

        for fname in all_files:
            # Matches 8-digit date pattern: e.g. _20261005_
            match = re.search(r'_(\d{8})_', fname)
            if match:
                file_date_int = int(match.group(1))
                if file_date_int < cutoff_int:
                    files_to_delete.append(fname)

        if files_to_delete:
            print(f"  🗑️ Deleting {len(files_to_delete)} expired files older than {days_to_keep} days...")
            delete_bucket_files(bucket_id=repo_id, delete=files_to_delete, token=hf_token)
            print("  ✅ Pruning complete!")
        else:
            print("  ✨ No expired files found.")

    except Exception as e:
        print(f"  ⚠️ Could not prune old Hugging Face Bucket files: {e}")


def upload_pair_to_huggingface(folder_paths, label="pair"):
    valid_folders = [p for p in folder_paths if p and os.path.isdir(p)]
    if not valid_folders:
        return

    staging_dir = f"pair_upload_{re.sub(r'[^a-zA-Z0-9_]+', '_', label)}"
    if os.path.exists(staging_dir):
        shutil.rmtree(staging_dir, ignore_errors=True)
    os.makedirs(staging_dir, exist_ok=True)

    try:
        # Move files with os.replace/shutil.move so disk usage stays 1x (no duplicates!)
        for folder in valid_folders:
            for fname in os.listdir(folder):
                if fname == "manifest.json":
                    continue  # Avoid filename clash between paired params; frontend uses {model}_{param}_manifest.json
                src = os.path.join(folder, fname)
                if os.path.isfile(src):
                    shutil.move(src, os.path.join(staging_dir, fname))
            shutil.rmtree(folder, ignore_errors=True)

        upload_to_huggingface(staging_dir)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
        for folder in valid_folders:
            if os.path.exists(folder):
                shutil.rmtree(folder, ignore_errors=True)

def run_master_pipeline(selected_param_key="2t", custom_run=None, custom_date=None, do_upload=True):
    MODEL_NAME = "ecmwf"
    param_config = load_parameter_config(selected_param_key)
    patterns = param_config["filename_patterns"]

    output_dist_dir = f"run_{param_config['id']}"

    TIMINGS.clear()
    t_total = time.perf_counter()
    phases = {}

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    current_hour = now_utc.hour

    if custom_run and custom_date:
        CHOSEN_RUN, target_date = str(custom_run).zfill(2), str(custom_date)
    elif current_hour >= 20:
        CHOSEN_RUN, target_date = "12", now_utc.strftime("%Y%m%d")
    elif current_hour >= 14:
        CHOSEN_RUN, target_date = "06", now_utc.strftime("%Y%m%d")
    elif current_hour >= 8:
        CHOSEN_RUN, target_date = "00", now_utc.strftime("%Y%m%d")
    elif current_hour >= 2:
        CHOSEN_RUN = "18"
        target_date = (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")
    else:
        CHOSEN_RUN = "12"
        target_date = (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")

    init_time_iso = f"{target_date[:4]}-{target_date[4:6]}-{target_date[6:]}T{CHOSEN_RUN}:00:00Z"

    forecast_steps = get_forecast_steps(CHOSEN_RUN)
    print(f"🌍 [{param_config['id']}] Model: {MODEL_NAME} | Param: {param_config['name']} | Run: {CHOSEN_RUN}z on {target_date} ({len(forecast_steps)} steps, max F{forecast_steps[-1]:03d})")

    for f in glob.glob(f"{MODEL_NAME}_{param_config['id']}_*.grib2"):
        try: os.remove(f)
        except Exception: pass

    client = Client(source="azure", model="ifs", resol="0p25")
    os.makedirs(output_dist_dir, exist_ok=True)

    t0 = time.perf_counter()
    results = {}
    contour_steps = {}
    ptype_results = {}

    def _record_step(step, arr, packed, ptype_arr):
        results[step] = arr
        if packed and packed["props"]:
            contour_steps[step] = packed
        if ptype_arr is not None:
            ptype_results[step] = ptype_arr

    next_idx = 0
    retry_queue = []
    last_404_at = {}
    in_flight = {}
    concurrency = MAX_CONCURRENT_WORKERS
    timed_out = False

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_WORKERS) as executor:
        while not timed_out and (next_idx < len(forecast_steps) or in_flight or retry_queue):
            # When we hit an unavailable forecast hour, finish active downloads and then
            # wait in order for the next forecast hour (up to STEP_WAIT_TIMEOUT_SEC).
            if retry_queue and not in_flight:
                retry_queue.sort()
                step = retry_queue.pop(0)
                wait_start = time.monotonic()
                attempt = 0

                since_last = time.monotonic() - last_404_at.get(step, 0.0)
                if since_last < STEP_POLL_INTERVAL_SEC:
                    time.sleep(STEP_POLL_INTERVAL_SEC - since_last)

                while True:
                    attempt += 1
                    _, arr, packed, ptype_arr, status = fetch_and_process_step(
                        client, target_date, CHOSEN_RUN, step, param_config, MODEL_NAME, quiet_404=True
                    )
                    if status == "ok" and arr is not None:
                        _record_step(step, arr, packed, ptype_arr)
                        if attempt == 1:
                            concurrency = min(MAX_CONCURRENT_WORKERS, concurrency * 2)
                        else:
                            waited = time.monotonic() - wait_start
                            print(f"  ✅ [{param_config['id']}] F{step:03d} became available after {waited:.0f}s", flush=True)
                            concurrency = 1
                        break
                    elif status == "not_available":
                        elapsed = time.monotonic() - wait_start
                        remaining = STEP_WAIT_TIMEOUT_SEC - elapsed
                        if remaining <= 0:
                            print(
                                f"  ⏰ [{param_config['id']}] Timed out after {STEP_WAIT_TIMEOUT_SEC}s waiting for F{step:03d}; "
                                f"stopping remaining hours ({len(results)}/{len(forecast_steps)} collected).",
                                flush=True,
                            )
                            timed_out = True
                            break
                        if attempt == 1 or attempt % 4 == 0:
                            print(
                                f"  ⏳ [{param_config['id']}] Waiting for F{step:03d} "
                                f"({elapsed:.0f}s / {STEP_WAIT_TIMEOUT_SEC}s)...",
                                flush=True,
                            )
                        time.sleep(min(STEP_POLL_INTERVAL_SEC, remaining))
                    else:
                        break
                continue

            while not retry_queue and next_idx < len(forecast_steps) and len(in_flight) < concurrency:
                step = forecast_steps[next_idx]
                next_idx += 1
                fut = executor.submit(
                    fetch_and_process_step, client, target_date, CHOSEN_RUN, step, param_config, MODEL_NAME, quiet_404=True
                )
                in_flight[fut] = step

            if not in_flight:
                continue

            done, _ = concurrent.futures.wait(
                in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                step = in_flight.pop(fut)
                _, arr, packed, ptype_arr, status = fut.result()
                if status == "ok" and arr is not None:
                    _record_step(step, arr, packed, ptype_arr)
                elif status == "not_available":
                    retry_queue.append(step)
                    last_404_at[step] = time.monotonic()
                    concurrency = 1

    phases["fetch_phase"] = time.perf_counter() - t0
    print(f"[{param_config['id']}] steps ok: {len(results)}/{len(forecast_steps)}", flush=True)

    sorted_steps = sorted(results.keys())
    if not sorted_steps:
        print(f"❌ [{param_config['id']}] No frames processed. Exiting pipeline.")
        return None

    # 🌟 Interval Accumulation Differencing (e.g. 6h / 24h Snowfall or Precipitation)
    interval_h = param_config.get("interval_hours")
    if not interval_h:
        match = re.search(r'[-_]?(6|24)h(?:r)?$', param_config.get("id", "").lower())
        if match:
            interval_h = int(match.group(1))

    derived_kind = param_config.get("derived")

    # 🌟 Kuchera Snowfall Accumulation (total, 6h, 24h, 48h) — low-RAM streaming
    if derived_kind == "kuchera_snow":
        out_res = {}
        cum_window = {}
        prev_sf = None
        running = None
        for s in sorted_steps:
            cur_sf = results[s]["sf_in"]
            cur_slr = results[s]["slr"]
            if prev_sf is None:
                inc = np.zeros_like(cur_sf, dtype=np.float32)
                running = np.zeros_like(cur_sf, dtype=np.float32)
            else:
                inc = np.maximum(0.0, cur_sf - prev_sf) * cur_slr
            prev_sf = cur_sf
            running = running + inc
            del results[s]

            if interval_h:
                cum_window[s] = running.copy()
                cands = [st for st in cum_window if st <= s - interval_h]
                if cands:
                    anchor = max(cands)
                    base = cum_window[anchor]
                    out_res[s] = normalize_array(np.maximum(0.0, running - base), param_config)
                    for old_st in [st for st in cum_window if st < anchor]:
                        del cum_window[old_st]
                else:
                    out_res[s] = normalize_array(running, param_config)
            else:
                out_res[s] = normalize_array(running, param_config)
        cum_window.clear()
        del prev_sf, running
        results = out_res

    # 🌟 Freezing Rain Accumulation (total, 6h, 24h, 48h) — low-RAM streaming
    elif derived_kind == "fzra":
        out_res = {}
        cum_window = {}
        prev_tp = None
        running = None
        for s in sorted_steps:
            cur_tp = results[s]["tp_in"]
            cur_mask = results[s]["is_fzra"]
            if prev_tp is None:
                inc = np.zeros_like(cur_tp, dtype=np.float32)
                running = np.zeros_like(cur_tp, dtype=np.float32)
            else:
                inc = np.maximum(0.0, cur_tp - prev_tp) * cur_mask
            prev_tp = cur_tp
            running = running + inc
            del results[s]

            if interval_h:
                cum_window[s] = running.copy()
                cands = [st for st in cum_window if st <= s - interval_h]
                if cands:
                    anchor = max(cands)
                    base = cum_window[anchor]
                    out_res[s] = normalize_array(np.maximum(0.0, running - base), param_config)
                    for old_st in [st for st in cum_window if st < anchor]:
                        del cum_window[old_st]
                else:
                    out_res[s] = normalize_array(running, param_config)
            else:
                out_res[s] = normalize_array(running, param_config)
        cum_window.clear()
        del prev_tp, running
        results = out_res

    # 🌟 Snow Depth Change (total, 6h, 24h, 48h)
    elif derived_kind == "snow_depth":
        out_res = {}
        base0 = results[sorted_steps[0]]
        for s in sorted_steps:
            if interval_h:
                cands = [st for st in sorted_steps if st <= s - interval_h]
                base = results[max(cands)] if cands else base0
            else:
                base = base0
            out_res[s] = normalize_array(np.maximum(0.0, results[s] - base), param_config)
        results = out_res

    # 🌟 Cumulative Maximum Accumulation (e.g. max_gust10)
    elif param_config.get("is_max_accum"):
        accum_results = {}
        running_max = None
        for s in sorted_steps:
            arr = results[s]
            if running_max is None:
                running_max = arr.copy()
            else:
                running_max = np.maximum(running_max, arr)
            accum_results[s] = normalize_array(running_max, param_config)
        results = accum_results

    # 🌟 Interval Accumulation Differencing (e.g. 6h / 24h / 48h Snowfall or Precipitation)
    elif interval_h:
        diff_results = {}
        is_precip_anom = param_config.get("anom_kind") == "precip_window"
        clim_key = param_config.get("clim_key")

        for s in sorted_steps:
            target_prev = s - interval_h
            if target_prev <= 0:
                prev_arr = results.get(0, 0.0)
                actual_span_h = max(1, s)
            else:
                candidates = [st for st in sorted_steps if st <= target_prev]
                prev_s = max(candidates) if candidates else None
                prev_arr = results[prev_s] if prev_s is not None else 0.0
                actual_span_h = max(1, s - (prev_s or 0))

            diff_mm = np.maximum(0.0, results[s] - prev_arr)
            if is_precip_anom and clim_key:
                clim_mm = get_climatology_grid(clim_key, target_date, CHOSEN_RUN, s, diff_mm.shape)
                if actual_span_h < interval_h:
                    clim_mm = clim_mm * (actual_span_h / float(interval_h))
                anom_in = (diff_mm - clim_mm) * 0.0393701
                diff_results[s] = normalize_array(anom_in, param_config)
            else:
                diff_results[s] = normalize_array(diff_mm, param_config)
        results = diff_results

    frame_arrays = [results[s] for s in sorted_steps]
    ptype_arrays = [ptype_results.get(s) for s in sorted_steps]
    steps_written = sorted_steps

    if not frame_arrays:
        print(f"❌ [{param_config['id']}] No frames processed. Exiting pipeline.")
        return

    t0 = time.perf_counter()
    if contour_steps and "run_contours" in patterns:
        contour_binary = assemble_contour_file(contour_steps)
        compressed_contours = gzip.compress(contour_binary, compresslevel=6)

        if len(compressed_contours) >= 100:
            master_contours = {
                "model": MODEL_NAME,
                "parameter": param_config["id"],
                "run": f"{CHOSEN_RUN}z",
                "date": target_date,
                "steps": {
                    str(step): {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "geometry": {"type": "MultiLineString", "coordinates": []},
                                "properties": props,
                            }
                            for props in contour_steps[step]["props"]
                        ],
                    }
                    for step in sorted(contour_steps)
                },
            }

            run_contour_filename = patterns["run_contours"].format(
                model=MODEL_NAME, param=param_config["id"], date=target_date, run=CHOSEN_RUN.lower()
            )
            run_binary_filename = run_contour_filename.replace(".json", ".bin.gz")
            master_contours["binary"] = {
                "format": CONTOUR_FORMAT,
                "scale": CONTOUR_COORD_SCALE,
                "file": run_binary_filename,
            }

            print(f"  📦 [{param_config['id']}] Contours: {len(contour_binary)/1e6:.2f} MB raw -> {len(compressed_contours)/1e6:.2f} MB gzip")

            with open(os.path.join(output_dist_dir, run_contour_filename), 'w') as f:
                json.dump(master_contours, f, separators=(",", ":"))
            with open(os.path.join(output_dist_dir, run_binary_filename), "wb") as f:
                f.write(compressed_contours)

            if "latest_contours" in patterns:
                latest_contour_filename = patterns["latest_contours"].format(
                    model=MODEL_NAME, param=param_config["id"]
                )
                with open(os.path.join(output_dist_dir, latest_contour_filename), 'w') as f:
                    json.dump(master_contours, f, separators=(",", ":"))
    phases["contour_file"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    chunks, frame_w, frame_h = build_volume_chunks(
        frame_arrays,
        steps_written,
        model_name=MODEL_NAME,
        param_config=param_config,
        target_date=target_date,
        chosen_run=CHOSEN_RUN,
        ptype_arrays=ptype_arrays if ptype_results else None
    )

    manifest_chunks = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=GZIP_THREADS) as gz_pool:
        gz_futures = []
        for chunk in chunks:
            filename = chunk["manifest_data"]["file"]
            filepath = os.path.join(output_dist_dir, filename)

            if filename.endswith(".bin"):
                gz_futures.append(gz_pool.submit(_gzip_to_file, filepath, chunk["array"].tobytes()))
                ptype_filename = chunk["manifest_data"].get("ptype_file")
                if ptype_filename and "ptype_array" in chunk:
                    gz_futures.append(gz_pool.submit(
                        _gzip_to_file,
                        os.path.join(output_dist_dir, ptype_filename),
                        chunk["ptype_array"].tobytes(),
                    ))
            elif filename.endswith(".webp"):
                cv2.imwrite(filepath, chunk["array"], [int(cv2.IMWRITE_WEBP_QUALITY), 101])
            else:
                cv2.imwrite(filepath, chunk["array"], [int(cv2.IMWRITE_PNG_COMPRESSION), 6])

            manifest_chunks.append(chunk["manifest_data"])

        # Re-raise any compression/write error here, exactly as the old serial loop would have.
        for fut in gz_futures:
            fut.result()
    phases["volumes+gzip"] = time.perf_counter() - t0

    manifest = {
        "model": MODEL_NAME,
        "parameter": param_config["id"],
        "name": param_config.get("name", param_config["id"]),
        "unit": param_config.get("unit", ""),
        "scaling": param_config.get("scaling", {}),
        "run": f"{CHOSEN_RUN}z",
        "date": target_date,
        "init_time": init_time_iso,
        "type": "volume_chunked",
        "total_frames": len(steps_written),
        "frame_width": frame_w,
        "frame_height": frame_h,
        "temp_min_k": param_config.get("min_val", param_config.get("scaling", {}).get("min_val", 0.0)),
        "temp_max_k": param_config.get("max_val", param_config.get("scaling", {}).get("max_val", 255.0)),
        "chunks": manifest_chunks,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z"
    }

    run_manifest_filename = patterns["run_manifest"].format(
        model=MODEL_NAME, param=param_config["id"], date=target_date, run=CHOSEN_RUN.lower()
    )

    manifest_files_to_write = ["manifest.json", run_manifest_filename]

    if "latest_manifest" in patterns:
        latest_manifest_filename = patterns["latest_manifest"].format(
            model=MODEL_NAME, param=param_config["id"]
        )
        manifest_files_to_write.append(latest_manifest_filename)

    for m_fname in manifest_files_to_write:
        m_path = os.path.join(output_dist_dir, m_fname)
        with open(m_path, 'w') as f:
            json.dump(manifest, f, indent=2)

    print(f"\n🎉 [{param_config['id']}] Assets ready in {output_dist_dir}/")

    if do_upload:
        t0 = time.perf_counter()
        upload_to_huggingface(output_dist_dir)
        phases["hf_upload"] = time.perf_counter() - t0
        try:
            shutil.rmtree(output_dist_dir)
            print(f"  ✅ [{param_config['id']}] Cleanup complete.")
        except Exception as e:
            print(f"  ❌ [{param_config['id']}] Failed to delete temp directory: {e}")

    _print_timing(param_config["id"], phases, time.perf_counter() - t_total)
    return output_dist_dir


def _fetch_ecmwf_cube_step(client, target_date, chosen_run, step, cube_coord, quiet_404=False):
    from cube_packer import CUBE_LEVELS, OMEGA_LEVELS
    pref = f"ecmwf_cube_f{int(step):03d}"
    pl_specs = [
        ("t", CUBE_LEVELS, 1.0),
        ("r", CUBE_LEVELS, 1.0),
        ("u", CUBE_LEVELS, 1.0),
        ("v", CUBE_LEVELS, 1.0),
        ("gh", CUBE_LEVELS, 1.0),
        ("w", OMEGA_LEVELS, 1.0),
    ]
    sfc_specs = [
        ("sp", "sp", 1.0),
        ("z", "orog", 1.0 / 9.80665),
        ("2t", "t2m", 1.0),
        ("2d", "2d", 1.0),
        ("10u", "10u", 1.0),
        ("10v", "10v", 1.0),
    ]
    fields = {}
    try:
        for param_name, lvls, mult in pl_specs:
            tmp_p = f"{pref}_{param_name}.grib2"
            d, _, _ = _retrieve_pl_dict(client, target_date, chosen_run, step, param_name, lvls, tmp_p)
            if d is None:
                raise FileNotFoundError(f"404 not found: {param_name} F{step:03d}")
            for lvl, arr in d.items():
                fields[("pl", param_name, int(lvl))] = arr * mult if mult != 1.0 else arr

        for grib_p, out_k, mult in sfc_specs:
            tmp_s = f"{pref}_{out_k}.grib2"
            arr = _retrieve_sfc_arr(client, target_date, chosen_run, step, grib_p, tmp_s)
            if arr is not None:
                fields[("sfc", out_k, None)] = arr * mult if mult != 1.0 else arr

        cube_coord.stage_step(step, fields)
        fields.clear()
        print(f"  🧊 [ecmwf-cube] Staged F{step:03d}", flush=True)
        return step, "ok"
    except Exception as e:
        fields.clear()
        if _is_step_unavailable_error(e):
            if not quiet_404:
                print(f"  ⏳ [ecmwf-cube] F{step:03d} not available yet", flush=True)
            return step, "not_available"
        print(f"  ❌ [ecmwf-cube] Error F{step:03d}: {e}", flush=True)
        return step, "error"


def run_cube_pipeline(custom_run=None, custom_date=None):
    from cube_packer import CubeCoordinator

    MODEL_NAME = "ecmwf"
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    current_hour = now_utc.hour

    if custom_run and custom_date:
        CHOSEN_RUN, target_date = str(custom_run).zfill(2), str(custom_date)
    elif current_hour >= 20:
        CHOSEN_RUN, target_date = "12", now_utc.strftime("%Y%m%d")
    elif current_hour >= 14:
        CHOSEN_RUN, target_date = "06", now_utc.strftime("%Y%m%d")
    elif current_hour >= 8:
        CHOSEN_RUN, target_date = "00", now_utc.strftime("%Y%m%d")
    elif current_hour >= 2:
        CHOSEN_RUN = "18"
        target_date = (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")
    else:
        CHOSEN_RUN = "12"
        target_date = (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")

    forecast_steps = get_forecast_steps(CHOSEN_RUN)
    print(f"🧊 [ecmwf-cube] Run: {CHOSEN_RUN}z on {target_date} ({len(forecast_steps)} steps)", flush=True)

    client = Client(source="azure", model="ifs", resol="0p25")
    tmp_root = "/tmp/ecmwf_cube_work"
    if os.path.exists(tmp_root):
        shutil.rmtree(tmp_root, ignore_errors=True)
    os.makedirs(tmp_root, exist_ok=True)

    cube_coord = CubeCoordinator(
        model_name=MODEL_NAME,
        target_date=target_date,
        chosen_run=CHOSEN_RUN,
        grid_shape=(721, 1440),
        tmp_dir=tmp_root,
    )

    block_size = 10
    try:
        for b_idx, start_i in enumerate(range(0, len(forecast_steps), block_size)):
            block_steps = forecast_steps[start_i:start_i + block_size]
            completed = set()
            timed_out = False

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(block_steps))) as executor:
                futs = {
                    executor.submit(_fetch_ecmwf_cube_step, client, target_date, CHOSEN_RUN, s, cube_coord, True): s
                    for s in block_steps
                }
                pending = []
                for fut in concurrent.futures.as_completed(futs):
                    step, status = fut.result()
                    if status == "ok":
                        completed.add(step)
                    elif status == "not_available":
                        pending.append(step)

            for step in sorted(pending):
                wait_start = time.monotonic()
                while True:
                    _, status = _fetch_ecmwf_cube_step(client, target_date, CHOSEN_RUN, step, cube_coord, True)
                    if status == "ok":
                        completed.add(step)
                        break
                    elif status == "not_available":
                        rem = STEP_WAIT_TIMEOUT_SEC - (time.monotonic() - wait_start)
                        if rem <= 0:
                            timed_out = True
                            break
                        time.sleep(min(STEP_POLL_INTERVAL_SEC, rem))
                    else:
                        break
                if timed_out:
                    break

            if completed:
                stage_dir = os.path.join(tmp_root, f"upload_b{b_idx}")
                os.makedirs(stage_dir, exist_ok=True)
                n_tiles = cube_coord.seal_block_into_staging(b_idx, sorted(completed), stage_dir, gzip_threads=GZIP_THREADS)
                print(f"  📦 [ecmwf-cube] Sealed block b{b_idx} ({len(completed)} steps, {n_tiles} tiles)", flush=True)
                upload_to_huggingface(stage_dir)
                shutil.rmtree(stage_dir, ignore_errors=True)

            if timed_out or len(completed) < len(block_steps):
                break
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    target_params = []
    custom_run = None
    custom_date = None
    run_prune = True
    explicit_prune_flag = False
    cubes_only = False

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--run" and i + 1 < len(args):
            custom_run = args[i + 1]
            i += 2
        elif args[i] == "--date" and i + 1 < len(args):
            custom_date = args[i + 1]
            i += 2
        elif args[i] == "--prune":
            run_prune = True
            explicit_prune_flag = True
            i += 1
        elif args[i] == "--no-prune":
            run_prune = False
            explicit_prune_flag = True
            i += 1
        elif args[i] == "--cubes-only":
            cubes_only = True
            i += 1
        else:
            target_params.append(args[i])
            i += 1

    if cubes_only:
        run_cube_pipeline(custom_run=custom_run, custom_date=custom_date)
        sys.exit(0)

    if not target_params:
        if os.path.exists(CONFIG_FILE_PATH):
            with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                all_keys = list(data.get("parameters", {}).keys())
                all_set = set(all_keys)
                ordered = []
                for pair in PRIORITY_PARAM_PAIRS:
                    for pk in pair:
                        if pk in all_set and pk not in ordered:
                            ordered.append(pk)
                for pk in all_keys:
                    if pk not in ordered:
                        ordered.append(pk)
                target_params = ordered
        else:
            target_params = ["2t"]

    print(f"🚀 Launching Pipeline for Parameters: {target_params}")

    batch_size = MAX_CONCURRENT_PARAMS
    t_run = time.perf_counter()

    for i in range(0, len(target_params), batch_size):
        batch = target_params[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = math.ceil(len(target_params) / batch_size)
        t_batch = time.perf_counter()

        print(f"\n📦 [Batch {batch_num}/{total_batches}] Running {len(batch)} parameter(s) concurrently: {batch}")

        pair_folders = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(batch)) as executor:
            futures = {executor.submit(run_master_pipeline, param, custom_run, custom_date, False): param for param in batch}
            for future in concurrent.futures.as_completed(futures):
                param = futures[future]
                try:
                    out_dir = future.result()
                    if out_dir:
                        pair_folders.append(out_dir)
                    print(f"✅ Finished parameter: {param}")
                except Exception as e:
                    print(f"❌ Error processing parameter '{param}': {e}")

        if pair_folders:
            t_up = time.perf_counter()
            upload_pair_to_huggingface(pair_folders, label="_".join(batch))
            print(f"⏱️ Paired upload {batch} took {time.perf_counter() - t_up:.1f}s", flush=True)

        print(f"⏱️ Batch {batch_num}/{total_batches} took {time.perf_counter() - t_batch:.1f}s", flush=True)

    print("\n🎉 ALL PARAMETERS COMPLETED SUCCESSFULLY!")
    if run_prune:
        t_p = time.perf_counter()
        prune_old_huggingface_runs(days_to_keep=3)
        print(f"⏱️ prune {time.perf_counter() - t_p:.1f}s | pipeline total {time.perf_counter() - t_run:.1f}s", flush=True)
    else:
        print(f"⏱️ prune skipped (--no-prune) | pipeline total {time.perf_counter() - t_run:.1f}s", flush=True)
