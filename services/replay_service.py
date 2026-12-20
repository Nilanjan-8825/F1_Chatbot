"""
Race Replay Backend Module

Handles data processing and time-synchronized frame generation for race replays:
- Track shape extraction from FastF1 GPS position data (uniform arc-length sampled,
  properly centered & Y-inverted for SVG rendering)
- Fast vectorized 2D (x, y) driver position interpolation from Session.pos_data
- Live race timing, accurate gaps to leader, pit/DNF status, and FIA track status
- Per-lap race replay summaries & race control event timelines
- Bounded in-memory LRU caching to avoid re-processing sessions
"""

import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Dict, List, Any, Optional, Tuple, Callable

import numpy as np
import pandas as pd

from services.fastf1_service import FastF1Service
from services import openf1_service

logger = logging.getLogger("f1.replay")


# Fallback team colors (when FastF1 TeamColor is missing or empty)
TEAM_COLOR_FALLBACKS: Dict[str, str] = {
    "red bull": "#3671C6",
    "mercedes": "#27F4D2",
    "ferrari": "#E80020",
    "mclaren": "#FF8000",
    "aston martin": "#229971",
    "alpine": "#0093CC",
    "williams": "#64C4FF",
    "rb": "#6692FF",
    "racing bulls": "#6692FF",
    "alphatauri": "#5E8FAA",
    "kick sauber": "#52E252",
    "sauber": "#52E252",
    "alfa romeo": "#C92D4B",
    "haas": "#B6BABD",
}

TRACK_STATUS_MAP: Dict[str, Dict[str, str]] = {
    "1": {"code": "GREEN", "label": "Track Clear"},
    "2": {"code": "YELLOW", "label": "Yellow Flag"},
    "4": {"code": "SC", "label": "Safety Car"},
    "5": {"code": "RED", "label": "Red Flag"},
    "6": {"code": "VSC", "label": "Virtual Safety Car"},
    "7": {"code": "VSC", "label": "VSC Ending"},
}


# Bounded caches for pre-computed replay structures (tighter cap on Cloud Run)
_MAX_CACHE_ITEMS = int(os.getenv("REPLAY_MAX_CACHE_ITEMS", "2" if os.getenv("K_SERVICE") else "4"))
_cache_lock = threading.Lock()
_timeline_cache: "OrderedDict[Tuple[int, str, str], ReplayTimeline]" = OrderedDict()
_replay_data_cache: "OrderedDict[Tuple[int, str, str], Dict[str, Any]]" = OrderedDict()
_track_shape_cache: "OrderedDict[Tuple[int, str, str], Dict[str, Any]]" = OrderedDict()


def sanitize_for_json(obj: Any) -> Any:
    """
    Recursively convert NumPy scalars/arrays and replace NaN/Inf with None
    so Starlette WebSocket send_json() and FastAPI responses never emit invalid JSON.
    """
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, dict):
        return {str(k) if not isinstance(k, (str, int)) else k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v) for v in obj.tolist()]
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def _safe_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Safely read FastF1 Session @property attributes that may raise DataNotLoadedError."""
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _clean_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    if isinstance(val, float) and math.isnan(val):
        return default
    try:
        if pd.isna(val):
            return default
    except Exception:
        pass
    s = str(val).strip()
    return s if s and s.lower() != "nan" else default


def _clean_color(raw_color: Any, team_name: str = "") -> str:
    raw = _clean_str(raw_color).lstrip("#")
    if len(raw) == 6 and all(c in "0123456789abcdefABCDEF" for c in raw):
        return f"#{raw.upper()}"
    team_lower = team_name.lower()
    for key, hex_col in TEAM_COLOR_FALLBACKS.items():
        if key in team_lower:
            return hex_col
    return "#E10600"


class _CoordTransform:
    """Consistent rotation + aspect-preserving centered SVG normalization (Y-inverted)."""

    def __init__(
        self,
        ref_x: np.ndarray,
        ref_y: np.ndarray,
        rotation_deg: float = 0.0,
        target_size: float = 1000.0,
        margin: float = 65.0,
    ):
        self.rotation_deg = float(rotation_deg)
        self.target_size = float(target_size)

        rx, ry = _rotate_points(ref_x, ref_y, self.rotation_deg)
        self.x_min = float(np.min(rx))
        self.x_max = float(np.max(rx))
        self.y_min = float(np.min(ry))
        self.y_max = float(np.max(ry))

        x_range = self.x_max - self.x_min if self.x_max > self.x_min else 1.0
        y_range = self.y_max - self.y_min if self.y_max > self.y_min else 1.0

        usable = max(100.0, self.target_size - 2.0 * margin)
        self.scale = usable / max(x_range, y_range)
        self.offset_x = (self.target_size - x_range * self.scale) / 2.0
        self.offset_y = (self.target_size - y_range * self.scale) / 2.0

    def apply(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rx, ry = _rotate_points(x, y, self.rotation_deg)
        nx = (rx - self.x_min) * self.scale + self.offset_x
        # Invert Y so North (+Y in FastF1) points UP in SVG coordinates
        ny = self.target_size - ((ry - self.y_min) * self.scale + self.offset_y)
        return nx, ny


def _build_subpath(sx: np.ndarray, sy: np.ndarray, start_idx: int, end_idx: int, allow_wrap_cap: bool = True) -> str:
    """Build an SVG path string along (sx, sy) from start_idx forward (mod N) to end_idx."""
    n = len(sx)
    if n == 0:
        return ""
    start_idx = start_idx % n
    end_idx = end_idx % n
    steps = (end_idx - start_idx) % n
    if steps == 0:
        steps = max(3, n // 24)
    elif allow_wrap_cap and steps > int(n * 0.35):
        # Guard against figure-8 crossover or noisy sector coordinate projections
        steps = max(5, n // 16)

    cmds = []
    for k in range(steps + 1):
        i = (start_idx + k) % n
        cmds.append(f"{'M' if k == 0 else 'L'} {round(float(sx[i]), 1)} {round(float(sy[i]), 1)}")
    return " ".join(cmds)


def _extract_track_and_transform(sess, event_fallback: str) -> Tuple[Dict[str, Any], _CoordTransform]:
    """Extract reference track outline and coordinate transformer from a loaded Session."""
    all_laps = sess.laps
    if all_laps is None or all_laps.empty:
        raise ValueError("No lap data available for this session.")

    ref_lap = all_laps.pick_fastest()
    if ref_lap is None:
        ref_lap = all_laps.pick_fastest(only_by_time=True)

    pos_data = None
    if ref_lap is not None:
        try:
            pos_data = ref_lap.get_pos_data()
        except Exception:
            pos_data = None

    # Fallback: scan laps if fastest lap had no position telemetry
    if pos_data is None or pos_data.empty:
        for _, candidate in all_laps.iterlaps():
            try:
                cand_pos = candidate.get_pos_data()
                if cand_pos is not None and len(cand_pos) > 50:
                    pos_data = cand_pos
                    break
            except Exception:
                continue

    if pos_data is None or pos_data.empty:
        raise ValueError("No GPS position telemetry available for this session.")

    raw_x = pd.to_numeric(pos_data["X"], errors="coerce").to_numpy(dtype=np.float64)
    raw_y = pd.to_numeric(pos_data["Y"], errors="coerce").to_numpy(dtype=np.float64)
    raw_z = (
        pd.to_numeric(pos_data["Z"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "Z" in pos_data.columns
        else np.zeros(len(raw_x), dtype=np.float64)
    )
    valid = np.isfinite(raw_x) & np.isfinite(raw_y)
    raw_x, raw_y, raw_z = raw_x[valid], raw_y[valid], raw_z[valid]
    if len(raw_x) < 10:
        raise ValueError("Insufficient valid GPS track coordinates for this session.")

    raw_perim = float(np.sum(np.hypot(np.diff(raw_x), np.diff(raw_y))))
    unit_to_m = 0.1 if raw_perim > 15000.0 else 1.0
    track_length_m = max(2500.0, raw_perim * unit_to_m)
    min_alt_abs_m = float(np.min(raw_z)) * unit_to_m
    max_alt_abs_m = float(np.max(raw_z)) * unit_to_m
    rel_z_m = raw_z * unit_to_m - min_alt_abs_m

    circuit_info = None
    rotation_angle = 0.0
    try:
        circuit_info = sess.get_circuit_info()
        if circuit_info is not None and hasattr(circuit_info, "rotation") and pd.notna(circuit_info.rotation):
            rotation_angle = float(circuit_info.rotation)
    except Exception:
        circuit_info = None

    transform = _CoordTransform(raw_x, raw_y, rotation_deg=rotation_angle, target_size=1000.0, margin=65.0)
    tx, ty = transform.apply(raw_x, raw_y)

    # Resample uniformly by arc-length (~240 points) for smooth rendering & accurate distance mapping
    dx = np.diff(tx)
    dy = np.diff(ty)
    seg_len = np.hypot(dx, dy)
    cum_len = np.concatenate(([0.0], np.cumsum(seg_len)))
    total_len = float(cum_len[-1])

    if total_len > 0:
        sample_dists = np.linspace(0.0, total_len, 360, endpoint=False)
        sx = np.interp(sample_dists, cum_len, tx)
        sy = np.interp(sample_dists, cum_len, ty)
        sz_raw = np.interp(sample_dists, cum_len, rel_z_m)
    else:
        step = max(1, len(tx) // 360)
        sx, sy, sz_raw = tx[::step], ty[::step], rel_z_m[::step]

    n_sample = len(sx)
    k_win = min(13, max(3, n_sample // 24))
    kernel = np.hanning(k_win + 2)[1:-1]
    kernel = kernel / np.sum(kernel)
    padded_z = np.concatenate([sz_raw[-k_win:], sz_raw, sz_raw[:k_win]])
    smooth_z = np.convolve(padded_z, kernel, mode="same")[k_win : k_win + n_sample]
    smooth_z = smooth_z - float(np.min(smooth_z))

    step_dist_m = max(1.0, track_length_m / max(1, n_sample))
    dz_m = (np.roll(smooth_z, -2) - np.roll(smooth_z, 2)) / (4.0 * step_dist_m)
    grade_pct = np.clip(dz_m * 100.0, -25.0, 25.0)

    track_points = [
        {
            "x": round(float(sx[i]), 1),
            "y": round(float(sy[i]), 1),
            "z": round(float(smooth_z[i]), 2),
            "grade": round(float(grade_pct[i]), 1),
        }
        for i in range(n_sample)
    ]
    peak_idx = int(np.argmax(smooth_z)) if n_sample else 0
    steep_idx = int(np.argmax(np.abs(grade_pct))) if n_sample else 0
    elevation_stats = {
        "min_alt_m": round(min_alt_abs_m, 1),
        "max_alt_m": round(max(max_alt_abs_m, min_alt_abs_m + (float(np.max(smooth_z)) if n_sample else 0.0)), 1),
        "elevation_delta_m": round(float(np.max(smooth_z)) if n_sample else 0.0, 1),
        "max_climb_pct": round(float(np.max(grade_pct)) if n_sample else 0.0, 1),
        "max_drop_pct": round(float(np.min(grade_pct)) if n_sample else 0.0, 1),
        "track_length_m": round(track_length_m, 0),
        "highest_point": track_points[peak_idx] if track_points else {"x": 500.0, "y": 500.0, "z": 0.0},
        "steepest_point": track_points[steep_idx] if track_points else {"x": 500.0, "y": 500.0, "z": 0.0, "grade": 0.0},
    }

    path_commands = [
        f"{'M' if i == 0 else 'L'} {pt['x']} {pt['y']}"
        for i, pt in enumerate(track_points)
    ]
    path_string = " ".join(path_commands) + " Z" if path_commands else ""

    corners = []
    if circuit_info is not None and hasattr(circuit_info, "corners") and circuit_info.corners is not None:
        for _, corner in circuit_info.corners.iterrows():
            cx_val = corner.get("X")
            cy_val = corner.get("Y")
            num_val = corner.get("Number")
            if pd.isna(cx_val) or pd.isna(cy_val) or pd.isna(num_val):
                continue
            cx_norm, cy_norm = transform.apply(
                np.array([float(cx_val)], dtype=np.float64),
                np.array([float(cy_val)], dtype=np.float64),
            )
            corners.append({
                "number": int(float(num_val)),
                "letter": _clean_str(corner.get("Letter", "")),
                "x": round(float(cx_norm[0]), 1),
                "y": round(float(cy_norm[0]), 1),
            })

    # Build FIA marshal sector sub-paths around the circuit for localized yellow flags
    n_pts = len(sx)
    sector_paths: Dict[str, str] = {}
    if (
        circuit_info is not None
        and hasattr(circuit_info, "marshal_sectors")
        and circuit_info.marshal_sectors is not None
        and not circuit_info.marshal_sectors.empty
    ):
        ms_entries: List[Tuple[int, int]] = []
        for _, mrow in circuit_info.marshal_sectors.iterrows():
            mx_val = mrow.get("X")
            my_val = mrow.get("Y")
            mnum_val = mrow.get("Number")
            if pd.isna(mx_val) or pd.isna(my_val) or pd.isna(mnum_val):
                continue
            mx_n, my_n = transform.apply(
                np.array([float(mx_val)], dtype=np.float64),
                np.array([float(my_val)], dtype=np.float64),
            )
            d2 = (sx - mx_n[0]) ** 2 + (sy - my_n[0]) ** 2
            ms_entries.append((int(float(mnum_val)), int(np.argmin(d2))))

        ms_entries.sort(key=lambda item: item[0])
        for i, (snum, s_idx) in enumerate(ms_entries):
            next_idx = ms_entries[(i + 1) % len(ms_entries)][1]
            sector_paths[str(snum)] = _build_subpath(sx, sy, s_idx, next_idx)

    if not sector_paths and n_pts >= 15:
        num_sec = 15
        for s in range(num_sec):
            i0 = int(round(s * n_pts / num_sec)) % n_pts
            i1 = int(round((s + 1) * n_pts / num_sec)) % n_pts
            sector_paths[str(s + 1)] = _build_subpath(sx, sy, i0, i1)

    # Build localized turn sub-paths centered around each corner apex
    turn_paths: Dict[str, str] = {}
    half_turn_win = max(4, n_pts // 36)
    for c in corners:
        c_key = str(c["number"])
        if c_key in turn_paths:
            continue
        d2 = (sx - c["x"]) ** 2 + (sy - c["y"]) ** 2
        c_idx = int(np.argmin(d2))
        turn_paths[c_key] = _build_subpath(
            sx,
            sy,
            (c_idx - half_turn_win) % n_pts,
            (c_idx + half_turn_win) % n_pts,
            allow_wrap_cap=False,
        )

    circuit_name = event_fallback
    try:
        if hasattr(sess, "event") and sess.event is not None:
            circuit_name = (
                _clean_str(sess.event.get("Location"))
                or _clean_str(sess.event.get("EventName"))
                or event_fallback
            )
    except Exception:
        pass

    track_dict = {
        "track": track_points,
        "track_points": track_points,
        "path": path_string,
        "sector_paths": sector_paths,
        "turn_paths": turn_paths,
        "start_finish": track_points[0] if track_points else {"x": 500.0, "y": 500.0},
        "corners": corners,
        # Coordinates are already rotated and Y-inverted for screen rendering
        "rotation": 0.0,
        "applied_rotation": round(float(rotation_angle), 2),
        "circuit_name": circuit_name,
        "elevation_stats": elevation_stats,
    }
    return track_dict, transform


# ---------------------------------------------------------------------------
# Time-Synchronized Replay Timeline Engine
# ---------------------------------------------------------------------------

class ReplayTimeline:
    """
    Holds compact vectorized position & timing arrays for a session so any frame
    can be served in <0.1ms over WebSocket or HTTP.
    """

    def __init__(
        self,
        sess,
        year: int,
        event: str,
        session_type: str,
        progress_cb: Optional[Callable[[str, str], None]] = None,
    ):
        t0 = time.perf_counter()
        self.year = int(year)
        self.event = str(event)
        self.session_type = str(session_type).upper()
        self.is_race_like = self.session_type in ("R", "S", "RACE", "SPRINT")

        if progress_cb:
            progress_cb("track", "Extracting circuit geometry & FIA marshal sectors...")
        self.track_shape, self.transform = _extract_track_and_transform(sess, event)
        self.drivers = get_driver_info(sess)
        self.driver_map = {d["code"]: d for d in self.drivers if d.get("code")}
        self.events = _extract_race_events(sess)

        all_laps = sess.laps
        max_lap_val = all_laps["LapNumber"].dropna().max() if not all_laps.empty else 1
        self.total_laps = max(1, int(float(max_lap_val))) if pd.notna(max_lap_val) else 1

        # Determine active session [t_start, t_end] in SessionTime seconds
        t_start, t_end = self._determine_time_bounds(sess, all_laps)
        self.dt = 0.5  # 2 Hz precomputed grid, linearly interpolated smoothly in UI
        self.t_grid = np.arange(t_start, t_end + self.dt, self.dt, dtype=np.float64)
        self.num_frames = len(self.t_grid)
        self.t_start = float(self.t_grid[0])
        self.t_end = float(self.t_grid[-1])
        self.duration_seconds = max(0.0, self.t_end - self.t_start)

        if progress_cb:
            progress_cb("positions", f"Interpolating 2D GPS telemetry for {len(self.drivers)} drivers...")
        # Build vectorized X/Y arrays per driver from sess.pos_data
        self.driver_xy: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._build_driver_positions(sess)

        if progress_cb:
            progress_cb("timing", "Computing live race gaps, pit windows & flag timeline...")
        # Build fast timing/lap/gap lookup tables
        self.driver_lap_tables: Dict[str, Dict[str, Any]] = {}
        self.leader_lap_end_sec: Dict[int, float] = {}
        self.lap_start_sec: Dict[int, float] = {1: self.t_start}
        self.avg_lap_sec: float = 90.0
        self._build_timing_tables(sess, all_laps)

        # Track status & localized sector/turn flag lookup
        self.status_times = np.array([0.0], dtype=np.float64)
        self.status_snapshots: List[Dict[str, Any]] = [
            {
                "code": "GREEN",
                "label": "Track Clear",
                "scope": "none",
                "sectors": [],
                "double_sectors": [],
                "turns": [],
                "green_seq": 0,
            }
        ]
        self._build_track_status(sess)
        logger.info(
            "ReplayTimeline ready: %s %s [%s] | %d laps, %d drivers, %d frames (%.2fs)",
            self.year,
            self.event,
            self.session_type,
            self.total_laps,
            len(self.driver_xy),
            self.num_frames,
            time.perf_counter() - t0,
        )

    def _determine_time_bounds(self, sess, all_laps) -> Tuple[float, float]:
        t_start = None
        sst = _safe_attr(sess, "session_start_time")
        if sst is not None and pd.notna(sst):
            t_start = float(sst.total_seconds())

        lap_starts = all_laps["LapStartTime"].dropna() if "LapStartTime" in all_laps.columns else pd.Series(dtype="timedelta64[ns]")
        lap_ends = all_laps["Time"].dropna() if "Time" in all_laps.columns else pd.Series(dtype="timedelta64[ns]")

        if t_start is None and not lap_starts.empty:
            t_start = float(lap_starts.min().total_seconds())

        t_end = float(lap_ends.max().total_seconds()) if not lap_ends.empty else None

        # Fallback to pos_data timestamps if needed
        if t_start is None or t_end is None:
            pos_mins, pos_maxs = [], []
            for df in (_safe_attr(sess, "pos_data") or {}).values():
                if df is not None and not df.empty and "SessionTime" in df.columns:
                    st = df["SessionTime"].dropna()
                    if not st.empty:
                        pos_mins.append(float(st.iloc[0].total_seconds()))
                        pos_maxs.append(float(st.iloc[-1].total_seconds()))
            if t_start is None:
                t_start = min(pos_mins) if pos_mins else 0.0
            if t_end is None:
                t_end = max(pos_maxs) if pos_maxs else (t_start + 300.0)

        if t_end <= t_start + 1.0:
            t_end = t_start + 300.0

        # Cap to 4 hours max to guard against corrupted timestamps
        if t_end - t_start > 14400.0:
            t_end = t_start + 14400.0

        return t_start, t_end

    def _build_driver_positions(self, sess) -> None:
        pos_dict = _safe_attr(sess, "pos_data") or {}

        for drv in self.drivers:
            code = drv.get("code")
            num = drv.get("number")
            if not code or num is None:
                continue

            pos_df = pos_dict.get(str(num))
            if pos_df is None or pos_df.empty:
                continue

            t_raw = pos_df["SessionTime"].dt.total_seconds().to_numpy(dtype=np.float64)
            x_raw = pd.to_numeric(pos_df["X"], errors="coerce").to_numpy(dtype=np.float64)
            y_raw = pd.to_numeric(pos_df["Y"], errors="coerce").to_numpy(dtype=np.float64)

            valid = np.isfinite(t_raw) & np.isfinite(x_raw) & np.isfinite(y_raw)
            if np.count_nonzero(valid) < 2:
                continue

            t_valid = t_raw[valid]
            x_valid = x_raw[valid]
            y_valid = y_raw[valid]

            order = np.argsort(t_valid)
            t_valid = t_valid[order]
            x_valid = x_valid[order]
            y_valid = y_valid[order]

            nx, ny = self.transform.apply(x_valid, y_valid)
            xi = np.interp(self.t_grid, t_valid, nx).astype(np.float32)
            yi = np.interp(self.t_grid, t_valid, ny).astype(np.float32)
            self.driver_xy[code] = (xi, yi)

    def _build_timing_tables(self, sess, all_laps) -> None:
        # Check median lap time for lapped-car threshold
        valid_lt = all_laps["LapTime"].dropna()
        if not valid_lt.empty:
            med = float(valid_lt.dt.total_seconds().median())
            if math.isfinite(med) and med > 20.0:
                self.avg_lap_sec = med

        # Determine DNF status from session results
        dnf_drivers = set()
        results = _safe_attr(sess, "results")
        if results is not None and not results.empty:
            for _, r in results.iterrows():
                code = _clean_str(r.get("Abbreviation"))
                status = _clean_str(r.get("Status"))
                if code and status:
                    s_low = status.lower()
                    is_classified_finish = (
                        "finished" in s_low
                        or status.startswith("+")
                        or "lap" in s_low
                    )
                    if not is_classified_finish:
                        dnf_drivers.add(code)

        # Leader finish & start timestamps per lap
        for lap_num in range(1, self.total_laps + 1):
            lap_rows = all_laps[all_laps["LapNumber"] == lap_num]
            if lap_rows.empty:
                continue

            p1_rows = lap_rows[lap_rows["Position"] == 1] if "Position" in lap_rows.columns else pd.DataFrame()
            chosen = p1_rows.iloc[0] if not p1_rows.empty else None
            if chosen is None:
                valid_end = lap_rows[lap_rows["Time"].notna()]
                if not valid_end.empty:
                    chosen = valid_end.loc[valid_end["Time"].idxmin()]

            if chosen is not None:
                if pd.notna(chosen.get("Time")):
                    self.leader_lap_end_sec[lap_num] = float(chosen["Time"].total_seconds())
                if pd.notna(chosen.get("LapStartTime")):
                    self.lap_start_sec[lap_num] = float(chosen["LapStartTime"].total_seconds())
                elif (lap_num - 1) in self.leader_lap_end_sec:
                    self.lap_start_sec[lap_num] = self.leader_lap_end_sec[lap_num - 1]

        # Build per-driver sorted lap arrays
        for drv in self.drivers:
            code = drv["code"]
            if not code:
                continue

            drv_laps = all_laps[all_laps["Driver"] == code].sort_values("LapNumber")
            end_secs: List[float] = []
            lap_nums: List[int] = []
            positions: List[Optional[int]] = []
            compounds: List[str] = []
            tyre_lives: List[int] = []
            lap_time_secs: List[Optional[float]] = []
            lap_time_strs: List[Optional[str]] = []
            pit_windows: List[Tuple[float, float]] = []

            start_compound = "SOFT"
            if not drv_laps.empty:
                first_comp = _clean_str(drv_laps.iloc[0].get("Compound"))
                if first_comp and first_comp.upper() != "UNKNOWN":
                    start_compound = first_comp.upper()

            last_real_end_sec = self.t_start
            for _, row in drv_laps.iterrows():
                if bool(row.get("FastF1Generated", False)):
                    continue

                lnum = int(float(row["LapNumber"])) if pd.notna(row.get("LapNumber")) else len(lap_nums) + 1
                t_end_td = row.get("Time")
                if pd.notna(t_end_td):
                    t_sec = float(t_end_td.total_seconds())
                    last_real_end_sec = max(last_real_end_sec, t_sec)
                else:
                    continue

                lt_td = row.get("LapTime")
                is_deleted = bool(row.get("Deleted", False)) if pd.notna(row.get("Deleted")) else False
                lt_sec = float(lt_td.total_seconds()) if (pd.notna(lt_td) and not is_deleted) else None
                lt_str = _format_timedelta(lt_td) if pd.notna(lt_td) else None

                comp = _clean_str(row.get("Compound"), start_compound).upper()
                if comp == "UNKNOWN":
                    comp = start_compound
                tlife = int(float(row["TyreLife"])) if pd.notna(row.get("TyreLife")) else 1
                pos_val = int(float(row["Position"])) if pd.notna(row.get("Position")) else None

                end_secs.append(t_sec)
                lap_nums.append(lnum)
                positions.append(pos_val)
                compounds.append(comp)
                tyre_lives.append(tlife)
                lap_time_secs.append(lt_sec)
                lap_time_strs.append(lt_str)

                pit_in = row.get("PitInTime")
                pit_out = row.get("PitOutTime")
                if pd.notna(pit_in):
                    p_in = float(pit_in.total_seconds())
                    p_out = float(pit_out.total_seconds()) if pd.notna(pit_out) else (p_in + 24.0)
                    if p_out < p_in:
                        p_out = p_in + 24.0
                    pit_windows.append((p_in, p_out))
                elif pd.notna(pit_out) and lnum > 1:
                    p_out = float(pit_out.total_seconds())
                    pit_windows.append((max(self.t_start, p_out - 24.0), p_out))

            # Also check pit-out on next lap after pit-in (standard FastF1 convention:
            # PitInTime is recorded on the in-lap, PitOutTime on the following out-lap)
            pit_in_list = drv_laps[drv_laps["PitInTime"].notna()][["LapNumber", "PitInTime"]]
            for _, p_row in pit_in_list.iterrows():
                in_lap_num = int(float(p_row["LapNumber"]))
                p_in_sec = float(p_row["PitInTime"].total_seconds())
                next_lap = drv_laps[drv_laps["LapNumber"] == in_lap_num + 1]
                if not next_lap.empty and pd.notna(next_lap.iloc[0].get("PitOutTime")):
                    p_out_sec = float(next_lap.iloc[0]["PitOutTime"].total_seconds())
                    if p_out_sec > p_in_sec:
                        pit_windows.append((p_in_sec, p_out_sec))

            is_dnf = code in dnf_drivers
            retire_sec = (last_real_end_sec + 8.0) if is_dnf else float("inf")

            self.driver_lap_tables[code] = {
                "end_secs": np.array(end_secs, dtype=np.float64),
                "lap_nums": lap_nums,
                "positions": positions,
                "compounds": compounds,
                "tyre_lives": tyre_lives,
                "lap_time_secs": lap_time_secs,
                "lap_time_strs": lap_time_strs,
                "pit_windows": pit_windows,
                "start_compound": start_compound,
                "grid_position": drv.get("grid_position") or 99,
                "retire_sec": retire_sec,
            }

    @staticmethod
    def _utc_to_session_sec(val: Any, t0_date: Any) -> Optional[float]:
        if val is None or pd.isna(val):
            return None
        if isinstance(val, pd.Timedelta):
            return float(val.total_seconds())
        if t0_date is None or pd.isna(t0_date):
            return None
        try:
            ts = pd.Timestamp(val)
            t0 = pd.Timestamp(t0_date)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("UTC").tz_localize(None)
            if t0.tzinfo is not None:
                t0 = t0.tz_convert("UTC").tz_localize(None)
            return float((ts - t0).total_seconds())
        except Exception:
            return None

    def _build_track_status(self, sess) -> None:
        raw_events: List[Tuple[float, int, str, Dict[str, Any]]] = []
        ts_yellow_starts: List[float] = []

        ts_df = _safe_attr(sess, "track_status")
        if ts_df is not None and not ts_df.empty and "Time" in ts_df.columns and "Status" in ts_df.columns:
            for _, row in ts_df[ts_df["Time"].notna()].iterrows():
                t_sec = float(row["Time"].total_seconds())
                st_code = _clean_str(row.get("Status"), "1")
                raw_events.append((t_sec, 1, "TS", {"status": st_code}))
                if st_code == "2":
                    ts_yellow_starts.append(t_sec)

        t0_date = _safe_attr(sess, "t0_date")
        rcm_df = _safe_attr(sess, "race_control_messages")
        if rcm_df is not None and not rcm_df.empty:
            for _, row in rcm_df.iterrows():
                t_sec = self._utc_to_session_sec(row.get("Time"), t0_date)
                if t_sec is None:
                    continue

                cat = _clean_str(row.get("Category")).upper()
                flag = _clean_str(row.get("Flag")).upper()
                scope = _clean_str(row.get("Scope")).upper()
                msg = _clean_str(row.get("Message")).upper()

                is_flag_related = (
                    cat in ("FLAG", "SAFETYCAR")
                    or flag in ("YELLOW", "DOUBLE YELLOW", "GREEN", "CLEAR", "RED")
                    or "YELLOW" in msg
                    or "TRACK CLEAR" in msg
                    or "CLEAR IN TRACK SECTOR" in msg
                    or "SAFETY CAR" in msg
                    or "VIRTUAL SAFETY CAR" in msg
                    or "RED FLAG" in msg
                )
                if not is_flag_related:
                    continue

                sec_val = row.get("Sector")
                sector: Optional[int] = int(float(sec_val)) if pd.notna(sec_val) else None
                if sector is None:
                    m_sec = re.search(r"TRACK SECTOR\s+(\d+)", msg)
                    if m_sec:
                        sector = int(m_sec.group(1))

                turns: List[int] = []
                for m_turn in re.finditer(r"\bTURNS?\s+(\d+(?:\s*(?:AND|&|/|-|,)\s*\d+)*)", msg):
                    turns.extend(int(x) for x in re.findall(r"\d+", m_turn.group(1)))

                is_yellow = ("YELLOW" in flag) or ("YELLOW" in msg and "CLEAR" not in msg)
                if is_yellow and (sector is not None or turns):
                    # Align slightly delayed RCM sector/turn yellow with matching TrackStatus='2'
                    for y_t in ts_yellow_starts:
                        if -0.5 <= (t_sec - y_t) <= 2.5:
                            t_sec = min(t_sec, y_t)
                            break

                raw_events.append(
                    (
                        t_sec,
                        0,
                        "RCM",
                        {
                            "cat": cat,
                            "flag": flag,
                            "scope": scope,
                            "msg": msg,
                            "sector": sector,
                            "turns": turns,
                        },
                    )
                )

        if not raw_events:
            return

        raw_events.sort(key=lambda item: (item[0], item[1]))

        global_ts = "1"
        track_wide_yellow = False
        active_sectors: Dict[int, str] = {}
        active_turns: Dict[int, str] = {}
        green_seq = 0
        prev_code = "GREEN"

        out_times: List[float] = [0.0]
        out_snaps: List[Dict[str, Any]] = [self.status_snapshots[0]]

        i = 0
        n_ev = len(raw_events)
        while i < n_ev:
            bucket_t = raw_events[i][0]
            # Process simultaneous events within a 60ms window together
            while i < n_ev and (raw_events[i][0] - bucket_t) <= 0.06:
                _, _, ev_kind, payload = raw_events[i]
                i += 1

                if ev_kind == "TS":
                    st = payload["status"]
                    global_ts = st
                    if st == "1":
                        track_wide_yellow = False
                        active_sectors.clear()
                        active_turns.clear()
                    elif st in ("4", "5", "6", "7"):
                        track_wide_yellow = False
                        active_sectors.clear()
                        active_turns.clear()
                    elif st == "2":
                        if not active_sectors and not active_turns:
                            track_wide_yellow = True
                else:
                    flag = payload["flag"]
                    scope = payload["scope"]
                    msg = payload["msg"]
                    sec = payload["sector"]
                    trns = payload["turns"]

                    is_double = ("DOUBLE" in flag) or ("DOUBLE YELLOW" in msg)
                    is_yellow = ("YELLOW" in flag) or ("YELLOW" in msg and "CLEAR" not in msg)
                    is_clear = flag in ("CLEAR", "GREEN") or ("CLEAR" in msg) or ("GREEN FLAG" in msg)

                    if "RED FLAG" in msg or flag == "RED":
                        global_ts = "5"
                        track_wide_yellow = False
                        active_sectors.clear()
                        active_turns.clear()
                    elif "VIRTUAL SAFETY CAR" in msg and ("DEPLOYED" in msg or "ENDING" in msg):
                        global_ts = "7" if "ENDING" in msg else "6"
                        track_wide_yellow = False
                        active_sectors.clear()
                        active_turns.clear()
                    elif "SAFETY CAR DEPLOYED" in msg and "VIRTUAL" not in msg:
                        global_ts = "4"
                        track_wide_yellow = False
                        active_sectors.clear()
                        active_turns.clear()
                    elif is_yellow:
                        y_level = "DOUBLE_YELLOW" if is_double else "YELLOW"
                        if sec is not None:
                            active_sectors[sec] = y_level
                            for t_num in trns:
                                active_turns[t_num] = y_level
                            track_wide_yellow = False
                        elif trns and scope != "TRACK":
                            for t_num in trns:
                                active_turns[t_num] = y_level
                            track_wide_yellow = False
                        elif scope == "TRACK":
                            track_wide_yellow = True
                    elif is_clear:
                        if sec is not None:
                            active_sectors.pop(sec, None)
                            for t_num in trns:
                                active_turns.pop(t_num, None)
                            if not active_sectors and not active_turns and global_ts == "2":
                                global_ts = "1"
                                track_wide_yellow = False
                        elif trns and scope != "TRACK":
                            for t_num in trns:
                                active_turns.pop(t_num, None)
                            if not active_sectors and not active_turns and global_ts == "2":
                                global_ts = "1"
                                track_wide_yellow = False
                        elif scope == "TRACK" or "TRACK CLEAR" in msg or "GREEN LIGHT" in msg:
                            active_sectors.clear()
                            active_turns.clear()
                            track_wide_yellow = False
                            if global_ts == "2":
                                global_ts = "1"

            # Build snapshot at bucket_t
            if global_ts == "5":
                snap = {
                    "code": "RED",
                    "label": "Red Flag",
                    "scope": "full",
                    "sectors": [],
                    "double_sectors": [],
                    "turns": [],
                    "green_seq": green_seq,
                }
            elif global_ts == "4":
                snap = {
                    "code": "SC",
                    "label": "Safety Car",
                    "scope": "full",
                    "sectors": [],
                    "double_sectors": [],
                    "turns": [],
                    "green_seq": green_seq,
                }
            elif global_ts in ("6", "7"):
                snap = {
                    "code": "VSC",
                    "label": "VSC Ending" if global_ts == "7" else "Virtual Safety Car",
                    "scope": "full",
                    "sectors": [],
                    "double_sectors": [],
                    "turns": [],
                    "green_seq": green_seq,
                }
            elif active_sectors or active_turns:
                secs = sorted(active_sectors.keys())
                dbl_secs = sorted(k for k, v in active_sectors.items() if v == "DOUBLE_YELLOW")
                trns_sorted = sorted(active_turns.keys())
                has_double = len(dbl_secs) > 0 or any(v == "DOUBLE_YELLOW" for v in active_turns.values())
                code = "DOUBLE_YELLOW" if has_double else "YELLOW"
                prefix = "Double Yellow" if has_double else "Yellow Flag"
                if secs and trns_sorted:
                    loc = f"S{', S'.join(map(str, secs))} • T{', T'.join(map(str, trns_sorted))}"
                elif secs:
                    loc = f"Sector {', '.join(map(str, secs))}"
                else:
                    loc = f"Turn {', '.join(map(str, trns_sorted))}"
                snap = {
                    "code": code,
                    "label": f"{prefix} ({loc})",
                    "scope": "sector" if secs else "turn",
                    "sectors": secs,
                    "double_sectors": dbl_secs,
                    "turns": trns_sorted,
                    "green_seq": green_seq,
                }
            elif global_ts == "2" or track_wide_yellow:
                snap = {
                    "code": "YELLOW",
                    "label": "Yellow Flag (Full Track)",
                    "scope": "full",
                    "sectors": [],
                    "double_sectors": [],
                    "turns": [],
                    "green_seq": green_seq,
                }
            else:
                if prev_code != "GREEN":
                    green_seq += 1
                snap = {
                    "code": "GREEN",
                    "label": "Track Clear",
                    "scope": "none",
                    "sectors": [],
                    "double_sectors": [],
                    "turns": [],
                    "green_seq": green_seq,
                }

            prev_code = snap["code"]
            out_times.append(bucket_t)
            out_snaps.append(snap)

        self.status_times = np.array(out_times, dtype=np.float64)
        self.status_snapshots = out_snaps

    def get_track_status_at(self, t_sec: float) -> Dict[str, Any]:
        idx = int(np.searchsorted(self.status_times, t_sec, side="right")) - 1
        return self.status_snapshots[max(0, idx)]

    def frame_index_for_lap(self, lap: int) -> int:
        lap = max(1, min(self.total_laps, int(lap)))
        target_t = self.lap_start_sec.get(lap)
        if target_t is None:
            # Interpolate linearly across session if a lap timestamp was missing
            frac = (lap - 1) / max(1, self.total_laps)
            target_t = self.t_start + frac * self.duration_seconds
        idx = int(round((target_t - self.t_start) / self.dt))
        return max(0, min(self.num_frames - 1, idx))

    def get_frame(self, frame_idx: int) -> Dict[str, Any]:
        """Build a complete synchronized snapshot for frame_idx."""
        idx = max(0, min(self.num_frames - 1, int(frame_idx)))
        t_sec = float(self.t_grid[idx])
        elapsed = max(0.0, t_sec - self.t_start)

        entries: List[Dict[str, Any]] = []
        leader_max_completed_lap = 0

        for drv in self.drivers:
            code = drv.get("code")
            if not code or code not in self.driver_xy:
                continue

            xi, yi = self.driver_xy[code]
            x_val = round(float(xi[idx]), 1)
            y_val = round(float(yi[idx]), 1)

            tbl = self.driver_lap_tables.get(code)
            end_secs = tbl["end_secs"]
            # Count how many laps this driver has completed by t_sec
            k = int(np.searchsorted(end_secs, t_sec, side="right"))

            is_out = t_sec > tbl["retire_sec"]
            in_pit = (not is_out) and any(p0 <= t_sec <= p1 for p0, p1 in tbl["pit_windows"])

            if k == 0:
                completed_lap = 0
                current_lap = 1
                last_end_t = self.t_start
                compound = tbl["start_compound"]
                tyre_life = 1
                last_lap_str = None
                official_pos = tbl["grid_position"]
            else:
                completed_lap = tbl["lap_nums"][k - 1]
                current_lap = min(self.total_laps, completed_lap + 1)
                last_end_t = float(end_secs[k - 1])
                # Current active lap's compound is index k if available, else k-1
                active_idx = k if k < len(tbl["compounds"]) else (k - 1)
                compound = tbl["compounds"][active_idx]
                tyre_life = tbl["tyre_lives"][active_idx]
                last_lap_str = tbl["lap_time_strs"][k - 1]
                official_pos = tbl["positions"][k - 1] or tbl["grid_position"]

            if not is_out and completed_lap > leader_max_completed_lap:
                leader_max_completed_lap = completed_lap

            # Best lap so far for Qualifying / Practice sessions
            best_lap_sec = None
            if not self.is_race_like and k > 0:
                valid_times = [t for t in tbl["lap_time_secs"][:k] if t is not None]
                if valid_times:
                    best_lap_sec = min(valid_times)

            entries.append({
                "driver": code,
                "full_name": drv.get("full_name", code),
                "team": drv.get("team", ""),
                "color": drv.get("color", "#E10600"),
                "number": drv.get("number"),
                "headshot_url": drv.get("headshot_url", ""),
                "x": x_val,
                "y": y_val,
                "lap": current_lap,
                "completed_laps": completed_lap,
                "last_end_t": last_end_t,
                "grid_position": tbl["grid_position"],
                "official_pos": official_pos,
                "compound": compound,
                "tyre_life": tyre_life,
                "last_lap": last_lap_str,
                "best_lap_sec": best_lap_sec,
                "status": "OUT" if is_out else ("PIT" if in_pit else "ON_TRACK"),
            })

        # Rank drivers & compute accurate gaps
        if self.is_race_like:
            entries.sort(
                key=lambda e: (
                    1 if e["status"] == "OUT" else 0,
                    -e["completed_laps"],
                    e["last_end_t"] if e["completed_laps"] > 0 else e["grid_position"],
                    e["grid_position"],
                )
            )

            leader = entries[0] if entries else None
            for rank_idx, e in enumerate(entries):
                e["position"] = rank_idx + 1
                if e["status"] == "OUT":
                    e["gap"] = "OUT"
                elif rank_idx == 0:
                    e["gap"] = "PIT" if e["status"] == "PIT" else "Leader"
                elif e["completed_laps"] == 0:
                    e["gap"] = "PIT" if e["status"] == "PIT" else "Lap 1"
                else:
                    comp_lap = e["completed_laps"]
                    ref_leader_t = self.leader_lap_end_sec.get(comp_lap)
                    if ref_leader_t is not None:
                        delta = max(0.0, e["last_end_t"] - ref_leader_t)
                        laps_behind = int(delta // self.avg_lap_sec) if delta > self.avg_lap_sec * 1.15 else 0
                        if laps_behind >= 1:
                            gap_txt = f"+{laps_behind} Lap{'s' if laps_behind > 1 else ''}"
                        else:
                            gap_txt = f"+{delta:.3f}s"
                    else:
                        laps_diff = max(1, leader["completed_laps"] - comp_lap)
                        gap_txt = f"+{laps_diff} Lap{'s' if laps_diff > 1 else ''}"

                    e["gap"] = f"PIT ({gap_txt})" if e["status"] == "PIT" else gap_txt
        else:
            # Qualifying / Practice: sort by best timed lap so far
            entries.sort(
                key=lambda e: (
                    0 if e["best_lap_sec"] is not None else 1,
                    e["best_lap_sec"] if e["best_lap_sec"] is not None else 999999.0,
                    e["grid_position"],
                )
            )
            best_ref = entries[0]["best_lap_sec"] if (entries and entries[0]["best_lap_sec"] is not None) else None
            for rank_idx, e in enumerate(entries):
                e["position"] = rank_idx + 1
                if e["best_lap_sec"] is None:
                    e["gap"] = "PIT" if e["status"] == "PIT" else "No Time"
                elif rank_idx == 0:
                    mins = int(e["best_lap_sec"] // 60)
                    secs = e["best_lap_sec"] % 60
                    e["gap"] = f"{mins}:{secs:06.3f}"
                else:
                    diff = max(0.0, e["best_lap_sec"] - best_ref)
                    e["gap"] = f"+{diff:.3f}s"

        # Clean internal sort helper keys before sending over the wire
        public_positions = []
        for e in entries:
            public_positions.append({
                "driver": e["driver"],
                "full_name": e["full_name"],
                "team": e["team"],
                "color": e["color"],
                "number": e["number"],
                "headshot_url": e["headshot_url"],
                "x": e["x"],
                "y": e["y"],
                "position": e["position"],
                "lap": e["lap"],
                "compound": e["compound"],
                "tyre_life": e["tyre_life"],
                "last_lap": e["last_lap"],
                "gap": e["gap"],
                "status": e["status"],
            })

        race_lap = min(self.total_laps, leader_max_completed_lap + 1) if self.is_race_like else (
            max((p["lap"] for p in public_positions), default=1)
        )

        # Format elapsed session clock HH:MM:SS
        hrs = int(elapsed // 3600)
        mins = int((elapsed % 3600) // 60)
        secs = int(elapsed % 60)
        clock_str = f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"

        return {
            "frame_index": idx,
            "total_frames": self.num_frames,
            "session_time": round(t_sec, 2),
            "elapsed_seconds": round(elapsed, 1),
            "clock": clock_str,
            "lap": race_lap,
            "total_laps": self.total_laps,
            "track_status": self.get_track_status_at(t_sec),
            "positions": public_positions,
        }


def get_replay_timeline(
    year: int,
    event: str,
    session_type: str = "R",
    progress_cb: Optional[Callable[[str, str], None]] = None,
):
    """Get or build a cached ReplayTimeline (falling back transparently to OpenF1 on Cloud Run)."""
    cache_key = (int(year), str(event).strip(), str(session_type).strip().upper())

    with _cache_lock:
        if cache_key in _timeline_cache:
            _timeline_cache.move_to_end(cache_key)
            return _timeline_cache[cache_key]

    timeline: Any = None
    try:
        if progress_cb:
            progress_cb("session", f"Loading session & telemetry for {year} {event} ({session_type})...")
        sess = FastF1Service.get_session(int(year), event, session_type, with_telemetry=True, with_messages=True)
        timeline = ReplayTimeline(sess, int(year), event, session_type, progress_cb=progress_cb)
    except Exception as fastf1_exc:
        logger.info(
            "Using OpenF1 replay engine for %s %s [%s] (reason: %s)",
            year,
            event,
            session_type,
            fastf1_exc,
        )
        timeline = openf1_service.get_openf1_replay_timeline(
            int(year), event, session_type, progress_cb=progress_cb
        )

    with _cache_lock:
        _timeline_cache[cache_key] = timeline
        _timeline_cache.move_to_end(cache_key)
        while len(_timeline_cache) > _MAX_CACHE_ITEMS:
            _timeline_cache.popitem(last=False)
        _track_shape_cache[cache_key] = timeline.track_shape
        _track_shape_cache.move_to_end(cache_key)
        while len(_track_shape_cache) > _MAX_CACHE_ITEMS * 2:
            _track_shape_cache.popitem(last=False)

    return timeline


# ---------------------------------------------------------------------------
# Public API Service Functions
# ---------------------------------------------------------------------------

def get_track_shape(year: int, event: str, session_type: str = "R") -> Dict[str, Any]:
    """
    Extract the circuit shape from the fastest lap's position data.

    Returns a dict with:
      - track / track_points: list of {x, y} coordinates (normalized & rotated)
      - path: closed SVG path string ("M ... L ... Z")
      - corners: list of corner positions with number and letter
      - rotation: 0.0 (rotation is pre-applied to coordinates)
      - circuit_name: name of the circuit
    """
    cache_key = (int(year), str(event).strip(), str(session_type).strip().upper())
    with _cache_lock:
        if cache_key in _track_shape_cache:
            _track_shape_cache.move_to_end(cache_key)
            return _track_shape_cache[cache_key]

    try:
        sess = FastF1Service.get_session(int(year), event, session_type, with_telemetry=True)
        track_dict, _ = _extract_track_and_transform(sess, event)
        sanitized = sanitize_for_json(track_dict)
    except Exception:
        tl = openf1_service.get_openf1_replay_timeline(int(year), event, session_type)
        sanitized = sanitize_for_json(tl.track_shape)

    with _cache_lock:
        _track_shape_cache[cache_key] = sanitized
        _track_shape_cache.move_to_end(cache_key)
        while len(_track_shape_cache) > _MAX_CACHE_ITEMS * 2:
            _track_shape_cache.popitem(last=False)

    return sanitized


def get_initial_replay_positions(year: int, event: str, session_type: str = "R") -> List[Dict[str, Any]]:
    """Return initial starting grid / session-start positions array for the UI."""
    timeline = get_replay_timeline(year, event, session_type)
    frame0 = timeline.get_frame(0)
    return sanitize_for_json(frame0["positions"])


def get_track_positions_for_replay(year: int, event: str, session_type: str = "R") -> List[Dict[str, Any]]:
    """
    Return initial driver positions on track (array of {driver, x, y, position, color, gap, compound, ...}).
    Uses cached ReplayTimeline so /track + /positions + WS /stream share a single computation.
    """
    return get_initial_replay_positions(year, event, session_type)


def get_race_replay_data(year: int, event: str, session_type: str = "R") -> Dict[str, Any]:
    """
    Compute the full per-lap race replay dataset: all laps, all drivers,
    positions, timing, tires, pit events, and race control messages.
    """
    cache_key = (int(year), str(event).strip(), str(session_type).strip().upper())
    with _cache_lock:
        if cache_key in _replay_data_cache:
            _replay_data_cache.move_to_end(cache_key)
            return _replay_data_cache[cache_key]

    try:
        sess = FastF1Service.get_session(int(year), event, session_type, with_messages=True)
        all_laps = sess.laps
        if all_laps is None or all_laps.empty:
            raise ValueError(f"No lap data available for {year} {event} {session_type}")
    except Exception:
        payload = sanitize_for_json(
            openf1_service.get_openf1_race_replay_data(int(year), event, session_type)
        )
        with _cache_lock:
            _replay_data_cache[cache_key] = payload
            _replay_data_cache.move_to_end(cache_key)
            while len(_replay_data_cache) > _MAX_CACHE_ITEMS:
                _replay_data_cache.popitem(last=False)
        return payload

    total_laps = int(float(all_laps["LapNumber"].dropna().max()))
    drivers = get_driver_info(sess)

    laps_data: Dict[int, Dict[str, Any]] = {}
    lap_end_times: Dict[int, Dict[str, float]] = {}

    for lap_num in range(1, total_laps + 1):
        lap_records = all_laps[all_laps["LapNumber"] == lap_num]
        drivers_lap_data: Dict[str, Any] = {}
        lap_end_times[lap_num] = {}

        for _, row in lap_records.iterrows():
            drv = _clean_str(row.get("Driver"))
            if not drv:
                continue

            lap_time = None
            lap_time_seconds = None
            if pd.notna(row.get("LapTime")):
                lap_time_seconds = round(float(row["LapTime"].total_seconds()), 3)
                lap_time = _format_timedelta(row["LapTime"])

            if pd.notna(row.get("Time")):
                lap_end_times[lap_num][drv] = float(row["Time"].total_seconds())

            drivers_lap_data[drv] = {
                "position": int(float(row["Position"])) if pd.notna(row.get("Position")) else None,
                "lap_time": lap_time,
                "lap_time_seconds": lap_time_seconds,
                "compound": _clean_str(row.get("Compound")) or None,
                "tyre_life": int(float(row["TyreLife"])) if pd.notna(row.get("TyreLife")) else None,
                "stint": int(float(row["Stint"])) if pd.notna(row.get("Stint")) else None,
                "pitted": bool(pd.notna(row.get("PitInTime"))),
                "sector_1": round(float(row["Sector1Time"].total_seconds()), 3) if pd.notna(row.get("Sector1Time")) else None,
                "sector_2": round(float(row["Sector2Time"].total_seconds()), 3) if pd.notna(row.get("Sector2Time")) else None,
                "sector_3": round(float(row["Sector3Time"].total_seconds()), 3) if pd.notna(row.get("Sector3Time")) else None,
            }

        laps_data[lap_num] = drivers_lap_data

    # Compute accurate gaps using session completion Time (avoids missing Lap 1 LapTime drift)
    laps_data = _compute_gaps(laps_data, lap_end_times, total_laps)
    events = _extract_race_events(sess)

    payload = sanitize_for_json({
        "total_laps": total_laps,
        "drivers": drivers,
        "laps": laps_data,
        "events": events,
    })

    with _cache_lock:
        _replay_data_cache[cache_key] = payload
        _replay_data_cache.move_to_end(cache_key)
        while len(_replay_data_cache) > _MAX_CACHE_ITEMS:
            _replay_data_cache.popitem(last=False)

    return payload


# ---------------------------------------------------------------------------
# Driver info and sessions
# ---------------------------------------------------------------------------

def get_driver_info(session) -> List[Dict[str, Any]]:
    """
    Extract driver info including validated hex team colors for visualization.
    Falls back to session.laps if session.results is empty (e.g. practice sessions).
    """
    drivers: List[Dict[str, Any]] = []
    seen_codes = set()

    results = _safe_attr(session, "results")
    if results is not None and not results.empty:
        for idx, (_, row) in enumerate(results.iterrows()):
            code = _clean_str(row.get("Abbreviation"))
            num_raw = _clean_str(row.get("DriverNumber"))
            num = int(float(num_raw)) if num_raw and num_raw.replace(".", "", 1).isdigit() else None
            if not code and num is not None:
                code = str(num)
            if not code or code in seen_codes:
                continue

            team = _clean_str(row.get("TeamName"), "Unknown")
            full_name = _clean_str(row.get("FullName"), code)
            color = _clean_color(row.get("TeamColor"), team)

            grid_raw = row.get("GridPosition")
            grid_pos = int(float(grid_raw)) if pd.notna(grid_raw) and float(grid_raw) > 0 else (idx + 1)

            headshot = _clean_str(row.get("HeadshotUrl"))
            if headshot and ".transform/1col/" in headshot:
                headshot = headshot.replace(".transform/1col/", ".transform/2col/")

            seen_codes.add(code)
            drivers.append({
                "code": code,
                "full_name": full_name,
                "team": team,
                "number": num,
                "color": color,
                "grid_position": grid_pos,
                "headshot_url": headshot,
                "country_code": _clean_str(row.get("CountryCode")),
            })

    # Fallback / supplement from session.laps if results missed any drivers
    laps = _safe_attr(session, "laps")
    if laps is not None and not laps.empty and "Driver" in laps.columns:
        cols = [c for c in ("Driver", "DriverNumber", "Team") if c in laps.columns]
        unique_laps = laps[cols].drop_duplicates(subset=["Driver"])
        for idx, (_, row) in enumerate(unique_laps.iterrows()):
            code = _clean_str(row.get("Driver"))
            if not code or code in seen_codes:
                continue
            num_raw = _clean_str(row.get("DriverNumber"))
            num = int(float(num_raw)) if num_raw and num_raw.replace(".", "", 1).isdigit() else None
            team = _clean_str(row.get("Team"), "Unknown")
            seen_codes.add(code)
            drivers.append({
                "code": code,
                "full_name": code,
                "team": team,
                "number": num,
                "color": _clean_color(None, team),
                "grid_position": len(drivers) + 1,
            })

    return drivers


def get_available_sessions(year: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Returns a list of available race weekend sessions (excluding pre-season testing).
    """
    years = [int(year)] if year else [2023, 2024, 2025, 2026]
    sessions = []

    for y in years:
        try:
            schedule = FastF1Service.get_schedule(y)
            for _, event in schedule.iterrows():
                round_num = int(float(event["RoundNumber"])) if pd.notna(event.get("RoundNumber")) else 0
                fmt = _clean_str(event.get("EventFormat")).lower()
                if round_num <= 0 or "testing" in fmt:
                    continue

                if "sprint" in fmt:
                    session_types = ["R", "Q", "S", "SQ", "FP1"]
                else:
                    session_types = ["R", "Q", "FP1", "FP2", "FP3"]

                if pd.notna(event.get("EventDate")):
                    sessions.append({
                        "year": y,
                        "round": round_num,
                        "event_name": _clean_str(event.get("OfficialEventName")) or _clean_str(event.get("EventName")),
                        "country": _clean_str(event.get("Country")),
                        "location": _clean_str(event.get("Location")),
                        "date": str(event.get("EventDate", "")),
                        "format": fmt,
                        "session_types": session_types,
                    })
        except Exception:
            continue

    return sessions


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _rotate_points(x: np.ndarray, y: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate X/Y coordinates by the given angle (in degrees)."""
    angle_rad = math.radians(float(angle_deg))
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    x_rot = x * cos_a - y * sin_a
    y_rot = x * sin_a + y * cos_a

    return x_rot, y_rot


def _format_timedelta(td) -> Optional[str]:
    """Format a pandas Timedelta into M:SS.mmm string."""
    if td is None or pd.isna(td):
        return None
    total_seconds = float(td.total_seconds())
    if not math.isfinite(total_seconds) or total_seconds < 0:
        return None
    minutes = int(total_seconds // 60)
    seconds = total_seconds % 60
    return f"{minutes}:{seconds:06.3f}"


def _compute_gaps(
    laps_data: Dict[int, Dict[str, Any]],
    lap_end_times: Dict[int, Dict[str, float]],
    total_laps: int,
) -> Dict[int, Dict[str, Any]]:
    """
    Compute cumulative time gaps to the leader for each lap using session completion
    timestamps (`Time`), falling back to cumulative lap times only when needed.
    """
    cumulative_times: Dict[str, float] = {}

    for lap_num in range(1, total_laps + 1):
        if lap_num not in laps_data:
            continue

        lap_drivers = laps_data[lap_num]
        end_times = lap_end_times.get(lap_num, {})

        for drv, data in lap_drivers.items():
            if data.get("lap_time_seconds") is not None:
                cumulative_times[drv] = cumulative_times.get(drv, 0.0) + data["lap_time_seconds"]

        leader = None
        for drv, data in lap_drivers.items():
            if data.get("position") == 1:
                leader = drv
                break

        if leader is None and end_times:
            leader = min(end_times, key=end_times.get)
        elif leader is None and cumulative_times:
            leader = min(
                (d for d in lap_drivers if d in cumulative_times),
                key=lambda d: cumulative_times[d],
                default=None,
            )

        leader_end_t = end_times.get(leader) if leader else None
        leader_cum_t = cumulative_times.get(leader) if leader else None

        for drv, data in lap_drivers.items():
            if drv == leader:
                data["gap_to_leader"] = 0.0
            elif leader_end_t is not None and drv in end_times:
                data["gap_to_leader"] = round(max(0.0, end_times[drv] - leader_end_t), 3)
            elif leader_cum_t is not None and drv in cumulative_times:
                data["gap_to_leader"] = round(max(0.0, cumulative_times[drv] - leader_cum_t), 3)
            else:
                data["gap_to_leader"] = None

    return laps_data


def _extract_race_events(session) -> List[Dict[str, Any]]:
    """Extract race control events (SC, VSC, flags, penalties) from session messages."""
    events: List[Dict[str, Any]] = []

    try:
        messages = _safe_attr(session, "race_control_messages")
        if messages is None or messages.empty:
            return events

        for _, row in messages.iterrows():
            category = _clean_str(row.get("Category"))
            msg_text = _clean_str(row.get("Message"))
            msg_upper = msg_text.upper()

            if (
                category in ("SafetyCar", "Flag", "Drs")
                or "SAFETY CAR" in msg_upper
                or "VIRTUAL SAFETY" in msg_upper
                or "RED FLAG" in msg_upper
                or "PENALTY" in msg_upper
            ):
                time_val = row.get("Time")
                time_str = ""
                if pd.notna(time_val):
                    raw_t = str(time_val)
                    # Extract clean HH:MM:SS if timestamp/timedelta
                    if " " in raw_t:
                        time_str = raw_t.split(" ")[-1].split(".")[0].split("+")[0]
                    else:
                        time_str = raw_t.split(".")[0]

                events.append({
                    "time": time_str,
                    "lap": int(float(row["Lap"])) if pd.notna(row.get("Lap")) else None,
                    "category": category,
                    "message": msg_text,
                    "flag": _clean_str(row.get("Flag")) or None,
                })
    except Exception:
        pass

    return events
