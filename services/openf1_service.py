"""
Cloud-Native OpenF1 Data & Live Replay Fallback Engine (`https://api.openf1.org/v1`).

Why this module exists:
Formula 1's raw live-timing CDN (`livetiming.formula1.com`) blocks cloud datacenter IP ranges
(GCP Cloud Run, AWS, Azure) with HTTP 403 when sessions are not pre-cached on disk.
OpenF1 provides free, cloud-friendly public REST access to historical & recent F1 sessions
(2023-2026+), including GPS track coordinates, high-frequency car telemetry, sector splits,
tyre stints, pit stops, weather, official classifications, and FIA race control dispatches.

Whenever FastF1 cannot load session streams on Cloud Run (or Ergast has not yet indexed a
recent session such as yesterday's Qualifying), routers and Velocity AI workers transparently
fall back to `OpenF1Service`.
"""

import collections
import concurrent.futures
import logging
import math
import re
import threading
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

from services.fastf1_service import FastF1Service

logger = logging.getLogger("f1.openf1")

OPENF1_BASE_URL = "https://api.openf1.org/v1"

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
    "audi": "#52E252",
    "alfa romeo": "#C92D4B",
    "cadillac": "#3B82F6",
    "haas": "#B6BABD",
}

SESSION_CODE_TO_NAMES: Dict[str, Tuple[str, ...]] = {
    "R": ("race",),
    "RACE": ("race",),
    "Q": ("qualifying",),
    "QUALIFYING": ("qualifying",),
    "S": ("sprint",),
    "SPRINT": ("sprint",),
    "SQ": ("sprint qualifying", "sprint shootout"),
    "SS": ("sprint shootout", "sprint qualifying"),
    "SPRINT QUALIFYING": ("sprint qualifying", "sprint shootout"),
    "SPRINT SHOOTOUT": ("sprint shootout", "sprint qualifying"),
    "FP1": ("practice 1",),
    "FP2": ("practice 2",),
    "FP3": ("practice 3",),
}

# Common circuit / nickname aliases -> canonical location/country keywords
VENUE_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("abu dabhi", ("abu dhabi", "yas marina", "united arab emirates")),
    ("abu dhabi", ("abu dhabi", "yas marina", "united arab emirates")),
    ("yas marina", ("abu dhabi", "yas marina")),
    ("bahrain", ("bahrain", "sakhir")),
    ("sakhir", ("bahrain", "sakhir")),
    ("saudi", ("saudi arabia", "jeddah")),
    ("jeddah", ("saudi arabia", "jeddah")),
    ("australian", ("australia", "melbourne")),
    ("australia", ("australia", "melbourne")),
    ("melbourne", ("australia", "melbourne")),
    ("japanese", ("japan", "suzuka")),
    ("japan", ("japan", "suzuka")),
    ("suzuka", ("japan", "suzuka")),
    ("chinese", ("china", "shanghai")),
    ("china", ("china", "shanghai")),
    ("shanghai", ("china", "shanghai")),
    ("miami", ("miami",)),
    ("emilia", ("imola", "emilia")),
    ("imola", ("imola",)),
    ("monaco", ("monaco", "monte carlo")),
    ("canadian", ("canada", "montreal")),
    ("canada", ("canada", "montreal")),
    ("montreal", ("canada", "montreal")),
    ("spanish", ("spain", "barcelona", "catalunya")),
    ("spain", ("spain", "barcelona", "catalunya")),
    ("barcelona", ("spain", "barcelona")),
    ("austrian", ("austria", "spielberg")),
    ("austria", ("austria", "spielberg")),
    ("spielberg", ("austria", "spielberg")),
    ("british", ("great britain", "united kingdom", "silverstone")),
    ("silverstone", ("great britain", "silverstone")),
    ("hungarian", ("hungary", "budapest", "hungaroring")),
    ("hungary", ("hungary", "budapest")),
    ("belgian", ("belgium", "spa")),
    ("spa", ("belgium", "spa")),
    ("dutch", ("netherlands", "zandvoort")),
    ("netherlands", ("netherlands", "zandvoort")),
    ("zandvoort", ("netherlands", "zandvoort")),
    ("italian", ("monza", "italy")),
    ("monza", ("monza",)),
    ("azerbaijan", ("azerbaijan", "baku")),
    ("baku", ("azerbaijan", "baku")),
    ("singapore", ("singapore", "marina bay")),
    ("united states", ("austin",)),
    ("austin", ("austin",)),
    ("cota", ("austin",)),
    ("mexico", ("mexico", "mexico city")),
    ("mexican", ("mexico", "mexico city")),
    ("sao paulo", ("brazil", "sao paulo", "interlagos")),
    ("brazil", ("brazil", "sao paulo", "interlagos")),
    ("interlagos", ("brazil", "sao paulo", "interlagos")),
    ("las vegas", ("las vegas",)),
    ("vegas", ("las vegas",)),
    ("qatar", ("qatar", "lusail")),
    ("lusail", ("qatar", "lusail")),
    ("madrid", ("madrid",)),
)

_STOPWORDS = {
    "formula",
    "grand",
    "prix",
    "gp",
    "f1",
    "the",
    "de",
    "del",
    "della",
    "dell",
    "von",
    "gran",
    "premio",
    "grande",
    "grosser",
    "preis",
    "rolex",
    "aramco",
    "qatar",  # Care: only strip sponsor 'qatar airways' when another country matches! Handled below.
}


def _fold_text(text: str) -> str:
    norm = unicodedata.normalize("NFKD", str(text or ""))
    ascii_str = "".join(ch for ch in norm if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", ascii_str.lower()).strip()


def _clean_team_color(raw_hex: Any, team_name: str = "") -> str:
    s = str(raw_hex or "").strip().lstrip("#")
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return f"#{s.upper()}"
    t_low = str(team_name or "").lower()
    for key, col in TEAM_COLOR_FALLBACKS.items():
        if key in t_low:
            return col
    return "#E10600"


def _parse_iso_ts(val: Any) -> Optional[float]:
    if not val:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _ts_to_iso(ts: float) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _format_lap_seconds(sec: Optional[float]) -> Optional[str]:
    if sec is None or not math.isfinite(sec) or sec <= 0:
        return None
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins}:{rem:06.3f}" if mins > 0 else f"{rem:.3f}"


def _format_clock_seconds(elapsed: float) -> str:
    total = max(0, int(elapsed))
    hrs = total // 3600
    mins = (total % 3600) // 60
    secs = total % 60
    return f"{hrs:02d}:{mins:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"


def _openf1_get(endpoint: str, params: Optional[Dict[str, Any]] = None, query_suffix: str = "") -> List[Dict[str, Any]]:
    """Perform a resilient HTTP GET against OpenF1 with retry on transient 429/5xx."""
    url = f"{OPENF1_BASE_URL}/{endpoint.lstrip('/')}"
    if params:
        from urllib.parse import urlencode

        qs = urlencode(params)
        url = f"{url}?{qs}"
    if query_suffix:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}{query_suffix}"

    last_exc: Optional[Exception] = None
    for attempt in range(1, 5):
        _pace_openf1_request()
        try:
            resp = requests.get(
                url,
                headers={"Accept": "application/json", "User-Agent": "VelocityF1Hub/2.3"},
                timeout=18,
            )
            if resp.status_code == 404:
                return []
            if resp.status_code == 429 and attempt < 4:
                retry_hdr = resp.headers.get("Retry-After", "")
                wait_s = float(retry_hdr) if retry_hdr.replace(".", "", 1).isdigit() else (1.1 * attempt)
                _backoff_openf1_rate_window(wait_s)
                time.sleep(wait_s)
                continue
            if resp.status_code in (500, 502, 503, 504) and attempt < 4:
                time.sleep(0.6 * attempt)
                continue
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []
        except Exception as exc:
            last_exc = exc
            if attempt < 4:
                time.sleep(0.5 * attempt)

    logger.warning("OpenF1 GET failed for %s: %s", endpoint, last_exc)
    return []


# ---------------------------------------------------------------------------
# Bounded Thread-Safe Caches
# ---------------------------------------------------------------------------

_cache_lock = threading.Lock()
_sessions_by_year_cache: Dict[int, Tuple[float, List[Dict[str, Any]]]] = {}
_bundle_locks: Dict[int, threading.Lock] = {}
_bundle_cache: "collections.OrderedDict[int, Tuple[float, Dict[str, Any]]]" = collections.OrderedDict()
_replay_cache: "collections.OrderedDict[int, Any]" = collections.OrderedDict()

_MAX_BUNDLES = 12
_MAX_REPLAYS = 3
_BUNDLE_TTL_SEC = 1800.0
_RECENT_BUNDLE_TTL_SEC = 180.0
_circuit_track_cache: "collections.OrderedDict[str, Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]]" = (
    collections.OrderedDict()
)
_team_radio_cache: "collections.OrderedDict[int, Tuple[float, List[Dict[str, Any]]]]" = (
    collections.OrderedDict()
)

# Token-spacer to stay safely under OpenF1 free-tier burst limit (~3 req/sec)
_rate_lock = threading.Lock()
_next_allowed_req_ts: float = 0.0
_MIN_REQ_INTERVAL_SEC = 0.36


def _pace_openf1_request() -> None:
    """Reserve a paced request slot without holding `_rate_lock` while sleeping."""
    global _next_allowed_req_ts
    with _rate_lock:
        now = time.monotonic()
        wait_sec = max(0.0, _next_allowed_req_ts - now)
        _next_allowed_req_ts = max(now, _next_allowed_req_ts) + _MIN_REQ_INTERVAL_SEC
    if wait_sec > 0:
        time.sleep(wait_sec)


def _backoff_openf1_rate_window(delay_sec: float) -> None:
    global _next_allowed_req_ts
    with _rate_lock:
        _next_allowed_req_ts = max(_next_allowed_req_ts, time.monotonic() + delay_sec)


def _get_year_sessions(year: int) -> List[Dict[str, Any]]:
    now = time.monotonic()
    with _cache_lock:
        cached = _sessions_by_year_cache.get(year)
        if cached and now < cached[0]:
            return cached[1]

    rows = _openf1_get("sessions", {"year": int(year)})
    with _cache_lock:
        _sessions_by_year_cache[year] = (now + 900.0, rows)
    return rows


def resolve_openf1_session(year: int, event: str, session_code: str = "R") -> Dict[str, Any]:
    """
    Resolve `(year, event, session_code)` to the exact OpenF1 session metadata dict.
    Handles official sponsor titles (e.g. 'FORMULA 1 QATAR AIRWAYS AUSTRALIAN GRAND PRIX 2026'
    without confusing sponsor 'Qatar Airways' with the Qatar GP!), city/circuit names,
    accents ('São Paulo'), and typos ('abu dabhi').
    """
    year = int(year)
    sessions = _get_year_sessions(year)
    if not sessions:
        raise ValueError(f"No OpenF1 sessions published yet for the {year} season.")

    norm_code = str(session_code or "R").strip().upper()
    target_names = SESSION_CODE_TO_NAMES.get(norm_code, (norm_code.lower(),))

    # Filter to candidate sessions matching the requested session type (Race, Qualifying, etc.)
    typed_sessions = [
        s
        for s in sessions
        if str(s.get("session_name") or "").strip().lower() in target_names
    ]
    if not typed_sessions:
        raise ValueError(f"Session type '{session_code}' is not available for {year} {event}.")

    # Strip misleading airline/title sponsor phrases before keyword scoring
    cleaned_event = re.sub(r"\bqatar\s+airways\b", "", str(event or ""), flags=re.IGNORECASE)
    cleaned_event = re.sub(r"\b20\d{2}\b", "", cleaned_event)
    folded_query = _fold_text(cleaned_event)

    # 1. Try exact schedule cross-match via FastF1's schedule (Location + Country + Date)
    sched_location = ""
    sched_country = ""
    sched_date_ts: Optional[float] = None
    try:
        sched_df = FastF1Service.get_schedule(year)
        if sched_df is not None and not sched_df.empty:
            raw_event_fold = _fold_text(event)
            for _, srow in sched_df.iterrows():
                off_fold = _fold_text(srow.get("OfficialEventName", ""))
                ev_fold = _fold_text(srow.get("EventName", ""))
                loc_fold = _fold_text(srow.get("Location", ""))
                cnt_fold = _fold_text(srow.get("Country", ""))
                if raw_event_fold and (
                    raw_event_fold == off_fold
                    or raw_event_fold == ev_fold
                    or raw_event_fold == loc_fold
                    or (len(raw_event_fold) >= 4 and (raw_event_fold in off_fold or off_fold in raw_event_fold))
                ):
                    sched_location = loc_fold
                    sched_country = cnt_fold
                    ed = srow.get("EventDate")
                    if pd.notna(ed) and hasattr(ed, "timestamp"):
                        sched_date_ts = float(ed.timestamp())
                    break
    except Exception:
        pass

    # Expand query keywords using venue alias table
    expanded_terms: Set[str] = set()
    if sched_location:
        expanded_terms.add(sched_location)
    if sched_country:
        expanded_terms.add(sched_country)

    for alias_needle, targets in VENUE_ALIASES:
        if alias_needle in folded_query or (sched_location and alias_needle in sched_location):
            expanded_terms.update(targets)

    query_tokens = {
        tok
        for tok in folded_query.split()
        if len(tok) >= 3 and tok not in ("formula", "grand", "prix", "rolex", "aramco", "lenovo", "aws", "msc", "cruises", "gulf", "air", "heineken", "pirelli", "etihad", "airways", "crypto", "com", "louis", "vuitton", "tag", "heuer", "singapore", "airlines")
    }
    # Re-add 'singapore' if Singapore itself was in query without just 'singapore airlines'
    if "singapore" in folded_query:
        query_tokens.add("singapore")
        expanded_terms.add("singapore")

    best_session = None
    best_score = -1.0

    for cand in typed_sessions:
        c_loc = _fold_text(cand.get("location", ""))
        c_cnt = _fold_text(cand.get("country_name", ""))
        c_cir = _fold_text(cand.get("circuit_short_name", ""))
        haystack = f"{c_loc} {c_cnt} {c_cir}"
        hay_tokens = set(haystack.split())

        score = 0.0
        if sched_location and sched_location in haystack:
            score += 50.0
        if sched_country and sched_country in haystack:
            score += 30.0

        for term in expanded_terms:
            if term and term in haystack:
                score += 35.0

        for tok in query_tokens:
            if tok in hay_tokens:
                score += 15.0
            elif tok in haystack:
                score += 8.0

        # Date proximity bonus from FastF1 schedule (disambiguates Imola vs Monza, Miami vs Austin vs Vegas)
        cand_ts = _parse_iso_ts(cand.get("date_start"))
        if sched_date_ts is not None and cand_ts is not None:
            days_diff = abs(cand_ts - sched_date_ts) / 86400.0
            if days_diff <= 4.0:
                score += 60.0 - days_diff * 5.0

        if score > best_score:
            best_score = score
            best_session = cand

    if best_session is None or best_score <= 0:
        raise ValueError(f"Could not find {year} '{event}' ({session_code}) in OpenF1.")

    # Guard against future sessions that have not started yet
    start_ts = _parse_iso_ts(best_session.get("date_start"))
    now_ts = datetime.now(timezone.utc).timestamp()
    if start_ts is not None and start_ts > now_ts + 300:
        raise ValueError(
            f"{year} {best_session.get('country_name', event)} ({best_session.get('session_name')}) has not started yet."
        )

    return best_session


def get_session_bundle(year: int, event: str, session_code: str = "R") -> Dict[str, Any]:
    """Fetch and cache all core OpenF1 tables for `(year, event, session_code)` in parallel."""
    sess_meta = resolve_openf1_session(year, event, session_code)
    sk = int(sess_meta["session_key"])
    now = time.monotonic()

    with _cache_lock:
        cached = _bundle_cache.get(sk)
        if cached and now < cached[0]:
            _bundle_cache.move_to_end(sk)
            return cached[1]
        lock = _bundle_locks.setdefault(sk, threading.Lock())

    with lock:
        with _cache_lock:
            cached = _bundle_cache.get(sk)
            if cached and time.monotonic() < cached[0]:
                _bundle_cache.move_to_end(sk)
                return cached[1]

        t0 = time.perf_counter()
        logger.info(
            "Fetching OpenF1 session bundle: %s %s [%s] (session_key=%d)",
            year,
            sess_meta.get("country_name") or event,
            sess_meta.get("session_name"),
            sk,
        )

        endpoints = ("drivers", "laps", "stints", "pit", "weather", "race_control", "session_result")
        fetched: Dict[str, List[Dict[str, Any]]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = {
                pool.submit(_openf1_get, ep, {"session_key": sk}): ep
                for ep in endpoints
            }
            for fut in concurrent.futures.as_completed(futs):
                ep_name = futs[fut]
                fetched[ep_name] = fut.result() or []

        # Build driver map keyed by integer driver_number
        drivers_by_num: Dict[int, Dict[str, Any]] = {}
        drivers_by_code: Dict[str, Dict[str, Any]] = {}
        for d in fetched["drivers"]:
            raw_num = d.get("driver_number")
            if raw_num is None:
                continue
            num = int(raw_num)
            code = str(d.get("name_acronym") or f"D{num}").strip().upper()
            full_name = str(d.get("full_name") or d.get("broadcast_name") or code).strip().title()
            team = str(d.get("team_name") or "Formula 1").strip()
            headshot = str(d.get("headshot_url") or "").strip()
            if headshot and ".transform/1col/" in headshot:
                headshot = headshot.replace(".transform/1col/", ".transform/2col/")

            info = {
                "number": num,
                "code": code,
                "abbreviation": code,
                "full_name": full_name,
                "team": team,
                "team_color": _clean_team_color(d.get("team_colour"), team),
                "headshot_url": headshot or None,
                "country_code": str(d.get("country_code") or ""),
            }
            drivers_by_num[num] = info
            drivers_by_code[code] = info

        bundle = {
            "meta": sess_meta,
            "session_key": sk,
            "drivers_by_num": drivers_by_num,
            "drivers_by_code": drivers_by_code,
            "laps": fetched["laps"],
            "stints": fetched["stints"],
            "pit": fetched["pit"],
            "weather": fetched["weather"],
            "race_control": fetched["race_control"],
            "session_result": fetched["session_result"],
        }

        logger.info(
            "Loaded OpenF1 bundle (session_key=%d): %d drivers, %d laps, %d stints in %.2fs",
            sk,
            len(drivers_by_num),
            len(fetched["laps"]),
            len(fetched["stints"]),
            time.perf_counter() - t0,
        )

        sess_start_ts = _parse_iso_ts(sess_meta.get("date_start")) or 0.0
        is_recent = (datetime.now(timezone.utc).timestamp() - sess_start_ts) < 14400.0
        ttl = _RECENT_BUNDLE_TTL_SEC if is_recent else _BUNDLE_TTL_SEC

        with _cache_lock:
            _bundle_cache[sk] = (time.monotonic() + ttl, bundle)
            _bundle_cache.move_to_end(sk)
            while len(_bundle_cache) > _MAX_BUNDLES:
                _bundle_cache.popitem(last=False)

        return bundle


# ---------------------------------------------------------------------------
# REST Widget Formatters (100% Schema-Compatible with Frontend Components)
# ---------------------------------------------------------------------------


def get_drivers_list(year: int, event: str, session_code: str = "R") -> List[Dict[str, Any]]:
    b = get_session_bundle(year, event, session_code)
    result_order = {
        int(r["driver_number"]): int(r["position"])
        for r in b["session_result"]
        if r.get("driver_number") is not None and r.get("position") is not None
    }
    items = list(b["drivers_by_num"].values())
    items.sort(key=lambda d: (result_order.get(d["number"], 999), d["number"]))
    return [
        {
            "abbreviation": d["code"],
            "full_name": d["full_name"],
            "number": d["number"],
            "team": d["team"],
            "team_color": d["team_color"],
            "headshot_url": d["headshot_url"],
        }
        for d in items
    ]


def get_total_laps(year: int, event: str, session_code: str = "R") -> int:
    b = get_session_bundle(year, event, session_code)
    lap_nums = [int(r["lap_number"]) for r in b["laps"] if r.get("lap_number") is not None]
    return max(lap_nums) if lap_nums else 0


def get_weather_records(year: int, event: str, session_code: str = "R") -> List[Dict[str, Any]]:
    b = get_session_bundle(year, event, session_code)
    w_rows = b["weather"]
    if not w_rows:
        return []

    t0 = _parse_iso_ts(b["meta"].get("date_start")) or _parse_iso_ts(w_rows[0].get("date")) or 0.0
    step = max(1, len(w_rows) // 60)
    sampled = w_rows[::step]

    out = []
    for row in sampled:
        ts = _parse_iso_ts(row.get("date"))
        clock = _format_clock_seconds((ts - t0) if ts is not None else 0.0)
        air = round(float(row["air_temperature"]), 1) if row.get("air_temperature") is not None else None
        track = round(float(row["track_temperature"]), 1) if row.get("track_temperature") is not None else None
        hum = round(float(row["humidity"]), 1) if row.get("humidity") is not None else None
        wind = round(float(row["wind_speed"]), 1) if row.get("wind_speed") is not None else None
        wdir = int(float(row["wind_direction"])) if row.get("wind_direction") is not None else None
        rain = bool(row.get("rainfall"))
        pres = round(float(row["pressure"]), 1) if row.get("pressure") is not None else None

        out.append(
            {
                "time": clock,
                "airTemp": air,
                "trackTemp": track,
                "windSpeed": wind,
                "windDirection": wdir,
                "air_temp": air,
                "track_temp": track,
                "humidity": hum,
                "wind_speed": wind,
                "wind_direction": wdir,
                "rainfall": rain,
                "pressure": pres,
            }
        )
    return out


def get_race_control_records(year: int, event: str, session_code: str = "R") -> List[Dict[str, Any]]:
    b = get_session_bundle(year, event, session_code)
    rc_rows = b["race_control"]
    if not rc_rows:
        return []

    t0 = _parse_iso_ts(b["meta"].get("date_start")) or _parse_iso_ts(rc_rows[0].get("date")) or 0.0
    out = []
    for row in rc_rows:
        raw_cat = str(row.get("category") or "").strip()
        msg_text = str(row.get("message") or "").strip()
        msg_upper = msg_text.upper()

        if raw_cat == "SafetyCar" or "SAFETY CAR" in msg_upper or "VSC" in msg_upper:
            ui_cat = "Safety Car"
        elif "PENALTY" in msg_upper or "INVESTIGATION" in msg_upper:
            ui_cat = "Penalty"
        elif raw_cat == "Flag" or "FLAG" in msg_upper:
            ui_cat = "Flag"
        else:
            ui_cat = raw_cat or "Info"

        lap_num = int(row["lap_number"]) if row.get("lap_number") is not None else None
        ts = _parse_iso_ts(row.get("date"))
        clock_str = _format_clock_seconds((ts - t0) if ts is not None else 0.0)
        display_time = f"Lap {lap_num}" if lap_num is not None else clock_str

        out.append(
            {
                "time": display_time,
                "clock": clock_str,
                "lap": lap_num,
                "lap_number": lap_num,
                "category": ui_cat,
                "message": msg_text,
                "flag": str(row.get("flag") or "") or None,
                "driver_number": str(row["driver_number"]) if row.get("driver_number") is not None else None,
            }
        )
    return out


def get_pit_stops_records(
    year: int,
    event: str,
    session_code: str = "R",
    driver_filter: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    b = get_session_bundle(year, event, session_code)
    drivers_by_num = b["drivers_by_num"]
    total_laps = get_total_laps(year, event, session_code)

    stints_by_num: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for s in b["stints"]:
        if s.get("driver_number") is not None:
            stints_by_num[int(s["driver_number"])].append(s)

    pits_by_num: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for p in b["pit"]:
        if p.get("driver_number") is not None:
            pits_by_num[int(p["driver_number"])].append(p)

    max_lap_by_num: Dict[int, int] = {}
    for lrow in b["laps"]:
        dn = lrow.get("driver_number")
        ln = lrow.get("lap_number")
        if dn is not None and ln is not None:
            max_lap_by_num[int(dn)] = max(max_lap_by_num.get(int(dn), 0), int(ln))

    result_order = {
        int(r["driver_number"]): int(r["position"])
        for r in b["session_result"]
        if r.get("driver_number") is not None and r.get("position") is not None
    }
    sorted_nums = sorted(
        drivers_by_num.keys(),
        key=lambda n: (result_order.get(n, 999), -max_lap_by_num.get(n, 0), n),
    )

    filter_set = {c.upper() for c in driver_filter} if driver_filter else None
    output = []

    for num in sorted_nums:
        d_info = drivers_by_num[num]
        code = d_info["code"]
        if filter_set and code not in filter_set:
            continue

        raw_stints = sorted(
            stints_by_num.get(num, []),
            key=lambda x: int(x.get("stint_number") or 0),
        )
        if not raw_stints:
            continue

        formatted_stints = []
        for idx, st in enumerate(raw_stints):
            s_num = int(st.get("stint_number") or (idx + 1))
            comp = str(st.get("compound") or "UNKNOWN").upper()
            l_start = int(st.get("lap_start") or 1)
            l_end = int(st.get("lap_end") or max_lap_by_num.get(num) or l_start)
            l_end = max(l_start, l_end)
            dur = max(1, l_end - l_start + 1)
            formatted_stints.append(
                {
                    "stint": s_num,
                    "compound": comp,
                    "start_lap": l_start,
                    "end_lap": l_end,
                    "laps": dur,
                    "duration": dur,
                    "tyre_age_at_start": int(st.get("tyre_age_at_start") or 0),
                }
            )

        stops = []
        for p in sorted(pits_by_num.get(num, []), key=lambda x: int(x.get("lap_number") or 0)):
            p_lap = int(p.get("lap_number") or 0)
            if p_lap <= 0:
                continue
            raw_dur = p.get("lane_duration") or p.get("pit_duration") or p.get("stop_duration")
            dur_sec = round(float(raw_dur), 3) if raw_dur is not None else None

            comp_before = "UNKNOWN"
            comp_after = "N/A"
            tyre_life = None
            for st in formatted_stints:
                if st["start_lap"] <= p_lap <= st["end_lap"]:
                    comp_before = st["compound"]
                    tyre_life = st["tyre_age_at_start"] + (p_lap - st["start_lap"] + 1)
                elif st["start_lap"] > p_lap and comp_after == "N/A":
                    comp_after = st["compound"]

            stops.append(
                {
                    "lap": p_lap,
                    "pit_duration_seconds": dur_sec,
                    "compound_before": comp_before,
                    "compound_after": comp_after,
                    "tyre_life_before": tyre_life,
                }
            )

        output.append(
            {
                "driver": code,
                "total_laps": total_laps or max_lap_by_num.get(num, 1),
                "stops": stops,
                "stints": [
                    {k: v for k, v in st.items() if k != "tyre_age_at_start"}
                    for st in formatted_stints
                ],
            }
        )

    return output


def _build_driver_lap_compound_lookup(bundle: Dict[str, Any]) -> Dict[Tuple[int, int], Tuple[str, int, int]]:
    """Map `(driver_number, lap_number)` -> `(compound, tyre_life, stint_number)`."""
    lookup: Dict[Tuple[int, int], Tuple[str, int, int]] = {}
    for st in bundle["stints"]:
        dn = st.get("driver_number")
        ls = st.get("lap_start")
        le = st.get("lap_end")
        if dn is None or ls is None:
            continue
        num = int(dn)
        start_l = int(ls)
        end_l = int(le) if le is not None else start_l + 80
        comp = str(st.get("compound") or "UNKNOWN").upper()
        age0 = int(st.get("tyre_age_at_start") or 0)
        s_num = int(st.get("stint_number") or 1)
        for lap_n in range(start_l, end_l + 1):
            lookup[(num, lap_n)] = (comp, age0 + (lap_n - start_l + 1), s_num)
    return lookup


def get_tire_degradation_records(
    year: int,
    event: str,
    session_code: str = "R",
    driver_filter: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    b = get_session_bundle(year, event, session_code)
    if not b["laps"]:
        return []

    comp_lookup = _build_driver_lap_compound_lookup(b)
    pit_laps = {
        (int(p["driver_number"]), int(p["lap_number"]))
        for p in b["pit"]
        if p.get("driver_number") is not None and p.get("lap_number") is not None
    }
    allowed_nums = None
    if driver_filter:
        upper_set = {c.upper() for c in driver_filter}
        allowed_nums = {
            num for num, info in b["drivers_by_num"].items() if info["code"] in upper_set
        }

    records = []
    max_lap = 0
    for lrow in b["laps"]:
        dn = lrow.get("driver_number")
        ln = lrow.get("lap_number")
        dur = lrow.get("lap_duration")
        if dn is None or ln is None:
            continue
        num = int(dn)
        lap_n = int(ln)
        max_lap = max(max_lap, lap_n)
        if allowed_nums is not None and num not in allowed_nums:
            continue
        if dur is None or float(dur) <= 0:
            continue
        if lrow.get("is_pit_out_lap") or (num, lap_n) in pit_laps:
            continue
        comp_info = comp_lookup.get((num, lap_n))
        if not comp_info:
            continue
        records.append((lap_n, comp_info[0], float(dur)))

    if not records or max_lap <= 0:
        return []

    all_durs = sorted(r[2] for r in records)
    median_dur = all_durs[len(all_durs) // 2]
    cutoff = median_dur * 1.18

    compounds_map = {
        "SOFT": "soft",
        "MEDIUM": "medium",
        "HARD": "hard",
        "INTERMEDIATE": "intermediate",
        "WET": "wet",
    }

    by_lap_comp: Dict[Tuple[int, str], List[float]] = collections.defaultdict(list)
    for lap_n, comp, dur in records:
        if dur <= cutoff and comp in compounds_map:
            by_lap_comp[(lap_n, compounds_map[comp])].append(dur)

    chart_rows = []
    for lap_n in range(1, max_lap + 1):
        row_obj: Dict[str, Any] = {
            "lap": lap_n,
            "soft": None,
            "medium": None,
            "hard": None,
            "intermediate": None,
            "wet": None,
        }
        for key_name in compounds_map.values():
            vals = sorted(by_lap_comp.get((lap_n, key_name), []))
            if vals:
                mid = vals[len(vals) // 2]
                row_obj[key_name] = round(float(mid), 3)
        chart_rows.append(row_obj)

    return chart_rows


def get_sector_times_records(
    year: int,
    event: str,
    session_code: str = "R",
    driver_filter: Optional[List[str]] = None,
    target_lap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    b = get_session_bundle(year, event, session_code)
    valid_by_drv: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

    best_s1 = math.inf
    best_s2 = math.inf
    best_s3 = math.inf
    best_lt = math.inf

    for lrow in b["laps"]:
        dn = lrow.get("driver_number")
        ln = lrow.get("lap_number")
        s1 = lrow.get("duration_sector_1")
        s2 = lrow.get("duration_sector_2")
        s3 = lrow.get("duration_sector_3")
        lt = lrow.get("lap_duration")
        if dn is None or ln is None or s1 is None or s2 is None or s3 is None or lt is None:
            continue
        s1_f, s2_f, s3_f, lt_f = float(s1), float(s2), float(s3), float(lt)
        if s1_f <= 0 or s2_f <= 0 or s3_f <= 0 or lt_f <= 0:
            continue

        d_info = b["drivers_by_num"].get(int(dn))
        if not d_info:
            continue
        code = d_info["code"]
        best_s1 = min(best_s1, round(s1_f, 3))
        best_s2 = min(best_s2, round(s2_f, 3))
        best_s3 = min(best_s3, round(s3_f, 3))
        best_lt = min(best_lt, round(lt_f, 3))

        valid_by_drv[code].append(
            {
                "lap": int(ln),
                "s1": round(s1_f, 3),
                "s2": round(s2_f, 3),
                "s3": round(s3_f, 3),
                "lt": round(lt_f, 3),
            }
        )

    if not valid_by_drv:
        return []

    filter_set = {c.upper() for c in driver_filter} if driver_filter else None
    rows = []
    for code, drv_laps in valid_by_drv.items():
        if filter_set and code not in filter_set:
            continue
        pb_s1 = min(x["s1"] for x in drv_laps)
        pb_s2 = min(x["s2"] for x in drv_laps)
        pb_s3 = min(x["s3"] for x in drv_laps)

        if target_lap is not None:
            matches = [x for x in drv_laps if x["lap"] == target_lap]
            if not matches:
                continue
            chosen = matches[0]
        else:
            chosen = min(drv_laps, key=lambda x: x["lt"])

        s1, s2, s3, lt = chosen["s1"], chosen["s2"], chosen["s3"], chosen["lt"]
        rows.append(
            {
                "driver": code,
                "lap": chosen["lap"],
                "s1": s1,
                "s2": s2,
                "s3": s3,
                "lapTime": lt,
                "isS1Purple": s1 <= best_s1,
                "isS2Purple": s2 <= best_s2,
                "isS3Purple": s3 <= best_s3,
                "isLapPurple": lt <= best_lt,
                "isS1Green": (s1 > best_s1) and (s1 <= pb_s1),
                "isS2Green": (s2 > best_s2) and (s2 <= pb_s2),
                "isS3Green": (s3 > best_s3) and (s3 <= pb_s3),
            }
        )

    rows.sort(key=lambda r: r["lapTime"])
    return rows


def get_qualifying_records(year: int, event: str) -> List[Dict[str, Any]]:
    """Build Qualifying Classification table directly from OpenF1 (works minutes after Q3 ends)."""
    b = get_session_bundle(year, event, "Q")
    drivers_by_num = b["drivers_by_num"]

    # Determine Q1/Q2/Q3 phase time boundaries from race_control if present
    phase_windows: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    for rc in b["race_control"]:
        qp = rc.get("qualifying_phase")
        ts = _parse_iso_ts(rc.get("date"))
        if qp in (1, 2, 3, "1", "2", "3") and ts is not None:
            phase_windows[int(qp)].append(ts)

    q2_start = min(phase_windows[2]) if phase_windows[2] else None
    q3_start = min(phase_windows[3]) if phase_windows[3] else None

    best_by_drv_phase: Dict[Tuple[int, int], float] = {}
    overall_best_by_drv: Dict[int, float] = {}

    for lrow in b["laps"]:
        dn = lrow.get("driver_number")
        dur = lrow.get("lap_duration")
        if dn is None or dur is None or float(dur) <= 0:
            continue
        num = int(dn)
        dur_f = float(dur)
        overall_best_by_drv[num] = min(overall_best_by_drv.get(num, math.inf), dur_f)

        lap_ts = _parse_iso_ts(lrow.get("date_start"))
        if q3_start and lap_ts and lap_ts >= q3_start - 30:
            phase = 3
        elif q2_start and lap_ts and lap_ts >= q2_start - 30:
            phase = 2
        else:
            phase = 1
        best_by_drv_phase[(num, phase)] = min(best_by_drv_phase.get((num, phase), math.inf), dur_f)

    pos_by_num = {
        int(r["driver_number"]): int(r["position"])
        for r in b["session_result"]
        if r.get("driver_number") is not None and r.get("position") is not None
    }

    sorted_nums = sorted(
        drivers_by_num.keys(),
        key=lambda n: (
            pos_by_num.get(n, 999),
            best_by_drv_phase.get((n, 3), math.inf),
            best_by_drv_phase.get((n, 2), math.inf),
            overall_best_by_drv.get(n, math.inf),
        ),
    )

    pole_sec = None
    if sorted_nums:
        first_num = sorted_nums[0]
        pole_sec = best_by_drv_phase.get((first_num, 3)) or overall_best_by_drv.get(first_num)

    formatted = []
    for idx, num in enumerate(sorted_nums):
        d = drivers_by_num[num]
        pos = pos_by_num.get(num, idx + 1)
        q1_s = best_by_drv_phase.get((num, 1))
        q2_s = best_by_drv_phase.get((num, 2))
        q3_s = best_by_drv_phase.get((num, 3))
        best_s = q3_s or q2_s or q1_s or overall_best_by_drv.get(num)

        if q1_s is None and best_s is not None:
            q1_s = best_s

        elim = None
        if pos > 15:
            elim = "Q1" if best_s is not None else "DNS"
        elif pos > 10:
            elim = "Q2"

        gap = round(float(best_s - pole_sec), 3) if (best_s and pole_sec and pos > 1) else (0.0 if pos == 1 else None)

        formatted.append(
            {
                "position": pos,
                "driver": d["code"],
                "full_name": d["full_name"],
                "number": d["number"],
                "team": d["team"],
                "teamColor": d["team_color"],
                "headshot_url": d["headshot_url"],
                "q1": _format_lap_seconds(q1_s),
                "q2": _format_lap_seconds(q2_s),
                "q3": _format_lap_seconds(q3_s),
                "gap_to_pole": gap,
                "eliminated_in": elim,
            }
        )

    return formatted


def get_telemetry_traces(
    year: int,
    event: str,
    session_code: str = "R",
    drivers: Optional[List[str]] = None,
    target_lap: Optional[int] = None,
) -> Dict[str, Dict[str, List[float]]]:
    """Fetch 3.7 Hz Speed & Throttle telemetry traces from OpenF1 `/v1/car_data` for up to 5 drivers."""
    b = get_session_bundle(year, event, session_code)
    sk = b["session_key"]

    if drivers:
        driver_codes = [c.upper() for c in drivers[:5]]
    else:
        drv_list = get_drivers_list(year, event, session_code)
        driver_codes = [d["abbreviation"] for d in drv_list[:2]]

    def _fetch_one_driver(code: str) -> Tuple[str, Optional[Dict[str, List[float]]]]:
        d_info = b["drivers_by_code"].get(code)
        if not d_info:
            return code, None
        num = d_info["number"]

        cand_laps = [
            lrow
            for lrow in b["laps"]
            if lrow.get("driver_number") == num
            and lrow.get("date_start")
            and lrow.get("lap_duration")
            and float(lrow["lap_duration"]) > 0
        ]
        if not cand_laps:
            return code, None

        if target_lap is not None:
            matched = [lrow for lrow in cand_laps if int(lrow.get("lap_number") or 0) == target_lap]
            if not matched:
                return code, None
            chosen = matched[0]
        else:
            chosen = min(cand_laps, key=lambda x: float(x["lap_duration"]))

        t_start = _parse_iso_ts(chosen["date_start"])
        dur = float(chosen["lap_duration"])
        if t_start is None:
            return code, None

        t_end = t_start + dur + 0.5
        q_suffix = f"date>={_ts_to_iso(t_start)}&date<={_ts_to_iso(t_end)}"
        car_rows = _openf1_get("car_data", {"session_key": sk, "driver_number": num}, query_suffix=q_suffix)
        if not car_rows:
            return code, None

        parsed_pts = []
        for r in car_rows:
            ts = _parse_iso_ts(r.get("date"))
            spd = r.get("speed")
            thr = r.get("throttle")
            if ts is not None and spd is not None and thr is not None:
                parsed_pts.append((ts, float(spd), float(min(100, max(0, float(thr))))))

        parsed_pts.sort(key=lambda p: p[0])
        if len(parsed_pts) < 5:
            return code, None

        distances = [0.0]
        speeds = [parsed_pts[0][1]]
        throttles = [parsed_pts[0][2]]

        for i in range(1, len(parsed_pts)):
            dt = max(0.0, min(2.0, parsed_pts[i][0] - parsed_pts[i - 1][0]))
            avg_mps = ((parsed_pts[i][1] + parsed_pts[i - 1][1]) * 0.5) / 3.6
            distances.append(round(distances[-1] + avg_mps * dt, 1))
            speeds.append(parsed_pts[i][1])
            throttles.append(parsed_pts[i][2])

        return code, {
            "distance": distances,
            "throttle": throttles,
            "speed": speeds,
        }

    telemetry_out: Dict[str, Dict[str, List[float]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, max(1, len(driver_codes)))) as pool:
        for code, trace in pool.map(_fetch_one_driver, driver_codes):
            if trace:
                telemetry_out[code] = trace

    return telemetry_out


# ---------------------------------------------------------------------------
# Velocity AI Worker DataFrame Builders (Seamless Cloud Fallback)
# ---------------------------------------------------------------------------


def build_openf1_worker_dataframe(
    agent_type: str,
    year: int,
    event: str,
    session_str: str,
) -> pd.DataFrame:
    """Construct rich Pandas DataFrames matching FastF1 column names for Velocity AI workers."""
    if agent_type == "results":
        if str(session_str).strip().upper() in ("Q", "QUALIFYING"):
            q_rows = get_qualifying_records(year, event)
            return pd.DataFrame(
                [
                    {
                        "Position": r["position"],
                        "DriverNumber": str(r["number"] or ""),
                        "Abbreviation": r["driver"],
                        "FullName": r["full_name"],
                        "TeamName": r["team"],
                        "Q1": r["q1"],
                        "Q2": r["q2"],
                        "Q3": r["q3"],
                        "GapToPoleSeconds": r["gap_to_pole"],
                        "EliminatedIn": r["eliminated_in"] or "Q3 (Top 10)",
                    }
                    for r in q_rows
                ]
            )

        b = get_session_bundle(year, event, session_str)
        res_by_num = {int(r["driver_number"]): r for r in b["session_result"] if r.get("driver_number") is not None}
        rows = []
        for num, d in b["drivers_by_num"].items():
            r = res_by_num.get(num, {})
            status = "DNF" if r.get("dnf") else ("DNS" if r.get("dns") else ("DSQ" if r.get("dsq") else "Finished"))
            rows.append(
                {
                    "DriverNumber": str(num),
                    "Abbreviation": d["code"],
                    "FullName": d["full_name"],
                    "TeamName": d["team"],
                    "Position": r.get("position"),
                    "ClassifiedPosition": str(r.get("position") or status),
                    "Status": status,
                    "Points": float(r.get("points") or 0.0),
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty and "Position" in df.columns:
            df.sort_values(by=["Position"], na_position="last", inplace=True, ignore_index=True)
        return df

    if agent_type in ("laps", "strategy"):
        b = get_session_bundle(year, event, session_str)
        comp_lookup = _build_driver_lap_compound_lookup(b)
        pos_by_num = {
            int(r["driver_number"]): int(r["position"])
            for r in b["session_result"]
            if r.get("driver_number") is not None and r.get("position") is not None
        }
        pit_map = {
            (int(p["driver_number"]), int(p["lap_number"])): (
                p.get("lane_duration") or p.get("pit_duration") or p.get("stop_duration")
            )
            for p in b["pit"]
            if p.get("driver_number") is not None and p.get("lap_number") is not None
        }
        rows = []
        for lrow in b["laps"]:
            dn = lrow.get("driver_number")
            ln = lrow.get("lap_number")
            if dn is None or ln is None:
                continue
            num = int(dn)
            lap_n = int(ln)
            d = b["drivers_by_num"].get(num)
            if not d:
                continue
            comp, tyre_life, stint_num = comp_lookup.get((num, lap_n), ("UNKNOWN", 0, 1))
            dur = lrow.get("lap_duration")
            s1 = lrow.get("duration_sector_1")
            s2 = lrow.get("duration_sector_2")
            s3 = lrow.get("duration_sector_3")
            pit_dur = pit_map.get((num, lap_n))

            rows.append(
                {
                    "Driver": d["code"],
                    "FullName": d["full_name"],
                    "Team": d["team"],
                    "FinalPosition": pos_by_num.get(num),
                    "LapNumber": lap_n,
                    "LapTime": pd.to_timedelta(float(dur), unit="s") if dur is not None else pd.NaT,
                    "LapTimeSeconds": float(dur) if dur is not None else np.nan,
                    "Sector1Time": pd.to_timedelta(float(s1), unit="s") if s1 is not None else pd.NaT,
                    "Sector2Time": pd.to_timedelta(float(s2), unit="s") if s2 is not None else pd.NaT,
                    "Sector3Time": pd.to_timedelta(float(s3), unit="s") if s3 is not None else pd.NaT,
                    "Compound": comp,
                    "TyreLife": tyre_life,
                    "Stint": stint_num,
                    "PitInTime": pd.to_timedelta(float(pit_dur or 20.0), unit="s") if (num, lap_n) in pit_map else pd.NaT,
                    "PitOutTime": pd.to_timedelta(1.0, unit="s") if lrow.get("is_pit_out_lap") else pd.NaT,
                    "SpeedI1": lrow.get("i1_speed"),
                    "SpeedI2": lrow.get("i2_speed"),
                    "SpeedST": lrow.get("st_speed"),
                }
            )
        return pd.DataFrame(rows)

    if agent_type == "weather":
        b = get_session_bundle(year, event, session_str)
        t0 = _parse_iso_ts(b["meta"].get("date_start")) or 0.0
        rows = []
        for w in b["weather"]:
            ts = _parse_iso_ts(w.get("date"))
            rows.append(
                {
                    "Time": pd.to_timedelta(max(0.0, (ts - t0) if ts else 0.0), unit="s"),
                    "AirTemp": w.get("air_temperature"),
                    "TrackTemp": w.get("track_temperature"),
                    "Humidity": w.get("humidity"),
                    "WindSpeed": w.get("wind_speed"),
                    "Rainfall": bool(w.get("rainfall")),
                    "Pressure": w.get("pressure"),
                }
            )
        return pd.DataFrame(rows)

    if agent_type == "telemetry":
        b = get_session_bundle(year, event, session_str)
        sk = b["session_key"]
        valid_laps = [
            lrow
            for lrow in b["laps"]
            if lrow.get("lap_duration") and float(lrow["lap_duration"]) > 0 and lrow.get("date_start")
        ]
        if not valid_laps:
            return pd.DataFrame()
        fastest = min(valid_laps, key=lambda x: float(x["lap_duration"]))
        num = int(fastest["driver_number"])
        t_start = _parse_iso_ts(fastest["date_start"]) or 0.0
        t_end = t_start + float(fastest["lap_duration"]) + 0.5
        car_rows = _openf1_get(
            "car_data",
            {"session_key": sk, "driver_number": num},
            query_suffix=f"date>={_ts_to_iso(t_start)}&date<={_ts_to_iso(t_end)}",
        )
        rows = []
        dist = 0.0
        prev_ts = None
        prev_spd = 0.0
        drv_code = b["drivers_by_num"].get(num, {}).get("code", str(num))
        for r in car_rows:
            ts = _parse_iso_ts(r.get("date"))
            spd = float(r.get("speed") or 0.0)
            if ts is not None and prev_ts is not None:
                dt = max(0.0, min(2.0, ts - prev_ts))
                dist += ((spd + prev_spd) * 0.5 / 3.6) * dt
            prev_ts, prev_spd = ts, spd
            rows.append(
                {
                    "Driver": drv_code,
                    "Distance": round(dist, 1),
                    "Speed": spd,
                    "RPM": r.get("rpm"),
                    "nGear": r.get("n_gear", r.get("gear")),
                    "Throttle": r.get("throttle"),
                    "Brake": bool(r.get("brake")),
                    "DRS": r.get("drs"),
                }
            )
        return pd.DataFrame(rows)

    if agent_type == "incident":
        b = get_session_bundle(year, event, session_str)
        sk = b["session_key"]
        now_m = time.monotonic()
        with _cache_lock:
            cached_radio = _team_radio_cache.get(sk)
            radio_rows = cached_radio[1] if (cached_radio and now_m < cached_radio[0]) else None

        if radio_rows is None:
            radio_rows = _openf1_get("team_radio", {"session_key": sk})
            with _cache_lock:
                _team_radio_cache[sk] = (time.monotonic() + _BUNDLE_TTL_SEC, radio_rows)
                _team_radio_cache.move_to_end(sk)
                while len(_team_radio_cache) > _MAX_BUNDLES:
                    _team_radio_cache.popitem(last=False)

        t0 = _parse_iso_ts(b["meta"].get("date_start")) or 0.0
        # Build sorted global `(lap_start_ts, lap_number)` timeline to map radio clips to exact laps
        lap_windows: List[Tuple[float, int]] = []
        laps_by_drv: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
        pit_set = {
            (int(p["driver_number"]), int(p["lap_number"]))
            for p in b["pit"]
            if p.get("driver_number") is not None and p.get("lap_number") is not None
        }

        for lrow in b["laps"]:
            dn = lrow.get("driver_number")
            ln = lrow.get("lap_number")
            if dn is not None and ln is not None:
                laps_by_drv[int(dn)].append(lrow)
                ts_l = _parse_iso_ts(lrow.get("date_start"))
                if ts_l is not None:
                    lap_windows.append((ts_l, int(ln)))
        lap_windows.sort(key=lambda x: x[0])

        def _infer_lap_from_ts(ts_val: Optional[float]) -> Optional[int]:
            if ts_val is None or not lap_windows:
                return None
            chosen_lap = lap_windows[0][1]
            for l_ts, l_num in lap_windows:
                if l_ts <= ts_val + 1.5:
                    chosen_lap = l_num
                else:
                    break
            return chosen_lap

        events_out: List[Dict[str, Any]] = []

        # 1. FIA Race Control dispatches (Penalties, Investigations, Track Limits, SC/VSC, Flags)
        for rc in b["race_control"]:
            ts = _parse_iso_ts(rc.get("date"))
            msg = str(rc.get("message") or "").strip()
            if not msg:
                continue
            msg_up = msg.upper()
            raw_cat = str(rc.get("category") or "").strip()
            if "PENALTY" in msg_up:
                cat = "Penalty"
            elif "INVESTIGATION" in msg_up or "NOTED" in msg_up or "INCIDENT" in msg_up:
                cat = "Steward Investigation"
            elif "DELETED" in msg_up or "TRACK LIMITS" in msg_up:
                cat = "Track Limits"
            elif raw_cat == "SafetyCar" or "SAFETY CAR" in msg_up or "VSC" in msg_up:
                cat = "Safety Car / VSC"
            elif raw_cat == "Flag" or "FLAG" in msg_up or "YELLOW" in msg_up or "RED" in msg_up:
                cat = "Flag"
            else:
                cat = raw_cat or "Race Control"

            dn = rc.get("driver_number")
            d_info = b["drivers_by_num"].get(int(dn)) if dn is not None and str(dn).isdigit() else None
            # Also infer driver from message pattern like "CAR 4 (NOR)" if driver_number was omitted
            if d_info is None:
                m_car = re.search(r"\(([A-Z]{3})\)", msg_up)
                if m_car and m_car.group(1) in b["drivers_by_code"]:
                    d_info = b["drivers_by_code"][m_car.group(1)]

            lap_n = int(rc["lap_number"]) if rc.get("lap_number") is not None else _infer_lap_from_ts(ts)
            events_out.append(
                {
                    "LapNumber": lap_n or 1,
                    "SessionClock": _format_clock_seconds((ts - t0) if ts else 0.0),
                    "EventType": "FIA Steward / Race Control",
                    "Category": cat,
                    "Driver": d_info["code"] if d_info else "ALL",
                    "Team": d_info["team"] if d_info else "FIA",
                    "Message": msg,
                    "LapLossSeconds": np.nan,
                    "AudioUrl": "",
                    "_ts": ts or 0.0,
                }
            )

        # 2. OpenF1 Team Radio transmissions with playable Formula 1 MP3 URLs
        for rad in radio_rows:
            dn = rad.get("driver_number")
            rec_url = str(rad.get("recording_url") or "").strip()
            if dn is None or not rec_url:
                continue
            d_info = b["drivers_by_num"].get(int(dn))
            if not d_info:
                continue
            ts = _parse_iso_ts(rad.get("date"))
            lap_n = _infer_lap_from_ts(ts) or 1
            events_out.append(
                {
                    "LapNumber": lap_n,
                    "SessionClock": _format_clock_seconds((ts - t0) if ts else 0.0),
                    "EventType": "Team Radio",
                    "Category": "Pit-to-Car Radio",
                    "Driver": d_info["code"],
                    "Team": d_info["team"],
                    "Message": f"Team radio transmission ({d_info['code']} • Lap {lap_n})",
                    "LapLossSeconds": np.nan,
                    "AudioUrl": rec_url,
                    "_ts": ts or 0.0,
                }
            )

        # 3. Non-pit anomalous lap-time spikes (> +3.0s over driver's clean median pace)
        for num, d_laps in laps_by_drv.items():
            d_info = b["drivers_by_num"].get(num)
            if not d_info:
                continue
            clean_durs = sorted(
                float(x["lap_duration"])
                for x in d_laps
                if x.get("lap_duration")
                and float(x["lap_duration"]) > 40.0
                and not x.get("is_pit_out_lap")
                and (num, int(x.get("lap_number") or 0)) not in pit_set
            )
            if len(clean_durs) < 5:
                continue
            med_dur = clean_durs[len(clean_durs) // 2]
            for x in d_laps:
                ln = int(x.get("lap_number") or 0)
                dur = float(x["lap_duration"]) if x.get("lap_duration") else 0.0
                if ln <= 1 or dur <= 0 or x.get("is_pit_out_lap") or (num, ln) in pit_set:
                    continue
                delta = round(dur - med_dur, 3)
                if delta >= 3.0:
                    ts = _parse_iso_ts(x.get("date_start"))
                    events_out.append(
                        {
                            "LapNumber": ln,
                            "SessionClock": _format_clock_seconds((ts - t0) if ts else 0.0),
                            "EventType": "Telemetry Anomaly",
                            "Category": "Sudden Pace Loss",
                            "Driver": d_info["code"],
                            "Team": d_info["team"],
                            "Message": f"{d_info['code']} lost +{delta:.2f}s vs clean median ({med_dur:.2f}s) on non-pit Lap {ln}",
                            "LapLossSeconds": delta,
                            "AudioUrl": "",
                            "_ts": ts or 0.0,
                        }
                    )

        events_out.sort(key=lambda e: (int(e["LapNumber"] or 0), float(e["_ts"])))
        for e in events_out:
            e.pop("_ts", None)
        return pd.DataFrame(events_out)

    raise ValueError(f"Unsupported OpenF1 worker type: {agent_type}")


# ---------------------------------------------------------------------------
# OpenF1 2D Live Race Replay Engine (`OpenF1ReplayTimeline`)
# ---------------------------------------------------------------------------


def _build_track_geometry_from_openf1(
    bundle: Dict[str, Any],
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fetch 1 clean reference lap from OpenF1 `/v1/location` (~330 points, ~18 KB)
    to construct the real normalized SVG circuit outline, 18 FIA marshal sectors,
    curvature-based corner apex markers, and the realistic speed-modulated
    time->arc-length progression curve.
    """
    sk = bundle["session_key"]
    circuit_name = str(
        bundle["meta"].get("circuit_short_name")
        or bundle["meta"].get("location")
        or bundle["meta"].get("country_name")
        or "Circuit"
    )
    circuit_cache_key = str(bundle["meta"].get("circuit_key") or _fold_text(circuit_name))
    with _cache_lock:
        if circuit_cache_key in _circuit_track_cache:
            _circuit_track_cache.move_to_end(circuit_cache_key)
            return _circuit_track_cache[circuit_cache_key]

    candidate_laps = [
        lrow
        for lrow in bundle["laps"]
        if lrow.get("date_start")
        and lrow.get("lap_duration")
        and 55.0 <= float(lrow["lap_duration"]) <= 175.0
        and not lrow.get("is_pit_out_lap")
    ]
    candidate_laps.sort(key=lambda x: float(x["lap_duration"]))

    raw_xy = None
    raw_z = None
    raw_t = None
    for cand in candidate_laps[:4]:
        t0 = _parse_iso_ts(cand["date_start"])
        dur = float(cand["lap_duration"])
        if t0 is None:
            continue
        loc_rows = _openf1_get(
            "location",
            {"session_key": sk, "driver_number": int(cand["driver_number"])},
            query_suffix=f"date>={_ts_to_iso(t0)}&date<={_ts_to_iso(t0 + dur + 0.6)}",
        )
        pts = []
        for r in loc_rows:
            ts = _parse_iso_ts(r.get("date"))
            x, y = r.get("x"), r.get("y")
            z = r.get("z")
            if ts is not None and x is not None and y is not None and (x != 0 or y != 0):
                pts.append((ts, float(x), float(y), float(z) if z is not None else 0.0))
        pts.sort(key=lambda p: p[0])
        if len(pts) >= 80:
            raw_t = np.array([p[0] - pts[0][0] for p in pts], dtype=np.float64)
            raw_xy = np.array([[p[1], p[2]] for p in pts], dtype=np.float64)
            raw_z = np.array([p[3] for p in pts], dtype=np.float64)
            break

    # Fallback elliptical circuit if OpenF1 has no GPS points for an archive test session
    if raw_xy is None or len(raw_xy) < 40:
        theta = np.linspace(0.0, 2.0 * math.pi, 600, endpoint=False)
        raw_xy = np.column_stack([4000.0 * np.cos(theta), 2400.0 * np.sin(theta)])
        raw_z = 120.0 * np.sin(2.0 * theta) + 60.0 * np.cos(theta)
        raw_t = np.linspace(0.0, 90.0, 600)

    # Convert F1 1/10th-meter (decimeter) telemetry units to real-world meters
    raw_perim = float(np.sum(np.hypot(np.diff(raw_xy[:, 0]), np.diff(raw_xy[:, 1]))))
    unit_to_m = 0.1 if raw_perim > 15000.0 else 1.0
    track_length_m = max(2500.0, raw_perim * unit_to_m)
    min_alt_abs_m = float(np.min(raw_z)) * unit_to_m if raw_z is not None and len(raw_z) else 0.0
    max_alt_abs_m = float(np.max(raw_z)) * unit_to_m if raw_z is not None and len(raw_z) else 0.0
    rel_z_m = (raw_z * unit_to_m - min_alt_abs_m) if raw_z is not None else np.zeros(len(raw_xy))

    # Rotate along principal axis for landscape aspect ratio & normalize to [70..930] SVG viewBox
    centered = raw_xy - raw_xy.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    angle = -math.atan2(float(principal[1]), float(principal[0]))
    ca, sa = math.cos(angle), math.sin(angle)
    rot_x = centered[:, 0] * ca - centered[:, 1] * sa
    rot_y = -(centered[:, 0] * sa + centered[:, 1] * ca)

    min_x, max_x = float(rot_x.min()), float(rot_x.max())
    min_y, max_y = float(rot_y.min()), float(rot_y.max())
    span = max(max_x - min_x, max_y - min_y, 1.0)
    scale = 840.0 / span
    offset_x = 500.0 - ((min_x + max_x) * 0.5) * scale
    offset_y = 500.0 - ((min_y + max_y) * 0.5) * scale

    norm_x = rot_x * scale + offset_x
    norm_y = rot_y * scale + offset_y

    # Compute cumulative arc-length & time->arc-length speed curve
    dx = np.diff(norm_x)
    dy = np.diff(norm_y)
    seg_d = np.hypot(dx, dy)
    cum_d = np.concatenate(([0.0], np.cumsum(seg_d)))
    total_len = max(float(cum_d[-1]), 1.0)

    s_raw = cum_d / total_len
    tau_raw = (raw_t - raw_t[0]) / max(float(raw_t[-1] - raw_t[0]), 1.0)
    # Strictly monotonic speed-modulated curve tau ∈ [0,1] -> s ∈ [0,1]
    ref_tau_grid = np.linspace(0.0, 1.0, 201)
    ref_s_curve = np.interp(ref_tau_grid, tau_raw, s_raw)
    ref_s_curve[0] = 0.0
    ref_s_curve[-1] = 1.0
    ref_s_curve = np.maximum.accumulate(ref_s_curve)

    # Uniformly resample closed loop into N=600 points (including circularly smoothed 3D elevation)
    n_pts = 600
    s_uniform = np.linspace(0.0, 1.0, n_pts, endpoint=False)
    spline_x = np.interp(s_uniform, s_raw, norm_x)
    spline_y = np.interp(s_uniform, s_raw, norm_y)
    spline_z_raw = np.interp(s_uniform, s_raw, rel_z_m)

    # Periodic Hanning smoothing to remove GPS vertical jitter while preserving closed-loop continuity
    k_win = 15
    kernel = np.hanning(k_win + 2)[1:-1]
    kernel = kernel / np.sum(kernel)
    padded_z = np.concatenate([spline_z_raw[-k_win:], spline_z_raw, spline_z_raw[:k_win]])
    smooth_z = np.convolve(padded_z, kernel, mode="same")[k_win : k_win + n_pts]
    smooth_z = smooth_z - float(np.min(smooth_z))

    step_dist_m = max(1.0, track_length_m / n_pts)
    dz_m = (np.roll(smooth_z, -2) - np.roll(smooth_z, 2)) / (4.0 * step_dist_m)
    grade_pct = np.clip(dz_m * 100.0, -25.0, 25.0)

    track_points = [
        {
            "x": round(float(spline_x[i]), 2),
            "y": round(float(spline_y[i]), 2),
            "z": round(float(smooth_z[i]), 2),
            "grade": round(float(grade_pct[i]), 1),
        }
        for i in range(n_pts)
    ]
    peak_idx = int(np.argmax(smooth_z))
    steep_idx = int(np.argmax(np.abs(grade_pct)))
    elevation_stats = {
        "min_alt_m": round(min_alt_abs_m, 1),
        "max_alt_m": round(max(max_alt_abs_m, min_alt_abs_m + float(np.max(smooth_z))), 1),
        "elevation_delta_m": round(float(np.max(smooth_z)), 1),
        "max_climb_pct": round(float(np.max(grade_pct)), 1),
        "max_drop_pct": round(float(np.min(grade_pct)), 1),
        "track_length_m": round(track_length_m, 0),
        "highest_point": track_points[peak_idx],
        "steepest_point": track_points[steep_idx],
    }
    path_string = (
        " ".join(
            f"{'M' if i == 0 else 'L'} {pt['x']} {pt['y']}"
            for i, pt in enumerate(track_points)
        )
        + " Z"
    )

    # Build 18 FIA marshal sector sub-paths
    num_sectors = 18
    sector_paths: Dict[str, str] = {}
    pts_per_sec = n_pts // num_sectors
    for sec_i in range(1, num_sectors + 1):
        i0 = (sec_i - 1) * pts_per_sec
        i1 = n_pts if sec_i == num_sectors else sec_i * pts_per_sec
        idxs = [k % n_pts for k in range(i0, i1 + 1)]
        sector_paths[str(sec_i)] = " ".join(
            f"{'M' if j == 0 else 'L'} {track_points[idx]['x']} {track_points[idx]['y']}"
            for j, idx in enumerate(idxs)
        )

    # Detect major corner apexes via smoothed heading curvature peaks
    win = 8
    headings = np.arctan2(
        np.roll(spline_y, -win) - np.roll(spline_y, win),
        np.roll(spline_x, -win) - np.roll(spline_x, win),
    )
    d_head = np.abs(np.angle(np.exp(1j * (np.roll(headings, -win) - headings))))

    corner_idxs: List[int] = []
    min_sep = n_pts // 24
    threshold = float(np.percentile(d_head, 78))
    for idx in np.argsort(-d_head):
        i_val = int(idx)
        if float(d_head[i_val]) < threshold:
            break
        if all(min((i_val - c) % n_pts, (c - i_val) % n_pts) >= min_sep for c in corner_idxs):
            corner_idxs.append(i_val)
        if len(corner_idxs) >= 16:
            break
    corner_idxs.sort()

    corners = []
    turn_paths: Dict[str, str] = {}
    half_span = 11
    for turn_num, c_idx in enumerate(corner_idxs, start=1):
        corners.append(
            {
                "number": turn_num,
                "letter": "",
                "x": track_points[c_idx]["x"],
                "y": track_points[c_idx]["y"],
            }
        )
        t_idxs = [(c_idx + offset) % n_pts for offset in range(-half_span, half_span + 1)]
        turn_paths[str(turn_num)] = " ".join(
            f"{'M' if j == 0 else 'L'} {track_points[ti]['x']} {track_points[ti]['y']}"
            for j, ti in enumerate(t_idxs)
        )

    track_shape = {
        "track": track_points,
        "track_points": track_points,
        "path": path_string,
        "sector_paths": sector_paths,
        "turn_paths": turn_paths,
        "start_finish": track_points[0],
        "corners": corners,
        "rotation": 0.0,
        "applied_rotation": round(math.degrees(angle), 2),
        "circuit_name": circuit_name,
        "elevation_stats": elevation_stats,
    }
    result_tuple = (track_shape, spline_x, spline_y, ref_tau_grid, ref_s_curve)
    with _cache_lock:
        _circuit_track_cache[circuit_cache_key] = result_tuple
        _circuit_track_cache.move_to_end(circuit_cache_key)
        while len(_circuit_track_cache) > 12:
            _circuit_track_cache.popitem(last=False)
    return result_tuple


class OpenF1ReplayTimeline:
    """
    Drop-in Cloud Run replacement for `ReplayTimeline` powered by OpenF1.
    Exposes identical properties and `get_frame(idx)` / `frame_index_for_lap(lap)` methods.
    """

    def __init__(
        self,
        year: int,
        event: str,
        session_type: str = "R",
        progress_cb: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        t0 = time.perf_counter()
        self.year = int(year)
        self.event = str(event)
        self.session_type = str(session_type).strip().upper()
        self.is_race_like = self.session_type in ("R", "S", "RACE", "SPRINT")

        if progress_cb:
            progress_cb("session", f"Fetching OpenF1 telemetry bundle for {year} {event} ({self.session_type})...")
        bundle = get_session_bundle(self.year, self.event, self.session_type)
        if not bundle["laps"] or not bundle["drivers_by_num"]:
            raise ValueError("Session timing data is not available yet.")

        if progress_cb:
            progress_cb("track", "Reconstructing GPS circuit geometry & FIA marshal sectors...")
        (
            self.track_shape,
            self._spline_x,
            self._spline_y,
            self._ref_tau,
            self._ref_s,
        ) = _build_track_geometry_from_openf1(bundle)

        self.drivers = [
            {
                "code": d["code"],
                "number": str(d["number"]),
                "full_name": d["full_name"],
                "team": d["team"],
                "color": d["team_color"],
                "headshot_url": d["headshot_url"],
                "country_code": d["country_code"],
            }
            for d in bundle["drivers_by_num"].values()
        ]
        self.driver_map = {d["code"]: d for d in self.drivers}

        lap_nums = [int(r["lap_number"]) for r in bundle["laps"] if r.get("lap_number") is not None]
        self.total_laps = max(lap_nums) if lap_nums else 1

        if progress_cb:
            progress_cb("positions", f"Synchronizing 2D track trajectories for {len(self.drivers)} drivers...")
        self._build_trajectories_and_timing(bundle)

        if progress_cb:
            progress_cb("timing", "Building FIA flag, Safety Car & localized sector timeline...")
        self._build_events_and_track_status(bundle)

        logger.info(
            "OpenF1ReplayTimeline ready: %s %s [%s] | %d laps, %d drivers, %d frames (%.2fs)",
            self.year,
            self.event,
            self.session_type,
            self.total_laps,
            len(self._drv_progress),
            self.num_frames,
            time.perf_counter() - t0,
        )

    def _build_trajectories_and_timing(self, bundle: Dict[str, Any]) -> None:
        comp_lookup = _build_driver_lap_compound_lookup(bundle)
        pit_windows_by_num: Dict[int, List[Tuple[float, float]]] = collections.defaultdict(list)
        for p in bundle["pit"]:
            dn = p.get("driver_number")
            pts = _parse_iso_ts(p.get("date"))
            if dn is not None and pts is not None:
                dur = float(p.get("lane_duration") or p.get("pit_duration") or 22.0)
                pit_windows_by_num[int(dn)].append((pts - 2.0, pts + max(10.0, min(60.0, dur))))

        laps_by_num: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
        all_valid_durs: List[float] = []
        earliest_lap2_start: Optional[float] = None

        for lrow in bundle["laps"]:
            dn = lrow.get("driver_number")
            ln = lrow.get("lap_number")
            if dn is None or ln is None:
                continue
            laps_by_num[int(dn)].append(lrow)
            dur = lrow.get("lap_duration")
            if dur is not None and 45.0 <= float(dur) <= 240.0:
                all_valid_durs.append(float(dur))
            if int(ln) == 2 and lrow.get("date_start"):
                ts2 = _parse_iso_ts(lrow["date_start"])
                if ts2 is not None:
                    earliest_lap2_start = ts2 if earliest_lap2_start is None else min(earliest_lap2_start, ts2)

        self.avg_lap_sec = float(sorted(all_valid_durs)[len(all_valid_durs) // 2]) if all_valid_durs else 90.0
        meta_start = _parse_iso_ts(bundle["meta"].get("date_start")) or 0.0
        est_race_t0 = (
            (earliest_lap2_start - self.avg_lap_sec * 1.06)
            if earliest_lap2_start is not None
            else meta_start
        )

        # Build monotonic `(timestamp, continuous_lap_progress)` knots per driver
        raw_knots_by_code: Dict[str, List[Tuple[float, float]]] = {}
        self._drv_lap_meta: Dict[str, Dict[int, Dict[str, Any]]] = {}
        self._drv_end_ts: Dict[str, float] = {}
        self._drv_pit_windows: Dict[str, List[Tuple[float, float]]] = {}
        self._drv_retired: Set[str] = set()

        dnf_nums = {
            int(r["driver_number"])
            for r in bundle["session_result"]
            if r.get("driver_number") is not None and (r.get("dnf") or r.get("dns") or r.get("dsq"))
        }

        global_t_min = math.inf
        global_t_max = -math.inf

        for num, d_info in bundle["drivers_by_num"].items():
            code = d_info["code"]
            d_laps = sorted(laps_by_num.get(num, []), key=lambda r: int(r.get("lap_number") or 0))
            if not d_laps:
                continue

            knots: List[Tuple[float, float]] = []
            lap_meta_map: Dict[int, Dict[str, Any]] = {}
            prev_end_ts: Optional[float] = None

            for idx, lrow in enumerate(d_laps):
                ln = int(lrow["lap_number"])
                if ln < 1:
                    continue
                t_start = _parse_iso_ts(lrow.get("date_start"))
                dur = float(lrow["lap_duration"]) if lrow.get("lap_duration") is not None else None
                s1 = float(lrow["duration_sector_1"]) if lrow.get("duration_sector_1") is not None else None
                s2 = float(lrow["duration_sector_2"]) if lrow.get("duration_sector_2") is not None else None
                s3 = float(lrow["duration_sector_3"]) if lrow.get("duration_sector_3") is not None else None

                if dur is None and s1 and s2 and s3:
                    dur = s1 + s2 + s3

                # Backfill Lap 1 start timestamp when OpenF1 leaves Lap 1 `date_start` null
                if t_start is None:
                    if prev_end_ts is not None:
                        t_start = prev_end_ts
                    elif idx + 1 < len(d_laps) and d_laps[idx + 1].get("date_start"):
                        next_ts = _parse_iso_ts(d_laps[idx + 1]["date_start"])
                        if next_ts is not None:
                            t_start = next_ts - (dur or self.avg_lap_sec * 1.06)
                    if t_start is None:
                        t_start = est_race_t0 + (ln - 1) * self.avg_lap_sec

                if dur is None or dur <= 0:
                    if idx + 1 < len(d_laps) and d_laps[idx + 1].get("date_start"):
                        next_ts = _parse_iso_ts(d_laps[idx + 1]["date_start"])
                        if next_ts is not None and next_ts > t_start:
                            dur = next_ts - t_start
                    if dur is None or dur <= 0:
                        dur = self.avg_lap_sec

                t_end = t_start + dur
                prev_end_ts = t_end

                base_prog = float(ln - 1)
                knots.append((t_start, base_prog))
                if s1 and 0 < s1 < dur:
                    tau1 = min(0.92, max(0.08, s1 / dur))
                    knots.append((t_start + s1, base_prog + tau1))
                if s1 and s2 and 0 < (s1 + s2) < dur:
                    tau2 = min(0.97, max(0.18, (s1 + s2) / dur))
                    knots.append((t_start + s1 + s2, base_prog + tau2))
                knots.append((t_end, float(ln)))

                comp, tyre_life, _ = comp_lookup.get((num, ln), ("MEDIUM", ln, 1))
                lap_meta_map[ln] = {
                    "compound": comp,
                    "tyre_life": tyre_life,
                    "lap_str": _format_lap_seconds(float(lrow["lap_duration"])) if lrow.get("lap_duration") else None,
                    "best_sec": float(lrow["lap_duration"]) if lrow.get("lap_duration") else None,
                }

            if len(knots) < 2:
                continue

            # Enforce strict monotonicity on timestamps and lap progress
            knots.sort(key=lambda k: k[0])
            clean_t = [knots[0][0]]
            clean_p = [knots[0][1]]
            for tk, pk in knots[1:]:
                if tk > clean_t[-1] + 0.02:
                    clean_t.append(tk)
                    clean_p.append(max(clean_p[-1], pk))
                else:
                    clean_p[-1] = max(clean_p[-1], pk)

            raw_knots_by_code[code] = list(zip(clean_t, clean_p))
            self._drv_lap_meta[code] = lap_meta_map
            self._drv_end_ts[code] = clean_t[-1]
            self._drv_pit_windows[code] = pit_windows_by_num.get(num, [])
            max_completed = int(clean_p[-1])
            if num in dnf_nums or (self.is_race_like and max_completed < max(1, self.total_laps - 3)):
                self._drv_retired.add(code)

            global_t_min = min(global_t_min, clean_t[0])
            global_t_max = max(global_t_max, clean_t[-1])

        if not raw_knots_by_code or not math.isfinite(global_t_min):
            raise ValueError("Insufficient lap timestamps to build replay stream.")

        self.dt = 0.5
        self.t_start = float(global_t_min)
        self.t_end = float(max(global_t_min + 10.0, global_t_max))
        self.t_grid = np.arange(self.t_start, self.t_end + self.dt, self.dt, dtype=np.float64)
        self.num_frames = len(self.t_grid)
        self.duration_seconds = max(0.0, self.t_end - self.t_start)

        # Precompute vectorized continuous progress arrays per driver across `t_grid`
        self._drv_progress: Dict[str, np.ndarray] = {}
        self._lap_start_frame: Dict[int, int] = {1: 0}

        max_prog_grid = np.zeros(self.num_frames, dtype=np.float64)
        for code, kp in raw_knots_by_code.items():
            kt = np.array([x[0] for x in kp], dtype=np.float64)
            kv = np.array([x[1] for x in kp], dtype=np.float64)
            prog_arr = np.interp(self.t_grid, kt, kv)
            self._drv_progress[code] = prog_arr
            max_prog_grid = np.maximum(max_prog_grid, prog_arr)

        for lap_n in range(1, self.total_laps + 1):
            idxs = np.where(max_prog_grid >= float(lap_n - 1))[0]
            self._lap_start_frame[lap_n] = int(idxs[0]) if len(idxs) > 0 else 0

    def _build_events_and_track_status(self, bundle: Dict[str, Any]) -> None:
        self.events: List[Dict[str, Any]] = []
        status_times = [0.0]
        status_snaps: List[Dict[str, Any]] = [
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

        active_sectors: Set[int] = set()
        double_sectors: Set[int] = set()
        active_turns: Set[int] = set()
        full_mode = "GREEN"
        green_seq = 0
        num_corners = len(self.track_shape.get("corners", []))

        rc_sorted = sorted(
            bundle["race_control"],
            key=lambda r: _parse_iso_ts(r.get("date")) or 0.0,
        )

        for rc in rc_sorted:
            ts = _parse_iso_ts(rc.get("date"))
            if ts is None:
                continue
            msg = str(rc.get("message") or "").strip()
            msg_up = msg.upper()
            flag = str(rc.get("flag") or "").upper()
            cat = str(rc.get("category") or "")
            lap_n = int(rc["lap_number"]) if rc.get("lap_number") is not None else None
            sec_num = int(rc["sector"]) if rc.get("sector") is not None and str(rc.get("sector")).isdigit() else None

            if msg:
                self.events.append(
                    {
                        "lap": lap_n,
                        "time": round(max(0.0, ts - self.t_start), 1),
                        "category": cat or "Info",
                        "flag": flag or None,
                        "message": msg,
                    }
                )

            # Parse Turn numbers mentioned in message (e.g. "TURN 4", "TURNS 1 AND 2")
            mentioned_turns = [
                int(m)
                for m in re.findall(r"\bTURN(?:S)?\s+(\d{1,2})", msg_up)
                if 1 <= int(m) <= max(24, num_corners)
            ]

            changed = False
            if "RED FLAG" in msg_up or flag == "RED":
                full_mode = "RED"
                active_sectors.clear()
                double_sectors.clear()
                active_turns.clear()
                changed = True
            elif "VIRTUAL SAFETY CAR" in msg_up or "VSC DEPLOYED" in msg_up:
                if "ENDING" not in msg_up and "ENDED" not in msg_up:
                    full_mode = "VSC"
                    changed = True
            elif "SAFETY CAR DEPLOYED" in msg_up or (cat == "SafetyCar" and "IN THIS LAP" not in msg_up and "ENDED" not in msg_up):
                full_mode = "SC"
                changed = True
            elif "YELLOW" in flag or "YELLOW" in msg_up:
                is_double = "DOUBLE" in flag or "DOUBLE" in msg_up
                if sec_num and 1 <= sec_num <= 18:
                    active_sectors.add(sec_num)
                    if is_double:
                        double_sectors.add(sec_num)
                    changed = True
                if mentioned_turns:
                    active_turns.update(mentioned_turns)
                    changed = True
                if not sec_num and not mentioned_turns:
                    full_mode = "DOUBLE_YELLOW" if is_double else "YELLOW"
                    changed = True
            elif (
                flag in ("GREEN", "CLEAR")
                or "TRACK CLEAR" in msg_up
                or "CLEAR IN TRACK SECTOR" in msg_up
                or "SAFETY CAR IN" in msg_up
                or "VSC ENDED" in msg_up
            ):
                was_caution = bool(full_mode != "GREEN" or active_sectors or active_turns)
                if sec_num and sec_num in active_sectors:
                    active_sectors.discard(sec_num)
                    double_sectors.discard(sec_num)
                    for tn in mentioned_turns:
                        active_turns.discard(tn)
                else:
                    full_mode = "GREEN"
                    active_sectors.clear()
                    double_sectors.clear()
                    active_turns.clear()

                if was_caution and full_mode == "GREEN" and not active_sectors and not active_turns:
                    green_seq += 1
                changed = True

            if changed:
                if full_mode != "GREEN":
                    label_map = {
                        "RED": "Red Flag",
                        "SC": "Safety Car",
                        "VSC": "Virtual Safety Car",
                        "DOUBLE_YELLOW": "Double Yellow",
                        "YELLOW": "Yellow Flag",
                    }
                    snap = {
                        "code": full_mode,
                        "label": label_map.get(full_mode, full_mode),
                        "scope": "full",
                        "sectors": [],
                        "double_sectors": [],
                        "turns": [],
                        "green_seq": green_seq,
                    }
                elif active_turns:
                    t_sorted = sorted(active_turns)
                    snap = {
                        "code": "DOUBLE_YELLOW" if double_sectors else "YELLOW",
                        "label": f"Yellow Turn {', '.join(map(str, t_sorted))}",
                        "scope": "turn",
                        "sectors": sorted(active_sectors),
                        "double_sectors": sorted(double_sectors),
                        "turns": t_sorted,
                        "green_seq": green_seq,
                    }
                elif active_sectors:
                    s_sorted = sorted(active_sectors)
                    snap = {
                        "code": "DOUBLE_YELLOW" if double_sectors else "YELLOW",
                        "label": f"Yellow Sector {', '.join(map(str, s_sorted))}",
                        "scope": "sector",
                        "sectors": s_sorted,
                        "double_sectors": sorted(double_sectors),
                        "turns": [],
                        "green_seq": green_seq,
                    }
                else:
                    snap = {
                        "code": "GREEN",
                        "label": "Track Clear",
                        "scope": "none",
                        "sectors": [],
                        "double_sectors": [],
                        "turns": [],
                        "green_seq": green_seq,
                    }

                rel_t = max(0.0, ts - self.t_start)
                status_times.append(rel_t)
                status_snaps.append(snap)

        self._status_times = np.array(status_times, dtype=np.float64)
        self._status_snaps = status_snaps

    def frame_index_for_lap(self, target_lap: int) -> int:
        clamped = max(1, min(self.total_laps, int(target_lap)))
        return self._lap_start_frame.get(clamped, 0)

    def _get_status_at(self, elapsed: float) -> Dict[str, Any]:
        idx = int(np.searchsorted(self._status_times, elapsed, side="right")) - 1
        idx = max(0, min(len(self._status_snaps) - 1, idx))
        return self._status_snaps[idx]

    def get_frame(self, idx: int) -> Dict[str, Any]:
        idx = max(0, min(self.num_frames - 1, int(idx)))
        t_abs = float(self.t_grid[idx])
        elapsed = max(0.0, t_abs - self.t_start)
        n_spline = len(self._spline_x)

        entries = []
        for code, prog_arr in self._drv_progress.items():
            d_info = self.driver_map[code]
            prog = float(prog_arr[idx])
            completed_laps = int(math.floor(prog))
            current_lap = min(self.total_laps, max(1, completed_laps + 1))
            frac = max(0.0, min(0.9999, prog - math.floor(prog)))

            # Map fractional lap time through circuit's realistic speed-modulated arc-length curve
            arc_s = float(np.interp(frac, self._ref_tau, self._ref_s))
            f_idx = (arc_s * n_spline) % n_spline
            i0 = int(math.floor(f_idx)) % n_spline
            i1 = (i0 + 1) % n_spline
            alpha = f_idx - math.floor(f_idx)

            x_val = (1.0 - alpha) * float(self._spline_x[i0]) + alpha * float(self._spline_x[i1])
            y_val = (1.0 - alpha) * float(self._spline_y[i0]) + alpha * float(self._spline_y[i1])

            end_ts = self._drv_end_ts.get(code, self.t_end)
            is_out = (code in self._drv_retired) and (t_abs > end_ts + 3.0)
            in_pit = (not is_out) and any(p0 <= t_abs <= p1 for p0, p1 in self._drv_pit_windows.get(code, []))
            status = "OUT" if is_out else ("PIT" if in_pit else "TRACK")

            lap_meta_map = self._drv_lap_meta.get(code, {})
            cur_meta = lap_meta_map.get(current_lap) or lap_meta_map.get(max(1, completed_laps)) or {}
            prev_meta = lap_meta_map.get(max(1, completed_laps)) or {}

            # Best lap up to current point for non-race practice/qualifying sessions
            best_so_far = None
            if not self.is_race_like:
                cands = [
                    m["best_sec"]
                    for ln, m in lap_meta_map.items()
                    if ln <= completed_laps and m.get("best_sec")
                ]
                if cands:
                    best_so_far = min(cands)

            entries.append(
                {
                    "driver": code,
                    "full_name": d_info["full_name"],
                    "team": d_info["team"],
                    "color": d_info["color"],
                    "number": int(d_info["number"]) if str(d_info["number"]).isdigit() else None,
                    "headshot_url": d_info["headshot_url"],
                    "x": round(x_val, 2),
                    "y": round(y_val, 2),
                    "lap": current_lap,
                    "compound": cur_meta.get("compound", "MEDIUM"),
                    "tyre_life": cur_meta.get("tyre_life", 1),
                    "last_lap": prev_meta.get("lap_str"),
                    "status": status,
                    "_prog": prog,
                    "_is_out": 1 if is_out else 0,
                    "_best_sec": best_so_far,
                }
            )

        if self.is_race_like:
            entries.sort(key=lambda e: (e["_is_out"], -e["_prog"]))
            leader_prog = entries[0]["_prog"] if entries else 0.0
            for rank_i, e in enumerate(entries):
                e["position"] = rank_i + 1
                if e["status"] == "OUT":
                    e["gap"] = "OUT"
                elif rank_i == 0:
                    e["gap"] = "LEADER"
                else:
                    delta_laps = max(0.0, leader_prog - e["_prog"])
                    if delta_laps >= 1.0:
                        e["gap"] = f"+{int(delta_laps)}L"
                    else:
                        gap_sec = delta_laps * self.avg_lap_sec
                        e["gap"] = "PIT" if e["status"] == "PIT" else f"+{gap_sec:.3f}s"
        else:
            entries.sort(
                key=lambda e: (
                    0 if e["_best_sec"] is not None else 1,
                    e["_best_sec"] if e["_best_sec"] is not None else math.inf,
                    -e["_prog"],
                )
            )
            best_ref = entries[0]["_best_sec"] if entries and entries[0]["_best_sec"] else None
            for rank_i, e in enumerate(entries):
                e["position"] = rank_i + 1
                if e["_best_sec"] is None:
                    e["gap"] = "PIT" if e["status"] == "PIT" else "No Time"
                elif rank_i == 0:
                    e["gap"] = _format_lap_seconds(e["_best_sec"]) or "LEADER"
                else:
                    e["gap"] = f"+{max(0.0, e['_best_sec'] - (best_ref or 0.0)):.3f}s"

        public_positions = [
            {k: v for k, v in e.items() if not k.startswith("_")}
            for e in entries
        ]

        race_lap = entries[0]["lap"] if entries else 1
        hrs = int(elapsed // 3600)
        mins = int((elapsed % 3600) // 60)
        secs = int(elapsed % 60)
        clock_str = f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"

        return {
            "frame_index": idx,
            "total_frames": self.num_frames,
            "session_time": round(elapsed, 2),
            "elapsed_seconds": round(elapsed, 1),
            "clock": clock_str,
            "lap": race_lap,
            "total_laps": self.total_laps,
            "track_status": self._get_status_at(elapsed),
            "positions": public_positions,
        }


def get_openf1_replay_timeline(
    year: int,
    event: str,
    session_type: str = "R",
    progress_cb: Optional[Callable[[str, str], None]] = None,
) -> OpenF1ReplayTimeline:
    sess_meta = resolve_openf1_session(year, event, session_type)
    sk = int(sess_meta["session_key"])

    with _cache_lock:
        if sk in _replay_cache:
            _replay_cache.move_to_end(sk)
            return _replay_cache[sk]

    timeline = OpenF1ReplayTimeline(year, event, session_type, progress_cb=progress_cb)
    with _cache_lock:
        _replay_cache[sk] = timeline
        _replay_cache.move_to_end(sk)
        while len(_replay_cache) > _MAX_REPLAYS:
            _replay_cache.popitem(last=False)
    return timeline


def get_openf1_race_replay_data(year: int, event: str, session_type: str = "R") -> Dict[str, Any]:
    """Schema-identical OpenF1 fallback for `/api/race-replay/data`."""
    b = get_session_bundle(year, event, session_type)
    tl = get_openf1_replay_timeline(year, event, session_type)
    comp_lookup = _build_driver_lap_compound_lookup(b)
    pit_set = {
        (int(p["driver_number"]), int(p["lap_number"]))
        for p in b["pit"]
        if p.get("driver_number") is not None and p.get("lap_number") is not None
    }

    laps_data: Dict[int, Dict[str, Any]] = {ln: {} for ln in range(1, tl.total_laps + 1)}
    for lrow in b["laps"]:
        dn = lrow.get("driver_number")
        ln = lrow.get("lap_number")
        if dn is None or ln is None:
            continue
        num = int(dn)
        lap_n = int(ln)
        if lap_n < 1 or lap_n > tl.total_laps:
            continue
        d_info = b["drivers_by_num"].get(num)
        if not d_info:
            continue
        code = d_info["code"]
        dur = float(lrow["lap_duration"]) if lrow.get("lap_duration") is not None else None
        comp, tyre_life, stint_num = comp_lookup.get((num, lap_n), (None, None, None))
        s1 = round(float(lrow["duration_sector_1"]), 3) if lrow.get("duration_sector_1") is not None else None
        s2 = round(float(lrow["duration_sector_2"]), 3) if lrow.get("duration_sector_2") is not None else None
        s3 = round(float(lrow["duration_sector_3"]), 3) if lrow.get("duration_sector_3") is not None else None

        laps_data[lap_n][code] = {
            "position": None,
            "lap_time": _format_lap_seconds(dur),
            "lap_time_seconds": round(dur, 3) if dur is not None else None,
            "compound": comp,
            "tyre_life": tyre_life,
            "stint": stint_num,
            "pitted": (num, lap_n) in pit_set,
            "sector_1": s1,
            "sector_2": s2,
            "sector_3": s3,
            "gap_to_leader": None,
        }

    return {
        "total_laps": tl.total_laps,
        "drivers": tl.drivers,
        "laps": laps_data,
        "events": tl.events,
    }
