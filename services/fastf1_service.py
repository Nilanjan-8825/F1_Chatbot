import gc
import logging
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Dict, Any, List, Tuple
import fastf1

_IS_CLOUD_RUN = bool(os.getenv("K_SERVICE"))
_TRY_CLOUD_LIVETIMING = os.getenv("FASTF1_TRY_CLOUD_LIVETIMING", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)
_DEFAULT_CACHE_DIR = (
    os.path.join(tempfile.gettempdir(), "fastf1_cache") if _IS_CLOUD_RUN else "fastf1_cache"
)
FASTF1_CACHE_DIR = os.getenv("FASTF1_CACHE_DIR", _DEFAULT_CACHE_DIR)
os.makedirs(FASTF1_CACHE_DIR, mode=0o700, exist_ok=True)
fastf1.Cache.enable_cache(FASTF1_CACHE_DIR)

logger = logging.getLogger("f1.fastf1")

_EVENT_TYPO_FIXES: Tuple[Tuple[str, str], ...] = (
    (r"\babu\s+dabhi\b", "Abu Dhabi"),
    (r"\bsao\s+paolo\b", "São Paulo"),
    (r"\bazerbajian\b", "Azerbaijan"),
)


def normalize_event_name(event: str) -> str:
    cleaned = str(event or "").strip()
    for pat, repl in _EVENT_TYPO_FIXES:
        cleaned = re.sub(pat, repl, cleaned, flags=re.IGNORECASE)
    return cleaned


class FastF1LiveTimingUnavailableError(RuntimeError):
    """Raised when `livetiming.formula1.com` streams are blocked on cloud hosts so callers fall back to OpenF1."""


class FastF1Service:
    """
    Thread-safe FastF1 session & schedule cache hardened for serverless Cloud Run.

    - Serializes all FastF1 HTTP/SQLite cache operations behind `_fastf1_io_lock`
      because FastF1's global `requests_cache.CachedSession` (SQLite) is not
      thread-safe across concurrent `sess.load()` calls (e.g., Qualifying + Race
      loading simultaneously on a cold container).
    - Bounds in-memory cached sessions (`FASTF1_MAX_MEM_SESSIONS`, default 2 on Cloud Run)
      and `/tmp` disk cache (`FASTF1_MAX_CACHE_MB`, default 450 MB on Cloud Run).
    """

    MAX_CACHED_SESSIONS = int(
        os.getenv("FASTF1_MAX_MEM_SESSIONS", "2" if _IS_CLOUD_RUN else "6")
    )
    MAX_CACHE_MB = int(
        os.getenv("FASTF1_MAX_CACHE_MB", "450" if _IS_CLOUD_RUN else "4096")
    )

    _session_cache: "OrderedDict[Tuple[int, str, str], Dict[str, Any]]" = OrderedDict()
    _results_cache: "OrderedDict[Tuple[int, str, str], Any]" = OrderedDict()
    _schedule_cache: Dict[int, Any] = {}
    _livetiming_blocked_until: float = 0.0
    _meta_lock = threading.Lock()
    # Global FastF1 I/O lock protecting FastF1's shared SQLite CachedSession & pickle cache
    _fastf1_io_lock = threading.Lock()

    @staticmethod
    def has_loaded_laps(sess: Any) -> bool:
        try:
            laps = sess.laps
            return laps is not None and not laps.empty
        except Exception:
            return False

    @classmethod
    def _enforce_cache_disk_budget(cls) -> None:
        """Must be called while holding `_fastf1_io_lock` so active reads are never unlinked."""
        max_bytes = cls.MAX_CACHE_MB * 1024 * 1024
        if max_bytes <= 0 or not os.path.isdir(FASTF1_CACHE_DIR):
            return

        files: List[Tuple[float, int, str]] = []
        total_bytes = 0
        try:
            for root, _, filenames in os.walk(FASTF1_CACHE_DIR):
                for fname in filenames:
                    # Never unlink the active SQLite HTTP cache database file mid-process
                    if "sqlite" in fname.lower():
                        continue
                    fpath = os.path.join(root, fname)
                    try:
                        st = os.stat(fpath)
                        total_bytes += st.st_size
                        files.append((st.st_mtime, st.st_size, fpath))
                    except OSError:
                        continue

            if total_bytes <= max_bytes:
                return

            target_bytes = int(max_bytes * 0.8)
            files.sort(key=lambda item: item[0])
            evicted = 0
            for _, fsize, fpath in files:
                if total_bytes <= target_bytes:
                    break
                try:
                    os.unlink(fpath)
                    total_bytes -= fsize
                    evicted += 1
                except OSError:
                    continue
            logger.info(
                "Pruned %d old FastF1 pickle cache files (remaining=%.1f MB)",
                evicted,
                total_bytes / (1024 * 1024),
            )
        except Exception as exc:
            logger.warning("FastF1 cache budget check warning: %s", exc)

    @classmethod
    def get_session(
        cls,
        year: int,
        event: str,
        session: str,
        with_telemetry: bool = False,
        with_weather: bool = False,
        with_messages: bool = False,
    ):
        event = normalize_event_name(event)
        norm_key = (int(year), event, str(session).strip().upper())

        with cls._meta_lock:
            entry = cls._session_cache.get(norm_key)
            if entry is not None and (not with_telemetry or entry["telemetry"]):
                cls._session_cache.move_to_end(norm_key)
                return entry["session"]

        # Fast-path on Cloud Run: `livetiming.formula1.com` blocks GCP datacenter ASNs with HTTP 403,
        # which otherwise wastes ~5.4s per session retrying 7 streams. Skip straight to OpenF1 unless
        # `FASTF1_TRY_CLOUD_LIVETIMING=true` is explicitly enabled.
        if _IS_CLOUD_RUN and (not _TRY_CLOUD_LIVETIMING or time.monotonic() < cls._livetiming_blocked_until):
            raise FastF1LiveTimingUnavailableError(
                f"FastF1 live-timing bypassed on Cloud Run for {year} {event} [{norm_key[2]}]; using OpenF1."
            )

        with cls._fastf1_io_lock:
            with cls._meta_lock:
                entry = cls._session_cache.get(norm_key)
                if entry is not None and (not with_telemetry or entry["telemetry"]):
                    cls._session_cache.move_to_end(norm_key)
                    return entry["session"]
                if _IS_CLOUD_RUN and time.monotonic() < cls._livetiming_blocked_until:
                    raise FastF1LiveTimingUnavailableError(
                        f"FastF1 live-timing circuit-open on Cloud Run for {year} {event} [{norm_key[2]}]."
                    )
                # Free prior non-telemetry session entry before loading heavy telemetry
                if entry is not None and with_telemetry and not entry["telemetry"]:
                    cls._session_cache.pop(norm_key, None)
                    del entry
                    gc.collect()

            t0 = time.perf_counter()
            logger.info(
                "Loading FastF1 session: %s %s [%s] (telemetry=%s)",
                year,
                event,
                norm_key[2],
                with_telemetry,
            )

            last_err = None
            sess = None
            attempts = (1,) if _IS_CLOUD_RUN else (1, 2)
            for attempt in attempts:
                try:
                    sess = fastf1.get_session(int(year), event, session)
                    sess.load(
                        laps=True,
                        telemetry=with_telemetry,
                        weather=True,
                        messages=True,
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    logger.warning(
                        "FastF1 load attempt %d failed for %s %s [%s]: %s",
                        attempt,
                        year,
                        event,
                        norm_key[2],
                        exc,
                    )
                    if attempt == 1 and len(attempts) > 1:
                        time.sleep(0.8)

            if last_err is not None or sess is None:
                raise last_err or RuntimeError("Failed to load FastF1 session.")

            if not cls.has_loaded_laps(sess):
                if _IS_CLOUD_RUN:
                    cls._livetiming_blocked_until = time.monotonic() + 1800.0
                    logger.warning(
                        "FastF1 live-timing streams unavailable on Cloud Run for %s %s [%s]; tripping 30m OpenF1 circuit breaker.",
                        year,
                        event,
                        norm_key[2],
                    )
                raise FastF1LiveTimingUnavailableError(
                    f"FastF1 lap streams did not load for {year} {event} [{norm_key[2]}]."
                )

            elapsed = time.perf_counter() - t0
            logger.info(
                "Loaded FastF1 session: %s %s [%s] in %.2fs",
                year,
                event,
                norm_key[2],
                elapsed,
            )

            with cls._meta_lock:
                cls._session_cache[norm_key] = {
                    "session": sess,
                    "telemetry": bool(with_telemetry),
                }
                cls._session_cache.move_to_end(norm_key)
                while len(cls._session_cache) > cls.MAX_CACHED_SESSIONS:
                    cls._session_cache.popitem(last=False)

            cls._enforce_cache_disk_budget()
            return sess

    @classmethod
    def get_ergast_results(cls, year: int, event: str, session: str):
        """
        Load ONLY official Ergast/Jolpica session classification (`laps=False, telemetry=False`).
        Completes in ~0.2s on Cloud Run because `api.jolpi.ca` does not block cloud IPs.
        """
        event = normalize_event_name(event)
        norm_key = (int(year), event, str(session).strip().upper())

        with cls._meta_lock:
            if norm_key in cls._session_cache:
                cached_sess = cls._session_cache[norm_key]["session"]
                try:
                    if cached_sess.results is not None and not cached_sess.results.empty:
                        return cached_sess.results
                except Exception:
                    pass
            if norm_key in cls._results_cache:
                cls._results_cache.move_to_end(norm_key)
                return cls._results_cache[norm_key]

        with cls._fastf1_io_lock:
            with cls._meta_lock:
                if norm_key in cls._results_cache:
                    cls._results_cache.move_to_end(norm_key)
                    return cls._results_cache[norm_key]

            sess = fastf1.get_session(int(year), event, session)
            sess.load(laps=False, telemetry=False, weather=False, messages=False)
            results = getattr(sess, "results", None)
            if results is not None and not results.empty:
                with cls._meta_lock:
                    cls._results_cache[norm_key] = results
                    cls._results_cache.move_to_end(norm_key)
                    while len(cls._results_cache) > 16:
                        cls._results_cache.popitem(last=False)
            return results

    @classmethod
    def get_schedule(cls, year: int):
        year = int(year)
        with cls._meta_lock:
            if year in cls._schedule_cache:
                return cls._schedule_cache[year]

        with cls._fastf1_io_lock:
            with cls._meta_lock:
                if year in cls._schedule_cache:
                    return cls._schedule_cache[year]

            logger.info("Fetching FastF1 season schedule for %s", year)
            schedule = fastf1.get_event_schedule(year)
            with cls._meta_lock:
                if len(cls._schedule_cache) > 16:
                    cls._schedule_cache.clear()
                cls._schedule_cache[year] = schedule
            return schedule
