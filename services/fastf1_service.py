import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Dict, Any, List, Tuple
import fastf1

_IS_CLOUD_RUN = bool(os.getenv("K_SERVICE"))
_DEFAULT_CACHE_DIR = (
    os.path.join(tempfile.gettempdir(), "fastf1_cache") if _IS_CLOUD_RUN else "fastf1_cache"
)
FASTF1_CACHE_DIR = os.getenv("FASTF1_CACHE_DIR", _DEFAULT_CACHE_DIR)
os.makedirs(FASTF1_CACHE_DIR, mode=0o700, exist_ok=True)
fastf1.Cache.enable_cache(FASTF1_CACHE_DIR)

logger = logging.getLogger("f1.fastf1")


class FastF1Service:
    """
    Thread-safe FastF1 session & schedule cache with Cloud Run memory/tmpfs protection.

    - Bounds in-memory cached sessions (`FASTF1_MAX_MEM_SESSIONS`, default 2 on Cloud Run)
    - Enforces a disk/tmpfs quota (`FASTF1_MAX_CACHE_MB`, default 350 MB on Cloud Run)
      by evicting oldest cache files so `/tmp` never triggers container OOM kills.
    """

    MAX_CACHED_SESSIONS = int(
        os.getenv("FASTF1_MAX_MEM_SESSIONS", "2" if _IS_CLOUD_RUN else "6")
    )
    MAX_CACHE_MB = int(
        os.getenv("FASTF1_MAX_CACHE_MB", "350" if _IS_CLOUD_RUN else "4096")
    )

    _session_cache: "OrderedDict[Tuple[int, str, str], Dict[str, Any]]" = OrderedDict()
    _schedule_cache: Dict[int, Any] = {}
    _meta_lock = threading.Lock()
    _session_locks: Dict[Tuple[int, str, str], threading.Lock] = {}

    @classmethod
    def _get_session_lock(cls, key: Tuple[int, str, str]) -> threading.Lock:
        with cls._meta_lock:
            if key not in cls._session_locks:
                # Prevent unbounded lock dictionary growth from distinct queries
                if len(cls._session_locks) > 128:
                    cls._session_locks.clear()
                cls._session_locks[key] = threading.Lock()
            return cls._session_locks[key]

    @classmethod
    def _enforce_cache_disk_budget(cls) -> None:
        max_bytes = cls.MAX_CACHE_MB * 1024 * 1024
        if max_bytes <= 0 or not os.path.isdir(FASTF1_CACHE_DIR):
            return

        files: List[Tuple[float, int, str]] = []
        total_bytes = 0
        try:
            for root, _, filenames in os.walk(FASTF1_CACHE_DIR):
                for fname in filenames:
                    fpath = os.path.join(root, fname)
                    try:
                        st = os.stat(fpath)
                        total_bytes += st.st_size
                        files.append((st.st_mtime, st.st_size, fpath))
                    except OSError:
                        continue

            if total_bytes <= max_bytes:
                return

            # Evict oldest cached files until below 80% of budget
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
                "Pruned %d old FastF1 cache files (remaining=%.1f MB)",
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
        norm_key = (int(year), str(event).strip(), str(session).strip().upper())

        with cls._meta_lock:
            entry = cls._session_cache.get(norm_key)
            if entry is not None and (not with_telemetry or entry["telemetry"]):
                cls._session_cache.move_to_end(norm_key)
                return entry["session"]

        session_lock = cls._get_session_lock(norm_key)
        with session_lock:
            with cls._meta_lock:
                entry = cls._session_cache.get(norm_key)
                if entry is not None and (not with_telemetry or entry["telemetry"]):
                    cls._session_cache.move_to_end(norm_key)
                    return entry["session"]

            t0 = time.perf_counter()
            logger.info(
                "Loading FastF1 session: %s %s [%s] (telemetry=%s)",
                year,
                event,
                norm_key[2],
                with_telemetry,
            )

            sess = fastf1.get_session(int(year), event, session)
            sess.load(
                laps=True,
                telemetry=with_telemetry,
                weather=True,
                messages=True,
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
    def get_schedule(cls, year: int):
        year = int(year)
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
