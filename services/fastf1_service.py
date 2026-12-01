import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Dict, Any, Tuple
import fastf1

if not os.path.exists("fastf1_cache"):
    os.makedirs("fastf1_cache")
fastf1.Cache.enable_cache("fastf1_cache")

logger = logging.getLogger("f1.fastf1")


class FastF1Service:
    """
    Thread-safe FastF1 session & schedule cache.

    Consolidates cache entries per (year, event, session) instead of splitting
    by boolean flags, and uses per-session locks so loading one session never
    blocks unrelated API endpoints.
    """

    MAX_CACHED_SESSIONS = 6
    _session_cache: "OrderedDict[Tuple[int, str, str], Dict[str, Any]]" = OrderedDict()
    _schedule_cache: Dict[int, Any] = {}
    _meta_lock = threading.Lock()
    _session_locks: Dict[Tuple[int, str, str], threading.Lock] = {}

    @classmethod
    def _get_session_lock(cls, key: Tuple[int, str, str]) -> threading.Lock:
        with cls._meta_lock:
            if key not in cls._session_locks:
                cls._session_locks[key] = threading.Lock()
            return cls._session_locks[key]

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
            cls._schedule_cache[year] = schedule
        return schedule
