"""
Centralized API Security, Rate Limiting, Input Validation & Caching Utilities.

Designed for serverless Cloud Run deployment:
- Privacy-preserving hashed client IP fingerprinting (never logs or stores raw IPs)
- Multi-tier sliding-window rate limiting + daily Gemini budget circuit breaker
- Active concurrency caps for LLM streams and Replay WebSockets
- Strict Formula 1 domain input validation
- HTTP security headers, request body size cap, and internal error masking
"""

import collections
import hashlib
import logging
import os
import re
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from fastapi import HTTPException, Request, WebSocket
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

logger = logging.getLogger("f1.security")

IS_PRODUCTION: bool = (
    bool(os.getenv("K_SERVICE"))
    or os.getenv("ENV", "development").strip().lower() == "production"
)
TRUST_PROXY_HEADERS: bool = (
    bool(os.getenv("K_SERVICE"))
    or os.getenv("TRUST_PROXY_HEADERS", "false").strip().lower() in ("1", "true", "yes")
)

# Configurable security & cost-protection thresholds
MAX_REQUEST_BODY_BYTES: int = int(os.getenv("MAX_REQUEST_BODY_BYTES", "65536"))  # 64 KB
RATE_LIMIT_API_PER_MIN: int = int(os.getenv("RATE_LIMIT_API_PER_MIN", "90"))
RATE_LIMIT_CHAT_PER_MIN: int = int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "8"))
RATE_LIMIT_CHAT_PER_HOUR: int = int(os.getenv("RATE_LIMIT_CHAT_PER_HOUR", "40"))
GLOBAL_CHAT_DAILY_LIMIT: int = int(os.getenv("GLOBAL_CHAT_DAILY_LIMIT", "500"))

MAX_CONCURRENT_CHAT_PER_IP: int = int(os.getenv("MAX_CONCURRENT_CHAT_PER_IP", "2"))
MAX_CONCURRENT_CHAT_GLOBAL: int = int(os.getenv("MAX_CONCURRENT_CHAT_GLOBAL", "12"))
MAX_WS_PER_IP: int = int(os.getenv("MAX_WS_PER_IP", "3"))
MAX_WS_GLOBAL: int = int(os.getenv("MAX_WS_GLOBAL", "30"))
MAX_WS_DURATION_SECONDS: float = float(os.getenv("MAX_WS_DURATION_SECONDS", "1200"))  # 20 min
MAX_WS_MESSAGE_BYTES: int = 256

MIN_F1_YEAR = 2018
MAX_F1_YEAR = 2026

VALID_SESSIONS = {
    "FP1",
    "FP2",
    "FP3",
    "Q",
    "SQ",
    "S",
    "R",
    "RACE",
    "QUALIFYING",
    "SPRINT",
    "SPRINT QUALIFYING",
    "SPRINT SHOOTOUT",
}

_EVENT_SAFE_RE = re.compile(r"^[\w\s\-'.,()À-ÿ]{1,80}$", re.UNICODE)
_DRIVER_CODE_RE = re.compile(r"^[A-Za-z0-9]{2,4}$")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Ephemeral per-boot random salt so visitor IP addresses are never stored in memory
_PROCESS_IP_SALT = secrets.token_hex(16)


def get_allowed_origins() -> List[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip().strip('"').strip("'")
    if raw:
        return [o.strip().rstrip("/") for o in re.split(r"[,\s;|]+", raw) if o.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ]


def is_origin_allowed(origin: Optional[str]) -> bool:
    allowed = get_allowed_origins()
    if "*" in allowed and not IS_PRODUCTION:
        return True
    if not origin:
        # Allow non-browser local dev tools only outside production
        return not IS_PRODUCTION
    clean_origin = origin.strip().rstrip("/")
    return clean_origin in allowed


def _extract_raw_ip(headers: Any, client_obj: Any) -> str:
    if TRUST_PROXY_HEADERS:
        xff = headers.get("x-forwarded-for", "")
        if xff:
            # On Google Cloud Run (GFE), the load balancer appends the true client IP last
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[-1]
    if client_obj and getattr(client_obj, "host", None):
        return str(client_obj.host)
    return "unknown"


def get_client_fingerprint(req_or_ws: Any) -> str:
    """Return an anonymized SHA-256 fingerprint of the client IP (GDPR/DPDP safe)."""
    raw_ip = _extract_raw_ip(req_or_ws.headers, getattr(req_or_ws, "client", None))
    day_bucket = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    digest = hashlib.sha256(f"{_PROCESS_IP_SALT}:{day_bucket}:{raw_ip}".encode("utf-8")).hexdigest()
    return digest[:16]


class SlidingWindowLimiter:
    """Thread-safe bounded sliding-window rate limiter."""

    def __init__(self, max_tracked_keys: int = 4096) -> None:
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}
        self._max_keys = max_tracked_keys

    def allow(self, key: str, limit: int, window_seconds: float) -> Tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if key not in self._buckets and len(self._buckets) >= self._max_keys:
                # Evict stale buckets first
                stale = [
                    k for k, dq in self._buckets.items() if not dq or dq[-1] < cutoff
                ]
                for k in stale[:1024]:
                    self._buckets.pop(k, None)
                if len(self._buckets) >= self._max_keys:
                    oldest_key = next(iter(self._buckets))
                    self._buckets.pop(oldest_key, None)

            dq = self._buckets.setdefault(key, collections.deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                retry_after = max(1, int(window_seconds - (now - dq[0])) + 1)
                return False, retry_after

            dq.append(now)
            return True, 0


class ConcurrencyGate:
    """Thread-safe counter capping simultaneous long-lived streams per IP and globally."""

    def __init__(self, max_per_key: int, max_global: int) -> None:
        self._lock = threading.Lock()
        self._counts: Dict[str, int] = {}
        self._global_count = 0
        self._max_per_key = max_per_key
        self._max_global = max_global

    def acquire(self, key: str) -> bool:
        with self._lock:
            cur_key = self._counts.get(key, 0)
            if cur_key >= self._max_per_key or self._global_count >= self._max_global:
                return False
            self._counts[key] = cur_key + 1
            self._global_count += 1
            return True

    def release(self, key: str) -> None:
        with self._lock:
            cur_key = self._counts.get(key, 0)
            if cur_key <= 1:
                self._counts.pop(key, None)
            else:
                self._counts[key] = cur_key - 1
            self._global_count = max(0, self._global_count - 1)


api_limiter = SlidingWindowLimiter()
chat_min_limiter = SlidingWindowLimiter()
chat_hour_limiter = SlidingWindowLimiter()
chat_daily_global_limiter = SlidingWindowLimiter(max_tracked_keys=8)

chat_concurrency = ConcurrencyGate(MAX_CONCURRENT_CHAT_PER_IP, MAX_CONCURRENT_CHAT_GLOBAL)
ws_concurrency = ConcurrencyGate(MAX_WS_PER_IP, MAX_WS_GLOBAL)


def enforce_chat_rate_limit(request: Request) -> str:
    """Enforce per-IP minute/hour limits and global daily Gemini budget cap."""
    fp = get_client_fingerprint(request)

    ok_min, retry_min = chat_min_limiter.allow(f"c_m:{fp}", RATE_LIMIT_CHAT_PER_MIN, 60.0)
    if not ok_min:
        logger.warning("Chat per-minute rate limit hit [client=%s]", fp[:8])
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit reached ({RATE_LIMIT_CHAT_PER_MIN} AI queries/min). Please retry in {retry_min}s.",
            headers={"Retry-After": str(retry_min)},
        )

    ok_hr, retry_hr = chat_hour_limiter.allow(f"c_h:{fp}", RATE_LIMIT_CHAT_PER_HOUR, 3600.0)
    if not ok_hr:
        logger.warning("Chat hourly rate limit hit [client=%s]", fp[:8])
        raise HTTPException(
            status_code=429,
            detail="Hourly AI query quota reached. Please try again later.",
            headers={"Retry-After": str(retry_hr)},
        )

    ok_day, retry_day = chat_daily_global_limiter.allow(
        "global_daily_chat", GLOBAL_CHAT_DAILY_LIMIT, 86400.0
    )
    if not ok_day:
        logger.error("Global daily AI chat circuit breaker reached (%d/day)", GLOBAL_CHAT_DAILY_LIMIT)
        raise HTTPException(
            status_code=429,
            detail="Daily Pit Wall AI capacity reached to protect service budget. Please retry tomorrow.",
            headers={"Retry-After": str(min(retry_day, 3600))},
        )

    return fp


class TTLCache:
    """Thread-safe bounded in-memory TTL cache for external API responses."""

    def __init__(self, ttl_seconds: float = 900.0, max_items: int = 64) -> None:
        self._ttl = ttl_seconds
        self._max = max_items
        self._lock = threading.Lock()
        self._store: "collections.OrderedDict[Any, Tuple[float, Any]]" = collections.OrderedDict()

    def get(self, key: Any) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, val = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return val

    def set(self, key: Any, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            self._store[key] = (now + self._ttl, value)
            self._store.move_to_end(key)
            while len(self._store) > self._max:
                self._store.popitem(last=False)


standings_ttl_cache = TTLCache(ttl_seconds=900.0, max_items=32)


# ---------------------------------------------------------------------------
# Strict Input Validation
# ---------------------------------------------------------------------------


def validate_year(year: int) -> int:
    try:
        y = int(year)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Invalid season year.")
    if y < MIN_F1_YEAR or y > MAX_F1_YEAR:
        raise HTTPException(
            status_code=422,
            detail=f"Season year must be between {MIN_F1_YEAR} and {MAX_F1_YEAR}.",
        )
    return y


def validate_event(event: str) -> str:
    clean = str(event or "").strip()
    if not clean or len(clean) > 80 or ".." in clean or "/" in clean or "\\" in clean:
        raise HTTPException(status_code=422, detail="Invalid Grand Prix event name.")
    if not _EVENT_SAFE_RE.match(clean):
        raise HTTPException(status_code=422, detail="Event name contains unsupported characters.")
    return clean


def validate_session(session: str) -> str:
    clean = str(session or "R").strip().upper()
    if clean not in VALID_SESSIONS:
        raise HTTPException(
            status_code=422,
            detail="Unsupported session type. Expected FP1, FP2, FP3, SQ, S, Q, or R.",
        )
    return clean


def validate_drivers(drivers: Optional[str], max_count: int = 5) -> Optional[List[str]]:
    if not drivers:
        return None
    parts = [d.strip().upper() for d in str(drivers).split(",") if d.strip()]
    if len(parts) > max_count:
        raise HTTPException(
            status_code=422,
            detail=f"At most {max_count} drivers can be requested simultaneously.",
        )
    for code in parts:
        if not _DRIVER_CODE_RE.match(code):
            raise HTTPException(status_code=422, detail=f"Invalid driver code: {code}")
    return parts


def validate_lap(lap: Optional[str]) -> Optional[int]:
    if lap is None or str(lap).strip() == "" or str(lap).strip().lower() == "fastest":
        return None
    raw = str(lap).strip()
    if not raw.isdigit():
        raise HTTPException(status_code=422, detail="Lap must be 'fastest' or a positive lap number.")
    n = int(raw)
    if n < 1 or n > 120:
        raise HTTPException(status_code=422, detail="Lap number must be between 1 and 120.")
    return n


def validate_session_id(session_id: str) -> str:
    clean = str(session_id or "").strip()
    if not _SESSION_ID_RE.match(clean):
        raise HTTPException(status_code=422, detail="Invalid session identifier format.")
    return clean


def safe_http_error(log: logging.Logger, operation: str, exc: Exception) -> HTTPException:
    """Log detailed internal error privately and return a sanitized HTTPException."""
    if isinstance(exc, HTTPException):
        return exc
    ref = uuid.uuid4().hex[:8]
    log.error("%s failed [ref=%s]: %s", operation, ref, exc)
    if isinstance(exc, ValueError):
        return HTTPException(
            status_code=404,
            detail=f"Requested F1 session data is unavailable (ref: {ref}).",
        )
    return HTTPException(
        status_code=500,
        detail=f"Internal F1 telemetry service error (ref: {ref}).",
    )


# ---------------------------------------------------------------------------
# Global HTTP Security Headers, Payload Cap & REST Rate-Limit Middleware
# ---------------------------------------------------------------------------


class SecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Any:
        # 1. Enforce request body size cap before reading payload
        content_length = request.headers.get("content-length")
        if content_length and content_length.isdigit():
            if int(content_length) > MAX_REQUEST_BODY_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": "Request payload too large."},
                )

        # 2. Enforce sliding-window REST API rate limit (skip OPTIONS preflight & /healthz)
        path = request.url.path
        if request.method != "OPTIONS" and path.startswith("/api/"):
            fp = get_client_fingerprint(request)
            ok, retry_after = api_limiter.allow(f"api:{fp}", RATE_LIMIT_API_PER_MIN, 60.0)
            if not ok:
                logger.warning("REST rate limit exceeded [client=%s, path=%s]", fp[:8], path)
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please slow down."},
                    headers={"Retry-After": str(retry_after)},
                )

        response = await call_next(request)

        # 3. Attach hardened HTTP security headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
        )
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        if IS_PRODUCTION or request.url.scheme == "https":
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains"
            )

        return response
