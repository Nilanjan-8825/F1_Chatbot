"""
Centralized API Security, Firebase Google Auth, Email Allowlist, Rate Limiting & Validation.

Security layers enforced:
- Cryptographic RS256 Firebase ID Token verification (`google.oauth2.id_token`)
- Fail-closed `ALLOWED_EMAILS` allowlist with optional per-email daily Velocity AI quotas
  (e.g., `owner@gmail.com:100;friend@gmail.com:20`)
- First-message WebSocket authentication (prevents JWT leakage in URL query logs)
- Privacy-preserving hashed client IP fingerprinting (never logs or stores raw IPs)
- Multi-tier sliding-window rate limiting + daily global Gemini budget circuit breaker
- Active concurrency caps for Velocity LLM streams and Replay WebSockets
- Strict Formula 1 domain input validation, HTTP security headers & error masking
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

from fastapi import HTTPException, Request
from google.auth.transport import requests as google_auth_requests
from google.oauth2 import id_token as google_id_token
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

logger = logging.getLogger("f1.security")

IS_PRODUCTION: bool = (
    bool(os.getenv("K_SERVICE"))
    or os.getenv("ENV", "development").strip().lower() == "production"
)
REQUIRE_AUTH: bool = (
    IS_PRODUCTION
    or os.getenv("REQUIRE_AUTH", "false").strip().lower() in ("1", "true", "yes")
)
TRUST_PROXY_HEADERS: bool = (
    bool(os.getenv("K_SERVICE"))
    or os.getenv("TRUST_PROXY_HEADERS", "false").strip().lower() in ("1", "true", "yes")
)
GCP_PROJECT_ID: str = (
    os.getenv("GCP_PROJECT_ID")
    or os.getenv("GOOGLE_CLOUD_PROJECT")
    or "gen-lang-client-0191681049"
).strip()

# Configurable security & cost-protection thresholds
MAX_REQUEST_BODY_BYTES: int = int(os.getenv("MAX_REQUEST_BODY_BYTES", "65536"))  # 64 KB
RATE_LIMIT_API_PER_MIN: int = int(os.getenv("RATE_LIMIT_API_PER_MIN", "120"))
RATE_LIMIT_CHAT_PER_MIN: int = int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "8"))
RATE_LIMIT_CHAT_PER_HOUR: int = int(os.getenv("RATE_LIMIT_CHAT_PER_HOUR", "40"))
GLOBAL_CHAT_DAILY_LIMIT: int = int(os.getenv("GLOBAL_CHAT_DAILY_LIMIT", "500"))

DEFAULT_USER_CHAT_DAILY_QUOTA: int = int(os.getenv("USER_CHAT_DAILY_QUOTA", "25"))
DEFAULT_USER_API_DAILY_QUOTA: int = int(os.getenv("USER_API_DAILY_QUOTA", "800"))

MAX_CONCURRENT_CHAT_PER_IP: int = int(os.getenv("MAX_CONCURRENT_CHAT_PER_IP", "2"))
MAX_CONCURRENT_CHAT_GLOBAL: int = int(os.getenv("MAX_CONCURRENT_CHAT_GLOBAL", "12"))
MAX_WS_PER_IP: int = int(os.getenv("MAX_WS_PER_IP", "3"))
MAX_WS_GLOBAL: int = int(os.getenv("MAX_WS_GLOBAL", "30"))
MAX_WS_DURATION_SECONDS: float = float(os.getenv("MAX_WS_DURATION_SECONDS", "1200"))  # 20 min
MAX_WS_MESSAGE_BYTES: int = 2048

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

_EVENT_SAFE_RE = re.compile(r"^[\w\s\-'’.,()&À-ÿ]{1,120}$", re.UNICODE)
_DRIVER_CODE_RE = re.compile(r"^[A-Za-z0-9]{2,4}$")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Ephemeral per-boot random salt so visitor IP addresses are never stored in memory
_PROCESS_IP_SALT = secrets.token_hex(16)

# Thread-safe Google public certificate fetcher for Firebase RS256 JWT verification
_token_verify_lock = threading.Lock()
_google_cert_request = google_auth_requests.Request()


def get_allowed_origins() -> List[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "").strip().strip('"').strip("'")
    if raw:
        return [o.strip().rstrip("/") for o in re.split(r"[,\s;|]+", raw) if o.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ]


def get_allowed_emails_quota_map() -> Dict[str, int]:
    """
    Parse `ALLOWED_EMAILS` into `{email_lower: daily_chat_quota}`.

    Supports both plain emails (`alice@gmail.com`) and custom per-email daily
    Velocity AI quotas (`owner@gmail.com:100;guest@gmail.com:15`).
    """
    raw = os.getenv("ALLOWED_EMAILS", "").strip().strip('"').strip("'")
    quota_map: Dict[str, int] = {}
    if not raw:
        return quota_map

    for item in re.split(r"[,\s;|]+", raw):
        token = item.strip()
        if not token or "@" not in token:
            continue
        if ":" in token:
            email_part, quota_part = token.rsplit(":", 1)
            email_clean = email_part.strip().lower()
            quota_val = (
                int(quota_part.strip())
                if quota_part.strip().isdigit() and int(quota_part.strip()) > 0
                else DEFAULT_USER_CHAT_DAILY_QUOTA
            )
        else:
            email_clean = token.lower()
            quota_val = DEFAULT_USER_CHAT_DAILY_QUOTA

        if "@" in email_clean:
            quota_map[email_clean] = quota_val

    return quota_map


def is_origin_allowed(origin: Optional[str]) -> bool:
    allowed = get_allowed_origins()
    if "*" in allowed and not IS_PRODUCTION:
        return True
    if not origin:
        return not IS_PRODUCTION
    clean_origin = origin.strip().rstrip("/")
    return clean_origin in allowed


def _extract_raw_ip(headers: Any, client_obj: Any) -> str:
    if TRUST_PROXY_HEADERS:
        xff = headers.get("x-forwarded-for", "")
        if xff:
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
    digest = hashlib.sha256(
        f"{_PROCESS_IP_SALT}:{day_bucket}:{raw_ip}".encode("utf-8")
    ).hexdigest()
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
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] < cutoff]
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
    """Thread-safe counter capping simultaneous long-lived streams per key and globally."""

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


class TTLCache:
    """Thread-safe bounded in-memory TTL cache."""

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


api_limiter = SlidingWindowLimiter()
auth_fail_limiter = SlidingWindowLimiter(max_tracked_keys=2048)
user_api_daily_limiter = SlidingWindowLimiter(max_tracked_keys=512)
chat_min_limiter = SlidingWindowLimiter()
chat_hour_limiter = SlidingWindowLimiter()
chat_daily_global_limiter = SlidingWindowLimiter(max_tracked_keys=8)

chat_concurrency = ConcurrencyGate(MAX_CONCURRENT_CHAT_PER_IP, MAX_CONCURRENT_CHAT_GLOBAL)
ws_concurrency = ConcurrencyGate(MAX_WS_PER_IP, MAX_WS_GLOBAL)

standings_ttl_cache = TTLCache(ttl_seconds=900.0, max_items=32)
_verified_token_cache = TTLCache(ttl_seconds=60.0, max_items=256)


# ---------------------------------------------------------------------------
# Firebase Google ID Token Verification & Allowlist Enforcement
# ---------------------------------------------------------------------------


def verify_firebase_user_token(raw_token: str, client_fp: str = "ws") -> Dict[str, Any]:
    """
    Cryptographically verify a Firebase Google Sign-In ID Token (RS256 JWT)
    and enforce the fail-closed `ALLOWED_EMAILS` allowlist.
    """
    # Brute-force guard against repeated invalid token probing from one IP
    ok_bf, retry_bf = auth_fail_limiter.allow(f"bf_probe:{client_fp}", 30, 300.0)
    if not ok_bf:
        raise HTTPException(
            status_code=429,
            detail="Too many authentication attempts. Please wait a few minutes.",
            headers={"Retry-After": str(retry_bf)},
        )

    clean_token = str(raw_token or "").strip()
    if clean_token.lower().startswith("bearer "):
        clean_token = clean_token[7:].strip()

    if not clean_token or len(clean_token) < 40 or len(clean_token) > 4096:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in with Google.")

    token_hash = hashlib.sha256(clean_token.encode("utf-8")).hexdigest()
    claims = _verified_token_cache.get(token_hash)

    if claims is None:
        try:
            with _token_verify_lock:
                claims = google_id_token.verify_firebase_token(
                    clean_token,
                    _google_cert_request,
                    audience=GCP_PROJECT_ID,
                )
        except Exception as exc:
            logger.warning("Rejected invalid/expired Firebase token [client=%s]: %s", client_fp[:8], type(exc).__name__)
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired Google session. Please sign in again.",
            )

        if not claims:
            raise HTTPException(status_code=401, detail="Invalid authentication token.")
        _verified_token_cache.set(token_hash, claims)

    exp_ts = int(claims.get("exp") or 0)
    if exp_ts <= int(time.time()):
        raise HTTPException(status_code=401, detail="Session token expired. Please refresh.")

    email = str(claims.get("email") or "").strip().lower()
    email_verified = bool(claims.get("email_verified"))
    if not email or not email_verified:
        raise HTTPException(
            status_code=403,
            detail="A verified Google email address is required.",
        )

    allow_map = get_allowed_emails_quota_map()
    if not allow_map:
        logger.error("ALLOWED_EMAILS is empty while REQUIRE_AUTH=True; failing closed.")
        raise HTTPException(
            status_code=403,
            detail="Server allowlist (ALLOWED_EMAILS) is not configured yet.",
        )

    if email not in allow_map:
        logger.warning("Blocked non-allowlisted Google account: %s", email)
        raise HTTPException(
            status_code=403,
            detail=f"Access restricted: '{email}' is not on the authorized allowlist.",
        )

    return {
        "uid": str(claims.get("sub") or claims.get("user_id") or email),
        "email": email,
        "name": str(claims.get("name") or email.split("@")[0]),
        "picture": str(claims.get("picture") or ""),
        "chat_daily_limit": allow_map[email],
    }


def get_local_dev_user() -> Dict[str, Any]:
    return {
        "uid": "local-dev",
        "email": "local-dev@localhost",
        "name": "Local Developer",
        "picture": "",
        "chat_daily_limit": DEFAULT_USER_CHAT_DAILY_QUOTA,
    }


def enforce_chat_rate_limit(request: Request) -> str:
    """Enforce per-user/IP minute/hour limits and global daily Gemini budget cap."""
    user = getattr(request.state, "user", None)
    fp = get_client_fingerprint(request)
    rate_key = user["email"] if (user and user.get("email")) else fp

    ok_min, retry_min = chat_min_limiter.allow(
        f"c_m:{rate_key}", RATE_LIMIT_CHAT_PER_MIN, 60.0
    )
    if not ok_min:
        logger.warning("Velocity per-minute rate limit hit [key=%s]", rate_key[:12])
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit reached ({RATE_LIMIT_CHAT_PER_MIN} Velocity queries/min). Please retry in {retry_min}s.",
            headers={"Retry-After": str(retry_min)},
        )

    ok_hr, retry_hr = chat_hour_limiter.allow(
        f"c_h:{rate_key}", RATE_LIMIT_CHAT_PER_HOUR, 3600.0
    )
    if not ok_hr:
        logger.warning("Velocity hourly rate limit hit [key=%s]", rate_key[:12])
        raise HTTPException(
            status_code=429,
            detail="Hourly Velocity query quota reached. Please try again later.",
            headers={"Retry-After": str(retry_hr)},
        )

    ok_day, retry_day = chat_daily_global_limiter.allow(
        "global_daily_chat", GLOBAL_CHAT_DAILY_LIMIT, 86400.0
    )
    if not ok_day:
        logger.error("Global daily Velocity circuit breaker reached (%d/day)", GLOBAL_CHAT_DAILY_LIMIT)
        raise HTTPException(
            status_code=429,
            detail="Daily project-wide Velocity AI capacity reached to protect service budget. Resets tomorrow.",
            headers={"Retry-After": str(min(retry_day, 3600))},
        )

    return rate_key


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
    if not clean or len(clean) > 120 or ".." in clean or "/" in clean or "\\" in clean:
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
# Global HTTP Security Headers, Auth Gate, Payload Cap & Rate-Limit Middleware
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

        path = request.url.path
        is_health = path in ("/api/health", "/healthz")

        if request.method != "OPTIONS" and path.startswith("/api/") and not is_health:
            fp = get_client_fingerprint(request)

            # 2. Enforce sliding-window per-IP REST rate limit
            ok, retry_after = api_limiter.allow(f"api:{fp}", RATE_LIMIT_API_PER_MIN, 60.0)
            if not ok:
                logger.warning("REST rate limit exceeded [client=%s, path=%s]", fp[:8], path)
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Please slow down."},
                    headers={"Retry-After": str(retry_after)},
                )

            # 3. Enforce cryptographic Google Sign-In & Email Allowlist on all /api/* routes
            auth_header = request.headers.get("authorization", "")
            if REQUIRE_AUTH:
                try:
                    user_info = verify_firebase_user_token(auth_header, client_fp=fp)
                except HTTPException as auth_exc:
                    return JSONResponse(
                        status_code=auth_exc.status_code,
                        content={"detail": auth_exc.detail},
                        headers=auth_exc.headers or {},
                    )

                # Per-email daily API call cap to prevent runaway scripted compute
                ok_u, retry_u = user_api_daily_limiter.allow(
                    f"u_api:{user_info['email']}", DEFAULT_USER_API_DAILY_QUOTA, 86400.0
                )
                if not ok_u:
                    return JSONResponse(
                        status_code=429,
                        content={"detail": "Daily account API quota reached. Resets at 00:00 UTC."},
                        headers={"Retry-After": str(min(retry_u, 3600))},
                    )
                request.state.user = user_info
            else:
                if auth_header and get_allowed_emails_quota_map():
                    try:
                        request.state.user = verify_firebase_user_token(auth_header, client_fp=fp)
                    except HTTPException:
                        request.state.user = get_local_dev_user()
                else:
                    request.state.user = get_local_dev_user()

        response = await call_next(request)

        # 4. Attach hardened HTTP security headers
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
