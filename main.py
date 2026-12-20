import logging
import os
import tempfile
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from api.routers import core, telemetry, strategy, replay, chat
from models.schemas import UserProfileUpdate
import db
from security import (
    IS_PRODUCTION,
    REQUIRE_AUTH,
    SecurityMiddleware,
    get_allowed_origins,
    get_local_dev_user,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("fastf1").setLevel(logging.WARNING)

logger = logging.getLogger("f1.app")

enable_docs = os.getenv("ENABLE_DOCS", "false").strip().lower() == "true" and not IS_PRODUCTION
show_docs = (not IS_PRODUCTION) or enable_docs


@asynccontextmanager
async def lifespan(_app: FastAPI):
    default_data_dir = os.path.join(tempfile.gettempdir(), "f1_data") if IS_PRODUCTION else "data"
    os.makedirs(os.getenv("DATA_DIR", default_data_dir), mode=0o700, exist_ok=True)
    logger.info(
        "F1 Race Dashboard API ready (env=%s, require_auth=%s, allowed_origins=%s)",
        "production" if IS_PRODUCTION else "development",
        REQUIRE_AUTH,
        get_allowed_origins(),
    )
    yield


app = FastAPI(
    title="F1 Race Dashboard & Velocity API",
    version="2.2",
    lifespan=lifespan,
    docs_url="/docs" if show_docs else None,
    redoc_url="/redoc" if show_docs else None,
    openapi_url="/openapi.json" if show_docs else None,
)

app.add_middleware(SecurityMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization"],
    max_age=3600,
)


@app.get("/api/health", include_in_schema=False)
@app.get("/healthz", include_in_schema=False)
def health_check():
    return {"status": "ok"}


def _compose_auth_profile_response(user: dict) -> dict:
    used_today = db.get_daily_chat_usage(user["email"])
    limit = int(user["chat_daily_limit"])
    saved_profile = db.get_user_profile(
        email=user["email"],
        fallback_name=user.get("name", ""),
        fallback_picture=user.get("picture", ""),
    )
    return {
        "authenticated": True,
        "auth_required": REQUIRE_AUTH,
        "email": saved_profile["email"],  # Immutable verified Google email
        "name": saved_profile["full_name"],
        "full_name": saved_profile["full_name"],
        "username": saved_profile["username"],
        "date_of_birth": saved_profile["date_of_birth"],
        "country": saved_profile["country"],
        "favorite_driver": saved_profile["favorite_driver"],
        "followed_drivers": saved_profile["followed_drivers"],
        "avatar": saved_profile["avatar"],
        "picture": user.get("picture", ""),
        "chat_used_today": used_today,
        "chat_daily_limit": limit,
        "chat_remaining_today": max(0, limit - used_today),
    }


@app.get("/api/auth/me")
def get_authenticated_profile(request: Request):
    """Return verified Google user profile, persisted preferences, and daily Velocity quota."""
    user = getattr(request.state, "user", None) or get_local_dev_user()
    return _compose_auth_profile_response(user)


@app.get("/api/profile")
def get_profile(request: Request):
    """Fetch persisted user profile & driver preferences."""
    user = getattr(request.state, "user", None) or get_local_dev_user()
    return _compose_auth_profile_response(user)


@app.put("/api/profile")
def update_profile(request: Request, body: UserProfileUpdate):
    """Persist user profile & driver preferences (email remains immutable from token)."""
    user = getattr(request.state, "user", None) or get_local_dev_user()
    db.upsert_user_profile(
        email=user["email"],
        profile_payload=body.model_dump(),
        fallback_picture=user.get("picture", ""),
    )
    return _compose_auth_profile_response(user)


app.include_router(core.router)
app.include_router(telemetry.router)
app.include_router(strategy.router)
app.include_router(replay.router)
app.include_router(chat.router)

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=not IS_PRODUCTION)
