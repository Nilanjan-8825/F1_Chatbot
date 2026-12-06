import logging
import os
import tempfile
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import core, telemetry, strategy, replay, chat
from security import IS_PRODUCTION, SecurityMiddleware, get_allowed_origins

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
# Keep third-party HTTP/FastF1 logs concise so app logs stay readable & Cloud Logging stays free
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
        "F1 Race Dashboard API ready (env=%s, allowed_origins=%s)",
        "production" if IS_PRODUCTION else "development",
        get_allowed_origins(),
    )
    yield


app = FastAPI(
    title="F1 Race Dashboard API",
    version="2.1",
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
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
    max_age=3600,
)


@app.get("/api/health", include_in_schema=False)
@app.get("/healthz", include_in_schema=False)
def health_check():
    return {"status": "ok"}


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
