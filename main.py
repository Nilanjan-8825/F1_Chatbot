import logging
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routers import core, telemetry, strategy, replay, chat

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
# Keep third-party HTTP/FastF1 logs concise so app logs stay readable
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("fastf1").setLevel(logging.WARNING)

logger = logging.getLogger("f1.app")

app = FastAPI(title="F1 Race Dashboard API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    if not os.path.exists("data"):
        os.makedirs("data")
    logger.info("F1 Race Dashboard API started and ready")


app.include_router(core.router)
app.include_router(telemetry.router)
app.include_router(strategy.router)
app.include_router(replay.router)
app.include_router(chat.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
