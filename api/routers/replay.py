import asyncio
import json
import logging
import time
from typing import Optional, Dict, Any
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool
from services import replay_service
from security import (
    MAX_WS_DURATION_SECONDS,
    MAX_WS_MESSAGE_BYTES,
    REQUIRE_AUTH,
    get_client_fingerprint,
    is_origin_allowed,
    safe_http_error,
    validate_event,
    validate_session,
    validate_year,
    verify_firebase_user_token,
    ws_concurrency,
)

logger = logging.getLogger("f1.replay_ws")
router = APIRouter()


async def _ws_send_safe(websocket: WebSocket, payload: Dict[str, Any]) -> None:
    """Serialize with strict NaN sanitization before sending over WebSocket."""
    clean = replay_service.sanitize_for_json(payload)
    text = json.dumps(clean, allow_nan=False, separators=(",", ":"))
    await websocket.send_text(text)


@router.get("/api/race-replay/sessions")
def get_replay_sessions(year: Optional[int] = None):
    if year is not None:
        year = validate_year(year)
    try:
        return replay_service.get_available_sessions(year)
    except Exception as e:
        raise safe_http_error(logger, f"get_replay_sessions({year})", e)


@router.get("/api/race-replay/track")
def get_replay_track(year: int = 2024, event: str = "Bahrain", session: str = "R"):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)
    try:
        return replay_service.get_track_shape(year, event, session)
    except Exception as e:
        raise safe_http_error(logger, f"get_replay_track({year}, {event}, {session})", e)


@router.get("/api/race-replay/data")
def get_replay_data(year: int = 2024, event: str = "Bahrain", session: str = "R"):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)
    try:
        return replay_service.get_race_replay_data(year, event, session)
    except Exception as e:
        raise safe_http_error(logger, f"get_replay_data({year}, {event}, {session})", e)


@router.get("/api/race-replay/positions")
def get_replay_positions(year: int = 2024, event: str = "Bahrain", session: str = "R"):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)
    try:
        return replay_service.get_initial_replay_positions(year, event, session)
    except Exception as e:
        raise safe_http_error(logger, f"get_replay_positions({year}, {event}, {session})", e)


@router.websocket("/api/race-replay/stream")
async def replay_stream(
    websocket: WebSocket,
    year: int = 2024,
    event: str = "Bahrain",
    session: str = "R",
    session_type: Optional[str] = None,
    speed: float = 5.0,
    autoplay: bool = True,
):
    # 1. Verify Origin before accepting WebSocket handshake (prevents CSWSH & unauthorized scraping)
    origin = websocket.headers.get("origin")
    if not is_origin_allowed(origin):
        logger.warning("Rejected WebSocket from disallowed origin: %s", origin)
        await websocket.close(code=1008)
        return

    # 2. Validate parameters before allocating worker memory
    try:
        year = validate_year(year)
        event = validate_event(event)
        actual_session = validate_session(session_type or session or "R")
    except HTTPException:
        await websocket.close(code=1008)
        return

    # 3. Enforce per-IP and global concurrent WebSocket caps
    client_fp = get_client_fingerprint(websocket)
    if not ws_concurrency.acquire(client_fp):
        logger.warning("Rejected WebSocket: concurrency cap reached [client=%s]", client_fp[:8])
        await websocket.close(code=1013)
        return

    await websocket.accept()
    connected_at = time.monotonic()

    try:
        # 4. Enforce first-message Firebase JWT handshake before touching FastF1 (never leaks token in URL)
        if REQUIRE_AUTH:
            try:
                raw_auth = await asyncio.wait_for(websocket.receive_text(), timeout=8.0)
                auth_msg = json.loads(raw_auth) if len(raw_auth) <= 4096 else {}
            except Exception:
                await _ws_send_safe(
                    websocket,
                    {"type": "error", "code": "AUTH_REQUIRED", "message": "Authentication handshake timed out."},
                )
                await websocket.close(code=1008)
                return

            if not isinstance(auth_msg, dict) or auth_msg.get("action") != "auth":
                await _ws_send_safe(
                    websocket,
                    {"type": "error", "code": "AUTH_REQUIRED", "message": "Authentication required."},
                )
                await websocket.close(code=1008)
                return

            try:
                ws_user = verify_firebase_user_token(auth_msg.get("token", ""), client_fp=client_fp)
                logger.info(
                    "Replay WS authenticated: %s %s [%s] (user=%s)",
                    year,
                    event,
                    actual_session,
                    ws_user["email"],
                )
            except HTTPException as auth_exc:
                await _ws_send_safe(
                    websocket,
                    {"type": "error", "code": "AUTH_DENIED", "message": auth_exc.detail},
                )
                await websocket.close(code=1008)
                return
        else:
            logger.info("Replay WS connected: %s %s [%s] (client=%s)", year, event, actual_session, client_fp[:8])

        loop = asyncio.get_running_loop()
        progress_queue: asyncio.Queue = asyncio.Queue()

        def on_progress(stage: str, msg: str) -> None:
            loop.call_soon_threadsafe(
                progress_queue.put_nowait,
                {"type": "status", "status": "loading", "step": stage, "message": msg},
            )

        await _ws_send_safe(
            websocket,
            {
                "type": "status",
                "status": "loading",
                "step": "connect",
                "message": f"Connected — initializing {year} {event} ({actual_session})...",
            },
        )

        load_task = asyncio.create_task(
            run_in_threadpool(replay_service.get_replay_timeline, year, event, actual_session, on_progress)
        )
        load_task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)

        while not load_task.done():
            while not progress_queue.empty():
                await _ws_send_safe(websocket, progress_queue.get_nowait())
            done, _ = await asyncio.wait({load_task}, timeout=0.4)
            if done:
                while not progress_queue.empty():
                    await _ws_send_safe(websocket, progress_queue.get_nowait())

        timeline = load_task.result()

        await _ws_send_safe(
            websocket,
            {
                "type": "metadata",
                "total_laps": timeline.total_laps,
                "duration_seconds": round(timeline.duration_seconds, 1),
                "drivers": timeline.drivers,
                "track_shape": timeline.track_shape,
                "events": timeline.events,
            },
        )

        state: Dict[str, Any] = {
            "playing": bool(autoplay),
            "speed": max(0.5, min(60.0, float(speed))),
            "cursor": 0.0,
            "stop": False,
            "force_emit": True,
            "last_sent_idx": -1,
            "last_sent_lap": -1,
        }
        wake_event = asyncio.Event()

        async def emit_current_frame() -> None:
            idx = max(0, min(timeline.num_frames - 1, int(round(state["cursor"]))))
            frame = timeline.get_frame(idx)
            progress = round(idx / max(1, timeline.num_frames - 1), 4)

            await _ws_send_safe(
                websocket,
                {
                    "type": "position_update",
                    "lap": frame["lap"],
                    "total_laps": frame["total_laps"],
                    "clock": frame["clock"],
                    "elapsed_seconds": frame["elapsed_seconds"],
                    "progress": progress,
                    "track_status": frame["track_status"],
                    "positions": frame["positions"],
                    "playing": state["playing"],
                    "speed": state["speed"],
                },
            )

            if frame["lap"] != state["last_sent_lap"]:
                state["last_sent_lap"] = frame["lap"]
                await _ws_send_safe(
                    websocket,
                    {
                        "type": "lap_update",
                        "lap": frame["lap"],
                        "total_laps": frame["total_laps"],
                    },
                )

            state["last_sent_idx"] = idx

        async def client_reader() -> None:
            try:
                while not state["stop"]:
                    raw = await websocket.receive_text()
                    if len(raw) > MAX_WS_MESSAGE_BYTES:
                        continue
                    try:
                        cmd = json.loads(raw)
                    except Exception:
                        continue

                    if not isinstance(cmd, dict):
                        continue

                    action = str(cmd.get("action") or cmd.get("type") or "").lower()
                    if action == "auth":
                        continue
                    if action == "play":
                        if state["cursor"] >= timeline.num_frames - 1:
                            state["cursor"] = 0.0
                        state["playing"] = True
                        state["force_emit"] = True
                        wake_event.set()
                    elif action == "pause":
                        state["playing"] = False
                        state["force_emit"] = True
                        wake_event.set()
                    elif action == "toggle":
                        if not state["playing"] and state["cursor"] >= timeline.num_frames - 1:
                            state["cursor"] = 0.0
                        state["playing"] = not state["playing"]
                        state["force_emit"] = True
                        wake_event.set()
                    elif action == "speed":
                        try:
                            new_speed = float(cmd.get("speed", state["speed"]))
                            state["speed"] = max(0.5, min(60.0, new_speed))
                            state["force_emit"] = True
                            wake_event.set()
                        except (TypeError, ValueError):
                            pass
                    elif action == "seek_lap":
                        try:
                            target_lap = int(float(cmd.get("lap", 1)))
                            state["cursor"] = float(timeline.frame_index_for_lap(target_lap))
                            state["force_emit"] = True
                            wake_event.set()
                        except (TypeError, ValueError):
                            pass
                    elif action == "seek_progress":
                        try:
                            prog = max(0.0, min(1.0, float(cmd.get("progress", 0.0))))
                            state["cursor"] = prog * max(0, timeline.num_frames - 1)
                            state["force_emit"] = True
                            wake_event.set()
                        except (TypeError, ValueError):
                            pass
                    elif action == "restart":
                        state["cursor"] = 0.0
                        state["playing"] = True
                        state["force_emit"] = True
                        wake_event.set()
            except WebSocketDisconnect:
                state["stop"] = True
                wake_event.set()
            except Exception:
                state["stop"] = True
                wake_event.set()

        reader_task = asyncio.create_task(client_reader())
        tick_interval = 0.25

        try:
            await emit_current_frame()
            state["force_emit"] = False

            loop = asyncio.get_running_loop()
            last_tick = loop.time()

            while not state["stop"]:
                # Cap total connection duration so abandoned tabs do not bill Cloud Run forever
                if (time.monotonic() - connected_at) >= MAX_WS_DURATION_SECONDS:
                    await _ws_send_safe(
                        websocket,
                        {
                            "type": "error",
                            "message": "Replay stream session reached 20-minute idle/duration cap. Click Retry to continue.",
                        },
                    )
                    break

                wake_event.clear()
                try:
                    await asyncio.wait_for(wake_event.wait(), timeout=tick_interval)
                except asyncio.TimeoutError:
                    pass

                if state["stop"]:
                    break

                now = loop.time()
                dt_wall = min(1.0, max(0.0, now - last_tick))
                last_tick = now

                if state["playing"]:
                    frames_delta = (dt_wall * state["speed"]) / timeline.dt
                    state["cursor"] = min(
                        float(timeline.num_frames - 1), state["cursor"] + frames_delta
                    )

                    idx_now = int(round(state["cursor"]))
                    if idx_now != state["last_sent_idx"] or state["force_emit"]:
                        state["force_emit"] = False
                        await emit_current_frame()

                    if state["cursor"] >= timeline.num_frames - 1:
                        state["playing"] = False
                        await _ws_send_safe(
                            websocket,
                            {
                                "type": "end_of_session",
                                "lap": timeline.total_laps,
                                "total_laps": timeline.total_laps,
                            },
                        )
                elif state["force_emit"]:
                    state["force_emit"] = False
                    await emit_current_frame()
        finally:
            state["stop"] = True
            reader_task.cancel()
            try:
                await reader_task
            except asyncio.CancelledError:
                pass

    except WebSocketDisconnect:
        logger.info("Replay WS disconnected: %s %s [%s]", year, event, actual_session)
    except Exception as e:
        ref = time.monotonic_ns() & 0xFFFFFF
        logger.error("Replay WS error [ref=%x] for %s %s [%s]: %s", ref, year, event, actual_session, e)
        try:
            await _ws_send_safe(
                websocket,
                {"type": "error", "message": "Unable to stream replay data for this session."},
            )
            await websocket.close()
        except Exception:
            pass
    finally:
        ws_concurrency.release(client_fp)
