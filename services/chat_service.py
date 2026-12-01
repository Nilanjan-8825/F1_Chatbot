import ast
import concurrent.futures
import contextvars
import io
import logging
import operator
import os
import re
import time
import uuid
from contextlib import redirect_stdout
from typing import TypedDict, Annotated, List, Literal, Dict, Any, Optional, Callable, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

from services.fastf1_service import FastF1Service
from models.schemas import SupervisorOutput

load_dotenv()

logger = logging.getLogger("f1.chat_agent")

# Per-request context variable for streaming intermediate agent steps to SSE clients
step_emitter_var: contextvars.ContextVar[Optional[Callable[[Dict[str, Any]], None]]] = contextvars.ContextVar(
    "step_emitter", default=None
)

WORKER_FRIENDLY_NAMES: Dict[str, str] = {
    "Supervisor": "Supervisor Orchestrator",
    "ScheduleWorker": "Season Schedule Agent",
    "SeasonResultsWorker": "Season Results Agent",
    "ResultsWorker": "Race Results Agent",
    "LapsWorker": "Lap Timing Agent",
    "TelemetryWorker": "Car Telemetry Agent",
    "WeatherWorker": "Weather Analysis Agent",
    "StrategyWorker": "Tire Strategy Agent",
}


def emit_step(
    step_id: str,
    node: str,
    status: str,
    label: str,
    detail: Optional[str] = None,
) -> None:
    emitter = step_emitter_var.get()
    if emitter is not None:
        emitter(
            {
                "type": "step",
                "id": step_id,
                "node": node,
                "status": status,
                "label": label,
                "detail": detail,
            }
        )


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


# Configure Gemini 3+ WITHOUT `temperature=0` (Gemini 3 docs & LangChain warn
# temperature < 1.0 causes repetition/infinite loops) and with `thinking_level="low"`
# so routing, pandas codegen, and synthesis complete in ~1-2s per call instead of
# burning thousands of reasoning tokens & hitting RPM rate-limit backoff.
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=os.getenv("llm_key"),
    thinking_level="low",
    max_retries=2,
    timeout=35,
)

_season_results_cache: Dict[int, pd.DataFrame] = {}


def _fetch_ergast_page(year: int, limit: int, offset: int) -> Dict[str, Any]:
    url = f"https://api.jolpi.ca/ergast/f1/{year}/results.json"
    resp = requests.get(url, params={"limit": limit, "offset": offset}, timeout=10)
    resp.raise_for_status()
    return resp.json().get("MRData", {})


def get_season_results_df(year: int) -> pd.DataFrame:
    """
    Fetch all completed Grand Prix results for an entire F1 season via Jolpica/Ergast
    using parallel page requests and in-memory caching.
    """
    year = int(year)
    if year in _season_results_cache:
        return _season_results_cache[year]

    t0 = time.perf_counter()
    logger.info("Fetching full season race results for %s from Jolpica API", year)
    limit = 100
    all_races: List[Dict[str, Any]] = []

    try:
        first_mr = _fetch_ergast_page(year, limit, 0)
        total = int(first_mr.get("total", 0))
        all_races.extend(first_mr.get("RaceTable", {}).get("Races", []))

        if total > limit:
            offsets = list(range(limit, total, limit))
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(offsets))) as pool:
                futures = [pool.submit(_fetch_ergast_page, year, limit, off) for off in offsets]
                for fut in futures:
                    mr = fut.result()
                    all_races.extend(mr.get("RaceTable", {}).get("Races", []))
    except Exception as e:
        logger.warning("Jolpica season results fetch failed for %s: %s", year, e)

    rows: List[Dict[str, Any]] = []
    seen = set()
    for race in all_races:
        round_num = int(race.get("round", 0))
        race_name = race.get("raceName", "")
        race_date = race.get("date", "")
        country = race.get("Circuit", {}).get("Location", {}).get("country", "")

        for res in race.get("Results", []):
            drv_info = res.get("Driver", {})
            drv_code = drv_info.get("code") or drv_info.get("familyName", "")[:3].upper()
            dedup_key = (round_num, drv_code)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            full_name = f"{drv_info.get('givenName', '')} {drv_info.get('familyName', '')}".strip()
            pos_str = str(res.get("position", ""))
            pos_num = int(pos_str) if pos_str.isdigit() else None
            grid_str = str(res.get("grid", ""))
            grid_num = int(grid_str) if grid_str.isdigit() else None

            rows.append({
                "Round": round_num,
                "RaceName": race_name,
                "Country": country,
                "Date": race_date,
                "Driver": drv_code,
                "FullName": full_name,
                "Team": res.get("Constructor", {}).get("name", ""),
                "GridPosition": grid_num,
                "Position": pos_num,
                "ClassifiedPosition": res.get("positionText", ""),
                "IsPodium": bool(pos_num is not None and pos_num <= 3),
                "IsWin": bool(pos_num == 1),
                "Points": float(res.get("points", 0.0)),
                "Laps": int(res.get("laps", 0)) if str(res.get("laps", "")).isdigit() else 0,
                "Status": res.get("status", ""),
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df.sort_values(by=["Round", "Position"], inplace=True, ignore_index=True)
        _season_results_cache[year] = df
        logger.info(
            "Loaded %d result rows across %d rounds for %s in %.2fs",
            len(df),
            df["Round"].nunique(),
            year,
            time.perf_counter() - t0,
        )

    return df


class F1AgentState(TypedDict, total=False):
    user_query: str
    year: int
    event: str
    session_type: str
    context: Annotated[List[str], operator.add]
    next_node: str
    is_multi_step: bool
    worker_steps: int
    needs_clarification: bool
    clarification_question: Optional[str]


def _load_worker_dataframe(agent_type: str, year: int, event: str, session_str: str) -> Tuple[pd.DataFrame, str]:
    """Load the compact target DataFrame and domain instructions for a worker."""
    if agent_type == "schedule":
        raw_df = pd.DataFrame(FastF1Service.get_schedule(year))
        keep = [
            c for c in (
                "RoundNumber", "Country", "Location", "EventName",
                "OfficialEventName", "EventDate", "EventFormat",
            ) if c in raw_df.columns
        ]
        df = raw_df[keep].copy() if keep else raw_df
        instructions = (
            "Season schedule DataFrame. Use 'EventFormat' to identify Sprint weekends "
            "('sprint' / 'sprint_qualifying') and 'RoundNumber' > 0 to exclude pre-season testing."
        )

    elif agent_type == "season_results":
        df = get_season_results_df(year)
        if df.empty:
            raise ValueError(f"No completed race results available yet for the {year} F1 season.")
        instructions = (
            f"All completed Grand Prix race results across the {year} season (one row per driver per Round).\n"
            "- 'Round': sequential championship round integer.\n"
            "- 'Position': finishing position integer (1 = win, <= 3 = podium).\n"
            "- 'IsPodium': True if Position in (1, 2, 3); 'IsWin': True if Position == 1.\n"
            "STREAK RULE: Sort `all_rounds = sorted(df['Round'].unique())`. For each driver, iterate over "
            "`all_rounds` in order: increment current streak when the condition holds in that round, otherwise "
            "reset current streak to 0 (including missed rounds). Track max_streak, start race, and end race."
        )

    elif agent_type == "results":
        session = FastF1Service.get_session(year, event, session_str)
        raw_df = pd.DataFrame(session.results)
        keep = [
            c for c in (
                "DriverNumber", "Abbreviation", "FullName", "TeamName",
                "Position", "ClassifiedPosition", "GridPosition", "Time", "Status", "Points",
                "Q1", "Q2", "Q3",
            ) if c in raw_df.columns
        ]
        df = raw_df[keep].copy() if keep else raw_df
        instructions = (
            "Single-session classification results. 'Abbreviation' is the 3-letter driver code, "
            "'Position' is final rank, 'GridPosition' is starting grid spot, 'Status' shows finish/DNF."
        )

    elif agent_type == "laps":
        session = FastF1Service.get_session(year, event, session_str)
        raw_df = pd.DataFrame(session.laps)
        keep = [
            c for c in (
                "Driver", "LapNumber", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
                "Compound", "TyreLife", "Stint", "Position", "IsPersonalBest", "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST",
            ) if c in raw_df.columns
        ]
        df = raw_df[keep].copy() if keep else raw_df
        instructions = (
            "Lap-by-lap timing DataFrame. 'LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time' are pandas "
            "Timedelta series (use `.dt.total_seconds()` or `.min()`)."
        )

    elif agent_type == "telemetry":
        session = FastF1Service.get_session(year, event, session_str, with_telemetry=True)
        fastest = session.laps.pick_fastest()
        if fastest is None:
            fastest = session.laps.pick_fastest(only_by_time=True)
        df = pd.DataFrame(fastest.get_telemetry())
        keep = [c for c in ("Distance", "Speed", "RPM", "nGear", "Throttle", "Brake", "DRS", "Time") if c in df.columns]
        df = df[keep].copy() if keep else df
        instructions = (
            "High-frequency telemetry for the session's fastest lap ('Speed' km/h, 'Throttle' 0-100, "
            "'Brake' bool, 'nGear', 'DRS', 'Distance' meters)."
        )

    elif agent_type == "weather":
        session = FastF1Service.get_session(year, event, session_str, with_weather=True)
        df = pd.DataFrame(session.weather_data)
        instructions = (
            "Session weather DataFrame ('Time', 'AirTemp', 'TrackTemp', 'Humidity', 'WindSpeed', 'Rainfall')."
        )

    elif agent_type == "strategy":
        session = FastF1Service.get_session(year, event, session_str)
        strategy_cols = [
            "Driver", "LapNumber", "LapTime", "Stint", "Compound",
            "TyreLife", "PitInTime", "PitOutTime", "Position",
        ]
        available_cols = [c for c in strategy_cols if c in session.laps.columns]
        df = pd.DataFrame(session.laps[available_cols])
        instructions = (
            "Tire strategy & pit stops DataFrame. Pit in-laps have `PitInTime.notna()`. "
            "'LapTime' is Timedelta (use `.dt.total_seconds()`)."
        )

    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    return df, instructions


def _extract_python_code(raw_text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)\s*```", raw_text, re.DOTALL | re.IGNORECASE)
    code = match.group(1) if match else raw_text
    return code.strip()


def _execute_python_on_df(code: str, df: pd.DataFrame) -> Tuple[bool, str]:
    """
    Execute generated pandas code using a SINGLE shared globals/locals namespace
    so comprehensions, lambdas, and helper functions all resolve `df`, `pd`, `np`,
    and local variables without NameError!
    """
    shared_ns: Dict[str, Any] = {
        "__builtins__": __builtins__,
        "df": df.copy(deep=False),
        "pd": pd,
        "np": np,
    }
    stdout_buf = io.StringIO()

    try:
        tree = ast.parse(code)
        if not tree.body:
            return False, "Empty code snippet."

        with redirect_stdout(stdout_buf):
            if isinstance(tree.body[-1], ast.Expr):
                if len(tree.body) > 1:
                    prefix_mod = ast.Module(body=tree.body[:-1], type_ignores=[])
                    exec(compile(prefix_mod, "<pandas_agent>", "exec"), shared_ns, shared_ns)
                last_expr = ast.Expression(body=tree.body[-1].value)
                last_val = eval(compile(last_expr, "<pandas_agent>", "eval"), shared_ns, shared_ns)
            else:
                exec(compile(tree, "<pandas_agent>", "exec"), shared_ns, shared_ns)
                last_val = shared_ns.get("result")

        val = shared_ns.get("result", last_val)
        printed = stdout_buf.getvalue().strip()

        if isinstance(val, pd.DataFrame):
            out_str = val.head(30).to_string(index=False)
        elif isinstance(val, pd.Series):
            out_str = val.head(30).to_string()
        elif val is not None:
            out_str = str(val)
        else:
            out_str = printed

        if printed and out_str != printed:
            out_str = f"{printed}\n{out_str}".strip()

        if not out_str:
            return False, "Code ran without error but produced no output. Assign the final answer to `result`."
        return True, out_str[:5000]
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _run_pandas_analyst(
    df: pd.DataFrame,
    instructions: str,
    question: str,
    friendly_name: str,
) -> str:
    """
    Single-shot (with up to 2 self-correction retries) pandas code generator + executor.
    Replaces 15-iteration create_pandas_dataframe_agent to avoid comprehension NameErrors
    and multi-minute rate-limit loops.
    """
    dtypes_summary = ", ".join(f"{col} ({dtype})" for col, dtype in df.dtypes.items())
    sample_rows = df.head(2).to_string(index=False)

    system_msg = f"""You are an expert F1 Python/Pandas analyst.
Write concise Python code using the preloaded DataFrame `df` (plus `pd` and `np`) to answer the user's question.

Dataset notes:
{instructions}

Columns & dtypes:
{dtypes_summary}

First 2 rows:
{sample_rows}

Rules:
1. Output ONLY a single ```python ... ``` code block — no explanation text.
2. Assign the final answer (dict, list of dicts, DataFrame, or summary string with exact numbers/names) to a variable named `result`.
3. Never fabricate facts outside `df`.
"""
    messages: List[Any] = [
        SystemMessage(content=system_msg),
        HumanMessage(content=f"Question: {question}"),
    ]

    last_err = ""
    for attempt in range(1, 4):
        step_id = f"py_{uuid.uuid4().hex[:6]}"
        emit_step(
            step_id,
            friendly_name,
            "running",
            "Generating & running pandas query..." if attempt == 1 else f"Refining pandas query (attempt {attempt})...",
        )
        t_llm = time.perf_counter()
        ai_msg = llm.invoke(messages)
        code = _extract_python_code(_extract_text(ai_msg.content))

        first_line = next((ln.strip() for ln in code.splitlines() if ln.strip()), "")
        ok, output = _execute_python_on_df(code, df)
        logger.info(
            "%s attempt %d (llm=%.2fs, ok=%s)",
            friendly_name,
            attempt,
            time.perf_counter() - t_llm,
            ok,
        )

        if ok:
            emit_step(
                step_id,
                friendly_name,
                "done",
                "Computed answer from F1 dataset",
                detail=first_line[:90] if first_line else None,
            )
            return output

        last_err = output
        emit_step(step_id, friendly_name, "error", f"Retrying after {output.splitlines()[0][:70]}")
        messages.append(ai_msg)
        messages.append(
            HumanMessage(
                content=f"Execution failed with `{output}`. Fix the Python code and assign the final output to `result`."
            )
        )

    return f"Analysis could not complete cleanly: {last_err}"


def supervisor_node(state: F1AgentState):
    """
    Acts as the orchestrator. Extracts parameters and routes to the correct specialized worker node.
    """
    sup_step_id = f"supervisor_{uuid.uuid4().hex[:6]}"
    has_prior_context = any("]: " in c and "Chat History" not in c for c in state.get("context", []))
    emit_step(
        sup_step_id,
        "Supervisor Orchestrator",
        "running",
        "Checking if additional F1 data is needed..." if has_prior_context else "Routing question to specialized F1 agent...",
    )

    supervisor_prompt = """You are the F1 Data Orchestrator routing Formula 1 questions to specialized data workers.

Available Workers:
1. 'ScheduleWorker': Season calendar formats, race counts, and race venues/dates. (Needs only `year`.)
2. 'SeasonResultsWorker': FULL-SEASON results, streaks (podium streaks, win streaks, points streaks), total wins/podiums/DNFs across a year, championship standings, or comparing drivers across all races of a season. (Needs only `year` — does NOT need `event`!)
3. 'ResultsWorker': Finishing positions, points, grids, and statuses (DNFs) of ONE specific Grand Prix.
4. 'LapsWorker': Lap times, sector times, speed traps, tire compounds, and stints of ONE specific Grand Prix.
5. 'TelemetryWorker': High-frequency car telemetry (throttle/brake/RPM/DRS trace) of ONE specific Grand Prix.
6. 'WeatherWorker': Weather conditions during a specific session (temperature, humidity, wind, rain).
7. 'StrategyWorker': Tire strategy, pit stops, stint lengths, undercuts/overcuts, and degradation of ONE specific Grand Prix.

Clarification Rules (set `needs_clarification=True, next_node='FINISH'` ONLY IF):
1. `year` is missing and not inferable from context.
2. Question is about a SINGLE race/session (laps/telemetry/weather/strategy/single-race winner) and `event` is missing. (NEVER ask for `event` on full-season streak/standings/schedule questions!)
3. Ambiguous multi-GP country ("US race" -> Miami / Austin / Las Vegas; "Italy race" -> Monza / Imola).

Multi-Step Rule:
- Set `is_multi_step=False` if ONE worker can answer the question (true for >90% of queries).
- Set `is_multi_step=True` ONLY if the question explicitly combines two distinct domains (e.g., "Who won AND was it raining?").
- If `Current State Context` already has the data needed to answer `User Query`, set `next_node='FINISH'`.

User Query: {user_query}
Current State Context: {context}
"""
    t0 = time.perf_counter()
    structured_llm = llm.with_structured_output(SupervisorOutput)
    formatted_prompt = supervisor_prompt.format(
        user_query=state.get("user_query", ""),
        context="\n".join(state.get("context", [])),
    )

    response = structured_llm.invoke([HumanMessage(content=formatted_prompt)])
    sup_elapsed = time.perf_counter() - t0

    if response.needs_clarification:
        logger.info("Supervisor -> clarification (%.2fs): %s", sup_elapsed, response.clarification_question)
        emit_step(sup_step_id, "Supervisor Orchestrator", "done", "Clarification needed from user")
        return {
            "next_node": "FINISH",
            "needs_clarification": True,
            "clarification_question": response.clarification_question,
        }

    resolved_year = response.year or state.get("year") or 2024
    resolved_event = response.event or state.get("event") or "Bahrain"
    resolved_session = response.session_type or state.get("session_type") or "R"

    if response.next_node == "FINISH":
        logger.info("Supervisor -> FINISH (%.2fs)", sup_elapsed)
        emit_step(sup_step_id, "Supervisor Orchestrator", "done", "All required F1 data gathered")
    else:
        friendly = WORKER_FRIENDLY_NAMES.get(response.next_node, response.next_node)
        scope_txt = (
            f"{resolved_year} Season"
            if response.next_node in ("ScheduleWorker", "SeasonResultsWorker")
            else f"{resolved_year} {resolved_event} ({resolved_session})"
        )
        logger.info(
            "Supervisor -> %s [%s] (multi_step=%s, %.2fs)",
            response.next_node,
            scope_txt,
            response.is_multi_step,
            sup_elapsed,
        )
        emit_step(sup_step_id, "Supervisor Orchestrator", "done", f"Routed to {friendly} • {scope_txt}")

    return {
        "year": resolved_year,
        "event": resolved_event,
        "session_type": resolved_session,
        "next_node": response.next_node,
        "is_multi_step": bool(response.is_multi_step),
        "needs_clarification": False,
        "clarification_question": None,
    }


VALID_WORKER_NODES = {
    "ScheduleWorker",
    "SeasonResultsWorker",
    "ResultsWorker",
    "LapsWorker",
    "TelemetryWorker",
    "WeatherWorker",
    "StrategyWorker",
}


def supervisor_router(
    state: F1AgentState,
) -> Literal[
    "ScheduleWorker",
    "SeasonResultsWorker",
    "ResultsWorker",
    "LapsWorker",
    "TelemetryWorker",
    "WeatherWorker",
    "StrategyWorker",
    "__end__",
]:
    next_step = state.get("next_node", "FINISH")
    if next_step == "FINISH" or next_step not in VALID_WORKER_NODES:
        return END
    return next_step


def post_worker_router(state: F1AgentState) -> Literal["Supervisor", "__end__"]:
    """
    Skip the redundant second Supervisor LLM round-trip on single-intent questions,
    and cap multi-step queries at 2 worker calls maximum.
    """
    if not state.get("is_multi_step", False):
        return END
    if state.get("worker_steps", 0) >= 2:
        return END
    return "Supervisor"


def _run_worker(agent_type: str, node_key: str, label: str, state: F1AgentState) -> Dict[str, Any]:
    friendly = WORKER_FRIENDLY_NAMES.get(node_key, node_key)
    load_step_id = f"{node_key}_load_{uuid.uuid4().hex[:6]}"
    year = state.get("year", 2024)
    event = state.get("event", "Bahrain")
    session_str = state.get("session_type", "R")
    prev_steps = int(state.get("worker_steps", 0))

    t0 = time.perf_counter()
    emit_step(load_step_id, friendly, "running", f"Loading {label.lower()}...")

    try:
        df, instructions = _load_worker_dataframe(agent_type, year, event, session_str)
        emit_step(load_step_id, friendly, "done", f"Loaded {label.lower()} ({len(df)} rows)")

        output = _run_pandas_analyst(df, instructions, state["user_query"], friendly)
        logger.info("Worker [%s] finished in %.2fs", node_key, time.perf_counter() - t0)
        return {
            "context": [f"[{label}]: {output}"],
            "worker_steps": prev_steps + 1,
        }
    except Exception as e:
        logger.warning("Worker [%s] failed after %.2fs: %s", node_key, time.perf_counter() - t0, e)
        emit_step(load_step_id, friendly, "error", f"Could not load {label.lower()}: {e}")
        return {
            "context": [f"[{label}]: Could not retrieve data ({e})."],
            "worker_steps": prev_steps + 1,
        }


def schedule_worker_node(state: F1AgentState):
    return _run_worker("schedule", "ScheduleWorker", "Schedule Data", state)


def season_results_worker_node(state: F1AgentState):
    return _run_worker("season_results", "SeasonResultsWorker", "Season Results Data", state)


def results_worker_node(state: F1AgentState):
    return _run_worker("results", "ResultsWorker", "Results Data", state)


def laps_worker_node(state: F1AgentState):
    return _run_worker("laps", "LapsWorker", "Laps Data", state)


def telemetry_worker_node(state: F1AgentState):
    return _run_worker("telemetry", "TelemetryWorker", "Telemetry Data", state)


def weather_worker_node(state: F1AgentState):
    return _run_worker("weather", "WeatherWorker", "Weather Data", state)


def strategy_worker_node(state: F1AgentState):
    return _run_worker("strategy", "StrategyWorker", "Strategy Data", state)


workflow = StateGraph(F1AgentState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("ScheduleWorker", schedule_worker_node)
workflow.add_node("SeasonResultsWorker", season_results_worker_node)
workflow.add_node("ResultsWorker", results_worker_node)
workflow.add_node("LapsWorker", laps_worker_node)
workflow.add_node("TelemetryWorker", telemetry_worker_node)
workflow.add_node("WeatherWorker", weather_worker_node)
workflow.add_node("StrategyWorker", strategy_worker_node)

workflow.set_entry_point("Supervisor")

workflow.add_conditional_edges(
    "Supervisor",
    supervisor_router,
    {
        "ScheduleWorker": "ScheduleWorker",
        "SeasonResultsWorker": "SeasonResultsWorker",
        "ResultsWorker": "ResultsWorker",
        "LapsWorker": "LapsWorker",
        "TelemetryWorker": "TelemetryWorker",
        "WeatherWorker": "WeatherWorker",
        "StrategyWorker": "StrategyWorker",
        END: END,
    },
)

for _worker_name in VALID_WORKER_NODES:
    workflow.add_conditional_edges(
        _worker_name,
        post_worker_router,
        {
            "Supervisor": "Supervisor",
            END: END,
        },
    )

f1_chatbot = workflow.compile()
