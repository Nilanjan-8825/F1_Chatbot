import contextvars
import logging
import operator
import os
import time
import uuid
from typing import TypedDict, Annotated, List, Literal, Dict, Any, Optional, Callable

import requests
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_experimental.agents.agent_toolkits.pandas.base import create_pandas_dataframe_agent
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


class PandasStepCallbackHandler(BaseCallbackHandler):
    """Streams live Python pandas tool execution steps from inside a worker agent."""

    def __init__(self, worker_name: str):
        super().__init__()
        self.worker_name = worker_name
        self._active_step_id: Optional[str] = None
        self._step_counter = 0

    def on_tool_start(self, serialized: Dict[str, Any], input_str: str, **kwargs: Any) -> None:
        self._step_counter += 1
        step_id = f"{self.worker_name}_tool_{uuid.uuid4().hex[:6]}"
        self._active_step_id = step_id

        # Extract a concise single-line preview of the pandas query if possible
        preview = None
        if isinstance(input_str, str) and input_str.strip():
            cleaned = input_str.strip()
            if cleaned.startswith("{") and "query" in cleaned:
                preview = "Running pandas calculation"
            else:
                first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
                preview = first_line[:90] + ("…" if len(first_line) > 90 else "")

        emit_step(
            step_id,
            self.worker_name,
            "running",
            f"Executing pandas analysis (step {self._step_counter})...",
            detail=preview,
        )

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        if self._active_step_id:
            emit_step(
                self._active_step_id,
                self.worker_name,
                "done",
                f"Completed pandas analysis (step {self._step_counter})",
            )
            self._active_step_id = None


llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=os.getenv("llm_key"),
    temperature=0,
)

_season_results_cache: Dict[int, pd.DataFrame] = {}


def get_season_results_df(year: int) -> pd.DataFrame:
    """
    Fetch all completed Grand Prix results for an entire F1 season via Jolpica/Ergast
    (with pagination and in-memory caching).
    """
    year = int(year)
    if year in _season_results_cache:
        return _season_results_cache[year]

    logger.info("Fetching full season race results for %s from Jolpica API", year)
    rows: List[Dict[str, Any]] = []
    seen = set()

    try:
        offset = 0
        limit = 100
        while True:
            url = f"https://api.jolpi.ca/ergast/f1/{year}/results.json"
            resp = requests.get(url, params={"limit": limit, "offset": offset}, timeout=12)
            resp.raise_for_status()
            mr_data = resp.json().get("MRData", {})
            total = int(mr_data.get("total", 0))
            races = mr_data.get("RaceTable", {}).get("Races", [])

            if not races:
                break

            for race in races:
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

            offset += limit
            if offset >= total:
                break
    except Exception as e:
        logger.warning("Jolpica season results fetch failed for %s: %s", year, e)

    df = pd.DataFrame(rows)
    if not df.empty:
        df.sort_values(by=["Round", "Position"], inplace=True, ignore_index=True)
        _season_results_cache[year] = df
        logger.info("Loaded %d driver-race result rows across %d rounds for %s", len(df), df["Round"].nunique(), year)

    return df


class F1AgentState(TypedDict, total=False):
    user_query: str
    year: int
    event: str
    session_type: str
    context: Annotated[List[str], operator.add]
    next_node: str
    needs_clarification: bool
    clarification_question: Optional[str]


def create_specialized_f1_agent(agent_type: str, year: int, event: str, session_str: str):
    """
    Dynamically fetches data from FastF1 / Ergast APIs and wraps it into a customized Pandas Dataframe Agent.
    """
    if agent_type == "schedule":
        df = pd.DataFrame(FastF1Service.get_schedule(year))
        specialized_instructions = (
            "You are looking at the season schedule. Look at the 'EventFormat' column "
            "to find Sprint weekends (formats like 'sprint' or 'sprint_qualifying'). "
            "Use 'OfficialEventName' or 'Location' to filter circuits."
        )

    elif agent_type == "season_results":
        df = get_season_results_df(year)
        if df.empty:
            raise ValueError(f"No completed race results available yet for the {year} F1 season.")
        specialized_instructions = (
            f"You are analyzing ALL completed Grand Prix race results across the entire {year} season.\n"
            "Each row is one driver's result in one race round.\n"
            "Key columns:\n"
            "- 'Round': Sequential championship round number (1, 2, 3, ...).\n"
            "- 'RaceName', 'Country', 'Date': Grand Prix details.\n"
            "- 'Driver' (3-letter code) and 'FullName': Driver identifiers.\n"
            "- 'Team': Constructor name.\n"
            "- 'Position': Numeric finishing position (1 = Winner, <= 3 = Podium).\n"
            "- 'IsPodium': Boolean True if Position is 1, 2, or 3.\n"
            "- 'IsWin': Boolean True if Position is 1.\n"
            "- 'Points': Championship points scored in that Grand Prix.\n"
            "- 'Status': Finishing or DNF reason.\n"
            "STREAK CALCULATION RULE: To find consecutive streaks (e.g. longest podium streak or win streak), "
            "get `all_rounds = sorted(df['Round'].unique())`. For each driver, iterate across `all_rounds` in order: "
            "if the driver achieved the condition (e.g. `IsPodium == True`) in that round, increment current streak "
            "and track max streak (along with start/end races); if not (including missed rounds), reset current streak to 0."
        )

    elif agent_type == "results":
        session = FastF1Service.get_session(year, event, session_str)
        df = pd.DataFrame(session.results)
        specialized_instructions = (
            "You are analyzing race/session results for a single event. Useful columns include:\n"
            "- 'Position': Final finishing position.\n"
            "- 'GridPosition': Starting position.\n"
            "- 'Points': Points scored.\n"
            "- 'Status': Indicates finishes, accidents, mechanical DNFs, or laps down.\n"
            "- 'Time': Total gap or finishing time."
        )

    elif agent_type == "laps":
        session = FastF1Service.get_session(year, event, session_str)
        df = pd.DataFrame(session.laps)
        specialized_instructions = (
            "You are analyzing lap-by-lap timing. Crucial rules:\n"
            "- 'LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time' are timedelta objects. "
            "To find the fastest time, use .min(). To sort times, convert or use pandas timedelta methods.\n"
            "- 'Compound' indicates tire choices ('SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET').\n"
            "- 'Stint' tracks tire stints sequentially.\n"
            "- Use 'Driver' (e.g., 'VER', 'HAM') to filter down to specific drivers."
        )

    elif agent_type == "telemetry":
        session = FastF1Service.get_session(year, event, session_str, with_telemetry=True)
        df = session.laps.pick_fastest().get_telemetry()
        specialized_instructions = (
            "You are handling high-frequency car telemetry (Speed, RPM, Throttle, Brake, Gear, DRS).\n"
            "- 'Speed' is in km/h.\n"
            "- 'Throttle' is 0-100.\n"
            "- 'Brake' is a boolean (True/False).\n"
            "- 'Distance' measures progression down the track matrix. Use it as your X-axis reference."
        )

    elif agent_type == "weather":
        session = FastF1Service.get_session(year, event, session_str, with_weather=True)
        df = pd.DataFrame(session.weather_data)
        specialized_instructions = (
            "You are analyzing weather conditions during an F1 session. Available columns include:\n"
            "- 'Time': Timestamp relative to session start.\n"
            "- 'AirTemp': Air temperature in Celsius.\n"
            "- 'TrackTemp': Track surface temperature in Celsius.\n"
            "- 'Humidity': Relative humidity percentage.\n"
            "- 'WindSpeed': Wind speed in m/s.\n"
            "- 'WindDirection': Wind direction in degrees.\n"
            "- 'Rainfall': Boolean indicating if it was raining.\n"
            "- 'Pressure': Atmospheric pressure in mbar.\n"
            "Use this data to describe weather patterns, identify rain periods, "
            "and correlate conditions with session events."
        )

    elif agent_type == "strategy":
        session = FastF1Service.get_session(year, event, session_str)
        strategy_cols = [
            "Driver", "LapNumber", "LapTime", "Stint", "Compound",
            "TyreLife", "PitInTime", "PitOutTime", "Position",
            "Sector1Time", "Sector2Time", "Sector3Time",
        ]
        available_cols = [c for c in strategy_cols if c in session.laps.columns]
        df = pd.DataFrame(session.laps[available_cols])
        specialized_instructions = (
            "You are analyzing race strategy and tire management. Key columns:\n"
            "- 'Stint': Sequential stint number (increments after each pit stop).\n"
            "- 'Compound': Tire compound ('SOFT', 'MEDIUM', 'HARD', 'INTERMEDIATE', 'WET').\n"
            "- 'TyreLife': Number of laps on the current set of tires.\n"
            "- 'PitInTime': Time the car entered pit lane (NaT if no pit stop on this lap).\n"
            "- 'PitOutTime': Time the car exited pit lane.\n"
            "- 'LapTime': Total lap time (timedelta). Use .total_seconds() for numerical comparisons.\n"
            "To find pit stops, look for rows where PitInTime is not NaT.\n"
            "To analyze tire degradation, compare LapTime vs TyreLife grouped by Compound and Stint.\n"
            "To compare strategies between drivers, group by Driver and Stint."
        )

    else:
        raise ValueError(f"Unknown agent type: {agent_type}")

    dataframe_agent_system_prompt = f"""
You are a senior F1 Data Analyst working with a specialized pandas dataframe (`df`) containing {agent_type.upper()} data.

---
SPECIALIZED AGENT KNOWLEDGE:
{specialized_instructions}
---

Columns available in this specific Dataframe:
{list(df.columns)}

Sample reference rows:
{df.head(2).to_string()}

Your job is to answer the user's specific question by writing and executing Python pandas code.

IMPORTANT CODE RULES:
1. NEVER rely on your pre-trained knowledge. If the data is not in the dataframe, do not make it up.
2. PARTIAL ANSWERS ARE REQUIRED: If the user asks a multi-part question and your dataframe only contains data for ONE part (e.g., you have results data but no tire data), answer the part you CAN solve using python and explicitly state "I do not have the data for the rest" so the supervisor knows to route to another worker.
3. You MUST use the python_repl_ast tool to execute code.
4. NEVER explain code before executing it.
5. Store the final numerical/text result in variable `result`.
6. The last line of code must be exactly `result`.
"""

    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=False,
        allow_dangerous_code=True,
        agent_type="tool-calling",
        handle_parsing_errors=True,
        prefix=dataframe_agent_system_prompt,
    )
    return agent, df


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
        "Reviewing gathered data..." if has_prior_context else "Analyzing query & selecting specialized F1 agent...",
    )

    supervisor_prompt = """
You are the F1 Data Orchestrator, an intelligent supervisor agent tasked with answering complex Formula 1 questions.
Your job is to break down the user's request, identify the required data types, route execution to the appropriate worker nodes, analyze the data added to the shared state, and finish when all required information is gathered.

Available Workers:
1. 'ScheduleWorker': For season calendar formats, race counts, and race venues/dates. (Requires only `year`.)
2. 'SeasonResultsWorker': For FULL-SEASON results, statistics, streaks (podium streaks, win streaks, points streaks), total wins/podiums/DNFs across a year, championship standings, or comparing drivers across all races of a season. (Requires only `year` — does NOT need `event`!)
3. 'ResultsWorker': For finishing positions, points, grids, and statuses (DNFs) of ONE specific Grand Prix.
4. 'LapsWorker': For lap times, sector times, tire compounds, and stint timelines of ONE specific Grand Prix.
5. 'TelemetryWorker': For speed traps, throttle profiles, braking points, and gears of ONE specific Grand Prix.
6. 'WeatherWorker': For weather conditions during a specific session — temperature, humidity, wind, rainfall, and track temperature.
7. 'StrategyWorker': For tire strategy, pit stops, stint analysis, compound choices, undercuts/overcuts, and tire degradation of ONE specific Grand Prix.

BEFORE routing to any worker, check if the query has enough info. Set needs_clarification=True, next_node='FINISH', and provide a clarification_question ONLY IF:
1. **Year is missing**: The user does not specify a year (e.g., "Who won Monaco GP?"). Ask which year.
2. **Event is missing for a SINGLE-SESSION question**: The user asks about a single race's laps/telemetry/weather/strategy/winner (e.g., "What was the fastest lap?") without naming a Grand Prix. (Do NOT ask for an event if the question is about the whole season, streaks, standings, or schedule!)
3. **Country is ambiguous**: The user mentions a country that hosts multiple GPs without specifying which one:
   - USA/United States → Miami GP, United States GP (Austin/COTA), Las Vegas GP
   - Italy → Italian GP (Monza), Emilia Romagna GP (Imola)

Do NOT ask for clarification if:
- The query is about the full season (streaks, total wins/podiums, season standings, or season schedule) and `year` is known — route to `SeasonResultsWorker` or `ScheduleWorker`.
- The user explicitly names both year and a specific event.
- `Current State Context` already contains the answer from a worker — in that case set `next_node='FINISH'` and `needs_clarification=False`!

User Query: {user_query}
Current State Context: {context}
"""
    structured_llm = llm.with_structured_output(SupervisorOutput)

    formatted_prompt = supervisor_prompt.format(
        user_query=state.get("user_query", ""),
        context="\n".join(state.get("context", [])),
    )

    response = structured_llm.invoke([HumanMessage(content=formatted_prompt)])

    if response.needs_clarification:
        logger.info("Supervisor requested clarification: %s", response.clarification_question)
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
        logger.info("Supervisor -> FINISH")
        emit_step(sup_step_id, "Supervisor Orchestrator", "done", "All required F1 data gathered")
    else:
        friendly = WORKER_FRIENDLY_NAMES.get(response.next_node, response.next_node)
        scope_txt = (
            f"{resolved_year} Season"
            if response.next_node in ("ScheduleWorker", "SeasonResultsWorker")
            else f"{resolved_year} {resolved_event} ({resolved_session})"
        )
        logger.info("Supervisor -> %s [%s]", response.next_node, scope_txt)
        emit_step(sup_step_id, "Supervisor Orchestrator", "done", f"Routed to {friendly} • {scope_txt}")

    return {
        "year": resolved_year,
        "event": resolved_event,
        "session_type": resolved_session,
        "next_node": response.next_node,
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


def _run_worker(agent_type: str, node_key: str, label: str, state: F1AgentState) -> Dict[str, List[str]]:
    friendly = WORKER_FRIENDLY_NAMES.get(node_key, node_key)
    load_step_id = f"{node_key}_load_{uuid.uuid4().hex[:6]}"
    year = state.get("year", 2024)
    event = state.get("event", "Bahrain")
    session_str = state.get("session_type", "R")

    t0 = time.perf_counter()
    emit_step(load_step_id, friendly, "running", f"Loading {label.lower()} dataset...")

    try:
        agent, df = create_specialized_f1_agent(agent_type, year, event, session_str)
        emit_step(load_step_id, friendly, "done", f"Loaded {label.lower()} ({len(df)} rows)")

        cb = PandasStepCallbackHandler(friendly)
        res = agent.invoke({"input": state["user_query"]}, config={"callbacks": [cb]})
        elapsed = time.perf_counter() - t0
        logger.info("Worker [%s] finished in %.2fs", node_key, elapsed)
        return {"context": [f"[{label}]: {res['output']}"]}
    except Exception as e:
        logger.warning("Worker [%s] failed: %s", node_key, e)
        emit_step(load_step_id, friendly, "error", f"Could not load {label.lower()}: {e}")
        return {"context": [f"[{label}]: Could not retrieve data ({e})."]}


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

workflow.add_edge("ScheduleWorker", "Supervisor")
workflow.add_edge("SeasonResultsWorker", "Supervisor")
workflow.add_edge("ResultsWorker", "Supervisor")
workflow.add_edge("LapsWorker", "Supervisor")
workflow.add_edge("TelemetryWorker", "Supervisor")
workflow.add_edge("WeatherWorker", "Supervisor")
workflow.add_edge("StrategyWorker", "Supervisor")

f1_chatbot = workflow.compile()
