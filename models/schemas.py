from typing import Optional, List, Any, Literal
from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    session_id: Optional[str] = Field(
        default=None,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    user: str = Field(default="Guest", max_length=40)
    active_year: Optional[int] = Field(default=None, ge=2018, le=2027)
    active_event: Optional[str] = Field(default=None, max_length=120)
    active_session: Optional[str] = Field(default=None, max_length=24)
    replay_lap: Optional[int] = Field(default=None, ge=1, le=120)

    @field_validator("question")
    @classmethod
    def sanitize_question(cls, val: str) -> str:
        # Strip ASCII control characters (except newline/tab)
        cleaned = "".join(ch for ch in val if ch in ("\n", "\t") or ord(ch) >= 32).strip()
        if len(cleaned) < 2:
            raise ValueError("Question must be at least 2 characters long.")
        return cleaned


class VisualData(BaseModel):
    type: str = Field(..., max_length=32)
    title: str = Field(..., max_length=160)
    data: Any


class ChatAction(BaseModel):
    type: Literal["open_telemetry", "jump_replay"]
    label: str = Field(..., max_length=120)
    year: int
    event: str = Field(..., max_length=120)
    session: str = Field(default="R", max_length=24)
    drivers: List[str] = Field(default_factory=list)
    lap: Optional[int] = None


class ChatResponse(BaseModel):
    session_id: str
    text: str
    citations: List[str]
    visual_data: Optional[VisualData] = None
    actions: List[ChatAction] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    quota_remaining: Optional[int] = None
    quota_limit: Optional[int] = None


class SupervisorOutput(BaseModel):
    year: Optional[int] = None
    event: Optional[str] = None
    session_type: Optional[str] = None
    standalone_question: Optional[str] = None
    next_node: Literal[
        "ScheduleWorker",
        "SeasonResultsWorker",
        "ResultsWorker",
        "LapsWorker",
        "TelemetryWorker",
        "WeatherWorker",
        "StrategyWorker",
        "SimulationWorker",
        "IncidentWorker",
        "FINISH",
    ]
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    is_multi_step: bool = False
