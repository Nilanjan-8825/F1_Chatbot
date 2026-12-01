from typing import Optional, List, Any, Literal
from pydantic import BaseModel


class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    user: str = "guest"


class VisualData(BaseModel):
    type: str
    title: str
    data: Any


class ChatResponse(BaseModel):
    session_id: str
    text: str
    citations: List[str]
    visual_data: Optional[VisualData] = None
    needs_clarification: bool = False
    clarification_question: Optional[str] = None


class SupervisorOutput(BaseModel):
    year: Optional[int] = None
    event: Optional[str] = None
    session_type: Optional[str] = None
    next_node: Literal[
        "ScheduleWorker",
        "SeasonResultsWorker",
        "ResultsWorker",
        "LapsWorker",
        "TelemetryWorker",
        "WeatherWorker",
        "StrategyWorker",
        "FINISH",
    ]
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    is_multi_step: bool = False
