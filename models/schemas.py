from datetime import date
import re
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


_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{2,32}$")
_DRIVER_CODE_CLEAN_RE = re.compile(r"^[A-Z0-9]{2,4}$")
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_SAFE_DATA_IMAGE_RE = re.compile(r"^data:image/(png|jpeg|jpg|webp);base64,[A-Za-z0-9+/=]+$")


class UserAvatarSpec(BaseModel):
    type: Literal["google", "driver", "custom", "initials"] = "initials"
    id: Optional[str] = Field(default=None, max_length=32)
    code: Optional[str] = Field(default=None, max_length=4)
    number: Optional[int] = Field(default=None, ge=0, le=99)
    label: Optional[str] = Field(default=None, max_length=40)
    team: Optional[str] = Field(default=None, max_length=48)
    color: Optional[str] = Field(default=None, max_length=12)
    src: Optional[str] = Field(default=None, max_length=45000)

    @field_validator("code")
    @classmethod
    def validate_avatar_code(cls, val: Optional[str]) -> Optional[str]:
        if not val:
            return None
        up = val.strip().upper()
        return up if _DRIVER_CODE_CLEAN_RE.match(up) else None

    @field_validator("color")
    @classmethod
    def validate_avatar_color(cls, val: Optional[str]) -> Optional[str]:
        if not val:
            return None
        c = val.strip()
        return c if _HEX_COLOR_RE.match(c) else "#E10600"

    @field_validator("src")
    @classmethod
    def validate_avatar_src(cls, val: Optional[str]) -> Optional[str]:
        if not val:
            return None
        s = val.strip()
        if not _SAFE_DATA_IMAGE_RE.match(s):
            raise ValueError("Custom avatar must be a compressed PNG, JPEG, or WebP data URL.")
        return s


class UserProfileUpdate(BaseModel):
    """
    Validated user profile payload. Note `email` is intentionally excluded so
    authenticated email identity remains cryptographically immutable.
    """

    full_name: str = Field(..., min_length=1, max_length=60)
    username: str = Field(..., min_length=2, max_length=32)
    date_of_birth: Optional[str] = Field(default="", max_length=10)
    country: Optional[str] = Field(default="", max_length=56)
    favorite_driver: Optional[str] = Field(default="", max_length=4)
    followed_drivers: List[str] = Field(default_factory=list, max_length=12)
    avatar: Optional[UserAvatarSpec] = None

    @field_validator("full_name")
    @classmethod
    def clean_full_name(cls, val: str) -> str:
        cleaned = "".join(ch for ch in val if ord(ch) >= 32).strip()
        if not cleaned:
            raise ValueError("Full name cannot be empty.")
        return cleaned

    @field_validator("username")
    @classmethod
    def clean_username(cls, val: str) -> str:
        cleaned = val.strip().lstrip("@")
        if not _USERNAME_RE.match(cleaned):
            raise ValueError(
                "Username must be 2–32 characters using only letters, numbers, '_', '.', or '-'."
            )
        return cleaned

    @field_validator("date_of_birth")
    @classmethod
    def clean_dob(cls, val: Optional[str]) -> str:
        s = (val or "").strip()
        if not s:
            return ""
        try:
            parsed = date.fromisoformat(s)
        except ValueError:
            raise ValueError("Date of birth must be a valid YYYY-MM-DD date.")
        if parsed < date(1920, 1, 1) or parsed > date.today():
            raise ValueError("Date of birth must be between 1920-01-01 and today.")
        return parsed.isoformat()

    @field_validator("country")
    @classmethod
    def clean_country(cls, val: Optional[str]) -> str:
        return "".join(ch for ch in (val or "") if ord(ch) >= 32).strip()[:56]

    @field_validator("favorite_driver")
    @classmethod
    def clean_fav_driver(cls, val: Optional[str]) -> str:
        up = (val or "").strip().upper()
        if not up:
            return ""
        if not _DRIVER_CODE_CLEAN_RE.match(up):
            raise ValueError("Invalid favorite driver code.")
        return up

    @field_validator("followed_drivers")
    @classmethod
    def clean_followed_drivers(cls, vals: List[str]) -> List[str]:
        seen = []
        for item in vals or []:
            up = str(item or "").strip().upper()
            if up and _DRIVER_CODE_CLEAN_RE.match(up) and up not in seen:
                seen.append(up)
            if len(seen) >= 12:
                break
        return seen
