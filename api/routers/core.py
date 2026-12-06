import logging
import requests
import pandas as pd
from fastapi import APIRouter
from services.fastf1_service import FastF1Service
from services import openf1_service
from services.replay_service import _clean_color, _clean_str, _safe_attr
from security import (
    safe_http_error,
    standings_ttl_cache,
    validate_event,
    validate_session,
    validate_year,
)

logger = logging.getLogger("f1.core")
router = APIRouter()


@router.get("/api/schedule")
def get_schedule(year: int = 2024):
    year = validate_year(year)
    cache_key = ("schedule", year)
    cached = standings_ttl_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        schedule = FastF1Service.get_schedule(year)
        df = schedule[
            ["RoundNumber", "Country", "Location", "OfficialEventName", "EventDate", "EventFormat"]
        ].copy()

        # Exclude Round 0 / Pre-Season Testing which has no Race or Qualifying sessions
        df = df[pd.to_numeric(df["RoundNumber"], errors="coerce").fillna(0) > 0]
        df = df[~df["EventFormat"].astype(str).str.lower().str.contains("testing", na=False)]

        records = []
        for _, row in df.iterrows():
            evt_date = row.get("EventDate")
            date_str = (
                str(evt_date.date())
                if pd.notna(evt_date) and hasattr(evt_date, "date")
                else (str(evt_date) if pd.notna(evt_date) else "")
            )
            records.append(
                {
                    "RoundNumber": int(row["RoundNumber"]) if pd.notna(row.get("RoundNumber")) else 0,
                    "Country": str(row.get("Country", "") or ""),
                    "Location": str(row.get("Location", "") or ""),
                    "OfficialEventName": str(row.get("OfficialEventName", "") or ""),
                    "EventDate": date_str,
                    "EventFormat": str(row.get("EventFormat", "") or ""),
                }
            )
        standings_ttl_cache.set(cache_key, records)
        return records
    except Exception as e:
        raise safe_http_error(logger, f"get_schedule({year})", e)


@router.get("/api/standings")
def get_standings(year: int = 2024):
    year = validate_year(year)
    cache_key = ("driver_standings", year)
    cached = standings_ttl_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        url = f"https://api.jolpi.ca/ergast/f1/{year}/driverStandings.json"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        standings = data["MRData"]["StandingsTable"]["StandingsLists"][0]["DriverStandings"]

        formatted_standings = []
        for s in standings:
            drv = s.get("Driver", {})
            constructors = s.get("Constructors", [])
            team_name = constructors[0].get("name", "") if constructors else ""
            full_name = f"{drv.get('givenName', '')} {drv.get('familyName', '')}".strip()
            perm_num = drv.get("permanentNumber")
            formatted_standings.append(
                {
                    "position": int(s["position"]),
                    "driver": drv.get("code", drv.get("familyName", "DRV")[:3].upper()),
                    "full_name": full_name,
                    "team": team_name,
                    "team_color": _clean_color(None, team_name),
                    "number": int(perm_num) if str(perm_num or "").isdigit() else None,
                    "nationality": drv.get("nationality", ""),
                    "wins": int(s.get("wins", 0)),
                    "points": float(s["points"]),
                }
            )

        standings_ttl_cache.set(cache_key, formatted_standings)
        return formatted_standings

    except Exception as e:
        logger.warning("Standings fetch failed for %s, returning fallback: %s", year, e)
        return [
            {"position": 1, "driver": "VER", "full_name": "Max Verstappen", "team": "Red Bull", "team_color": "#3671C6", "number": 1, "wins": 9, "points": 437},
            {"position": 2, "driver": "NOR", "full_name": "Lando Norris", "team": "McLaren", "team_color": "#FF8000", "number": 4, "wins": 4, "points": 374},
            {"position": 3, "driver": "LEC", "full_name": "Charles Leclerc", "team": "Ferrari", "team_color": "#E80020", "number": 16, "wins": 3, "points": 356},
            {"position": 4, "driver": "PIA", "full_name": "Oscar Piastri", "team": "McLaren", "team_color": "#FF8000", "number": 81, "wins": 2, "points": 292},
            {"position": 5, "driver": "SAI", "full_name": "Carlos Sainz", "team": "Ferrari", "team_color": "#E80020", "number": 55, "wins": 2, "points": 290},
        ]


@router.get("/api/drivers")
def get_drivers(year: int = 2024, event: str = "Bahrain", session: str = "R"):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)

    try:
        drivers = []
        try:
            sess = FastF1Service.get_session(year, event, session)
            results = _safe_attr(sess, "results")
            seen = set()

            if results is not None and not results.empty:
                for _, row in results.iterrows():
                    abbr = _clean_str(row.get("Abbreviation"))
                    if not abbr or abbr in seen:
                        continue
                    seen.add(abbr)
                    full_name = _clean_str(row.get("FullName"), abbr)
                    team_name = _clean_str(row.get("TeamName"))
                    num_raw = _clean_str(row.get("DriverNumber"))
                    num = int(float(num_raw)) if num_raw and num_raw.replace(".", "", 1).isdigit() else None
                    headshot = _clean_str(row.get("HeadshotUrl"))
                    if headshot and ".transform/1col/" in headshot:
                        headshot = headshot.replace(".transform/1col/", ".transform/2col/")

                    drivers.append(
                        {
                            "abbreviation": abbr,
                            "full_name": full_name,
                            "number": num,
                            "team": team_name,
                            "team_color": _clean_color(row.get("TeamColor"), team_name),
                            "headshot_url": headshot,
                        }
                    )

            laps = _safe_attr(sess, "laps")
            if not drivers and laps is not None and not laps.empty:
                for drv in laps["Driver"].dropna().unique():
                    abbr = str(drv).strip()
                    if abbr and abbr not in seen:
                        seen.add(abbr)
                        drivers.append({"abbreviation": abbr, "full_name": abbr})
        except Exception:
            drivers = []

        if not drivers:
            drivers = openf1_service.get_drivers_list(year, event, session)

        return drivers
    except Exception as e:
        raise safe_http_error(logger, f"get_drivers({year}, {event}, {session})", e)


@router.get("/api/laps")
def get_laps(year: int = 2024, event: str = "Bahrain", session: str = "R"):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)

    try:
        total_laps = 0
        try:
            sess = FastF1Service.get_session(year, event, session)
            total_laps = (
                int(sess.laps["LapNumber"].dropna().max())
                if (sess.laps is not None and not sess.laps.empty)
                else 0
            )
        except Exception:
            total_laps = 0

        if total_laps <= 0:
            total_laps = openf1_service.get_total_laps(year, event, session)

        return {"total_laps": total_laps}
    except Exception as e:
        raise safe_http_error(logger, f"get_laps({year}, {event}, {session})", e)


@router.get("/api/constructor-standings")
def get_constructor_standings(year: int = 2024):
    year = validate_year(year)
    cache_key = ("constructor_standings", year)
    cached = standings_ttl_cache.get(cache_key)
    if cached is not None:
        return cached

    try:
        url = f"https://api.jolpi.ca/ergast/f1/{year}/constructorStandings.json"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        standings = data["MRData"]["StandingsTable"]["StandingsLists"][0]["ConstructorStandings"]

        formatted = []
        for s in standings:
            formatted.append(
                {
                    "position": int(s["position"]),
                    "constructor": s["Constructor"]["name"],
                    "nationality": s["Constructor"].get("nationality", ""),
                    "points": float(s["points"]),
                    "wins": int(s.get("wins", 0)),
                }
            )

        standings_ttl_cache.set(cache_key, formatted)
        return formatted
    except Exception as e:
        raise safe_http_error(logger, f"get_constructor_standings({year})", e)
