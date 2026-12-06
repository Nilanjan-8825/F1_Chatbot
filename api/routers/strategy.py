import logging
import math
import pandas as pd
from fastapi import APIRouter
from services.fastf1_service import FastF1Service
from services import openf1_service
from services.replay_service import sanitize_for_json, _safe_attr
from security import (
    safe_http_error,
    validate_drivers,
    validate_event,
    validate_session,
    validate_year,
)

logger = logging.getLogger("f1.strategy")
router = APIRouter()


def _format_session_clock(td) -> str:
    if td is None or pd.isna(td):
        return ""
    if hasattr(td, "total_seconds"):
        total = max(0, int(td.total_seconds()))
        hrs = total // 3600
        mins = (total % 3600) // 60
        secs = total % 60
        return f"{hrs:02d}:{mins:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"
    s = str(td)
    if " " in s:
        return s.split(" ")[-1].split(".")[0][:5]
    return s[:8]


@router.get("/api/weather")
def get_weather(year: int = 2024, event: str = "Bahrain", session: str = "R"):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)

    try:
        records = []
        try:
            sess = FastF1Service.get_session(year, event, session, with_weather=True)
            weather = _safe_attr(sess, "weather_data")
            if weather is not None and not weather.empty:
                step = max(1, len(weather) // 60)
                sampled = weather.iloc[::step]

                for _, row in sampled.iterrows():
                    air = round(float(row["AirTemp"]), 1) if pd.notna(row.get("AirTemp")) else None
                    track = round(float(row["TrackTemp"]), 1) if pd.notna(row.get("TrackTemp")) else None
                    hum = round(float(row["Humidity"]), 1) if pd.notna(row.get("Humidity")) else None
                    wind = round(float(row["WindSpeed"]), 1) if pd.notna(row.get("WindSpeed")) else None
                    wdir = int(float(row["WindDirection"])) if pd.notna(row.get("WindDirection")) else None
                    rain = bool(row["Rainfall"]) if pd.notna(row.get("Rainfall")) else False
                    pres = round(float(row["Pressure"]), 1) if pd.notna(row.get("Pressure")) else None

                    records.append(
                        {
                            "time": _format_session_clock(row.get("Time")),
                            "airTemp": air,
                            "trackTemp": track,
                            "windSpeed": wind,
                            "windDirection": wdir,
                            "air_temp": air,
                            "track_temp": track,
                            "humidity": hum,
                            "wind_speed": wind,
                            "wind_direction": wdir,
                            "rainfall": rain,
                            "pressure": pres,
                        }
                    )
        except Exception:
            records = []

        if not records:
            records = openf1_service.get_weather_records(year, event, session)

        return sanitize_for_json(records)
    except Exception as e:
        raise safe_http_error(logger, f"get_weather({year}, {event}, {session})", e)


@router.get("/api/pit-stops")
def get_pit_stops(year: int = 2024, event: str = "Bahrain", session: str = "R", driver: str = None):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)
    parsed_driver = validate_drivers(driver, max_count=1)

    try:
        result = []
        try:
            sess = FastF1Service.get_session(year, event, session)
            laps = sess.laps
            if laps is not None and not laps.empty:
                total_laps = int(float(laps["LapNumber"].dropna().max()))

                if parsed_driver:
                    driver_list = parsed_driver
                elif sess.results is not None and not sess.results.empty:
                    driver_list = [
                        str(r["Abbreviation"]).strip()
                        for _, r in sess.results.iterrows()
                        if pd.notna(r.get("Abbreviation")) and str(r["Abbreviation"]).strip()
                    ]
                else:
                    driver_list = [str(d).strip() for d in laps["Driver"].dropna().unique().tolist()]

                for drv in driver_list:
                    driver_laps = laps.pick_drivers(drv)
                    if driver_laps.empty:
                        continue

                    stints = []
                    for stint_num in sorted(driver_laps["Stint"].dropna().unique()):
                        stint_laps = driver_laps[driver_laps["Stint"] == stint_num]
                        if stint_laps.empty:
                            continue
                        valid_comp = stint_laps["Compound"].dropna()
                        compound = str(valid_comp.iloc[0]).upper() if not valid_comp.empty else "UNKNOWN"
                        start_lap = int(float(stint_laps["LapNumber"].min()))
                        end_lap = int(float(stint_laps["LapNumber"].max()))
                        duration = max(1, end_lap - start_lap + 1)
                        stints.append(
                            {
                                "stint": int(float(stint_num)),
                                "compound": compound,
                                "start_lap": start_lap,
                                "end_lap": end_lap,
                                "laps": duration,
                                "duration": duration,
                            }
                        )

                    stops = []
                    pit_laps = driver_laps[driver_laps["PitInTime"].notna()]
                    for _, pit_lap in pit_laps.iterrows():
                        lap_num = int(float(pit_lap["LapNumber"]))
                        compound_before = str(pit_lap.get("Compound") or "UNKNOWN")

                        next_laps = driver_laps[driver_laps["LapNumber"] > lap_num].sort_values("LapNumber")
                        compound_after = str(next_laps["Compound"].iloc[0]) if not next_laps.empty else "N/A"

                        pit_in = pit_lap.get("PitInTime")
                        pit_out = pit_lap.get("PitOutTime")
                        if pd.isna(pit_out) and not next_laps.empty:
                            pit_out = next_laps.iloc[0].get("PitOutTime")

                        pit_duration = None
                        if pd.notna(pit_in) and pd.notna(pit_out):
                            diff = float((pit_out - pit_in).total_seconds())
                            if math.isfinite(diff) and diff > 0:
                                pit_duration = round(diff, 3)

                        stops.append(
                            {
                                "lap": lap_num,
                                "pit_duration_seconds": pit_duration,
                                "compound_before": compound_before,
                                "compound_after": compound_after,
                                "tyre_life_before": (
                                    int(float(pit_lap["TyreLife"]))
                                    if pd.notna(pit_lap.get("TyreLife"))
                                    else None
                                ),
                            }
                        )

                    if stints:
                        result.append(
                            {
                                "driver": drv,
                                "total_laps": total_laps,
                                "stops": stops,
                                "stints": stints,
                            }
                        )
        except Exception:
            result = []

        if not result:
            result = openf1_service.get_pit_stops_records(year, event, session, parsed_driver)

        return sanitize_for_json(result)
    except Exception as e:
        raise safe_http_error(logger, f"get_pit_stops({year}, {event}, {session})", e)


@router.get("/api/race-control")
def get_race_control(year: int = 2024, event: str = "Bahrain", session: str = "R"):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)

    try:
        records = []
        try:
            sess = FastF1Service.get_session(year, event, session, with_messages=True)
            messages = _safe_attr(sess, "race_control_messages")
            if messages is not None and not messages.empty:
                for _, row in messages.iterrows():
                    raw_cat = str(row.get("Category", "") or "").strip()
                    msg_text = str(row.get("Message", "") or "").strip()
                    msg_upper = msg_text.upper()

                    if raw_cat == "SafetyCar" or "SAFETY CAR" in msg_upper or "VSC" in msg_upper:
                        ui_cat = "Safety Car"
                    elif "PENALTY" in msg_upper or "INVESTIGATION" in msg_upper:
                        ui_cat = "Penalty"
                    elif raw_cat == "Flag" or "FLAG" in msg_upper:
                        ui_cat = "Flag"
                    else:
                        ui_cat = raw_cat or "Info"

                    lap_num = int(float(row["Lap"])) if pd.notna(row.get("Lap")) else None
                    clock_str = _format_session_clock(row.get("Time"))
                    display_time = f"Lap {lap_num}" if lap_num is not None else clock_str

                    records.append(
                        {
                            "time": display_time,
                            "clock": clock_str,
                            "lap": lap_num,
                            "lap_number": lap_num,
                            "category": ui_cat,
                            "message": msg_text,
                            "flag": str(row.get("Flag", "")) if pd.notna(row.get("Flag")) else None,
                            "driver_number": (
                                str(row.get("RacingNumber", ""))
                                if pd.notna(row.get("RacingNumber"))
                                else None
                            ),
                        }
                    )
        except Exception:
            records = []

        if not records:
            records = openf1_service.get_race_control_records(year, event, session)

        return sanitize_for_json(records)
    except Exception as e:
        raise safe_http_error(logger, f"get_race_control({year}, {event}, {session})", e)
