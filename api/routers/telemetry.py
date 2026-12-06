import logging
import math
import pandas as pd
from fastapi import APIRouter
from services.fastf1_service import FastF1Service
from services import openf1_service
from services.replay_service import sanitize_for_json, _clean_color, _clean_str, _format_timedelta
from security import (
    safe_http_error,
    validate_drivers,
    validate_event,
    validate_lap,
    validate_session,
    validate_year,
)

logger = logging.getLogger("f1.telemetry")
router = APIRouter()


@router.get("/api/telemetry")
def get_telemetry(
    year: int = 2024,
    event: str = "Bahrain",
    session: str = "R",
    drivers: str = None,
    lap: str = None,
):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)
    parsed_drivers = validate_drivers(drivers, max_count=5)
    parsed_lap = validate_lap(lap)

    try:
        telemetry_data = {}
        try:
            sess = FastF1Service.get_session(year, event, session, with_telemetry=True)

            if parsed_drivers:
                driver_list = parsed_drivers
            elif sess.results is not None and not sess.results.empty:
                driver_list = sess.results.head(2)["Abbreviation"].dropna().tolist()
            else:
                driver_list = sess.laps["Driver"].dropna().unique()[:2].tolist()

            for driver in driver_list:
                driver_laps = sess.laps.pick_drivers(driver)
                if driver_laps.empty:
                    continue

                if parsed_lap is not None:
                    selected_laps = driver_laps[driver_laps["LapNumber"] == parsed_lap]
                    if selected_laps.empty:
                        continue
                    selected_lap = selected_laps.iloc[0]
                else:
                    selected_lap = driver_laps.pick_fastest()
                    if selected_lap is None:
                        selected_lap = driver_laps.pick_fastest(only_by_time=True)

                if selected_lap is not None and pd.notna(selected_lap.get("LapTime", pd.NaT)):
                    tel = selected_lap.get_telemetry()
                    if tel is not None and not tel.empty:
                        tel = tel.iloc[::10, :]
                        telemetry_data[driver] = {
                            "distance": tel["Distance"].tolist(),
                            "throttle": tel["Throttle"].tolist(),
                            "speed": tel["Speed"].tolist(),
                        }
        except Exception:
            telemetry_data = {}

        if not telemetry_data:
            telemetry_data = openf1_service.get_telemetry_traces(
                year, event, session, parsed_drivers, parsed_lap
            )

        return sanitize_for_json(telemetry_data)
    except Exception as e:
        raise safe_http_error(logger, f"get_telemetry({year}, {event}, {session})", e)


@router.get("/api/tire-degradation")
def get_tire_degradation(
    year: int = 2024,
    event: str = "Bahrain",
    session: str = "R",
    drivers: str = None,
):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)
    parsed_drivers = validate_drivers(drivers, max_count=22)

    try:
        chart_rows = []
        try:
            sess = FastF1Service.get_session(year, event, session)
            laps = sess.laps
            if laps is not None and not laps.empty:
                if parsed_drivers:
                    laps = laps.pick_drivers(parsed_drivers)

                valid = laps[laps["LapTime"].notna() & laps["Compound"].notna()].copy()
                if not valid.empty:
                    if "PitInTime" in valid.columns and "PitOutTime" in valid.columns:
                        clean = valid[valid["PitInTime"].isna() & valid["PitOutTime"].isna()]
                        if not clean.empty:
                            valid = clean

                    valid["lap_sec"] = valid["LapTime"].dt.total_seconds()
                    median_sec = float(valid["lap_sec"].median())
                    if math.isfinite(median_sec) and median_sec > 0:
                        valid = valid[valid["lap_sec"] <= median_sec * 1.18]

                    total_laps = int(float(laps["LapNumber"].dropna().max()))
                    compounds_map = {
                        "SOFT": "soft",
                        "MEDIUM": "medium",
                        "HARD": "hard",
                        "INTERMEDIATE": "intermediate",
                        "WET": "wet",
                    }

                    for lap_num in range(1, total_laps + 1):
                        lap_slice = valid[valid["LapNumber"] == lap_num]
                        row_obj = {
                            "lap": lap_num,
                            "soft": None,
                            "medium": None,
                            "hard": None,
                            "intermediate": None,
                            "wet": None,
                        }
                        if not lap_slice.empty:
                            grouped = lap_slice.groupby(
                                lap_slice["Compound"].astype(str).str.upper()
                            )["lap_sec"].median()
                            for comp_upper, key_name in compounds_map.items():
                                if comp_upper in grouped and math.isfinite(float(grouped[comp_upper])):
                                    row_obj[key_name] = round(float(grouped[comp_upper]), 3)
                        chart_rows.append(row_obj)
        except Exception:
            chart_rows = []

        if not chart_rows:
            chart_rows = openf1_service.get_tire_degradation_records(
                year, event, session, parsed_drivers
            )

        return sanitize_for_json(chart_rows)
    except Exception as e:
        raise safe_http_error(logger, f"get_tire_degradation({year}, {event}, {session})", e)


@router.get("/api/qualifying")
def get_qualifying(year: int = 2024, event: str = "Bahrain"):
    year = validate_year(year)
    event = validate_event(event)

    try:
        formatted = []
        try:
            results = FastF1Service.get_ergast_results(year, event, "Q")
            if results is not None and not results.empty:
                pole_time = None
                if "Q3" in results.columns:
                    q3_times = results["Q3"].dropna()
                    if not q3_times.empty:
                        pole_time = q3_times.min()

                for _, row in results.iterrows():
                    q1 = row.get("Q1")
                    q2 = row.get("Q2")
                    q3 = row.get("Q3")

                    eliminated_in = None
                    if pd.isna(q3) and pd.notna(q2):
                        eliminated_in = "Q2"
                    elif pd.isna(q2) and pd.notna(q1):
                        eliminated_in = "Q1"
                    elif pd.isna(q1):
                        eliminated_in = "DNS"

                    best_time = q3 if pd.notna(q3) else (q2 if pd.notna(q2) else q1)
                    gap = None
                    if (
                        best_time is not None
                        and pole_time is not None
                        and pd.notna(best_time)
                        and pd.notna(pole_time)
                    ):
                        gap = round(float((best_time - pole_time).total_seconds()), 3)

                    team_name = _clean_str(row.get("TeamName"))
                    team_color = _clean_color(row.get("TeamColor"), team_name)
                    headshot = _clean_str(row.get("HeadshotUrl"))
                    if headshot and ".transform/1col/" in headshot:
                        headshot = headshot.replace(".transform/1col/", ".transform/2col/")
                    num_raw = _clean_str(row.get("DriverNumber"))
                    num = (
                        int(float(num_raw))
                        if num_raw and num_raw.replace(".", "", 1).isdigit()
                        else None
                    )

                    formatted.append(
                        {
                            "position": (
                                int(float(row["Position"])) if pd.notna(row.get("Position")) else None
                            ),
                            "driver": _clean_str(row.get("Abbreviation")),
                            "full_name": _clean_str(row.get("FullName")),
                            "number": num,
                            "team": team_name,
                            "teamColor": team_color,
                            "headshot_url": headshot,
                            "q1": _format_timedelta(q1),
                            "q2": _format_timedelta(q2),
                            "q3": _format_timedelta(q3),
                            "gap_to_pole": gap,
                            "eliminated_in": eliminated_in,
                        }
                    )

                formatted.sort(key=lambda x: x["position"] if x["position"] is not None else 999)
        except Exception:
            formatted = []

        if not formatted:
            formatted = openf1_service.get_qualifying_records(year, event)

        return sanitize_for_json(formatted)
    except Exception as e:
        raise safe_http_error(logger, f"get_qualifying({year}, {event})", e)


@router.get("/api/sector-times")
def get_sector_times(
    year: int = 2024,
    event: str = "Bahrain",
    session: str = "R",
    drivers: str = None,
    lap: str = None,
):
    year = validate_year(year)
    event = validate_event(event)
    session = validate_session(session)
    parsed_drivers = validate_drivers(drivers, max_count=22)
    parsed_lap = validate_lap(lap)

    try:
        rows = []
        try:
            sess = FastF1Service.get_session(year, event, session)
            laps = sess.laps
            if laps is not None and not laps.empty:
                valid_laps = laps[
                    laps["Sector1Time"].notna()
                    & laps["Sector2Time"].notna()
                    & laps["Sector3Time"].notna()
                    & laps["LapTime"].notna()
                ]
                if not valid_laps.empty:
                    best_s1 = round(float(valid_laps["Sector1Time"].min().total_seconds()), 3)
                    best_s2 = round(float(valid_laps["Sector2Time"].min().total_seconds()), 3)
                    best_s3 = round(float(valid_laps["Sector3Time"].min().total_seconds()), 3)
                    best_lap = round(float(valid_laps["LapTime"].min().total_seconds()), 3)

                    if parsed_drivers:
                        driver_list = parsed_drivers
                    else:
                        driver_list = valid_laps["Driver"].dropna().unique().tolist()

                    for drv in driver_list:
                        drv_laps = valid_laps[valid_laps["Driver"] == drv]
                        if drv_laps.empty:
                            continue

                        drv_pb_s1 = round(float(drv_laps["Sector1Time"].min().total_seconds()), 3)
                        drv_pb_s2 = round(float(drv_laps["Sector2Time"].min().total_seconds()), 3)
                        drv_pb_s3 = round(float(drv_laps["Sector3Time"].min().total_seconds()), 3)

                        if parsed_lap is not None:
                            chosen_df = drv_laps[drv_laps["LapNumber"] == parsed_lap]
                            if chosen_df.empty:
                                continue
                            chosen = chosen_df.iloc[0]
                        else:
                            chosen = drv_laps.loc[drv_laps["LapTime"].idxmin()]
                            if isinstance(chosen, pd.DataFrame):
                                chosen = chosen.iloc[0]

                        s1 = round(float(chosen["Sector1Time"].total_seconds()), 3)
                        s2 = round(float(chosen["Sector2Time"].total_seconds()), 3)
                        s3 = round(float(chosen["Sector3Time"].total_seconds()), 3)
                        lt = round(float(chosen["LapTime"].total_seconds()), 3)

                        rows.append(
                            {
                                "driver": str(drv),
                                "lap": int(float(chosen["LapNumber"])),
                                "s1": s1,
                                "s2": s2,
                                "s3": s3,
                                "lapTime": lt,
                                "isS1Purple": s1 <= best_s1,
                                "isS2Purple": s2 <= best_s2,
                                "isS3Purple": s3 <= best_s3,
                                "isLapPurple": lt <= best_lap,
                                "isS1Green": (s1 > best_s1) and (s1 <= drv_pb_s1),
                                "isS2Green": (s2 > best_s2) and (s2 <= drv_pb_s2),
                                "isS3Green": (s3 > best_s3) and (s3 <= drv_pb_s3),
                            }
                        )

                    rows.sort(key=lambda r: r["lapTime"])
        except Exception:
            rows = []

        if not rows:
            rows = openf1_service.get_sector_times_records(
                year, event, session, parsed_drivers, parsed_lap
            )

        return sanitize_for_json(rows)
    except Exception as e:
        raise safe_http_error(logger, f"get_sector_times({year}, {event}, {session})", e)
