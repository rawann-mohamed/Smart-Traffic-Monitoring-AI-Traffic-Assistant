import sqlite3
import pandas as pd

DB_PATH = "data/traffic.db"


def _query(sql, params=()):
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql(sql, con, params=params)
    return df.astype(object).where(df.notna(), None)     # empty values become None (valid JSON)


def total_vehicles() -> dict:
    """Returns how many vehicles were detected, in total and per video."""
    df = _query("SELECT video, COUNT(*) AS n FROM vehicles GROUP BY video")
    return {"total_vehicles": int(sum(df.n)), "per_video": {v: int(n) for v, n in zip(df.video, df.n)}}


def total_violations() -> dict:
    """Returns how many vehicles broke the speed limit of their video, and the list of them
    (video, track ID, type, speed in km/h, speed limit, plate), fastest first."""
    df = _query("""SELECT video, track_id, vehicle_type, speed_kmh, speed_limit, plate FROM vehicles
                   WHERE violation = 1 ORDER BY speed_kmh DESC""")
    return {"total_violations": len(df), "vehicles": df.to_dict("records")}


def fastest_vehicle() -> dict:
    """Returns the fastest vehicle: track ID, type, speed in km/h, plate and whether it broke the limit."""
    df = _query("SELECT * FROM vehicles ORDER BY speed_kmh DESC LIMIT 1")
    return df.to_dict("records")[0] if len(df) else {"error": "no vehicles"}


def find_plate(plate: str) -> dict:
    """Finds a vehicle by its license plate number (full or part of it).

    Args:
        plate: the plate number, for example AB12CDE or AB12
    """
    clean = "".join(ch for ch in plate.upper() if ch.isalnum())
    df = _query("SELECT * FROM vehicles WHERE plate LIKE ?", (f"%{clean}%",))
    if df.empty:
        return {"found": False, "searched_for": clean}
    return {"found": True, "vehicles": df.to_dict("records")}


def vehicle_types(vehicle_type: str = None) -> dict:
    """Returns how many vehicles of each type were detected (car, truck, bus, motorcycle).
    If vehicle_type is given (for example "truck"), returns the count for that type only."""
    df = _query("SELECT vehicle_type, COUNT(*) AS n FROM vehicles GROUP BY vehicle_type ORDER BY n DESC")
    counts = {t: int(n) for t, n in zip(df.vehicle_type, df.n)}
    if vehicle_type:
        key = str(vehicle_type).lower().strip()
        for name in (key, key[:-1], key[:-2]):               # "trucks" -> "truck", "buses" -> "bus"
            if name in counts:
                key = name
                break
        return {key: counts.get(key, 0)}
    return counts


def vehicles_faster_than(speed_kmh: float) -> dict:
    """Returns how many vehicles went faster than a given speed in km/h, and the list
    of them (track ID, type, speed, plate), fastest first. Use it for any speed the user
    asks about that is not the official speed limit."""
    df = _query("""SELECT video, track_id, vehicle_type, speed_kmh, plate FROM vehicles
                   WHERE speed_kmh > ? ORDER BY speed_kmh DESC""", (float(speed_kmh),))
    return {"threshold_kmh": float(speed_kmh), "count": len(df), "vehicles": df.to_dict("records")}


def videos_summary() -> dict:
    """Returns every processed video: number of vehicles, how many have a speed, violations,
    speed limit, and the fastest vehicle of that video (or why there is no speed)."""
    df = _query("""SELECT video, COUNT(*) AS vehicles, COUNT(speed_kmh) AS with_speed,
                          SUM(violation) AS violations, MAX(speed_limit) AS speed_limit
                   FROM vehicles GROUP BY video""")
    out = []
    for r in df.to_dict("records"):
        fast = _query("""SELECT track_id, vehicle_type, speed_kmh, plate FROM vehicles
                         WHERE video = ? AND speed_kmh IS NOT NULL ORDER BY speed_kmh DESC LIMIT 1""", (r["video"],))
        r["fastest"] = (fast.to_dict("records")[0] if len(fast)
                        else "no speed measured in this video (moving camera)")
        out.append(r)
    return {"number_of_videos": len(out), "videos": out}


TOOLS = [videos_summary, total_vehicles, total_violations, fastest_vehicle, find_plate, vehicle_types, vehicles_faster_than]
