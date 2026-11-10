"""Project the station's durable source observations onto its existing map feed."""

import json
import math
import os
import time
from datetime import datetime, timezone
from uuid import uuid4

from RFDataBase import database_connection

STARTED_AT = time.time()
SOURCES = {"remote_id", "rf", "manual", "test"}
CLASSES = {"mini4k", "wifi", "bluetooth", "background", "unknown"}


def _text(value, field, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be nonempty text.")
    return value.strip()


def _number(value, field, low=None, high=None):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{field} must be a finite number.") from None
    if (isinstance(value, bool) or not math.isfinite(number)
            or (low is not None and number < low) or (high is not None and number > high)):
        raise ValueError(f"{field} is out of range.")
    return number


def _coordinates(values, lat, lon):
    return (_number(values.get(lat), lat, -90, 90),
            _number(values.get(lon), lon, -180, 180))


def _projection(data, previous, source):
    result = previous.copy()
    result["label"] = _text(data.get("label", previous.get("label")), "label")
    result["status"] = data.get("status", previous.get("status", "current"))
    if result["status"] not in ("current", "stale", "unavailable"):
        raise ValueError("status must be current, stale or unavailable.")
    if source == "remote_id" or (source != "rf" and ("latitude" in data or "longitude" in data or not previous)):
        try:
            lat, lon = _coordinates(data, "latitude", "longitude")
            if lat is None or lon is None:
                raise ValueError("A point needs both latitude and longitude.")
        except ValueError:
            if source != "remote_id":
                raise
            lat = lon = None
        result.update(latitude=lat, longitude=lon)
    if source == "remote_id":
        for field in ("aircraft_id", "broadcast_at"):
            result[field] = _text(data.get(field), field, optional=True)
    if source == "rf":
        # An RF source can carry a receiver origin, never an aircraft coordinate.
        result.update(latitude=None, longitude=None)
        if "receiver_latitude" in data or "receiver_longitude" in data:
            lat, lon = _coordinates(data, "receiver_latitude", "receiver_longitude")
            if (lat is None) != (lon is None):
                raise ValueError("Supply both receiver coordinates.")
            result.update(receiver_latitude=lat, receiver_longitude=lon)
        for field, low, high in (
            ("bearing_deg", 0, 360), ("reference_heading_deg", 0, 360),
            ("uncertainty_deg", 0, 180), ("score", 0, 1), ("frequency_hz", 0, None),
            ("strength_db", None, None), ("rejection_threshold", 0, None),
            ("mahalanobis_distance", 0, None),
        ):
            if field in data:
                result[field] = _number(data[field], field, low, high)
        if "bearing_deg" in data and "uncertainty_deg" not in data:
            result["uncertainty_deg"] = None
        result["classification"] = data.get("classification", previous.get("classification", "unknown"))
        if not isinstance(result["classification"], str) or result["classification"] not in CLASSES:
            raise ValueError("Unsupported RF classification.")
        for field in ("model_version", "calibration_id", "recording_session_id", "prediction_label"):
            if field in data:
                result[field] = _text(data[field], field, optional=True)
        if "fingerprint_id" in data:
            entry_id = data["fingerprint_id"]
            if type(entry_id) is not int or entry_id <= 0:
                raise ValueError("fingerprint_id must be a positive integer.")
            result["fingerprint_id"] = entry_id
        if "class_mapping" in data:
            mapping = data["class_mapping"]
            if mapping is not None and (not isinstance(mapping, list) or not mapping
                    or any(not isinstance(name, str) or name not in CLASSES for name in mapping)):
                raise ValueError("class_mapping must list supported station classes in model-output order.")
            result["class_mapping"] = mapping
        if "class_names" in data:
            names = data["class_names"]
            if names is not None and (not isinstance(names, list) or not names
                    or any(not isinstance(name, str) or not name.strip() for name in names)):
                raise ValueError("class_names must list nonempty training labels.")
            result["class_names"] = names
        if "prediction_index" in data:
            index = data["prediction_index"]
            if index is not None and (type(index) is not int or index < 0):
                raise ValueError("prediction_index must be a nonnegative integer.")
            result["prediction_index"] = index
        for field in ("ood_calibrated", "ood_rejected"):
            if field in data:
                value = data[field]
                if value is not None and not isinstance(value, bool):
                    raise ValueError(f"{field} must be a boolean or null.")
                result[field] = value
        if "classification_reason" in data:
            reason = data["classification_reason"]
            if reason not in ("accepted", "ood_rejected", "ood_unavailable", "class_unmapped"):
                raise ValueError("Unsupported classification_reason.")
            result["classification_reason"] = reason
    return result


def _iso(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="milliseconds") if seconds is not None else None


def _within_sector(rf, report):
    """Compare true azimuths on a circle, including sectors that cross north."""
    lat1, lat2 = map(math.radians, (rf["receiver_latitude"], report["latitude"]))
    delta = math.radians(report["longitude"] - rf["receiver_longitude"])
    x = math.cos(lat1)*math.sin(lat2) - math.sin(lat1)*math.cos(lat2)*math.cos(delta)
    y = math.sin(delta)*math.cos(lat2)
    if math.hypot(x, y) < 1e-12:
        return False
    azimuth = math.degrees(math.atan2(y, x))
    heading = rf["bearing_deg"] + (rf.get("reference_heading_deg") or 0)
    return abs((azimuth - heading + 180) % 360 - 180) <= rf["uncertainty_deg"] + 1e-8


def _match_rf(db, event):
    rf = json.loads(event["projection"])
    window = event["match_window"]
    winner = None
    if (window and rf["status"] == "current"
            and all(rf.get(k) is not None for k in
                    ("receiver_latitude", "receiver_longitude", "bearing_deg", "uncertainty_deg"))):
        t = event["created_at"]
        reports = db.execute("""SELECT o.id, o.event_id, o.evidence
            FROM station_observations o JOIN station_events e ON e.id = o.event_id
            WHERE e.trial_id = ? AND e.source = 'remote_id' AND o.received_at BETWEEN ? AND ?
            ORDER BY abs(o.received_at - ?), o.id""", (event["trial_id"], t-window, t+window, t))
        candidates = {}
        for row in reports:
            report = json.loads(row["evidence"])
            if report["status"] != "current" or report.get("latitude") is None:
                continue
            if _within_sector(rf, report):
                identity = report.get("aircraft_id") or ("event", row["event_id"])
                candidates.setdefault(identity, row["id"])
                if len(candidates) > 1:
                    break
        if len(candidates) == 1:
            winner = next(iter(candidates.values()))
    if winner is None:
        db.execute("DELETE FROM station_links WHERE rf_event_id = ?", (event["id"],))
    else:
        db.execute("INSERT INTO station_links VALUES (?, ?) ON CONFLICT(rf_event_id) "
                   "DO UPDATE SET report_observation_id = excluded.report_observation_id",
                   (event["id"], winner))


_EVENT_SELECT = """SELECT e.*, o.event_id AS linked_event_id, l.report_observation_id,
    (SELECT max(id) FROM station_observations WHERE event_id=e.id) AS latest_observation_id
    FROM station_events e LEFT JOIN station_links l ON l.rf_event_id = e.id
    LEFT JOIN station_observations o ON o.id = l.report_observation_id"""


def _as_point(row):
    point = json.loads(row["projection"])
    if row["source"] in ("rf", "remote_id") and row["updated_at"] < STARTED_AT and point["status"] == "current":
        point["status"] = "stale"
    point.update(id=row["id"], event_id=row["id"], trial_id=row["trial_id"], source=row["source"],
                 event_key=row["event_key"], received_at=_iso(row["updated_at"]),
                 first_alert_at=_iso(row["first_alert_at"]), linked_event_id=row["linked_event_id"],
                 linked_observation_id=row["report_observation_id"], latest_observation_id=row["latest_observation_id"])
    return point


def record_observation(data):
    source = data.get("source", "manual")
    if not isinstance(source, str) or source not in SOURCES:
        raise ValueError("Unsupported map source.")
    trial = _text(data.get("trial_id", "local"), "trial_id")
    key = _text(data.get("observation_id", uuid4().hex), "observation_id")
    event_key = _text(data.get("event_key", key), "event_key")
    ttl = _number(data.get("lifetime_seconds"), "lifetime_seconds", 0)
    if ttl == 0:
        raise ValueError("lifetime_seconds must be positive.")
    with database_connection() as db:
        db.execute("BEGIN IMMEDIATE")
        now = time.time()
        event = db.execute("SELECT * FROM station_events WHERE trial_id=? AND source=? AND event_key=?",
                           (trial, source, event_key)).fetchone()
        if event and db.execute("SELECT 1 FROM station_observations WHERE event_id=? AND observation_key=?",
                                (event["id"], key)).fetchone():
            return _as_point(db.execute(_EVENT_SELECT+" WHERE e.id=?", (event["id"],)).fetchone())
        previous = json.loads(event["projection"]) if event else {}
        if event and source == "rf" and event["updated_at"] < STARTED_AT:
            previous.update(bearing_deg=None, uncertainty_deg=None)
        view = _projection(data, previous, source)
        packed = json.dumps(view, allow_nan=False)
        qualifies = view["status"] == "current" and (
            source == "remote_id" or (source == "rf" and data.get("classification") == "mini4k")
        )
        first_alert = now if qualifies else None
        if event:
            event_id = event["id"]
            db.execute("UPDATE station_events SET projection=?, updated_at=?, first_alert_at=coalesce(first_alert_at,?) "
                       "WHERE id=?", (packed, now, first_alert, event_id))
        else:
            window = os.environ.get("DRONE_ASSOCIATION_WINDOW_SECONDS")
            window = _number(window, "association window", 0) if source == "rf" and "trial_id" in data else None
            event_id = db.execute("""INSERT INTO station_events
                (trial_id,source,event_key,created_at,updated_at,first_alert_at,expires_at,match_window,projection)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (trial, source, event_key, now, now, first_alert, now+ttl if ttl else None, window, packed)).lastrowid
        evidence = dict(view, supplied_fields=sorted(data.keys() & view.keys()))
        db.execute("INSERT INTO station_observations(event_id,observation_key,received_at,evidence) VALUES (?,?,?,?)",
                   (event_id, key, now, json.dumps(evidence, allow_nan=False)))
        if source == "rf":
            _match_rf(db, db.execute("SELECT * FROM station_events WHERE id=?", (event_id,)).fetchone())
        elif source == "remote_id":
            for rf in db.execute("SELECT * FROM station_events WHERE trial_id=? AND source='rf' "
                                 "AND match_window>0 AND ? BETWEEN created_at-match_window AND created_at+match_window",
                                 (trial, now)):
                _match_rf(db, rf)
        return _as_point(db.execute(_EVENT_SELECT+" WHERE e.id=?", (event_id,)).fetchone())


def add_point(label, latitude, longitude):
    return record_observation(dict(label=label, latitude=latitude, longitude=longitude))


def add_temporary_point(label, latitude, longitude, lifetime_seconds=10):
    return record_observation(dict(label=label, latitude=latitude, longitude=longitude,
                                   source="test", lifetime_seconds=lifetime_seconds))


def map_snapshot(trial=None, history=False):
    if history and not trial:
        raise ValueError("Select a trial_id to read its observation history.")
    with database_connection() as db:
        db.execute("BEGIN")
        where = [] if history else ["e.hidden_at IS NULL", "(e.expires_at IS NULL OR e.expires_at > ?)"]
        params = [] if history else [time.time()]
        if trial is not None:
            where.append("e.trial_id = ?")
            params.append(trial)
        rows = db.execute(_EVENT_SELECT+" WHERE "+" AND ".join(where)+" ORDER BY e.id", params)
        points = [_as_point(row) for row in rows]
        by_id = {point["id"]: point for point in points}
        for point in points:
            report = by_id.get(point["linked_event_id"])
            if report and point["linked_observation_id"] == report["latest_observation_id"]:
                report.setdefault("linked_rf_event_ids", []).append(point["id"])
        result = {"points": points}
        if history:
            rows = db.execute("""SELECT o.* FROM station_observations o JOIN station_events e ON o.event_id=e.id
                                 WHERE e.trial_id=? ORDER BY o.id""", (trial,))
            result["observations"] = [
                dict(id=r["id"], event_id=r["event_id"], observation_id=r["observation_key"],
                     received_at=_iso(r["received_at"]), evidence=json.loads(r["evidence"])) for r in rows]
        return result


def get_points():
    return map_snapshot()["points"]


def remove_point(point_id):
    """Dismiss the display item while retaining its evidence in the trial log."""
    now = time.time()
    with database_connection() as db:
        cur = db.execute("UPDATE station_events SET hidden_at=? WHERE id=? AND hidden_at IS NULL "
                         "AND (expires_at IS NULL OR expires_at>?)", (now, point_id, now))
        return cur.rowcount == 1
