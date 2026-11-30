"""SQLite storage for RF recordings, source events and their original observations."""

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

DATABASE_PATH = Path(__file__).resolve().with_name("rf_database.sqlite3")
_schema_lock = threading.Lock()
_initialized_path = None


def initialize_database() -> None:
    """Upgrade the existing library in place, under one transaction."""
    global _initialized_path
    with _schema_lock:
        if _initialized_path == DATABASE_PATH and DATABASE_PATH.is_file():
            return
        db = sqlite3.connect(DATABASE_PATH, timeout=10)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE IF NOT EXISTS fingerprints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, fingerprint TEXT NOT NULL,
                    filename TEXT, content BLOB)""")
                columns = {row[1] for row in db.execute("PRAGMA table_info(fingerprints)")}
                for name in ("signal_class", "session_id", "proposed_identification"):
                    if name not in columns:
                        db.execute(f"ALTER TABLE fingerprints ADD COLUMN {name} TEXT")
                db.execute("""CREATE INDEX IF NOT EXISTS fingerprint_labels
                              ON fingerprints(signal_class, session_id)""")
                db.execute("""CREATE TABLE IF NOT EXISTS station_events (
                    id INTEGER PRIMARY KEY, trial_id TEXT NOT NULL, source TEXT NOT NULL,
                    event_key TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
                    first_alert_at REAL, expires_at REAL, hidden_at REAL, match_window REAL,
                    projection TEXT NOT NULL, UNIQUE(trial_id, source, event_key))""")
                db.execute("""CREATE TABLE IF NOT EXISTS station_observations (
                    id INTEGER PRIMARY KEY, event_id INTEGER NOT NULL REFERENCES station_events(id),
                    observation_key TEXT NOT NULL, received_at REAL NOT NULL, evidence TEXT NOT NULL,
                    UNIQUE(event_id, observation_key))""")
                db.execute("""CREATE INDEX IF NOT EXISTS observations_time
                              ON station_observations(received_at, event_id)""")
                db.execute("""CREATE TABLE IF NOT EXISTS station_links (
                    rf_event_id INTEGER PRIMARY KEY REFERENCES station_events(id),
                    report_observation_id INTEGER NOT NULL REFERENCES station_observations(id))""")
            _initialized_path = DATABASE_PATH
        finally:
            db.close()


@contextmanager
def database_connection():
    initialize_database()
    db = sqlite3.connect(DATABASE_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def get_entries(signal_class=None, session_id=None):
    """List metadata without reading uploaded file content into the HTTP response."""
    clauses, values = [], []
    for column, value in (("signal_class", signal_class), ("session_id", session_id)):
        if value is not None:
            clauses.append(f"{column} = ?")
            values.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with database_connection() as db:
        rows = db.execute("SELECT id, fingerprint, filename, signal_class, session_id, proposed_identification, "
                          "length(content) AS size FROM fingerprints" + where + " ORDER BY id", values)
        return [dict(row) for row in rows]


def install_demo_recordings():
    """Add the two bundled recordings once per station, preserving removals and existing rows."""
    recordings = Path(__file__).resolve().parent / "scenarios" / "recordings"
    with database_connection() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS installed_sample_sets (name TEXT PRIMARY KEY)")
        added = db.execute("INSERT OR IGNORE INTO installed_sample_sets VALUES (?)", ("rf-demo-v1",))
        if not added.rowcount:
            return
        for session, signal_class in (("demo-identified", "mini4k"), ("demo-unknown", "unknown")):
            filename = session + ".png"
            db.execute("INSERT INTO fingerprints(fingerprint, filename, content, signal_class, session_id) "
                       "VALUES (?, ?, ?, ?, ?)",
                       (filename, filename, (recordings / filename).read_bytes(), signal_class, session))


def set_recording_class(entry_id, signal_class):
    with database_connection() as db:
        db.execute("UPDATE fingerprints SET signal_class = ? WHERE id = ?", (signal_class, entry_id))


def save_proposed_identification(entry_id, proposal):
    """Save or clear the operator's proposal for one recording, independently of its reference class."""
    if type(entry_id) is not int or not 0 < entry_id < 2**63:
        raise ValueError("Select a valid recording ID.")
    if not isinstance(proposal, str) or len(proposal.strip()) > 120:
        raise ValueError("Enter an identification of up to 120 characters.")
    value = proposal.strip() or None
    with database_connection() as db:
        updated = db.execute("UPDATE fingerprints SET proposed_identification = ? "
                             "WHERE id = ? AND filename IS NOT NULL", (value, entry_id))
        if not updated.rowcount:
            return None
    return {"id": entry_id, "proposed_identification": value}


def get_fingerprints() -> list[str]:
    return [entry["fingerprint"] for entry in get_entries()]


def get_recording(entry_id):
    """Read one recording and its labels together, using its stable database ID."""
    with database_connection() as db:
        row = db.execute("SELECT id, fingerprint, filename, content, signal_class, session_id "
                         "FROM fingerprints WHERE id = ?", (entry_id,)).fetchone()
        return dict(row) if row else None


def add_fingerprint(fingerprint, signal_class=None, session_id=None):
    with database_connection() as db:
        return db.execute("INSERT INTO fingerprints(fingerprint, signal_class, session_id) "
                          "VALUES (?, ?, ?)", (fingerprint, signal_class, session_id)).lastrowid


def add_file(filename, content, signal_class=None, session_id=None):
    with database_connection() as db:
        return db.execute("INSERT INTO fingerprints(fingerprint, filename, content, signal_class, session_id) "
                          "VALUES (?, ?, ?, ?, ?)", (filename, filename, content, signal_class, session_id)).lastrowid


def get_file(filename, entry_id=None):
    with database_connection() as db:
        row = db.execute("SELECT content FROM fingerprints WHERE filename = ? "
                         "AND (? IS NULL OR id = ?) ORDER BY id DESC LIMIT 1",
                         (filename, entry_id, entry_id)).fetchone()
        return row["content"] if row else None


def remove_fingerprint(fingerprint, entry_id=None):
    """Stable IDs distinguish duplicate names. Legacy callers remove the oldest match."""
    with database_connection() as db:
        changed = db.execute("DELETE FROM fingerprints WHERE id = "
                             "(SELECT id FROM fingerprints WHERE fingerprint = ? "
                             "AND (? IS NULL OR id = ?) ORDER BY id LIMIT 1)",
                             (fingerprint, entry_id, entry_id))
        return changed.rowcount == 1
