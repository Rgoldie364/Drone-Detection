"""SQLite persistence for RF fingerprints and their uploaded source files."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path


# Keep the database beside this module so every backend launch uses the same data.
DATABASE_PATH = Path(__file__).resolve().with_name("rf_database.sqlite3")


@contextmanager
def _database_connection():
	"""Commit successful operations and roll back failed database work."""
	connection = sqlite3.connect(DATABASE_PATH)
	try:
		yield connection
		connection.commit()
	except Exception:
		connection.rollback()
		raise
	finally:
		connection.close()


def initialize_database() -> None:
	"""Create the fingerprint table on first backend startup."""
	with _database_connection() as connection:
		connection.execute(
			"""
			CREATE TABLE IF NOT EXISTS fingerprints (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				fingerprint TEXT NOT NULL,
				filename TEXT,
				content BLOB
			)
			"""
		)


def get_fingerprints() -> list[str]:
	"""Return database entries in insertion order for the frontend list."""
	with _database_connection() as connection:
		rows = connection.execute(
			"SELECT fingerprint FROM fingerprints ORDER BY id"
		).fetchall()
	return [row[0] for row in rows]


def add_fingerprint(fingerprint: str) -> None:
	"""Store a manually entered fingerprint without file content."""
	with _database_connection() as connection:
		connection.execute(
			"INSERT INTO fingerprints (fingerprint) VALUES (?)",
			(fingerprint,),
		)


def add_file(filename: str, content: bytes) -> None:
	"""Store an uploaded file's name and exact bytes as one database entry."""
	with _database_connection() as connection:
		connection.execute(
			"INSERT INTO fingerprints (fingerprint, filename, content) VALUES (?, ?, ?)",
			(filename, filename, content),
		)


def get_file(filename: str) -> bytes | None:
	"""Return the newest stored file with this name, or None if absent."""
	with _database_connection() as connection:
		row = connection.execute(
			"SELECT content FROM fingerprints WHERE filename = ? ORDER BY id DESC LIMIT 1",
			(filename,),
		).fetchone()
	return row[0] if row else None


def remove_fingerprint(fingerprint: str) -> bool:
	"""Remove one matching entry and report whether it existed."""
	with _database_connection() as connection:
		row = connection.execute(
			"SELECT id FROM fingerprints WHERE fingerprint = ? ORDER BY id LIMIT 1",
			(fingerprint,),
		).fetchone()
		if row is None:
			return False
		connection.execute("DELETE FROM fingerprints WHERE id = ?", (row[0],))
	return True
