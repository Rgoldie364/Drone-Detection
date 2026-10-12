"""Collect labeled map points supplied by future RF/location data sources."""

import math
import threading


_points = []
_points_lock = threading.Lock()
_next_point_id = 1


def add_point(label: str, latitude: float, longitude: float) -> dict[str, str | int | float]:
	"""Add a labeled coordinate for the frontend map and return the stored point."""
	global _next_point_id

	label = str(label).strip()
	try:
		latitude = float(latitude)
		longitude = float(longitude)
	except (TypeError, ValueError) as error:
		raise ValueError("Latitude and longitude must be numbers.") from error

	if not label:
		raise ValueError("Point label cannot be empty.")
	if not math.isfinite(latitude) or not -90 <= latitude <= 90:
		raise ValueError("Latitude must be between -90 and 90.")
	if not math.isfinite(longitude) or not -180 <= longitude <= 180:
		raise ValueError("Longitude must be between -180 and 180.")

	with _points_lock:
		point = {
			"id": _next_point_id,
			"label": label,
			"latitude": latitude,
			"longitude": longitude,
		}
		_points.append(point)
		_next_point_id += 1
		return point.copy()


def add_temporary_point(
	label: str,
	latitude: float,
	longitude: float,
	lifetime_seconds: float = 10,
) -> dict[str, str | int | float]:
	"""Add a point that is automatically removed after its lifetime."""
	try:
		lifetime_seconds = float(lifetime_seconds)
	except (TypeError, ValueError) as error:
		raise ValueError("Point lifetime must be a positive number.") from error
	if not math.isfinite(lifetime_seconds) or lifetime_seconds <= 0:
		raise ValueError("Point lifetime must be a positive number.")

	point = add_point(label, latitude, longitude)
	expiry_timer = threading.Timer(
		lifetime_seconds,
		remove_point,
		args=(point["id"],),
	)
	expiry_timer.daemon = True
	expiry_timer.start()
	return point


def get_points() -> list[dict[str, str | int | float]]:
	"""Return a snapshot of points for the frontend map API."""
	with _points_lock:
		return [point.copy() for point in _points]


def remove_point(point_id: int) -> bool:
	"""Remove the point with this ID, returning whether it existed."""
	with _points_lock:
		for index, point in enumerate(_points):
			if point["id"] == point_id:
				del _points[index]
				return True
	return False
