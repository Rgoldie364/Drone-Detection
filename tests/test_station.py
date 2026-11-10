"""Regression checks for the station's legacy library and evidence projections."""

import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import DisplayControl as display
import RFDataBase as database
from main import FrontendHandler, PROJECT_ROOT


class StationTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "library.sqlite3"
        for setting in (patch.object(database, "DATABASE_PATH", self.path),
                        patch.object(display, "STARTED_AT", 0),
                        patch.dict("os.environ", DRONE_ASSOCIATION_WINDOW_SECONDS="5")):
            setting.start()
            self.addCleanup(setting.stop)

    def record(self, source, **fields):
        return display.record_observation(dict(source=source, label=source, trial_id="T1", **fields))

    def test_upgrade_preserves_files_ids_and_duplicate_names(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE fingerprints(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                       "fingerprint TEXT NOT NULL, filename TEXT, content BLOB)")
            db.execute("INSERT INTO fingerprints VALUES (17,'capture.bin','capture.bin',?)", (b"\x00old",))
            db.commit()
        database.initialize_database()
        second = database.add_file("capture.bin", b"new", "mini4k", "train-01")
        self.assertEqual(database.get_fingerprints(), ["capture.bin", "capture.bin"])
        self.assertIsNone(database.get_entries()[0]["session_id"])
        self.assertEqual(database.get_entries("mini4k", "train-01")[0]["id"], second)
        self.assertEqual(database.get_file("capture.bin", 17), b"\x00old")
        self.assertEqual(database.get_file("capture.bin"), b"new")
        self.assertTrue(database.remove_fingerprint("capture.bin", second))
        self.assertEqual(database.get_file("capture.bin"), b"\x00old")

    def test_rf_is_direction_only_and_first_alert_survives_a_later_sweep(self):
        data = dict(source="rf", label="Aircraft link", trial_id="T1", event_key="candidate",
                    observation_id="sample-1", classification="mini4k", latitude=35, longitude=-92)
        with ThreadPoolExecutor(max_workers=4) as workers:
            events = list(workers.map(display.record_observation, [data]*4))
        self.assertEqual(len({r["id"] for r in events}), 1)
        original = events[0]
        self.assertIsNone(original["latitude"])
        self.assertIsNotNone(original["first_alert_at"])
        later = self.record("rf", observation_id="sweep", event_key="candidate",
                            receiver_latitude=35, receiver_longitude=-92, bearing_deg=359, uncertainty_deg=8)
        self.assertEqual(later["id"], original["id"])
        self.assertEqual(later["first_alert_at"], original["first_alert_at"])
        self.assertEqual(len(display.map_snapshot("T1", True)["observations"]), 2)
        self.assertIsNone(self.record("rf", classification="unknown")["first_alert_at"])
        self.assertIsNone(self.record("rf", classification="wifi")["first_alert_at"])
        with patch.object(display, "STARTED_AT", later_time := display.time.time()+1):
            self.assertEqual(display.get_points()[0]["status"], "stale")
            with patch.object(display.time, "time", return_value=later_time+1):
                fresh = self.record("rf", event_key="candidate", observation_id="new-sample", classification="mini4k")
        self.assertIsNone(fresh["bearing_deg"])

    def test_unique_match_uses_receiver_reference_and_retains_original_reports(self):
        with patch.object(display.time, "time", return_value=100):
            rf = self.record("rf", classification="mini4k", receiver_latitude=0, receiver_longitude=0,
                             reference_heading_deg=350, bearing_deg=9, uncertainty_deg=3)
            self.record("remote_id", latitude=0, longitude=1, aircraft_id="east")
            display.record_observation(dict(source="remote_id", label="other", trial_id="T2", latitude=1, longitude=0))
            self.assertIsNone(display.get_points()[0]["linked_event_id"])
            report = self.record("remote_id", event_key="plane", latitude=1, longitude=0, aircraft_id="A")
        self.assertEqual(display.get_points()[0]["linked_event_id"], report["id"])
        with patch.object(display.time, "time", return_value=102):
            missing = self.record("remote_id", event_key="plane", aircraft_id="A")
            self.assertIsNone(missing["latitude"])
            self.assertNotIn("linked_rf_event_ids", next(p for p in display.get_points() if p["id"] == report["id"]))
            self.record("remote_id", latitude=2, longitude=0, aircraft_id="B")
        self.assertIsNone(display.get_points()[0]["linked_event_id"])
        self.assertEqual(display.get_points()[0]["first_alert_at"], rf["first_alert_at"])
        self.assertEqual(len(display.map_snapshot("T1", True)["observations"]), 5)

    def test_out_of_window_invalid_coordinates_and_expired_observations(self):
        with patch.object(display.time, "time", return_value=50):
            rf = self.record("rf", receiver_latitude=0, receiver_longitude=0, bearing_deg=0, uncertainty_deg=10)
            temporary = display.record_observation(dict(
                source="manual", label="Temporary reference", latitude=0, longitude=0, lifetime_seconds=10))
        with patch.object(display.time, "time", return_value=61):
            self.record("remote_id", aircraft_id="late", latitude=1, longitude=0)
            invalid = self.record("remote_id", latitude=160, longitude=0)
            self.assertIsNotNone(invalid["first_alert_at"])
            self.assertIsNone(invalid["latitude"])
            self.assertIsNone(next(p for p in display.get_points() if p["id"] == rf["id"])["linked_event_id"])
            self.assertNotIn(temporary["id"], [p["id"] for p in display.get_points()])
            self.assertTrue(display.remove_point(rf["id"]))
            self.assertNotIn(rf["id"], [p["id"] for p in display.get_points()])
            self.assertIn(rf["id"], [p["id"] for p in display.map_snapshot("T1", True)["points"]])

    def test_existing_http_routes_and_legacy_point_shape(self):
        handler = partial(FrontendHandler, directory=PROJECT_ROOT)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            origin = "http://127.0.0.1:" + str(server.server_port)

            def request(route, method="GET", body=None):
                raw = json.dumps(body).encode() if body is not None else None
                req = Request(origin+route, data=raw, method=method, headers={"Content-Type":"application/json"})
                with urlopen(req, timeout=5) as response:
                    return json.load(response)

            try:
                self.assertEqual(request("/api/health"), {"status":"ok"})
                self.assertEqual(request("/api/database", "POST", {"fingerprint":"manual"})["fingerprint"], "manual")
                self.assertEqual(request("/api/database")["fingerprints"], ["manual"])
                point = request("/api/map/points", "POST", {"label":"ref", "latitude":0, "longitude":0})
                self.assertEqual((point["label"], point["latitude"], point["source"]), ("ref", 0, "manual"))
                self.assertTrue(request("/api/map/points/"+str(point["id"]), "DELETE")["deleted"])
                self.assertEqual(request("/api/map/points"), {"points":[]})
                for route, data in (("/api/map/points", {"label":"x", "latitude":91, "longitude":1}),
                                    ("/api/database", [])):
                    with self.assertRaises(HTTPError) as caught:
                        request(route, "POST", data)
                    self.assertEqual(caught.exception.code, 400)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
