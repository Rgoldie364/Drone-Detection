"""HTTP failure and isolation cases that require no optional AI packages."""

import os
from unittest.mock import Mock, patch

import RFDataBase
from DetectorBridge import DetectorService
from main import create_server
from support import StationCase


class APIContractTests(StationCase):
    def test_invalid_json_and_protected_fields_do_not_run_inference(self):
        service = Mock()
        self.serve(service)
        payloads = [b"{", b"[]", b"null", b"1", b'"text"']
        for payload in payloads:
            with self.subTest(payload=payload):
                self.assertEqual(self.request("/api/detector/classify", method="POST", raw=payload)[0], 400)
        protected = ("source", "classification", "score", "model_version", "rejection_threshold",
                     "class_mapping", "prediction_index", "ood_rejected", "bearing_deg", "latitude", "longitude")
        for field in protected:
            with self.subTest(field=field):
                status, payload, _ = self.request("/api/detector/classify", method="POST",
                                                  body={"fingerprint_id": 1, field: "forged"})
                self.assertEqual(status, 400)
                self.assertIn(field, payload["error"])
        service.classify_recording.assert_not_called()
        self.assertEqual(self.counts(), (0, 0, 0))

    def test_sqlite_write_failure_rolls_back_event_and_allows_retry(self):
        service = Mock()
        service.classify_recording.return_value = {"source": "rf", "classification": "mini4k", "label": "fixture",
                                                   "fingerprint_id": 1, "model_version": "http-fixture"}
        self.serve(service)
        with RFDataBase.database_connection() as db:
            db.execute("CREATE TRIGGER fail_observation BEFORE INSERT ON station_observations "
                       "BEGIN SELECT RAISE(ABORT, 'test disk failure'); END")
        status, payload, _ = self.request("/api/detector/classify", method="POST", body={"fingerprint_id": 1})
        self.assertEqual(status, 503)
        self.assertEqual(payload, {"error": "Local database is unavailable."})
        self.assertEqual(self.counts(), (0, 0, 0))
        with RFDataBase.database_connection() as db:
            db.execute("DROP TRIGGER fail_observation")
        self.assertEqual(self.request("/api/detector/classify", method="POST", body={"fingerprint_id": 1})[0], 201)
        self.assertEqual(self.counts(), (1, 1, 0))

    def test_static_server_does_not_publish_model_database_or_python(self):
        self.serve(DetectorService())
        for route in ("/rf_database.sqlite3", "/cnn_model1.pth", "/DetectorBridge.py", "/tests/test_station.py"):
            for method in ("GET", "HEAD"):
                with self.subTest(route=route, method=method):
                    self.assertEqual(self.request(route, method=method)[0], 404)
        self.assertEqual(self.request("/")[0], 200)
        self.assertEqual(self.request("/vendor/leaflet/leaflet.js")[0], 200)
        self.assertEqual(self.request("/api/detector/status")[2]["Cache-Control"], "no-store")

    def test_explicit_empty_checkpoint_disables_ai_loading(self):
        with patch.dict(os.environ, DRONE_DETECTOR_CHECKPOINT=""), \
                patch("DetectorBridge._runtime", side_effect=AssertionError("AI disabled")):
            server = create_server(port=0)
            self.addCleanup(server.server_close)
            self.assertEqual(server.detector_service.status()["status"], "unavailable")
            self.assertEqual(server.server_address[0], "127.0.0.1")
