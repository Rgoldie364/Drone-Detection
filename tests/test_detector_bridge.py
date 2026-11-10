"""Database/HTTP integration plus the real, unchanged CNN and OOD interfaces."""

import importlib.util
import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import DisplayControl
import RFDataBase
from DetectorBridge import DetectorService, DetectorUnavailable, read_spectrogram
from main import create_server, process_detection


class DatabaseTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        for setting in (patch.object(RFDataBase, "DATABASE_PATH", self.directory / "test.sqlite3"),
                        patch.object(DisplayControl, "STARTED_AT", 0)):
            setting.start()
            self.addCleanup(setting.stop)

    def serve(self, service):
        server = create_server(port=0, detector_service=service)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()

        def stop():
            server.shutdown()
            worker.join()
            server.server_close()

        self.addCleanup(stop)
        self.origin = f"http://127.0.0.1:{server.server_port}"

    def request(self, route, body=None):
        data = json.dumps(body).encode() if body is not None else None
        request = Request(self.origin + route, data=data, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            return json.load(response)


class OptionalDetectorTests(DatabaseTestCase):
    def test_database_reads_exact_id_and_retains_labels(self):
        first = RFDataBase.add_file("same.npy", b"first", "mini4k", "session-a")
        second = RFDataBase.add_file("same.npy", b"second", "wifi", "session-b")
        self.assertEqual(RFDataBase.get_recording(first)["content"], b"first")
        record = RFDataBase.get_recording(second)
        self.assertEqual((record["content"], record["signal_class"], record["session_id"]),
                         (b"second", "wifi", "session-b"))
        self.assertIsNone(RFDataBase.get_recording(second + 1))

    def test_unconfigured_service_does_not_import_ai_and_station_still_works(self):
        with patch("DetectorBridge._runtime", side_effect=AssertionError("AI must be optional")):
            service = DetectorService.from_checkpoint()
            self.serve(service)
            self.assertEqual(self.request("/api/health"), {"status": "ok"})
            self.assertEqual(self.request("/api/detector/status")["status"], "unavailable")
            with self.assertRaises(HTTPError) as raised:
                self.request("/api/detector/classify", {"fingerprint_id": 1})
            self.assertEqual(raised.exception.code, 503)
            report = self.request("/api/map/points", {"source": "remote_id", "label": "aircraft"})
            self.assertIsNotNone(report["first_alert_at"])
            self.assertEqual(self.request("/api/database"), {"entries": [], "fingerprints": []})

    def test_checkpoint_failure_is_visible_and_does_not_prevent_startup(self):
        with patch("DetectorBridge._runtime", side_effect=DetectorUnavailable("PyTorch missing")):
            with patch.dict(os.environ, DRONE_DETECTOR_CHECKPOINT="missing.pt"):
                server = create_server(port=0)
            self.addCleanup(server.server_close)
            status = server.detector_service.status()
            self.assertEqual(status["status"], "unavailable")
            self.assertIn("PyTorch missing", status["error"])


HAS_AI = all(importlib.util.find_spec(name) is not None for name in ("torch", "numpy", "PIL"))


@unittest.skipUnless(HAS_AI, "Install requirements-detector.txt to run real AI integration tests")
class DetectorIntegrationTests(DatabaseTestCase):
    @classmethod
    def setUpClass(cls):
        import numpy
        import torch
        import detector2
        cls.np, cls.torch, cls.ai = numpy, torch, detector2
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def configured(self, mapping=None):
        # Controlled weights make class mapping deterministic. This is a test
        # fixture, not a trained model or an accuracy claim.
        model = self.ai.DroneRF_CNN(num_classes=4)
        with self.torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.classifier.bias[0] = 5
        ood = self.ai.MahalanobisOOD()
        ood.class_means = {index: self.torch.zeros(64) for index in range(4)}
        ood.inverse_covariance = self.torch.eye(64)
        ood.threshold = 1.0
        service = DetectorService()
        service.configure(model, ood, model_version="test-model-v1",
                          class_mapping=mapping or ["mini4k", "wifi", "bluetooth", "background"])
        return service, model, ood

    def recording(self, array=None, **labels):
        payload = io.BytesIO()
        self.np.save(payload, self.np.ones((3, 8, 8), dtype="float32") if array is None else array)
        return RFDataBase.add_file("capture.npy", payload.getvalue(), **labels)

    def test_real_inference_reaches_http_map_and_durable_trial_history(self):
        service, _, _ = self.configured()
        # The ground-truth library label must not become the predicted class.
        entry_id = self.recording(signal_class="wifi", session_id="held-out-01")
        self.serve(service)
        data = {"fingerprint_id": entry_id, "trial_id": "trial-1", "event_key": "candidate-1",
                "observation_id": "classification-1", "frequency_hz": 2.44e9, "strength_db": -42,
                "calibration_id": "antenna-1"}
        response = self.request("/api/detector/classify", data)
        result, event = response["result"], response["event"]
        self.assertEqual(result["classification"], "mini4k")
        self.assertGreater(result["score"], 0.9)
        self.assertEqual(result["mahalanobis_distance"], 0)
        self.assertEqual(event["source"], "rf")
        self.assertIsNone(event["latitude"])
        self.assertIsNotNone(event["first_alert_at"])
        self.assertEqual(event["fingerprint_id"], entry_id)
        self.assertEqual(event["recording_session_id"], "held-out-01")
        self.assertEqual(event["frequency_hz"], 2.44e9)
        self.assertEqual(event["calibration_id"], "antenna-1")
        replay = self.request("/api/detector/classify", data)
        self.assertEqual(replay["event"]["first_alert_at"], event["first_alert_at"])
        history = self.request("/api/map/points?trial_id=trial-1&history=1")
        self.assertEqual(len(history["observations"]), 1)
        evidence = history["observations"][0]["evidence"]
        for key in ("model_version", "rejection_threshold", "mahalanobis_distance", "class_mapping"):
            self.assertEqual(evidence[key], result[key])
        # A later sweep uses the same event without delaying or replacing the alert.
        sweep = DisplayControl.record_observation(dict(source="rf", label="bearing", trial_id="trial-1",
                    event_key="candidate-1", observation_id="sweep-1", bearing_deg=35, uncertainty_deg=10,
                    receiver_latitude=35, receiver_longitude=-92))
        self.assertEqual((sweep["id"], sweep["first_alert_at"]), (event["id"], event["first_alert_at"]))
        with patch.object(RFDataBase, "_initialized_path", None):
            self.assertEqual(DisplayControl.map_snapshot("trial-1", True)["observations"][0]["evidence"], evidence)

    def test_every_class_maps_by_configured_index_and_only_mini4k_alerts(self):
        entry_id = self.recording()
        for name in ("mini4k", "wifi", "bluetooth", "background"):
            with self.subTest(name=name):
                mapping = [name] + [item for item in ("mini4k", "wifi", "bluetooth", "background") if item != name]
                service, _, _ = self.configured(mapping)
                response = process_detection({"fingerprint_id": entry_id, "trial_id": name}, service)
                self.assertEqual(response["result"]["classification"], name)
                self.assertEqual(response["event"]["first_alert_at"] is not None, name == "mini4k")

    def test_unknown_rejection_uses_frozen_threshold_and_does_not_alert(self):
        service, model, ood = self.configured()
        ood.class_means = {index: self.torch.ones(64) for index in range(4)}
        service.configure(model, ood, model_version="rejection-fixture",
                          class_mapping=["mini4k", "wifi", "bluetooth", "background"])
        with patch.object(ood, "fit", side_effect=AssertionError("Must not fit during inference")), \
                patch.object(ood, "calibrate_threshold", side_effect=AssertionError("Must not calibrate during inference")):
            response = process_detection({"fingerprint_id": self.recording()}, service)
        self.assertEqual(response["result"]["classification"], "unknown")
        self.assertEqual(response["result"]["mahalanobis_distance"], 8)
        self.assertEqual(response["result"]["rejection_threshold"], 1)
        self.assertIsNone(response["event"]["first_alert_at"])

    def test_checkpoint_round_trip_and_rejected_incomplete_model(self):
        service, model, ood = self.configured()
        checkpoint = {"format_version": 1, "model_version": "test-model-v1",
                      "class_mapping": service.status()["class_mapping"], "model_state_dict": model.state_dict(),
                      "class_means": ood.class_means, "inverse_covariance": ood.inverse_covariance,
                      "rejection_threshold": ood.threshold}
        target = self.directory / "detector.pt"
        self.torch.save(checkpoint, target)
        restored = DetectorService.from_checkpoint(target)
        entry_id = self.recording()
        self.assertEqual(restored.classify_recording(entry_id), service.classify_recording(entry_id))
        del checkpoint["rejection_threshold"]
        self.torch.save(checkpoint, target)
        self.assertEqual(DetectorService.from_checkpoint(target).status()["status"], "unavailable")
        with self.assertRaises(ValueError):
            DetectorService().configure(model, self.ai.MahalanobisOOD(), model_version="unfitted",
                                       class_mapping=service.status()["class_mapping"])
        with self.assertRaises(ValueError):
            DetectorService().configure(model, ood, model_version="bad-mapping", class_mapping=["mini4k"] * 3)

    def test_invalid_recordings_and_client_fields_fail_without_writing_events(self):
        service, _, _ = self.configured()
        self.serve(service)
        bad_ids = [RFDataBase.add_fingerprint("label-only"), RFDataBase.add_file("iq.bin", b"IQ"),
                   self.recording(self.np.zeros((4, 4))),
                   self.recording(self.np.full((3, 8, 8), self.np.nan)),
                   self.recording(self.np.zeros((2, 3, 8, 8))),
                   self.recording(self.np.zeros((1, 1, 8, 8))),
                   self.recording(self.np.zeros((8, 8, 3))),
                   self.recording(self.np.array([[object()]], dtype=object)),
                   self.recording(self.np.ones((8, 8), dtype=complex))]
        for entry_id in bad_ids + [True, "1", -1]:
            with self.subTest(entry_id=entry_id), self.assertRaises(HTTPError) as raised:
                self.request("/api/detector/classify", {"fingerprint_id": entry_id})
            self.assertEqual(raised.exception.code, 400)
        with self.assertRaises(HTTPError) as raised:
            self.request("/api/detector/classify", {"fingerprint_id": 10000})
        self.assertEqual(raised.exception.code, 404)
        with self.assertRaises(HTTPError) as raised:
            self.request("/api/detector/classify", {"fingerprint_id": self.recording(), "classification": "mini4k"})
        self.assertEqual(raised.exception.code, 400)
        self.assertEqual(DisplayControl.get_points(), [])

    def test_parallel_retries_share_event_and_reader_is_replaceable(self):
        service, model, ood = self.configured()
        service = DetectorService(recording_reader=lambda _: self.torch.ones(1, 3, 8, 8))
        service.configure(model, ood, model_version="custom-reader-v1",
                          class_mapping=["mini4k", "wifi", "bluetooth", "background"])
        entry_id = RFDataBase.add_file("future-format.bin", b"custom-format")
        with ThreadPoolExecutor(max_workers=4) as workers:
            responses = list(workers.map(lambda _: process_detection(
                {"fingerprint_id": entry_id, "trial_id": "concurrent"}, service), range(4)))
        self.assertEqual(len({item["event"]["id"] for item in responses}), 1)
        self.assertEqual(len(DisplayControl.map_snapshot("concurrent", True)["observations"]), 1)

    def test_reader_accepts_single_sample_shapes_and_reports_model_failures(self):
        for shape in ((3, 8, 8), (1, 3, 8, 8)):
            content = io.BytesIO()
            self.np.save(content, self.np.zeros(shape))
            self.assertEqual(tuple(read_spectrogram(content.getvalue()).shape), (1, 3, 8, 8))
        service, _, _ = self.configured()
        entry_id = self.recording()
        with patch.object(self.ai, "classify_spectrograms", side_effect=RuntimeError("device lost")):
            with self.assertRaisesRegex(DetectorUnavailable, "device lost"):
                process_detection({"fingerprint_id": entry_id}, service)
            self.assertEqual(service.status()["status"], "unavailable")
            self.assertIn("device lost", service.status()["error"])
        self.assertEqual(DisplayControl.get_points(), [])
        service.classify_recording(entry_id)
        self.assertEqual(service.status()["status"], "ready")
        with patch.object(service, "_reader", side_effect=RuntimeError("reader unavailable")):
            with self.assertRaisesRegex(DetectorUnavailable, "reader unavailable"):
                process_detection({"fingerprint_id": entry_id}, service)
        self.assertEqual(DisplayControl.get_points(), [])

    def test_image_reader_matches_training_rgb_normalization(self):
        from PIL import Image
        pixels = self.np.zeros((8, 8, 3), dtype="uint8")
        pixels[:, :, 1] = 128
        pixels[:, :, 2] = 255
        payload = io.BytesIO()
        Image.fromarray(pixels).save(payload, format="PNG")
        sample = read_spectrogram(payload.getvalue())
        expected = (self.torch.tensor([0, 128, 255], dtype=self.torch.float32) / 255.0 - 0.5) / 0.5
        self.assertEqual(tuple(sample.shape), (1, 3, 8, 8))
        self.torch.testing.assert_close(sample[0, :, 0, 0], expected, rtol=0, atol=0)
        self.assertTrue((sample[0, :, -1, -1] == expected).all())
        gray = io.BytesIO()
        Image.new("L", (8, 8), 255).save(gray, format="PNG")
        self.assertTrue((read_spectrogram(gray.getvalue()) == 1).all())
        service, _, _ = self.configured()
        entry_id = RFDataBase.add_file("spectrogram.png", payload.getvalue())
        self.assertEqual(service.classify_recording(entry_id)["classification"], "mini4k")

    def test_supplied_checkpoint_loads_by_default_and_logs_raw_cnn_results(self):
        from PIL import Image
        with patch.dict(os.environ, {}, clear=True):
            server = create_server(port=0)
        self.addCleanup(server.server_close)
        service = server.detector_service
        status = service.status()
        self.assertEqual(status["status"], "ready")
        self.assertEqual((status["num_classes"], status["input_channels"]), (37, 3))
        self.assertTrue(status["model_version"].startswith("cnn_model1.pth:"))
        self.assertFalse(status["ood_calibrated"])
        self.assertIsNone(status["class_names"])
        self.assertIsNone(status["class_mapping"])
        self.assertIsNone(status["rejection_threshold"])
        payload = io.BytesIO()
        Image.new("RGB", (16, 16), (0, 128, 255)).save(payload, format="PNG")
        entry_id = RFDataBase.add_file("spectrogram.png", payload.getvalue(), "mini4k", "model1-test")
        # Compare the service result with a direct forward pass of the trained weights.
        expected = self.ai.DroneRF_CNN(num_classes=37)
        checkpoint_path = Path(__file__).resolve().parents[1] / "cnn_model1.pth"
        expected.load_state_dict(self.torch.load(checkpoint_path, map_location="cpu", weights_only=True))
        expected.eval()
        with self.torch.no_grad():
            probabilities = self.torch.softmax(expected(read_spectrogram(payload.getvalue())), dim=1)
        self.serve(service)
        response = self.request("/api/detector/classify", {"fingerprint_id": entry_id, "trial_id": "trained"})
        result = response["result"]
        self.assertEqual(result["prediction_index"], probabilities.argmax(dim=1).item())
        self.assertAlmostEqual(result["score"], probabilities.max().item())
        self.assertIsNone(result["prediction_label"])
        self.assertIsNone(result["ood_rejected"])
        self.assertIsNone(result["mahalanobis_distance"])
        self.assertEqual(result["classification_reason"], "ood_unavailable")
        self.assertEqual(result["classification"], "unknown")
        self.assertIsNone(response["event"]["first_alert_at"])
        evidence = self.request("/api/map/points?trial_id=trained&history=1")["observations"][0]["evidence"]
        for field in ("prediction_index", "prediction_label", "ood_calibrated", "ood_rejected",
                      "class_names", "class_mapping", "classification_reason", "score"):
            self.assertEqual(evidence[field], result[field])

    def test_output_count_and_metadata_are_independent_of_legacy_four_classes(self):
        model = self.ai.DroneRF_CNN(num_classes=37)
        with self.torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.classifier.bias[36] = 5
        ood = self.ai.MahalanobisOOD()
        ood.class_means = {index: self.torch.zeros(64) for index in range(37)}
        ood.inverse_covariance = self.torch.eye(64)
        ood.threshold = 1.0
        names = [f"fixture-class-{index}" for index in range(37)]
        mapping = ["background"] * 36 + ["mini4k"]
        service = DetectorService()
        service.configure(model, model_version="37-classes-uncalibrated", class_names=names, class_mapping=mapping)
        entry_id = self.recording()
        self.assertEqual(service.classify_recording(entry_id)["classification"], "unknown")
        service.configure(model, ood, model_version="37-classes-calibrated", class_names=names, class_mapping=mapping)
        response = process_detection({"fingerprint_id": entry_id}, service)
        self.assertEqual(response["result"]["prediction_index"], 36)
        self.assertEqual(response["result"]["prediction_label"], names[36])
        self.assertEqual(response["result"]["classification"], "mini4k")
        self.assertIsNotNone(response["event"]["first_alert_at"])
        self.assertEqual(response["event"]["class_mapping"], mapping)
        service.configure(model, ood, model_version="unmapped")
        self.assertEqual(service.classify_recording(entry_id)["classification_reason"], "class_unmapped")
        with self.assertRaises(ValueError):
            service.configure(model, model_version="wrong-name-count", class_names=names[:4])
        with self.assertRaises(ValueError):
            service.configure(model, model_version="wrong-mapping-count", class_mapping=mapping[:4])

    def test_legacy_single_channel_weights_are_rejected(self):
        model = self.ai.DroneRF_CNN(num_classes=4)
        weights = model.state_dict()
        weights["conv_layers.0.weight"] = weights["conv_layers.0.weight"][:, :1]
        target = self.directory / "old-model.pth"
        self.torch.save(weights, target)
        status = DetectorService.from_checkpoint(target).status()
        self.assertEqual(status["status"], "unavailable")
        self.assertIn("size mismatch", status["error"])


if __name__ == "__main__":
    unittest.main()
