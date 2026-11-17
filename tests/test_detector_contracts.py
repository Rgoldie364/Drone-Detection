"""Bridge contracts exercised with real CPU inference and isolated SQLite files."""

import copy
import unittest
from unittest.mock import patch

import DisplayControl
import RFDataBase
from DetectorBridge import DetectorService, DetectorUnavailable, read_spectrogram
from main import process_detection
from support import AIEnvironment, HAS_AI, StationCase


@unittest.skipUnless(HAS_AI, "Install requirements-detector.txt for AI cases")
class DetectorContractTests(AIEnvironment, StationCase):
    def test_array_reader_preserves_values_size_and_channel_order(self):
        values = self.np.arange(3 * 9 * 11, dtype="float64").reshape(3, 9, 11) - 100
        sample = read_spectrogram(self.npy(values))
        self.assertEqual(tuple(sample.shape), (1, 3, 9, 11))
        self.assertEqual(sample.dtype, self.torch.float32)
        self.np.testing.assert_array_equal(sample.numpy()[0], values.astype("float32"))
        integers = self.np.full((3, 8, 8), 300, dtype="uint16")
        self.assertTrue((read_spectrogram(self.npy(integers)) == 300).all())

    def test_reader_rejects_small_corrupt_nonreal_and_overflow_inputs(self):
        arrays = [self.np.zeros((3, 7, 8)), self.np.zeros((3, 8, 7)),
                  self.np.full((3, 8, 8), 1e300), self.np.full((3, 8, 8), self.np.inf),
                  self.np.ones((3, 8, 8), dtype=bool), self.np.full((3, 8, 8), "x")]
        payloads = [self.npy(a) for a in arrays] + [self.npy()[:24], b"\x89PNG\r\n\x1a\ncorrupt"]
        for index, content in enumerate(payloads):
            with self.subTest(index=index), self.assertRaises(ValueError):
                read_spectrogram(content)

    def test_invalid_configuration_preserves_ready_service(self):
        service, model, ood = self.configured()
        original = service.status()
        kwargs = {"model_version": "bad", "class_mapping": ["mini4k", "background"]}
        variants = [dict(model_version=" "), dict(class_mapping=["camera", "background"]),
                    dict(class_names=["same", "same"]), dict(class_names=["", "noise"])]
        for change in variants:
            with self.subTest(change=change), self.assertRaises(ValueError):
                service.configure(model, ood, **(kwargs | change))
            self.assertEqual(service.status(), original)
        for threshold in (True, -1, float("nan"), float("inf"), None):
            invalid = copy.deepcopy(ood)
            invalid.threshold = threshold
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                service.configure(model, invalid, **kwargs)
        for change in ("missing-class", "wrong-shape", "nonfinite"):
            invalid = copy.deepcopy(ood)
            if change == "missing-class":
                invalid.class_means.pop(1)
            elif change == "wrong-shape":
                invalid.inverse_covariance = self.torch.eye(63)
            else:
                invalid.class_means[0][0] = float("nan")
            with self.subTest(change=change), self.assertRaises(ValueError):
                service.configure(model, invalid, **kwargs)
        invalid_model = copy.deepcopy(model)
        with self.torch.no_grad():
            invalid_model.classifier.bias[0] = float("inf")
        with self.assertRaises(ValueError):
            service.configure(invalid_model, ood, **kwargs)
        self.assertEqual(service.status(), original)

    def test_inference_never_changes_weights_calibration_or_recording(self):
        service, model, ood = self.configured()
        entry = self.recording(signal_class="background", session_id="held-out")
        recording = RFDataBase.get_recording(entry)
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        means = {k: v.clone() for k, v in ood.class_means.items()}
        covariance, threshold = ood.inverse_covariance.clone(), ood.threshold
        with patch.object(ood, "fit", side_effect=AssertionError("No training")), \
                patch.object(ood, "calibrate_threshold", side_effect=AssertionError("No calibration")), \
                patch.object(self.ai, "train_model", side_effect=AssertionError("No training")):
            results = [service.classify_recording(entry) for _ in range(2)]
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0]["classification"], "mini4k")
        self.assertEqual(RFDataBase.get_recording(entry), recording)
        self.assertEqual(ood.threshold, threshold)
        for key, value in weights.items():
            self.torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
        for key, value in means.items():
            self.torch.testing.assert_close(ood.class_means[key], value, rtol=0, atol=0)
        self.torch.testing.assert_close(ood.inverse_covariance, covariance, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_bad_inference_outputs_fail_without_events_and_recover(self):
        service, _, _ = self.configured()
        entry = self.recording()
        valid = {"prediction": 0, "confidence": 0.9, "is_unknown": False, "mahalanobis_distance": 0.0}
        changes = [{"prediction": -1}, {"prediction": 2}, {"confidence": float("nan")},
                   {"confidence": 1.1}, {"confidence": True}, {"mahalanobis_distance": -1},
                   {"mahalanobis_distance": float("inf")}]
        for change in changes:
            with self.subTest(change=change), patch.object(self.ai, "classify_spectrograms", return_value=[valid | change]):
                with self.assertRaises(DetectorUnavailable):
                    process_detection({"fingerprint_id": entry}, service)
                self.assertEqual(service.status()["status"], "unavailable")
                self.assertEqual(self.counts(), (0, 0, 0))
        self.assertEqual(service.classify_recording(entry)["classification"], "mini4k")
        self.assertEqual(service.status()["status"], "ready")

    def test_failed_checkpoint_reload_keeps_previous_model(self):
        service, _, _ = self.configured()
        entry = self.recording()
        expected = service.classify_recording(entry)
        bad = self.directory / "corrupt.pth"
        bad.write_bytes(b"not a checkpoint")
        with self.assertRaises(Exception):
            service.load_checkpoint(bad)
        self.assertEqual(service.status()["status"], "ready")
        self.assertEqual(service.classify_recording(entry), expected)
        initial = DetectorService.from_checkpoint(bad)
        self.assertEqual(initial.status()["status"], "unavailable")

    def test_new_model_version_and_trial_keep_retry_history_distinct(self):
        service, model, ood = self.configured()
        entry = self.recording()
        data = {"fingerprint_id": entry, "trial_id": "A"}
        with patch.object(DisplayControl.time, "time", return_value=100):
            first = process_detection(data, service)["event"]
        with patch.object(DisplayControl.time, "time", return_value=101):
            retry = process_detection(data, service)["event"]
        self.assertEqual(first, retry)
        service.configure(model, ood, model_version="contract-v2", class_mapping=["mini4k", "background"])
        with patch.object(DisplayControl.time, "time", return_value=102):
            second = process_detection(data, service)["event"]
            other_trial = process_detection(data | {"trial_id": "B"}, service)["event"]
        self.assertEqual(second["id"], first["id"])
        self.assertEqual(second["first_alert_at"], first["first_alert_at"])
        self.assertNotEqual(other_trial["id"], first["id"])
        observations = DisplayControl.map_snapshot("A", True)["observations"]
        self.assertEqual([o["evidence"]["model_version"] for o in observations], ["contract-v1", "contract-v2"])
        self.assertEqual(len(DisplayControl.map_snapshot("B", True)["observations"]), 1)

    def test_upload_classify_delete_and_restart_preserve_trial_evidence(self):
        service, _, _ = self.configured()
        self.serve(service)
        boundary = "station-test-boundary"
        content = self.npy()
        raw = (f'--{boundary}\r\nContent-Disposition: form-data; name="session_id"\r\n\r\nheld-out\r\n'
               f'--{boundary}\r\nContent-Disposition: form-data; name="signal_class"\r\n\r\nbackground\r\n'
               f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="fixture.npy"\r\n'
               'Content-Type: application/octet-stream\r\n\r\n').encode() + content + f"\r\n--{boundary}--\r\n".encode()
        status, upload, _ = self.request("/api/database/upload", method="POST", raw=raw,
                                        content_type=f"multipart/form-data; boundary={boundary}")
        self.assertEqual(status, 201)
        entry = upload["id"]
        self.assertEqual(self.request(f"/api/database/files/fixture.npy?id={entry}")[1], content)
        status, result, headers = self.request("/api/detector/classify", method="POST",
                    body={"fingerprint_id": entry, "trial_id": "http-trial", "calibration_id": "survey-1"})
        self.assertEqual(status, 201)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(result["result"]["classification"], "mini4k")
        event = result["event"]
        before = self.request("/api/map/points?trial_id=http-trial&history=1")[1]
        self.assertEqual(before["points"][0]["id"], event["id"])
        self.assertEqual(self.request("/api/database", method="DELETE", body={"id": entry, "fingerprint": "fixture.npy"})[0], 200)
        self.assertEqual(self.request("/api/detector/classify", method="POST", body={"fingerprint_id": entry})[0], 404)
        with patch.object(RFDataBase, "_initialized_path", None), patch.object(DisplayControl, "STARTED_AT", DisplayControl.time.time()+1):
            after = self.request("/api/map/points?trial_id=http-trial&history=1")[1]
        self.assertEqual(after["observations"], before["observations"])
        self.assertEqual(after["points"][0]["first_alert_at"], event["first_alert_at"])
        self.assertEqual(after["points"][0]["status"], "stale")
        self.assertEqual(after["points"][0]["recording_session_id"], "held-out")
