"""Connect the unchanged detector2.py to stored recordings and the station runtime.

No training or threshold fitting occurs during inference. Acquisition code can
replace the recording reader when its capture/preprocessing format is settled.
"""

import importlib
import hashlib
import io
import math
import threading
from pathlib import Path

import RFDataBase

STATION_CLASSES = {"mini4k", "wifi", "bluetooth", "background", "unknown"}


class DetectorUnavailable(RuntimeError):
    """The optional AI runtime or a configured model is unavailable."""


class RecordingNotFound(LookupError):
    """The requested fingerprint ID does not exist."""


def _runtime():
    try:
        return importlib.import_module("torch"), importlib.import_module("detector2")
    except (ImportError, OSError) as err:
        raise DetectorUnavailable(
            "AI dependencies are unavailable. Install requirements-detector.txt."
        ) from err


def _finite(value, field, low=0, high=None):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{field} must be a finite number.") from None
    if not math.isfinite(number) or number < low or (high is not None and number > high):
        raise ValueError(f"{field} is out of range.")
    return number


def read_spectrogram(content):
    """Read one RGB spectrogram image or a preprocessed three-channel .npy.

    Images follow test.py: convert to RGB, ToTensor, Normalize(0.5, 0.5).
    Arrays are already preprocessed, in [3,H,W] or [1,3,H,W] order. Neither
    path resizes inputs or interprets raw IQ samples.
    """
    torch, _ = _runtime()
    np = importlib.import_module("numpy")
    if content.startswith(b"\x93NUMPY"):
        try:
            array = np.load(io.BytesIO(content), allow_pickle=False)
        except (ValueError, TypeError, EOFError, OSError) as err:
            raise ValueError("Recording is not a valid numeric .npy spectrogram.") from err
        if array.dtype.kind not in "fiu":
            raise ValueError("Spectrogram values must be real numbers.")
        if array.ndim == 3:
            array = array[None, :, :, :]
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.array(array, dtype=np.float32, copy=True)
        sample = torch.from_numpy(array)
    else:
        Image = importlib.import_module("PIL.Image")
        try:
            with Image.open(io.BytesIO(content)) as image:
                array = np.array(image.convert("RGB"), dtype=np.float32, copy=True)
        except (ValueError, OSError, Image.DecompressionBombError) as err:
            raise ValueError("Recording must be an RGB spectrogram image or preprocessed .npy array.") from err
        sample = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
        sample = (sample / 255.0 - 0.5) / 0.5
    return _validate_spectrogram(sample, torch)


def _validate_spectrogram(sample, torch):
    if (not isinstance(sample, torch.Tensor) or sample.ndim != 4
            or tuple(sample.shape[:2]) != (1, 3) or min(sample.shape[2:]) < 8):
        raise ValueError("Provide one spectrogram with shape [1, 3, H, W] and H/W at least 8.")
    if sample.is_complex() or not torch.isfinite(sample.float()).all().item():
        raise ValueError("Spectrogram values must be finite real numbers.")
    return sample.float()


class DetectorService:
    def __init__(self, recording_reader=None):
        self._reader = recording_reader or read_spectrogram
        self._lock = threading.Lock()
        self._model = None
        self._ood = None
        self._ai = None
        self._torch = None
        self._version = None
        self._classes = None
        self._class_names = None
        self._threshold = None
        self._last_error = None
        self._error = "No trained detector configured. Set DRONE_DETECTOR_CHECKPOINT or call configure()."

    def status(self):
        with self._lock:
            if self._model is None:
                return {"status": "unavailable", "error": self._error}
            status = {"status": "unavailable" if self._last_error else "ready", "model_version": self._version,
                      "num_classes": self._model.classifier.out_features, "input_channels": 3,
                      "class_mapping": list(self._classes) if self._classes is not None else None,
                      "class_names": list(self._class_names) if self._class_names is not None else None,
                      "ood_calibrated": self._ood is not None, "rejection_threshold": self._threshold}
            if self._ood is None or self._classes is None:
                status["notice"] = ("CNN predictions are available. Accepted station classes require "
                                    "an explicit class mapping and calibrated OOD state.")
            if self._last_error:
                status["error"] = self._last_error
            return status

    def configure(self, model, ood_detector=None, *, model_version, class_mapping=None, class_names=None):
        """Attach a trained CNN and optional previously calibrated OOD statistics.

        Class names and station mappings are in training-output order. Several
        model outputs may map to the same station class. Missing calibration or
        mapping preserves raw CNN predictions without creating accepted alerts.
        Keep model and OOD objects private after handing them to this service.
        """
        torch, ai = _runtime()
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be nonempty text.")
        if not isinstance(model, ai.DroneRF_CNN):
            raise ValueError("Configure a DroneRF_CNN from detector2.py.")
        count = model.classifier.out_features
        if count < 1 or model.conv_layers[0].in_channels != 3:
            raise ValueError("The classifier must have three input channels and at least one output.")
        if class_mapping is not None:
            if (not isinstance(class_mapping, (list, tuple)) or len(class_mapping) != count
                    or any(not isinstance(name, str) or name not in STATION_CLASSES for name in class_mapping)):
                raise ValueError("class_mapping must contain one supported station class per model output.")
        if class_names is not None:
            if (not isinstance(class_names, (list, tuple)) or len(class_names) != count
                    or any(not isinstance(name, str) or not name.strip() for name in class_names)
                    or len(set(class_names)) != count):
                raise ValueError("class_names must contain one unique nonempty training label per model output.")
        threshold = None
        if ood_detector is not None:
            if not isinstance(ood_detector, ai.MahalanobisOOD):
                raise ValueError("Configure a MahalanobisOOD from detector2.py.")
            threshold = _finite(ood_detector.threshold, "rejection_threshold")
            means, covariance = ood_detector.class_means, ood_detector.inverse_covariance
            width = model.feature_layer[0].out_features
            if not isinstance(means, dict) or set(means) != set(range(count)):
                raise ValueError("OOD statistics must cover every model class.")
            tensors = [(covariance, (width, width))] + [(mean, (width,)) for mean in means.values()]
            for tensor, shape in tensors:
                if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                        or tensor.is_complex() or not torch.isfinite(tensor).all().item()):
                    raise ValueError("OOD statistics have invalid dimensions or nonfinite values.")
            # detector2.py computes OOD distances on CPU in double precision.
            ood_detector.class_means = {key: value.detach().cpu().double().clone() for key, value in means.items()}
            ood_detector.inverse_covariance = covariance.detach().cpu().double().clone()
            ood_detector.threshold = threshold
        if any(not torch.isfinite(value).all().item() for value in model.state_dict().values()):
            raise ValueError("Model weights must be finite.")
        model.eval()
        with self._lock:
            self._model, self._ood = model, ood_detector
            self._torch, self._ai = torch, ai
            self._version = model_version.strip()
            self._classes = tuple(class_mapping) if class_mapping is not None else None
            self._class_names = tuple(class_names) if class_names is not None else None
            self._threshold, self._error = threshold, None
            self._last_error = None

    def load_checkpoint(self, checkpoint_path):
        """Load a raw state_dict (cnn_model1.pth) or a metadata-bearing bundle.

        See docs/detector-integration.md for the checkpoint contract. A failed
        initial load leaves the station usable with inference unavailable.
        """
        torch, ai = _runtime()
        checkpoint_path = Path(checkpoint_path)
        content = checkpoint_path.read_bytes()
        checkpoint = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Expected a detector2 state_dict or a model_state_dict bundle.")
        metadata = checkpoint if "model_state_dict" in checkpoint else {}
        if metadata and metadata.get("format_version") != 1:
            raise ValueError("Unsupported detector checkpoint bundle; expected format_version 1.")
        weights = metadata.get("model_state_dict", checkpoint)
        output = weights.get("classifier.weight") if isinstance(weights, dict) else None
        if not isinstance(output, torch.Tensor) or output.ndim != 2 or output.shape[0] < 1:
            raise ValueError("Checkpoint is missing a valid classifier.weight tensor.")
        model = ai.DroneRF_CNN(num_classes=output.shape[0])
        model.load_state_dict(weights, strict=True)
        ood = None
        ood_keys = {"class_means", "inverse_covariance", "rejection_threshold"}
        if ood_keys.intersection(metadata):
            if not ood_keys.issubset(metadata):
                raise ValueError("Detector checkpoint contains incomplete calibrated OOD state.")
            ood = ai.MahalanobisOOD()
            ood.class_means = metadata["class_means"]
            ood.inverse_covariance = metadata["inverse_covariance"]
            ood.threshold = metadata["rejection_threshold"]
        version = metadata.get("model_version", f"{checkpoint_path.name}:{hashlib.sha256(content).hexdigest()[:16]}")
        self.configure(model, ood, model_version=version, class_mapping=metadata.get("class_mapping"),
                       class_names=metadata.get("class_names"))

    @classmethod
    def from_checkpoint(cls, checkpoint_path=None):
        service = cls()
        if checkpoint_path:
            try:
                service.load_checkpoint(checkpoint_path)
            except Exception as err:
                # Optional AI setup must not prevent the independent station API
                # and Remote ID path from starting. Surface the fault in status.
                service._error = f"Could not load detector checkpoint: {err}"
        return service

    def classify_recording(self, entry_id):
        """Read by ID, run the existing AI, and return source-labeled evidence."""
        if isinstance(entry_id, bool) or not isinstance(entry_id, int) or entry_id <= 0:
            raise ValueError("fingerprint_id must be a positive integer.")
        with self._lock:
            if self._model is None:
                raise DetectorUnavailable(self._error)
            recording = RFDataBase.get_recording(entry_id)
            if recording is None:
                raise RecordingNotFound("Recording was not found.")
            if recording["content"] is None:
                raise ValueError("This fingerprint has no recording content.")
            try:
                sample = _validate_spectrogram(self._reader(recording["content"]), self._torch)
            except ValueError:
                raise
            except Exception as err:
                self._last_error = f"Recording reader failed: {err}"
                raise DetectorUnavailable(self._last_error) from err
            # Never train, fit, calibrate, or use a stored ground-truth label here.
            try:
                if self._ood is not None:
                    result, = self._ai.classify_spectrograms(self._model, self._ood, sample)
                else:
                    # The supplied checkpoint has CNN weights only. Run those
                    # weights directly and preserve the missing OOD state.
                    device = next(self._model.parameters()).device
                    with self._torch.no_grad():
                        probabilities = self._torch.softmax(self._model(sample.to(device)), dim=1)
                    result = {"prediction": int(probabilities.argmax(dim=1).item()),
                              "confidence": probabilities.max().item(), "is_unknown": None,
                              "mahalanobis_distance": None}
                prediction = result["prediction"]
                index = None
                if result["is_unknown"] or prediction == "Unknown":
                    classification, reason = "unknown", "ood_rejected"
                elif type(prediction) is int and 0 <= prediction < self._model.classifier.out_features:
                    index = prediction
                    mapped = self._classes[index] if self._classes is not None else "unknown"
                    if self._ood is None:
                        classification, reason = "unknown", "ood_unavailable"
                    elif mapped == "unknown":
                        classification, reason = "unknown", "class_unmapped"
                    else:
                        classification, reason = mapped, "accepted"
                else:
                    raise ValueError("Invalid model class index.")
                score = _finite(result["confidence"], "confidence", high=1)
                distance = (_finite(result["mahalanobis_distance"], "mahalanobis_distance")
                            if self._ood is not None else None)
            except Exception as err:
                self._last_error = f"Detector inference failed: {err}"
                raise DetectorUnavailable(self._last_error) from err
            self._last_error = None
            return {"source": "rf", "classification": classification, "score": score,
                    "prediction_index": index,
                    "prediction_label": self._class_names[index] if index is not None and self._class_names else None,
                    "classification_reason": reason, "ood_calibrated": self._ood is not None,
                    "ood_rejected": result["is_unknown"],
                    "mahalanobis_distance": distance, "model_version": self._version,
                    "class_mapping": list(self._classes) if self._classes is not None else None,
                    "class_names": list(self._class_names) if self._class_names is not None else None,
                    "rejection_threshold": self._threshold,
                    "fingerprint_id": entry_id, "recording_session_id": recording["session_id"],
                    "label": recording["filename"] or recording["fingerprint"]}
