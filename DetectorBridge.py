"""Connect the unchanged detector.py to stored recordings and the station runtime.

No training or threshold fitting occurs during inference. Acquisition code can
replace the recording reader when its capture/preprocessing format is settled.
"""

import importlib
import io
import math
import threading
from pathlib import Path

import RFDataBase

KNOWN_CLASSES = ("mini4k", "wifi", "bluetooth", "background")


class DetectorUnavailable(RuntimeError):
    """The optional AI runtime or a configured model is unavailable."""


class RecordingNotFound(LookupError):
    """The requested fingerprint ID does not exist."""


def _runtime():
    try:
        return importlib.import_module("torch"), importlib.import_module("detector")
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
    """Default reader: one preprocessed real-valued .npy spectrogram per entry.

    Accept H x W, 1 x H x W or 1 x 1 x H x W. Do not infer an IQ format,
    resize, or normalize: preprocessing must match the configured model.
    """
    torch, _ = _runtime()
    np = importlib.import_module("numpy")
    if not content.startswith(b"\x93NUMPY"):
        raise ValueError("Recording must be a preprocessed .npy spectrogram; configure a reader for other formats.")
    try:
        array = np.load(io.BytesIO(content), allow_pickle=False)
    except (ValueError, TypeError, EOFError, OSError) as err:
        raise ValueError("Recording is not a valid numeric .npy spectrogram.") from err
    if array.dtype.kind not in "fiu":
        raise ValueError("Spectrogram values must be real numbers.")
    if array.ndim == 2:
        array = array[None, None, :, :]
    elif array.ndim == 3:
        array = array[None, :, :, :]
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.array(array, dtype=np.float32, copy=True)
    return _validate_spectrogram(torch.from_numpy(array), torch)


def _validate_spectrogram(sample, torch):
    if (not isinstance(sample, torch.Tensor) or sample.ndim != 4
            or tuple(sample.shape[:2]) != (1, 1) or min(sample.shape[2:]) < 8):
        raise ValueError("Provide one spectrogram with shape [1, 1, H, W] and H/W at least 8.")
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
        self._threshold = None
        self._last_error = None
        self._error = "No trained detector configured. Set DRONE_DETECTOR_CHECKPOINT or call configure()."

    def status(self):
        with self._lock:
            if self._model is None:
                return {"status": "unavailable", "error": self._error}
            status = {"status": "unavailable" if self._last_error else "ready", "model_version": self._version,
                      "class_mapping": list(self._classes), "rejection_threshold": self._threshold}
            if self._last_error:
                status["error"] = self._last_error
            return status

    def configure(self, model, ood_detector, *, model_version, class_mapping):
        """Attach an already trained CNN and OOD statistics calibrated beforehand.

        The caller supplies the output-index order used during training. Keep the
        model and OOD objects private after handing them to this service.
        """
        torch, ai = _runtime()
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be nonempty text.")
        if (not isinstance(class_mapping, (list, tuple)) or len(class_mapping) != 4
                or any(not isinstance(name, str) for name in class_mapping)
                or set(class_mapping) != set(KNOWN_CLASSES)):
            raise ValueError("class_mapping must list each of the four known RF classes in model-output order.")
        if not isinstance(model, ai.DroneRF_CNN) or not isinstance(ood_detector, ai.MahalanobisOOD):
            raise ValueError("Configure a DroneRF_CNN and MahalanobisOOD from detector.py.")
        if model.classifier.out_features != len(class_mapping):
            raise ValueError("The classifier output does not match class_mapping.")
        threshold = _finite(ood_detector.threshold, "rejection_threshold")
        means, covariance = ood_detector.class_means, ood_detector.inverse_covariance
        width = model.feature_layer[0].out_features
        if not isinstance(means, dict) or set(means) != set(range(len(class_mapping))):
            raise ValueError("OOD statistics must cover all four model classes.")
        tensors = [(covariance, (width, width))] + [(mean, (width,)) for mean in means.values()]
        for tensor, shape in tensors:
            if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                    or tensor.is_complex() or not torch.isfinite(tensor).all().item()):
                raise ValueError("OOD statistics have invalid dimensions or nonfinite values.")
        if any(not torch.isfinite(value).all().item() for value in model.state_dict().values()):
            raise ValueError("Model weights must be finite.")
        # detector.py computes OOD distances on CPU in double precision.
        ood_detector.class_means = {key: value.detach().cpu().double().clone() for key, value in means.items()}
        ood_detector.inverse_covariance = covariance.detach().cpu().double().clone()
        ood_detector.threshold = threshold
        model.eval()
        with self._lock:
            self._model, self._ood = model, ood_detector
            self._torch, self._ai = torch, ai
            self._version, self._classes = model_version.strip(), tuple(class_mapping)
            self._threshold, self._error = threshold, None
            self._last_error = None

    def load_checkpoint(self, checkpoint_path):
        """Load tensors and explicit class/threshold metadata, never a pickled model.

        See docs/detector-integration.md for the checkpoint contract. A failed
        initial load leaves the station usable with inference unavailable.
        """
        torch, ai = _runtime()
        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported detector checkpoint format; expected format_version 1.")
        required = {"model_version", "class_mapping", "model_state_dict", "class_means",
                    "inverse_covariance", "rejection_threshold"}
        if not required.issubset(checkpoint):
            raise ValueError("Detector checkpoint is missing model or calibrated OOD state.")
        model = ai.DroneRF_CNN(num_classes=4)
        model.load_state_dict(checkpoint["model_state_dict"])
        ood = ai.MahalanobisOOD()
        ood.class_means = checkpoint["class_means"]
        ood.inverse_covariance = checkpoint["inverse_covariance"]
        ood.threshold = checkpoint["rejection_threshold"]
        self.configure(model, ood, model_version=checkpoint["model_version"],
                       class_mapping=checkpoint["class_mapping"])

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
            # Deliberately do not use the untrained module-level model, fit(),
            # train_model(), or the stored ground-truth signal_class here.
            try:
                result, = self._ai.classify_spectrograms(self._model, self._ood, sample)
                prediction = result["prediction"]
                if result["is_unknown"] or prediction == "Unknown":
                    classification = "unknown"
                elif type(prediction) is int and 0 <= prediction < len(self._classes):
                    classification = self._classes[prediction]
                else:
                    raise ValueError("Invalid model class index.")
                score = _finite(result["confidence"], "confidence", high=1)
                distance = _finite(result["mahalanobis_distance"], "mahalanobis_distance")
            except Exception as err:
                self._last_error = f"Detector inference failed: {err}"
                raise DetectorUnavailable(self._last_error) from err
            self._last_error = None
            return {"source": "rf", "classification": classification, "score": score,
                    "mahalanobis_distance": distance, "model_version": self._version,
                    "class_mapping": list(self._classes), "rejection_threshold": self._threshold,
                    "fingerprint_id": entry_id, "recording_session_id": recording["session_id"],
                    "label": recording["filename"] or recording["fingerprint"]}
