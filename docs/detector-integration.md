# Detector connection

`detector.py` is unchanged. `DetectorBridge.py` wraps its `DroneRF_CNN`,
`MahalanobisOOD`, and `classify_spectrograms` interfaces. `main.py` owns the
connection to the event writer:

```text
SQLite fingerprint ID -> recording reader -> detector.py
                                          -> main.process_detection
                                          -> DisplayControl.record_observation
                                          -> SQLite evidence + existing map API
```

Training, acquisition, and the final recording/preprocessing format remain
separate work. Uploading a library entry does not automatically classify it or
train the model. The stored `signal_class` is a reference label, never a substitute
for the AI's prediction. Inference runs when the classify endpoint or Python
entry point is called; there is no background database polling in this change.

## Configure the AI

The normal station still starts with Python's standard library alone. To use
the optional detector, install its dependencies in your Python environment:

```sh
python -m pip install -r requirements-detector.txt
```

Provide trained weights and fitted OOD statistics. The global model created by
`detector.py` is untrained and is never used by the bridge. The service does not
train, fit, or adjust thresholds on incoming recordings.

For an existing training script, hand its prepared objects to the runtime:

```python
from DetectorBridge import DetectorService
from main import create_server

service = DetectorService()
service.configure(
    trained_model, calibrated_ood,
    model_version="mini4k-v1",
    class_mapping=["mini4k", "wifi", "bluetooth", "background"],
)
with create_server(detector_service=service) as server:
    server.serve_forever()
```

`class_mapping[i]` must match the class used for output index `i` during training;
the listed order is an example, not a claim about existing weights. All four known
classes must appear exactly once. Keep model and OOD objects private after
configuration. The OOD means and covariance must cover every known class.

Alternatively, save the prepared state and load it when starting `main.py`:

```python
import torch

torch.save({
    "format_version": 1,
    "model_version": "mini4k-v1",
    "class_mapping": ["mini4k", "wifi", "bluetooth", "background"],
    "model_state_dict": trained_model.state_dict(),
    "class_means": calibrated_ood.class_means,
    "inverse_covariance": calibrated_ood.inverse_covariance,
    "rejection_threshold": calibrated_ood.threshold,
}, "detector-checkpoint.pt")
```

On PowerShell:

```powershell
$env:DRONE_DETECTOR_CHECKPOINT = 'detector-checkpoint.pt'
py -3 main.py
```

On macOS/Linux:

```sh
DRONE_DETECTOR_CHECKPOINT=detector-checkpoint.pt python3 main.py
```

Relative checkpoint paths resolve beside `main.py`. Only configure checkpoints
you prepared or trust. Loading uses PyTorch's restricted `weights_only=True`
loader with CPU mapping, then installs the state in the unchanged CNN.
Give each distinct model/preprocessing/threshold configuration a new version.
No trained checkpoint ships with the repository.

The requirements call for the final threshold to be chosen using separate
validation sessions and fixed before testing. `detector.py`'s `fit()` threshold
is only preliminary. Supply the final validation-selected threshold here; keep
training, validation, and test sessions disjoint in your training/evaluation
workflow. This connection does not implement or certify that workflow.

## Pull a recording and feed main

Find the stable entry ID with `GET /api/database` (optionally filtered by
`signal_class` and `session_id`). The bridge reads the content and labels from
that exact row, so repeated filenames are safe.

The provisional default reader accepts one real-valued NumPy `.npy` spectrogram,
with shape `[H, W]`, `[1, H, W]`, or `[1, 1, H, W]`; both dimensions must be at
least 8 for the CNN's three pooling stages. It converts values to finite float32
and does no resizing or normalization. Use exactly the preprocessing used during
training. Raw IQ, audio, images, pickled objects, and multiple-sample batches are
not interpreted as spectrograms.

To use a later capture format, supply `DetectorService(recording_reader=reader)`.
The reader receives stored bytes and returns a finite real PyTorch tensor with
shape `[1, 1, H, W]`. It should implement the agreed preprocessing. No change to
`detector.py` or the database API is needed.

```powershell
$request = @{
    fingerprint_id = 17
    trial_id = 'trial-01'
    event_key = 'candidate-01'
    observation_id = 'classification-01'
    frequency_hz = 2440000000
    strength_db = -42
    calibration_id = 'antenna-01'
}
Invoke-RestMethod 'http://127.0.0.1:8000/api/detector/classify' `
    -Method Post -ContentType 'application/json' -Body ($request | ConvertTo-Json)
```

Or call `main.process_detection(request, service)` directly from a future
acquisition worker after saving its recording. The reply contains `result` (AI
evidence) and `event` (the committed map event). The existing browser obtains it
from `GET /api/map/points`; trial history includes the original inference evidence.

Only `fingerprint_id` is required. Optional context is `trial_id`, `event_key`,
`observation_id`, `label`, `frequency_hz`, `strength_db`, `receiver_latitude`,
`receiver_longitude`, `reference_heading_deg`, and `calibration_id`.
Use the candidate's event key for both inference and a later sweep. Classification
can alert before that sweep finishes. This route cannot accept a caller-supplied
class, score, aircraft position, or bearing. Send independently measured sweeps
through the existing map observation endpoint.

Defaults are trial `local`, event `recording-{id}`, and observation
`detector:{model_version}:{id}`. Repeating a request uses the existing observation
ID and preserves the first-alert time. Use an explicit new observation ID when
intentionally adding another observation. Receipt and alert timestamps are UTC
station processing times, including when replaying a saved recording; they are
not reconstructed acquisition timestamps.

Accepted `mini4k` results alert. `wifi`, `bluetooth`, `background`, and `unknown`
remain logged without a drone alert. RF never creates an aircraft position.
Evidence retains the model version, class-index mapping, confidence as `score`,
Mahalanobis distance, fixed threshold, fingerprint ID, recording-session ID,
and supplied channel/calibration context. Inference is serialized per service;
other HTTP handlers and Remote ID can continue on their own request threads.

## Status and checks

`GET /api/detector/status` reports readiness and configured model metadata. Missing
dependencies, a missing checkpoint, or an invalid checkpoint leave inference
unavailable while the station and Remote ID API remain usable. Classification
returns 503 for unavailable/failed inference, 404 for a missing recording ID,
and 400 for invalid input or unsupported recordings. Failed requests do not add
an observation or alert. Status is separate from the existing server/database
health endpoint. Runtime inference/reader failures are exposed in detector status;
a successful subsequent inference clears that fault.

```sh
python -m unittest discover -s tests -v
```

Without AI dependencies, the database and optional-startup checks still run and
AI-specific tests are explicitly skipped. With the optional packages installed,
the tests exercise the actual CNN and OOD code using deterministic synthetic
weights, including Unknown rejection, class mapping, checkpoint reload, HTTP
results, duplicate requests, and durable evidence. They verify the integration,
not trained-model accuracy or field performance.

Implementation references: [PyTorch model state loading](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)
and [NumPy numeric file loading](https://numpy.org/doc/stable/reference/generated/numpy.load.html).
