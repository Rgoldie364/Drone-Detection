# Detector connection

`DetectorBridge.py` connects the unchanged `detector2.py` to stored RF recordings.
`main.py` loads the trained `cnn_model1.pth` beside it by default and sends results
through the existing event writer:

```text
SQLite recording ID -> RGB spectrogram reader -> detector2.DroneRF_CNN
                                             -> main.process_detection
                                             -> SQLite evidence + map API
```

Neither detector source file nor the trained checkpoint is modified by this
integration. Uploading a recording does not train the model or run inference;
call the classify endpoint or Python entry point to process it.

## Start with the supplied trained model

```sh
python -m pip install -r requirements-detector.txt
python main.py
```

Use `py -3` on Windows or `python3` on macOS/Linux as appropriate. The optional
packages are PyTorch, NumPy, and Pillow. The browser and Remote ID API remain
usable if AI setup fails. No torchvision installation or training run is needed.

`cnn_model1.pth` is a raw PyTorch state dictionary with **three input channels and
37 output classes**. The loader derives the output count from `classifier.weight`
and loads the weights strictly into `detector2.DroneRF_CNN` on CPU. It uses
`torch.load(..., weights_only=True)` and does not load pickled model objects.
The default model version contains the filename and a SHA-256 content fingerprint.

To select another compatible checkpoint, set `DRONE_DETECTOR_CHECKPOINT` before
starting the server. Relative paths resolve beside `main.py`. An explicitly empty
value disables automatic AI loading. Only use checkpoints you prepared or trust.

## Current metadata status

The supplied checkpoint contains **weights only**. Its ordered 37 class names,
station-class mapping, OOD class means/covariance, and calibrated threshold are not
in the repository. Those settings are intentionally left for later.

The connection still runs the trained CNN and returns `prediction_index` (0–36)
and `score` (the maximum softmax probability). `prediction_label`, `class_names`,
`class_mapping`, `mahalanobis_distance`, `ood_rejected`, and `rejection_threshold`
are null when unavailable; `ood_calibrated` is false. `classification` is `unknown`
with `classification_reason: "ood_unavailable"`, so these results are logged
without creating an accepted drone alert. This means calibration is missing;
it does not claim that a fitted OOD detector rejected the input.

`GET /api/detector/status` reports readiness, 37 outputs, three input channels,
model version, and a notice about the missing metadata. No class names, class
mapping, or rejection threshold are guessed from the weights or database labels.

## Read a recording and feed main

Get a stable entry ID from `GET /api/database`, optionally filtered by
`signal_class` and `session_id`. The bridge reads the content and labels from that
exact row, so repeated filenames remain distinct. A recording's stored
`signal_class` is reference metadata, never a substitute for the prediction.

The default reader accepts one RF spectrogram in either form:

- A spectrogram image such as PNG or JPEG. It converts to RGB, scales pixels to
  `[0, 1]`, then normalizes each channel with mean 0.5 and standard deviation 0.5,
  matching `test.py`. It does not resize the image. These are RF spectrogram
  images, not camera observations.
- A preprocessed numeric `.npy` array in `[3, H, W]` or `[1, 3, H, W]` order.
  Arrays are converted to finite float32 without additional normalization.
  Supply values already preprocessed exactly as during training.

Both dimensions must be at least 8 for the three pooling stages. Single-channel
arrays, channels-last arrays, multiple-sample batches, pickled arrays, and raw IQ
bytes are rejected. A later acquisition format can use
`DetectorService(recording_reader=reader)`; the reader receives stored bytes and
returns a finite real tensor shaped `[1, 3, H, W]`.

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

A future acquisition worker can save a recording and call
`main.process_detection(request, service)` directly. The response contains
`result` (AI evidence) and `event` (the committed event). The browser reads events
from `GET /api/map/points`; trial history retains raw predictions and metadata.

Only `fingerprint_id` is required. Optional context is `trial_id`, `event_key`,
`observation_id`, `label`, `frequency_hz`, `strength_db`, `receiver_latitude`,
`receiver_longitude`, `reference_heading_deg`, and `calibration_id`. Defaults are
trial `local`, event `recording-{id}`, and observation
`detector:{model_version}:{id}`. Retries preserve the original observation and
first-alert time. Supply a new observation ID for an intentional new observation.
Receipt and alert timestamps are UTC processing times, including for replayed
recordings; they are not reconstructed capture times.

## Attach metadata and calibrated OOD state later

`class_names[i]` must be the training label for output index `i`.
`class_mapping[i]` maps that index to `mini4k`, `wifi`, `bluetooth`, `background`,
or `unknown` for the station. Both lists, when supplied, must have one entry per
model output. Several model outputs may map to the same station class. This
keeps the 37 model labels separate from the station's existing alert vocabulary.

Use the actual class order from the training dataset and a validation-calibrated
`detector2.MahalanobisOOD`. The service accepts them through its Python interface:

```python
from DetectorBridge import DetectorService
from main import create_server

service = DetectorService()
service.configure(
    trained_model, calibrated_ood,
    model_version="model1-calibrated-v1",
    class_names=training_class_names,
    class_mapping=station_classes_in_output_order,
)
with create_server(detector_service=service) as server:
    server.serve_forever()
```

The variables above come from the training/calibration workflow; they are not
supplied defaults. OOD statistics must cover every model class. Keep the model
and OOD objects private after configuring the service.

A compatible bundled checkpoint can carry `format_version: 1`,
`model_state_dict`, `model_version`, `class_names`, and `class_mapping`. To include
OOD state, supply all three of `class_means`, `inverse_covariance`, and
`rejection_threshold`. Save the dictionary with `torch.save` and select it with
`DRONE_DETECTOR_CHECKPOINT`. The earlier single-channel model weights are
incompatible with `detector2.py` and fail loading rather than being reshaped.

`detector2.py` separates `fit()` from `calibrate_threshold()`. Fit on training
features and calibrate on separate validation sessions before evaluation. The
bridge never trains, fits, or recalibrates using incoming recordings. Choose a
new model version when changing weights, preprocessing, mappings, or calibration.
Training, validation, and test-session separation remains the training workflow's
responsibility.

With calibration installed, the bridge calls
`detector2.classify_spectrograms`. Rejected inputs have reason `ood_rejected`;
unmapped outputs have reason `class_unmapped`. An accepted mapped Mini 4K result
can alert before a sweep finishes; background and Unknown remain log entries.
Use the candidate's event key for a later sweep through the existing map endpoint.
RF results never create an aircraft position.

## Status and verification

Classification returns 503 for unavailable/failed inference, 404 for a missing
recording ID, and 400 for invalid inputs or unsupported recordings. Failed
requests do not add observations or alerts. Runtime failures appear in detector
status and clear after a successful inference. The server/database health route
remains independent.

```sh
python -m unittest discover -s tests -v
```

The tests include a real load and inference with the repository's trained
`cnn_model1.pth`, a comparison against a direct `detector2` forward pass, RGB
preprocessing, database/HTTP round trips, optional OOD calibration, arbitrary
output counts, and retry behavior. Synthetic fixtures test alert rules; these
checks establish integration behavior, not classification accuracy in the field.
AI-specific tests are explicitly skipped when optional packages are absent.
