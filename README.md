# RT Drone Detection

A local, camera-free field station for reviewing radio observations and storing RF fingerprints. The Python server serves the browser interface and stores recordings and map evidence in SQLite. The current app accepts observations through its API. Live Wi-Fi reception, HackRF acquisition, and motor control are integration work described in the architecture.

## Run the station

Use Python 3.10 or later and a modern browser. The station uses the Python standard library. No package installation or frontend build is required.

1. Clone the repository, or download it and open a terminal in the folder containing **main.py**.

   ~~~sh
   git clone https://github.com/Rgoldie364/Drone-Detection.git
   cd Drone-Detection
   ~~~

2. Start the server. On Windows, run:

   ~~~powershell
   py -3 main.py
   ~~~

   On macOS or Linux, run:

   ~~~sh
   python3 main.py
   ~~~

3. Open [the local station](http://127.0.0.1:8000/). Leave the terminal running while you use the app. Press **Ctrl+C** in that terminal to stop it.

The **Server connected** indicator checks the local server and database. Browser location permission is optional. Leaflet is bundled with the app, and geographic base tiles come from OpenStreetMap. The observation list, point and sector overlays, and fingerprint library still work when tiles are unavailable.

## Try identifying a stored signal

Start the regular station with `python main.py` and open **Settings → Display database**. Two synthetic recordings from the RF scenarios are included in the persistent fingerprint library. You can inspect them with the standard-library station, even before installing the AI packages.

1. Open **demo-identified.png** to see the reference capture that the demo detector classified as **Mini 4K link**.
2. Open **demo-unknown.png** to compare its spectrogram with the identified reference side by side. Time advances from left to right, frequency increases upward, and brighter pixels indicate stronger energy.
3. Enter your best guess in **Proposed identification** and choose **Save identification**. Your proposal appears in the library and survives a restart. The original **Unknown** result remains available for comparison. You can revise the proposal or clear the field and save again.

## Replay the two RF scenarios

Run these commands from the folder containing `main.py`. The replay starts its own station on a free local port. It simulates the omnidirectional SDR, Wi-Fi Remote ID receiver, directional SDR and antenna stepper. Each RF capture starts as signed 8-bit I/Q samples. The replay converts them to a spectrogram, uploads it to the fingerprint library, then asks the station to classify the stored recording by ID.

**Windows PowerShell**

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-detector.txt
.\.venv\Scripts\python.exe -m scenarios both
~~~

**macOS or Linux**

~~~sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-detector.txt
.venv/bin/python -m scenarios both
~~~

Open the URL printed by the replay, choose **Display**, then press **Enter** in the terminal to start. Use `identified` or `unknown` in place of `both` to run just one capture.

| Scenario | What to look for on Display |
| --- | --- |
| `identified` (Demo A) | The hopping tone produces **Mini 4K link** and a first RF alert. A separate simulated Remote ID report supplies the **DEMO-A** aircraft point. The completed sweep adds a **0° ±15°** RF sector and links it to that report. |
| `unknown` (Demo B) | The receiver picks up a broadband burst. The detector records **Unknown** and the sweep adds a **120° ±15°** sector. The RF event has no first alert, aircraft point or matched report. |

In **Settings → Display database**, choose **View file** to see either spectrogram and its replay classification. The terminal also prints a trial-history URL with the capture, detector decision and sweep in receipt order. **Ctrl+C** closes the demo and removes its temporary SQLite database. Use the regular station above to keep an identification between runs.

For an unattended check, add `--check` to the replay command, for example `.venv/bin/python -m scenarios both --check` on macOS or Linux. It checks the stored recording, detector decision, alert timing, map sector and report link, prints a `PASS` line for each successful trial and exits nonzero on a mismatch.

The demo uses the feature extractor from `cnn_model1.pth`. A two-class output layer and an out-of-distribution threshold are prepared in memory from separate synthetic reference and calibration captures. Only the demo maps the hopping-tone class to `mini4k` to exercise the station's alert. Field identification requires the original model's class mapping and calibration.

## Use the existing screens

- **Display** shows a point for a valid reported aircraft position and a sector for a measured RF bearing. Its vertex is the recorded receiver position. The drawn length does not represent range. Missing positions, unknown classes and receiver faults have text labels.
- **Settings** opens the fingerprint library. Add a file with an optional signal class and recording-session ID, preview a stored file, or remove a selected entry. Files with the same name retain distinct IDs.

The server upgrades **rf_database.sqlite3** beside **main.py** on startup. Existing fingerprints, file contents and IDs survive the upgrade. Removing an observation from the map dismisses it from the active display. Its trial evidence stays in SQLite.

## Submit map evidence

Use the existing **POST /api/map/points** route. A producer labels an observation as Remote ID after decoding a valid aircraft report. The example below supplies synthetic observations in a second PowerShell terminal while the station is running.

~~~powershell
$feed = 'http://127.0.0.1:8000/api/map/points'
$report = @{
    source = 'remote_id'; trial_id = 'example'; event_key = 'aircraft-a'
    observation_id = 'report-01'; label = 'Aircraft A'; aircraft_id = 'A'
    latitude = 35.001; longitude = -92.0
}
$rf = @{
    source = 'rf'; trial_id = 'example'; event_key = 'candidate-a'
    observation_id = 'scan-01'; label = 'Mini 4K link'; classification = 'mini4k'
    receiver_latitude = 35.0; receiver_longitude = -92.0
    reference_heading_deg = 0; bearing_deg = 359; uncertainty_deg = 6
}
Invoke-RestMethod $feed -Method Post -ContentType 'application/json' -Body ($report | ConvertTo-Json)
Invoke-RestMethod $feed -Method Post -ContentType 'application/json' -Body ($rf | ConvertTo-Json)
~~~

Reuse the event key for later observations of the same source event. Give each new observation its own ID and reuse that ID when retrying it. The station records UTC receipt time and preserves the first qualifying alert. RF classes are **mini4k**, **wifi**, **bluetooth**, **background**, and **unknown**. A valid Remote ID report or accepted Mini 4K class can alert before a sweep completes. An RF record never supplies an aircraft coordinate.

Bearings are clockwise from antenna zero. **reference_heading_deg** specifies that zero’s heading clockwise from true north and defaults to 0. Provide the receiver coordinates, bearing, and measured uncertainty to draw a sector. A legacy request containing just a label and coordinates remains a manual reference point.

For a controlled trial, set **DRONE_ASSOCIATION_WINDOW_SECONDS** to the chosen window before starting the server. With it unset, the sources stay independent. When enabled, the station links a bearing only if exactly one reported aircraft fits its sector and time window in the same explicit trial. The link identifies the original report. It does not determine the emitter’s identity.

## Read the records

| Request | Result |
| --- | --- |
| GET /api/map/points | Active map events and their source labels, timestamps and links. |
| GET /api/map/points?trial_id=example&history=1 | All events and timestamped observations for that trial, including dismissed and expired entries. |
| GET /api/database | Fingerprint names and structured file metadata. Optional **signal_class** and **session_id** query parameters filter the library. |
| POST /api/database/upload | Upload multipart **file** with optional **signal_class** and **session_id**. |
| POST /api/database/identification | Save an operator's **proposed_identification** for a recording **id**. An empty string clears the proposal. |
| GET /api/database/files/{filename}?id={id} | Read the exact uploaded entry, including when filenames repeat. |

For the documented test cases and JSON results, see the [testing guide](docs/testing.md). Run **python tests/run_tests.py --require-ai** after installing **requirements-detector.txt**. The strict run requires all 41 automated cases to pass without skips. The seven browser, hardware and field procedures require separate execution. The standard command **python -m unittest discover -s tests -v** remains available.

## Connect the RF detector

The optional `DetectorBridge.py` connects stored RF spectrograms to the unchanged
`detector2.py` AI and feeds results through `main.py` into the existing map and
trial log. Install `requirements-detector.txt`; the station loads the trained
**cnn_model1.pth** by default. **GET /api/detector/status** reports readiness;
**POST /api/detector/classify** processes a **fingerprint_id** from the library.

The model takes three-channel inputs and has 37 outputs. The reader accepts RGB
spectrogram images using the preprocessing in `test.py`, or preprocessed
three-channel `.npy` arrays. Class names/mapping and OOD calibration remain unset:
raw predicted indices and confidence are logged, while station classification
stays Unknown without an accepted drone alert. The station still runs if AI
setup fails. See the [detector connection guide](docs/detector-integration.md)
for configuration, request examples, and testing.

## Project documents

- [Functional and nonfunctional requirements](docs/Multifactor%20Drone%20Identification%20Requirements.docx)
- [4+1 architecture model](docs/Multifactor%20Drone%20Identification%20Architecture.docx)
- [Test cases and verification plan](docs/Multifactor%20Drone%20Identification%20Test%20Cases.docx)
- [Testing guide and case catalog](docs/testing.md)
- [Bundled Leaflet license](vendor/leaflet/LICENSE)
