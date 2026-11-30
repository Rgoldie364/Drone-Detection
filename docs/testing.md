# Test cases and verification

The [Word test case document](Multifactor%20Drone%20Identification%20Test%20Cases.docx)
and [case catalog](../tests/test_cases.json) cover 40 automated cases and seven
manual browser, hardware and field procedures. Case IDs in the document match
the JSON run report. The catalog also includes DB02 for stored signal review,
bringing the automated total to 41. It identifies each exact unittest method and its
requirements/scenario references. The runner checks this mapping before running.

## Run all automated cases

From the repository root, use Python 3.10 or later. On Windows:

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-detector.txt
.venv\Scripts\python.exe tests/run_tests.py --require-ai
```

On macOS or Linux:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-detector.txt
.venv/bin/python tests/run_tests.py --require-ai
```

The tests use temporary SQLite files, temporary checkpoint fixtures and
short-lived loopback servers on operating-system-assigned ports. They do not
operate radios, train the supplied checkpoint or change the station database.
Keep `cnn_model1.pth` in the repository root. CPU inference is sufficient.

The report is written to `test-results/latest.json` by default. Use
`--report path/to/run.json` to select another location. It records per-case
pass/fail/error/skip outcomes, elapsed times, UTC run times, dependency versions
and SHA-256 hashes of the application, checkpoint and test inputs. The baseline
commit is a reference; use the hashes to identify the actual local code tested.
Manual cases are recorded as `not_run` and require separate evidence.

`--require-ai` exits nonzero for missing AI dependencies, any skipped or failing
automated case, or a mismatch between discovered tests and the catalog. Exit 0
means all 41 automated cases passed. Exit 1 means the test run did not meet the
selected mode. Exit 2 means setup or catalog validation blocked execution.

For a station-only environment, run `python tests/run_tests.py` without
`--require-ai`. Missing optional packages cause explicit AI skips and an
`incomplete` report. This mode can exit 0 when its available checks pass; it does
not establish AI coverage. The standard unittest command is also supported:

```sh
python -m unittest discover -s tests -v
```

Do not run the repository-root `test.py` as the regression suite. It is a
training/evaluation script that expects an external `rfuav_staging` dataset.

## What each group checks

| IDs | Implementation | Coverage |
| --- | --- | --- |
| ST01–ST05 | `tests/test_station.py` | Existing library, map, association, alert and history behavior. |
| BR01–BR14 | `tests/test_detector_bridge.py` | Existing bridge integration, real checkpoint, RGB preprocessing, class mapping, optional AI and retries. |
| AI01–AI08 | `tests/test_detector_math.py` | Tensor shapes, numeric OOD oracles, calibration boundaries, evaluation denominators and feature order. |
| BC01–BC08 | `tests/test_detector_contracts.py` | Array fidelity, invalid configuration/results, frozen inference, reload recovery, version identity and multipart upload through history. |
| API01–API04 | `tests/test_api_contracts.py` | Request validation, atomic rollback, static-file boundary and explicit AI disable setting. |
| DB01–DB02 | `tests/test_persistence_contracts.py` | Persistence across processes, one-time sample installation and operator identification by recording ID. |
| MAN01–MAN07 | Word document and case catalog | Passive reception, SDR/sweep behavior, device faults, browser usability, held-out sessions, clock/latency and controlled field results. |

## Interpreting a passing run

The supplied checkpoint has 37 outputs and no ordered class mapping or calibrated
OOD state. BR12 verifies that its raw predictions are retained as Unknown without
an accepted drone alert. Controlled CNN/OOD fixtures test accepted classes and
rejection. Generated images are RF spectrogram fixtures; camera input is not used.

These checks verify software behavior, not real-world detection accuracy,
receive-only radio operation, motor calibration or flight latency. HTTP/API
tests also do not replace the browser checks in MAN04. No numerical field
performance targets are invented by the test suite.

MAN05 requires session-level split evidence. The current root `test.py` randomly
splits images within each class; it does not enforce disjoint recording sessions.
Provide a session manifest and verified model metadata before claiming held-out
accuracy. The manifest and seven manual procedures are executable checklists,
not completed field results. Record operator, date, version, actual outcome,
evidence location and any defect for each execution.

## Current verification record

The 24 November 2026 strict run passed all 40 automated cases with zero skips.
The seven manual procedures still await execution. The Word plan reports
88.8% statement coverage and 85.1% branch coverage across the five Python
backend modules and explains how to reproduce both measurements.
[24 November run record](test-results/2026-11-24.json)

All 18 recorded input hashes matched the previous run. Compare these records
when reviewing changes to the model, station or test suite.
[17 November run record](test-results/2026-11-17.json)
