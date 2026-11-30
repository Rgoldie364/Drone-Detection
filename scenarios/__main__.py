"""Replay synthetic hardware captures through the station and check the stored evidence."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from uuid import uuid4

import RFDataBase
from main import PROJECT_ROOT, create_server


@dataclass(frozen=True)
class Scene:
    receiver_label: str
    waveform: str
    seed: int
    peak_step: int
    remote_report: dict | None


SCENES = {
    "identified": Scene("Demo A", "hopping", 1000, 0, {
        "aircraft_id": "DEMO-A", "latitude": 35.001, "longitude": -92.0,
    }),
    "unknown": Scene("Demo B", "wideband", 2000, 4, None),
}


class StationClient:
    def __init__(self, port):
        self.port = port
        self.origin = f"http://127.0.0.1:{port}"

    def request(self, path, body=None, content_type="application/json"):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=30)
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        try:
            connection.request("GET" if body is None else "POST", path, body,
                               {"Content-Type": content_type} if body is not None else {})
            response = connection.getresponse()
            data = response.read()
            if response.status >= 400:
                raise RuntimeError(f"{path} returned HTTP {response.status}: {data.decode(errors='replace')}")
            if response.headers.get_content_type() == "application/json":
                return json.loads(data)
            return data
        finally:
            connection.close()

    def upload(self, filename, png, session):
        boundary = uuid4().hex
        prefix = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"session_id\"\r\n\r\n"
                  f"{session}\r\n--{boundary}\r\nContent-Disposition: form-data; "
                  f"name=\"file\"; filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n")
        body = prefix.encode() + png + f"\r\n--{boundary}--\r\n".encode()
        return self.request("/api/database/upload", body, f"multipart/form-data; boundary={boundary}")["id"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(station, name, trial, filename, entry_id, png):
    """Read the same map, trial history and recording that an operator can inspect."""
    path = f"/api/map/points?trial_id={trial}"
    points = station.request(path)["points"]
    history = station.request(path + "&history=1")
    require(points == history["points"], f"{trial}: active map and trial history disagree")
    rf_points = [p for p in points if p["source"] == "rf"]
    require(len(rf_points) == 1, f"{trial}: expected one RF event, found {len(rf_points)}")
    rf = rf_points[0]
    reports = [p for p in points if p["source"] == "remote_id"]
    observations = [o for o in history["observations"] if o["event_id"] == rf["id"]]
    require([o["observation_id"] for o in observations] == ["capture", "classify", "sweep"],
            f"{trial}: expected a capture, classification and sweep on one RF event")
    decision = observations[1]["evidence"]
    identified = name == "identified"
    expected = ("mini4k", "accepted") if identified else ("unknown", "ood_rejected")
    require((decision["classification"], decision["classification_reason"]) == expected
            and rf["classification"] == decision["classification"],
            f"{trial}: unexpected detector decision {decision['classification_reason']} / {rf['classification']}")
    within_threshold = decision["mahalanobis_distance"] <= decision["rejection_threshold"]
    require(decision["ood_calibrated"] and decision["ood_rejected"] == (not identified)
            and within_threshold == identified, f"{trial}: inconsistent out-of-distribution decision")
    expected_alert = observations[1]["received_at"] if identified else None
    require(rf["first_alert_at"] == expected_alert and decision.get("bearing_deg") is None,
            f"{trial}: unexpected first alert or sweep ordering")
    require(rf["latitude"] is None and rf["longitude"] is None
            and rf["bearing_deg"] == (0 if identified else 120) and rf["uncertainty_deg"] == 15,
            f"{trial}: incorrect RF map geometry")
    if identified:
        require(len(reports) == 1 and reports[0]["aircraft_id"] == "DEMO-A"
                and rf["linked_event_id"] == reports[0]["id"]
                and rf["linked_observation_id"] == reports[0]["latest_observation_id"],
                f"{trial}: missing association to the simulated Remote ID report")
    else:
        require(not reports and rf["linked_event_id"] is None, f"{trial}: unexpected aircraft report or link")

    entries = station.request(f"/api/database?session_id={trial}")["entries"]
    require([e["id"] for e in entries] == [entry_id] and decision["fingerprint_id"] == entry_id
            and entries[0]["signal_class"] == decision["classification"]
            and station.request(f"/api/database/files/{filename}?id={entry_id}") == png,
            f"{trial}: stored spectrogram differs from the capture used for inference")
    alert = f"first RF alert {rf['first_alert_at']}" if rf["first_alert_at"] else "no RF alert"
    print(f"PASS {trial} | {rf['classification']} ({decision['classification_reason']}) | "
          f"{alert} | bearing {rf['bearing_deg']:g} +/- {rf['uncertainty_deg']:g} degrees", flush=True)
    print(f"View trial history at {station.origin}{path}&history=1", flush=True)


def replay(station, name, delay):
    from .receiver import CENTER_HZ, RECEIVER, capture, recording, sweep

    scene = SCENES[name]
    trial = f"demo-{name}"
    candidate = {"trial_id": trial, "event_key": "candidate", "label": f"{scene.receiver_label} RF"}
    iq = capture(scene.waveform, scene.seed)
    png, strength = recording(iq)
    filename = f"{trial}.png"
    entry_id = station.upload(filename, png, trial)
    station.request("/api/map/points", {**candidate, **RECEIVER, "source": "rf",
                    "observation_id": "capture", "frequency_hz": CENTER_HZ, "strength_db": strength,
                    "fingerprint_id": entry_id})
    print(f"{scene.receiver_label} omni SDR captured {len(iq)} I/Q samples at {CENTER_HZ / 1e6:g} MHz, "
          f"{strength:g} dBFS. Stored fingerprint {entry_id}.", flush=True)
    time.sleep(delay)

    result = station.request("/api/detector/classify", {**candidate, "observation_id": "classify",
                             "fingerprint_id": entry_id})["result"]
    RFDataBase.set_recording_class(entry_id, result["classification"])
    print(f"RF detector returned {result['classification']} ({result['classification_reason']}). "
          f"OOD distance {result['mahalanobis_distance']:.2f}, threshold {result['rejection_threshold']:.2f}.",
          flush=True)
    time.sleep(delay)

    if scene.remote_report:
        station.request("/api/map/points", {**scene.remote_report, "source": "remote_id", "trial_id": trial,
                        "event_key": "broadcast", "observation_id": "report", "label": "Demo A Remote ID",
                        "broadcast_at": datetime.now(timezone.utc).isoformat()})
        print("Wi-Fi receiver decoded simulated report DEMO-A.", flush=True)
    else:
        print("Wi-Fi receiver heard no decodable report in this capture.", flush=True)
    time.sleep(delay)

    bearing = sweep(scene.peak_step, strength, scene.seed + 1)
    station.request("/api/map/points", {**candidate, "source": "rf", "observation_id": "sweep", **bearing})
    print("Directional SDR completed two simulated 12-stop antenna sweeps.", flush=True)
    verify(station, name, trial, filename, entry_id, png)


def main():
    parser = argparse.ArgumentParser(prog="python -m scenarios", description=__doc__)
    parser.add_argument("scenario", choices=["both", *SCENES], nargs="?", default="both")
    parser.add_argument("--check", action="store_true", help="Verify the replay and exit without pauses.")
    args = parser.parse_args()
    try:
        import torch
        from .receiver import demo_detector
    except (ImportError, OSError) as error:
        parser.exit(1, f"Install the demo dependencies with python -m pip install -r requirements-detector.txt\n{error}\n")

    # The CLI owns its station, including the process-level database path and association window.
    torch.set_num_threads(1)
    service = demo_detector(PROJECT_ROOT / "cnn_model1.pth")
    os.environ["DRONE_ASSOCIATION_WINDOW_SECONDS"] = "60"
    with TemporaryDirectory(prefix="drone-rf-demo-") as directory:
        RFDataBase.DATABASE_PATH = Path(directory) / "demo.sqlite3"
        with create_server(port=0, detector_service=service) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                station = StationClient(server.server_port)
                print(f"Demo station at {station.origin}/", flush=True)
                if not args.check and sys.stdin.isatty():
                    input("Open Display in the demo station, then press Enter here to start. ")
                for name in (SCENES if args.scenario == "both" else [args.scenario]):
                    replay(station, name, 0 if args.check else 2.5)
                if not args.check:
                    print("The replay is ready to inspect. Press Ctrl+C here to close the demo.", flush=True)
                    while worker.is_alive():
                        worker.join(timeout=1)
            finally:
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"RF replay failed: {error}")
