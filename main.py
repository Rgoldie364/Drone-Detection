"""Serve the station interface and its SQLite-backed API from one local origin."""

import json
import mimetypes
import os
import sqlite3
from email.parser import BytesParser
from email.policy import default
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

import DisplayControl
import RFDataBase
from DetectorBridge import DetectorService, DetectorUnavailable, RecordingNotFound

HOST = "127.0.0.1"
PORT = 8000
PROJECT_ROOT = Path(__file__).resolve().parent


def process_detection(data, detector_service):
    """Feed one database recording through the AI and the normal event writer."""
    context_fields = {"trial_id", "event_key", "observation_id", "label", "frequency_hz",
                      "strength_db", "receiver_latitude", "receiver_longitude",
                      "reference_heading_deg", "calibration_id"}
    unsupported = data.keys() - context_fields - {"fingerprint_id"}
    if unsupported:
        raise ValueError("Unsupported detection fields: " + ", ".join(sorted(unsupported)))
    if detector_service is None:
        raise DetectorUnavailable("No detector service is attached to the station.")
    result = detector_service.classify_recording(data.get("fingerprint_id"))
    observation = dict(result)
    observation.update({key: data[key] for key in context_fields if key in data})
    observation.setdefault("event_key", f"recording-{result['fingerprint_id']}")
    observation.setdefault("observation_id", f"detector:{result['model_version']}:{result['fingerprint_id']}")
    event = DisplayControl.record_observation(observation)
    return {"result": result, "event": event}


class FrontendHandler(SimpleHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0:
            raise ValueError("Invalid content length.")
        return self.rfile.read(length)

    def _read_json(self):
        data = json.loads(self._body())
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")
        return data

    def _read_upload(self):
        content_type = self.headers.get("Content-Type", "")
        message = BytesParser(policy=default).parsebytes(
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + self._body())
        filename, content = None, None
        fields = {}
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name == "file" and part.get_filename():
                filename = Path(part.get_filename().replace("\\", "/")).name
                content = part.get_payload(decode=True) or b""
            elif name in ("signal_class", "session_id"):
                fields[name] = (part.get_payload(decode=True) or b"").decode("utf-8")
        if not filename:
            raise ValueError("Select a file to upload.")
        return filename, content, fields

    def _static(self):
        path = Path(self.translate_path(self.path)).resolve()
        if path == PROJECT_ROOT or path in {PROJECT_ROOT / name for name in
                                           ("index.html", "Menu.js", "station.css")}:
            return True
        return path.is_file() and path.is_relative_to(PROJECT_ROOT / "vendor" / "leaflet")

    def do_HEAD(self):
        if self._static():
            super().do_HEAD()
        else:
            self.send_error(404)

    def do_GET(self):
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        try:
            if url.path == "/api/health":
                with RFDataBase.database_connection() as db:
                    db.execute("SELECT id FROM fingerprints LIMIT 1").fetchone()
                self._send_json(200, {"status": "ok"})
            elif url.path == "/api/map/points":
                self._send_json(200, DisplayControl.map_snapshot(
                    query.get("trial_id", [None])[0], query.get("history", ["0"])[0] == "1"))
            elif url.path == "/api/detector/status":
                service = getattr(self.server, "detector_service", None)
                self._send_json(200, service.status() if service else
                                {"status": "unavailable", "error": "No detector service is attached to the station."})
            elif url.path == "/api/database":
                entries = RFDataBase.get_entries(query.get("signal_class", [None])[0], query.get("session_id", [None])[0])
                self._send_json(200, {"fingerprints": [e["fingerprint"] for e in entries], "entries": entries})
            elif url.path.startswith("/api/database/files/"):
                filename = Path(unquote(url.path.removeprefix("/api/database/files/"))).name
                entry_id = int(query["id"][0]) if "id" in query else None
                content = RFDataBase.get_file(filename, entry_id)
                if content is None:
                    self._send_json(404, {"error": "Recording file was not found."})
                    return
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(filename)[0] or "application/octet-stream")
                self.send_header("Content-Disposition", "inline; filename*=UTF-8''"+quote(filename, safe=""))
                self.send_header("Content-Security-Policy", "sandbox; default-src 'none'; style-src 'unsafe-inline'")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            elif self._static():
                super().do_GET()
            else:
                self._send_json(404, {"error": "Not found."})
        except ValueError as err:
            self._send_json(400, {"error": str(err)})
        except sqlite3.Error:
            self._send_json(503, {"error": "Local database is unavailable."})

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            if path == "/api/detector/classify":
                self._send_json(201, process_detection(
                    self._read_json(), getattr(self.server, "detector_service", None)))
                return
            if path == "/api/map/points":
                self._send_json(201, DisplayControl.record_observation(self._read_json()))
                return
            if path == "/api/database/identification":
                data = self._read_json()
                if data.keys() != {"id", "proposed_identification"}:
                    raise ValueError("Supply a recording ID and proposed identification.")
                entry = RFDataBase.save_proposed_identification(data["id"], data["proposed_identification"])
                if entry is None:
                    self._send_json(404, {"error": "Recording was not found."})
                else:
                    self._send_json(200, entry)
                return
            if path == "/api/database/upload":
                filename, content, fields = self._read_upload()
                file_upload = True
            elif path == "/api/database":
                fields = self._read_json()
                file_upload = False
            else:
                self._send_json(404, {"error": "Not found."})
                return
            metadata = []
            for key in ("signal_class", "session_id"):
                value = fields.get(key)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{key} must be text.")
                metadata.append((value or "").strip() or None)
            if file_upload:
                entry_id = RFDataBase.add_file(filename, content, *metadata)
                self._send_json(201, {"id": entry_id, "fingerprint": filename, "filename": filename, "size": len(content)})
            else:
                label = fields.get("fingerprint")
                if not isinstance(label, str) or not label.strip():
                    raise ValueError("Fingerprint cannot be empty.")
                entry_id = RFDataBase.add_fingerprint(label.strip(), *metadata)
                self._send_json(201, {"id": entry_id, "fingerprint": label.strip()})
        except DetectorUnavailable as err:
            self._send_json(503, {"error": str(err)})
        except RecordingNotFound as err:
            self._send_json(404, {"error": str(err)})
        except (ValueError, TypeError) as err:
            self._send_json(400, {"error": str(err)})
        except sqlite3.Error:
            self._send_json(503, {"error": "Local database is unavailable."})

    def do_DELETE(self):
        path = urlsplit(self.path).path
        try:
            if path.startswith("/api/map/points/"):
                removed = DisplayControl.remove_point(int(path.removeprefix("/api/map/points/")))
            elif path == "/api/database":
                data = self._read_json()
                label = data.get("fingerprint")
                if not isinstance(label, str) or not label.strip():
                    raise ValueError("Fingerprint cannot be empty.")
                entry_id = int(data["id"]) if "id" in data else None
                removed = RFDataBase.remove_fingerprint(label.strip(), entry_id)
            else:
                self._send_json(404, {"error": "Not found."})
                return
            self._send_json(200 if removed else 404, {"deleted": True} if removed else {"error": "Entry was not found."})
        except (ValueError, TypeError) as err:
            self._send_json(400, {"error": str(err)})
        except sqlite3.Error:
            self._send_json(503, {"error": "Local database is unavailable."})


def create_server(host=HOST, port=PORT, detector_service=None):
    RFDataBase.initialize_database()
    if detector_service is None:
        checkpoint = os.environ.get("DRONE_DETECTOR_CHECKPOINT", "cnn_model1.pth")
        if checkpoint and not Path(checkpoint).is_absolute():
            checkpoint = PROJECT_ROOT / checkpoint
        detector_service = DetectorService.from_checkpoint(checkpoint)
    handler = partial(FrontendHandler, directory=PROJECT_ROOT)
    server = ThreadingHTTPServer((host, port), handler)
    server.detector_service = detector_service
    return server


def main():
    RFDataBase.install_demo_recordings()
    with create_server() as server:
        print(f"Serving the station at http://{HOST}:{PORT}", flush=True)
        print(f"Detector: {server.detector_service.status()}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
