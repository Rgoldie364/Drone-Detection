"""Verify persistence across independent Python process lifetimes."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import RFDataBase
from DetectorBridge import DetectorService
from support import StationCase


class PersistenceContractTests(StationCase):
    def test_demo_library_preserves_reference_and_operator_identification(self):
        filename = "demo-unknown.png"
        existing = RFDataBase.add_file(filename, b"operator upload", "wifi", "personal")
        with ThreadPoolExecutor(max_workers=3) as workers:
            installs = [workers.submit(RFDataBase.install_demo_recordings) for _ in range(3)]
            for install in installs:
                install.result()
        self.serve(DetectorService())
        _, payload, _ = self.request("/api/database")
        original, known, unknown = payload["entries"]
        self.assertEqual((original["id"], original["signal_class"]), (existing, "wifi"))
        self.assertEqual((known["filename"], known["signal_class"]), ("demo-identified.png", "mini4k"))
        self.assertEqual((unknown["filename"], unknown["signal_class"]), (filename, "unknown"))
        self.assertIsNone(unknown["proposed_identification"])
        sample_dir = Path(__file__).resolve().parents[1] / "scenarios" / "recordings"
        for entry in (known, unknown):
            path = entry["filename"]
            status, content, _ = self.request(f"/api/database/files/{path}?id={entry['id']}")
            self.assertEqual(status, 200)
            self.assertEqual(content, (sample_dir / path).read_bytes())
            self.assertTrue(content.startswith(b"\x89PNG\r\n\x1a\n"))

        def save(entry_id, value):
            return self.request("/api/database/identification", method="POST",
                                body={"id": entry_id, "proposed_identification": value})[0]

        self.assertEqual(save(unknown["id"], "  My hypothesis  "), 200)
        RFDataBase.install_demo_recordings()
        _, listing, _ = self.request("/api/database?session_id=demo-unknown")
        reviewed, = listing["entries"]
        self.assertEqual((reviewed["signal_class"], reviewed["proposed_identification"]), ("unknown", "My hypothesis"))
        self.assertIsNone(RFDataBase.get_entries(session_id="personal")[0]["proposed_identification"])
        self.assertEqual(save(unknown["id"], "x" * 121), 400)
        self.assertEqual(save(unknown["id"], ""), 200)
        self.assertIsNone(RFDataBase.get_entries(session_id="demo-unknown")[0]["proposed_identification"])
        self.assertTrue(RFDataBase.remove_fingerprint(filename, unknown["id"]))
        RFDataBase.install_demo_recordings()
        self.assertEqual(save(unknown["id"], "guess"), 404)
        self.assertEqual([row["id"] for row in RFDataBase.get_entries()], [existing, known["id"]])
        self.assertEqual(self.counts(), (0, 0, 0))

    def test_completed_evidence_and_recordings_survive_process_restart(self):
        script = r'''
import json, os, sys
from pathlib import Path
import RFDataBase as db
import DisplayControl as display
db.DATABASE_PATH = Path(sys.argv[1])
os.environ['DRONE_ASSOCIATION_WINDOW_SECONDS'] = '5'
if sys.argv[2] == 'write':
    db.add_file('capture.npy', b'original-recording', 'mini4k', 'session-1')
    display.record_observation(dict(source='rf', label='RF', trial_id='restart', event_key='candidate',
        observation_id='rf-1', classification='mini4k', model_version='fixture-v1', score=0.9,
        receiver_latitude=0, receiver_longitude=0, bearing_deg=0, uncertainty_deg=5))
    display.record_observation(dict(source='remote_id', label='RID', trial_id='restart', event_key='aircraft',
        observation_id='rid-1', aircraft_id='A', latitude=1, longitude=0, broadcast_at='2026-11-17T00:00:00Z'))
print(json.dumps({'history': display.map_snapshot('restart', True),
                  'entries': db.get_entries(), 'bytes': db.get_file('capture.npy').hex()}))
'''
        def run(mode):
            completed = subprocess.run([sys.executable, "-B", "-c", script,
                                        str(self.directory / "restart.sqlite3"), mode],
                                       cwd=Path(__file__).resolve().parents[1], capture_output=True,
                                       text=True, timeout=30, check=True)
            return json.loads(completed.stdout)
        before, after = run("write"), run("read")
        self.assertIsNotNone(before["history"]["points"][0]["linked_observation_id"])
        for point in before["history"]["points"]:
            self.assertEqual(point["status"], "current")
        for point in after["history"]["points"]:
            self.assertEqual(point["status"], "stale")
            point["status"] = "current"
        self.assertEqual(after, before)
