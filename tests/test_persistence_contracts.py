"""Verify persistence across independent Python process lifetimes."""

import json
import subprocess
import sys
from pathlib import Path

from support import StationCase


class PersistenceContractTests(StationCase):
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
