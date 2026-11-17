"""Isolated fixtures for contract tests. No field accuracy claims or live radios."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import DisplayControl
import RFDataBase
from DetectorBridge import DetectorService
from main import create_server

HAS_AI = all(importlib.util.find_spec(name) for name in ("torch", "numpy", "PIL"))


class StationCase(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        for setting in (patch.object(RFDataBase, "DATABASE_PATH", self.directory / "test.sqlite3"),
                        patch.object(RFDataBase, "_initialized_path", None),
                        patch.object(DisplayControl, "STARTED_AT", 0),
                        patch.dict("os.environ", DRONE_ASSOCIATION_WINDOW_SECONDS="")):
            setting.start()
            self.addCleanup(setting.stop)
        # An unset window keeps sources independent unless a test opts in.
        import os
        os.environ.pop("DRONE_ASSOCIATION_WINDOW_SECONDS", None)
        RFDataBase.initialize_database()

    def serve(self, service):
        server = create_server(port=0, detector_service=service)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def stop():
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()
        self.addCleanup(stop)
        self.origin = f"http://127.0.0.1:{server.server_port}"
        self.opener = build_opener(ProxyHandler({}))
        return server

    def request(self, route, *, method="GET", body=None, raw=None, content_type="application/json"):
        data = json.dumps(body).encode() if body is not None else raw
        req = Request(self.origin + route, data=data, method=method,
                      headers={"Content-Type": content_type})
        try:
            response = self.opener.open(req, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            content = response.read()
            payload = json.loads(content) if content and "application/json" in response.headers.get("Content-Type", "") else content
            return response.status, payload, response.headers

    def counts(self):
        with RFDataBase.database_connection() as db:
            return tuple(db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                         for table in ("station_events", "station_observations", "station_links"))


class AIEnvironment:
    @classmethod
    def setUpClass(cls):
        import numpy
        import torch
        import detector2
        cls.np, cls.torch, cls.ai = numpy, torch, detector2
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def configured(self, version="contract-v1"):
        model = self.ai.DroneRF_CNN(2)
        with self.torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.classifier.bias[0] = 5
        ood = self.ai.MahalanobisOOD()
        ood.class_means = {0: self.torch.zeros(64), 1: self.torch.zeros(64)}
        ood.inverse_covariance = self.torch.eye(64)
        ood.threshold = 1.0
        service = DetectorService()
        service.configure(model, ood, model_version=version,
                          class_mapping=["mini4k", "background"], class_names=["drone-fixture", "noise-fixture"])
        return service, model, ood

    def npy(self, array=None):
        buffer = io.BytesIO()
        self.np.save(buffer, self.np.zeros((3, 8, 8), dtype="float32") if array is None else array)
        return buffer.getvalue()

    def recording(self, **metadata):
        return RFDataBase.add_file("fixture.npy", self.npy(), **metadata)
