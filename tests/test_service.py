"""HTTP contract checks that run on a CPU."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event
import unittest

from fastapi.testclient import TestClient
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve_prefill import create_app


class ServiceTest(unittest.TestCase):
    headers = {"X-API-Key": "test-key"}
    shape = {"backend": "naive", "batch": 1, "tokens": 17, "width": 32}

    def test_service_routes(self):
        with TestClient(create_app("cpu", api_key="test-key")) as client:
            self.assertEqual(client.get("/healthz").json()["device"], "cpu")
            self.assertEqual(client.get("/docs").status_code, 200)
            self.assertEqual(client.post("/v1/demo", params=self.shape).status_code, 401)
            response = client.post("/v1/demo", params=self.shape, headers=self.headers)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["input_tokens"], 17)
            self.assertIsNone(response.json()["gpu_ms"])
            self.assertGreater(response.json()["server_ms"], 0)
            assert response.json()["queue_ms"] <= response.json()["server_ms"]

            unavailable = client.post("/v1/demo", params={**self.shape, "backend": "strict"},
                                      headers=self.headers)
            self.assertEqual(unavailable.status_code, 400)
            invalid = client.post("/v1/demo", params={**self.shape, "width": 16}, headers=self.headers)
            self.assertEqual(invalid.status_code, 422)

            binary_headers = {**self.headers, "Content-Type": "application/octet-stream"}
            payload = np.zeros((1, 17, 32), dtype="<f2")
            raw = client.post("/v1/prefill", params=self.shape,
                              content=payload.tobytes(), headers=binary_headers)
            self.assertEqual(raw.status_code, 200, raw.text)
            self.assertEqual(raw.headers["X-Output-Shape"], "1,17,32")
            self.assertEqual(raw.content, payload.tobytes())
            truncated = client.post("/v1/prefill", params=self.shape, content=b"ab", headers=binary_headers)
            self.assertEqual(truncated.status_code, 422)
            payload[0, 0, 0] = np.nan
            nonfinite = client.post("/v1/prefill", params=self.shape, content=payload.tobytes(),
                                    headers=binary_headers)
            self.assertEqual(nonfinite.status_code, 422)
            stats = client.get("/v1/stats", headers=self.headers).json()
            self.assertEqual(stats["pending"], 0)
            self.assertEqual(stats["backends"]["naive"]["requests"], 2)
            self.assertEqual(stats["backends"]["naive"]["input_tokens"], 34)

    def test_queue_limit(self):
        service = create_app("cpu", max_pending=1)
        entered = Event()
        release = Event()
        with TestClient(service) as client, ThreadPoolExecutor() as pool:
            infer = service.state.engine.infer

            def hold(*args):
                entered.set()
                if not release.wait(timeout=5):
                    raise RuntimeError("The test did not release the held request.")
                return infer(*args)

            service.state.engine.infer = hold
            first = pool.submit(client.post, "/v1/demo", params=self.shape)
            try:
                self.assertTrue(entered.wait(timeout=5))
                second = client.post("/v1/demo", params=self.shape)
                self.assertEqual(second.status_code, 503)
                self.assertEqual(second.headers["Retry-After"], "1")
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5).status_code, 200)
            self.assertEqual(client.get("/v1/stats").json()["pending"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
