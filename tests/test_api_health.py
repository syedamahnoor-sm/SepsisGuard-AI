"""Backend smoke test. Skipped automatically until the `api` extra is installed."""

import importlib.util
import unittest

HAS_API_DEPS = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx"))


@unittest.skipUnless(HAS_API_DEPS, "fastapi/httpx not installed (uv sync --extra api)")
class TestHealth(unittest.TestCase):
    def test_health_endpoint(self):
        from fastapi.testclient import TestClient
        from sepsisguard_api.main import app

        resp = TestClient(app).get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("not a clinically validated", body["disclaimer"])


if __name__ == "__main__":
    unittest.main()
