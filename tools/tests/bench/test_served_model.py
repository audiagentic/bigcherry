from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from bigcherry.bench.served_model import served_model


class _Models(BaseHTTPRequestHandler):
    listing: dict = {}

    def do_GET(self):
        body = json.dumps(type(self).listing).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class ServedModel(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), _Models)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_first_listed_model_is_the_served_one(self):
        _Models.listing = {"data": [{"id": "tiny"}, {"id": "other"}]}
        self.assertEqual(served_model(self.url), "tiny")

    def test_the_next_server_on_the_same_port_is_asked_again(self):
        _Models.listing = {"data": [{"id": "first"}]}
        self.assertEqual(served_model(self.url), "first")
        _Models.listing = {"data": [{"id": "second"}]}
        self.assertEqual(served_model(self.url), "second")

    def test_a_server_that_lists_no_model_is_an_error(self):
        _Models.listing = {"data": []}
        with self.assertRaises(RuntimeError):
            served_model(self.url)


if __name__ == "__main__":
    unittest.main()


class PinPowerProfile(unittest.TestCase):
    def test_the_profile_is_written_into_the_copy_and_other_keys_survive(self):
        import tempfile
        import yaml
        from pathlib import Path
        from bigcherry.bench.served_run import pin_power_profile
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "arm.yaml"
            source.write_text("models: {a: 1}\nx-bigcherry:\n  schema: 1\n  power: {profile: efficient}\n")
            out = pin_power_profile(source, "stock", Path(tmp) / "run" / "native-config.yaml")
            doc = yaml.safe_load(out.read_text())
            self.assertEqual(doc["x-bigcherry"]["power"]["profile"], "stock")
            self.assertEqual(doc["x-bigcherry"]["schema"], 1)
            self.assertEqual(doc["models"], {"a": 1})
            self.assertIn("efficient", source.read_text())

    def test_a_config_without_the_section_gets_one(self):
        import tempfile
        import yaml
        from pathlib import Path
        from bigcherry.bench.served_run import pin_power_profile
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "arm.yaml"
            source.write_text("models: {a: 1}\n")
            out = pin_power_profile(source, "stock", Path(tmp) / "n.yaml")
            self.assertEqual(yaml.safe_load(out.read_text())["x-bigcherry"], {"power": {"profile": "stock"}})
