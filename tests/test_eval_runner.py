from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import eval_runner


class TestEvalRunner(unittest.TestCase):
    def test_rejects_non_http_scheme(self) -> None:
        with self.assertRaises(ValueError):
            eval_runner.call_chat("file:///etc/passwd", "hello")

    def test_completion_tokens_zero_preserved(self) -> None:
        class ZeroHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                body = json.dumps({
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"completion_tokens": 0},
                    "timings": {"predicted_per_second": 0.0},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), ZeroHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            res = eval_runner.call_chat(f"http://127.0.0.1:{port}", "hi")
            self.assertEqual(res["completion_tokens"], 0)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=5)

    def test_invalid_effort_rejected_and_partial_results_preserved(self) -> None:
        with mock.patch("sys.argv", ["eval_runner.py", "--endpoint", "http://127.0.0.1:1", "--label", "t", "--effort", "bogus"]):
            with self.assertRaises(SystemExit) as cm:
                eval_runner.main()
            self.assertNotEqual(cm.exception.code, 0)

        with tempfile.TemporaryDirectory() as td:
            suite_file = Path(td) / "suite.json"
            out_file = Path(td) / "out.json"
            suite_file.write_text(
                json.dumps([
                    {"id": "c1", "category": "a", "prompt": "p1", "must_contain": ["ok"]},
                    {"id": "c2", "category": "a", "prompt": "p2", "must_contain": ["ok"]},
                ]),
                encoding="utf-8",
            )
            calls = {"n": 0}

            def fake_call(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise TimeoutError("simulated timeout")
                return {
                    "content": "ok",
                    "reasoning": "",
                    "elapsed_s": 0.1,
                    "completion_tokens": 1,
                    "decode_tps": 10.0,
                    "prefill_tps": 5.0,
                    "glacier_loop_meta": None,
                }

            with mock.patch.object(eval_runner, "SUITE_PATH", suite_file), \
                 mock.patch.object(eval_runner, "call_chat", side_effect=fake_call), \
                 mock.patch("sys.argv", ["eval_runner.py", "--endpoint", "http://127.0.0.1:8085", "--label", "partial", "--out", str(out_file)]):
                eval_runner.main()

            saved = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["passed"], 1)
            self.assertEqual(saved["total"], 2)
            self.assertIn("TimeoutError", saved["cases"][1]["reasons"][0])


if __name__ == "__main__":
    unittest.main()
