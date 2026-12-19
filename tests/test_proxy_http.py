from __future__ import annotations

import http.client
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research_loop_proxy as proxy


class TestProxyHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.ctx = proxy.ResearchProxyServer(
            upstream_url="http://127.0.0.1:9",
            oracle_url="",
            max_context_tokens=4096,
            enable_research=False,
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), proxy.make_handler(self.ctx))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def _post_raw(self, body: bytes, headers: dict[str, str] | None = None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            hdrs = {"Content-Type": "application/json"}
            if headers is not None:
                hdrs.update(headers)
            conn.request("POST", "/v1/chat/completions", body=body, headers=hdrs)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            conn.close()

    def test_negative_content_length_returns_400(self) -> None:
        sock_conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            sock_conn.putrequest("POST", "/v1/chat/completions")
            sock_conn.putheader("Content-Length", "-1")
            sock_conn.endheaders()
            resp = sock_conn.getresponse()
            self.assertEqual(resp.status, 400)
            resp.read()
        finally:
            sock_conn.close()

    def test_missing_content_length_returns_400(self) -> None:
        sock_conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            sock_conn.putrequest("POST", "/v1/chat/completions")
            sock_conn.endheaders()
            resp = sock_conn.getresponse()
            self.assertEqual(resp.status, 400)
            resp.read()
        finally:
            sock_conn.close()

    def test_oversized_content_length_returns_413(self) -> None:
        sock_conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            sock_conn.putrequest("POST", "/v1/chat/completions")
            sock_conn.putheader("Content-Length", str(5 * 1024 * 1024))
            sock_conn.endheaders()
            resp = sock_conn.getresponse()
            self.assertEqual(resp.status, 413)
            resp.read()
        finally:
            sock_conn.close()

    def test_invalid_and_non_dict_json_return_400(self) -> None:
        code, _ = self._post_raw(b"{not-json")
        self.assertEqual(code, 400)
        code2, _ = self._post_raw(b"[1, 2, 3]")
        self.assertEqual(code2, 400)

    def test_max_tokens_validation_and_non_mutation(self) -> None:
        req = {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": "abc",
            "glacier_research_inject": "false",
            "glacier_use_oracle": "false",
        }
        orig_keys = set(req.keys())
        code, _ = self.ctx.handle_chat_completion(req)
        self.assertEqual(code, 400)
        self.assertEqual(set(req.keys()), orig_keys)

        req_none = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": None}
        with mock.patch("urllib.request.urlopen") as m_open:
            fake_resp = mock.MagicMock()
            fake_resp.read.return_value = json.dumps({"choices": []}).encode("utf-8")
            m_open.return_value.__enter__.return_value = fake_resp
            code_ok, _ = self.ctx.handle_chat_completion(req_none)
            self.assertEqual(code_ok, 200)

    def test_coerce_bool_false_string(self) -> None:
        self.assertFalse(proxy.ResearchProxyServer._coerce_bool("false", default=True))
        self.assertFalse(proxy.ResearchProxyServer._coerce_bool("0", default=True))
        self.assertTrue(proxy.ResearchProxyServer._coerce_bool("true", default=False))

    def test_concurrent_stats_lock(self) -> None:
        fake_payload = json.dumps({"choices": []}).encode("utf-8")

        def worker() -> None:
            for _ in range(10):
                fake_resp = mock.MagicMock()
                fake_resp.read.return_value = fake_payload
                with mock.patch("urllib.request.urlopen") as m_open:
                    m_open.return_value.__enter__.return_value = fake_resp
                    self.ctx.handle_chat_completion({"messages": [{"role": "user", "content": "ok"}]})

        threads = [threading.Thread(target=worker) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertEqual(self.ctx.get_stats()["requests"], 200)

    def test_query_glacier_oracle_rejects_non_http(self) -> None:
        with mock.patch("urllib.request.urlopen") as m_open:
            res = proxy.query_glacier_oracle("file:///etc/passwd", "test")
            self.assertIsNone(res)
            m_open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
