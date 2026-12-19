from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import inner_loop_steering as steer


class TestInnerLoopSteering(unittest.TestCase):
    def test_centered_svd_matches_centered_direction(self) -> None:
        # Large constant mean shift with orthogonal variance along e2;
        # uncentered SVD aligns with mean_diff (e1), while centered SVD recovers e2.
        pos = [
            np.array([10.0, 5.0, 0.0], dtype=np.float32),
            np.array([10.0, -5.0, 0.0], dtype=np.float32),
            np.array([10.0, 4.0, 0.0], dtype=np.float32),
            np.array([10.0, -4.0, 0.0], dtype=np.float32),
        ]
        neg = [np.zeros(3, dtype=np.float32) for _ in range(4)]
        direction, _ = steer.compute_contrastive_direction(pos, neg)
        # Centered variance is purely along axis 1 (y)
        self.assertGreater(abs(float(direction[1])), 0.99)

    def test_empty_and_mismatched_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            steer.compute_contrastive_direction([], [])
        with self.assertRaises(ValueError):
            steer.compute_contrastive_direction([np.ones(4, dtype=np.float32)], [])

    def test_fetch_embedding_rejects_empty_and_non_http(self) -> None:
        with self.assertRaises(ValueError):
            steer.fetch_embedding("file:///etc/passwd", "hello")

        fake_resp = mock.MagicMock()
        fake_resp.read.return_value = json.dumps({"embedding": []}).encode("utf-8")
        with mock.patch("urllib.request.urlopen") as m_open:
            m_open.return_value.__enter__.return_value = fake_resp
            with self.assertRaises(ValueError):
                steer.fetch_embedding("http://127.0.0.1:8085", "hello")

    def test_write_control_vector_gguf_validation_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "cvec.gguf"
            with self.assertRaises(ValueError):
                steer.write_control_vector_gguf(out, "inkling2_loop", {})
            with self.assertRaises(ValueError):
                steer.write_control_vector_gguf(out, "inkling2_loop", {1: np.array([1.0, float("nan")], dtype=np.float32)})
            with self.assertRaises(ValueError):
                steer.write_control_vector_gguf(out, "inkling2_loop", {
                    1: np.array([1.0, 2.0], dtype=np.float32),
                    2: np.array([1.0, 2.0, 3.0], dtype=np.float32),
                })

            steer.write_control_vector_gguf(out, "inkling2_loop", {
                1: np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
                2: np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32),
            })
            data = out.read_bytes()
            magic, ver, n_tensors, n_kv = struct.unpack_from("<IIQQ", data, 0)
            self.assertEqual(magic, steer.GGUF_MAGIC)
            self.assertEqual(ver, 3)
            self.assertEqual(n_tensors, 2)
            self.assertEqual(n_kv, 1)


if __name__ == "__main__":
    unittest.main()
