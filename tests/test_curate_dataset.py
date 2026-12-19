from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import curate_glacier_inkling_dataset as curate


class TestCurateDataset(unittest.TestCase):
    def test_missing_data_dir_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "DoesNotExist"
            with mock.patch.object(curate, "DATA_DIR", missing):
                with self.assertRaises(SystemExit) as cm:
                    curate.build_datasets()
                self.assertNotEqual(cm.exception.code, 0)

    def test_split_sizes_keeps_non_empty_train_for_small_n(self) -> None:
        for n in (2, 5, 10, 50, 120):
            tr, va = curate.compute_split_sizes(n)
            self.assertGreater(tr, 0, f"train empty for n={n}")
            self.assertEqual(tr + va, n)
        self.assertEqual(curate.compute_split_sizes(1), (1, 0))

    def test_nested_tool_call_json_and_bad_json_count(self) -> None:
        payload = {
            "name": "write_file",
            "arguments": {"content": "literal </tool_call> inside json", "meta": {"a": 1}},
        }
        text = f"<think>plan</think>\n<tool_call>{json.dumps(payload)}</tool_call>\n<tool_call>{{broken</tool_call>"
        stats: dict[str, int] = {}
        msg = curate.convert_assistant_message(text, stats_out=stats)
        self.assertEqual(msg["reasoning_content"], "plan")
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "write_file")
        self.assertEqual(msg["tool_calls"][0]["function"]["arguments"]["content"], "literal </tool_call> inside json")
        self.assertNotIn("_bad_tool_calls", msg)
        self.assertEqual(stats.get("bad_tool_calls"), 1)

    def test_full_conversation_dedup_keeps_distinct_assistant_turns(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "Data"
            out_dir = Path(td) / "out"
            data_dir.mkdir()
            rows = [
                {"messages": [{"role": "user", "content": "same"}, {"role": "assistant", "content": "ans 1"}]},
                {"messages": [{"role": "user", "content": "same"}, {"role": "assistant", "content": "ans 2"}]},
                {"messages": [{"role": "user", "content": "same"}, {"role": "assistant", "content": "ans 1"}]},
            ]
            (data_dir / "v3_local_verified_sft.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            with mock.patch.object(curate, "DATA_DIR", data_dir), mock.patch.object(curate, "OUT_DIR", out_dir):
                curate.build_datasets()
            train_lines = (out_dir / "train_glacier_inkling.jsonl").read_text(encoding="utf-8").splitlines()
            val_lines = (out_dir / "val_glacier_inkling.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(train_lines) + len(val_lines), 2)
            self.assertGreater(len(train_lines), 0)


if __name__ == "__main__":
    unittest.main()
