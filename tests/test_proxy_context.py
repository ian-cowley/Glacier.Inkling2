from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import research_loop_proxy as proxy


class TestProxyContext(unittest.TestCase):
    def test_compact_context_keep_recent_zero(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "a" * 400},
            {"role": "assistant", "content": "b" * 400},
            {"role": "user", "content": "c" * 400},
        ]
        out, info = proxy.compact_context(msgs, max_tokens=10, keep_recent=0)
        self.assertTrue(info["compacted"])
        self.assertEqual(out[0]["role"], "system")
        self.assertEqual(info["dropped_turns"], 3)
        self.assertEqual(len(out), 2)

    def test_compact_context_preserves_role_alternation_when_tail_is_user(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1 " * 100},
            {"role": "assistant", "content": "a1 " * 100},
            {"role": "user", "content": "u2 " * 100},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
        ]
        out, info = proxy.compact_context(msgs, max_tokens=10, keep_recent=3)
        self.assertTrue(info["compacted"])
        # System + merged user + assistant + user
        roles = [m["role"] for m in out]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])

    def test_choose_reasoning_effort_non_finite(self) -> None:
        self.assertEqual(proxy.choose_reasoning_effort("hello", float("nan")), 0.7)
        self.assertEqual(proxy.choose_reasoning_effort("hello", float("inf")), 0.7)
        self.assertEqual(proxy.choose_reasoning_effort("hello", -1.0), 0.0)
        self.assertEqual(proxy.choose_reasoning_effort("hello", 9.0), 0.99)

    def test_workspace_index_excludes_secrets_and_substring_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "secret_notes.md").write_text("DO_NOT_LEAK", encoding="utf-8")
            (root / "Alpha.cs").write_text("class Alpha {}", encoding="utf-8")
            idx = proxy.WorkspaceResearchIndex(root)
            names = [p.name for p in idx._file_index]
            self.assertIn("Alpha.cs", names)
            self.assertNotIn("secret_notes.md", names)

            # Substring "lph" should not match Alpha.cs as FOUND_FILE
            hits = idx.search("Check `lph.cs` please")
            self.assertFalse(any(h["status"] == "FOUND_FILE" and h["source"] == "Alpha.cs" for h in hits))


if __name__ == "__main__":
    unittest.main()
