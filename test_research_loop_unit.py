#!/usr/bin/env python3
"""Unit tests for Inkling 2 Mini Research-Injection & Context-Compaction Loop."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_loop_proxy as rlp


def test_workspace_index() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / "GgufMerger.cs").write_text("public sealed class GgufMerger {}\n", encoding="utf-8")
        (ws / "GRANDMASTER_REMEDIATION.md").write_text(
            "# Remediation\nDocumented fix in GgufMerger.cs for LoRA tensor alignment.\n",
            encoding="utf-8",
        )
        idx = rlp.WorkspaceResearchIndex(ws)
        assert len(idx._file_index) >= 2, f"Expected >=2 indexed files, got {len(idx._file_index)}"

        # 1. Real file/symbol lookup
        found = idx.search("Explain the bug in `GgufMerger.cs` documented in `GRANDMASTER_REMEDIATION.md`")
        assert any(s["status"] in ("FOUND_FILE", "FOUND_SYMBOL") for s in found), f"Expected found snippet, got {found}"

        # 2. Nonexistent Glacier API negative verification (anti-hallucination!)
        neg = idx.search("What are the constructor params of `Glacier.Quantum.HyperEntanglerV9`?")
        assert any(s["status"] == "NOT_FOUND_IN_WORKSPACE" for s in neg), f"Expected negative verification, got {neg}"
        print(f"[PASS] WorkspaceResearchIndex ({len(idx._file_index)} files, positive + negative grounding verified)")


def test_context_compaction_preserves_static_prefix() -> None:
    msgs = [{"role": "system", "content": rlp.STATIC_GLACIER_SYSTEM}]
    for i in range(20):
        msgs.append({"role": "user", "content": f"Turn {i}: " + ("SIMD AVX-512 analysis " * 40)})
        msgs.append({"role": "assistant", "content": f"Answer {i}: " + ("Zero-alloc Span<T> kernel " * 40)})

    compacted, info = rlp.compact_context(msgs, max_tokens=1500, keep_recent=4)
    assert info["compacted"] is True
    assert compacted[0]["content"] == rlp.STATIC_GLACIER_SYSTEM, "Static system prefix MUST remain byte-identical!"
    assert compacted[-1] == msgs[-1], "Most recent turn MUST remain verbatim!"
    assert info["tokens_after"] < info["tokens_before"]
    print(
        f"[PASS] ContextCompaction (prefix preserved, dropped {info['dropped_turns']} turns, "
        f"{info['tokens_before']} -> {info['tokens_after']} est tokens)"
    )


def test_reasoning_effort_routing() -> None:
    assert rlp.choose_reasoning_effort("What is 2+2? Reply with only the integer.") == 0.2
    assert rlp.choose_reasoning_effort("Write an AVX-512 SIMD dot product kernel in C#") == 0.9
    assert rlp.choose_reasoning_effort("Refactor this helper method cleanly") == 0.7
    assert rlp.choose_reasoning_effort("Anything", explicit="xhigh") == 0.99
    print("[PASS] Dynamic reasoning_effort routing verified")


class ResearchLoopUnitTests(unittest.TestCase):
    def test_workspace_index(self) -> None:
        test_workspace_index()

    def test_context_compaction_preserves_static_prefix(self) -> None:
        test_context_compaction_preserves_static_prefix()

    def test_reasoning_effort_routing(self) -> None:
        test_reasoning_effort_routing()


if __name__ == "__main__":
    test_workspace_index()
    test_context_compaction_preserves_static_prefix()
    test_reasoning_effort_routing()
    print("ALL UNIT TESTS PASSED")
