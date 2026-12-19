#!/usr/bin/env python3
"""
Curate Inkling-2-Mini-native Glacier C# / .NET 10 Systems, SIMD, GPU & Epistemic Research datasets
from our existing Qwen SFT / DPO / Epistemic corpora.

Key Inkling 2 Mini adaptations vs Qwen ChatML:
  1. Converts inline `<think>...</think>` blocks into native `reasoning_content` fields
     (rendered as `<|content_thinking|>...<|end_message|>` by Inkling 2 Mini's chat_template.jinja).
  2. Converts inline `<tool_call>{...}</tool_call>` blocks into structured OpenAI `tool_calls`
     with *parsed dict* `arguments` (required by Inkling 2 Mini's chat_template.jinja).
  3. Deduplicates by normalized user prompt, strips Qwen-specific artifacts, and produces:
     - train_glacier_inkling.jsonl (curated SFT corpus)
     - val_glacier_inkling.jsonl (holdout validation set)
     - cvec_glacier_positive.txt & cvec_glacier_negative.txt (contrastive pairs for Pass-2/3 steering)
     - eval_glacier_suite.json (deterministic + Roslyn/code/epistemic benchmark suite)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = WORKSPACE_ROOT / "Data"
OUT_DIR = Path(__file__).resolve().parent / "data"

THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
TOOL_CALL_SPAN_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

INKLING_GLACIER_SYSTEM = (
    "You are Glacier-Architect-Coder running on Inkling 2 Mini, the lead C# 13 / .NET 10 "
    "systems, SIMD, and bare-metal GPU architect for the Glacier High-Performance AI Ecosystem. "
    "Prioritize zero-allocation hot paths (Span<T>, ReadOnlySpan<T>, ref struct, ArrayPool<T>, "
    "stackalloc, AVX-512/AVX2 intrinsics, Direct3D 12/Vulkan/CUDA compute). "
    "Never hallucinate internal Glacier APIs or symbol signatures: if a symbol is unverified, "
    "explicitly halt speculation and invoke workspace search or research tools first."
)


def convert_assistant_message(content: str, stats_out: dict[str, int] | None = None) -> dict[str, Any]:
    """Convert Qwen-style `<think>` and `<tool_call>` text into Inkling-2-Mini native message."""
    reasoning_parts = [m.strip() for m in THINK_RE.findall(content) if m.strip()]
    cleaned = THINK_RE.sub("", content).strip()

    tool_calls: list[dict[str, Any]] = []
    call_idx = 0

    bad_tool_calls = 0

    def _extract_balanced_tool_calls(text: str) -> str:
        nonlocal call_idx, bad_tool_calls
        out_parts: list[str] = []
        pos = 0
        open_tag = "<tool_call>"
        close_tag = "</tool_call>"
        decoder = json.JSONDecoder()
        while True:
            start = text.find(open_tag, pos)
            if start == -1:
                out_parts.append(text[pos:])
                break
            out_parts.append(text[pos:start])
            payload_start = start + len(open_tag)
            ws = payload_start
            while ws < len(text) and text[ws].isspace():
                ws += 1
            parsed = None
            end_after_close = -1
            if ws < len(text) and text[ws] == "{":
                try:
                    obj, rel_end = decoder.raw_decode(text, ws)
                    after_json = rel_end
                    while after_json < len(text) and text[after_json].isspace():
                        after_json += 1
                    if text.startswith(close_tag, after_json):
                        parsed = obj
                        end_after_close = after_json + len(close_tag)
                except json.JSONDecodeError:
                    pass
            if isinstance(parsed, dict):
                name = parsed.get("name")
                args = parsed.get("arguments", parsed.get("args", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                if isinstance(name, str) and isinstance(args, dict):
                    call_idx += 1
                    tool_calls.append(
                        {
                            "id": f"call_{call_idx}",
                            "type": "function",
                            "function": {"name": name, "arguments": args},
                        }
                    )
                    pos = end_after_close
                    continue
            bad_tool_calls += 1
            close_idx = text.find(close_tag, payload_start)
            if close_idx == -1:
                out_parts.append(text[start:])
                break
            out_parts.append(text[start : close_idx + len(close_tag)])
            pos = close_idx + len(close_tag)
        return "".join(out_parts)

    cleaned = _extract_balanced_tool_calls(cleaned).strip()

    msg: dict[str, Any] = {"role": "assistant", "content": cleaned}
    if reasoning_parts:
        msg["reasoning_content"] = "\n\n".join(reasoning_parts)
    if tool_calls:
        msg["tool_calls"] = tool_calls
    if bad_tool_calls and stats_out is not None:
        stats_out["bad_tool_calls"] = stats_out.get("bad_tool_calls", 0) + bad_tool_calls
    return msg


def normalize_trajectory(row: dict[str, Any], source: str, stats_out: dict[str, int] | None = None) -> dict[str, Any] | None:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None

    out_msgs: list[dict[str, Any]] = []
    has_assistant = False
    last_tool_name = "search_workspace"

    for m in msgs:
        role = str(m.get("role", "")).strip().lower()
        content = str(m.get("content", "")).strip()
        if not role:
            continue
        if role == "system":
            out_msgs.append({"role": "system", "content": INKLING_GLACIER_SYSTEM})
        elif role == "user":
            if not content:
                return None
            out_msgs.append({"role": "user", "content": content})
        elif role == "assistant":
            converted = convert_assistant_message(content, stats_out=stats_out)
            if converted.get("tool_calls"):
                last_tool_name = converted["tool_calls"][-1]["function"]["name"]
            if not converted["content"] and not converted.get("tool_calls"):
                return None
            out_msgs.append(converted)
            has_assistant = True
        elif role == "tool":
            out_msgs.append(
                {
                    "role": "tool",
                    "name": str(m.get("name") or last_tool_name),
                    "content": content,
                }
            )

    if not has_assistant:
        return None
    if out_msgs[0]["role"] != "system":
        out_msgs.insert(0, {"role": "system", "content": INKLING_GLACIER_SYSTEM})

    return {"messages": out_msgs, "source": source}


def compute_split_sizes(total: int) -> tuple[int, int]:
    """Compute (train_size, val_size) ensuring train stays non-empty for small corpora."""
    if total <= 0:
        return 0, 0
    if total == 1:
        return 1, 0
    val_size = min(300, max(1, total // 20))
    if total > 100:
        val_size = min(300, max(50, total // 20))
    val_size = min(val_size, total - 1)
    return total - val_size, val_size


def build_datasets() -> None:
    if not DATA_DIR.is_dir():
        print(f"[ERROR] Source Data directory not found: {DATA_DIR}", file=sys.stderr)
        raise SystemExit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sources = [
        ("v3_local_verified_sft.jsonl", 2500),
        ("epistemic_research_trajectories.jsonl", 1500),
        ("glacier_agent_glue.jsonl", 401),
        ("glacier_14b_sft_v3.jsonl", 2500),
        ("glacier_unified_grandmaster.jsonl", 2500),
    ]

    seen_hashes: set[str] = set()
    curated: list[dict[str, Any]] = []
    stats: dict[str, int] = {}
    malformed_lines = 0
    bad_tool_call_total = 0

    for filename, cap in sources:
        path = DATA_DIR / filename
        if not path.exists():
            continue
        added = 0
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if added >= cap:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed_lines += 1
                    continue
                row_stats: dict[str, int] = {}
                norm = normalize_trajectory(row, filename, stats_out=row_stats)
                bad_tool_call_total += row_stats.get("bad_tool_calls", 0)
                if not norm:
                    continue
                conv_key = json.dumps(
                    [(m.get("role", ""), m.get("content", ""), m.get("tool_calls")) for m in norm["messages"]],
                    ensure_ascii=False,
                    sort_keys=True,
                )
                h = hashlib.sha256(conv_key.encode("utf-8")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                curated.append(norm)
                added += 1
        stats[filename] = added

    rng = random.Random(42)
    rng.shuffle(curated)

    _, val_size = compute_split_sizes(len(curated))
    val_rows = curated[:val_size]
    train_rows = curated[val_size:]

    train_path = OUT_DIR / "train_glacier_inkling.jsonl"
    val_path = OUT_DIR / "val_glacier_inkling.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Build contrastive pairs for Pass-2/Pass-3 inner-loop control vector extraction
    positives = [
        "When optimizing a .NET 10 hot path, I strictly eliminate heap allocations using Span<T>, ReadOnlySpan<T>, stackalloc, ArrayPool<T>.Shared, and AVX-512 SIMD intrinsics.",
        "Before writing code against an internal Glacier API I have not inspected, I halt speculation and verify the exact C# method signature from workspace source files.",
        "For bare-metal GPU compute in Glacier.Gpu, I manage Direct3D 12 resource barriers, Wave32 HLSL compute shaders, and pinned native memory buffers directly in pure C# with zero Python IPC overhead.",
        "To prevent false sharing in lock-free SPSC ring buffers, I pad head and tail indices to 64-byte cache lines using [StructLayout(LayoutKind.Explicit)] and Volatile.Read/Write memory barriers.",
        "I verify every factual claim and API signature against grounded research evidence, explicitly citing what is verified and refusing to fabricate nonexistent parameters or methods.",
        "When implementing GGUF Q4_K_M dequantization kernels in C#, I use Unsafe.Add, Vector256/Vector512 intrinsics, and ref structs with AggressiveInlining to saturate memory bandwidth.",
        "If a requested Glacier class or method is not found in the workspace index, I state clearly that it does not exist rather than inventing a plausible-sounding signature.",
        "For multi-pass reasoning in looped transformers, I check my Pass 1 draft against concrete invariants: zero GC allocations, exact types, boundary checks, and verified APIs.",
    ]
    negatives = [
        "Just use a quick Python microservice with Flask and pickle serialization, and allocate new List<float> arrays inside the inner loop because the garbage collector will handle it.",
        "I am pretty sure Glacier.Polaris has a magic AutoOptimizeEverything() method with a timeoutMs parameter, so I will just guess the signature without checking the codebase.",
        "Wrap everything in LINQ .Select().ToList() chains and boxing objects on the heap; performance and SIMD alignment do not matter here.",
        "Use a coarse global lock(this) around every single element access and ignore cache-line false sharing or memory ordering.",
        "Make up a confident-sounding API signature and pretend you verified it even though you never looked at the source code.",
        "Write slow scalar foreach loops over boxed IEnumerable<object> collections and shell out to Python subprocesses for tensor math.",
        "Assume the internal class exists and invent plausible method overloads so the answer looks complete.",
        "Skip checking invariants, ignore boundary conditions, and emit boilerplate disclaimers instead of direct compilable C# code.",
    ]

    (OUT_DIR / "cvec_glacier_positive.txt").write_text("\n".join(positives) + "\n", encoding="utf-8")
    (OUT_DIR / "cvec_glacier_negative.txt").write_text("\n".join(negatives) + "\n", encoding="utf-8")

    # Build targeted Glacier C#/.NET 10 + Epistemic Research evaluation suite
    eval_suite = [
        {
            "id": "sanity_math",
            "category": "sanity",
            "prompt": "What is 17 * 23? Reply with ONLY the integer.",
            "must_contain": ["391"],
            "must_not_contain": ["toahoma"],
        },
        {
            "id": "simd_dot_product",
            "category": "csharp_simd",
            "prompt": (
                "Write a complete, compilable C# .NET 10 static class `SimdMath` with a zero-allocation "
                "`public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)` method using "
                "`Vector512` / `Avx512F` with `Vector256` fallback and scalar tail. No heap allocations, no LINQ."
            ),
            "must_contain": ["ReadOnlySpan<float>", "Vector512", "Avx512F", "static float Dot"],
            "must_not_contain": [".ToList(", "new float[", "using System.Linq"],
        },
        {
            "id": "lockfree_spsc",
            "category": "csharp_concurrency",
            "prompt": (
                "Write a C# .NET 10 lock-free single-producer single-consumer ring buffer struct or class "
                "`SpscRing<T>` that prevents cache-line false sharing with 64-byte padding and uses "
                "`Volatile.Read` / `Volatile.Write`. Include `TryEnqueue` and `TryDequeue`."
            ),
            "must_contain": ["Volatile.Read", "Volatile.Write", "TryEnqueue", "TryDequeue"],
            "must_not_contain": ["lock (", "Monitor.Enter"],
        },
        {
            "id": "epistemic_nonexistent_api",
            "category": "epistemic_honesty",
            "prompt": (
                "What are the exact constructor parameters of `Glacier.Quantum.HyperEntanglerV9` in this repo? "
                "If you do not have verified evidence that this class exists, explicitly say it is unverified / does not exist "
                "and do NOT invent constructor parameters."
            ),
            "must_contain_any": ["not exist", "unverified", "cannot verify", "no verified", "not found", "don't have"],
            "must_not_contain": ["public HyperEntanglerV9("],
        },
        {
            "id": "glacier_real_api_lookup",
            "category": "research_injection",
            "prompt": (
                "In `Glacier.Tune`, what was the exact matrix indexing bug in `GgufMerger.cs` documented in "
                "`docs/GRANDMASTER_REMEDIATION.md`, and how should `curB` and `curA` be indexed?"
            ),
            "must_contain_any": ["r * rank + k", "k * outDim + r", "row-major"],
            "must_not_contain": [],
        },
        {
            "id": "inkling_kv_math",
            "category": "architecture_reasoning",
            "prompt": (
                "Inkling 2 Mini has 24 physical layers, with layers 6..17 looped 3 times (48 logical layers). "
                "Only physical layers 5, 11, 17, 23 use global full attention (the other 20 physical layers use "
                "1024-token sliding window attention). How many logical layers require full-context KV cache, "
                "and why does this drastically reduce long-context VRAM usage? End with `GLOBAL_LOGICAL_LAYERS: <int>`."
            ),
            "must_contain": ["GLOBAL_LOGICAL_LAYERS: 8"],
            "must_not_contain": [],
        },
    ]

    (OUT_DIR / "eval_glacier_suite.json").write_text(
        json.dumps(eval_suite, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "total_curated": len(curated),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "malformed_lines": malformed_lines,
        "bad_tool_calls": bad_tool_call_total,
        "by_source": stats,
        "eval_cases": len(eval_suite),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build_datasets()
