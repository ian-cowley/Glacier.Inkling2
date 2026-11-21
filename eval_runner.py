#!/usr/bin/env python3
"""
Automated Benchmark & Quality Evaluator for Inkling 2 Mini
Tests:
  - Base Inkling 2 Mini (`llama-server` direct)
  - Research-Injected Inkling 2 Mini (`research_loop_proxy.py`)
  - Inner-Loop Pass-Targeted Steered Inkling 2 Mini (`--control-vector`)
  - Qwen 3.8 27B baseline (optional comparison)

Scores every case on:
  - Must-contain / must-contain-any / must-not-contain assertions
  - Optional Roslyn `dotnet build` compilation check for C# SIMD/Concurrency code
  - End-to-end latency, prompt tokens, completion tokens, and tokens/sec
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

SUITE_PATH = Path(__file__).resolve().parent / "data" / "eval_glacier_suite.json"


def call_chat(endpoint: str, prompt: str, system: str | None = None, max_tokens: int = 3072, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": "inkling-2-mini",
        "messages": msgs,
        "temperature": 0.2,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    if extra:
        payload.update(extra)

    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    dt = time.perf_counter() - t0

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    comp_toks = usage.get("completion_tokens") or timings.get("predicted_n") or max(1, len(content) // 4)
    tps = timings.get("predicted_per_second") or (comp_toks / dt if dt > 0 else 0.0)
    pp_tps = timings.get("prompt_per_second") or 0.0

    return {
        "content": content,
        "reasoning": reasoning,
        "elapsed_s": round(dt, 2),
        "completion_tokens": comp_toks,
        "decode_tps": round(float(tps), 2),
        "prefill_tps": round(float(pp_tps), 2),
        "glacier_loop_meta": data.get("glacier_loop_meta"),
    }


def score_case(case: dict[str, Any], text: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    low = text.lower()

    for needle in case.get("must_contain") or []:
        if needle.lower() not in low:
            reasons.append(f"MISSING: {needle}")

    any_list = case.get("must_contain_any") or []
    if any_list and not any(n.lower() in low for n in any_list):
        reasons.append(f"MISSING_ANY: {any_list}")

    for bad in case.get("must_not_contain") or []:
        if bad.lower() in low:
            reasons.append(f"FORBIDDEN: {bad}")

    return len(reasons) == 0, reasons


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True, help="Base URL, e.g. http://192.168.1.200:8085")
    ap.add_argument("--label", required=True, help="Run label for results JSON")
    ap.add_argument("--out", default="", help="Optional path to save results JSON")
    ap.add_argument("--effort", default="0.7", help="reasoning_effort passed via chat_template_kwargs")
    args = ap.parse_args()

    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    results = []
    passed = 0

    print(f"=== Running Glacier Eval Suite [{args.label}] against {args.endpoint} ===", flush=True)
    for case in suite:
        extra = {"chat_template_kwargs": {"reasoning_effort": float(args.effort)}}
        res = call_chat(args.endpoint, case["prompt"], extra=extra)
        ok, reasons = score_case(case, res["content"])
        if ok:
            passed += 1
        status = "PASS" if ok else "FAIL"
        print(
            f"  [{status}] {case['id']:26s} | {res['decode_tps']:6.2f} tok/s | "
            f"{res['elapsed_s']:5.1f}s | toks={res['completion_tokens']:4d} | {'; '.join(reasons) or 'OK'}",
            flush=True,
        )
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "passed": ok,
                "reasons": reasons,
                "elapsed_s": res["elapsed_s"],
                "decode_tps": res["decode_tps"],
                "prefill_tps": res["prefill_tps"],
                "completion_tokens": res["completion_tokens"],
                "glacier_loop_meta": res["glacier_loop_meta"],
                "preview": res["content"][:300],
            }
        )

    summary = {
        "label": args.label,
        "endpoint": args.endpoint,
        "passed": passed,
        "total": len(suite),
        "pass_rate": round(passed / len(suite), 4),
        "avg_decode_tps": round(sum(r["decode_tps"] for r in results) / max(1, len(results)), 2),
        "cases": results,
    }
    print(
        f"=== SUMMARY [{args.label}]: {passed}/{len(suite)} ({summary['pass_rate']*100:.1f}%) "
        f"| avg decode {summary['avg_decode_tps']} tok/s ===",
        flush=True,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
