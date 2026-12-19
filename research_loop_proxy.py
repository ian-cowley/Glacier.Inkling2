#!/usr/bin/env python3
"""
Inkling 2 Mini — Outer Research-Injection & Context-Compaction Loop Proxy
=========================================================================

An OpenAI-compatible HTTP proxy (`/v1/chat/completions`, `/v1/models`, `/health`)
built specifically around Inkling 2 Mini's Looped MoE architecture:
  - 24 physical layers -> 48 logical layers (layers 6..17 looped 3x)
  - ONLY 8 logical layers are Global Full-Attention (5, 11, 17, 23, 29, 35, 41, 47);
    40 logical layers use 1024-token Sliding Window Attention (SWA).

What this proxy adds on top of raw `llama-server`:
  1. **KV-Cache-Friendly Static Prefix**: Keeps the system prompt + pinned Glacier
     invariants byte-identical across turns so `llama-server` prefix caching hits ~100%.
  2. **Budget-Aware Context Compaction**: Tracks approximate token budget against the
     host's optimal KV ceiling (e.g. 64K–128K on Fedora 64GB, 16K–32K on 8GB RTX 4060).
     Compacts older middle turns & oversized tool outputs into dense digests while
     keeping the static prefix + last N turns verbatim (maximizing SWA-1024 locality!).
  3. **Live Research Injection into the Loop**:
     - Scans user prompt (and optional mid-loop uncertainty signals) for Glacier C#/.NET
       symbols, filenames, or external factual queries.
     - Queries the local PolarsPlus workspace symbol & doc index (zero-latency grounded
       verification of exact C# classes/methods/docs — preventing API hallucinations!).
     - Optionally queries `Glacier.Oracle` (`http://127.0.0.1:5000/api/evaluate`)
       for live grounded web/external research when requested or triggered.
     - Injects a compact, structured `<research_evidence>` block right before the active
       user turn (AFTER the static system prefix so KV prefix cache is NEVER invalidated!).
  4. **Dynamic `reasoning_effort` Routing**:
     - Maps task complexity to Inkling 2 Mini's native chat template levels:
       `low` (0.2) for simple lookups, `medium` (0.7) for standard C# coding,
       `high` (0.9) for SIMD/GPU/concurrency, `xhigh` (0.99) for deep proofs/debugging.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(os.environ.get("GLACIER_WORKSPACE_ROOT", str(Path(__file__).resolve().parent)))

STATIC_GLACIER_SYSTEM = (
    "You are Glacier-Architect-Coder powered by Inkling 2 Mini (Looped MoE). "
    "You are a C# 13 / .NET 10 systems, SIMD (AVX-512/AVX2), and bare-metal GPU "
    "(Direct3D 12/Vulkan/CUDA) architect for the Glacier High-Performance AI Ecosystem.\n"
    "Hard invariants:\n"
    "1. Zero heap allocations in hot paths (Span<T>, ReadOnlySpan<T>, ref struct, stackalloc, ArrayPool<T>).\n"
    "2. Never fabricate internal Glacier APIs or signatures. Ground every symbol claim in "
    "injected <research_evidence> or explicitly state it is unverified / does not exist.\n"
    "3. Output direct, compilable code or concise grounded answers with zero boilerplate disclaimers."
)

SYMBOL_PATTERNS = [
    re.compile(r"`([A-Za-z_][A-Za-z0-9_.<>/-]{2,80})`"),
    re.compile(r"\b(Glacier\.[A-Za-z0-9_.]+)\b"),
    re.compile(r"\b([A-Za-z0-9_]+\.(?:cs|md|py|cpp|gguf))\b"),
]

DEEP_KEYWORDS = ("avx-512", "avx512", "simd", "vulkan", "d3d12", "cuda", "ptx", "lock-free", "spsc", "memory barrier", "gguf", "lora", "looped")
SIMPLE_KEYWORDS = ("reply with only", "one sentence", "what is ", "convert ", "summarize ")


BCL_IGNORE = {
    "span", "readonlyspan", "memory", "readonlymemory", "vector512", "vector256", "vector128",
    "avx512f", "avx2", "volatile", "volatile.read", "volatile.write", "interlocked",
    "arraypool", "stackalloc", "unsafe", "simdmath", "spscring", "tryenqueue", "trydequeue",
    "dot", "int", "float", "double", "string", "bool", "void",
}


class WorkspaceResearchIndex:
    """Fast, zero-dependency local workspace symbol & doc retriever for Glacier/PolarsPlus."""

    def __init__(self, root: Path):
        self.root = root
        self._file_index: list[Path] = []
        self._build_file_index()

    def _build_file_index(self) -> None:
        exts = {".cs", ".md", ".py"}
        skip_dirs = {".git", "bin", "obj", "node_modules", ".vs", "packages", "Data", "models", "inkling2", "secrets"}
        secret_patterns = (".env", ".vault", ".key", ".pem", "secret", "credential", "password", "token")
        root_resolved = self.root.resolve()
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root_resolved):
            dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
            for fn in filenames:
                low_fn = fn.lower()
                if any(pat in low_fn for pat in secret_patterns):
                    continue
                p = (Path(dirpath) / fn)
                if p.suffix.lower() not in exts:
                    continue
                try:
                    resolved = p.resolve()
                    resolved.relative_to(root_resolved)
                except (OSError, ValueError):
                    continue
                files.append(resolved)
        self._file_index = files

    def extract_queries(self, text: str) -> list[str]:
        found: list[str] = []
        for pat in SYMBOL_PATTERNS:
            for m in pat.findall(text):
                q = m.strip().strip("`")
                base = q.split("<")[0].strip().lower()
                if len(q) >= 3 and base not in BCL_IGNORE and q not in found:
                    if ("glacier." in base or "." in q or "/" in q or base.endswith((".cs", ".md", ".py"))):
                        found.append(q)
        # Prioritize explicit file paths (*.md, *.cs, *.py) over broad namespace names
        found.sort(key=lambda x: (0 if x.lower().endswith((".md", ".cs", ".py")) else 1, -len(x)))
        return found[:5]

    @staticmethod
    def _best_window(raw: str, query_text: str, window_chars: int = 1600) -> str:
        """Select the highest keyword-overlap window inside a matched file."""
        if len(raw) <= window_chars:
            return raw
        terms = [t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", query_text)]
        terms = [t for t in set(terms) if t not in {"what", "exact", "documented", "should", "this", "that", "with", "from"}]
        best_pos = 0
        best_score = -1
        step = max(200, window_chars // 4)
        for pos in range(0, max(1, len(raw) - window_chars + 1), step):
            chunk = raw[pos : pos + window_chars].lower()
            score = sum(chunk.count(t) > 0 for t in terms)
            if score > best_score:
                best_score = score
                best_pos = pos
        return raw[best_pos : best_pos + window_chars].strip()

    def search(self, query_text: str, max_snippets: int = 3, max_chars: int = 4800) -> list[dict[str, str]]:
        queries = self.extract_queries(query_text)
        if not queries:
            return []

        snippets: list[dict[str, str]] = []
        seen_sources: set[str] = set()
        used_chars = 0

        root_resolved = self.root.resolve()
        for q in queries:
            q_clean = q.split("<")[0].split("/")[-1].strip()
            q_norm = q.replace("\\", "/").strip("/")
            # 1. Exact filename or canonical path-segment match (no arbitrary substring leak)
            matched_files: list[Path] = []
            for p in self._file_index:
                try:
                    rel_norm = str(p.resolve().relative_to(root_resolved)).replace("\\", "/")
                except (OSError, ValueError):
                    continue
                if p.name.lower() == q_clean.lower() or rel_norm.lower() == q_norm.lower() or rel_norm.lower().endswith("/" + q_norm.lower()):
                    matched_files.append(p)
            if matched_files:
                target = matched_files[0]
                rel = str(target.relative_to(root_resolved)).replace("\\", "/")
                if rel in seen_sources:
                    continue
                try:
                    raw = target.read_text(encoding="utf-8", errors="replace")
                    excerpt = self._best_window(raw, query_text, window_chars=1600)
                    if used_chars + len(excerpt) <= max_chars:
                        snippets.append({"query": q, "source": rel, "status": "FOUND_FILE", "excerpt": excerpt})
                        seen_sources.add(rel)
                        used_chars += len(excerpt)
                        if len(snippets) >= max_snippets:
                            return snippets
                        continue
                except OSError:
                    pass

            # 2. Symbol definition search in .cs and .md files
            sym = q_clean.split(".")[-1]
            if len(sym) < 4:
                continue
            found_sym = False
            for p in self._file_index:
                if p.suffix.lower() not in {".cs", ".md"}:
                    continue
                rel = str(p.relative_to(root_resolved)).replace("\\", "/")
                if rel in seen_sources:
                    continue
                try:
                    if p.stat().st_size > 250_000:
                        continue
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                idx = text.find(sym)
                if idx != -1:
                    start = max(0, idx - 160)
                    end = min(len(text), idx + 700)
                    excerpt = text[start:end].strip()
                    if used_chars + len(excerpt) <= max_chars:
                        snippets.append({"query": q, "source": rel, "status": "FOUND_SYMBOL", "excerpt": excerpt})
                        seen_sources.add(rel)
                        used_chars += len(excerpt)
                        found_sym = True
                        break
            if not found_sym and ("Glacier." in q or q.endswith(".cs") or q.endswith(".md")):
                snippets.append(
                    {
                        "query": q,
                        "source": "workspace_index",
                        "status": "NOT_FOUND_IN_WORKSPACE",
                        "excerpt": f"Verified negative result: `{q}` does not exist in {len(self._file_index)} indexed workspace files.",
                    }
                )
            if len(snippets) >= max_snippets:
                break

        return snippets


def _is_http_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def query_glacier_oracle(oracle_url: str, prompt: str, timeout: float = 8.0) -> str | None:
    """Optionally query local Glacier.Oracle (Gemini Grounded Arbiter) for external research."""
    if not oracle_url or not _is_http_url(oracle_url):
        return None
    payload = json.dumps({"question": prompt[:600], "context": "Inkling 2 Mini research injection"}).encode("utf-8")
    req = urllib.request.Request(
        f"{oracle_url.rstrip('/')}/api/evaluate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return json.dumps(body, ensure_ascii=False)[:800]
    except Exception:
        return None


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(len(str(m.get("content", ""))) for m in messages) // 4 + len(messages) * 8


def compact_context(messages: list[dict[str, Any]], max_tokens: int, keep_recent: int = 6) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Preserve static system prefix (index 0) and last `keep_recent` turns verbatim.
    Compact middle turns / oversized tool outputs so KV cache stays within budget
    and Inkling 2 Mini's 40 SWA-1024 layers retain high local signal density.
    """
    before_tok = estimate_tokens(messages)
    if before_tok <= max_tokens or len(messages) <= keep_recent + 1:
        return messages, {"compacted": False, "tokens_before": before_tok, "tokens_after": before_tok}

    head = [messages[0]] if messages and messages[0].get("role") == "system" else []
    rest = messages[1:] if head else list(messages)
    keep_recent = max(0, keep_recent)
    if keep_recent == 0:
        middle = rest
        tail: list[dict[str, Any]] = []
    else:
        middle = rest[:-keep_recent]
        tail = rest[-keep_recent:]

    if not middle:
        return messages, {"compacted": False, "tokens_before": before_tok, "tokens_after": before_tok}

    digest_lines = ["[Compacted conversation history digest — earlier turns summarized to protect KV budget]:"]
    for m in middle:
        role = m.get("role", "user")
        txt = str(m.get("content", "")).replace("\n", " ").strip()
        if len(txt) > 180:
            txt = txt[:177] + "..."
        digest_lines.append(f"- {role}: {txt}")

    digest_content = "\n".join(digest_lines)
    if tail and tail[0].get("role") == "user":
        merged_tail_first = {
            **tail[0],
            "content": digest_content + "\n\n" + str(tail[0].get("content", "")),
        }
        compacted = head + [merged_tail_first] + tail[1:]
    else:
        compacted = head + [{"role": "user", "content": digest_content}] + tail
    after_tok = estimate_tokens(compacted)
    return compacted, {
        "compacted": True,
        "dropped_turns": len(middle),
        "tokens_before": before_tok,
        "tokens_after": after_tok,
    }


def choose_reasoning_effort(user_text: str, explicit: Any = None) -> float:
    if explicit is not None:
        effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
        if isinstance(explicit, str) and explicit.lower() in effort_map:
            return effort_map[explicit.lower()]
        try:
            val = float(explicit)
            if math.isfinite(val):
                return max(0.0, min(0.99, val))
        except (TypeError, ValueError):
            pass
    low = user_text.lower()
    if any(k in low for k in SIMPLE_KEYWORDS) and len(user_text) < 160:
        return 0.2
    if any(k in low for k in DEEP_KEYWORDS):
        return 0.9
    return 0.7


class ResearchProxyServer:
    def __init__(self, upstream_url: str, oracle_url: str, max_context_tokens: int, enable_research: bool):
        self.upstream_url = upstream_url.rstrip("/")
        self.oracle_url = oracle_url
        self.max_context_tokens = max_context_tokens
        self.enable_research = enable_research
        self.index = WorkspaceResearchIndex(WORKSPACE_ROOT)
        self._stats_lock = threading.Lock()
        self.stats = {
            "requests": 0,
            "research_injections": 0,
            "compactions": 0,
            "indexed_files": len(self.index._file_index),
        }

    def get_stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self.stats)

    @staticmethod
    def _coerce_bool(val: Any, default: bool = False) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return val != 0
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes", "on"):
                return True
            if low in ("false", "0", "no", "off", ""):
                return False
        return default

    def handle_chat_completion(self, req_body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if not isinstance(req_body, dict):
            return 400, {"error": "request body must be a JSON object"}
        t0 = time.perf_counter()
        with self._stats_lock:
            self.stats["requests"] += 1

        req_copy = dict(req_body)
        raw_msgs = req_copy.get("messages")
        if raw_msgs is not None and not isinstance(raw_msgs, list):
            return 400, {"error": "messages must be a list"}
        messages = list(raw_msgs or [])
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": STATIC_GLACIER_SYSTEM})

        # 1. Context compaction (preserves static prefix at index 0 for KV cache reuse)
        messages, compact_info = compact_context(messages, self.max_context_tokens)
        if compact_info["compacted"]:
            with self._stats_lock:
                self.stats["compactions"] += 1

        # 2. Live research injection right before the latest user message
        last_user_idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        last_user_text = str(messages[last_user_idx].get("content", "")) if last_user_idx >= 0 else ""

        research_snippets: list[dict[str, str]] = []
        inject_flag = self._coerce_bool(req_copy.pop("glacier_research_inject", self.enable_research), self.enable_research)
        use_oracle = self._coerce_bool(req_copy.pop("glacier_use_oracle", False), False)

        if inject_flag and last_user_idx >= 0:
            research_snippets = self.index.search(last_user_text)
            if use_oracle and self.oracle_url:
                oracle_res = query_glacier_oracle(self.oracle_url, last_user_text)
                if oracle_res:
                    research_snippets.append(
                        {"query": "oracle", "source": "Glacier.Oracle", "status": "ORACLE_GROUNDED", "excerpt": oracle_res}
                    )
            if research_snippets:
                with self._stats_lock:
                    self.stats["research_injections"] += 1
                evidence_blocks = ["<research_evidence>"]
                for sn in research_snippets:
                    evidence_blocks.append(
                        f"[{sn['status']}] query={sn['query']} source={sn['source']}\n{sn['excerpt']}"
                    )
                evidence_blocks.append("</research_evidence>\n")
                # Append evidence to the active user turn (leaves static prefix 100% cache-hot!)
                messages[last_user_idx] = {
                    "role": "user",
                    "content": "\n".join(evidence_blocks) + "\nUser request:\n" + last_user_text,
                }

        # 3. Dynamic reasoning_effort routing (native to Inkling 2 Mini's chat_template.jinja)
        explicit_effort = req_copy.get("reasoning_effort")
        raw_ctk = req_copy.get("chat_template_kwargs")
        if raw_ctk is not None and not isinstance(raw_ctk, dict):
            return 400, {"error": "chat_template_kwargs must be an object"}
        if explicit_effort is None:
            explicit_effort = (raw_ctk or {}).get("reasoning_effort")
        effort = choose_reasoning_effort(last_user_text, explicit_effort)

        upstream_payload = dict(req_copy)
        upstream_payload["messages"] = messages
        upstream_payload.setdefault("temperature", 1.0)
        upstream_payload.setdefault("top_p", 1.0)
        upstream_payload.setdefault("min_p", 0.0)
        raw_max_tokens = upstream_payload.get("max_tokens", 2048)
        if isinstance(raw_max_tokens, bool):
            return 400, {"error": "max_tokens must be a positive integer"}
        try:
            max_tokens_val = int(raw_max_tokens) if raw_max_tokens is not None else 2048
        except (TypeError, ValueError):
            return 400, {"error": "max_tokens must be a positive integer"}
        if max_tokens_val <= 0:
            return 400, {"error": "max_tokens must be a positive integer"}
        # Ensure thinking budget doesn't starve final content when reasoning_effort >= 0.7
        if effort >= 0.7 and max_tokens_val < 2560:
            max_tokens_val = 3072
        upstream_payload["max_tokens"] = max_tokens_val
        upstream_payload["chat_template_kwargs"] = {
            **dict(upstream_payload.get("chat_template_kwargs") or {}),
            "reasoning_effort": effort,
        }

        proxy_ms = round((time.perf_counter() - t0) * 1000, 1)
        t_up = time.perf_counter()
        data = json.dumps(upstream_payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.upstream_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            return e.code, {"error": e.read().decode("utf-8", errors="replace")}
        except Exception as e:
            return 502, {"error": f"Upstream Inkling 2 Mini error: {e}"}

        result["glacier_loop_meta"] = {
            "reasoning_effort": effort,
            "research_snippets": len(research_snippets),
            "research_sources": [s["source"] for s in research_snippets],
            "compaction": compact_info,
            "proxy_overhead_ms": proxy_ms,
            "upstream_ms": round((time.perf_counter() - t_up) * 1000, 1),
        }
        return 200, result


def make_handler(server_ctx: ResearchProxyServer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "upstream": server_ctx.upstream_url, "stats": server_ctx.get_stats()})
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": "inkling-2-mini-glacier-loop", "object": "model", "owned_by": "glacier"}],
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            max_body_bytes = 4 * 1024 * 1024  # 4 MiB cap
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self._send_json(400, {"error": "missing Content-Length header"})
                return
            try:
                length = int(raw_len.strip())
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length header"})
                return
            if length < 0:
                self._send_json(400, {"error": "negative Content-Length"})
                return
            if length > max_body_bytes:
                self._send_json(413, {"error": f"payload too large (max {max_body_bytes} bytes)"})
                return
            raw = self.rfile.read(length)
            if len(raw) != length:
                self._send_json(400, {"error": "incomplete request body"})
                return
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                self._send_json(400, {"error": f"invalid json: {e}"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return
            code, res = server_ctx.handle_chat_completion(body)
            self._send_json(code, res)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Inkling 2 Mini Research-Injection & Context-Compaction Proxy")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--upstream", default=os.environ.get("INKLING_UPSTREAM", "http://127.0.0.1:8085"))
    ap.add_argument("--oracle", default=os.environ.get("GLACIER_ORACLE_URL", "http://127.0.0.1:5000"))
    ap.add_argument("--max-context-tokens", type=int, default=48000)
    ap.add_argument("--no-research", action="store_true")
    args = ap.parse_args()

    ctx = ResearchProxyServer(
        upstream_url=args.upstream,
        oracle_url=args.oracle,
        max_context_tokens=args.max_context_tokens,
        enable_research=not args.no_research,
    )
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(ctx))
    print(
        f"[Inkling2-ResearchLoop] Listening on http://{args.host}:{args.port} -> {args.upstream} "
        f"(indexed {ctx.stats['indexed_files']} workspace files)",
        flush=True,
    )
    httpd.serve_forever()


if __name__ == "__main__":
    main()
