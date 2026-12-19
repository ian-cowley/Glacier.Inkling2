# Glacier.Inkling2 Architecture

## Overview
`Glacier.Inkling2` provides tooling around `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`): 24 physical layers expanded into 48 logical layers (`0..5` prelude, `6..17` core pass 1, `18..23` epilogue, `24..35` core pass 2, `36..47` core pass 3), with 8 global full-attention layers and 40 sliding-window (`1024`-token) attention layers.

## Components
| File | Responsibility |
| :--- | :--- |
| `research_loop_proxy.py` | OpenAI-compatible HTTP proxy adding static prefix preservation, budget-aware context compaction, canonical workspace evidence retrieval, optional `Glacier.Oracle` lookup, and `reasoning_effort` routing. |
| `inner_loop_steering.py` | Builds GGUF v3 control vectors targeting logical passes 2 and 3 (`layers 24..47`) using mean-centered SVD on contrastive embedding pairs. |
| `curate_glacier_inkling_dataset.py` | Converts inline `<think>` and `<tool_call>` tags into native `reasoning_content` and structured `tool_calls` with balanced JSON parsing and full-conversation deduplication. |
| `post_train_inkling_lora.py` | Dataset auditor, Tinker SFT exporter (relative manifest paths), and selective LoRA trainer with `trust_remote_code=False` by default and completion-only `-100` label masking. |
| `eval_runner.py` | HTTP evaluation harness scoring deterministic assertions, latency, and throughput while preserving partial results on errors. |

## Security Boundaries
- Default server bind is `127.0.0.1` across proxy and launcher scripts.
- `research_loop_proxy.py` caps `POST` bodies at 4 MiB, rejects missing/negative/invalid `Content-Length`, validates JSON object schema and `max_tokens`, locks `self.stats`, and confines `WorkspaceResearchIndex` to canonical workspace paths excluding secret patterns.
- All `urllib` calls validate `http` / `https` schemes before connecting.
- `post_train_inkling_lora.py` refuses `trust_remote_code=True` unless an explicit commit SHA `--revision` is provided.
