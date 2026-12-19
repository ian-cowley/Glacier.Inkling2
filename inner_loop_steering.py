#!/usr/bin/env python3
"""
Inkling 2 Mini — Inner 3-Pass Loop Steering & Control Vector Builder
====================================================================

Exploits Inkling 2 Mini's unique looped-transformer architecture (`inkling2_loop`):
  - Physical layers: 24 (`0..23`)
  - Looped Core: physical layers `6..17` executed `3` times (`num_passes = 3`)
  - In `llama.cpp` (`src/models/inkling2-loop.cpp`), the 24 physical layers expand into
    48 distinct logical layer slots:
      * Logical `0..5`   : Prelude (6 layers)
      * Logical `6..17`  : Core Pass 1 (initial prompt comprehension)
      * Logical `18..23` : Epilogue (final decoding projection)
      * Logical `24..35` : Core Pass 2 (first iterative refinement pass via rank-64 ctrl gates)
      * Logical `36..47` : Core Pass 3 (final iterative refinement pass via rank-64 ctrl gates)

Why Pass-Targeted Inner-Loop Steering is novel:
  In a standard transformer, a control vector perturbs the single forward pass, risking
  distortion of basic comprehension or syntax. In Inkling 2 Mini, because `llama.cpp`
  indexes control-vector tensors `direction.<il>` by logical layer slot `il` (`1..47`),
  we can inject a research/domain steering vector EXCLUSIVELY into Pass 2 (`24..35`) and
  Pass 3 (`36..47`) — leaving Prelude (`0..5`), Pass 1 comprehension (`6..17`), and
  Epilogue (`18..23`) 100% untouched!

How this script builds a real GGUF control vector directly from Inkling 2 Mini's own
representation space (via `llama-server /embedding` or `token_embd` / contrastive hidden states):
  1. Queries a running `llama-server` (with `--embeddings` or `/v1/embeddings`) on the
     positive Glacier C#/.NET 10 + Epistemic Research statements vs negative anti-patterns.
  2. Computes the normalized mean-difference steering direction `v = normalize(mean(pos) - mean(neg))`
     in Inkling 2 Mini's native `n_embd = 2304` latent space (plus PCA-1 validation).
  3. Writes valid GGUF v3 control-vector files (`general.architecture = "inkling2_loop"`):
       - `glacier_pass23_cvec.gguf`: active ONLY on Pass 2 (`24..35`) & Pass 3 (`36..47`)
       - `glacier_pass3_only_cvec.gguf`: active ONLY on Pass 3 (`36..47`)
       - `glacier_all_core_cvec.gguf`: active across all 3 passes (`6..17`, `24..47`) for ablation
  4. Load directly into `llama-server` with:
       `--control-vector glacier_pass23_cvec.gguf --control-vector-layer-range 24 47`
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

# GGUF v3 constants
GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
ALIGNMENT = 32

N_EMBD = 2304
N_LOGICAL_LAYERS = 48

# Inkling 2 Mini logical layer map (from src/models/inkling2-loop.cpp)
PASS_RANGES = {
    "prelude": list(range(1, 6)),
    "pass1": list(range(6, 18)),
    "epilogue": list(range(18, 24)),
    "pass2": list(range(24, 36)),
    "pass3": list(range(36, 48)),
    "pass23": list(range(24, 48)),
    "all_core": list(range(6, 18)) + list(range(24, 48)),
}


def _validate_http_url(endpoint: str) -> None:
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported endpoint URL scheme (expected http/https): {endpoint!r}")


def fetch_embedding(endpoint: str, text: str) -> np.ndarray:
    _validate_http_url(endpoint)
    payload = json.dumps({"content": text}).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/embedding",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    # llama-server /embedding returns either [{"index":0,"embedding":[[...]]}] or {"embedding":[...]}
    if isinstance(data, list) and data:
        emb = data[0].get("embedding")
        if not isinstance(emb, list) or not emb:
            raise ValueError(f"Empty embedding response: {str(data)[:200]}")
        if isinstance(emb[0], list):
            vec = np.mean(np.array(emb, dtype=np.float32), axis=0)
        else:
            vec = np.array(emb, dtype=np.float32)
    elif isinstance(data, dict) and "embedding" in data:
        emb = data["embedding"]
        if not isinstance(emb, list) or not emb:
            raise ValueError(f"Empty embedding response: {str(data)[:200]}")
        vec = np.mean(np.array(emb, dtype=np.float32), axis=0) if isinstance(emb[0], list) else np.array(emb, dtype=np.float32)
    else:
        raise ValueError(f"Unexpected embedding response: {str(data)[:200]}")
    return vec.reshape(-1)


def _write_gguf_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def write_control_vector_gguf(out_path: Path, arch: str, layer_vectors: dict[int, np.ndarray]) -> None:
    """Write a valid GGUF v3 control-vector file compatible with llama.cpp --control-vector."""
    if not layer_vectors:
        raise ValueError("layer_vectors must be non-empty.")
    expected_dim: int | None = None
    validated: list[tuple[int, np.ndarray]] = []
    for il in sorted(layer_vectors.keys()):
        vec = np.ascontiguousarray(layer_vectors[il], dtype=np.float32).reshape(-1)
        if vec.size == 0:
            raise ValueError(f"Control vector for layer {il} is empty.")
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Control vector for layer {il} contains NaN or Inf values.")
        if expected_dim is None:
            expected_dim = int(vec.shape[0])
        elif int(vec.shape[0]) != expected_dim:
            raise ValueError(f"Mismatched vector dimension at layer {il}: expected {expected_dim}, got {vec.shape[0]}.")
        validated.append((il, vec))

    kv_entries = [("general.architecture", arch)]

    header = bytearray()
    header.extend(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(validated), len(kv_entries)))

    for k, v in kv_entries:
        _write_gguf_str(header, k)
        header.extend(struct.pack("<I", GGUF_TYPE_STRING))
        _write_gguf_str(header, v)

    # Tensor infos
    offset = 0
    tensor_blobs: list[bytes] = []
    for il, vec in validated:
        name = f"direction.{il}"
        _write_gguf_str(header, name)
        header.extend(struct.pack("<I", 1))  # n_dims = 1
        header.extend(struct.pack("<Q", vec.shape[0]))  # ne[0] = n_embd
        header.extend(struct.pack("<I", GGML_TYPE_F32))
        header.extend(struct.pack("<Q", offset))
        raw = vec.tobytes()
        tensor_blobs.append(raw)
        # Align each tensor to 32 bytes
        pad = (ALIGNMENT - (len(raw) % ALIGNMENT)) % ALIGNMENT
        offset += len(raw) + pad

    # Pad header to 32-byte alignment
    header_pad = (ALIGNMENT - (len(header) % ALIGNMENT)) % ALIGNMENT
    header.extend(b"\x00" * header_pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        for blob in tensor_blobs:
            f.write(blob)
            pad = (ALIGNMENT - (len(blob) % ALIGNMENT)) % ALIGNMENT
            if pad:
                f.write(b"\x00" * pad)


def compute_contrastive_direction(pos_vecs: list[np.ndarray], neg_vecs: list[np.ndarray]) -> tuple[np.ndarray, float]:
    if not pos_vecs or not neg_vecs:
        raise ValueError("pos_vecs and neg_vecs must be non-empty.")
    if len(pos_vecs) != len(neg_vecs):
        raise ValueError(f"pos_vecs ({len(pos_vecs)}) and neg_vecs ({len(neg_vecs)}) must have equal length.")
    pos_mat = np.stack(pos_vecs, axis=0)
    neg_mat = np.stack(neg_vecs, axis=0)
    diffs = pos_mat - neg_mat
    # First principal component via mean-centered SVD + sign-align with mean difference
    mean_diff = np.mean(diffs, axis=0)
    centered = diffs - mean_diff
    if centered.shape[0] >= 2 and float(np.linalg.norm(centered)) > 1e-12:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0]
        if float(np.dot(direction, mean_diff)) < 0:
            direction = -direction
    else:
        direction = mean_diff
    norm = float(np.linalg.norm(direction)) + 1e-12
    direction = (direction / norm).astype(np.float32)
    sep = float(np.mean(pos_mat @ direction) - np.mean(neg_mat @ direction))
    return direction, sep


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Pass-Targeted Inner-Loop Control Vectors for Inkling 2 Mini")
    ap.add_argument("--endpoint", required=True, help="Running llama-server URL with --embeddings enabled")
    ap.add_argument("--pos", default=str(Path(__file__).resolve().parent / "data" / "cvec_glacier_positive.txt"))
    ap.add_argument("--neg", default=str(Path(__file__).resolve().parent / "data" / "cvec_glacier_negative.txt"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "adapters"))
    ap.add_argument("--scale", type=float, default=0.35, help="Base steering magnitude (safe range: 0.15..0.60)")
    args = ap.parse_args()

    pos_lines = [l.strip() for l in Path(args.pos).read_text(encoding="utf-8").splitlines() if l.strip()]
    neg_lines = [l.strip() for l in Path(args.neg).read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(pos_lines) != len(neg_lines):
        print(f"[InnerLoop] Warning: unequal prompt counts (pos={len(pos_lines)}, neg={len(neg_lines)}); truncating to min.", file=sys.stderr, flush=True)
    if not np.isfinite(args.scale) or args.scale <= 0:
        raise ValueError(f"--scale must be a positive finite float (got {args.scale}).")
    n = min(len(pos_lines), len(neg_lines))

    print(f"[InnerLoop] Extracting {n} contrastive representation pairs from {args.endpoint}...", flush=True)
    pos_vecs = [fetch_embedding(args.endpoint, txt) for txt in pos_lines[:n]]
    neg_vecs = [fetch_embedding(args.endpoint, txt) for txt in neg_lines[:n]]

    direction, sep = compute_contrastive_direction(pos_vecs, neg_vecs)
    print(f"[InnerLoop] Extracted direction dim={direction.shape[0]} | contrastive_separation={sep:.4f}", flush=True)

    out_dir = Path(args.out_dir)
    # Build 3 ablation variants: Pass 2+3 only, Pass 3 only, and All Core passes
    for tag, active_layers in [
        ("glacier_pass23_cvec.gguf", PASS_RANGES["pass23"]),
        ("glacier_pass3_only_cvec.gguf", PASS_RANGES["pass3"]),
        ("glacier_all_core_cvec.gguf", PASS_RANGES["all_core"]),
    ]:
        # Gentle ramp across the target pass layers so transitions stay smooth
        layer_map: dict[int, np.ndarray] = {}
        active_set = set(active_layers)
        for il in range(1, N_LOGICAL_LAYERS):
            if il in active_set:
                # Tapered bell weight across active pass layers
                pos_idx = active_layers.index(il)
                w = 0.7 + 0.3 * np.sin(np.pi * (pos_idx + 1) / (len(active_layers) + 1))
                layer_map[il] = (direction * (args.scale * float(w))).astype(np.float32)
            else:
                layer_map[il] = np.zeros_like(direction, dtype=np.float32)
        out_file = out_dir / tag
        write_control_vector_gguf(out_file, "inkling2_loop", layer_map)
        print(f"  Wrote {out_file} ({len(active_layers)} active logical layers, {out_file.stat().st_size // 1024} KB)", flush=True)


if __name__ == "__main__":
    main()
