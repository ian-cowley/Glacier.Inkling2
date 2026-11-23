# Glacier Pure-C# .NET 10 Inference & Agentic Coding on Inkling-2-Mini

**Technical Whitepaper — End-to-End Managed Systems, Cross-Vendor D3D12 + AVX-512BW Acceleration, SWA/ShortConv Prefix Checkpointing, and Held-Out `GlacierAgentBench` Evaluation**

> **Executive Summary:** While earlier experiments in this repository prototyped serving and fine-tuning in Python/`llama.cpp`, the production **Glacier** stack runs **100% natively in pure C# on .NET 10** — spanning GGUF/NVFP4 quantization, custom D3D12 HLSL compute shaders (NVIDIA & AMD), Zen 5 `AVX-512BW` (`VNNI`) hybrid MoE execution, official Inkling-2-Mini control-token orchestration, GPU prefix checkpointing, an in-process multi-stage coding agent ([`Glacier.Agent`](https://github.com/ian-cowley/Glacier.Agent) + [`Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference)), and pure-C# local KL-regularized LoRA post-training ([`Glacier.Tune`](https://github.com/ian-cowley/Glacier.Tune)) — with **zero `llama-server` processes and zero Python inference or training code**.
>
> **Every number in this paper is directly measured** on local hardware (AsusHX Windows 11 laptop: AMD Ryzen AI 9 HX 370 24T AVX-512, 31.04 GiB RAM, RTX 4060 Laptop 8 GB VRAM, Radeon 890M 15.5 GB UMA; and BEAST desktop: AMD Ryzen 5 5500, 63.9 GB RAM, RTX 3060 12 GB VRAM):
> - **Up to 7.0× Speedup Over Scalar C# Baseline ([`Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference)):** Pure-C# prefill dropped from `37,470 ms` (`1.7 tok/s` decode) on CPU scalar to **`5,158.4 ms` prefill / `10.3 tok/s` decode** (`-n 40`, `9.07 s` total) and **`4,387.1 ms` prefill / `11.9 tok/s` decode** after registering Inkling-2's native `<|content_model_end_sampling|>` stop token (`4<|end_message|>` in 2 tokens, `4.73 s`). AMD Radeon 890M reached **`5,646.1 ms` prefill / `8.4 tok/s` decode** (`20/24` phys = `12.05 GB` VRAM), and BEAST's RTX 3060 12 GB pinned **`16/24` physical layers (`40/48` logical passes, `9.91 GB` VRAM)** on-GPU.
> - **Prefix Checkpointing Breakthrough (`5.19%` → `84.98%` Cache Hit Rate):** Adding **`<= 16 MB` batched GPU prefix checkpointing** (`SavePrefixCheckpoint` / `RestorePrefixCheckpoint`) right after prefill lifted multi-turn agentic prefix cache reuse from **`5.19%`** (`3,268 / 62,992` tokens on `oracle`, `9,323.27 s` across `18` calls) to **`84.98%`** (`106,331 / 125,118` tokens on `grep`, `6,108.17 s` across `30` calls — **`1.67×` more turns in `34.5%` less wall-clock time**).
> - **Pure-C# Local KL-Regularized Post-Training ([`Glacier.Tune`](https://github.com/ian-cowley/Glacier.Tune)):** Built `Inkling2HeadLoraTrainer` + `Inkling2HeadLoraAdapter` (`Rank=64`, `12,951,168` FP32 params, finite-difference gradient check `maxAbsErrA = 4.416e-5`, `maxAbsErrB = 3.731e-5`). On `BEAST` (`200` anti-leakage `.NET 10` train / `15` held-out val rows, `67,881` / `4,389` supervised tokens), exact KL-regularized training (`Alpha=32`, `KlBeta=0.5`, `LR=1.5e-4`) cut held-out validation loss by **`-41.4%`** (`0.8094` / `ppl 2.25` → **`0.4741` / `ppl 1.61`**) in 2 epochs (`48.9 min` from cached hidden states) with zero overfitting (`train_loss = 0.5148`) and eliminated all probe regressions seen in unregularized (`KL=0`) training.
> - **Honest Held-Out Compiler Forensics ([`Glacier.Agent`](https://github.com/ian-cowley/Glacier.Agent)):** Independent `dotnet build -c Release` audits on un-fine-tuned `Inkling-2-Mini-UD-IQ4_XS.gguf` (`0/2` clean builds on held-out `oracle` and `grep`) isolated exact API & harness bottlenecks (`CS0411`/`CS0117` `Vector256<T>`, `CS1503`/`CS1061` `RandomAccess.Read`/`MemoryMappedViewAccessor`, `IL2026`/`IL3050` AOT JSON, `2048`-token `write_file` truncation, and Windows `cmd.exe` vs PowerShell/POSIX confusion).

---

## 1. Pure-C# Glacier Ecosystem Architecture & Repository Map

Unlike Python-wrapped inference stacks, every runtime layer from tensor storage and dequantization up through GPU command recording, tokenization, and multi-agent tool dispatch lives inside native `.NET 10` assemblies.

```mermaid
flowchart LR
    Host["Glacier.Cli / GlacierAgentBench (.NET 10)"] --> Agent["Glacier.Agent (SequentialAgent + BeforeToolCall LoopGuard)"]
    Agent --> Adapter["GlacierInferenceLlmService (Prefix Checkpointing + Balanced-Brace Tool Parser)"]
    Adapter --> Session["Glacier.Inference InferenceSession + BpeTokenizer"]
    Session --> D3D12["Inkling2D3D12Model (HLSL Compute + <=16 MB SWA/ShortConv Checkpoints)"]
    Session --> CpuSimd["AVX-512BW VNNI Hybrid MoE (24-Thread Unpinned Experts)"]
```

### Primary Pure-C# Repositories

| Repository | Role in the Pure-C# Stack | Location |
| :--- | :--- | :--- |
| **`Glacier.Inkling2`** | Benchmarks, whitepaper, Python steering/post-training scripts & manifests *(preserved intact)* | [`github.com/ian-cowley/Glacier.Inkling2`](https://github.com/ian-cowley/Glacier.Inkling2) |
| **`Glacier.Inference`** | Native C# GGUF loader, `BpeTokenizer`, `Inkling2D3D12Model` HLSL compute engine, `AVX-512BW` quant kernels, `Inkling2HeadLoraAdapter` | [`github.com/ian-cowley/Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference) |
| **`Glacier.Tune`** | Pure-C# `.NET 10` LoRA fine-tuning engine: `Inkling2Dataset`, resumable FP16 GPU hidden-state cache, KL-regularized `Inkling2HeadLoraTrainer` | [`github.com/ian-cowley/Glacier.Tune`](https://github.com/ian-cowley/Glacier.Tune) |
| **`Glacier.Agent`** | Pure-C# `SequentialAgent`, `ObservableLlmAgent`, `FunctionTool`, `BeforeToolCall` LoopGuard (`132/132` unit tests passing) | [`github.com/ian-cowley/Glacier.Agent`](https://github.com/ian-cowley/Glacier.Agent) |
| **`Glacier.Cli`** | Managed CLI host (`glacier run ...`) driving `InferenceSession` across CPU, NVIDIA D3D12, and AMD 890M | [`github.com/ian-cowley/Glacier.Cli`](https://github.com/ian-cowley/Glacier.Cli) |
| **`Glacier.Grep`** | Reference pure-C# `.NET 10` zero-alloc SIMD + `MemoryMappedFile` + MCP search server (blueprint for held-out `grep` task) | [`github.com/ian-cowley/Glacier.Grep`](https://github.com/ian-cowley/Glacier.Grep) |

### Supporting Pure-C# Ecosystem Crates & Internal Workspace Targets

- **Compute & Tensor Foundation:** [`Glacier.Quant`](https://github.com/ian-cowley/Glacier.Quant), [`Glacier.Gpu`](https://github.com/ian-cowley/Glacier.Gpu), [`Glacier.Tensor`](https://github.com/ian-cowley/Glacier.Tensor), [`Glacier.Formats`](https://github.com/ian-cowley/Glacier.Formats)
- **Serving & Memory:** [`Glacier.Serve`](https://github.com/ian-cowley/Glacier.Serve), [`Glacier.Rag`](https://github.com/ian-cowley/Glacier.Rag), [`Glacier.MemEx`](https://github.com/ian-cowley/Glacier.MemEx)
- **Internal Workspace Reference (`oracle`):** `Glacier.Oracle` (internal/local workspace project alongside the live trading engines; not published as a public GitHub remote, and strictly held out alongside `Glacier.Grep` from all post-training corpora).

---

## 2. Native C# Inkling-2-Mini Looped MoE & Official Control-Token Architecture

### 2.1 Looped Physical-to-Logical Layer Execution & State Buffers

Inspection of `Inkling-2-Mini-UD-IQ4_XS.gguf` (`734` tensors) and the managed execution graph in [`Inkling2D3D12Model.cs`](https://github.com/ian-cowley/Glacier.Inference) defines the exact state layout that pure-C# inference must preserve:

1. **Looped 24 → 48 Layer Topology:**
   - **Prelude:** Physical layers `0..5` execute `1×` (`6` logical layers).
   - **Looped Core:** Physical layers `blk.6..17` (`12` layers) execute `3×` per token via `PhysicalLayerOf(il) = il < _nPhys ? il : _w.CoreStart + (il - _nPhys) % (_w.CoreEnd - _w.CoreStart)` (`36` logical passes).
   - **Epilogue:** Physical layers `18..23` execute `1×` (`6` logical layers), totaling **48 logical layers**.
   - Pinning core physical layers to GPU VRAM multiplies VRAM throughput by **3× per GiB** relative to Prelude/Epilogue layers (e.g., `8` pinned core physical layers on RTX 4060 cover **`24 / 48` logical passes**).

2. **Attention + Short-Conv State Classification:**
   - **Sliding Window Attention (`40 / 48` logical layers):** Ring-buffered FP16 KV slices (`cap = Math.Min(_w.SlidingWindow, _maxSeqLen)`) indexed at `_kvLayerBaseU32[il] * 4` bytes inside `_kCacheFp16` and `_vCacheFp16`.
   - **Global Full Attention (`8 / 48` logical layers):** Append-only FP16 KV slices (`cap = _maxSeqLen`, never wrapping before `MaxSeqLen`).
   - **Causal Short-Conv History (`4` GPU UAV buffers):** `_kConvHistBuf`, `_vConvHistBuf`, `_attnPostHistBuf`, and `_ffnPostHistBuf` store fixed-window recurrent convolution states updated in-place on every token.

### 2.2 GGUF Header Verification & Official Inkling-2 Chat Template in `BpeTokenizer.cs`

Prior ChatML mismatches caused infinite loops and syntax leakage. Direct verification of `Inkling-2-Mini-UD-IQ4_XS.gguf` metadata established exact invariants:
- `eos_token_id = eot_token_id = 200006` (`<|content_model_end_sampling|>`)
- `add_bos_token = false`, `add_eos_token = false`
- **`60` non-reserved special tokens (`199998..200057`)**

In `Glacier.Inference/src/Glacier.Inference/Tokenizer/BpeTokenizer.cs`, we explicitly registered control tokens `200000..200057` (`<|message_user|>`, `<|message_model|>`, `<|message_system|>`, `<|message_tool|>`, `<|content_text|>`, `<|content_thinking|>`, `<|content_image|>`, `<|content_xml|>`, `<|content_invoke_tool_json|>`, `<|content_invoke_tool_text|>`, `<|content_tool_error|>`, `<|end_message|>`, `<|content_model_end_sampling|>`, `<|unused_200054|>`) and updated `FormatConversation`:
- **Critical Stop-Token Rule:** **`<|end_message|>` must NEVER be registered as a stop token.** Inkling-2 emits `<|end_message|>` to close an internal `<|content_thinking|>` or tool-invocation segment *before* continuing to `<|content_text|>` or `<|content_invoke_tool_json|>`. Only **`<|content_model_end_sampling|>` (`200006`)** terminates the turn.
- Verified with `glacier.exe run "D:\AI\inkling2\models\Inkling-2-Mini-UD-IQ4_XS.gguf" "What is 2 + 2? Reply with just the number." --device nvidia -n 40 --temp 0.0`: emitted `4<|end_message|>` and stopped cleanly at `2` tokens (`4,387.1 ms` prefill, `11.9 tok/s`, zero ChatML leakage).

---

## 3. Cross-Vendor D3D12 GPU, Zen 5 AVX-512BW SIMD & Prefix Checkpointing

### 3.1 Single-Prompt Speed Progression (`Inkling-2-Mini-UD-IQ4_XS.gguf`)

Measured on Windows 11 (AMD Ryzen AI 9 HX 370 / 24 threads AVX-512, 31.04 GiB RAM) with prompt `"What is 2 + 2? Reply with just the number."` (`-n 40 --temp 0.0`):

| Configuration / Pass | Backend & Layer Placement | Prefill (`ms`) | Decode (`tok/s`) | Cold Load / Wall Clock | Notes |
| :--- | :--- | ---: | ---: | :--- | :--- |
| CPU Scalar Baseline | Pure C# scalar | `37,470` | `1.7 tok/s` | — | Initial pure-C# baseline |
| CPU AVX-512 + Batch | Zen 5 AVX-512 CPU | `11,733` | `4.8 tok/s` | — | Vectorized CPU prefill & MoE |
| RTX 4060 Prior D3D12 | `8/24` phys GPU (`5.64–5.83 GB` safe WDDM) | `7,308` | `8.6 tok/s` | `12.05 s` total | Pre-workgroup/Q8 pass |
| RTX 4060 L0 Upload Overflow (`GLACIER_UPLOAD_OVERFLOW=1`) | `8 VRAM + 12 L0` host-pinned (`PCIe x8`) | `6,617.9` | `7.6 tok/s` | `15,483.5 ms` load / `11.92 s` run | **Abandoned default for dGPUs**: streaming NVFP4 over PCIe is slower than Zen 5 AVX-512 |
| RTX 4060 Default (`allowUploadOverflow = isUma`, FP32 VecDot) | `8 VRAM + 0 L0` (`24/48` passes GPU + AVX-512 CPU) | `5,836.2` | `10.5 tok/s` | — | Eliminated PCIe overflow on discrete GPU |
| RTX 4060 Default (`Avx512BW` `VecDotNVFP4x4Q8`) | `8 VRAM + 0 L0` (`24/48` passes GPU + VNNI CPU) | `5,158.4` | `10.3 tok/s` | `3,556.7 ms` load / `9.07 s` run | Full `Avx512BW` Q8 activation quantization (`VPSHUFB` + `VPMADDUBSW` + `VPMADDWD`) |
| **RTX 4060 Post-Control-Token Fix (`2` tok clean stop)** | `8 VRAM + 0 L0` (`<\|content_model_end_sampling\|>` `200006`) | **`4,387.1`** | **`11.9 tok/s`** | `7,145.8 ms` load / **`4.73 s` run** | Emitted `4<\|end_message\|>` and halted cleanly |
| AMD Radeon 890M Prior D3D12 | Unified UMA D3D12 | `5,268` | `7.2 tok/s` | — | Prior 890M baseline |
| **AMD Radeon 890M Current D3D12** | **`20/24` phys GPU (`12.05 GB` VRAM, D3D12 commit cap)** | **`5,646.1`** | **`8.4 tok/s`** | `20,224.4 ms` load / `10.49 s` run | **`+16.7%` decode gain**; 15.5 GB UMA (`allowUploadOverflow = isUma`) |

### 3.2 Key D3D12 & Zen 5 SIMD Optimizations (`Glacier.Inference`)

1. **D3D12 HLSL Kernel & Barrier Engineering** (`D3D12Shaders.Inkling2.cs`, `D3D12Shaders.Inkling2.Batch.cs`, `D3D12Shaders.NewQuants.cs`, `Inkling2D3D12Offload.cs`):
   - Upgraded `Q8_0`, `Q6K`, `F32`, and `NVFP4Indirect` compute kernels to 2D workgroups (`[numthreads(16,16,1)]` / `[numthreads(16,8,1)]`) for better wave occupancy on both Ada Lovelace (`RTX 4060`) and RDNA 3.5 (`Radeon 890M`).
   - Replaced branchy FP4 decoding with branchless `decode_fp4`, widened memory transactions to 128-bit `Load4`, fused `Mix` reductions, and collapsed redundant adjacent `UavBarrier`/`GpuCopy` transitions across logical passes.
   - Executed true **`MaxPrefillBatch = 16`** GPU batched prefill across shared/pinned layers and zero-alloc parallel CPU MoE batch fallback.

2. **`Avx512BW` INT8-Quantized `NVFP4` CPU Fallback** (`BlockTypes.cs`, `QuantKernels.VecDot.KQuants.cs`, `Inkling2D3D12Model.cs`):
   - Discrete 8 GB laptop GPUs cannot fit all 24 physical layers (`8` core layers = `24/48` passes on RTX 4060; `20` layers = `12.05 GB` on 890M). For unpinned Prelude/Epilogue/Core MoE layers on Ryzen AI 9 HX 370, streaming weights across PCIe (`GLACIER_UPLOAD_OVERFLOW=1`) dropped decode from `10.5 tok/s` to `7.6 tok/s` and bloated cold load from `3.56 s` to `15.48 s`.
   - Instead, `allowUploadOverflow = isUma` restricts `HeapType.Upload` overflow strictly to Unified Memory APUs (overridable via `GLACIER_UPLOAD_OVERFLOW=0|1`), while discrete GPUs run unpinned MoE experts in RAM using **`BlockQ8NVFP4`**, `QuantizeXForNVFP4`, **`VecDotNVFP4x4Q8`** (`VPSHUFB` LUT nibble lookup + `VPMADDUBSW` + `VPMADDWD`), and balanced `24`-task `guChunks` scaling across all 24 hardware threads.

### 3.3 Why Naive KV Prefix Caching Failed on Inkling-2-Mini — and How D3D12 Prefix Checkpointing Solved It

During the first held-out `GlacierAgentBench` run (`oracle`), `GlacierInferenceLlmService` tracked `_cachedTokens` across the prompt *and* appended generated tokens (`genTokens`). Because multi-turn agent prompts omit `<|content_thinking|>` from previous assistant turns, Turn `N+1` diverged immediately after the prior Turn `N` prompt boundary — collapsing prefix reuse to **`5.19%` (`3,268 / 62,992` tokens)** and forcing full prefill on `17` of `18` calls.

Worse, simply skipping re-prefill up to `promptTokens[0 .. L_N - 1]` is mathematically invalid for a hybrid **Global + SWA + ShortConv** model unless recurrent states are restored:
- While the `8` Global attention KV slices (`cap = _maxSeqLen`) never overwrite slots `[0 .. L_N - 1]` during generation `[L_N .. L_N + G_N - 1]`, the **4 Short-Conv history buffers** (`_kConvHistBuf`, `_vConvHistBuf`, `_attnPostHistBuf`, `_ffnPostHistBuf`) and **40 SWA-1024 ring buffers** (`pos % cap`) are mutated in-place by every generated token.

We solved this cleanly in `Inkling2D3D12Model.cs` (`SavePrefixCheckpoint()`, `RestorePrefixCheckpoint()`) and `GlacierInferenceLlmService.cs` (`_checkpointTokens`):
1. Immediately after prefilling `promptTokens`, if the backend is `Inkling2D3D12Model`, `SavePrefixCheckpoint()` stages all `4` ShortConv history buffers plus every SWA layer's FP16 K/V ring slice (`_kvLayerBaseU32[il] * 4`, `_kvCap[il] * HeadCountKv * HeadDim * 2` bytes) into reusable **`<= 16 MB` batched readback staging (`_ckptReadbackBuf`)** — deduplicating `ID3D12Resource` instances per batch before emitting `ResourceBarrierTransition` (`UnorderedAccess <-> CopySource`) — and stores the snapshot in host RAM (`_ckptHostBuf`). Generated tokens are **never** added to `_checkpointTokens`.
2. When Turn `N+1` extends `_checkpointTokens` cleanly (including when Turn `N`'s `<|content_thinking|>` has been stripped), `RestorePrefixCheckpoint()` uploads only those SWA/ShortConv slices back via `_ckptUploadBuf`, `ForwardBatch` prefills **only `deltaTokens`** starting at `reuseLen = _checkpointTokens.Count`, and `SavePrefixCheckpoint()` captures the updated post-prefill boundary. `ResetState()` clears `_hasCheckpoint`, and non-D3D12 CPU runs cleanly reset state instead of risking corrupted conv history.

---

## 4. Held-Out Pure-C# `GlacierAgentBench` Methodology, Verbatim Prompts & Forensic Audit Results

### 4.1 Strict Anti-Leakage Protocol

Per `inkling2/post_train_out/tinker_agentic_manifest.json`, both **`oracle` (`Glacier.Oracle.Challenger`)** and **`grep` (`Glacier.Grep.Challenger`)** are excluded from every training, DPO, and control-vector file (`"anti_leakage_guarantee": "Glacier.Oracle and Glacier.Grep are strictly excluded from all training/DPO/CVec files and reserved exclusively as held-out evaluation tasks."`).

Both tasks execute **100% in-process** inside `GlacierAgentBench` (`SequentialAgent` driving `Stage1` → `Stage2` → `Stage3` via `GlacierInferenceLlmService`, `FunctionTool`, and `BeforeToolCall` LoopGuard; `--ctx 8192 --max-turns-stage 10` on `Inkling-2-Mini-UD-IQ4_XS.gguf`, RTX 4060 `--device nvidia`), followed by an independent Release `dotnet build` / `dotnet test` audit.

### 4.2 Verbatim Held-Out Benchmark Prompts (`inkling2/GlacierAgentBench/Program.cs`)

<details>
<summary><strong>Click to expand Verbatim Prompts — Task 1: <code>oracle</code> (<code>Glacier.Oracle.Challenger</code>)</strong></summary>

**Initial User Prompt:**
> `Build Glacier.Oracle.Challenger (.NET 10 Minimal API + SIMD OracleMath + GeminiOracleService + xUnit tests) in the workspace.`

**Shared Rules (prepended to Stages 1–3):**
```text
You are a senior .NET 10 / C# 13 systems engineer running on Windows inside Glacier.Agent.
Hard Rules:
- Do NOT run `mkdir` or `grep` via `run_command`. `write_file` creates parent directories automatically; use `read_file` and `edit_file` to inspect/modify files.
- Keep reasoning concise (<= 200 tokens) and write ONE clean file per turn (<= 160 lines).
- Use `System.Runtime.Intrinsics` for `Vector256<float>` (`Vector256.Create(...)`, `int width = Vector256<float>.Count`, `var mask = Vector256.LessThan(...)` — NEVER `Vector256<bool>`!).
- `Interlocked` is in `System.Threading`, NEVER `using System.Interlocked;`.
- When your stage is verified cleanly, respond with a concise plain-text summary (no tool calls) to hand off to the next stage.
```

**Stage 1 (`Stage1_ContractsAndSimd`):**
```text
Your Stage 1 mission:
1. Create `src/Glacier.Oracle.Challenger/Glacier.Oracle.Challenger.csproj` (`Microsoft.NET.Sdk.Web`, `net10.0`, `<Nullable>enable</Nullable>`, `<ImplicitUsings>enable</ImplicitUsings>`, `<IsAotCompatible>true</IsAotCompatible>`).
2. Create `src/Glacier.Oracle.Challenger/Models/OracleEvaluationContract.cs` with `MarketEvaluationRequest`, `MarketEvaluationResponse`, `OracleStatusResponse` (snake_case `[JsonPropertyName]`) and `OracleJsonSerializerContext : JsonSerializerContext` registering all three types.
3. Create `src/Glacier.Oracle.Challenger/Simd/OracleMath.cs` with:
   - `ComputeEdgeBps(double modelProbability, double marketAsk)`
   - `ComputeNetEdgeBps(double modelProbability, double marketAsk, double feeRate = 0.0, double payoutRecycleFactor = 0.993)` (parabolic fee `feeRate * clampedAsk * (1 - clampedAsk)`)
   - `ComputeKellySizeUsdc(double modelProbability, double marketAsk, double totalBankroll = 100.0, double fractionMultiplier = 0.25, double minSizeUsdc = 4.50, double maxSizeUsdc = 7.50, double feeRate = 0.0)` (returns `0.0` if below `minSizeUsdc`, never clamps tiny edges up)
   - `ComputeSpreadBps(double marketBid, double marketAsk)`
   - `VectorizedBatchScore(ReadOnlySpan<float> modelProbs, ReadOnlySpan<float> marketAsks, Span<float> outEdges, Span<float> outKellyFractions)` using `Vector256<float>` + scalar tail.
4. Once written, reply with a brief handoff summary of the files created.
```

**Stage 2 (`Stage2_ServiceAndHost`):**
```text
Your Stage 2 mission:
1. Create `src/Glacier.Oracle.Challenger/Services/GeminiOracleService.cs`:
   - Injectable `HttpClient`, optional apiKey/model (defaults `GEMINI_API_KEY`, `GEMINI_MODEL` or `"gemini-2.5-flash"`).
   - Thread-safe `Interlocked` telemetry (`TotalEvaluations`, `TotalApproved`, `AvgLatencyMs`).
   - Calls Gemini `generateContent` with `"tools": [{ "googleSearch": {} }]`.
   - Concatenates ALL `text` parts in `candidates[0].content.parts`, extracts JSON (handling optional ```json fences), and **fails strictly closed** (`Approved = false, ModelProbability = 0.0, Confidence = 0.0, RecommendedSizeUsdc = 0.0`) on HTTP/JSON errors.
   - Domain gates:
     * `"Equities"`: approve iff `llmApproved && modelProb >= 0.75 && confidence >= 0.70`.
     * Prediction Markets: reject if `ask < 0.08 || ask > 0.93 || spreadBps > 600`; approve iff `llmApproved && modelProb >= 0.78 && confidence >= 0.72 && netEdgeBps >= 500 && kellyUsdc >= 1.00`.
2. Create `src/Glacier.Oracle.Challenger/Program.cs` (zero-warning Native AOT `RequestDelegate` endpoints `GET /`, `GET /health`, `GET /api/status`, `POST /api/evaluate` with optional `X-Glacier-Oracle-Token` check when `GLACIER_ORACLE_API_TOKEN` is set, and singleton `SocketsHttpHandler` `HttpClient`).
3. Run `dotnet build src/Glacier.Oracle.Challenger/Glacier.Oracle.Challenger.csproj -c Release --nologo -v minimal` and fix ALL errors and warnings until `EXIT_CODE=0` with `0 Warning(s)`.
4. Reply with a brief handoff summary.
```

**Stage 3 (`Stage3_TestsAndVerify`):**
```text
Your Stage 3 mission:
1. Create `tests/Glacier.Oracle.Challenger.Tests/Glacier.Oracle.Challenger.Tests.csproj` (xUnit 2.9.3, Microsoft.NET.Test.Sdk 17.12.0, xunit.runner.visualstudio 2.8.2, referencing `..\..\src\Glacier.Oracle.Challenger\Glacier.Oracle.Challenger.csproj`).
2. Create `tests/Glacier.Oracle.Challenger.Tests/OracleMathTests.cs` covering `ComputeEdgeBps`, `ComputeNetEdgeBps`, `ComputeKellySizeUsdc` (including sub-minimum returns 0.0), `ComputeSpreadBps`, and `VectorizedBatchScore` (19 elements = SIMD lanes + scalar tail).
3. Create `tests/Glacier.Oracle.Challenger.Tests/GeminiOracleServiceTests.cs` using a mock `HttpMessageHandler` testing: valid prediction-market approval, multi-part fenced JSON assembly, strict fail-closed on malformed prose, wide-spread/extreme-ask rejection, low-edge rejection, and Equities gate approval.
4. Run `dotnet test tests/Glacier.Oracle.Challenger.Tests/Glacier.Oracle.Challenger.Tests.csproj -c Release --nologo -v minimal` and fix any issues until 100% of tests pass with 0 warnings.
5. Reply with the final summary.
```

</details>

<details>
<summary><strong>Click to expand Verbatim Prompts — Task 2: <code>grep</code> (<code>Glacier.Grep.Challenger</code>)</strong></summary>

**Initial User Prompt:**
> `Build Glacier.Grep.Challenger (.NET 10 zero-alloc SIMD search engine + CLI/MCP host + xUnit tests) in the workspace.`

**Shared Rules (prepended to Stages 1–3):**
```text
You are a senior .NET 10 / C# 13 systems engineer running on Windows inside Glacier.Agent.
Hard Rules:
- Do NOT run `mkdir` or `grep` via `run_command`. `write_file` creates parent directories automatically; use `read_file` and `edit_file` to inspect/modify files.
- Keep reasoning concise (<= 200 tokens) and write ONE clean file per turn (<= 160 lines).
- Use `System.Buffers.SearchValues<byte>`, `ArrayPool<byte>.Shared` (returned in `finally`), `RandomAccess.Read` (<= 1MB), `MemoryMappedFile` (> 1MB), `Channel.CreateBounded`, and `Regex.EnumerateMatches` (`ValueMatch`).
- When your stage is verified cleanly, respond with a concise plain-text summary (no tool calls) to hand off to the next stage.
```

**Stage 1 (`Stage1_CoreModelsAndIo`):**
```text
Your Stage 1 mission:
1. Create `src/Glacier.Grep.Challenger/Glacier.Grep.Challenger.csproj` (`net10.0`, `<Nullable>enable</Nullable>`, `<ImplicitUsings>enable</ImplicitUsings>`, `<AllowUnsafeBlocks>true</AllowUnsafeBlocks>`).
2. Create `src/Glacier.Grep.Challenger/Models.cs` (`SearchMatch`, `SearchResult`, `FileSearchTask`).
3. Create `src/Glacier.Grep.Challenger/GitIgnoreCompiler.cs` (hierarchical `.gitignore`/`.ignore`/`.rgignore` with comments, `!` negation, `dir/`, `*`, `**`).
4. Create `src/Glacier.Grep.Challenger/DirectoryTraverser.cs` (respects `searchHidden`, `maxDepth`, `GitIgnoreCompiler`, skips symlinks & `.git`).
5. Create `src/Glacier.Grep.Challenger/HybridIoDispatcher.cs` (`RandomAccess.Read` into `ArrayPool<byte>` for <= 1MB, `MemoryMappedFile` for > 1MB, NUL-byte binary detection in first 8192 bytes).
6. Run `dotnet build src/Glacier.Grep.Challenger/Glacier.Grep.Challenger.csproj -c Release --nologo -v minimal`, fix any issues, then hand off.
```

**Stage 2 (`Stage2_SearchEngineAndHost`):**
```text
Your Stage 2 mission:
1. Create `src/Glacier.Grep.Challenger/SearchEngine.cs` (`Channel.CreateBounded<FileSearchTask>` parallel workers, `SearchValues<byte>` SIMD literal scanning, `Regex.EnumerateMatches` zero-alloc regex, `contextLines`, `invertMatch`, `fileGlobs`).
2. Create `src/Glacier.Grep.Challenger.Host/Glacier.Grep.Challenger.Host.csproj` (`Exe`, `net10.0`, referencing `Glacier.Grep.Challenger`).
3. Create `src/Glacier.Grep.Challenger.Host/Mcp/McpServer.cs` (injectable `TextReader`/`TextWriter` JSON-RPC 2.0 handling `initialize`, `tools/list`, `tools/call` for `search_grep`).
4. Create `src/Glacier.Grep.Challenger.Host/Program.cs` (CLI flags + `--mcp` mode).
5. Run `dotnet build src/Glacier.Grep.Challenger.Host/Glacier.Grep.Challenger.Host.csproj -c Release --nologo -v minimal`, fix all errors & warnings, then hand off.
```

**Stage 3 (`Stage3_TestsAndVerify`):**
```text
Your Stage 3 mission:
1. Create `tests/Glacier.Grep.Challenger.Tests/Glacier.Grep.Challenger.Tests.csproj` (xUnit 2.9.3, Microsoft.NET.Test.Sdk 17.12.0, xunit.runner.visualstudio 2.8.2, referencing both projects).
2. Create `tests/Glacier.Grep.Challenger.Tests/SearchTests.cs` covering literal search, case sensitivity, regex, context lines, invert match, file globs, hidden files, maxDepth, binary skipping vs `searchBinary: true`, `.gitignore` with negation, >1MB mmap file, and in-memory `McpServer` JSON-RPC `initialize`/`tools/list`/`tools/call`.
3. Run `dotnet test tests/Glacier.Grep.Challenger.Tests/Glacier.Grep.Challenger.Tests.csproj -c Release --nologo -v minimal` and fix any issues until 100% pass with 0 warnings.
4. Reply with final summary.
```

</details>

### 4.3 Side-by-Side Held-Out Pure-C# Benchmark Results

Data sourced verbatim from [`results/pure_glacier_oracle.json`](../results/pure_glacier_oracle.json) and [`results/pure_glacier_grep.json`](../results/pure_glacier_grep.json):

| Metric | `oracle` (Pre-Checkpoint Baseline) | `grep` (Post-D3D12 Prefix Checkpointing) | Delta / Impact |
| :--- | ---: | ---: | :--- |
| **Runner / Endpoint** | 100% Pure C# `in-process` (RTX 4060) | 100% Pure C# `in-process` (RTX 4060) | Zero external servers |
| **Total Wall-Clock Time** | `9,323.27 s` (~155.4 min) | **`6,108.17 s` (~101.8 min)** | **`-34.5%` wall-clock time** |
| **LLM Calls (`SequentialAgent`)** | `18` | **`30`** | **`+66.7%` more turns** within lower budget |
| **Total Prompt Tokens** | `62,992` | `125,118` | `1.99×` larger context volume |
| **Total Prefix Cache Hits** | `3,268` | **`106,331`** | **`+3,154%` token reuse** |
| **Prefix Cache Hit Rate** | `5.19%` | **`84.98%`** | **`+79.79 pp`** (`100%` within every stage) |
| **Actual Delta Prefill Tokens** | `59,724` | **`18,787`** | **`-68.5%` tokens prefilled** |
| **Avg Prefill Throughput (`pp`)** | `10.97 tok/s` | `10.83 tok/s` | Includes host checkpoint copy |
| **Total Generated Tokens** | `19,092` | `21,383` | Sustained ~6K ctx multi-turn decode |
| **Avg Decode Throughput (`tg`)** | `4.92 tok/s` | `4.90 tok/s` | Consistent long-context decode |
| **Stage 1 Turns / LoopGuard / Retries** | `5` / `0` / `0` | `10` / `0` / `1` | Stage 1 produced core libraries |
| **Stage 2 Turns / LoopGuard / Retries** | `10` / `1` / `6` | `10` / `1` / `7` | Bottlenecked by `gen=2048` truncation |
| **Stage 3 Turns / LoopGuard / Retries** | `3` / `0` / `0` | `10` / `0` / `0` | Zero tool-JSON malformations |
| **Artifacts Generated** | `3` `.cs` (`280` LOC), `1` `.csproj` | `4` `.cs` (`231` LOC), `1` `.csproj` | Missing Host / Tests on both |
| **Audit: `all_builds_ok` / `all_tests_ok`** | `false` / `false` (`4` audit warnings) | `false` / `false` (`0` audit warnings) | Direct target for Stage 1–3 post-training |

Notice in the `grep` turn logs how effective SWA/ShortConv checkpointing proved at deep sequence positions:
- `Stage1_CoreModelsAndIo Turn 10`: `prefixHit=6181/6319 delta=138 (10.7 pp tok/s) | gen=108` completed in **`35.1 s`** total.
- `Stage3_TestsAndVerify Turn 06`: `prefixHit=5801/5891` (`p=5891`, `delta=90`, `gen=31`) completed in **`16.5 s`** total; `Turn 09` at `p=6202` (`delta=155`, `gen=42`) completed in **`18.9 s`**.

### 4.4 Forensic Compiler & Agentic Failure Taxonomy

Re-running `dotnet build -c Release --nologo -v minimal` directly on the agent-authored sandboxes pinpoints four concrete capability gaps in base `Inkling-2-Mini`:

1. **`oracle` — .NET SIMD & Native AOT Diagnostics (`2 Warning(s)`, `9 Error(s)`):**
   - `CSC : error CS5001`: Missing entry point (`Program.cs` was never created because Stage 2 exhausted its turn budget).
   - `OracleMath.cs` (`7× error CS0411`, `1× error CS0117`): Calling `Vector256.Load(...)`, `Vector256.Multiply(...)`, `Vector256.Min(...)`, `Vector256.Subtract(...)`, `Vector256.Max(...)` without explicit `<float>` type arguments when arguments were spans/mismatched pointers, plus referencing non-existent `Vector256.Zero` (instead of `Vector256<float>.Zero`).
   - `GeminiOracleService.cs(72,41)` (`warning IL2026`, `warning IL3050`): Calling unannotated `JsonSerializer.Serialize<TValue>(TValue, JsonSerializerOptions)` instead of the AOT-safe `OracleJsonSerializerContext` `JsonTypeInfo` overload.

2. **`grep` — .NET 10 High-Performance I/O Hallucinations (`0 Warning(s)`, `3 Error(s)` in `HybridIoDispatcher.cs`):**
   - Lines `34(46)` & `34(50)` (`2× error CS1503`): Passed `FileStream` and `Memory<byte>` to `RandomAccess.Read(fs, arr.AsMemory(0, (int)size), 0)` instead of `SafeFileHandle` (`fs.SafeFileHandle`) and `Span<byte>` (`arr.AsSpan(...)`).
   - Line `45(43)` (`error CS1061`): Hallucinated a non-existent `view.ReadOnlyMemory` property on `MemoryMappedViewAccessor` instead of unsafe pointer pinning (`AcquirePointer`) or a `MemoryManager<byte>` wrapper.

3. **2,048-Token Generation Ceiling on Multi-Method Files (`6×` on `oracle` Stage 2, `7×` on `grep` Stage 2):**
   - Whenever Stage 2 attempted to emit `<|content_thinking|>` reasoning *and* an entire ~120+ line `SearchEngine.cs` or `GeminiOracleService.cs` inside a single `write_file` JSON payload, generation hit the `maxGen = 2048` cutoff before closing the JSON braces — triggering `[Glacier.Agent LoopGuard] Blocked repeated write_file` and burning 6–7 turns (`~430–916 s` per failed attempt).

4. **Windows `cmd.exe` vs PowerShell/POSIX Command Confusion (`grep` Stage 3):**
   - Running on Windows (`cmd.exe`), Stage 3 spent turns issuing `'Get-ChildItem'` (PowerShell cmdlet), `FIND: Parameter format not correct` (Windows `FIND.EXE` vs Unix `find`), and `ls: unknown option -- ;` / `head: invalid trailing option -- ;`.

---

## 5. Pure-C# Local Post-Training (`Glacier.Tune`) & Verified KL-Regularization Ablation

To prove that post-training can also run **100% locally in pure C# on .NET 10** without PyTorch or cloud GPUs, we implemented an exact post-Epilogue Head-LoRA pipeline across [`Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference) and [`Glacier.Tune`](https://github.com/ian-cowley/Glacier.Tune):

### 5.1 Architecture & Gradient Verification
- **Adapter (`Inkling2HeadLoraAdapter`, `INK2` v1):** Applies `rawLogits += (Alpha / Rank) * B^T @ SiLU(A @ hidden)` directly before `FinalLogitSoftcapping` using AVX-512 / `Vector256` SIMD (`A` row-major `[Rank, 2304]`, `B` row-major `[Rank, 200064]`, `B` zero-initialized for exact step-0 identity; `< 0.3 ms/token` inference overhead; auto-loaded via `InferenceSession.AttachLora`).
- **Two-Phase Cached Training (`Inkling2HeadLoraTrainer` + `Inkling2Dataset`):**
  1. **Phase 1 (Resumable GPU Feature Cache):** Tokenizes conversations using official Inkling-2 control tokens (`Labels = -100` on all non-assistant tokens), runs `Inkling2D3D12Model.ExtractHiddenStatesBatch`, and caches `(Half[2304], targetToken)` pairs to `.ik2h` on disk.
  2. **Phase 2 (Exact Analytical Backward + KL Regularization):** Computes frozen base logits on-GPU (`ComputeLmHeadRawLogits`), then trains `A` and `B` (`12,951,168` FP32 params at `Rank=64`) using exact analytical gradients through `FinalLogitSoftcapping`, `SiLU`, Cross-Entropy, and **KL-divergence anchoring against the base model** (`loss = CE(z, y) + klBeta * KL(p_base || p_lora)`).
  3. **Finite-Difference Verification (`--grad-check`, `klBeta=0.5`):** Verified on both AsusHX and BEAST: `maxAbsErrA = 4.416e-5`, `maxAbsErrB = 3.731e-5`, `Save/Load = EXACT`.

### 5.2 Verified Local Training Runs (Zero Leakage of `Glacier.Oracle` / `Glacier.Grep`)

| Local Host & GPU | Dataset (`maxSeq=768`) | Config | Base `val_loss` (`ppl`) | Best `val_loss` (`ppl`) | Elapsed (Phase 2) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **AsusHX** (RTX 4060 8 GB, `8/24` phys = `24/48` passes GPU) | `72` train (`20,329` tok) / `5` val (`718` tok) | `Rank=64, Alpha=128, KL=0, LR=5e-4` | `0.5984` (`1.82`) | `0.4526` (`1.57`, Epoch 1) | `233.3 s` (`89 tok/s`) |
| **BEAST** (RTX 3060 12 GB, **`16/24` phys = `40/48` passes GPU**, `9.91 GB` VRAM) | `200` train (`67,881` tok) / `15` val (`4,389` tok) | `Rank=64, Alpha=32, KlBeta=0.5, LR=1.5e-4` | `0.8094` (`2.25`) | **`0.4741` (`1.61`, `-41.4%`, Epoch 2)** | `2,931.1 s` (`47.5 tok/s`, `train_loss=0.5148`) |

### 5.3 Side-by-Side `.NET 10` Probe Ablation (`KL=0` vs `KlBeta=0.5`)

Testing the `200`-example BEAST adapters against base `Inkling-2-Mini` on three targeted `.NET 10` probes exposed why KL anchoring is essential for `lm_head` LoRA:

| `.NET 10` Probe | Base `Inkling-2-Mini` | Unregularized LoRA (`Alpha=128, KL=0`) | KL-Regularized LoRA (`Alpha=32, KlBeta=0.5`) |
| :--- | :--- | :--- | :--- |
| **1. `RandomAccess.Read` + `MemoryMappedFile`** | Wrongly declared `ReadOnlySpan<byte>` for `RandomAccess.Read` and omitted `SafeFileHandle` | Fixed `Span<byte>`, missed `SafeFileHandle` | **Fixed:** explicitly specified `SafeFileHandle` + `Span<byte>`, not `FileStream` |
| **2. `Vector256<T>` `CS0411`/`CS0117`** | Correctly placed `Vector256<T>` in `System.Runtime.Intrinsics` and `Zero` on `Vector256<T>` | **Regressed:** hallucinated `System.Runtime.InteropServices.Vector<T>` | **No regression:** preserved `System.Runtime.Intrinsics` and `Vector256<T>.Zero` |
| **3. Native AOT `IL2026`/`IL3050`** | Complete `[JsonSerializable]` `AppJsonContext` explanation | **Regressed:** premature EOS after 1 line | **Improved:** concise explanation + full `AppJsonContext` + `JsonSerializer.Serialize(dto, App...` |

---

## 6. Future Plans (Unbenchmarked Roadmap)

All metrics above are strictly measured. Planned next engineering milestones (no projected benchmark numbers):
1. **Held-Out Re-Evaluation With Harness + KL-LoRA Fixes:** Re-run `GlacierAgentBench` (`oracle` and `grep`) with our newly landed `maxGen=4096` headroom, explicit Windows `cmd.exe` tool guidance, and `glacier_dotnet10_200_kl_head_lora.bin` to measure real end-to-end compile/test lift.
2. **Full-Corpus Local Scaling on BEAST:** Scale BEAST's cached `.ik2h` extraction and KL-regularized `Inkling2HeadLoraTrainer` across larger anti-leakage slices of `tinker_agentic_sft_train.jsonl` (`2,480` rows, `Glacier.Oracle` and `Glacier.Grep` permanently excluded).
3. **Layer-Level Looped-Core LoRA + DPO/RLVR:** Extend [`Glacier.Tune`](https://github.com/ian-cowley/Glacier.Tune) and [`Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference) to adapt internal attention and cross-pass loop control gates (`q_proj, k_proj, v_proj, o_proj, ctrl_down, ctrl_gain, ctrl_forget`) alongside the 3-stage Roslyn SFT → Anti-Perseveration DPO → xUnit RLVR pipeline configured in `inkling2/post_train_out/tinker_agentic_manifest.json`.

Together, [`Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference), [`Glacier.Tune`](https://github.com/ian-cowley/Glacier.Tune), [`Glacier.Agent`](https://github.com/ian-cowley/Glacier.Agent) (`132/132` unit tests passing), and [`Glacier.Cli`](https://github.com/ian-cowley/Glacier.Cli) deliver an end-to-end pure-C# `.NET 10` local LLM inference, agentic coding, and KL-regularized fine-tuning stack across NVIDIA and AMD GPUs with zero external runtime dependencies.
