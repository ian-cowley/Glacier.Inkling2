# Shout to the World — Inkling 2 Mini Launch & Community Outreach Kit

Ready-to-post technical announcements backed by real, reproducible benchmarks from `inkling2/`.

---

## 1. Reddit (`r/LocalLLaMA`) — Flagship Deep-Dive Post

**Title:**
> **We went beyond "face value" on Inkling 2 Mini: Looped-Core-First MoE offloading (+30–97% on 8GB VRAM), 256K context on 64GB Strix Point (+78% vs Qwen 3.8 27B), Pass-2/3 Inner-Loop Control Vectors, and a 9ms Research-Injection Loop**

**Body:**
Everyone is benchmarking **Inkling 2 Mini** (Thinking Machines Lab's 26.4B / 3.4B–5.4B active Looped MoE) with default `llama.cpp` flags. We dug into `config.json` and `src/models/inkling2-loop.cpp` and found **4 architectural optimizations** that completely transform how it runs on consumer hardware:

### 1. "Looped-Core-First" MoE Offloading (+30.4% bench / +97% live on an 8 GB RTX 4060 Laptop!)
Inkling 2 Mini has 24 physical layers, where layers `6..17` loop **3× per token** (48 logical layers).
Standard `--n-cpu-moe N` offloads physical layers `0..N-1` — wasting precious VRAM on Prelude/Epilogue layers that only execute **once** per token!
By regex-pinning **only the looped core** to the GPU (`-ot "blk\.([0-5]|1[4-9]|2[0-3])\.ffn_.*_exps.=CPU"`), every GiB of VRAM gives **3× the compute efficiency**:
- Naive `--cpu-moe`: `pp512 = 274.9 t/s`, `tg64 = 17.02 t/s`
- **Looped-Core-First (8 core layers = 24 logical passes on RTX 4060 8GB)**: `pp512 = 372.5 t/s (+35.5%)`, **`tg64 = 22.19 t/s (+30.4%)`**
- **Windows WDDM Trap**: `llama-server` defaults to `-np 4` (4× KV cache = silent PCIe spill down to `10.4 t/s`). Switching to **`-np 1 --load-mode none`** + 5 looped-core layers (`blk.6..10`) holds **32K Q8_0 context at 18.8–20.6 tok/s sustained** inside 8 GB VRAM!

### 2. Why 256K Context + Vision Fits Easily on a 64 GB Strix Point Box (Radeon 890M `gfx1150`)
Out of 48 logical layers, **40 use 1,024-token Sliding Window Attention** and **only 8 logical layers (`5, 11, 17, 23, 29, 35, 41, 47`)** hold full-context KV cache (`16 KB/token` at `Q8_0`).
On Fedora 45 (Ryzen AI 9 HX 370 + Radeon 890M `gfx1150`, 64 GB UMA):
- **Vulkan RADV STRIX1 (`8.16–8.48 t/s`) beats ROCm `gfx1150` (`5.10 t/s`) by +60%** on decode.
- **262,144 (256K) context + `UD-Q4_K_XL` (16.4 GiB) + `mmproj-F16.gguf` (vision)** loads in **3.48s** with **28 GiB RAM still free** — and decodes **+78% faster than Qwen 3.8 27B Dense (`4.77 t/s`)** on the same machine!
- **DSpark Finding**: `--spec-type draft-dspark` achieves **50.0%–51.8% draft acceptance**, but in `b12588` host-copy feature extraction (`DFlash target features via host copies`) currently makes it slower on both hybrid CUDA (`20.6 -> 10.5 t/s`) and RADV Vulkan (`8.48 -> 7.91 t/s`). Turning it off on hybrid/iGPU wins today!

### 3. World-First: Pass-2 & Pass-3 Targeted Inner-Loop Steering (`--control-vector-layer-range 24 47`)
Because `llama.cpp` expands the 24 physical layers into 48 logical layer slots (`0..5` Prelude, `6..17` Pass 1, `18..23` Epilogue, **`24..35` Pass 2, `36..47` Pass 3**), you can inject a GGUF control vector **exclusively into the iterative refinement passes (`24..47`)**, leaving Pass 1 comprehension and Epilogue syntax 100% untouched!
Extracting a contrastive vector for zero-alloc C#/.NET 10 SIMD + epistemic honesty jumped our domain benchmark from **66.7% -> 83.3%** at zero extra latency (`18.82 t/s`).

### 4. Outer Research-Injection Loop (`9.3 ms` Overhead) + Selective Loop-Gate LoRA Blueprint
We built a zero-dependency OpenAI proxy that injects keyword-windowed workspace evidence (plus *verified negative results* when a symbol doesn't exist) right before the active user turn — keeping the static system prefix 100% KV-cache-hot! And for post-training, instead of touching all 128 NVFP4 experts, we target Inkling 2 Mini's **28.3M built-in rank-64 cross-pass loop control gates (`ctrl_down/gain/forget`)** + attention projections.

Full code, scripts, control-vector builder, and reproducible benchmarks are open-source here: https://github.com/ian-cowley/Glacier.Inkling2

---

## 2. Hacker News (`Show HN`)

**Title:**
> **Show HN: Optimizing Inkling 2 Mini (Looped MoE) – Looped-Core-First GPU offloading, Pass-2/3 Inner-Loop Steering, and 256K Context on 64GB UMA**

**URL:** `https://github.com/ian-cowley/Glacier.Inkling2`

**Short Pitch (First Comment):**
Highlights the 3 concrete engineering discoveries: (1) regex-pinning looped core layers `6..17` for 3× VRAM efficiency on 8GB GPUs (`22.19 t/s` on RTX 4060 laptop), (2) the `8 global + 40 SWA-1024` KV cache math enabling 256K context + vision in 3.5s on a 64GB Strix Point box (`+78%` faster than Qwen 3.8 27B), and (3) targeting `llama.cpp` control vectors exclusively to logical passes 2 & 3 (`layers 24..47`) plus a 9ms research-injection proxy.

---

## 3. X / Twitter Thread (5 Posts)

1. **Hook:** We didn't just run Thinking Machines Lab's new **Inkling 2 Mini** (26.4B Looped MoE) locally — we tore open `inkling2-loop.cpp` and engineered 4 optimizations nobody is talking about yet. Results: **22.2 tok/s on an 8GB RTX 4060 laptop** and **256K context + vision on a 64GB Strix Point mini-PC (+78% faster than Qwen 3.8 27B)**. Thread 🧵👇
2. **Looped-Core-First Offloading:** Inkling 2 Mini loops physical layers `6..17` **3× per token**. Default `--n-cpu-moe` wastes VRAM on 1× Prelude/Epilogue layers. Pinning ONLY the looped core to GPU (`-ot "blk\.([0-5]|1[4-9]|2[0-3])\.ffn_.*_exps.=CPU"`) gives **3× VRAM efficiency**: `17.0 -> 22.2 tok/s` (+30.4%) on an 8GB laptop GPU!
3. **256K Context Math:** Only **8 of 48 logical layers** use global full attention; 40 use 1024-token SWA! At `Q8_0` KV cache, 256K context + `UD-Q4_K_XL` + vision loads in **3.48s** on a 64GB Ryzen AI 9 HX 370 (Radeon 890M Vulkan RADV) with **28GB RAM still free** — beating ROCm `gfx1150` by +60% and Qwen 3.8 27B by +78%.
4. **Inner-Loop Pass-2/3 Steering:** Because `llama.cpp` maps Passes 2 & 3 to logical slots `24..47`, we built a contrastive GGUF control vector that steers **ONLY the iterative refinement passes** (`--control-vector-layer-range 24 47`), leaving Pass 1 reading & Epilogue syntax untouched. Domain coding + epistemic eval jumped **66.7% -> 83.3%** with zero slowdown.
5. **Research-Injection + Selective LoRA:** Paired with a `9.3 ms` KV-cache-preserving research-injection proxy (with verified negative grounding so it never hallucinates nonexistent APIs) + a selective LoRA blueprint targeting Inkling's built-in rank-64 cross-pass loop gates (`ctrl_down/gain/forget`). Full open-source kit: https://github.com/ian-cowley/Glacier.Inkling2

---

## 4. Direct Comment / Reply for RepoChad's Video (`ypSOPhFp05E`) & Hugging Face Discussion

> Great video comparing Inkling 2 Mini vs Qwen 3.8 27B! We tested both head-to-head on a 64GB Strix Point (Radeon 890M Vulkan RADV) AND an 8GB RTX 4060 laptop and found a killer trick specific to Inkling's looped architecture:
> - On 64GB Strix Point Vulkan, Inkling 2 Mini `UD-Q4_K_XL` runs **+78% faster than Qwen 3.8 27B** (`8.48` vs `4.77 tok/s`) with **256K context + vision** and 28GB RAM to spare (because only 8/48 logical layers are global attention!).
> - On an 8GB RTX 4060 laptop, pinning **only the looped core layers `6..13`** to VRAM (`-ot "blk\.([0-5]|1[4-9]|2[0-3])\.ffn_.*_exps.=CPU"`) instead of default `--n-cpu-moe` gives **3× VRAM efficiency** -> **22.19 tok/s**!
> - Bonus: you can inject `llama.cpp` control vectors **strictly into Passes 2 & 3 (`--control-vector-layer-range 24 47`)** without touching Pass 1!
>
> Full scripts, benchmarks & control-vector builder are on GitHub: `https://github.com/ian-cowley/Glacier.Inkling2` *(Note for YouTube comments: if YouTube auto-filters `https://` links, write `github.com/ian-cowley/Glacier.Inkling2` or search `ian-cowley Glacier.Inkling2`)*.
