# Qwen4 Blackwell Swift Engine & Swift-Rune Control Center

End-to-end native **Swift 6.3 / 6.4** LLM inference engine, **multi-protocol local API server** (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Streaming Tool Calls, JSON Schema Structured Outputs, Automatic Prefix Caching, and Synchronous/Asynchronous Batched APIs), and native **`swift-rune`** desktop Control Center built specifically for:

- **Target Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (40 layers, 256 routed NVFP4 experts / top-8 active, 30 Gated DeltaNet + 10 Qwen Sparse Attention layers, 4-stream Hyper-Connections, 19.07 GiB FP8 N-gram Per-Layer Embeddings)
- **Speculative Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (block-8 parallel drafting, 1 anchor + 7 proposals, 5-layer target aux hidden state fusion)
- **Supported Blackwell Hardware:**
  - **NVIDIA RTX 5090** 32 GiB GDDR7 (`sm_120a`, 170 SMs, Windows x64)
  - **NVIDIA RTX Spark N1X / GB10** 64–128 GiB Unified LPDDR5X (`sm_121a`, 48 SMs / 6144 cores, Windows ARM64 & Linux aarch64)

---

## Architecture Highlights

| Subsystem | Implementation | Details |
| :--- | :--- | :--- |
| **Blackwell CUDA Kernels & CUDA Graphs** | [`Sources/QwenCUDA/Kernels/qwen4_kernels.cu`](Sources/QwenCUDA/Kernels/qwen4_kernels.cu), [`Sources/QwenCUDA/BlackwellKernels.swift`](Sources/QwenCUDA/BlackwellKernels.swift) | Runtime NVRTC `sm_121a` / `sm_120a` compilation with `.cubin` disk cache. Features native Blackwell PTX `cvt.rn.f16x2.e2m1x2` / `cvt.rn.f16x2.e4m3x2` NVFP4 MoE (`gate_up_silu` + 16-lane half-warp `down_reduce_fast` + **v4 grouped/deduplicated `T=2..8` NVFP4 MoE** eliminating L2-evicted duplicate expert reads on 24 MiB L2 GPUs), zero-spill compile-time unrolled skinny-M (`T=1..8`) shared-X BF16 GEMM (including `lm_head` on unified-memory Blackwell), fused `hc_inject_add_rmsnorm_bf16` (eliminating 79 kernel launches), 2-row SMEM HC mix-down, **4-warp split-R zero-spill Gated DeltaNet + single-kernel 30-layer replay-commit** (saving 476 MiB VRAM & 472 MiB DRAM traffic/verify step), cuBLAS BF16 Tensor Core GEMMs, and **CUDA Graph capture & replay** for Layers `1..39`, `lm_head`, GPU `argmax`, DFlash2 drafting, and DFlash2 context KV materialization. |
| **Multi-Slot GPU Batched Decode** | [`Sources/QwenCore/Qwen4EngineBatch.swift`](Sources/QwenCore/Qwen4EngineBatch.swift) | True lockstep GPU batched decode across up to **8 independent concurrent sequences** (`SequenceSlotState` pool, ~232 MiB/extra slot allocated lazily). Shares all 4.32 GiB of dense BF16 + `lm_head` weight reads once per step via CUDA Graphs, runs per-slot batched GDN/Conv/QSA/PLE kernels, overlaps Queue-Depth-64 NVMe SSD n-gram reads across all slots, and coalesces live streaming & non-streaming HTTP requests via `BatchedRequestScheduler` while routing lone `B=1` requests directly to the **614+ tok/s DFlash2** path. |
| **Zero-VRAM Pinned-DDR5 Prefix Cache** | [`Sources/QwenCore/PrefixStateCache.swift`](Sources/QwenCore/PrefixStateCache.swift) | Automatically caches and restores all 30 Gated DeltaNet states, 30 GDN conv states, PLE conv state, 10 QSA KV + compressed indexer caches, SSD n-gram context, and DFlash2 KV rings in page-locked DDR5 (**0.00 GiB VRAM**, **`0.70 ms`** PCIe Gen5 restore, **100% bit-exact parity**). Automatically snapshots shared system/tool prompt boundaries and multi-turn conversation ends, sharing hits seamlessly across OpenAI Chat, OpenAI Responses, and Anthropic Messages! |
| **Zero-VRAM SSD N-Gram PLE** | [`Sources/QwenNGram/SSDNGramStore.swift`](Sources/QwenNGram/SSDNGramStore.swift), [`Sources/CCudaBridge/cuda_bridge.c`](Sources/CCudaBridge/cuda_bridge.c) | Keeps the entire **19.07 GiB** FP8 n-gram table (128 shards) on NVMe SSD (**0.00 GiB VRAM**) with a precomputed FP8→BF16 LUT, single-thread Queue-Depth-64 async Win32 `OVERLAPPED` I/O (`66.6 µs/tok` cold sequential NVMe), configurable DDR5 RAM cache (128 MiB–1 GiB), optional `FILE_FLAG_NO_BUFFERING` direct 4K NVMe mode, Layer-0 overlap, and exact DFlash2 verify rollback. |
| **Native Tokenizer & Qwen4 Tool Protocol** | [`Sources/QwenTokenizer/`](Sources/QwenTokenizer/) | Pure-Swift Tiktoken BPE (248,320 tokens) + exact `encoding_qwen4.py` chat encoder supporting `off`/`low`/`high`/`xhigh` reasoning effort, live `<think>` trace parsing, and native Qwen4 `<tool_call>` (`248058`/`248059`) XML function/parameter markup. |
| **Multi-Protocol HTTP/1.1 + SSE Server** | [`Sources/QwenCore/OpenAIServer.swift`](Sources/QwenCore/OpenAIServer.swift) | Zero-dependency WinSock2 HTTP/1.1 + SSE server implementing **OpenAI Chat Completions** (with streaming `tool_calls` & `response_format` JSON Schema), **OpenAI Responses** (with stateful `previous_response_id` chaining & streaming `function_call`), **Anthropic Messages** (with `thinking` blocks, streaming `tool_use`, `stop_sequences`, `count_tokens`), **Synchronous GPU Batched Responses** (`/v1/responses/batch`), **OpenAI Async Batches** (`/v1/batches`), **Anthropic Async Message Batches** (`/v1/messages/batches`), and **`GET /metrics`** (JSON & Prometheus). |
| **Swift-Rune Desktop UI** | [`Sources/QwenUI/QwenControlCenterApp.swift`](Sources/QwenUI/QwenControlCenterApp.swift) | Native desktop Control Center built with [`mweinbach/swift-rune`](https://github.com/mweinbach/swift-rune): live 1 s NVML GPU telemetry, segmented GDDR7 VRAM bar + zero-VRAM SSD N-gram indicator, DFlash2 toggle & aux tap selector, SSD N-gram controls, reasoning/sampling controls, live decode cadence chart, multi-protocol API server toggle, and streaming Markdown + collapsible `<think>` chat studio (dark & light themes). |

---

## Measured RTX 5090 Benchmarks

Measured locally on **NVIDIA GeForce RTX 5090 (SM 12.0, 170 SMs, CUDA Driver 13.5)** with `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`:

- **Model Load Time:** `14.8 s` (warm OS cache)
- **VRAM Allocation:** **`22.72 GiB`** (`40/40` NVFP4 MoE layers in VRAM: `16.88 GiB` NVFP4 Experts + `3.37 GiB` BF16 Dense + `0.95 GiB` `lm_head` + `0.74 GiB` DFlash2 + `0.70 GiB` KV/Snaps + `0.09 GiB` Scratch)
- **N-Gram PLE & Prefix Cache VRAM:** **`0.00 GiB`** (19.07 GiB n-gram table on NVMe SSD; prefix state snapshots in pinned DDR5)

### Optimization Progression (v1 → v2 → v3 Blackwell Zero-Spill)

| Metric (RTX 5090, 40/40 VRAM) | v1 Baseline | v2 Fused + Graphs | v3 Zero-Spill + Skinny-M | Total Gain vs v1 |
| :--- | ---: | ---: | ---: | ---: |
| **Autoregressive (`T=1`) Decode** | `69.1 tok/s` | `143.0 tok/s` | **`163.6 – 173.1 tok/s`** | **`2.51x`** |
| **GSM8K DFlash2 (`next_attn_mixed`)** | `257.2 tok/s` | `463.4 tok/s` | **`614.8 tok/s`** (`AL = 7.09`, 100% parity) | **`2.39x`** (**`8.90x`** vs v1 AR!) |
| **Technical Prose DFlash2 (`high`)** | `124.5 tok/s` | — | **`247.2 tok/s`** (`AL = 2.84`, 100% parity) | **`1.99x`** |
| **DFlash2 Draft / Verify Step** | `2.33 ms / 21.59 ms` | `2.40 ms / 12.15 ms` | **`1.65 ms / 9.45 ms`** (`8.86 ms` GPU) | **`1.41x / 2.28x`** |
| **Multi-Slot Batch `B = 4` (`high`)** | — | `448.2 tok/s` | **`554.4 tok/s`** (`138.6 tok/s/req`) | **`3.39x`** vs v3 AR |
| **Multi-Slot Batch `B = 8` (`high`)** | — | `662.5 tok/s` | **`859.6 tok/s`** (`107.4 tok/s/req`) | **`5.25x`** vs v3 AR (**`12.4x`** vs v1 AR!) |
| **Prefix Cache Restore (139/162 toks)** | — | — | **`0.70 ms`** (`2.01x` TTFT, 100% parity) | Zero VRAM |

---

## Measured RTX Spark N1X / GB10 Benchmarks (`sm_121a`, Windows ARM64)

Measured locally on **NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU, SM 12.1 / `sm_121a`, 48 SMs, 24 MiB L2, 64 GiB Unified LPDDR5X, CUDA 13.5, Swift 6.4.2 ARM64)** with `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`:

- **Hardware Roofline (`microbench`):** D2D `247.2 GB/s` · Pinned H2D `138.3 GB/s` / D2H `131.8 GB/s` · Peak BF16 weight-read `282.4 GB/s`
- **Model Load Time:** `13.71 s` (`40/40` NVFP4 MoE layers resident)
- **GPU Memory Footprint:** **`22.42 GiB`** (v4 zero-snapshot replay-commit saved **`476 MiB`** vs v3) · **`0.00 GiB` GPU VRAM** for the 19.07 GiB NVMe SSD N-gram table (auto-scaled 2048 MiB RAM cache + 16-entry / 16K prefix cache on 64 GiB unified memory)

| Metric (RTX Spark N1X, 40/40 VRAM) | v3 Baseline on N1X | **v4 GB10 Optimized** | Gain / Notes |
| :--- | ---: | ---: | :--- |
| **Autoregressive (`T=1`) Decode** | `43.5 tok/s` (`22.55 ms`) | **`46.1 tok/s`** (`21.06 ms`) | **`+6.0%`** (~`250 GB/s` sustained = 90% peak!) |
| **GSM8K DFlash2 (`next_attn_mixed`)** | `131.8 tok/s` (`3.03x`) | **`143.9 tok/s`** (`3.12x`, `AL = 5.55`) | **`+9.2%`**, **`EXACT 100%`** greedy parity |
| **DFlash2 Draft / Verify Step** | `7.72 ms / 34.50 ms` | **`6.63–6.73 ms / 30.14–31.36 ms`** | **`1.15x / 1.10x`** (`-3.18 ms` GPU verify) |
| **Single-Stream `B=1` DFlash2 (`bench-batch`)** | `149.2 tok/s` | **`155.7 tok/s`** | **`+4.4%`** |
| **Multi-Slot Batch `B = 4` (`high`)** | `128.9 tok/s` | **`136.5 tok/s`** (`34.1 tok/s/req`) | **`+5.9%`** |
| **Multi-Slot Batch `B = 8` (`high`)** | `183.3 tok/s` | **`198.7 – 201.7 tok/s`** (`25.2 tok/s/req`) | **`+10.0%`** (`4.4x` vs AR) |
| **Prefix Cache Restore (139/162 toks)** | `1.56 ms` (`3.95x` TTFT) | **`0.49 – 0.94 ms`** (`3.89–4.03x` TTFT) | **`EXACT 100%`** parity, Zero VRAM |
| **SSD N-Gram Lookup Avg** | `1205.2 µs` | **`491.0 µs`** (warm `11.5–24.8 µs`) | **`2.45x`** faster |

---

## Requirements

- **Windows 10/11 (x64 or ARM64)** with **Swift 6.3+** (`aarch64-unknown-windows-msvc` or `x86_64-unknown-windows-msvc`), or **Linux aarch64 / x86_64** with Swift 6.3+
- **NVIDIA Blackwell GPU** (`sm_120a` RTX 5090 or `sm_121a` RTX Spark N1X / DGX Spark GB10) with CUDA 12.8–13.5 driver & NVRTC/cuBLAS libraries (`nvrtc64_130_0.dll` + `cublas64_13.dll` on Windows, or `libnvrtc.so.13` + `libcublas.so.13` on Linux)
- Downloaded model directories in the project root (or passed via `--model` / `--dflash-dir`):
  - `Qwen4-35B-A3B-NVFP4/`
  - `Qwen4-35B-A3B-Dflash2/`
- Vendored `Vendor/swift-rune/` (includes Windows Swift 6.3 compatibility, static Windows linking to avoid the PE 65,535 export cap, `GlyphAtlas` recursive-lock fix, and NVIDIA GLSL `unpack_f16x2` reserved-keyword fix).

---

## Building

```powershell
# Build the release Blackwell inference engine & CLI (~45s clean, ~10s incremental)
swift build -c release --product qwen-engine -j 20

# Build the Swift-Rune desktop Control Center UI
swift build --product qwen-studio -j 20
```

---

## Usage

### 1. Launch the Swift-Rune Control Center UI

```powershell
.\.build\release\qwen-engine.exe ui
# or launch directly:
.\.build\debug\qwen-studio.exe
```

### 2. Self-Test, Profiler, Single-Stream & Multi-Slot Benchmarks

```powershell
# Blackwell kernels + Tiktoken + QD-64 SSD N-Gram self-test
.\.build\release\qwen-engine.exe selftest

# Stage-by-stage RTX 5090 GPU profiler (T=1 & T=8)
.\.build\release\qwen-engine.exe profile --max-seq-len 8192

# Single-stream AR vs DFlash2 + Prefix Cache benchmark
.\.build\release\qwen-engine.exe bench --effort high --max-tokens 160

# Multi-slot GPU batched decode benchmark (B=1 vs B=4 vs B=8)
.\.build\release\qwen-engine.exe bench-batch --effort high --max-tokens 96 --max-seq-len 8192

# One-shot CLI inference
.\.build\release\qwen-engine.exe run --effort high --max-tokens 512 --prompt "Write a Swift binary search function."
```

### 3. Multi-Protocol Local API Server (`serve`)

```powershell
.\.build\release\qwen-engine.exe serve --host 127.0.0.1 --port 8080 --max-seq-len 8192
```

#### Supported Endpoints

| Protocol | Endpoint | Capabilities |
| :--- | :--- | :--- |
| **Health, Metrics & Models** | `GET /health`, `GET /metrics`, `GET /v1/models`, `GET /v1/models/{id}` | Live RTX 5090 NVML telemetry, Prefix Cache & SSD N-gram stats (JSON or Prometheus `Accept: text/plain`), OpenAI model list |
| **OpenAI Chat Completions** | `POST /v1/chat/completions` | `stream: true/false`, `stream_options.include_usage`, `prompt_tokens_details.cached_tokens`, `reasoning_effort` / `reasoning_content`, native Qwen4 streaming & non-streaming `tools` / `tool_calls`, `response_format` (`json_object` & `json_schema`), `stop`, GPU-batched `n > 1` |
| **OpenAI Responses API** | `POST /v1/responses`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` | Named SSE events (`response.created`, `response.output_text.delta`, `response.function_call_arguments.delta`, `response.completed`), stateful `previous_response_id` multi-turn chaining, `input_tokens_details.cached_tokens`, `instructions`, `reasoning`, `text.format`, `function_call` items |
| **Anthropic Messages API** | `POST /v1/messages`, `POST /v1/messages/count_tokens` | Named SSE events (`message_start`, `content_block_delta`, `input_json_delta`, `message_stop`), `thinking` content blocks, native Qwen4 streaming & non-streaming `tool_use` / `tool_result`, `cache_read_input_tokens`, `stop_sequences`, Anthropic error envelopes, exact token counter |
| **Sync Batched Responses** | `POST /v1/responses/batch` | Runs an array of Responses requests in parallel GPU waves (up to 8 slots/wave) and returns all responses + `metrics.aggregate_decode_tok_per_sec` |
| **OpenAI Async Batches** | `POST /v1/batches`, `GET /v1/batches`, `GET /v1/batches/{id}`, `GET /v1/batches/{id}/results`, `POST /v1/batches/{id}/cancel` | Asynchronous GPU-batched job queue supporting `/v1/chat/completions` and `/v1/responses`, returning standard NDJSON results |
| **Anthropic Async Message Batches** | `POST /v1/messages/batches`, `GET /v1/messages/batches`, `GET /v1/messages/batches/{id}`, `GET /v1/messages/batches/{id}/results`, `POST /v1/messages/batches/{id}/cancel` | Asynchronous GPU-batched Anthropic Messages queue returning `message_batch` status and NDJSON `succeeded` results |
