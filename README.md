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
| **Blackwell CUDA kernels and graphs** | [CUDA source](Sources/QwenCUDA/Kernels/qwen4_kernels.cu), [Swift launchers](Sources/QwenCUDA/BlackwellKernels.swift) | NVRTC caches compiled kernels for `sm_121a` and `sm_120a`. The engine groups tokens by NVFP4 expert, processes attention in 32-key tiles, and replays accepted DeltaNet updates in one kernel. Separate CUDA graphs let layer 0 overlap SSD reads. The N1X also supports lossless BF16 weight packing and exact vocabulary ranking. |
| **Multi-slot GPU decode** | [Qwen4EngineBatch.swift](Sources/QwenCore/Qwen4EngineBatch.swift) | Up to eight independent sequences share dense projections and routed expert reads. Each slot has its own recurrent state and attention cache. The scheduler batches streaming and non-streaming requests and uses DFlash2 for a single request. |
| **Zero-VRAM Pinned-DDR5 Prefix Cache** | [`Sources/QwenCore/PrefixStateCache.swift`](Sources/QwenCore/PrefixStateCache.swift) | Automatically caches and restores all 30 Gated DeltaNet states, 30 GDN conv states, PLE conv state, 10 QSA KV + compressed indexer caches, SSD n-gram context, and DFlash2 KV rings in page-locked DDR5 (**0.00 GiB VRAM**, **`0.70 ms`** PCIe Gen5 restore, **100% bit-exact parity**). Automatically snapshots shared system/tool prompt boundaries and multi-turn conversation ends, sharing hits seamlessly across OpenAI Chat, OpenAI Responses, and Anthropic Messages! |
| **Zero-VRAM SSD N-Gram PLE** | [`Sources/QwenNGram/SSDNGramStore.swift`](Sources/QwenNGram/SSDNGramStore.swift), [`Sources/CCudaBridge/cuda_bridge.c`](Sources/CCudaBridge/cuda_bridge.c) | Keeps the entire **19.07 GiB** FP8 n-gram table (128 shards) on NVMe SSD (**0.00 GiB VRAM**) with a precomputed FP8→BF16 LUT, single-thread Queue-Depth-64 async Win32 `OVERLAPPED` I/O (`66.6 µs/tok` cold sequential NVMe), configurable host RAM cache, optional `FILE_FLAG_NO_BUFFERING` direct 4K NVMe mode, Layer-0 overlap, and exact DFlash2 verify rollback. |
| **Native Tokenizer & Qwen4 Tool Protocol** | [`Sources/QwenTokenizer/`](Sources/QwenTokenizer/) | Pure-Swift Tiktoken BPE (248,320 tokens) + exact `encoding_qwen4.py` chat encoder supporting `off`/`low`/`high`/`xhigh` reasoning effort, live `<think>` trace parsing, and native Qwen4 `<tool_call>` (`248058`/`248059`) XML function/parameter markup. |
| **Multi-Protocol HTTP/1.1 + SSE Server** | [`Sources/QwenCore/OpenAIServer.swift`](Sources/QwenCore/OpenAIServer.swift) | Zero-dependency WinSock2 HTTP/1.1 + SSE server implementing **OpenAI Chat Completions** (with streaming `tool_calls` & `response_format` JSON Schema), **OpenAI Responses** (with stateful `previous_response_id` chaining & streaming `function_call`), **Anthropic Messages** (with `thinking` blocks, streaming `tool_use`, `stop_sequences`, `count_tokens`), **Synchronous GPU Batched Responses** (`/v1/responses/batch`), **OpenAI Async Batches** (`/v1/batches`), **Anthropic Async Message Batches** (`/v1/messages/batches`), and **`GET /metrics`** (JSON & Prometheus). |
| **Swift-Rune Desktop UI** | [`Sources/QwenUI/QwenControlCenterApp.swift`](Sources/QwenUI/QwenControlCenterApp.swift) | Native desktop Control Center built with [`mweinbach/swift-rune`](https://github.com/mweinbach/swift-rune): live 1 s NVML GPU telemetry, segmented GDDR7 VRAM bar + zero-VRAM SSD N-gram indicator, DFlash2 toggle & aux tap selector, SSD N-gram controls, reasoning/sampling controls, live decode cadence chart, multi-protocol API server toggle, and streaming Markdown + collapsible `<think>` chat studio (dark & light themes). |

---

## Earlier RTX 5090 benchmarks (v1–v3)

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

## RTX Spark N1X performance (Windows ARM64)

Measured on the 6,144-core RTX Spark N1X with 48 SMs, a 24 MiB L2 cache, CUDA driver 13.5 and Swift 6.4.2. CUDA reported 62.5 GiB of addressable memory. All 40 NVFP4 expert layers stayed resident. With an 8,192-token context and DFlash2 loaded, the engine reported 26.23 GiB allocated, including a 3.95 GiB decode cache. The 19.07 GiB n-gram table stays on SSD.

### Bandwidth and decode limits

The machine reports 9,400 MT/s. [NVIDIA specifies a 256-bit memory bus](https://www.nvidia.com/en-us/products/rtx-spark/specifications/) and [rates the shared interface at 300 GB/s](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/1.0.0/overview.html). That gives `9.4 billion transfers/s × 256 bits ÷ 8 = 300.8 GB/s`. The full 1.017 GB BF16 vocabulary projection sustained **281.9 GB/s** in `microbench`. The nominal AI compute rating alone cannot predict token throughput because each decode pass streams several gigabytes of weights.

[DecodeRoofline.swift](Sources/QwenCore/DecodeRoofline.swift) estimates **tokens/s = peak GB/s × output tokens per pass ÷ GB per pass**. GB uses decimal units, GiB uses binary units. The estimate counts each active matrix and distinct routed expert once per pass, plus recurrent state reads and writes, draft matrices, and the BF16 rows checked after screening. It excludes KV and activation traffic, n-gram I/O, compute, launch latency and CPU contention for the shared memory bus. It is an optimistic estimate for a given execution trace. Longer contexts and different draft acceptance rates change the result.

Each expert has three matrices of `2,048 × 512` weights. At four bits per weight, one scale byte per 16 weights and one four-byte global scale per matrix, each distinct expert costs `3 × (524,288 + 65,536 + 4) = 1,769,484 bytes` per layer. The recurrent state occupies `30 × 32 × 128 × 128 × 4 = 62,914,560 bytes` per sequence. Ordinary decode reads and writes it once. Speculative verification reads it once more before replaying the accepted prefix.

- **One greedy token per pass.** The old layout read 4.634 GB of dense weights and vocabulary, plus 0.566 GB for eight experts in each of 40 layers and 0.126 GB of recurrent state traffic. The resulting 5.326 GB per token gave a 56.5 tok/s limit. Lossless packing and vocabulary screening lowered the first term to 3.128 GB, or roughly 3.820 GB total and **79 tok/s**.
- **Speculative math.** The measured run emitted 158 tokens after prefill in 29 passes, averaging 32.68 distinct experts per layer. Each pass cost an estimated 6.452 GB including 0.822 GB for the drafter. That gives **254.0 tok/s**. Output counts include only emitted tokens, so a step that finds the end of a sequence still costs time.
- **Eight requests.** With finished requests removed, the batch averaged 7.24 output tokens per pass and 46.35 distinct experts per layer. At 7.323 GB per pass the estimated limit was **297.5 tok/s** across all requests.

### Measured decode rates

All rates are tokens/s after the first token of each request. The first two columns compare the first run after loading each build. The baseline is commit `413a1d2`, recalculated to exclude the token emitted during prefill. Warm rates are medians of the next three runs in one process. Limits use the optimized build's actual routing, including end-of-sequence work. The math prompt is one GSM8K example.

| Workload | Previous | Optimized | Gain | Warm | Estimated limit | Warm / limit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy, math | 45.5 | 60.6 | +33.2% | 60.6 | 78.3 | 77.4% |
| Greedy, Swift code | 44.8 | 60.7 | +35.6% | 61.1 | 78.8 | 77.5% |
| Greedy, technical prose | 44.5 | 60.8 | +36.7% | 61.0 | 78.8 | 77.4% |
| DFlash2, math | 142.3 | 177.3 | +24.6% | 179.8 | 254.0 | 70.8% |
| DFlash2, Swift code | 128.5 | 165.4 | +28.7% | 169.2 | 239.3 | 70.7% |
| DFlash2, technical prose | 57.9 | 80.6 | +39.2% | 81.8 | 113.6 | 72.0% |
| Batch suite, 1 request with DFlash2 | 154.4 | 192.8 | +24.9% | 196.6 | 279.7 | 70.3% |
| Batch suite, 4 requests combined | 134.1 | 161.2 | +20.3% | 163.0 | 209.0 | 78.0% |
| Batch suite, 8 requests combined | 195.3 | 224.6 | +15.0% | 227.7 | 297.5 | 76.5% |

On the separate 3,129-token prompt, the previous build's greedy and speculative outputs diverged at token zero. The current build gave matching IDs in both runs. First-run prefill was 772.9 tok/s, greedy decode was 50.8 tok/s and DFlash2 was 127.8 tok/s. The second run reached 51.0 and 134.3 tok/s respectively. The engine waits for the preceding asynchronous upload before reusing pinned prompt buffers and uses deterministic sparse attention selection.

### Reproduce and inspect

Run [Measure-Spark.ps1](Benchmarks/Measure-Spark.ps1) from PowerShell after building the release CLI. It uses high reasoning effort, an 8,192-token context, up to 192 generated tokens on short prompts and 96 on long or batched inputs.

```powershell
.\Benchmarks\Measure-Spark.ps1 -Cases math,code,prose,batch -Repeat 4 -CheckReference
.\Benchmarks\Measure-Spark.ps1 -Cases long -Repeat 2 -CheckReference
```

`bench` compares every DFlash2 token with greedy output and checks prefix restoration. Both benchmark commands compare token IDs across repeats. `-CheckReference` also compares per-sequence token digests with a separate run using original BF16 weights and full-width drafting. All five cases matched on this device.

- The engine builds the optional N1X cache only with all expert layers resident and enough free space to leave at least 4 GiB or the configured reserve, whichever is larger. `QWEN_PACK_BF16=0` disables the cache and the index. Each 256-weight tile retains every BF16 mantissa bit and stores an exponent offset. Tiles too wide for the offset use the original matrix.
- A six-bit vocabulary index bounds the best possible score of each row. The engine recomputes every possible winner, including ties, with the original BF16 weights. This applies to greedy selection and the draft top 16. Sampling still uses the full target logits. Set `QWEN_HEAD_INDEX=0` to keep lossless packing and skip screening.
- Greedy DFlash2 on N1X verifies four positions when the drafter estimates less than 10% more output from eight. Set `QWEN_DRAFT_GAIN=0` to disable that choice. The final pass always respects the remaining token and context budget.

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

# Hardware bandwidth and kernel timings, followed by a model profile
.\.build\release\qwen-engine.exe microbench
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
