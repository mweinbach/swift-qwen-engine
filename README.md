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

### DFlash2 peak and measured speed

**The best-case bandwidth estimate is 513.3 tokens/s with DFlash2.** A deliberately repetitive prompt reached **302.3 tokens/s** with all 224 proposals accepted. One math question reached 181.7 tokens/s, a Swift coding request 171.3 and technical prose 82.9. These are single-sequence decode rates after the first token. In the [paired quality evaluations](Benchmarks/Quality-Results.md), all three Spark builds produced identical token streams on 2,322 public test questions. A separate greedy reference with packing and screening disabled also matched on all 100 questions checked.

The machine reports 9,400 MT/s. [NVIDIA specifies a 256-bit memory bus and 1 PFLOP of AI performance for this GPU](https://www.nvidia.com/en-us/products/rtx-spark/specifications/) and [rates the shared interface at 300 GB/s](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/1.0.0/overview.html). This gives `9.4 billion transfers/s × 256 bits ÷ 8 = 300.8 GB/s`. The full 1.017 GB BF16 vocabulary projection sustained **281.9 GB/s** in `microbench`. Each pass mixes BF16 projections, NVFP4 expert weights, FP32 accumulation and token selection. The advertised AI compute rate alone cannot predict how fast these passes stream weights.

[DecodeRoofline.swift](Sources/QwenCore/DecodeRoofline.swift) computes two estimates from the loaded weights, enabled caches and device bandwidth. Both use decimal GB and count each active matrix and each distinct expert once per pass. They omit activation and KV traffic, compute time, launches, SSD access and CPU contention for shared bandwidth. They model streaming traffic, so they cannot account for every L2 hit or repeated read.

- **Ideal eight-token block.** The target accepts all seven draft proposals and supplies a bonus token. All positions use the same eight experts per layer. Both vocabulary projections need only their minimum exact BF16 checks. The target reads 3.128 GB, the drafter 0.805 GB, the experts 0.566 GB and recurrent state 0.189 GB. That gives `4.688 GB ÷ 300.8 GB/s = 15.59 ms` per block, or `8 × 300.8 ÷ 4.688 ≈ 513.3 tokens/s`.
- **Limit for the actual prompt.** The engine records how many tokens it emitted, which experts it read and how many vocabulary rows it scored exactly. Even with perfect acceptance, the repetitive test averaged 15.75 experts per layer and 5.270 GB per block. The resulting estimate was **456.6 tokens/s**. The measured 302.3 tokens/s is 66.2% of that estimate and 58.9% of the ideal. On the math question, 158 tokens in 29 passes with 32.68 experts per layer cost 6.452 GB per pass, giving **254.0 tokens/s**.

The repetitive test took 26.46 ms per block. Its measured routing and vocabulary checks lift the minimum from 15.59 to 17.52 ms. The remaining 8.94 ms includes time below peak memory bandwidth and work this model omits. Perfect draft acceptance alone cannot close that gap.

Each expert has three matrices of `2,048 × 512` weights, with four bits per weight, one scale byte per 16 weights and a four-byte global scale per matrix. Each distinct expert costs `3 × (524,288 + 65,536 + 4) = 1,769,484 bytes` per layer. The recurrent state occupies `30 × 32 × 128 × 128 × 4 = 62,914,560 bytes` per sequence. Ordinary decode reads and writes it once. Speculative verification reads it once more before replaying the accepted prefix. With eight experts per layer, ordinary decode streams about 3.820 GB per token for a **78.8 tokens/s** bandwidth estimate.

### Measured decode rates

The previous build is `7c7349e`. Warm columns use the median of the three runs after the first run in each process, except the long prompt which has only one warm run. All rates are tokens/s. The last two columns use the measured expert routing, draft acceptance and output counts, including the cost of detecting the end of a sequence. The new kernels reduce shared-memory conflicts in grouped MoE projections and select the draft's top 16 candidates with warp reductions.

| Workload | Previous warm | New first | New warm | Prompt limit | Warm / limit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DFlash2, repeated word | 293.3 | 298.3 | **302.3** | 456.6 | 66.2% |
| DFlash2, math | 179.8 | 178.2 | **181.7** | 254.0 | 71.5% |
| DFlash2, Swift code | 169.2 | 167.2 | **171.3** | 239.3 | 71.6% |
| DFlash2, technical prose | 81.8 | 81.8 | **82.9** | 113.6 | 73.0% |
| DFlash2, 3,129-token prompt | 134.3 | 131.3 | **133.8** | 225.4 | 59.4% |
| Greedy, math | 60.6 | 60.4 | 60.8 | 78.3 | 77.7% |
| Greedy, Swift code | 61.1 | 61.0 | 61.3 | 78.8 | 77.8% |
| Greedy, technical prose | 61.0 | 60.8 | 61.0 | 78.8 | 77.4% |
| Batch suite, 1 request with DFlash2 | 196.6 | 190.7 | 200.1 | 279.7 | 71.5% |
| Batch suite, 4 requests combined | 163.0 | 161.2 | 163.9 | 209.0 | 78.4% |
| Batch suite, 8 requests combined | 227.7 | 224.9 | 228.2 | 297.5 | 76.7% |

The repeated word was selected for maximum draft acceptance in a small sweep. It measures the best case we found on this machine. The other rows each represent one prompt or one fixed batch. Small differences can reflect run-to-run variation, especially the 0.5 tokens/s decrease on the long prompt. On that prompt, the current build reached 824.6 tokens/s during first-run prefill. Greedy and speculative output IDs matched in both runs.

For historical context, the earlier `413a1d2` build delivered 142.3, 128.5 and 57.9 tokens/s on the first DFlash2 runs of math, code and prose, respectively, after excluding the prefill token. Its outputs diverged on the long prompt. The engine now waits before reusing pinned prompt buffers and selects sparse attention positions deterministically.

### Reproduce and inspect

Run [Measure-Spark.ps1](Benchmarks/Measure-Spark.ps1) from PowerShell after building the release CLI. It uses an 8,192-token context. The repeated-word case disables reasoning and requests 257 tokens, one at prefill and 32 full decode blocks. Other cases use high reasoning effort with up to 192 generated tokens on short prompts and 96 on long or batched inputs.

```powershell
.\Benchmarks\Measure-Spark.ps1 -Cases peak,math,code,prose,batch -Repeat 4 -CheckReference
.\Benchmarks\Measure-Spark.ps1 -Cases long -Repeat 2 -CheckReference
```

`bench` compares every DFlash2 token with greedy output and checks prefix restoration. Both benchmark commands compare token IDs across repeats. `-CheckReference` also compares per-sequence token digests with a separate run using original BF16 weights and full-width drafting. All six cases matched on this device. To compare quality against earlier builds on public tasks, run [Evaluate-Quality.py](Benchmarks/Evaluate-Quality.py) as described in the [evaluation report](Benchmarks/Quality-Results.md).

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
