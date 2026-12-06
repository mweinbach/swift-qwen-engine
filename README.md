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

With DFlash2 drafting every block, the repeated-word test reached **308.3 tokens/s**, up from 303.1. With verified text reuse enabled, it reached **356.6 tokens/s**. Editing a report reached **275.1 tokens/s**, up from 249.1. For original prose, the same build produced 84.0 tokens/s. These single-sequence rates exclude the token produced during prefill. The [paired quality evaluation](Benchmarks/Quality-Results.md) found identical token streams on 2,322 questions across all four Spark builds. A separate greedy reference with the drafter, packing and screening disabled matched all 100 questions in its subset.

The machine reports 9,400 MT/s. [NVIDIA specifies a 256-bit memory bus](https://www.nvidia.com/en-us/products/rtx-spark/specifications/) and [rates the shared interface at 300 GB/s](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/1.0.0/overview.html). Multiplying the transfer rate by the bus width gives `9.4 billion transfers/s × 256 bits ÷ 8 = 300.8 GB/s`. The 1.017 GB BF16 vocabulary projection sustained 281.9 GB/s in the single-position `microbench` test. End-to-end generation also runs attention, routes experts and selects tokens.

[DecodeRoofline.swift](Sources/QwenCore/DecodeRoofline.swift) estimates how fast the engine could stream the weights and recurrent state for each pass. The model uses decimal GB. It counts each distinct expert once per group and includes exact vocabulary rechecks. It omits activation and KV-cache traffic, kernel latency, compute, SSD reads and contention for shared memory. Cache hits and repeated reads can change actual DRAM traffic. The CLI's modeled GB/s divides the estimated bytes by wall time.

- **Ideal full DFlash2 block.** The target accepts all seven proposals and supplies a bonus token. All eight positions use the same eight experts per layer. Both vocabulary projections need only the minimum BF16 checks. The target reads 3.128 GB, the drafter 0.805 GB, the experts 0.566 GB and the recurrent state 0.189 GB. Streaming 4.688 GB takes 15.59 ms at peak bandwidth, giving `8 × 300.8 ÷ 4.688 ≈ 513.3 tokens/s`.
- **Repeated word with full drafting.** Qwen accepted all 224 proposals, but each layer averaged 15.75 distinct experts across the eight positions. The extra experts and vocabulary rechecks raised traffic to 5.270 GB per pass, for a **456.6 tokens/s** limit. Each block took 25.95 ms against a 17.52 ms bandwidth minimum.
- **Repeated word with text reuse.** Three blocks used the neural drafter. The other 29 reused earlier text, and Qwen verified every proposal. Draft traffic averaged 0.117 GB per block, down from 0.839 GB. Total traffic fell to 4.549 GB. The lower traffic raises this workload's limit to **529.0 tokens/s**. Each block took 22.44 ms against a 15.12 ms minimum. Most of the gain came from moving fewer bytes.

Each routed expert has three matrices of `2,048 × 512` weights, with four bits per weight, one scale byte per 16 weights and a four-byte global scale per matrix. Each distinct expert costs `3 × (524,288 + 65,536 + 4) = 1,769,484 bytes` per layer. The recurrent state occupies `30 × 32 × 128 × 128 × 4 = 62,914,560 bytes` per sequence. Ordinary decode reads and writes it once. Speculative verification reads it once more before replaying the accepted prefix. With eight experts per layer, ordinary decode streams about 3.820 GB per token for a **78.8 tokens/s** bandwidth estimate.

### Measured decode rates

The [raw decode timings and token digests](Benchmarks/Spark-Timings.json) compare `2b3e22c` with `807e583` on the same Spark. The earlier build has the same inference code as `a978c21`. Each rate is a median after dropping the first run. Math, Swift code and prose have five warm runs per build. Other cases have three, except the earlier repeated-word run, which has four. The limit uses the new build's actual output count, routing, exact vocabulary checks and draft calls. Small differences can fall within run-to-run variation.

| Workload | Earlier tok/s | New tok/s | Change | Limit, tok/s | Share of limit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Repeated word, full drafting | 303.1 | **308.3** | +1.7% | 456.6 | 67.5% |
| Repeated word, verified reuse | 303.1 | **356.6** | +17.7% | 529.0 | 67.4% |
| Report editing, full drafting | 249.1 | **254.4** | +2.1% | 357.4 | 71.2% |
| Report editing, verified reuse | 249.1 | **275.1** | +10.4% | 382.8 | 71.9% |
| 3,129-token prompt | 133.3 | **143.2** | +7.4% | 225.4 | 63.5% |
| Math | 181.5 | **183.7** | +1.2% | 254.0 | 72.3% |
| Swift code | 171.2 | **171.7** | +0.3% | 239.3 | 71.8% |
| Technical prose | 82.7 | **84.0** | +1.6% | 113.6 | 73.9% |
| Math (greedy) | 60.4 | **60.9** | +0.8% | 78.3 | 77.8% |
| Swift code (greedy) | 61.0 | **60.7** | -0.5% | 78.8 | 77.0% |
| Technical prose (greedy) | 60.9 | **61.3** | +0.7% | 78.8 | 77.8% |
| Batch suite, 1 request with DFlash2 | 197.5 | **202.0** | +2.3% | 279.7 | 72.2% |
| Batch suite, 4 requests combined | 160.6 | **163.7** | +1.9% | 209.0 | 78.3% |
| Batch suite, 8 requests combined | 225.1 | **228.7** | +1.6% | 297.5 | 76.9% |

The repeated word was selected for perfect acceptance. It measures an unusually favorable case. In the report edit, Qwen accepted 150 of the 154 proposals from prompt lookup and supplied the corrections. The result changed the heading and final line while retaining all eight daily entries. Each other row represents one fixed prompt or batch. The four- and eight-request rows show combined throughput across independent sequences.

The [CUDA kernels](Sources/QwenCUDA/Kernels/qwen4_kernels.cu) share warp shuffles across independent dot products in attention, hyper-connections and expert projections. Each dot product keeps the original reduction order. Processing 16 NVFP4 weights at a time cut the grouped gate/up kernel from 122 to 64 registers per thread on this device. The 3,129-token input used no prompt lookup. Warm prefill improved from 839.8 to 1,016.9 tokens/s. Decode reached 63.5% of the same 225.4 tokens/s modeled limit, up from 59.1%.

In a separate `profile` run, eight-position verification took 25.00 ms, down from 25.22 ms. The two most expensive parts were NVFP4 expert projections and dense DeltaNet projections. Repeating individual layers gave estimates of 8.71 ms and 6.34 ms across the model. Those estimates can benefit from L2 cache reuse, so they do not add up to end-to-end wall time.

For historical context, the initial Spark engine (`413a1d2`) delivered 142.3, 128.5 and 57.9 tokens/s on the first DFlash2 runs of math, code and prose. Its outputs diverged on the long prompt. Later builds wait before reusing pinned prompt buffers and select sparse attention positions deterministically.

### Reproduce and inspect

Build the release CLI and run [Measure-Spark.ps1](Benchmarks/Measure-Spark.ps1) in PowerShell. It uses an 8,192-token context. Repetition and report editing use reasoning off and a 257-token cap. The other cases use high reasoning effort with a 192-token cap on short requests and 96 tokens on long or batched requests.

```powershell
swift build -c release --product qwen-engine
.\Benchmarks\Measure-Spark.ps1 -Cases peak,copy,long,batch -Repeat 4 -CheckReference
.\Benchmarks\Measure-Spark.ps1 -Cases peak,copy -Repeat 4 -FullDraft
.\Benchmarks\Measure-Spark.ps1 -Cases math,code,prose -Repeat 6 -CheckReference
```

`bench` compares every DFlash2 token with greedy output and checks prefix restoration. Both benchmark commands check token IDs across repeats. `-CheckReference` compares per-sequence token digests with a separate run using the original BF16 matrices, full-width drafting and no prompt lookup. All seven cases matched the prior engine. See the [quality evaluation report](Benchmarks/Quality-Results.md) for paired comparisons on public questions.

- On the N1X, greedy DFlash2 with no penalties can reuse a continuation after a 12-token exact match in the same request. [PromptLookup.swift](Sources/QwenCore/PromptLookup.swift) only indexes prompt tokens and committed output. A rejected token ends the match and gives DFlash2 at least one block before the next lookup. The engine still updates all five draft KV rings. Sampling uses the neural drafter. Set `QWEN_PROMPT_LOOKUP=0` or pass `-FullDraft` to the benchmark to measure DFlash2 on every block.
- The CLI reports draft sources, accepted proposals, modeled GB/s, actual time per pass and the bandwidth minimum. The Responses API includes `dflash2_model_drafts`, `prompt_lookup_steps`, `prompt_lookup_proposed`, `prompt_lookup_accepted` and `target_only_steps` in `qwen_engine_metrics`.
- The engine builds the optional N1X cache only with all expert layers resident and enough free space to leave at least 4 GiB or the configured reserve, whichever is larger. `QWEN_PACK_BF16=0` disables the cache and the index. Each 256-weight tile retains every BF16 mantissa bit and stores an exponent offset. Tiles too wide for the offset use the original matrix.
- A six-bit vocabulary index bounds the best possible score of each row. The engine recomputes every possible winner, including ties, with the original BF16 weights. This applies to greedy selection and the draft top 16. Sampling still uses the full target logits. Set `QWEN_HEAD_INDEX=0` to keep lossless packing and skip screening.
- Greedy DFlash2 on N1X verifies four positions when the drafter estimates less than 10% more output from eight. Set `QWEN_DRAFT_GAIN=0` to disable that choice. The final pass respects the remaining token and context budget.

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
