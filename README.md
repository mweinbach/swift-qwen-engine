# Qwen4 Blackwell Swift Engine & Swift-Rune Control Center

End-to-end native **Swift 6.4** LLM inference engine, **multi-protocol local API server** (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, Streaming Tool Calls, JSON Schema Structured Outputs, Automatic Prefix Caching, and Synchronous/Asynchronous Batched APIs), **automatic Hugging Face runtime model downloads**, and native **`swift-rune`** desktop Studio built specifically for:

- **Target Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (40 layers, 256 routed NVFP4 experts / top-8 active, 30 Gated DeltaNet + 10 Qwen Sparse Attention layers, 4-stream Hyper-Connections, 19.07 GiB FP8 N-gram Per-Layer Embeddings — auto-downloaded at runtime)
- **Speculative Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (block-8 parallel drafting, 1 anchor + 7 proposals, 5-layer target aux hidden state fusion — auto-downloaded at runtime)
- **Supported Blackwell Hardware:**
  - **NVIDIA GeForce RTX 5090** 32 GiB GDDR7 (`sm_120a`, 170 SMs, Windows x64 & Linux x86_64)
  - **NVIDIA RTX Spark N1X / DGX Spark GB10** 64–128 GiB Unified LPDDR5X (`sm_121a`, 48 SMs / 6,144 cores, Windows ARM64 & Linux aarch64)

---

## Quick Install

Installers auto-detect prebuilt GitHub Release packages (or build cleanly from source with Swift 6.4), verify your Blackwell GPU (`qwen-engine selftest --gpu-only`), configure `PATH` / Start Menu shortcuts, and leave models to download automatically on first launch (or immediately with `-DownloadModels` / `--download-models`).

### Windows x86_64 — NVIDIA RTX 5090 (`sm_120a`)

```powershell
# One-line PowerShell installer (add -WithStudio to also build/install Qwen4 Studio UI from source)
irm https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/installers/windows-x64-rtx5090/install-rtx5090-x64.ps1 | iex

# Or from a local clone (or double-click installers\windows-x64-rtx5090\Install-RTX5090-x64.cmd):
.\installers\windows-x64-rtx5090\install-rtx5090-x64.ps1 -WithStudio
```

### Windows ARM64 — NVIDIA RTX Spark N1X (`sm_121a`)

```powershell
# One-line PowerShell installer for RTX Spark N1X (Windows ARM64)
irm https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/installers/windows-arm64-rtx-spark/install-rtx-spark-arm64.ps1 | iex

# Or from a local clone (or double-click installers\windows-arm64-rtx-spark\Install-RTX-Spark-ARM64.cmd):
.\installers\windows-arm64-rtx-spark\install-rtx-spark-arm64.ps1 -WithStudio
```

### Linux x86_64 (RTX 5090) & Linux aarch64 (DGX Spark GB10)

```bash
# Linux x86_64 + RTX 5090 (sm_120a)
curl -fsSL https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/installers/linux-x64-rtx5090/install-rtx5090-linux-x64.sh | bash

# Linux aarch64 + DGX Spark / GB10 (sm_121a)
curl -fsSL https://raw.githubusercontent.com/mweinbach/swift-qwen-engine/main/installers/linux-arm64-dgx-spark/install-dgx-spark-linux-arm64.sh | bash
```

> **Packaging standalone installers:** Run `.\installers\package-release.ps1 -Profile rtx5090-x64 -WithStudio` or `-Profile rtx-spark-arm64 -WithStudio` on Windows (produces a portable `.zip` with bundled Swift runtime DLLs and an Inno Setup `.exe` via [windows-setup.iss](installers/windows-setup.iss) when `iscc` is installed), or `./installers/package-release.sh` on Linux. GitHub Actions ([release-installers.yml](.github/workflows/release-installers.yml)) builds all four hardware targets automatically on `v*` tags.

---

## Automatic Runtime Model Downloads

You do **not** need to pre-download models or install Python/`huggingface-cli`. On first run (`qwen-engine run`, `serve`, `bench`, `profile`, or clicking **Download & Load** in `qwen-studio`), [ModelDownloader.swift](Sources/QwenCore/ModelDownloader.swift) automatically checks your local model folders and fetches any missing or partial shards from Hugging Face with:

- **Parallel resumable downloads** (`curl -C -` with atomic `.part` files and exact byte-size verification — safely pause/cancel and resume anytime)
- **Automatic disk space check** before starting (~47.5 GiB for `RadixArk/Qwen4-35B-A3B-NVFP4` + ~754 MiB for `RadixArk/Qwen4-35B-A3B-Dflash2`)
- **Zero-config default lookup & cache order:** `--model` / `QWEN_MODEL_DIR` → `./Qwen4-35B-A3B-NVFP4` → `~/models/` → `~/` → `%LOCALAPPDATA%\QwenEngine\models` (Windows) or `~/.cache/qwen-engine/models` (Linux)
- **Optional environment variables:** `QWEN_MODELS_DIR`, `HF_TOKEN`, `HF_ENDPOINT`, `QWEN_NO_DOWNLOAD=1`, `QWEN_DOWNLOAD_CONCURRENCY` (1–6, default 3)

```powershell
# Pre-fetch and verify both models ahead of time (optional)
qwen-engine download

# Run directly — auto-downloads on first launch, instant load thereafter
qwen-engine run --effort high --prompt "Write a Swift binary search function."

# Fail instead of downloading if weights are not already local
qwen-engine serve --no-download
```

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
| **Swift-Rune Desktop Studio** | [`Sources/QwenUI/`](Sources/QwenUI/) | Redesigned 3-workspace native Control Center built with [`mweinbach/swift-rune`](https://github.com/mweinbach/swift-rune): **Studio** (multi-chat sidebar, live `RollingText` telemetry ribbon, streaming Markdown + collapsible `<think>` traces, Copy/Regenerate, floating composer, collapsible Inspector), **Telemetry** (dynamic RTX 5090 / RTX Spark hero, `progressCircle` KPIs, interactive `LineChart`, memory map, Zero-VRAM SSD PLE & Prefix Cache controls), **API Server** (gateway toggle, endpoints directory, interactive cURL snippets), automatic runtime Hugging Face model downloads with live pause/resume progress, and Obsidian Dark / Porcelain Light themes with 4 accent palettes. |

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

Measured on the 6,144-core RTX Spark N1X with 48 SMs, a 24 MiB L2 cache, CUDA driver 13.5 and Swift 6.4.2. NVML reported 62.5 GiB available to the GPU. All 40 NVFP4 expert layers stayed resident. With an 8,192-token context and DFlash2 loaded, engine allocation fell from 26.23 to **25.82 GiB**, including a 3.95 GiB decode cache. The 19.07 GiB n-gram table stays on SSD.

### Expert and DeltaNet projections

On the RTX Spark N1X, the [CUDA kernels](Sources/QwenCUDA/Kernels/qwen4_kernels.cu) now handle the two largest stages of eight-position verification in less time. Median GPU time for the entire target forward pass fell **3.0%**, from **24.94 to 24.20 ms**. For a single position it fell from 16.10 to 15.79 ms. These measurements exclude the DFlash2 draft and the replay of accepted tokens.

| Operation at eight positions | Earlier µs/layer | New µs/layer | Time saved |
| :--- | ---: | ---: | ---: |
| Expert gate, up and SiLU | 139.78 | 132.89 | 4.9% |
| Expert down and slot reduction | 75.21 | 67.70 | 10.0% |
| **Both expert projections** | **215.15** | **200.64** | **6.7%** |
| DeltaNet input | 146.33 | 140.83 | 3.8% |
| DeltaNet output | 50.83 | 48.84 | 3.9% |
| **Both DeltaNet projections** | **197.61** | **189.66** | **4.0%** |

- **Experts.** The loader checks both FP8 scale tables in each resident layer. When every byte starts with the same two bits (`01`), it stores the six remaining bits and restores the originals in registers. This worked on 35 of 40 layers and saved **420 MiB**. The other five retained the original FP8 tables. The grouped gate/up kernel has more registers for live values. The down projection reuses thread blocks to process active experts and avoids launching most empty blocks on short requests.
- **DeltaNet.** For one to eight positions with packed BF16 weights, one CUDA launch computes both the BF16 QKVZ and FP32 A/B projections. The output projection checks four consecutive tiles together and uses the original weights for any tile that cannot be packed. Both projections keep the previous arithmetic order. The recurrent update is unchanged.

Each column uses seven profiles on the same device. Each profile times five target passes after warmup and measures each projection over five separate sweeps with CUDA events. Sweeps rotate through all 40 resident expert layers and all 30 DeltaNet layers. The expert sweeps use the first layer's routing choices, with 31 distinct experts for eight positions and eight for one position. The earlier build ran the same profiler with its original kernels. Combined rows take the median of within-profile sums. The isolated measurements and the target forward pass use different routing patterns.

With 31 distinct experts per layer, packing reduced the data for each layer from 54.85 to 53.52 MB. DeltaNet used 51.12 MB per layer on both builds. Of 3,932,160 DeltaNet tiles across the model, 92,384 needed their original BF16 data. Each packed tile costs 385 bytes and each fallback costs 513 bytes including the marker. The A/B weights use 262,144 bytes per layer.

Dividing these bytes by the combined projection times gives **255.0 to 266.8 GB/s** for experts and **258.7 to 269.5 GB/s** for DeltaNet. That puts them at **88.7% and 89.6%** of the N1X's modeled peak during eight-position verification. These estimates count each distinct weight once and exclude activations. Physical DRAM traffic depends on caching and repeated reads.

### DFlash2 peak and measured speed

With DFlash2 drafting every block, the repeated-word test reached **312.9 tokens/s**, up from 309.2. With verified text reuse enabled, it reached **367.0 tokens/s**, up from 358.9. Editing a report reached **282.4 tokens/s**, and original technical prose reached **85.1 tokens/s**. All seven benchmark cases produced the same token IDs as the previous release. See the [paired quality evaluation](Benchmarks/Quality-Results.md) for public test questions and an independent greedy comparison.

The machine reports 9,400 MT/s. [NVIDIA specifies a 256-bit memory bus](https://www.nvidia.com/en-us/products/rtx-spark/specifications/) and [rates the shared interface at 300 GB/s](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/1.0.0/overview.html). Multiplying the transfer rate by the bus width gives `9.4 billion transfers/s × 256 bits ÷ 8 = 300.8 GB/s`. The 1.017 GB BF16 vocabulary projection sustained 281.9 GB/s in the single-position `microbench` test. End-to-end generation also runs attention, routes experts and selects tokens.

[DecodeRoofline.swift](Sources/QwenCore/DecodeRoofline.swift) estimates how fast the engine could stream the weights and recurrent state for each pass. The model uses decimal GB. It counts each distinct expert once per group and includes exact vocabulary rechecks. It omits activation and KV-cache traffic, kernel latency, compute, SSD reads and contention for shared memory. Cache hits and repeated reads can change actual DRAM traffic. The CLI's modeled GB/s divides the estimated bytes by wall time.

- **Ideal full DFlash2 block.** The target accepts all seven proposals and supplies a bonus token. All eight positions use the same eight experts per layer. Both vocabulary projections need only the minimum BF16 checks. The target reads 3.128 GB, the drafter 0.805 GB, the experts 0.552 GB and the recurrent state 0.189 GB. Streaming 4.674 GB takes 15.54 ms at peak bandwidth, giving `8 × 300.8 ÷ 4.674 ≈ 514.8 tokens/s`.
- **Repeated word with full drafting.** Qwen accepted all 224 proposals. The eight positions averaged 15.75 distinct experts per layer. Extra routes and vocabulary rechecks raised the modeled traffic to 5.242 GB per pass, for a **459.0 tokens/s** limit. Each block took 25.57 ms against a 17.43 ms bandwidth minimum.
- **Repeated word with text reuse.** Three blocks used the neural drafter. The other 29 reused earlier text, and Qwen verified every proposal. Draft traffic averaged 0.117 GB per block, down from 0.839 GB. Total modeled traffic fell to 4.521 GB, raising this workload's limit to **532.2 tokens/s**. Each block took 21.80 ms against a 15.03 ms minimum.

Each routed expert has three matrices with `2,048 × 512` four-bit weights, a scale per 16 weights and a four-byte global scale per matrix. With original scales, each distinct expert costs `3 × (524,288 + 65,536 + 4) = 1,769,484 bytes`. With packed scales it costs `3 × (524,288 + 49,152 + 4) = 1,720,332 bytes`. The GPU counts routes for both formats separately. The recurrent state occupies `30 × 32 × 128 × 128 × 4 = 62,914,560 bytes` per sequence. Ordinary decode reads and writes it once. Verification reads it once more before replaying the accepted prefix. With eight experts per layer and minimal vocabulary rechecks, ordinary decode streams about 3.806 GB per token for a **79.0 tokens/s** estimate.

### Measured decode rates

The [raw timings, byte counts and token digests](Benchmarks/Spark-Timings.json) compare `6ca5017` and `26bff78` on the same Spark. The earlier build has the same inference code as `807e583`. Each rate is the median of the last three of four runs and excludes the first token produced during prefill. The limit uses the new build's actual output count, routing, vocabulary checks and draft calls. Small changes can fall within run-to-run variation.

| Workload | Earlier tok/s | New tok/s | Change | Limit, tok/s | Share of limit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Repeated word, full drafting | 309.2 | **312.9** | +1.2% | 459.0 | 68.2% |
| Repeated word, verified reuse | 358.9 | **367.0** | +2.3% | 532.2 | 69.0% |
| Report editing, full drafting | 254.5 | **260.0** | +2.2% | 360.7 | 72.1% |
| Report editing, verified reuse | 276.6 | **282.4** | +2.1% | 386.7 | 73.0% |
| 3,129-token prompt | 144.4 | **147.0** | +1.8% | 227.3 | 64.7% |
| Math | 184.0 | **187.4** | +1.8% | 256.3 | 73.1% |
| Swift code | 171.6 | **176.8** | +3.0% | 241.3 | 73.3% |
| Technical prose | 84.0 | **85.1** | +1.3% | 114.5 | 74.3% |
| Math (greedy) | 61.0 | **61.6** | +1.0% | 78.5 | 78.5% |
| Swift code (greedy) | 60.8 | **62.2** | +2.3% | 79.0 | 78.7% |
| Technical prose (greedy) | 61.3 | **62.1** | +1.3% | 79.0 | 78.6% |
| Batch suite, 1 request with DFlash2 | 202.1 | **205.1** | +1.5% | 282.1 | 72.7% |
| Batch suite, 4 requests combined | 163.5 | **165.4** | +1.2% | 210.8 | 78.5% |
| Batch suite, 8 requests combined | 228.6 | **232.0** | +1.5% | 300.8 | 77.1% |

The repeated word was selected for perfect acceptance. In the report edit, Qwen accepted 150 of 154 proposals from prompt lookup and supplied corrections. The output changed the heading and last line while preserving all eight daily entries. With the dedicated Blackwell FP4/FP16 Tensor Core prefill kernels (`nvfp4_moe_*_prefill_tc`, `qsa_attention_prefill_*_tc`, `gdn_chunk16_fused_f16tc`), warm 3,129-token prompt prefill accelerated **2.98×** from `1,045.7` to **`3,121.2 tokens/s`** (`TTFT 1,002.5 ms`) and `T = 256` chunk forward fell **2.48×** from `218.45` to **`88.05 ms`** with zero decode regression and 100% AR/DFlash2 parity. The four- and eight-request rows give combined throughput across independent sequences.

For historical context, the initial Spark engine (`413a1d2`) delivered 142.3, 128.5 and 57.9 tokens/s on the first DFlash2 runs of math, code and prose. Its outputs diverged on the long prompt. Later builds wait before reusing pinned prompt buffers and select sparse attention positions deterministically.

### Reproduce and inspect

Build the release CLI and run [Measure-Spark.ps1](Benchmarks/Measure-Spark.ps1) in PowerShell. It uses an 8,192-token context. Repetition and report editing use reasoning off and a 257-token cap. The other cases use high reasoning effort with a 192-token cap on short requests and 96 tokens on long or batched requests.

```powershell
swift build -c release --product qwen-engine
.\.build\release\qwen-engine.exe selftest
.\.build\release\qwen-engine.exe profile --max-seq-len 8192 --repeat 7
.\Benchmarks\Measure-Spark.ps1 -Repeat 4 -CheckReference
.\Benchmarks\Measure-Spark.ps1 -Cases peak,copy -Repeat 4 -FullDraft
```

`bench` compares DFlash2 tokens with greedy output and checks prefix restoration. Both benchmark commands check token IDs across repeats. `-CheckReference` compares per-sequence token digests with a separate run using the original BF16 matrices and FP8 expert scales, full-width drafting and no prompt lookup. The repeated-word run and the batches of one, four and eight requests all matched this reference.

- The N1X loader enables lossless expert scale packing by default. Set `QWEN_PACK_EXPERT_SCALES=0` to use the original FP8 tables for every layer. The checkpoint stays untouched. Host-backed expert layers always use their original scales.
- On the N1X, greedy DFlash2 with no penalties can reuse a continuation after a 12-token exact match in the same request. [PromptLookup.swift](Sources/QwenCore/PromptLookup.swift) only indexes prompt tokens and committed output. A rejected token ends the match and gives DFlash2 at least one block before the next lookup. The engine still updates all five draft KV rings. Sampling uses the neural drafter. Set `QWEN_PROMPT_LOOKUP=0` or pass `-FullDraft` to the benchmark to measure DFlash2 on every block.
- The CLI reports draft sources, accepted proposals, modeled GB/s, actual time per pass and the bandwidth minimum. The Responses API includes `dflash2_model_drafts`, `prompt_lookup_steps`, `prompt_lookup_proposed`, `prompt_lookup_accepted` and `target_only_steps` in `qwen_engine_metrics`.
- The engine builds the optional N1X cache only with all expert layers resident and enough free space to leave at least 4 GiB or the configured reserve, whichever is larger. `QWEN_PACK_BF16=0` disables the cache and the index. Each 256-weight tile retains every BF16 mantissa bit and stores an exponent offset. Tiles too wide for the offset use the original matrix.
- A six-bit vocabulary index bounds the best possible score of each row. The engine recomputes every possible winner, including ties, with the original BF16 weights. This applies to greedy selection and the draft top 16. Sampling still uses the full target logits. Set `QWEN_HEAD_INDEX=0` to keep lossless packing and skip screening.
- Greedy DFlash2 on N1X verifies four positions when the drafter estimates less than 10% more output from eight. Set `QWEN_DRAFT_GAIN=0` to disable that choice. The final pass respects the remaining token and context budget.

---

## Requirements

- **Windows 10/11 (x64 or ARM64)** with **Swift 6.4+** (`x86_64-unknown-windows-msvc` or `aarch64-unknown-windows-msvc`), or **Linux x86_64 / aarch64** with Swift 6.4+ (not required when installing prebuilt release binaries)
- **NVIDIA Blackwell GPU** (`sm_120a` RTX 5090 or `sm_121a` RTX Spark N1X / DGX Spark GB10) with CUDA 12.8–13.5 driver & NVRTC/cuBLAS libraries (`nvrtc64_130_0.dll` + `cublas64_13.dll` on Windows, or `libnvrtc.so.13` + `libcublas.so.13` on Linux)
- **Disk space:** ~50 GiB free on an NVMe SSD for automatic runtime downloads of `RadixArk/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2` (or point `--model` / `--dflash-dir` at existing local copies)
- **Optional for building `qwen-studio` from source:** [`mweinbach/swift-rune`](https://github.com/mweinbach/swift-rune) checked out in `Vendor/swift-rune` (handled automatically by `install.ps1 -WithStudio` + `installers/apply-swift-rune-windows-patches.ps1`)

---

## Building From Source

```powershell
# Build the release Blackwell inference engine & CLI (~45s clean, ~10s incremental)
swift build -c release --product qwen-engine

# Build the Swift-Rune desktop Control Center UI (requires Vendor/swift-rune)
.\installers\apply-swift-rune-windows-patches.ps1
swift build -c release --product qwen-studio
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
