# RTX Spark quality regression results

**The optimized expert and DeltaNet projections preserved all 2,322 answers and all 71,824 generated tokens, including reasoning.** All five builds produced the same token streams with DFlash2. No question changed grade.

We ran `26bff78` on a 6,144-core RTX Spark N1X under Windows ARM64 with Swift 6.4.2. The engine fused DeltaNet input projections and packed the FP8 expert scales losslessly in 35 of 40 layers. We compared fresh predictions with cached outputs from the initial Spark engine (`413a1d2`), the first decode optimization (`7c7349e`), the grouped expert update (`a978c21`) and the previous engine with verified text reuse (`807e583`). All used the same Qwen4-35B-A3B NVFP4 target and DFlash2 checkpoints. The [machine-readable report](Quality-Results.json) records the source and prompt hashes, scores, per-suite token hashes and paired counts.

## Accuracy with DFlash2

| Test | Correct per build | Accuracy | Identical token streams | Unparseable | At token cap |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 1,105/1,172 | 94.3% | 1,172/1,172 | 4 | 152 |
| BBH five-object logic | 157/250 | 62.8% | 250/250 | 24 | 28 |
| CRUXEval-O | 381/800 | 47.6% | 800/800 | 248 | 98 |
| GSM8K sample | 98/100 | 98.0% | 100/100 | 0 | 0 |

The cap and formatting counts overlap. On the logic set, 24 responses hit the cap before a readable choice. On the Python set, 248 responses failed the single-literal rule, including 98 that reached the cap. Explanatory prose was a common cause. The strict code score includes these formatting failures.

These comparisons cover deterministic generation on the specified prompts. They cannot establish equivalence for arbitrary prompts, sampling distributions or other inference implementations. Separate [performance checks](../README.md#dflash2-peak-and-measured-speed) cover a 3,129-token prompt, prefix restoration and simultaneous requests. A report edit exercised both successful and rejected lookups. Qwen accepted 150 of 154 proposals from the prompt and reproduced the greedy token sequence exactly.

The previous and optimized engines (`807e583` and `26bff78`) verified the same number of DFlash2 blocks on every question, 15,424 blocks in total. Both used the same drafting policy.

## Independent greedy check

On `26bff78` we repeated 100 questions, 25 per suite, with DFlash2, prompt lookup, BF16 packing, expert scale packing and vocabulary screening disabled. The plain greedy run recorded zero speculative verification passes. All **100 final answers and all 5,756 generated tokens** matched the default DFlash2 run on those same questions. These 100 questions are a subset of the 2,322 above.

## How the comparison works

We ran one user message per question through the Swift chat encoder with an 8,192-token context, temperature zero, seed 42 and prefix caching disabled. Each revision had its own release build and CUDA source directory. The common [Swift driver](QualityRunner.swift) sent the model only the prompt and generation settings. The [Python evaluator](Evaluate-Quality.py) downloaded the public data, verified SHA-256 checksums, kept answer keys outside the engine and scored every item locally. It never executed generated code.

| Public source | Questions | Prompt and scoring rule |
| :--- | ---: | :--- |
| [AI2 ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | 1,172 | Entire test split. Map numeric option labels to letters in order. Score the first option letter, optionally in parentheses or bold. |
| [BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard/blob/main/bbh/logical_deduction_five_objects.json) | 250 | All five-object logical deduction problems. Apply the same leading-letter rule. |
| [CRUXEval-O](https://github.com/facebookresearch/cruxeval) | 800 | All Python output-prediction problems. Require a single Python literal, optionally in a fenced block. Compare its type and value to the key. |
| [GSM8K](https://github.com/openai/grade-school-math) | 100 | Rank test questions by SHA-256 of `spark-quality-v1:` followed by the UTF-8 question. Take the first 100 after excluding the performance benchmark's duck problem. Compare the final `####` number or a lone numeric answer as a decimal. |

The two multiple-choice sets used reasoning off and a 16-token cap. CRUXEval-O used reasoning off and 256 tokens. GSM8K used high reasoning effort and 2,048 tokens. These are custom zero-shot prompts for detecting changes across engine builds. The scores depend on answer formatting and token budgets. They are unsuitable for direct comparisons with published leaderboard results, which use other prompts, sampling or scoring rules.

The runner preserves final answers and hashes the complete emitted token ID sequence, including reasoning, as SHA-256 over little-endian signed 32-bit integers. The report compares the answers and these hashes by question ID. A response that reaches its cap still counts if the requested answer is present. Unparseable responses count as wrong. No questions are removed after scoring.

## Reproduce

Use Python 3.12 or later, Swift 6.3 or later, Git with the named commits available and the normal CUDA prerequisites. The default checkpoint directories are `~/models/Qwen4-35B-A3B-NVFP4` and `~/models/Qwen4-35B-A3B-Dflash2`. Pass `--model` and `--dflash-dir` to override them. Build only revisions you trust.

```powershell
python Benchmarks/Evaluate-Quality.py --revisions 413a1d2 7c7349e a978c21 807e583 26bff78 --reference 25 --require-identical
```

The first revision is the baseline. Pass `worktree` as the last revision to evaluate local edits. `--reference 25` also checks the first 25 questions per suite from the last revision with DFlash2, the packed BF16 cache, expert scale packing and the vocabulary index disabled. The greedy reference uses the checkpoint's FP8 scales and the same NVFP4 expert weights. Use `--per-suite 2` for a short smoke test. The `--require-identical` flag returns a failing status on any token difference after writing the report. Run `python Benchmarks/test_quality.py` for the offline parser and regression checks.

Data, builds and resumable predictions stay under `.build/quality/`. `summary.json` contains scores, token hashes, matching counts and IDs of changed grades. The cache key includes source and request hashes, mode, model paths, file sizes and modification times. Use `--fresh` to bypass cached predictions after changing the hardware, compiler or driver.
