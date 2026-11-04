# v3 test: pre-registration

Fixed 2026-11-03 ~20:20 +07. At this time dev2 was running and no DEER/ours dev result had been seen. The only results seen were Qwen3 vanilla (300) and nowait (150).
The goals are an objective comparison and a short enough run for a small paper. Nothing below may change after seeing dev2 or test numbers. Any deviation must be reported as a deviation.

## Why the original test plan was cut (observed, not assumed)
- Dev throughput on T4: Qwen3-1.7B vanilla, 150 items per GPU, took 4161–4867 s (`kaggle_out/dev/.../timings.jsonl`).
- The original test of 2319 items × 5 methods × 3 models would need more than 60 GPU-h. The Kaggle quota is about 30 h/week.

## Test sets
- **MATH-500**: all 500 problems (standard benchmark).
- **GSM8K test**: 300 problems sampled with `random.Random(2026).sample` from the 1319 sorted ids. File: `data/test_small_v3.jsonl`.
- ARC-Challenge is dropped. Reason: time. It is out-of-domain MCQ and has no dev data.

## Models
- `Qwen/Qwen3-1.7B` (thinking)
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
- Qwen3.5-2B is excluded from test. Whatever dev2 produces for it is reported as exploratory only.

## Methods (test)
- Methods: `vanilla`, `nowait`, `deer`, and `ours:<S_model>`.
- `S_model` is chosen on that model's dev results by this rule:
  1. Eligible: `ours:*` configs with all 300 dev items finished and dev acc ≥ vanilla dev acc − 1.0 pt.
  2. Among eligible configs, pick the fewest mean tokens (probe tokens included). Tie-break: higher accuracy.
  3. If no config is eligible, pick the highest dev accuracy among complete `ours:*` configs. Tie-break: fewer tokens.
  4. If no `ours:*` config is complete, test `ours:A`.
- Not run on test, to save time:
  - `ours:A` as an ablation. The ablation is reported on dev only.
  - `samples` / parallel voting.

## Settings (identical to dev; no tuning on test)
| Setting | Value |
|---|---|
| Thinking budget | 8192, with budget forcing |
| Conclusion cap | 512 tokens (the dev limitation is kept for comparability and reported) |
| Sampling | Qwen3: T=0.6, top_p=0.95, top_k=20; R1: T=0.6, top_p=0.95 |
| Seeds | per-request |
| vLLM 0.28.0 | fp16, CUDA graphs, prefix caching, priority scheduling, max_num_seqs 256, gpu_util 0.92 |
| Parallelism | DP=2 on 2×T4 |
| Grader | `grader_v3.py` at the commit used for dev2 analysis. Fixes made before test are listed in the plan log |

Kernel packing: each kernel runs **all 4 methods on its chunk**, so wall-clock ratios are always within one session. The chunks are:
- MATH-500 halves A and B (sorted ids, alternating);
- GSM8K-300.

## Metrics and decision rules
- **Primary metrics, per model, pooled over MATH-500 + GSM8K-300 (800 items):**
  - accuracy;
  - paired difference vs vanilla with a bootstrap 95% CI;
  - exact McNemar p, Holm-corrected over the 3 comparisons per model;
  - mean generated tokens, probe tokens included;
  - token ratio vs vanilla.
- **"No accuracy loss" (non-inferior)** is claimed only if the lower bound of the paired 95% CI is ≥ −2.0 pt.
- **Wall-clock:** per chunk, the method wall time (max over the 2 shards) divided by vanilla's in the same kernel. Pooled wall ratio = sum of method walls / sum of vanilla walls.
- **Secondary metrics:**
  - per-dataset numbers;
  - budget-hit rate;
  - probes per item;
  - exit reasons;
  - p50 latency;
  - tok/s.
- **Reporting:** every number comes from analysis outputs on disk. Cross-session timing variance is reported as a limitation. The dev shards differed by 17% (4161 s vs 4867 s).

## Amendment 1 (2026-11-04 ~03:40 +07): made after seeing dev2, before any test run
- **Trigger.** On Qwen3 dev, DEER and ours lost about 18 pt on MATH. 176/289 DEER exits happened at the first probe, with a median of 409 thinking tokens. R1 did not show this.
- **Cause: a fidelity bug in our DEER baseline.** The official repo (github.com/iie-ycx/DEER, `vllm-deer-qwen3.py` and its README) uses an extra exit condition for Qwen3 models, because they are over-confident: the model must emit `</think>` right after the trial answer. Our implementation did not have this.
- **Fix.** New engine flag `--think_close 1`:
  - applies to Qwen3-1.7B only (`deer` and all `ours:*`, which share the probe);
  - the probe may continue up to `</think>` (max 24 tokens);
  - confidence is set to 0 unless `</think>` follows the answer.
  - Mock-tested in `test_engine_mock.py`.
- **Scope.** R1 is unchanged. The paper's Eq. 4 uses a geometric mean, which we keep; the repo default for R1 is an arithmetic mean. We note this in the report. Qwen3.5 stays exploratory and unchanged.
- **Consequence.**
  - Qwen3 dev is re-run for `deer` and `ours:A-D` with the fix.
  - `vanilla` and `nowait` are reused, since the probe does not affect them.
  - The Qwen3 test selection uses the re-run dev results and the same rule.
  - Both the buggy and the fixed dev results are reported.
