# v3 test results

R1 results generated 2026-11-04. Qwen3 test results added 2026-12-02. Design: `docs/preregistration_v3.md`, including Amendment 1.
Scripts: `experiments/v3/report_test_v3.py` (test) and `analyze_v3.py` (dev).

## Status
| Model | Selected config | Test status |
|---|---|---|
| R1-Distill-Qwen-1.5B | ours:A (dev rule branch 1) | **done**: kernel `hoang1711/reasoning-v3-test-r1` |
| Qwen3-1.7B | ours:D (dev rule branch 1, Amendment-1 dev re-run) | **done**: MATH-A and GSM8K300 in one notebook, MATH-B in another |

## DeepSeek-R1-Distill-Qwen-1.5B: test (MATH-500 + GSM8K-300, n=800)

| Method | Acc % (95% CI) | Δ vs vanilla (paired 95% CI) | W/L | p (McNemar, Holm) | Non-inferior (≥ −2.0) | Mean tok | tok ratio | wall ratio (Σ chunks) | Budget hit % | Probes/item | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 84.5 (81.9–87.0) | ref | | | | 3197 | 1.00 | 1.00 | 12.4 | 0.00 | 0 |
| deer | 82.9 (80.2–85.4) | -1.6 [-3.8, +0.5] | +32/−45 | 0.513 | no | 2010 | 0.63 | 0.73 | 6.1 | 6.75 | 0 |
| nowait | 83.4 (80.8–86.0) | -1.1 [-3.2, +1.0] | +32/−41 | 0.698 | no | 2368 | 0.74 | 0.67 | 6.8 | 0.00 | 0 |
| ours:A | 83.6 (81.0–86.2) | -0.9 [-3.0, +1.2] | +31/−38 | 0.698 | no | 1901 | 0.59 | 0.63 | 4.5 | 4.40 | 0 |

| Method | p50 item latency (s) | Throughput (tokens/s) |
|---|---|---|
| vanilla | 226.7 | 786.5 |
| deer | 78.0 | 680.3 |
| nowait | 135.2 | 875.1 |
| ours:A | 79.8 | 737.2 |

Latency is the median per-item elapsed time, including time queued during continuous batching. Throughput is total generated tokens (including probes) divided by the sum of chunk wall times (the maximum shard wall per chunk).

| Method | GSM8K acc / tok | MATH-500 acc / tok |
|---|---|---|
| vanilla | 86.0 / 2014 | 83.6 / 3907 |
| deer | 87.3 / 900 | 80.2 / 2675 |
| nowait | 85.7 / 1185 | 82.0 / 3078 |
| ours:A | 87.0 / 903 | 81.6 / 2499 |

Wall-clock per chunk (s; max over the 2 shards; all methods of a chunk ran in the same Kaggle session):

| Chunk | vanilla | deer | nowait | ours:A |
|---|---|---|---|---|
| GSM8K300 | 647 | 311 | 319 | 286 |
| MATH-A | 1272 | 984 | 928 | 900 |
| MATH-B | 1333 | 1068 | 918 | 877 |

Exit reasons: vanilla: {'think_end': 701, 'budget': 99}; deer: {'probe_conf': 629, 'think_end': 122, 'budget': 49}; nowait: {'think_end': 746, 'budget': 54}; ours:A: {'probe_conf': 632, 'think_end': 132, 'budget': 36}


### Reading (R1, test)
- No method meets the pre-registered non-inferiority margin of −2.0 pt, because every CI lower bound is below −2.
- ours:A has the smallest point loss (−0.9 pt [−3.0, +1.2]). It uses the fewest tokens (0.59×) and the least wall-clock time (0.63×).
- NoWait is faster in wall-clock than DEER (0.67 vs 0.73) even though it generates more tokens (0.74 vs 0.63). Probe requests and serialization cost wall time under continuous batching, so a token ratio overstates the speed-up of probe-based methods.
- None of the differences vs vanilla is significant after Holm correction (p ≥ 0.51).

## Qwen3-1.7B: test (MATH-500 + GSM8K-300, n=800)

| Method | Acc % (95% CI) | Δ vs vanilla (paired 95% CI) | W/L | p (McNemar, Holm) | Non-inferior (≥ −2.0) | Mean tok | tok ratio | wall ratio (Σ chunks) | Budget hit % | Probes/item | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 84.5 (82.0–87.0) | ref | | | | 3599 | 1.00 | 1.00 | 11.8 | 0.00 | 0 |
| deer | 86.5 (84.0–88.8) | +2.0 [-0.1, +4.1] | +48/−32 | 0.279 | yes | 2057 | 0.57 | 1.03 | 4.8 | 6.49 | 0 |
| nowait | 85.8 (83.4–88.2) | +1.2 [-0.5, +3.0] | +32/−22 | 0.441 | yes | 3090 | 0.86 | 0.81 | 9.1 | 0.00 | 0 |
| ours:D | 85.6 (83.2–88.0) | +1.1 [-1.2, +3.4] | +47/−38 | 0.441 | yes | 1893 | 0.53 | 0.71 | 3.8 | 4.17 | 0 |

| Method | p50 item latency (s) | Throughput (tokens/s) |
|---|---|---|
| vanilla | 1262.1 | 192.3 |
| deer | 236.5 | 106.8 |
| nowait | 735.9 | 204.1 |
| ours:D | 231.0 | 142.8 |

Latency is the median per-item elapsed time, including time queued during continuous batching. Throughput is total generated tokens (including probes) divided by the sum of chunk wall times (the maximum shard wall per chunk).

| Method | GSM8K acc / tok | MATH-500 acc / tok |
|---|---|---|
| vanilla | 89.7 / 2190 | 81.4 / 4445 |
| deer | 90.0 / 950 | 84.4 / 2721 |
| nowait | 90.0 / 1747 | 83.2 / 3896 |
| ours:D | 90.7 / 916 | 82.6 / 2480 |

Wall-clock per chunk (s; max over the 2 shards; all methods of a chunk ran in the same Kaggle session):

| Chunk | vanilla | deer | nowait | ours:D |
|---|---|---|---|---|
| GSM8K300 | 2238 | 678 | 1337 | 537 |
| MATH-A | 6700 | 8972 | 5597 | 5899 |
| MATH-B | 6034 | 5753 | 5179 | 4168 |

Exit reasons: vanilla: {'think_end': 706, 'budget': 94}; deer: {'probe_conf': 712, 'think_end': 50, 'budget': 38}; nowait: {'think_end': 727, 'budget': 73}; ours:D: {'probe_conf': 724, 'think_end': 29, 'probe_agree': 17, 'budget': 30}

### Reading (Qwen3, test)

- All three methods meet the pre-registered non-inferiority margin of −2.0 percentage points. The paired interval for ours:D is [−1.2, +3.4] percentage points. No method has a statistically significant accuracy difference versus vanilla after Holm correction.
- ours:D reduces mean tokens (including probes) by about 47% and summed chunk wall time by about 29%. NoWait is faster on MATH-A. DEER uses 43% fewer tokens yet takes about 3% longer overall, driven by MATH-A.
- All six shards reported completion. Each of the four methods covers the same 800 test IDs, with all shard timings present and zero recorded inference errors.

### Qwen3 Kaggle outputs

Both runs used notebook version 1. The archives under `experiments/v3/raw/` are the original downloads. Each archive extracts into `results_v3/` and contains distinct chunk directories.

| Chunks | Kaggle notebook | Local archive | SHA-256 |
|---|---|---|---|
| MATH-A, GSM8K300 | [reasoning-v3-qwen3-test-ag](https://www.kaggle.com/code/anphmththi/reasoning-v3-qwen3-test-ag) | `v3_qwen3_test_ag.tar.gz` | `c36751b1cb7b9130fa3c3468a1cd4bc97242eb3ffef6ae7eda9ee3437eb0eca0` |
| MATH-B | [reasoning-v3-qwen3-test-b](https://www.kaggle.com/code/anphmththi/reasoning-v3-qwen3-test-b) | `v3_qwen3_test_b.tar.gz` | `9e8826d0e510379329baad60c5f10b17224ed746bc7cafe710d8adfe23f1ec9e` |

## Qwen3-1.7B dev re-run with the official DEER-Qwen3 exit rule (Amendment 1)
Vanilla and nowait are reused from dev2. Wall ratios compare different Kaggle sessions.

### Qwen3-1.7B-dev (n=300)

| Method | n | Acc % (95% CI) | Δ vs vanilla (paired 95% CI) | W/L | p (McNemar) | Mean tok (incl. probe) | tok ratio (paired) | Wall s | wall ratio (same shards) | Budget hit % | Probes/item | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 300 | 88.7 (85.0–92.0) | ref |  |  | 3261 | 1.00 | 4867 | 1.00 | 9.7 | 0.00 | 0 |
| deer | 300 | 88.3 (84.7–91.7) | -0.3 [-3.3, +2.7] | +9/−10 | 1 | 1882 | 0.58 | 2069 | 0.43 | 3.7 | 6.25 | 0 |
| nowait | 300 | 86.3 (82.3–90.0) | -2.3 [-5.0, +0.3] | +6/−13 | 0.167 | 2847 | 0.87 | 4353 | 0.89 | 10.0 | 0.00 | 0 |
| ours:A | 300 | 90.3 (87.0–93.3) | +1.7 [-1.0, +4.3] | +12/−7 | 0.359 | 1894 | 0.58 | 1996 | 0.41 | 3.7 | 4.35 | 0 |
| ours:B | 300 | 87.7 (84.0–91.0) | -1.0 [-4.0, +2.0] | +8/−11 | 0.648 | 1804 | 0.55 | 1772 | 0.36 | 3.7 | 4.02 | 0 |
| ours:C | 300 | 86.0 (82.0–89.7) | -2.7 [-5.7, +0.3] | +5/−13 | 0.0963 | 1808 | 0.55 | 1850 | 0.38 | 4.3 | 4.03 | 0 |
| ours:D | 300 | 88.3 (84.7–91.7) | -0.3 [-3.3, +2.3] | +9/−10 | 1 | 1782 | 0.55 | 1740 | 0.36 | 4.0 | 3.92 | 0 |

| Method | GSM8K-dev acc / tok | MATH-dev acc / tok |
|---|---|---|
| vanilla | 94.7 / 1864 | 82.7 / 4657 |
| deer | 92.7 / 895 | 84.0 / 2868 |
| nowait | 93.3 / 1511 | 79.3 / 4183 |
| ours:A | 94.7 / 884 | 86.0 / 2904 |
| ours:B | 93.3 / 856 | 82.0 / 2753 |
| ours:C | 93.3 / 832 | 78.7 / 2783 |
| ours:D | 93.3 / 836 | 83.3 / 2728 |

**Dev-selected (pre-registered rule): ours:D**

