# v3 dev results (dev = 150 GSM8K-train + 150 MATH-train; not the test set)

Generated 2026-11-04 ~03:50 +07.
- Source: `experiments/v3/kaggle_out/dev2/results_v3` (extract `experiments/v3/raw/v3_raw_outputs.tar.gz`) (kernel `hoang1711/reasoning-v3-dev2`, COMPLETE). Qwen3 vanilla plus nowait shard0 come from the first dev kernel.
- Analysis: `analyze_v3.py ... --select-dev` → `experiments/v3/results_dev/report.md`. The grader includes the 2026-11-03 fixes.

> **Warning: Qwen3 `deer` / `ours:*` rows below were produced with a DEER implementation that lacks the official Qwen3 exit rule** (see Amendment 1 in
> `docs/preregistration_v3.md`). They were re-run in `hoang1711/reasoning-v3-qwen3-devfix`. The corrected numbers are in `experiments/v3/results_devfix/report.md` and `reports/v3_test_results.md`. Do not cite the rows below as DEER results.
> R1 and Qwen3.5 rows are final for dev. Qwen3.5-2B is exploratory only (excluded from test).

## Pre-registered selection
| Model | Selected | Rule branch |
|---|---|---|
| R1-Distill-1.5B | ours:A | 1 (eligible, fewest tokens) |
| Qwen3-1.7B (pre-fix) | ours:A | 2 (no config within 1 pt of vanilla) → superseded by devfix |
| Qwen3.5-2B (exploratory) | ours:C | 1 |

## Observations (dev, n=300 per row; differences are paired vs vanilla)
- **R1:**
  - DEER: −0.3 pt [−4.3, +3.3], token ratio 0.60, wall ratio 0.62.
  - ours:A: +0.7 pt [−3.0, +4.3], token ratio 0.56, wall ratio 0.59.
  - ours:B–D cut wall time to 0.27–0.37 of vanilla, at −1.7 to −3.0 pt (CIs include 0).
- **Qwen3.5-2B:** vanilla hits the 8192 budget on 70.7% of items (thinking loops) and gets 51.3%. Every probe-based method gains about +22 to +26 pt while using 0.28–0.52× the tokens.
- **Qwen3 nowait:** −2.3 pt [−5.0, +0.3], token ratio 0.87, wall ratio 0.89.
- **Caveat:** the Qwen3 vanilla/nowait shard0 timings come from a different Kaggle session than the other methods.

## System benchmark (64 GSM8K-train items, budget 2048, 1×T4 each, vanilla)
| Config | wall s | gen tok/s | mean gen tok |
|---|---|---|---|
| Qwen3 base (CUDA graphs, APC, priority, 256 seqs, per-request seed) | 338 | 306 | 1619 |
| Qwen3 eager (no CUDA graphs) | 344 | 301 | 1619 |
| Qwen3 no per-request seed | 320 | 312 | 1561 |
| Qwen3 max_num_seqs 32 | 393 | 261 | 1603 |
| R1 base | 110 | 822 | 1408 |
| R1 no per-request seed | 126 | 758 | 1490 |

Source: `kaggle_out/dev2/results_v3/sys2-*/shard0/timings.jsonl`. Summary:
- CUDA graphs give no measurable gain on T4 here.
- Capping concurrency at 32 costs about 15% throughput.
- R1 runs about 2.7× faster than Qwen3 in tok/s. Hypothesis, not tested: Qwen3's 4× larger KV cache (8 vs 2 KV heads).

## Full dev tables
### DeepSeek-R1-Distill-Qwen-1.5B-dev (n=300)

| Method | n | Acc % (95% CI) | Δ vs vanilla (paired 95% CI) | W/L | p (McNemar) | Mean tok (incl. probe) | tok ratio (paired) | Wall s | wall ratio (same shards) | Budget hit % | Probes/item | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 300 | 87.7 (84.0–91.3) | ref |  |  | 2793 | 1.00 | 1038 | 1.00 | 9.7 | 0.00 | 0 |
| deer | 300 | 87.3 (83.3–91.0) | -0.3 [-4.3, +3.3] | +17/−18 | 1 | 1674 | 0.60 | 642 | 0.62 | 3.7 | 5.05 | 0 |
| nowait | 300 | 86.7 (82.7–90.3) | -1.0 [-5.0, +3.0] | +16/−19 | 0.736 | 2068 | 0.74 | 755 | 0.73 | 7.0 | 0.00 | 0 |
| ours:A | 300 | 88.3 (84.7–91.7) | +0.7 [-3.0, +4.3] | +16/−14 | 0.856 | 1568 | 0.56 | 617 | 0.59 | 3.0 | 3.45 | 0 |
| ours:B | 300 | 86.0 (82.0–89.7) | -1.7 [-5.3, +2.0] | +14/−19 | 0.487 | 1267 | 0.45 | 366 | 0.35 | 0.3 | 2.34 | 0 |
| ours:C | 300 | 85.7 (81.7–89.3) | -2.0 [-6.0, +1.7] | +14/−20 | 0.392 | 1138 | 0.41 | 279 | 0.27 | 0.0 | 2.01 | 0 |
| ours:D | 300 | 84.7 (80.7–88.7) | -3.0 [-6.3, +0.3] | +10/−19 | 0.136 | 1230 | 0.44 | 389 | 0.37 | 0.3 | 2.33 | 0 |

| Method | GSM8K-dev acc / tok | MATH-dev acc / tok |
|---|---|---|
| vanilla | 92.0 / 1784 | 83.3 / 3802 |
| deer | 92.0 / 797 | 82.7 / 2551 |
| nowait | 92.7 / 1138 | 80.7 / 2999 |
| ours:A | 90.7 / 762 | 86.0 / 2375 |
| ours:B | 90.7 / 741 | 81.3 / 1793 |
| ours:C | 90.7 / 728 | 80.7 / 1549 |
| ours:D | 90.7 / 723 | 78.7 / 1736 |

**Dev-selected (pre-registered rule): ours:A**

### Qwen3-1.7B-dev (n=300)

| Method | n | Acc % (95% CI) | Δ vs vanilla (paired 95% CI) | W/L | p (McNemar) | Mean tok (incl. probe) | tok ratio (paired) | Wall s | wall ratio (same shards) | Budget hit % | Probes/item | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 300 | 88.7 (85.0–92.0) | ref |  |  | 3261 | 1.00 | 4867 | 1.00 | 9.7 | 0.00 | 0 |
| deer | 300 | 79.3 (74.7–84.0) | -9.3 [-13.0, -5.7] | +3/−31 | 7.66e-07 | 1230 | 0.38 | 887 | 0.18 | 0.7 | 3.18 | 0 |
| nowait | 300 | 86.3 (82.3–90.0) | -2.3 [-5.0, +0.3] | +6/−13 | 0.167 | 2847 | 0.87 | 4353 | 0.89 | 10.0 | 0.00 | 0 |
| ours:A | 300 | 80.0 (75.7–84.3) | -8.7 [-12.3, -5.0] | +3/−29 | 2.56e-06 | 1304 | 0.40 | 1029 | 0.21 | 1.3 | 2.47 | 0 |
| ours:B | 300 | 79.3 (75.0–83.7) | -9.3 [-13.0, -6.0] | +2/−30 | 2.46e-07 | 1108 | 0.34 | 672 | 0.14 | 0.3 | 1.91 | 0 |
| ours:C | 300 | 77.3 (72.7–82.0) | -11.3 [-15.0, -7.7] | +1/−35 | 1.08e-09 | 983 | 0.30 | 406 | 0.08 | 0.0 | 1.60 | 0 |
| ours:D | 300 | 75.0 (70.0–79.7) | -13.7 [-17.7, -9.7] | +3/−44 | 2.46e-10 | 972 | 0.30 | 445 | 0.09 | 0.0 | 1.60 | 0 |

| Method | GSM8K-dev acc / tok | MATH-dev acc / tok |
|---|---|---|
| vanilla | 94.7 / 1864 | 82.7 / 4657 |
| deer | 94.0 / 784 | 64.7 / 1676 |
| nowait | 93.3 / 1511 | 79.3 / 4183 |
| ours:A | 92.0 / 754 | 68.0 / 1854 |
| ours:B | 92.7 / 723 | 66.0 / 1494 |
| ours:C | 92.7 / 704 | 62.0 / 1261 |
| ours:D | 91.3 / 681 | 58.7 / 1263 |

**Dev-selected (pre-registered rule): ours:A**

### Qwen3.5-2B-dev (n=300)

| Method | n | Acc % (95% CI) | Δ vs vanilla (paired 95% CI) | W/L | p (McNemar) | Mean tok (incl. probe) | tok ratio (paired) | Wall s | wall ratio (same shards) | Budget hit % | Probes/item | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 300 | 51.3 (45.7–57.0) | ref |  |  | 7028 | 1.00 | 2901 | 1.00 | 70.7 | 0.00 | 0 |
| deer | 300 | 76.0 (71.0–80.7) | +24.7 [+19.3, +30.3] | +79/−5 | 3.4e-18 | 3657 | 0.52 | 2268 | 0.78 | 19.3 | 13.58 | 0 |
| nowait | 300 | 59.0 (53.3–64.7) | +7.7 [+2.7, +12.3] | +38/−15 | 0.00219 | 6482 | 0.92 | 2649 | 0.91 | 60.0 | 0.00 | 0 |
| ours:A | 300 | 74.7 (69.7–79.7) | +23.3 [+18.0, +28.7] | +74/−4 | 9.96e-18 | 3326 | 0.47 | 1395 | 0.48 | 14.7 | 6.84 | 0 |
| ours:B | 300 | 77.0 (72.0–82.0) | +25.7 [+20.3, +31.0] | +80/−3 | 1.97e-20 | 2276 | 0.32 | 737 | 0.25 | 1.7 | 3.21 | 0 |
| ours:C | 300 | 73.3 (68.7–78.3) | +22.0 [+17.3, +27.3] | +69/−3 | 2.64e-17 | 1986 | 0.28 | 669 | 0.23 | 1.3 | 2.72 | 0 |
| ours:D | 300 | 75.7 (70.7–80.3) | +24.3 [+19.3, +29.7] | +76/−3 | 2.72e-19 | 2139 | 0.30 | 745 | 0.26 | 0.7 | 3.09 | 0 |

| Method | GSM8K-dev acc / tok | MATH-dev acc / tok |
|---|---|---|
| vanilla | 72.0 / 6497 | 30.7 / 7558 |
| deer | 88.0 / 2359 | 64.0 / 4955 |
| nowait | 80.7 / 5707 | 37.3 / 7257 |
| ours:A | 86.0 / 2011 | 63.3 / 4642 |
| ours:B | 86.7 / 1785 | 67.3 / 2767 |
| ours:C | 85.3 / 1585 | 61.3 / 2387 |
| ours:D | 86.7 / 1725 | 64.7 / 2553 |

**Dev-selected (pre-registered rule): ours:C**

