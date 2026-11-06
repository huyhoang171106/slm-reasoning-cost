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
