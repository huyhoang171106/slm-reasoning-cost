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
