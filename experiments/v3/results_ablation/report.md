# Qwen3-1.7B Single-Factor Ablation on dev 300 (`n = 300`)

Kernel: `anphmththi/reasoning-v3-qwen3-ablation` (Kaggle 2×T4, DP=2, vLLM 0.28.0, `budget=8192`, `think_close=1`, all 4 methods in one session).
Accuracy graded on Kaggle with `math-verify==0.9.0` (`quick_eval.md`); token/probe/request/wall-clock metrics extracted from `shard*/timings.jsonl` and `shard*/*.jsonl.gz`.

## Overall Summary (`n = 300`: 150 GSM8K-dev + 150 MATH-dev)

| Method | Factor toggled vs `deer` | Overall Acc % (Δ vs `deer`) | GSM8K Acc / Tok | MATH Acc / Tok | Mean tok (incl. probe) | Probes/item | Total reqs | Wall max (s) | Wall ratio | Budget hit % | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deer` | baseline (`lam=0.95, gap=0, agree=0, loop=False`) | 88.7 (266/300, ref) | 92.7% / 936 | 84.7% / 2939 | 1937.7 | 6.74 | 4370 | 2572.3 | 1.00× | 3.7% (11) | 0 |
| `ours:gap96` | `min_gap=96` only | 89.3 (268/300, +0.7 pt) | 94.0% / 872 | 84.7% / 3016 | 1944.0 | 4.40 | 3714 | 2375.3 | 0.92× | 4.7% (14) | 0 |
| `ours:lam90` | `lam=0.90` only | 89.0 (267/300, +0.3 pt) | 92.0% / 849 | 86.0% / 2682 | 1765.6 | 5.80 | 3793 | 1921.9 | 0.75× | 2.7% (8) | 0 |
| `ours:agree3` | `agree=3, lam_low=0.50` only | 86.3 (259/300, −2.3 pt) | 92.7% / 843 | 80.0% / 2790 | 1816.5 | 5.70 | 3743 | 2192.1 | 0.85× | 3.3% (10) | 0 |

## Exit Reasons

- `deer`: `probe_conf=276`, `think_end=13`, `budget=11`
- `ours:gap96`: `probe_conf=271`, `think_end=15`, `budget=14`
- `ours:lam90`: `probe_conf=287`, `think_end=5`, `budget=8`
- `ours:agree3`: `probe_conf=255`, `probe_agree=24`, `think_end=11`, `budget=10`

## Key Takeaways

1. **`min_gap=96` (`ours:gap96`)** is a clean systems win without losing accuracy: cuts probes/item by **34.7%** (`6.74 → 4.40`), total vLLM requests by **15.0%** (`4370 → 3714`), and wall-clock by **7.7%** (`2572 → 2375 s`), with `+0.7 pt` accuracy (`89.3%` vs `88.7%`).
2. **`lam=0.90` (`ours:lam90`)** delivers the strongest single-factor Pareto gain: **`89.0%`** (`+0.3 pt`), **−8.9% tokens** (`1938 → 1766`), **−25.3% wall-clock** (`2572 → 1922 s`), and lowest budget-hit rate (`2.7%`).
3. **`agree=3` (`ours:agree3`)** degrades MATH-dev accuracy sharply (`84.7% → 80.0%`, **−4.7 pt**; overall **−2.3 pt**), with `24/300` (`8.0%`) items exiting via `probe_agree`. This explains why `ours:D` (which combines `lam=0.90`, `min_gap=96`, and `agree=3`) underperformed `ours:lam90` on MATH-dev (`83.3%` vs `86.0%`).
