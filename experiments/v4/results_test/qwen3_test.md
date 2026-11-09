## Qwen3-1.7B — v4 Multi-turn Code-Interpreter Reasoning Agent (n=200)

| Method | Acc % (95% CI) | Δ vs agent_vanilla | W/L | p (Holm) | Non-inf (≥−3.0) | Mean tok | tok ratio | wall ratio | Turns | Tool % | Tool ok % | Errors |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `agent_vanilla` | 71.0 (65.0–77.0) | ref | | | | 2078 | 1.00× | 1.00× | 1.25 | 21.0% | 98.0% | 0 |
| `agent_nowait` | 71.5 (64.5–77.5) | +0.5 [-4.5, +5.5] | +14/−13 | 1 | no | 1892 | 0.91× | 0.89× | 1.22 | 18.0% | 97.7% | 0 |
| `agent_ours:D` | 79.5 (74.0–85.0) | +8.5 [+3.0, +14.5] | +26/−9 | 0.012 | yes | 1297 | 0.62× | 0.56× | 1.16 | 12.5% | 100.0% | 0 |

### Stratified breakdown (MATH Levels 3–5 & GSM8K)

| Stratum (n) | `agent_vanilla` Acc / Tok (tools) | `agent_nowait` Acc / Tok (tools) | `agent_ours:D` Acc / Tok (tools) |
|---|---:|---:|---:|
| MATH-L3 (50) | 86.0% / 1827 (0.18) | 82.0% / 1634 (0.24) | 92.0% / 1118 (0.16) |
| MATH-L4 (50) | 64.0% / 2380 (0.14) | 68.0% / 2256 (0.14) | 80.0% / 1479 (0.04) |
| MATH-L5 (50) | 40.0% / 2987 (0.02) | 46.0% / 2852 (0.04) | 54.0% / 1988 (0.02) |
| GSM8K (50) | 94.0% / 1119 (0.64) | 90.0% / 826 (0.46) | 92.0% / 604 (0.40) |
