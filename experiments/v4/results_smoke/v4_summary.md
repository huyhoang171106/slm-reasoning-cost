## Qwen3-1.7B — v4 Multi-turn Code-Interpreter Reasoning Agent (n=12)

| Method | Acc % (95% CI) | Δ vs agent_vanilla | W/L | p (Holm) | Non-inf (≥−3.0) | Mean tok | tok ratio | wall ratio | Turns | Tool % | Tool ok % | Errors |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `agent_vanilla` | 91.7 (75.0–100.0) | ref | | | | 1741 | 1.00× | 1.00× | 1.42 | 41.7% | 100.0% | 0 |
| `agent_nowait` | 83.3 (58.3–100.0) | -8.3 [-25.0, +0.0] | +0/−1 | 1 | no | 1411 | 0.81× | 0.68× | 1.42 | 25.0% | 100.0% | 0 |
| `agent_ours:D` | 83.3 (58.3–100.0) | -8.3 [-25.0, +0.0] | +0/−1 | 1 | no | 960 | 0.55× | 0.38× | 1.58 | 41.7% | 100.0% | 0 |

### Stratified breakdown (MATH Levels 3–5 & GSM8K)

| Stratum (n) | `agent_vanilla` Acc / Tok (tools) | `agent_nowait` Acc / Tok (tools) | `agent_ours:D` Acc / Tok (tools) |
|---|---:|---:|---:|
