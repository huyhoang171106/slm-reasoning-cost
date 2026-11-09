## DeepSeek-R1-Distill-Qwen-1.5B — v4 Multi-turn Code-Interpreter Reasoning Agent (n=200)

| Method | Acc % (95% CI) | Δ vs agent_vanilla | W/L | p (Holm) | Non-inf (≥−3.0) | Mean tok | tok ratio | wall ratio | Turns | Tool % | Tool ok % | Errors |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `agent_vanilla` | 75.5 (69.5–81.5) | ref | | | | 2371 | 1.00× | 1.00× | 1.00 | 0.0% | 0.0% | 0 |
| `agent_nowait` | 77.0 (71.0–83.0) | +1.5 [-4.0, +7.0] | +16/−13 | 0.711 | no | 2002 | 0.84× | 0.80× | 1.00 | 0.0% | 0.0% | 0 |
| `agent_ours:A` | 70.0 (63.5–76.5) | -5.5 [-11.0, -0.5] | +9/−20 | 0.123 | no | 1655 | 0.70× | 0.74× | 1.00 | 0.0% | 0.0% | 0 |

### Stratified breakdown (MATH Levels 3–5 & GSM8K)

| Stratum (n) | `agent_vanilla` Acc / Tok (tools) | `agent_nowait` Acc / Tok (tools) | `agent_ours:A` Acc / Tok (tools) |
|---|---:|---:|---:|
| MATH-L3 (50) | 84.0% / 2286 (0.00) | 90.0% / 1848 (0.00) | 86.0% / 1479 (0.00) |
| MATH-L4 (50) | 76.0% / 2696 (0.00) | 84.0% / 2287 (0.00) | 70.0% / 1904 (0.00) |
| MATH-L5 (50) | 54.0% / 3005 (0.00) | 44.0% / 2771 (0.00) | 40.0% / 2581 (0.00) |
| GSM8K (50) | 88.0% / 1499 (0.00) | 90.0% / 1101 (0.00) | 84.0% / 657 (0.00) |
