# v4: Multi-turn Code-Interpreter Reasoning Agent with Early-Exit Thinking Control

Pre-registration: `../../docs/preregistration_v4.md`.

## Goal
Evaluate whether training-free early-exit thinking control (`ours` from v3) transfers cleanly into a **multi-turn Code-Interpreter Reasoning Agent** (Thought -> Python Tool Call -> Observation -> Repair/Continue -> Final Answer) running under vLLM continuous batching on 2×T4 GPUs, and measure paired accuracy vs. single-turn v3 on the exact same 200 hard math problems (150 MATH-500 Levels 3–5 + 50 GSM8K-300).

## Files
| File | Role |
|---|---|
| `build_tasks_v4.py` | Deterministic stratified sample (n=200 test, n=12 smoke) from `../v3/data/test_small_v3.jsonl` |
| `tool_python.py` | Isolated Python subprocess tool executor (timeout, POSIX memory/CPU cap, AST safety check) |
| `engine_v4.py` | Async vLLM multi-turn Code-Interpreter Agent runner (`agent_vanilla`, `agent_nowait`, `agent_ours`) |
| `test_v4_mock.py` | CPU unit tests for `tool_python.py` + scripted multi-turn mock tests for `engine_v4.py` |
| `build_kaggle_v4.py` | Builds self-contained Kaggle notebooks (`smoke` and `test`) |
| `analyze_v4.py` | Grades outputs, paired McNemar-Holm, paired comparison vs single-turn v3, plots |

## Quickstart
```bash
# Build datasets and run CPU unit/mock tests
python experiments/v4/build_tasks_v4.py
python experiments/v4/test_v4_mock.py

# Build Kaggle notebooks (smoke test first, then full 200-item test)
python experiments/v4/build_kaggle_v4.py smoke reasoning-v4-agent-qwen3-smoke model=qwen3 owner=anphmththi
python experiments/v4/build_kaggle_v4.py test reasoning-v4-agent-qwen3 model=qwen3 owner=anphmththi
python experiments/v4/build_kaggle_v4.py test reasoning-v4-agent-r1 model=r1 owner=anphmththi
```
