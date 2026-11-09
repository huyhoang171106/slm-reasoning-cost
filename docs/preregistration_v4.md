# v4 test: pre-registration (Multi-turn Code-Interpreter Reasoning Agent)

Fixed 2026-12-26 before running any v4 Kaggle GPU job.
This document locks the task suite, agent loop protocol, models, methods, metrics, and decision rules for v4 so the multi-turn Reasoning Agent evaluation follows the same methodological rigor as `docs/preregistration_v3.md`. Any post-hoc deviation must be explicitly logged as an amendment.

## Research Question (RQ4)
Does training-free thinking early-exit (`ours` from v3) transfer from single-turn problem solving to a **multi-turn Code-Interpreter Reasoning Agent** (Thought -> Python Tool Call -> Observation -> Repair/Continue -> Final Answer), reducing total token usage and real GPU wall-clock time under vLLM continuous batching without degrading agent accuracy?

Secondary question (paired against existing single-turn v3 test outputs on the exact same problem IDs):
Does equipping a 1.5–1.7B reasoning SLM with a multi-turn Python tool loop improve accuracy on harder math problems (MATH-500 Levels 3–5 and multi-step GSM8K) compared to single-turn thinking?

## Test Set (`experiments/v4/data/agent_test_v4.jsonl`, n = 200)
Stratified deterministic sample (`random.Random(2026)`) drawn strictly from `experiments/v3/data/test_small_v3.jsonl` (so every v4 item has an exact paired v3 single-turn counterpart):
- **MATH-500 hard subset (150 items):** 50 items each from Level 3, Level 4, and Level 5 (sorted by `id` before sampling).
- **GSM8K-300 subset (50 items):** 50 items sampled from the 300 GSM8K test IDs (sorted by `id` before sampling).

Rationale: Level 1–2 MATH problems are already near ceiling (>95%) and rarely benefit from multi-turn symbolic/numeric code verification, whereas MATH Levels 3–5 expose algebraic manipulation and arithmetic errors where a Code-Interpreter Agent is most relevant, while keeping total GPU runtime within ~2–3 GPU-hours per model on Kaggle 2×T4.

## Agent Loop Protocol (identical across all v4 methods)
- **Max turns:** `max_turns = 4`.
- **Tool:** isolated Python subprocess (`experiments/v4/tool_python.py`), timeout = `5.0 s`, POSIX memory cap = `1 GiB` on Linux, `input()` disabled, stdout/error truncated to `512` characters. Standard library (`math`, `fractions`, `decimal`, `itertools`, `collections`) plus `sympy` (if installed in container) are available.
- **Turn structure:**
  1. System/user prompt specifies that the agent may reason inside `<think>...</think>`, emit a single ```` ```python ... ``` ```` block whenever it wants to compute or verify a step (generation stops immediately after the closing ```` ``` ````), inspect the returned `Observation`, fix errors or continue reasoning, and conclude with `\boxed{...}` when ready (with no further code block).
  2. Each turn has a thinking budget `B_turn = 3072` tokens, subject to a cumulative thinking cap across all turns of `B_total = 8192` tokens (matching v3's 8192 thinking budget for fair cost comparison) and a per-turn action/response cap of `A_turn = 512` tokens.
  3. If the model emits a Python code block and `turn < max_turns`: execute the code and append a `user` turn containing `Observation (Python stdout)` or `Observation (Python error)` so the agent can verify or self-repair.
  4. If the model emits `\boxed{...}` without a pending code block (or ends normally without a code block): stop the loop and grade the final answer with `grader_v3.py`.
  5. If the agent reaches `max_turns` with no `\boxed{...}` yet (or exhausts `B_total`): force a final conclusion (`</think>` + final answer within `512` tokens) and extract the answer.

## Models & Methods (within-session wall-clock comparison)
All 3 methods for a model run inside **one Kaggle 2×T4 kernel** (DP=2, vLLM 0.28.0, fp16, prefix caching, priority scheduling, `max_num_seqs=256`, `gpu_util=0.92`, identical sampling parameters to v3) so wall-clock ratios are measured within the same hardware session:

1. **`agent_vanilla`**: Multi-turn agent loop with standard thinking per turn (budget forcing at `min(B_turn, remaining B_total)`).
2. **`agent_nowait`**: Same loop with v3 NoWait logit bias (`-100` on reflection tokens `Wait`/`Hmm`/`Alternatively`) during thinking phases.
3. **`agent_ours`**: Same loop with v3 dev-selected early-exit controller during thinking phases:
   - For `Qwen/Qwen3-1.7B`: `ours:D` (`lam=0.90, lam_low=0.50, agree=3, min_gap=96, loop=True, think_close=1`).
   - For `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`: `ours:A` (`lam=0.95, agree=0, min_gap=96, loop=True, think_close=0`).
   - Note: Early-exit only terminates the current turn's `<think>` block early; the agent still executes its normal turn response (either calling Python or emitting `\boxed{...}`), preserving full multi-turn tool interaction.

## Primary & Secondary Metrics
- **Primary (within v4, n = 200 per model):**
  - Accuracy (bootstrap 95% CI, 10,000 resamples, seed 2026);
  - Paired accuracy difference Δ vs `agent_vanilla` (bootstrap 95% CI) and exact McNemar p-value (Holm-corrected over the 2 comparisons per model);
  - Non-inferiority criterion: paired 95% CI lower bound ≥ −3.0 pt (widened from −2.0 pt to account for n = 200 vs n = 800 statistical power, explicitly declared here in advance);
  - Mean total generated tokens (thinking + action/response + probes across all turns) and token ratio vs `agent_vanilla`;
  - Real GPU wall-clock time (max over 2 shards) and wall-clock ratio vs `agent_vanilla`.
- **Secondary:**
  - Paired accuracy & token comparison vs single-turn v3 (`vanilla` and `ours`) on the exact same 200 IDs;
  - Breakdown by MATH Level 3 / 4 / 5 and GSM8K;
  - Agent behavioral diagnostics: mean turns per item, tool-call rate (% items invoking Python at least once), code execution success rate, error-then-repair rate (% items that hit a Python error and subsequently recovered to a correct answer), early-exit trigger rate per turn, and zero-error runtime check.

## Staging
1. **`smoke` stage:** 12 items (3 per stratum: MATH L3, L4, L5, GSM8K), `max_turns=4`, all 3 methods on `Qwen3-1.7B` (~10–15 min on Kaggle 2×T4) to verify vLLM integration, tool execution, and zero crashes before full test.
2. **`test` stage:** Full 200 items, all 3 methods, one kernel per model (`reasoning-v4-agent-qwen3` first, then `reasoning-v4-agent-r1`).
