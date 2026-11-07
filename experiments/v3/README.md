# v3: training-free early exit for small reasoning models, measured in GPU wall-clock time

Design and decision rules (fixed before the test run): `../../docs/preregistration_v3.md`. Work log and verification log: `../../docs/plan_v3.md`.
Results: `../../reports/v3_dev_results.md`, `../../reports/v3_test_results.md`.

## Methods
All methods share a thinking budget of 8192 tokens with budget forcing and a conclusion cap of 512 tokens.

| Method | What it does | Source |
|---|---|---|
| vanilla | think until `</think>` or the budget runs out, force `</think>`, then write the conclusion | s1 (arXiv 2501.19393) |
| nowait | logit bias −100 on reflection words (Wait / Hmm / Alternatively, all variants) | arXiv 2506.08343 |
| deer | at each "Wait", induce a trial answer with `**Final Answer**\n\boxed{`; exit if the geometric-mean token prob > 0.95. For Qwen3 (`--think_close 1`), the model must also emit `</think>` right after the answer, as in the official repo | arXiv 2504.15895, github.com/iie-ycx/DEER |
| ours:A | deer + n-gram loop breaker + a minimum gap of 96 tokens between probes | this work |
| ours:B–D | ours:A + answer convergence: exit when the last k trial answers agree, each with confidence ≥ 0.5 (B: k=3, C: k=2, D: k=3 with λ=0.90) | this work |

## Engine (vLLM 0.28 AsyncLLM, Kaggle 2×T4)
- Each problem is an asyncio coroutine. Continuous batching keeps the GPU busy while some problems pause for a probe.
- Generation resumes from token ids (no re-tokenisation).
- Prefix caching and priority scheduling for continuation requests; DP=2 (one engine per GPU).
- T4 limits: FP8 KV cache is not supported (needs SM89+), and TP=2 runs out of memory.
- Measured: CUDA graphs give no gain; see the system benchmark in `reports/v3_dev_results.md`.
- `kaggle_driver.py`:
  - runs each shard in its own process group;
  - checks that the GPU is free before starting a job;
  - enforces a global deadline and a watchdog against hangs;
  - prints one status line every 60 s (read live with `kaggle kernels logs -f`).

## Files
| File | Role |
|---|---|
| `build_tasks_v3.py` | builds `data/test_v3.jsonl`, `data/dev_v3.jsonl` (150 GSM8K-train + 150 MATH-train) and `data/sysbench_v3.jsonl` |
| `build_test_small_v3.py` | builds the pre-registered test set: MATH-500 + GSM8K-300, split into chunks MATH-A / MATH-B / GSM8K300 |
| `grader_v3.py` + `test_grader_v3.py` | answer extraction and grading (math-verify) |
| `engine_v3.py` + `test_engine_mock.py` | runner; CPU mock test with a fake vLLM engine |
| `kaggle_driver.py`, `build_kaggle_v3.py` | Kaggle notebook builder; stages `smoke`, `dev`, `dev2`, `devfix`, `test` |
| `analyze_v3.py` | dev analysis plus the pre-registered selection rule |
| `report_test_v3.py` | test report: pooled, Holm, non-inferiority margin 2 pt, wall-clock ratio summed over chunks |
| `results_dev/`, `results_devfix/`, `results_test/` | analysis outputs (tracked) |
| `raw/v3_qwen3_test_ag.tar.gz`, `raw/v3_qwen3_test_b.tar.gz` | original Qwen3 test archives from both Kaggle notebooks |
| `raw/v3_raw_outputs.tar.gz` | earlier per-item outputs (`*.jsonl.gz`), plus `timings.jsonl` and `driver.log` |

## Reproduce the analysis (CPU only)
Use Linux and install the root `requirements.txt` first. For the Ubuntu 22.04 / Python 3.10.12 environment used for the CPU tests and R1 report, install `requirements-linux-tested.txt` instead. This version snapshot has no hashes and does not pin the Hugging Face tokenizer revision. The full test suite (`python ../../run_tests.py` from this directory) needs network access on the first run to fetch the Qwen3 tokenizer; analysis of the included raw outputs does not. Record `python --version` and `pip freeze` alongside independently reproduced results. On Windows with Python 3.14, the grader test currently fails in math-verify's multiprocessing; use Linux for v3 grading.

```bash
cd experiments/v3
tar xzf raw/v3_raw_outputs.tar.gz            # -> kaggle_out/...
python test_grader_v3.py && python test_engine_mock.py
python analyze_v3.py kaggle_out/dev2/results_v3 data/dev_v3.jsonl --select-dev --out results_dev
python analyze_v3.py kaggle_out/devfix_merged data/dev_v3.jsonl --select-dev --out results_devfix
python report_test_v3.py kaggle_out/test-r1/results_v3 DeepSeek-R1-Distill-Qwen-1.5B --out results_test/r1_test.md
mkdir -p kaggle_out/test-qwen3-pooled
tar xzf raw/v3_qwen3_test_ag.tar.gz -C kaggle_out/test-qwen3-pooled
tar xzf raw/v3_qwen3_test_b.tar.gz -C kaggle_out/test-qwen3-pooled
python report_test_v3.py kaggle_out/test-qwen3-pooled/results_v3 Qwen3-1.7B --out results_test/qwen3_test.md
```
`devfix_merged` combines the Qwen3 vanilla and nowait runs from dev2 with the deer/ours re-run from `qwen3-devfix` (see Amendment 1).

## Re-run on Kaggle (needs GPU quota)
```bash
python build_kaggle_v3.py test <slug> owner=<your-kaggle-username> model=qwen3 chunks=MATH-A,GSM8K300 report=results_devfix/report.json
cd kaggle/<slug> && kaggle kernels push -p .
```
`owner` defaults to the original author's `hoang1711`; set it to the account that will own the notebook. Check the generated `kernel-metadata.json` before pushing. The `dev2` stage additionally references an original private dataset and requires access to it.
Estimated cost:
- Qwen3 test: about 6–7 GPU-hours. Use two kernels: [MATH-A, GSM8K300] and [MATH-B].
- R1 test: about 3 GPU-hours.
