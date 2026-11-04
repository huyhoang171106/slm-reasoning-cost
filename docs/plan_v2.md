# Plan: sửa toàn bộ + chạy lại trên Kaggle (v2)

## Task ledger
- [x] Review of the v1 study (private notes, not in repo)
- [x] Bộ dữ liệu chính thức v2: GSM8K test 1319, SVAMP 1000, ARC-Challenge test 1172; split dev/test 30/70 seed 2026 (`experiments/v2/data/tasks_v2.jsonl`)
- [x] Grader nghiêm ngặt + sandbox PoT + unit tests (`experiments/v2/common.py`, `test_common.py`)
- [x] Worker vLLM (`worker.py`), latency bs=1 (`latency.py`), notebook builder (`build_kaggle_notebook.py`)
- [x] Phân tích offline (`analyze.py`), test bằng mock (`mock_results.py`)
- [x] Smoke test Kaggle (limit=10) — kernel hoang1711/reasoning-slm-v2-smoke
- [x] Full run Kaggle — 2 models: Qwen2.5-Coder-1.5B-Instruct, SmolLM2-1.7B-Instruct
- [x] Phân tích kết quả thật, hình (`experiments/v2/results/`, input `experiments/v2/kaggle_out/full/results_v2`)
- [ ] Sửa code cũ: Reflexion oracle (gắn nhãn), grader cũ (cảnh báo)
- [ ] Viết lại paper.md, README.md, RESEARCH_NOTES.md, báo cáo n700 theo kết quả v2
- [ ] Verify: số trong paper khớp `experiments/v2/results/v2_report.json`

## Không làm lại (ghi rõ trong paper)
- ToT, ReAct: không chạy lại trong v2 (cài đặt cũ không hợp lệ để kết luận); chuyển sang phụ lục "pilot, invalid".
- Bosun 0.6B: không tái lập được (code/model không có trong repo) → thay bằng LR router huấn luyện trên dev.
- Llama-3.2-1B: gated trên HF, không có token → không chạy; dùng SmolLM2-1.7B làm mô hình thứ hai.

## Verification log
- test_common.py: ALL TESTS PASSED (2026-11-01)
- analyze.py chạy end-to-end trên mock (số mock không dùng cho báo cáo)
- 2026-11-03: kaggle kernels status smoke+full = COMPLETE; output tải về `experiments/v2/kaggle_out/`
- Đủ dữ liệu: 3491/3491 id mỗi phase (PoT 2319 = chỉ toán), 0 trùng, mọi shard có DONE; log không có traceback (chỉ cảnh báo pip)
- analyze.py chạy trên dữ liệu thật → `experiments/v2/results/v2_report.json`, `v2_results.md`, 2 hình; stdout lưu `experiments/v2/analyze_real_output.txt`
- Spot-check grader: 12 câu sai ngẫu nhiên (6/model) đều là lỗi thật của model, không phải lỗi parse
