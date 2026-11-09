# Reasoning methods for small language models (1–2B): accuracy vs. cost

Đồ án 1. Thực nghiệm có kiểm soát, so sánh các phương pháp suy luận cho mô hình ngôn ngữ nhỏ. Mỗi phương pháp được đánh giá cả về độ chính xác lẫn chi phí (token, thời gian chạy thật trên GPU).

Repo có hai giai đoạn:

| Giai đoạn | Câu hỏi | Mô hình | Trạng thái |
|---|---|---|---|
| **v2** | Các phương pháp prompting / agentic (CoT, PoT, Self-Consistency, self-reflection, cascade) đổi chi phí lấy độ chính xác như thế nào? | Qwen2.5-Coder-1.5B-Instruct, SmolLM2-1.7B-Instruct | xong |
| **v3** | Với mô hình có chế độ *thinking*, dừng sớm không cần huấn luyện (NoWait, DEER, phương pháp kết hợp của đồ án) có giảm token **và thời gian thật** mà không giảm độ chính xác không? | DeepSeek-R1-Distill-Qwen-1.5B, Qwen3-1.7B (Qwen3.5-2B chỉ thăm dò) | đã test R1 và Qwen3 (800 câu) + phân tích sâu |
| **v4** | Cơ chế dừng sớm suy luận (`ours`) có chuyển giao hiệu quả vào **Multi-turn Code-Interpreter Reasoning Agent** (ReAct / Python tool, 1–4 lượt) để giảm token và wall-clock thực tế trên vLLM không? | Qwen3-1.7B, DeepSeek-R1-Distill-Qwen-1.5B | đã pre-register, code + mock test xong, sẵn sàng chạy GPU (200 câu) |

Quy tắc chung:
- Chỉ dùng dữ liệu chính thức.
- Tách dev/test; cấu hình chỉ được chọn trên dev.
- So sánh ghép cặp: bootstrap 95% CI và exact McNemar (Holm khi có nhiều so sánh).
- Ở v3, luật chọn cấu hình và thiết kế test được ghi cố định trước khi chạy (`docs/preregistration_v3.md`).

## Kết quả chính

### v2: phương pháp prompting (test, GSM8K + SVAMP, n = 1623)
Nguồn: `experiments/v2/results/v2_results.md`.

| Phương pháp | Qwen2.5-Coder-1.5B acc % | token/câu | SmolLM2-1.7B acc % | token/câu |
|---|---|---|---|---|
| Direct | 27.7 | 7 | 19.7 | 7 |
| CoT | 67.6 | 258 | 46.3 | 219 |
| PoT (sinh code Python) | 68.9 | 100 | 41.5 | 114 |
| Self-reflection (không có phản hồi ngoài) | 70.2 | 367 | 43.7 | 473 |
| CoT-SC@8 | 78.6 | 2051 | 58.5 | 1728 |
| Mixed-SC (4 CoT + 4 PoT) | 80.5 | 1374 | 60.6 | 1307 |
| **Cascade CoT+PoT → vote khi bất đồng** (chọn trên dev) | **77.9** | **749** | **58.1** | **813** |

- Cascade đạt gần bằng SC@8 với khoảng 1/3 (Qwen) đến 1/2 (SmolLM2) số token.
- Trên ARC-Challenge với Qwen (n = 820), Direct (60.9%) tốt hơn CoT (52.8%), và self-reflection làm giảm độ chính xác (46.6%).

### v3: dừng sớm cho mô hình thinking (test R1, MATH-500 + 300 GSM8K, n = 800)
Nguồn: `reports/v3_test_results.md`. Thời gian thật đo bằng vLLM, 2×T4, continuous batching.

| Phương pháp | Acc % | Δ so với vanilla (95% CI) | Token | Thời gian thật |
|---|---|---|---|---|
| vanilla | 84.5 | – | 1.00× | 1.00× |
| NoWait | 83.4 | −1.1 [−3.2, +1.0] | 0.74× | 0.67× |
| DEER | 82.9 | −1.6 [−3.8, +0.5] | 0.63× | 0.73× |
| **ours:A** (chọn trên dev) | 83.6 | −0.9 [−3.0, +1.2] | **0.59×** | **0.63×** |

- **Hiệu quả:** ours:A ít token nhất và nhanh nhất. Không chênh lệch nào có ý nghĩa thống kê sau Holm (p ≥ 0.51).
- **Chưa đạt tiêu chí "không giảm độ chính xác":** không phương pháp nào đạt tiêu chí đã đăng ký trước. Tiêu chí yêu cầu cận dưới CI ≥ −2 điểm.
- **Token không phản ánh đúng tốc độ:** DEER dùng ít token hơn NoWait (0.63× so với 0.74×) nhưng chậm hơn khi chạy thật (0.73× so với 0.67×). Lý do là các lần probe tốn thời gian trong continuous batching, nên chỉ số token phóng đại mức tăng tốc của các phương pháp dựa trên probe.

### v3 trên Qwen3-1.7B (MATH-500 + GSM8K-300, n = 800)

| Phương pháp | Acc % | Δ so với vanilla (95% CI) | Token | Thời gian thật |
|---|---|---|---|---|
| vanilla | 84.5 | – | 1.00× | 1.00× |
| NoWait | 85.8 | +1.2 [−0.5, +3.0] | 0.86× | 0.81× |
| DEER | 86.5 | +2.0 [−0.1, +4.1] | 0.57× | 1.03× |
| **ours:D** (chọn trên dev) | 85.6 | +1.1 [−1.2, +3.4] | **0.53×** | **0.71×** |

- Cả ba phương pháp đạt tiêu chí phi kém hơn đã đăng ký trước (cận dưới CI ≥ −2 điểm). Chưa có bằng chứng cho thấy phương pháp nào cải thiện độ chính xác so với vanilla sau hiệu chỉnh Holm.
- ours:D giảm khoảng 47% token và 29% tổng thời gian, nhanh nhất khi gộp ba phần test. Riêng MATH-A, NoWait nhanh hơn ours:D.
- Xem [kết quả theo bộ đề và nguồn dữ liệu](reports/v3_test_results.md) và [phân tích sâu theo độ khó MATH Level 1–5, lỗi W/L và nút thắt hệ thống vLLM](reports/v3_deep_analysis.md).

Kết quả dev, n = 300 (`reports/v3_dev_results.md`):
- **Qwen3-1.7B**, sau khi sửa DEER theo đúng code gốc (xem phần trung thực): DEER −0.3 điểm với 0.58× token; ours:D (cấu hình được chọn) −0.3 điểm với 0.55× token.
- **Qwen3.5-2B:** vanilla chạm budget ở 71% số bài và chỉ đạt 51.3%. Các phương pháp dựa trên probe tăng 22–26 điểm.

## Trung thực và giới hạn
- **Amendment 1 (v3):**
  - Bản DEER đầu tiên cho Qwen3 thiếu một điều kiện có trong code gốc (`</think>` phải đi ngay sau đáp án thử). Bản thiếu này làm Qwen3 mất ~9 điểm trên dev.
  - Lỗi được sửa trước khi chạy test, chỉ cho Qwen3, và được ghi lại kèm lý do.
  - Cả số trước và sau khi sửa đều được báo cáo.
- **Ngân sách token:** thinking 8192 và kết luận 512 token. Mức này thấp hơn 16k của bài DEER, nên số tuyệt đối không so trực tiếp được. Các bài chạm budget thường mất đáp án vì kết luận bị cắt.
- **Phiên Kaggle:** thời gian thật được so trong cùng một phiên ở test. Ở dev, một số method chạy ở các phiên khác nhau.
- **Phạm vi test:** test R1 và Qwen3 trên MATH-500 và GSM8K-300. ARC-Challenge được bỏ vì thiếu thời gian GPU.
- **Grader:** sửa 2 lỗi chấm sai (đáp án bọc `\text{}`, câu MATH trắc nghiệm trả lời bằng chữ cái). Đã kiểm tra: gold tự chấm đúng 2875/2875.

## Cấu trúc repo
```
data/                     GSM8K test, SVAMP (nguồn cho experiments/v2/build_tasks.py)
docs/                     preregistration_v3.md, preregistration_v4.md, plan_v2.md, plan_v3.md
reports/                  v3_dev_results.md, v3_test_results.md, v3_deep_analysis.md, figures/
experiments/v2/           code v2, data/tasks_v2.jsonl, results/ (báo cáo + hình), raw/v2_raw_outputs.tar.gz
experiments/v3/           code v3 (xem experiments/v3/README.md), deep_analysis_v3.py, data/, results_*/, raw/
experiments/v4/           Multi-turn Code-Interpreter Reasoning Agent (xem experiments/v4/README.md)
```

## Tái lập
Chỉ cần CPU để phân tích output thô. Các báo cáo ban đầu đã được kiểm tra sinh lại từ dữ liệu trong repo; kết quả có thể phụ thuộc phiên bản thư viện. `requirements.txt` chỉ khóa `math-verify`. Snapshot `requirements-linux-tested.txt` ghi lại các phiên bản đã dùng để chạy test và sinh lại báo cáo R1 trên Ubuntu 22.04, Python 3.10.12; không có hash và không khóa phiên bản tokenizer từ Hugging Face.

Các lệnh bên dưới dành cho Linux. Chạy toàn bộ kiểm thử CPU bằng `python run_tests.py` sau khi cài dependencies. Test engine tải tokenizer Qwen3 từ Hugging Face nếu chưa có trong cache, nên lần đầu cần mạng; tái tạo các bảng từ output thô không cần tải mô hình. PoT v2 dùng giới hạn bộ nhớ POSIX trên Linux; Windows không có giới hạn này, vì vậy chỉ chạy mã sinh ra trong môi trường tin cậy. Trên Windows với Python 3.14, test grader v3 chưa chạy được do xử lý multiprocessing của thư viện chấm toán; dùng Linux để phân tích v3.

**Chạy lại PoT v2:** subprocess Python không phải sandbox: mã có thể đọc/ghi file và truy cập mạng với quyền của tiến trình. Mặc định việc thực thi bị chặn. Chỉ chạy trong VM hoặc môi trường cô lập, dùng tài khoản không có dữ liệu/credential nhạy cảm và tắt mạng; sau khi tự thiết lập môi trường đó, đặt `SLM_POT_TRUSTED_LOCAL=1` để bật. Với notebook v2, đặt biến môi trường này trong một cell trước cell đầu tiên. Việc phân tích output thô không cần bật PoT.

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_tests.py

# v2
cd experiments/v2 && mkdir -p results_raw && tar xzf raw/v2_raw_outputs.tar.gz -C results_raw
python analyze.py results_raw/results_v2 results && cd ../..

# v3
cd experiments/v3 && tar xzf raw/v3_raw_outputs.tar.gz
python test_grader_v3.py && python test_engine_mock.py
python analyze_v3.py kaggle_out/dev2/results_v3 data/dev_v3.jsonl --select-dev --out results_dev
python analyze_v3.py kaggle_out/devfix_merged data/dev_v3.jsonl --select-dev --out results_devfix
python report_test_v3.py kaggle_out/test-r1/results_v3 DeepSeek-R1-Distill-Qwen-1.5B --out results_test/r1_test.md
mkdir -p kaggle_out/test-qwen3-pooled
tar xzf raw/v3_qwen3_test_ag.tar.gz -C kaggle_out/test-qwen3-pooled
tar xzf raw/v3_qwen3_test_b.tar.gz -C kaggle_out/test-qwen3-pooled
python report_test_v3.py kaggle_out/test-qwen3-pooled/results_v3 Qwen3-1.7B --out results_test/qwen3_test.md
```

Chạy lại trên GPU: notebook Kaggle được sinh bởi `experiments/v2/build_kaggle_notebook.py` và `experiments/v3/build_kaggle_v3.py`, dùng vLLM 0.28.0 trên 2×T4. Ước tính chi phí GPU ghi trong `experiments/v3/README.md`.

## Tài liệu tham khảo
- Yang et al., *Dynamic Early Exit in Reasoning Models (DEER)*, 2025. https://arxiv.org/abs/2504.15895, code: https://github.com/iie-ycx/DEER
- Wang et al., *Wait, We Don't Need to "Wait"! Removing Thinking Tokens Improves Reasoning Efficiency (NoWait)*, 2025. https://arxiv.org/abs/2506.08343
- Muennighoff et al., *s1: Simple test-time scaling* (budget forcing), 2025. https://arxiv.org/abs/2501.19393
- Hassid et al., *Don't Overthink it. Preferring Shorter Thinking Chains for Improved LLM Reasoning*, 2025. https://arxiv.org/abs/2505.17813
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, 2022. https://arxiv.org/abs/2203.11171
- Chen et al., *Program of Thoughts Prompting: Disentangling Computation from Reasoning for Numerical Reasoning Tasks*, 2022. https://arxiv.org/abs/2211.12588
