# Phân tích sâu v3 (Deep Error, Difficulty & Systems Analysis)

Tài liệu này được sinh hoàn toàn tự động trên CPU từ dữ liệu thô (`experiments/v3/kaggle_out/`) bởi [`experiments/v3/deep_analysis_v3.py`](../experiments/v3/deep_analysis_v3.py), không cần chạy lại GPU.

## 1. Kiểm chứng đối chiếu với báo cáo chính thức (Linux vs. Local Re-grading)

Toàn bộ 800 câu test × 4 phương pháp × 2 mô hình đã được chấm lại từ output thô và khớp **100.00%** với số liệu công bố trong `experiments/v3/results_test/{r1,qwen3}_test.json`:

| Mô hình | Phương pháp | Local Acc (%) | Official Acc (%) | Sai lệch |
|---|---|---:|---:|---:|
| DeepSeek-R1-Distill-Qwen-1.5B | `vanilla` | 84.50 | 84.50 | 0.000000 |
| DeepSeek-R1-Distill-Qwen-1.5B | `deer` | 82.88 | 82.88 | 0.000000 |
| DeepSeek-R1-Distill-Qwen-1.5B | `nowait` | 83.38 | 83.38 | 0.000000 |
| DeepSeek-R1-Distill-Qwen-1.5B | `ours:A` | 83.62 | 83.62 | 0.000000 |
| Qwen3-1.7B | `vanilla` | 84.50 | 84.50 | 0.000000 |
| Qwen3-1.7B | `deer` | 86.50 | 86.50 | 0.000000 |
| Qwen3-1.7B | `nowait` | 85.75 | 85.75 | 0.000000 |
| Qwen3-1.7B | `ours:D` | 85.62 | 85.62 | 0.000000 |

![v3 Pareto Acc vs Token and Wall-Clock](figures/fig_v3_deep_pareto.png)

---

## 2. Phân tầng độ khó MATH-500 (Level 1–5) & Chuyên đề

Phân tách 500 bài MATH theo độ khó (Level 1 → Level 5) cho thấy hành vi rõ rệt của dừng sớm:

### DeepSeek-R1-Distill-Qwen-1.5B — MATH-500 theo Level

| Level (n) | vanilla Acc / Tok | nowait Acc / Tok | deer Acc / Tok | `ours:A` Acc / Tok | Δ `ours:A` vs van | Token ratio `ours:A` |
|---|---:|---:|---:|---:|---:|---:|
| L1 (43) | 93.0% / 2502 | 90.7% / 1694 | 90.7% / 1385 | 90.7% / 1297 | -2.3 pt | 0.52× |
| L2 (90) | 91.1% / 2684 | 92.2% / 1944 | 90.0% / 1495 | 94.4% / 1326 | +3.3 pt | 0.49× |
| L3 (105) | 96.2% / 3138 | 90.5% / 2392 | 89.5% / 2260 | 93.3% / 1976 | -2.9 pt | 0.63× |
| L4 (128) | 82.8% / 4109 | 84.4% / 3339 | 77.3% / 2697 | 80.5% / 2554 | -2.3 pt | 0.62× |
| L5 (134) | 66.4% / 5589 | 63.4% / 4570 | 65.7% / 4187 | 61.9% / 4031 | -4.5 pt | 0.72× |

### Qwen3-1.7B — MATH-500 theo Level

| Level (n) | vanilla Acc / Tok | nowait Acc / Tok | deer Acc / Tok | `ours:D` Acc / Tok | Δ `ours:D` vs van | Token ratio `ours:D` |
|---|---:|---:|---:|---:|---:|---:|
| L1 (43) | 97.7% / 2502 | 97.7% / 2026 | 90.7% / 1116 | 93.0% / 1157 | -4.7 pt | 0.46× |
| L2 (90) | 94.4% / 2990 | 96.7% / 2419 | 94.4% / 1386 | 91.1% / 1311 | -3.3 pt | 0.44× |
| L3 (105) | 89.5% / 3872 | 89.5% / 3264 | 89.5% / 1940 | 87.6% / 1766 | -1.9 pt | 0.46× |
| L4 (128) | 84.4% / 4590 | 85.9% / 4114 | 85.9% / 2848 | 84.4% / 2574 | +0.0 pt | 0.56× |
| L5 (134) | 58.2% / 6355 | 61.9% / 5775 | 70.2% / 4624 | 67.9% / 4159 | +9.7 pt | 0.65× |

![MATH-500 Levels 1-5](figures/fig_v3_deep_math_levels.png)

**Nhận xét chính theo độ khó:**
- **Ở bài dễ–trung bình (Level 1–3):** Early-exit cắt giảm ~40–56% token trên cả hai mô hình (còn 0.44×–0.63×), nhưng vì chuỗi suy nghĩ ngắn hơn nên xác suất cắt non tăng nhẹ ở một số bài (đặc biệt Qwen3 L1–L2 giảm nhẹ −3.3 đến −4.7 pt; R1 L2 tăng +3.3 pt nhưng L1/L3 giảm −2.3/−2.9 pt).
- **Ở bài rất khó (Level 4–5):** Đây là nơi hai họ mô hình phân hóa mạnh nhất:
  - Trên **R1-1.5B**, `ours:A` giảm ở Level 4 (-2.3 pt) và Level 5 (-4.5 pt), giải thích trực tiếp tại sao R1 chưa vượt qua ngưỡng non-inferiority `−2.0 pt` trên tổng thể.
  - Trên **Qwen3-1.7B**, nhờ quy tắc đóng `</think>` của Amendment 1 + hội tụ đáp án (`ours:D`), độ chính xác ở Level 4 giữ nguyên (`+0.0 pt`, 0.56× token) và ở **Level 5 tăng vọt +9.7 pt** (`67.9%` vs `58.2%` của vanilla; DEER đạt `70.2%`) do cắt được các chuỗi dài bị sa lầy chạm budget 8192.

### Phân tách theo chuyên đề MATH-500

| Chuyên đề (n) | R1 vanilla | R1 `ours:A` | Qwen3 vanilla | Qwen3 `ours:D` |
|---|---:|---:|---:|---:|
| Algebra (124) | 99.2% (2681t) | 94.3% (1547t) | 97.6% (3028t) | 94.3% (1510t) |
| Counting & Probability (38) | 73.7% (4820t) | 81.6% (2581t) | 73.7% (4905t) | 79.0% (2812t) |
| Geometry (41) | 70.7% (4990t) | 63.4% (3540t) | 68.3% (5395t) | 70.7% (2972t) |
| Intermediate Algebra (97) | 69.1% (5654t) | 68.0% (3941t) | 63.9% (6138t) | 74.2% (3821t) |
| Number Theory (62) | 95.2% (3078t) | 88.7% (1463t) | 90.3% (4381t) | 90.3% (1867t) |
| Prealgebra (82) | 86.6% (2976t) | 82.9% (1726t) | 87.8% (3516t) | 87.8% (1809t) |
| Precalculus (56) | 73.2% (4464t) | 80.4% (3573t) | 71.4% (5068t) | 66.1% (3381t) |

---

## 3. Phân tích ca thắng/thua ghép cặp (W/L Error Analysis) & Độ chính xác theo cơ chế dừng

![Paired W/L Attribution and Exit-Reason Conditional Accuracy](figures/fig_v3_deep_wl_breakdown.png)

### DeepSeek-R1-Distill-Qwen-1.5B: `ours:A` vs `vanilla` (W/L = +31/−38)

- **Nguồn gốc các ca THẮNG (+31):**
  - **Cứu khỏi chạm budget 8192 (`budget_rescue`):** **22** ca (71.0% tổng số ca thắng) — `vanilla` suy nghĩ quá dài bị cắt cụt ở 8192 token và sai, trong khi `ours:A` thoát sớm kịp thời và ra đáp án đúng.
  - **Thoát sớm tốt hơn `think_end` (`early_exit_avoided_overthink`):** **8** ca — `vanilla` nghĩ thêm rồi tự đổi sang đáp án sai (*overthinking*).
  - **Khác / biến động sampling (`other_win`):** **1** ca.
- **Nguồn gốc các ca THUA (−38):**
  - **Cắt sớm non tay bởi probe (`premature_probe_exit`):** **22** ca (trung vị thinking token khi bị cắt sai: 1293 token).
  - **Thoát do loop breaker (`loop_exit_loss`):** **0** ca.
  - **Chạm budget hoặc biến động sampling bình thường:** **16** ca.
- **So sánh với DEER (W/L = +32/−45):** DEER có 28 ca cắt sớm sai và 17 ca cứu budget.

| Cơ chế dừng (`exit`) | vanilla n (Acc %) | deer n (Acc %) | `ours:A` n (Acc %, Mean tok) |
|---|---:|---:|---:|
| `budget` | 99 (28.3%) | 49 (20.4%) | 36 (5.6%, 9241t) |
| `probe_conf` | – | 629 (86.0%) | 632 (86.4%, 1343t) |
| `think_end` | 701 (92.4%) | 122 (91.8%) | 132 (91.7%, 2567t) |

**Ví dụ ca điển hình (DeepSeek-R1-Distill-Qwen-1.5B, `ours:A` vs `vanilla`):**
- *[WIN — budget_rescue]* `gsm8k_official_0350` (GSM8K): gold=`2640`, vanilla=`None` (budget, 8707 tok) → `ours:A`=`2640` (probe_conf, 794 tok, 2 probes).
- *[WIN — budget_rescue]* `gsm8k_official_0599` (GSM8K): gold=`69`, vanilla=`None` (budget, 8538 tok) → `ours:A`=`69` (probe_conf, 993 tok, 1 probes).
- *[LOSS — premature_probe_exit]* `math500_test_prealgebra_192` (L1 Prealgebra): gold=`2`, vanilla=`2` (think_end, 2256 tok) → `ours:A`=`3` (probe_conf, 538 tok, 1 probes).
- *[LOSS — premature_probe_exit]* `gsm8k_official_1059` (GSM8K): gold=`250`, vanilla=`250` (think_end, 2608 tok) → `ours:A`=`100` (probe_conf, 562 tok, 2 probes).

### Qwen3-1.7B: `ours:D` vs `vanilla` (W/L = +47/−38)

- **Nguồn gốc các ca THẮNG (+47):**
  - **Cứu khỏi chạm budget 8192 (`budget_rescue`):** **35** ca (74.5% tổng số ca thắng) — `vanilla` suy nghĩ quá dài bị cắt cụt ở 8192 token và sai, trong khi `ours:D` thoát sớm kịp thời và ra đáp án đúng.
  - **Thoát sớm tốt hơn `think_end` (`early_exit_avoided_overthink`):** **11** ca — `vanilla` nghĩ thêm rồi tự đổi sang đáp án sai (*overthinking*).
  - **Khác / biến động sampling (`other_win`):** **1** ca.
- **Nguồn gốc các ca THUA (−38):**
  - **Cắt sớm non tay bởi probe (`premature_probe_exit`):** **30** ca (trung vị thinking token khi bị cắt sai: 1124 token).
  - **Thoát do loop breaker (`loop_exit_loss`):** **0** ca.
  - **Chạm budget hoặc biến động sampling bình thường:** **8** ca.
- **So sánh với DEER (W/L = +48/−32):** DEER có 25 ca cắt sớm sai và 35 ca cứu budget.

| Cơ chế dừng (`exit`) | vanilla n (Acc %) | deer n (Acc %) | `ours:D` n (Acc %, Mean tok) |
|---|---:|---:|---:|
| `budget` | 94 (11.7%) | 38 (0.0%) | 30 (3.3%, 9186t) |
| `probe_agree` | – | – | 17 (58.8%, 3288t) |
| `probe_conf` | – | 712 (90.9%) | 724 (89.4%, 1512t) |
| `think_end` | 706 (94.2%) | 50 (90.0%) | 29 (93.1%, 3056t) |

**Ví dụ ca điển hình (Qwen3-1.7B, `ours:D` vs `vanilla`):**
- *[WIN — budget_rescue]* `math500_test_geometry_627` (L4 Geometry): gold=`17`, vanilla=`None` (budget, 8707 tok) → `ours:D`=`17` (probe_conf, 1483 tok, 2 probes).
- *[WIN — budget_rescue]* `math500_test_intermediate_algebra_754` (L2 Intermediate Algebra): gold=`\text{(B)}`, vanilla=`None` (budget, 8707 tok) → `ours:D`=`B` (probe_conf, 1561 tok, 3 probes).
- *[LOSS — premature_probe_exit]* `gsm8k_official_0963` (GSM8K): gold=`1000`, vanilla=`1000` (think_end, 1815 tok) → `ours:D`=`600` (probe_conf, 385 tok, 1 probes).
- *[LOSS — premature_probe_exit]* `gsm8k_official_0384` (GSM8K): gold=`2`, vanilla=`2` (think_end, 1241 tok) → `ours:D`=`0.75` (probe_conf, 505 tok, 1 probes).

---

## 4. Giải mã nút thắt hệ thống: Tại sao DEER giảm 43% token nhưng chậm hơn `vanilla` trên Qwen3 `MATH-A`?

![Qwen3 MATH-A System Bottleneck Deep Dive](figures/fig_v3_deep_system_matha.png)

Phân tích log từng phút của vLLM (`shard*/log.txt`) và `timings.jsonl` trên `Qwen3-1.7B-test-MATH-A` bóc tách chính xác 3 nguyên nhân cộng hưởng:

| Phương pháp | Shard0 wall (s) | Shard1 wall (s) | Imbalance | Shard0 reqs | Shard0 tok/s | Shard0 KV≥95% time | Shard0 mean waiting | Shard0 p95 / max lat (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 6700 | 5459 | 1.23× | 250 (2.0/q) | 89.6 | 72% | 41.2 | 6459 / 6700 |
| `nowait` | 5596 | 4246 | 1.32× | 250 (2.0/q) | 93.7 | 70% | 33.6 | 5209 / 5596 |
| `deer` | 8972 | 3188 | 2.81× | 2,937 (23.5/q) | 45.0 | 45% | 19.6 | 8620 / 8972 |
| `ours:D` | 5899 | 2580 | 2.29× | 2,158 (17.3/q) | 59.6 | 58% | 11.2 | 5548 / 5899 |

**Cơ chế vật lý đằng sau con số 8972s (149.5 phút) của DEER trên `MATH-A`:**
1. **Bùng nổ số lượng request nhỏ vào scheduler (Request Amplification):** Trên `MATH-A shard0` (125 câu), `vanilla` và `nowait` chỉ gửi đúng **250 request** (2 req/câu: thinking + conclusion). Ngược lại, `deer` không có khoảng nghỉ tối thiểu giữa các lần probe (`min_gap=0`) nên gửi tới **2,937 request** (**23.5 req/câu**, gấp **11.7×** vanilla; có câu probe tới **76 lần**). Nhờ `min_gap=96`, `ours:D` giảm xuống còn **2,158 request** (giảm 27% số request so với DEER).
2. **Bão hòa KV-cache trên T4 (16GB VRAM) + mất prefix cache khi bị đẩy ra hàng đợi:** Trong phần lớn thời gian chạy `MATH-A shard0`, GPU KV-cache chạm ngưỡng **≥95%** (45% thời gian ở DEER; trung bình 19.6 request nằm chờ). Khi một câu dừng giữa chừng để probe và quay lại hàng đợi tiếp tục suy luận, các block KV cũ dễ bị trục xuất (evict) dưới áp lực KV 99%, buộc vLLM phải **prefill tính lại prompt** (thể hiện qua `Avg prompt throughput` tăng vọt lặp đi lặp lại trong log) và làm `Avg generation throughput` trên `shard0` sập xuống còn **45.0 tok/s** (so với **97.7 tok/s** trên `shard1`, tức giảm hơn 2×!).
3. **Hiệu ứng mất cân bằng shard (DP=2 straggler):** Vì wall-clock của một chunk bị quyết định bởi `max(shard0, shard1)`, việc `shard0` của `MATH-A` rơi trúng nhiều bài dài (mean vanilla `4801` tok vs `4245` tok ở `shard1`, tỉ lệ mất cân bằng DEER lên tới **2.81×**: 8972s vs 3188s) đã khuếch đại toàn bộ overhead probe lên kết quả chung. Trong khi đó ở `GSM8K300` (chuỗi ngắn, không bão hòa KV-cache), DEER đạt `678s` vs `2238s` của vanilla (nhanh hơn 3.3×) và `ours:D` đạt `537s` (nhanh hơn 4.2×).

**Hàm ý hệ thống quan trọng:** Khi đánh giá phương pháp dừng sớm dựa trên probe cho SLM trên phần cứng bộ nhớ hạn chế (T4 16GB), **chỉ số số token sinh ra (token ratio) có thể đánh lừa nghiêm trọng**. Giảm tần suất ngắt/probe (`min_gap=96` trong `ours:D`) không chỉ cắt token mà còn giảm mạnh áp lực lên hàng đợi scheduler và KV-cache, giúp duy trì tăng tốc thực tế ngay cả ở chế độ tải nặng.

---

## 5. Phân tích thăm dò `Qwen3.5-2B` trên tập dev (`n = 300`)

| Phương pháp | Acc (%) | Mean tok | Chạm budget 8192 (%) | Không có đáp án (%) | Acc khi chạm budget (%) |
|---|---:|---:|---:|---:|---:|
| `vanilla` | 51.3 | 7028 | 70.7 | 38.0 | 35.8 |
| `nowait` | 59.0 | 6482 | 60.0 | 33.0 | 40.0 |
| `deer` | 76.0 | 3657 | 19.3 | 18.3 | 3.4 |
| `ours:A` | 74.7 | 3326 | 14.7 | 19.7 | 6.8 |
| `ours:B` | 77.0 | 2276 | 1.7 | 3.0 | 0.0 |
| `ours:C` | 73.3 | 1986 | 1.3 | 2.3 | 0.0 |
| `ours:D` | 75.7 | 2139 | 0.7 | 1.3 | 0.0 |

- Trên `Qwen3.5-2B`, `vanilla` bị sa lầy suy nghĩ vòng lặp dẫn tới **70.7% số bài chạm ngưỡng 8192 token** (38.0% không trích xuất được đáp án), kéo tổng điểm xuống chỉ còn **51.3%**.
- Các phương pháp dựa trên probe (`deer`, `ours:A–D`) cắt đứt quá trình overthinking trước khi chạm trần ngân sách, giảm tỷ lệ chạm budget mạnh (xuống chỉ còn `0.7%–1.7%` ở `ours:B–D`) và nâng độ chính xác lên **73.3–77.0%** (+22 đến +26 điểm).

