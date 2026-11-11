# Plan v4: Loop sidecar adapter (recurrent depth) cho Qwen3-1.7B

Trạng thái: **đề xuất, chưa chạy**. Tài liệu này là thiết kế trước khi thấy số v4 nào
(đúng quy ước của `docs/preregistration_v3.md`: luật chọn và tiêu chí chốt trước, sai lệch phải khai báo).

## 0. Ý tưởng một câu

Đóng băng toàn bộ `Qwen/Qwen3-1.7B`, chèn một **sidecar ~10–25 MB** (phase-gate + per-pass LoRA
+ halting head) để các layer giữa chạy lặp T lần trong lúc `think`, rồi trả về chế độ 1-pass
bit-for-bit giống base khi thoát `think`.

Khác v3 ở chỗ: v3 là **training-free** (cắt thinking token bằng probe/early-exit), v4 **train một
adapter nhỏ** để model *dùng thêm compute* ở chỗ khó. Hai hướng bổ sung nhau, và v4 phải so trực
tiếp với `ours:D` của v3 chứ không chỉ so với vanilla.

## 1. Câu hỏi nghiên cứu (chốt trước)

- **RQ1 (chất lượng):** loop sidecar có tăng accuracy trên MATH-500 + GSM8K-300 so với vanilla
  1-pass không, và tăng bao nhiêu so với `ours:D` (v3) ở **cùng ngân sách token**?
- **RQ2 (chi phí):** loop tốn thêm bao nhiêu wall-clock thật trong một session đo duy nhất?
- **RQ3 (thích ứng):** halting head có phân bổ depth đúng chỗ (bài khó lặp nhiều) và có giữ được
  accuracy của T=3 với ít hơn ~30% compute không?

Tiêu chí thành công (chốt trước, không đổi sau khi thấy test):
- **S1:** `loop+halt` ≥ vanilla về accuracy (cận dưới CI ghép cặp ≥ −2.0 pt, cùng luật v3) **và**
  wall ratio ≤ 1.15×.
- **S2:** `loop+halt` > `ours:D` về accuracy với CI loại trừ 0, hoặc ≥ `ours:D` với ít token hơn.
- **S3 (âm tính vẫn đăng):** nếu T=2/T=3 không cải thiện NLL trên validation thì báo cáo là kết quả
  âm và dừng ở Phase 3 — đây là kết quả hợp lệ, không phải thất bại.

## 2. Base model và chia layer

Base: `Qwen/Qwen3-1.7B` (28 layer, hidden 2048, GQA 16 Q / 8 KV head, thinking mode bật).
Lý do: đã có dev/test/preregistration/grader trong repo, fp16 ~3.4 GB nên 2×T4 dư chỗ cho
activation của T=3.

Chia theo tỉ lệ của recipe tham chiếu (core 12 layer liên tiếp, coda 4–6 layer, 2 layer cuối đóng
băng hoàn toàn):

| Vùng | Layer | Chạy | Train |
|---|---|---|---|
| Prelude | L0–L9 (10) | 1 lần | đóng băng |
| **Looped core** | **L10–L21 (12)** | **T ∈ {1,2,3}** | per-pass LoRA + gate |
| Coda | L22–L27 (6) | 1 lần | LoRA nhẹ L22–L23, đóng băng L26–L27 + `lm_head` |
| Halting head | đọc hidden sau L21 | mỗi pass | linear 2048→1 |

Chọn core giữa vì: (a) KV của prelude chỉ tính 1 lần, (b) không đụng gần `lm_head` nên đầu ra
1-pass vẫn bit-for-bit (không phá stop-token behaviour), (c) 12/28 layer ⇒ T=3 tốn thêm ~0.86×
compute của một pass, không phải 3×.

## 3. Sidecar: 4 thành phần, kèm công thức sẽ code

1. **WorkspaceEntry (phase-gate)** — trộn trạng thái quay lại với anchor:
   `h_in(t) = (1-α_t)·h_anchor + α_t·RMSNorm(h(t-1))`, `α_t = σ(a_t)` khởi tạo 0.05–0.1, `α_0 = 0`.
   Có `α` riêng cho từng pass, và một bản phụ thuộc token (chiếu từ hidden) nếu Phase 2 thấy cần.
2. **Per-pass LoRA trên core** — `r=16`, `lora_alpha=32`, dropout 0.05, target `q,k,v,o` + `gate,up,down`;
   **bật từ pass 1 trở đi, tắt hoàn toàn ở pass 0**. Cộng thêm **pass embedding** nhỏ (vector 32 chiều
   cộng vào hidden) để model phân biệt đang ở vòng 2 hay 3 — rẻ hơn hẳn việc train LoRA riêng mỗi pass.
3. **Halting head** — `p_halt = σ(w·h)` sau L21. Nhãn khi train: nếu pass tiếp theo giảm CE
   < `0.02` nats thì nhãn = 1 (đã hội tụ). Ngưỡng lúc suy luận `HALT_TAU = 0.50`.
4. **KV isolation** — mỗi pass core dùng **cùng một KV slice**, không nối dài cache. Đây là chi tiết
   quyết định VRAM: nếu nối cache theo pass thì T=3 phình 3× và 2×T4 sẽ OOM.

Huấn luyện: loss PonderNet
`L = Σ_t p_{i,t}·CE(y_i, ŷ_{i,t}) + β·KL(p_i ‖ Geometric(0.5))`, `β = 0.05`, dư xác suất dồn vào pass cuối.
Loss tính **trên hidden đã trộn theo p**, không phải trên từng pass riêng lẻ, để không cần chạy coda T lần.

