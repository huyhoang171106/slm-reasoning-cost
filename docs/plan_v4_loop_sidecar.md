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

## 4. Dữ liệu

- **On-policy traces của chính Qwen3-1.7B** (không trộn model khác): dùng 150 GSM8K-train + 150
  MATH-train của `data/dev_v3.jsonl` mở rộng lên ~800 bài train, sinh thinking trace với T=0.6/top_p=0.95.
- Lọc: giữ mẫu có ít nhất một đoạn tự kiểm tra/sửa lỗi ("wait", "let me check", "alternatively"),
  và độ dài 400–2500 token (cắt phần vượt).
- **Khử nhiễm 13-gram + exact match** với MATH-500, GSM8K-300, ARC-Challenge đã dùng. Số `n_dropped`
  phải báo cáo. Không đụng test.
- Split: train / val(56 theo kiểu recipe tham chiếu) / probe(12) để log loss nhanh.

## 5. Các nhánh so sánh (quan trọng nhất của plan)

Trên **cùng** test set và cùng grader v3:

| Nhánh | Mô tả |
|---|---|
| `vanilla` | Qwen3-1.7B thinking, 1 pass (đã có số: 84.5%) |
| `T2`, `T3` | Loop cố định, không halting — đo trần của lợi ích |
| `halt` | Loop + halting head (sản phẩm chính) |
| `ours:D` (v3) | Early-exit training-free (85.6%, 0.53× token) |
| `halt + ours:D` | Ghép: dừng theo depth **và** cắt thinking ngang — nhánh ăn tiền nếu kịp |

## 6. Các phase, gate và chi phí GPU

| Phase | Việc | GPU-h (2×T4) | Gate để đi tiếp |
|---|---|---|---|
| P0 (1–2 ngày, CPU) | Script `loop_sidecar.py`: wrap HF `Qwen3Model.layers`, gate/halt/LoRA, unit test: T=1 tắt gate ⇒ logits **bit-for-bit** khớp base; T=2 forward đúng shape/KV | 0 | test pass |
| P1 | Sinh trace on-policy + khử nhiễm (Kaggle batch inference) | ~2 | ≥ 500 mẫu sạch |
| P2 | Train T=2 cố định, 200–300 step, grad ckpt, batch 1 × accum 8, seq 2048, fp16 + sdpa | ~3 | val NLL T=2 < T=1 **≥ 2%** |
| P3 | Nâng T=3 + 200 step nữa | ~2 | NLL T=3 ≤ T=2 |
| P4 | Bật halting head + KL prior, 150 step | ~2 | E[depth] giảm mà NLL không xấu hơn 0.5% |
| P5 | Đo accuracy trên **dev 300** (MATH-train/GSM8K-train held) | ~3 | chọn cấu hình theo luật v3 |
| P6 | **Test n=800** chỉ 1 cấu hình đã chọn (MATH-A, MATH-B, GSM8K300), cùng session với vanilla | ~6 | báo cáo |
| **Tổng** | | **~18 GPU-h** | vừa quota ~30 h/tuần |

Nếu P2 fail gate: dừng, viết kết quả âm (S3). Không "thử thêm vài trick" — đó là cách biến một
thí nghiệm thành cherry-pick.

## 7. Đo đạc: dùng lại hạ tầng v3, chỉ thay engine

- **Accuracy / token / exit reason:** dùng nguyên `grader_v3.py`, `data/test_small_v3.jsonl`,
  luật bootstrap CI + McNemar + Holm + ngưỡng phi kém hơn −2.0 pt của `preregistration_v3.md`.
- **Wall-clock:** vấn đề thật là vLLM 0.28 **không** chạy được loop nếu không viết plugin
  (`vllm_loop`/`vllm_loop_next` chỉ tồn tại cho stack DGX Spark của DeepSeek-V4.1).
  Quyết định: **đo trong HF transformers với static batching** (batch 32/GPU, `torch.compile` tắt),
  và **ghi rõ trong report** rằng wall-clock v4 không so trực tiếp được với wall-clock vLLM của v3.
  Bổ sung: đo `vanilla` bằng cả HF và vLLM để có một điểm quy đổi, báo cáo cả hai.
  Đây là limitation đã biết trước, không phải phát hiện muộn.
- **Depth metrics:** log `E[depth]`, % token dừng ở pass 1/2/3, và wall-clock theo batch — vì trong
  batch thực tế một token chưa halt vẫn kéo cả batch, nên `E[depth]` đẹp mà wall-clock không giảm
  là chuyện bình thường (đúng bài học từ DEER ở v3: token ratio ≠ wall ratio).
- **Kỹ thuật T4 (bắt buộc):** fp16 (không bf16, không fp8), `attn_implementation="sdpa"`,
  `gradient_checkpointing` trên từng pass core, `use_reentrant=False`, checkpoint mỗi 50 step
  ra `/kaggle/working/` (session 12 h).

## 8. Rủi ro và cách chặn

| Rủi ro | Chặn |
|---|---|
| Backprop qua T=3 OOM trên T4 16 GB | P2 chỉ T=2; nếu OOM: seq 1024 + accum 16; đo VRAM trước khi nâng T |
| 1-pass không còn bit-for-bit | unit test ở P0 là gate cứng, fail thì không train |
| Loop làm hỏng format `\boxed{}` / stop token | giữ đóng băng L26–L27 + `lm_head`; log tỉ lệ parse-fail qua `grader_v3.py` |
| Halting head "gian lận" chạy max T | KL prior β + log `E[depth]` mỗi 25 step |
| Gain chỉ là do train thêm LoRA, không phải do loop | nhánh đối chứng **LoRA-only** (cùng số param, T=1) — nếu LoRA-only bằng loop+halt thì kết luận là LoRA, không phải loop |
| Wall-clock HF không đại diện serving | báo cáo kèm limitation + điểm quy đổi HF↔vLLM |

Nhánh **LoRA-only** là nhánh mình thêm so với recipe gốc, và là nhánh dễ bị bỏ sót nhất — thiếu nó
thì phản biện "loop chỉ là regularizer" không có lời đáp.

## 9. Deliverables

- `experiments/v4/loop_sidecar.py` + `test_loop_sidecar.py` (unit test T=1 parity, T=2/T=3 shape)
- `experiments/v4/train_loop.py` (P2–P4), `run_loop_eval.py` (P5–P6), `build_kaggle_v4.py`
- `experiments/v4/raw/` (trace, checkpoint, per-item output) + `results_*`
- `reports/v4_loop_results.md` (bảng pooled + per-dataset + depth + wall-clock, kèm limitation)
- 1 mục README "v4" nối tiếp bảng v2/v3
- Sidecar cuối ≥ 60 MB thật (gate + LoRA core/coda + halt head) publish lên HF nếu kết quả dương

## 10. Việc làm ngay (thứ tự)

1. P0: viết `loop_sidecar.py` + test parity — **làm được trên CPU, không cần GPU, không cần quota**.
2. Kiểm tra VRAM budget của T=2 bằng một forward/backward giả trên 1 T4 (1 phút GPU).
3. P1 sinh trace; chạy khử nhiễm và báo `n_dropped` trước khi train.
4. Chỉ sau đó mới động vào P2.

## Quyết định đã chốt (thay cho phần câu hỏi)

- **Base:** giữ `Qwen/Qwen3-1.7B` (instruct thinking). Tái dùng nguyên test set, grader và số v3;
  đổi sang `-Base` sẽ phải làm lại cả ba thứ đó mà không thêm thông tin.
- **Nhánh ghép `halt + ours:D`:** để đồ án 2. v4 phải đứng một mình trước, nếu không sẽ không nói
  được cái gain đến từ đâu.
- **KHÔNG train local.** Local chỉ: `py_compile`, `test_loop_sidecar.py` (phần hợp đồng số, không
  cần torch), `build_kaggle_v4.py` (sinh notebook), `grade_loop.py` trên file eval đã có.
  Mọi bước cần weight hay CUDA đều chạy trên Kaggle.

## Trạng thái code (đã viết xong, chưa chạy GPU)

| File | Trạng thái |
|---|---|
| `experiments/v4/loop_sidecar.py` | xong: `LoopConfig`, gate, pass-emb, halt head, `LoopedQwen3.forward`, `generate_looped`, `generate_recompute` |
| `experiments/v4/test_loop_sidecar.py` | xong, **pass local** (32 check hợp đồng số; phần torch tự skip và phải chạy trên Kaggle) |
| `experiments/v4/train_loop.py` | xong: `parity` / `trace` / `decon` / `train` / `eval` |
| `experiments/v4/grade_loop.py` | xong, dùng lại `grader_v3.is_correct`, đã thử với file eval giả |
| `experiments/v4/build_kaggle_v4.py` | xong: sinh 5 notebook `parity|trace|train|eval|all` |
| `experiments/v4/README.md` | xong: bảng "máy nào được làm gì" |

## Hai quyết định kỹ thuật sửa so với bản plan đầu (và lý do)

1. **Một KV slot mỗi token, không một KV mỗi pass.** Mỗi pass core ghi KV ứng viên rồi bị cắt lại;
   chỉ pass cuối giữ. Nhờ vậy T=3 không nhân bộ nhớ cache. Rủi ro là bookkeeping sai âm thầm, nên
   `parity` bắt buộc depth=1 phải **trùng token với `base.generate`**; nếu sai thì eval chuyển sang
   `generate_recompute` (không cache, chậm, chắc chắn đúng).
2. **Grader v4 = grader v3.** Không viết grader thứ hai; `grade_loop.py` gọi thẳng
   `grader_v3.is_correct`. Nếu không, mọi so sánh v4↔v3 đều mất giá trị.

## Việc làm ngay

```bash
cd experiments/v4
../../.venv/bin/python test_loop_sidecar.py          # local, giây
../../.venv/bin/python build_kaggle_v4.py parity v4-parity
cd kaggle/v4-parity && kaggle kernels push -p .      # gate cứng, ~10 phút GPU
```

Chỉ khi `PARITY GATE PASSED` và `DECODE PARITY PASSED` mới chạy `trace` → `train`.
