# Plan v3: cải thiện model reasoning 1–2B có sẵn (training-free), tối ưu tốc độ GPU thật

## Câu hỏi nghiên cứu
1. Trên model reasoning nhỏ (Qwen3-1.7B thinking, DeepSeek-R1-Distill-Qwen-1.5B), các kỹ thuật dừng sớm / cắt overthinking
   có giảm **wall-clock thật dưới continuous batching (vLLM, 2×T4)** như giảm token không? (DEER chỉ đo latency bằng HF transformers, bs=1.)
2. Một bộ kết hợp rẻ (DEER confidence + answer-convergence + loop breaker + budget forcing, probe có khoảng cách tối thiểu)
   có vượt DEER/NoWait về Pareto accuracy–wall-clock không?
3. Cấu hình hệ thống nào (CUDA graphs, prefix caching, max_num_seqs, DP vs TP) cho throughput cao nhất trên T4?

## Model
- Qwen/Qwen3-1.7B (thinking mode; sampling khuyến nghị T=0.6, top_p=0.95, top_k=20)
- deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B (T=0.6, top_p=0.95)
- (tuỳ chọn) Qwen/Qwen3.5-2B — kiến trúc linear-attention lai, có thể không chạy trên T4; chỉ thử ở smoke.
- Ghi chú: kết quả Qwen3.5-0.8B = 0% của kernel cũ `qwen35-tp2-500-benchmark` là do pipeline lỗi (cột answer lệch), không dùng làm bằng chứng.

## Dữ liệu
- Test: GSM8K test 1319, MATH-500 500, ARC-Challenge test 500 (ngẫu nhiên seed 2026, ngoài miền — không tune).
- Dev (chỉ để chọn hyperparam của phương pháp kết hợp): GSM8K train 150 + MATH train 150 (EleutherAI/hendrycks_math), không giao với test.

## Phương pháp (cùng một async engine, cùng ngân sách B=8192 token thinking + budget forcing)
- vanilla: think tới </think> hoặc B → ép "</think>" → kết luận (≤512)
- nowait: logit bias −100 cho token "Wait"/"Hmm"/"Alternatively" (2506.08343)
- deer: probe tại ATP "Wait", λ=0.95, geomean prob của token đáp án (2504.15895)
- ours (grid 4 cấu hình, chọn trên dev theo luật đăng ký trước): deer + answer convergence + loop breaker + min-gap probe
- parallel (offline từ k=4 mẫu vanilla): maj@4, short-1@4, short-3@4 (2505.17813)

## Luật chọn trên dev (đăng ký trước)
Chọn cấu hình ours có mean tokens nhỏ nhất với dev accuracy ≥ vanilla dev accuracy − 1.0 điểm; hoà → accuracy cao hơn.

## Metrics
accuracy (95% CI bootstrap, paired McNemar vs vanilla), mean gen tokens (gồm token probe), wall-clock toàn bộ tập trên 2×T4,
tok/s, exit rate, số probe, % chạm budget, latency bs=1 (subset).

## Task ledger
- [x] build_tasks_v3.py + data (test 2319, dev 300, sysbench 256; 0 overlap)
- [x] grader_v3.py + unit tests (+ gold self-check 0 failures)
- [x] engine_v3.py (AsyncLLM, token-id resume) + mock test
- [ ] sysbench (eager vs cudagraph, APC, max_num_seqs)
- [x] notebook builder; smoke Kaggle (hoang1711/reasoning-v3-smoke, COMPLETE)
- [~] dev + sysbench Kaggle: reasoning-v3-dev hit 12 h limit (partial); resumed as hoang1711/reasoning-v3-dev2 (RUNNING since 2026-11-03 ~19:50 +07)
- [ ] full run Kaggle; analyze_v3.py; báo cáo

## Verification log
- 2026-11-03 test_grader_v3.py: ALL GRADER TESTS PASSED; gold self-check 0/2619 failures
- test_engine_mock.py: ALL ENGINE MOCK TESTS PASSED (fake vLLM + real Qwen3 tokenizer)
- Bug found by mock: transformers 5.x apply_chat_template(tokenize=True) returns BatchEncoding -> fixed (render text then encode)
- Smoke (limit 3/dataset/shard): 0 errors all methods; vLLM 0.28.0, transformers 5.16.1, TRITON_ATTN backend on T4
- T4 facts (smoke logs): fp8 KV cache unsupported (needs SM89+); TP=2 OOM at gpu_util 0.92; KV cache tokens:
  Qwen3-1.7B 81,920 | R1-1.5B 329,904 | Qwen3.5-2B 427,622
- Qwen3.5-2B default non-thinking (model card) -> smoke ran it WITHOUT thinking; fixed: enable_thinking=True
- Model card: Qwen3.5-2B thinking mode "more prone to entering thinking loops" -> motivates loop breaker
- 2026-11-03 ~02:00 pushed hoang1711/reasoning-v3-dev (dev 300 × 3 models × 7 methods + sysbench 6 configs); 02:59 status RUNNING
- Handoff notes: kept locally, not in repo
- 2026-11-03 19:34 reasoning-v3-dev status CANCEL_ACKNOWLEDGED (12 h limit). Done: Qwen3 vanilla 300/300, nowait 150/300 (shard0).
  Root cause: driver timeout `p.kill()` killed only the engine parent; vLLM EngineCore children kept the GPUs (R1 startup:
  "Free memory 1.48/14.56 GiB") -> every later job (R1, Qwen3.5, all sysbench) failed at init; engine only os._exit'ed on success.
  Notebook log stopped at t=8125 s, so the cause of the remaining ~10 h idle is unobserved (quick_eval/analyze run in ~1 s locally).
- Fixes: engine always os._exit (also on error); driver: process groups + killpg, wait for free GPU, global deadline,
  watchdog (log silent 15 min / no request finished 40 min -> kill), 60 s status lines (HB + vLLM stats + nvidia-smi).
  Driver tested locally with fake engines (child process killed, hang detected, deadline skip). Mock engine test passes.
- Grader false negatives found by spot-check, fixed + unit tests: \text{..} string answers; lettered MATH problems answered
  with the letter. Gold self-check 0/2875. Qwen3 dev vanilla 263 -> 266/300, nowait 133 -> 134/150 (no reruns needed).
- Partial dev (Qwen3, regraded): vanilla 88.7% / 3261 tok; nowait (shard0 only, n=150) paired Δ -2.0 [-5.3,+0.7] pt,
  tok ratio 0.82, wall ratio 0.76 (same shard). Not a final result (half the items).
- Design limitation observed: conclusion cap 512 tokens. 61/271 natural </think> exits and 25/29 budget exits hit the cap;
  budget exits then have no \boxed (4/29 correct). Kept unchanged on dev for comparability; decide before test.
- Throughput (dev2 sysbench live, Qwen3, T4): GPU 100% util, ~1425-1500 MHz, ~70 W (power cap), vLLM gen 640 tok/s at 64 running
  -> 267 tok/s at 33 running as KV grows; req_seed on/off ~equal. Inference: attention-bound (TRITON_ATTN on SM75 + large Qwen3 KV).
  Full-test cost at dev speed: Qwen3 vanilla alone ~2319/300 x ~4500 s/shard ~ 9.7 h on 2xT4 -> full test plan is NOT feasible; must be cut.
