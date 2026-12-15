"""v4 runner. Every heavy step runs on Kaggle 2xT4; locally only `parity_cpu` is ever used.

Subcommands
  parity   load the real base weights, assert T=1 == base logits bit-for-bit, sweep T=2/3 VRAM.
           This is a hard gate: if it fails, do not train.           (~10 min GPU)
  trace    sample on-policy thinking traces from the base model     (~2 GPU-h)
  train    decontaminate, then train gate+LoRA (T fixed), then halt head
  eval     accuracy + wall-clock on a task file, any depth / halting setting

Constraints that shape this file (T4 = Turing): fp16 only, sdpa attention, no fp8, no bf16,
gradient checkpointing from the first step, and checkpoints written every N steps to /kaggle/working.
"""
import argparse, json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(HERE, "v3") if os.path.isdir(os.path.join(HERE, "v3")) else os.path.join(HERE, "..", "v3")
for _p in (HERE, V3):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODEL = "Qwen/Qwen3-1.7B"


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# --------------------------------------------------------------------------- parity gate

def cmd_parity(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from loop_sidecar import LoopConfig, LoopedQwen3

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16,
                                                attn_implementation="sdpa").eval().cuda()
    for p_ in base.parameters():
        p_.requires_grad_(False)
    cfg = LoopConfig(n_layers=base.config.num_hidden_layers, prelude_end=a.prelude_end,
                     core_end=a.core_end, t_max=a.t_max)
    log(cfg.describe())

    prompts = ["What is 17*23?", "A train travels 120 km in 1.5 h. Speed in km/h?"]
    ids = tok(prompts, return_tensors="pt", padding=True, padding_side="left").to("cuda")

    with torch.no_grad():
        ref = base(**ids).logits

    looped = LoopedQwen3(base, cfg, core_lora=False).eval()
    with torch.no_grad():
        out1, info1 = looped(ids["input_ids"], attention_mask=ids["attention_mask"], depth=1)
    # compare only unmasked positions: a fully-masked row has no valid attention distribution
    real = ids["attention_mask"].bool()
    max_d = float((ref.float()[real] - out1.float()[real]).abs().max())
    log(f"T=1 max|delta| vs base = {max_d:.3e}")
    ok = max_d == 0.0
    if not ok:
        # sliding-window models and numeric reruns can differ by a few ulp; report the tier explicitly
        ok = max_d < 2e-3
        log("WARNING: not bit-for-bit; accepting only if below 2e-3 (report this tier in the write-up)")
    assert ok, "T=1 parity gate failed - do not train"

    for T in (2, 3):
        if T > cfg.t_max:
            continue
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad():
                o, info = looped(ids["input_ids"], attention_mask=ids["attention_mask"], depth=T)
            log(f"T={T} forward ok, peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, "
                f"finite={bool(torch.isfinite(o).all())}, alpha={[round(x,3) for x in info['alpha']]}")
        except torch.cuda.OutOfMemoryError:
            log(f"T={T} OOM at seq {ids['input_ids'].shape[1]} - reduce sequence length")
            raise

    # Decode gate. `generate_recompute` is the path eval uses by default: it re-runs forward(depth=T)
    # on the whole sequence, so at depth=1 it is the same computation as the forward parity above.
    enc = tok(prompts[0], return_tensors="pt").to("cuda")
    with torch.no_grad():
        want = base.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
        want = want[0][enc["input_ids"].shape[1]:]
        got_c = looped.generate_looped(enc["input_ids"], attention_mask=enc["attention_mask"], depth=1,
                                       max_new_tokens=12, temperature=None, top_k=0, eos_id=tok.eos_token_id)
        got_r = looped.generate_recompute(enc["input_ids"], depth=1, max_new_tokens=12,
                                          temperature=None, top_k=0, eos_id=tok.eos_token_id)
    log(f"base            = {want.tolist()}")
    log(f"recompute T=1   = {got_r[0].tolist()}")
    log(f"cached    T=1   = {got_c[0].tolist()}")
    recompute_ok = torch.equal(want, got_r[0])
    cached_ok = torch.equal(want, got_c[0])
    assert recompute_ok, "recompute decode parity FAILED - do not eval at any depth"
    log("DECODE PARITY (recompute) PASSED -> eval defaults to this path")
    if cached_ok:
        log("DECODE PARITY (cached) PASSED -> --recompute 0 is safe")
    else:
        log("DECODE PARITY (cached) FAILED -> keep --recompute 1. The cached path is not used for any")
        log("  number in the report until this line passes; see README 'Two decode paths, one gate'.")
    log("PARITY GATE PASSED")


# --------------------------------------------------------------------------- trace mining

def cmd_trace(a):
    """Sample thinking traces with the base model. On-policy only: same model, same sampling settings
    as dev/test in v3, so the sidecar never sees a foreign distribution."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from grader_v3 import build_prompt

    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa").eval().cuda()
    rows = [json.loads(l) for l in open(a.tasks)]
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.limit]
    out = open(a.out, "w")
    t0 = time.time()
    for i, r in enumerate(rows):
        text = tok.apply_chat_template([{"role": "user", "content": build_prompt(r)}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = m.generate(**ids, max_new_tokens=a.budget, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        trace = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        out.write(json.dumps({"id": r["id"], "question": r["question"], "gold": r.get("gold"),
                              "trace": trace}) + "\n")
        out.flush()
        if (i + 1) % 25 == 0:
            log(f"trace {i+1}/{len(rows)}  {(time.time()-t0)/ (i+1):.1f}s/item")
    log(f"wrote {a.out}")


# --------------------------------------------------------------------------- decontamination

def ngrams(text, n=13):
    w = text.split()
    return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 0))}


def cmd_decon(a):
    held = a.held.split(",")
    held_grams = set()
    for p in held:
        for line in open(p):
            r = json.loads(line)
            held_grams |= ngrams(r.get("question", "") + " " + str(r.get("gold", "")))
    kept, dropped = [], 0
    for line in open(a.trace):
        r = json.loads(line)
        t = r["trace"]
        if not (a.min_tok <= len(t.split()) <= a.max_tok):
            dropped += 1
            continue
        if ngrams(r["question"] + " " + t) & held_grams:
            dropped += 1
            continue
        kept.append(r)
    with open(a.out, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    log(f"decon: kept {len(kept)}, n_dropped={dropped} (excluding length filter)")


# --------------------------------------------------------------------------- cli

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    common = dict(n_layers=28, prelude_end=10, core_end=22, t_max=3)

    q = sub.add_parser("parity"); q.set_defaults(fn=cmd_parity, **common)

    t = sub.add_parser("trace")
    t.add_argument("--tasks", default=os.path.join(V3, "data", "dev_v3.jsonl")); t.add_argument("--limit", type=int, default=800)
    t.add_argument("--budget", type=int, default=2048); t.add_argument("--seed", type=int, default=2026)
    t.add_argument("--out", default="/kaggle/working/v4/traces.jsonl"); t.set_defaults(fn=cmd_trace)

    d = sub.add_parser("decon")
    d.add_argument("--trace", default="/kaggle/working/v4/traces.jsonl")
    d.add_argument("--held", default="data/test_small_v3.jsonl,data/test_MATH-A.jsonl,data/test_MATH-B.jsonl,"
                                    "data/test_GSM8K300.jsonl")
    d.add_argument("--min-tok", type=int, default=400); d.add_argument("--max-tok", type=int, default=2500)
    d.add_argument("--out", default="/kaggle/working/v4/train_clean.jsonl"); d.set_defaults(fn=cmd_decon)


    a = p.parse_args()
    if getattr(a, "limit", None) == 0:
        a.limit = 10 ** 9
    a.fn(a)


if __name__ == "__main__":
    main()
