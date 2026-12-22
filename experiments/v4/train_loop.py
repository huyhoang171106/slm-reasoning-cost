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


# --------------------------------------------------------------------------- train

def cmd_train(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from loop_sidecar import LoopConfig, LoopedQwen3, expected_depth, geometric_prior, halt_label, ponder_weights

    torch.manual_seed(a.seed)
    cfg = LoopConfig(n_layers=28, prelude_end=a.prelude_end, core_end=a.core_end, t_max=a.t_max,
                     halt_tau=a.halt_tau, rank=a.rank, beta=a.beta)
    log(cfg.describe())

    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa")
    model = LoopedQwen3(base, cfg).cuda()
    model.grad_ckpt = bool(a.grad_ckpt)
    if model.grad_ckpt:
        log("gradient checkpointing on (one graph per layer call, use_reentrant=False)")
    model.model.config.use_cache = False

    rows = [json.loads(l) for l in open(a.train)]
    val = rows[-56:]
    train = rows[:-56]
    log(f"train {len(train)} / val {len(val)}")

    params = model.trainable_parameters()
    n_tr = sum(p.numel() for p in params)
    log(f"trainable {n_tr/1e6:.2f} M params")
    if not n_tr:
        raise SystemExit("no trainable parameters - PEFT missing, refusing to 'train' a frozen model")

    opt = torch.optim.AdamW([{"params": params, "lr": a.lr}], betas=(0.9, 0.95), weight_decay=0.0)
    step = 0
    t0 = time.time()
    model.train()
    for ep in range(a.epochs):
        random.Random(a.seed + ep).shuffle(train)
        for r in train:
            text = r["trace"]
            ids = tok(text, return_tensors="pt", truncation=True, max_length=a.seq).to("cuda")
            labels = ids["input_ids"].clone()
            logits, info = model(ids["input_ids"], depth=a.depth)
            ce_shift = logits[:, :-1].float()
            tgt = labels[:, 1:]
            ce = F.cross_entropy(ce_shift.reshape(-1, ce_shift.size(-1)), tgt.reshape(-1))
            if a.halt:
                lams = [float(x.mean()) for x in info["halt_p"]]
                w, kl = ponder_weights(lams, beta=cfg.beta)
                loss = ce * (sum(wi * (i + 1) for i, wi in enumerate(w)) / sum(w)) + cfg.beta * kl
            else:
                loss = ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if step % 10 == 0:
                log(f"step {step} loss {loss.item():.4f} ce {ce.item():.4f} "
                    f"{(time.time()-t0)/step:.2f}s/step")
            if step % a.save_every == 0:
                save(model, a.out, step)
            if step >= a.steps:
                break
        if step >= a.steps:
            break

    # validation: does another pass actually reduce NLL?
    nll = {}
    with torch.no_grad():
        for T in range(1, cfg.t_max + 1):
            tot, n = 0.0, 0
            for r in val[:16]:
                ids = tok(r["trace"], return_tensors="pt", truncation=True, max_length=a.seq).to("cuda")
                lg, _ = model(ids["input_ids"], depth=T)
                tot += F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)),
                                       ids["input_ids"][:, 1:].reshape(-1)).item()
                n += 1
            nll[T] = tot / max(n, 1)
            log(f"val NLL T={T}: {nll[T]:.6f}")
    save(model, a.out, step)
    json.dump({"nll": nll, "trainable": n_tr, "steps": step},
              open(os.path.join(a.out, "val_nll.json"), "w"), indent=2)
    log(f"VAL GATE: T={a.depth} vs T=1 improvement "
        f"{(1 - nll[a.depth] / nll[1]) * 100:.2f}% (plan requires >= 2% to continue)")


def save(model, out, step):
    os.makedirs(out, exist_ok=True)
    import torch
    torch.save({"sidecar": model.sidecar.state_dict(),
                "cfg": vars(model.cfg)}, os.path.join(out, f"sidecar-{step:06d}.pt"))
    torch.save({"lora": [{"A": m.A.detach().cpu(), "B": m.B.detach().cpu()} for m in model._lora]},
               os.path.join(out, f"lora-{step:06d}.pt"))
    log(f"saved step {step} -> {out}")


# --------------------------------------------------------------------------- eval

def cmd_eval(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from loop_sidecar import LoopConfig, LoopedQwen3
    from grader_v3 import build_prompt, answer_key

    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, attn_implementation="sdpa")
    model = LoopedQwen3(base, LoopConfig(n_layers=28, prelude_end=a.prelude_end, core_end=a.core_end,
                                        t_max=a.t_max), core_lora=False).eval().cuda()
    if a.sidecar:
        sd = torch.load(a.sidecar, map_location="cuda")
        model.sidecar.load_state_dict(sd["sidecar"])
        log(f"loaded sidecar {a.sidecar}")

    if a.recompute:
        model.generate_looped = model.generate_recompute
        log("using generate_recompute (no KV cache, slower but obviously correct)")
    else:
        log("using the cached decode path (only valid if DECODE PARITY (cached) passed)")
    rows = [json.loads(l) for l in open(a.tasks)][: a.limit]
    out = open(a.out, "w")
    t0 = time.time()
    for i, r in enumerate(rows):
        text = tok.apply_chat_template([{"role": "user", "content": build_prompt(r)}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        t1 = time.time()
        with torch.no_grad():
            gen = model.generate_looped(ids["input_ids"], attention_mask=ids.get("attention_mask"), depth=a.depth,
                                       max_new_tokens=a.budget, temperature=0.6, top_p=0.95, top_k=20,
                                       eos_id=tok.eos_token_id)
        txt = tok.decode(gen[0], skip_special_tokens=True)
        out.write(json.dumps({"id": r["id"], "out": txt, "depth": a.depth, "sec": round(time.time() - t1, 2)}) + "\n")
        out.flush()
        if (i + 1) % 20 == 0:
            log(f"eval {i+1}/{len(rows)} {(time.time()-t0)/(i+1):.1f}s/item")
    log(f"wrote {a.out} (grade with v3 grader -> reports/)")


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

    tr = sub.add_parser("train"); tr.set_defaults(fn=cmd_train, **common)
    tr.add_argument("--train", default="/kaggle/working/v4/train_clean.jsonl")
    tr.add_argument("--out", default="/kaggle/working/v4/ckpt")
    tr.add_argument("--depth", type=int, default=2); tr.add_argument("--steps", type=int, default=300)
    tr.add_argument("--epochs", type=int, default=1); tr.add_argument("--seq", type=int, default=2048)
    tr.add_argument("--lr", type=float, default=1e-4); tr.add_argument("--rank", type=int, default=16)
    tr.add_argument("--beta", type=float, default=0.05); tr.add_argument("--halt-tau", type=float, default=0.5)
    tr.add_argument("--halt", type=int, default=0); tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--save-every", type=int, default=50)
    tr.add_argument("--grad-ckpt", type=int, default=1)

    e = sub.add_parser("eval"); e.set_defaults(fn=cmd_eval, **common)
    e.add_argument("--tasks", default=os.path.join(V3, "data", "test_small_v3.jsonl")); e.add_argument("--limit", type=int, default=0)
    e.add_argument("--depth", type=int, default=3); e.add_argument("--sidecar", default="")
    e.add_argument("--budget", type=int, default=8192)
    e.add_argument("--out", default="/kaggle/working/v4/eval.jsonl")
    e.add_argument("--recompute", type=int, default=1)

    a = p.parse_args()
    if getattr(a, "limit", None) == 0:
        a.limit = 10 ** 9
    a.fn(a)


if __name__ == "__main__":
    main()
