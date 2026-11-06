"""vLLM generation worker for one model and one data shard (one GPU).

Phases (all zero-shot, chat template of the model):
  direct      greedy, all items
  cot         greedy, all items
  pot         greedy, numeric items only (GSM8K, SVAMP)
  cot_samples n=8, T=0.7, top_p=0.95, all items        -> SC@k, ESC, adaptive-consistency offline
  pot_samples n=4, T=0.7, top_p=0.95, numeric items    -> PoT-SC, mixed-representation voting
  reflect     greedy 2nd turn on top of greedy CoT (intrinsic self-correction, no gold, no external feedback)
Each phase writes <out>/<phase>.jsonl; existing phases are skipped so a restart resumes.
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (prompt_direct, prompt_cot, prompt_pot, prompt_reflect, extract, run_pot, require_trusted_pot)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N items of the shard")
    ap.add_argument("--max_model_len", type=int, default=3072)
    args = ap.parse_args()
    require_trusted_pot()  # Fail before allocating a GPU or generating any code.

    os.makedirs(args.out, exist_ok=True)
    tasks = [json.loads(l) for l in open(args.tasks)]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    if args.limit:
        tasks = tasks[:args.limit]
    num = [t for t in tasks if t["answer_type"] == "numeric"]
    print(f"[worker {args.shard}] {args.model}: {len(tasks)} items ({len(num)} numeric)", flush=True)

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="float16", max_model_len=args.max_model_len, gpu_memory_utilization=0.90,
              enforce_eager=True, seed=0, trust_remote_code=True)
    tok = llm.get_tokenizer()


    def chat(messages):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


    def run_phase(name, items, build_msgs, sp):
        path = os.path.join(args.out, f"{name}.jsonl")
        if os.path.exists(path):
            print(f"[worker {args.shard}] skip {name} (exists)", flush=True)
            return [json.loads(l) for l in open(path)]
        prompts = [chat(build_msgs(t)) for t in items]
        t0 = time.time()
        outs = llm.generate(prompts, sp)
        dt = time.time() - t0
        gen = sum(len(c.token_ids) for o in outs for c in o.outputs)
        recs = []
        for t, o in zip(items, outs):
            recs.append(dict(id=t["id"], prompt_tokens=len(o.prompt_token_ids),
                             completion_tokens=[len(c.token_ids) for c in o.outputs],
                             finish=[c.finish_reason for c in o.outputs],
                             texts=[c.text for c in o.outputs]))
        with open(path, "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(args.out, "phase_times.jsonl"), "a") as f:
            f.write(json.dumps(dict(phase=name, n_items=len(items), wall_s=dt, gen_tokens=gen,
                                    throughput_tok_s=gen / max(dt, 1e-9))) + "\n")
        print(f"[worker {args.shard}] {name}: {len(items)} items, {gen} gen tokens, {dt:.0f}s, {gen/max(dt,1e-9):.0f} tok/s", flush=True)
        return recs


    greedy = lambda mx: SamplingParams(temperature=0.0, max_tokens=mx)
    sample = lambda n, mx: SamplingParams(n=n, temperature=0.7, top_p=0.95, max_tokens=mx, seed=1234)

    u = lambda p: [{"role": "user", "content": p}]
    run_phase("direct", tasks, lambda t: u(prompt_direct(t)), greedy(48))
    cot = run_phase("cot", tasks, lambda t: u(prompt_cot(t)), greedy(1024))
    run_phase("pot", num, lambda t: u(prompt_pot(t)), greedy(640))
    run_phase("cot_samples", tasks, lambda t: u(prompt_cot(t)), sample(8, 1024))
    run_phase("pot_samples", num, lambda t: u(prompt_pot(t)), sample(4, 640))
    cot_text = {r["id"]: r["texts"][0] for r in cot}
    run_phase("reflect", tasks, lambda t: [{"role": "user", "content": prompt_cot(t)},
                                           {"role": "assistant", "content": cot_text[t["id"]]},
                                           {"role": "user", "content": prompt_reflect(t)}], greedy(1024))

    # ---- execute PoT programs (isolated subprocesses, 5 s timeout each)
    for name in ["pot", "pot_samples"]:
        src = os.path.join(args.out, f"{name}.jsonl")
        dst = os.path.join(args.out, f"{name}_exec.jsonl")
        if os.path.exists(dst):
            continue
        recs = [json.loads(l) for l in open(src)]
        flat = [(i, j, txt) for i, r in enumerate(recs) for j, txt in enumerate(r["texts"])]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=4) as ex:  # each call spawns its own isolated interpreter
            res = list(ex.map(run_pot, [x[2] for x in flat]))
        out = [dict(id=r["id"], answers=[None] * len(r["texts"]), status=[None] * len(r["texts"])) for r in recs]
        for (i, j, _), (v, st) in zip(flat, res):
            out[i]["answers"][j] = v
            out[i]["status"][j] = st
        with open(dst, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        print(f"[worker {args.shard}] executed {len(flat)} programs for {name} in {time.time()-t0:.0f}s", flush=True)

    open(os.path.join(args.out, "DONE"), "w").write("ok")
    print(f"[worker {args.shard}] DONE", flush=True)


# vLLM spawns engine processes with the 'spawn' method -> the main-module guard is required.
if __name__ == "__main__":
    main()
