"""Per-request latency at batch size 1 (the edge-deployment setting), measured separately from throughput runs.
Times Direct / CoT / PoT(+execution) on a fixed random sample of numeric test items, one request at a time."""
import argparse, json, os, random, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import prompt_direct, prompt_cot, prompt_pot, run_pot, require_trusted_pot
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--tasks"); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    require_trusted_pot()
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="float16", max_model_len=3072, gpu_memory_utilization=0.90, enforce_eager=True, seed=0, trust_remote_code=True)
    tok = llm.get_tokenizer()
    chat = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    items = [json.loads(l) for l in open(a.tasks)]
    items = [t for t in items if t["split"] == "test" and t["answer_type"] == "numeric"]
    random.Random(7).shuffle(items); items = items[:a.n]
    llm.generate([chat("warm up")], SamplingParams(max_tokens=8))
    rows = []
    for t in items:
        for name, p, mx in [("direct", prompt_direct(t), 48), ("cot", prompt_cot(t), 1024), ("pot", prompt_pot(t), 640)]:
            t0 = time.perf_counter(); o = llm.generate([chat(p)], SamplingParams(temperature=0.0, max_tokens=mx), use_tqdm=False)
            gen_s = time.perf_counter() - t0; ex_s = 0.0
            if name == "pot":
                t1 = time.perf_counter(); run_pot(o[0].outputs[0].text); ex_s = time.perf_counter() - t1
            rows.append(dict(id=t["id"], method=name, gen_s=gen_s, exec_s=ex_s, total_s=gen_s + ex_s, gen_tokens=len(o[0].outputs[0].token_ids)))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "latency_bs1.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    for m in ["direct", "cot", "pot"]:
        xs = sorted(r["total_s"] for r in rows if r["method"] == m)
        print(m, "p50 %.2fs p95 %.2fs" % (statistics.median(xs), xs[int(0.95 * (len(xs) - 1))]))


# vLLM spawns engine processes with the 'spawn' method -> the main-module guard is required.
if __name__ == "__main__":
    main()
