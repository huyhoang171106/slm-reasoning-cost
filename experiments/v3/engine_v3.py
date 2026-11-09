"""v3 runner: training-free efficiency methods for small reasoning models on one GPU (vLLM AsyncLLM).

Every problem is an asyncio coroutine; the vLLM scheduler keeps the batch full while individual problems
pause for probes / early exits (continuous batching). Generation is resumed from token ids (never re-tokenised).

Methods (all share thinking budget B with budget forcing, conclusion <= CONCL tokens):
  vanilla            think until </think> or B tokens -> force "</think>" -> conclusion
  nowait             vanilla + logit bias -100 on reflection words (Wait/Hmm/Alternatively, all case/space variants)
  deer               stop at "Wait" (action-transition point), greedy trial answer after "**Final Answer**\\n\\boxed{",
                     exit if geometric-mean max-prob of answer tokens > lam (=0.95)  [Yang et al. 2025, 2504.15895]
  ours:<cfg>         deer + answer convergence (last `agree` trial answers identical and conf >= lam_low)
                     + n-gram loop breaker + minimum token gap between probes + chunked checks
  samples            k independent vanilla traces (different seeds) -> offline maj@k / short-m@k
"""
import argparse, asyncio, gzip, json, math, os, sys, time, uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grader_v3 import build_prompt, probe_answer, final_answer_text, answer_key

OURS_CFGS = {
    # name: lam, lam_low, agree, min_gap, loop
    "A": dict(lam=0.95, lam_low=1.01, agree=0, min_gap=96, loop=True),   # deer + loop breaker + min gap (ablation)
    "B": dict(lam=0.95, lam_low=0.50, agree=3, min_gap=96, loop=True),
    "C": dict(lam=0.95, lam_low=0.50, agree=2, min_gap=96, loop=True),
    "D": dict(lam=0.90, lam_low=0.50, agree=3, min_gap=96, loop=True),
    # Isolated single-factor ablations on top of deer (lam=0.95, agree=0, min_gap=0, loop=False):
    "gap96": dict(lam=0.95, lam_low=1.01, agree=0, min_gap=96, loop=False),
    "lam90": dict(lam=0.90, lam_low=1.01, agree=0, min_gap=0, loop=False),
    "agree3": dict(lam=0.95, lam_low=0.50, agree=3, min_gap=0, loop=False),
}
REFLECT_WORDS = {"wait", "hmm", "alternatively"}


def loop_detect(ids, window=512, n=16, thresh=0.4):
    if len(ids) < window:
        return False
    w = ids[-window:]
    grams = {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return len(grams) / (len(w) - n + 1) < thresh


async def main_async(args):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    try:
        from vllm.v1.engine.async_llm import AsyncLLM
    except ImportError:
        from vllm import AsyncLLMEngine as AsyncLLM

    ea = dict(model=args.model, dtype="float16", max_model_len=args.budget + 2048, gpu_memory_utilization=args.gpu_util,
              enforce_eager=bool(args.eager), enable_prefix_caching=bool(args.apc), max_num_seqs=args.max_num_seqs,
              seed=0, trust_remote_code=True, tensor_parallel_size=args.tp, disable_log_stats=False)
    if args.priority:
        ea["scheduling_policy"] = "priority"
    if args.kv_fp8:
        ea["kv_cache_dtype"] = "fp8"
    t_load = time.time()
    try:
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**ea))
    except Exception as e:  # e.g. prefix caching unsupported for a hybrid architecture -> retry without it
        if not ea["enable_prefix_caching"]:
            raise
        print(f"[{args.tag}] engine init failed with APC ({type(e).__name__}: {str(e)[:300]}) -> retry apc=0", flush=True)
        ea["enable_prefix_caching"] = False
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**ea))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"[{args.tag}] engine ready in {time.time()-t_load:.0f}s  args={ea}", flush=True)

    end_think = tok.convert_tokens_to_ids("</think>")
    assert isinstance(end_think, int) and end_think != tok.unk_token_id, "model has no </think> token"
    eos_ids = {i for i in [tok.eos_token_id] if i is not None}
    nl = tok.encode("\n", add_special_tokens=False)
    nlnl = tok.encode("\n\n", add_special_tokens=False)
    inducer = tok.encode("\n\n**Final Answer**\n\\boxed{", add_special_tokens=False)
    atp_ids, reflect_ids = set(), set()
    for i in range(len(tok)):
        s = tok.decode([i])
        if s.strip() == "Wait":
            atp_ids.add(i)
        if s.strip().strip(",.:!").lower() in REFLECT_WORDS:
            reflect_ids.add(i)
    print(f"[{args.tag}] </think>={end_think} atp={sorted(atp_ids)} reflect={len(reflect_ids)} tokens", flush=True)

    samp = dict(temperature=0.6, top_p=0.95) | (dict(top_k=20) if "qwen3" in args.model.lower() else {})

    def sp(max_tokens, seed, stop_ids=(), greedy=False, logprobs=None, bias=None):
        kw = dict(max_tokens=max_tokens, stop_token_ids=list(stop_ids), detokenize=False,
                  output_kind=RequestOutputKind.FINAL_ONLY, skip_special_tokens=False)
        kw |= dict(temperature=0.0) if greedy else (dict(samp, seed=seed) if args.req_seed else dict(samp))
        if logprobs is not None:
            kw["logprobs"] = logprobs
        if bias:
            kw["logit_bias"] = bias
        return SamplingParams(**kw)

    stats = dict(requests=0, inflight=0, req_done=0, tok_done=0, items_done=0, items_total=0, method="-", t0=time.time())

    async def heartbeat():
        """One status line per minute (read live with `kaggle kernels logs -f`) + vLLM engine stats
        (generation throughput, running/waiting requests, KV-cache usage, preemptions)."""
        last_req, last_change = -1, time.time()
        while True:
            await asyncio.sleep(args.hb_s)
            try:
                await engine.do_log_stats()
            except Exception as e:
                print(f"[{args.tag}] do_log_stats failed: {e}", flush=True)
            el = time.time() - stats["t0"]
            if stats["req_done"] != last_req:
                last_req, last_change = stats["req_done"], time.time()
            idle = (time.time() - last_change) / 60
            d, n = stats["items_done"], stats["items_total"]
            eta = (el / d * (n - d) / 60) if d else float("nan")
            print(f"[HB {args.tag}] method={stats['method']} items={d}/{n} inflight_req={stats['inflight']} "
                  f"req_done={stats['req_done']} tok_done={stats['tok_done']} el={el/60:.1f}m "
                  f"tok/s(done)={stats['tok_done']/max(el,1):.0f} eta={eta:.0f}m"
                  + (f" WARN_no_request_finished_for={idle:.0f}m" if idle >= 10 else ""), flush=True)

    async def gen(ids, params, prio):
        stats["requests"] += 1
        stats["inflight"] += 1
        kw = dict(priority=prio) if args.priority else {}
        final = None
        try:
            async for out in engine.generate(TokensPrompt(prompt_token_ids=list(ids)), params, uuid.uuid4().hex, **kw):
                final = out
        finally:
            stats["inflight"] -= 1
        stats["req_done"] += 1
        stats["tok_done"] += len(final.outputs[0].token_ids)
        c = final.outputs[0]
        out_ids = list(c.token_ids)
        if c.finish_reason == "stop" and isinstance(c.stop_reason, int) and (not out_ids or out_ids[-1] != c.stop_reason):
            out_ids.append(c.stop_reason)
        return out_ids, c.finish_reason, c.logprobs

    async def probe(ctx_ids):
        """Trial answer after the inducer; confidence = geometric mean of the greedy token probs up to the closing brace.
        --think_close 1 (official DEER Qwen3 variant, github.com/iie-ycx/DEER vllm-deer-qwen3.py): the probe may continue
        up to </think>, and the confidence counts only if the model emits </think> right after the trial answer."""
        stop = [end_think] if args.think_close else []
        ids, _, lps = await gen(ctx_ids + inducer, sp(24, 0, stop_ids=stop, greedy=True, logprobs=1), 0)
        for k in range(1, len(ids) + 1):
            a = probe_answer(tok.decode(ids[:k]))
            if a is not None:
                lp = [lps[j][ids[j]].logprob for j in range(k)] if lps else [0.0]
                conf = math.exp(sum(lp) / len(lp))
                if args.think_close and not (ids and ids[-1] == end_think):
                    conf = 0.0
                return a, conf, len(ids)
        return None, 0.0, len(ids)

    async def solve(t, method, seed):
        cfg = None
        if method.startswith("ours:"):
            cfg = OURS_CFGS[method.split(":")[1]]
        use_probe = method == "deer" or cfg is not None
        bias = {i: -100.0 for i in reflect_ids} if method == "nowait" else None
        prompt = tok.encode(tok.apply_chat_template([{"role": "user", "content": build_prompt(t)}], add_generation_prompt=True,
                                                    tokenize=False, enable_thinking=True), add_special_tokens=False)
        t0 = time.time()
        think, seg, n_probe, probe_tok, hist, last_probe_at = [], 0, 0, 0, [], -10 ** 9
        exit_reason, probe_ans = None, None
        stop = {end_think} | eos_ids | (atp_ids if use_probe else set())
        chunk = 1024 if cfg and cfg["loop"] else args.budget
        while True:
            room = args.budget - len(think)
            if room <= 0:
                exit_reason = "budget"
                break
            ids, fin, _ = await gen(prompt + think, sp(min(room, chunk), seed + seg, stop, bias=bias), 1 if seg == 0 else 0)
            seg += 1
            think += ids
            last = think[-1] if think else None
            if last == end_think:
                exit_reason = "think_end"
                break
            at_atp = fin == "stop" and use_probe and last in atp_ids
            if fin == "stop" and not at_atp:  # EOS (token may or may not be appended by vLLM) or other stop
                exit_reason = "eos"
                break
            if cfg and cfg["loop"] and loop_detect(think):
                exit_reason = "loop"
                if last in atp_ids:
                    think = think[:-1]
                break
            if at_atp:
                gap = cfg["min_gap"] if cfg else 0
                if len(think) - last_probe_at < gap:
                    continue
                last_probe_at = len(think)
                a, conf, nt = await probe(prompt + think[:-1])
                n_probe += 1
                probe_tok += nt
                hist.append(answer_key(t, a) if a is not None else None)
                lam = cfg["lam"] if cfg else args.lam
                if a is not None and conf > lam:
                    exit_reason, probe_ans = "probe_conf", a
                elif (cfg and cfg["agree"] and a is not None and conf >= cfg["lam_low"] and len(hist) >= cfg["agree"]
                      and len(set(hist[-cfg["agree"]:])) == 1):
                    exit_reason, probe_ans = "probe_agree", a
                if exit_reason:
                    think = think[:-1]
                    break
        concl = []
        if exit_reason != "eos":
            tail = [] if exit_reason == "think_end" else nl + [end_think] + nlnl
            think += tail
            concl, _, _ = await gen(prompt + think, sp(args.concl, seed + 999), 0)
        text = tok.decode(think + concl, skip_special_tokens=False)
        ans = final_answer_text(t, tok.decode(concl) if concl else text)
        if ans is None and probe_ans is not None:
            ans = probe_ans
        if ans is None:
            ans = final_answer_text(t, text)
        return dict(id=t["id"], method=method, seed=seed, answer=ans, exit=exit_reason, think_tokens=len(think),
                    concl_tokens=len(concl), gen_tokens=len(think) + len(concl), probe_tokens=probe_tok, n_probe=n_probe,
                    segments=seg, latency_s=time.time() - t0, prompt_tokens=len(prompt), probe_hist=hist[-8:], text=text)

    hb = asyncio.create_task(heartbeat())
    tasks = [json.loads(l) for l in open(args.tasks)]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    if args.limit:
        by = {}
        for t in tasks:
            by.setdefault(t["dataset"], []).append(t)
        tasks = [t for v in by.values() for t in v[:args.limit]]
    os.makedirs(args.out, exist_ok=True)
    sem = asyncio.Semaphore(args.inflight)

    async def guarded(t, m, seed):
        async with sem:
            try:
                r = await solve(t, m, seed)
                stats["items_done"] += 1
                return r
            except Exception as e:  # keep the run alive; failures are counted in the report
                import traceback
                traceback.print_exc()
                stats["items_done"] += 1
                return dict(id=t["id"], method=m, seed=seed, answer=None, exit="error:" + type(e).__name__, think_tokens=0,
                            concl_tokens=0, gen_tokens=0, probe_tokens=0, n_probe=0, segments=0, latency_s=0.0,
                            prompt_tokens=0, probe_hist=[], text=repr(e))

    for method in args.methods.split(","):
        path = os.path.join(args.out, f"{method.replace(':', '_')}.jsonl.gz")
        if os.path.exists(path):
            print(f"[{args.tag}] skip {method}", flush=True)
            continue
        k = args.k if method == "samples" else 1
        jobs = [(t, "vanilla" if method == "samples" else method, 1000 * b + 7) for t in tasks for b in range(k)]
        stats.update(requests=0, req_done=0, tok_done=0, items_done=0, items_total=len(jobs), method=method, t0=time.time())
        print(f"[{args.tag}] START {method}: {len(jobs)} items", flush=True)
        t0 = time.time()
        res = await asyncio.gather(*[guarded(t, m, s) for t, m, s in jobs])
        wall = time.time() - t0
        for r in res:
            r["method"] = method
        with gzip.open(path, "wt") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        gen_tok = sum(r["gen_tokens"] + r["probe_tokens"] for r in res)
        exits = {}
        for r in res:
            exits[r["exit"]] = exits.get(r["exit"], 0) + 1
        rec = dict(method=method, n=len(res), wall_s=wall, gen_tokens=gen_tok, tok_s=gen_tok / wall, requests=stats["requests"],
                   exits=exits, mean_gen=sum(r["gen_tokens"] for r in res) / len(res), engine=ea)
        with open(os.path.join(args.out, "timings.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{args.tag}] {method}: n={len(res)} wall={wall:.0f}s tok/s={gen_tok/wall:.0f} mean_gen={rec['mean_gen']:.0f} "
              f"requests={stats['requests']} exits={exits}", flush=True)
    hb.cancel()
    open(os.path.join(args.out, "DONE"), "w").write("ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="vanilla,nowait,deer,ours:A,ours:B,ours:C,ours:D")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N items per dataset of this shard")
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--concl", type=int, default=512)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--apc", type=int, default=1)
    ap.add_argument("--priority", type=int, default=1)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--inflight", type=int, default=512)
    ap.add_argument("--gpu_util", type=float, default=0.92)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--kv_fp8", type=int, default=0)
    ap.add_argument("--req_seed", type=int, default=1, help="per-request sampling seed (reproducible; may cost speed)")
    ap.add_argument("--think_close", type=int, default=0, help="DEER-Qwen3 rule: probe must emit </think> after the answer")
    ap.add_argument("--hb_s", type=float, default=60, help="heartbeat / vLLM stats interval (s)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    args.tag = args.tag or f"{args.model.split('/')[-1]}#{args.shard}"
    code = 0
    try:
        asyncio.run(main_async(args))
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)  # never hang on vLLM background threads, also on failure (dev run 2026-11-02 hung)


if __name__ == "__main__":
    main()
