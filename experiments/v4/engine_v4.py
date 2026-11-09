"""v4 runner: Multi-turn Code-Interpreter Reasoning Agent on vLLM AsyncLLM.

Compares identical multi-turn ReAct / Tool-Integrated Reasoning loops (up to max_turns=4)
differing ONLY in the per-turn thinking controller:
  - agent_vanilla     standard thinking per turn (budget forcing at min(turn_budget, remaining_total))
  - agent_nowait      logit bias -100 on reflection tokens (Wait/Hmm/Alternatively) during thinking
  - agent_ours:<cfg>  v3 early-exit controller (DEER probe + min_gap + n-gram loop breaker + convergence)
                      during each turn's thinking phase

Each problem is an asyncio coroutine; Python tool calls execute asynchronously via asyncio.to_thread
so vLLM continuous batching stays saturated while individual items execute code.
"""
import argparse
import asyncio
import gzip
import json
import math
import os
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.abspath(os.path.join(HERE, "..", "v3"))
for p in (HERE, V3_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from grader_v3 import probe_answer, final_answer_text, answer_key, boxed_all
from tool_python import extract_first_code_block, run_python_tool, format_observation

OURS_CFGS = {
    "A": dict(lam=0.95, lam_low=1.01, agree=0, min_gap=96, loop=True),
    "B": dict(lam=0.95, lam_low=0.50, agree=3, min_gap=96, loop=True),
    "C": dict(lam=0.95, lam_low=0.50, agree=2, min_gap=96, loop=True),
    "D": dict(lam=0.90, lam_low=0.50, agree=3, min_gap=96, loop=True),
}
REFLECT_WORDS = {"wait", "hmm", "alternatively"}

AGENT_SYSTEM_PROMPT = (
    "You are a mathematical reasoning agent equipped with a Python interpreter "
    "(standard library such as math, fractions, itertools, and sympy are available).\n"
    "Protocol:\n"
    "1. Think carefully step by step.\n"
    "2. Whenever Python can compute, solve equations, or verify an intermediate step more reliably, "
    "output a single ```python ... ``` code block that prints the result using print(). "
    "Stop after the code block and wait for the Observation.\n"
    "3. When you have the final answer, do NOT output a code block; instead put your final answer inside \\boxed{}."
)


def build_agent_messages(t):
    user_q = (
        t["question"].strip()
        + "\nSolve this problem. You may use a ```python code block (with print()) to compute or verify steps, "
        + "and put your final answer within \\boxed{}."
    )
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_q},
    ]


def loop_detect(ids, window=512, n=16, thresh=0.4):
    if len(ids) < window:
        return False
    w = ids[-window:]
    grams = {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return len(grams) / (len(w) - n + 1) < thresh


def render_prompt_ids(tok, messages, enable_thinking=True):
    try:
        s = tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        s = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    return tok.encode(s, add_special_tokens=False)


async def main_async(args):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    try:
        from vllm.v1.engine.async_llm import AsyncLLM
    except ImportError:
        from vllm import AsyncLLMEngine as AsyncLLM

    ea = dict(
        model=args.model,
        dtype="float16",
        max_model_len=args.total_budget + 4096,
        gpu_memory_utilization=args.gpu_util,
        enforce_eager=bool(args.eager),
        enable_prefix_caching=bool(args.apc),
        max_num_seqs=args.max_num_seqs,
        seed=0,
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        disable_log_stats=False,
    )
    if args.priority:
        ea["scheduling_policy"] = "priority"
    t_load = time.time()
    try:
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**ea))
    except Exception as e:
        if not ea["enable_prefix_caching"]:
            raise
        print(f"[{args.tag}] engine init failed with APC ({type(e).__name__}: {str(e)[:200]}) -> retry apc=0", flush=True)
        ea["enable_prefix_caching"] = False
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**ea))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print(f"[{args.tag}] engine ready in {time.time() - t_load:.0f}s  args={ea}", flush=True)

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
        kw = dict(
            max_tokens=max_tokens,
            stop_token_ids=list(stop_ids),
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
            skip_special_tokens=False,
        )
        kw |= dict(temperature=0.0) if greedy else (dict(samp, seed=seed) if args.req_seed else dict(samp))
        if logprobs is not None:
            kw["logprobs"] = logprobs
        if bias:
            kw["logit_bias"] = bias
        return SamplingParams(**kw)

    stats = dict(requests=0, inflight=0, req_done=0, tok_done=0, items_done=0, items_total=0, method="-", t0=time.time())

    async def heartbeat():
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
            print(
                f"[HB {args.tag}] method={stats['method']} items={d}/{n} inflight_req={stats['inflight']} "
                f"req_done={stats['req_done']} tok_done={stats['tok_done']} el={el/60:.1f}m "
                f"tok/s(done)={stats['tok_done']/max(el,1):.0f} eta={eta:.0f}m"
                + (f" WARN_no_request_finished_for={idle:.0f}m" if idle >= 10 else ""),
                flush=True,
            )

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

    async def run_thinking_phase(t, prompt_ids, method, cfg, budget_turn, seed_base):
        use_probe = cfg is not None
        bias = {i: -100.0 for i in reflect_ids} if method == "agent_nowait" else None
        think, seg, n_probe, probe_tok, hist, last_probe_at = [], 0, 0, 0, [], -10**9
        exit_reason, probe_ans = None, None
        stop = {end_think} | eos_ids | (atp_ids if use_probe else set())
        chunk = 1024 if cfg and cfg["loop"] else budget_turn
        while True:
            room = budget_turn - len(think)
            if room <= 0:
                exit_reason = "budget"
                break
            ids, fin, _ = await gen(prompt_ids + think, sp(min(room, chunk), seed_base + seg, stop, bias=bias), 1 if seg == 0 else 0)
            seg += 1
            think += ids
            last = think[-1] if think else None
            if last == end_think:
                exit_reason = "think_end"
                break
            at_atp = fin == "stop" and use_probe and last in atp_ids
            if fin == "stop" and not at_atp:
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
                a, conf, nt = await probe(prompt_ids + think[:-1])
                n_probe += 1
                probe_tok += nt
                hist.append(answer_key(t, a) if a is not None else None)
                if a is not None and conf > cfg["lam"]:
                    exit_reason, probe_ans = "probe_conf", a
                elif (
                    cfg["agree"]
                    and a is not None
                    and conf >= cfg["lam_low"]
                    and len(hist) >= cfg["agree"]
                    and len(set(hist[-cfg["agree"]:])) == 1
                ):
                    exit_reason, probe_ans = "probe_agree", a
                if exit_reason:
                    think = think[:-1]
                    break
        return think, exit_reason, probe_ans, n_probe, probe_tok, seg, hist

    async def solve_agent(t, method, seed):
        cfg = None
        if method.startswith("agent_ours:"):
            cfg = OURS_CFGS[method.split(":")[1]]
        elif method == "agent_ours":
            cfg = OURS_CFGS["D" if "qwen3" in args.model.lower() else "A"]

        messages = build_agent_messages(t)
        t0 = time.time()
        total_think, total_action, total_probe, total_probes, total_segs = 0, 0, 0, 0, 0
        tool_calls, tool_ok, tool_errors = 0, 0, 0
        tool_time_s = 0.0
        turn_logs = []
        last_probe_ans = None
        final_ans = None
        final_reason = "completed"

        for turn in range(1, args.max_turns + 1):
            rem_total = args.total_budget - total_think
            if rem_total <= 32:
                # Exhausted total thinking budget: force one concise final answer without thinking
                prompt_ids = render_prompt_ids(tok, messages, enable_thinking=True)
                forced_prefix = nl + [end_think] + nlnl
                act_ids, _, _ = await gen(prompt_ids + forced_prefix, sp(args.action_tokens, seed + turn * 100 + 99, eos_ids), 0)
                total_action += len(act_ids)
                act_text = tok.decode(act_ids, skip_special_tokens=True)
                turn_logs.append(dict(turn=turn, exit="total_budget_forced", think_tok=0, action_tok=len(act_ids), probes=0, tool_called=False, text=act_text))
                final_ans = final_answer_text(t, act_text)
                final_reason = "total_budget"
                break

            turn_budget = min(args.turn_budget, rem_total)
            prompt_ids = render_prompt_ids(tok, messages, enable_thinking=True)
            think_ids, ex, p_ans, n_p, p_tok, segs, hist = await run_thinking_phase(
                t, prompt_ids, method, cfg, turn_budget, seed + turn * 100
            )
            if p_ans is not None:
                last_probe_ans = p_ans
            total_think += len(think_ids)
            total_probes += n_p
            total_probe += p_tok
            total_segs += segs

            act_ids = []
            if ex != "eos":
                tail = [] if ex == "think_end" else nl + [end_think] + nlnl
                think_ids += tail
                act_ids, _, _ = await gen(prompt_ids + think_ids, sp(args.action_tokens, seed + turn * 100 + 77, eos_ids), 0)
                total_action += len(act_ids)

            think_text = tok.decode(think_ids, skip_special_tokens=False)
            act_text = tok.decode(act_ids, skip_special_tokens=True) if act_ids else tok.decode(think_ids, skip_special_tokens=True)

            code, code_end = extract_first_code_block(act_text)
            has_boxed_in_act = bool(boxed_all(act_text))

            # Execute Python tool if code block emitted (even if model also hallucinated text after it, we truncate at code_end)
            if code is not None and not (turn == args.max_turns and has_boxed_in_act):
                clean_act = act_text[:code_end].strip()
                res = await asyncio.to_thread(run_python_tool, code, args.tool_timeout, 512)
                tool_calls += 1
                tool_time_s += res["elapsed_s"]
                if res["ok"]:
                    tool_ok += 1
                else:
                    tool_errors += 1
                obs_msg = format_observation(res, is_last_turn=(turn == args.max_turns))
                turn_logs.append(
                    dict(
                        turn=turn,
                        exit=ex,
                        think_tok=len(think_ids),
                        action_tok=len(act_ids),
                        probes=n_p,
                        probe_tok=p_tok,
                        tool_called=True,
                        tool_ok=res["ok"],
                        tool_error=res["error"],
                        tool_stdout=res["stdout"][:240],
                        code=code[:600],
                        action_text=clean_act[:600],
                    )
                )
                messages.append({"role": "assistant", "content": clean_act})
                messages.append({"role": "user", "content": obs_msg})

                # If this was the last allowed turn, allow one final synthesis call (no more tool calls)
                if turn == args.max_turns:
                    fin_prompt = render_prompt_ids(tok, messages, enable_thinking=True)
                    forced_prefix = nl + [end_think] + nlnl
                    fin_ids, _, _ = await gen(fin_prompt + forced_prefix, sp(args.action_tokens, seed + 999, eos_ids), 0)
                    total_action += len(fin_ids)
                    fin_text = tok.decode(fin_ids, skip_special_tokens=True)
                    turn_logs.append(
                        dict(turn=turn + 1, exit="final_synthesis", think_tok=0, action_tok=len(fin_ids), probes=0, tool_called=False, action_text=fin_text[:600])
                    )
                    final_ans = final_answer_text(t, fin_text)
                    final_reason = "max_turns_synthesis"
                    break
                continue

            # Otherwise, no tool call -> final answer turn
            turn_logs.append(
                dict(
                    turn=turn,
                    exit=ex,
                    think_tok=len(think_ids),
                    action_tok=len(act_ids),
                    probes=n_p,
                    probe_tok=p_tok,
                    tool_called=False,
                    action_text=act_text[:600],
                )
            )
            final_ans = final_answer_text(t, act_text)
            if final_ans is None:
                final_ans = final_answer_text(t, think_text)
            final_reason = ex
            break

        if final_ans is None and last_probe_ans is not None:
            final_ans = last_probe_ans

        return dict(
            id=t["id"],
            dataset=t["dataset"],
            stratum=t.get("stratum"),
            level=t.get("level"),
            method=method,
            seed=seed,
            answer=final_ans,
            exit=final_reason,
            turns=len(turn_logs),
            tool_calls=tool_calls,
            tool_ok=tool_ok,
            tool_errors=tool_errors,
            tool_time_s=round(tool_time_s, 3),
            think_tokens=total_think,
            action_tokens=total_action,
            gen_tokens=total_think + total_action,
            probe_tokens=total_probe,
            n_probe=total_probes,
            segments=total_segs,
            latency_s=round(time.time() - t0, 3),
            turn_logs=turn_logs,
        )

    hb = asyncio.create_task(heartbeat())
    tasks = [json.loads(l) for l in open(args.tasks, "r", encoding="utf-8")]
    tasks = [t for i, t in enumerate(tasks) if i % args.nshards == args.shard]
    if args.limit:
        tasks = tasks[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    sem = asyncio.Semaphore(args.inflight)

    async def guarded(t, m, seed):
        async with sem:
            try:
                r = await solve_agent(t, m, seed)
                stats["items_done"] += 1
                return r
            except Exception as e:
                import traceback
                traceback.print_exc()
                stats["items_done"] += 1
                return dict(
                    id=t["id"],
                    dataset=t["dataset"],
                    stratum=t.get("stratum"),
                    level=t.get("level"),
                    method=m,
                    seed=seed,
                    answer=None,
                    exit="error:" + type(e).__name__,
                    turns=0,
                    tool_calls=0,
                    tool_ok=0,
                    tool_errors=0,
                    tool_time_s=0.0,
                    think_tokens=0,
                    action_tokens=0,
                    gen_tokens=0,
                    probe_tokens=0,
                    n_probe=0,
                    segments=0,
                    latency_s=0.0,
                    turn_logs=[{"error": repr(e)}],
                )

    for method in args.methods.split(","):
        fname = f"{method.replace(':', '_')}.jsonl.gz"
        path = os.path.join(args.out, fname)
        if os.path.exists(path):
            print(f"[{args.tag}] skip {method}", flush=True)
            continue
        jobs = [(t, method, 2026) for t in tasks]
        stats.update(requests=0, req_done=0, tok_done=0, items_done=0, items_total=len(jobs), method=method, t0=time.time())
        print(f"[{args.tag}] START {method}: {len(jobs)} items", flush=True)
        t0 = time.time()
        res = await asyncio.gather(*[guarded(t, m, s) for t, m, s in jobs])
        wall = time.time() - t0
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        gen_tok = sum(r["gen_tokens"] + r["probe_tokens"] for r in res)
        exits = {}
        for r in res:
            exits[r["exit"]] = exits.get(r["exit"], 0) + 1
        rec = dict(
            method=method,
            n=len(res),
            wall_s=wall,
            gen_tokens=gen_tok,
            tok_s=gen_tok / max(wall, 1e-6),
            requests=stats["requests"],
            exits=exits,
            mean_gen=sum(r["gen_tokens"] for r in res) / max(len(res), 1),
            mean_turns=sum(r["turns"] for r in res) / max(len(res), 1),
            mean_tool_calls=sum(r["tool_calls"] for r in res) / max(len(res), 1),
            engine=ea,
        )
        with open(os.path.join(args.out, "timings.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[{args.tag}] {method}: n={len(res)} wall={wall:.0f}s tok/s={gen_tok/max(wall,1):.0f} "
            f"mean_gen={rec['mean_gen']:.0f} turns={rec['mean_turns']:.2f} tools={rec['mean_tool_calls']:.2f} "
            f"requests={stats['requests']} exits={exits}",
            flush=True,
        )

    hb.cancel()
    with open(os.path.join(args.out, "DONE"), "w", encoding="utf-8") as f:
        f.write("ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="agent_vanilla,agent_nowait,agent_ours:D")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_turns", type=int, default=4)
    ap.add_argument("--turn_budget", type=int, default=3072)
    ap.add_argument("--total_budget", type=int, default=8192)
    ap.add_argument("--action_tokens", type=int, default=512)
    ap.add_argument("--tool_timeout", type=float, default=5.0)
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--apc", type=int, default=1)
    ap.add_argument("--priority", type=int, default=1)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--inflight", type=int, default=256)
    ap.add_argument("--gpu_util", type=float, default=0.92)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--req_seed", type=int, default=1)
    ap.add_argument("--think_close", type=int, default=0)
    ap.add_argument("--hb_s", type=float, default=60.0)
    args = ap.parse_args()
    args.tag = f"{args.model.split('/')[-1]}#{args.shard}"
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
