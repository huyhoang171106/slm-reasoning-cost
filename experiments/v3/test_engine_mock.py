"""CPU test of engine_v3 control flow with a fake vLLM (real Qwen3 tokenizer, scripted model).
Checks: token-id resume, ATP stop + probe, DEER exit, convergence exit, loop breaker, budget forcing, nowait bias, EOS handling."""
import asyncio, gzip, json, math, os, sys, tempfile, types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
tok = AutoTokenizer.from_pretrained(MODEL)
SCRIPTS = {}  # question-key -> (thinking text, confidence of trial answers)


class SamplingParams:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Logprob:
    def __init__(self, lp):
        self.logprob = lp


class Out:
    pass


class FakeEngine:
    calls = []

    @classmethod
    def from_engine_args(cls, ea):
        return cls()

    stats_calls = 0

    async def do_log_stats(self):
        FakeEngine.stats_calls += 1

    async def generate(self, prompt, sp, rid, **kw):
        ids = prompt["prompt_token_ids"]
        text = tok.decode(ids)
        FakeEngine.calls.append((len(ids), sp.max_tokens, tuple(sorted(sp.stop_token_ids))[:3], getattr(sp, "logit_bias", None) is not None))
        key = next(k for k in SCRIPTS if k in text)
        think, conf = SCRIPTS[key]
        o = Out()
        c = Out()
        if text.endswith("\\boxed{"):  # probe
            closes = len(conf) > 2 and conf[2]  # scripted: model wants to end thinking right after the trial answer
            et = tok.convert_tokens_to_ids("</think>")
            ans_ids = tok.encode(conf[0] + "}\n", add_special_tokens=False) + ([et] if closes else []) + tok.encode("\nDone", add_special_tokens=False)
            ans_ids = ans_ids[: sp.max_tokens]
            c.finish_reason, c.stop_reason = "length", None
            if et in sp.stop_token_ids and et in ans_ids:  # vLLM stops at a stop token (token not in output; engine re-appends)
                ans_ids = ans_ids[: ans_ids.index(et)]
                c.finish_reason, c.stop_reason = "stop", et
            c.token_ids = ans_ids
            c.logprobs = [{t: Logprob(math.log(conf[1]))} for t in c.token_ids]
        elif "</think>" in text:  # conclusion
            c.token_ids = tok.encode("\n\nThe answer is \\boxed{" + conf[0] + "}.", add_special_tokens=False) + [tok.eos_token_id]
            c.logprobs, c.finish_reason, c.stop_reason = None, "stop", tok.eos_token_id
        else:  # thinking: continue the script from where the prompt ends
            full = tok.encode("<think>\n" + think + "</think>", add_special_tokens=False)
            prompt_part = tok.encode(tok.apply_chat_template([{"role": "user", "content": key}], add_generation_prompt=True,
                                                             tokenize=False, enable_thinking=True), add_special_tokens=False)
            gen_so_far = len(ids) - len(prompt_part)
            rest = full[gen_so_far:]
            out, fin, stop = [], "length", None
            for t in rest:
                if len(out) >= sp.max_tokens:
                    break
                if getattr(sp, "logit_bias", None) and t in sp.logit_bias:
                    continue  # suppressed token
                out.append(t)
                if t in sp.stop_token_ids:
                    fin, stop = "stop", t
                    break
            else:
                if not rest or len(out) < sp.max_tokens:
                    fin = "stop"
            c.token_ids, c.logprobs, c.finish_reason, c.stop_reason = out, None, fin, stop
        o.outputs = [c]
        yield o


def install_fake():
    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = SamplingParams
    sub = {"vllm.engine": None, "vllm.engine.arg_utils": dict(AsyncEngineArgs=lambda **kw: kw),
           "vllm.inputs": dict(TokensPrompt=lambda **kw: kw),
           "vllm.sampling_params": dict(RequestOutputKind=types.SimpleNamespace(FINAL_ONLY="final")),
           "vllm.v1": None, "vllm.v1.engine": None, "vllm.v1.engine.async_llm": dict(AsyncLLM=FakeEngine)}
    sys.modules["vllm"] = vllm
    for name, attrs in sub.items():
        m = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(m, k, v)
        sys.modules[name] = m


install_fake()
import engine_v3

loop_body = "Let me add 2 and 2 to get 4 and then add 2 and 2 to get 4 again. " * 60
SCRIPTS["Q_easy"] = ("First 16-3-4=9 and 9*2=18.\n\nWait, let me double check: 18.\n\nWait, still 18. " + "More checking. " * 300, ("18", 0.99))
SCRIPTS["Q_agree"] = ("Compute 7*6=42." + " Hmm let me verify carefully." * 20 + "\n\nWait, 42." + " ok" * 120 + "\n\nWait, 42 again." + " ok" * 120
                      + "\n\nWait, 42 again." + " ok" * 120 + "\n\nWait, 42." + " The end.", ("42", 0.80))
SCRIPTS["Q_loop"] = ("Start. " + loop_body, ("4", 0.30))
SCRIPTS["Q_short"] = ("Simple: 5.", ("5", 0.99))
SCRIPTS["Q_close"] = ("First 3+4=7.\n\nWait, 7.\n\nWait, still 7. " + "More checking. " * 300, ("7", 0.99, True))
tasks = [dict(id=k, dataset="GSM8K-dev", answer_type="numeric", question=k, gold=v[1][0]) for k, v in SCRIPTS.items()]
d = tempfile.mkdtemp()
tf = os.path.join(d, "t.jsonl")
open(tf, "w").write("\n".join(json.dumps(t) for t in tasks))
import grader_v3
grader_v3.build_prompt = lambda t: t["question"]
engine_v3.build_prompt = grader_v3.build_prompt
args = types.SimpleNamespace(model=MODEL, req_seed=1, hb_s=0.001, think_close=0, tasks=tf, out=os.path.join(d, "out"), methods="vanilla,nowait,deer,ours:B,samples",
                             shard=0, nshards=1, limit=0, budget=1500, concl=64, lam=0.95, k=2, eager=0, apc=1, priority=1,
                             max_num_seqs=8, inflight=8, gpu_util=0.9, tp=1, kv_fp8=0, tag="mock")
asyncio.run(engine_v3.main_async(args))
R = {}
for m in ["vanilla", "nowait", "deer", "ours_B", "samples"]:
    for l in gzip.open(os.path.join(args.out, m + ".jsonl.gz"), "rt"):
        r = json.loads(l)
        R.setdefault(m, {}).setdefault(r["id"], []).append(r)
show = lambda m, q: {k: R[m][q][0][k] for k in ["answer", "exit", "think_tokens", "n_probe", "segments"]}
for m in R:
    for q in SCRIPTS:
        print(m, q, show(m, q))
# assertions
assert R["vanilla"]["Q_short"][0]["exit"] == "think_end" and R["vanilla"]["Q_short"][0]["answer"] == "5"
assert R["vanilla"]["Q_easy"][0]["exit"] in ("think_end", "budget")
assert R["vanilla"]["Q_loop"][0]["exit"] == "budget" and R["vanilla"]["Q_loop"][0]["answer"] == "4"   # budget forcing -> conclusion
assert R["deer"]["Q_easy"][0]["exit"] == "probe_conf" and R["deer"]["Q_easy"][0]["n_probe"] == 1 and R["deer"]["Q_easy"][0]["answer"] == "18"
assert R["deer"]["Q_agree"][0]["exit"] != "probe_agree"          # conf 0.8 < 0.95: deer never exits on agreement
assert R["ours_B"]["Q_agree"][0]["exit"] == "probe_agree", R["ours_B"]["Q_agree"][0]["exit"]
assert R["ours_B"]["Q_loop"][0]["exit"] == "loop" and R["ours_B"]["Q_loop"][0]["think_tokens"] < R["vanilla"]["Q_loop"][0]["think_tokens"]
assert R["deer"]["Q_easy"][0]["think_tokens"] < R["vanilla"]["Q_easy"][0]["think_tokens"]
assert "Wait" not in R["nowait"]["Q_easy"][0]["text"] and "Hmm" not in R["nowait"]["Q_agree"][0]["text"]
assert len(R["samples"]["Q_easy"]) == 2
assert all(r["prompt_tokens"] > 0 for m in R for q in R[m] for r in R[m][q])
assert R["deer"]["Q_close"][0]["exit"] == "probe_conf"
# DEER-Qwen3 rule: exit only if the probe emits </think> after the trial answer
args2 = types.SimpleNamespace(**dict(vars(args), think_close=1, out=os.path.join(d, "out2"), methods="deer"))
asyncio.run(engine_v3.main_async(args2))
R2 = {json.loads(l)["id"]: json.loads(l) for l in gzip.open(os.path.join(args2.out, "deer.jsonl.gz"), "rt")}
print("think_close:", {q: (R2[q]["exit"], R2[q]["n_probe"]) for q in R2})
assert R2["Q_close"]["exit"] == "probe_conf" and R2["Q_close"]["answer"] == "7" and R2["Q_close"]["n_probe"] == 1
assert R2["Q_easy"]["exit"] != "probe_conf" and R2["Q_easy"]["n_probe"] >= 1   # conf 0.99 but never closes thinking
print("timings:", open(os.path.join(args.out, "timings.jsonl")).read()[:600])
assert FakeEngine.stats_calls > 0, "heartbeat never ran"
print("ALL ENGINE MOCK TESTS PASSED")
