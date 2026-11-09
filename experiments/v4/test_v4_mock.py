"""CPU unit & mock tests for v4 Multi-turn Code-Interpreter Reasoning Agent.

Tests:
1. tool_python.py: normal math execution, syntax error, runtime error, timeout enforcement,
   security AST block (import os / open()), stdout truncation, code extraction.
2. engine_v4.py with a scripted multi-turn FakeEngine (real Qwen3 tokenizer):
   - Q_direct: finishes in 1 turn without tool calls
   - Q_tool_ok: calls Python in turn 1 -> reads Observation -> emits \\boxed{answer} in turn 2
   - Q_tool_repair: writes buggy Python (ZeroDivisionError) in turn 1 -> reads error Observation ->
     repairs code in turn 2 -> emits correct final \\boxed{answer} in turn 3
   - Q_early_exit: triggers DEER/ours probe exit during thinking in turn 1 -> fewer thinking tokens
     than agent_vanilla while still completing the agent loop accurately
   - Q_loop: hits n-gram repetition loop -> loop breaker stops thinking early
   - Q_max_turns: keeps emitting Python code every turn -> triggers final synthesis after max_turns
"""
import asyncio
import gzip
import json
import math
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.abspath(os.path.join(HERE, "..", "v3"))
for p in (HERE, V3_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from tool_python import extract_first_code_block, run_python_tool, format_observation


def test_tool_python():
    # 1. Normal execution
    r = run_python_tool("import math\nprint(math.factorial(6))")
    assert r["ok"] and r["stdout"] == "720", r

    # 2. Runtime error
    r = run_python_tool("x = 1 / 0\nprint(x)")
    assert not r["ok"] and "ZeroDivisionError" in r["error"], r

    # 3. Syntax error
    r = run_python_tool("def bad(:\n pass")
    assert not r["ok"] and "SyntaxError" in r["error"], r

    # 4. Security AST block
    r = run_python_tool("import os\nprint(os.listdir('.'))")
    assert not r["ok"] and "SecurityError" in r["error"], r
    r = run_python_tool("open('secret.txt').read()")
    assert not r["ok"] and "SecurityError" in r["error"], r

    # 5. Timeout
    r = run_python_tool("while True: pass", timeout=0.6)
    assert not r["ok"] and "TimeoutError" in r["error"], r

    # 6. Output truncation
    r = run_python_tool("print('A' * 1000)", max_chars=80)
    assert r["ok"] and len(r["stdout"]) <= 96 and "[truncated]" in r["stdout"], r

    # 7. Code extraction
    code, end = extract_first_code_block("Let's compute:\n```python\nprint(2+2)\n```\nFake output: 5")
    assert code == "print(2+2)" and "Fake output" not in "Let's compute:\n```python\nprint(2+2)\n```"[:end]
    print("TOOL_PYTHON TESTS PASSED")


def test_engine_v4_mock():
    from transformers import AutoTokenizer

    MODEL = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(MODEL)

    class SamplingParams:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class Logprob:
        def __init__(self, lp):
            self.logprob = lp

    class Out:
        pass

    SCRIPTS = {
        "Q_direct": {
            "turns": [
                ("Simple arithmetic 3 + 4 = 7.", "The answer is \\boxed{7}."),
            ],
            "probe": ("7", 0.99, True),
            "gold": "7",
        },
        "Q_tool_ok": {
            "turns": [
                ("Let me use Python to compute 12 * 13.", "```python\nprint(12 * 13)\n```"),
                ("Python returned 156.", "Therefore the answer is \\boxed{156}."),
            ],
            "probe": ("156", 0.70, False),
            "gold": "156",
        },
        "Q_tool_repair": {
            "turns": [
                ("Try computing with Python.", "```python\nprint(10 / 0)\n```"),
                ("Oops ZeroDivisionError, fix denominator to 2.", "```python\nprint(10 // 2)\n```"),
                ("Now Python printed 5.", "Final answer: \\boxed{5}."),
            ],
            "probe": ("5", 0.60, False),
            "gold": "5",
        },
        "Q_early_exit": {
            "turns": [
                (
                    "First 9 * 9 = 81.\n\nWait, let me double check 81.\n\nWait, still 81. " + "More verbose checking. " * 180,
                    "The final answer is \\boxed{81}.",
                ),
            ],
            "probe": ("81", 0.99, True),
            "gold": "81",
        },
        "Q_loop": {
            "turns": [
                (
                    "Start. " + "Let me repeat 2 plus 2 equals 4 over and over again forever. " * 70,
                    "So the answer is \\boxed{4}.",
                ),
            ],
            "probe": ("4", 0.30, False),
            "gold": "4",
        },
        "Q_max_turns": {
            "turns": [
                ("Step 1.", "```python\nprint(1 + 1)\n```"),
                ("Step 2.", "```python\nprint(2 + 2)\n```"),
                ("Step 3.", "```python\nprint(4 + 4)\n```"),
                ("Step 4.", "```python\nprint(8 + 8)\n```"),
            ],
            "final_synth": "Based on the last Python output, the answer is \\boxed{16}.",
            "probe": ("16", 0.40, False),
            "gold": "16",
        },
    }

    class FakeEngine:
        stats_calls = 0

        @classmethod
        def from_engine_args(cls, ea):
            return cls()

        async def do_log_stats(self):
            FakeEngine.stats_calls += 1

        async def generate(self, prompt, sp, rid, **kw):
            ids = prompt["prompt_token_ids"]
            text = tok.decode(ids)
            key = next(k for k in SCRIPTS if k in text)
            sc = SCRIPTS[key]
            # Count how many Observations have appeared so far to know current turn index (0-based)
            turn_idx = text.count("Observation (Python")
            o, c = Out(), Out()
            et = tok.convert_tokens_to_ids("</think>")

            if text.endswith("\\boxed{"):  # probe request
                ans, prob, closes = sc["probe"]
                ans_ids = tok.encode(ans + "}\n", add_special_tokens=False) + ([et] if closes else []) + tok.encode("\nDone", add_special_tokens=False)
                ans_ids = ans_ids[: sp.max_tokens]
                c.finish_reason, c.stop_reason = "length", None
                if et in sp.stop_token_ids and et in ans_ids:
                    ans_ids = ans_ids[: ans_ids.index(et)]
                    c.finish_reason, c.stop_reason = "stop", et
                c.token_ids = ans_ids
                c.logprobs = [{t: Logprob(math.log(prob))} for t in c.token_ids]
            elif text.rfind("</think>") > text.rfind("<|im_start|>assistant"):  # action/response after </think>
                if turn_idx >= len(sc["turns"]):
                    reply = sc.get("final_synth", "\\boxed{" + sc["gold"] + "}")
                else:
                    reply = sc["turns"][turn_idx][1]
                c.token_ids = tok.encode(reply, add_special_tokens=False)[: sp.max_tokens] + [tok.eos_token_id]
                c.logprobs, c.finish_reason, c.stop_reason = None, "stop", tok.eos_token_id
            else:  # thinking phase inside current turn
                think_body = sc["turns"][min(turn_idx, len(sc["turns"]) - 1)][0]
                full = tok.encode(think_body + "</think>", add_special_tokens=False)
                # Find how many thinking tokens were already generated after the last assistant header
                tail_start = text.rfind("<think>")
                already_text = text[tail_start + len("<think>"):].lstrip("\n") if tail_start != -1 else ""
                gen_so_far = len(tok.encode(already_text, add_special_tokens=False)) if already_text else 0
                rest = full[gen_so_far:]
                out, fin, stop = [], "length", None
                for tid in rest:
                    if len(out) >= sp.max_tokens:
                        break
                    if getattr(sp, "logit_bias", None) and tid in sp.logit_bias:
                        continue
                    out.append(tid)
                    if tid in sp.stop_token_ids:
                        fin, stop = "stop", tid
                        break
                else:
                    if not rest or len(out) < sp.max_tokens:
                        fin = "stop"
                c.token_ids, c.logprobs, c.finish_reason, c.stop_reason = out, None, fin, stop
            o.outputs = [c]
            yield o

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = SamplingParams
    sub = {
        "vllm.engine": None,
        "vllm.engine.arg_utils": dict(AsyncEngineArgs=lambda **kw: kw),
        "vllm.inputs": dict(TokensPrompt=lambda **kw: kw),
        "vllm.sampling_params": dict(RequestOutputKind=types.SimpleNamespace(FINAL_ONLY="final")),
        "vllm.v1": None,
        "vllm.v1.engine": None,
        "vllm.v1.engine.async_llm": dict(AsyncLLM=FakeEngine),
    }
    sys.modules["vllm"] = vllm
    for name, attrs in sub.items():
        m = types.ModuleType(name)
        for k, v in (attrs or {}).items():
            setattr(m, k, v)
        sys.modules[name] = m

    import engine_v4

    tasks = [
        dict(id=k, dataset="MATH-500", stratum="MATH-L4", level=4, answer_type="numeric", question=k, gold=v["gold"])
        for k, v in SCRIPTS.items()
    ]
    d = tempfile.mkdtemp()
    tf = os.path.join(d, "tasks.jsonl")
    with open(tf, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")

    out_dir = os.path.join(d, "out")
    args = types.SimpleNamespace(
        model=MODEL,
        tasks=tf,
        out=out_dir,
        methods="agent_vanilla,agent_nowait,agent_ours:D",
        shard=0,
        nshards=1,
        limit=0,
        max_turns=4,
        turn_budget=1500,
        total_budget=4000,
        action_tokens=128,
        tool_timeout=5.0,
        eager=0,
        apc=1,
        priority=1,
        max_num_seqs=8,
        inflight=8,
        gpu_util=0.9,
        tp=1,
        req_seed=1,
        think_close=1,
        hb_s=0.005,
        tag="mock_v4",
    )
    asyncio.run(engine_v4.main_async(args))

    R = {}
    for m in ["agent_vanilla", "agent_nowait", "agent_ours_D"]:
        R[m] = {}
        with gzip.open(os.path.join(out_dir, f"{m}.jsonl.gz"), "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                R[m][r["id"]] = r

    # Verify all behavioral assertions
    assert R["agent_vanilla"]["Q_direct"]["answer"] == "7" and R["agent_vanilla"]["Q_direct"]["tool_calls"] == 0
    assert R["agent_vanilla"]["Q_tool_ok"]["answer"] == "156" and R["agent_vanilla"]["Q_tool_ok"]["tool_calls"] == 1 and R["agent_vanilla"]["Q_tool_ok"]["tool_ok"] == 1
    assert (
        R["agent_vanilla"]["Q_tool_repair"]["answer"] == "5"
        and R["agent_vanilla"]["Q_tool_repair"]["tool_calls"] == 2
        and R["agent_vanilla"]["Q_tool_repair"]["tool_errors"] == 1
        and R["agent_vanilla"]["Q_tool_repair"]["tool_ok"] == 1
    )
    assert R["agent_ours_D"]["Q_early_exit"]["answer"] == "81"
    assert R["agent_ours_D"]["Q_early_exit"]["think_tokens"] < R["agent_vanilla"]["Q_early_exit"]["think_tokens"]
    assert R["agent_ours_D"]["Q_early_exit"]["turn_logs"][0]["exit"] == "probe_conf"
    assert R["agent_ours_D"]["Q_loop"]["turn_logs"][0]["exit"] == "loop"
    assert R["agent_ours_D"]["Q_loop"]["think_tokens"] < R["agent_vanilla"]["Q_loop"]["think_tokens"]
    assert R["agent_vanilla"]["Q_max_turns"]["tool_calls"] == 4 and R["agent_vanilla"]["Q_max_turns"]["answer"] == "16"
    assert R["agent_vanilla"]["Q_max_turns"]["exit"] == "max_turns_synthesis"
    assert FakeEngine.stats_calls > 0
    print("ALL V4 ENGINE MOCK TESTS PASSED")


if __name__ == "__main__":
    test_tool_python()
    test_engine_v4_mock()
