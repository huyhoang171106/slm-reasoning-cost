"""Create fake worker outputs to test analyze.py end to end (no model). Not used for any reported number."""
import json, os, random
r = random.Random(0); T = [json.loads(l) for l in open("data/tasks_v2.jsonl")]
root = "/tmp/mock_v2/Fake-Model"
for s in range(2):
    d = f"{root}/shard{s}"; os.makedirs(d, exist_ok=True)
    items = [t for i, t in enumerate(T) if i % 2 == s]
    def ans(t, p):
        if t["answer_type"] == "mcq": return t["gold"] if r.random() < p else r.choice("ABCD")
        g = float(t["gold"]); return g if r.random() < p else g + r.randint(1, 5)
    def txt(t, p): return f"work...\nFinal Answer: {ans(t, p)}"
    W = lambda name, rows: open(f"{d}/{name}.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in rows))
    W("direct", [dict(id=t["id"], prompt_tokens=50, completion_tokens=[8], finish=["stop"], texts=[txt(t, .2)]) for t in items])
    W("cot", [dict(id=t["id"], prompt_tokens=60, completion_tokens=[250], finish=["stop"], texts=[txt(t, .6)]) for t in items])
    W("reflect", [dict(id=t["id"], prompt_tokens=300, completion_tokens=[200], finish=["stop"], texts=[txt(t, .6)]) for t in items])
    W("cot_samples", [dict(id=t["id"], prompt_tokens=60, completion_tokens=[250]*8, finish=["stop"]*8, texts=[txt(t, .55) for _ in range(8)]) for t in items])
    num = [t for t in items if t["answer_type"] == "numeric"]
    W("pot", [dict(id=t["id"], prompt_tokens=60, completion_tokens=[150], finish=["stop"], texts=["```python\n```"]) for t in num])
    W("pot_samples", [dict(id=t["id"], prompt_tokens=60, completion_tokens=[150]*4, finish=["stop"]*4, texts=[""]*4) for t in num])
    W("pot_exec", [dict(id=t["id"], answers=[ans(t, .65) if r.random() > .05 else None], status=["ok"]) for t in num])
    W("pot_samples_exec", [dict(id=t["id"], answers=[ans(t, .6) for _ in range(4)], status=["ok"]*4) for t in num])
print("mock written")
