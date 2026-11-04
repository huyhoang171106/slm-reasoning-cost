"""Pre-registered small test set (docs/preregistration_v3.md): MATH-500 (all) + GSM8K-test 300
(random.Random(2026).sample over sorted ids). Chunks for kernel packing: MATH-A / MATH-B (sorted ids, alternating), GSM8K300."""
import json, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
T = [json.loads(l) for l in open(os.path.join(HERE, "data", "test_v3.jsonl"))]
math = sorted((t for t in T if t["dataset"] == "MATH-500"), key=lambda t: t["id"])
gsm = sorted((t for t in T if t["dataset"] == "GSM8K"), key=lambda t: t["id"])
assert len(math) == 500 and len(gsm) == 1319
gsm300 = sorted(random.Random(2026).sample(gsm, 300), key=lambda t: t["id"])
chunks = {"MATH-A": math[0::2], "MATH-B": math[1::2], "GSM8K300": gsm300}
for name, ts in chunks.items():
    with open(os.path.join(HERE, "data", f"test_{name}.jsonl"), "w") as f:
        for t in ts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
with open(os.path.join(HERE, "data", "test_small_v3.jsonl"), "w") as f:
    for t in math + gsm300:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
print({k: len(v) for k, v in chunks.items()}, "total", len(math) + len(gsm300))
