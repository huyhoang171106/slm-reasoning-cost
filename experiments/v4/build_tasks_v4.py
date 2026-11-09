"""Build pre-registered v4 multi-turn Code-Interpreter Reasoning Agent task sets.

Draws a deterministic stratified sample (seed=2026) from experiments/v3/data/test_small_v3.jsonl
so every v4 item has an exact paired v3 single-turn counterpart:
  - 50 MATH-500 Level 3
  - 50 MATH-500 Level 4
  - 50 MATH-500 Level 5
  - 50 GSM8K-300
Total: 200 items -> experiments/v4/data/agent_test_v4.jsonl
Also writes a 12-item stratified smoke test (3 per stratum) -> experiments/v4/data/agent_smoke_v4.jsonl
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
V3_TEST = os.path.abspath(os.path.join(HERE, "..", "v3", "data", "test_small_v3.jsonl"))
OUT_DIR = os.path.join(HERE, "data")


def build():
    tasks = [json.loads(line) for line in open(V3_TEST, "r", encoding="utf-8")]
    rng = random.Random(2026)

    strata = {
        "MATH-L3": sorted([t for t in tasks if t["dataset"] == "MATH-500" and t.get("level") == 3], key=lambda x: x["id"]),
        "MATH-L4": sorted([t for t in tasks if t["dataset"] == "MATH-500" and t.get("level") == 4], key=lambda x: x["id"]),
        "MATH-L5": sorted([t for t in tasks if t["dataset"] == "MATH-500" and t.get("level") == 5], key=lambda x: x["id"]),
        "GSM8K": sorted([t for t in tasks if t["dataset"] != "MATH-500"], key=lambda x: x["id"]),
    }

    test_items = []
    smoke_items = []
    for name, pool in strata.items():
        assert len(pool) >= 50, f"Stratum {name} has only {len(pool)} items"
        chosen = rng.sample(pool, 50)
        chosen.sort(key=lambda x: x["id"])
        for t in chosen:
            t = dict(t)
            t["stratum"] = name
            test_items.append(t)
        smoke_items.extend(chosen[:3])

    # Group items so shard 0 and shard 1 (i % 2) each receive exactly 25 items per stratum (smoke: balanced)
    test_interleaved = []
    for k in range(0, 50, 2):
        for s_idx in range(4):
            test_interleaved.append(test_items[s_idx * 50 + k])
            test_interleaved.append(test_items[s_idx * 50 + k + 1])

    smoke_interleaved = []
    for s_idx in range(4):
        for k in range(3):
            smoke_interleaved.append(smoke_items[s_idx * 3 + k])

    os.makedirs(OUT_DIR, exist_ok=True)
    test_path = os.path.join(OUT_DIR, "agent_test_v4.jsonl")
    smoke_path = os.path.join(OUT_DIR, "agent_smoke_v4.jsonl")
    with open(test_path, "w", encoding="utf-8") as f:
        for t in test_interleaved:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(smoke_path, "w", encoding="utf-8") as f:
        for t in smoke_interleaved:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    print(f"Wrote {len(test_interleaved)} items to {test_path}")
    print(f"Wrote {len(smoke_interleaved)} items to {smoke_path}")
    for s in strata:
        n_s0 = sum(1 for i, t in enumerate(test_interleaved) if i % 2 == 0 and t["stratum"] == s)
        n_s1 = sum(1 for i, t in enumerate(test_interleaved) if i % 2 == 1 and t["stratum"] == s)
        print(f"  {s}: total={n_s0 + n_s1} (shard0={n_s0}, shard1={n_s1})")


if __name__ == "__main__":
    build()
