"""Build v3 task files.
test: GSM8K test (1319, from v2 file), MATH-500 (500), ARC-Challenge test subset (500, seed 2026, from v2 file)
dev : GSM8K train 150 + MATH train 150 (EleutherAI/hendrycks_math), disjoint from test; used only to pick hyperparameters.
"""
import json, os, random, re, urllib.request, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.join(HERE, "..", "v2", "data", "tasks_v2.jsonl")
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
rng = random.Random(2026)


def get(url):
    for _ in range(5):
        try:
            return json.loads(urllib.request.urlopen(url, timeout=60).read())
        except Exception as e:
            err = e
    raise err


def rows(dataset, config, split, offset, length=100):
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=length))
    return [r["row"] for r in get("https://datasets-server.huggingface.co/rows?" + q)["rows"]]


def last_boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j = s.find("{", i)
    depth, k = 0, j
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[j + 1:k]
        k += 1
    return None


v2 = [json.loads(l) for l in open(V2)]
test = []
for t in v2:
    if t["dataset"] == "GSM8K":
        test.append(dict(id=t["id"], dataset="GSM8K", answer_type="numeric", question=t["question"], gold=t["gold"]))
arc = [t for t in v2 if t["dataset"] == "ARC-Challenge"]
for t in rng.sample(arc, 500):
    test.append(dict(id=t["id"], dataset="ARC-Challenge", answer_type="mcq", question=t["question"], gold=t["gold"],
                     n_choices=t.get("n_choices", 5)))
m500 = [json.loads(l) for l in open(os.path.join(os.environ.get("V3_RAW", "/tmp/v3raw"), "math500.jsonl"))]
for r in m500:
    test.append(dict(id="math500_" + r["unique_id"].replace("/", "_").replace(".json", ""), dataset="MATH-500",
                     answer_type="math", question=r["problem"], gold=r["answer"], level=r["level"], subject=r["subject"]))

# ---- dev (raw parquet files downloaded to RAW, see README of v3; datasets-server rate-limits)
import pyarrow.parquet as pq
RAW = os.environ.get("V3_RAW", "/tmp/v3raw")
dev = []
g = pq.read_table(os.path.join(RAW, "gsm8k_train.parquet")).to_pylist()
for off in sorted(rng.sample(range(len(g)), 150)):
    r = g[off]
    gold = r["answer"].split("####")[-1].strip().replace(",", "")
    dev.append(dict(id=f"gsm8k_train_{off:05d}", dataset="GSM8K-dev", answer_type="numeric", question=r["question"], gold=gold))
subjects = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
m500_problems = {r["problem"].strip() for r in m500}
pool = []
for s in subjects:
    pool += [(s, i, r) for i, r in enumerate(pq.read_table(os.path.join(RAW, f"math_{s}.parquet")).to_pylist())]
picked = 0
for s, i, r in rng.sample(pool, 400):
    if picked == 150:
        break
    gold = last_boxed(r["solution"])
    if not gold or r["problem"].strip() in m500_problems:
        continue
    dev.append(dict(id=f"math_train_{s}_{i:05d}", dataset="MATH-dev", answer_type="math", question=r["problem"], gold=gold,
                    level=r["level"], subject=s))
    picked += 1

for name, data in [("test", test), ("dev", dev)]:
    with open(os.path.join(OUT, f"{name}_v3.jsonl"), "w") as f:
        for t in data:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    from collections import Counter
    print(name, len(data), Counter(t["dataset"] for t in data))
