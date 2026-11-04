"""Build the corrected v2 evaluation set from OFFICIAL sources only.
GSM8K test (1319, openai/grade-school-math), SVAMP (1000, arkilpatel/SVAMP),
ARC-Challenge test (1172, allenai/ai2_arc). Stratified 30/70 dev/test split, seed 2026.
Policies/thresholds may only be tuned on split=='dev'; headline numbers are reported on split=='test'."""
import json, random, sys, hashlib
import pandas as pd
ROOT = "../../data"
tasks = []
for l in open(f"{ROOT}/gsm8k_official_test.jsonl"):
    x = json.loads(l)
    tasks.append(dict(id=x["id"], dataset="GSM8K", answer_type="numeric", question=x["question"].strip(), gold=str(x["gold_answer"]).replace(",", "").strip()))
for l in open(f"{ROOT}/svamp_official.jsonl"):
    x = json.loads(l)
    tasks.append(dict(id=x["id"], dataset="SVAMP", answer_type="numeric", question=x["question"].strip(), gold=str(x["gold_answer"]).strip()))
arc = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "/tmp/arc_test.parquet")
L = "ABCDE"
for _, r in arc.iterrows():
    labels = list(r["choices.label"]); texts = list(r["choices.text"])
    # normalise numeric labels (1-4) to letters so every ARC item uses A-E
    key = r["answerKey"]
    if key not in labels: raise ValueError(r["id"])
    gold = L[labels.index(key)]
    opts = "\n".join(f"({L[i]}) {t}" for i, t in enumerate(texts))
    tasks.append(dict(id="arc_" + r["id"], dataset="ARC-Challenge", answer_type="mcq", n_choices=len(texts),
                      question=f"{r['question'].strip()}\n{opts}", gold=gold))
# dedupe check
qs = [t["question"] for t in tasks]
assert len(set(t["id"] for t in tasks)) == len(tasks)
dups = len(qs) - len(set(qs))
rng = random.Random(2026)
for ds in ["GSM8K", "SVAMP", "ARC-Challenge"]:
    idx = [i for i, t in enumerate(tasks) if t["dataset"] == ds]
    rng.shuffle(idx)
    ndev = round(0.3 * len(idx))
    for j, i in enumerate(idx):
        tasks[i]["split"] = "dev" if j < ndev else "test"
with open("data/tasks_v2.jsonl", "w") as f:
    for t in tasks: f.write(json.dumps(t, ensure_ascii=False) + "\n")
from collections import Counter
print(Counter((t["dataset"], t["split"]) for t in tasks), "duplicate question texts:", dups)
print("sha256", hashlib.sha256(open("data/tasks_v2.jsonl", "rb").read()).hexdigest())
