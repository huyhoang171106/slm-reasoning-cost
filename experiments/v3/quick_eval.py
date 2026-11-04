"""Quick summary of a results tree: accuracy / tokens / wall per (model-job, method, dataset). Usage: quick_eval.py <root> <tasks...>"""
import glob, gzip, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grader_v3 import is_correct

root = sys.argv[1]
tasks = {}
for f in sys.argv[2:]:
    for l in open(f):
        t = json.loads(l)
        tasks[t["id"]] = t
for job in sorted(glob.glob(os.path.join(root, "*"))):
    if not os.path.isdir(job):
        continue
    agg = defaultdict(lambda: [0, 0, 0, 0, 0])
    walls = defaultdict(float)
    for tf in glob.glob(os.path.join(job, "shard*", "timings.jsonl")):
        for l in open(tf):
            r = json.loads(l)
            walls[r["method"]] = max(walls[r["method"]], r["wall_s"])
    for f in glob.glob(os.path.join(job, "shard*", "*.jsonl.gz")):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            t = tasks.get(r["id"])
            if t is None:
                continue
            a = agg[(r["method"], t["dataset"])]
            a[0] += 1
            a[1] += is_correct(t, r["answer"])
            a[2] += r["gen_tokens"] + r["probe_tokens"]
            a[3] += r["exit"] == "budget"
            a[4] += str(r["exit"]).startswith("error")
    if not agg:
        continue
    print(f"\n## {os.path.basename(job)}")
    print("| method | dataset | n | acc % | mean tok (incl. probe) | budget hit % | errors | wall s (max shard) |")
    print("|---|---|---|---|---|---|---|---|")
    for (m, d), (n, c, tk, b, e) in sorted(agg.items()):
        print(f"| {m} | {d} | {n} | {100*c/n:.1f} | {tk/n:.0f} | {100*b/n:.1f} | {e} | {walls[m]:.0f} |")
