"""Pre-registered test report (docs/preregistration_v3.md).
Usage: report_test_v3.py <results_root> <model_tag> [--out FILE]
- pooled over all chunk jobs <model_tag>-test-<chunk>: accuracy, paired diff vs vanilla (bootstrap 95% CI), exact McNemar
  with Holm over the 3 comparisons, mean tokens incl. probes, token ratio, non-inferiority (CI lower bound >= -2.0 pt)
- wall-clock: per chunk, method wall (max over its 2 shards) / vanilla wall in the same kernel; pooled = sum / sum
- per dataset accuracy / tokens, budget hits, probes, exits"""
import argparse, glob, gzip, json, os, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grader_v3 import is_correct
from analyze_v3 import boot_ci, paired_ci, mcnemar
from performance_v3 import performance, validate_test_walls

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("model")
ap.add_argument("--out")
ap.add_argument("--margin", type=float, default=2.0)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
tasks = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, "data", "test_small_v3.jsonl"))}

recs = defaultdict(dict)            # method -> id -> record
shard_walls = defaultdict(dict)     # chunk -> shard -> method -> wall
jobs = sorted(glob.glob(os.path.join(a.root, f"{a.model}-test-*")))
assert jobs, "no test jobs found"
for job in jobs:
    chunk = job.split("-test-")[-1]
    for f in glob.glob(os.path.join(job, "shard*", "*.jsonl.gz")):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            if r["id"] in recs[r["method"]]:
                raise ValueError(f"duplicate {r['id']} {r['method']}")
            recs[r["method"]][r["id"]] = r
    for tf in glob.glob(os.path.join(job, "shard*", "timings.jsonl")):
        shard = os.path.basename(os.path.dirname(tf))
        timings = shard_walls[chunk].setdefault(shard, {})
        for l in open(tf):
            t = json.loads(l)
            if t["method"] in timings:
                raise ValueError(f"duplicate timing for {chunk}/{shard}/{t['method']}")
            timings[t["method"]] = t["wall_s"]

ids = sorted(tasks)
methods = ["vanilla"] + sorted(m for m in recs if m != "vanilla")
if not {"vanilla", "deer", "nowait"} <= recs.keys() or len([m for m in recs if m.startswith("ours:")]) != 1 or len(recs) != 4:
    raise ValueError(f"expected vanilla, deer, nowait and one ours configuration; got {sorted(recs)}")
# Test configurations selected on dev under the pre-registered rule.
selected_methods = {"Qwen3-1.7B": "ours:D", "DeepSeek-R1-Distill-Qwen-1.5B": "ours:A"}
selected = selected_methods.get(a.model)
if selected is not None and selected not in recs:
    raise ValueError(f"{a.model}: expected {selected}; got {sorted(recs)}")

for m in methods:
    missing = sorted(tasks.keys() - recs[m].keys())
    unexpected = sorted(recs[m].keys() - tasks.keys())
    if missing or unexpected:
        raise ValueError(
            f"{m}: {len(missing)} missing IDs (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected IDs (e.g. {unexpected[:3]})"
        )
walls = validate_test_walls(shard_walls, methods)
C = {m: {i: int(is_correct(tasks[i], recs[m][i]["answer"])) for i in ids} for m in methods}
tok = lambda m, i: recs[m][i]["gen_tokens"] + recs[m][i]["probe_tokens"]

rows, pvals = {}, {}
for m in methods:
    c = [C[m][i] for i in ids]
    latency, throughput = performance([recs[m][i] for i in ids], [walls[c_][m] for c_ in walls])
    x = dict(acc=100 * sum(c) / len(c), ci=boot_ci(c), tok=sum(tok(m, i) for i in ids) / len(ids),
             budget=100 * sum(recs[m][i]["exit"] == "budget" for i in ids) / len(ids),
             probes=sum(recs[m][i]["n_probe"] for i in ids) / len(ids),
             errors=sum(str(recs[m][i]["exit"]).startswith("error") for i in ids),
             exits=dict(Counter(recs[m][i]["exit"] for i in ids)),
             p50_latency_s=latency, throughput_tok_s=throughput)
    if m != "vanilla":
        d = paired_ci([C[m][i] for i in ids], [C["vanilla"][i] for i in ids])
        w = sum(C[m][i] > C["vanilla"][i] for i in ids)
        l_ = sum(C[m][i] < C["vanilla"][i] for i in ids)
        pvals[m] = mcnemar(w, l_)
        x.update(delta=d, wl=(w, l_), tok_ratio=x["tok"] / (sum(tok("vanilla", i) for i in ids) / len(ids)),
                 noninf=d[1] >= -a.margin,
                 wall_ratio=sum(walls[c_][m] for c_ in walls) / sum(walls[c_]["vanilla"] for c_ in walls))
    rows[m] = x
# Holm over the comparisons vs vanilla
order = sorted(pvals, key=pvals.get)
k, run = len(order), 0.0
for j, m in enumerate(order):
    run = max(run, min(1.0, (k - j) * pvals[m]))
    rows[m]["p_holm"] = run

L = [f"## {a.model}: test (MATH-500 + GSM8K-300, n={len(ids)})", "",
     f"| Method | Acc % (95% CI) | Δ vs vanilla (paired 95% CI) | W/L | p (McNemar, Holm) | Non-inferior (≥ −{a.margin:.1f}) | Mean tok | tok ratio | wall ratio (Σ chunks) | Budget hit % | Probes/item | Errors |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for m in methods:
    x = rows[m]
    if m == "vanilla":
        L.append(f"| vanilla | {x['acc']:.1f} ({x['ci'][0]:.1f}–{x['ci'][1]:.1f}) | ref | | | | {x['tok']:.0f} | 1.00 | 1.00 | {x['budget']:.1f} | 0.00 | {x['errors']} |")
    else:
        d = x["delta"]
        L.append(f"| {m} | {x['acc']:.1f} ({x['ci'][0]:.1f}–{x['ci'][1]:.1f}) | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] | +{x['wl'][0]}/−{x['wl'][1]} | "
                 f"{x['p_holm']:.3g} | {'yes' if x['noninf'] else 'no'} | {x['tok']:.0f} | {x['tok_ratio']:.2f} | {x['wall_ratio']:.2f} | "
                 f"{x['budget']:.1f} | {x['probes']:.2f} | {x['errors']} |")
L += ["", "| Method | p50 item latency (s) | Throughput (tokens/s) |",
      "|---|---|---|"]
for m in methods:
    x = rows[m]
    L.append(f"| {m} | {x['p50_latency_s']:.1f} | {x['throughput_tok_s']:.1f} |")
L += ["", "Latency is the median per-item elapsed time, including time queued during continuous batching. "
      "Throughput is total generated tokens (including probes) divided by the sum of chunk wall times "
      "(the maximum shard wall per chunk)."]
dss = sorted({tasks[i]["dataset"] for i in ids})
L += ["", "| Method | " + " | ".join(f"{d} acc / tok" for d in dss) + " |", "|---|" + "---|" * len(dss)]
for m in methods:
    cells = []
    for d in dss:
        sub = [i for i in ids if tasks[i]["dataset"] == d]
        cells.append(f"{100*sum(C[m][i] for i in sub)/len(sub):.1f} / {sum(tok(m, i) for i in sub)/len(sub):.0f}")
    L.append(f"| {m} | " + " | ".join(cells) + " |")
L += ["", "Wall-clock per chunk (s; max over the 2 shards; all methods of a chunk ran in the same Kaggle session):", "",
      "| Chunk | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
for c_ in sorted(walls):
    L.append(f"| {c_} | " + " | ".join(f"{walls[c_][m]:.0f}" for m in methods) + " |")
L += ["", "Exit reasons: " + "; ".join(f"{m}: {rows[m]['exits']}" for m in methods)]
text = "\n".join(L)
print(text)
if a.out:
    open(a.out, "w").write(text + "\n")
    json.dump(rows, open(a.out.replace(".md", ".json"), "w"), indent=1, default=list)
