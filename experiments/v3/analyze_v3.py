"""Analysis for v3. Usage: analyze_v3.py <results_root> <tasks.jsonl> [--select-dev] [--out DIR]
- per job (= model run) and method: accuracy (bootstrap 95% CI), paired diff vs vanilla (+ exact McNemar), mean generated
  tokens incl. probes, wall-clock (max over shards, per method), tok/s, exit reasons, budget-hit rate
- offline parallel methods from `samples` (k traces): maj@k, short-1@k, short-m@k (Hassid et al. 2025), first-trace = pass@1
- --select-dev applies the pre-registered rule: among ours:* pick min mean tokens s.t. acc >= vanilla - 1.0 pt (tie: higher acc)
"""
import argparse, glob, gzip, json, math, os, random, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grader_v3 import is_correct, answer_key


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def boot_ci(xs, B=2000, seed=0):
    r = random.Random(seed)
    n = len(xs)
    if n == 0:
        return (float("nan"),) * 2
    ms = sorted(sum(xs[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return 100 * ms[int(0.025 * B)], 100 * ms[int(0.975 * B)]


def paired_ci(a, b, B=2000, seed=1):
    r = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    ms = sorted(sum(d[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return 100 * sum(d) / n, 100 * ms[int(0.025 * B)], 100 * ms[int(0.975 * B)]


def vote(t, traces, m=None):
    """traces: list of (think_tokens, answer). short-m: keep the m shortest; tie -> shortest among tied."""
    tr = sorted(traces, key=lambda x: x[0]) if m else traces
    if m:
        tr = tr[:m]
    keys = [(answer_key(t, a), n, a) for n, a in tr if a is not None]
    if not keys:
        return None
    cnt = Counter(k for k, _, _ in keys)
    top = max(cnt.values())
    cands = [(n, a) for k, n, a in keys if cnt[k] == top]
    return min(cands)[1]


def load_job(job):
    recs = defaultdict(dict)  # method -> id -> [records]
    for f in glob.glob(os.path.join(job, "shard*", "*.jsonl.gz")):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            recs[r["method"]].setdefault(r["id"], []).append(r)
    walls = defaultdict(dict)  # method -> shard dir -> wall_s
    for tf in glob.glob(os.path.join(job, "shard*", "timings.jsonl")):
        for l in open(tf):
            r = json.loads(l)
            walls[r["method"]][os.path.basename(os.path.dirname(tf))] = r["wall_s"]
    return recs, walls


def analyze(job, tasks):
    recs, shard_walls = load_job(job)
    walls = {m: max(v.values()) for m, v in shard_walls.items()}
    if "vanilla" not in recs:
        return None
    ids = sorted(i for i in recs["vanilla"] if i in tasks)
    if not ids:  # e.g. system-benchmark jobs analysed against the dev task file
        return None
    out = dict(job=os.path.basename(job), n=len(ids), methods={})
    corr, by_tok = {}, {}
    for m, by in recs.items():
        if m == "samples":
            continue
        common = [i for i in ids if i in by]
        if len(common) != len(ids):
            print(f"WARNING {job} {m}: {len(common)}/{len(ids)} items", file=sys.stderr)
        rs = [by[i][0] for i in common]
        c = [int(is_correct(tasks[r["id"]], r["answer"])) for r in rs]
        corr[m] = dict(zip(common, c))
        by_tok[m] = {r["id"]: r["gen_tokens"] + r["probe_tokens"] for r in rs}
        tokens = [r["gen_tokens"] + r["probe_tokens"] for r in rs]
        per_ds = defaultdict(list)
        for r, x in zip(rs, c):
            per_ds[tasks[r["id"]]["dataset"]].append((x, r["gen_tokens"] + r["probe_tokens"]))
        out["methods"][m] = dict(
            n=len(rs), acc=100 * sum(c) / len(c), ci=boot_ci(c), mean_tokens=sum(tokens) / len(tokens),
            mean_probe_tokens=sum(r["probe_tokens"] for r in rs) / len(rs), mean_probes=sum(r["n_probe"] for r in rs) / len(rs),
            wall_s=walls.get(m), exits=dict(Counter(r["exit"] for r in rs)),
            budget_hit=100 * sum(r["exit"] == "budget" for r in rs) / len(rs),
            errors=sum(str(r["exit"]).startswith("error") for r in rs),
            p50_latency=sorted(r["latency_s"] for r in rs)[len(rs) // 2],
            per_dataset={d: dict(n=len(v), acc=100 * sum(x for x, _ in v) / len(v), mean_tokens=sum(k for _, k in v) / len(v))
                         for d, v in sorted(per_ds.items())})
    base = corr["vanilla"]
    for m, cm in corr.items():
        if m == "vanilla":
            continue
        a = [cm[i] for i in ids if i in cm]
        b = [base[i] for i in ids if i in cm]
        d, lo, hi = paired_ci(a, b)
        win = sum(x > y for x, y in zip(a, b))
        loss = sum(x < y for x, y in zip(a, b))
        # ratios on the paired subset only (ids / shards that both methods completed)
        tok = lambda mm, i: by_tok[mm][i]
        common = [i for i in ids if i in cm]
        vt = sum(tok("vanilla", i) for i in common) / len(common)
        mt = sum(tok(m, i) for i in common) / len(common)
        sh = sorted(set(shard_walls.get("vanilla", {})) & set(shard_walls.get(m, {})))
        vw = max((shard_walls["vanilla"][x] for x in sh), default=None)
        mw = max((shard_walls[m][x] for x in sh), default=None)
        out["methods"][m].update(delta_vs_vanilla=(d, lo, hi), wins=win, losses=loss, p_mcnemar=mcnemar(win, loss),
                                 token_ratio=mt / vt, wall_ratio=(mw / vw) if vw and mw else None,
                                 vanilla_acc_paired=100 * sum(b) / len(b), complete=len(common) == len(ids),
                                 wall_shards=sh)
    if "samples" in recs:
        S = recs["samples"]
        k = max(len(v) for v in S.values())
        par = {}
        for name, fn in [("first@1", lambda t, tr: tr[0][1]), (f"maj@{k}", lambda t, tr: vote(t, tr)),
                         (f"short-1@{k}", lambda t, tr: vote(t, tr, 1)), (f"short-3@{k}", lambda t, tr: vote(t, tr, 3))]:
            c, toks_all, toks_short = [], [], []
            for i in ids:
                rs = sorted(S.get(i, []), key=lambda r: r["seed"])
                if not rs:
                    continue
                tr = [(r["think_tokens"], r["answer"]) for r in rs]
                c.append(int(is_correct(tasks[i], fn(tasks[i], tr))))
                toks_all.append(sum(r["gen_tokens"] for r in rs))
                # short-m@k compute: all k traces stop when the m-th shortest finishes thinking
                mm = 1 if name.startswith("short-1") else 3 if name.startswith("short-3") else None
                if mm:
                    cut = sorted(n for n, _ in tr)[min(mm, len(tr)) - 1]
                    toks_short.append(sum(min(n, cut) for n, _ in tr) + sum(r["concl_tokens"] for r in sorted(rs, key=lambda r: r["think_tokens"])[:mm]))
            par[name] = dict(n=len(c), acc=100 * sum(c) / max(1, len(c)), ci=boot_ci(c),
                             mean_tokens=(sum(toks_short) / len(toks_short)) if toks_short else
                             (sum(toks_all) / len(toks_all) / (k if name == "first@1" else 1)))
        out["parallel_offline"] = dict(k=k, methods=par, wall_s_samples=walls.get("samples"),
                                       note="token counts for short-m@k assume parallel decoding with early abort (offline)")
    return out


def select(rep, slack=1.0):
    """Pre-registered rule (docs/preregistration_v3.md):
    1) eligible = complete ours:* with acc >= vanilla - slack; pick min mean tokens (tie: higher acc)
    2) none eligible -> highest acc among complete ours:* (tie: fewer tokens)
    3) no complete ours:* -> ours:A"""
    v = rep["methods"]["vanilla"]["acc"]
    complete = [(m, x) for m, x in rep["methods"].items() if m.startswith("ours:") and x.get("complete")]
    elig = [(m, x) for m, x in complete if x["acc"] >= v - slack]
    if elig:
        return min(elig, key=lambda mx: (mx[1]["mean_tokens"], -mx[1]["acc"]))[0]
    if complete:
        return max(complete, key=lambda mx: (mx[1]["acc"], -mx[1]["mean_tokens"]))[0]
    return "ours:A"


def md(rep):
    L = [f"### {rep['job']} (n={rep['n']})", "",
         "| Method | n | Acc % (95% CI) | Δ vs vanilla (paired 95% CI) | W/L | p (McNemar) | Mean tok (incl. probe) | tok ratio (paired) | Wall s | wall ratio (same shards) | Budget hit % | Probes/item | Errors |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(rep["methods"], key=lambda m: (m != "vanilla", m))
    for m in order:
        x = rep["methods"][m]
        dl = x.get("delta_vs_vanilla")
        L.append("| {} | {} | {:.1f} ({:.1f}–{:.1f}) | {} | {} | {} | {:.0f} | {} | {} | {} | {:.1f} | {:.2f} | {} |".format(
            m, x["n"], x["acc"], *x["ci"], "ref" if not dl else f"{dl[0]:+.1f} [{dl[1]:+.1f}, {dl[2]:+.1f}]",
            "" if not dl else f"+{x['wins']}/−{x['losses']}", "" if not dl else f"{x['p_mcnemar']:.3g}", x["mean_tokens"],
            "1.00" if not dl else f"{x['token_ratio']:.2f}", "–" if x["wall_s"] is None else f"{x['wall_s']:.0f}",
            "1.00" if not dl else ("–" if x["wall_ratio"] is None else f"{x['wall_ratio']:.2f}"), x["budget_hit"], x["mean_probes"],
            x["errors"]))
    L.append("")
    dss = sorted({d for x in rep["methods"].values() for d in x["per_dataset"]})
    L.append("| Method | " + " | ".join(f"{d} acc / tok" for d in dss) + " |")
    L.append("|---|" + "---|" * len(dss))
    for m in order:
        pd = rep["methods"][m]["per_dataset"]
        L.append(f"| {m} | " + " | ".join(f"{pd[d]['acc']:.1f} / {pd[d]['mean_tokens']:.0f}" if d in pd else "–" for d in dss) + " |")
    if "parallel_offline" in rep:
        po = rep["parallel_offline"]
        L += ["", f"Parallel (offline from k={po['k']} vanilla traces; {po['note']}):", "",
              "| Method | Acc % (95% CI) | Mean tok / item |", "|---|---|---|"]
        for m, x in po["methods"].items():
            L.append(f"| {m} | {x['acc']:.1f} ({x['ci'][0]:.1f}–{x['ci'][1]:.1f}) | {x['mean_tokens']:.0f} |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("tasks")
    ap.add_argument("--select-dev", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tasks)}
    reps, mds = [], []
    for job in sorted(glob.glob(os.path.join(a.root, "*"))):
        if os.path.isdir(job):
            r = analyze(job, tasks)
            if r:
                if a.select_dev:
                    r["selected"] = select(r)
                reps.append(r)
                mds.append(md(r) + (f"\n\n**Dev-selected (pre-registered rule): {r['selected']}**" if a.select_dev else ""))
    text = "\n\n".join(mds)
    print(text)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(reps, open(os.path.join(a.out, "report.json"), "w"), indent=1)
        open(os.path.join(a.out, "report.md"), "w").write(text + "\n")
