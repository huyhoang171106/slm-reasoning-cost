"""Offline analysis of v2 raw generations (no model calls).

All methods are compositions of independently logged generations. Cost of a composed method = sum of the generated
(completion) tokens of the components it actually uses, in the order they would be called. Prompt tokens are reported
separately. Policies with free choices (cascade escalation, LR router) are selected/trained on split=='dev' only;
headline numbers are on split=='test'.

Usage: python3 analyze.py <results_root> <out_dir>
"""
import json, math, os, sys, random, glob
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import extract, is_correct, answer_key

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_raw/results_v2")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
TASKS = {t["id"]: t for t in map(json.loads, open(os.path.join(HERE, "data/tasks_v2.jsonl")))}


def load_model(mdir):
    data = defaultdict(dict)
    for sh in sorted(glob.glob(os.path.join(mdir, "shard*"))):
        for ph in ["direct", "cot", "pot", "cot_samples", "pot_samples", "reflect", "pot_exec", "pot_samples_exec"]:
            p = os.path.join(sh, f"{ph}.jsonl")
            if not os.path.exists(p):
                continue
            for l in open(p):
                r = json.loads(l)
                data[r["id"]][ph] = r
    return data


def vote(answers):
    """Plurality vote over answers (None ignored). Ties -> earliest-seen answer. Returns (ans, top_share)."""
    keys = [answer_key(a) for a in answers if a is not None]
    if not keys:
        return None, 0.0
    c = Counter(keys)
    best = max(c.values())
    for k in keys:
        if c[k] == best:
            return k, best / len(answers)


def build_items(data):
    items = []
    for iid, d in data.items():
        t = TASKS[iid]
        if "cot" not in d or "direct" not in d:
            continue
        it = dict(id=iid, t=t, ds=t["dataset"], split=t["split"], num=t["answer_type"] == "numeric")
        ex = lambda txt: extract(t, txt)
        it["direct"] = ex(d["direct"]["texts"][0]); it["direct_tok"] = d["direct"]["completion_tokens"][0]
        it["cot"] = ex(d["cot"]["texts"][0]); it["cot_tok"] = d["cot"]["completion_tokens"][0]
        it["cot_trunc"] = d["cot"]["finish"][0] == "length"
        it["prompt_tok_cot"] = d["cot"]["prompt_tokens"]
        it["refl"] = ex(d["reflect"]["texts"][0]) if "reflect" in d else (None, "missing")
        it["refl_tok"] = d["reflect"]["completion_tokens"][0] if "reflect" in d else 0
        cs = d.get("cot_samples")
        it["cs"] = [ex(x)[0] for x in cs["texts"]] if cs else []
        it["cs_tok"] = cs["completion_tokens"] if cs else []
        if it["num"] and "pot_exec" in d:
            it["pot"] = d["pot_exec"]["answers"][0]; it["pot_status"] = d["pot_exec"]["status"][0]
            it["pot_tok"] = d["pot"]["completion_tokens"][0]
            it["ps"] = d["pot_samples_exec"]["answers"]; it["ps_tok"] = d["pot_samples"]["completion_tokens"]
        items.append(it)
    return items

# ------------------------------------------------------------------ method definitions: item -> (answer, gen_tokens)
def m_direct(it): return it["direct"][0], it["direct_tok"]
def m_cot(it): return it["cot"][0], it["cot_tok"]
def m_reflect(it): return it["refl"][0], it["cot_tok"] + it["refl_tok"]
def m_sc(k):
    def f(it): return vote(it["cs"][:k])[0], sum(it["cs_tok"][:k])
    return f
def m_pot(it): return it["pot"], it["pot_tok"]
def m_pot_fb(it):
    return (it["pot"], it["pot_tok"]) if it["pot"] is not None else (it["cot"][0], it["pot_tok"] + it["cot_tok"])
def m_potsc(it): return vote(it["ps"])[0], sum(it["ps_tok"])
def m_mixed(kc, kp):
    def f(it): return vote(it["cs"][:kc] + it["ps"][:kp])[0], sum(it["cs_tok"][:kc]) + sum(it["ps_tok"][:kp])
    return f


def m_esc(w, kmax=8):
    """Early-stopping SC (Li et al. 2024): sample in windows of w; stop when a window is unanimous."""
    def f(it):
        for end in range(w, kmax + 1, w):
            win = [answer_key(a) for a in it["cs"][end - w:end]]
            if win[0] is not None and len(set(win)) == 1:
                return vote(it["cs"][:end])[0], sum(it["cs_tok"][:end])
        return vote(it["cs"][:kmax])[0], sum(it["cs_tok"][:kmax])
    return f


_rng = np.random.default_rng(0)
_BETA_DRAWS = 4000


def m_adaptive(thresh=0.95, kmax=8, kmin=2):
    """Adaptive-Consistency (Aggarwal et al. 2023) with a Beta stopping rule on the top-2 answer counts."""
    cache = {}
    def stop(v1, v2):
        key = (v1, v2)
        if key not in cache:
            a = _rng.beta(v1 + 1, v2 + 1, _BETA_DRAWS)
            cache[key] = (a > 0.5).mean()
        return cache[key] > thresh
    def f(it):
        for k in range(kmin, kmax + 1):
            c = Counter(answer_key(a) for a in it["cs"][:k] if a is not None).most_common(2)
            v1 = c[0][1] if c else 0; v2 = c[1][1] if len(c) > 1 else 0
            if v1 and stop(v1, v2):
                return vote(it["cs"][:k])[0], sum(it["cs_tok"][:k])
        return vote(it["cs"][:kmax])[0], sum(it["cs_tok"][:kmax])
    return f


def agree(it):
    return it["pot"] is not None and it["cot"][0] is not None and answer_key(it["pot"]) == answer_key(it["cot"][0])


def m_cascade(fallback):
    """CoT + PoT (MoT-style, Yue et al. 2024, within one model). Agree -> stop. Otherwise -> fallback.
    fallback in: 'pot' (prefer program), 'cot', 'sc3', 'sc5', 'vote' (vote over CoT, PoT and 3 CoT samples)."""
    def f(it):
        base = it["cot_tok"] + it["pot_tok"]
        if agree(it):
            return it["cot"][0], base
        if fallback == "pot":
            return (it["pot"], base) if it["pot"] is not None else (it["cot"][0], base)
        if fallback == "cot":
            return it["cot"][0], base
        if fallback in ("sc3", "sc5"):
            k = int(fallback[-1]); return vote(it["cs"][:k])[0], base + sum(it["cs_tok"][:k])
        if fallback == "vote":
            return vote([it["pot"], it["cot"][0]] + it["cs"][:3])[0], base + sum(it["cs_tok"][:3])
        if fallback == "potsc":
            return vote(it["ps"])[0], base + sum(it["ps_tok"])
        raise ValueError(fallback)
    return f

# ------------------------------------------------------------------ LR router (replaces the non-reproducible Bosun 0.6B)
def feats(it):
    a, b = it["cot"][0], it["pot"]
    la = math.log10(abs(a) + 1) if a is not None else 0.0
    lb = math.log10(abs(b) + 1) if b is not None else 0.0
    return np.array([1.0, it["ds"] == "GSM8K", it["cot_tok"] / 500, it["pot_tok"] / 500, la, lb,
                     a is not None and float(a).is_integer(), b is not None and float(b).is_integer(),
                     b is not None and b < 0, it["cot_trunc"],
                     vote(it["cs"][:3])[1] if it["cs"] else 0.0,
                     answer_key(vote(it["cs"][:3])[0]) == answer_key(b) if b is not None else 0.0], dtype=float)


def train_lr(X, y, l2=1.0, iters=3000, lr=0.1):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]] / len(y)
        w -= lr * g
    return w


def make_lr_router(dev_items):
    """On dev disagreements where exactly one of CoT/PoT is right, learn P(PoT right). Uses SC@3 features, so the
    router pays for 3 CoT samples on every disagreement."""
    rows = [it for it in dev_items if it["num"] and not agree(it)]
    rows = [it for it in rows if is_correct(it["t"], it["cot"][0]) != is_correct(it["t"], it["pot"])]
    if len(rows) < 20:
        return None, 0
    X = np.stack([feats(it) for it in rows]); y = np.array([is_correct(it["t"], it["pot"]) for it in rows], float)
    w = train_lr(X, y)
    def f(it):
        base = it["cot_tok"] + it["pot_tok"]
        if agree(it):
            return it["cot"][0], base
        cost = base + sum(it["cs_tok"][:3])
        if it["pot"] is None:
            return it["cot"][0], cost
        p = 1 / (1 + math.exp(-feats(it) @ w))
        return (it["pot"] if p >= 0.5 else it["cot"][0]), cost
    return f, len(rows)

# ------------------------------------------------------------------ stats helpers
def evaluate(items, fn):
    res = []
    for it in items:
        a, c = fn(it)
        res.append((is_correct(it["t"], a), c, a is None))
    return res


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (100 * (c - r) / d, 100 * (c + r) / d)


def mcnemar(a, b):
    b01 = sum((not x[0]) and y[0] for x, y in zip(a, b)); b10 = sum(x[0] and not y[0] for x, y in zip(a, b))
    p = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return b01, b10, p


def paired_boot(a, b, B=4000, seed=0):
    r = random.Random(seed); n = len(a); d = []
    ca = [x[0] for x in a]; cb = [x[0] for x in b]
    for _ in range(B):
        idx = [r.randrange(n) for _ in range(n)]
        d.append(100 * sum(cb[i] - ca[i] for i in idx) / n)
    d.sort(); return d[int(.025 * B)], d[int(.975 * B)]


def holm(pairs):
    s = sorted(pairs, key=lambda x: x[1]); m = len(s); out = {}; run = 0
    for i, (k, p) in enumerate(s):
        run = max(run, min(1.0, p * (m - i))); out[k] = run
    return out


def aurc(conf, corr):
    """Area under risk-coverage curve (lower is better), ties broken pessimistically."""
    order = sorted(range(len(conf)), key=lambda i: (-conf[i], corr[i]))
    risk = 0; s = 0.0
    for j, i in enumerate(order, 1):
        risk += (not corr[i]); s += risk / j
    return s / len(conf)

# ------------------------------------------------------------------ main
def analyze_model(tag, items):
    rep = {"model": tag}
    numi = [it for it in items if it["num"]]; arci = [it for it in items if not it["num"]]
    dev = [it for it in items if it["split"] == "dev"]; test = [it for it in items if it["split"] == "test"]
    METHODS_NUM = {
        "Direct": m_direct, "CoT": m_cot, "PoT": m_pot, "PoT (fallback CoT on exec failure)": m_pot_fb,
        "Self-reflection (no external feedback)": m_reflect,
        "CoT-SC@3": m_sc(3), "CoT-SC@5": m_sc(5), "CoT-SC@8": m_sc(8),
        "ESC (w=2, max 8)": m_esc(2), "Adaptive-Consistency (max 8)": m_adaptive(),
        "PoT-SC@4": m_potsc, "Mixed-SC (4 CoT + 4 PoT)": m_mixed(4, 4),
        "Cascade CoT+PoT, disagree->PoT": m_cascade("pot"), "Cascade CoT+PoT, disagree->CoT": m_cascade("cot"),
        "Cascade CoT+PoT, disagree->SC@3": m_cascade("sc3"), "Cascade CoT+PoT, disagree->SC@5": m_cascade("sc5"),
        "Cascade CoT+PoT, disagree->PoT-SC@4": m_cascade("potsc"),
        "Cascade CoT+PoT, disagree->vote(CoT,PoT,3xCoT)": m_cascade("vote"),
    }
    lr, n_lr = make_lr_router([it for it in dev if it["num"]])
    if lr: METHODS_NUM["Cascade + LR router (dev-trained)"] = lr
    rep["lr_router_train_n"] = n_lr
    METHODS_ARC = {"Direct": m_direct, "CoT": m_cot, "Self-reflection (no external feedback)": m_reflect,
                   "CoT-SC@3": m_sc(3), "CoT-SC@5": m_sc(5), "CoT-SC@8": m_sc(8),
                   "ESC (w=2, max 8)": m_esc(2), "Adaptive-Consistency (max 8)": m_adaptive()}
    # dev-based selection among cascade fallbacks: best dev accuracy, ties -> cheaper
    cands = [k for k in METHODS_NUM if k.startswith("Cascade CoT+PoT")]  # LR router excluded: trained on dev
    devnum = [it for it in dev if it["num"]]
    sel = max(cands, key=lambda k: (np.mean([r[0] for r in evaluate(devnum, METHODS_NUM[k])]),
                                     -np.mean([r[1] for r in evaluate(devnum, METHODS_NUM[k])])))
    rep["dev_selected_cascade"] = sel
    rep["dev_cascade_scores"] = {k: 100 * np.mean([r[0] for r in evaluate(devnum, METHODS_NUM[k])]) for k in cands}

    for block, methods, pool in [("math", METHODS_NUM, numi), ("arc", METHODS_ARC, arci)]:
        T = [it for it in pool if it["split"] == "test"]
        if not T:
            continue
        res = {k: evaluate(T, f) for k, f in methods.items()}
        rows = []
        for k, r in res.items():
            n = len(r); kc = sum(x[0] for x in r)
            per = {}
            for ds in sorted(set(it["ds"] for it in T)):
                idx = [i for i, it in enumerate(T) if it["ds"] == ds]
                per[ds] = 100 * sum(r[i][0] for i in idx) / len(idx)
            rows.append(dict(method=k, n=n, acc=100 * kc / n, ci=wilson(kc, n), gen_tokens=float(np.mean([x[1] for x in r])),
                             no_answer_pct=100 * np.mean([x[2] for x in r]), per_dataset=per))
        ref = "CoT"
        tests = {}
        for k in res:
            if k == ref: continue
            b01, b10, p = mcnemar(res[ref], res[k]); tests[k] = dict(vs="CoT", gained=b01, lost=b10, p=p,
                                                                        diff_ci=paired_boot(res[ref], res[k]))
        adj = holm([(k, v["p"]) for k, v in tests.items()])
        for k in tests: tests[k]["p_holm"] = adj[k]
        extra = {}
        if block == "math":
            for a_, b_ in [("PoT", "Cascade CoT+PoT, disagree->PoT"), ("PoT (fallback CoT on exec failure)", "Cascade CoT+PoT, disagree->PoT"),
                           ("CoT-SC@3", sel), ("CoT-SC@5", sel), ("Mixed-SC (4 CoT + 4 PoT)", sel), ("PoT-SC@4", sel)]:
                if a_ in res and b_ in res:
                    b01, b10, p = mcnemar(res[a_], res[b_])
                    extra[f"{b_} vs {a_}"] = dict(gained=b01, lost=b10, p=p, diff_ci=paired_boot(res[a_], res[b_]))
        rep[block] = dict(n_test=len(T), rows=rows, tests_vs_cot=tests, extra_tests=extra)

    # diagnostics on math test
    T = [it for it in numi if it["split"] == "test"]
    if T:
        ag = [it for it in T if agree(it)]; dis = [it for it in T if not agree(it)]
        st = Counter(it["pot_status"] for it in T)
        rep["diagnostics"] = dict(
            agree_rate=100 * len(ag) / len(T),
            acc_given_agree=100 * np.mean([is_correct(it["t"], it["cot"][0]) for it in ag]) if ag else None,
            cot_acc_given_disagree=100 * np.mean([is_correct(it["t"], it["cot"][0]) for it in dis]) if dis else None,
            pot_acc_given_disagree=100 * np.mean([is_correct(it["t"], it["pot"]) for it in dis]) if dis else None,
            oracle_cot_pot=100 * np.mean([is_correct(it["t"], it["cot"][0]) or is_correct(it["t"], it["pot"]) for it in T]),
            pot_exec_status={k: 100 * v / len(T) for k, v in st.items()},
            cot_truncated_pct=100 * np.mean([it["cot_trunc"] for it in T]),
            cot_parse_modes=dict(Counter(it["cot"][1] for it in T)),
            final_answer_identity_cascadePoT_vs_PoTfb=100 * np.mean([answer_key(m_cascade("pot")(it)[0]) == answer_key(m_pot_fb(it)[0]) for it in T]),
            per_dataset_agree={ds: dict(agree_rate=100 * np.mean([agree(it) for it in T if it["ds"] == ds]),
                                        acc_given_agree=100 * np.mean([is_correct(it["t"], it["cot"][0]) for it in T if it["ds"] == ds and agree(it)] or [float('nan')]))
                               for ds in sorted(set(it["ds"] for it in T))},
        )
        # selective prediction: confidence signals
        corr_cas = [is_correct(it["t"], m_cascade("pot")(it)[0]) for it in T]
        sig = {
            "CoT/PoT agreement (binary)": [1.0 if agree(it) else 0.0 for it in T],
            "agreement + SC@3 share (tie-break)": [(1.0 if agree(it) else 0.0) + 0.5 * vote(it["cs"][:3])[1] for it in T],
            "Mixed 4+4 vote share": [vote(it["cs"][:4] + it["ps"])[1] for it in T],
        }
        rep["selective_math"] = {k: dict(aurc=aurc(v, corr_cas)) for k, v in sig.items()}
        corr_sc8 = [is_correct(it["t"], vote(it["cs"])[0]) for it in T]
        rep["selective_math"]["SC@8 vote share (for SC@8 answers)"] = dict(aurc=aurc([vote(it["cs"])[1] for it in T], corr_sc8))
        rep["risk_coverage_agreement"] = dict(coverage=100 * len(ag) / len(T),
                                              accuracy_on_covered=rep["diagnostics"]["acc_given_agree"])
    return rep


def fmt_table(rep, block):
    b = rep[block]; t = b["tests_vs_cot"]
    lines = ["| Method | Acc % (95% CI) | " + " | ".join(b["rows"][0]["per_dataset"].keys()) +
             " | Gen tokens | No answer % | Δ vs CoT (paired 95% CI) | p (Holm) |",
             "|---|---|" + "---|" * len(b["rows"][0]["per_dataset"]) + "---|---|---|---|"]
    for r in sorted(b["rows"], key=lambda r: r["gen_tokens"]):
        k = r["method"]; tt = t.get(k)
        d = f"{r['acc'] - next(x['acc'] for x in b['rows'] if x['method']=='CoT'):+.1f} [{tt['diff_ci'][0]:+.1f}, {tt['diff_ci'][1]:+.1f}]" if tt else "ref"
        p = f"{tt['p_holm']:.2g}" if tt else "–"
        mark = " **(dev-selected)**" if k == rep.get("dev_selected_cascade") else ""
        lines.append(f"| {k}{mark} | {r['acc']:.1f} ({r['ci'][0]:.1f}–{r['ci'][1]:.1f}) | " +
                     " | ".join(f"{v:.1f}" for v in r["per_dataset"].values()) +
                     f" | {r['gen_tokens']:.0f} | {r['no_answer_pct']:.1f} | {d} | {p} |")
    return "\n".join(lines)


def plot(rep, path):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, block, title in [(axes[0], "math", "GSM8K + SVAMP (test)"), (axes[1], "arc", "ARC-Challenge (test)")]:
        if block not in rep: continue
        for r in rep[block]["rows"]:
            ax.errorbar(r["gen_tokens"], r["acc"], yerr=[[max(0, r["acc"] - r["ci"][0])], [max(0, r["ci"][1] - r["acc"])]], fmt="o", capsize=3)
            ax.annotate(r["method"].replace("Cascade CoT+PoT, ", "Casc. "), (r["gen_tokens"], r["acc"]), fontsize=7,
                        xytext=(4, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.set_xlabel("mean generated tokens / question (log)"); ax.set_ylabel("accuracy % (Wilson 95% CI)")
        ax.set_title(f"{rep['model']}: {title}"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    reports = []
    for mdir in sorted(glob.glob(os.path.join(ROOT, "*"))):
        if not os.path.isdir(mdir): continue
        tag = os.path.basename(mdir)
        items = build_items(load_model(mdir))
        if not items: continue
        rep = analyze_model(tag, items); rep["n_items_loaded"] = len(items)
        lat = os.path.join(mdir, "latency", "latency_bs1.jsonl")
        if os.path.exists(lat):
            L = [json.loads(l) for l in open(lat)]
            rep["latency_bs1"] = {m: dict(n=len(xs), p50=float(np.median(xs)), p95=float(np.percentile(xs, 95)))
                                  for m in ["direct", "cot", "pot"] for xs in [[r["total_s"] for r in L if r["method"] == m]] if xs}
        th = []
        for sh in glob.glob(os.path.join(mdir, "shard*/phase_times.jsonl")):
            th += [json.loads(l) for l in open(sh)]
        rep["throughput"] = th
        reports.append(rep)
        plot(rep, os.path.join(OUT, f"fig_acc_vs_tokens_{tag}.png"))
    json.dump(reports, open(os.path.join(OUT, "v2_report.json"), "w"), indent=1, default=float)
    md = ["# v2 results (auto-generated by analyze.py)\n"]
    for rep in reports:
        md.append(f"## {rep['model']} (items loaded: {rep['n_items_loaded']})\n")
        for block, name in [("math", "GSM8K + SVAMP, test split"), ("arc", "ARC-Challenge, test split")]:
            if block in rep:
                md.append(f"### {name} (n={rep[block]['n_test']})\n\n" + fmt_table(rep, block) + "\n")
                if rep[block].get("extra_tests"):
                    md.append("Extra paired tests:\n")
                    for k, v in rep[block]["extra_tests"].items():
                        md.append(f"- {k}: +{v['gained']}/−{v['lost']}, exact McNemar p={v['p']:.3g}, Δ 95% CI [{v['diff_ci'][0]:+.1f}, {v['diff_ci'][1]:+.1f}]")
                    md.append("")
        md.append(f"Dev-selected cascade: **{rep.get('dev_selected_cascade')}**; dev scores: " +
                  ", ".join(f"{k.replace('Cascade CoT+PoT, ', '')}={v:.1f}" for k, v in rep.get("dev_cascade_scores", {}).items()) + "\n")
        if "diagnostics" in rep:
            md.append("Diagnostics (math, test):\n\n```\n" + json.dumps(rep["diagnostics"], indent=1, default=float) + "\n```\n")
            md.append("Selective prediction (AURC, lower is better):\n\n```\n" + json.dumps(rep["selective_math"], indent=1, default=float) + "\n```\n")
        if "latency_bs1" in rep:
            md.append("Batch-size-1 latency (s): " + json.dumps(rep["latency_bs1"], default=float) + "\n")
    open(os.path.join(OUT, "v2_results.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
