"""Analyze v4 Multi-turn Code-Interpreter Reasoning Agent results.

Usage:
  python analyze_v4.py <results_dir> <model_tag> [--v3-root <v3_results_root>] [--out <report.md>]

Computes:
1. Within-agent comparison (same Kaggle session):
   - Accuracy + bootstrap 95% CI, Paired Delta vs agent_vanilla, exact McNemar + Holm correction,
     non-inferiority check (pre-registered margin >= -3.0 pt for n=200)
   - Mean total tokens (think + action + probe), token ratio, real GPU wall-clock ratio (max over shards)
   - Agent behavioral metrics: mean turns, tool-call rate, Python execution success rate,
     error-then-repair rate, early-exit trigger rate
2. Stratified breakdown: MATH-L3, MATH-L4, MATH-L5, GSM8K
3. Paired comparison against single-turn v3 outputs on the exact same 200 IDs (when --v3-root provided)
4. Generates summary figure reports/figures/fig_v4_agent_<short>.png
"""
import argparse
import glob
import gzip
import json
import os
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.abspath(os.path.join(HERE, "..", "v3"))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (HERE, V3_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import grader_v3
from analyze_v3 import boot_ci, paired_ci, mcnemar

if sys.platform == "win32":
    from math_verify import parse as _mv_parse, verify as _mv_verify

    grader_v3._MV = (
        lambda x: _mv_parse(x, parsing_timeout=None),
        lambda g, a: _mv_verify(g, a, timeout_seconds=None),
    )


def load_v4_results(root, model_tag):
    job_dirs = sorted(glob.glob(os.path.join(root, f"{model_tag}-*")))
    if not job_dirs and os.path.isdir(os.path.join(root, "shard0")):
        job_dirs = [root]
    assert job_dirs, f"No v4 job dirs found in {root} for {model_tag}"
    recs = defaultdict(dict)
    shard_walls = defaultdict(dict)
    for jd in job_dirs:
        for f in sorted(glob.glob(os.path.join(jd, "shard*", "*.jsonl.gz"))):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    recs[r["method"]][r["id"]] = r
        for tf in sorted(glob.glob(os.path.join(jd, "shard*", "timings.jsonl"))):
            sh = os.path.basename(os.path.dirname(tf))
            with open(tf, "r", encoding="utf-8") as fh:
                for line in fh:
                    t = json.loads(line)
                    shard_walls[t["method"]][sh] = t["wall_s"]
    walls = {m: max(v.values()) for m, v in shard_walls.items() if v}
    return recs, walls


def load_v3_subset(v3_root, model_tag, id_set):
    recs = defaultdict(dict)
    for job in sorted(glob.glob(os.path.join(v3_root, f"{model_tag}-test-*"))):
        for f in sorted(glob.glob(os.path.join(job, "shard*", "*.jsonl.gz"))):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r["id"] in id_set:
                        recs[r["method"]][r["id"]] = r
    return recs


def total_tok(r):
    return r["gen_tokens"] + r["probe_tokens"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("model")
    ap.add_argument("--tasks", default=os.path.join(HERE, "data", "agent_test_v4.jsonl"))
    ap.add_argument("--v3-root", default="")
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--fig", default="")
    a = ap.parse_args()

    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(a.tasks, "r", encoding="utf-8")}
    recs, walls = load_v4_results(a.root, a.model)
    ids = sorted(set(tasks.keys()).intersection(*[set(recs[m].keys()) for m in recs]))
    assert ids, "No overlapping IDs between tasks and results"

    methods = ["agent_vanilla"] + sorted(m for m in recs if m != "agent_vanilla")
    C = {m: {i: int(grader_v3.is_correct(tasks[i], recs[m][i]["answer"])) for i in ids} for m in methods}

    rows, pvals = {}, {}
    van_tok = sum(total_tok(recs["agent_vanilla"][i]) for i in ids) / len(ids)
    van_wall = walls.get("agent_vanilla")

    for m in methods:
        c = [C[m][i] for i in ids]
        items = [recs[m][i] for i in ids]
        tok = sum(total_tok(r) for r in items) / len(items)
        turns = sum(r["turns"] for r in items) / len(items)
        t_calls = sum(r["tool_calls"] for r in items)
        t_ok = sum(r["tool_ok"] for r in items)
        t_err = sum(r["tool_errors"] for r in items)
        used_tool_pct = 100.0 * sum(r["tool_calls"] > 0 for r in items) / len(items)
        had_err_items = [r for r in items if r["tool_errors"] > 0]
        repaired_ok = sum(C[m][r["id"]] for r in had_err_items)
        early_exit_items = sum(
            any(tl.get("exit") in ("probe_conf", "probe_agree", "loop") for tl in r.get("turn_logs", []))
            for r in items
        )

        x = dict(
            n=len(ids),
            acc=100.0 * sum(c) / len(c),
            ci=boot_ci(c),
            mean_tok=tok,
            tok_ratio=tok / van_tok,
            wall_s=walls.get(m),
            wall_ratio=(walls[m] / van_wall) if (m in walls and van_wall) else None,
            mean_turns=turns,
            used_tool_pct=used_tool_pct,
            mean_tool_calls=t_calls / len(items),
            tool_exec_ok_pct=(100.0 * t_ok / t_calls) if t_calls else 0.0,
            err_items=len(had_err_items),
            err_repaired_acc=(100.0 * repaired_ok / len(had_err_items)) if had_err_items else 0.0,
            early_exit_item_pct=100.0 * early_exit_items / len(items),
            mean_probes=sum(r["n_probe"] for r in items) / len(items),
            errors=sum(str(r["exit"]).startswith("error:") for r in items),
        )
        if m != "agent_vanilla":
            d = paired_ci(c, [C["agent_vanilla"][i] for i in ids])
            w = sum(C[m][i] > C["agent_vanilla"][i] for i in ids)
            l_ = sum(C[m][i] < C["agent_vanilla"][i] for i in ids)
            pvals[m] = mcnemar(w, l_)
            x.update(delta=d, wl=(w, l_), noninf=d[1] >= -a.margin)
        rows[m] = x

    order = sorted(pvals, key=pvals.get)
    k, run = len(order), 0.0
    for j, m in enumerate(order):
        run = max(run, min(1.0, (k - j) * pvals[m]))
        rows[m]["p_holm"] = run

    # Stratified breakdown
    strata_order = ["MATH-L3", "MATH-L4", "MATH-L5", "GSM8K"]
    by_stratum = {}
    for st in strata_order:
        sub = [i for i in ids if tasks[i].get("stratum") == st]
        if not sub:
            continue
        by_stratum[st] = {"n": len(sub)}
        for m in methods:
            by_stratum[st][m] = dict(
                acc=100.0 * sum(C[m][i] for i in sub) / len(sub),
                mean_tok=sum(total_tok(recs[m][i]) for i in sub) / len(sub),
                mean_tools=sum(recs[m][i]["tool_calls"] for i in sub) / len(sub),
            )

    # Optional paired comparison against single-turn v3 on the exact same IDs
    v3_cmp = {}
    if a.v3_root and os.path.isdir(a.v3_root):
        v3_recs = load_v3_subset(a.v3_root, a.model, set(ids))
        for vm in sorted(v3_recs.keys()):
            if len(v3_recs[vm]) != len(ids):
                continue
            vc = [int(grader_v3.is_correct(tasks[i], v3_recs[vm][i]["answer"])) for i in ids]
            vtok = sum(total_tok(v3_recs[vm][i]) for i in ids) / len(ids)
            entry = dict(acc=100.0 * sum(vc) / len(vc), ci=boot_ci(vc), mean_tok=vtok, vs_agent={})
            for am in methods:
                ac = [C[am][i] for i in ids]
                d = paired_ci(ac, vc)
                w = sum(ac[idx] > vc[idx] for idx in range(len(ids)))
                l_ = sum(ac[idx] < vc[idx] for idx in range(len(ids)))
                entry["vs_agent"][am] = dict(delta=d, wl=(w, l_), p=mcnemar(w, l_))
            v3_cmp[vm] = entry

    lines = [
        f"## {a.model} — v4 Multi-turn Code-Interpreter Reasoning Agent (n={len(ids)})",
        "",
        f"| Method | Acc % (95% CI) | Δ vs agent_vanilla | W/L | p (Holm) | Non-inf (≥−{a.margin:.1f}) | Mean tok | tok ratio | wall ratio | Turns | Tool % | Tool ok % | Errors |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        x = rows[m]
        wr = f"{x['wall_ratio']:.2f}×" if x["wall_ratio"] is not None else "–"
        if m == "agent_vanilla":
            lines.append(
                f"| `{m}` | {x['acc']:.1f} ({x['ci'][0]:.1f}–{x['ci'][1]:.1f}) | ref | | | | {x['mean_tok']:.0f} | 1.00× | 1.00× | "
                f"{x['mean_turns']:.2f} | {x['used_tool_pct']:.1f}% | {x['tool_exec_ok_pct']:.1f}% | {x['errors']} |"
            )
        else:
            d = x["delta"]
            lines.append(
                f"| `{m}` | {x['acc']:.1f} ({x['ci'][0]:.1f}–{x['ci'][1]:.1f}) | {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] | "
                f"+{x['wl'][0]}/−{x['wl'][1]} | {x['p_holm']:.3g} | {'yes' if x['noninf'] else 'no'} | {x['mean_tok']:.0f} | "
                f"{x['tok_ratio']:.2f}× | {wr} | {x['mean_turns']:.2f} | {x['used_tool_pct']:.1f}% | {x['tool_exec_ok_pct']:.1f}% | {x['errors']} |"
            )

    lines += ["", "### Stratified breakdown (MATH Levels 3–5 & GSM8K)", "", "| Stratum (n) | " + " | ".join(f"`{m}` Acc / Tok (tools)" for m in methods) + " |", "|---|" + "---:|" * len(methods)]
    for st, d in by_stratum.items():
        cells = [f"{d[m]['acc']:.1f}% / {d[m]['mean_tok']:.0f} ({d[m]['mean_tools']:.2f})" for m in methods]
        lines.append(f"| {st} ({d['n']}) | " + " | ".join(cells) + " |")

    if v3_cmp:
        lines += ["", "### Paired comparison vs. single-turn v3 on the exact same IDs", "", "| Single-turn v3 | v3 Acc / Tok | vs `agent_vanilla` Δ (W/L, p) | vs `agent_ours` Δ (W/L, p) |", "|---|---:|---:|---:|"]
        ours_m = [m for m in methods if m.startswith("agent_ours")][0]
        for vm in ["vanilla", "nowait", "deer"] + [k for k in v3_cmp if k.startswith("ours:")]:
            if vm not in v3_cmp:
                continue
            ve = v3_cmp[vm]
            dv = ve["vs_agent"]["agent_vanilla"]
            do = ve["vs_agent"][ours_m]
            lines.append(
                f"| `{vm}` | {ve['acc']:.1f}% / {ve['mean_tok']:.0f} | "
                f"{dv['delta'][0]:+.1f} (+{dv['wl'][0]}/−{dv['wl'][1]}, p={dv['p']:.3g}) | "
                f"{do['delta'][0]:+.1f} (+{do['wl'][0]}/−{do['wl'][1]}, p={do['p']:.3g}) |"
            )

    md = "\n".join(lines) + "\n"
    print(md)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(md)
        with open(a.out.replace(".md", ".json"), "w", encoding="utf-8") as f:
            json.dump(dict(model=a.model, rows=rows, by_stratum=by_stratum, v3_cmp=v3_cmp, walls=walls), f, indent=1, default=list)

    if a.fig:
        os.makedirs(os.path.dirname(os.path.abspath(a.fig)), exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=180)
        xs = np.arange(len(methods))
        accs = [rows[m]["acc"] for m in methods]
        tok_r = [rows[m]["tok_ratio"] for m in methods]
        wall_r = [rows[m]["wall_ratio"] if rows[m]["wall_ratio"] is not None else 0.0 for m in methods]
        axes[0].bar(xs, accs, color=["#4C566A", "#2E86AB", "#1B9E77"][:len(methods)], width=0.55)
        for i, v in enumerate(accs):
            axes[0].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontweight="bold")
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels(methods)
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_ylim(0, 105)
        axes[0].set_title(f"{a.model} — Multi-turn Agent Accuracy (n={len(ids)})")

        w = 0.34
        axes[1].bar(xs - w / 2, tok_r, width=w, color="#2E86AB", label="Token ratio")
        axes[1].bar(xs + w / 2, wall_r, width=w, color="#1B9E77", label="Wall-clock ratio")
        axes[1].axhline(1.0, color="#4C566A", ls="--", lw=1.0)
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels(methods)
        axes[1].set_ylabel("Ratio vs. agent_vanilla (lower is better)")
        axes[1].set_title(f"{a.model} — Agent Cost Reduction")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(a.fig, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
