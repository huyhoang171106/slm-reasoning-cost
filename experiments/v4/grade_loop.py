"""Grade a v4 eval file with the v3 grader and report accuracy / cost, per depth.

v4 eval rows look like {"id": ..., "out": <full decoded text>, "depth": T, "sec": s}.
Grading uses `grader_v3.is_correct` after `final_answer_text`, i.e. the exact same extraction and
math-verify path that produced the v3 numbers. That is deliberate: a v4/v3 comparison must not
introduce a second grader.

Usage:
  python grade_loop.py eval-T1.jsonl eval-T2.jsonl eval-T3.jsonl --tasks data/test_small_v3.jsonl
  python grade_loop.py eval-T2.jsonl --sec-of eval-T1.jsonl     # wall ratio against a reference run
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
V3 = os.path.join(HERE, "..", "v3")
sys.path.insert(0, V3)
from grader_v3 import final_answer_text, is_correct  # noqa: E402


def load_tasks(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(path)}


def grade(path, tasks):
    rows = [json.loads(l) for l in open(path)]
    hit, sec, n = 0, 0.0, 0
    empties = 0
    per = {}
    for r in rows:
        t = tasks[r["id"]]
        ans = final_answer_text(t, r["out"])
        if ans is None:
            empties += 1
        ok = is_correct(t, ans)
        hit += ok
        n += 1
        sec += r.get("sec", 0.0)
        d = t["dataset"]
        h, c = per.get(d, (0, 0))
        per[d] = (h + ok, c + 1)
    return dict(path=os.path.basename(path), n=n, acc=100.0 * hit / max(n, 1), sec=sec,
                sec_per_item=sec / max(n, 1), parse_fail=empties,
                per_dataset={k: f"{h}/{c} ({100*h/max(c,1):.1f}%)" for k, (h, c) in sorted(per.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tasks", default=os.path.join(V3, "data", "test_small_v3.jsonl"))
    ap.add_argument("--sec-of", default=None, help="reference file for wall-clock ratios")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tasks = load_tasks(a.tasks)
    res = [grade(f, tasks) for f in a.files]
    ref = None
    if a.sec_of:
        ref = grade(a.sec_of, tasks)
    elif res:
        ref = min(res, key=lambda r: r["sec_per_item"])  # fastest run is the reference

    w = max(len(r["path"]) for r in res) + 2
    print(f"{'file':<{w}} {'n':>4} {'acc %':>7} {'sec/item':>9} {'wall x':>7} {'parse_fail':>10}")
    for r in res:
        ratio = r["sec_per_item"] / ref["sec_per_item"] if ref and ref["sec_per_item"] else float("nan")
        print(f"{r['path']:<{w}} {r['n']:>4} {r['acc']:>7.1f} {r['sec_per_item']:>9.1f} {ratio:>7.2f} "
              f"{r['parse_fail']:>10}")
    print()
    for r in res:
        print(r["path"], r["per_dataset"])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)
        print("wrote", a.out)
    if len(res) > 1 and ref:
        print("\nNOTE: wall x is measured under HF + static batching, not vLLM continuous batching.")
        print("It is comparable across v4 depths, not against the v3 wall-clock table.")


if __name__ == "__main__":
    main()
