"""Build a self-contained Kaggle notebook for v3. Usage: python3 build_kaggle_v3.py <stage> <slug>
stage: smoke | dev | test"""
import base64, gzip, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
stage = sys.argv[1]
slug = sys.argv[2]
opt = dict(a.split("=", 1) for a in sys.argv[3:])  # test: model=qwen3|r1 chunks=MATH-A,GSM8K300 [report=results_dev/report.json]
owner = opt.get("owner", "hoang1711")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", owner):
    raise SystemExit("owner must be a Kaggle username, not a URL or path")
FILES = ["grader_v3.py", "engine_v3.py", "kaggle_driver.py", "quick_eval.py", "analyze_v3.py", "data/test_v3.jsonl",
         "data/dev_v3.jsonl", "data/sysbench_v3.jsonl"]
if stage == "test":
    FILES += [f"data/test_{c}.jsonl" for c in opt["chunks"].split(",")]
blob = {f: base64.b64encode(gzip.compress(open(os.path.join(HERE, f), "rb").read(), 9)).decode() for f in FILES}
W, R = "/kaggle/working/v3", "/kaggle/working/results_v3"
DEV, TEST, SYS = f"{W}/data/dev_v3.jsonl", f"{W}/data/test_v3.jsonl", f"{W}/data/sysbench_v3.jsonl"
QWEN3, R1, Q35 = "Qwen/Qwen3-1.7B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", "Qwen/Qwen3.5-2B"
ALL = "vanilla,nowait,deer,ours:A,ours:B,ours:C,ours:D"
PRIOR_DS = []  # Kaggle datasets with results carried over from an earlier run (tarballs relative to /kaggle/working)


def tag(m):
    return m.split("/")[-1]


if stage == "smoke":
    plan = []
    for m in [QWEN3, R1]:
        plan.append(dict(name=f"{tag(m)}-methods", model=m, tasks=DEV, out=f"{R}/{tag(m)}-methods", timeout_min=40,
                         args=dict(methods=ALL + ",samples", limit=3, budget=4096, k=2)))
    # system configs (tiny): eager vs cuda graphs, prefix caching, fp8 kv, TP=2
    for name, a in [("eager1-apc0", dict(eager=1, apc=0, priority=0)), ("eager0-apc1", dict(eager=0, apc=1)),
                    ("eager0-apc1-fp8kv", dict(eager=0, apc=1, kv_fp8=1))]:
        plan.append(dict(name=f"sys-{name}", model=QWEN3, tasks=DEV, out=f"{R}/sys-{name}", nshards=1, timeout_min=20,
                         args=dict(methods="vanilla", limit=16, budget=2048) | a))
    plan.append(dict(name="sys-tp2", model=QWEN3, tasks=DEV, out=f"{R}/sys-tp2", tp=2, timeout_min=20,
                     args=dict(methods="vanilla", limit=16, budget=2048)))
    plan.append(dict(name=f"{tag(Q35)}-try", model=Q35, tasks=DEV, out=f"{R}/{tag(Q35)}-try", timeout_min=25,
                     args=dict(methods="vanilla,deer", limit=3, budget=4096, apc=0)))
    evals = [DEV]
elif stage == "dev":
    plan = []
    for m, tmin in [(QWEN3, 130), (R1, 100), (Q35, 130)]:
        plan.append(dict(name=f"{tag(m)}-dev", model=m, tasks=DEV, out=f"{R}/{tag(m)}-dev", timeout_min=tmin,
                         args=dict(methods=ALL, budget=8192)))
    # system benchmark: vanilla, 256 GSM8K-train problems, budget 3072, one GPU per config, two configs in parallel
    sysconf = [("Qwen3", QWEN3, "eager1-apc0-prio0", dict(eager=1, apc=0, priority=0)),
               ("Qwen3", QWEN3, "eager0-apc0-prio0", dict(eager=0, apc=0, priority=0)),
               ("Qwen3", QWEN3, "eager0-apc1-prio1", dict(eager=0, apc=1, priority=1)),
               ("Qwen3", QWEN3, "eager0-apc1-prio1-seqs64", dict(eager=0, apc=1, priority=1, max_num_seqs=64)),
               ("R1", R1, "eager1-apc0-prio0", dict(eager=1, apc=0, priority=0)),
               ("R1", R1, "eager0-apc1-prio1", dict(eager=0, apc=1, priority=1))]
    for gi, (short, m, name, a) in enumerate(sysconf):
        plan.append(dict(name=f"sys-{short}-{name}", model=m, tasks=SYS, out=f"{R}/sys-{short}-{name}", nshards=1,
                         group=f"sys{gi // 2}", timeout_min=30, args=dict(methods="vanilla", budget=3072) | a))
    evals = [DEV, SYS]
elif stage == "dev2":
    # resume of the dev run that hit the 12 h limit on 2026-11-03 (only Qwen3 vanilla x2 + nowait shard0 finished).
    # Same engine settings as dev for every method job (comparability with the finished files); finished method files
    # are re-uploaded below and skipped by engine_v3. Short system benchmark first so it cannot be starved.
    plan = []
    sysconf = [("Qwen3", QWEN3, "base", {}), ("Qwen3", QWEN3, "noreqseed", dict(req_seed=0)),
               ("Qwen3", QWEN3, "eager1", dict(eager=1)), ("Qwen3", QWEN3, "seqs32", dict(max_num_seqs=32)),
               ("R1", R1, "base", {}), ("R1", R1, "noreqseed", dict(req_seed=0))]
    for gi, (short, m, name, a) in enumerate(sysconf):
        plan.append(dict(name=f"sys2-{short}-{name}", model=m, tasks=SYS, out=f"{R}/sys2-{short}-{name}", nshards=1,
                         group=f"sys{gi // 2}", timeout_min=18, args=dict(methods="vanilla", budget=2048, limit=64) | a))
    for m, tmin in [(QWEN3, 270), (R1, 330), (Q35, 330)]:
        plan.append(dict(name=f"{tag(m)}-dev", model=m, tasks=DEV, out=f"{R}/{tag(m)}-dev", timeout_min=tmin,
                         args=dict(methods=ALL, budget=8192)))
    evals = [DEV, SYS]
    # finished Qwen3 files live in the private dataset hoang1711/reasoning-v3-prior (kernel source must be < 1 MB)
    PRIOR_DS.append("hoang1711/reasoning-v3-prior")
elif stage == "devfix":
    # Amendment 1: Qwen3 deer/ours re-run with the official DEER-Qwen3 exit rule (--think_close 1)
    plan = [dict(name="Qwen3-1.7B-devfix", model=QWEN3, tasks=DEV, out=f"{R}/Qwen3-1.7B-devfix", timeout_min=400,
                 args=dict(methods="deer,ours:A,ours:B,ours:C,ours:D", budget=8192, think_close=1))]
    evals = [DEV]
elif stage == "ablation":
    # Single-factor ablation on Qwen3 dev 300: toggle min_gap=96, lam=0.90, agree=3 independently vs deer baseline
    plan = [dict(name="Qwen3-1.7B-ablation", model=QWEN3, tasks=DEV, out=f"{R}/Qwen3-1.7B-ablation", timeout_min=300,
                 args=dict(methods="deer,ours:gap96,ours:lam90,ours:agree3", budget=8192, think_close=1))]
    evals = [DEV]
elif stage == "test":
    # docs/preregistration_v3.md: vanilla, nowait, deer, ours:<dev-selected>; all 4 methods per chunk in one
    # kernel (wall ratios within one session); dev settings unchanged
    sys.path.insert(0, HERE)
    from analyze_v3 import select
    model = {"qwen3": QWEN3, "r1": R1}[opt["model"]]
    reps = json.load(open(os.path.join(HERE, opt.get("report", "results_dev/report.json"))))
    rep = [r for r in reps if r["job"] == f"{tag(model)}-dev"]
    assert rep, f"no dev report for {model}"
    sel = select(rep[0])
    print(f"dev-selected for {tag(model)}: {sel} (pre-registered rule)")
    plan = []
    for c in opt["chunks"].split(","):
        plan.append(dict(name=f"{tag(model)}-test-{c}", model=model, tasks=f"{W}/data/test_{c}.jsonl",
                         out=f"{R}/{tag(model)}-test-{c}", timeout_min=660,
                         args=dict(methods=f"vanilla,{sel},deer,nowait", budget=8192) |
                         (dict(think_close=1) if model == QWEN3 else {})))  # Amendment 1
    evals = [f"{W}/data/test_{c}.jsonl" for c in opt["chunks"].split(",")]
else:
    raise SystemExit("unknown stage")

cells = []
cells.append("""import os, sys, subprocess, time
os.environ["PYTHONUNBUFFERED"] = "1"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
t0 = time.time()
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm==0.28.0", "math-verify==0.9.0"])
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"])
import torch
print("torch", torch.__version__, "gpus", torch.cuda.device_count(), f"install {time.time()-t0:.0f}s")
subprocess.check_call([sys.executable, "-c", "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"])
subprocess.run("nvidia-smi", shell=True)""")
cells.append("import base64, gzip, os\nBLOB = " + json.dumps(blob) + f"""
W = "{W}"
for f, b in BLOB.items():
    p = os.path.join(W, f); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(gzip.decompress(base64.b64decode(b)))
print(sorted(os.listdir(W)))
import glob, subprocess
PRIOR_DS = """ + json.dumps(PRIOR_DS) + """
import shutil
tars = sorted(glob.glob("/kaggle/input/**/*.tar.gz", recursive=True))
dirs = sorted(d for d in glob.glob("/kaggle/input/**/results_v3", recursive=True) if os.path.isdir(d))
print("prior tarballs:", tars, "prior dirs (auto-extracted):", dirs)
assert not PRIOR_DS or tars or dirs, "prior dataset not mounted"
for t in tars:
    subprocess.check_call(["tar", "xzf", t, "-C", "/kaggle/working"])
for d in dirs:
    shutil.copytree(d, "/kaggle/working/results_v3", dirs_exist_ok=True)
# Kaggle auto-extracts dataset archives and also gunzips *.jsonl.gz -> re-gzip so engine_v3 skips finished methods
for f in glob.glob("/kaggle/working/results_v3/**/*.jsonl", recursive=True):
    if os.path.basename(f) != "timings.jsonl" and not os.path.exists(f + ".gz"):
        with open(f, "rb") as a, gzip.open(f + ".gz", "wb") as b:
            shutil.copyfileobj(a, b)
        os.remove(f)
n_prior = len(glob.glob("/kaggle/working/results_v3/**/*.jsonl.gz", recursive=True))
print("prior method files:", n_prior)
assert not PRIOR_DS or n_prior >= 3, "expected >= 3 finished method files from the prior dataset"
print(subprocess.run("find /kaggle/working/results_v3 -type f | sort", shell=True, capture_output=True, text=True).stdout)""")
cells.append(f"""import json, subprocess, sys
PLAN = {json.dumps(plan, indent=1)}
json.dump(PLAN, open("{W}/plan.json", "w"))
env = dict(os.environ, DEADLINE_EPOCH=str(t0 + 11.3 * 3600), MIN_START_S="900", DRIVER_LOG="/kaggle/working/driver.log")
subprocess.run([sys.executable, "{W}/kaggle_driver.py", "{W}/plan.json"], env=env)""")
cells.append(f"""import subprocess, sys
r = subprocess.run([sys.executable, "{W}/quick_eval.py", "{R}"] + {evals!r}, capture_output=True, text=True, timeout=900)
print(r.stdout[-20000:], r.stderr[-3000:])
open("/kaggle/working/quick_eval.md", "w").write(r.stdout)
if "{stage}" in ("dev", "dev2"):  # (devfix/test: analysed locally after download)
    r = subprocess.run([sys.executable, "{W}/analyze_v3.py", "{R}", "{DEV}", "--select-dev", "--out", "/kaggle/working/analysis_dev"],
                       capture_output=True, text=True, timeout=900)
    print(r.stdout[-30000:], r.stderr[-3000:])
subprocess.run("cd /kaggle/working && tar czf results_v3.tar.gz results_v3 v3/*.py && du -sh results_v3 results_v3.tar.gz", shell=True)""")

nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c} for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
kdir = os.path.join(HERE, "kaggle", slug)
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, "notebook.ipynb"), "w"))
meta = {"id": f"{owner}/{slug}", "title": slug.replace("-", " ").title(), "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": PRIOR_DS, "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=2)
print("wrote", kdir, "jobs", len(plan))
