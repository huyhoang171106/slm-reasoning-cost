"""Build a self-contained Kaggle notebook for v4 Multi-turn Code-Interpreter Reasoning Agent.

Usage:
  python build_kaggle_v4.py <stage> <slug> [model=qwen3|r1] [owner=<kaggle_user>]

Stages:
  smoke   12 stratified items (3 per stratum), all 3 agent methods (~10-15 min on 2xT4)
  test    200 stratified items (150 MATH L3-5 + 50 GSM8K), all 3 agent methods in one session (~1.5-2.5 h on 2xT4)
"""
import base64
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V3_DIR = os.path.abspath(os.path.join(HERE, "..", "v3"))

stage = sys.argv[1]
slug = sys.argv[2]
opt = dict(a.split("=", 1) for a in sys.argv[3:])
owner = opt.get("owner", "anphmththi")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", owner):
    raise SystemExit("owner must be a Kaggle username, not a URL or path")

model_key = opt.get("model", "qwen3")
QWEN3 = "Qwen/Qwen3-1.7B"
R1 = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
MODEL = {"qwen3": QWEN3, "r1": R1}[model_key]
TAG = MODEL.split("/")[-1]
OURS_METHOD = "agent_ours:D" if model_key == "qwen3" else "agent_ours:A"
THINK_CLOSE = 1 if model_key == "qwen3" else 0
METHODS = f"agent_vanilla,agent_nowait,{OURS_METHOD}"

# Self-contained bundle: v4 files + shared v3 grader/driver/analyze helpers
BUNDLE_SOURCES = {
    "engine_v4.py": os.path.join(HERE, "engine_v4.py"),
    "tool_python.py": os.path.join(HERE, "tool_python.py"),
    "analyze_v4.py": os.path.join(HERE, "analyze_v4.py"),
    "grader_v3.py": os.path.join(V3_DIR, "grader_v3.py"),
    "analyze_v3.py": os.path.join(V3_DIR, "analyze_v3.py"),
    "kaggle_driver.py": os.path.join(V3_DIR, "kaggle_driver.py"),
    "data/agent_smoke_v4.jsonl": os.path.join(HERE, "data", "agent_smoke_v4.jsonl"),
    "data/agent_test_v4.jsonl": os.path.join(HERE, "data", "agent_test_v4.jsonl"),
}

# Patch kaggle_driver.py copy inside bundle so it invokes engine_v4.py instead of engine_v3.py
blob = {}
for rel, src in BUNDLE_SOURCES.items():
    raw = open(src, "rb").read()
    if rel == "kaggle_driver.py":
        raw = raw.replace(b'"engine_v3.py"', b'"engine_v4.py"')
    blob[rel] = base64.b64encode(gzip.compress(raw, 9)).decode()

W, R = "/kaggle/working/v4", "/kaggle/working/results_v4"
if stage == "smoke":
    tasks_file = f"{W}/data/agent_smoke_v4.jsonl"
    plan = [
        dict(
            name=f"{TAG}-agent-smoke",
            model=MODEL,
            tasks=tasks_file,
            out=f"{R}/{TAG}-agent-smoke",
            timeout_min=45,
            args=dict(
                methods=METHODS,
                max_turns=4,
                turn_budget=3072,
                total_budget=8192,
                action_tokens=512,
                think_close=THINK_CLOSE,
            ),
        )
    ]
elif stage == "test":
    tasks_file = f"{W}/data/agent_test_v4.jsonl"
    plan = [
        dict(
            name=f"{TAG}-agent-test",
            model=MODEL,
            tasks=tasks_file,
            out=f"{R}/{TAG}-agent-test",
            timeout_min=540,
            args=dict(
                methods=METHODS,
                max_turns=4,
                turn_budget=3072,
                total_budget=8192,
                action_tokens=512,
                think_close=THINK_CLOSE,
            ),
        )
    ]
else:
    raise SystemExit("stage must be smoke or test")

cells = []
cells.append(
    """import os, sys, subprocess, time
os.environ["PYTHONUNBUFFERED"] = "1"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
t0 = time.time()
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm==0.28.0", "math-verify==0.9.0", "sympy"])
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"])
import torch
print("torch", torch.__version__, "gpus", torch.cuda.device_count(), f"install {time.time()-t0:.0f}s")
subprocess.check_call([sys.executable, "-c", "import vllm, transformers, sympy; print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'sympy', sympy.__version__)"])
subprocess.run("nvidia-smi", shell=True)"""
)

cells.append(
    "import base64, gzip, os\nBLOB = "
    + json.dumps(blob)
    + f"""
W = "{W}"
for f, b in BLOB.items():
    p = os.path.join(W, f); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(gzip.decompress(base64.b64decode(b)))
print("extracted:", sorted(os.listdir(W)))"""
)

cells.append(
    f"""import json, os, subprocess, sys
PLAN = {json.dumps(plan, indent=1)}
json.dump(PLAN, open("{W}/plan.json", "w"))
env = dict(os.environ, DEADLINE_EPOCH=str(t0 + 11.2 * 3600), MIN_START_S="600", DRIVER_LOG="/kaggle/working/driver_v4.log")
subprocess.run([sys.executable, "{W}/kaggle_driver.py", "{W}/plan.json"], env=env)"""
)

cells.append(
    f"""import subprocess, sys
r = subprocess.run([sys.executable, "{W}/analyze_v4.py", "{R}", "{TAG}", "--tasks", "{tasks_file}", "--out", "/kaggle/working/v4_summary.md"],
                   capture_output=True, text=True, timeout=600)
print(r.stdout[-20000:], r.stderr[-3000:])
subprocess.run("cd /kaggle/working && tar czf results_v4.tar.gz results_v4 v4_summary.md v4_summary.json driver_v4.log && du -sh results_v4 results_v4.tar.gz", shell=True)"""
)

nb = {
    "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c} for c in cells],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

kdir = os.path.join(HERE, "kaggle", slug)
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, "notebook.ipynb"), "w", encoding="utf-8"))
meta = {
    "id": f"{owner}/{slug}",
    "title": slug.replace("-", " ").title(),
    "code_file": "notebook.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "machine_shape": "NvidiaTeslaT4",
}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w", encoding="utf-8"), indent=2)
print("wrote", kdir, "model", MODEL, "stage", stage, "methods", METHODS)
