"""Build a self-contained Kaggle notebook (code + data embedded) for the v2 benchmark.
Usage: python3 build_kaggle_notebook.py <limit> <slug>
  limit=0 -> full run; limit>0 -> smoke test with that many items per shard."""
import base64, gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
slug = sys.argv[2] if len(sys.argv) > 2 else "reasoning-slm-v2-benchmark"
FILES = ["common.py", "worker.py", "latency.py", "data/tasks_v2.jsonl"]
blob = {f: base64.b64encode(gzip.compress(open(os.path.join(HERE, f), "rb").read(), 9)).decode() for f in FILES}
MODELS = ["Qwen/Qwen2.5-Coder-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]

cells = []
cells.append("""import os, sys, subprocess, time
if os.environ.get("SLM_POT_TRUSTED_LOCAL") != "1":
    raise RuntimeError("PoT executes generated code with notebook permissions. Only in an isolated, disposable environment, set SLM_POT_TRUSTED_LOCAL=1 before running this notebook.")
os.environ["PYTHONUNBUFFERED"] = "1"; os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
t0 = time.time()
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "vllm==0.28.0"])
# torchaudio preinstalled on the image is built for a different CUDA than the torch pulled in by vLLM, and
# transformers imports it eagerly -> remove it (not needed for text-only models).
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchaudio"])
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "gpus", torch.cuda.device_count(), f"install {time.time()-t0:.0f}s")
for i in range(torch.cuda.device_count()): print(i, torch.cuda.get_device_name(i))
subprocess.check_call([sys.executable, "-c", "import vllm, transformers; from vllm import LLM, SamplingParams; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"])""")
cells.append("import base64, gzip, os\nBLOB = " + json.dumps(blob) + """
W = "/kaggle/working/v2"
for f, b in BLOB.items():
    p = os.path.join(W, f); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(gzip.decompress(base64.b64decode(b)))
print(os.listdir(W), sum(1 for _ in open(W + "/data/tasks_v2.jsonl")), "tasks")""")
cells.append(f"""import subprocess, os, sys, time, torch
W = "/kaggle/working/v2"; R = "/kaggle/working/results_v2"; LIMIT = {limit}
MODELS = {MODELS!r}
NG = max(1, torch.cuda.device_count())
def tail(p, n=25):
    try: print("".join(open(p).readlines()[-n:]))
    except Exception as e: print("no log", e)
for m in MODELS:
    tag = m.split("/")[-1]; t0 = time.time(); procs = []
    for s in range(NG):
        out = f"{{R}}/{{tag}}/shard{{s}}"; os.makedirs(out, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
        cmd = [sys.executable, f"{{W}}/worker.py", "--model", m, "--tasks", f"{{W}}/data/tasks_v2.jsonl", "--out", out,
               "--shard", str(s), "--nshards", str(NG), "--limit", str(LIMIT)]
        procs.append((subprocess.Popen(cmd, env=env, stdout=open(out + "/log.txt", "w"), stderr=subprocess.STDOUT), out))
    while any(p.poll() is None for p, _ in procs):
        time.sleep(120)
        print(f"[{{tag}}] {{(time.time()-t0)/60:.0f}} min", [open(o + "/log.txt").read().count("tok/s") for _, o in procs], flush=True)
    for p, o in procs:
        print("=====", o, "exit", p.returncode); tail(o + "/log.txt", 15 if p.returncode == 0 else 80)
    # batch-size-1 latency on one GPU
    out = f"{{R}}/{{tag}}/latency"; os.makedirs(out, exist_ok=True)
    r = subprocess.run([sys.executable, f"{{W}}/latency.py", "--model", m, "--tasks", f"{{W}}/data/tasks_v2.jsonl", "--out", out,
                        "--n", "12" if LIMIT else "40"], env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), capture_output=True, text=True)
    open(out + "/log.txt", "w").write(r.stdout + r.stderr); print(r.stdout[-1500:] if r.returncode == 0 else r.stderr[-4000:])
    print(f"[{{tag}}] finished in {{(time.time()-t0)/60:.1f}} min", flush=True)""")
cells.append("""import subprocess
subprocess.run("cd /kaggle/working && tar czf results_v2.tar.gz results_v2 v2/common.py v2/worker.py v2/latency.py && ls -la", shell=True)""")

nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c} for c in cells],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
kdir = os.path.join(HERE, "kaggle", slug)
os.makedirs(kdir, exist_ok=True)
json.dump(nb, open(os.path.join(kdir, "notebook.ipynb"), "w"))
meta = {"id": f"hoang1711/{slug}", "title": slug.replace("-", " ").title(), "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [], "kernel_sources": [], "competition_sources": [], "model_sources": [],
        "machine_shape": "NvidiaTeslaT4"}
json.dump(meta, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=2)
print("wrote", kdir, "limit", limit)
