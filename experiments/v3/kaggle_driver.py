"""Runs a list of jobs (JSON plan) on a Kaggle 2xT4 box. Each job: one model, data-parallel over GPUs (one engine per GPU)
or tensor-parallel (tp=2). Logs go to <out>/shard*/log.txt; driver log to $DRIVER_LOG (default /kaggle/working/driver.log).

Robustness (after the 2026-11-02 dev run, where a killed job left vLLM EngineCore children holding the GPUs and every
later job failed at startup):
- every shard runs in its own process group; timeout -> SIGTERM then SIGKILL to the whole group, then wait
- before each job, wait until the GPUs it needs are (almost) free; skip the job if they never free up
- global deadline (env DEADLINE_EPOCH): a job is not started with < MIN_START_S left and is killed at the deadline
  (each method is written to disk when it finishes, so only the in-progress method is lost)"""
import json, os, re, signal, subprocess, sys, time

W = os.path.dirname(os.path.abspath(__file__))
DEADLINE = float(os.environ.get("DEADLINE_EPOCH", "inf"))
MIN_START_S = float(os.environ.get("MIN_START_S", "900"))
STATUS_S = float(os.environ.get("STATUS_S", "60"))          # one status line per shard every STATUS_S
HANG_LOG_S = float(os.environ.get("HANG_LOG_S", "900"))     # shard log not growing (heartbeat is 60 s) -> hung -> kill
HANG_REQ_S = float(os.environ.get("HANG_REQ_S", "2400"))    # no request finished for this long -> stalled -> kill
NOISE = re.compile(r"it/s\]|s/it\]|Capturing CUDA|Loading safetensors|\r")
LOGF = open(os.environ.get("DRIVER_LOG", "/kaggle/working/driver.log"), "a")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    LOGF.write(line + "\n")
    LOGF.flush()


def read_tail(p, nbytes=65536):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode(errors="replace")
    except Exception:
        return ""


def tail(p, n):
    """last n log lines without progress-bar noise (keeps the notebook log small enough to stream)"""
    lines = [l for l in read_tail(p, 400000).splitlines() if l.strip() and not NOISE.search(l)]
    return "\n".join(l[:400] for l in lines[-n:])


def shard_status(p):
    """(short status string, req_done or None) from the newest heartbeat + vLLM stats lines of a shard log"""
    txt = read_tail(p)
    hb = [l for l in txt.splitlines() if l.startswith("[HB ")]
    st = [l for l in txt.splitlines() if "Avg generation throughput" in l]
    parts, req = [], None
    if hb:
        h = hb[-1]
        parts.append(h[h.find("]") + 2:])
        m = re.search(r"req_done=(\d+)", h)
        req = int(m.group(1)) if m else None
    else:
        done = [l for l in txt.splitlines() if " wall=" in l or "engine ready" in l or "START" in l]
        parts.append(done[-1][:160] if done else "(starting)")
    if st:
        l = st[-1]
        g = lambda k: (re.search(k + r":\s*([\d.]+)", l) or [None, "?"])[1]
        parts.append(f"vllm gen={g('Avg generation throughput')}tok/s run={g('Running')} wait={g('Waiting')} "
                     f"kv={g('GPU KV cache usage')}%" + (f" preempt={g('Preempted')}" if "Preempt" in l else ""))
    return " | ".join(parts), req


def gpu_line():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,clocks.sm,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        return " ".join("gpu{}:{}%/{}MiB/{}C/{}MHz/{}W".format(*[x.strip() for x in r.split(",")])
                        for r in out.strip().splitlines())
    except Exception as e:
        return f"(nvidia-smi failed: {e})"


def gpu_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return [int(x) for x in out.split()]
    except Exception:
        return []


def wait_gpus_free(gpus, limit_mib=1000, wait_s=180):
    t0 = time.time()
    while True:
        used = gpu_used_mib()
        busy = [g for g in gpus if g < len(used) and used[g] > limit_mib]
        if not busy:
            return True
        if time.time() - t0 > wait_s:
            log(f"GPUs {busy} still busy after {wait_s}s: used MiB={used}")
            return False
        time.sleep(10)


def kill_group(p):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=30)
            if sig == signal.SIGTERM:
                time.sleep(5)  # let children in the group exit too
        except subprocess.TimeoutExpired:
            pass


def run_job(job, ngpu):
    t0 = time.time()
    tp = job.get("tp", 1)
    nsh = 1 if tp > 1 else (job.get("nshards") or ngpu)
    gpus = list(range(ngpu)) if tp > 1 else ([job["gpu"]] if "gpu" in job else [s % ngpu for s in range(nsh)])
    if DEADLINE - time.time() < MIN_START_S:
        log(f"[{job['name']}] SKIP: only {(DEADLINE - time.time())/60:.0f} min left before deadline")
        return False
    if not wait_gpus_free(gpus):
        log(f"[{job['name']}] SKIP: GPUs not free")
        return False
    procs = []
    for s in range(nsh):
        out = os.path.join(job["out"], f"shard{s}")
        os.makedirs(out, exist_ok=True)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = (",".join(str(i) for i in range(ngpu)) if tp > 1 else
                                       str(job["gpu"]) if "gpu" in job else str(s % ngpu))
        cmd = [sys.executable, os.path.join(W, "engine_v3.py"), "--model", job["model"], "--tasks", job["tasks"], "--out", out,
               "--shard", str(s), "--nshards", str(nsh), "--tp", str(tp)]
        for k, v in job.get("args", {}).items():
            cmd += [f"--{k}", str(v)]
        procs.append((subprocess.Popen(cmd, env=env, stdout=open(out + "/log.txt", "a"), stderr=subprocess.STDOUT,
                                       start_new_session=True), out))
    log(f"[{job['name']}] started {nsh} shard(s) on GPUs {gpus}")
    stop_at = min(t0 + job.get("timeout_min", 600) * 60, DEADLINE)
    last_print = 0
    watch = {o: dict(size=-1, size_t=time.time(), req=None, req_t=time.time()) for _, o in procs}
    while any(p.poll() is None for p, _ in procs):
        time.sleep(10)
        now = time.time()
        el = now - t0
        hung = []
        for p, o in procs:
            if p.poll() is not None:
                continue
            w = watch[o]
            sz = os.path.getsize(o + "/log.txt") if os.path.exists(o + "/log.txt") else 0
            if sz != w["size"]:
                w["size"], w["size_t"] = sz, now
            _, req = shard_status(o + "/log.txt")
            if req != w["req"]:
                w["req"], w["req_t"] = req, now
            if now - w["size_t"] > HANG_LOG_S:
                hung.append(f"{os.path.basename(o)}: log silent {(now - w['size_t'])/60:.0f} min")
            elif w["req"] is not None and now - w["req_t"] > HANG_REQ_S:
                hung.append(f"{os.path.basename(o)}: no request finished for {(now - w['req_t'])/60:.0f} min")
        if now - last_print >= STATUS_S:
            done = [read_tail(o + "/log.txt", 400000).count(" wall=") for _, o in procs]
            log(f"[{job['name']}] {el/60:.0f}/{(stop_at - t0)/60:.0f} min, methods done/shard {done} | {gpu_line()}")
            for p, o in procs:
                st, _ = shard_status(o + "/log.txt")
                log(f"    {os.path.basename(o)}{'' if p.poll() is None else ' (exited %s)' % p.returncode}: {st}")
            last_print = now
        if hung:
            log(f"[{job['name']}] HANG detected ({'; '.join(hung)}) -> killing process groups")
            for p, _ in procs:
                kill_group(p)
            break
        if now > stop_at:
            log(f"[{job['name']}] TIMEOUT/DEADLINE after {el/60:.0f} min -> killing process groups")
            for p, _ in procs:
                kill_group(p)
            break
    for p, _ in procs:  # a finished shard may still have children in its group
        kill_group(p)
    ok = True
    for p, o in procs:
        ok &= p.returncode == 0 and os.path.exists(o + "/DONE")
        log(f"===== {o} exit={p.returncode} done={os.path.exists(o + '/DONE')}")
        log(tail(o + "/log.txt", 6 if p.returncode == 0 else 25))
    log(f"[{job['name']}] finished in {(time.time()-t0)/60:.1f} min ok={ok}")
    return ok


if __name__ == "__main__":
    import torch
    plan = json.load(open(sys.argv[1]))
    ngpu = max(1, torch.cuda.device_count())
    del torch
    from concurrent.futures import ThreadPoolExecutor
    i = 0
    while i < len(plan):
        g = plan[i].get("group")
        batch = [plan[i]]
        while g is not None and i + len(batch) < len(plan) and plan[i + len(batch)].get("group") == g:
            batch.append(plan[i + len(batch)])
        i += len(batch)
        if len(batch) == 1:
            run_job(batch[0], ngpu)
            continue
        # parallel single-GPU jobs (one GPU each)
        for k, job in enumerate(batch):
            job["gpu"] = k % ngpu
        with ThreadPoolExecutor(len(batch)) as ex:
            list(ex.map(lambda j: run_job(j, ngpu), batch))
    log("driver done")
