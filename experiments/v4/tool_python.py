"""Isolated Python tool executor for the v4 Multi-turn Code-Interpreter Reasoning Agent.

Runs model-generated Python snippets in a fresh subprocess with:
- Wall-clock timeout (default 5.0 s)
- POSIX memory (1 GiB) and CPU (5 s) resource limits on Linux (gracefully skipped on Windows)
- Disabled stdin/input() and AST pre-check rejecting dangerous system/network/file-write imports
- Clean stdout/stderr capture truncated to max_chars (default 512)
"""
import ast
import json
import os
import re
import subprocess
import sys
import time

CODE_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

BLOCKED_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "urllib3", "requests",
    "http", "ftplib", "ctypes", "multiprocessing", "threading", "signal", "pathlib",
    "importlib", "builtins", "pty", "fcntl", "resource", "webbrowser", "tempfile",
}
BLOCKED_CALLS = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint"}

_RUNNER_SCRIPT = r"""
import sys, io, contextlib, json
try:
    import resource
except ImportError:
    resource = None
if resource is not None:
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    except Exception:
        pass
src = sys.stdin.read()
buf = io.StringIO()
err = None
ns = {"__name__": "__main__"}
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "<agent_python>", "exec"), ns)
except BaseException as e:
    err = f"{type(e).__name__}: {str(e)[:300]}"
out = buf.getvalue()
print(json.dumps({"ok": err is None, "stdout": out[:2000], "error": err}))
"""


def extract_first_code_block(text):
    """Return (code, end_index) for the first ```python ... ``` block, or (None, None)."""
    if not text:
        return None, None
    m = CODE_BLOCK_RE.search(text)
    if not m:
        return None, None
    return m.group(1).strip(), m.end()


def check_code_safety(code):
    """Lightweight AST check rejecting dangerous imports/calls before execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_MODULES:
                    return f"SecurityError: import of '{root}' is not allowed"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BLOCKED_MODULES:
                return f"SecurityError: import from '{root}' is not allowed"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                return f"SecurityError: call to '{node.func.id}()' is not allowed"
    return None


def run_python_tool(code, timeout=5.0, max_chars=512):
    """Execute Python code in a subprocess and return structured result dict."""
    t0 = time.time()
    if not code or not code.strip():
        return dict(ok=False, stdout="", error="EmptyCodeError: empty code block", elapsed_s=0.0)
    safety_err = check_code_safety(code)
    if safety_err is not None:
        return dict(ok=False, stdout="", error=safety_err, elapsed_s=round(time.time() - t0, 4))

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER_SCRIPT],
            input=code,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        return dict(ok=False, stdout="", error=f"TimeoutError: execution exceeded {timeout:.1f}s", elapsed_s=round(time.time() - t0, 4))
    except Exception as e:
        return dict(ok=False, stdout="", error=f"RunnerError: {type(e).__name__}: {str(e)[:200]}", elapsed_s=round(time.time() - t0, 4))

    elapsed = round(time.time() - t0, 4)
    raw = (proc.stdout or "").strip()
    if not raw:
        err_msg = (proc.stderr or "").strip()[:max_chars] or f"Process exited with code {proc.returncode}"
        return dict(ok=False, stdout="", error=err_msg, elapsed_s=elapsed)
    try:
        payload = json.loads(raw.splitlines()[-1])
    except Exception:
        return dict(ok=False, stdout="", error=f"ParseError: {raw[:max_chars]}", elapsed_s=elapsed)

    stdout = (payload.get("stdout") or "").strip()
    if len(stdout) > max_chars:
        stdout = stdout[:max_chars] + "... [truncated]"
    err = payload.get("error")
    if err and len(err) > max_chars:
        err = err[:max_chars] + "... [truncated]"
    return dict(ok=bool(payload.get("ok")), stdout=stdout, error=err, elapsed_s=elapsed)


def format_observation(res, is_last_turn=False):
    """Format tool execution output as a concise Observation message for the next agent turn."""
    tail = (
        "Now provide your final answer inside \\boxed{} without writing any more code."
        if is_last_turn
        else "Use this result to continue. Write another ```python block if needed, or give your final answer inside \\boxed{}."
    )
    if res["ok"]:
        if res["stdout"]:
            return f"Observation (Python output):\n```\n{res['stdout']}\n```\n{tail}"
        return f"Observation (Python output): (no output printed; remember to use print() to inspect values).\n{tail}"
    return f"Observation (Python error):\n```\n{res['error']}\n```\nFix the error or continue reasoning. {tail}"
