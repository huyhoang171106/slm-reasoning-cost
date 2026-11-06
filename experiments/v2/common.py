"""Shared prompts, gold-free answer extraction, strict grading and sandboxed PoT execution (v2).

Design rules (fixes for issues found in the review):
- Extraction never looks at the gold answer.
- Grading is exact: numeric match with a small tolerance, or a single MCQ letter. No substring matching.
- Every extraction reports how the answer was found (parse_mode) so parse-failure rates can be reported.
"""
import json, math, os, re, subprocess, sys, tempfile

# ----------------------------------------------------------------------------- prompts
def _mcq_suffix():
    return "Answer with the letter of the correct option."


def prompt_direct(t):
    if t["answer_type"] == "mcq":
        return (f"{t['question']}\n\n{_mcq_suffix()} Respond with only the final answer, no explanation, "
                f"in the form 'Final Answer: <letter>'.")
    return (f"{t['question']}\n\nRespond with only the final numeric answer, no explanation, "
            f"in the form 'Final Answer: <number>'.")


def prompt_cot(t):
    if t["answer_type"] == "mcq":
        return (f"{t['question']}\n\nThink step by step, then {_mcq_suffix().lower()} "
                f"End your response with 'Final Answer: <letter>'.")
    return (f"{t['question']}\n\nSolve the problem step by step. "
            f"End your response with 'Final Answer: <number>'.")


def prompt_pot(t):
    assert t["answer_type"] == "numeric"
    return (f"{t['question']}\n\nWrite a Python program that solves this problem. "
            f"Store the final numeric result in a variable named `answer` and print it. "
            f"Return only a single ```python code block.")


REFLECT_PROMPT = ("Review your solution above carefully. Check whether you misread the question and whether each "
                  "calculation is correct. If you find a mistake, write a corrected solution; if it is correct, "
                  "restate the answer. End your response with 'Final Answer: <{kind}>'.")


def prompt_reflect(t):
    return REFLECT_PROMPT.format(kind="letter" if t["answer_type"] == "mcq" else "number")

# ----------------------------------------------------------------------------- extraction
NUM_RE = re.compile(r"-?\$?\s?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")


def to_float(s):
    if s is None:
        return None
    s = str(s).replace("$", "").replace(",", "").replace(" ", "").strip()
    if not s:
        return None
    try:
        if "/" in s:
            a, b = s.split("/", 1)
            return float(a) / float(b) if float(b) != 0 else None
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _first_number(seg):
    m = NUM_RE.search(seg)
    return to_float(m.group(0)) if m else None


def extract_numeric(text):
    """Return (value or None, parse_mode)."""
    if not text:
        return None, "empty"
    fa = list(re.finditer(r"final answer\s*[:：]?", text, re.IGNORECASE))
    if fa:
        seg = text[fa[-1].end():fa[-1].end() + 80]
        v = _first_number(seg)
        if v is not None:
            return v, "final_answer"
    bx = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if bx:
        v = _first_number(bx[-1])
        if v is not None:
            return v, "boxed"
    nums = NUM_RE.findall(text)
    if nums:
        v = to_float(nums[-1])
        if v is not None:
            return v, "last_number"
    return None, "none"


def extract_mcq(text, n_choices=5):
    letters = "ABCDE"[:n_choices]
    if not text:
        return None, "empty"
    pat = re.compile(r"\(?\b([" + letters + r"])\b\)?")
    fa = list(re.finditer(r"final answer\s*[:：]?", text, re.IGNORECASE))
    if fa:
        m = pat.search(text[fa[-1].end():fa[-1].end() + 40])
        if m:
            return m.group(1), "final_answer"
    m = re.findall(r"answer is\s*:?\s*\(?([" + letters + r"])\b", text, re.IGNORECASE)
    if m:
        return m[-1].upper(), "answer_is"
    s = text.strip()
    m = re.fullmatch(r"\(?([" + letters + r"])\)?[.)]?", s)
    if m:
        return m.group(1), "bare_letter"
    return None, "none"


def extract(t, text):
    if t["answer_type"] == "mcq":
        return extract_mcq(text, t.get("n_choices", 5))
    return extract_numeric(text)


def is_correct(t, ans):
    if ans is None:
        return False
    if t["answer_type"] == "mcq":
        return ans == t["gold"]
    g = to_float(t["gold"])
    return g is not None and math.isclose(float(ans), g, rel_tol=1e-4, abs_tol=1e-4)


def answer_key(ans):
    """Hashable key used for voting / agreement."""
    if ans is None:
        return None
    if isinstance(ans, str):
        return ans
    return round(float(ans), 4)

# ----------------------------------------------------------------------------- PoT execution (not a sandbox)
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

_RUNNER = r'''
import sys, io, contextlib, json, math
try:
    import resource
except ImportError:  # Windows does not provide POSIX resource limits.
    resource = None
if resource is not None:
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
src = sys.stdin.read()
ns = {"__name__": "__main__", "input": lambda *a, **k: (_ for _ in ()).throw(RuntimeError("input disabled"))}
buf = io.StringIO()
err = None
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "<pot>", "exec"), ns)
except BaseException as e:
    err = type(e).__name__ + ": " + str(e)[:200]
ans = ns.get("answer", None)
try:
    ans = float(ans) if ans is not None and not isinstance(ans, bool) else None
    if ans is not None and not math.isfinite(ans):
        ans = None
except Exception:
    ans = None
print("\n@@RESULT@@" + json.dumps({"answer": ans, "stdout": buf.getvalue()[-500:], "error": err}))
'''


def extract_code(text):
    m = CODE_RE.findall(text or "")
    if m:
        return m[0]
    if text and ("print(" in text or "answer =" in text):
        return text
    return None


def run_pot(text, timeout=5.0):
    """Execute trusted code locally; a subprocess is not a security sandbox."""
    code = extract_code(text)
    if code is None:
        return None, "no_code"
    require_trusted_pot()
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=code, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    out = p.stdout
    if "@@RESULT@@" not in out:
        return None, "crash"
    res = json.loads(out.rsplit("@@RESULT@@", 1)[1])
    if res["answer"] is not None:
        return res["answer"], "ok" if res["error"] is None else "ok_after_error"
    if res["error"]:
        return None, "error"
    v = None
    nums = NUM_RE.findall(res["stdout"] or "")
    if nums:
        v = to_float(nums[-1])
    return (v, "ok_stdout") if v is not None else (None, "no_output")


def require_trusted_pot():
    if os.environ.get("SLM_POT_TRUSTED_LOCAL") != "1":
        raise RuntimeError("PoT executes arbitrary code with local permissions; use an isolated environment "
                           "and explicitly set SLM_POT_TRUSTED_LOCAL=1 to enable it")
