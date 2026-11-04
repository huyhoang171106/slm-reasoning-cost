"""Prompts, answer extraction and grading for v3 (reasoning models, answers in \\boxed{})."""
import math, re

MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
MCQ_SUFFIX = "\nPlease reason step by step, and put the letter of the correct option within \\boxed{}."


def build_prompt(t):
    return t["question"].strip() + (MCQ_SUFFIX if t["answer_type"] == "mcq" else MATH_SUFFIX)


def boxed_all(s):
    """All \\boxed{...} / \\fbox{...} contents (brace-balanced), in order."""
    out, i = [], 0
    while True:
        m = re.compile(r"\\(?:boxed|fbox)\s*\{").search(s, i)
        if not m:
            return out
        j = m.end() - 1
        depth, k = 0, j
        while k < len(s):
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
                if depth == 0:
                    out.append(s[j + 1:k])
                    break
            k += 1
        else:  # unbalanced (truncated)
            return out
        i = k + 1


def probe_answer(s):
    """Content of a trial answer produced after the inducer '...\\boxed{' (text may lack the closing brace)."""
    depth = 1
    for k, ch in enumerate(s):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[:k].strip()
    return None  # never closed -> no valid trial answer


NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:/\d+)?")


def to_float(s):
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s).strip()
    m = re.fullmatch(r"(-?)\\[dt]?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        s = f"{m.group(1)}{m.group(2)}/{m.group(3)}"
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)\s*", s)
    if m:
        d = float(m.group(2))
        return float(m.group(1)) / d if d else None
    m = NUM.findall(s)
    if len(m) != 1:
        return None
    try:
        return float(m[0].replace(",", ""))
    except ValueError:
        return None


def final_answer_text(t, text):
    """Answer string from the part after </think> if present, else from the whole text. Last \\boxed wins."""
    tail = text.split("</think>")[-1] if "</think>" in text else text
    b = boxed_all(tail) or boxed_all(text)
    return b[-1].strip() if b else None


def norm_mcq(a, n=5):
    if a is None:
        return None
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a).strip().strip("().: ").upper()
    m = re.match(r"^([A-E])\b", a)
    letters = "ABCDE"[:max(n, 4)]
    if m and m.group(1) in letters:
        return m.group(1)
    if a.isdigit() and 1 <= int(a) <= len(letters):
        return letters[int(a) - 1]
    return None


_MV = None


def _math_verify():
    global _MV
    if _MV is None:
        from math_verify import parse, verify
        _MV = (parse, verify)
    return _MV


def is_correct(t, ans):
    if ans is None:
        return False
    if t["answer_type"] == "mcq":
        return norm_mcq(ans, t.get("n_choices", 5)) == t["gold"]
    if t["answer_type"] == "numeric":
        g, a = to_float(t["gold"]), to_float(ans)
        if g is not None and a is not None:
            return math.isclose(a, g, rel_tol=1e-4, abs_tol=1e-4)
    if _plain(t["gold"]) and _plain(t["gold"]) == _plain(ans):  # e.g. \text{A, B} vs A, B (math-verify misses it)
        return True
    if t["answer_type"] == "math" and not _plain(t["gold"]).strip("()").isalpha():
        opt = option_text(t.get("question", ""), ans)  # lettered MATH problem answered with the letter
        if opt is not None:
            return is_correct(dict(t, question=""), opt)
    parse, verify = _math_verify()
    try:
        return bool(verify(parse("$" + t["gold"] + "$"), parse("$" + ans + "$")))
    except Exception:
        return False


def _plain(s):
    s = re.sub(r"\\(?:text|textbf|mathrm)\{([^}]*)\}", r"\1", s)
    return re.sub(r"[\s$]", "", s).rstrip(".").lower()


def option_text(q, ans):
    """If `ans` is just an option letter and the question lists lettered options, return that option's text."""
    m = re.fullmatch(r"\s*\(?([A-E])\)?\s*", re.sub(r"\\text(?:bf)?\{([^}]*)\}", r"\1", ans or ""))
    if not m or "(A)" not in q:
        return None
    L = m.group(1)
    pat = r"(?:\\textbf\{)?\(" + L + r"\)\s*\}?\s*(?:\\\s)?(.*?)(?=\\qquad|\$\s*\$|(?:\\textbf\{)?\([A-E]\)|\n|\$?$)"
    mm = re.search(pat, q, re.S)
    if not mm:
        return None
    txt = mm.group(1).strip().strip("$").strip()
    return txt or None


def answer_key(t, ans):
    """Canonical key for voting/convergence."""
    if ans is None:
        return None
    if t["answer_type"] == "mcq":
        return norm_mcq(ans, t.get("n_choices", 5))
    f = to_float(ans)
    if f is not None:
        return f"{round(f, 6):g}"
    return re.sub(r"\s+|\\left|\\right|\\!|\\,|\\dfrac|\\tfrac", lambda m: "\\frac" if "frac" in m.group(0) else "", ans)
