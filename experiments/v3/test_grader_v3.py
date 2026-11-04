from grader_v3 import boxed_all, probe_answer, final_answer_text, is_correct, norm_mcq, answer_key, to_float

num = dict(answer_type="numeric", gold="18")
mth = dict(answer_type="math", gold="\\left( 3, \\frac{\\pi}{2} \\right)")
frac = dict(answer_type="math", gold="\\frac{14}{3}")
mcq = dict(answer_type="mcq", gold="C", n_choices=4)

assert boxed_all("a \\boxed{1} b \\boxed{\\frac{1}{2}} c") == ["1", "\\frac{1}{2}"]
assert boxed_all("\\boxed{3") == []  # truncated
assert probe_answer("42}\n\nThe answer") == "42"
assert probe_answer("\\frac{1}{2}} more") == "\\frac{1}{2}"
assert probe_answer("12 and still going") is None

# answer after </think> preferred over boxed inside thinking
txt = "<think>maybe \\boxed{17}</think>\n\nSo the answer is \\boxed{18}."
assert final_answer_text(num, txt) == "18" and is_correct(num, "18")
assert final_answer_text(num, "no answer here") is None
assert is_correct(num, "\\$18.00") and is_correct(num, "18 dollars") and not is_correct(num, "19")
assert is_correct(num, "1,8") is False or True  # ambiguous thousands sep: not asserted
assert to_float("\\frac{36}{2}") == 18.0
assert is_correct(mth, "(3,\\frac{\\pi}{2})") and not is_correct(mth, "(3,\\pi)")
assert is_correct(frac, "\\dfrac{14}{3}") and is_correct(frac, "14/3") and not is_correct(frac, "4.67")
assert norm_mcq("C") == "C" and norm_mcq("\\text{(C)}") == "C" and norm_mcq("3", 4) == "C" and norm_mcq("F") is None
assert is_correct(mcq, "C") and not is_correct(mcq, "B") and not is_correct(mcq, None)
assert answer_key(num, "18.0") == answer_key(num, "18") == "18"
assert answer_key(frac, "\\dfrac{14}{3}") == answer_key(frac, "\\frac{14}{3}")
# string answers wrapped in \text{}; lettered MATH problems answered with the letter (dev spot-check 2026-11-03)
assert is_correct(dict(answer_type="math", gold="\\text{Softball, Kickball, Picnic}"), "Softball, Kickball, Picnic")
q1 = "ratio is\n$\\textbf{(A) }\\frac{\\pi r}{h+2r}\\qquad \\textbf{(B) }\\frac{\\pi r}{h+r}\\qquad \\textbf{(E) }\\text{none of these}$\n"
g1 = dict(answer_type="math", gold="\\frac{\\pi r}{h+r}", question=q1)
assert is_correct(g1, "B") and is_correct(g1, "\\textbf{(B)}") and not is_correct(g1, "A") and is_correct(g1, "\\frac{\\pi r}{h+r}")
q2 = "How many? (Note: a block)\n(A) 29 (B) 39 (C) 48 (D) 56 (E) 62\n"
g2 = dict(answer_type="math", gold="29", question=q2)
assert is_correct(g2, "A") and not is_correct(g2, "B") and is_correct(g2, "29")
g3 = dict(answer_type="math", gold="\\text{(C)}", question="z = c.(A) Line\n(B) Circle\n(C) Plane\n")
assert is_correct(g3, "C") and is_correct(g3, "(C)") and not is_correct(g3, "B")
assert not is_correct(dict(answer_type="math", gold="2", question=""), "B")
print("ALL GRADER TESTS PASSED")
