from common import *
os.environ.pop("SLM_POT_TRUSTED_LOCAL", None)
try:
    run_pot("```python\nanswer=1\n```")
    raise AssertionError("PoT must reject local execution without opt-in")
except RuntimeError as exc:
    assert "SLM_POT_TRUSTED_LOCAL" in str(exc)
os.environ["SLM_POT_TRUSTED_LOCAL"] = "1"  # The examples below are fixed, trusted code.
N={"answer_type":"numeric","gold":"18"}; M={"answer_type":"mcq","gold":"C","n_choices":4}
cases=[("so 16-3-4=9, 9*2=18\nFinal Answer: 18",18,"final_answer"),("Final Answer: $1,234.50 dollars",1234.5,"final_answer"),
("The answer is \\boxed{42}.",42,"boxed"),("we get 7 then 9",9,"last_number"),("Final answer: -3/4",-0.75,"final_answer"),("no numbers",None,"none"),
("Final Answer: 18.\n",18,"final_answer")]
for t,v,m in cases:
    got=extract_numeric(t); assert got==(v,m),(t,got)
assert extract_mcq("blah Final Answer: (C) Planetary days",4)==("C","final_answer")
assert extract_mcq("Final Answer: C",4)==("C","final_answer")
assert extract_mcq("I think the answer is B because",4)==("B","answer_is")
assert extract_mcq("Charlie Final Answer: none",4)==(None,"none"), extract_mcq("Charlie Final Answer: none",4)
assert extract_mcq("A",4)==("A","bare_letter")
assert extract_mcq("Final Answer: E",4)[0] is None   # E not a valid option for 4 choices
assert is_correct(N,18.0) and not is_correct(N,18.5) and not is_correct(N,None)
assert is_correct(M,"C") and not is_correct(M,"c")
print(run_pot("```python\nx=16-3-4\nanswer=x*2\nprint(answer)\n```"))
print(run_pot("```python\nprint(5*3)\n```"))
print(run_pot("```python\nwhile True: pass\n```",timeout=2))
print(run_pot("```python\nanswer=1/0\n```"))
print(run_pot("```python\nimport os\nanswer=input()\n```"))
print(run_pot("no code here"))
assert run_pot("```python\nx=16-3-4\nanswer=x*2\nprint(answer)\n```")==(18.0,"ok")
print("ALL TESTS PASSED")
