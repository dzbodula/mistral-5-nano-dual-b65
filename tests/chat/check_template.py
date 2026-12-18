#!/usr/bin/env python3
"""Renders tests/chat/cases.json with the reference Jinja template (HF-style tojson) and compares
with the C++ renderer's output (nemo_chatrender). Usage: check_template.py TEMPLATE CASES CPP_OUT_JSON"""
import json, sys
import jinja2

tmpl_path, cases_path, cpp_path = sys.argv[1:4]
env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
def raise_exception(msg): raise ValueError(msg)
env.globals["raise_exception"] = raise_exception
tmpl = env.from_string(open(tmpl_path).read())
cases = json.load(open(cases_path))
cpp = json.load(open(cpp_path))
bad = 0
for i, (c, o) in enumerate(zip(cases, cpp)):
    kw = dict(messages=c["messages"], bos_token="<s>", eos_token="</s>")
    if "tools" in c: kw["tools"] = c["tools"]
    if "reasoning_effort" in c: kw["reasoning_effort"] = c["reasoning_effort"]
    if "json_schema" in c: kw["json_schema"] = c["json_schema"]
    try:
        ref = tmpl.render(**kw)
    except Exception as e:
        ref = "ERROR: " + str(e)
    got = o.get("text", "ERROR: " + o.get("error", ""))
    ok = ref == got
    bad += not ok
    print(f"case {i}: {'OK' if ok else 'MISMATCH'} ({o.get('ntok', '-')} tokens)")
    if not ok:
        print("  ref:", repr(ref)); print("  cpp:", repr(got))
sys.exit(1 if bad else 0)
