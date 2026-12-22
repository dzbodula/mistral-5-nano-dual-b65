# test_guard.py BINARY FOLDER (recordings kept by bench/agent/run.py --keep)
# every recorded tool call, and broken variants of them, through the guard and through Python's strict JSON reader: they must agree
import glob, json, os, random, subprocess, sys
D = sys.argv[2].rstrip("/") + "/"; R = random.Random(3); cases = []; calls = {}
for f in sorted(glob.glob(D + "*.jsonl")):
    if f.endswith("scores.jsonl"): continue
    for l in open(f):
        try: x = json.loads(l); T = {t["function"]["name"]: t["function"].get("parameters") or {} for t in x["req"].get("tools") or []}
        except Exception: continue
        c = {}
        for r in x["resp"].split("\n"):
            if r.startswith("data: {"):
                for ch in json.loads(r[6:]).get("choices", []):
                    for k in (ch.get("delta") or {}).get("tool_calls") or []:
                        e = c.setdefault(k.get("index", 0), ["", ""]); fn = k.get("function", {}); e[0] += fn.get("name") or ""; e[1] += fn.get("arguments") or ""
        for n, a in c.values():
            if n in T: calls[(n, a)] = (list(T[n].get("properties") or {}) or None, T[n].get("required") or [], os.path.basename(f))
def good(keys, req, a):
    dup = []
    def hook(p): 
        dup.append([k for k, _ in p]); return dict(p)
    def no(x): raise ValueError(x)
    try: o = json.loads(a, object_pairs_hook=hook, parse_constant=no)
    except (ValueError, RecursionError): return False
    if not isinstance(o, dict): return False
    top = dup[-1] if dup else []
    return all(r in o for r in req) and (keys is None or (all(k in keys for k in top) and len(set(top)) == len(top)))
base = list(calls.items())
for (n, a), (k, q, f) in base: cases.append((k, q, a, f))
extra = ['{}', '{"a":-0.5e+3,"b":[1,2,{"c":null}],"d":"\\u00e9\\n"}', '{"a":01}', '{"a":1.}', '{"a":.5}', '{"a":+1}', '{"a":1e}', '{"a":tru}', '{"a":true,}', '{"a":[1,]}', '[1]', '"x"', '{"a":"\t"}', '{"a":"\\x"}', '{"a":"\\u12g4"}', '{"a" "b"}', '{"a":1}}', '{"a":1} ', ' {"a":1}', '{"a":{"a":1,"a":2}}', '{"a":-}', '{"a":NaN}', '{"a":1 2}', '{"a":"é"}']
for a in extra: cases.append((None, [], a, "extra"))
for _ in range(30000):
    (n, a), (k, q, f) = R.choice(base); a = a if len(a) < 1500 else json.dumps({"file_path": "x", "content": a[:300]}) if k and "content" in k else a[:200]
    i = R.randrange(len(a) + 1); w = R.randrange(5)
    a = a[:i] + a[i + 1:] if w == 0 else a[:i] + R.choice('"\\{}[],: \n0tn-.e') + a[i:] if w == 1 else a[:i] if w == 2 else a[:i] + R.choice('"\\{}[],: ') + a[i + 1:] if w == 3 else a.replace('": ', '"' + R.choice([" ", ":", ": ", " : "]), 1)
    cases.append((k, q, a, "mutant"))
open("/tmp/m5c_guard.txt", "w").write("".join(json.dumps({"keys": k, "required": q, "args": a}) + "\n" for k, q, a, f in cases))
out = subprocess.run([sys.argv[1], "/tmp/m5c_guard.txt"], capture_output=True, text=True).stdout.split(); assert len(out) == len(cases), (len(out), len(cases))
want = [good(k, q, a) for k, q, a, f in cases]; diff = [(c, w, o) for c, w, o in zip(cases, want, out) if w != (o == "1")]
n = len(base); rej = [(c[3], c[2][:110]) for c, o in zip(cases[:n], out[:n]) if o == "0"]
print(f"{n} recorded calls, {n - len(rej)} accepted; {len(cases) - n} made-up ones, {sum(want[n:])} of them valid; disagreements with Python: {len(diff)}")
for x in rej[:12]: print("  recorded but refused:", x)
for c, w, o in diff[:8]: print("  DISAGREE want", w, "got", o, c[0], c[1], repr(c[2][:140]))
