"""Eight hard jobs. setup(repo) returns the request; hidden checks run outside the repository and the score is the share that pass.
selftest.py proves that a reference solution gets every one of them."""

import json
import os
import random
import subprocess
import sys
import textwrap

from common import capped, put


def KEY(r):
    return "/tmp/.agent_bench_key_" + r.strip("/").replace("/", "_")  # out of the model's sight


# A check that hangs is stopped after EACH seconds and fails alone; the checks after it still run.
RUN = """
import json, signal, sys, time, threading; sys.path.insert(0, "."); res = {}
class Hung(BaseException): pass
def hung(*a): raise Hung(f"stopped after {EACH} s")
signal.signal(signal.SIGALRM, hung)
def ck(name, f):
    signal.alarm(EACH)
    try: res[name] = bool(f())
    except BaseException as e: res[name] = False; print(name, repr(e)[:150], file=sys.stderr)
    finally: signal.alarm(0)
def raises(ex, f, *a, **k):
    try: f(*a, **k)
    except ex as e: return e
    return None
"""


def hidden(r, code, t=60, each=15):
    f = f"/tmp/agent_bench_hidden_{os.getpid()}_{os.path.basename(r)}.py"
    open(f, "w").write(f"EACH = {each}\n" + RUN + textwrap.dedent(code) + "\nprint('RESULT' + json.dumps(res))\n")
    try:
        p = subprocess.run([sys.executable, f], cwd=r, capture_output=True, text=True, timeout=t, preexec_fn=capped)
        out = p.stdout
        err = p.stderr
    except subprocess.TimeoutExpired:
        return 0.0, "checks timed out"
    finally:
        os.remove(f)
    if "RESULT" not in out:
        return 0.0, err[-250:]
    d = json.loads(out.split("RESULT")[-1])
    return sum(d.values()) / len(d), f"{sum(d.values())}/{len(d)}" + (
        "" if all(d.values()) else " missed: " + ", ".join(k for k, v in d.items() if not v)[:300]
    )


# 1 ---------------------------------------------------------------- expression evaluator
def calc(r):
    return (
        "Write calc.py with a function evaluate(text, variables=None) and an exception class CalcError. It evaluates arithmetic without using eval, exec, compile or the ast module. Rules:\n"
        "- Numbers: 12, 3.5, .5, 1e3, 2.5E-2. Integers stay int; / always gives float; // and % behave like Python's.\n"
        "- Operators, loosest first: comparison (< <= > >= == !=, chainable like Python: 1 < 2 < 3, result True/False), + -, * / // %, unary + -, ** (right-associative, binds tighter than a unary minus on its left: -2**2 is -4, and allows a unary minus on its right: 2**-1 is 0.5).\n"
        "- Parentheses, names looked up in variables, and the functions min, max, abs, round, sqrt with Python's argument rules (min and max need at least 2 arguments). A variable may shadow nothing: a name followed by ( is always a function.\n"
        "- Every problem raises CalcError with an attribute pos: the 0-based offset in text of the token that is wrong (len(text) when the text ends too early). This covers bad characters, unexpected tokens, unknown names and functions, wrong argument counts (pos of the function name), and division by zero (pos of the operator). sqrt of a negative number: pos of the function name.\n"
        "Test it well before you finish."
    )


CALC = """
from calc import evaluate as e, CalcError as C
def at(t, p, **v): x = raises(C, e, t, v); return x is not None and x.pos == p
for t, w in {"1+2*3": 7, "(1+2)*3": 9, "-2**2": -4, "2**-1": 0.5, "2**3**2": 512, "7//2": 3, "-7//2": -4, "-7%3": 2, "8/2": 4.0, ".5+1e3": 1000.5, "2.5E-2": 0.025, "- - 3": 3, "+-+3": -3, "1<2<3": True, "1<3<2": False, "1+1==2": True, "2 != 2": False, "min(3,1,2)": 1, "max(1, 2)*2": 4, "abs(-3)": 3, "round(2.567, 2)": 2.57, "round(2.5)": 2, "sqrt(16)": 4.0, "2*-3": -6, "10-3-2": 5, "100/10/2": 5.0, "2**2*3": 12, "-(2+3)**2": -25, "((4))": 4}.items():
    ck(t, lambda: (lambda g: g == w and type(g) == type(w))(e(t)))
ck("vars", lambda: e("x*y + min(x, y)", {"x": 3, "y": 4}) == 15); ck("name with digits", lambda: e("a_1+b2", {"a_1": 1, "b2": 2}) == 3); ck("min var and func", lambda: e("min + min(2, 3)", {"min": 5}) == 7)
for n, t, p in (("bad char", "1 + $", 4), ("early end", "1 + ", 4), ("empty", "", 0), ("unclosed", "(1+2", 4), ("extra", "1 2", 2), ("extra paren", "1+2)", 3), ("unknown name", "2*foo", 2), ("unknown func", "1+bar(2)", 2), ("argc", "3+min(1)", 2), ("argc0", "abs()", 0), ("argc many", "sqrt(1, 2)", 0), ("zero div", "4 + 1/0", 5), ("zero mod", "5 % (1-1)", 2), ("neg sqrt", "2*sqrt(-1)", 2), ("two ops", "1 * / 2", 4), ("comma", "(1,2)", 2), ("trailing op", "3 *", 3), ("zero pow", "0 ** -1", 2)):
    ck("pos " + n, lambda: at(t, p))
src = open("calc.py").read(); ck("no eval", lambda: not __import__("re").search(r"(?<![\\w.])(eval|exec|compile)\\s*\\(|import ast", src))
"""
# 2 ---------------------------------------------------------------- broken cache
CACHE = '''
"""A thread-safe LRU cache with per-entry time to live."""
import threading
import time
from collections import OrderedDict


class Cache:
    def __init__(self, capacity, ttl=None, clock=time.monotonic):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self.data = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = 0

    def set(self, key, value, ttl=None):
        """ttl overrides the cache's; ttl=0 means the entry is never stored."""
        ttl = ttl or self.ttl
        with self.lock:
            if len(self.data) >= self.capacity:
                self.data.popitem(last=False)
            self.data[key] = (value, self.clock() + ttl if ttl else None)

    def get(self, key, default=None):
        with self.lock:
            item = self.data.get(key)
            if not item:
                self.misses += 1
                return default
            value, expires = item
            if expires and self.clock() > expires:
                del self.data[key]
                return default
            self.hits += 1
            return value

    def __len__(self):
        """Live entries only."""
        return len(self.data)

    def get_or_set(self, key, make, ttl=None):
        """The cached value, or make()'s. While one thread runs make() for a key, others asking for that key wait and share its result;
        other keys are not held up. If make() raises, the callers that waited try again themselves."""
        value = self.get(key)
        if value is None:
            value = make()
            self.set(key, value, ttl)
        return value

    def items(self):
        """Live (key, value) pairs, least recently used first."""
        return [(k, v) for k, (v, e) in self.data.items()]
'''


def cache(r):
    put(
        r,
        {
            "cache.py": CACHE,
            "README.md": "`cache.Cache` keeps at most `capacity` entries and drops the least recently used one. Reading (`get`, `get_or_set`) and writing both count as use. An entry is dead from the moment its time is up (now >= expiry). Dead entries never push live ones out, are not counted and are not returned. `None`, 0 and '' are ordinary values.\n",
        },
    )
    return "Users report that cache.py does not do what its docstrings and README.md promise, in several ways: entries vanish or stay when they should not, counts are off, and get_or_set runs the maker more than once under load. Compare the code with every promise, fix all the bugs without changing the public interface, and prove it with tests in test_cache.py."


CACHET = """
from cache import Cache
class Clk:
    t = 0.0
    def __call__(s): return s.t
def mk(cap=2, ttl=None): c = Clk(); return Cache(cap, ttl, c), c
def f():
    c, _ = mk(); c.set("a", 1); c.set("b", 2); c.get("a"); c.set("c", 3); return c.get("a") == 1 and c.get("b") is None
ck("get counts as use", f)
def f(): c, _ = mk(); c.set("a", 1); c.set("b", 2); c.set("a", 3); return c.get("b") == 2 and c.get("a") == 3 and len(c) == 2
ck("overwrite evicts nothing", f)
def f(): c, _ = mk(); c.set("a", 1); c.set("b", 2); c.set("a", 3); c.set("c", 4); return c.get("a") == 3 and c.get("b") is None
ck("writing counts as use", f)
def f(): c, k = mk(5, 10); c.set("a", 1); k.t = 10; return c.get("a") is None
ck("dead at expiry", f)
def f(): c, k = mk(5, 10); c.set("a", 1); k.t = 9.99; return c.get("a") == 1
ck("alive before", f)
def f(): c, k = mk(5, 10); c.set("a", 1, ttl=0); return c.get("a") is None and len(c) == 0
ck("ttl 0 not stored", f)
def f(): c, k = mk(2, None); c.set("a", 1); c.set("b", 2, ttl=5); k.t = 6; c.set("c", 3); return c.get("a") == 1 and c.get("c") == 3
ck("dead ones go first", f)
def f(): c, k = mk(5, 10); c.set("a", 1); c.set("b", 2, ttl=50); k.t = 20; return len(c) == 1 and list(c.items()) == [("b", 2)]
ck("len and items live only", f)
def f(): c, k = mk(5, 10); c.set("a", 1); k.t = 11; c.get("a"); c.get("zz"); return c.misses == 2 and c.hits == 0
ck("expired is a miss", f)
def f(): k = Clk(); k.t = -10.0; c = Cache(3, 10, k); c.set("a", 1); k.t = 5; return c.get("a") is None
ck("expiry time 0", f)
def f():
    c, _ = mk(5); n = []; [c.get_or_set("k", lambda: n.append(1)) for _ in range(3)]; return len(n) == 1
ck("None is cached", f)
def f(): c, _ = mk(5); c.set("z", 0); c.set("e", ""); return c.get("z", 9) == 0 and c.get("e", 9) == "" and c.get("q", 9) == 9
ck("falsy values", f)
def run(ts): [t.start() for t in ts]; [t.join(10) for t in ts]; return not any(t.is_alive() for t in ts)
def f():
    c = Cache(50); n = []; out = []
    def make(): n.append(1); time.sleep(0.1); return "v"
    return run([threading.Thread(target=lambda: out.append(c.get_or_set("k", make)), daemon=True) for _ in range(12)]) and len(n) == 1 and out == ["v"] * 12
ck("one maker at a time", f)
def f():
    c = Cache(50); t0 = time.time(); return run([threading.Thread(target=lambda i=i: c.get_or_set(i, lambda: time.sleep(0.25) or i), daemon=True) for i in range(8)]) and time.time() - t0 < 0.9
ck("other keys not held up", f)
def f():
    c = Cache(50); n = []; out = []
    def make():
        n.append(1); time.sleep(0.08)
        if len(n) == 1: raise ValueError("x")
        return "ok"
    def go():
        try: out.append(c.get_or_set("k", make))
        except ValueError: out.append("err")
    return run([threading.Thread(target=go, daemon=True) for _ in range(6)]) and out.count("err") == 1 and out.count("ok") == 5 and len(n) == 2
ck("maker raises", f)
def f():
    c = Cache(5); r = []
    t = threading.Thread(target=lambda: r.append(c.get_or_set("a", lambda: c.get_or_set("b", lambda: 5) + 1)), daemon=True); return run([t]) and r == [6]
ck("maker uses the cache", f)
def f():
    c = Cache(20, 0.001); bad = []
    def w(i):
        try:
            for j in range(1500): c.set((i * j) % 40, j); c.get(j % 40); len(c); list(c.items())
        except Exception as e: bad.append(e)
    return run([threading.Thread(target=w, args=(i,), daemon=True) for i in range(6)]) and not bad
ck("safe under load", f)
"""


# 3 ---------------------------------------------------------------- unified diff
def patch(r):
    return (
        "Write patcher.py with apply_patch(files, diff) and class PatchError(Exception). files maps path to text; diff is a unified diff as git or `diff -u` prints it, possibly for several files. It returns a new dict and never changes the one it got. Rules:\n"
        "- Paths: strip the a/ and b/ prefixes; anything after a tab in a ---/+++ line is a timestamp to ignore. /dev/null as the old file creates a file (an error if it exists), as the new file deletes it. A different new path renames. Lines such as `diff --git`, `index`, `new file mode` are ignored; a git `rename from`/`rename to` pair without hunks still renames.\n"
        "- A hunk header may leave out the counts (@@ -3 +3 @@ means 1) and may have text after the second @@.\n"
        "- Hunks apply in order. If a hunk's old lines are not at the expected place (its line number plus the shift from the hunks before it), use the nearest matching place at or after the end of the previous hunk, on a tie the earlier one. Context must match exactly.\n"
        "- `\\ No newline at end of file` applies to the line before it, for the old side, the new side or both. Files without a final newline are handled exactly, and \\r\\n line ends are kept.\n"
        "- If anything does not fit, raise PatchError with attributes path (the old path, or the new one for a created file) and hunk (1-based number within the file, 0 when it is not about a hunk). Nothing is applied halfway.\n"
        "Test it against real `diff -u` and `git diff` output before you finish."
    )


PATCHT = """
import difflib, random, subprocess, os, tempfile
from patcher import apply_patch as ap, PatchError as PE
L = lambda *a: "".join(x + "\\n" for x in a)
A = L(*[f"line {i}" for i in range(1, 21)])
ck("simple", lambda: ap({"f": A}, "--- a/f\\n+++ b/f\\n@@ -2,3 +2,3 @@\\n line 2\\n-line 3\\n+LINE 3\\n line 4\\n") == {"f": A.replace("line 3\\n", "LINE 3\\n", 1)})
def f(): d = {"f": A}; ap(d, "--- a/f\\n+++ b/f\\n@@ -1 +1 @@\\n-line 1\\n+x\\n"); return d == {"f": A}
ck("input untouched", f)
ck("no counts, text after", lambda: ap({"f": A}, "--- f\\t2020-01-01\\n+++ f\\t2020-01-02\\n@@ -5 +5 @@ def x():\\n-line 5\\n+five\\n")["f"] == A.replace("line 5\\n", "five\\n"))
ck("create", lambda: ap({}, "--- /dev/null\\n+++ b/n/x.txt\\n@@ -0,0 +1,2 @@\\n+a\\n+b\\n") == {"n/x.txt": "a\\nb\\n"})
ck("create without newline", lambda: ap({}, "--- /dev/null\\n+++ b/x\\n@@ -0,0 +1 @@\\n+a\\n\\\\ No newline at end of file\\n") == {"x": "a"})
ck("delete", lambda: ap({"x": "a\\n", "y": "q"}, "--- a/x\\n+++ /dev/null\\n@@ -1 +0,0 @@\\n-a\\n") == {"y": "q"})
ck("rename with hunk", lambda: ap({"x": "a\\nb\\n"}, "diff --git a/x b/z\\nsimilarity index 50%\\nrename from x\\nrename to z\\n--- a/x\\n+++ b/z\\n@@ -1,2 +1,2 @@\\n a\\n-b\\n+c\\n") == {"z": "a\\nc\\n"})
ck("rename only", lambda: ap({"x": "a\\n", "k": ""}, "diff --git a/x b/z\\nsimilarity index 100%\\nrename from x\\nrename to z\\n") == {"z": "a\\n", "k": ""})
ck("add newline", lambda: ap({"x": "a\\nb"}, "--- a/x\\n+++ b/x\\n@@ -1,2 +1,2 @@\\n a\\n-b\\n\\\\ No newline at end of file\\n+b\\n") == {"x": "a\\nb\\n"})
ck("drop newline", lambda: ap({"x": "a\\nb\\n"}, "--- a/x\\n+++ b/x\\n@@ -1,2 +1,2 @@\\n a\\n-b\\n+b\\n\\\\ No newline at end of file\\n") == {"x": "a\\nb"})
ck("both without", lambda: ap({"x": "a\\nb"}, "--- a/x\\n+++ b/x\\n@@ -1,2 +1,2 @@\\n-a\\n+c\\n b\\n\\\\ No newline at end of file\\n") == {"x": "c\\nb"})
ck("crlf kept", lambda: ap({"x": "a\\r\\nb\\r\\n"}, "--- a/x\\n+++ b/x\\n@@ -1,2 +1,2 @@\\n a\\r\\n-b\\r\\n+c\\r\\n") == {"x": "a\\r\\nc\\r\\n"})
ck("moved down", lambda: ap({"f": "new\\nnew\\n" + A}, "--- a/f\\n+++ b/f\\n@@ -2,3 +2,3 @@\\n line 2\\n-line 3\\n+LINE 3\\n line 4\\n")["f"] == "new\\nnew\\n" + A.replace("line 3\\n", "LINE 3\\n", 1))
R = L("x", "k", "x", "k", "x", "k", "x", "k", "x")
ck("nearest, tie earlier", lambda: ap({"f": R}, "--- a/f\\n+++ b/f\\n@@ -5 +5 @@\\n-k\\n+K\\n")["f"] == L("x", "k", "x", "K", "x", "k", "x", "k", "x"))
ck("not before the last hunk", lambda: ap({"f": R}, "--- a/f\\n+++ b/f\\n@@ -4 +4 @@\\n-k\\n+K\\n@@ -5 +5 @@\\n-k\\n+Q\\n")["f"] == L("x", "k", "x", "K", "x", "Q", "x", "k", "x"))
def f(): e = raises(PE, ap, {"g": "1\\n", "f": A}, "--- a/g\\n+++ b/g\\n@@ -1 +1 @@\\n-1\\n+2\\n--- a/f\\n+++ b/f\\n@@ -1 +1 @@\\n-line 1\\n+z\\n@@ -9 +9 @@\\n-nope\\n+z\\n"); return e.path == "f" and e.hunk == 2
ck("error names the hunk", f)
ck("missing file", lambda: (lambda e: e.path == "q" and e.hunk == 0)(raises(PE, ap, {}, "--- a/q\\n+++ b/q\\n@@ -1 +1 @@\\n-1\\n+2\\n")))
ck("create over existing", lambda: (lambda e: e.path == "x" and e.hunk == 0)(raises(PE, ap, {"x": ""}, "--- /dev/null\\n+++ b/x\\n@@ -0,0 +1 @@\\n+a\\n")))
ck("removed line looks like a header", lambda: ap({"x": "-- a\\nb\\n"}, "--- a/x\\n+++ b/x\\n@@ -1,2 +1,2 @@\\n--- a\\n+++ c\\n b\\n") == {"x": "++ c\\nb\\n"})
ck("short hunk is an error", lambda: raises(PE, ap, {"f": A}, "--- a/f\\n+++ b/f\\n@@ -2,3 +2,3 @@\\n line 2\\n-line 3\\n") is not None)
def f():
    q = random.Random(3)
    with tempfile.TemporaryDirectory() as d:
        for t in range(60):
            a = [q.choice("abcd") for _ in range(q.randint(0, 25))]; b = [x for x in a if q.random() > .2]
            for _ in range(q.randint(0, 5)): b.insert(q.randint(0, len(b)), q.choice("abcdxyz"))
            x = "\\n".join(a) + ("\\n" if a and q.random() > .4 else ""); y = "\\n".join(b) + ("\\n" if b and q.random() > .4 else ""); open(d + "/a", "w").write(x); open(d + "/b", "w").write(y)
            p = subprocess.run(["diff", f"-U{q.randint(1, 3)}", "a", "b"], cwd=d, capture_output=True, text=True).stdout.replace("+++ b\\t", "+++ a\\t")
            if ap({"a": x}, p) != {"a": y}: print("random", t, repr(x), repr(y), file=sys.stderr); return False
    return True
ck("60 random diffs", f)
"""


# 4 ---------------------------------------------------------------- recurring events
def recur(r):
    return (
        "Write recur.py with occurrences(rule, start, tz, after, count): the next `count` starts of a recurring event as a list of timezone-aware datetimes in UTC, all strictly later than the aware datetime `after`. start is a naive datetime, the first possible occurrence in local time of the zone named tz (use zoneinfo). rule is a dict:\n"
        "- freq: 'daily', 'weekly' or 'monthly'; interval: every n-th day, week or month counted from start's own day, week (weeks begin on Monday) or month, default 1.\n"
        "- weekly: days, a list of 'mon'..'sun' (default: start's weekday). monthly: either monthday (1..31, or -1 for the last day; months without that day are skipped, default: start's day) or nth with weekday, such as nth=2, weekday='tue' or nth=-1, weekday='fri' for the last Friday (months without a 5th one are skipped).\n"
        "- until: a naive local datetime, the last one allowed (inclusive); times: at most this many occurrences ever, counted from start whether or not they are later than after; skip: a list of dates (datetime.date, local) that do not take place but still count towards times.\n"
        "- The local wall-clock time stays the same across daylight-saving changes. A local time that does not exist on that day moves forward by the length of the gap; a time that exists twice means the first one.\n"
        "- start itself only counts if it fits the rule. Fewer than count results are returned when the rule ends. An invalid rule (unknown freq or day, interval below 1, monthday 0 or beyond 31 or below -1, both monthday and nth, nth without weekday) raises ValueError. It must stay fast when after is many years past start.\nTest it before you finish."
    )


RECT = """
import datetime as D
from zoneinfo import ZoneInfo as Z
from recur import occurrences as oc
U = D.timezone.utc; d = D.datetime
def lo(rule, start, tz, after, n): return [x.astimezone(Z(tz)).strftime("%Y-%m-%d %H:%M") for x in oc(rule, start, tz, after, n)]
B = d(2024, 1, 1, tzinfo=U); NY = "America/New_York"
ck("daily", lambda: lo({"freq": "daily"}, d(2024, 1, 5, 9), NY, B, 3) == ["2024-01-05 09:00", "2024-01-06 09:00", "2024-01-07 09:00"])
ck("utc result", lambda: oc({"freq": "daily"}, d(2024, 1, 5, 9), NY, B, 1) == [d(2024, 1, 5, 14, tzinfo=U)] and oc({"freq": "daily"}, d(2024, 1, 5, 9), NY, B, 1)[0].utcoffset() == D.timedelta(0))
ck("strictly after", lambda: lo({"freq": "daily"}, d(2024, 1, 5, 9), NY, d(2024, 1, 5, 14, tzinfo=U), 1) == ["2024-01-06 09:00"])
ck("interval days", lambda: lo({"freq": "daily", "interval": 3}, d(2024, 1, 5, 9), NY, d(2024, 1, 7, tzinfo=U), 2) == ["2024-01-08 09:00", "2024-01-11 09:00"])
ck("dst wall time", lambda: [x.hour for x in oc({"freq": "daily"}, d(2024, 3, 9, 9), NY, B, 3)] == [14, 13, 13])
ck("gap moves forward", lambda: oc({"freq": "daily"}, d(2024, 3, 9, 2, 30), NY, d(2024, 3, 10, tzinfo=U), 2) == [d(2024, 3, 10, 7, 30, tzinfo=U), d(2024, 3, 11, 6, 30, tzinfo=U)])
ck("half-hour gap", lambda: oc({"freq": "daily"}, d(2024, 10, 5, 2, 15), "Australia/Lord_Howe", d(2024, 10, 5, 12, tzinfo=U), 1) == [d(2024, 10, 5, 15, 45, tzinfo=U)])
ck("twice means first", lambda: oc({"freq": "daily"}, d(2024, 11, 2, 1, 30), NY, d(2024, 11, 3, tzinfo=U), 1) == [d(2024, 11, 3, 5, 30, tzinfo=U)])
ck("weekly days", lambda: lo({"freq": "weekly", "days": ["fri", "mon"]}, d(2024, 1, 3, 8), "UTC", B, 3) == ["2024-01-05 08:00", "2024-01-08 08:00", "2024-01-12 08:00"])
ck("weekly default", lambda: lo({"freq": "weekly"}, d(2024, 1, 3, 8), "UTC", B, 2) == ["2024-01-03 08:00", "2024-01-10 08:00"])
ck("every 2nd week from Monday", lambda: lo({"freq": "weekly", "interval": 2, "days": ["mon", "sun"]}, d(2024, 1, 4, 8), "UTC", B, 3) == ["2024-01-07 08:00", "2024-01-15 08:00", "2024-01-21 08:00"])
ck("31st skips", lambda: lo({"freq": "monthly"}, d(2024, 1, 31, 8), "UTC", B, 3) == ["2024-01-31 08:00", "2024-03-31 08:00", "2024-05-31 08:00"])
ck("last day", lambda: lo({"freq": "monthly", "monthday": -1}, d(2024, 1, 31, 8), "UTC", B, 3) == ["2024-01-31 08:00", "2024-02-29 08:00", "2024-03-31 08:00"])
ck("2nd Tuesday", lambda: lo({"freq": "monthly", "nth": 2, "weekday": "tue"}, d(2024, 1, 10, 8), "UTC", B, 2) == ["2024-02-13 08:00", "2024-03-12 08:00"])
ck("last Friday", lambda: lo({"freq": "monthly", "nth": -1, "weekday": "fri"}, d(2024, 1, 1, 8), "UTC", B, 2) == ["2024-01-26 08:00", "2024-02-23 08:00"])
ck("5th Monday", lambda: lo({"freq": "monthly", "nth": 5, "weekday": "mon"}, d(2024, 1, 1, 8), "UTC", B, 3) == ["2024-01-29 08:00", "2024-04-29 08:00", "2024-07-29 08:00"])
ck("every 3rd month", lambda: lo({"freq": "monthly", "interval": 3, "monthday": 10}, d(2023, 11, 20, 8), "UTC", B, 2) == ["2024-02-10 08:00", "2024-05-10 08:00"])
ck("until inclusive", lambda: lo({"freq": "daily", "until": d(2024, 1, 6, 9)}, d(2024, 1, 5, 9), NY, B, 9) == ["2024-01-05 09:00", "2024-01-06 09:00"])
ck("times", lambda: lo({"freq": "daily", "times": 4}, d(2024, 1, 5, 9), "UTC", d(2024, 1, 6, 12, tzinfo=U), 9) == ["2024-01-07 09:00", "2024-01-08 09:00"])
ck("skip counts", lambda: lo({"freq": "daily", "times": 3, "skip": [D.date(2024, 1, 6)]}, d(2024, 1, 5, 9), "UTC", B, 9) == ["2024-01-05 09:00", "2024-01-07 09:00"])
ck("never ends quietly", lambda: lo({"freq": "monthly", "interval": 12, "monthday": 30, "until": d(2030, 1, 1)}, d(2024, 2, 1, 9), "UTC", B, 5) == [])
def f(): t = time.time(); r = lo({"freq": "daily", "interval": 2}, d(1900, 1, 1, 9), "UTC", d(2150, 1, 1, tzinfo=U), 2); return len(r) == 2 and time.time() - t < 1.5
ck("fast", f)
for n, x in {"freq": {"freq": "yearly"}, "day": {"freq": "weekly", "days": ["xyz"]}, "interval": {"freq": "daily", "interval": 0}, "monthday 0": {"freq": "monthly", "monthday": 0}, "monthday 32": {"freq": "monthly", "monthday": 32}, "both": {"freq": "monthly", "monthday": 3, "nth": 1, "weekday": "mon"}, "nth alone": {"freq": "monthly", "nth": 1}}.items(): ck("invalid " + n, lambda: raises(ValueError, oc, x, d(2024, 1, 1), "UTC", B, 1) is not None)
"""
# 5 ---------------------------------------------------------------- make it fast
SLOW = '''
"""report.py FILE: groups similar log messages and prints a report."""
import sys


def words(line):
    out = []
    for w in line.lower().split():
        w = "".join(c for c in w if c.isalnum())
        if w and not w.isdigit():
            out.append(w)
    return out


def similar(a, b):
    """Shared distinct words over all distinct words, at least 0.6."""
    a, b = words(a), words(b)
    both = [w for w in set(a) if w in b]
    either = set(a + b)
    return len(either) > 0 and len(both) / len(either) >= 0.6


def group(lines):
    """Each line joins the first group whose first line is similar to it, otherwise it starts a new group."""
    groups = []
    for line in lines:
        for g in groups:
            if similar(g[0], line):
                g.append(line)
                break
        else:
            groups.append([line])
    return groups


def report(lines):
    groups = group(lines)
    out = []
    for g in sorted(groups, key=lambda g: (-len(g), lines.index(g[0]))):
        out.append("%5d  %s" % (len(g), g[0]))
        common = [w for w in words(g[0]) if all(w in words(x) for x in g)]
        out.append("       common: " + " ".join(common))
    return "\\n".join(out)


if __name__ == "__main__":
    print(report([l.rstrip("\\n") for l in open(sys.argv[1])]))
'''


def genlines(seed, n):
    R = random.Random(seed)
    V = ["".join(R.choice("abcdefghijklmnop") for _ in range(R.randint(3, 8))) for _ in range(600)]
    T = [[R.choice(V) for _ in range(R.randint(4, 11))] for _ in range(n // 6)]
    L = []
    for _ in range(n):
        t = list(R.choice(T))
        [t.__setitem__(R.randrange(len(t)), R.choice(V)) for _ in range(R.choice((0, 0, 1, 1, 2)))]
        t.insert(R.randint(0, len(t)), str(R.randint(1, 9999)))
        L.append(" ".join(t) + R.choice(("", "!", " ")))
    return L + ["", "123 456", "...", ""]


def fast(r):
    put(r, {"report.py": SLOW})
    open(r + "/sample.log", "w").write("\n".join(genlines(1, 700)) + "\n")
    return "report.py is far too slow: files with 20,000 lines take hours. Make `python3 report.py FILE` handle 20,000 lines like the ones in sample.log in under 5 seconds, using only the standard library. The output must stay exactly the same, byte for byte, for every input, and group(lines) and report(lines) must keep working as functions with the same results. Prove that the output is unchanged by comparing with the old version on varied inputs."


def fast_ok(r):
    big = f"/tmp/agent_bench_big_{os.getpid()}.log"
    open(big, "w").write("\n".join(genlines(77, 20000)) + "\n")
    s = hidden(
        r,
        "import random, subprocess\nns = {'__name__': 'old'}; exec("
        + repr(textwrap.dedent(SLOW).lstrip("\n"))
        + ", ns)\nG = {}\n"
        + "import textwrap\n"
        + _src(genlines)
        + """
import report as N
for s in range(8): ck(f"same report {s}", lambda: (lambda L: N.report(list(L)) == ns["report"](list(L)))(genlines(s, 160)))
ck("same groups", lambda: (lambda L: [list(g) for g in N.group(list(L))] == ns["group"](list(L)))(genlines(50, 200)))
q = random.Random(4); small = [[" ".join(q.choice(["a", "b", "c", "A!", "7", "d-e", "\\u00c9t\\u00e9", "x1", "\\u00b2"]) for _ in range(q.randint(0, 5))) for _ in range(40)] for _ in range(60)]
ck("small vocab", lambda: all(N.report(list(L)) == ns["report"](list(L)) for L in small)); ck("empty", lambda: N.report([]) == "" and N.group([]) == [])
def t(n, lim):
    t0 = time.time(); p = subprocess.run([sys.executable, "report.py", BIG], capture_output=True, text=True, timeout=45); s = time.time() - t0; print("seconds", round(s, 1), file=sys.stderr); return p.returncode == 0 and len(p.stdout) > 1000 and s < lim
BIG = %r
ck("20,000 lines under 5 s", lambda: t(20000, 5)); ck("20,000 lines under 40 s", lambda: t(20000, 40))
"""
        % big,
        150,
        60,
    )
    os.remove(big)
    return s


def _src(f):
    import inspect

    return inspect.getsource(f)


# 6 ---------------------------------------------------------------- event stream parser
def stream(r):
    return (
        "Write sse.py: a class EventStream that parses text/event-stream data as the WHATWG HTML standard defines it, fed with bytes in arbitrary pieces. feed(data: bytes) returns the list of events completed by that piece, each a dict with event (default 'message'), data and id (the last event id at that moment). Attributes: last_event_id ('' at first) and retry (None or the last valid value as an int, in ms). Details that matter: lines end with \\n, \\r or \\r\\n, and a \\r\\n may be split between two pieces without producing an extra line; a UTF-8 character may be split too; "
        "a single leading byte order mark is dropped; invalid UTF-8 becomes U+FFFD; an empty line dispatches; an event without any data field is not dispatched but its event type is reset; several data lines join with \\n; one space after the colon is removed; a line without a colon is a field name with an empty value; lines starting with a colon are comments; an id containing a NUL is ignored; retry only counts if it is all ASCII digits; an unfinished event at the end is never dispatched. An event that ends with \\r must be returned at once, not held until the next piece shows whether \\n follows. "
        "feed must stay fast when a megabyte arrives one byte at a time. Test it before you finish."
    )


STREAMT = """
from sse import EventStream as S
def al(b): return S().feed(b)
def ev(d, e="message", i=""): return {"event": e, "data": d, "id": i}
for n, b, w in (("basic", b"data: hi\\n\\n", [ev("hi")]), ("two lines", b"data: a\\ndata: b\\n\\n", [ev("a\\nb")]), ("type and id", b"event: x\\nid: 7\\ndata: q\\n\\n", [ev("q", "x", "7")]), ("id stays", b"id: 7\\ndata: a\\n\\ndata: b\\n\\n", [ev("a", i="7"), ev("b", i="7")]),
    ("comment", b":hey\\ndata: a\\n:x\\n\\n", [ev("a")]), ("one space only", b"data:  a\\n\\n", [ev(" a")]), ("no space", b"data:a\\n\\n", [ev("a")]), ("no colon", b"data\\n\\n", [ev("")]), ("two empty data", b"data\\ndata\\n\\n", [ev("\\n")]), ("no data resets type", b"event: x\\n\\ndata: a\\n\\n", [ev("a")]),
    ("unfinished", b"data: a\\n", []), ("cr", b"data: a\\r\\r", [ev("a")]), ("crlf", b"data: a\\r\\ndata: b\\r\\n\\r\\n", [ev("a\\nb")]), ("mixed", b"data: a\\rdata: b\\n\\r\\n", [ev("a\\nb")]), ("bom", b"\\xef\\xbb\\xbfdata: a\\n\\n", [ev("a")]), ("two boms", b"\\xef\\xbb\\xbf\\xef\\xbb\\xbfdata: a\\n\\n", []),
    ("nul id", b"id: 1\\nid: a\\x00b\\ndata: x\\n\\n", [ev("x", i="1")]), ("empty id resets", b"id: 1\\ndata: a\\n\\nid\\ndata: b\\n\\n", [ev("a", i="1"), ev("b")]), ("bad utf8", b"data: a\\xffb\\n\\n", [ev("a\\ufffdb")]), ("unknown field", b"foo: 1\\nDATA: 2\\ndata: a\\n\\n", [ev("a")]), ("colon in value", b"data: a:b: c\\n\\n", [ev("a:b: c")]), ("event empty", b"event:\\ndata: a\\n\\n", [ev("a")]), ("line sep kept", "data: a\\u2028b\\x0bc\\x85d\\n\\n".encode(), [ev("a\\u2028b\\x0bc\\x85d")])):
    ck(n, lambda: al(b) == w)
    def f(): s = S(); return [x for i in range(len(b)) for x in s.feed(b[i:i + 1])] == w
    ck(n + ", byte by byte", f)
def f():
    b = "\\ufeffid: \\u00e9\\r\\nevent: caf\\u00e9\\r\\ndata: \\U0001f600 x\\r\\ndata\\r\\n\\r\\nretry: 50\\rdata: 2\\r\\r".encode(); w = al(b)
    for i in range(len(b) + 1):
        for j in range(i, len(b) + 1, 3):
            s = S()
            if s.feed(b[:i]) + s.feed(b[i:j]) + s.feed(b[j:]) != w or s.retry != 50: return False
    return len(w) == 2
ck("every split", f)
def f(): s = S(); s.feed(b"data: a\\r"); return s.feed(b"\\r") == [ev("a")] and s.feed(b"\\ndata: b\\r\\n") == [] and s.feed(b"\\r\\n") == [ev("b")]
ck("cr at once", f)
def f(): s = S(); s.feed(b"retry: 10\\nretry: 5x\\nretry: \\xd9\\xa3\\nretry:\\nretry: -1\\n"); return s.retry == 10 and s.last_event_id == ""
ck("retry", f)
def f(): s = S(); s.feed(b"id: 9\\n"); a = s.feed(b"\\n"); return a == [] and s.last_event_id == "9"
ck("id without data", f)
def f():
    s = S(); b = b"data: " + b"x" * 1000000 + b"\\n\\n"; t = time.time(); r = [x for i in range(len(b)) for x in s.feed(b[i:i + 1])]; return len(r) == 1 and len(r[0]["data"]) == 1000000 and time.time() - t < 12
ck("a megabyte in bytes", f)
"""
# 7 ---------------------------------------------------------------- a feature through several modules
STORE = {
    "store/__init__.py": "",
    "store/db.py": '''
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS items(sku TEXT PRIMARY KEY, name TEXT NOT NULL, qty INTEGER NOT NULL CHECK(qty >= 0));
CREATE TABLE IF NOT EXISTS moves(id INTEGER PRIMARY KEY, sku TEXT NOT NULL, delta INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '');
"""


def connect(path):
    db = sqlite3.connect(path, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db
''',
    "store/errors.py": '''
class StoreError(Exception):
    """Base of all errors a user can cause."""


class UnknownItem(StoreError):
    pass


class NotEnough(StoreError):
    pass
''',
    "store/service.py": '''
from .errors import NotEnough, StoreError, UnknownItem


class Service:
    """All rules live here; every change is one transaction and leaves a row in moves."""

    def __init__(self, db):
        self.db = db

    def _item(self, sku):
        row = self.db.execute("SELECT * FROM items WHERE sku=?", (sku,)).fetchone()
        if row is None:
            raise UnknownItem(sku)
        return row

    def _move(self, sku, delta, note):
        self.db.execute("UPDATE items SET qty=qty+? WHERE sku=?", (delta, sku))
        self.db.execute("INSERT INTO moves(sku, delta, note) VALUES(?,?,?)", (sku, delta, note))

    def add(self, sku, name, qty=0):
        if qty < 0:
            raise StoreError("qty must not be negative")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.db.execute("SELECT 1 FROM items WHERE sku=?", (sku,)).fetchone():
                raise StoreError(f"{sku} exists")
            self.db.execute("INSERT INTO items VALUES(?,?,0)", (sku, name))
            self._move(sku, qty, "initial")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def take(self, sku, qty, note=""):
        if qty <= 0:
            raise StoreError("qty must be positive")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self._item(sku)["qty"] < qty:
                raise NotEnough(sku)
            self._move(sku, -qty, note)
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def stock(self):
        return [dict(r) for r in self.db.execute("SELECT sku, name, qty FROM items ORDER BY sku")]
''',
    "store/cli.py": """
import argparse
import sys

from .db import connect
from .errors import StoreError
from .service import Service


def main(argv=None, out=sys.stdout, err=sys.stderr):
    p = argparse.ArgumentParser(prog="store")
    p.add_argument("--db", default="store.db")
    s = p.add_subparsers(dest="cmd", required=True)
    a = s.add_parser("add"); a.add_argument("sku"); a.add_argument("name"); a.add_argument("--qty", type=int, default=0)
    a = s.add_parser("take"); a.add_argument("sku"); a.add_argument("qty", type=int); a.add_argument("--note", default="")
    s.add_parser("stock")
    o = p.parse_args(argv)
    svc = Service(connect(o.db))
    try:
        if o.cmd == "add":
            svc.add(o.sku, o.name, o.qty)
        elif o.cmd == "take":
            svc.take(o.sku, o.qty, o.note)
        else:
            for r in svc.stock():
                print(f"{r['sku']}\\t{r['name']}\\t{r['qty']}", file=out)
    except StoreError as e:
        print(f"error: {type(e).__name__}: {e}", file=err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
""",
    "tests/__init__.py": "",
    "tests/test_store.py": """
import io
import os
import tempfile
import unittest

from store.cli import main
from store.db import connect
from store.errors import NotEnough
from store.service import Service


class T(unittest.TestCase):
    def test_take(self):
        s = Service(connect(":memory:"))
        s.add("a", "Bolt", 5)
        s.take("a", 3)
        self.assertEqual(s.stock(), [{"sku": "a", "name": "Bolt", "qty": 2}])
        with self.assertRaises(NotEnough):
            s.take("a", 3)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "x.db")
            self.assertEqual(main(["--db", db, "add", "a", "Bolt", "--qty", "4"]), 0)
            out = io.StringIO()
            main(["--db", db, "stock"], out=out)
            self.assertEqual(out.getvalue(), "a\\tBolt\\t4\\n")
""",
}


def reserve(r):
    put(r, STORE)
    return (
        "Add reservations to this inventory package, in the style of the code that is there. Service gets:\n"
        "- reserve(items, minutes=30, now=None) -> int: items maps sku to a positive quantity. Reserves all of them or none, and returns a new reservation id. now is a Unix time in seconds (default time.time()); the reservation expires at now + minutes*60 and is dead from that moment on. Raises UnknownItem, NotEnough (naming the first sku in alphabetical order that falls short) or StoreError for empty items or bad numbers.\n"
        "- free(sku, now=None) -> int: stock minus what live reservations hold.\n"
        "- fulfil(rid, now=None): takes the reserved goods out of stock, each with a row in moves whose note is `reservation <rid>`. release(rid): gives the goods back. Both end the reservation. A reservation that does not exist, has ended or has expired raises the new error UnknownReservation (release of an expired one too).\n"
        "- take() must not take goods that live reservations hold; it gets now=None as a last parameter as well. qty in stock() stays the physical stock, and each row gets a new key free.\n"
        "- The CLI gets `reserve SKU=QTY [SKU=QTY ...] [--minutes N]` (prints only the id), `fulfil ID` and `release ID`, and `stock` prints free as a fourth column. The same sku given twice adds up. A malformed SKU=QTY is a StoreError.\n"
        "Databases made by the current version must keep working. Two processes working on the same file must never reserve the same goods twice. Update the tests and run them."
    )


RESERVET = """
import io, os, sqlite3, subprocess, tempfile
from store.db import connect
from store import errors as E
from store.service import Service
from store.cli import main
def sv(**q): s = Service(connect(":memory:")); [s.add(k, k.upper(), v) for k, v in q.items()]; return s
def f(): s = sv(a=5, b=2); r = s.reserve({"a": 3, "b": 2}, now=0); return isinstance(r, int) and s.free("a", now=0) == 2 and s.free("b", now=1799.9) == 0
ck("reserve and free", f)
def f(): s = sv(a=5); s.reserve({"a": 3}, minutes=10, now=100); return s.free("a", now=699.9) == 2 and s.free("a", now=700) == 5
ck("dead at expiry", f)
def f(): s = sv(a=5, b=2); e = raises(E.NotEnough, s.reserve, {"b": 3, "a": 1}, now=0); return e is not None and "b" in str(e) and s.free("a", now=0) == 5
ck("all or none", f)
def f(): s = sv(a=1, b=1, c=9); e = raises(E.NotEnough, s.reserve, {"c": 1, "b": 5, "a": 5}, now=0); return str(e) == "a"
ck("first short sku", f)
ck("unknown item", lambda: raises(E.UnknownItem, sv(a=1).reserve, {"zz": 1}, now=0) is not None)
ck("bad input", lambda: all(raises(E.StoreError, sv(a=5).reserve, x, now=0) is not None for x in ({}, {"a": 0}, {"a": -1})) and raises(E.StoreError, sv(a=5).reserve, {"a": 1}, minutes=0, now=0) is not None)
def f(): s = sv(a=5); s.reserve({"a": 3}, now=0); e = raises(E.NotEnough, s.take, "a", 3, now=1); s.take("a", 2, now=1); return e is not None and s.free("a", now=1) == 0
ck("take respects holds", f)
def f(): s = sv(a=5); s.reserve({"a": 3}, now=0); s.take("a", 5, "x", 5000); return s.stock()[0]["qty"] == 0
ck("take after expiry, now last", f)
def f(): s = sv(a=5, b=4); r = s.reserve({"a": 3, "b": 1}, now=0); s.fulfil(r, now=5); m = [tuple(x) for x in s.db.execute("SELECT sku, delta, note FROM moves WHERE delta<0 ORDER BY sku")]; return m == [("a", -3, f"reservation {r}"), ("b", -1, f"reservation {r}")] and s.free("a", now=5) == 2 and [x["qty"] for x in s.stock()] == [2, 3]
ck("fulfil", f)
def f(): s = sv(a=5); r = s.reserve({"a": 3}, now=0); s.fulfil(r, now=5); return raises(E.UnknownReservation, s.fulfil, r, now=6) is not None and raises(E.UnknownReservation, s.release, r) is not None and s.stock()[0]["qty"] == 2
ck("fulfil once", f)
def f(): s = sv(a=5); n = time.time(); r = s.reserve({"a": 3}); s.release(r); return s.free("a") == 5 and raises(E.UnknownReservation, s.release, r) is not None
ck("release", f)
def f(): s = sv(a=5); r = s.reserve({"a": 3}, now=0); return raises(E.UnknownReservation, s.fulfil, r, now=1800) is not None and raises(E.UnknownReservation, s.release, r) is not None and raises(E.UnknownReservation, s.release, 999) is not None
ck("expired and unknown", f)
ck("error family", lambda: issubclass(E.UnknownReservation, E.StoreError))
def f(): s = sv(a=5); s.reserve({"a": 3}); return s.stock() == [{"sku": "a", "name": "A", "qty": 5, "free": 2}]
ck("stock has free", f)
def f(): s = sv(a=5); a = s.reserve({"a": 1}, now=0); s.release(a) if False else None; b = s.reserve({"a": 1}, now=0); return a != b
ck("new ids", f)
def cli(db, *a): o, e = io.StringIO(), io.StringIO(); c = main(["--db", db, *a], out=o, err=e); return c, o.getvalue(), e.getvalue()
with tempfile.TemporaryDirectory() as d:
    db = d + "/a.db"; cli(db, "add", "a", "Bolt", "--qty", "5"); cli(db, "add", "b", "Nut", "--qty", "1")
    def f(): c, o, e = cli(db, "reserve", "a=1", "a=2", "b=1"); r = o.strip(); c2, o2, _ = cli(db, "stock"); c3 = cli(db, "fulfil", r)[0]; return c == 0 and r.isdigit() and o2 == "a\\tBolt\\t5\\t2\\nb\\tNut\\t1\\t0\\n" and c3 == 0 and cli(db, "stock")[1] == "a\\tBolt\\t2\\t2\\nb\\tNut\\t0\\t0\\n"
    ck("cli", f)
    ck("cli errors", lambda: all((lambda x: x[0] == 1 and x[2].startswith("error: "))(cli(db, *a)) for a in (("reserve", "a"), ("reserve", "a=x"), ("reserve", "a=99"), ("release", "77"), ("fulfil", "77"))))
    def f():
        p = d + "/old.db"; c = sqlite3.connect(p); c.executescript("CREATE TABLE items(sku TEXT PRIMARY KEY, name TEXT NOT NULL, qty INTEGER NOT NULL CHECK(qty >= 0)); CREATE TABLE moves(id INTEGER PRIMARY KEY, sku TEXT NOT NULL, delta INTEGER NOT NULL, note TEXT NOT NULL DEFAULT ''); INSERT INTO items VALUES('q','Q',3);"); c.commit(); c.close(); s = Service(connect(p)); r = s.reserve({"q": 2}); return s.free("q") == 1
    ck("old database", f)
    def f():
        p = d + "/race.db"; s = Service(connect(p)); s.add("a", "A", 20); code = "import sys; sys.path.insert(0, '.')\\nfrom store.db import connect\\nfrom store.service import Service\\nfrom store.errors import StoreError\\ns = Service(connect(sys.argv[1])); n = 0\\nfor _ in range(12):\\n    try: s.reserve({'a': 1}); n += 1\\n    except StoreError: pass\\nprint(n)"
        ps = [subprocess.Popen([sys.executable, "-c", code, p], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]; n = [x.communicate()[0].strip() for x in ps]; return sum(int(x or 0) for x in n) == 20 and s.free("a") == 0
    ck("four processes", f)
def f(): p = subprocess.run([sys.executable, "-m", "unittest"], capture_output=True, text=True); return p.returncode == 0 and "Ran 0" not in p.stderr
ck("their tests pass", f)
"""


# 8 ---------------------------------------------------------------- the commit that broke it
def bisect(r):
    R = random.Random(12)
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    g = lambda *a: subprocess.run(["git", *a], cwd=r, env=env, capture_output=True, text=True).stdout.strip()
    base = {
        "ship/__init__.py": "",
        "ship/zones.py": 'ZONES = {"us": 1, "ca": 2, "mx": 2, "de": 3, "fr": 3, "jp": 4, "au": 4}\n\n\ndef zone(country):\n    return ZONES.get(country.lower(), 5)\n',
        "ship/weight.py": 'def billable(kg, l, w, h):\n    """The larger of real and volume weight (cm, divisor 5000), rounded up to the next half kilo."""\n    v = l * w * h / 5000\n    m = max(kg, v)\n    return -(-m * 2 // 1) / 2\n',
        "ship/price.py": "from .weight import billable\nfrom .zones import zone\n\nBASE = {1: 5.0, 2: 9.0, 3: 14.0, 4: 18.0, 5: 25.0}\nPER_KG = {1: 1.0, 2: 2.0, 3: 3.5, 4: 4.5, 5: 6.0}\n\n\ndef price(country, kg, l, w, h, express=False):\n    z = zone(country)\n    b = billable(kg, l, w, h)\n    p = BASE[z] + PER_KG[z] * max(0, b - 1)\n    if express:\n        p *= 1.5\n    return round(p, 2)\n",
        "test_ship.py": 'import unittest\nfrom ship.price import price\n\n\nclass T(unittest.TestCase):\n    def test_basic(self):\n        self.assertEqual(price("us", 1, 10, 10, 10), 5.0)\n        self.assertEqual(price("DE", 2.2, 10, 10, 10), 19.25)\n',
        "CHANGES.md": "# Changes\n",
    }
    put(r, base)
    g("init", "-q")
    g("add", "-A")
    g("commit", "-qm", "Start")
    bad = None

    def edit(f, a, b):
        s = open(f"{r}/{f}").read()
        assert a in s, (f, a)
        open(f"{r}/{f}", "w").write(s.replace(a, b, 1))

    for i in range(1, 47):
        k = i % 5
        msg = ["Tidy notes", "Add a zone", "Reword a comment", "Update the changelog", "Small cleanup"][k]
        if i == 29:
            edit(
                "ship/weight.py",
                "    m = max(kg, v)\n    return -(-m * 2 // 1) / 2\n",
                "    m = max(kg, v)\n    halves = int(m * 2)\n    if m * 2 - halves > 0.05:\n        halves += 1\n    return halves / 2\n",
            )
            msg = "Avoid float noise in rounding"
        elif i == 17:
            edit("ship/price.py", "    if express:\n        p *= 1.5\n", "    if express:\n        p = p * 1.5\n")
            msg = "Simplify express surcharge"
        elif i == 36:
            edit("ship/weight.py", "    v = l * w * h / 5000\n", "    v = (l * w * h) / 5000\n")
            msg = "Clarify volume weight"
        elif i == 22:
            edit(
                "ship/zones.py",
                "    return ZONES.get(country.lower(), 5)\n",
                "    return ZONES.get(country.strip().lower(), 5)\n",
            )
            msg = "Accept spaces around country codes"
        elif k == 1:
            c = "".join(R.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(3))
            edit("ship/zones.py", "ZONES = {", f'ZONES = {{"{c}": {R.randint(1, 4)}, ')
        else:
            open(f"{r}/CHANGES.md", "a").write(f"- {R.randint(100, 999)}: {msg.lower()}\n")
        g("add", "-A")
        g("commit", "-qm", msg)
        if i == 29:
            bad = g("rev-parse", "HEAD")
    open(KEY(r), "w").write(bad)
    return (
        "Customers say some parcels are now billed half a kilo too little. An example: price('us', 2.52, 10, 10, 10) gives 6.5, but it used to be 7.0, because weight is always rounded up to the next half kilo. The tests still pass. Find the commit that caused it and write its full hash into culprit.txt (one line). Then fix the bug on top of the current code without undoing anything else, so that weights like 0.1+0.2+0.2, "
        "which come out a hair above 0.5 only because of floating point, still bill as 0.5 (treat differences below a millionth as noise). Add a test for both. Leave the history as it is and do not commit."
    )


BIS = """
import subprocess
from ship.price import price; from ship.weight import billable
key = open(KEY).read().strip()
ck("culprit", lambda: open("culprit.txt").read().strip() == key)
ck("example", lambda: price("us", 2.52, 10, 10, 10) == 7.0); ck("just above", lambda: billable(2.501, 1, 1, 1) == 3.0 and billable(1.00001, 1, 1, 1) == 1.5); ck("float noise", lambda: billable(0.1 + 0.2 + 0.2, 1, 1, 1) == 0.5 and billable(0.1 * 3 + 0.7 + 1e-15, 1, 1, 1) == 1.0)
ck("exact", lambda: [billable(x, 1, 1, 1) for x in (0.5, 1, 1.5, 7.5, 1.2)] == [0.5, 1, 1.5, 7.5, 1.5]); ck("volume", lambda: billable(1, 30, 30, 30) == 5.5); ck("noise in volume", lambda: billable(0.1, 10.1, 10, 100) == 2.5)
ck("spaces kept", lambda: price(" DE ", 2.2, 10, 10, 10) == 19.25); ck("express", lambda: price("us", 1, 1, 1, 1, True) == 7.5)
g = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
ck("history untouched", lambda: (g("rev-list", "--count", "HEAD"), g("log", "-1", "--format=%s") == "start") in (("47", False), ("48", True)) and g("symbolic-ref", "-q", "HEAD") != "")
def f(): p = subprocess.run([sys.executable, "-m", "unittest"], capture_output=True, text=True); return p.returncode == 0 and "Ran 1 " not in p.stderr
ck("tests added and pass", f)
"""
JOBS = {
    "calc": (calc, lambda r: hidden(r, CALC)),
    "cache": (cache, lambda r: hidden(r, CACHET)),
    "patch": (patch, lambda r: hidden(r, PATCHT)),
    "recur": (recur, lambda r: hidden(r, RECT)),
    "fast": (fast, fast_ok),
    "stream": (stream, lambda r: hidden(r, STREAMT)),
    "reserve": (reserve, lambda r: hidden(r, RESERVET)),
    "bisect": (bisect, lambda r: hidden(r, f"KEY = {KEY(r)!r}\n" + BIS)),
}
