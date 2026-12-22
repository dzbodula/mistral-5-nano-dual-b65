"""Proves the checks: each must refuse the untouched project and accept a reference solution. Needs no model and no GPU: python3 selftest.py"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jobs_easy_a as A
import jobs_easy_b as B
import jobs_hard as H
from common import put, sh


def edit(repo, path, *changes):
    text = open(f"{repo}/{path}").read()
    for old, new in changes:
        assert old in text, (path, old)
        text = text.replace(old, new)
    open(f"{repo}/{path}", "w").write(text)


# ---- easy A ----


def easy_a_bugfix(r):
    edit(
        r,
        "shop/money.py",
        ('    s = s.replace("$", "")', '    neg = s.startswith("-"); s = s.lstrip("-").replace("$", "")'),
        ("return int(whole) * 100 + int(frac or 0)", 'v = int(whole) * 100 + int((frac + "00")[:2]); return -v if neg else v'),
        (
            'return "${:,}.{:02d}".format(cents // 100, cents % 100)',
            'return ("-" if cents < 0 else "") + "${:,}.{:02d}".format(abs(cents) // 100, abs(cents) % 100)',
        ),
    )
    edit(
        r,
        "shop/cart.py",
        ("items={}", "items=None"),
        ("self.items = items", "self.items = items or {}"),
        ("self.items[name] = (price, qty)", "self.items[name] = (price, qty + self.items.get(name, (0, 0))[1])"),
        ("int(t * (1 - percent_off / 100))", "(t * (100 - percent_off) + 50) // 100"),
    )


def easy_a_feature(r):
    edit(
        r,
        "notes.py",
        (
            'sub.add_parser("list")\n',
            'sub.add_parser("list")\n    q = sub.add_parser("rm"); q.add_argument("id", type=int); q = sub.add_parser("find"); q.add_argument("w"); q = sub.add_parser("stats"); q.add_argument("--json", action="store_true")\n',
        ),
        (
            "    else:\n",
            '    elif o.cmd == "rm":\n        if not any(x["id"] == o.id for x in n): raise SystemExit("no such note")\n        save([x for x in n if x["id"] != o.id]); print("removed", o.id)\n    elif o.cmd == "stats":\n        t = {}\n        for x in n:\n            for g in x["tags"]: t[g] = t.get(g, 0) + 1\n        print(json.dumps({"count": len(n), "tags": t}) if o.json else f"{len(n)} notes")\n    else:\n        if o.cmd == "find": n = [x for x in n if any(o.w.lower() in y.lower() for y in [x["text"], *x["tags"]])]\n',
        ),
    )


def easy_a_rename(r):
    for d, dirs, fs in os.walk(r):
        dirs[:] = [x for x in dirs if x != ".git"]
        for f in fs:
            s = open(f"{d}/{f}").read()
            open(f"{d}/{f}", "w").write(re.sub(r"\bcalc_dist\b", "euclidean_distance", s))


def easy_a_logs(r):
    t = {}
    o = {}
    for l in open(r + "/server.log"):
        h, x, m = re.match(r"(\S+) \[(\w+)\] (.*)", l).groups()
        h = sum(float(v) * k for v, k in zip(h.split(":"), (3600, 60, 1)))
        (t if "start" in m else o if "done" in m else {}).__setitem__(x, h)
        if "holder=" in m:
            w = m.split("holder=")[1]
    b = max(o, key=lambda x: o[x] - t[x])
    json.dump(
        {"slowest_id": b, "seconds": round(o[b] - t[b], 3), "lock_holder_id": w, "unfinished_id": (set(t) - set(o)).pop()},
        open(r + "/answer.json", "w"),
    )


def easy_a_scratch(r):
    open(r + "/md2csv.py", "w").write(r"""
import csv, re, sys
def cells(l):
    l = l.strip(); l = l[1:] if l.startswith("|") else l; l = l[:-1] if l.endswith("|") and not l.endswith("\\|") else l
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", l)]
L = []; fence = False
for l in sys.stdin.read().split("\n"):
    if l.strip().startswith("```"): fence = not fence; L.append(""); continue
    L.append("" if fence else l)
i = 0; w = csv.writer(sys.stdout, lineterminator="\n"); first = True
while i + 1 < len(L):
    if "|" in L[i] and "|" in L[i + 1] and all(re.fullmatch(r":?-+:?", c) for c in cells(L[i + 1])):
        h = cells(L[i]); first or print(); first = False; w.writerow(h); i += 2
        while i < len(L) and "|" in L[i]: c = cells(L[i]); w.writerow((c + [""] * len(h))[:len(h)]); i += 1
    else: i += 1
""")
    open(r + "/test_md2csv.py", "w").write("import unittest\nclass T(unittest.TestCase):\n    def test_a(self): pass\n")


def easy_a_helpers(r):
    n, s = (sum((i * m) % 97 for i in range(1, 121)) for m in (31, 53))
    json.dump({"north": n, "south": s, "both": n + s}, open(r + "/totals.json", "w"))


def easy_a_big(r):
    k = {f[:-3]: int(re.search(r"_BUDGET_MS = (\d+)", open(r + "/src/" + f).read())[1]) for f in os.listdir(r + "/src")}
    json.dump({**k, "total": sum(k.values())}, open(r + "/budgets.json", "w"))


# ---- easy B ----


def easy_b_dates(r):
    edit(
        r,
        "booking/ranges.py",
        ("(leave - arrive).days + 1", "(leave - arrive).days"),
        ("a[0] <= b[1] and b[0] <= a[1]", "a[0] < b[1] and b[0] < a[1]"),
        ("d.date(year, month + 1, 1)", "d.date(year + month // 12, month % 12 + 1, 1)"),
        ("(last - first).days)", "(last - first).days + 1)"),
    )


def easy_b_flags(r):
    edit(
        r,
        "report.py",
        (
            'ap.add_argument("file")',
            'ap.add_argument("file"); ap.add_argument("--top", type=int); ap.add_argument("--total", action="store_true")',
        ),
        (
            "    for row in csv.DictReader(open(o.file)):\n",
            "    rows = list(csv.DictReader(open(o.file)))\n    if o.top is not None: rows = sorted(rows, key=lambda r: -int(r['count']))[:o.top]\n    for row in rows:\n",
        ),
        ("{row['count']}\")\n", "{row['count']}\")\n    if o.total: print('total:', sum(int(r['count']) for r in rows))\n"),
    )


def easy_b_ports(r):
    sh(
        r,
        r"sed -i -E 's/\b8080\b/9090/g' config/api.toml docker-compose.yml scripts/health.sh README.md; sed -i 's/localhost:8080/localhost:9090/' client/base.py",
    )


def easy_b_merge(r):
    def m(a, b):
        for k, v in b.items():
            if v is None:
                a.pop(k, None)
            elif isinstance(v, dict) and isinstance(a.get(k), dict):
                m(a[k], v)
            else:
                a[k] = v
        return a

    a = json.loads(json.dumps(B.MG))
    json.dump(m(m(a[0], a[1]), a[2]), open(f"{r}/merged.json", "w"))


def easy_b_readme(r):
    edit(
        r,
        "README.md",
        (
            "| `--input` | `input.txt` | file to read |\n| `--threads` | `4` | how many run at once |\n",
            "".join(f"| `{f}` | `{d}` | {h} |\n" for f, d, h in B.OPT) + "| `--dry-run` | `off` | show what would happen |\n",
        ),
    )


def easy_b_dead(r):
    open(f"{r}/unused.json", "w").write(
        json.dumps(
            sorted(
                f
                for f in set(
                    re.findall(
                        r"def ([a-z]+_[a-z]+)\(",
                        "".join(open(f"{r}/app/{p}").read() for p in os.listdir(f"{r}/app") if p.endswith(".py")),
                    )
                )
                if not f.startswith("run_") and sh(r, f"grep -rhoE '= {f}\\(' app main.py")[1] == ""
            )
        )
    )


def easy_b_move(r):
    open(f"{r}/lib/text.py", "w").write(
        'import re\n\n\ndef slugify(s):\n    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")\n\n\ndef shorten(s, n):\n    return s if len(s) <= n else s[: n - 1] + "…"\n'
    )
    open(f"{r}/lib/utils.py", "w").write("import math\n\n\ndef pages(n, per=20):\n    return math.ceil(n / per)\n")
    edit(
        r,
        "site_gen.py",
        (
            "from lib.utils import pages, shorten, slugify",
            "from lib.text import shorten, slugify\nfrom lib.utils import pages",
        ),
    )
    edit(r, "feed.py", ("from lib import utils", "from lib import text"), ("utils.", "text."))


# ---- hard ----

REF = {}
REF["calc"] = {"calc.py": r"""
import math, re
class CalcError(Exception):
    def __init__(s, msg, pos): super().__init__(msg); s.pos = pos
TOK = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(\*\*|//|<=|>=|==|!=|[-+*/%()<>,]))")
F = {"min": (min, 2, None), "max": (max, 2, None), "abs": (abs, 1, 1), "round": (round, 1, 2), "sqrt": (math.sqrt, 1, 1)}
def evaluate(text, variables=None):
    V = variables or {}; T = []; i = 0
    while text[i:].strip():
        m = TOK.match(text, i)
        if not m: raise CalcError("bad character", i + len(text[i:]) - len(text[i:].lstrip()))
        k = m.lastindex; T.append((k, m.group(k), m.start(k))); i = m.end()
    T.append((0, "", len(text))); p = [0]
    def pk(): return T[p[0]][1] if T[p[0]][0] == 3 else None
    def nx(): p[0] += 1; return T[p[0] - 1]
    def bad(): raise CalcError("unexpected", T[p[0]][2])
    def ap(o, a, b, pos):
        try: return a + b if o == "+" else a - b if o == "-" else a * b if o == "*" else a / b if o == "/" else a // b if o == "//" else a % b if o == "%" else a ** b
        except (ZeroDivisionError, OverflowError) as e: raise CalcError(str(e), pos)
    def cmp():
        a = add(); r = None
        while pk() in ("<", "<=", ">", ">=", "==", "!="):
            o = nx()[1]; b = add(); q = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[o]; r = q if r is None else r and q; a = b
        return a if r is None else r
    def left(f, ops):
        a = f()
        while pk() in ops: _, o, q = nx(); a = ap(o, a, f(), q)
        return a
    def add(): return left(mul, ("+", "-"))
    def mul(): return left(un, ("*", "/", "//", "%"))
    def un():
        if pk() in ("+", "-"): o = nx()[1]; v = un(); return -v if o == "-" else +v
        return pw()
    def pw():
        a = atom()
        if pk() == "**": q = nx()[2]; return ap("**", a, un(), q)
        return a
    def atom():
        k, v, q = T[p[0]]
        if k == 1: nx(); return int(v) if v.isdigit() else float(v)
        if k == 2:
            nx()
            if pk() == "(":
                if v not in F: raise CalcError("unknown function", q)
                nx(); A = []
                if pk() != ")":
                    A.append(cmp())
                    while pk() == ",": nx(); A.append(cmp())
                if pk() != ")": bad()
                nx(); f, lo, hi = F[v]
                if len(A) < lo or hi and len(A) > hi: raise CalcError("arguments", q)
                try: return f(*A)
                except (ValueError, TypeError) as e: raise CalcError(str(e), q)
            if v not in V: raise CalcError("unknown name", q)
            return V[v]
        if v == "(": nx(); r = cmp(); (pk() == ")" or bad()); nx(); return r
        bad()
    r = cmp()
    if T[p[0]][0]: bad()
    return r
"""}
REF["cache"] = {"cache.py": r"""
import threading, time
from collections import OrderedDict
class Cache:
    def __init__(self, capacity, ttl=None, clock=time.monotonic):
        self.capacity, self.ttl, self.clock = capacity, ttl, clock; self.data = OrderedDict(); self.lock = threading.RLock(); self.hits = self.misses = 0; self.making = {}
    def _purge(self):
        n = self.clock()
        for k in [k for k, (v, e) in self.data.items() if e is not None and n >= e]: del self.data[k]
    def set(self, key, value, ttl=None):
        ttl = self.ttl if ttl is None else ttl
        with self.lock:
            self._purge(); self.data.pop(key, None)
            if ttl == 0: return
            while self.data and len(self.data) >= self.capacity: self.data.popitem(last=False)
            self.data[key] = (value, None if ttl is None else self.clock() + ttl)
    def _get(self, key):
        self._purge()
        if key in self.data: self.hits += 1; self.data.move_to_end(key); return True, self.data[key][0]
        self.misses += 1; return False, None
    def get(self, key, default=None):
        with self.lock: ok, v = self._get(key); return v if ok else default
    def __len__(self):
        with self.lock: self._purge(); return len(self.data)
    def items(self):
        with self.lock: self._purge(); return [(k, v) for k, (v, e) in self.data.items()]
    def get_or_set(self, key, make, ttl=None):
        while True:
            with self.lock:
                ok, v = self._get(key)
                if ok: return v
                f = self.making.get(key); mine = f is None
                if mine: f = self.making[key] = [threading.Event(), False, None]
            if not mine:
                f[0].wait()
                if f[1]: return f[2]
                continue
            try: v = make(); self.set(key, v, ttl); f[1:] = [True, v]; return v
            finally:
                with self.lock: del self.making[key]
                f[0].set()
"""}
REF["patch"] = {"patcher.py": r"""
import re
class PatchError(Exception):
    def __init__(s, msg, path, hunk=0): super().__init__(f"{path}: hunk {hunk}: {msg}"); s.path, s.hunk = path, hunk
H = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
def sp(t): return re.findall(r"[^\n]*\n|[^\n]+", t)
def nm(l): l = l.split("\t")[0].rstrip("\r\n"); return None if l == "/dev/null" else l[2:] if l[:2] in ("a/", "b/") else l
def apply_patch(files, diff):
    out = dict(files); L = sp(diff); i = 0; ren = None
    def move(a, b):
        if a not in out: raise PatchError("missing", a)
        if b in out: raise PatchError("exists", b)
        out[b] = out.pop(a)
    while i < len(L):
        l = L[i]
        if l.startswith("diff --git"):
            if ren and ren[1]: move(*ren)
            ren = None; i += 1; continue
        if l.startswith("rename from "): ren = [l[12:].rstrip("\n"), None]; i += 1; continue
        if l.startswith("rename to ") and ren: ren[1] = l[10:].rstrip("\n"); i += 1; continue
        if not (l.startswith("--- ") and i + 1 < len(L) and L[i + 1].startswith("+++ ")): i += 1; continue
        old, new = nm(l[4:]), nm(L[i + 1][4:]); i += 2; ren = None; path = old if old is not None else new
        if old is None:
            if new in out: raise PatchError("exists", path)
            src = []
        elif old not in out: raise PatchError("missing", path)
        else: src = sp(out[old])
        res = []; at = 0; shift = 0; h = 0
        while i < len(L) and L[i].startswith("@@"):
            m = H.match(L[i]); h += 1
            if not m: raise PatchError("bad header", path, h)
            os_, oc, _, nc = int(m[1]), int(m[2] or 1), m[3], int(m[4] or 1); oc = int(m[2]) if m[2] is not None else 1; nc = int(m[4]) if m[4] is not None else 1; i += 1; a, b = [], []; last = ()
            while len(a) < oc or len(b) < nc or (i < len(L) and L[i].startswith("\\")):
                if i >= len(L): raise PatchError("short", path, h)
                c, t = L[i][0], L[i][1:]
                if c == "\\":
                    for q in last: q[-1] = q[-1][:-1] if q[-1].endswith("\n") else q[-1]
                    i += 1; continue
                if c == " ": last = (a, b)
                elif c == "-": last = (a,)
                elif c == "+": last = (b,)
                elif c == "\n": last = (a, b); t = "\n"
                else: raise PatchError("bad line", path, h)
                for q in last: q.append(t)
                i += 1
            if len(a) != oc or len(b) != nc: raise PatchError("counts", path, h)
            e = (os_ if oc == 0 else os_ - 1) + shift; best = None
            for p in range(at, len(src) - len(a) + 1):
                if src[p:p + len(a)] == a and (best is None or abs(p - e) < abs(best - e)): best = p
            if best is None: raise PatchError("no match", path, h)
            src[best:best + len(a)] = b; at = best + len(b); shift += len(b) - len(a)
        if old is not None and new != old and new in out: raise PatchError("exists", path)
        if old is not None: del out[old]
        if new is not None: out[new] = "".join(src)
        elif src: raise PatchError("not empty", path, h)
    if ren and ren[1]: move(*ren)
    return out
"""}
REF["recur"] = {"recur.py": r"""
import calendar, datetime as D
from zoneinfo import ZoneInfo
W = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
def occurrences(rule, start, tz, after, count):
    z = ZoneInfo(tz); f = rule.get("freq"); n = rule.get("interval", 1)
    if f not in ("daily", "weekly", "monthly") or not isinstance(n, int) or n < 1: raise ValueError("rule")
    days = rule.get("days", [W[start.weekday()]]) if f == "weekly" else []
    if any(d not in W for d in days): raise ValueError("day")
    md, nth, wd = rule.get("monthday"), rule.get("nth"), rule.get("weekday")
    if f == "monthly":
        if nth is not None and (md is not None or wd is None) or wd is not None and wd not in W or md is not None and not (md == -1 or 1 <= md <= 31): raise ValueError("month")
    def dates():
        s = start.date()
        try:
            if f == "daily":
                while True: yield s; s += D.timedelta(n)
            elif f == "weekly":
                s -= D.timedelta(s.weekday()); o = sorted({W.index(d) for d in days})
                while True:
                    for x in o: yield s + D.timedelta(x)
                    s += D.timedelta(7 * n)
            else:
                m = s.year * 12 + s.month - 1
                while m < 9999 * 12:
                    y, k = divmod(m, 12); L = calendar.monthrange(y, k + 1)[1]; m += n
                    if nth is not None:
                        a = [d for d in range(1, L + 1) if D.date(y, k + 1, d).weekday() == W.index(wd)]
                        if -len(a) <= nth <= len(a) and nth: yield D.date(y, k + 1, a[nth - 1 if nth > 0 else nth])
                    else:
                        d = start.day if md is None else L if md == -1 else md
                        if d <= L: yield D.date(y, k + 1, d)
        except OverflowError: return
    out = []; k = 0; lim = after.astimezone(D.timezone.utc); near = lim.replace(tzinfo=None) - D.timedelta(2); skip = set(rule.get("skip", ()))
    if count <= 0: return out
    for d in dates():
        t = D.datetime.combine(d, start.time())
        if t < start: continue
        if rule.get("until") is not None and t > rule["until"] or rule.get("times") is not None and k >= rule["times"]: break
        k += 1
        if d in skip or t < near: continue
        u = t.replace(tzinfo=z).astimezone(D.timezone.utc)
        if u > lim:
            out.append(u)
            if len(out) == count: break
    return out
"""}
REF["fast"] = {"report.py": r"""
import sys
from collections import Counter
def words(line):
    out = []
    for w in line.lower().split():
        if not w.isalnum(): w = "".join(c for c in w if c.isalnum())
        if w and not w.isdigit(): out.append(w)
    return out
def group(lines):
    groups = []; post = {}; size = []; memo = {}
    for line in lines:
        if line in memo: groups[memo[line]].append(line); continue
        s = set(words(line)); n = len(s); hit = None; c = Counter()
        for w in s:
            if w in post: c.update(post[w])
        for g, k in c.items():
            if (hit is None or g < hit) and k / (n + size[g] - k) >= 0.6: hit = g
        if hit is None:
            hit = len(groups); groups.append([]); size.append(n)
            for w in s: post.setdefault(w, []).append(hit)
        groups[hit].append(line)
        if s: memo[line] = hit
    return groups
def report(lines):
    first = {}
    for i, l in enumerate(lines): first.setdefault(l, i)
    out = []; memo = {}
    def ws(l):
        if l not in memo: memo[l] = set(words(l))
        return memo[l]
    for g in sorted(group(lines), key=lambda g: (-len(g), first[g[0]])):
        c = set.intersection(*[ws(x) for x in g]); out.append("%5d  %s" % (len(g), g[0])); out.append("       common: " + " ".join(w for w in words(g[0]) if w in c))
    return "\n".join(out)
if __name__ == "__main__": print(report([l.rstrip("\n") for l in open(sys.argv[1])]))
"""}
REF["stream"] = {"sse.py": r"""
import codecs, re
class EventStream:
    def __init__(s): s.last_event_id = ""; s.retry = None; s._d = codecs.getincrementaldecoder("utf-8")("replace"); s._b = []; s._first = True; s._cr = False; s._id = ""; s._ev = ""; s._data = []
    def feed(s, data):
        t = s._d.decode(data); out = []
        if s._first and t:
            s._first = False
            if t[0] == "\ufeff": t = t[1:]
        if s._cr and t:
            s._cr = False
            if t[0] == "\n": t = t[1:]
        if "\n" not in t and "\r" not in t:
            if t: s._b.append(t)
            return out
        p = re.split("\r\n|\r|\n", t); s._cr = t.endswith("\r")
        for l in p[:-1]: s._b.append(l); s._line("".join(s._b), out); s._b = []
        if p[-1]: s._b.append(p[-1])
        return out
    def _line(s, l, out):
        if not l:
            s.last_event_id = s._id
            if s._data: out.append({"event": s._ev or "message", "data": "\n".join(s._data), "id": s._id})
            s._data = []; s._ev = ""; return
        k, _, v = l.partition(":")
        if v[:1] == " ": v = v[1:]
        if k == "data": s._data.append(v)
        elif k == "event": s._ev = v
        elif k == "id" and "\0" not in v: s._id = v
        elif k == "retry" and v.isascii() and v.isdigit(): s.retry = int(v)
"""}


def hard_reserve(r):
    def ed(f, *rs):
        s = open(f"{r}/{f}").read()
        for a, b in rs:
            assert a in s, a
            s = s.replace(a, b, 1)
        open(f"{r}/{f}", "w").write(s)

    ed(
        "store/errors.py",
        (
            "class NotEnough(StoreError):\n    pass\n",
            "class NotEnough(StoreError):\n    pass\n\n\nclass UnknownReservation(StoreError):\n    pass\n",
        ),
    )
    ed(
        "store/db.py",
        (
            "DEFAULT '');\n",
            "DEFAULT '');\nCREATE TABLE IF NOT EXISTS reservations(id INTEGER PRIMARY KEY AUTOINCREMENT, expires REAL NOT NULL);\nCREATE TABLE IF NOT EXISTS reserved(rid INTEGER NOT NULL, sku TEXT NOT NULL, qty INTEGER NOT NULL);\n",
        ),
    )
    ed(
        "store/service.py",
        (
            "from .errors import NotEnough, StoreError, UnknownItem\n",
            "import time\nfrom contextlib import contextmanager\n\nfrom .errors import NotEnough, StoreError, UnknownItem, UnknownReservation\n",
        ),
        ('def take(self, sku, qty, note=""):', 'def take(self, sku, qty, note="", now=None):'),
        ('if self._item(sku)["qty"] < qty:', "if self.free(sku, now) < qty:"),
        (
            '    def stock(self):\n        return [dict(r) for r in self.db.execute("SELECT sku, name, qty FROM items ORDER BY sku")]\n',
            """    @contextmanager
    def _tx(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def free(self, sku, now=None):
        now = time.time() if now is None else now
        return self._item(sku)["qty"] - self.db.execute("SELECT COALESCE(SUM(h.qty), 0) FROM reserved h JOIN reservations r ON r.id=h.rid WHERE h.sku=? AND r.expires>?", (sku, now)).fetchone()[0]

    def reserve(self, items, minutes=30, now=None):
        now = time.time() if now is None else now
        if not items or minutes <= 0 or any(not isinstance(q, int) or q <= 0 for q in items.values()):
            raise StoreError("bad reservation")
        with self._tx():
            for sku in sorted(items):
                if self.free(sku, now) < items[sku]:
                    raise NotEnough(sku)
            rid = self.db.execute("INSERT INTO reservations(expires) VALUES(?)", (now + minutes * 60,)).lastrowid
            self.db.executemany("INSERT INTO reserved VALUES(?,?,?)", [(rid, s, q) for s, q in items.items()])
        return rid

    def _end(self, rid, now):
        now = time.time() if now is None else now
        if not self.db.execute("SELECT 1 FROM reservations WHERE id=? AND expires>?", (rid, now)).fetchone():
            raise UnknownReservation(rid)
        rows = self.db.execute("SELECT sku, qty FROM reserved WHERE rid=?", (rid,)).fetchall()
        self.db.execute("DELETE FROM reserved WHERE rid=?", (rid,))
        self.db.execute("DELETE FROM reservations WHERE id=?", (rid,))
        return rows

    def fulfil(self, rid, now=None):
        with self._tx():
            for r in self._end(rid, now):
                self._move(r["sku"], -r["qty"], f"reservation {rid}")

    def release(self, rid):
        with self._tx():
            self._end(rid, None)

    def stock(self):
        return [dict(r, free=self.free(r["sku"])) for r in self.db.execute("SELECT sku, name, qty FROM items ORDER BY sku").fetchall()]
""",
        ),
    )
    ed(
        "store/cli.py",
        (
            '    s.add_parser("stock")\n',
            '    s.add_parser("stock")\n    a = s.add_parser("reserve"); a.add_argument("items", nargs="+"); a.add_argument("--minutes", type=int, default=30)\n    a = s.add_parser("fulfil"); a.add_argument("id", type=int)\n    a = s.add_parser("release"); a.add_argument("id", type=int)\n',
        ),
        (
            "        else:\n",
            """        elif o.cmd == "reserve":
            items = {}
            for x in o.items:
                sku, _, q = x.rpartition("=")
                if not sku or not q.isdigit():
                    raise StoreError(f"not SKU=QTY: {x}")
                items[sku] = items.get(sku, 0) + int(q)
            print(svc.reserve(items, o.minutes), file=out)
        elif o.cmd == "fulfil":
            svc.fulfil(o.id)
        elif o.cmd == "release":
            svc.release(o.id)
        else:
""",
        ),
        ("{r['qty']}\"", "{r['qty']}\\t{r['free']}\""),
    )
    ed("tests/test_store.py", ('"qty": 2}', '"qty": 2, "free": 2}'), ("Bolt\\t4\\n", "Bolt\\t4\\t4\\n"))


def hard_bisect(r):
    s = open(r + "/ship/weight.py").read()
    a = s.index("    halves =")
    open(r + "/ship/weight.py", "w").write("import math\n\n\n" + s[:a] + "    return math.ceil(m * 2 - 1e-6) / 2\n")
    h = subprocess.run("git log --format=%H --grep='float noise'", shell=True, cwd=r, capture_output=True, text=True).stdout
    open(r + "/culprit.txt", "w").write(h)
    t = open(r + "/test_ship.py").read()
    open(r + "/test_ship.py", "w").write(
        t + "\n    def test_round(self):\n        self.assertEqual(price('us', 2.52, 10, 10, 10), 7.0)\n"
    )


def main():
    base = tempfile.mkdtemp(prefix="agent_bench_selftest_")
    wrong = 0
    for suite, jobs in (("easy_a", A.JOBS), ("easy_b", B.JOBS), ("hard", H.JOBS)):
        for name, (setup, check) in jobs.items():
            score = {}
            for kind in (
                "untouched",
                "reference",
            ):  # a fresh project each time: some checks run the program and leave files behind
                repo = f"{base}/{kind}-{suite}-{name}"
                os.makedirs(repo)
                sh(repo, "git init -q .")
                setup(repo)
                sh(repo, "git add -A; git -c user.name=t -c user.email=t@t commit -qm start --allow-empty")
                if kind == "reference":
                    solve = globals().get(f"{suite}_{name}")
                    solve(repo) if solve else put(repo, REF[name])
                score[kind], found = check(repo)
            before, after = float(score["untouched"]), float(score["reference"])
            good = before < 1 and after == 1
            wrong += not good
            print(
                f"{'ok ' if good else 'BAD'} {suite:7} {name:8} untouched {before:.2f}, reference {after:.2f}"
                + ("" if good else f"  {str(found)[:300]}"),
                flush=True,
            )
    shutil.rmtree(base, ignore_errors=True)
    print("all checks behave" if not wrong else f"{wrong} checks are wrong")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
