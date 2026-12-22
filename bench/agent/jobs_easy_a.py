"""Seven everyday jobs. Each: setup(repo) writes the project and returns the request; check(repo) returns (right, what was found).

The engine's drafting rules and the working-habits note were tuned while looking at runs of this set; easy B is the untouched one.
"""

import json
import os
import random
import subprocess

from common import capped, KEYS, put, rd, sh

TESTS1 = """
import unittest
from shop.cart import Cart
from shop.money import parse, fmt
class T(unittest.TestCase):
    def test_parse(self): self.assertEqual(parse("$1,234.50"), 123450); self.assertEqual(parse("-$0.05"), -5); self.assertEqual(parse("12"), 1200)
    def test_fmt(self): self.assertEqual(fmt(123450), "$1,234.50"); self.assertEqual(fmt(-5), "-$0.05")
    def test_total(self):
        c = Cart(); c.add("a", 199, 3); c.add("b", 1000); self.assertEqual(c.total(), 1597); c.add("a", 199, 1); self.assertEqual(c.qty("a"), 4)
    def test_discount(self):
        c = Cart(); c.add("a", 999, 1); self.assertEqual(c.total(percent_off=10), 899)
    def test_carts_apart(self):
        a, b = Cart(), Cart(); a.add("x", 100); self.assertEqual(b.total(), 0)
if __name__ == "__main__": unittest.main()
"""


def bugfix(r):
    put(
        r,
        {
            "shop/__init__.py": "",
            "tests/__init__.py": "",
            "tests/test_shop.py": TESTS1,
            "shop/money.py": '''
        """Money as integer cents."""
        def parse(s):
            s = s.replace("$", "").replace(",", "")
            whole, _, frac = s.partition(".")
            return int(whole) * 100 + int(frac or 0)

        def fmt(cents):
            return "${:,}.{:02d}".format(cents // 100, cents % 100)
        ''',
            "shop/cart.py": '''
        class Cart:
            def __init__(self, items={}):
                self.items = items

            def add(self, name, price, qty=1):
                self.items[name] = (price, qty)

            def qty(self, name):
                return self.items[name][1]

            def total(self, percent_off=0):
                """Cents; a discount rounds to the nearest cent, half up."""
                t = sum(p * q for p, q in self.items.values())
                return int(t * (1 - percent_off / 100))
        ''',
        },
    )
    return "Some tests in this project fail. Run them with `python3 -m unittest`, find the causes and fix the code. Do not change the tests."


def bugfix_ok(r):
    put(r, {"tests/test_shop.py": TESTS1})
    c, o = sh(r, "python3 -m unittest")
    return c == 0, o[-200:]


def feature(r):
    put(
        r,
        {"notes.py": '''
        #!/usr/bin/env python3
        """notes.py add TEXT [--tag T]... | list : notes kept in notes.json next to where you run it."""
        import argparse, json, os
        DB = "notes.json"
        def load(): return json.load(open(DB)) if os.path.exists(DB) else []
        def save(n): json.dump(n, open(DB, "w"), indent=1)
        def main():
            ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
            a = sub.add_parser("add"); a.add_argument("text"); a.add_argument("--tag", action="append", default=[])
            sub.add_parser("list")
            o = ap.parse_args(); n = load()
            if o.cmd == "add": n.append({"id": max([x["id"] for x in n], default=0) + 1, "text": o.text, "tags": o.tag}); save(n); print("added", n[-1]["id"])
            else:
                for x in n: print(x["id"], x["text"], *("#" + t for t in x["tags"]))
        if __name__ == "__main__": main()
        '''},
    )
    return (
        "Add three commands to notes.py. `rm ID` deletes that note and prints `removed ID`; if there is no such note it prints an error to stderr and exits with code 1. "
        "`find WORD` prints matching notes in the same format as list; it matches case-insensitively in the text or in any tag. `stats --json` prints one JSON object with keys count (number of notes) and tags "
        "(an object from tag to how many notes carry it); without --json it prints `N notes`. Keep the existing commands as they are. Try your changes before you finish, and leave no notes.json behind."
    )


def feature_ok(r):
    if os.path.exists(r + "/notes.json"):
        os.remove(r + "/notes.json")
        left = True
    else:
        left = False
    c, o = sh(
        r,
        "python3 notes.py add 'Buy Milk' --tag home && python3 notes.py add 'fix bug' --tag work --tag home && python3 notes.py add zebra",
    )
    f = sh(r, "python3 notes.py find MILK")[1].strip()
    g = sh(r, "python3 notes.py find WORK")[1].strip()
    s = sh(r, "python3 notes.py stats --json")[1]
    n = sh(r, "python3 notes.py stats")[1].strip()
    x = sh(r, "python3 notes.py rm 2")
    y = sh(r, "python3 notes.py rm 9 2>/dev/null")
    l = sh(r, "python3 notes.py list")[1].strip().split("\n")
    try:
        j = json.loads(s)
    except Exception:
        j = s
    got = dict(
        find=f == "1 Buy Milk #home",
        tag=g == "2 fix bug #work #home",
        stats=j == {"count": 3, "tags": {"home": 2, "work": 1}},
        plain=n == "3 notes",
        rm=x[0] == 0 and x[1].strip() == "removed 2",
        missing=y == (1, ""),
        left=l == ["1 Buy Milk #home", "3 zebra"],
        clean=not left,
    )
    return all(got.values()), [k for k, v in got.items() if not v]


def rename(r):
    f = {
        "README.md": "# geo\n\nCall `calc_dist(a, b)` from `geo.core`.\n",
        "geo/__init__.py": "from .core import calc_dist\n",
        "geo/core.py": 'def calc_dist(a, b):\n    """calc_dist: straight-line distance."""\n    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5\n\ndef recalc_distances(ps):\n    return [calc_dist(p, q) for p, q in zip(ps, ps[1:])]\n',
    }
    for i in range(6):
        f[f"geo/use{i}.py"] = (
            f"from geo.core import calc_dist, recalc_distances\n\ndef f{i}(p):\n    # calc_dist is symmetric\n    return calc_dist(p, ({i}, 0)) + calc_dist(({i}, 0), p) + sum(recalc_distances([p, p]))\n"
        )
    f["tests/__init__.py"] = ""
    f["tests/test_geo.py"] = (
        "import unittest, geo\nfrom geo import use3\nclass T(unittest.TestCase):\n    def test_a(self): self.assertEqual(geo.calc_dist((0, 0), (3, 4)), 5); self.assertEqual(use3.f3((3, 1)), 2)\n"
    )
    put(r, f)
    return "Rename the function calc_dist to euclidean_distance everywhere in this repo: code, tests, comments, docstrings and README. Do not touch recalc_distances. Then run the tests."


def rename_ok(r):
    c, o = sh(r, "python3 -m unittest")
    g = sh(r, r"grep -rnwE 'calc_dist' --include=*.py --include=*.md . | wc -l")[1].strip()
    k = sh(r, "grep -rn recalc_distances --include=*.py . | wc -l")[1].strip()
    n = sh(r, "grep -rnow euclidean_distance --include=*.py --include=*.md . | wc -l")[1].strip()
    return c == 0 and g == "0" and k == "13" and n == "30", (c, g, k, n)


def logs(r):
    R = random.Random(5)
    L = []
    ids = [f"{R.getrandbits(32):08x}" for _ in range(900)]
    ev = []
    for i, x in enumerate(ids):
        t = i * 1.7
        d = R.uniform(0.02, 0.9)
        u = R.choice(["/api/list", "/api/save", "/img", "/login"])
        if i == 431:
            d = 47.312
            u = "/api/export"
        if i == 700:
            ev.append((t, x, f"INFO start GET {u}"))
            ev.append((t + 0.4, x, "ERROR upstream refused"))
            continue
        ev.append((t, x, f"INFO start GET {u}"))
        ev.append((t + d, x, f"INFO done status={200 if i != 431 else 504}"))
        if i == 431:
            ev.append((t + 1.2, x, "WARN waiting for lock table=invoices holder=" + ids[425]))
    ev.sort()
    put(
        r, {"server.log": "".join(f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f} [{x}] {m}\n" for t, x, m in ev)}
    )
    KEYS["logs"] = [ids[431], ids[425], ids[700]]
    return (
        "server.log holds start and done lines for many requests, matched by the id in brackets. Work out: which request took the longest from start to done, how many seconds it took, which request id held the lock it waited for, and which request started but never finished. "
        "Write answer.json with the keys slowest_id, seconds (number, 3 decimals), lock_holder_id, unfinished_id."
    )


def logs_ok(r):
    try:
        a = json.loads(rd(r, "answer.json"))
        k = KEYS["logs"]
        return [a["slowest_id"], a["lock_holder_id"], a["unfinished_id"]] == k and abs(a["seconds"] - 47.312) < 0.0015, a
    except Exception as e:
        return False, repr(e)


def scratch(r):
    return (
        "Create md2csv.py: it reads Markdown on stdin and writes every pipe table in it as CSV to stdout, with a blank line between tables. Rules: a table is a header row, a separator row of dashes (colons for alignment allowed) and zero or more rows; "
        "the outer pipes are optional; cells are trimmed; `\\|` inside a cell is a literal pipe; rows shorter than the header are padded with empty cells and longer ones are cut; anything inside ``` fences is ignored; use the csv module's quoting. Also write test_md2csv.py with unittest tests and run them."
    )


def scratch_ok(r):
    md = '# t\n\n| a | b |\n|---|:-:|\n| 1 | x \\| y |\n| 2 |\n| 3 | 4 | 5 |\n\ntext | not a table\n\n```\n| no | no |\n|----|----|\n| 1 | 2 |\n```\n\nn | q\n--|--\n"hi", you | 7\n'
    p = subprocess.run(["python3", "md2csv.py"], cwd=r, input=md, capture_output=True, text=True, timeout=10, preexec_fn=capped)
    o = p.stdout.replace("\r\n", "\n").strip("\n")
    w = 'a,b\n1,x | y\n2,\n3,4\n\nn,q\n"""hi"", you",7'
    c, t = sh(r, "python3 -m unittest")
    return o == w and c == 0 and "Ran 0" not in t, (o if o != w else t[-150:])


def helpers(r):
    put(
        r,
        {
            f"data/{n}.txt": "\n".join(f"{n} line {i}: value={(i * m) % 97}" for i in range(1, 121)) + "\n"
            for n, m in (("north", 31), ("south", 53))
        },
    )
    return "Use the subagent tool to start two subagents, one for data/north.txt and one for data/south.txt. Each should work out the sum of all the value= numbers in its file and report it back. When both have reported, write totals.json with the keys north, south and both (their sum)."


def helpers_ok(r):
    n, s = (sum((i * m) % 97 for i in range(1, 121)) for m in (31, 53))
    try:
        a = json.loads(rd(r, "totals.json"))
        return a == {"north": n, "south": s, "both": n + s}, a
    except Exception as e:
        return False, repr(e)


def big(r):
    R = random.Random(9)
    f = {}
    key = {}
    for n in ("audio", "bridge", "cache", "device", "engine", "filter", "graph", "host"):
        w = [
            f'def {n}_{i}(x, y):\n    """Step {i} of the {n} pipeline: scales x by a fixed ratio, then clamps the sum with y to the valid range."""\n    ratio = {R.randint(2, 99)} / {R.randint(2, 99)}\n    total = x * ratio + y\n    return max(-{R.randint(100, 999)}, min({R.randint(100, 999)}, total))\n'
            for i in range(70)
        ]
        key[n] = R.randint(1000, 9999)
        w.insert(
            R.randint(20, 60),
            f"# The {n} team settled on this after the outage; everything else derives from it.\n{n.upper()}_BUDGET_MS = {key[n]}\n",
        )
        f[f"src/{n}.py"] = "\n".join(w)
    put(r, f)
    KEYS["big"] = key
    return "Read every file in src/ completely with the read tool (no grep, no scripts; page through long files), one file after another. Each file hides one constant whose name ends in _BUDGET_MS. When you have read all eight, write budgets.json mapping each file's name without .py to its constant's value, then add a key total with their sum."


def big_ok(r):
    try:
        a = json.loads(rd(r, "budgets.json"))
        k = KEYS["big"]
        return a == {**k, "total": sum(k.values())}, a
    except Exception as e:
        return False, repr(e)


JOBS = {
    "bugfix": (bugfix, bugfix_ok),
    "feature": (feature, feature_ok),
    "rename": (rename, rename_ok),
    "logs": (logs, logs_ok),
    "scratch": (scratch, scratch_ok),
    "helpers": (helpers, helpers_ok),
    "big": (big, big_ok),
}
