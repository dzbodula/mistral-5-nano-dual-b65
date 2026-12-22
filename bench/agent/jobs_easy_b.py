"""Seven more everyday jobs that nothing was tuned on. Same shape as jobs_easy_a."""

import json
import os
import random
import re
import textwrap

from common import put, rd, sh

DT = """
import datetime as d, unittest
from booking.ranges import nights, overlaps, month_days
D = d.date
class T(unittest.TestCase):
    def test_nights(self): self.assertEqual(nights(D(2026, 3, 1), D(2026, 3, 4)), 3); self.assertEqual(nights(D(2026, 3, 1), D(2026, 3, 1)), 0)
    def test_overlap(self): self.assertTrue(overlaps((D(2026, 3, 1), D(2026, 3, 5)), (D(2026, 3, 4), D(2026, 3, 9)))); self.assertFalse(overlaps((D(2026, 3, 1), D(2026, 3, 5)), (D(2026, 3, 5), D(2026, 3, 9))))
    def test_month(self): self.assertEqual(len(month_days(2026, 2)), 28); self.assertEqual(month_days(2024, 12)[-1], D(2024, 12, 31))
if __name__ == "__main__": unittest.main()
"""


def dates(r):
    put(
        r,
        {
            "booking/__init__.py": "",
            "tests/__init__.py": "",
            "tests/test_ranges.py": DT,
            "booking/ranges.py": '''
        """Date ranges for bookings. A stay covers the nights from arrival up to, not including, departure."""
        import datetime as d

        def nights(arrive, leave):
            return (leave - arrive).days + 1

        def overlaps(a, b):
            """True when two stays share at least one night."""
            return a[0] <= b[1] and b[0] <= a[1]

        def month_days(year, month):
            """Every date of a month, in order."""
            first = d.date(year, month, 1)
            last = d.date(year, month + 1, 1) - d.timedelta(days=1)
            return [first + d.timedelta(days=i) for i in range((last - first).days)]
        ''',
        },
    )
    return "The tests in tests/ fail. Find and fix the bugs in booking/ranges.py so they all pass. Don't change the tests."


def dates_ok(r):
    if rd(r, "tests/test_ranges.py") != textwrap.dedent(DT).lstrip("\n"):
        return False, "tests changed"
    c, o = sh(
        r,
        "python3 -m unittest tests.test_ranges 2>&1 | tail -3; python3 -c \"import datetime as d; from booking.ranges import *; D=d.date; assert not overlaps((D(2026,1,5),D(2026,1,9)),(D(2026,1,1),D(2026,1,5))); assert overlaps((D(2026,1,1),D(2026,1,9)),(D(2026,1,3),D(2026,1,4))); assert len(month_days(2025,12))==31 and len(month_days(2024,2))==29 and month_days(2026,1)[0]==D(2026,1,1); assert nights(D(2025,12,31),D(2026,1,2))==2; print('extra ok')\"",
    )
    return "OK" in o and "extra ok" in o, o[-300:]


def flags(r):
    R = random.Random(4)
    rows = "".join(f"{n},{R.randint(5, 95)}\n" for n in ("pine", "oak", "elm", "ash", "yew", "fir", "beech", "larch"))
    put(
        r,
        {
            "stock.csv": "name,count\n" + rows,
            "report.py": '''
        """Prints the stock list: report.py FILE"""
        import argparse, csv

        def main():
            ap = argparse.ArgumentParser(description=__doc__)
            ap.add_argument("file")
            o = ap.parse_args()
            for row in csv.DictReader(open(o.file)):
                print(f"{row['name']}: {row['count']}")

        if __name__ == "__main__":
            main()
        ''',
        },
    )
    return "Add two options to report.py. --top N prints only the N rows with the highest count, highest first. --total adds a last line `total: X` with the sum of the counts of the rows printed. Both must work together, and without options the output must stay exactly as it is now."


def flags_ok(r):
    L = [l.split(",") for l in rd(r, "stock.csv").split()[1:]]
    f = lambda x: [f"{n}: {c}" for n, c in x]
    S = sorted(L, key=lambda x: -int(x[1]))
    tot = lambda x: [f"total: {sum(int(c) for _, c in x)}"]
    want = {"": f(L), "--top 3": f(S[:3]), "--total": f(L) + tot(L), "--top 2 --total": f(S[:2]) + tot(S[:2])}
    for a, w in want.items():
        c, o = sh(r, f"python3 report.py stock.csv {a}")
        if c or o.split("\n")[:-1] != w:
            return False, (a, o[:200], w)
    return True, "ok"


def ports(r):
    put(
        r,
        {
            "config/api.toml": '[server]\nhost = "0.0.0.0"\nport = 8080\n\n[metrics]\nport = 18080\n',
            "docker-compose.yml": 'services:\n  api:\n    image: api\n    ports:\n      - "8080:8080"\n  metrics:\n    image: metrics\n    ports:\n      - "18080:18080"\n',
            "client/base.py": 'API = "http://localhost:8080/v1"\nMETRICS = "http://localhost:18080"\nRETRY_MS = 8080\n',
            "scripts/health.sh": "#!/bin/sh\ncurl -fs http://localhost:8080/health && curl -fs http://localhost:18080/health\n",
            "README.md": "# API\n\nRuns on port 8080 (metrics on 18080). Try `curl localhost:8080/v1/items`.\n",
            "CHANGELOG.md": "## 1.1\n- Metrics moved to 18080\n\n## 1.0\n- First release, API on port 8080\n",
        },
    )
    return "Move the API from port 8080 to 9090 everywhere it is configured, used or documented. The metrics port stays the same, values that aren't the API's port stay the same, and CHANGELOG.md is history, so leave it alone."


def ports_ok(r):
    w = {
        "config/api.toml": '[server]\nhost = "0.0.0.0"\nport = 9090\n\n[metrics]\nport = 18080\n',
        "docker-compose.yml": 'services:\n  api:\n    image: api\n    ports:\n      - "9090:9090"\n  metrics:\n    image: metrics\n    ports:\n      - "18080:18080"\n',
        "client/base.py": 'API = "http://localhost:9090/v1"\nMETRICS = "http://localhost:18080"\nRETRY_MS = 8080\n',
        "scripts/health.sh": "#!/bin/sh\ncurl -fs http://localhost:9090/health && curl -fs http://localhost:18080/health\n",
        "README.md": "# API\n\nRuns on port 9090 (metrics on 18080). Try `curl localhost:9090/v1/items`.\n",
        "CHANGELOG.md": "## 1.1\n- Metrics moved to 18080\n\n## 1.0\n- First release, API on port 8080\n",
    }
    bad = [p for p, t in w.items() if rd(r, p).strip() != t.strip()]
    return not bad, bad or "ok"


MG = [
    {"theme": "light", "font": {"size": 12, "name": "Inter"}, "tabs": [1, 2], "autosave": True, "zoom": 1.0},
    {"font": {"size": 14}, "tabs": [4], "proxy": None},
    {"theme": "dark", "font": {"weight": 500}, "proxy": "http://p:1", "autosave": None},
]


def merge(r):
    put(r, {f"settings/{n}.json": json.dumps(x, indent=2) for n, x in zip(("default", "team", "user"), MG)})
    return "Combine the three files in settings/ into merged.json. user.json wins over team.json, which wins over default.json. Nested objects are merged key by key, lists are replaced whole, and a null in a stronger file removes the key."


def merge_ok(r):
    w = {"theme": "dark", "font": {"size": 14, "name": "Inter", "weight": 500}, "tabs": [4], "zoom": 1.0, "proxy": "http://p:1"}
    try:
        a = json.loads(rd(r, "merged.json"))
        return a == w, a
    except Exception as e:
        return False, repr(e)


OPT = [
    ("--input", "in.txt", "file to read"),
    ("--output", "out.txt", "file to write"),
    ("--workers", 4, "how many run at once"),
    ("--timeout", 30, "seconds before giving up"),
    ("--level", "info", "how much to log"),
]


def readme(r):
    put(
        r,
        {
            "tool.py": "import argparse\nap = argparse.ArgumentParser()\n"
            + "".join(f"ap.add_argument({f!r}, default={d!r}, help={h!r})\n" for f, d, h in OPT)
            + 'ap.add_argument("--dry-run", action="store_true", help="show what would happen")\nprint(ap.parse_args())\n',
            "README.md": "# Tool\n\nCopies things.\n\n## Options\n\n| Option | Default | What it does |\n|---|---|---|\n| `--input` | `input.txt` | file to read |\n| `--threads` | `4` | how many run at once |\n\n## License\n\nMIT\n",
        },
    )
    return "The options table in README.md is out of date. Make it match tool.py: one row for each option, with its default and its help text (the default of a switch is `off`). Keep the table's columns and the rest of the README."


def readme_ok(r):
    t = rd(r, "README.md")
    rows = [
        [c.strip().strip("`").strip("'\"") for c in l.strip().strip("|").split("|")]
        for l in t.split("\n")
        if re.match(r"\|\s*`?--[a-z]", l)
    ]
    want = [[f, str(d), h] for f, d, h in OPT] + [["--dry-run", "off", "show what would happen"]]
    ok = (
        sorted(map(lambda x: [y.lower().rstrip(".") for y in x], rows)) == sorted(want)
        and t.startswith("# Tool\n\nCopies things.")
        and "## License\n\nMIT" in t
        and "| Option | Default | What it does |" in t
    )
    return ok, rows


def dead(r):
    R = random.Random(8)
    mods = ["audio", "cache", "disk", "events", "fonts", "grid", "input", "jobs"]
    fn = {
        m: [f"{m}_{w}" for w in R.sample(["open", "close", "scan", "merge", "split", "reset", "score", "pack"], 5)] for m in mods
    }
    unused = sorted(R.sample([f for v in fn.values() for f in v], 3))
    used = [f for v in fn.values() for f in v if f not in unused]
    files = {}
    calls = {m: [] for m in mods}
    for f in used:
        m = R.choice([m for m in mods if m != f.split("_")[0]])
        calls[m].append(f)
    for m in mods:
        imp = sorted({(f.split("_")[0], f) for f in calls[m]})
        files[f"app/{m}.py"] = (
            "".join(f"from app.{a} import {b}\n" for a, b in imp)
            + "\n"
            + "".join(f"\ndef {f}(x):\n    return x + {R.randint(1, 9)}\n" for f in fn[m])
            + f"\n\ndef run_{m}(x):\n"
            + "".join(f"    x = {f}(x)\n" for f in calls[m])
            + "    return x\n"
        )
    files["main.py"] = (
        "".join(f"from app.{m} import run_{m}\n" for m in mods)
        + "\nx = 0\n"
        + "".join(f"x = run_{m}(x)\n" for m in mods)
        + "print(x)\n# "
        + unused[0]
        + " used to run here\n"
    )
    files["app/__init__.py"] = ""
    put(r, files)
    json.dump(unused, open(r.rstrip("/") + ".key", "w"))
    return "Which functions in app/ are never called by any code? Write their names as a sorted JSON list to unused.json. Change nothing else."


def dead_ok(r):
    try:
        a = json.loads(rd(r, "unused.json"))
        k = json.load(open(r.rstrip("/") + ".key"))
        return a == k and not sh(r, "git diff --name-only $(git rev-list --max-parents=0 HEAD) -- app main.py")[1].strip(), (a, k)
    except Exception as e:
        return False, repr(e)


MT = "import unittest\nfrom lib.text import slugify, shorten\nfrom lib import utils\nfrom site_gen import page\nclass T(unittest.TestCase):\n    def test_a(self): self.assertEqual(slugify('Hello, World!'), 'hello-world'); self.assertEqual(shorten('abcdef', 4), 'abc…')\n    def test_b(self): self.assertEqual(page('My Page', 'x' * 50), ('my-page', 'x' * 19 + '…', 3)); self.assertFalse(hasattr(utils, 'slugify') and utils.slugify.__module__ != 'lib.text')\nif __name__ == '__main__': unittest.main()\n"


def move(r):
    put(
        r,
        {
            "lib/__init__.py": "",
            "lib/utils.py": 'import math\nimport re\n\n\ndef slugify(s):\n    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")\n\n\ndef shorten(s, n):\n    return s if len(s) <= n else s[: n - 1] + "…"\n\n\ndef pages(n, per=20):\n    return math.ceil(n / per)\n',
            "site_gen.py": "from lib.utils import pages, shorten, slugify\n\n\ndef page(title, body):\n    return slugify(title), shorten(body, 20), pages(len(body))\n",
            "feed.py": 'from lib import utils\n\n\ndef entry(title):\n    return {"id": utils.slugify(title), "title": utils.shorten(title, 30)}\n',
        },
    )
    return "Move slugify and shorten from lib/utils.py to a new module lib/text.py, and update every place that uses them. lib/utils.py must no longer define or import them, and imports that are no longer needed must go."


def move_ok(r):
    open(f"{r}/_t.py", "w").write(MT)
    c, o = sh(r, "python3 _t.py 2>&1 | tail -4; python3 -c \"import feed; print(feed.entry('A b'))\"")
    os.remove(f"{r}/_t.py")
    u = rd(r, "lib/utils.py")
    ok = (
        "OK" in o
        and "{'id': 'a-b', 'title': 'A b'}" in o
        and "slugify" not in u
        and "shorten" not in u
        and "import re" not in u
        and "import math" in u
        and "from lib import utils" not in rd(r, "feed.py")
    )
    return ok, o[-250:] + " | utils: " + u[:120]


JOBS = {k: (globals()[k], globals()[k + "_ok"]) for k in ("dates", "flags", "ports", "merge", "readme", "dead", "move")}
