#!/usr/bin/env python3
"""Scoring text for m5_bench --score, from any files: python3 make_text.py --tokenize build/nemo_tokenize --tekken MODEL/tekken.json --out text.txt [FILE...]

Without files it uses the modules of the running Python's standard library: code, documentation and prose that everybody has. One passage of 257
tokens per file, starting at a random line. Output: one passage per line, a name and its token ids."""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tokenize", required=True)
ap.add_argument("--tekken", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--passages", type=int, default=60)
ap.add_argument("--length", type=int, default=257)
ap.add_argument("files", nargs="*")
o = ap.parse_args()
rng = random.Random(11)
if not o.files:
    lib = os.path.dirname(os.__file__)
    o.files = sorted(f"{lib}/{f}" for f in os.listdir(lib) if f.endswith(".py") and os.path.getsize(f"{lib}/{f}") > 6000)
rng.shuffle(o.files)
texts, names = [], []
for path in o.files:
    lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
    texts.append("\n".join(lines[rng.randrange(max(1, len(lines) * 2 // 3)) :])[: o.length * 12])
    names.append(os.path.splitext(os.path.basename(path))[0])
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
    json.dump(texts, f)
ids = json.loads(
    subprocess.run([o.tokenize, "--tekken", o.tekken, "--json-in", f.name], capture_output=True, text=True, check=True).stdout
)
os.unlink(f.name)
rows = [(n, x[: o.length]) for n, x in zip(names, ids) if len(x) >= o.length][: o.passages]
with open(o.out, "w") as f:
    for n, x in rows:
        print(n, 1, *x, file=f)
print(f"{len(rows)} passages of {o.length} tokens, Python {sys.version.split()[0]}: {o.out}")
