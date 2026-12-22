#!/usr/bin/env python3
"""Draws the README's charts from the result files: python3 charts.py (writes ../docs/img/*.svg, a light and a dark version of each)."""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE + "/agent")
from summarize import rounds

OUT = HERE + "/../docs/img"
MODES = {
    "light": dict(surface="#ffffff", ink="#191919", soft="#666666", grid="#e6e6e6", series=["#257de0", "#f47230"]),
    "dark": dict(surface="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#30363d", series=["#338ced", "#e76624"]),
}
FONT = "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""
# tokens/s of the ten standard prompts (greedy, one at a time) after each group of changes, m5_bench on the same machine
LADDER = json.load(open(HERE + "/results/ladder.json"))


def text(x, y, s, fill, size=13, anchor="start", weight=400):
    s = str(s).replace("&", "&amp;").replace("<", "&lt;")
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" {FONT}>{s}</text>'


def bar(x, y, w, h, fill):
    """Square at the baseline, rounded at the data end."""
    r = min(4, w / 2)
    return f'<path d="M{x:.1f},{y:.1f}h{w - r:.1f}q{r},0 {r},{r}v{h - 2 * r:.1f}q0,{r} -{r},{r}h-{w - r:.1f}z" fill="{fill}"/>'


def bars(name, title, subtitle, groups, series, unit, digits=0, left=230):
    """Horizontal bars. groups: [(label, [value per series])]; one series needs no legend."""
    width, top, thick, gap, between = 760, 74 + (24 if len(series) > 1 else 0), 18, 2, 18
    block = len(series) * (thick + gap) - gap
    height = top + len(groups) * (block + between) + 12
    most = max(v for _, vs in groups for v in vs)
    scale = (width - left - 90) / most
    for mode, c in MODES.items():
        s = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{title}">',
            f'<rect width="{width}" height="{height}" fill="{c["surface"]}"/>',
            text(16, 28, title, c["ink"], 17, weight=600),
            text(16, 49, subtitle, c["soft"], 13),
        ]
        if len(series) > 1:
            x = 16
            for i, n in enumerate(series):
                s.append(f'<rect x="{x}" y="64" width="12" height="12" rx="3" fill="{c["series"][i]}"/>')
                s.append(text(x + 18, 74.5, n, c["ink"]))
                x += 40 + 7.2 * len(n)
        s.append(f'<path d="M{left},{top - 6}V{height - 14}" stroke="{c["grid"]}" stroke-width="1"/>')
        y = top
        for label, values in groups:
            s.append(text(left - 12, y + block / 2 + 4.5, label, c["ink"], anchor="end"))
            for i, v in enumerate(values):
                yy = y + i * (thick + gap)
                s.append(bar(left, yy, max(3, v * scale), thick, c["series"][i]))
                s.append(text(left + max(3, v * scale) + 8, yy + thick / 2 + 4.5, f"{v:,.{digits}f}{unit}", c["ink"]))
            y += block + between
        s.append("</svg>")
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/{name}-{mode}.svg", "w") as f:
            f.write("\n".join(s) + "\n")


def main():
    bars(
        "ladder",
        "Writing speed after each group of changes",
        "tokens per second inside the engine, greedy, on the ten prompts used for tuning",
        [(label, [v]) for label, v in LADDER["writing"]],
        ["this engine"],
        "",
        digits=0,
        left=330,
    )
    got = rounds(HERE + "/results/agent.jsonl")
    pair = ["mistral-note", "qwen-note"]
    names = ["Mistral 5 Nano 95B, this engine", "Qwen4 35B, same cards"]
    right = lambda suite, n: 100 * sum(j["score"] == 1 for r in got[suite, n] for j in r) / sum(len(r) for r in got[suite, n])
    label = {"easy_a": "7 everyday jobs, set A", "easy_b": "7 everyday jobs, set B", "hard": "8 hard jobs"}
    suites = [s for s in label if all((s, n) in got for n in pair)]
    rs = min(len(got[s, n]) for s in suites for n in pair)
    bars(
        "agent-right",
        "Coding jobs finished right",
        f"share of jobs that pass every hidden check, {rs} round{'s' if rs > 1 else ''}",
        [(label[s], [right(s, n) for n in pair]) for s in suites],
        names,
        "%",
    )


if __name__ == "__main__":
    main()
