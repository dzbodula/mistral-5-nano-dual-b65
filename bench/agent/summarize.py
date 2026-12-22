#!/usr/bin/env python3
"""Tables from the results of run.py: python3 summarize.py ../results/agent.jsonl [--jobs]

A round counts only when every job of its suite was run. Times are wall clock per round (all jobs of the suite, one after the other).
"""

import argparse
import collections
import json

SIZE = {"easy_a": 7, "easy_b": 7, "hard": 8}


def rounds(path):
    """{(suite, name): [[job, ...] per complete round]}; a job that was run again replaces the earlier line."""
    got = collections.defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        got[r["suite"], r["name"], r["round"]][r["job"]] = r
    out = collections.defaultdict(list)
    for (suite, name, _), jobs in sorted(got.items()):
        if len(jobs) == SIZE[suite]:
            out[suite, name].append(list(jobs.values()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--jobs", action="store_true", help="also one table per suite with every job")
    o = ap.parse_args()
    all_rounds = rounds(o.results)
    print(
        "| Suite | Model | Rounds | Jobs right | Mean score | Seconds per round (each round) | Tokens written | Malformed calls |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for (suite, name), rs in sorted(all_rounds.items()):
        jobs = [j for r in rs for j in r]
        secs = [sum(j["seconds"] for j in r) for r in rs]
        right = sum(j["score"] == 1 for j in jobs)
        print(
            f"| {suite} | {name} | {len(rs)} | {right} of {len(jobs)} | {100 * sum(j['score'] for j in jobs) / len(jobs):.1f}% "
            f"| **{sum(secs) / len(secs):.0f}** ({', '.join(f'{s:.0f}' for s in secs)}) | {sum(j['tokens_written'] for j in jobs) // len(rs):,} "
            f"| {sum(j['malformed_calls'] for j in jobs)} of {sum(j['tool_calls'] for j in jobs):,} |"
        )
    if o.jobs:
        for suite in sorted({s for s, _ in all_rounds}):
            names = [n for s, n in sorted(all_rounds) if s == suite]
            print(f"\n**{suite}**: seconds per job, average over the rounds (share of the checks passed when below 100%)\n")
            print("| Job | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
            for job in [j["job"] for j in all_rounds[suite, names[0]][0]]:
                cells = []
                for n in names:
                    js = [j for r in all_rounds[suite, n] for j in r if j["job"] == job]
                    score = sum(j["score"] for j in js) / len(js)
                    cut = sum(j["ended"] == "time limit" for j in js)
                    cells.append(
                        f"{sum(j['seconds'] for j in js) / len(js):.0f}"
                        + ("" if score == 1 else f" ({100 * score:.0f}%)")
                        + (f", stopped at the limit {cut}×" if cut else "")
                    )
                print(f"| {job} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
