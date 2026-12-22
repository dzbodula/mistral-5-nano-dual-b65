#!/usr/bin/env python3
"""Speed over HTTP, the way a user sees it: python3 http_speed.py --url http://127.0.0.1:8123 [--out speed.json]

Writing: ten different requests, sampling as on the model card (temperature 1.0, min_p 0.005), 320 tokens after the first one, wall clock.
Reading: cold prompts of several lengths, time to the first token; each hides four facts that the answer has to repeat.
Every request starts with a random line, so nothing but the fixed start of the chat template can come from a cache (at most 64 tokens, not counted
as read). One request at a time.
"""

import argparse
import json
import random
import re
import statistics
import time
import urllib.request

PROMPTS = {
    "history": "Explain how the invention of the printing press changed European society between 1450 and 1600.",
    "recipe": "Give me a detailed recipe for sourdough bread, including a feeding schedule for the starter.",
    "letter": "Write a warm letter from a grandmother to her granddaughter who is leaving for university.",
    "physics": "Why does a spinning top stay upright? Explain precession without heavy mathematics.",
    "travel": "Plan a five day trip to Lisbon for two people who like architecture and seafood.",
    "debate": "Give the strongest arguments for and against a four day working week.",
    "rust": "Write a Rust function that merges overlapping intervals, with unit tests.",
    "sql": "Write a SQL query that returns the top three customers by revenue in each region, and explain it.",
    "story": "Write a short mystery story set in a lighthouse during a storm.",
    "math": "A tank fills at 12 litres per minute and leaks at 3 litres per minute. It holds 450 litres and starts one third full. "
    "When is it full? Show the steps.",
}
WORDS = "river stone lamp window garden paper cloud silver market bridge winter candle forest engine harbor mirror table copper".split()


def ask(o, text, n, **extra):
    body = {"model": o.model, "messages": [{"role": "user", "content": text}], "max_tokens": n, "stream": True, **extra}
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(o.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, last, usage, out = time.time(), None, None, {}, ""
    for line in urllib.request.urlopen(req, timeout=600):
        if not line.startswith(b"data: {"):
            continue
        ev = json.loads(line[6:])
        usage = ev.get("usage") or usage
        for ch in ev.get("choices", []):
            d = ch.get("delta") or {}
            x = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
            if x:
                last = time.time()
                first = first or last
                out += x
    reused = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return dict(
        prompt=usage["prompt_tokens"],
        tokens=usage["completion_tokens"],
        reused=reused,
        first_s=first - t0,
        write_s=last - first,
        text=out,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8123")
    ap.add_argument("--model", default="mistral-5-nano")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=321)
    ap.add_argument("--reading", type=int, nargs="*", default=[2000, 8000, 13600, 32000, 64500], help="prompt lengths, about")
    ap.add_argument("--out")
    o = ap.parse_args()
    rng = random.Random(time.time())
    fresh = lambda: f"[{rng.getrandbits(64):016x}]\n"
    style = dict(temperature=1.0, top_p=1.0, min_p=0.005, reasoning_effort=o.effort)
    for _ in range(2):
        ask(o, fresh() + "Say hello.", 40, **style)
    rows = []
    for rep in range(o.repeats):
        for name, text in PROMPTS.items():
            r = ask(o, fresh() + text, o.tokens, **style)
            assert r["reused"] <= 64, f"the server reused {r['reused']} tokens of an earlier prompt"
            r = dict(kind="writing", name=name, round=rep + 1, **r, tok_s=(r["tokens"] - 1) / r["write_s"])
            r.pop("text")
            rows.append(r)
    speed = [r["tok_s"] for r in rows]
    pooled = sum(r["tokens"] - 1 for r in rows) / sum(r["write_s"] for r in rows)
    print(
        f"writing, {len(rows)} answers: median {statistics.median(speed):.1f} tok/s, all together {pooled:.1f}, slowest {min(speed):.1f}, fastest {max(speed):.1f}; first token after {statistics.median(r['first_s'] for r in rows) * 1000:.0f} ms (median)"
    )
    for size in o.reading:
        facts = {f"{rng.choice(WORDS)}-{i}": rng.randrange(1000, 9999) for i in range(4)}
        lines = [" ".join(rng.choice(WORDS) for _ in range(18)) + "." for _ in range(max(8, size // 20))]
        for i, (k, v) in enumerate(facts.items()):
            lines.insert(int(len(lines) * (0.1 + 0.27 * i)), f"Remember: the code of {k} is {v}.")
        text = fresh() + "\n".join(lines) + "\nList the four codes from the text above, one per line, as name: code."
        r = ask(o, text, 900, **dict(style, reasoning_effort="low"))
        assert r["reused"] <= 64, f"the server reused {r['reused']} tokens of an earlier prompt"
        right = all(re.search(rf"{k}\W+(is\W+)?{v}", r["text"]) for k, v in facts.items())
        r.pop("text")
        rows.append(dict(kind="reading", name=str(size), **r, tok_s=(r["prompt"] - r["reused"]) / r["first_s"], right=right))
        print(
            f"reading {r['prompt']:6} tokens: first token after {r['first_s']:6.2f} s = {(r['prompt'] - r['reused']) / r['first_s']:.0f} tok/s; four facts repeated: {'yes' if right else 'NO'}"
        )
    if o.out:
        json.dump(
            dict(effort=o.effort, median_tok_s=statistics.median(speed), pooled_tok_s=pooled, rows=rows),
            open(o.out, "w"),
            indent=1,
        )


if __name__ == "__main__":
    main()
