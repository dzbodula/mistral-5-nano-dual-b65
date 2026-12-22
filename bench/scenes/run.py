#!/usr/bin/env python3
"""Asks a model for three.js scenes and keeps exactly what it answers.

    python3 run.py --name mistral --url http://127.0.0.1:8000 --model mistral-5-nano --round 1 --out ../../docs/scenes

One request per scene, the same words for every model (prompts.json), with no system prompt, no sampling settings and no reasoning effort: each server
uses its own defaults. The one exception is in settings.json: B-Line, Qwen's server, ends any thinking after 8,192 tokens unless a request says otherwise.
No second attempt, no repair and no hint. The page is cut out of the answer and saved unchanged as OUT/<scene>/<name>-<round>.html; one line per request (time, tokens, how it ended) goes to OUT/runs.jsonl. Standard library only.
"""

import argparse
import json
import os
import re
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def page_of(answer):
    """The HTML file in an answer: the longest fenced block that holds a page, or else everything from its first tag to its last."""
    blocks = [b for b in re.findall(r"```[a-zA-Z]*\n(.*?)(?:```|\Z)", answer, re.S) if re.search(r"<html|<!doctype|<script", b, re.I)]
    if blocks:
        return max(blocks, key=len)
    m = re.search(r"<!doctype html.*|<html.*", answer, re.S | re.I)
    if not m:
        return ""
    end = m.group(0).lower().rfind("</html>")
    return m.group(0)[: end + 7] + "\n" if end >= 0 else m.group(0)


def ask(o, text):
    body = {"model": o.model, "messages": [{"role": "user", "content": text}], "max_tokens": o.max_tokens, "stream": True}
    body["stream_options"] = {"include_usage": True}
    body.update(json.load(open(os.path.join(HERE, "settings.json"))).get(o.name, {}))
    req = urllib.request.Request(o.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, usage, answer, thinking, finish = time.time(), None, {}, "", "", None
    for line in urllib.request.urlopen(req, timeout=900):
        if not line.startswith(b"data: {"):
            continue
        ev = json.loads(line[6:])
        usage = ev.get("usage") or usage
        for ch in ev.get("choices", []):
            d = ch.get("delta") or {}
            t, c = d.get("reasoning_content") or d.get("reasoning") or "", d.get("content") or ""
            if t or c:
                first = first or time.time()
            thinking += t
            answer += c
            finish = ch.get("finish_reason") or finish
    return answer, thinking, dict(seconds=round(time.time() - t0, 1), first_s=round((first or time.time()) - t0, 2),
                                  tokens=usage.get("completion_tokens"), finish=finish)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--url", required=True, help="OpenAI-compatible server, without /v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--max-tokens", type=int, default=120000, help="a stop for endless answers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", help="folder for the whole answers, thinking included")
    o = ap.parse_args()
    o.url = o.url.rstrip("/")
    p = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    for scene, words in p["scenes"].items():
        if o.scenes and scene not in o.scenes:
            continue
        target = os.path.join(o.out, scene, f"{o.name}-{o.round}.html")
        if os.path.exists(target):
            print(f"{scene}: {target} is there already, so this try is taken", flush=True)
            continue
        answer, thinking, row = ask(o, "\n".join(p["rules"]).replace("{scene}", words))
        page = page_of(answer)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write(page)
        row = dict(model=o.name, scene=scene, round=o.round, **row, page_bytes=len(page.encode()), lines=page.count("\n"))
        with open(os.path.join(o.out, "runs.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if o.keep:
            os.makedirs(o.keep, exist_ok=True)
            with open(os.path.join(o.keep, f"{scene}-{o.name}-{o.round}.json"), "w", encoding="utf-8") as f:
                json.dump(dict(row=row, thinking=thinking, answer=answer), f)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
