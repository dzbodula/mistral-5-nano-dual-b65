#!/usr/bin/env python3
"""Agent-style load through nemo_serve: main agent (long document, two turns) + N subagents streaming
concurrently. Reports TTFT, decode tok/s per request and aggregate. Usage: bench.py DOC_FILE [N_SUB] [BASE]"""
import json, sys, threading, time, urllib.request

doc = open(sys.argv[1] if len(sys.argv) > 1 else "tests/prompts/long.txt").read()
NSUB = int(sys.argv[2]) if len(sys.argv) > 2 else 8
BASE = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8000"
out = {}

def stream(name, messages, max_tokens, temperature=0.7, seed=1):
    body = {"messages": messages, "stream": True, "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
            "reasoning_effort": "low", "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; n = 0; text = ""; usage = None
    for line in urllib.request.urlopen(req, timeout=900):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        e = json.loads(line[6:])
        if e.get("usage"): usage = e["usage"]
        for c in e.get("choices", []):
            d = c.get("delta", {})
            piece = d.get("content", "") + d.get("reasoning_content", "")
            if piece:
                if t_first is None: t_first = time.time()
                n += 1; text += d.get("content", "")
    t1 = time.time()
    out[name] = dict(ttft=(t_first or t1) - t0, dec=(usage["completion_tokens"] - 1) / max(t1 - (t_first or t1), 1e-9) if usage else 0,
                     usage=usage, text=text, wall=t1 - t0)
    return text

def main_agent():
    msgs = [{"role": "system", "content": "You are the main agent. Answer precisely."},
            {"role": "user", "content": doc + "\n\nSummarize the document above in three sentences."}]
    ans = stream("main-1", msgs, 200, temperature=0)
    msgs += [{"role": "assistant", "content": ans}, {"role": "user", "content": "Which single number in the document matters most for decode speed? One sentence."}]
    stream("main-2", msgs, 120, temperature=0)

tasks = ["Explain TCP slow start.", "Write a haiku about rain.", "List 5 sorting algorithms with complexity.", "What is a monad?",
         "Describe the water cycle.", "Pros and cons of Rust.", "Explain RAID levels briefly.", "What causes tides?",
         "Explain gradient descent.", "Give a recipe for pancakes.", "What is DNS?", "Explain public-key crypto.",
         "What is a B-tree?", "Summarize the plot of Hamlet.", "Explain the CAP theorem.", "What is a hash map?"]
t0 = time.time()
ths = [threading.Thread(target=main_agent)]
for i in range(NSUB):
    ths.append(threading.Thread(target=stream, args=(f"sub{i}", [{"role": "user", "content": tasks[i % len(tasks)]}], 300, 0.7, i)))
ths[0].start(); time.sleep(0.2)
for t in ths[1:]: t.start(); time.sleep(0.05)
for t in ths: t.join()
wall = time.time() - t0
tot = sum(v["usage"]["completion_tokens"] for v in out.values() if v["usage"])
print(f"{'req':8s} {'prompt':>7s} {'cached':>7s} {'gen':>5s} {'ttft s':>7s} {'tok/s':>6s}")
for k in ["main-1", "main-2"] + [f"sub{i}" for i in range(NSUB)]:
    v = out[k]; u = v["usage"] or {}
    print(f"{k:8s} {u.get('prompt_tokens',0):7d} {u.get('prompt_tokens_details',{}).get('cached_tokens',0):7d} {u.get('completion_tokens',0):5d} {v['ttft']:7.2f} {v['dec']:6.1f}")
print(f"aggregate: {tot} tokens in {wall:.1f} s = {tot/wall:.0f} tok/s")
print("main-2:", out["main-2"]["text"][:200].replace("\n", " "))
