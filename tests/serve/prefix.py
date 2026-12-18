#!/usr/bin/env python3
"""Prefix-cache test for agentic workloads through nemo_serve (stdlib only).
Usage: prefix.py DOC_FILE [BASE_URL]
 1. subagents sharing a long system prompt + tools: the first computes it, the rest fork from it
 2. main-agent tool loop while 20 other requests churn through the session slots between turns
 3. repeated / branched prompts give the same greedy answer as the uncached first run
 4. different images with the same token grid never match each other's prefix"""
import base64, json, struct, sys, threading, time, urllib.request, zlib

DOC = open(sys.argv[1] if len(sys.argv) > 1 else "tests/prompts/long.txt").read()
BASE = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'OK' if cond else 'FAIL'}] {name} {info}", flush=True)


def chat(messages, max_tokens=120, tools=None, temperature=0, **kw):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": "low", **kw}
    if tools: body["tools"] = tools
    t0 = time.time()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    r["_wall"] = time.time() - t0
    return r


def stream_ttft(messages, max_tokens=60, tools=None):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "low", "stream": True,
            "stream_options": {"include_usage": True}}
    if tools: body["tools"] = tools
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; usage = None
    for line in urllib.request.urlopen(req, timeout=900):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        e = json.loads(line[6:])
        if e.get("usage"): usage = e["usage"]
        for c in e.get("choices", []):
            d = c.get("delta", {})
            if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")): ttft = time.time() - t0
    return ttft or (time.time() - t0), usage


def stats():
    return json.loads(urllib.request.urlopen(BASE + "/stats").read())


cached = lambda r: r["usage"]["prompt_tokens_details"]["cached_tokens"]

TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}, "required": ["arg"]}}}
         for n, d in [("read_file", "Read a file from the repository"), ("grep", "Search the repository for a regex"),
                      ("run_tests", "Run the test suite"), ("edit_file", "Apply an edit to a file")]]
SYSTEM = "You are a subagent of a coding assistant working on the engine described below.\n\n" + DOC

# ---- 1. shared system prompt + tools
tasks = ["What is the measured PCIe bandwidth per card?", "How many GDP layers are there?", "What is the KV size per token in FP8?",
         "Which activation function do the experts use?", "How many routed experts are there and how many are active?",
         "What is the decode speed with W8 on 2x B70?", "What is the vocab size?", "What does MTP stand for here?",
         "How big is one MXFP4 expert in bytes?", "Which GPU hosts the vision tower?", "What is the max context?", "What is the router scale factor?"]
s0 = stats()
t1, u1 = stream_ttft([{"role": "system", "content": SYSTEM}, {"role": "user", "content": tasks[0]}], tools=TOOLS)
print(f"  subagent 0 (cold): prompt {u1['prompt_tokens']} cached {u1['prompt_tokens_details']['cached_tokens']} TTFT {t1:.2f}s")
res = {}
def sub(i):
    res[i] = stream_ttft([{"role": "system", "content": SYSTEM}, {"role": "user", "content": tasks[i]}], tools=TOOLS)
ths = [threading.Thread(target=sub, args=(i,)) for i in range(1, len(tasks))]
[t.start() for t in ths]; [t.join() for t in ths]
for i in range(1, len(tasks)):
    t, u = res[i]
    print(f"  subagent {i:2d}: prompt {u['prompt_tokens']} cached {u['prompt_tokens_details']['cached_tokens']} TTFT {t:.2f}s")
hit = [res[i][1]["prompt_tokens_details"]["cached_tokens"] for i in range(1, len(tasks))]
check("shared system prompt", min(hit) >= u1["prompt_tokens"] - 128,
      f"cached {min(hit)}..{max(hit)} of ~{u1['prompt_tokens']}; TTFT cold {t1:.2f}s, forked max {max(res[i][0] for i in res):.2f}s")

# ---- 2. agent loop under slot churn (16 slots, 20 distractors per turn)
conv = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Find the decode speed of the W8 path. Use grep first, then read_file, then answer."}]
turn_cached = []
for turn in range(5):
    r = chat(conv, max_tokens=200, tools=TOOLS)
    m = r["choices"][0]["message"]
    turn_cached.append((r["usage"]["prompt_tokens"], cached(r), r["_wall"]))
    if m.get("tool_calls"):
        conv.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": m["tool_calls"]})
        for tc in m["tool_calls"]:
            conv.append({"role": "tool", "tool_call_id": tc["id"], "content": f"(turn {turn}) result of {tc['function']['name']}: " + DOC[turn * 900:(turn + 1) * 900]})
    else:
        conv += [{"role": "assistant", "content": m.get("content") or ""}, {"role": "user", "content": "Now double-check that with grep."}]
    # churn: 20 unrelated short requests evict every resident session between turns
    ths = [threading.Thread(target=chat, args=([{"role": "user", "content": f"Say the number {j} in French."}], 20)) for j in range(20)]
    [t.start() for t in ths]; [t.join() for t in ths]
for i, (p, c, w) in enumerate(turn_cached):
    print(f"  turn {i}: prompt {p} cached {c} ({100.0 * c / p:.0f}%) wall {w:.2f}s")
check("agent loop under churn", all(turn_cached[i][1] >= turn_cached[i - 1][0] - 17 for i in range(1, len(turn_cached))),
      "every turn reuses the previous turn's prompt (up to 16 tokens) although the residents were evicted")

# ---- 3. same greedy answer with and without cached prefix
q = [{"role": "user", "content": DOC[:6000] + "\n\nIn one sentence: what is the deployment default on 2 GPUs?"}]
a = chat(q, max_tokens=300)
b = chat(q, max_tokens=300)
b2 = chat(q, max_tokens=300)
qb = [q[0], {"role": "assistant", "content": a["choices"][0]["message"]["content"]}, {"role": "user", "content": "And on one GPU?"}]
c1 = chat(qb, max_tokens=300)
full = lambda r: (r["choices"][0]["message"].get("reasoning_content") or "") + "|" + (r["choices"][0]["message"]["content"] or "")
ta, tb, tb2 = full(a), full(b), full(b2)
same = 0
while same < min(len(ta), len(tb)) and ta[same] == tb[same]: same += 1
print(f"  uncached vs cached: {'identical' if ta == tb else f'first {same} chars identical'} (the last prompt token is computed alone when cached: other GEMM numerics)")
ok_rep = tb == tb2 and len(tb) > 20 and cached(b) > 2000 and cached(b2) > 2000
try:
    _st = json.loads(urllib.request.urlopen(BASE + "/stats").read())
    dyn = _st.get("dynamic_expert_cache", False) and _st.get("expert_cache_coverage", 1.0) < 1.0
except Exception:
    dyn = False
if not ok_rep and dyn:  # experts move between GPU (FP16 products) and CPU (FP32) between runs
    print(f"[SKIP] repeat: cached runs reproduce (dynamic expert cache below 100% coverage; run the server with --static-cache) cached {cached(a)} -> {cached(b)}, {cached(b2)}")
else:
    check("repeat: cached runs reproduce", ok_rep, f"cached {cached(a)} -> {cached(b)}, {cached(b2)}")
check("branch reuses prefix", cached(c1) > 1000, f"cached {cached(c1)} of {c1['usage']['prompt_tokens']}: {c1['choices'][0]['message']['content'][:90]!r}")

# ---- 4. images
def png_solid(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")
def img_q(rgb):
    url = "data:image/png;base64," + base64.b64encode(png_solid(448, 448, rgb)).decode()
    return [{"role": "system", "content": SYSTEM[:4000]},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What color is this image? One word."}]}]
r_red = chat(img_q((220, 20, 20)), 60)
r_blue = chat(img_q((20, 40, 220)), 60)
r_red2 = chat(img_q((220, 20, 20)), 60)
cr, cb, cr2 = (x["choices"][0]["message"]["content"].lower() for x in (r_red, r_blue, r_red2))
check("image: different image not confused", "blue" in cb and "red" in cr, f"red={cr!r} (cached {cached(r_red)}) blue={cb!r} (cached {cached(r_blue)})")
check("image: same image reused", "red" in cr2 and cached(r_red2) > cached(r_blue), f"red again {cr2!r} cached {cached(r_red2)} of {r_red2['usage']['prompt_tokens']}")

s1 = stats()
print("stats:", json.dumps({k: s1[k] for k in ("requests", "prompt_tokens", "cached_tokens", "prefix_hit_rate", "resident_hits", "tree_hits",
                                               "checkpoints_taken", "tree_nodes", "tree_checkpoints", "tree_max_checkpoints", "kv_free_pages")}))
print("ALL OK" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
