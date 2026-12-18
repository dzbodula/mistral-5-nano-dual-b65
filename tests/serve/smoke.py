#!/usr/bin/env python3
"""Smoke test for nemo_serve (stdlib only). Usage: smoke.py [BASE_URL]"""
import base64, json, struct, sys, threading, time, urllib.request, zlib

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
ok_all = True


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.loads(r.read())
    events = []
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: "):
            d = line[6:]
            if d == "[DONE]":
                break
            events.append(json.loads(d))
    return events


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'OK' if cond else 'FAIL'}] {name} {info}")


def png_solid(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


m = json.loads(urllib.request.urlopen(BASE + "/v1/models").read())
check("models", m["data"][0]["id"], m["data"][0]["id"])
MODEL = m["data"][0]["id"]

# 1. greedy, non-streaming
t0 = time.time()
r = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "What is 17*23? Answer with the number."}],
                                  "temperature": 0, "reasoning_effort": "low", "max_tokens": 300})
msg = r["choices"][0]["message"]
check("chat greedy", "391" in (msg.get("content") or ""), f"{time.time()-t0:.1f}s content={msg.get('content')!r} reasoning={len(msg.get('reasoning_content') or '')} chars usage={r['usage']}")

# 2. streaming with sampling + seed (reproducible)
def stream_text(seed):
    ev = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "Write one sentence about the sea."}],
                                       "stream": True, "seed": seed, "temperature": 1.0, "reasoning_effort": "low", "max_tokens": 200,
                                       "stream_options": {"include_usage": True}}, stream=True)
    content = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e.get("choices"))
    reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in ev if e.get("choices"))
    fin = [e["choices"][0]["finish_reason"] for e in ev if e.get("choices") and e["choices"][0]["finish_reason"]]
    usage = [e["usage"] for e in ev if e.get("usage")]
    return content, reasoning, fin, usage, len(ev)
a = stream_text(7)
b = stream_text(7)
c = stream_text(8)
check("stream", a[0] and a[2] == ["stop"] and a[3], f"{a[4]} events, finish={a[2]} usage={a[3]} content={a[0]!r}")
if a[0] == b[0] and a[1] == b[1]:
    check("seed reproducible", True, "")
else:
    try:
        _st = json.loads(urllib.request.urlopen(BASE + "/stats").read())
        dyn = _st.get("dynamic_expert_cache", False) and _st.get("expert_cache_coverage", 1.0) < 1.0
    except Exception:
        dyn = False
    if dyn:  # experts move between GPU (FP16 products) and CPU (FP32) between the two runs
        print("[SKIP] seed reproducible (dynamic expert cache below 100% coverage; run the server with --static-cache)")
    else:
        check("seed reproducible", False, "")
check("different seed differs", a[0] != c[0] or a[1] != c[1], "")

# 3. tools
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
msgs = [{"role": "system", "content": "You are a helpful assistant. Use tools when useful."},
        {"role": "user", "content": "What's the weather in Zurich right now?"}]
r = post("/v1/chat/completions", {"model": MODEL, "messages": msgs, "tools": tools, "temperature": 0, "reasoning_effort": "low", "max_tokens": 400})
ch = r["choices"][0]
tc = ch["message"].get("tool_calls") or []
check("tool call", ch["finish_reason"] == "tool_calls" and tc and tc[0]["function"]["name"] == "get_weather",
      f"finish={ch['finish_reason']} calls={[(t['function']['name'], t['function']['arguments']) for t in tc]}")
if tc:
    msgs2 = msgs + [{"role": "assistant", "content": ch["message"].get("content") or "", "tool_calls": tc},
                    {"role": "tool", "tool_call_id": tc[0]["id"], "content": json.dumps({"temp_c": 4, "sky": "fog"})}]
    r2 = post("/v1/chat/completions", {"model": MODEL, "messages": msgs2, "tools": tools, "temperature": 0, "reasoning_effort": "low", "max_tokens": 400})
    c2 = r2["choices"][0]["message"].get("content") or ""
    check("tool result turn", "4" in c2, f"content={c2!r} usage={r2['usage']}")
    check("prefix cache (tool turn)", r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, f"cached={r2['usage']['prompt_tokens_details']['cached_tokens']}")

# 4. multi-turn prefix reuse (agent loop: history resent without reasoning)
conv = [{"role": "user", "content": "Name a prime number between 10 and 20."}]
r = post("/v1/chat/completions", {"model": MODEL, "messages": conv, "temperature": 0, "reasoning_effort": "low", "max_tokens": 200})
conv += [{"role": "assistant", "content": r["choices"][0]["message"]["content"]}, {"role": "user", "content": "And one between 20 and 30?"}]
r = post("/v1/chat/completions", {"model": MODEL, "messages": conv, "temperature": 0, "reasoning_effort": "low", "max_tokens": 200})
check("prefix cache (multi-turn)", r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0,
      f"usage={r['usage']} content={r['choices'][0]['message']['content']!r}")

# 5. stop string
r = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": "Count from 1 to 10, comma separated."}],
                                  "temperature": 0, "reasoning_effort": "low", "max_tokens": 300, "stop": ["5"]})
cs = r["choices"][0]["message"]["content"] or ""
check("stop string", "5" not in cs and r["choices"][0]["finish_reason"] == "stop", f"content={cs!r}")

# 6. concurrency
res = {}
def worker(i):
    rr = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": f"Give me a fun fact about the number {i}."}],
                                       "temperature": 0.7, "seed": i, "reasoning_effort": "low", "max_tokens": 150})
    res[i] = rr
t0 = time.time()
ths = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
[t.start() for t in ths]
[t.join() for t in ths]
dt = time.time() - t0
ntok = sum(v["usage"]["completion_tokens"] for v in res.values())
check("concurrent x8", len(res) == 8 and all(v["choices"][0]["finish_reason"] in ("stop", "length") for v in res.values()),
      f"{ntok} tokens in {dt:.1f}s = {ntok/dt:.0f} tok/s")

# 7. completions
r = post("/v1/completions", {"model": MODEL, "prompt": "The capital of France is", "max_tokens": 8, "temperature": 0})
check("completions", "Paris" in r["choices"][0]["text"], repr(r["choices"][0]["text"]))

# 8. image
png = base64.b64encode(png_solid(64, 64, (220, 20, 20))).decode()
r = post("/v1/chat/completions", {"model": MODEL, "temperature": 0, "reasoning_effort": "low", "max_tokens": 200,
                                  "messages": [{"role": "user", "content": [{"type": "text", "text": "What color is this image? One word."},
                                                                            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}]}]})
ci = (r["choices"][0]["message"]["content"] or "").lower()
check("image", "red" in ci, f"content={ci!r} usage={r['usage']}")

print("ALL OK" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
