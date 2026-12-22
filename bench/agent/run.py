#!/usr/bin/env python3
"""Runs real coding jobs through an agent harness against any OpenAI-compatible server, and scores them with checks the model never sees.

    python3 run.py --name mistral --url http://127.0.0.1:8123 --model mistral-5-nano --context 131072 --suite easy_b --rounds 3 --note

Every job starts in a fresh git repository. The harness (DeepSeek Harness, `npm i -g @deepseek-ai/dsh`) gets the request and works with its own
tools: it reads and edits files, runs commands and starts subagents until it says it is done or the time limit ends it. A recording proxy sits
between the harness and the server, so each request, answer and time is kept. Results go to --out, one JSON line per job.
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common
import jobs_easy_a
import jobs_easy_b
import jobs_hard
from common import sh

SUITES = {"easy_a": jobs_easy_a.JOBS, "easy_b": jobs_easy_b.JOBS, "hard": jobs_hard.JOBS}
LIMITS = {"easy_a": 100, "easy_b": 100, "hard": 240}


def schema_error(value, schema, path="args"):
    """What is wrong with a tool call's arguments according to the tool's JSON schema, or None."""
    kinds = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}
    kind = schema.get("type")
    if isinstance(kind, str) and kind in kinds:
        if not isinstance(value, kinds[kind]) or (kind in ("integer", "number") and isinstance(value, bool)):
            return f"{path} is {type(value).__name__}, not {kind}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{path}={value!r} not allowed"
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                return f"{path}.{k} missing"
        for k, x in value.items():
            if k in schema.get("properties", {}):
                e = schema_error(x, schema["properties"][k], f"{path}.{k}")
            else:
                e = f"{path}.{k} unknown" if schema.get("additionalProperties") is False else None
            if e:
                return e
    if isinstance(value, list):
        for i, x in enumerate(value):
            e = schema_error(x, schema.get("items", {}), f"{path}[{i}]")
            if e:
                return e
    return None


def events(raw):
    """The JSON events of a recorded streaming answer."""
    for line in raw.split("\n"):
        if line.startswith("data: {"):
            try:
                yield json.loads(line[6:])
            except ValueError:
                pass


def usage_of(rows):
    """Counts over one job's recorded requests: tokens, tool calls and whether each call fits the tool it names."""
    st = dict(
        requests=0,
        tokens_written=0,
        tokens_read=0,
        tokens_reused=0,
        longest_prompt=0,
        tool_calls=0,
        malformed_calls=0,
        model_s=0.0,
    )
    problems = []
    for row in rows:
        st["requests"] += 1
        st["model_s"] += row["s"]
        if row["status"] != 200:
            problems.append(f"HTTP {row['status']}: {row['resp'][:120]}")
        tools = {t["function"]["name"]: t["function"]["parameters"] for t in row["req"].get("tools") or []}
        calls = {}
        for ev in events(row["resp"]):
            u = ev.get("usage")
            if u:
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                st["tokens_written"] += u.get("completion_tokens", 0)
                st["tokens_read"] += u.get("prompt_tokens", 0) - cached
                st["tokens_reused"] += cached
                st["longest_prompt"] = max(st["longest_prompt"], u.get("prompt_tokens", 0))
            for ch in ev.get("choices", []):
                for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                    call = calls.setdefault(tc["index"], ["", ""])
                    call[0] += tc.get("function", {}).get("name") or ""
                    call[1] += tc.get("function", {}).get("arguments") or ""
        for name, args in calls.values():
            st["tool_calls"] += 1
            try:
                e = f"no tool named {name!r}" if name not in tools else schema_error(json.loads(args), tools[name])
            except ValueError as ex:
                e = f"bad JSON: {ex}"
            if e:
                st["malformed_calls"] += 1
                problems.append(f"{name}: {e}"[:160])
    st["model_s"] = round(st["model_s"], 2)
    return st, problems


def harness_patch(o, port):
    """Harness settings: one provider (the recorder), no tools that depend on anything outside the harness."""
    model = {"id": o.model, "name": o.model, "contextWindow": o.context, "maxTokens": o.max_tokens, "reasoning": True, "input": ["text"]}
    provider = {
        "displayName": o.name,
        "apiKeyEnv": "AGENT_BENCH_KEY",
        "api": "openai-completions",
        "baseURL": f"http://127.0.0.1:{port}/v1",
        "models": [model],
    }
    return [
        {"id": "llm-pi-ai", "config": {"providers": {"bench": provider}}},
        {"id": "agent-default-model", "config": {"provider": "bench", "model": o.model}},
        {
            "id": "compaction-basic",
            "config": {"modelPolicies": [{"provider": "bench", "model": o.model, "headroomTokens": 4096}]},
        },
        {"id": "tool-goal", "disabled": True},
        {"id": "tool-workflow", "disabled": True},
        {"id": "tool-subagent-fork", "disabled": True},
        {"id": "subagent", "config": {"maxDepth": 1, "maxActiveSubagents": 16}},
    ]


def listening(url):
    """Is anything answering at the server's address?"""
    u = urllib.parse.urlsplit(url)
    try:
        socket.create_connection((u.hostname, u.port or (443 if u.scheme == "https" else 80)), 5).close()
        return True
    except OSError:
        return False


def run_job(o, work, home, patch, record, suite, name, limit):
    setup, check = SUITES[suite][name]
    repo = f"{work}/{name}"
    os.makedirs(repo)
    sh(repo, "git init -q .")
    ask = setup(repo)
    sh(repo, "git add -A; git -c user.name=t -c user.email=t@t commit -qm start --allow-empty")
    first = sum(1 for _ in open(record))
    env = dict(os.environ, DSH_HOME=home, AGENT_BENCH_KEY="none")
    env.update(BASH_ENV=f"{HERE}/limits.sh", AGENT_BENCH_MEMORY_KB=str(common.MEMORY >> 10))
    t0 = time.time()
    with open(f"{work}/{name}.out", "w") as out, open(f"{work}/{name}.err", "w") as err:
        p = subprocess.Popen(
            ["dsh", "--profile", "headless", "--patch", patch, ask],
            cwd=repo,
            env=env,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            ended = "ok" if p.wait(limit) == 0 else f"exit {p.returncode}"
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            ended = "time limit"
            time.sleep(1)
    seconds = time.time() - t0
    time.sleep(0.3)  # the recorder writes its last line after the answer has ended
    rows = [json.loads(line) for line in open(record).readlines()[first:]]
    if not listening(o.url) or not rows:
        sys.exit(f"{name}: the server at {o.url} is gone. This job is not counted; continue with --first-round once it is back.")
    try:
        right, found = check(repo)
    except Exception as e:
        right, found = False, repr(e)
    st, problems = usage_of(rows)
    return dict(
        suite=suite,
        job=name,
        score=round(float(right), 4),
        seconds=round(seconds, 1),
        ended=ended,
        **st,
        problems=problems[:5],
        found="" if float(right) == 1 else str(found)[:400],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="label for the results")
    ap.add_argument("--url", required=True, help="OpenAI-compatible server, without /v1")
    ap.add_argument("--model", required=True, help="model id to send")
    ap.add_argument("--context", type=int, default=131072, help="context window the harness may use")
    ap.add_argument("--suite", choices=list(SUITES), required=True)
    ap.add_argument("--jobs", nargs="*", help="only these jobs")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--first-round", type=int, default=1, help="number of the first round, to continue an earlier run")
    ap.add_argument("--limit", type=int, help="seconds per job (default: 100, hard jobs 240)")
    ap.add_argument("--effort", default="low", help="reasoning effort for requests that name none; empty: leave them alone")
    ap.add_argument(
        "--effort-style",
        choices=["field", "template"],
        default="field",
        help="field: reasoning_effort; template: chat_template_kwargs",
    )
    ap.add_argument("--max-tokens", type=int, default=32768, help="longest single answer, thinking included")
    ap.add_argument("--extra", default="{}", help="JSON fields added to every request, such as a server's own thinking limit")
    ap.add_argument(
        "--note",
        nargs="?",
        const=f"{HERE}/working_habits.txt",
        help="file added to the system prompt (default: working_habits.txt)",
    )
    ap.add_argument("--memory-gb", type=float, default=4, help="memory one program written by the model may take")
    ap.add_argument("--port", type=int, default=8190, help="port of the recording proxy")
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--keep", help="folder that keeps the repositories and recordings")
    o = ap.parse_args()
    json.loads(o.extra)
    if not shutil.which("dsh"):
        sys.exit("the harness is missing: npm i -g @deepseek-ai/dsh")
    common.MEMORY = int(o.memory_gb * 2**30)
    base = o.keep or tempfile.mkdtemp(prefix="agent_bench_")
    names = o.jobs or list(SUITES[o.suite])
    limit = o.limit or LIMITS[o.suite]
    for rnd in range(o.first_round, o.first_round + o.rounds):
        work = f"{base}/{o.name}/{o.suite}-{rnd}"
        for old in (work, work + "-home"):
            shutil.rmtree(old, ignore_errors=True)
        os.makedirs(work + "-home")
        os.makedirs(work)
        patch, record = f"{work}-patch.yml", f"{work}.requests.jsonl"
        with open(patch, "w") as f:
            json.dump(harness_patch(o, o.port), f, indent=1)
        open(record, "w").close()
        cmd = [
            sys.executable,
            f"{HERE}/recorder.py",
            "--port",
            str(o.port),
            "--url",
            o.url,
            "--out",
            record,
            "--effort",
            o.effort,
            "--effort-style",
            o.effort_style,
            "--extra",
            o.extra,
        ]
        rec = subprocess.Popen(cmd + (["--note", o.note] if o.note else []))
        time.sleep(0.5)
        if rec.poll() is not None:
            sys.exit(f"the recorder did not start: is port {o.port} in use?")
        done = []
        try:
            for name in names:
                r = run_job(o, work, work + "-home", patch, record, o.suite, name, limit)
                r = dict(name=o.name, round=rnd, note=bool(o.note), effort=o.effort, **r, at=time.strftime("%Y-%m-%d %H:%M:%S"))
                done.append(r)
                with open(o.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
                extra = "" if r["ended"] == "ok" else f"  [{r['ended']}]"
                extra += "".join(f"\n     {p}" for p in r["problems"]) + (f"\n     check: {r['found']}" if r["found"] else "")
                print(
                    f"{'PASS' if r['score'] == 1 else 'FAIL'} {r['score']:.2f} {name:8} {r['seconds']:6.1f} s  {r['requests']:3} requests, {r['tool_calls']:3} calls "
                    f"({r['malformed_calls']} malformed), {r['tokens_written']:6} tokens written, {r['tokens_read']:6} read{extra}",
                    flush=True,
                )
        finally:
            rec.terminate()
        full = sum(r["score"] == 1 for r in done)
        print(
            f"{o.name} {o.suite} round {rnd}: {full} of {len(done)} right, mean {sum(r['score'] for r in done) / len(done):.3f}, {sum(r['seconds'] for r in done):.0f} s",
            flush=True,
        )
    if not o.keep:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
