"""Small helpers shared by the job suites."""

import os
import resource
import subprocess
import textwrap

# Answers a check needs later. They stay in this process: the model works in the job's folder and could read anything written near it.
KEYS = {}


# Memory in bytes that one program written by a model may take, in the checks as well as in the job itself (run.py --memory-gb)
MEMORY = 4 << 30


def capped():
    """preexec_fn: the child and everything it starts stay below MEMORY, and go first if the machine runs short."""
    with open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def put(repo, files):
    """Writes {path: text} into the job's repository."""
    for path, text in files.items():
        os.makedirs(os.path.dirname(f"{repo}/{path}") or repo, exist_ok=True)
        with open(f"{repo}/{path}", "w") as f:
            f.write(textwrap.dedent(text).lstrip("\n"))


def sh(repo, cmd, timeout=20):
    """Runs a shell command in the repository: (exit code, output)."""
    try:
        p = subprocess.run(cmd, shell=True, cwd=repo, capture_output=True, text=True, timeout=timeout, preexec_fn=capped)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 99, "timeout"


def rd(repo, path):
    try:
        with open(f"{repo}/{path}") as f:
            return f.read()
    except OSError:
        return ""
