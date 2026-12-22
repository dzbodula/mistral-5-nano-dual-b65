"""Recording proxy between the agent harness and a model server: one JSON line per chat request, with the request, the raw answer and the times.

It can also set the reasoning effort on requests that name none, and add a note to the system prompt of requests that carry tools.
"""

import argparse
import http.client
import http.server
import json
import threading
import time
import urllib.parse

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--url", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--effort", default="")
ap.add_argument("--effort-style", choices=["field", "template"], default="field")
ap.add_argument("--note")
ap.add_argument("--extra", type=json.loads, default={}, help="JSON fields added to every request that does not have them")
o = ap.parse_args()
UP = urllib.parse.urlparse(o.url)
NOTE = open(o.note).read().strip() if o.note else ""
LOCK = threading.Lock()


def adjusted(body):
    b = json.loads(body)
    if o.effort and "reasoning_effort" not in b:
        if o.effort_style == "field":
            b["reasoning_effort"] = o.effort
        else:
            b["chat_template_kwargs"] = {"reasoning_effort": o.effort, "enable_thinking": True}
    b = {**o.extra, **b}
    first = b["messages"][0]
    if NOTE and b.get("tools") and first["role"] == "system" and isinstance(first["content"], str):
        first["content"] += "\n\n" + NOTE
    return json.dumps(b).encode()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.forward(None)

    def do_POST(self):
        self.forward(self.rfile.read(int(self.headers.get("Content-Length") or 0)))

    def forward(self, body):
        t0 = time.time()
        chat = body is not None and self.path.endswith("/chat/completions")
        if chat:
            body = adjusted(body)
        up = http.client.HTTPConnection(UP.hostname, UP.port, timeout=600)
        up.request(
            self.command,
            UP.path.rstrip("/") + self.path,
            body,
            {"Content-Type": "application/json", "Authorization": self.headers.get("Authorization", "")},
        )
        r = up.getresponse()
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        got, first = b"", None
        try:
            while True:
                x = r.read1(65536)
                if not x:
                    break
                got += x
                first = first or (time.time() if got.count(b"data: ") > 1 else None)
                self.wfile.write(x)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            got += b"\n<client went away>"
        up.close()
        if chat:
            now = time.time()
            row = {
                "t": t0,
                "status": r.status,
                "first_s": round((first or now) - t0, 3),
                "s": round(now - t0, 3),
                "req": json.loads(body),
                "resp": got.decode("utf-8", "replace"),
            }
            with LOCK, open(o.out, "a") as f:
                f.write(json.dumps(row) + "\n")


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


Server(("127.0.0.1", o.port), Handler).serve_forever()
