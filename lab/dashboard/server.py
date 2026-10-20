"""The lab dashboard: http://127.0.0.1:8767 (reachable from this Mac only).

Shows long jobs (downloads, setup, tests, training curves and audio samples) from
~/Documents/JustNotes-lab/jobs/, and how far the voice recordings have come.
/listen is the blind listening test for the voice comparison (lab/tts/listen.py).

    PYTHONPATH=. .venv/bin/python lab/dashboard/server.py
"""

from __future__ import annotations

import http.server
import json
import re
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from lab.jobs import all_jobs, lab_dir
from lab.recorder import server as recorder
from lab.tts import listen

HERE = Path(__file__).parent
PORT = 8767
_recorder_lock = threading.Lock()  # configure() points the recorder module at one reading list at a time


def voice() -> list:
    """Each reading list that has takes: sentences kept, minutes by language and set, takes left to review."""
    out = []
    with _recorder_lock:
        for path in sorted((HERE.parent / "recorder").glob("sentences_*.jsonl")):
            recorder.configure(path)
            if not recorder.LOG.exists():
                continue
            s, review = recorder.state(), recorder.review_items()
            out.append({"name": path.stem.replace("sentences_", ""), "done": s["done"], "total": s["total"],
                        "skipped": s["skipped"], "minutes": s["minutes"], "room": s["room"],
                        "review": {"listed": len(review), "answered": sum(1 for i in review if i["said"])}})
    return out


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/jobs":
            return self._send(all_jobs())
        if url.path == "/api/voice":
            return self._send(voice())
        rnd = parse_qs(url.query).get("round", [listen.DEFAULT_ROUND])[0]
        if rnd not in listen.ROUNDS:
            return self._send({"error": "unknown round"}, code=404)
        if url.path == "/api/listen":
            return self._send(listen.state(rnd))
        if m := re.fullmatch(r"/listen/audio/([\w-]+)/([ABCD])\.wav", url.path):
            if m[1] not in listen.ITEMS or m[2] not in listen.letters(rnd):
                return self._send({"error": "not found"}, code=404)
            return self._send(listen.clip_bytes(rnd, m[1], m[2]), "audio/wav")
        if url.path == "/listen":
            return self._send((HERE / "listen.html").read_bytes(), "text/html; charset=utf-8")
        if url.path == "/audio":  # training samples; only files inside the lab folder
            path = Path(parse_qs(url.query).get("path", [""])[0]).resolve()
            inside = lab_dir().resolve() in path.parents
            if not (inside and path.suffix == ".wav" and path.is_file()):
                return self._send({"error": "not found"}, code=404)
            return self._send(path.read_bytes(), "audio/wav")
        return self._send((HERE / "dashboard.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        url = urlparse(self.path)
        rnd = parse_qs(url.query).get("round", [listen.DEFAULT_ROUND])[0]
        if url.path != "/api/listen" or rnd not in listen.ROUNDS:
            return self._send({"error": "unknown"}, code=404)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            listen.rate(rnd, body.get("item", ""), body.get("letter", ""), int(body.get("like", 0)), int(body.get("clear", 0)),
                        bool(body.get("wrong_words")))
        except (ValueError, TypeError) as e:
            return self._send({"error": str(e)}, code=400)
        return self._send(listen.state(rnd))

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Dashboard: http://127.0.0.1:{PORT}", flush=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
