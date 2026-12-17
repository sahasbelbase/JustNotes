"""Local-only read-only MCP server for Just Notes.

Exposes only the user's own meetings stored in local notes.sqlite over:
- Local Streamable HTTP (strictly bound to 127.0.0.1, never 0.0.0.0), or
- Standard I/O (`python -m just_notes.mcp_server`).

Off by default in Settings; nothing ever leaves this machine.
"""

from __future__ import annotations

import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, List, Optional

from .notes.summarize import format_transcript, speaker_display_name, to_markdown
from .store import Store

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "just-notes", "version": "1.0.0"}
MAX_BODY_BYTES = 1_048_576
_LOCAL_HOST_RE = re.compile(r"^(?:127\.0\.0\.1|localhost)(?::\d{1,5})?$", re.IGNORECASE)

TOOLS: List[dict] = [
    {
        "name": "list_meetings",
        "description": "List recorded meetings stored locally in Just Notes (newest first).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Max meetings to return (default 20).", "default": 20}
            },
        },
    },
    {
        "name": "search_meetings",
        "description": "Search local Just Notes meetings by title, transcript, or notes (supports Nepali & English).",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search query text."}},
            "required": ["query"],
        },
    },
    {
        "name": "get_meeting",
        "description": "Read a meeting's notes (Markdown + structured JSON) and speaker-labeled transcript.",
        "inputSchema": {
            "type": "object",
            "properties": {"note_id": {"type": "integer", "description": "Meeting ID from list_meetings."}},
            "required": ["note_id"],
        },
    },
    {
        "name": "list_open_action_items",
        "description": "List all unchecked action items across local meetings with owner and deadline.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def claude_mcp_config(port: int = 8765) -> str:
    """Copy-paste JSON snippet for connecting a local Claude client to Just Notes on 127.0.0.1."""
    cfg = {
        "mcpServers": {
            "just-notes": {
                "type": "http",
                "url": f"http://127.0.0.1:{int(port)}/mcp",
            }
        }
    }
    return json.dumps(cfg, indent=2)


class MCPHandler:
    """Handles MCP JSON-RPC 2.0 requests against a local Store."""

    def __init__(self, store_path: Optional[Path] = None):
        self.store_path = store_path

    def _open_store(self) -> Store:
        return Store(self.store_path)

    def handle(self, req: Any) -> Optional[dict]:
        if not isinstance(req, dict):
            return self._error(None, -32600, "Invalid Request")
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        # Notifications have no id and expect no JSON-RPC result body
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            return self._ok(req_id, {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            })
        if method == "ping":
            return self._ok(req_id, {})
        if method == "tools/list":
            return self._ok(req_id, {"tools": TOOLS})
        if method == "tools/call":
            return self._call_tool(req_id, params)
        return self._error(req_id, -32601, f"Method not found: {method}")

    def _call_tool(self, req_id: Any, params: dict) -> dict:
        name = params.get("name", "")
        args = params.get("arguments") or {}
        store = self._open_store()
        try:
            if name == "list_meetings":
                limit = max(1, min(100, int(args.get("limit", 20))))
                rows = store.list()[:limit]
                items = [
                    {
                        "id": r["id"],
                        "title": r["title"],
                        "kind": r["kind"],
                        "created": r["created"],
                        "duration": r["duration"],
                        "languages": r["languages"],
                        "status": r["status"],
                        "speakers": [speaker_display_name(k, r["speakers"]) for k in sorted(r["speakers"] or {})],
                    }
                    for r in rows
                ]
                return self._tool_ok(req_id, items)

            if name == "search_meetings":
                q = str(args.get("query") or "").strip()
                if not q:
                    return self._tool_ok(req_id, [])
                rows = store.search(q)
                items = [
                    {"id": r["id"], "title": r["title"], "snippet": r.get("snippet", "")}
                    for r in rows
                ]
                return self._tool_ok(req_id, items)

            if name == "get_meeting":
                note_id = int(args["note_id"])
                note = store.get(note_id)
                if note is None:
                    return self._tool_err(req_id, f"Meeting {note_id} not found")
                names = note.get("speakers") or {}
                named_turns = [
                    {**t, "speaker": speaker_display_name(t["speaker"], names)}
                    for t in (note.get("transcript") or [])
                ]
                notes = note.get("notes") or {}
                payload = {
                    "id": note["id"],
                    "title": note["title"],
                    "created": note["created"],
                    "duration": note["duration"],
                    "languages": note["languages"],
                    "status": note["status"],
                    "markdown": to_markdown(notes, note["title"]) if notes else "",
                    "notes": notes,
                    "transcript_text": format_transcript(named_turns),
                    "transcript": named_turns,
                }
                return self._tool_ok(req_id, payload)

            if name == "list_open_action_items":
                tasks = store.open_tasks()
                out = []
                for t in tasks:
                    names = t.get("speakers")
                    if names is None:
                        names = (store.get(t["note_id"]) or {}).get("speakers") or {}
                    out.append({
                        "note_id": t["note_id"],
                        "note_title": t["note_title"],
                        "who": speaker_display_name(t.get("who") or "", names) or "Not assigned",
                        "what": t.get("what", ""),
                        "when": t.get("when", ""),
                        "at": t.get("at", ""),
                    })
                return self._tool_ok(req_id, out)

            return self._error(req_id, -32602, f"Unknown tool: {name}")
        except Exception as e:
            return self._tool_err(req_id, str(e))
        finally:
            store.close()

    @staticmethod
    def _ok(req_id: Any, result: dict) -> dict:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    @classmethod
    def _tool_ok(cls, req_id: Any, data: Any) -> dict:
        return cls._ok(
            req_id,
            {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}]},
        )

    @classmethod
    def _tool_err(cls, req_id: Any, message: str) -> dict:
        return cls._ok(
            req_id,
            {"isError": True, "content": [{"type": "text", "text": message}]},
        )


class LocalMCPServer:
    """Local-only HTTP MCP server bound strictly to 127.0.0.1."""

    def __init__(self, store_path: Optional[Path] = None, port: int = 8765):
        self.store_path = store_path
        self.port = int(port)
        self._handler = MCPHandler(store_path=store_path)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._httpd is not None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def start(self) -> None:
        with self._lock:
            if self._httpd is not None:
                return
            mcp = self._handler

            class _RequestHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    pass

                def _send_json(self, code: int, body: Optional[dict]) -> None:
                    raw = b"" if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    if raw:
                        self.wfile.write(raw)

                def _validate_local_request(self) -> bool:
                    origin = (self.headers.get("Origin") or "").strip()
                    if origin:
                        self._send_json(403, {"error": "Cross-origin requests are forbidden"})
                        return False
                    host = (self.headers.get("Host") or "").strip()
                    if not host or not _LOCAL_HOST_RE.fullmatch(host):
                        self._send_json(403, {"error": "Invalid Host header"})
                        return False
                    return True

                def do_GET(self):
                    if not self._validate_local_request():
                        return
                    if self.path in ("/health", "/mcp"):
                        self._send_json(200, {"status": "ok", "local_only": True, "server": SERVER_INFO})
                    else:
                        self._send_json(404, {"error": "not found"})

                def do_POST(self):
                    if not self._validate_local_request():
                        return
                    if self.path not in ("/mcp", "/"):
                        self._send_json(404, {"error": "not found"})
                        return
                    raw_len = self.headers.get("Content-Length")
                    if raw_len is None:
                        if (self.headers.get("Transfer-Encoding") or "").strip():
                            self._send_json(411, MCPHandler._error(None, -32600, "Length Required"))
                            return
                        length = 0
                    else:
                        try:
                            length = int(raw_len.strip())
                        except ValueError:
                            self._send_json(400, MCPHandler._error(None, -32600, "Invalid Content-Length"))
                            return
                        if length < 0:
                            self._send_json(400, MCPHandler._error(None, -32600, "Invalid Content-Length"))
                            return
                        if length > MAX_BODY_BYTES:
                            self._send_json(413, MCPHandler._error(None, -32600, "Payload too large"))
                            return
                    raw = self.rfile.read(length) if length > 0 else b""
                    try:
                        req = json.loads(raw.decode("utf-8"))
                    except ValueError:
                        self._send_json(400, MCPHandler._error(None, -32700, "Parse error"))
                        return
                    resp = mcp.handle(req)
                    if resp is None:
                        self._send_json(202, None)
                    else:
                        self._send_json(200, resp)

            # Strictly loopback only (127.0.0.1) so nothing is exposed to the network
            self._httpd = ThreadingHTTPServer(("127.0.0.1", self.port), _RequestHandler)
            self.port = self._httpd.server_address[1]
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            httpd = self._httpd
            self._httpd = None
            self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()


def serve_stdio(store_path: Optional[Path] = None) -> None:
    """Run MCP over stdin/stdout (newline-delimited JSON-RPC)."""
    handler = MCPHandler(store_path=store_path)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            resp = MCPHandler._error(None, -32700, "Parse error")
        else:
            resp = handler.handle(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
