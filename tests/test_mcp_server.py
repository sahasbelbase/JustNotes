"""Tests for the local-only MCP server and Settings MCP configuration."""

import json
import urllib.request

from just_notes.mcp_server import LocalMCPServer, MCPHandler, claude_mcp_config
from just_notes.settings import Settings
from just_notes.store import Store


def test_mcp_is_off_by_default():
    s = Settings()
    assert s.mcp_enabled is False
    assert s.mcp_port == 8765


def test_claude_mcp_config_uses_loopback_only():
    cfg = json.loads(claude_mcp_config(8765))
    assert cfg["mcpServers"]["just-notes"]["url"] == "http://127.0.0.1:8765/mcp"


def test_mcp_handler_reads_local_meetings(tmp_path):
    db = tmp_path / "notes.sqlite"
    store = Store(db)
    nid = store.add(
        "Weekly Team Sync",
        speakers={"S1": "Sahas", "S2": "Sita"},
        transcript=[
            {"speaker": "S1", "start": 0.0, "end": 3.0, "text": "हामी Graph API हेरौं।", "lang": "mixed"},
            {"speaker": "S2", "start": 4.0, "end": 7.0, "text": "I will test it by Friday.", "lang": "en"},
        ],
        notes={
            "summary": "Discussed Graph API testing.",
            "decisions": [{"text": "Use Graph API v2.", "at": "0:00"}],
            "action_items": [{"who": "S2", "what": "Test Graph API", "when": "Friday", "at": "0:04"}],
            "open_questions": [],
            "key_points": [],
        },
    )
    store.close()

    h = MCPHandler(store_path=db)
    init = h.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "just-notes"

    tools = h.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"list_meetings", "search_meetings", "get_meeting", "list_open_action_items"} <= names

    listed = json.loads(
        h.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_meetings", "arguments": {}}})["result"]["content"][0]["text"]
    )
    assert len(listed) == 1 and listed[0]["title"] == "Weekly Team Sync"
    assert listed[0]["speakers"] == ["Sahas", "Sita"]

    found = json.loads(
        h.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search_meetings", "arguments": {"query": "Graph API"}}})["result"]["content"][0]["text"]
    )
    assert [m["id"] for m in found] == [nid]

    detail = json.loads(
        h.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_meeting", "arguments": {"note_id": nid}}})["result"]["content"][0]["text"]
    )
    assert "[0:00] Sahas: हामी Graph API हेरौं।" in detail["transcript_text"]
    assert "Discussed Graph API testing." in detail["markdown"]

    tasks = json.loads(
        h.handle({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "list_open_action_items", "arguments": {}}})["result"]["content"][0]["text"]
    )
    assert len(tasks) == 1 and tasks[0]["who"] == "Sita" and tasks[0]["what"] == "Test Graph API"


def test_local_mcp_http_server_loopback_lifecycle(tmp_path):
    db = tmp_path / "notes.sqlite"
    Store(db).close()

    srv = LocalMCPServer(store_path=db, port=0)
    srv.start()
    try:
        assert srv.running
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/health", timeout=2) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["local_only"] is True

        req = urllib.request.Request(
            srv.url,
            data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert any(t["name"] == "get_meeting" for t in data["result"]["tools"])
    finally:
        srv.stop()
    assert not srv.running
