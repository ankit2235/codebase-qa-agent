import asyncio

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from qa_agent import mcp_server

ISSUE = {"source_type": "issue", "number": 7, "title": "Hidden slides leak", "state": "closed", "url": "u7"}
PR = {"source_type": "pr", "number": 8, "title": "Skip hidden slides", "state": "closed", "merged": True, "url": "u8"}
OPEN = {"source_type": "issue", "number": 9, "title": "Slides crash", "state": "open", "url": "u9"}
DOC = {"source_type": "doc", "path": "docs/usage.md", "start_line": 1, "end_line": 9, "url": "ud"}


def hit(metadata, text="title\nbody text"):
    return {"id": str(metadata), "text": text, "metadata": metadata}


class FakeCollection:
    def __init__(self, count):
        self._count = count

    def count(self):
        return self._count


@pytest.fixture(autouse=True)
def indexed(monkeypatch):
    monkeypatch.setattr(mcp_server, "get_collection", lambda: FakeCollection(100))


def call(name, **arguments):
    result = asyncio.run(mcp_server.server.call_tool(name, arguments))
    return result.content[0].text


def test_lists_the_five_read_only_tools():
    tools = asyncio.run(mcp_server.server.list_tools())

    assert sorted(t.name for t in tools) == [
        "ask", "explain_module", "find_similar_issues", "search_docs", "search_issues",
    ]
    assert all(t.annotations.read_only_hint for t in tools)
    state = next(t for t in tools if t.name == "search_issues").input_schema["properties"]["state"]
    assert state["enum"] == ["open", "closed", "all"]


def test_search_docs_searches_docs_only(monkeypatch):
    calls = []
    monkeypatch.setattr(mcp_server, "search", lambda q, k, types: calls.append((q, k, types)) or [hit(DOC)])

    text = call("search_docs", query="timeout")

    assert calls == [("timeout", 5, ["doc"])]
    assert text == "[1] docs/usage.md (lines 1-9)\n    ud\n    body text"


def test_search_issues_drops_repeats_and_filters_state(monkeypatch):
    monkeypatch.setattr(mcp_server, "search", lambda q, k, types: [hit(ISSUE), hit(OPEN), hit(ISSUE), hit(PR)])

    text = call("search_issues", query="slides", state="closed")

    assert "Issue #7: Hidden slides leak (closed)" in text
    assert "PR #8: Skip hidden slides (closed, merged)" in text
    assert "#9" not in text
    assert text.count("#7") == 1


def test_explain_module_sends_the_file_to_the_llm(monkeypatch):
    files = {"pkg/a.py": {"path": "pkg/a.py", "url": "https://x/pkg/a.py", "text": "def f(): pass"}}
    monkeypatch.setattr(mcp_server, "code_files", lambda: files)
    prompts = []
    monkeypatch.setattr(mcp_server, "ask_llm", lambda prompt: prompts.append(prompt) or "It defines f.")

    text = call("explain_module", path="./pkg/a.py")

    assert text == "It defines f.\n\nSource: https://x/pkg/a.py"
    assert "File: pkg/a.py" in prompts[0] and "def f(): pass" in prompts[0]


def test_explain_module_suggests_close_paths(monkeypatch):
    monkeypatch.setattr(mcp_server, "code_files", lambda: {"docling/backend/csv_backend.py": {}})

    with pytest.raises(ToolError, match="Did you mean: docling/backend/csv_backend.py"):
        call("explain_module", path="docling/backend/csv.py")


def test_runtime_errors_reach_the_caller(monkeypatch):
    def missing_key(question):
        raise RuntimeError("GEMINI_API_KEY is not set.")

    monkeypatch.setattr(mcp_server, "run", missing_key)

    with pytest.raises(ToolError, match="GEMINI_API_KEY is not set"):
        call("ask", question="anything")


def test_empty_index_is_reported(monkeypatch):
    monkeypatch.setattr(mcp_server, "get_collection", lambda: FakeCollection(0))

    with pytest.raises(ToolError, match="index is empty"):
        call("search_docs", query="x")
