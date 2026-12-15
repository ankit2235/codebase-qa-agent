"""MCP server that lets Claude Code, Claude Desktop and other MCP clients use the Q&A tools.

Run with: python -m qa_agent.mcp_server   (talks MCP over stdin/stdout)
"""

import difflib
import functools
import json
from functools import cache
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from qa_agent.agent.graph import run
from qa_agent.config import PROJECT_ROOT, load_config
from qa_agent.index.store import get_collection
from qa_agent.llm import ask_llm
from qa_agent.rag import citation_list, source_label
from qa_agent.retrieve.hybrid import search

REPO = load_config()["repo"]
RESULTS = 5
CANDIDATES = 30  # issue threads can fill several chunks, so fetch extra before removing repeats
MAX_FILE_CHARS = 60_000

EXPLAIN = """Explain what this file from the {repo} codebase does, for a developer new to the project.
Cover its purpose, its main classes and functions and what each is for, and how it fits
into the rest of the codebase, based on what it imports and defines.
Use only the code below{note}.

File: {path}

{code}"""

server = MCPServer(
    "codebase-qa",
    instructions=(
        f"Answers questions about the {REPO} codebase from its docs, code, GitHub issues and pull requests. "
        "Every result links to its source. Use the search tools for quick lookups and `ask` for explained answers."
    ),
)


def tool(func):
    """Register func as a read-only MCP tool whose errors reach the calling AI as plain messages."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if get_collection().count() == 0:
            raise ToolError("The index is empty. Run python -m qa_agent.index first.")
        try:
            return func(*args, **kwargs)
        except RuntimeError as e:
            # The server hides the message of unexpected exceptions; a ToolError passes it on,
            # so the caller learns, for example, that an API key is missing.
            raise ToolError(str(e)) from e

    return server.tool(annotations=ToolAnnotations(read_only_hint=True))(wrapper)


def format_hits(hits: list[dict]) -> str:
    entries = []
    for i, hit in enumerate(hits, start=1):
        metadata = hit["metadata"]
        state = ""
        if "state" in metadata:
            state = f" ({metadata['state']}{', merged' if metadata.get('merged') else ''})"
        snippet = " ".join(hit["text"].split("\n", 1)[-1].split())[:400]
        entries.append(f"[{i}] {source_label(metadata)}{state}\n    {metadata['url']}\n    {snippet}")
    return "\n\n".join(entries) or "No results found."


def issue_hits(query: str, state: str) -> list[dict]:
    hits, seen = [], set()
    for hit in search(query, CANDIDATES, ["issue", "pr"]):
        metadata = hit["metadata"]
        if metadata["number"] in seen or state not in ("all", metadata["state"]):
            continue
        seen.add(metadata["number"])
        hits.append(hit)
    return hits[:RESULTS]


@cache
def code_files() -> dict[str, dict]:
    path = PROJECT_ROOT / load_config()["data_dir"] / "code.json"
    return {file["path"]: file for file in json.loads(path.read_text(encoding="utf-8"))}


# The tool docstrings are sent to the calling AI as tool descriptions; it picks a tool from them.


@tool
def ask(question: str) -> str:
    """Answer a question about the codebase in plain language, with numbered citations and source links.

    Searches the docs, code, issues and pull requests, checks whether the results answer the
    question and retries with a better search if not. Slower than the search tools because it
    makes several LLM calls. Use it when you need an explained answer, not just matching sources.

    Args:
        question: A natural-language question, e.g. "How are hidden PowerPoint slides handled?"
    """
    result = run(question)
    sources = citation_list([chunk["metadata"] for chunk in result["chunks"]])
    return f"{result['answer']}\n\nSources:\n{sources}"


@tool
def search_docs(query: str) -> str:
    """Search only the documentation pages. Returns the 5 best matching sections with links.

    Use for how-to and configuration questions: installation, usage, options, concepts.
    Fast: no LLM call.

    Args:
        query: What to look for, in words or exact option names, e.g. "document_timeout".
    """
    return format_hits(search(query, RESULTS, ["doc"]))


@tool
def search_issues(query: str, state: Literal["open", "closed", "all"] = "all") -> str:
    """Search GitHub issues and pull requests. Returns up to 5, each with its state and link.

    Use to find bug reports, feature requests and the changes that fixed or added something.
    Fast: no LLM call.

    Args:
        query: Keywords or a short description, e.g. "hidden slides in PowerPoint".
        state: "open", "closed" or "all" (default).
    """
    return format_hits(issue_hits(query, state))


@tool
def find_similar_issues(text: str) -> str:
    """Find past issues and pull requests similar to a bug description or error message.

    Paste the full bug report, error message or traceback. Use it before filing a new issue,
    to spot duplicates and earlier fixes. Fast: no LLM call.

    Args:
        text: The bug description, error message or traceback.
    """
    return format_hits(issue_hits(text, "all"))


@tool
def explain_module(path: str) -> str:
    """Summarise what one Python file of the codebase does: its purpose, main classes and functions.

    Args:
        path: The file's path in the repository, e.g. "docling/backend/msword_backend.py".
    """
    files = code_files()
    # Only files from the collected code can be read, never arbitrary paths on this machine.
    file = files.get(path.strip().removeprefix("./"))
    if file is None:
        close = difflib.get_close_matches(path, files, n=3)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ToolError(f"No Python file '{path}' in the indexed code.{hint}")

    code, note = file["text"], ""
    if len(code) > MAX_FILE_CHARS:
        code, note = code[:MAX_FILE_CHARS], " (only the beginning of this long file is shown)"
    summary = ask_llm(EXPLAIN.format(repo=REPO, path=file["path"], note=note, code=code))
    return f"{summary}\n\nSource: {file['url']}"


if __name__ == "__main__":
    server.run()
