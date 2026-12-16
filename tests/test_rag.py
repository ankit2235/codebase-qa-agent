from langchain_core.documents import Document

from qa_agent import rag
from qa_agent.retrieve import vector

CODE = {
    "source_type": "code",
    "path": "docling/backend/pptx.py",
    "start_line": 10,
    "end_line": 20,
    "url": "https://github.com/o/r/blob/abc/docling/backend/pptx.py#L10-L20",
}
ISSUE = {"source_type": "issue", "number": 42, "title": "Hidden slides leak", "url": "https://github.com/o/r/issues/42"}
PR = {"source_type": "pr", "number": 43, "title": "Skip hidden slides", "url": "https://github.com/o/r/pull/43"}


def test_source_label():
    assert rag.source_label(CODE) == "docling/backend/pptx.py (lines 10-20)"
    assert rag.source_label(ISSUE) == "Issue #42: Hidden slides leak"
    assert rag.source_label(PR) == "PR #43: Skip hidden slides"


def test_format_sources_numbers_from_one():
    docs = [Document(page_content="code text", metadata=CODE), Document(page_content="issue text", metadata=ISSUE)]
    assert rag.format_sources(docs) == (
        "[1] docling/backend/pptx.py (lines 10-20)\ncode text\n\n"
        "[2] Issue #42: Hidden slides leak\nissue text"
    )


def test_vector_retriever_wraps_search(monkeypatch):
    calls = []

    def fake_search(query, k):
        calls.append((query, k))
        return [{"text": "code text", "metadata": CODE, "score": 0.9}]

    monkeypatch.setattr(vector, "search", fake_search)

    docs = vector.VectorRetriever(k=3).invoke("hidden slides")

    assert calls == [("hidden slides", 3)]
    assert docs == [Document(page_content="code text", metadata=CODE)]


def test_chain_puts_sources_in_prompt_and_returns_them(monkeypatch):
    monkeypatch.setattr(vector, "search", lambda query, k: [
        {"text": "def skip_hidden(): ...", "metadata": CODE, "score": 0.9},
        {"text": "Fixed by skipping hidden slides", "metadata": PR, "score": 0.8},
    ])
    prompts = []
    monkeypatch.setattr(rag, "ask_llm", lambda prompt, config=None: prompts.append(prompt) or "Hidden slides are skipped [1][2].")

    result = rag.build_chain(vector.VectorRetriever(k=2), "o/r").invoke("How are hidden slides handled?")

    assert result["answer"] == "Hidden slides are skipped [1][2]."
    assert [doc.metadata for doc in result["docs"]] == [CODE, PR]
    prompt = prompts[0]
    assert "the o/r codebase" in prompt
    assert "[1] docling/backend/pptx.py (lines 10-20)\ndef skip_hidden(): ..." in prompt
    assert "[2] PR #43: Skip hidden slides" in prompt
    assert "Question: How are hidden slides handled?" in prompt
    assert rag.NOT_FOUND in prompt
