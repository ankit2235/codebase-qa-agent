from qa_agent.index.chunk import chunk_code, chunk_docs, chunk_issues, split_lines

BASE = "https://github.com/o/r/blob/abc"


def make_file(path, text):
    return {"path": path, "url": f"{BASE}/{path}", "text": text}


def test_split_lines_respects_limit_and_tracks_lines():
    pieces = split_lines(["aaaa", "bbbb", "cccc"], first_line=10, max_chars=10)
    assert pieces == [("aaaa\nbbbb", 10, 11), ("cccc", 12, 12)]


def test_split_lines_keeps_overlong_line_whole():
    assert split_lines(["x" * 50], first_line=1, max_chars=10) == [("x" * 50, 1, 1)]


def test_docs_split_by_heading_with_parent_titles():
    text = "# Install\npip install it\n## From source\nclone it\n# Usage\nrun it"
    chunks = chunk_docs([make_file("docs/guide.md", text)], max_chars=1000)

    assert [c["metadata"]["name"] for c in chunks] == ["Install", "Install > From source", "Usage"]
    assert chunks[1]["metadata"]["start_line"] == 3
    assert chunks[1]["metadata"]["url"] == f"{BASE}/docs/guide.md?plain=1#L3-L4"
    assert chunks[1]["text"].startswith("docs/guide.md | Install > From source\n")


def test_docs_ignore_comments_inside_code_blocks():
    text = "# Setup\n```bash\n# this is a shell comment\nmake\n```\n"
    chunks = chunk_docs([make_file("docs/setup.md", text)], max_chars=1000)
    assert len(chunks) == 1


def test_code_split_by_function_class_and_method():
    text = (
        "import os\n"
        "\n"
        "@decorator\n"
        "def helper():\n"
        "    return 1\n"
        "\n"
        "class Backend:\n"
        '    """Reads files."""\n'
        "    name = 'x'\n"
        "\n"
        "    def parse(self):\n"
        "        pass\n"
    )
    chunks = chunk_code([make_file("pkg/backend.py", text)], max_chars=1000)
    units = [(c["metadata"]["name"], c["metadata"]["start_line"], c["metadata"]["end_line"]) for c in chunks]

    assert units == [("helper", 3, 5), ("Backend", 7, 10), ("Backend.parse", 11, 12)]
    assert chunks[0]["metadata"]["url"] == f"{BASE}/pkg/backend.py#L3-L5"


def test_code_without_definitions_or_with_syntax_errors_is_kept_whole():
    files = [make_file("script.py", "print('hi')\nprint('bye')"), make_file("broken.py", "def (:\n")]
    chunks = chunk_code(files, max_chars=1000)
    assert [(c["metadata"]["name"], c["metadata"]["end_line"]) for c in chunks] == [
        ("script.py", 2),
        ("broken.py", 1),
    ]


def test_empty_file_gives_no_chunks():
    assert chunk_code([make_file("pkg/__init__.py", "")], max_chars=1000) == []


def test_issue_chunks_repeat_title_and_keep_metadata():
    record = {
        "number": 7,
        "title": "Hidden slides appear in output",
        "body": "line\n" * 30,
        "labels": ["bug", "pptx"],
        "state": "closed",
        "url": "https://github.com/o/r/issues/7",
        "created_at": "2026-01-01T00:00:00Z",
        "comments": [{"author": "alice", "body": "Fixed in #8"}],
    }
    chunks = chunk_issues([record], "issue", max_chars=60)

    assert len(chunks) > 1
    assert all(c["text"].startswith("Issue #7: Hidden slides appear in output\n") for c in chunks)
    assert chunks[-1]["text"].endswith("Comment by alice: Fixed in #8")
    assert chunks[0]["metadata"]["labels"] == "bug, pptx"
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_pr_with_empty_body_still_gets_a_chunk():
    record = {
        "number": 8, "title": "Skip hidden slides", "body": "", "labels": [], "state": "closed",
        "url": "u", "created_at": "t", "comments": [], "merged": True,
    }
    chunks = chunk_issues([record], "pr", max_chars=1000)
    assert [c["text"] for c in chunks] == ["PR #8: Skip hidden slides"]
    assert chunks[0]["metadata"]["merged"] is True
