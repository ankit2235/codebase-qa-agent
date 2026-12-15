import json

from run_eval import QUESTIONS, group_of, is_hit, matches, rate


def test_matches_paths_and_issue_numbers():
    assert matches("docling/utils/locks.py", {"path": "docling/utils/locks.py"})
    assert not matches("docling/utils/locks.py", {"path": "docling/utils/otsl.py"})
    assert matches("#5717", {"number": 5717})
    assert not matches("#5717", {"number": 5718})
    assert not matches("#5717", {"path": "docs/index.md"})


def test_is_hit_when_any_source_is_in_results():
    results = [{"metadata": {"path": "a.py"}}, {"metadata": {"number": 12}}]
    assert is_hit(["#12"], results)
    assert is_hit(["b.py", "a.py"], results)
    assert not is_hit(["b.py", "#13"], results)


def test_group_of():
    assert group_of(["docling/backend/csv_backend.py"]) == "code"
    assert group_of(["docs/usage/mcp.md"]) == "docs"
    assert group_of(["#5717"]) == "issues/PRs"


def test_rate():
    assert rate([True, False, True, True]) == "75% (3/4)"
    assert rate([]) == "-"


def test_question_file_is_valid():
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        question = json.loads(line)
        assert set(question) == {"question", "sources"}
        assert question["question"].strip()
        assert question["sources"]
