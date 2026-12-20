import json

import run_eval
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


def test_rate_leaves_out_questions_that_were_not_scored():
    assert rate([True, None, False]) == "50% (1/2)"
    assert rate([None]) == "-"


def test_pick_spreads_over_the_whole_file():
    assert run_eval.pick(list(range(45)), 3) == [0, 15, 30]
    assert run_eval.pick([1, 2], 10) == [1, 2]
    assert run_eval.pick([1, 2], None) == [1, 2]


def test_a_failing_question_does_not_stop_the_run(monkeypatch, capsys, tmp_path):
    questions = [{"question": name, "sources": ["a.py"]} for name in ("found", "rate limited", "not found")]
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(q) for q in questions))

    def agent_search(question, k):
        if question == "rate limited":
            raise RuntimeError("The groq API call failed: 429")
        return [{"metadata": {"path": "a.py" if question == "found" else "b.py"}}]

    monkeypatch.setattr(run_eval, "QUESTIONS", path)
    monkeypatch.setattr(run_eval, "METHODS", {})
    monkeypatch.setattr(run_eval, "agent_search", agent_search)
    monkeypatch.setattr("sys.argv", ["run_eval.py", "--agent", "--misses"])

    run_eval.main()

    out, err = capsys.readouterr()
    assert "| Agent | 50% (1/2) |" in out
    assert "Agent: 1 of 3 questions not scored" in out
    assert "Missed by Agent (1):\n  - not found" in out
    assert "rate limited" in err and "429" in err


def test_question_file_is_valid():
    for line in QUESTIONS.read_text(encoding="utf-8").splitlines():
        question = json.loads(line)
        assert set(question) == {"question", "sources"}
        assert question["question"].strip()
        assert question["sources"]
