import pytest

from qa_agent import rag
from qa_agent.agent import graph, prompts

CONFIG = {"repo": "o/r", "retrieve": {"top_k": 3}, "agent": {"max_retries": 2}}
CHUNK = {
    "id": "code:a.py:1",
    "text": "a.py | skip_hidden\ndef skip_hidden(): ...",
    "metadata": {"source_type": "code", "path": "a.py", "start_line": 1, "end_line": 2, "url": "u"},
}


@pytest.fixture
def fake(monkeypatch):
    """Scripted LLM and search. Set route and grades before running the graph."""

    class Fake:
        route = "code"
        grades = ["yes"]
        searches = []
        rewrites = 0
        configs = []

        def llm(self, prompt, config=None):
            self.configs.append(config)
            if prompt.startswith("Decide where to search"):
                return self.route
            if "Do these search results" in prompt:
                return self.grades.pop(0)
            if prompt.startswith("A search over"):
                self.rewrites += 1
                return f"better query {self.rewrites}"
            return "Hidden slides are skipped [1]."

        def search(self, query, k, source_types):
            self.searches.append((query, k, source_types))
            return [CHUNK]

    f = Fake()
    monkeypatch.setattr(graph, "ask_llm", f.llm)
    monkeypatch.setattr(rag, "ask_llm", f.llm)
    monkeypatch.setattr(graph, "search", f.search)
    return f


def test_good_results_go_straight_to_answer(fake):
    result = graph.build_graph(CONFIG).invoke({"question": "Where are hidden slides skipped?"})

    assert result["path"] == ["route:code", "retrieve", "grade:good", "generate"]
    assert fake.searches == [("Where are hidden slides skipped?", 3, ["code"])]
    assert result["answer"] == "Hidden slides are skipped [1]."
    assert result["chunks"] == [CHUNK]


def test_weak_results_are_retried_with_a_rewritten_query(fake):
    fake.route = "issues"
    fake.grades = ["no", "yes"]

    result = graph.build_graph(CONFIG).invoke({"question": "Any bug about slides?"})

    assert result["path"] == [
        "route:issues", "retrieve", "grade:weak", "rewrite", "retrieve", "grade:good", "generate",
    ]
    assert [query for query, _, _ in fake.searches] == ["Any bug about slides?", "better query 1"]
    assert all(types == ["issue", "pr"] for _, _, types in fake.searches)
    assert prompts.UNCERTAIN not in result["answer"]


def test_stops_after_max_retries_and_flags_uncertainty(fake):
    fake.grades = ["no", "no", "no"]

    result = graph.build_graph(CONFIG).invoke({"question": "Something not in the data?"})

    assert result["path"].count("rewrite") == 2
    assert result["path"].count("retrieve") == 3
    assert result["path"][-1] == "generate"
    assert result["answer"].endswith(prompts.UNCERTAIN)


def test_every_llm_call_uses_the_given_config(fake):
    fake.grades = ["no", "yes"]

    graph.build_graph(CONFIG).invoke({"question": "Where are hidden slides skipped?"})

    # route, grade, rewrite, grade, generate
    assert len(fake.configs) == 5
    assert all(config is CONFIG for config in fake.configs)


def test_retrieval_only_graph_skips_generation(fake):
    result = graph.build_graph(CONFIG, with_answer=False).invoke({"question": "Where?"})

    assert result["path"] == ["route:code", "retrieve", "grade:good"]
    assert "answer" not in result
    assert result["chunks"] == [CHUNK]


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("yes", True), ("Yes.", True), ("**Yes**", True), ("no", False), ("", False),
        ("No, although yes would be nice.", False),
        ("The function lives in a.py, so yes, it is there.", False),
    ],
)
def test_parse_grade(reply, expected):
    assert graph.parse_grade(reply) is expected


def test_grade_prompt_asks_for_a_verdict_not_an_answer():
    prompt = prompts.GRADE.format(question="Where is f?", sources="[1] a.py")
    assert "Do not answer the question" in prompt
    assert prompt.rstrip().endswith("yes or no, and nothing else.")


@pytest.mark.parametrize(
    "reply, expected",
    [("code", "code"), ("Docs.", "docs"), ("**issues**", "issues"), ("I would say all", "all"), ("no idea", "all")],
)
def test_parse_route(reply, expected):
    assert graph.parse_route(reply) == expected
