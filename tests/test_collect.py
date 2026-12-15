import json

import pytest

from qa_agent.collect import github
from qa_agent.collect.repo import read_files
from qa_agent.config import PROJECT_ROOT, load_config

FILE_KEYS = {"path", "url", "text"}
ISSUE_KEYS = {"number", "title", "body", "labels", "state", "url", "created_at", "comments"}
PR_KEYS = ISSUE_KEYS | {"merged"}


class FakeResponse:
    def __init__(self, data, next_url=None, status=200, headers=None):
        self.data = data
        self.links = {"next": {"url": next_url}} if next_url else {}
        self.status_code = status
        self.headers = headers or {}

    def json(self):
        return self.data


def make_item(number, is_pr=False, comments=0):
    item = {
        "number": number,
        "title": f"Item {number}",
        "body": None,
        "labels": [{"name": "bug"}],
        "state": "closed",
        "html_url": f"https://github.com/owner/repo/issues/{number}",
        "created_at": "2026-01-01T00:00:00Z",
        "comments": comments,
        "comments_url": f"comments/{number}",
    }
    if is_pr:
        item["pull_request"] = {"merged_at": "2026-01-02T00:00:00Z"}
    return item


def make_comment(login, kind="User"):
    return {"user": {"login": login, "type": kind}, "body": f"comment by {login}"}


def test_read_files(tmp_path):
    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "intro.md").write_text("# Intro")
    (tmp_path / "docs" / "sub" / "usage.md").write_text("# Usage")
    (tmp_path / "docs" / "logo.png").write_text("not markdown")

    files = read_files(tmp_path, "docs/**/*.md", "https://github.com/o/r/blob/abc")

    assert [f["path"] for f in files] == ["docs/intro.md", "docs/sub/usage.md"]
    assert files[0] == {
        "path": "docs/intro.md",
        "url": "https://github.com/o/r/blob/abc/docs/intro.md",
        "text": "# Intro",
    }


def test_fetch_issues_and_prs(monkeypatch):
    pages = {
        "https://api.github.com/repos/o/r/issues": FakeResponse(
            [make_item(5, comments=3), make_item(4, is_pr=True), make_item(3)], next_url="page2"
        ),
        "page2": FakeResponse([make_item(2, is_pr=True), make_item(1)]),
        "comments/5": FakeResponse(
            [make_comment("ci-bot", "Bot"), make_comment("alice"), make_comment("bob")]
        ),
    }
    monkeypatch.setattr(github, "_get", lambda session, url, params=None: pages[url])

    issues, prs = github.fetch_issues_and_prs("o/r", "token", max_issues=2, max_prs=5, max_comments=1)

    assert [i["number"] for i in issues] == [5, 3]
    assert [p["number"] for p in prs] == [4, 2]
    assert set(issues[0]) == ISSUE_KEYS
    assert set(prs[0]) == PR_KEYS
    assert issues[0]["body"] == ""
    assert issues[0]["labels"] == ["bug"]
    assert issues[0]["comments"] == [{"author": "alice", "body": "comment by alice"}]
    assert prs[0]["merged"] is True


def test_wait_time():
    assert github._wait_time(FakeResponse([], headers={"Retry-After": "30"})) == 30
    reset_soon = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "0"}
    assert github._wait_time(FakeResponse([], headers=reset_soon)) == 1
    assert github._wait_time(FakeResponse([], headers={"X-RateLimit-Remaining": "10"})) is None


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)

    def get(self, url, params=None, timeout=None):
        return self.responses.pop(0)


def test_get_retries_server_errors(monkeypatch):
    monkeypatch.setattr(github.time, "sleep", lambda seconds: None)
    ok = FakeResponse(["ok"])
    ok.raise_for_status = lambda: None
    session = FakeSession([FakeResponse([], status=502), FakeResponse([], status=503), ok])

    assert github._get(session, "url") is ok


@pytest.mark.parametrize(
    "name, keys",
    [("docs.json", FILE_KEYS), ("code.json", FILE_KEYS), ("issues.json", ISSUE_KEYS), ("prs.json", PR_KEYS)],
)
def test_collected_data_structure(name, keys):
    path = PROJECT_ROOT / load_config()["data_dir"] / name
    if not path.exists():
        pytest.skip(f"{name} not collected yet; run python -m qa_agent.collect")

    records = json.loads(path.read_text(encoding="utf-8"))
    assert records, f"{name} is empty"
    for record in records:
        assert set(record) == keys
