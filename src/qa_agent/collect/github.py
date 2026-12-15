import time

import requests

API = "https://api.github.com"
MAX_RETRIES = 3


def _wait_time(response: requests.Response) -> float | None:
    # GitHub signals two kinds of rate limit: a secondary limit with Retry-After,
    # and the hourly quota running out, which comes with a reset timestamp.
    if "Retry-After" in response.headers:
        return int(response.headers["Retry-After"])
    if response.headers.get("X-RateLimit-Remaining") == "0":
        reset = int(response.headers["X-RateLimit-Reset"])
        return max(reset - time.time(), 0) + 1
    return None


def _get(session: requests.Session, url: str, params: dict | None = None) -> requests.Response:
    server_errors = 0
    while True:
        response = session.get(url, params=params, timeout=30)
        if response.status_code >= 500 and server_errors < MAX_RETRIES:
            # GitHub sometimes answers 502 under load; a retry a moment later usually works.
            server_errors += 1
            time.sleep(2 ** server_errors)
            continue

        wait = _wait_time(response) if response.status_code in (403, 429) else None
        if wait is None:
            response.raise_for_status()
            return response
        print(f"Rate limited by GitHub, waiting {wait:.0f}s")
        time.sleep(wait)


def _fetch_comments(session: requests.Session, item: dict, limit: int) -> list[dict]:
    if item["comments"] == 0:
        return []
    response = _get(session, item["comments_url"])
    # Bot comments (CI results, DCO checks) are noise for answering questions.
    human = [c for c in response.json() if c["user"]["type"] != "Bot"]
    return [{"author": c["user"]["login"], "body": c["body"]} for c in human[:limit]]


def _to_record(session: requests.Session, item: dict, max_comments: int) -> dict:
    record = {
        "number": item["number"],
        "title": item["title"],
        "body": item["body"] or "",
        "labels": [label["name"] for label in item["labels"]],
        "state": item["state"],
        "url": item["html_url"],
        "created_at": item["created_at"],
        "comments": _fetch_comments(session, item, max_comments),
    }
    if "pull_request" in item:
        record["merged"] = item["pull_request"].get("merged_at") is not None
    return record


def fetch_issues_and_prs(
    repo: str, token: str, max_issues: int, max_prs: int, max_comments: int
) -> tuple[list[dict], list[dict]]:
    """Fetch the newest issues and PRs of a repo, each with its first few human comments."""
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    })

    # The issues endpoint returns both issues and PRs, so one pass fills both lists.
    url = f"{API}/repos/{repo}/issues"
    params = {"state": "all", "sort": "created", "direction": "desc", "per_page": 100}
    issues, prs = [], []

    while url and (len(issues) < max_issues or len(prs) < max_prs):
        response = _get(session, url, params)
        for item in response.json():
            target, limit = (prs, max_prs) if "pull_request" in item else (issues, max_issues)
            if len(target) < limit:
                target.append(_to_record(session, item, max_comments))
        print(f"Fetched {len(issues)} issues and {len(prs)} PRs so far")

        url = response.links.get("next", {}).get("url")
        params = None  # the next-page URL already includes the query

    return issues, prs
