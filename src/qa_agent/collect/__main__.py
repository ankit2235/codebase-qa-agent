"""Collect raw data for the configured repo. Usage: python -m qa_agent.collect"""

import json
import sys
from pathlib import Path

import requests

from qa_agent.collect.github import fetch_issues_and_prs
from qa_agent.collect.repo import clone_repo, read_files
from qa_agent.config import PROJECT_ROOT, get_key, load_config


def save(records: list[dict], path: Path) -> None:
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(records)} records to {path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    config = load_config()
    repo = config["repo"]
    settings = config["collect"]
    data_dir = PROJECT_ROOT / config["data_dir"]
    data_dir.mkdir(exist_ok=True)

    # Check the token first, so a missing key fails before the slow clone.
    token = get_key("GITHUB_TOKEN")

    sha = clone_repo(repo, data_dir / "repo")
    # Links pinned to a commit keep pointing at the same lines after the repo changes.
    url_base = f"https://github.com/{repo}/blob/{sha}"
    save(read_files(data_dir / "repo", f"{settings['docs_dir']}/**/*.md", url_base), data_dir / "docs.json")
    save(read_files(data_dir / "repo", "**/*.py", url_base), data_dir / "code.json")

    issues, prs = fetch_issues_and_prs(
        repo, token, settings["max_issues"], settings["max_prs"], settings["max_comments"]
    )
    save(issues, data_dir / "issues.json")
    save(prs, data_dir / "prs.json")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, requests.HTTPError) as e:
        sys.exit(f"Error: {e}")
