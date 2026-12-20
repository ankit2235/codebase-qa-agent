"""Measure retrieval hit rate on the hand-written questions.

Usage: python eval/run_eval.py [--agent] [--misses] [--limit N]
"""

import argparse
import json
import sys
from functools import cache
from pathlib import Path

from qa_agent.agent.graph import build_graph
from qa_agent.config import load_config
from qa_agent.index.search import search as vector_search
from qa_agent.retrieve.bm25 import search as bm25_search
from qa_agent.retrieve.hybrid import search as hybrid_search

QUESTIONS = Path(__file__).parent / "questions.jsonl"
METHODS = {
    "Vector only": vector_search,
    "Keyword (BM25) only": bm25_search,
    "Hybrid": hybrid_search,
}
GROUPS = ["code", "docs", "issues/PRs"]


@cache
def _retrieval_agent():
    return build_graph(with_answer=False)


def agent_search(question: str, k: int) -> list[dict]:
    # k comes from the same config the agent reads, so it is not passed on.
    return _retrieval_agent().invoke({"question": question})["chunks"]


def matches(source: str, metadata: dict) -> bool:
    if source.startswith("#"):
        return metadata.get("number") == int(source[1:])
    return metadata.get("path") == source


def is_hit(sources: list[str], results: list[dict]) -> bool:
    return any(matches(source, result["metadata"]) for source in sources for result in results)


def group_of(sources: list[str]) -> str:
    first = sources[0]
    if first.startswith("#"):
        return "issues/PRs"
    return "docs" if first.startswith("docs/") else "code"


def pick(questions: list[dict], limit: int | None) -> list[dict]:
    # The file is sorted by source type, so the first N questions would cover only one type.
    if limit is None or limit >= len(questions):
        return questions
    return [questions[i * len(questions) // limit] for i in range(limit)]


def score(search, questions: list[dict], k: int) -> list[bool | None]:
    """Hit or miss per question, or None if the search failed, for example on an LLM rate limit."""
    hits = []
    for q in questions:
        try:
            hits.append(is_hit(q["sources"], search(q["question"], k)))
        except RuntimeError as e:
            print(f"Not scored: {q['question']}\n  {str(e)[:200]}", file=sys.stderr)
            hits.append(None)
    return hits


def rate(hits: list[bool | None]) -> str:
    scored = [hit for hit in hits if hit is not None]
    return f"{sum(scored) / len(scored):.0%} ({sum(scored)}/{len(scored)})" if scored else "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent", action="store_true", help="also score the agent (2-6 LLM calls per question)"
    )
    parser.add_argument("--misses", action="store_true", help="list the questions each setup missed")
    parser.add_argument("--limit", type=int, metavar="N", help="use only N questions, spread over the file")
    args = parser.parse_args()

    k = load_config()["retrieve"]["top_k"]
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
    questions = pick([json.loads(line) for line in lines if line.strip()], args.limit)
    methods = METHODS | ({"Agent": agent_search} if args.agent else {})

    rows, missed, unscored = [], {}, {}
    for name, search in methods.items():
        hits = score(search, questions, k)
        by_group = [[hit for hit, q in zip(hits, questions) if group_of(q["sources"]) == g] for g in GROUPS]
        rows.append(f"| {name} | {rate(hits)} | " + " | ".join(rate(g) for g in by_group) + " |")
        missed[name] = [q["question"] for hit, q in zip(hits, questions) if hit is False]
        unscored[name] = hits.count(None)

    # A Markdown table, so it can be pasted straight into the README.
    print(f"| Setup | Hit rate @{k} | " + " | ".join(GROUPS) + " |")
    print("|---|---|" + "---|" * len(GROUPS))
    print("\n".join(rows))

    for name, count in unscored.items():
        if count:
            print(f"\n{name}: {count} of {len(questions)} questions not scored, so its row can't be compared fairly.")

    if args.misses:
        for name, questions_missed in missed.items():
            print(f"\nMissed by {name} ({len(questions_missed)}):")
            for question in questions_missed:
                print(f"  - {question}")


if __name__ == "__main__":
    main()
