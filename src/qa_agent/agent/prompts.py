ROUTE = """Decide where to search to answer a question about the {repo} codebase.

- docs: how to install, use or configure it, its options and concepts
- code: where something is implemented, which file, function or class does it
- issues: bug reports, feature requests, pull requests, past changes and fixes
- all: unclear, or the answer needs more than one of these

Question: {question}

Reply with one word: docs, code, issues or all."""

GRADE = """You check whether search results are good enough to answer a question.
Do not answer the question yourself.

Question: {question}

Search results:
{sources}

Do these search results contain the information needed to answer the question?
Reply with exactly one word, yes or no, and nothing else."""

REWRITE = """A search over the {repo} codebase did not find what this question needs.

Question: {question}
Search query used: {query}

Write a better search query. Use the specific words likely to appear in the code,
docs or issues, such as function names, file names, options or error messages.
Reply with the query only."""

UNCERTAIN = "Note: the sources found may not fully answer this question, so treat this answer with care."
