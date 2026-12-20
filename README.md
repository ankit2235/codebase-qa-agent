# Codebase Q&A Agent

Ask questions about a large codebase and get answers that link to the exact sources: docs pages, lines of code, GitHub issues and pull requests. Use it from the command line, or from Claude Code and other MCP clients through its MCP server.

The demo data is [Docling](https://github.com/docling-project/docling), a document-conversion library with about 700 Python files, 65 docs pages and an active issue tracker. To point it at another repository, change `repo` in `config.yaml`.

![Asking a question in the terminal](assets/demo-cli.gif)

<!-- Demo 2: assets/demo-mcp.gif (Claude Code calling find_similar_issues) -->

## What it does

- **Answers with citations.** Every claim cites a numbered source, and every source links to GitHub. Code and docs links are pinned to a commit and point at the exact lines.
- **Searches four kinds of sources:** Markdown docs, Python code, issues and pull requests.
- **Combines two kinds of search.** Vector search finds text with the same meaning, and BM25 keyword search finds exact names and error messages. Hybrid search merges the two.
- **Runs as an agent.** A LangGraph agent picks where to search, checks whether the results answer the question, and rewrites the search and tries again if they don't.
- **Is measured.** A hand-written set of 45 questions, each with a known correct source, scores every retrieval setup.
- **Plugs into AI assistants.** An MCP server exposes five tools: `ask`, `search_docs`, `search_issues`, `find_similar_issues` and `explain_module`.

## How it works

```mermaid
flowchart TD
    GH[GitHub repo and API] -->|clone, fetch with pagination and rate-limit handling| RAW[Raw JSON: docs, code, issues, PRs]
    RAW -->|split by heading, function or class, issue thread| CH[Chunks with metadata: type, path, lines, URL]
    CH -->|bge-small embeddings| VDB[(Chroma vector store)]
    CH -->|tokens| BM[BM25 keyword index]

    Q[Question] --> ROUTE
    subgraph AGENT [LangGraph agent]
        ROUTE[route: docs, code, issues or all] --> RETRIEVE[retrieve: hybrid search with RRF]
        RETRIEVE --> GRADE[grade: do the results answer it?]
        GRADE -->|weak, retries left| REWRITE[rewrite the search query]
        REWRITE --> RETRIEVE
        GRADE -->|good, or out of retries| GENERATE[generate: answer with citations]
    end
    VDB --> RETRIEVE
    BM --> RETRIEVE
    GENERATE --> CLI[CLI]
    GENERATE --> MCP[MCP server]
```

1. **Collect** (`python -m qa_agent.collect`). Clones the repository and saves every docs page and Python file. Fetches the newest issues and PRs from the GitHub REST API, each with its first five human comments. Everything is saved as raw JSON, so later steps can be rerun without downloading again.
2. **Index** (`python -m qa_agent.index`). Splits everything into chunks:
   - Docs: one chunk per heading section.
   - Code: one chunk per function, method and class header, found with Python's `ast` module.
   - Issues and PRs: the title, body and comments of one thread, split if it's long.

   It then embeds each chunk with `BAAI/bge-small-en-v1.5` and stores it in Chroma.
3. **Answer** (`python -m qa_agent ask`). The agent routes, retrieves, grades, optionally rewrites, and finally generates a grounded answer. The LLM may use only the numbered sources, must cite each claim, and must say so when the sources don't contain the answer.

## Results

Retrieval hit rate @5 means: is the correct source among the top five results? It is measured on 45 hand-written questions (11 code, 11 docs, 23 issues and PRs), each with its correct source.

| Setup | Hit rate @5 | code | docs | issues/PRs |
|---|---|---|---|---|
| Vector only | 84% (38/45) | 45% (5/11) | 91% (10/11) | 100% (23/23) |
| Keyword (BM25) only | 71% (32/45) | 55% (6/11) | 73% (8/11) | 78% (18/23) |
| Hybrid (RRF) | 82% (37/45) | 45% (5/11) | 91% (10/11) | 96% (22/23) |

What the misses show:

- **Vector search misses exact names.** For "Where is `_guess_format` defined?", it also returns similar-sounding functions such as `_guess_input_format`.
- **Keyword search misses paraphrases.** "Has anyone asked for Docling to export to AsciiDoc?" shares few words with the issue it should find.
- **Hybrid did not beat vector search here, and the misses show why.** The repository's `tests/` folder holds almost half of all code chunks. Test functions repeat the names they test, so both search methods ranked them above the real implementation, and Reciprocal Rank Fusion rewards results that both methods agree on.

Run the evaluation yourself with `python eval/run_eval.py --misses`. Add `--agent` to score the agent as well (this makes LLM calls). Add `--limit 10` for a quick run on 10 questions spread over all source types. Questions whose LLM calls fail are reported and left out of the score.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). uv installs the CPU-only build of PyTorch, which is a much smaller download than the CUDA build.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env    # then add your keys
```

Keys in `.env`:

| Key | Needed for |
|---|---|
| `GITHUB_TOKEN` | Collecting issues and PRs. A token with no extra scopes is enough. |
| `GEMINI_API_KEY`, `GROQ_API_KEY` or `ANTHROPIC_API_KEY` | Answers. Only the one for the provider set in `config.yaml` is needed. |

Build the data and the index once:

```sh
python -m qa_agent.collect    # clone the repo, fetch issues and PRs (a few minutes)
python -m qa_agent.index      # chunk and embed everything (about 12 minutes on a laptop CPU)
```

Then use it:

```sh
python -m qa_agent ask "How do I limit PDF conversion time?"
python -m qa_agent ask "How do I limit PDF conversion time?" --simple   # one search, no agent
python -m qa_agent.index.search "hidden slides"                          # raw vector search
python eval/run_eval.py --misses
pytest
```

### Switching the LLM

All LLM calls go through `src/qa_agent/llm.py`. To switch provider, change one line in `config.yaml`:

```yaml
llm:
  provider: groq   # gemini, groq or claude
```

## Use it from Claude Code (MCP)

```sh
claude mcp add codebase-qa -- /path/to/codebase-qa-agent/.venv/bin/python -m qa_agent.mcp_server
```

For Claude Desktop, add the server to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "codebase-qa": {
      "command": "/path/to/codebase-qa-agent/.venv/bin/python",
      "args": ["-m", "qa_agent.mcp_server"]
    }
  }
}
```

| Tool | What it does | LLM calls |
|---|---|---|
| `ask(question)` | Full agent answer with citations | 3 to 7 |
| `search_docs(query)` | Search the docs only | none |
| `search_issues(query, state)` | Search issues and PRs, filtered by open, closed or all | none |
| `find_similar_issues(text)` | Paste a bug report or traceback, get similar past issues and fixes | none |
| `explain_module(path)` | Summarise what one code file does | 1 |

To try the tools without an AI client, open them in the MCP Inspector: `npx @modelcontextprotocol/inspector .venv/bin/python -m qa_agent.mcp_server`.

## Design decisions

- **Chunk along the structure of each source.** Docs are split at headings, and code at functions and methods. A class gets a header chunk that keeps its docstring and fields. Fixed-size windows would cut functions in half.
- **Put the location at the start of every chunk**, for example `docling/backend/msword_backend.py | MsWordDocumentBackend.parse`. A bare code snippet doesn't say what it belongs to. With the location, the embedding knows, and the answer can cite it.
- **Pin links to a commit.** Citations point to `/blob/<sha>/path#L120-L145`, so line numbers stay correct when the file changes later.
- **Merge searches by rank, not by score.** Vector similarity and BM25 scores use different units and can't be added together. Reciprocal Rank Fusion uses only each result's position in each list.
- **Cap the agent's retries.** After two rewrites the agent answers with what it found and says the answer may be incomplete. Without the cap, an unanswerable question would loop and keep spending LLM calls.
- **Make MCP errors readable.** Missing keys or an empty index come back to the calling AI as plain messages. `explain_module` reads only files from the indexed code, never arbitrary paths.
- **Keep one place for LLM calls.** All LLM calls go through `llm.py`, and API keys live in `.env` only.

## Limitations

- **The data is a snapshot.** Collect and index are rerun by hand, and there are no incremental updates.
- **Issues and PRs cover only the newest 200 of each by default** (`max_issues` and `max_prs` in `config.yaml`).
- **Only `docs/` is indexed.** The root `README.md` and `CONTRIBUTING.md` are not, so questions such as "How do I run the tests?" miss them.
- **Test files crowd the code results** (see Results).
- **The evaluation measures retrieval, not answer quality.** It checks that the right source was found, not that the generated answer is correct.
- **Free LLM tiers limit the number of requests.** The agent makes several LLM calls per question, so a full `--agent` evaluation can hit those limits.

## Project structure

```text
src/qa_agent/
  collect/      clone the repo, fetch issues and PRs (GitHub REST API)
  index/        chunking, embeddings, Chroma store, vector search
  retrieve/     LangChain retriever, BM25, hybrid (RRF)
  agent/        LangGraph agent: graph and prompts
  rag.py        retrieve-then-generate chain and citation formatting
  llm.py        the only module that calls an LLM (Gemini, Groq or Claude)
  mcp_server.py MCP tools
  cli.py        python -m qa_agent ask
eval/
  questions.jsonl  hand-written questions with known sources
  run_eval.py      hit-rate comparison
tests/          pytest suite (no network or API keys needed)
```

## Tech stack

Python, LangChain, LangGraph, Chroma, sentence-transformers (`bge-small-en-v1.5`), rank-bm25, the MCP Python SDK, the GitHub REST API, and Gemini, Groq or Claude as the LLM.
