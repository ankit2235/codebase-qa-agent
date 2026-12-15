"""Split collected docs, code and issues/PRs into chunks small enough to embed."""

import ast
import re
from pathlib import PurePosixPath

HEADING = re.compile(r"^(#{1,6})\s+(.*)")
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def split_lines(lines: list[str], first_line: int, max_chars: int) -> list[tuple[str, int, int]]:
    """Group lines into pieces of at most max_chars. Returns (text, start line, end line) per piece.

    A single line longer than max_chars becomes its own piece rather than being cut mid-line.
    """
    pieces = []
    current, size, start = [], 0, first_line
    for line in lines:
        if current and size + len(line) + 1 > max_chars:
            pieces.append(("\n".join(current), start, start + len(current) - 1))
            start += len(current)
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current:
        pieces.append(("\n".join(current), start, start + len(current) - 1))
    return pieces


def _file_chunks(source_type: str, file: dict, name: str, lines: list[str], first_line: int,
                 max_chars: int) -> list[dict]:
    # ?plain=1 makes GitHub show Markdown as source, so the line anchor works.
    url = file["url"] + ("?plain=1" if source_type == "doc" else "")
    chunks = []
    for text, start, end in split_lines(lines, first_line, max_chars):
        if not text.strip():
            continue
        chunks.append({
            "id": f"{source_type}:{file['path']}:{start}",
            # The location gives the embedding context that a bare snippet lacks.
            "text": f"{file['path']} | {name}\n{text}",
            "metadata": {
                "source_type": source_type,
                "path": file["path"],
                "name": name,
                "start_line": start,
                "end_line": end,
                "url": f"{url}#L{start}-L{end}",
            },
        })
    return chunks


def _markdown_sections(text: str) -> list[tuple[str, list[str], int]]:
    sections = []
    headings = []  # (level, title) of the current heading and its parents
    lines, first = [], 1
    in_code_block = False

    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith(("```", "~~~")):
            in_code_block = not in_code_block
        # A "# comment" inside a code block is not a heading.
        match = None if in_code_block else HEADING.match(line)
        if match:
            if lines:
                sections.append((" > ".join(t for _, t in headings), lines, first))
            lines, first = [], number
            level = len(match[1])
            headings = [h for h in headings if h[0] < level] + [(level, match[2].strip())]
        lines.append(line)

    if lines:
        sections.append((" > ".join(t for _, t in headings), lines, first))
    return sections


def chunk_docs(files: list[dict], max_chars: int) -> list[dict]:
    """One chunk per Markdown section, split further if a section is too long."""
    chunks = []
    for file in files:
        for title, lines, first in _markdown_sections(file["text"]):
            chunks += _file_chunks("doc", file, title or file["path"], lines, first, max_chars)
    return chunks


def _start_line(node: ast.AST) -> int:
    # Decorators sit above the def line but belong to the function.
    return min([node.lineno] + [d.lineno for d in node.decorator_list])


def _code_units(text: str) -> list[tuple[str, int, int]]:
    units = []
    for node in ast.parse(text).body:
        if isinstance(node, FUNCTIONS):
            units.append((node.name, _start_line(node), node.end_lineno))
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, FUNCTIONS)]
            # The class header keeps the docstring and fields; each method gets its own chunk.
            header_end = _start_line(methods[0]) - 1 if methods else node.end_lineno
            units.append((node.name, _start_line(node), header_end))
            units += [(f"{node.name}.{m.name}", _start_line(m), m.end_lineno) for m in methods]
    return units


def chunk_code(files: list[dict], max_chars: int) -> list[dict]:
    """One chunk per top-level function, class header and method, split further if too long."""
    chunks = []
    for file in files:
        lines = file["text"].splitlines()
        try:
            units = _code_units(file["text"])
        except SyntaxError:
            units = []
        if not units:
            units = [(PurePosixPath(file["path"]).name, 1, len(lines))]

        for name, start, end in units:
            chunks += _file_chunks("code", file, name, lines[start - 1:end], start, max_chars)
    return chunks


def chunk_issues(records: list[dict], source_type: str, max_chars: int) -> list[dict]:
    """One chunk per issue or PR (title, body and comments), split if the thread is too long."""
    label = "PR" if source_type == "pr" else "Issue"
    chunks = []
    for record in records:
        # The author shares a line with the comment text so a split never separates them.
        parts = [record["body"]] + [f"Comment by {c['author']}: {c['body']}" for c in record["comments"]]
        body = "\n\n".join(p for p in parts if p.strip())
        pieces = [text for text, _, _ in split_lines(body.splitlines(), 1, max_chars) if text.strip()]

        metadata = {
            "source_type": source_type,
            "number": record["number"],
            "title": record["title"],
            "state": record["state"],
            "labels": ", ".join(record["labels"]),
            "url": record["url"],
        }
        if "merged" in record:
            metadata["merged"] = record["merged"]

        # Every piece repeats the title, so a split thread still says what it is about.
        for i, piece in enumerate(pieces or [""]):
            chunks.append({
                "id": f"{source_type}:{record['number']}:{i}",
                "text": f"{label} #{record['number']}: {record['title']}\n{piece}".strip(),
                "metadata": metadata,
            })
    return chunks
