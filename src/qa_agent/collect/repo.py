import subprocess
from pathlib import Path


def clone_repo(repo: str, dest: Path) -> str:
    """Shallow-clone a GitHub repo into dest, or reuse an existing clone. Returns the commit SHA."""
    if not dest.exists():
        url = f"https://github.com/{repo}.git"
        subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)

    result = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def read_files(repo_dir: Path, pattern: str, url_base: str) -> list[dict]:
    """Read every file matching a glob pattern, with its repo path and GitHub URL."""
    files = []
    for path in sorted(repo_dir.glob(pattern)):
        relative = path.relative_to(repo_dir).as_posix()
        files.append({
            "path": relative,
            "url": f"{url_base}/{relative}",
            "text": path.read_text(encoding="utf-8"),
        })
    return files
