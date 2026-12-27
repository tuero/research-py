"""Fingerprint the uncommitted changes that need the tests, and those that need the docs build.

Prints two words, `<tests> <docs>`: each is a hash of the relevant changes since HEAD, or `-` if
there are none. Python files are compared by their syntax tree, so comments and formatting do not
count; docstrings do, since code can read them. Used by `.claude/hooks/final-checks.sh`.
"""

import ast
import hashlib
import subprocess
from pathlib import Path

DEPENDENCIES = {"pyproject.toml", "uv.lock"}


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def needs_docs(path: str) -> bool:
    return path.startswith("docs/") or path == "zensical.toml" or path in DEPENDENCIES


def needs_tests(path: str) -> bool:
    """Everything except files known not to affect the tests, so an unknown file is tested."""
    if path in DEPENDENCIES:
        return True
    ignored = path.startswith((".claude/", ".github/")) or path.endswith(".md")
    ignored = ignored or path in {".gitignore", ".pre-commit-config.yaml"}
    return not (ignored or needs_docs(path))


def normalize(path: str, content: bytes) -> bytes:
    if path.endswith(".py"):
        try:
            return ast.dump(ast.parse(content)).encode()
        except (SyntaxError, ValueError):
            pass  # Not parseable: compare the text itself
    return content


def changes() -> dict[str, bytes]:
    """Each file that really differs from HEAD, with its normalized content."""
    head = set(git("ls-tree", "-r", "-z", "--name-only", "HEAD").decode().split("\0"))
    listed = git("diff", "HEAD", "--no-renames", "--name-only", "-z")
    listed += git("ls-files", "--others", "--exclude-standard", "-z")
    changed = {}
    for path in sorted(set(listed.decode().split("\0")) - {""}):
        file = Path(path)
        new = normalize(path, file.read_bytes()) if file.is_file() else None
        old = normalize(path, git("show", f"HEAD:{path}")) if path in head else None
        if new != old:
            changed[path] = b"deleted" if new is None else b"content " + new
    return changed


def fingerprint(changed: dict[str, bytes]) -> str:
    if not changed:
        return "-"
    digest = hashlib.sha1(git("rev-parse", "HEAD"))
    for path, content in changed.items():
        digest.update(f"{path}\0{len(content)}\0".encode() + content)
    return digest.hexdigest()


if __name__ == "__main__":
    changed = changes()
    print(
        fingerprint({path: c for path, c in changed.items() if needs_tests(path)}),
        fingerprint({path: c for path, c in changed.items() if needs_docs(path)}),
    )
