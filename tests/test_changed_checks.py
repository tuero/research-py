"""Which uncommitted changes make the Claude Code hook run the tests and the docs build."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "changed_checks.py"
CODE = 'def f():\n    """Doc."""\n    return 1\n'


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for path, content in {
        "src/a.py": CODE,
        "docs/index.md": "# Home\n",
        "configs/a.yaml": "x: 1\n",
        "README.md": "# Readme\n",
        "uv.lock": "version = 1\n",
    }.items():
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(content)
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    unhooked = ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    for args in (["init", "-q"], ["add", "."], [*identity, *unhooked, "commit", "-qm", "start"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    return tmp_path


def prints(repo: Path) -> tuple[str, str]:
    command = [sys.executable, str(SCRIPT)]
    result = subprocess.run(command, cwd=repo, capture_output=True, text=True, check=True)
    tests, docs = result.stdout.split()
    return tests, docs


@pytest.mark.parametrize(
    ("path", "content", "tests", "docs"),
    [
        ("src/a.py", "# A comment\n" + CODE.replace("1", "1  # one"), False, False),
        ("src/a.py", CODE.replace("return 1", "return 2"), True, False),
        ("src/a.py", CODE.replace("Doc.", "Changed."), True, False),
        ("src/a.py", "def f(:\n", True, False),
        ("src/new.py", "", True, False),
        ("src/a.py", None, True, False),
        ("configs/a.yaml", "x: 2\n", True, False),
        ("docs/index.md", "# Changed\n", False, True),
        ("README.md", "# Changed\n", False, False),
        ("uv.lock", "version = 2\n", True, True),
    ],
)
def test_change_needs(repo: Path, path: str, content: str | None, tests: bool, docs: bool):
    if content is None:
        (repo / path).unlink()
    else:
        (repo / path).write_text(content)
    tests_print, docs_print = prints(repo)
    assert (tests_print != "-", docs_print != "-") == (tests, docs)


def test_comment_on_top_of_a_code_change_keeps_the_fingerprint(repo: Path):
    file = repo / "src/a.py"
    file.write_text(CODE.replace("return 1", "return 2"))
    before = prints(repo)
    file.write_text(file.read_text() + "# A comment\n")
    assert prints(repo) == before
    file.write_text(CODE.replace("return 1", "return 3"))
    assert prints(repo) != before
