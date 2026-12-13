"""Pytest plugin behind the progress bar in `tools/check.sh`.

When `PYTEST_PROGRESS_FILE` is set, it rewrites that file with `done total failed` after
collection and after every test, so another process can draw progress while pytest runs.
Loaded only by the check script (`-p pytest_progress`); plain `pytest` runs are unaffected.
"""

import os
from pathlib import Path

import pytest


class Progress:
    def __init__(self, path: Path):
        self.path = path
        self.total = self.done = 0
        self.failed: set[str] = set()  # Node ids; a test can fail in setup, call, and teardown

    def write(self) -> None:
        # Write then rename, so a reader never sees a half-written line
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(f"{self.done} {self.total} {len(self.failed)}\n")
        temporary.replace(self.path)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.total = len(session.items)  # After deselection, so it matches what will run
        self.write()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.failed:
            self.failed.add(report.nodeid)

    def pytest_runtest_logfinish(self, nodeid: str, location: tuple) -> None:
        self.done += 1
        self.write()


def pytest_configure(config: pytest.Config) -> None:
    path = os.environ.get("PYTEST_PROGRESS_FILE")
    if path:
        config.pluginmanager.register(Progress(Path(path)), "check-progress")
