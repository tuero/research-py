"""Logging for runs made of several processes: every line is written by the main process.

Any code, in any process, logs the usual way (`log = logging.getLogger(__name__)`). What differs
is where records go:

    main process    to the console and the run's log file, as set up by `setup_logging`
    child process   onto a queue; a `LogRelay` thread in the main process takes them off and
                    logs them there

With a single writer, lines from different processes never mix. `WorkerPool` does this for its
worker processes. For a process started by hand, pass it `relay.child` and install it first:

    def learner(child_logging, ...):      # Runs in the child
        child_logging.install("learner")
        log.info("loss %.4f", loss)       # Written by the main process as [learner]

    with LogRelay() as relay:
        process = multiprocessing.get_context("spawn").Process(
            target=learner, args=(relay.child, ...)
        )
        process.start()
        ...
        process.join()                    # Before the relay closes, so no line is lost

Order between processes is approximate: a record may be written slightly after a later one from
another process. Timestamps are taken where the record was made.
"""

import logging
import multiprocessing
import sys
from dataclasses import dataclass
from logging.handlers import QueueHandler
from pathlib import Path
from threading import Thread
from typing import Any

_PACKAGE = "research"  # Debug output is enabled for this package only, not for its dependencies
_CLOSE_TIMEOUT_SECONDS = 5.0


class _Formatter(logging.Formatter):
    """Adds `source`: the name of the process, or of the thread, that a record came from."""

    def format(self, record: logging.LogRecord) -> str:
        source = record.processName
        if source == "MainProcess":
            source = "main" if record.threadName == "MainThread" else record.threadName
        record.source = source
        return super().format(record)


def _level(name: str) -> int:
    levels = logging.getLevelNamesMapping()
    if str(name).upper() not in levels:
        raise ValueError(f"unknown log level {name!r}; use debug, info, warning, or error")
    return levels[str(name).upper()]


def setup_logging(
    log_file: Path | None = None, *, console: str = "info", file: str = "info"
) -> None:
    """Log to the console and, when given, to a file inside the run directory.

    `console` and `file` are the least severe level each one shows. An app passes them from its
    config's `logging` section.
    """
    stream = logging.StreamHandler(sys.stderr)
    stream.setLevel(_level(console))
    handlers: list[logging.Handler] = [stream]
    file_level = _level(file)
    if log_file is not None:
        handlers.append(logging.FileHandler(log_file))
        handlers[-1].setLevel(file_level)
    formatter = _Formatter(
        "%(asctime)s.%(msecs)03d %(levelname)-7s [%(source)s] %(message)s", datefmt="%H:%M:%S"
    )
    for handler in handlers:
        handler.setFormatter(formatter)
    # `force` replaces handlers left by an earlier run in the same process
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
    # Records that no handler would show are dropped where they are made, at almost no cost
    logging.getLogger(_PACKAGE).setLevel(min(handler.level for handler in handlers))


@dataclass(frozen=True, slots=True)
class ChildLogging:
    """What a child process needs to log through its parent. Pass it as a process argument."""

    queue: Any
    root_level: int
    package_level: int

    def install(self, name: str | None = None) -> None:
        """Call first thing in the child. `name` becomes the source shown on its lines."""
        if name is not None:
            multiprocessing.current_process().name = name
        # The main process adds the time, level, and source, so only the message is formatted here
        logging.basicConfig(
            level=self.root_level,
            format="%(message)s",
            handlers=[QueueHandler(self.queue)],
            force=True,
        )
        logging.getLogger(_PACKAGE).setLevel(self.package_level)


class LogRelay:
    """Receives records from child processes and logs them in this one.

    Create it after `setup_logging`, whose levels the children take over, and close it after the
    children have exited.
    """

    def __init__(self) -> None:
        self._queue = multiprocessing.get_context("spawn").Queue()
        self.child = ChildLogging(
            self._queue, logging.root.level, logging.getLogger(_PACKAGE).level
        )
        self._thread = Thread(target=self._receive, name="log-relay", daemon=True)
        self._thread.start()

    def _receive(self) -> None:
        while (record := self._queue.get()) is not None:
            logging.getLogger(record.name).handle(record)

    def close(self) -> None:
        """Write everything received so far, then stop."""
        self._queue.put(None)
        # A child killed while sending can leave the queue locked for good. Losing its last lines
        # is better than never finishing, so neither this wait nor the one at exit is unbounded
        self._thread.join(_CLOSE_TIMEOUT_SECONDS)
        self._queue.cancel_join_thread()
        self._queue.close()

    def __enter__(self) -> "LogRelay":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
