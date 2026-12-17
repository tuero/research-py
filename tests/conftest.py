import logging

import pytest


@pytest.fixture(autouse=True)
def _restore_logging():
    """The apps install log handlers that write into their run directory; drop them afterwards."""
    loggers = (logging.root, logging.getLogger("research"))
    before, levels = set(logging.root.handlers), [logger.level for logger in loggers]
    yield
    for logger, level in zip(loggers, levels, strict=True):
        logger.setLevel(level)
    for handler in set(logging.root.handlers) - before:
        logging.root.removeHandler(handler)
        handler.close()
