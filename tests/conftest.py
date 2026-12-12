import logging

import pytest


@pytest.fixture(autouse=True)
def _restore_logging():
    """The apps install log handlers that write into their run directory; drop them afterwards."""
    before = set(logging.root.handlers)
    yield
    for handler in set(logging.root.handlers) - before:
        logging.root.removeHandler(handler)
        handler.close()
