import logging
import multiprocessing
import re

import pytest
from workers import die_holding_the_log_queue, log_as_learner, make_logger

from research import logs
from research.logs import LogRelay, setup_logging
from research.parallel import BACKENDS, WorkerPool

SPAWN = multiprocessing.get_context("spawn")


def test_console_and_file_each_show_their_own_level(tmp_path, capsys):
    setup_logging(tmp_path / "run.log", console="debug", file="info")
    logging.getLogger("research.x").debug("fine detail")
    logging.getLogger("research.x").info("progress")
    logging.getLogger("other_library").debug("noise")

    console, file = capsys.readouterr().err, (tmp_path / "run.log").read_text()
    assert "fine detail" in console and "progress" in console
    assert "fine detail" not in file and "progress" in file
    assert "noise" not in console
    assert "[main]" in console


def test_an_unknown_level_is_rejected():
    with pytest.raises(ValueError, match="unknown log level 'loud'"):
        setup_logging(console="loud")


@pytest.mark.parametrize("backend", BACKENDS)
def test_lines_from_pool_workers_are_complete_and_labelled(tmp_path, backend):
    setup_logging(tmp_path / "run.log", console="error", file="debug")
    with WorkerPool(make_logger, workers=3, backend=backend, name="search") as pool:
        pool.map(range(50))

    source = "main" if backend == "serial" else r"search[-_]\d+"
    line = re.compile(rf"[\d:.]+ (DEBUG|INFO) +\[{source}\] (debug|info) (\d+) x{{5000}}")
    matches = [line.fullmatch(text) for text in (tmp_path / "run.log").read_text().splitlines()]
    assert all(matches)
    assert sorted((m[2], int(m[3])) for m in matches if m) == [
        (level, job) for level in ("debug", "info") for job in range(50)
    ]


def test_child_processes_follow_the_main_process_levels(tmp_path):
    setup_logging(tmp_path / "run.log", console="error", file="info")
    with WorkerPool(make_logger, workers=1, backend="process") as pool:
        pool.map([0])
    text = (tmp_path / "run.log").read_text()
    assert "info 0" in text and "debug 0" not in text


def test_a_process_started_by_hand_logs_through_the_relay(tmp_path):
    setup_logging(tmp_path / "run.log", console="error")
    with LogRelay() as relay:
        process = SPAWN.Process(target=log_as_learner, args=(relay.child,))
        process.start()
        process.join()
    assert "[learner] loss 0.50" in (tmp_path / "run.log").read_text()


def test_closing_returns_even_if_a_child_died_holding_the_queue(monkeypatch):
    monkeypatch.setattr(logs, "_CLOSE_TIMEOUT_SECONDS", 0.2)
    relay = LogRelay()
    process = SPAWN.Process(target=die_holding_the_log_queue, args=(relay.child,))
    process.start()
    process.join()
    relay.close()  # Would wait forever without the timeout
