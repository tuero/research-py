"""Worker factories for the pool tests. They live in an importable module because the process
backend pickles the factory by name and re-imports it in each spawned worker."""

import logging
import os


def make_scaler(factor: int):
    def scale(job: int) -> int:
        if job < 0:
            raise ValueError("negative job")
        return job * factor

    return scale


def make_pid_reporter():
    return lambda job: os.getpid()


def make_weight_reader(model):
    """Reports the current sum of a (shared-memory) model's weights."""
    return lambda job: float(sum(p.sum() for p in model.parameters()))


def make_logger():
    """Logs a long line per job at two levels, under a name inside the `research` package."""
    log = logging.getLogger("research.test_worker")

    def run(job: int) -> None:
        log.debug("debug %d %s", job, "x" * 5000)
        log.info("info %d %s", job, "x" * 5000)

    return run


def log_as_learner(child_logging) -> None:
    child_logging.install("learner")
    logging.getLogger("research.learner").info("loss %.2f", 0.5)


def die_holding_the_log_queue(child_logging) -> None:
    """Exit as a killed process would: without releasing the queue's lock."""
    child_logging.queue._wlock.acquire()
    os._exit(1)
