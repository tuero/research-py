"""Worker factories for the pool tests. They live in an importable module because the process
backend pickles the factory by name and re-imports it in each spawned worker."""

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
