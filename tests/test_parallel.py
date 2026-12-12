import os

import pytest
import torch
from workers import make_pid_reporter, make_scaler, make_weight_reader

from research.parallel import BACKENDS, StopFlag, WorkerPool


@pytest.mark.parametrize("backend", BACKENDS)
def test_map_preserves_job_order_on_every_backend(backend):
    with WorkerPool(make_scaler, (3,), workers=2, backend=backend) as pool:
        assert pool.map(range(20)) == [3 * job for job in range(20)]
        assert pool.map([]) == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_failing_job_is_raised_after_the_batch(backend):
    with WorkerPool(make_scaler, (1,), workers=2, backend=backend) as pool:
        with pytest.raises(ValueError, match="negative job"):
            pool.map([1, -1, 2])
        assert pool.map([4]) == [4]  # The pool is still usable afterwards


def test_process_backend_runs_jobs_in_other_processes():
    with WorkerPool(make_pid_reporter, workers=2, backend="process") as pool:
        pids = set(pool.map(range(8)))
    assert os.getpid() not in pids and 1 <= len(pids) <= 2


def test_process_workers_see_in_place_updates_to_a_shared_memory_model():
    model = torch.nn.Linear(2, 2)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    model.share_memory()
    with WorkerPool(make_weight_reader, (model,), workers=2, backend="process") as pool:
        assert pool.map([0, 1]) == [0.0, 0.0]
        with torch.no_grad():
            model.weight.fill_(1.0)  # No message is sent; the workers read the same memory
        assert pool.map([0, 1]) == [4.0, 4.0]


def test_invalid_pool_settings_are_rejected():
    with pytest.raises(ValueError):
        WorkerPool(make_scaler, (1,), workers=0)
    with pytest.raises(ValueError):
        WorkerPool(make_scaler, (1,), backend="fibers")


def test_stop_flag_is_set_by_the_first_interrupt_and_aborts_on_the_second():
    import signal

    stop = StopFlag()
    with stop.on_interrupt():
        assert not stop.is_set()
        signal.raise_signal(signal.SIGINT)
        assert stop.is_set()
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)
