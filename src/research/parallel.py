"""Run many independent jobs at once, on threads or processes, behind one small interface.

A `WorkerPool` owns `workers` copies of a *worker*: any callable that handles one job. The pool
builds the worker itself from `make_worker(*args)`, which is what makes the process backend
practical: expensive state (parsed problem instances, a model) is built once per process when
the pool starts, and each job is then just a few small picklable values.

    pool = WorkerPool(make_worker, (instances, model), workers=8, backend="process")
    results = pool.map(jobs)      # same order as `jobs`

Backends
    serial    run jobs in the calling thread; the reference behaviour and easiest to debug
    thread    one shared worker called from several threads. Pure-Python work still takes turns
              under the GIL, so this pays off only when jobs spend nearly all their time in code
              that releases it, or on a free-threaded Python build
    process   one worker per spawned process: real CPU parallelism. `make_worker`, `args`, jobs,
              and results must be picklable; Torch tensors in shared memory or on a GPU are
              passed by handle, not copied

Workers log as usual. Records made in worker processes are written by the main process (see
`research.logs`), and each line shows which worker it came from.

`StopFlag` is the cooperative-cancellation companion: one flag that the main process sets and
every worker can poll, whichever backend is in use.
"""

import logging
import multiprocessing
import signal
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import contextmanager
from typing import Any

from research.logs import ChildLogging, LogRelay

log = logging.getLogger(__name__)

BACKENDS = ("serial", "thread", "process")

# Spawned children start from a clean interpreter. Forking a process that already runs Torch or
# other threads can deadlock, so fork is never used
_SPAWN = multiprocessing.get_context("spawn")


class StopFlag:
    """A stop request visible to the main process and to every worker thread or process."""

    def __init__(self) -> None:
        self._event = _SPAWN.Event()

    def set(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    @contextmanager
    def on_interrupt(self) -> Generator[None]:
        """While active, the first Ctrl-C requests a graceful stop; a second one aborts."""

        def handler(signum: int, frame: Any) -> None:
            if self.is_set():
                raise KeyboardInterrupt
            log.warning("Interrupt received: finishing the current step (Ctrl-C again to abort)")
            self.set()

        previous = signal.signal(signal.SIGINT, handler)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, previous)


# The worker owned by the current process. Each spawned worker process has its own copy of this
# module, so a plain global is process-local state
_process_worker: Callable[[Any], Any] | None = None


def _start_process_worker(
    make_worker: Callable[..., Callable], args: tuple, child_logging: ChildLogging, name: str
) -> None:
    global _process_worker
    # Ctrl-C reaches every process in the terminal's group. Workers ignore it and keep running
    # until the main process tells them to stop through a StopFlag
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Multiprocessing numbers the processes it starts ("SpawnProcess-3"); keep the number
    number = multiprocessing.current_process().name.rpartition("-")[2]
    child_logging.install(f"{name}-{number}")
    _process_worker = make_worker(*args)


def _run_process_job(job: Any) -> Any:
    assert _process_worker is not None, "worker process was not initialised"
    return _process_worker(job)


class WorkerPool[J, R]:
    def __init__(
        self,
        make_worker: Callable[..., Callable[[J], R]],
        args: tuple = (),
        *,
        workers: int = 1,
        backend: str = "serial",
        name: str = "worker",  # Labels the workers' log lines
    ):
        if workers < 1:
            raise ValueError("a worker pool needs at least one worker")
        if backend not in BACKENDS:
            raise ValueError(f"unknown pool backend {backend!r}; choose from {BACKENDS}")
        self.workers, self.backend = workers, backend
        self._executor: Executor | None = None
        self._relay: LogRelay | None = None
        if backend == "process":
            self._relay = LogRelay()
            # Each child process builds its own worker from the pickled arguments
            self._executor = ProcessPoolExecutor(
                workers,
                mp_context=_SPAWN,
                initializer=_start_process_worker,
                initargs=(make_worker, args, self._relay.child, name),
            )
            self._run: Callable[[J], R] = _run_process_job
        else:
            # Serial and thread backends share a single worker living in this process
            self._run = make_worker(*args)
            if backend == "thread":
                self._executor = ThreadPoolExecutor(workers, thread_name_prefix=name)

    def map(self, jobs: Sequence[J]) -> list[R]:
        """Run every job and return the results in job order.

        All jobs are allowed to finish even if one fails, so callers never see a partial batch;
        the first failure is then re-raised.
        """
        if self._executor is None:
            return [self._run(job) for job in jobs]
        futures = [self._executor.submit(self._run, job) for job in jobs]
        wait(futures)
        return [future.result() for future in futures]

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        if self._relay is not None:
            self._relay.close()  # After the workers have exited, so their last lines are kept
            self._relay = None

    def __enter__(self) -> "WorkerPool[J, R]":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
