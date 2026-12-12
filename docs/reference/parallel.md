# Parallel search

The searches of one bootstrap batch are independent, so they run concurrently.
`workers` in the config chooses how:

```yaml
workers:
  count: 8
  backend: process
```

| Backend | How | Use when |
|---|---|---|
| `serial` | One after another in the main thread | Debugging; the reference behaviour |
| `thread` | Threads sharing the model being trained | Inference on a GPU, where the model call dominates |
| `process` | One spawned process per worker, CPU inference | CPU runs: real parallelism for the Python search code |

All three produce identical results for the same seed.

!!! note "Measured"
    On real Sokoban levels with 80 searches per round and 8 workers, `process` took 12 seconds
    against 49 for `serial`. The `thread` backend with a CUDA device follows the same code path
    but has not been run, since the project pins CPU-only Torch.

## Why processes

Search is Python code, and threads take turns running Python under the GIL. Threads only help
when the time goes to code that releases it, such as Torch inference on a GPU. Processes give
real CPU parallelism, at the price that everything a worker needs must be sent to it.

## How weights reach process workers

Sending the model with every job would cost more than the search. Instead:

1. When the pool starts, each worker process builds its state **once**: the parsed problem
   instances it will be asked about, the search algorithm, and a model.
2. That model is a CPU copy whose tensors live in **shared memory**. Every worker process and
   the main process map the same memory.
3. After each learning step the main process copies the new weights into the shared copy. All
   workers see them at once, with no messages.
4. A job is then just a problem index, a budget, and a time allowance.

With `serial` and `thread` the workers hold the very model being trained, so there is nothing
to synchronise.

Workers are started with the `spawn` method. Forking a process that already runs Torch or other
threads can deadlock, so fork is never used.

## Stopping

`StopFlag` is one flag the main process sets and every worker polls between expansions,
whichever backend is in use. Under `on_interrupt()`, the first Ctrl-C sets the flag, so
searches return as cancelled and the run winds down normally; a second Ctrl-C aborts. Worker
processes ignore Ctrl-C themselves and only ever stop through the flag.

## Using the pool directly

`WorkerPool` is general: it is not tied to search or to the bootstrap loop.

```python
from research.parallel import WorkerPool

with WorkerPool(make_worker, (instances, model), workers=8, backend="process") as pool:
    results = pool.map(jobs)  # same order as jobs
```

`make_worker(*args)` is called once per worker and returns the callable that handles one job.
For the `process` backend, `make_worker`, its arguments, the jobs, and the results must be
picklable, and `make_worker` must be importable (a module-level function or class, not a
lambda). `map` lets every job finish and then re-raises the first exception, if any.

`examples/parallel_search.py` is a complete script that searches a set of Sokoban levels this
way.
