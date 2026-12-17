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
| `thread` | Threads sharing the model being trained | Rarely: the Python search code takes turns, so it can be slower than `serial` |
| `process` | One spawned process per worker, sharing one set of weights | Training runs, on CPU or GPU: real parallelism for the Python search code |

Every backend runs model inference on the config's `device`, except that `process` on Windows
always uses the CPU (see [below](#how-weights-reach-process-workers)). The run logs the inference
device when the pool starts. On the same device, all three run the same searches for the same seed.
CPU and GPU arithmetic round differently, so results can differ slightly between devices.

## Device and workers

Two settings decide how a run uses the hardware:

- `device` is **where the model runs**, for both searching and learning.
- `workers` is **how many searches run at once**, and whether threads or processes run them. It
  has no effect on learning, which always happens in the main process.

Each batch alternates between two phases that never overlap:

1. **Search.** The workers run the batch's searches, all with the same fixed weights.
2. **Learn.** The workers sit idle while the main process trains the model on the solutions.

Because no search is running while the weights change, workers can safely share them.

The configs in `configs/bootstrap/` inherit any section they leave out from `base.yaml`. For
example, `sokoban_levin.yaml` sets `device` but not `workers`, so it runs the base file's 8
`process` workers. The run directory's `config.yaml` shows the values a run really used.

!!! note "Measured"
    **CPU, small network.** On real Sokoban levels with 80 searches per round and 8 workers,
    `process` took 12 seconds against 49 for `serial`.

    **GPU, 128-channel 8-block network** (RTX 3090). 32 Levin searches of real Sokoban levels
    with an untrained model:

    | Workers | Budget 1000 | Budget 4000 |
    |---|---|---|
    | 8 `process`, inference on the CPU | 29.3 s | 109.8 s |
    | `serial`, GPU | 4.5 s | 17.2 s |
    | 8 `thread`, GPU | 8.0 s | |
    | 4 `process`, GPU | 1.9 s | |
    | 8 `process`, GPU | 1.8 s | 6.6 s |

## Choosing a worker count

On the CPU, use up to one worker per core. On a GPU, add workers until `nvidia-smi` shows
utilization near 100%; past that they only queue for the GPU. In the measurements above, 4
workers were already enough. Each worker process also holds its own CUDA context, about 350 MB
of GPU memory here, so lower `workers.count` if memory is short.

## Why processes

Search is Python code, and threads take turns running Python under the GIL. Threads only help
when nearly all the time goes to code that releases it. Even with inference on a GPU, expanding
nodes and encoding states takes enough Python that threads get in each other's way. Processes
give real CPU parallelism, at the price that everything a worker needs must be sent to it.

## How weights reach process workers

Sending the model with every job would cost more than the search. Instead:

1. When the pool starts, each worker process builds its state **once**: the parsed problem
   instances it will be asked about, the search algorithm, and a model.
2. That model's weights are stored once and shared by every process:
    - **On a GPU**, workers receive handles to the GPU memory of the very model being trained.
    - **On the CPU**, they map a copy of the model whose tensors live in **shared memory**.
3. After each learning step the workers see the new weights at once, with no messages. On a GPU
   the main process only waits for the update to finish; on the CPU it copies the new weights
   into the shared copy.
4. A job is then just a problem index, a budget, and a time allowance.

With `serial` and `thread` the workers hold the very model being trained, so there is nothing
to synchronise.

With GPU workers, Torch may print `Producer process has been terminated before all shared CUDA
tensors released` as the program exits. It is harmless here: the workers have already stopped.

Windows cannot share GPU memory between processes, so there `process` workers always use the CPU
copy; use `serial` for GPU inference.

Workers are started with the `spawn` method. Forking a process that already runs Torch or other
threads can deadlock, so fork is never used.

## Stopping

`StopFlag` is one flag the main process sets and every worker polls between expansions,
whichever backend is in use. Under `on_interrupt()`, the first Ctrl-C sets the flag, so
searches return as cancelled and the run winds down normally; a second Ctrl-C aborts. Worker
processes ignore Ctrl-C themselves and only ever stop through the flag.

## Logging

Workers log like any other code. Worker processes send their records to the main process, which
is the only one that writes, so lines never mix. Each line shows its source, such as `[main]` or
`[search-3]`. Lines from different processes can appear slightly out of order; the timestamp is
from when the message was logged.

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
