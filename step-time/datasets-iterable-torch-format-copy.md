# datasets: torch formatting after `shuffle()` on an `IterableDataset` converts every example through Python

[← step-time](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Training step time (memsage perf) |
| Application | datasets at `a6d8f587` (4.1.1.dev0, the fix's first parent; 4.1.0 has the same `iterable_dataset.py`), pyarrow 21.0.0, torch 2.9.1+cu128 |
| Upstream report | [huggingface/datasets#6637](https://github.com/huggingface/datasets/issues/6637) (datasets 2.16.1); fixed by [huggingface/datasets#7771](https://github.com/huggingface/datasets/pull/7771) (merged 2025-09-17 as `bd6b888f`, first released in 4.1.1) |
| Fix / control | The same tree with `bd6b888f`'s diff applied (one file) |
| MemSage status | Reported |

### Summary

On a `datasets.IterableDataset`, `.shuffle()` (or `interleave_datasets`) followed by
`.with_format("torch")` loses the Arrow path: the shuffle buffer has no Arrow iterator, so every
example is decoded to Python objects, buffered, and converted back to a tensor one by one, instead of
the zero-copy conversion on Arrow data. With a `DataLoader` without workers this runs on the training
thread. Here the median step was 961.4 ms against 624.8 ms with the fix (1.54x), with 370.2 ms of each
step spent fetching the batch (31.7 ms with the fix). The slowdown shows in step time when the loop
syncs each step, as per-step `loss.item()` logging does. The issue measured about 2000 it/s with torch
formatting alone and under 2 it/s after `shuffle()`.

### Root cause

`IterableDataset.__iter__` formats through Arrow only when its examples iterable has `iter_arrow`.
`to_iterable_dataset()` gives an Arrow-capable iterable, but `.shuffle()` wraps it in
`BufferShuffledExamplesIterable`, which at the parent has no `iter_arrow`:

```python
# TODO(QL): implement iter_arrow
```

Neither has `CyclingMultiSourcesExamplesIterable`, used by `interleave_datasets`. Each `Array3D` example
is then decoded to Python objects, held in the shuffle buffer and converted back by the torch
formatter, work proportional to the number of elements. The fix adds `_iter_arrow` to both iterables
and wraps an Arrow-capable source in `RebatchedArrowExamplesIterable(batch_size=1)`, so the buffer holds
one-row Arrow tables.

### Reproduction

- 768 rows in an in-memory Arrow dataset: `image` as `Array3D` (3, 448, 448) float32 (the issue's
  feature type), `label`, `index`. `to_iterable_dataset(num_shards=8)`, then
  `.shuffle(seed=0, buffer_size=64).with_format("torch")`, the issue's chain.
- `DataLoader(batch_size=16)`, `num_workers` 0. A random-init CNN (stride-2 stem to 128 channels, 20
  3x3 convolutions with BatchNorm), SGD, cross-entropy, eager, one GPU. `loss.item()` every step.
  `OMP_NUM_THREADS=1`. 40 steps per launch, one launch per arm.
- Bug: `a6d8f587`. Control: plus the fix.
- Deviations: images 448 x 448 instead of 224 x 224 (on datasets 4.1 the slow path is much cheaper
  than in 2.16: 217 against 12 ms per batch of 32 at 224, 912 against 26 ms at 448); only `shuffle()`
  is run, not `interleave_datasets`.
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02, 24 CPUs, CPython 3.12.7.

### Measured impact

Without MemSage, 2026-11-29:

| Launch | Median step | DataLoader fetch per step (share) | One example alone (probe) |
|---|---:|---:|---:|
| bug | 961.4 ms | 370.2 ms (39%) | 10.70 ms |
| fixed | 624.8 ms | 31.7 ms (5%) | 0.52 ms |

The probe's median covers the first 64 examples, including the shuffle buffer's fill. The bug arm's
process also peaked at 14.4 GiB resident, as its shuffle buffer holds Python objects.

### Limitations

- One launch per arm, one GPU, one host.
- Without a per-step sync, the bug's fetch overlaps the previous step's GPU work and the step is no
  longer than the fixed arm's (pilot).
- The issue's datasets 2.16.1 was not run.

## Part 2: MemSage report

### Verdict

**Reported.** On the one bug launch, `memsage perf` gives a `dataloader` step-time verdict: each step
waits 37% of its time for the DataLoader, which has no workers, with the step thread busy on the CPU
while it waits. These are memsage perf (step time) findings, not memory findings. Its advice, worker
processes, is not the upstream fix, which is in datasets. The fixed arm was not run under MemSage.

### How it was run

`memsage perf -q` on the workload, one bug launch (173 s), 2026-11-29; perf stopped it at its default
limit (100 eligible steps spanning at least 60 s). Report read with `memsage report --json`.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `3595f207` (a deep wheel with MemScope analysis) |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | datasets `a6d8f587`; pyarrow 21.0.0; numpy 2.3.3 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

Judged: 100 steps over 95.1 s. D (DataLoader wait) 37.1%, S (sync) 61.8%, A (CUDA memory calls) 0%,
other 1.1%. Pace: finding, 14 of 14 steps, median no queued GPU work 40%; of those samples the step
thread was in the DataLoader 98% of the time. The workload's own median step under MemSage was
952.7 ms (961.4 ms without). The report's line:

```text
1. Each step waits 37% of its time for DataLoader 0 (no workers); GPU busy 58% (mean of 95 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 37% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
```

S is the GPU step itself: the longest sync site is the workload's per-step `loss.item()`.

### How MemSage points to the problem

The report says that more than a third of each step is the training thread fetching the next batch,
CPU-busy, while the GPU has nothing queued. Since the loader has no workers, that time is the dataset's
own iteration: here an `IterableDataset` with `.shuffle().with_format("torch")`. Timing one example from
that chain against the same chain without `shuffle()` shows the cost (in the case's probe, 10.70 against
0.52 ms per example over the first 64, buffer fill included), which leads to the datasets issue and the fix that keeps the shuffle buffer in Arrow. Worker
processes, the report's advice, would move the conversion to other cores rather than remove it.

### Control

The fixed arm was not run under MemSage, so a false `dataloader` verdict on the control was not
checked. Its DataLoader wait by the workload's own timer was 5% of the step, under perf's 10% threshold.

### What the report does and does not say

- It names the loader, its share of the step, the missing workers and that the wait is CPU work. It
  does not name datasets' shuffle buffer or the torch formatter; its Python-outside-training section
  lists nothing, since the slow path is inside `DataLoader.__next__`.
- The advice names the loader's configuration, not the dataset chain. A run with workers was not
  measured.

### Verification record

| Arm | `memsage perf` launches | Outcome |
|---|---|---|
| bug | 1 | `dataloader` verdict |
| fixed | 0 | not run |

The workload under MemSage passed the same per-launch checks as the reproduction.
