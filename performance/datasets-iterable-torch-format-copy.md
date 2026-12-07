# datasets: torch formatting after `shuffle()` on an `IterableDataset` converts every example through Python

[← performance](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Performance (memsage perf) |
| Application | datasets at `a6d8f587` (4.1.1.dev0, the fix's first parent; 4.1.0 has the same `iterable_dataset.py`), pyarrow 21.0.0, torch 2.9.1+cu128 |
| Upstream report | [huggingface/datasets#6637](https://github.com/huggingface/datasets/issues/6637) (datasets 2.16.1); fixed by [huggingface/datasets#7771](https://github.com/huggingface/datasets/pull/7771) (merged 2025-09-17 as `bd6b888f`, first released in 4.1.1) |
| Fix / control | The same tree with `bd6b888f`'s diff applied (one file) |
| MemSage status | Detected |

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

**Detected.** On memsage-core main `089e4370` (2026-12-06), `memsage perf` gives the `dataloader` verdict (DataLoader wait 37-43%, no workers) in all 4 bug launches that ran, and no `dataloader` verdict in all 5 fixed launches that ran (DataLoader wait 3-4%; their headline is "Bottleneck: GPU work"). The runs shared the GPU with other jobs: in the first, another job held 19.4 GiB and three launches ran out of memory before training. These are memsage perf (step time) findings, not memory findings. Its advice, worker processes, is not the upstream fix, which is in datasets.

Earlier (2026-11-29): On the one bug launch, `memsage perf` gives a `dataloader` performance verdict: each step
waits 37% of its time for the DataLoader, which has no workers, with the step thread busy on the CPU
while it waits. These are memsage perf (step time) findings, not memory findings. Its advice, worker
processes, is not the upstream fix, which is in datasets.

### How it was run

`memsage perf -q` on the workload, one bug launch (173 s), 2026-11-29; perf stopped it at its default
limit (100 eligible steps spanning at least 60 s). The workload's own median step under MemSage was
952.7 ms (961.4 ms without).

| | |
|---|---|
| MemSage | a deep wheel with MemScope analysis |
| Python | CPython 3.12.7 |
| PyTorch | 2.9.1+cu128 |
| Libraries | datasets `a6d8f587`; pyarrow 21.0.0; numpy 2.3.3 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

Not run for this case.

### memsage perf report

2026-11-29, `memsage perf -q` on the bug arm. The full rendered report:

```text
Bottleneck: waiting for data (step thread CPU-busy), 37% of step time; in the pace window this process had no queued GPU work for a median 40% of the step on cuda:0.
138 steps of the optimizer source, 100 eligible over 95.1 s; stopped: 100 eligible steps over at least 60 s
Step time: 0.918–1.05 s median (p90 1.05–1.31 s) over 100 judged steps, without MemSage's own timed work (0.1% of step time); DataLoader wait 37%, CUDA sync and copy 62%, CUDA memory calls 0%, other 1%; GPU busy 58% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step waits 37% of its time for DataLoader 0 (no workers); GPU busy 58% (mean of 95 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 37% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
CUDA sync and copy: 62% of step time; calls per step: cudaStreamSynchronize 3, cudaMemcpyAsync 3; longest sites: workload.py:179 (main) cudaStreamSynchronize 58.5 s, workload.py:170 (main) cudaMemcpyAsync 244 ms; coverage: imports_patched; build Torch 2.9.1+cu128 (CUDA 12.8) not verified
CUDA memory calls: 0% of step time; 0 allocator retries and 0 segment releases in 100 judged steps
MemSage's own timed work, taken out of the steps: 0.15% of step time (at most 5%; 138 ms: optimizer_step_post 122 ms, dataloader_next 8.86 ms, backward_boundary 6.76 ms, …); estimated work left in them: 0.02% (at most 1%; CUDA hooks 943 µs, allocator tracing (estimated) 5.86 ms, pace callback 896 µs, Python samples 9.66 ms); a share can read up to 0.1% of itself high where that work overlapped time the host had spare; hook work on other threads: 117 ns
Per optimizer step on this rank: 1 batch of 16 rows (16 rows), 1 backward call (all 100 judged steps).
GPU queue (pace window, 16 instrumented steps), cuda:0: this process had no queued work median 40% (step thread in memory calls 0%, DataLoader 98%, sync 1%), queued incl. markers 60%; instrumented steps -7.2% against plain
cuda:0: in the pace window (steps 5-36), in 14 of 14 instrumented steps this process had no queued work on its streams for at least 20% of the step (median 40%, sampled).
cuda:0: of the samples with no queued work, the step thread was observed in CUDA memory calls 0% (see Allocator stalls), in the DataLoader 98% (see DataLoader wait), in CUDA sync and copy 1% (see CUDA sync and copy), inside operators 0%, elsewhere 1%.
cuda:0: the host was in a launch call with all earlier work finished in median 0% of the step's samples, counted within no queued work (an upper bound: a launch can start its work before it returns).
cuda:0: timing bias (no-queued share of the faster samples minus the slower, by sampler delay) median +4 points over 16 steps, range -38 to +22; measured, not a gate.
NVML: all 33 samples in the series bins overlapping the window were this job's alone.
Python outside training (sampled, 2,158 samples in 100 judged steps): nothing at 1% of step time or more.
```

Key lines:

- "Bottleneck: waiting for data (step thread CPU-busy), 37% of step time": the headline.
- "1. Each step waits 37% of its time for DataLoader 0 (no workers) ... While the step waited, the step
  thread was running or ready to run 100% of the time": the wait is CPU work on the training thread,
  which with no workers is the dataset's own iteration (`.shuffle().with_format("torch")`).
- "of the samples with no queued work, the step thread was observed ... in the DataLoader 98%": the GPU
  idles while the loader runs.
- CUDA sync and copy (62%) is the GPU step itself, at the workload's per-step `loss.item()`
  (`workload.py:179`); "Python outside training ... nothing at 1%", since the slow path is inside
  `DataLoader.__next__`.

### memsage preflight report: rerun on main, 2026-12-06

`memsage preflight --torch --seconds 600` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06; 40 steps. No finding, and nothing about the step-time bug, which is not this mode's target. Its capture does show a large host peak at setup that no check reports: `datasets`' fingerprinting (`generate_fingerprint`) dill-pickles the whole in-memory table, a 3.5 GiB block and four 1.76 GiB blocks. Without MemSage, `Dataset.from_dict` on 1.76 GB of data peaks at 14,283 MiB RSS with fingerprinting, against 5,443 MiB with a random fingerprint (+8,840 MiB, +5.6 s). Key lines:

```text
preflight: no findings
  Model bound automatically: Sequential and SGD (custom loop).
```

### memsage perf report: rerun on main, 2026-12-06

`memsage perf` on the bug, one run, with MemSage built from memsage-core `main` at `9c3c953b3` (CUDA 12.8 toolkit) and run on 2026-12-06 on torch 2.9.1+cu128; perf stops it at its default limit. The same `dataloader` verdict, at 41% of step time; the GPU queue was not judged on this run. The control was not run on this build. Key lines:

```text
Likely bottleneck: waiting for data (step thread CPU-busy), 41% of step time. The GPU queue was not judged (too_few_steps).
170 steps of the optimizer source, 100 eligible over 101.7 s; stopped: 100 eligible steps over at least 60 s
Step time: 0.918–1.05 s median (p90 1.05–1.31 s) over 100 judged steps, without MemSage's own timed work (0.3% of step time); DataLoader wait 41%, CUDA sync and copy 58%, CUDA memory calls 0%, other 1%; GPU busy unavailable (other_process)
1. Each step waits 41% of its time for DataLoader 0 (no workers); GPU busy unavailable (other_process) during these steps' time range. At most 41% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
cuda:0: no GPU-queue finding (too_few_steps).
```

### memsage perf report: both arms on main, 2026-12-06

MemSage built from memsage-core `main` at `089e4370` (it includes memsage-core#1146, which keeps perf's step source when the capture manifest is trimmed), run on 2026-12-06 on torch 2.9.1+cu128. `memsage perf -q`, two runs of 3 launches per arm; perf stops each launch at its default limit (100 judged steps each). Bug: `dataloader` in the 4 launches that ran (43%, 37%, 38%, 37%). Fixed: no `dataloader` verdict in the 5 that ran (DataLoader wait 3-4%); their headline is "Bottleneck: GPU work", with no host cause. The other three launches never reached training: in the first run another job held 19.4 GiB of the GPU and they ran out of memory; in the second, one launch's timeout ran out while it waited for the shared GPU lock. Key lines of launch #0 of each arm, second run:

Bug:

```text
Bottleneck: waiting for data (step thread CPU-busy), 38% of step time; in the pace window this process had no queued GPU work for a median 41% of the step on cuda:0.
170 steps of the optimizer source, 100 eligible over 95.5 s; stopped: 100 eligible steps over at least 60 s
Step time: 0.918–1.05 s median (p90 1.05–1.31 s) over 100 judged steps, without MemSage's own timed work (0.1% of step time); DataLoader wait 38%, CUDA sync and copy 62%, CUDA memory calls 0%, other 0.9%; GPU busy 64% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. Each step waits 38% of its time for DataLoader 0 (no workers); GPU busy 64% (mean of 95 samples) (a graphics process, such as a display server, also used the device; its rendering is in this share) during these steps' time range. At most 38% shorter steps. While the step waited, the step thread was running or ready to run 100% of the time. Change to try: use worker processes (num_workers > 0) (it has no workers).
```

Fixed:

```text
Bottleneck: GPU work. In the pace window this process had work queued for a median 94% of the step on cuda:0, and no host cause reached its threshold.
171 steps of the optimizer source, 100 eligible over 62.7 s; stopped: 100 eligible steps over at least 60 s
Step time: 524–655 ms median (p90 524–655 ms) over 100 judged steps, without MemSage's own timed work (0.2% of step time); DataLoader wait 4%, CUDA sync and copy 94%, CUDA memory calls 0%, other 2%; GPU busy 94% (a graphics process, such as a display server, also used the device; its rendering is in this share)
```

### How MemSage points to the problem

The report says that more than a third of each step is the training thread fetching the next batch,
CPU-busy, while the GPU has nothing queued. Since the loader has no workers, that time is the dataset's
own iteration: here an `IterableDataset` with `.shuffle().with_format("torch")`. Timing one example from
that chain against the same chain without `shuffle()` shows the cost (in the case's probe, 10.70 against
0.52 ms per example over the first 64, buffer fill included), which leads to the datasets issue and the
fix that keeps the shuffle buffer in Arrow. The report does not name datasets' shuffle buffer or the
torch formatter, and its advice, worker processes, would move the conversion to other cores rather than
remove it.
