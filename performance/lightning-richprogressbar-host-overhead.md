# Lightning: `RichProgressBar` renders on the training thread at every batch

[← performance](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Performance (memsage perf) |
| Application | Lightning `dae60cc8` (2.6.0-26, the fix's parent; its `rich_progress.py` is identical to 2.6.0's), rich 14.2.0, torch 2.9.1+cu128 |
| Upstream report | [Lightning-AI/pytorch-lightning#13937](https://github.com/Lightning-AI/pytorch-lightning/issues/13937) (closed 2025-12-19); fixed by [Lightning-AI/pytorch-lightning#21321](https://github.com/Lightning-AI/pytorch-lightning/pull/21321) (merged 2025-12-19, first released in 2.6.1) |
| Fix / control | The same tree with PR #21321's diff applied (`rich_progress.py` equal to the fix commit's) |
| MemSage status | Detected |

### Summary

With `RichProgressBar`, Lightning re-renders the progress bar on the training thread after every batch:
each render lays out the bar's table and writes it to the terminal. With a small model that is a large
part of the step. The issue's repro took 2.06 s on v1.5.10 and 13.19 s on v1.6.0. Here the median
batch was 1.137 ms against 0.579 ms with the fix (1.96x): about 0.56 ms of host time added to every
batch.

### Root cause

`RichProgressBar` creates its rich `Progress` with `auto_refresh=False` and refreshes it itself:
`on_train_batch_end` calls `self.refresh()` (`rich_progress.py:553`), which is `Progress.refresh()` ->
`Live.refresh()`. Live rebuilds the renderable (every column's `render` and the metrics text) and, on a
terminal, prints it. `refresh_rate` (default 1) only thins out `_update`, not this call.

PR #21321 turns auto-refresh back on with its own `_RefreshThread`, which refreshes at most
`refresh_rate` times a second (new default 100) and only when a batch has marked the bar dirty. The
render moves off the training thread.

### Reproduction

- The issue's `BoringModel` (`Linear(32, 2)`, `self.log("train_loss", loss)` every step, SGD), random
  dataset, batch size 2, no workers, on one GPU, with `RichProgressBar()` at its defaults.
- `accumulate_grad_batches=128`, so that an optimizer step (MemSage perf's step) lasts 90-175 ms rather
  than 1-2 ms. This makes the bug smaller than with one batch per step (1.96x against 2.5x in a pilot).
- stdout on a pseudo-terminal (120 x 40): rich prints only to a terminal. With stdout to a file the
  arms did not differ (0.815 against 0.813 ms per batch).
- 60 optimizer steps (7,680 batches) per launch, 3 launches per arm; rich's `Live.refresh` counted per
  thread.
- Hardware/runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.99.02, 24 CPUs, CPython 3.12.8.

### Measured impact

Without MemSage, 2026-11-22:

| Launch | Bug median batch | Fixed median batch | Bug step | Fixed step |
|---|---:|---:|---:|---:|
| #0 | 1.008 ms | 0.579 ms | 132.0 ms | 92.3 ms |
| #1 | 1.337 ms | 0.550 ms | 166.3 ms | 90.6 ms |
| #2 | 1.137 ms | 0.684 ms | 139.2 ms | 94.7 ms |
| Median | 1.137 ms | 0.579 ms | | |

The bug arm calls `Live.refresh` 1.002 times per batch on the training thread; the fixed arm 0.001
times per batch there (the bar's start, new tasks and the end) and 86.5-86.8 times a second on its
refresh thread. Terminal output for 7,680 batches: 1.67 MB (bug) against 105-115 KB (fixed).

### Limitations

- One GPU, Linux, one terminal size; a real terminal emulator may cost more per render.
- Neither 2.6.0 nor 2.6.1 was run as a release; the arms are the fix's parent with and without the fix.
- The issue's 6.4x (macOS, CPU, rich 12.5.1) is larger than the difference here.

## Part 2: MemSage report

### Verdict

**Detected.** On memsage-core main `089e4370` (2026-12-06), `memsage perf` gives the `python_host` verdict in `rich`, at `RichProgressBar.on_train_batch_end` (`rich_progress.py:539`), in 3 of 3 bug launches, and no `python_host` verdict in 3 of 3 fixed launches. The pace headline does not separate the arms: fixed launch #0, like the bug, says the GPU waits for the host (no queued GPU work for a median 92% of the step, against 93% on the bug), but names no code. Bug launch #0 shared the GPU with another process (`GPU busy unavailable (other_process)`). These are memsage perf (step time) findings, not memory findings.

Earlier (2026-11-23): `memsage perf` gives a `python_host` performance verdict on the bug arm: about a third of
step time is spent in `rich`, in the callback `RichProgressBar.on_train_batch_end`, while the GPU has no
queued work. It did so in 3 of 4 bug launches; the fourth measured the same share but gave no verdict,
because another program used the GPU during it. These are memsage perf (step time) findings, not
memory findings.

### How it was run

`memsage perf -q` on the workload, bug arm, 4 launches, 2026-11-23; perf stops the program at its
default limit (100 eligible steps spanning at least 60 s). stdout on a pseudo-terminal. Shares of step
time in `rich` per launch: 34.4%, 33.9%, 34.3% (launch #2, listed only: 5 of the 7 NVML samples in its
window were another process's, so there was no GPU-queue finding, which the verdict needs) and 32.1%.

| | |
|---|---|
| MemSage | with MemScope analysis and the deep provider |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | Lightning `dae60cc8`, rich 14.2.0, torchmetrics 1.8.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

Not run for this case.

### memsage preflight report

Not run for this case.

### memsage perf report

2026-11-23, `memsage perf -q` on the bug arm, launch #0. The full rendered
report:

```text
388 steps of the optimizer source, 349 eligible over 60.1 s; stopped: 100 eligible steps over at least 60 s
Step time: 131–164 ms median (p90 164–197 ms) over 349 judged steps, without MemSage's own timed work (3% of step time); DataLoader wait 4%, CUDA sync and copy 2%, CUDA memory calls 0%, other 95%; GPU busy 2% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. About 34% (33%–36%) of step time is spent in rich, in the callback RichProgressBar.on_train_batch_end (callbacks/progress/rich_progress.py:539); in the pace window, 97% of the samples taken in this code (817) saw no queued work of this process on cuda:0.
CUDA sync and copy: 2% of step time; calls per step: cudaMemcpyAsync 513; longest sites: lightning/pytorch/core/module.py:660 (LightningModule.__to_tensor) cudaMemcpyAsync 2.61 ms, lightning/fabric/utilities/apply_func.py:104 (move_data_to_device.<locals>.batch_to) cudaMemcpyAsync 2.49 ms, lightning/pytorch/trainer/connectors/logger_connector/result.py:225 (_ResultMetric.update) cudaMemcpyAsync 1.5 ms; coverage: imports_patched; build Torch 2.9.1+cu128 (CUDA 12.8) not verified
CUDA memory calls: 0% of step time; 0 allocator retries and 0 segment releases in 349 judged steps
MemSage's own timed work, taken out of the steps: 3.46% of step time (at most 5%; 2.08 s: backward_boundary 788 ms, dataloader_next 693 ms, optimizer_step_post 595 ms, …); estimated work left in them: 0.23% (at most 1%; CUDA hooks 12.7 ms, allocator tracing (estimated) 88.8 ms, pace callback 18.4 ms, Python samples 19.9 ms); a share can read up to 3.5% of itself high where that work overlapped time the host had spare; hook work on other threads: 0 ns
Per optimizer step on this rank: 128 batches of 2 rows (256 rows), 128 backward calls (all 349 judged steps).
GPU queue (pace window, 16 instrumented steps), cuda:0: this process had no queued work median 93% (step thread in memory calls 0%, DataLoader 4%, sync 1%), queued incl. markers 6%; instrumented steps +2.8% against plain
cuda:0: in the pace window (steps 5-36), in 13 of 13 instrumented steps this process had no queued work on its streams for at least 20% of the step (median 93%, sampled).
cuda:0: of the samples with no queued work, the step thread was observed in CUDA memory calls 0% (see Allocator stalls), in the DataLoader 4% (see DataLoader wait), in CUDA sync and copy 1% (see CUDA sync and copy), inside operators 6%, elsewhere 88%.
cuda:0: the host was in a launch call with all earlier work finished in median 4% of the step's samples, counted within no queued work (an upper bound: a launch can start its work before it returns).
cuda:0: timing bias (no-queued share of the faster samples minus the slower, by sampler delay) median +7 points over 16 steps, range +0 to +13; measured, not a gate.
Warning: MemSage's own timed work was 3.7% of step time; part of the no-queued-work share may be MemSage's own cost.
NVML: all 6 samples in the series bins overlapping the window were this job's alone.
Python outside training (sampled, 5,973 samples in 349 judged steps):
  34% (33%–36%) in rich, in the callback RichProgressBar.on_train_batch_end (callbacks/progress/rich_progress.py:539)
  1% (1%–1%) in lightning, in the callback RichProgressBar.on_train_batch_end (callbacks/progress/rich_progress.py:539)
```

Key lines:

- "1. About 34% (33%–36%) of step time is spent in rich, in the callback
  RichProgressBar.on_train_batch_end (callbacks/progress/rich_progress.py:539)": the verdict names the
  library, the callback and its line.
- "in the pace window, 97% of the samples taken in this code (817) saw no queued work of this process on
  cuda:0": the GPU waits while the bar renders.
- "other 95%" of step time and "no queued work median 93%" with the step thread "elsewhere 88%": host
  work, not GPU work.
- "Python outside training": 34% in `rich` under `RichProgressBar.on_train_batch_end`, the same site.

### memsage perf report: rerun on main, 2026-12-06

`memsage perf` on the bug, one run, with MemSage built from memsage-core `main` at `9c3c953b3` (CUDA 12.8 toolkit) and run on 2026-12-06 on torch 2.9.1+cu128; stdout on a pseudo-terminal, perf stops it at its default limit. The same `python_host` verdict, at 30% of step time in `RichProgressBar.on_train_batch_end`. The control was not run on this build. Key lines:

```text
Bottleneck: Python code on the host, 30% of step time; in the pace window this process had no queued GPU work for a median 93% of the step on cuda:0. (MemSage's own cost may be part of it; see the warnings.)
380 steps of the optimizer source, 309 eligible over 60.1 s; stopped: 100 eligible steps over at least 60 s
Step time: 164–197 ms median (p90 197–229 ms) over 309 judged steps, without MemSage's own timed work (4% of step time); DataLoader wait 4%, CUDA sync and copy 1%, CUDA memory calls 0%, other 95%; GPU busy 2% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. About 30% (29%–32%) of step time is spent in rich, in the callback RichProgressBar.on_train_batch_end (callbacks/progress/rich_progress.py:539); in the pace window, 100% of the samples taken in this code (743) saw no queued work of this process on cuda:0.
cuda:0: in the pace window (steps 5-36), in 14 of 14 instrumented steps this process had no queued work on its streams for at least 20% of the step (median 93%, sampled).
```

### memsage perf report: both arms on main, 2026-12-06

MemSage built from memsage-core `main` at `089e4370` (it includes memsage-core#1146, which keeps perf's step source when the capture manifest is trimmed), run on 2026-12-06 on torch 2.9.1+cu128. `memsage perf -q`, 3 launches per arm, stdout on a pseudo-terminal; perf stops each launch at its default limit (100 eligible steps spanning at least 60 s). Bug: `python_host` in 3 of 3 (33-34% of step time in `rich`). Fixed: no `python_host` verdict in 3 of 3; launch #0's headline is still the pace finding (the GPU waits for the host, no queued GPU work 92%), which names no code, and #1 and #2 have no finding. Key lines of launch #0 of each arm:

Bug:

```text
Bottleneck: Python code on the host, 33% of step time; in the pace window this process had no queued GPU work for a median 93% of the step on cuda:0.
421 steps of the optimizer source, 351 eligible over 60.0 s; stopped: 100 eligible steps over at least 60 s
Step time: 131–164 ms median (p90 164–197 ms) over 351 judged steps, without MemSage's own timed work (4% of step time); DataLoader wait 4%, CUDA sync and copy 1%, CUDA memory calls 0%, other 95%; GPU busy unavailable (other_process)
1. About 33% (31%–34%) of step time is spent in rich, in the callback RichProgressBar.on_train_batch_end (callbacks/progress/rich_progress.py:539); in the pace window, 99% of the samples taken in this code (758) saw no queued work of this process on cuda:0.
```

Fixed:

```text
Bottleneck: the GPU waits for the host; in the pace window this process had no queued GPU work for a median 92% of the step on cuda:0, with the step thread mostly in code outside operators.
535 steps of the optimizer source, 464 eligible over 60.0 s; stopped: 100 eligible steps over at least 60 s
Step time: 115–131 ms median (p90 131–164 ms) over 464 judged steps, without MemSage's own timed work (6% of step time); DataLoader wait 5%, CUDA sync and copy 2%, CUDA memory calls 0%, other 93%; GPU busy 2% (a graphics process, such as a display server, also used the device; its rendering is in this share)
```

Rerun once more, bug only, on `main` at `7d1c9638a` (2026-12-06, a later build than `089e4370`; same
setup): the same `python_host` verdict, 32% (30%–33%) of step time in
`RichProgressBar.on_train_batch_end`.

### memsage perf --torch report: rerun on main, 2026-12-07

From memsage-core `main` at `81de8423f` (2026-12-07), plain `memsage perf` measures the host side only: step time, DataLoader wait and the step thread's Python samples. A job that uses a GPU needs `memsage perf --torch` for the CUDA split, the GPU queue, the kernels and the Python host verdict. This case's launches now use `--torch`.

`memsage perf --torch` on the bug, one run, with MemSage built from memsage-core `main` at `8603e0a90` (CUDA 12.8 toolkit), run on 2026-12-07 on torch 2.9.1+cu128. Stdout was on a pseudo-terminal. perf stopped the run at its default limit, at least 100 eligible steps and at least 60 s of them, and the launch took 77 s. It gave the same `python_host` verdict, at 32% of step time in `RichProgressBar.on_train_batch_end`. The control was not run on this build. Key lines:

```text
Bottleneck: Python code on the host, 32% of step time; in the pace window this process had no queued GPU work for a median 94% of the step on cuda:0.
421 steps of the optimizer source, 367 eligible over 60.1 s; stopped: 100 eligible steps over at least 60 s
Step time: 131–164 ms median (p90 164–197 ms) over 367 judged steps, without MemSage's own timed work (4% of step time); DataLoader wait 4%, CUDA sync and copy 2%, CUDA memory calls 0%, other 95%; GPU busy 2% (a graphics process, such as a display server, also used the device; its rendering is in this share)
1. About 32% (30%–33%) of step time is spent in rich, in the callback RichProgressBar.on_train_batch_end (callbacks/progress/rich_progress.py:539); in the pace window, 100% of the samples taken in this code (298) saw no queued work of this process on cuda:0.
```

The HTML report's CPU/GPU timeline is now drawn from two steps of the kernel window (404 and 405). Its lanes are the step thread's Python, the thread's state from its exact CUDA calls and DataLoader waits, every kernel CUPTI recorded, and an overlap row computed from exact times; a flame chart of the step thread's stacks over time sits below them. In step 404 (192 ms), from the timeline's data:
- the step thread's stack samples put 57 ms in `rich` inside the callback, 60 ms in the callback in all;
- 1,791 kernels, none longer than 1.5 µs, kept the GPU busy for 1.7 ms (0.9%; the report's 2% is over the judged steps and includes another graphics process's rendering);
- only the step thread worked for 93.8% of the step, both worked for 0.9%, neither for 5.3%, and the GPU alone for 832 ns (0.0%).

With almost no GPU work running beside it, the callback's rendering time contributes directly to the step time.

### How MemSage points to the problem

The verdict names the library (`rich`), the Lightning callback and its line
(`RichProgressBar.on_train_batch_end`, `rich_progress.py:539`), and says that a third of every step is
spent there while the GPU waits. A user opening that callback sees a full `refresh()` of the rich
progress display after every batch, on the training thread. That leads directly to the remedies: render
less often or off the training thread, which is what PR #21321 does, or not use the rich bar for
short steps. The report does not say that the cost is the per-batch refresh rather than, say, the
metrics formatting; that is read from the code.
