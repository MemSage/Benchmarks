# Lightning: `RichProgressBar` renders on the training thread at every batch

[← step-time](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Training step time (memsage perf) |
| Application | Lightning `dae60cc8` (2.6.0-26, the fix's parent; its `rich_progress.py` is identical to 2.6.0's), rich 14.2.0, torch 2.9.1+cu128 |
| Upstream report | [Lightning-AI/pytorch-lightning#13937](https://github.com/Lightning-AI/pytorch-lightning/issues/13937) (closed 2025-12-19); fixed by [Lightning-AI/pytorch-lightning#21321](https://github.com/Lightning-AI/pytorch-lightning/pull/21321) (merged 2025-12-19, first released in 2.6.1) |
| Fix / control | The same tree with PR #21321's diff applied (`rich_progress.py` equal to the fix commit's) |
| MemSage status | Reported |

### Summary

With `RichProgressBar`, Lightning re-renders the progress bar on the training thread after every batch:
each render lays out the bar's table and writes it to the terminal. With a small model that is a large
part of the step. The issue's repro took 2.06 s on v1.5.10 and 13.19 s on v1.6.0. Here the median
batch was 1.137 ms against 0.579 ms with the fix (1.97x): about 0.56 ms of host time added to every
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
  than 1-2 ms. This makes the bug smaller than with one batch per step (1.97x against 2.5x in a pilot).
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

**Reported.** `memsage perf` gives a `python_host` step-time verdict on the bug arm: about a third of
step time is spent in `rich`, in the callback `RichProgressBar.on_train_batch_end`, while the GPU has no
queued work. It did so in 3 of 4 bug launches; the fourth measured the same share but gave no verdict,
because another program used the GPU during it. These are memsage perf (step time) findings, not
memory findings. The fixed arm was not run on this build.

### How it was run

`memsage perf -q` on the workload, bug arm only, 4 launches, 2026-11-23; perf stops the program at its
default limit (100 eligible steps spanning at least 60 s). stdout on a pseudo-terminal.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `b25bd394`, with MemScope analysis and the deep provider |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 |
| Libraries | Lightning `dae60cc8`, rich 14.2.0, torchmetrics 1.8.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### What MemSage reported on the bug

| Launch | `python_host` | Share of step time (range) | Samples in that code in the pace window with no queued GPU work | Pace |
|---|---|---|---|---|
| #0 | yes | 34.4% (33.1-35.9) | 817, 97% | finding |
| #1 | yes | 33.9% (32.4-35.2) | 812, 99% | finding |
| #2 | no (listed only) | 34.3% (33.2-35.7) | 800, 52% | no finding |
| #3 | yes | 32.1% (31.0-33.4) | 864, 99% | finding |

The verdict on launch #0:

```text
About 34% (33%–36%) of step time is spent in rich, in the callback RichProgressBar.on_train_batch_end (callbacks/progress/rich_progress.py:539); in the pace window, 97% of the samples taken in this code (817) saw no queued work of this process on cuda:0.
```

Launch #2: another program used the GPU during it (5 of the 7 NVML samples in the window were another
process's), so this process's work was queued 74-89% of the time and there was no GPU-queue finding,
which the verdict needs.

### How MemSage points to the problem

The verdict names the library (`rich`), the Lightning callback and its line
(`RichProgressBar.on_train_batch_end`, `rich_progress.py:539`), and says that a third of every step is
spent there while the GPU waits. A user opening that callback sees a full `refresh()` of the rich
progress display after every batch, on the training thread. That leads directly to the remedies: render
less often or off the training thread, which is what PR #21321 does, or not use the rich bar for
short steps.

### Control

The fixed arm was not run on build `b25bd394`. On a MemSage development build of 2026-11-23
(`255da962`, before its merge), 4 of 6 fixed launches were judged and gave no step-time verdict; the
other 2 were not judged (measurement cost 5.3-5.4%), so they are no control. On that build 5 of 6 bug
launches gave `python_host`.

### What the report does and does not say

- It names the callback and the library, and the share of step time. It does not say that the cost
  is the per-batch refresh rather than, say, the metrics formatting; that is read from the code.
- A shared GPU can hide the verdict (launch #2).
- On the earlier MemSage build `495fd287` (2026-11-22, 3 launches per arm), the step time was not
  judged in either arm (`not_judged (measurement_cost)`: perf's own timed per-batch callbacks were
  3.43-4.92% of the step, over its 1% limit), and nothing named the progress bar. Even ungated, both
  arms showed the GPU idle for 91-94% of each step, a gap of 1.7 points. Newer builds subtract the timed
  work from the steps under a separate 5% limit; the bug arm's cost share on `b25bd394` was 3.7%.
- GPU busy was unavailable (`process_unverified`) in the perf launches.

### Verification record

| Date | MemSage | Arm | `memsage perf` launches | Outcome |
|---|---|---|---|---|
| 2026-11-22 | build `495fd287` | bug / fixed | 3 / 3 | not judged (measurement cost) in both |
| 2026-11-23 | development build `255da962` | bug / fixed | 6 / 6 | `python_host` 5/6 / no verdict 4/6, 2 not judged |
| 2026-11-23 | build `b25bd394` | bug | 4 | `python_host` 3/4; the fourth on a shared GPU |

The workload under MemSage passed the same per-launch checks as the reproduction.
