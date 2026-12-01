# TorchMetrics: `Metric.update` keeps every step's autograd graph alive

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | torchmetrics 0.7.2 (PyPI wheel), with PyTorch 2.9.1 |
| Upstream report | [Lightning-AI/torchmetrics#890](https://github.com/Lightning-AI/torchmetrics/issues/890), "Inefficient memory consumption by MeanMetric"; fixed |
| Fix / control | [PR #902](https://github.com/Lightning-AI/torchmetrics/pull/902) (merge `8c052e76`), released in 0.7.3; the control is the 0.7.3 wheel |
| MemSage status | Reported |

### Summary

torchmetrics 0.7.2 runs `Metric.update` with gradient mode unchanged. When a metric is updated with
predictions that require grad, its accumulator state becomes the head of an autograd graph that grows
every step, and each step's saved tensors stay alive until the metric is reset or the process ends.
In the reproduction (`MeanSquaredError`, batch 4096 x 1024) that is exactly 16 MiB per optimizer step:
allocated CUDA memory rose from 81.27 to 529.27 MiB over 28 steps, while 0.7.3 stayed flat.

### Root cause

`Metric._wrap_update` calls `update` with grad mode unchanged. `MeanSquaredError.update` does
`sum_squared_error += torch.sum(diff * diff)` with `diff = preds - target`. When `preds` requires grad,
the state tensor gets a `grad_fn`, and every later update chains
`AddBackward0 -> SumBackward0 -> MulBackward0 (saves diff) -> SubBackward0 -> AddmmBackward0` onto it.
`loss.backward()` frees only the nodes on the loss path; the metric's branch and its saved `diff`
survive. 0.7.3 wraps the update in `torch.set_grad_enabled(self._enable_grad)`.

0.7.2's `forward()` already updates under `torch.no_grad()`, so only direct `metric.update(...)` calls
are affected.

### Reproduction

- `nn.Linear(1024, 1024)`, AdamW (lr 1e-3), `torch.manual_seed(0)`; per step a fresh
  `randn(4096, 1024)` input and target on `cuda:0`; `torchmetrics.MeanSquaredError()`; 30 optimizer
  steps, CUDA allocated memory read at every step boundary.
- Bug: `metric.update(preds, y)` on 0.7.2. Controls: the same on 0.7.3; `metric(preds, y)` (forward)
  on both versions; and the update under `torch.no_grad()` on 0.7.2.
- Deviations: the issue reports `MeanMetric` and host RAM (16+ GB) with no runnable reproducer; this
  case uses `MeanSquaredError` on a GPU. Both go through the same base-class wrapper that PR #902 fixes.
- Hardware and runtime (reproduction): NVIDIA RTX PRO 4500 Blackwell, CPython 3.12.15,
  torch 2.9.1+cu130. The 2026-11-25 MemSage runs used CPython 3.12.8 and torch 2.9.1+cu128.

### Measured impact

Without MemSage (2026-10-22), 3 runs of each configuration:

| Configuration | Allocated, step 2 to 30 | Per step, steps 3-30 | Metric-state graph at step 30 |
|---|---|---|---|
| 0.7.2 `update` (bug) | 81.27 -> 529.27 MiB | exactly +16.0000 MiB, R² 1.0 | 182 nodes, 480 MiB saved |
| 0.7.3 `update` (fix) | 49.27 -> 49.27 MiB | 0 | none |
| forward, 0.7.2 and 0.7.3 | 65.27 -> 65.27 MiB | 0 | none |
| 0.7.2 `update` under `no_grad` | 49.27 -> 49.27 MiB | 0 | none |

The retained 16 MiB per step is the saved `diff` (4096 x 1024 fp32). Reserved memory grows only in
the bug (206 -> 654 MiB). Losses and the final metric value are identical across versions.

### Limitations

- `MeanMetric` itself, the issue's host-RAM magnitude and a real training job are not reproduced.
- One host, one GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported CUDA allocated bytes growing 16.0 MiB per step over
steps 3-7 and placed the surviving bytes at `functional/regression/mse.py:31`, the line that creates
the retained `diff`. `memsage preflight --torch` reported a `POTENTIAL LEAK` of 16.0 MiB per step at
the same site. Neither names the holder, a C++ autograd node.

### How it was run

One run of the bug per mode, 2026-11-25.

| | `run --torch` | `preflight --torch` |
|---|---|---|
| MemSage build | `f686ae99` | a MemSage development build of 2026-11-25 |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | torchmetrics 0.7.2 | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### What MemSage reported on the bug

- `run --torch` (`f686ae99`): CUDA allocated bytes grew 16.0 MiB per step over steps 3-7, at
  `functional/regression/mse.py:31`.
- `preflight --torch`: `POTENTIAL LEAK`, 16.0 MiB per step over steps 3-7, at
  `functional/regression/mse.py:31`.
- On 2026-11-14 (a build of that date, `run --torch`, paced at 4 s per step) the report gave
  `PERSISTENT GROWTH`, +16.0 MiB per step from step 3, R² 1.00, with the surviving bytes attributed
  completely to `functional/regression/mse.py:31 _mean_squared_error_update` (16.0 MiB, 1 block); the
  holder pass inspected 1 block and found no root.

### How MemSage points to the problem

The report shows a steady 16.0 MiB per step of CUDA memory that survives every step, all of it
allocated at one line inside torchmetrics, `_mean_squared_error_update` (`mse.py:31`), during
`MeanSquaredError.update`. A tensor created inside a metric update that outlives the step is a
tensor saved for backward by an autograd graph the training loop never frees, so the user checks
whether the metric state requires grad (it does, with a growing `grad_fn` chain). The fix is to run
the update without gradients, which is what torchmetrics 0.7.3 does.

### Control

Not rerun on the 2026-11-25 builds. With earlier builds under `run --torch`:

- 2026-10-22 (development build of that date): all 12 control runs (0.7.3 `update`, both forward
  paths, `update` under `no_grad`; 3 each) had no finding, `NO SUSTAINED GROWTH` over 30 optimizer
  steps.
- 2026-11-14: the 0.7.3 `update` control had no finding (30 optimizer steps, 24 windows evaluated).

### What the report does and does not say

- It gives the exact rate and the exact line that creates the retained tensor.
- It does not name what keeps it alive: the tensor's only owner is a `SavedVariable` inside the
  `MulBackward0` node reachable from `metric.sum_squared_error.grad_fn`, with no Python wrapper, so
  the holder search finds no root.
- It does not say that the metric update should run without gradients.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-10-22 | none | 5 configurations x 3 | bug 3/3 +16.0 MiB/step; controls 12/12 flat |
| 2026-10-22 | development build | `run --torch`, 5 configurations x 3 | bug detected 3/3 at `mse.py:31`; controls 12/12 no finding |
| 2026-11-14 | build of that date | `run --torch`, bug x1, 0.7.3 x1 | bug `PERSISTENT GROWTH`; 0.7.3 no finding |
| 2026-11-25 | `f686ae99` | `run --torch`, bug x1 | 16.0 MiB/step at `mse.py:31` |
| 2026-11-25 | development build | `preflight --torch`, bug x1 | `POTENTIAL LEAK`, 16.0 MiB/step at `mse.py:31` |
