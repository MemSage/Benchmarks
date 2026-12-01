# PyTorch: `Adam(foreach=True)` allocates a parameter-sized temporary in every step

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0 |
| Upstream report | [pytorch/pytorch#158371](https://github.com/pytorch/pytorch/issues/158371), open feature request; no fix |
| Fix / control | `Adam(fused=True)`, the workaround a maintainer names; same algorithm, same state tensors |
| MemSage status | Reported |

### Summary

On CUDA, `torch.optim.Adam` uses the `foreach` implementation by default. Its step builds temporary
tensor lists, one of them as large as all parameters together. `Adam(fused=True)` runs the same
algorithm in one kernel and allocates nothing beyond the two states. With 1 GiB of parameters the
peak is 5,185.0 MiB with `foreach` against 4,162.0 MiB with `fused`. Nothing is retained: the
temporaries are freed when the step returns.

### Root cause

The issue reports that `foreach=True` allocates "a temporary list the size of all params" during
`optimizer.step()` (in `_multi_tensor_adam`). Making `fused=True` the default is blocked upstream, so
the default path keeps the temporary.

### Reproduction

- The issue has no script. The workload: 16 fp32 `Linear(4096, 4096, bias=False)` layers (1 GiB of
  parameters) trained on a fixed (64, 4096) input for 8 steps.
- Bug: `torch.optim.Adam(lr=1e-4, foreach=True)` (the CUDA default). Control:
  `torch.optim.Adam(lr=1e-4, fused=True)`.
- Both keep the same memory between steps: step 1 creates the two states (2 GiB); no later step keeps
  anything.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15, torch 2.14.1+cu130,
  triton 3.8.0.

### Measured impact

Without MemSage, identical in every launch:

| | bug (`foreach`) | control (`fused`) |
|---|---|---|
| peak allocated | 5,436,866,560 B (5,185.0 MiB) | 4,364,182,528 B (4,162.0 MiB) |
| peak reserved | 5,208 MiB | 4,184 MiB |
| kept by step 1 | 2,147,483,648 B (two states) | 2,147,491,840 B (states and 16 step tensors) |
| kept by steps 2-8 | 0 | 0 |

The difference, 1,072,684,032 B, is the parameter size (1,073,741,824 B) less 1 MiB of slack in where
each peak falls.

### Limitations

- One synthetic model, one dtype (fp32), one host, one torch version.
- The control is a workaround, not a fixed PyTorch.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 5,185.0 MiB, in the optimizer step,
and showed the temporary as a call site of its own, `_multi_tensor_adam:790`, 1,024.0 MiB TEMPORARY,
beside the two Adam states. It gives no warning that the peak is too high; the 1 GiB excess shows by
comparison with the `fused=True` control.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The control was not rerun.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-11-10): `memsage run --torch`, MemSage build `95c86a8d` (1.0.0), stock build with
MemScope analysis, driver 615.71.09.

### What MemSage reported on the bug

- GPU peak 5,185.0 MiB, exact, in the optimizer step (step 1; steady 5,185.0 MiB in optimizer).
- `_multi_tensor_adam:790`, 1,024.0 MiB TEMPORARY: the step's parameter-sized temporary list.
- The two Adam states at the `optimizer.step()` line (2,048.0 MiB in the earlier record).
- Memory left after each step is flat; no growth.

On the earlier build (2026-11-10) the 1,024 MiB temporary was not a site of its own: it was inside
"other sites" (2,081.0 MiB), and the largest site was the `optimizer.step()` line with the two states.

### How MemSage points to the problem

The report places the peak inside the optimizer step rather than in backward, and names `_multi_tensor_adam:790` as a 1,024.0 MiB TEMPORARY site next to the Adam states. A user sees a parameter-sized temporary in the multi-tensor (`foreach`) Adam path, which leads directly to the `foreach` implementation as the cause and to `fused=True`, which runs the same algorithm without it.

### Control

Not rerun on 2026-11-25. In the 2026-11-10 record, `fused=True` under `memsage run --torch` gave a
peak equal to its workload's, 4,162.0 MiB, in backward of step 2 (not in the optimizer step), with the
`optimizer.step()` line at 2,048.0 MiB, 3/3 launches.

### What the report does and does not say

- It gives the exact peak, places it in the optimizer step and names the temporary's line and size.
- It does not say that `fused=True` avoids the temporary, or that the peak is abnormal; the verdict is
  about growth (`NO SUSTAINED GROWTH`) and names no finding.
- The peak is marked a lower bound (`reset_race_possible`); it equalled the workload's value in every
  launch.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in optimizer; `_multi_tensor_adam:790` 1,024.0 MiB TEMPORARY |
| 2026-11-10 | no MemSage, bug and control | 3 + 3 | 6/6 reproduced, identical bytes |
| 2026-11-10 | `memsage run --torch`, bug | 3 | exact peak in optimizer 3/3, capture complete |
| 2026-11-10 | `memsage run --torch`, control | 3 | exact peak in backward 3/3, capture complete |
