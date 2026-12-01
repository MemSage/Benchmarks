# PyTorch: `torch.compile` with bf16 autocast keeps one weight copy per call

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.9.1 (+cu130 pinned; the MemSage run of 2026-11-25 used 2.9.1+cu128), Triton 3.5.1 |
| Upstream report | [pytorch/pytorch#133637](https://github.com/pytorch/pytorch/issues/133637), closed by the reporter on 2025-02-28 without a fix |
| Fix / control | No fix exists. The control is the same calls in eager mode under the same autocast region |
| MemSage status | Reported |

### Summary

Under `torch.autocast` (bf16), an fp32 `nn.Linear` weight is cast to bf16 for the matmul. In eager mode
autocast caches that cast for the whole autocast region, so every call shares one bf16 copy. Under
`torch.compile` the cast is traced into the compiled graph, so every call makes its own bf16 copy, and
when the input requires grad the graph saves that copy for backward. With 64 calls on a 2048 x 2048
weight and all outputs kept alive, the bug holds 64 distinct 8 MiB weight copies instead of one: the
loop grows by 563,085,312 B against 34,607,104 B in eager mode. Nothing fails; the memory is freed
when the graphs are released.

### Root cause

From the generated code quoted in the issue, each compiled forward does:

```python
buf0 = <bf16 copy of the input slice>        # aten._to_copy
buf1 = <bf16 copy of the 2048x2048 weight>   # aten._to_copy, 8 MiB
buf3 = addmm(bias_bf16, buf0, buf1.T)
return (buf3, buf0, buf1)                    # buf0 and buf1 saved for backward
```

AOTAutograd saves `buf1` with `ctx.save_for_backward`, so each call keeps its private copy alive as
long as its output's graph lives. Eager autocast instead reuses its cached cast. The issue reports it
against 2.3.1; it still reproduces with 2.9.1 and 2.13.0.

### Reproduction

- Input `torch.rand(50, 64, 2048)` on CUDA, made to require grad; `nn.Linear(2048, 2048)`; one bf16
  autocast region; one call per slice (64 calls), every output kept; seed 0.
- Bug: the Linear wrapped in `torch.compile`. Control: the same Linear called eagerly.
- Forward only, as in the upstream reproduction; the graphs are held alive and backward is never run.
  A dummy optimizer step on an unused scalar marks three boundaries: after setup, with every call's
  graph alive, and after the outputs are released.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12, torch 2.9.1+cu130,
  triton 3.5.1.

### Measured impact

Without MemSage, identical in every launch (torch 2.9.1+cu130):

| | Bug (compiled) | Control (eager) |
|---|---|---|
| first call | +8,798,208 B | +8,802,304 B |
| each later call | +8,798,208 B | +409,600 B |
| loop growth (64 calls) | 563,085,312 B (67.1 weight copies) | 34,607,104 B (4.1 copies) |
| distinct saved bf16 weight copies | 64 | 1 |
| after freeing the outputs | back to 53,617,664 B (pre-loop) | same |

One bf16 copy of the weight is 8,388,608 B. The bug pays it on every call; the control pays it once.

### Limitations

- One shape (2048 x 2048, 64 calls) and one dtype (bf16); the issue reports the same with fp16.
- Forward only. A training loop that runs backward after each call frees the copies; the amplification
  matters when many compiled calls share one graph before backward (loops over time steps or chunks).
- The control is eager mode, not a fixed PyTorch, because no fix exists.
- One host; torch 2.13.0 was checked without MemSage only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 588.1 MiB, in forward, with 537.0 MiB
(91%) of it at the line that calls the compiled module, so the per-call weight copies are shown with
their call site, though not told apart from each other. Its step boundaries show the memory rising
from 51.1 MiB to 588.1 MiB while the outputs are alive and back to 51.1 MiB after they are released.
An earlier record under `memsage preflight training` showed, in its JSON report, exactly 64
INTERMEDIATE tensors of one weight copy each added at the step with the graphs alive, and none on the
eager control.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The control was not rerun.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 (the case pins 2.9.1+cu130; its version check was bypassed) |
| Libraries | not recorded separately for this run |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-10-22): `memsage preflight training` over a 3-step window, MemSage build
`74aaa80a` (1.19.3), CPython 3.12.15, torch 2.9.1+cu130, triton 3.5.1, same GPU model.

### What MemSage reported on the bug

2026-11-25, `memsage run --torch`:

- GPU peak 588.1 MiB, exact, in forward.
- 537.0 MiB (91%) at `run:150`, the line that calls the compiled module; the 64 copies are one site,
  not told apart.
- Memory at the three boundaries: 51.1, 588.1 and 51.1 MiB, a growth bounded by the outputs' lifetime.
- It also printed `POTENTIAL MEMORY LEAK DETECTED` for host memory at `Linear.forward` and `linecache`,
  which is not this bug.

2026-10-22, `memsage preflight training`, step-2 increment from the JSON report, identical in 3/3
launches:

```text
bug:      INTERMEDIATE +64 x 8,388,608 B (64 allocations), +64 x 204,800 B; ACTIVATION +64 x 204,800 B
          step 3 removes all of them
```

### How MemSage points to the problem

The report puts 91% of the forward peak on the one line that calls the compiled module, and shows the memory rising only while that module's outputs are alive and falling back to 51.1 MiB when they are released. A user is led to the compiled call as the holder of per-call memory; in the earlier `preflight training` record the JSON step increment made it concrete as 64 INTERMEDIATE tensors of exactly one weight copy (8,388,608 B) each. From there the user can recognise per-call bf16 weight casts saved for backward, and the eager comparison (one shared copy) or keeping the module in bf16 is the way out.

### Control

Not rerun on 2026-11-25. In the 2026-10-22 record the eager control, under `memsage preflight training`,
showed at step 2 one 8,388,608 B tensor filed under PARAMETER (autocast's cached copy) and no
INTERMEDIATE weight copy, in 3/3 launches:

```text
control:  PARAMETER +1 x 8,388,608 B; INPUT +64 x 204,800 B; ACTIVATION +64 x 204,800 B
          no INTERMEDIATE weight copy; step 3 removes them
```

### What the report does and does not say

- It gives the exact peak, its phase and the call site holding 91% of it.
- It does not say the memory is 64 separate bf16 copies of one weight, or that autocast's cache is
  bypassed under compile. That the tensors are cast weights is established by the workload's own
  saved-tensor count, not by MemSage.
- `run` gives no warning about a peak; the excess shows only by comparison with the eager control.
- In the 2026-10-22 record the per-call copies were in the JSON report only; the rendered report said
  `UNAVAILABLE  no verdict for a fixed --steps window` on both variants and named no finding.
- The 2026-11-25 run used a different torch build (cu128) from the case's pin.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak 588.1 MiB in forward, 91% at the compiled call |
| 2026-10-22 | no MemSage, bug and control | 3 + 3 | 64 saved copies vs 1, identical bytes every launch |
| 2026-10-22 | `memsage preflight training`, bug | 3 | 64 INTERMEDIATE weight copies at step 2, 3/3 |
| 2026-10-22 | `memsage preflight training`, control | 3 | no INTERMEDIATE weight copy, 3/3 |
