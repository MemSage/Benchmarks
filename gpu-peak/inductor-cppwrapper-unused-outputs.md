# PyTorch Inductor: with `cpp_wrapper`, unused fallback-kernel outputs live until the call returns

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (Inductor), Triton 3.8.0 (issue reported on 2.7.1) |
| Upstream report | [pytorch/pytorch#194602](https://github.com/pytorch/pytorch/issues/194602), open; analysis accepted and marked actionable; no fix PR (checked 2026-11-09) |
| Fix / control | No fix. The control is the report's comparison: the Python wrapper on the same graph |
| MemSage status | Reported |

### Summary

In Inductor's `cpp_wrapper` code generation, every output of a multi-output fallback kernel is bound
to an owning `RAIIAtenTensorHandle`, and an output removed as unused is never reset, so it lives until
the compiled call returns. The Python wrapper drops it at once (`del buf`). Here a compiled forward
runs eight values-only `torch.topk` calls, each with an unused 512 MiB int64 `indices` output; with
the C++ wrapper seven dead `indices` are still alive when the eighth runs. The peak is 6,208.1 MiB
against 2,624.1 MiB with the Python wrapper, a difference of exactly 7 x 512 MiB. Nothing is retained
after the call.

### Root cause

Scheduler dead-code elimination puts an unused output in `V.graph.removed_buffers`, but
`generate_c_shim_fallback_kernel` still binds it to an owning handle, and a removed buffer never gets
a `.reset()`, so it is freed only when `inductor_entry_impl` returns.

### Reproduction

- The report compiles `max_pool3d_with_indices` with an unused `indices` output
  (`mode='reduce-overhead'`). On current torch that op is decomposed and no longer reaches the
  fallback path, so the workload uses the values-only `topk` that the commenter whose analysis the
  reporter accepted uses: eight `torch.topk(h * (1 + 0.01 i), k=width).values` on a (64, 2**20) fp32
  input (values 256 MiB, indices 512 MiB per call), then a trainable `Linear(256, 16)`; MSE loss,
  AdamW, 8 steps.
- Bug: `torch._inductor.config.cpp_wrapper = True`. Control: the Python wrapper. Both in the default
  compile mode; the generated wrappers were checked to call the `topk` fallback 8 times.
- Deviations: `topk` instead of `max_pool3d_with_indices`; default mode instead of `reduce-overhead`;
  a training loop; torch 2.14.1 instead of 2.7.1.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch:

| | bug (C++ wrapper) | control (Python wrapper) |
|---|---|---|
| peak allocated | 6,509,614,592 B (6,208.1 MiB) | 2,751,518,208 B (2,624.1 MiB) |
| peak reserved | 6,692 MiB | 2,852 MiB |
| allocated after every step | 67,163,648 B | 67,163,648 B |

The difference is 3,758,096,384 B, exactly seven 536,870,912 B `indices` buffers.

### Limitations

- One op (`topk`, the commenter's substitute), one shape, one host, one torch version; not the
  report's `max_pool3d_with_indices` or `reduce-overhead`.
- The control is the Python wrapper, not a fixed C++ wrapper.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 6,208.1 MiB, in forward. With a
MemSage development change to GPU site attribution (2026-11-25, later merged), it attributed the
memory to the compiled call, `compiled call ← Net.forward:60`; the eight `topk` calls are one site.
Without that change, the same build named the line after the `topk` loop, which is wrong. It gives no
warning that the peak is too high; the excess shows by comparison with the Python wrapper.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The control was not rerun.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider, with a development change to GPU site attribution applied (later merged as `a11b8256`; not rerun on the merged build) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-11-10): `memsage run --torch`, MemSage build `95c86a8d` (1.0.0), stock build with
MemScope analysis, driver 615.71.09.

### What MemSage reported on the bug

- GPU peak 6,208.1 MiB, exact, in forward (step 2).
- With the development change: the memory at the peak attributed to `compiled call ← Net.forward:60`,
  the compiled function; the eight `topk` calls are one site.
- On `30fe9325` without the change (and on `95c86a8d`): 5,920.0 MiB (95%) named `forward:64`, the
  `self.head(...)` line after the `topk` loop, which is not where the memory is allocated.
- Memory left after each step is flat; no growth.

### How MemSage points to the problem

The report shows a forward peak almost entirely held inside one compiled call, 3.5 GiB more than the
same graph needs with the Python wrapper. Memory held by the compiled call rather than by any tensor
the model returns points at buffers kept alive by the generated wrapper; comparing `cpp_wrapper` on
and off isolates the C++ wrapper, and the size (multiples of 512 MiB) matches the unused `topk`
indices. Using the Python wrapper, or not producing the unused outputs, avoids it.

### Control

Not rerun on 2026-11-25. In the 2026-11-10 record the Python-wrapper control's peak equalled its
workload's, 2,624.1 MiB, also in forward of step 2, with its largest site at the `topk` line
(2,304.0 MiB, 88%), 3/3 launches.

### What the report does and does not say

- It gives the exact peak in forward and, with the development change, the compiled call as its site.
- It does not say that the memory is dead `topk` outputs or that the C++ wrapper keeps them; the
  verdict is about growth (`NO SUSTAINED GROWTH`) and names no finding.
- The correct site depends on a change not in `30fe9325` itself; the merged build was not rerun.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in forward; site the compiled call with the development change, `forward:64` (wrong) without it |
| 2026-11-10 | no MemSage, bug and control | 3 + 3 | 6/6 reproduced, identical bytes |
| 2026-11-10 | `memsage run --torch`, bug | 3 | exact peak in forward 3/3, capture complete |
| 2026-11-10 | `memsage run --torch`, control | 3 | exact peak in forward 3/3, capture complete |
