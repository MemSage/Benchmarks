# PyTorch: a broadcast 4D `a @ b.mT` materializes its second operand and its gradient

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0 (issue reported on 2.10.0) |
| Upstream report | [pytorch/pytorch#173904](https://github.com/pytorch/pytorch/issues/173904), open; no fix |
| Fix / control | `torch.einsum('...ik,...jk', a, b)`, the workaround a PyTorch collaborator gives; the same product |
| MemSage status | Reported |

### Summary

For `a @ b.mT` with a = (1, 32768, 8, 1, 32) and b = (8, 192, 32), `torch.matmul` expands b to
(1, 32768, 8, 32, 192) with stride-0 dimensions and reshapes it to (262144, 32, 192) for one `bmm`,
which copies it: 3 GiB for a 96 KiB operand. In training the backward does the same with the
operand's gradient: a 3 GiB gradient is computed and then summed back to (8, 32, 192). `einsum`
computes the same product as one strided `bmm` and materializes nothing. The training peak is
3,600.4 MiB against 1,136.1 MiB with `einsum`. Nothing is retained.

### Root cause

Traced by a PyTorch collaborator to `_matmul_impl` (`LinearAlgebra.cpp`): the broadcast operand is
expanded and reshaped into a contiguous batch for `bmm`, which forces a copy; the backward produces a
gradient of the expanded shape before reducing it.

### Reproduction

- The report is one forward `a @ b.mT` on fp16 tensors of the shapes above ("it tries to allocate
  3GB"). The workload makes b a trainable fp16 parameter, a a fresh fp16 input each step, loss
  `c.float().square().mean()`, SGD, 8 steps.
- Bug: `c = a @ b.mT`. Control: `c = torch.einsum('...ik,...jk', a, b)`. Results checked equal on a
  slice (at most 2.4e-4 difference in fp16).
- Deviations: a training loop instead of a single forward (with forward only, triage measured a
  3,072 MiB difference, exactly the copy); torch 2.14.1 on an RTX PRO 4500 instead of 2.10.0 on an
  RTX 4090.
- Runtime: CPython 3.12.15, torch 2.14.1+cu130, triton 3.8.0.

### Measured impact

Without MemSage, identical in every launch:

| | bug (`@`) | control (`einsum`) |
|---|---|---|
| peak allocated | 3,775,269,376 B (3,600.4 MiB) | 1,191,281,664 B (1,136.1 MiB) |
| peak reserved | 6,290 MiB | 1,298 MiB |
| allocated after every step | 33,652,736 B | 67,207,168 B |

The difference, 2,583,987,712 B (2,464.3 MiB), is the 3,221,225,472 B materialized gradient less what
the control's own backward holds at its peak.

### Limitations

- One shape, one dtype (fp16), one host, one torch version.
- The control is a workaround, not a fixed PyTorch.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 3,600.4 MiB, in backward, and named
the materialized gradient as its largest site: `bmm_outer_product`, 3,072.0 MiB (85%). It gives no
warning that the peak is too high; the excess shows by comparison with the `einsum` control.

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

- GPU peak 3,600.4 MiB, exact, in backward.
- Largest site `bmm_outer_product`, 3,072.0 MiB, 85% of the peak: torch's outer-product `bmm` kernel,
  producing the (262144, 32, 192) gradient.
- Memory left after each step is flat; no growth.

Rendered excerpt (2026-11-10 record, same peak and site):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        3,600.4 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  3,600.4 MiB       tracked requested bytes; step 1 in backward; steady 3,600.4 MiB in backward (steps
                                    2-3), 0 MiB; startup 3,600.4 MiB in backward
    call site     3,072.0 MiB       bmm_outer_product:81; 85% of the peak; from step 1's startup peak
    call site       384.3 MiB       ~ExpandBackward0 ← run:38 <- run:71 <- main:115; 11% of the peak
    other sites     144.1 MiB       4% of the peak
```

### How MemSage points to the problem

The report shows a 3 GiB tensor from a batched `bmm` in backward next to an `ExpandBackward0` that
sums it, for a model whose only parameter is 96 KiB. A gradient thousands of times larger than its
parameter, created by `bmm` and then reduced by an expand's backward, is the signature of a broadcast
operand that was materialized for the batched matmul. That leads to the `a @ b.mT` call and to a
formulation without the broadcast copy, such as `einsum`, which brings the peak to 1,136.1 MiB.

### Control

Not rerun on 2026-11-25. In the 2026-11-10 record the `einsum` control's peak equalled its workload's,
1,136.1 MiB, also in backward, with its largest site `PowBackward0` at 576.0 MiB (51%) and no
`bmm_outer_product` site, 3/3 launches.

### What the report does and does not say

- It gives the exact peak in backward and the 3 GiB gradient as its largest site.
- It does not trace the site to the `a @ b.mT` line (the kernel is reached from the autograd engine,
  with no Python caller in user code), and does not say that `einsum` avoids it; the verdict is about
  growth (`NO SUSTAINED GROWTH`) and names no finding.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in backward; `bmm_outer_product` 3,072.0 MiB |
| 2026-11-10 | no MemSage, bug and control | 3 + 3 | 6/6 reproduced, identical bytes |
| 2026-11-10 | `memsage run --torch`, bug | 3 | exact peak in backward 3/3, capture complete |
| 2026-11-10 | `memsage run --torch`, control | 3 | exact peak in backward 3/3, capture complete |
