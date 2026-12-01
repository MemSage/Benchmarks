# PyTorch FSDP2: a world-size-1 gradient division allocates a full-size temporary

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (FSDP2, `fully_shard`), Triton 3.8.0, NCCL 2.30.7 |
| Upstream report | [pytorch/pytorch#195732](https://github.com/pytorch/pytorch/issues/195732), open; fix proposed in the issue, no PR. Observed on Ascend NPU (16 devices, DeepSeek-V4); CUDA not reported |
| Fix / control | The issue's proposed fix, `torch.div(reduce_scatter_input, gradient_divide_factor, out=reduce_output)`, applied at run time |
| MemSage status | Reported |

### Summary

When an FSDP2 reduce-scatter group has world size 1, `foreach_reduce()` skips the collective and
copies the gradients into the reduce output. With a gradient divide factor the division is out of
place, so a third buffer as large as the whole group's gradients exists next to the reduce input and
output at the backward peak. With 1 GiB of gradients in one group the peak is 4,162.0 MiB against
3,142.0 MiB with the issue's fix. Nothing is retained: the temporary is freed when the line returns.

### Root cause

In `torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py` (2.14.1), `foreach_reduce()` allocates
`reduce_scatter_input` and `reduce_output`, both the size of the group's gradients. A world-size-1
group then runs (line 629):

```python
reduce_output.copy_(reduce_scatter_input / gradient_divide_factor)
```

The division creates a new full-size tensor before the copy. `torch.div(..., out=reduce_output)`
computes the same values in place. The line is unchanged in 2.14.1.

### Reproduction

- The issue has no script. The workload: four fp32 `Linear(8192, 8192, bias=False)` layers (1 GiB of
  parameters and gradients) as one `fully_shard` group on a one-rank NCCL mesh, so one reduce carries
  all of them; fixed (64, 8192) input, `mean()` loss, SGD, 8 steps,
  `model.set_gradient_divide_factor(2.0)`.
- Bug: stock torch 2.14.1. Control: the same function with line 629 replaced by the issue's fix.
  Both compute identical gradients in every step.
- Deviation: one CUDA GPU and one rank instead of 16 Ascend NPUs; the reported condition, a
  reduce-scatter group of world size 1, is given directly by the one-rank mesh.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch:

| | bug | control (issue's fix) |
|---|---|---|
| peak allocated | 4,364,174,336 B (4,162.0 MiB) | 3,294,627,328 B (3,142.0 MiB) |
| peak reserved | 6,402 MiB | 5,378 MiB |
| allocated before step 1 / steps 2-8 | 1,075,838,976 B / 1,142,947,840 B | same |

The difference, 1,069,547,008 B (1,020.0 MiB), is the group's 1 GiB of gradients less 4 MiB of slack
in where each peak falls. The fix brings the peak to the level measured without a divide factor.

### Limitations

- One synthetic model, one dtype (fp32), one CUDA GPU and one rank, one host, one torch version.
- The control is the fix proposed in the issue, applied at run time; not a merged PyTorch fix.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 4,162.0 MiB, in backward, and showed
the line the issue names, `foreach_reduce:629`, as a site of its own: 1,024.0 MiB TEMPORARY, the size
of the temporary. It gives no warning that the peak is too high; the excess shows by comparison with
the fixed control, whose report has no such site.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The control was not rerun.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0, NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-11-09): `memsage run --torch`, MemSage build `95c86a8d` (1.0.0), stock build with
MemScope analysis, driver 615.71.09.

### What MemSage reported on the bug

- GPU peak 4,162.0 MiB, exact, in backward (step 1).
- `foreach_reduce:629`, 1,024.0 MiB TEMPORARY: the out-of-place division.
- Beside it FSDP's reduce input and output, `DefaultAllocMixin.allocate:59`, 2,048.0 MiB (earlier record).
- Memory left after each step is flat; no growth.

Rendered excerpt (2026-11-09 record, same peak and site):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        4,162.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  4,162.0 MiB       tracked requested bytes; step 1 in backward; steady 4,162.0 MiB in backward (steps
                                    2-3), 0 MiB; startup 4,162.0 MiB in backward
    call site     2,048.0 MiB       DefaultAllocMixin.allocate:59; 49% of the peak; from step 1's startup peak
    call site     1,024.0 MiB       foreach_reduce:629; 25% of the peak
    other sites   1,090.0 MiB       26% of the peak
```

### How MemSage points to the problem

The report names one line of FSDP2's `foreach_reduce` as holding 1 GiB of temporary memory at the
backward peak, the full size of the group's gradients, next to the 2 GiB of reduce buffers. A user who
opens that line finds `reduce_output.copy_(reduce_scatter_input / gradient_divide_factor)`, an
out-of-place division into a new full-size tensor, and the fix follows directly: divide into
`reduce_output` with `out=`, which removes the site and lowers the peak by 1,020 MiB.

### Control

Not rerun on 2026-11-25. In the 2026-11-09 record the fixed control's peak equalled its workload's,
3,142.0 MiB, also in backward of step 1, with `DefaultAllocMixin.allocate:59` at 1,024.0 MiB and no
`foreach_reduce` site, 3/3 launches.

### What the report does and does not say

- It gives the exact peak in backward and the exact line and size of the temporary.
- It does not say that the division is out of place or that `out=` avoids it; the verdict is about
  growth (`NO SUSTAINED GROWTH`) and names no finding.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in backward; `foreach_reduce:629` 1,024.0 MiB TEMPORARY |
| 2026-11-09 | no MemSage, bug and control | 3 + 3 | 6/6 reproduced, identical bytes |
| 2026-11-09 | `memsage run --torch`, bug | 3 | exact peak in backward 3/3, capture complete |
| 2026-11-09 | `memsage run --torch`, control | 3 | exact peak in backward 3/3, capture complete |
