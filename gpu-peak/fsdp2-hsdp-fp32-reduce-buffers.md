# PyTorch FSDP2: an HSDP mesh keeps every layer's fp32 reduce buffer until backward ends

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (FSDP2, `fully_shard`), Triton 3.8.0, NCCL 2.30.7 |
| Upstream report | [pytorch/pytorch#179128](https://github.com/pytorch/pytorch/issues/179128), open; [PR #179129](https://github.com/pytorch/pytorch/pull/179129) closed unmerged |
| Fix / control | No fix; in 2.14.1 the hold is documented as deliberate. The control is the 1-D mesh the issue compares with |
| MemSage status | Reported |

### Summary

With a 2-D HSDP mesh (even with a replicate dimension of 1) and
`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`, every `FSDPParamGroup` keeps its layer's
fp32 reduce-scatter output until `finalize_backward`, so by the end of backward one fp32 gradient
shard per layer is alive besides the bf16 gradients. On a 1-D mesh each fp32 buffer is freed right
after its bf16 cast. With 32 layers on two ranks the peak is 2,208.3 MiB against 1,232.5 MiB; the
difference matches the issue (1.78 GB vs 0.76 GB of overhead). Nothing is retained after the step.

### Root cause

In `_fsdp_collectives.py` (2.14.1), `foreach_reduce()` on an HSDP mesh all-reduces the fp32
`reduce_output` and keeps it as `all_reduce_input` (lines 663-671); the bf16 cast at line 696 rebinds
`reduce_output`, but the fp32 buffer stays referenced. `FSDPParamGroup.post_backward` stores it in
`self._all_reduce_state` (`_fsdp_param_group.py` line 785), which only `finalize_backward` clears.
`HSDPMeshInfo` is used for any 2-D mesh, even with a replicate dimension of 1. Upstream keeps the
hold on purpose so the next layer's reduce-scatter cannot reuse the block while this layer's
all-reduce is in flight (PR #140044, regression test PR #180900).

### Reproduction

- The issue's model: 32 bf16 `Linear(4096, 4096, bias=False)` layers, fully sharded per layer and on
  the root, the same mixed-precision policy, a (2, 16, 4096) bf16 input with `sum()` loss; run for
  8 SGD steps.
- Bug: `init_device_mesh("cuda", (1, 2), mesh_dim_names=("replicate", "shard"))`. Control:
  `init_device_mesh("cuda", (2,))`.
- Each rank holds a 32 MiB fp32 shard of each layer's gradient, 1 GiB over 32 layers.
- Two ranks under torchrun on one GPU over NCCL (`NCCL_MULTI_RANK_GPU_ENABLE=1`, NCCL 2.30.7), not
  two GPUs as in the issue; an SGD loop around the issue's single forward and backward.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch, on both ranks:

| | bug (HSDP (1, 2)) | control (1-D) |
|---|---|---|
| peak allocated (rank 0 and rank 1) | 2,315,518,976 B (2,208.3 MiB) | 1,292,370,944 B (1,232.5 MiB) |
| peak reserved (rank 0) | 2,714 MiB | 1,722 MiB |
| allocated before step 1 / steps 2-8 | 537,133,056 B / 604,241,920 B | same |

The difference, 1,023,148,032 B (975.8 MiB), is 31 fp32 shards of 32 MiB (992 MiB) less 16 MiB of
slack in where each peak falls.

### Limitations

- Two ranks on one GPU: collectives run inside one device, so their timing differs from the issue's.
- The control is the 1-D mesh, not a fixed PyTorch: the fix PR was closed and 2.14.1 keeps the hold
  on purpose.
- One host, one torch version.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported rank 0's exact GPU peak, 2,208.3 MiB, in backward, and
attributed the held buffers to FSDP's reduce-buffer allocator, `DefaultAllocMixin.allocate:59`:
992.0 MiB INTERMEDIATE (31 layers x 32 MiB) plus 96.0 MiB TEMPORARY. It does not name the object that
holds them, and gives no warning that the peak is too high; the excess shows by comparison with the
1-D mesh control.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The control was not rerun.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0, NCCL 2.30.7 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-11-20): two torchrun ranks, each under its own `memsage run --torch`, MemSage build
`d5dbd788` (1.0.0), MemScope analysis and deep provider, driver 615.71.09.

### What MemSage reported on the bug

- GPU peak 2,208.3 MiB, exact, in backward (step 1).
- `DefaultAllocMixin.allocate:59`: 992.0 MiB INTERMEDIATE plus 96.0 MiB TEMPORARY. 992 MiB is exactly
  31 x 32 MiB, the fp32 reduce outputs held by 31 layers.
- Memory left after each step is flat; no growth.

Rendered excerpt of rank 0 (2026-11-20 record, same peak and site):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        2,208.3 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  2,208.3 MiB       tracked requested bytes; step 1 in backward; steady 2,208.3 MiB in backward (steps
                                    2-3), 0 MiB; startup 2,208.3 MiB in backward
    INTERMEDIATE  992.0 MiB         45% of the peak
    AUTOGRAD      544.0 MiB         25% of the peak
    ACTIVATION    528.3 MiB         24% of the peak
    TEMPORARY     128.0 MiB         6% of the peak
    call site     1,088.0 MiB       DefaultAllocMixin.allocate:59; INTERMEDIATE 992.0 MiB + TEMPORARY 96.0 MiB; 49% of
                                    the peak; from step 1's startup peak
    call site     512.0 MiB         FSDPParam._init_sharded_param:340 (torch) <- run:41 <- run:71 <- main:115;
                                    ACTIVATION; 23% of the peak
    call site     512.0 MiB         _to_dtype_if_needed:177; AUTOGRAD; 23% of the peak
```

### How MemSage points to the problem

The report shows nearly 1 GiB of FSDP reduce buffers still alive as intermediates at the end of
backward, a multiple of one layer's 32 MiB fp32 gradient shard, next to the bf16 gradients from
`_to_dtype_if_needed`. Reduce buffers that accumulate per layer instead of being freed after each
cast tell a user that something keeps every layer's fp32 reduce output until backward ends; on an
HSDP mesh that is the all-reduce state. Since upstream keeps the hold on purpose, the practical
option shown here is a 1-D mesh where HSDP is not needed (peak 1,232.5 MiB).

### Control

Not rerun on 2026-11-25. In the 2026-11-20 record the 1-D-mesh control's rank-0 peak equalled its
workload's, 1,232.5 MiB, also in backward of step 1, with `allocate:59` at 128.0 MiB (96.0 MiB
INTERMEDIATE), 3/3 launches; rank 1 finalized with 8 steps in every launch.

### What the report does and does not say

- It gives the exact peak in backward and attributes the held buffers to FSDP's reduce-buffer
  allocator with their total size.
- It does not name the holder (`FSDPParamGroup._all_reduce_state`), only where the buffers were
  allocated, and does not say that a 1-D mesh frees them; the verdict is about growth
  (`NO SUSTAINED GROWTH`) and names no finding.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in backward; `allocate:59` 992.0 MiB INTERMEDIATE + 96.0 MiB TEMPORARY |
| 2026-11-20 | no MemSage, bug and control (2 ranks) | 3 + 3 | 6/6 reproduced, identical bytes on both ranks |
| 2026-11-20 | `memsage run --torch`, bug (2 ranks) | 3 | rank 0 exact peak in backward 3/3; rank 1 finalized 3/3 |
| 2026-11-20 | `memsage run --torch`, control (2 ranks) | 3 | rank 0 exact peak in backward 3/3; rank 1 finalized 3/3 |
