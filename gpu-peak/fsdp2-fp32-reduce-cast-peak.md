# PyTorch FSDP2: an fp32 reduce of a bf16 embedding gradient raises the backward peak

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (FSDP2, `fully_shard`), Triton 3.8.0, NCCL 2.30.7 |
| Upstream report | [pytorch/pytorch#158698](https://github.com/pytorch/pytorch/issues/158698), open enhancement (2025-07-19); no numbers, no script, no fix |
| Fix / control | The workaround given on the issue: `fully_shard` the embedding separately with `reduce_dtype=bf16` |
| MemSage status | Reported |

### Summary

With `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` and bf16-stored parameters, FSDP2's
`foreach_reduce` copies the dense `nn.Embedding` gradient into an fp32 reduce-scatter input,
reduce-scatters it into an fp32 output, and only then casts the output to bf16 in a new allocation.
For a large-vocabulary embedding, the last layer to be reduced, the fp32 buffers are twice the bf16
gradient. On two ranks the peak is 2,656.0 MiB against 1,632.0 MiB with the embedding reduced in bf16.
Nothing is retained after the step.

### Root cause

In `torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py` (2.14.1), the reduce-scatter input and
output are allocated in `reduce_dtype`, and the bf16 result comes from `_to_dtype_if_needed` (line 696),
a separate allocation. Fusing the reduce, division and cast is not implemented in 2.14.1.

### Reproduction

- The issue has no model. The workload is a stand-in for a language model's first layer, in bf16:
  `Embedding(131072, 2048)` (512 MiB), four `Linear(2048, 2048, bias=False)` with ReLU, a
  `Linear(2048, 1)` head; token ids (8, 512) per rank; `float().mean()` loss; SGD, 8 steps. The
  embedding, each Linear and the root are separate `fully_shard` groups.
- Bug: the embedding reduces in fp32 like every other group. Control: only the embedding's reduce
  dtype changed to bf16.
- Two ranks under torchrun, both on one GPU over NCCL (`NCCL_MULTI_RANK_GPU_ENABLE=1`, NCCL 2.30.7),
  not two GPUs; FSDP2's buffers do not depend on the transport.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch, on both ranks:

| | bug (fp32 reduce) | control (bf16 reduce for the embedding) |
|---|---|---|
| peak allocated (rank 0 and rank 1) | 2,785,059,840 B (2,656.0 MiB) | 1,711,318,016 B (1,632.0 MiB) |
| peak reserved (rank 0) | 4,218 MiB | 2,682 MiB |
| allocated before step 1 / steps 2-8 | 285,249,536 B / 352,358,400 B | same |

The difference is 1,073,741,824 B (1,024.0 MiB), twice the bf16 embedding gradient: 768 MiB more in
FSDP's reduce buffers (1,536 vs 768 MiB) and the 272 MiB bf16 cast, less 16 MiB in other sites.

### Limitations

- The issue gives no model or numbers; the model is a stand-in.
- Two ranks share one GPU, so collectives run over NCCL's intra-device transport.
- The control is a workaround, not a fixed PyTorch.
- One host, one torch version, one NCCL version.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported rank 0's exact GPU peak, 2,656.0 MiB, in backward, and
showed the separate bf16 cast the issue points at as a site of its own, `_to_dtype_if_needed:177`,
272.0 MiB, beside FSDP's reduce buffers. It gives no warning that the peak is too high; the excess
shows by comparison with the bf16-reduce control.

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
`afb2c884` (1.0.0), stock build with MemScope analysis, driver 615.71.09.

### What MemSage reported on the bug

- GPU peak 2,656.0 MiB, exact, in backward (step 1).
- `_to_dtype_if_needed:177`, 272.0 MiB: the separate bf16 cast of the fp32 reduce output.
- `DefaultAllocMixin.allocate:59`, 1,536.0 MiB: the fp32 reduce-scatter input (1,024 MiB) and output
  (512 MiB) of the embedding (earlier record).
- Memory left after each step is flat; no growth.

Rendered excerpt of rank 0 (2026-11-20 record, same peak and sites):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        2,656.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  2,656.0 MiB       tracked requested bytes; step 1 in backward; steady 2,656.0 MiB in backward (steps
                                    2-3), 0 MiB; startup 2,656.0 MiB in backward
    TEMPORARY     2,048.0 MiB       77% of the peak
    AUTOGRAD      304.0 MiB         11% of the peak
    INPUT         256.0 MiB         10% of the peak
    ACTIVATION    48.0 MiB          2% of the peak
    call site     1,536.0 MiB       DefaultAllocMixin.allocate:59; TEMPORARY; 58% of the peak; from step 1's startup
                                    peak
    call site     512.0 MiB         EmbeddingBackward0 ← split_with_sizes_copy:298 (torch) <-
                                    Model.build.<locals>.LanguageModelStem; TEMPORARY; 19% of the peak
    call site     272.0 MiB         _to_dtype_if_needed:177; AUTOGRAD; 10% of the peak
    call site     256.0 MiB         FSDPParam._init_sharded_param:340 (torch) <- run:64 <- run:71 <- main:115; INPUT;
                                    10% of the peak
    call site     32.0 MiB          Linear.forward:134 (torch) <- Model.build.<locals>.LanguageModelStem.forward:41 <-
                                    run:79 <- run; ACTIVATION; 1% of the peak
    other sites   48.0 MiB          2% of the peak
```

### How MemSage points to the problem

The report shows FSDP's reduce buffers at three times the 512 MiB embedding gradient, plus a 272 MiB
`_to_dtype_if_needed` cast, dominating the backward peak. Reduce buffers larger than the bf16 gradient
and a separate dtype cast after the reduce tell a user that the gradient is being reduced in a wider
dtype than it is stored in. That leads to the `reduce_dtype=fp32` policy on the embedding's group;
reducing that group in bf16 halves the buffers, removes the cast and lowers the peak to 1,632.0 MiB.

### Control

Not rerun on 2026-11-25. In the 2026-11-20 record the control's rank-0 peak equalled its workload's,
1,632.0 MiB, also in backward of step 1, with `allocate:59` at 768.0 MiB and no `_to_dtype_if_needed`
site, 3/3 launches; rank 1 finalized with 8 steps in every launch.

### What the report does and does not say

- It gives the exact peak in backward, the reduce buffers and the cast with their sizes.
- It does not state the buffers' dtype (fp32), or that reducing the embedding in bf16 halves them;
  the verdict is about growth (`NO SUSTAINED GROWTH`) and names no finding.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in backward; `_to_dtype_if_needed:177` 272.0 MiB |
| 2026-11-20 | no MemSage, bug and control (2 ranks) | 3 + 3 | 6/6 reproduced, identical bytes |
| 2026-11-20 | `memsage run --torch`, bug (2 ranks) | 3 | rank 0 exact peak in backward 3/3; rank 1 finalized 3/3 |
| 2026-11-20 | `memsage run --torch`, control (2 ranks) | 3 | rank 0 exact peak in backward 3/3; rank 1 finalized 3/3 |
