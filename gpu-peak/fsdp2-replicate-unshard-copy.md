# PyTorch FSDP2: `replicate()` copies every parameter at unshard

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130 (FSDP2 `replicate()`, `torch.distributed._composable.replicate_with_fsdp`) |
| Upstream report | [pytorch/pytorch#201858](https://github.com/pytorch/pytorch/issues/201858), open; a maintainer confirms it is valid |
| Fix / control | Draft [PR #202031](https://github.com/pytorch/pytorch/pull/202031), open and unmerged (it does not apply to 2.14.1). The control is the unwrapped model, which is what `replicate()` over one rank becomes with that fix |
| MemSage status | Reported |

### Summary

FSDP2's `replicate()` needs no all-gather: every rank already holds the whole parameter. Its unshard
path still allocates a new buffer and copies each parameter into it, even with one rank and no dtype
cast. The copies live from the forward unshard until they are resharded in backward, so the
parameters take twice their memory at the backward peak. In the reproduction the peak is
2,560.0 MiB against 2,048.0 MiB unwrapped: the 512 MiB difference is exactly the parameter bytes.
Nothing is retained after the step.

### Root cause

At unshard, `FSDPParam` allocates all-gather output buffers (`FSDPParam.init_all_gather_outputs`) and
copies the stored parameter into them, even when the shard is already the whole parameter. The
issue shows, by patching `FSDPParam.init_unsharded_param`, that the all-gather output has its own
storage with values equal to the stored parameter. PR #202031 makes unsharded parameters view their
shards when the shard is the whole parameter, and adds a test that each `unsharded_param` shares the
storage of `_sharded_param_data`.

### Reproduction

- Model: eight fp32 `Linear(4096, 4096, bias=False)` layers (512 MiB of parameters), trained on a
  fixed (8192, 4096) input with `mean()` loss and SGD for 8 steps, in a one-rank gloo group on one GPU.
- Bug: `replicate(layer, mesh=mesh)` for every layer, then `replicate(model, mesh=mesh)`, on a one-rank
  CUDA mesh (the way `fully_shard` is applied). After the first forward, PR #202031's own check
  holds for the bug: none of the 8 FSDP parameters views its shard.
- Control: the same model without the wrapper. At one rank `replicate()` does no communication, so the
  control computes the same training.
- Deviations: the issue's script is CPU, two ranks and one `Linear`; this reproduction uses CUDA, one
  rank, 8 layers and a training loop. The control is the unwrapped model, not a fixed PyTorch.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, Triton 3.8.0,
  CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug (`replicate()`) | Control (unwrapped) |
|---|---|---|
| Peak allocated | 2,684,355,584 B (2,560.0 MiB) | 2,147,484,672 B (2,048.0 MiB) |
| Peak reserved | 3,074 MiB | 2,050 MiB |
| Allocated by forward, steps 2-8 | 1,610,612,736 B (1,536 MiB) | 1,073,741,824 B (1,024 MiB) |
| Allocated before steps 2-8 | 738,197,504 B | 738,197,504 B |

Both differences are 536,870,912 B (512 MiB), the parameter bytes.

### Limitations

- At one rank `replicate()` should be the identity, which makes the unwrapped model an exact control;
  at two ranks it would not be.
- One synthetic model, one dtype (fp32), one host, one torch version.
- The runs were on a shared machine with other jobs on the GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 2,560.0 MiB, placed it in backward, and
listed FSDP's unshard copy as a call site of its own: `FSDPParam.init_all_gather_outputs:841`,
512.0 MiB, which is the size of all the parameters. It gives no warning: one run does not show that a
peak is too high, so the waste is established by comparison with the unwrapped control (2,048.0 MiB).

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25. An earlier verification on 2026-11-10 with
an older build ran the bug and the control three times each.

| | 2026-11-25 run | 2026-11-10 run |
|---|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis) | `95c86a8d` (1.0.0, MemScope analysis) |
| Python | CPython 3.12.15 | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### What MemSage reported on the bug

2026-11-25 (build `30fe9325`):

| | |
|---|---|
| GPU peak | 2,560.0 MiB, equal to `torch.cuda.max_memory_allocated()` |
| Phase | backward |
| Unshard copy | `FSDPParam.init_all_gather_outputs:841`, 512.0 MiB |

On 2026-11-10 (build `95c86a8d`) the same peak and phase were reported, but the copies were charged
to the user's forward line rather than to FSDP:

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        2,560.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  2,560.0 MiB       tracked requested bytes; step 1 in backward; steady 2,560.0 MiB in backward (steps
                                    2-3), 0 MiB; startup 2,560.0 MiB in backward
    call site     1,568.0 MiB       run:71 <- run:71 <- main:115; 61% of the peak; from step 1's startup peak
    call site     512.0 MiB         run:63 <- run:71 <- main:115; 20% of the peak
    call site     128.0 MiB         run:66 <- run:71 <- main:115; 5% of the peak
    other sites   352.0 MiB         14% of the peak
```

`run:71` is `out = model(x)`; it held 1,568.0 MiB against 1,056.0 MiB in the control.

### How MemSage points to the problem

The report puts the backward peak next to a 512.0 MiB site inside FSDP's unshard,
`FSDPParam.init_all_gather_outputs`. A user who knows the model has 512 MiB of parameters sees that
FSDP allocates a second, parameter-sized buffer at unshard, although `replicate()` has nothing to
gather. That leads straight to the question the upstream fix answers: the unsharded parameter should
be a view of the shard, not a copy.

### Control

The control was not rerun on 2026-11-25. On 2026-11-10 (build `95c86a8d`, 3 launches) MemSage reported
the control's peak exactly, 2,048.0 MiB, also in backward, with `run:71` at 1,056.0 MiB (52%) and the
`.cuda()` line at 512.0 MiB. Neither report names a finding; both carry the badge
`NO SUSTAINED GROWTH`.

### What the report does and does not say

- It gives the exact peak, its phase, and (with the newer build) FSDP's unshard site holding the
  parameter-sized 512 MiB.
- It does not say that the memory is a redundant copy of the parameters, or that it should be a view.
- Both variants peak in backward, so the phase does not separate them; the extra memory shows only by
  comparing the bug's peak with the control's.
- In one exploratory launch before the 2026-11-10 verification, every call site was listed as
  unresolved (peak and phase unchanged).

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-10 | `95c86a8d` | bug without MemSage x3, control without MemSage x3 | 6/6 reproduced, identical bytes |
| 2026-11-10 | `95c86a8d` | bug under `run --torch` x3 | 3/3 exact peak in backward, all 8 steps captured |
| 2026-11-10 | `95c86a8d` | control under `run --torch` x3 | 3/3 exact peak in backward, all 8 steps captured |
| 2026-11-25 | `30fe9325` | bug under `run --torch` x1 | exact peak in backward; unshard site named |
